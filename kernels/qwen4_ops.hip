#include "qwen4_ops.h"
#include "qwen4exp_quant.h"
#include "qwen4exp_native_quant.h"
#include "qwen38_gemm.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int   WAVE_SIZE         = 32;
constexpr float NEG_MASK_SCORE    = -1e30f;
constexpr float NEG_MASK_THRESH   = -1e29f;

constexpr int   DN_V_HEADS        = QWEN4M_DN_V_HEADS;   // 32
constexpr int   DN_K_HEADS        = QWEN4M_DN_K_HEADS;   // 16
constexpr int   DN_HEAD_DIM       = QWEN4M_DN_HEAD_DIM;  // 128
constexpr int   DN_QKV_DIM        = QWEN4M_DN_QKV_DIM;   // 8192
constexpr int   DN_VAL_DIM        = QWEN4M_DN_VAL_DIM;   // 4096
constexpr float DN_INV_SQRT_D     = 0.08838834764831845f; // 1 / sqrt(128)

constexpr int   QSA_Q_HEADS       = QWEN4M_QSA_Q_HEADS;   // 16
constexpr int   QSA_KV_HEADS      = QWEN4M_QSA_KV_HEADS;  // 2
constexpr int   QSA_GQA_RATIO     = QSA_Q_HEADS / QSA_KV_HEADS; // 8
constexpr int   QSA_HEAD_DIM      = QWEN4M_QSA_HEAD_DIM;  // 256
constexpr float QSA_SCALE         = 0.0625f;              // 1 / sqrt(256)
constexpr int   QSA_IDX_HEADS     = QWEN4M_QSA_IDX_HEADS; // 4
constexpr int   QSA_IDX_DIM       = QWEN4M_QSA_IDX_DIM;   // 128
constexpr float QSA_IDX_SCALE     = 0.08838834764831845f; // 1 / sqrt(128)
constexpr int   QSA_MAX_SPLITS    = 20;

static_assert(DN_K_HEADS == 16 && DN_V_HEADS == 32 && DN_QKV_DIM == 8192 && DN_VAL_DIM == 4096, "DeltaNet 16K/32V");
static_assert(QSA_Q_HEADS == 16 && QSA_KV_HEADS == 2 && QSA_GQA_RATIO == 8, "QSA 16Q/2KV GQA=8");

using Float8  = float __attribute__((ext_vector_type(8)));
using Half16  = _Float16 __attribute__((ext_vector_type(16)));
using Half8   = _Float16 __attribute__((ext_vector_type(8)));
using Half2   = _Float16 __attribute__((ext_vector_type(2)));
using Bf16_16 = short __attribute__((ext_vector_type(16)));

// Exact FP64 IMRoPE frequencies: 1e7^(-2*d/64) for d = 0..31 (< 1e-7 rad error past 262K ctx).
__device__ __constant__ double Q4M_IMROPE_FREQ_F64[32] = {
    1.00000000000000000e+00, 6.04296390238132784e-01, 3.65174127254837705e-01, 2.20673406908459039e-01,
    1.33352143216332402e-01, 8.05842187761481951e-02, 4.86967525165863109e-02, 2.94272717620928208e-02,
    1.77827941003892294e-02, 1.07460782832131757e-02, 6.49381631576211258e-03, 3.92418975848453596e-03,
    2.37137370566165543e-03, 1.43301257023696281e-03, 8.65964323360065355e-04, 5.23299114681494649e-04,
    3.16227766016837939e-04, 1.91095297497044068e-04, 1.15478198468945826e-04, 6.97830584859866467e-05,
    4.21696503428582257e-05, 2.54829674797934663e-05, 1.53992652605949203e-05, 9.30572040929699081e-06,
    5.62341325190349123e-06, 3.39820832894255890e-06, 2.05352502645714612e-06, 1.24093776075171955e-06,
    7.49894209332455851e-07, 4.53158363760081800e-07, 2.73841963426436120e-07, 1.65481709994318151e-07
};

// Verbatim IQ4_NL lookup table (ggml / src/quant.rs)
__device__ __constant__ int8_t Q4M_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct __attribute__((packed)) block_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

struct __attribute__((packed)) block_iq4_nl {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl must be 18 bytes");

struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

struct __attribute__((packed)) block_q5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
static_assert(sizeof(block_q5_1) == 24, "block_q5_1 must be 24 bytes");

struct __attribute__((packed)) block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

struct __attribute__((packed)) block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");

struct __attribute__((packed)) block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");

// Exact bit-for-bit match to `q8_1_group` in `kernels/qwen38_gemm.hip` & `kernels/qwen4_q8_moe.hip`:
// 128 elements = 4 sub-blocks of 32 int8s + 4 FP32 scales in 144 bytes (16B aligned).
struct alignas(16) q4m_q8_1_group {
    int32_t qs[32]; // sub-block s (0..3) occupies qs[s*8 .. s*8+7] (16B aligned)
    float   d[4];   // FP32 scale for sub-block s (0..3)
};
static_assert(sizeof(q4m_q8_1_group) == 144, "q4m_q8_1_group must be 144 bytes");

__device__ __forceinline__ void get_scale_min_k4_ops(
    int j, const uint8_t* __restrict__ q, uint8_t& d, uint8_t& m
) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

// Exact IEEE-754 RNE FP32 -> BF16 -> FP32 rounding (matches PyTorch .float().mean().to(torch.bfloat16)!)
__device__ __forceinline__ float f32_round_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    u = (u + rounding_bias) & 0xFFFF0000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<uint16_t>(u >> 16);
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

__device__ __forceinline__ Bf16_16 load_bf16_16_lds(const uint16_t* ptr) {
    Bf16_16 out;
    __builtin_memcpy(&out, ptr, 32);
    return out;
}

__device__ __forceinline__ uint16_t fp32_to_fp16(float f) {
    union { _Float16 f; uint16_t u; } u = { static_cast<_Float16>(f) };
    return u.u;
}

__device__ __forceinline__ _Float16 bits_to_f16(uint16_t bits) {
    union { uint16_t u; _Float16 f; } u = { bits };
    return u.f;
}

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

__device__ __forceinline__ Half2 fma_h2_ops(Half2 a, Half2 b, Half2 c) {
    return a * b + c;
}

__device__ __forceinline__ void unpack4_q_to_h4_ops(
    uint32_t qw, Half2 d_h, Half2 m_h, Half2& out01, Half2& out23
) {
    constexpr uint32_t FP16_1024_PACKED = 0x64006400u;
    const Half2 neg_1024 = Half2{ static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f) };
    const uint32_t p01 = __builtin_amdgcn_perm(FP16_1024_PACKED, qw, 0x05010500u);
    const uint32_t p23 = __builtin_amdgcn_perm(FP16_1024_PACKED, qw, 0x05030502u);
    Half2 h01, h23;
    __builtin_memcpy(&h01, &p01, 4);
    __builtin_memcpy(&h23, &p23, 4);
    out01 = fma_h2_ops(h01 + neg_1024, d_h, m_h);
    out23 = fma_h2_ops(h23 + neg_1024, d_h, m_h);
}

__device__ __forceinline__ void unpack4_i8_to_h4_ops(
    uint32_t qw, Half2 d_h, Half2& out01, Half2& out23
) {
    constexpr uint32_t FP16_1024_PACKED = 0x64006400u;
    const Half2 neg_1152 = Half2{ static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f) };
    const uint32_t uw = qw ^ 0x80808080u;
    const uint32_t p01 = __builtin_amdgcn_perm(FP16_1024_PACKED, uw, 0x05010500u);
    const uint32_t p23 = __builtin_amdgcn_perm(FP16_1024_PACKED, uw, 0x05030502u);
    Half2 h01, h23;
    __builtin_memcpy(&h01, &p01, 4);
    __builtin_memcpy(&h23, &p23, 4);
    out01 = (h01 + neg_1152) * d_h;
    out23 = (h23 + neg_1152) * d_h;
}

template <int WTYPE>
__device__ __forceinline__ void dequant_hc_up_16_to_lds(
    const uint8_t* __restrict__ rp,
    int kb,
    int half_t,
    _Float16* __restrict__ dst16
) {
    if constexpr (WTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const _Float16 d = bits_to_f16(uint16_t(dm));
        const _Float16 m = bits_to_f16(uint16_t(dm >> 16));
        const Half2 d_h = { d, d };
        const Half2 m_h = { m, m };
        const uint4 qs = *reinterpret_cast<const uint4*>(&blk->qs[0]);
        uint32_t q0, q1, q2, q3;
        if (half_t == 0) {
            q0 = qs.x & 0x0F0F0F0Fu; q1 = qs.y & 0x0F0F0F0Fu;
            q2 = qs.z & 0x0F0F0F0Fu; q3 = qs.w & 0x0F0F0F0Fu;
        } else {
            q0 = (qs.x >> 4) & 0x0F0F0F0Fu; q1 = (qs.y >> 4) & 0x0F0F0F0Fu;
            q2 = (qs.z >> 4) & 0x0F0F0F0Fu; q3 = (qs.w >> 4) & 0x0F0F0F0Fu;
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const _Float16 d = bits_to_f16(uint16_t(dm));
        const _Float16 m = bits_to_f16(uint16_t(dm >> 16));
        const Half2 d_h = { d, d };
        const Half2 m_h = { m, m };
        const uint32_t qh = blk->qh;
        const uint4 qs = *reinterpret_cast<const uint4*>(&blk->qs[0]);
        uint32_t q0, q1, q2, q3;
        if (half_t == 0) {
            q0 = (qs.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u);
            q1 = (qs.y & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u);
            q2 = (qs.z & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u);
            q3 = (qs.w & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u);
        } else {
            q0 = ((qs.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u);
            q1 = ((qs.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u);
            q2 = ((qs.z >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u);
            q3 = ((qs.w >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u);
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(rp) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float df = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float mf = -df * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
        const Half2 d_h = { static_cast<_Float16>(df), static_cast<_Float16>(df) };
        const Half2 m_h = { static_cast<_Float16>(mf), static_cast<_Float16>(mf) };
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        uint32_t q0, q1, q2, q3;
        if (half_t == 0) {
            q0 = qa.x & 0x0F0F0F0Fu; q1 = qa.y & 0x0F0F0F0Fu;
            q2 = qb.x & 0x0F0F0F0Fu; q3 = qb.y & 0x0F0F0F0Fu;
        } else {
            q0 = (qa.x >> 4) & 0x0F0F0F0Fu; q1 = (qa.y >> 4) & 0x0F0F0F0Fu;
            q2 = (qb.x >> 4) & 0x0F0F0F0Fu; q3 = (qb.y >> 4) & 0x0F0F0F0Fu;
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_ABYSS_Q5_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(rp) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float df = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float mf = -df * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
        const Half2 d_h = { static_cast<_Float16>(df), static_cast<_Float16>(df) };
        const Half2 m_h = { static_cast<_Float16>(mf), static_cast<_Float16>(mf) };
        const uint32_t qh = blk->qh[sb];
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        uint32_t q0, q1, q2, q3;
        if (half_t == 0) {
            q0 = (qa.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u);
            q1 = (qa.y & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u);
            q2 = (qb.x & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u);
            q3 = (qb.y & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u);
        } else {
            q0 = ((qa.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u);
            q1 = ((qa.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u);
            q2 = ((qb.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u);
            q3 = ((qb.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u);
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_Q5_1) {
        const auto* blk = reinterpret_cast<const block_q5_1*>(rp) + kb;
        uint16_t db, mb;
        __builtin_memcpy(&db, &blk->d, 2);
        __builtin_memcpy(&mb, &blk->m, 2);
        const _Float16 d = bits_to_f16(db);
        const _Float16 m = bits_to_f16(mb);
        const Half2 d_h = { d, d };
        const Half2 m_h = { m, m };
        uint32_t q[4], qh_raw;
        __builtin_memcpy(q, blk->qs, 16);
        __builtin_memcpy(&qh_raw, blk->qh, 4);
        const uint32_t qh_all = qh_raw >> (half_t * 16);
        auto expand_hb = [](uint32_t hb4) -> uint32_t {
            return ((hb4 & 1u) << 4) | ((hb4 & 2u) << 11) | ((hb4 & 4u) << 18) | ((hb4 & 8u) << 25);
        };
        const uint32_t hb0 = expand_hb((qh_all >>  0) & 0xFu);
        const uint32_t hb1 = expand_hb((qh_all >>  4) & 0xFu);
        const uint32_t hb2 = expand_hb((qh_all >>  8) & 0xFu);
        const uint32_t hb3 = expand_hb((qh_all >> 12) & 0xFu);
        uint32_t q0, q1, q2, q3;
        if (half_t) {
            q0 = ((q[0] >> 4) & 0x0F0F0F0Fu) | hb0; q1 = ((q[1] >> 4) & 0x0F0F0F0Fu) | hb1;
            q2 = ((q[2] >> 4) & 0x0F0F0F0Fu) | hb2; q3 = ((q[3] >> 4) & 0x0F0F0F0Fu) | hb3;
        } else {
            q0 = (q[0] & 0x0F0F0F0Fu) | hb0; q1 = (q[1] & 0x0F0F0F0Fu) | hb1;
            q2 = (q[2] & 0x0F0F0F0Fu) | hb2; q3 = (q[3] & 0x0F0F0F0Fu) | hb3;
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_Q4_K) {
        const auto* blk = reinterpret_cast<const block_q4_K*>(rp) + (kb >> 3);
        const int ib   = kb & 7;
        const int pair = ib >> 1;
        const int hi   = ib & 1;
        uint8_t sc, min_q;
        get_scale_min_k4_ops(ib, blk->scales, sc, min_q);
        uint16_t db, mb;
        __builtin_memcpy(&db, &blk->d, 2);
        __builtin_memcpy(&mb, &blk->dmin, 2);
        const _Float16 d = static_cast<_Float16>(fp16_to_f32(db) * float(sc));
        const _Float16 m = static_cast<_Float16>(-(fp16_to_f32(mb) * float(min_q)));
        const Half2 d_h = { d, d };
        const Half2 m_h = { m, m };
        uint32_t q[4];
        __builtin_memcpy(q, blk->qs + pair * 32 + half_t * 16, 16);
        uint32_t q0, q1, q2, q3;
        if (hi) {
            q0 = (q[0] >> 4) & 0x0F0F0F0Fu; q1 = (q[1] >> 4) & 0x0F0F0F0Fu;
            q2 = (q[2] >> 4) & 0x0F0F0F0Fu; q3 = (q[3] >> 4) & 0x0F0F0F0Fu;
        } else {
            q0 = q[0] & 0x0F0F0F0Fu; q1 = q[1] & 0x0F0F0F0Fu;
            q2 = q[2] & 0x0F0F0F0Fu; q3 = q[3] & 0x0F0F0F0Fu;
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_Q5_K) {
        const auto* blk = reinterpret_cast<const block_q5_K*>(rp) + (kb >> 3);
        const int ib   = kb & 7;
        const int pair = ib >> 1;
        const int hi   = ib & 1;
        uint8_t sc, min_q;
        get_scale_min_k4_ops(ib, blk->scales, sc, min_q);
        uint16_t db, mb;
        __builtin_memcpy(&db, &blk->d, 2);
        __builtin_memcpy(&mb, &blk->dmin, 2);
        const _Float16 d = static_cast<_Float16>(fp16_to_f32(db) * float(sc));
        const _Float16 m = static_cast<_Float16>(-(fp16_to_f32(mb) * float(min_q)));
        const Half2 d_h = { d, d };
        const Half2 m_h = { m, m };
        uint32_t q[4], hp[4];
        __builtin_memcpy(q,  blk->qs + pair * 32 + half_t * 16, 16);
        __builtin_memcpy(hp, blk->qh + half_t * 16, 16);
        const int bit_sh = pair * 2 + hi;
        uint32_t q0, q1, q2, q3;
        if (hi) {
            q0 = ((q[0] >> 4) & 0x0F0F0F0Fu) | (((hp[0] >> bit_sh) & 0x01010101u) << 4);
            q1 = ((q[1] >> 4) & 0x0F0F0F0Fu) | (((hp[1] >> bit_sh) & 0x01010101u) << 4);
            q2 = ((q[2] >> 4) & 0x0F0F0F0Fu) | (((hp[2] >> bit_sh) & 0x01010101u) << 4);
            q3 = ((q[3] >> 4) & 0x0F0F0F0Fu) | (((hp[3] >> bit_sh) & 0x01010101u) << 4);
        } else {
            q0 = (q[0] & 0x0F0F0F0Fu) | (((hp[0] >> bit_sh) & 0x01010101u) << 4);
            q1 = (q[1] & 0x0F0F0F0Fu) | (((hp[1] >> bit_sh) & 0x01010101u) << 4);
            q2 = (q[2] & 0x0F0F0F0Fu) | (((hp[2] >> bit_sh) & 0x01010101u) << 4);
            q3 = (q[3] & 0x0F0F0F0Fu) | (((hp[3] >> bit_sh) & 0x01010101u) << 4);
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_Q6_K) {
        const auto* blk = reinterpret_cast<const block_q6_K*>(rp) + (kb >> 3);
        const int ib     = kb & 7;
        const int half   = ib >> 2;
        const int sub    = ib & 3;
        const int qset   = sub & 1;
        const int hi_nib = sub >> 1;
        const int qh_sh  = sub * 2;
        uint16_t db;
        __builtin_memcpy(&db, &blk->d, 2);
        const float sc   = fp16_to_f32(db) * float(blk->scales[half * 8 + half_t + sub * 2]);
        const _Float16 sch = static_cast<_Float16>(sc);
        const _Float16 mh  = static_cast<_Float16>(-32.0f * sc);
        const Half2 d_h = { sch, sch };
        const Half2 m_h = { mh, mh };
        uint32_t ql[4], qh[4];
        __builtin_memcpy(ql, blk->ql + half * 64 + qset * 32 + half_t * 16, 16);
        __builtin_memcpy(qh, blk->qh + half * 32 + half_t * 16, 16);
        uint32_t q0, q1, q2, q3;
        if (hi_nib) {
            q0 = ((ql[0] >> 4) & 0x0F0F0F0Fu) | (((qh[0] >> qh_sh) & 0x03030303u) << 4);
            q1 = ((ql[1] >> 4) & 0x0F0F0F0Fu) | (((qh[1] >> qh_sh) & 0x03030303u) << 4);
            q2 = ((ql[2] >> 4) & 0x0F0F0F0Fu) | (((qh[2] >> qh_sh) & 0x03030303u) << 4);
            q3 = ((ql[3] >> 4) & 0x0F0F0F0Fu) | (((qh[3] >> qh_sh) & 0x03030303u) << 4);
        } else {
            q0 = (ql[0] & 0x0F0F0F0Fu) | (((qh[0] >> qh_sh) & 0x03030303u) << 4);
            q1 = (ql[1] & 0x0F0F0F0Fu) | (((qh[1] >> qh_sh) & 0x03030303u) << 4);
            q2 = (ql[2] & 0x0F0F0F0Fu) | (((qh[2] >> qh_sh) & 0x03030303u) << 4);
            q3 = (ql[3] & 0x0F0F0F0Fu) | (((qh[3] >> qh_sh) & 0x03030303u) << 4);
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_Q8_0) {
        const auto* blk = reinterpret_cast<const block_q8_0*>(rp) + kb;
        uint16_t dh;
        __builtin_memcpy(&dh, &blk->d, 2);
        const _Float16 d = bits_to_f16(dh);
        const Half2 d_h = { d, d };
        uint4 rq;
        __builtin_memcpy(&rq, blk->qs + half_t * 16, 16);
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_i8_to_h4_ops(rq.x, d_h, h0, h1);
        unpack4_i8_to_h4_ops(rq.y, d_h, h2, h3);
        unpack4_i8_to_h4_ops(rq.z, d_h, h4, h5);
        unpack4_i8_to_h4_ops(rq.w, d_h, h6, h7);
        *reinterpret_cast<Half8*>(dst16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_F16) {
        const auto* hp = reinterpret_cast<const _Float16*>(rp) + kb * 32 + half_t * 16;
        *reinterpret_cast<Half8*>(dst16 + 0) = *reinterpret_cast<const Half8*>(hp + 0);
        *reinterpret_cast<Half8*>(dst16 + 8) = *reinterpret_cast<const Half8*>(hp + 8);
    } else { // BF16
        const auto* bp = reinterpret_cast<const uint16_t*>(rp) + kb * 32 + half_t * 16;
        const uint4 r0 = *reinterpret_cast<const uint4*>(bp + 0);
        const uint4 r1 = *reinterpret_cast<const uint4*>(bp + 8);
        *reinterpret_cast<Half8*>(dst16 + 0) = Half8{
            static_cast<_Float16>(bf16_to_f32(uint16_t(r0.x))), static_cast<_Float16>(bf16_to_f32(uint16_t(r0.x >> 16))),
            static_cast<_Float16>(bf16_to_f32(uint16_t(r0.y))), static_cast<_Float16>(bf16_to_f32(uint16_t(r0.y >> 16))),
            static_cast<_Float16>(bf16_to_f32(uint16_t(r0.z))), static_cast<_Float16>(bf16_to_f32(uint16_t(r0.z >> 16))),
            static_cast<_Float16>(bf16_to_f32(uint16_t(r0.w))), static_cast<_Float16>(bf16_to_f32(uint16_t(r0.w >> 16)))
        };
        *reinterpret_cast<Half8*>(dst16 + 8) = Half8{
            static_cast<_Float16>(bf16_to_f32(uint16_t(r1.x))), static_cast<_Float16>(bf16_to_f32(uint16_t(r1.x >> 16))),
            static_cast<_Float16>(bf16_to_f32(uint16_t(r1.y))), static_cast<_Float16>(bf16_to_f32(uint16_t(r1.y >> 16))),
            static_cast<_Float16>(bf16_to_f32(uint16_t(r1.z))), static_cast<_Float16>(bf16_to_f32(uint16_t(r1.z >> 16))),
            static_cast<_Float16>(bf16_to_f32(uint16_t(r1.w))), static_cast<_Float16>(bf16_to_f32(uint16_t(r1.w >> 16)))
        };
    }
}

template <int WTYPE>
__device__ __forceinline__ void dequant_hc_32_to_lds(
    const uint8_t* __restrict__ rp,
    int kb,
    _Float16* __restrict__ dst32
) {
    if constexpr (WTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const _Float16 d = bits_to_f16(uint16_t(dm));
        const _Float16 m = bits_to_f16(uint16_t(dm >> 16));
        const Half2 d_h = { d, d };
        const Half2 m_h = { m, m };
        const uint4 qs = *reinterpret_cast<const uint4*>(&blk->qs[0]);
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops(qs.x & 0x0F0F0F0Fu, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(qs.y & 0x0F0F0F0Fu, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(qs.z & 0x0F0F0F0Fu, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(qs.w & 0x0F0F0F0Fu, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst32 +  0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst32 +  8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
        unpack4_q_to_h4_ops((qs.x >> 4) & 0x0F0F0F0Fu, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops((qs.y >> 4) & 0x0F0F0F0Fu, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops((qs.z >> 4) & 0x0F0F0F0Fu, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops((qs.w >> 4) & 0x0F0F0F0Fu, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst32 + 16) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst32 + 24) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const _Float16 d = bits_to_f16(uint16_t(dm));
        const _Float16 m = bits_to_f16(uint16_t(dm >> 16));
        const Half2 d_h = { d, d };
        const Half2 m_h = { m, m };
        const uint32_t qh = blk->qh;
        const uint4 qs = *reinterpret_cast<const uint4*>(&blk->qs[0]);
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops((qs.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u), d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops((qs.y & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u), d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops((qs.z & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u), d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops((qs.w & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u), d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst32 +  0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst32 +  8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
        unpack4_q_to_h4_ops(((qs.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u), d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(((qs.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u), d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(((qs.z >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u), d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(((qs.w >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u), d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst32 + 16) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst32 + 24) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(rp) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float df = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float mf = -df * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
        const Half2 d_h = { static_cast<_Float16>(df), static_cast<_Float16>(df) };
        const Half2 m_h = { static_cast<_Float16>(mf), static_cast<_Float16>(mf) };
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops(qa.x & 0x0F0F0F0Fu, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(qa.y & 0x0F0F0F0Fu, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(qb.x & 0x0F0F0F0Fu, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(qb.y & 0x0F0F0F0Fu, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst32 +  0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst32 +  8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
        unpack4_q_to_h4_ops((qa.x >> 4) & 0x0F0F0F0Fu, d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops((qa.y >> 4) & 0x0F0F0F0Fu, d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops((qb.x >> 4) & 0x0F0F0F0Fu, d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops((qb.y >> 4) & 0x0F0F0F0Fu, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst32 + 16) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst32 + 24) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_ABYSS_Q5_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(rp) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float df = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float mf = -df * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
        const Half2 d_h = { static_cast<_Float16>(df), static_cast<_Float16>(df) };
        const Half2 m_h = { static_cast<_Float16>(mf), static_cast<_Float16>(mf) };
        const uint32_t qh = blk->qh[sb];
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_ops((qa.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u), d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops((qa.y & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u), d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops((qb.x & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u), d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops((qb.y & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u), d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst32 +  0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst32 +  8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
        unpack4_q_to_h4_ops(((qa.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u), d_h, m_h, h0, h1);
        unpack4_q_to_h4_ops(((qa.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u), d_h, m_h, h2, h3);
        unpack4_q_to_h4_ops(((qb.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u), d_h, m_h, h4, h5);
        unpack4_q_to_h4_ops(((qb.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u), d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst32 + 16) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst32 + 24) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (WTYPE == QWEN4_TYPE_Q8_0) {
        const auto* blk = reinterpret_cast<const block_q8_0*>(rp) + kb;
        uint16_t dh;
        __builtin_memcpy(&dh, &blk->d, 2);
        const _Float16 d = bits_to_f16(dh);
        const Half2 d_h = { d, d };
        uint4 qa, qb;
        __builtin_memcpy(&qa, blk->qs +  0, 16);
        __builtin_memcpy(&qb, blk->qs + 16, 16);
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_i8_to_h4_ops(qa.x, d_h, h0, h1);
        unpack4_i8_to_h4_ops(qa.y, d_h, h2, h3);
        unpack4_i8_to_h4_ops(qa.z, d_h, h4, h5);
        unpack4_i8_to_h4_ops(qa.w, d_h, h6, h7);
        *reinterpret_cast<Half8*>(dst32 +  0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst32 +  8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
        unpack4_i8_to_h4_ops(qb.x, d_h, h0, h1);
        unpack4_i8_to_h4_ops(qb.y, d_h, h2, h3);
        unpack4_i8_to_h4_ops(qb.z, d_h, h4, h5);
        unpack4_i8_to_h4_ops(qb.w, d_h, h6, h7);
        *reinterpret_cast<Half8*>(dst32 + 16) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst32 + 24) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else {
        dequant_hc_up_16_to_lds<WTYPE>(rp, kb, 0, dst32 +  0);
        dequant_hc_up_16_to_lds<WTYPE>(rp, kb, 1, dst32 + 16);
    }
}

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma clang fp reassociate(off)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, WAVE_SIZE);
    }
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, WAVE_SIZE));
    }
    return v;
}

__device__ __forceinline__ float halfwave16_max(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, WAVE_SIZE));
    }
    return v;
}

__device__ __forceinline__ float halfwave16_sum(float v) {
    #pragma clang fp reassociate(off)
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, WAVE_SIZE);
    }
    return v;
}

__device__ __forceinline__ float k8_sum(float v) {
    #pragma clang fp reassociate(off)
    v += __shfl_xor(v, 4, WAVE_SIZE);
    v += __shfl_xor(v, 8, WAVE_SIZE);
    v += __shfl_xor(v, 16, WAVE_SIZE);
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ int32_t dot4_i8(uint32_t w, uint32_t x, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w), true, static_cast<int32_t>(x), acc, false);
}

__device__ __forceinline__ float qw8_sum(float v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 8);
    }
    return v;
}

// Quantize 32 consecutive elements held across a Wave32 into either:
//   - QWEN4M_Q8_FMT_GROUP128 (144 B / 128 elems `q4m_q8_1_group`, zero .s sum!)
//   - QWEN4M_Q8_FMT_FAST32   ( 40 B /  32 elems `qwen4_block_q8_1_t`)
__device__ __forceinline__ void store_wave32_q8_out(
    void* __restrict__ q8_out,
    int q8_out_fmt,
    size_t row_idx,
    int blk,
    int K,
    int lane,
    float val
) {
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
    const float dx   = amax * (1.0f / 127.0f);
    const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t qi = max(-127, min(127, __float2int_rn(val * invd)));

    if (q8_out_fmt == QWEN4M_Q8_FMT_GROUP128) {
        const size_t row_groups = size_t((K + 127) >> 7);
        q4m_q8_1_group& dst = static_cast<q4m_q8_1_group*>(q8_out)[row_idx * row_groups + (blk >> 2)];
        const int sb = blk & 3;
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
        const uint32_t b1 = __shfl_down(b0, 1, WAVE_SIZE);
        const uint32_t b2 = __shfl_down(b0, 2, WAVE_SIZE);
        const uint32_t b3 = __shfl_down(b0, 3, WAVE_SIZE);
        const int32_t pk  = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        if ((lane & 3) == 0) {
            dst.qs[sb * 8 + (lane >> 2)] = pk;
        }
        if (lane == 0) {
            dst.d[sb] = dx;
        }
        if (blk == (K >> 5) - 1 && sb < 3) {
            for (int pad_s = sb + 1; pad_s < 4; ++pad_s) {
                if ((lane & 3) == 0) dst.qs[pad_s * 8 + (lane >> 2)] = 0;
                if (lane == 0) dst.d[pad_s] = 0.0f;
            }
        }
    } else {
        const float sx = dx * wave32_sum(static_cast<float>(qi));
        qwen4_block_q8_1_t& dst = static_cast<qwen4_block_q8_1_t*>(q8_out)[row_idx * size_t(K >> 5) + blk];
        dst.qs[lane] = static_cast<int8_t>(qi);
        if (lane == 0) { dst.d = dx; dst.s = sx; }
    }
}

__device__ __forceinline__ float4 unpack_i8x4_f32(uint32_t v) {
    return make_float4(
        static_cast<float>(static_cast<int32_t>(v << 24) >> 24),
        static_cast<float>(static_cast<int32_t>(v << 16) >> 24),
        static_cast<float>(static_cast<int32_t>(v <<  8) >> 24),
        static_cast<float>(static_cast<int32_t>(v)       >> 24)
    );
}

struct OpsSub32W {
    uint4 qlo;
    uint4 qhi;
    float d;
    float m;
};

template <int QTYPE>
__device__ __forceinline__ OpsSub32W load_ops_sub32(const uint8_t* __restrict__ rp, int kb) {
    OpsSub32W w;
    if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(rp) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float d = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        w.d = d;
        w.m = -d * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        w.qlo = make_uint4(qa.x & 0x0F0F0F0Fu, qa.y & 0x0F0F0F0Fu, qb.x & 0x0F0F0F0Fu, qb.y & 0x0F0F0F0Fu);
        w.qhi = make_uint4((qa.x >> 4) & 0x0F0F0F0Fu, (qa.y >> 4) & 0x0F0F0F0Fu, (qb.x >> 4) & 0x0F0F0F0Fu, (qb.y >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q5_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(rp) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float d = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        w.d = d;
        w.m = -d * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
        const uint32_t qh = blk->qh[sb];
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        w.qlo = make_uint4(
            (qa.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u),
            (qa.y & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u),
            (qb.x & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u),
            (qb.y & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u));
        w.qhi = make_uint4(
            ((qa.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u),
            ((qa.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u),
            ((qb.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u),
            ((qb.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u));
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        w.d = fp16_to_f32(uint16_t(dm));
        w.m = fp16_to_f32(uint16_t(dm >> 16));
        const uint32_t q0 = blk->qs[0], q1 = blk->qs[1], q2 = blk->qs[2], q3 = blk->qs[3];
        w.qlo = make_uint4(q0 & 0x0F0F0F0Fu, q1 & 0x0F0F0F0Fu, q2 & 0x0F0F0F0Fu, q3 & 0x0F0F0F0Fu);
        w.qhi = make_uint4((q0 >> 4) & 0x0F0F0F0Fu, (q1 >> 4) & 0x0F0F0F0Fu, (q2 >> 4) & 0x0F0F0F0Fu, (q3 >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const uint32_t qh = blk->qh;
        w.d = fp16_to_f32(uint16_t(dm));
        w.m = fp16_to_f32(uint16_t(dm >> 16));
        const uint32_t q0 = blk->qs[0], q1 = blk->qs[1], q2 = blk->qs[2], q3 = blk->qs[3];
        w.qlo = make_uint4(
            (q0 & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u),
            (q1 & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u),
            (q2 & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u),
            (q3 & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u));
        w.qhi = make_uint4(
            ((q0 >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u),
            ((q1 >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u),
            ((q2 >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u),
            ((q3 >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u));
    } else { // QWEN4_TYPE_Q8_0 (34B packed: FP16 d + 32 int8 qs, zero offset m=0)
        const auto* blk = reinterpret_cast<const block_q8_0*>(rp) + kb;
        uint16_t dh;
        __builtin_memcpy(&dh, &blk->d, 2);
        w.d = fp16_to_f32(dh);
        w.m = 0.0f;
        __builtin_memcpy(&w.qlo, blk->qs,      16);
        __builtin_memcpy(&w.qhi, blk->qs + 16, 16);
    }
    return w;
}

template <int QTYPE>
__device__ __forceinline__ float dot_ops_sub32(const OpsSub32W& w, uint4 xlo, uint4 xhi, float2 xds, float acc) {
    int32_t id = dot4_i8(w.qlo.x, xlo.x, 0);
    id         = dot4_i8(w.qlo.y, xlo.y, id);
    id         = dot4_i8(w.qlo.z, xlo.z, id);
    id         = dot4_i8(w.qlo.w, xlo.w, id);
    id         = dot4_i8(w.qhi.x, xhi.x, id);
    id         = dot4_i8(w.qhi.y, xhi.y, id);
    id         = dot4_i8(w.qhi.z, xhi.z, id);
    id         = dot4_i8(w.qhi.w, xhi.w, id);
    if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
        return fmaf(w.d * xds.x, static_cast<float>(id), acc);
    } else {
        return fmaf(w.d * xds.x, static_cast<float>(id), fmaf(w.m, xds.y, acc));
    }
}

__device__ __forceinline__ float dot_q8_0_block_f32(
    const block_q8_0* __restrict__ blk,
    const float* __restrict__ x32
) {
    uint16_t dh;
    __builtin_memcpy(&dh, &blk->d, 2);
    const float d = fp16_to_f32(dh);
    uint4 q0, q1;
    __builtin_memcpy(&q0, blk->qs, 16);
    __builtin_memcpy(&q1, blk->qs + 16, 16);
    const float4* xf = reinterpret_cast<const float4*>(x32);
    float acc = 0.0f;
    { const float4 w = unpack_i8x4_f32(q0.x), x = xf[0]; acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc)))); }
    { const float4 w = unpack_i8x4_f32(q0.y), x = xf[1]; acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc)))); }
    { const float4 w = unpack_i8x4_f32(q0.z), x = xf[2]; acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc)))); }
    { const float4 w = unpack_i8x4_f32(q0.w), x = xf[3]; acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc)))); }
    { const float4 w = unpack_i8x4_f32(q1.x), x = xf[4]; acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc)))); }
    { const float4 w = unpack_i8x4_f32(q1.y), x = xf[5]; acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc)))); }
    { const float4 w = unpack_i8x4_f32(q1.z), x = xf[6]; acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc)))); }
    { const float4 w = unpack_i8x4_f32(q1.w), x = xf[7]; acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc)))); }
    return d * acc;
}

__device__ __forceinline__ float dot_bf16_32_f32(
    const uint16_t* __restrict__ bp,
    const float* __restrict__ x32
) {
    const uint4* w4 = reinterpret_cast<const uint4*>(bp);
    const float4* xf = reinterpret_cast<const float4*>(x32);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 r = w4[i];
        const float4 xa = xf[i * 2 + 0];
        const float4 xb = xf[i * 2 + 1];
        acc = fmaf(bf16_to_f32(uint16_t(r.x)),       xa.x,
              fmaf(bf16_to_f32(uint16_t(r.x >> 16)), xa.y,
              fmaf(bf16_to_f32(uint16_t(r.y)),       xa.z,
              fmaf(bf16_to_f32(uint16_t(r.y >> 16)), xa.w, acc))));
        acc = fmaf(bf16_to_f32(uint16_t(r.z)),       xb.x,
              fmaf(bf16_to_f32(uint16_t(r.z >> 16)), xb.y,
              fmaf(bf16_to_f32(uint16_t(r.w)),       xb.z,
              fmaf(bf16_to_f32(uint16_t(r.w >> 16)), xb.w, acc))));
    }
    return acc;
}

__device__ __forceinline__ int select_imrope_axis(int pair_idx) {
    // sections = [11, 11, 10, 0], is_imrope = true
    if (pair_idx < 33 && (pair_idx % 3) == 1) return 1;
    if (pair_idx < 30 && (pair_idx % 3) == 2) return 2;
    if (pair_idx < 33 && (pair_idx % 3) == 0) return 0;
    return 3;
}

__device__ __forceinline__ void imrope_sincos_f64(double p, int pair_idx, float& s, float& c) {
    constexpr double TWO_PI     = 6.283185307179586476925286766559;
    constexpr double INV_TWO_PI = 0.15915494309189533576888376337251;
    const double raw = p * Q4M_IMROPE_FREQ_F64[pair_idx];
    const double red = raw - floor(raw * INV_TWO_PI) * TWO_PI;
    sincosf(float(red), &s, &c);
}

// ============================================================================
// 1. 4-Stream Hyper-Connection Kernels (hc=4, n_embd=2048, hc_lr=256)
// ============================================================================
__global__ __launch_bounds__(256)
void k_hc_init_from_embd(
    const float* __restrict__ embd,
    float* __restrict__ res_hc,
    int M,
    int hc,
    int n_embd
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || d >= n_embd) return;
    const float v = embd[size_t(m) * n_embd + d];
    float* dst = res_hc + size_t(m) * hc * n_embd;
    for (int c = 0; c < hc; ++c) {
        dst[size_t(c) * n_embd + d] = v;
    }
}

__global__ __launch_bounds__(256)
void k_hc_mean_streams(
    const float* __restrict__ res_hc,
    float* __restrict__ out_mean,
    int M,
    int hc,
    int n_embd
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || d >= n_embd) return;
    const float* src = res_hc + size_t(m) * hc * n_embd;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        sum += src[size_t(c) * n_embd + d];
    }
    out_mean[size_t(m) * n_embd + d] = sum * (1.0f / float(hc));
}

__global__ __launch_bounds__(256)
void k_hc_grouped_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w_norm,
    float* __restrict__ xn,
    int hc,
    int n_embd,
    float eps
) {
    const int m    = blockIdx.x;
    const int c    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* x_row = x + (size_t(m) * hc + c) * n_embd;
    const float* w_row = w_norm + size_t(c) * n_embd;
    float* o_row       = xn + (size_t(m) * hc + c) * n_embd;

    __shared__ float s_red[8];

    if (n_embd == 2048) {
        float xv[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const float v = x_row[it * 256 + tid];
            xv[it] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = wave32_sum(sum_sq);
        if (lane == 0) s_red[wave] = sum_sq;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int d = it * 256 + tid;
            o_row[d] = xv[it] * inv_rms * w_row[d];
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float v = x_row[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = wave32_sum(sum_sq);
    if (lane == 0) s_red[wave] = sum_sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / float(n_embd) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    for (int d = tid; d < n_embd; d += 256) {
        o_row[d] = x_row[d] * inv_rms * w_row[d];
    }
}

__global__ __launch_bounds__(256)
void k_hc_grouped_rmsnorm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ w_norm,
    float* __restrict__ xn,
    qwen4_block_q8_1_t* __restrict__ xn_q8_1,
    float* __restrict__ lo_zero_opt,
    int hc,
    int n_embd,
    int hc_lr,
    float eps
) {
    const int m    = blockIdx.x;
    const int c    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (c == 0 && lo_zero_opt != nullptr) {
        float* lo_m = lo_zero_opt + size_t(m) * hc_lr;
        for (int i = tid; i < hc_lr; i += 256) lo_m[i] = 0.0f;
    }

    const size_t mc = size_t(m) * hc + c;
    const float* x_row = x + mc * n_embd;
    const float* w_row = w_norm + size_t(c) * n_embd;
    float* o_row       = xn + mc * n_embd;

    __shared__ float s_red[8];
    const int n_blks_c = n_embd >> 5;
    qwen4_block_q8_1_t* q_row = xn_q8_1 + mc * n_blks_c;

    if (n_embd == 2048) {
        float xv[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const float v = x_row[it * 256 + tid];
            xv[it] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = wave32_sum(sum_sq);
        if (lane == 0) s_red[wave] = sum_sq;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];

        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int d = it * 256 + tid;
            const float val = xv[it] * inv_rms * w_row[d];
            o_row[d] = val;

            float amax = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
            const float dx   = amax * (1.0f / 127.0f);
            const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(val * invd))));
            const float sx   = dx * wave32_sum(static_cast<float>(qi));
            qwen4_block_q8_1_t& dst = q_row[it * 8 + wave];
            dst.qs[lane] = static_cast<int8_t>(qi);
            if (lane == 0) { dst.d = dx; dst.s = sx; }
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float v = x_row[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = wave32_sum(sum_sq);
    if (lane == 0) s_red[wave] = sum_sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / float(n_embd) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    for (int d0 = 0; d0 < n_embd; d0 += 256) {
        const int blk = (d0 >> 5) + wave;
        if (blk < n_blks_c) {
            const int d = d0 + tid;
            const float val = x_row[d] * inv_rms * w_row[d];
            o_row[d] = val;

            float amax = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
            const float dx   = amax * (1.0f / 127.0f);
            const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(val * invd))));
            const float sx   = dx * wave32_sum(static_cast<float>(qi));
            qwen4_block_q8_1_t& dst = q_row[blk];
            dst.qs[lane] = static_cast<int8_t>(qi);
            if (lane == 0) { dst.d = dx; dst.s = sx; }
        }
    }
}

__global__ __launch_bounds__(256)
void k_hc_inject_fused(
    const void* __restrict__ w_inject,
    int inject_type,
    const float* __restrict__ xn,
    float* __restrict__ inject_w_out,
    int hc,
    int hc_dim
) {
    const int out_c = blockIdx.x;
    const int m     = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;

    const float* x_row = xn + size_t(m) * hc_dim;
    float dot = 0.0f;

    if (inject_type == QWEN4_TYPE_F32) {
        const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(w_inject) + size_t(out_c) * hc_dim);
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const int n4 = hc_dim >> 2;
        for (int i = tid; i < n4; i += 256) {
            const float4 wv = w4[i];
            const float4 xv = x4[i];
            dot = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot))));
        }
    } else if (inject_type == QWEN4_TYPE_F16) {
        const uint2* w2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(w_inject) + size_t(out_c) * hc_dim);
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const int n4 = hc_dim >> 2;
        for (int i = tid; i < n4; i += 256) {
            const uint2 raw = w2[i];
            const float4 xv = x4[i];
            dot = fmaf(fp16_to_f32(uint16_t(raw.x)),       xv.x,
                  fmaf(fp16_to_f32(uint16_t(raw.x >> 16)), xv.y,
                  fmaf(fp16_to_f32(uint16_t(raw.y)),       xv.z,
                  fmaf(fp16_to_f32(uint16_t(raw.y >> 16)), xv.w, dot))));
        }
    } else if (inject_type == QWEN4_TYPE_Q8_0) {
        const int n_blks = hc_dim >> 5;
        const auto* blks = reinterpret_cast<const block_q8_0*>(
            static_cast<const uint8_t*>(w_inject) + size_t(out_c) * size_t(n_blks) * sizeof(block_q8_0));
        for (int b = tid; b < n_blks; b += 256) {
            dot += dot_q8_0_block_f32(&blks[b], x_row + b * 32);
        }
    } else { // BF16
        const uint2* w2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(w_inject) + size_t(out_c) * hc_dim);
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const int n4 = hc_dim >> 2;
        for (int i = tid; i < n4; i += 256) {
            const uint2 raw = w2[i];
            const float4 xv = x4[i];
            dot = fmaf(bf16_to_f32(uint16_t(raw.x)),       xv.x,
                  fmaf(bf16_to_f32(uint16_t(raw.x >> 16)), xv.y,
                  fmaf(bf16_to_f32(uint16_t(raw.y)),       xv.z,
                  fmaf(bf16_to_f32(uint16_t(raw.y >> 16)), xv.w, dot))));
        }
    }

    dot = wave32_sum(dot);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wave] = dot;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) {
            inject_w_out[size_t(m) * hc + out_c] = 2.0f * sigmoid_f32(tot * (1.0f / float(hc)));
        }
    }
}

__global__ __launch_bounds__(256)
void k_scale_silu_inplace(float* __restrict__ data, int total, float scale) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        data[i] = silu_f32(data[i] * scale);
    }
}

__global__ __launch_bounds__(256)
void k_scale_silu_to_q8_1_inplace(float* __restrict__ data, int total, float scale) {
    __shared__ float s_lo[4096];
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < total; i += 256) {
        s_lo[i] = silu_f32(data[i] * scale);
    }
    __syncthreads();

    auto* dst_q8 = reinterpret_cast<qwen4_block_q8_1_t*>(data);
    const int n_blks = total >> 5;
    for (int blk = wave; blk < n_blks; blk += 8) {
        const float val = s_lo[blk * 32 + lane];
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
        const float dx   = amax * (1.0f / 127.0f);
        const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(val * invd))));
        const float sx   = dx * wave32_sum(static_cast<float>(qi));
        qwen4_block_q8_1_t& dst = dst_q8[blk];
        dst.qs[lane] = static_cast<int8_t>(qi);
        if (lane == 0) { dst.d = dx; dst.s = sx; }
    }
}

__global__ __launch_bounds__(256)
void k_inject_2sigmoid_inplace(float* __restrict__ data, int total, float inv_hc) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        data[i] = 2.0f * sigmoid_f32(data[i] * inv_hc);
    }
}

static inline bool ops_type_supports_q8_1(int wtype) {
    if (qwen4_native_type_is_supported(wtype)) return true;
    switch (wtype) {
        case QWEN4_TYPE_Q8_0:
        case QWEN4_TYPE_Q4_0:
        case QWEN4_TYPE_Q5_0:
        case QWEN4_TYPE_Q5_1:
        case QWEN4_TYPE_Q4_K:
        case QWEN4_TYPE_Q5_K:
        case QWEN4_TYPE_IQ4_NL:
        case QWEN4_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static inline int ops_gemm_f32(
    const void* w, int weight_type, const float* x, float* out,
    int M, int N, int K, int add_residual, qwen4m_stream_t stream
) {
    if (qwen4_native_type_is_supported(weight_type)) {
        return qwen4_native_gemm_f32(w, weight_type, x, out, M, N, K, add_residual, stream);
    }
    return qwen4_gemm_f32(w, weight_type, x, out, M, N, K, add_residual, stream);
}

static inline int ops_gemm_q8_1(
    const void* w, int weight_type, const void* x_q8_1, float* out,
    int M, int N, int K, int add_residual, qwen4m_stream_t stream
) {
    if (qwen4_native_type_is_supported(weight_type)) {
        return qwen4_native_gemm_q8_1(w, weight_type, x_q8_1, out, M, N, K, add_residual, stream);
    }
    return qwen4_gemm_q8_1(w, weight_type, x_q8_1, out, M, N, K, add_residual, stream);
}

__global__ __launch_bounds__(256)
void k_hc_gate_collapse(
    const float* __restrict__ xn,
    const float* __restrict__ gate_raw,
    float* __restrict__ mixed_out,
    int M,
    int hc,
    int n_embd
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || d >= n_embd) return;

    const float* xn_m = xn + size_t(m) * hc * n_embd;
    const float* gr_m = gate_raw + size_t(m) * hc * n_embd;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t off = size_t(c) * n_embd + d;
        sum = fmaf(xn_m[off], sigmoid_f32(gr_m[off]), sum);
    }
    mixed_out[size_t(m) * n_embd + d] = sum * (1.0f / float(hc));
}

__global__ __launch_bounds__(256)
void k_hc_gate_collapse_q8_1(
    const float* __restrict__ xn,
    const float* __restrict__ gate_raw,
    float* __restrict__ mixed_out,
    void* __restrict__ mixed_q8_out,
    int q8_out_fmt,
    int M,
    int hc,
    int n_embd
) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk  = blockIdx.x * 8 + wave;
    const int d    = blk * 32 + lane;
    const int m    = blockIdx.y;
    const int n_blks_row = n_embd >> 5;
    if (m >= M || blk >= n_blks_row) return;

    const float* xn_m = xn + size_t(m) * hc * n_embd;
    const float* gr_m = gate_raw + size_t(m) * hc * n_embd;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t off = size_t(c) * n_embd + d;
        sum = fmaf(xn_m[off], sigmoid_f32(gr_m[off]), sum);
    }
    const float val = sum * (1.0f / float(hc));
    mixed_out[size_t(m) * n_embd + d] = val;
    if (mixed_q8_out != nullptr) {
        store_wave32_q8_out(mixed_q8_out, q8_out_fmt, size_t(m), blk, n_embd, lane, val);
    }
}

// ============================================================================
// Ultra-Fused 3-Launch Coalesced HC Mix (Q8_0 q8_1_group + 102..105 + BF16, hc=4, M<=8)
// ============================================================================

// Launch 1A: Single-pass register-cached n_embd=2048 RMSNorm (8 floats/thread!) + optional Q8_1
// (GROUP128 `q4m_q8_1_group` for flagship Q8_0 path, OR FAST32 `qwen4_block_q8_1_t` for 102..105)
// When prev_block_out_opt != NULL && prev_inject_w_opt != NULL, fuses the previous block's
// `res_hc[m, c, d] = fmaf(prev_block_out[m, d], prev_inject_w[m, c], res_hc[m, c, d])`
// in-place in registers with ZERO extra kernel launch and ZERO extra res_hc read!
__global__ __launch_bounds__(256)
void k_hc_ultra_norm_q8(
    float* __restrict__ res_hc,
    const float* __restrict__ prev_block_out_opt,
    const float* __restrict__ prev_inject_w_opt,
    const float* __restrict__ w_norm,
    float* __restrict__ xn,
    void* __restrict__ xn_q8_opt,
    int xn_q8_fmt,
    int hc,
    int n_embd,
    float eps
) {
    const int c    = blockIdx.x;
    const int m    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t mc = size_t(m) * hc + c;
    float* x_row       = res_hc + mc * n_embd;
    const float* w_row = w_norm + size_t(c) * n_embd;
    float* o_row       = xn + mc * n_embd;
    const int n_blks_c = n_embd >> 5;
    const int hc_dim   = hc * n_embd;
    const int blk_base = c * n_blks_c;

    const bool do_comb = (prev_block_out_opt != nullptr && prev_inject_w_opt != nullptr);
    const float* b_row = do_comb ? (prev_block_out_opt + size_t(m) * n_embd) : nullptr;
    const float  inj_w = do_comb ? prev_inject_w_opt[mc] : 0.0f;

    __shared__ float s_red[8];

    if (n_embd == 2048) {
        // Keep all 8 floats/thread in registers -> single pass over res_hc!
        float xv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int d = it * 256 + tid;
            float v = x_row[d];
            if (do_comb) {
                v = fmaf(b_row[d], inj_w, v);
                x_row[d] = v;
            }
            xv[it] = v;
            sq = fmaf(v, v, sq);
        }
        sq = wave32_sum(sq);
        if (lane == 0) s_red[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];

        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int d     = it * 256 + tid;
            const float val = xv[it] * inv_rms * w_row[d];
            o_row[d] = val;
            if (xn_q8_opt != nullptr) {
                store_wave32_q8_out(xn_q8_opt, xn_q8_fmt, size_t(m), blk_base + it * 8 + wave, hc_dim, lane, val);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        float v = x_row[d];
        if (do_comb) {
            v = fmaf(b_row[d], inj_w, v);
            x_row[d] = v;
        }
        sq = fmaf(v, v, sq);
    }
    sq = wave32_sum(sq);
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / float(n_embd) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    for (int d0 = 0; d0 < n_embd; d0 += 256) {
        const int blk = (d0 >> 5) + wave;
        if (blk < n_blks_c) {
            const int d = d0 + tid;
            const float val = x_row[d] * inv_rms * w_row[d];
            o_row[d] = val;
            if (xn_q8_opt != nullptr) {
                store_wave32_q8_out(xn_q8_opt, xn_q8_fmt, size_t(m), blk_base + blk, hc_dim, lane, val);
            }
        }
    }
}

template <int M_MAX>
__device__ __forceinline__ void hc_splitk_inject_branch(
    const void* __restrict__ w_inject,
    int inject_type,
    const float* __restrict__ xn,
    const q4m_q8_1_group* __restrict__ xq_grp_opt,
    const qwen4_block_q8_1_t* __restrict__ xq_fast_opt,
    float* __restrict__ inj_part_out,
    int M,
    int hc,
    int hc_dim,
    int sk,
    int split_k
) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int oc   = wave & 3;
    const int sub  = wave >> 2;

    __shared__ float s_inj[M_MAX][4][2];

    const int n4    = hc_dim >> 2;
    const int i_beg = (sk * n4) / split_k;
    const int i_end = ((sk + 1) * n4) / split_k;

    float acc[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) acc[t] = 0.0f;

    if (oc < hc) {
        if (inject_type == QWEN4_TYPE_Q8_0) {
            const int n_blks = hc_dim >> 5;
            const int b_beg  = (sk * n_blks) / split_k;
            const int b_end  = ((sk + 1) * n_blks) / split_k;
            const auto* wp   = static_cast<const uint8_t*>(w_inject) + size_t(oc) * size_t(n_blks) * sizeof(block_q8_0);
            if (xq_grp_opt != nullptr) {
                const int row_groups = (hc_dim + 127) >> 7;
                for (int kb = b_beg + sub * 32 + lane; kb < b_end; kb += 64) {
                    const OpsSub32W w = load_ops_sub32<QWEN4_TYPE_Q8_0>(wp, kb);
                    const int g  = kb >> 2;
                    const int sb = kb & 3;
                    #pragma unroll
                    for (int t = 0; t < M_MAX; ++t) {
                        if (t < M) {
                            const q4m_q8_1_group& xg = xq_grp_opt[size_t(t) * row_groups + g];
                            const uint4* x4 = reinterpret_cast<const uint4*>(&xg.qs[sb * 8]);
                            acc[t] = dot_ops_sub32<QWEN4_TYPE_Q8_0>(w, x4[0], x4[1], make_float2(xg.d[sb], 0.0f), acc[t]);
                        }
                    }
                }
            } else if (xq_fast_opt != nullptr) {
                for (int kb = b_beg + sub * 32 + lane; kb < b_end; kb += 64) {
                    const OpsSub32W w = load_ops_sub32<QWEN4_TYPE_Q8_0>(wp, kb);
                    #pragma unroll
                    for (int t = 0; t < M_MAX; ++t) {
                        if (t < M) {
                            const auto& xb = xq_fast_opt[size_t(t) * n_blks + kb];
                            const auto* q4 = reinterpret_cast<const uint4*>(xb.qs);
                            acc[t] = dot_ops_sub32<QWEN4_TYPE_Q8_0>(w, q4[0], q4[1], make_float2(xb.d, xb.s), acc[t]);
                        }
                    }
                }
            } else {
                const auto* blks = reinterpret_cast<const block_q8_0*>(wp);
                for (int kb = b_beg + sub * 32 + lane; kb < b_end; kb += 64) {
                    #pragma unroll
                    for (int t = 0; t < M_MAX; ++t) {
                        if (t < M) {
                            acc[t] += dot_q8_0_block_f32(&blks[kb], xn + size_t(t) * hc_dim + kb * 32);
                        }
                    }
                }
            }
        } else if (inject_type == QWEN4_TYPE_F32) {
            const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(w_inject) + size_t(oc) * hc_dim);
            for (int i = i_beg + sub * 32 + lane; i < i_end; i += 64) {
                const float4 wv = w4[i];
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float4 xv = reinterpret_cast<const float4*>(xn + size_t(t) * hc_dim)[i];
                        acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                    }
                }
            }
        } else if (inject_type == QWEN4_TYPE_F16) {
            const uint2* w2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(w_inject) + size_t(oc) * hc_dim);
            for (int i = i_beg + sub * 32 + lane; i < i_end; i += 64) {
                const uint2 raw = w2[i];
                const float4 wv = make_float4(
                    fp16_to_f32(uint16_t(raw.x)),       fp16_to_f32(uint16_t(raw.x >> 16)),
                    fp16_to_f32(uint16_t(raw.y)),       fp16_to_f32(uint16_t(raw.y >> 16)));
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float4 xv = reinterpret_cast<const float4*>(xn + size_t(t) * hc_dim)[i];
                        acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                    }
                }
            }
        } else { // BF16
            const uint2* w2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(w_inject) + size_t(oc) * hc_dim);
            for (int i = i_beg + sub * 32 + lane; i < i_end; i += 64) {
                const uint2 raw = w2[i];
                const float4 wv = make_float4(
                    bf16_to_f32(uint16_t(raw.x)),       bf16_to_f32(uint16_t(raw.x >> 16)),
                    bf16_to_f32(uint16_t(raw.y)),       bf16_to_f32(uint16_t(raw.y >> 16)));
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float4 xv = reinterpret_cast<const float4*>(xn + size_t(t) * hc_dim)[i];
                        acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float v = wave32_sum(acc[t]);
            if (lane == 0 && oc < hc) s_inj[t][oc][sub] = v;
        }
    }
    __syncthreads();

    if (sub == 0 && lane == 0 && oc < hc) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                inj_part_out[(size_t(t) * split_k + sk) * hc + oc] = s_inj[t][oc][0] + s_inj[t][oc][1];
            }
        }
    }
}

// Launch 2A: Native (102..105) Split-K Sub32 w_down + fused Split-K w_inject
template <int DOWN_TYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_hc_ultra_down_inject_native(
    const uint8_t* __restrict__ w_down,
    const void* __restrict__ w_inject_opt,
    int inject_type,
    const float* __restrict__ xn,
    const qwen4_block_q8_1_t* __restrict__ xq_all,
    float* __restrict__ lo_part,
    float* __restrict__ inj_part_opt,
    int M,
    int hc,
    int hc_lr,
    int hc_dim,
    size_t rb_down,
    int down_wgs
) {
    const int tid     = threadIdx.x;
    const int sk      = blockIdx.y;
    const int split_k = gridDim.y;

    if (static_cast<int>(blockIdx.x) >= down_wgs) {
        hc_splitk_inject_branch<M_MAX>(w_inject_opt, inject_type, xn, nullptr, xq_all, inj_part_opt, M, hc, hc_dim, sk, split_k);
        return;
    }

    const int qw    = tid >> 3;
    const int lane8 = tid & 7;
    const int row   = blockIdx.x * 32 + qw;

    const int n_tiles    = (hc_dim + 255) >> 8;
    const int n_blks_row = hc_dim >> 5;
    const int t_beg      = (sk * n_tiles) / split_k;
    const int t_end      = ((sk + 1) * n_tiles) / split_k;

    if constexpr (M_MAX == 1) {
        if (row >= hc_lr) return;
        const uint8_t* rp = w_down + size_t(row) * rb_down;
        float sum = 0.0f;
        for (int tile = t_beg; tile < t_end; ++tile) {
            const int kb = tile * 8 + lane8;
            if (kb < n_blks_row) {
                const OpsSub32W w = load_ops_sub32<DOWN_TYPE>(rp, kb);
                const auto& xb = xq_all[kb];
                const auto* q4 = reinterpret_cast<const uint4*>(xb.qs);
                sum = dot_ops_sub32<DOWN_TYPE>(w, q4[0], q4[1], make_float2(xb.d, xb.s), sum);
            }
        }
        const float v = qw8_sum(sum);
        if (lane8 == 0) {
            lo_part[size_t(sk) * hc_lr + row] = v;
        }
        return;
    }

    __shared__ alignas(16) uint4  s_xlo[M_MAX][8];
    __shared__ alignas(16) uint4  s_xhi[M_MAX][8];
    __shared__ alignas(8)  float2 s_xds[M_MAX][8];

    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    for (int tile = t_beg; tile < t_end; ++tile) {
        if (tid < M * 8) {
            const int t    = tid >> 3;
            const int bloc = tid & 7;
            const int kb   = tile * 8 + bloc;
            if (kb < n_blks_row) {
                const auto& xb = xq_all[size_t(t) * n_blks_row + kb];
                const auto* q4 = reinterpret_cast<const uint4*>(xb.qs);
                s_xlo[t][bloc] = q4[0];
                s_xhi[t][bloc] = q4[1];
                s_xds[t][bloc] = make_float2(xb.d, xb.s);
            } else {
                s_xlo[t][bloc] = make_uint4(0,0,0,0);
                s_xhi[t][bloc] = make_uint4(0,0,0,0);
                s_xds[t][bloc] = make_float2(0.0f, 0.0f);
            }
        }
        const int kb = tile * 8 + lane8;
        const OpsSub32W w = (row < hc_lr && kb < n_blks_row)
            ? load_ops_sub32<DOWN_TYPE>(w_down + size_t(row) * rb_down, kb)
            : OpsSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) sum[t] = dot_ops_sub32<DOWN_TYPE>(w, s_xlo[t][lane8], s_xhi[t][lane8], s_xds[t][lane8], sum[t]);
        }
        __syncthreads();
    }

    if (row < hc_lr) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v = qw8_sum(sum[t]);
                if (lane8 == 0) {
                    lo_part[(size_t(t) * split_k + sk) * hc_lr + row] = v;
                }
            }
        }
    }
}

// Launch 2B (FLAGSHIP Q8_0): High-BW 8-lanes/row (32 rows/WG -> 8x activation reuse across rows!),
// Split-K=8 (9 x 8 = 72 WGs) hardware sudot4 Q8_0 x q8_1_group w_down + fused w_inject!
// - M=1: zero LDS, 2-tile overlapped DRAM loads (2x MLP)!
// - M=2..8: zero-div/mod 1-instruction uint4 LDS staging (s_xg[M][2]) overlapped with weight loads!
// - 100.000% bit-exact across M=1..8!
template <int M_MAX>
__global__ __launch_bounds__(256)
void k_hc_ultra_down_inject_q8_group(
    const uint8_t* __restrict__ w_down,
    const void* __restrict__ w_inject_opt,
    int inject_type,
    const float* __restrict__ xn,
    const q4m_q8_1_group* __restrict__ xq_grp,
    float* __restrict__ lo_part,
    float* __restrict__ inj_part_opt,
    int M,
    int hc,
    int hc_lr,
    int hc_dim,
    size_t rb_down,
    int down_wgs
) {
    const int tid     = threadIdx.x;
    const int sk      = blockIdx.y;
    const int split_k = gridDim.y;

    if (static_cast<int>(blockIdx.x) >= down_wgs) {
        hc_splitk_inject_branch<M_MAX>(w_inject_opt, inject_type, xn, xq_grp, nullptr, inj_part_opt, M, hc, hc_dim, sk, split_k);
        return;
    }

    const int qw    = tid >> 3; // 0..31 (32 rows/WG -> 8x xq_grp reuse!)
    const int lane8 = tid & 7;  // 0..7
    const int row   = static_cast<int>(blockIdx.x) * 32 + qw;

    const int n_tiles    = (hc_dim + 255) >> 8;
    const int n_blks_row = hc_dim >> 5;
    const int row_groups = (hc_dim + 127) >> 7;
    const int t_beg      = (sk * n_tiles) / split_k;
    const int t_end      = ((sk + 1) * n_tiles) / split_k;

    if constexpr (M_MAX == 1) {
        if (row >= hc_lr) return;
        const uint8_t* rp = w_down + size_t(row) * rb_down;
        float sum = 0.0f;
        int tile = t_beg;
        for (; tile + 1 < t_end; tile += 2) {
            const int kb0 = tile * 8 + lane8;
            const int kb1 = (tile + 1) * 8 + lane8;
            const OpsSub32W w0 = (kb0 < n_blks_row)
                ? load_ops_sub32<QWEN4_TYPE_Q8_0>(rp, kb0)
                : OpsSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
            const OpsSub32W w1 = (kb1 < n_blks_row)
                ? load_ops_sub32<QWEN4_TYPE_Q8_0>(rp, kb1)
                : OpsSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
            if (kb0 < n_blks_row) {
                const q4m_q8_1_group& xg0 = xq_grp[kb0 >> 2];
                const int sb0 = kb0 & 3;
                const uint4* x4 = reinterpret_cast<const uint4*>(&xg0.qs[sb0 * 8]);
                sum = dot_ops_sub32<QWEN4_TYPE_Q8_0>(w0, x4[0], x4[1], make_float2(xg0.d[sb0], 0.0f), sum);
            }
            if (kb1 < n_blks_row) {
                const q4m_q8_1_group& xg1 = xq_grp[kb1 >> 2];
                const int sb1 = kb1 & 3;
                const uint4* x4 = reinterpret_cast<const uint4*>(&xg1.qs[sb1 * 8]);
                sum = dot_ops_sub32<QWEN4_TYPE_Q8_0>(w1, x4[0], x4[1], make_float2(xg1.d[sb1], 0.0f), sum);
            }
        }
        for (; tile < t_end; ++tile) {
            const int kb = tile * 8 + lane8;
            if (kb < n_blks_row) {
                const OpsSub32W w = load_ops_sub32<QWEN4_TYPE_Q8_0>(rp, kb);
                const q4m_q8_1_group& xg = xq_grp[kb >> 2];
                const int sb = kb & 3;
                const uint4* x4 = reinterpret_cast<const uint4*>(&xg.qs[sb * 8]);
                sum = dot_ops_sub32<QWEN4_TYPE_Q8_0>(w, x4[0], x4[1], make_float2(xg.d[sb], 0.0f), sum);
            }
        }
        const float v = qw8_sum(sum);
        if (lane8 == 0) {
            lo_part[size_t(sk) * hc_lr + row] = v;
        }
        return;
    }

    // 2 q8_1_groups (= 18 uint4s) per 256-elem tile -> 1.15 KiB @ M=4, 2.30 KiB @ M=8!
    // Assign 32 threads/token: t = tid >> 5 (0..7), u = tid & 31 (0..17 -> 1 single uint4 load, 0 div/mod!)
    __shared__ alignas(16) q4m_q8_1_group s_xg[M_MAX][2];

    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    const int ld_t  = tid >> 5; // 0..7
    const int ld_u  = tid & 31; // 0..31
    const int ld_lg = (ld_u >= 9) ? 1 : 0;
    const int ld_w  = (ld_u >= 9) ? (ld_u - 9) : ld_u;
    const uint8_t* rp = (row < hc_lr) ? (w_down + size_t(row) * rb_down) : nullptr;

    for (int tile = t_beg; tile < t_end; ++tile) {
        if (ld_t < M && ld_u < 18) {
            const int gg = tile * 2 + ld_lg;
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xg[ld_t][ld_lg]);
            if (gg < row_groups) {
                const uint4* src4 = reinterpret_cast<const uint4*>(&xq_grp[size_t(ld_t) * row_groups + gg]);
                dst4[ld_w] = src4[ld_w];
            } else {
                dst4[ld_w] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int kb = tile * 8 + lane8;
        const OpsSub32W w = (rp != nullptr && kb < n_blks_row)
            ? load_ops_sub32<QWEN4_TYPE_Q8_0>(rp, kb)
            : OpsSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
        __syncthreads();

        const int lg = lane8 >> 2;
        const int sb = lane8 & 3;
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const q4m_q8_1_group& xg = s_xg[t][lg];
                const uint4* x4 = reinterpret_cast<const uint4*>(&xg.qs[sb * 8]);
                sum[t] = dot_ops_sub32<QWEN4_TYPE_Q8_0>(w, x4[0], x4[1], make_float2(xg.d[sb], 0.0f), sum[t]);
            }
        }
        __syncthreads();
    }

    if (row < hc_lr) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v = qw8_sum(sum[t]);
                if (lane8 == 0) {
                    lo_part[(size_t(t) * split_k + sk) * hc_lr + row] = v;
                }
            }
        }
    }
}

// Launch 2C: Exact FP32 BF16 Split-K w_down + fused Split-K w_inject (for qwen4-bf16!)
template <int M_MAX>
__global__ __launch_bounds__(256)
void k_hc_ultra_down_inject_bf16_f32(
    const uint8_t* __restrict__ w_down,
    const void* __restrict__ w_inject_opt,
    int inject_type,
    const float* __restrict__ xn,
    float* __restrict__ lo_part,
    float* __restrict__ inj_part_opt,
    int M,
    int hc,
    int hc_lr,
    int hc_dim,
    size_t rb_down,
    int down_wgs
) {
    const int tid     = threadIdx.x;
    const int sk      = blockIdx.y;
    const int split_k = gridDim.y;

    if (static_cast<int>(blockIdx.x) >= down_wgs) {
        hc_splitk_inject_branch<M_MAX>(w_inject_opt, inject_type, xn, nullptr, nullptr, inj_part_opt, M, hc, hc_dim, sk, split_k);
        return;
    }

    const int qw    = tid >> 3;
    const int lane8 = tid & 7;
    const int row   = blockIdx.x * 32 + qw;

    const int n_tiles    = (hc_dim + 255) >> 8;
    const int n_blks_row = hc_dim >> 5;
    const int t_beg      = (sk * n_tiles) / split_k;
    const int t_end      = ((sk + 1) * n_tiles) / split_k;

    if constexpr (M_MAX == 1) {
        if (row >= hc_lr) return;
        const auto* bp = reinterpret_cast<const uint16_t*>(w_down + size_t(row) * rb_down);
        float sum = 0.0f;
        for (int tile = t_beg; tile < t_end; ++tile) {
            const int kb = tile * 8 + lane8;
            if (kb < n_blks_row) {
                sum += dot_bf16_32_f32(bp + kb * 32, xn + kb * 32);
            }
        }
        const float v = qw8_sum(sum);
        if (lane8 == 0) {
            lo_part[size_t(sk) * hc_lr + row] = v;
        }
        return;
    }

    __shared__ alignas(16) float s_x[M_MAX][256];
    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    const auto* bp = (row < hc_lr)
        ? reinterpret_cast<const uint16_t*>(w_down + size_t(row) * rb_down)
        : nullptr;

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int gk = tile * 256 + tid;
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                s_x[t][tid] = (gk < hc_dim) ? xn[size_t(t) * hc_dim + gk] : 0.0f;
            }
        }
        __syncthreads();

        const int kb = tile * 8 + lane8;
        if (bp != nullptr && kb < n_blks_row) {
            const uint4* w4 = reinterpret_cast<const uint4*>(bp + kb * 32);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 r = w4[i];
                const float w0 = bf16_to_f32(uint16_t(r.x));
                const float w1 = bf16_to_f32(uint16_t(r.x >> 16));
                const float w2 = bf16_to_f32(uint16_t(r.y));
                const float w3 = bf16_to_f32(uint16_t(r.y >> 16));
                const float w4v = bf16_to_f32(uint16_t(r.z));
                const float w5 = bf16_to_f32(uint16_t(r.z >> 16));
                const float w6 = bf16_to_f32(uint16_t(r.w));
                const float w7 = bf16_to_f32(uint16_t(r.w >> 16));
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float4* xf = reinterpret_cast<const float4*>(&s_x[t][lane8 * 32 + i * 8]);
                        const float4 xa = xf[0];
                        const float4 xb = xf[1];
                        sum[t] = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xa.z, fmaf(w3, xa.w, sum[t]))));
                        sum[t] = fmaf(w4v, xb.x, fmaf(w5, xb.y, fmaf(w6, xb.z, fmaf(w7, xb.w, sum[t]))));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < hc_lr) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v = qw8_sum(sum[t]);
                if (lane8 == 0) {
                    lo_part[(size_t(t) * split_k + sk) * hc_lr + row] = v;
                }
            }
        }
    }
}

// Launch 3A: Native (102/103/104/105) Split-K Reduce + silu(lo/4)->Q8_1 + w_up + sigmoid*xn + 1/4 collapse + mixed_q8!
template <int UP_TYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_hc_ultra_up_collapse_native(
    const float* __restrict__ lo_part,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    void* __restrict__ mixed_q8_out,
    int q8_out_fmt,
    const float* inj_part_opt,
    float* inject_w_out,
    int M,
    int n_embd,
    int hc_lr,
    int split_k,
    size_t rb_up
) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk  = blockIdx.x;

    if (blk == 0 && inject_w_out != nullptr && inj_part_opt != nullptr && tid < M * 4) {
        const int t  = tid >> 2;
        const int oc = tid & 3;
        float s = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            s += inj_part_opt[(size_t(t) * split_k + sk) * 4 + oc];
        }
        inject_w_out[tid] = 2.0f * sigmoid_f32(s * 0.25f);
    }

    __shared__ alignas(16) uint4  s_lo_xlo[M_MAX][10];
    __shared__ alignas(16) uint4  s_lo_xhi[M_MAX][10];
    __shared__ alignas(8)  float2 s_lo_ds[M_MAX][10];
    __shared__ float              s_gate[M_MAX][4][32];

    const int n_lo_blks = hc_lr >> 5;
    const int tot_lo    = M * n_lo_blks;
    for (int bi = wave; bi < tot_lo; bi += 8) {
        const int t   = bi / n_lo_blks;
        const int kb  = bi % n_lo_blks;
        const int idx = kb * 32 + lane;
        float lv = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            lv += lo_part[(size_t(t) * split_k + sk) * hc_lr + idx];
        }
        const float v = silu_f32(lv * 0.25f);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
        const float dx   = amax * (1.0f / 127.0f);
        const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(v * invd)));
        const float sx   = dx * wave32_sum(static_cast<float>(qi));
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
        const uint32_t b1 = __shfl_down(b0, 1, WAVE_SIZE);
        const uint32_t b2 = __shfl_down(b0, 2, WAVE_SIZE);
        const uint32_t b3 = __shfl_down(b0, 3, WAVE_SIZE);
        const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t pk_hi = __shfl_down(pk, 16, WAVE_SIZE);
        if ((lane & 3) == 0 && lane < 16) {
            reinterpret_cast<uint32_t*>(&s_lo_xlo[t][kb])[lane >> 2] = pk;
            reinterpret_cast<uint32_t*>(&s_lo_xhi[t][kb])[lane >> 2] = pk_hi;
        }
        if (lane == 0) s_lo_ds[t][kb] = make_float2(dx, sx);
    }
    __syncthreads();

    const int c     = tid >> 6;
    const int d_loc = (tid & 63) >> 1;
    const int l2    = tid & 1;
    const int d     = blk * 32 + d_loc;
    const uint8_t* rp = w_up + size_t(c * n_embd + d) * rb_up;

    float gacc[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) gacc[t] = 0.0f;

    const int n_steps = hc_lr >> 6;
    for (int step = 0; step < n_steps; ++step) {
        const int kb = step * 2 + l2;
        const OpsSub32W w = load_ops_sub32<UP_TYPE>(rp, kb);
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) gacc[t] = dot_ops_sub32<UP_TYPE>(w, s_lo_xlo[t][kb], s_lo_xhi[t][kb], s_lo_ds[t][kb], gacc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float g = gacc[t] + __shfl_xor(gacc[t], 1, 2);
            if (l2 == 0) {
                s_gate[t][c][d_loc] = xn[(size_t(t) * 4 + c) * n_embd + d] * sigmoid_f32(g);
            }
        }
    }
    __syncthreads();

    if (wave < M) {
        const float val = 0.25f * ((s_gate[wave][0][lane] + s_gate[wave][1][lane])
                                 + (s_gate[wave][2][lane] + s_gate[wave][3][lane]));
        mixed_out[size_t(wave) * n_embd + blk * 32 + lane] = val;
        if (mixed_q8_out != nullptr) {
            store_wave32_q8_out(mixed_q8_out, q8_out_fmt, size_t(wave), blk, n_embd, lane, val);
        }
    }
}

// Launch 3B (FLAGSHIP Q8_0): Single-load-per-WG grid(up_grid, 1) + 4-stream overlapped DRAM loads!
// - Loads w_up (2.23 MB) from DRAM ONCE across all M=1..8 tokens (0 L2 thrashing @ M=4/8!).
// - Fast path (hc_lr=256): issues ALL 4 streams' Q8_0 loads in parallel (4x MLP = 4,352B/Wave32!),
//   then reuses w0..w3 across all M tokens with ZERO M_MAX-sized register arrays (~48 VGPRs @ M=8!).
// - 100.000% BIT-EXACT across M=1..8!
template <int M_MAX>
__global__ __launch_bounds__(256)
void k_hc_ultra_up_collapse_q8_group(
    const float* __restrict__ lo_part,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    void* __restrict__ mixed_q8_out,
    int q8_out_fmt,
    const float* inj_part_opt,
    float* inject_w_out,
    int M,
    int n_embd,
    int hc_lr,
    int split_k,
    size_t rb_up
) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk  = blockIdx.x;

    if (blk == 0 && inject_w_out != nullptr && inj_part_opt != nullptr && tid < M * 4) {
        const int t  = tid >> 2;
        const int oc = tid & 3;
        float s = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            s += inj_part_opt[(size_t(t) * split_k + sk) * 4 + oc];
        }
        inject_w_out[tid] = 2.0f * sigmoid_f32(s * 0.25f);
    }

    __shared__ alignas(16) q4m_q8_1_group s_lo_g[M_MAX][3];
    __shared__ float s_out[M_MAX][32];

    const int n_lo_blks = hc_lr >> 5; // 8 for hc_lr=256
    const int tot_lo    = M * n_lo_blks;
    for (int bi = wave; bi < tot_lo; bi += 8) {
        const int t   = bi / n_lo_blks;
        const int kb  = bi % n_lo_blks;
        const int idx = kb * 32 + lane;
        float lv = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            lv += lo_part[(size_t(t) * split_k + sk) * hc_lr + idx];
        }
        const float v = silu_f32(lv * 0.25f);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
        const float dx   = amax * (1.0f / 127.0f);
        const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(v * invd)));
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
        const uint32_t b1 = __shfl_down(b0, 1, WAVE_SIZE);
        const uint32_t b2 = __shfl_down(b0, 2, WAVE_SIZE);
        const uint32_t b3 = __shfl_down(b0, 3, WAVE_SIZE);
        const int32_t pk  = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        q4m_q8_1_group& dst = s_lo_g[t][kb >> 2];
        const int sb = kb & 3;
        if ((lane & 3) == 0) {
            dst.qs[sb * 8 + (lane >> 2)] = pk;
        }
        if (lane == 0) {
            dst.d[sb] = dx;
        }
    }
    __syncthreads();

    const int d_loc = tid >> 3; // 0..31
    const int lane8 = tid & 7;  // 0..7
    const int d     = blk * 32 + d_loc;

    if (n_lo_blks == 8) {
        // Fast path (hc_lr == 256): load ALL 4 streams' Q8_0 blocks ONCE (4x MLP), reuse across all M!
        const size_t s_stride = size_t(n_embd) * rb_up;
        const uint8_t* rp0    = w_up + size_t(d) * rb_up;
        const OpsSub32W w0    = load_ops_sub32<QWEN4_TYPE_Q8_0>(rp0 + 0 * s_stride, lane8);
        const OpsSub32W w1    = load_ops_sub32<QWEN4_TYPE_Q8_0>(rp0 + 1 * s_stride, lane8);
        const OpsSub32W w2    = load_ops_sub32<QWEN4_TYPE_Q8_0>(rp0 + 2 * s_stride, lane8);
        const OpsSub32W w3    = load_ops_sub32<QWEN4_TYPE_Q8_0>(rp0 + 3 * s_stride, lane8);

        const int g  = lane8 >> 2;
        const int sb = lane8 & 3;
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const q4m_q8_1_group& lg = s_lo_g[t][g];
                const uint4* x4p         = reinterpret_cast<const uint4*>(&lg.qs[sb * 8]);
                const uint4 xlo          = x4p[0];
                const uint4 xhi          = x4p[1];
                const float2 xds         = make_float2(lg.d[sb], 0.0f);

                const float g0 = qw8_sum(dot_ops_sub32<QWEN4_TYPE_Q8_0>(w0, xlo, xhi, xds, 0.0f));
                const float g1 = qw8_sum(dot_ops_sub32<QWEN4_TYPE_Q8_0>(w1, xlo, xhi, xds, 0.0f));
                const float g2 = qw8_sum(dot_ops_sub32<QWEN4_TYPE_Q8_0>(w2, xlo, xhi, xds, 0.0f));
                const float g3 = qw8_sum(dot_ops_sub32<QWEN4_TYPE_Q8_0>(w3, xlo, xhi, xds, 0.0f));

                if (lane8 == 0) {
                    const float* xn_t = xn + size_t(t) * 4 * n_embd + d;
                    const float v0 = xn_t[0 * n_embd] * sigmoid_f32(g0);
                    const float v1 = xn_t[1 * n_embd] * sigmoid_f32(g1);
                    const float v2 = xn_t[2 * n_embd] * sigmoid_f32(g2);
                    const float v3 = xn_t[3 * n_embd] * sigmoid_f32(g3);
                    s_out[t][d_loc] = 0.25f * ((v0 + v1) + (v2 + v3));
                }
            }
        }
    } else {
        float out_acc[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) out_acc[t] = 0.0f;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint8_t* rp = w_up + size_t(c * n_embd + d) * rb_up;
            float gacc[M_MAX];
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) gacc[t] = 0.0f;
            for (int kb = lane8; kb < n_lo_blks; kb += 8) {
                const OpsSub32W w = load_ops_sub32<QWEN4_TYPE_Q8_0>(rp, kb);
                const int g  = kb >> 2;
                const int sb = kb & 3;
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const q4m_q8_1_group& lg = s_lo_g[t][g];
                        const uint4* x4 = reinterpret_cast<const uint4*>(&lg.qs[sb * 8]);
                        gacc[t] = dot_ops_sub32<QWEN4_TYPE_Q8_0>(w, x4[0], x4[1], make_float2(lg.d[sb], 0.0f), gacc[t]);
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const float g = qw8_sum(gacc[t]);
                    if (lane8 == 0) {
                        out_acc[t] += xn[(size_t(t) * 4 + c) * n_embd + d] * sigmoid_f32(g);
                    }
                }
            }
        }
        if (lane8 == 0) {
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) s_out[t][d_loc] = 0.25f * out_acc[t];
            }
        }
    }
    __syncthreads();

    if (wave < M) {
        const float val = s_out[wave][lane];
        mixed_out[size_t(wave) * n_embd + blk * 32 + lane] = val;
        if (mixed_q8_out != nullptr) {
            store_wave32_q8_out(mixed_q8_out, q8_out_fmt, size_t(wave), blk, n_embd, lane, val);
        }
    }
}

// Launch 3C: Exact FP32 BF16 Split-K Reduce + silu(lo/4) + w_up + sigmoid*xn + collapse + mixed_q8!
template <int M_MAX>
__global__ __launch_bounds__(256)
void k_hc_ultra_up_collapse_bf16_f32(
    const float* __restrict__ lo_part,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    void* __restrict__ mixed_q8_out,
    int q8_out_fmt,
    const float* inj_part_opt,
    float* inject_w_out,
    int M,
    int n_embd,
    int hc_lr,
    int split_k,
    size_t rb_up
) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk  = blockIdx.x;

    if (blk == 0 && inject_w_out != nullptr && inj_part_opt != nullptr && tid < M * 4) {
        const int t  = tid >> 2;
        const int oc = tid & 3;
        float s = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            s += inj_part_opt[(size_t(t) * split_k + sk) * 4 + oc];
        }
        inject_w_out[tid] = 2.0f * sigmoid_f32(s * 0.25f);
    }

    __shared__ alignas(16) float s_lo[M_MAX][320];
    __shared__ float s_gate[M_MAX][4][32];

    const int tot_lo = M * hc_lr;
    for (int idx = tid; idx < tot_lo; idx += 256) {
        const int t = idx / hc_lr;
        const int k = idx % hc_lr;
        float lv = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            lv += lo_part[(size_t(t) * split_k + sk) * hc_lr + k];
        }
        s_lo[t][k] = silu_f32(lv * 0.25f);
    }
    __syncthreads();

    const int c     = tid >> 6;
    const int d_loc = (tid & 63) >> 1;
    const int l2    = tid & 1;
    const int d     = blk * 32 + d_loc;
    const auto* bp  = reinterpret_cast<const uint16_t*>(w_up + size_t(c * n_embd + d) * rb_up);
    const int n_steps = hc_lr >> 6;

    float gacc[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) gacc[t] = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
        const int kb = step * 2 + l2;
        const uint4* w4 = reinterpret_cast<const uint4*>(bp + kb * 32);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 r = w4[i];
            const float w0 = bf16_to_f32(uint16_t(r.x));
            const float w1 = bf16_to_f32(uint16_t(r.x >> 16));
            const float w2 = bf16_to_f32(uint16_t(r.y));
            const float w3 = bf16_to_f32(uint16_t(r.y >> 16));
            const float w4v = bf16_to_f32(uint16_t(r.z));
            const float w5 = bf16_to_f32(uint16_t(r.z >> 16));
            const float w6 = bf16_to_f32(uint16_t(r.w));
            const float w7 = bf16_to_f32(uint16_t(r.w >> 16));
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const float4* xf = reinterpret_cast<const float4*>(&s_lo[t][kb * 32 + i * 8]);
                    const float4 xa = xf[0];
                    const float4 xb = xf[1];
                    gacc[t] = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xa.z, fmaf(w3, xa.w, gacc[t]))));
                    gacc[t] = fmaf(w4v, xb.x, fmaf(w5, xb.y, fmaf(w6, xb.z, fmaf(w7, xb.w, gacc[t]))));
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float g = gacc[t] + __shfl_xor(gacc[t], 1, 2);
            if (l2 == 0) {
                s_gate[t][c][d_loc] = xn[(size_t(t) * 4 + c) * n_embd + d] * sigmoid_f32(g);
            }
        }
    }
    __syncthreads();

    if (wave < M) {
        const float val = 0.25f * ((s_gate[wave][0][lane] + s_gate[wave][1][lane])
                                 + (s_gate[wave][2][lane] + s_gate[wave][3][lane]));
        mixed_out[size_t(wave) * n_embd + blk * 32 + lane] = val;
        if (mixed_q8_out != nullptr) {
            store_wave32_q8_out(mixed_q8_out, q8_out_fmt, size_t(wave), blk, n_embd, lane, val);
        }
    }
}

template <int DOWN_TYPE>
static inline int launch_hc_ultra_down_native(
    const void* w_down, const void* w_inj, int inj_type,
    const float* xn, const qwen4_block_q8_1_t* xq,
    float* lo, float* inj_raw,
    int M, int hc, int hc_lr, int hc_dim, size_t rb_down, int down_wgs, int split_k, hipStream_t st
) {
    const int gx = down_wgs + ((w_inj != nullptr && inj_raw != nullptr) ? 1 : 0);
    const auto* wd = static_cast<const uint8_t*>(w_down);
    if (M == 1) {
        hipLaunchKernelGGL((k_hc_ultra_down_inject_native<DOWN_TYPE, 1>),
            dim3(gx, split_k), dim3(256), 0, st, wd, w_inj, inj_type, xn, xq, lo, inj_raw, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
    } else if (M <= 4) {
        hipLaunchKernelGGL((k_hc_ultra_down_inject_native<DOWN_TYPE, 4>),
            dim3(gx, split_k), dim3(256), 0, st, wd, w_inj, inj_type, xn, xq, lo, inj_raw, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
    } else {
        hipLaunchKernelGGL((k_hc_ultra_down_inject_native<DOWN_TYPE, 8>),
            dim3(gx, split_k), dim3(256), 0, st, wd, w_inj, inj_type, xn, xq, lo, inj_raw, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
    }
    return static_cast<int>(hipGetLastError());
}

template <int UP_TYPE>
static inline int launch_hc_ultra_up_native(
    const float* lo_part, const uint8_t* wu, const float* xn,
    float* mixed_out, void* mq8, int q8_out_fmt,
    const float* inj_part, float* inj_out,
    int M, int n_embd, int hc_lr, int split_k, size_t rb_up, int up_grid, hipStream_t st
) {
    if (M == 1) {
        hipLaunchKernelGGL((k_hc_ultra_up_collapse_native<UP_TYPE, 1>),
            dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, q8_out_fmt, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
    } else if (M <= 4) {
        hipLaunchKernelGGL((k_hc_ultra_up_collapse_native<UP_TYPE, 4>),
            dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, q8_out_fmt, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
    } else {
        hipLaunchKernelGGL((k_hc_ultra_up_collapse_native<UP_TYPE, 8>),
            dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, q8_out_fmt, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
    }
    return static_cast<int>(hipGetLastError());
}

__global__ __launch_bounds__(256)
void k_hc_combine(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject_w,
    int M,
    int hc,
    int n_embd
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || d >= n_embd) return;

    const float b = block_out[size_t(m) * n_embd + d];
    float* r_m = res_hc + size_t(m) * hc * n_embd;
    const float* w_m = inject_w + size_t(m) * hc;
    for (int c = 0; c < hc; ++c) {
        r_m[size_t(c) * n_embd + d] = fmaf(b, w_m[c], r_m[size_t(c) * n_embd + d]);
    }
}

// ============================================================================
// 1B. Prefill (M > 8) Fused Hyper-Connection Kernels (register-cached n_embd=2048!)
//     Optional fused previous-block hc_combine saves 5.3 GB DRAM reads on pp2048!
// ============================================================================
__global__ __launch_bounds__(256)
void k_hc_grouped_rmsnorm_inject_prefill(
    float* __restrict__ res_hc,
    const float* __restrict__ prev_block_out_opt,
    const float* __restrict__ prev_inject_w_opt,
    const float* __restrict__ w_norm,
    const void* __restrict__ w_inject_opt,
    int inject_type,
    _Float16* __restrict__ xn_f16,
    float* __restrict__ inject_w_out_opt,
    int n_embd,
    float eps
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[32];

    const bool do_comb  = (prev_block_out_opt != nullptr && prev_inject_w_opt != nullptr);
    const bool do_inj   = (w_inject_opt != nullptr && inject_w_out_opt != nullptr);
    const size_t hc_dim = size_t(4) * size_t(n_embd);

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

    auto accum_inj = [&](size_t col, float val) {
        if (inject_type == QWEN4_TYPE_F32) {
            const auto* wf = static_cast<const float*>(w_inject_opt);
            inj0 = fmaf(wf[size_t(0) * hc_dim + col], val, inj0);
            inj1 = fmaf(wf[size_t(1) * hc_dim + col], val, inj1);
            inj2 = fmaf(wf[size_t(2) * hc_dim + col], val, inj2);
            inj3 = fmaf(wf[size_t(3) * hc_dim + col], val, inj3);
        } else if (inject_type == QWEN4_TYPE_F16) {
            const auto* wh = static_cast<const uint16_t*>(w_inject_opt);
            inj0 = fmaf(fp16_to_f32(wh[size_t(0) * hc_dim + col]), val, inj0);
            inj1 = fmaf(fp16_to_f32(wh[size_t(1) * hc_dim + col]), val, inj1);
            inj2 = fmaf(fp16_to_f32(wh[size_t(2) * hc_dim + col]), val, inj2);
            inj3 = fmaf(fp16_to_f32(wh[size_t(3) * hc_dim + col]), val, inj3);
        } else if (inject_type == QWEN4_TYPE_Q8_0) {
            const size_t rb_inj = (hc_dim >> 5) * sizeof(block_q8_0);
            const size_t blk_i  = col >> 5;
            const size_t sub_i  = col & 31;
            const auto* base = static_cast<const uint8_t*>(w_inject_opt);
            const auto* b0 = reinterpret_cast<const block_q8_0*>(base + size_t(0) * rb_inj) + blk_i;
            const auto* b1 = reinterpret_cast<const block_q8_0*>(base + size_t(1) * rb_inj) + blk_i;
            const auto* b2 = reinterpret_cast<const block_q8_0*>(base + size_t(2) * rb_inj) + blk_i;
            const auto* b3 = reinterpret_cast<const block_q8_0*>(base + size_t(3) * rb_inj) + blk_i;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (lane == 0) {
                uint16_t d0, d1, d2, d3;
                __builtin_memcpy(&d0, &b0->d, 2); __builtin_memcpy(&d1, &b1->d, 2);
                __builtin_memcpy(&d2, &b2->d, 2); __builtin_memcpy(&d3, &b3->d, 2);
                s0 = fp16_to_f32(d0); s1 = fp16_to_f32(d1);
                s2 = fp16_to_f32(d2); s3 = fp16_to_f32(d3);
            }
            s0 = __shfl(s0, 0, WAVE_SIZE); s1 = __shfl(s1, 0, WAVE_SIZE);
            s2 = __shfl(s2, 0, WAVE_SIZE); s3 = __shfl(s3, 0, WAVE_SIZE);
            inj0 = fmaf(s0 * float(b0->qs[sub_i]), val, inj0);
            inj1 = fmaf(s1 * float(b1->qs[sub_i]), val, inj1);
            inj2 = fmaf(s2 * float(b2->qs[sub_i]), val, inj2);
            inj3 = fmaf(s3 * float(b3->qs[sub_i]), val, inj3);
        } else { // BF16
            const auto* wb = static_cast<const uint16_t*>(w_inject_opt);
            inj0 = fmaf(bf16_to_f32(wb[size_t(0) * hc_dim + col]), val, inj0);
            inj1 = fmaf(bf16_to_f32(wb[size_t(1) * hc_dim + col]), val, inj1);
            inj2 = fmaf(bf16_to_f32(wb[size_t(2) * hc_dim + col]), val, inj2);
            inj3 = fmaf(bf16_to_f32(wb[size_t(3) * hc_dim + col]), val, inj3);
        }
    };

    if (n_embd == 2048) {
        float bv[8];
        float pw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (do_comb) {
            const float* b_row = prev_block_out_opt + size_t(m) * 2048;
            #pragma unroll
            for (int it = 0; it < 8; ++it) bv[it] = b_row[it * 256 + tid];
            const float4 iw = *reinterpret_cast<const float4*>(prev_inject_w_opt + size_t(m) * 4);
            pw[0] = iw.x; pw[1] = iw.y; pw[2] = iw.z; pw[3] = iw.w;
        }

        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const size_t mc = size_t(m) * 4 + c;
            float* x_row       = res_hc + mc * 2048;
            const float* w_row = w_norm + size_t(c) * 2048;
            _Float16* o_row    = xn_f16 + mc * 2048;

            float xv[8];
            float sq = 0.0f;
            const float wc = pw[c];
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int d = it * 256 + tid;
                float v = x_row[d];
                if (do_comb) {
                    v = fmaf(bv[it], wc, v);
                    x_row[d] = v;
                }
                xv[it] = v;
                sq = fmaf(v, v, sq);
            }
            sq = wave32_sum(sq);
            if (lane == 0) s_red[wave] = sq;
            __syncthreads();
            if (wave == 0) {
                float tot = (lane < 8) ? s_red[lane] : 0.0f;
                tot = wave32_sum(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float inv_rms = s_red[0];

            const size_t c_base = size_t(c) * 2048;
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int d = it * 256 + tid;
                const float val = xv[it] * inv_rms * w_row[d];
                o_row[d] = static_cast<_Float16>(val);
                if (do_inj) accum_inj(c_base + d, val);
            }
            __syncthreads();
        }
    } else {
        const float* b_row = do_comb ? (prev_block_out_opt + size_t(m) * n_embd) : nullptr;
        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const size_t mc = size_t(m) * 4 + c;
            float* x_row       = res_hc + mc * n_embd;
            const float* w_row = w_norm + size_t(c) * n_embd;
            _Float16* o_row    = xn_f16 + mc * n_embd;
            const float wc     = do_comb ? prev_inject_w_opt[mc] : 0.0f;

            float sq = 0.0f;
            for (int d = tid; d < n_embd; d += 256) {
                float v = x_row[d];
                if (do_comb) {
                    v = fmaf(b_row[d], wc, v);
                    x_row[d] = v;
                }
                sq = fmaf(v, v, sq);
            }
            sq = wave32_sum(sq);
            if (lane == 0) s_red[wave] = sq;
            __syncthreads();
            if (wave == 0) {
                float tot = (lane < 8) ? s_red[lane] : 0.0f;
                tot = wave32_sum(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot / float(n_embd) + eps);
            }
            __syncthreads();
            const float inv_rms = s_red[0];

            const size_t c_base = size_t(c) * n_embd;
            for (int d = tid; d < n_embd; d += 256) {
                const float val = x_row[d] * inv_rms * w_row[d];
                o_row[d] = static_cast<_Float16>(val);
                if (do_inj) accum_inj(c_base + d, val);
            }
            __syncthreads();
        }
    }

    if (do_inj) {
        inj0 = wave32_sum(inj0);
        inj1 = wave32_sum(inj1);
        inj2 = wave32_sum(inj2);
        inj3 = wave32_sum(inj3);
        if (lane == 0) {
            s_red[0 * 8 + wave] = inj0;
            s_red[1 * 8 + wave] = inj1;
            s_red[2 * 8 + wave] = inj2;
            s_red[3 * 8 + wave] = inj3;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_red[tid * 8 + w];
            inject_w_out_opt[size_t(m) * 4 + tid] = 2.0f * sigmoid_f32(tot * 0.25f);
        }
    }
}

template <int DOWN_TYPE>
__global__ __launch_bounds__(256, 3)
void k_hc_down_wmma_f16x_prefill(
    const uint8_t* __restrict__ w_down,
    const _Float16* __restrict__ xn_f16,
    float* __restrict__ lo,
    int M,
    int hc_lr,
    int hc_dim,
    size_t rb_down
) {
    const int n0      = static_cast<int>(blockIdx.x) * 64;
    const int m0      = static_cast<int>(blockIdx.y) * 64;
    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 2;
    const int wn      = wave & 3;

    __shared__ alignas(16) _Float16 s_X[64][72];
    __shared__ alignas(16) _Float16 s_W[64][72];

    Float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_tiles_k = hc_dim >> 6;
    const int w_nr = tid >> 1;
    const int w_kh = tid & 1;
    const int gn_ld = n0 + w_nr;
    const uint8_t* w_rp = (tid < 128 && gn_ld < hc_lr)
        ? (w_down + size_t(gn_ld) * rb_down)
        : nullptr;

    const int xt = tid - 128;
    const int x_mr = xt >> 1;
    const int x_kh = xt & 1;
    const int gm_ld = m0 + x_mr;
    const _Float16* x_rp = (tid >= 128 && gm_ld < M)
        ? (xn_f16 + size_t(gm_ld) * hc_dim)
        : nullptr;

    #pragma unroll 1
    for (int kt = 0; kt < n_tiles_k; ++kt) {
        const int kb2 = kt << 1;
        const int k0  = kt << 6;
        if (tid < 128) {
            _Float16* wdst = &s_W[w_nr][w_kh * 32];
            if (w_rp != nullptr) {
                dequant_hc_32_to_lds<DOWN_TYPE>(w_rp, kb2 + w_kh, wdst);
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<Half8*>(wdst +  0) = z;
                *reinterpret_cast<Half8*>(wdst +  8) = z;
                *reinterpret_cast<Half8*>(wdst + 16) = z;
                *reinterpret_cast<Half8*>(wdst + 24) = z;
            }
        } else {
            if (x_rp != nullptr) {
                const _Float16* xp = x_rp + k0;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int col = (it * 2 + x_kh) * 8;
                    *reinterpret_cast<Half8*>(&s_X[x_mr][col]) = *reinterpret_cast<const Half8*>(xp + col);
                }
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int col = (it * 2 + x_kh) * 8;
                    *reinterpret_cast<Half8*>(&s_X[x_mr][col]) = z;
                }
            }
        }
        __syncthreads();

        const int m_sub = wm * 32;
        const int n_sub = wn * 16;
        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const Half16 b  = load_half16_lds(&s_W[n_sub + lane16][ko]);
            const Half16 a0 = load_half16_lds(&s_X[m_sub +  0 + lane16][ko]);
            const Half16 a1 = load_half16_lds(&s_X[m_sub + 16 + lane16][ko]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, c1);
        }
        __syncthreads();
    }

    const int gn = n0 + wn * 16 + lane16;
    if (gn < hc_lr) {
        const int m_sub = m0 + wm * 32;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gm0 = m_sub + 2 * j + lane_hi;
            const int gm1 = gm0 + 16;
            if (gm0 < M) lo[size_t(gm0) * hc_lr + gn] = c0[j];
            if (gm1 < M) lo[size_t(gm1) * hc_lr + gn] = c1[j];
        }
    }
}

template <int UP_TYPE>
__global__ __launch_bounds__(256, 3)
void k_hc_up_collapse_wmma_prefill(
    const float* __restrict__ lo,
    const uint8_t* __restrict__ w_up,
    const _Float16* __restrict__ xn_f16,
    float* __restrict__ mixed_out,
    void* __restrict__ mixed_q8_out,
    int q8_out_fmt,
    int M,
    int n_embd,
    int hc_lr,
    size_t rb_up
) {
    const int tiles_m = static_cast<int>(gridDim.x);
    const int tiles_n = static_cast<int>(gridDim.y);
    constexpr int SWZ_G = 4;
    const int flat     = static_cast<int>(blockIdx.y) * tiles_m + static_cast<int>(blockIdx.x);
    const int group_id = flat / (SWZ_G * tiles_n);
    const int first_m  = group_id * SWZ_G;
    const int gm_size  = min(SWZ_G, tiles_m - first_m);
    const int in_group = flat - first_m * tiles_n;
    const int m0       = (first_m + (in_group % gm_size)) * 64;
    const int d0       = (in_group / gm_size) * 64;

    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 2;
    const int wn      = wave & 3;

    // Union reuses the 18,432 B WMMA staging LDS for fused Q8_1 epilogue (0 extra LDS bytes!)
    __shared__ union {
        struct {
            alignas(16) _Float16 X[64][72];
            alignas(16) _Float16 W[64][72];
        } wmma;
        alignas(16) float out[64][65]; // 16,640 B <= 18,432 B
    } smem;

    Float8 g0_0 = {0, 0, 0, 0, 0, 0, 0, 0}, g1_0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 g0_1 = {0, 0, 0, 0, 0, 0, 0, 0}, g1_1 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 g0_2 = {0, 0, 0, 0, 0, 0, 0, 0}, g1_2 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 g0_3 = {0, 0, 0, 0, 0, 0, 0, 0}, g1_3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int w_row  = tid >> 2;
    const int w_q    = tid & 3;
    const int kb_off = w_q >> 1;
    const int half_t = w_q & 1;
    const int gd_ld  = d0 + w_row;
    const int gd     = d0 + wn * 16 + lane16;
    const int ld_col = wn * 16 + lane16;
    const int m_sub  = wm * 32;
    const int n_sub  = wn * 16;

    auto run_stream = [&](int c, int k0, Float8& g0, Float8& g1) {
        const int kb = (k0 >> 5) + kb_off;
        _Float16* wdst = &smem.wmma.W[w_row][kb_off * 32 + half_t * 16];
        if (gd_ld < n_embd && (kb * 32) < hc_lr) {
            const uint8_t* w_row_ptr = w_up + size_t(c * n_embd + gd_ld) * rb_up;
            dequant_hc_up_16_to_lds<UP_TYPE>(w_row_ptr, kb, half_t, wdst);
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            *reinterpret_cast<Half8*>(wdst + 0) = z;
            *reinterpret_cast<Half8*>(wdst + 8) = z;
        }
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            if (k0 + ks * 16 < hc_lr) {
                const int ko = ks * 16;
                const Half16 b  = load_half16_lds(&smem.wmma.W[n_sub + lane16][ko]);
                const Half16 a0 = load_half16_lds(&smem.wmma.X[m_sub +  0 + lane16][ko]);
                const Half16 a1 = load_half16_lds(&smem.wmma.X[m_sub + 16 + lane16][ko]);
                g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, g0);
                g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, g1);
            }
        }
        __syncthreads();
    };

    #pragma unroll 1
    for (int k0 = 0; k0 < hc_lr; k0 += 64) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid;
            const int r   = idx >> 4;
            const int c4  = (idx & 15) << 2;
            const int gm  = m0 + r;
            const int gk  = k0 + c4;
            _Float16* dst = &smem.wmma.X[r][c4];
            if (gm < M && gk < hc_lr) {
                const float4 lv = *reinterpret_cast<const float4*>(lo + size_t(gm) * hc_lr + gk);
                dst[0] = static_cast<_Float16>(silu_f32(lv.x * 0.25f));
                dst[1] = static_cast<_Float16>(silu_f32(lv.y * 0.25f));
                dst[2] = static_cast<_Float16>(silu_f32(lv.z * 0.25f));
                dst[3] = static_cast<_Float16>(silu_f32(lv.w * 0.25f));
            } else {
                dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
            }
        }
        run_stream(0, k0, g0_0, g1_0);
        run_stream(1, k0, g0_1, g1_1);
        run_stream(2, k0, g0_2, g1_2);
        run_stream(3, k0, g0_3, g1_3);
    }

    if (gd < n_embd) {
        const size_t stride_c = size_t(n_embd);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int lr0 = m_sub + 2 * j + lane_hi;
            const int gm0 = m0 + lr0;
            if (gm0 < M) {
                const _Float16* xp = xn_f16 + size_t(gm0) * 4 * stride_c + gd;
                float acc = static_cast<float>(xp[0 * stride_c]) * sigmoid_f32(g0_0[j]);
                acc = fmaf(static_cast<float>(xp[1 * stride_c]), sigmoid_f32(g0_1[j]), acc);
                acc = fmaf(static_cast<float>(xp[2 * stride_c]), sigmoid_f32(g0_2[j]), acc);
                acc = fmaf(static_cast<float>(xp[3 * stride_c]), sigmoid_f32(g0_3[j]), acc);
                const float v0 = acc * 0.25f;
                mixed_out[size_t(gm0) * n_embd + gd] = v0;
                if (mixed_q8_out != nullptr) smem.out[lr0][ld_col] = v0;
            }
            const int lr1 = lr0 + 16;
            const int gm1 = gm0 + 16;
            if (gm1 < M) {
                const _Float16* xp = xn_f16 + size_t(gm1) * 4 * stride_c + gd;
                float acc = static_cast<float>(xp[0 * stride_c]) * sigmoid_f32(g1_0[j]);
                acc = fmaf(static_cast<float>(xp[1 * stride_c]), sigmoid_f32(g1_1[j]), acc);
                acc = fmaf(static_cast<float>(xp[2 * stride_c]), sigmoid_f32(g1_2[j]), acc);
                acc = fmaf(static_cast<float>(xp[3 * stride_c]), sigmoid_f32(g1_3[j]), acc);
                const float v1 = acc * 0.25f;
                mixed_out[size_t(gm1) * n_embd + gd] = v1;
                if (mixed_q8_out != nullptr) smem.out[lr1][ld_col] = v1;
            }
        }
    }

    if (mixed_q8_out != nullptr) {
        __syncthreads();
        const int blk0 = d0 >> 5;
        const int blk1 = blk0 + 1;
        const int n_blks_row = n_embd >> 5;
        for (int r = wave; r < 64; r += 8) {
            const int gm = m0 + r;
            if (gm < M) {
                if (blk0 < n_blks_row) {
                    store_wave32_q8_out(mixed_q8_out, q8_out_fmt, size_t(gm), blk0, n_embd, lane, smem.out[r][lane]);
                }
                if (blk1 < n_blks_row) {
                    store_wave32_q8_out(mixed_q8_out, q8_out_fmt, size_t(gm), blk1, n_embd, lane, smem.out[r][32 + lane]);
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_hc_combine_prefill_f4(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject_w,
    int M,
    int n_embd
) {
    const int n4 = n_embd >> 2;
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    const int m  = blockIdx.y;
    if (m >= M || d4 >= n4) return;

    const float4 b = reinterpret_cast<const float4*>(block_out + size_t(m) * n_embd)[d4];
    const float4 w = *reinterpret_cast<const float4*>(inject_w + size_t(m) * 4);
    const float ws[4] = { w.x, w.y, w.z, w.w };

    float* r_m = res_hc + size_t(m) * 4 * n_embd;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float4* rp = reinterpret_cast<float4*>(r_m + size_t(c) * n_embd) + d4;
        float4 rv = *rp;
        const float wc = ws[c];
        rv.x = fmaf(b.x, wc, rv.x);
        rv.y = fmaf(b.y, wc, rv.y);
        rv.z = fmaf(b.z, wc, rv.z);
        rv.w = fmaf(b.w, wc, rv.w);
        *rp = rv;
    }
}


// ============================================================================
// 2. GPU-Resident Token Embedding Gather + GPU PLE N-Gram Hash/Gather + Layer-1 PLE
// ============================================================================

__device__ __forceinline__ float decode_embd_elem_generic(
    const uint8_t* __restrict__ row_ptr,
    int embd_type,
    int d
) {
    if (embd_type == QWEN4_TYPE_BF16) {
        return bf16_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[d]);
    } else if (embd_type == QWEN4_TYPE_F16) {
        return fp16_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[d]);
    } else if (embd_type == QWEN4_TYPE_F32) {
        return reinterpret_cast<const float*>(row_ptr)[d];
    } else if (embd_type == QWEN4_TYPE_Q8_0) {
        const auto* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + (d >> 5);
        uint16_t dh;
        __builtin_memcpy(&dh, &blk->d, 2);
        return fp16_to_f32(dh) * static_cast<float>(blk->qs[d & 31]);
    } else if (embd_type == QWEN4_TYPE_ABYSS_Q5_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(row_ptr) + (d >> 7);
        const int sb = (d >> 5) & 3;
        const int s  = d & 31;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float sc = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float mn = -sc * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
        const uint32_t qh = blk->qh[sb];
        const uint32_t word = blk->qs[sb * 4 + ((s & 15) >> 2)];
        const uint32_t byte_v = (word >> ((s & 3) * 8)) & 0xFFu;
        const uint32_t nib = (s < 16) ? (byte_v & 0x0Fu) : (byte_v >> 4);
        const uint32_t hi  = (qh >> s) & 1u;
        return fmaf(sc, static_cast<float>(nib | (hi << 4)), mn);
    } else if (embd_type == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(row_ptr) + (d >> 7);
        const int sb = (d >> 5) & 3;
        const int s  = d & 31;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float sc = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float mn = -sc * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
        const uint32_t word = blk->qs[sb * 4 + ((s & 15) >> 2)];
        const uint32_t byte_v = (word >> ((s & 3) * 8)) & 0xFFu;
        const uint32_t nib = (s < 16) ? (byte_v & 0x0Fu) : (byte_v >> 4);
        return fmaf(sc, static_cast<float>(nib), mn);
    } else if (embd_type == QWEN4_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(row_ptr) + (d >> 5);
        const int s = d & 31;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const float sc = fp16_to_f32(uint16_t(dm));
        const float mn = fp16_to_f32(uint16_t(dm >> 16));
        const uint32_t word = blk->qs[(s & 15) >> 2];
        const uint32_t byte_v = (word >> ((s & 3) * 8)) & 0xFFu;
        const uint32_t nib = (s < 16) ? (byte_v & 0x0Fu) : (byte_v >> 4);
        const uint32_t hi  = (blk->qh >> s) & 1u;
        return fmaf(sc, static_cast<float>(nib | (hi << 4)), mn);
    } else if (embd_type == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(row_ptr) + (d >> 5);
        const int s = d & 31;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const float sc = fp16_to_f32(uint16_t(dm));
        const float mn = fp16_to_f32(uint16_t(dm >> 16));
        const uint32_t word = blk->qs[(s & 15) >> 2];
        const uint32_t byte_v = (word >> ((s & 3) * 8)) & 0xFFu;
        const uint32_t nib = (s < 16) ? (byte_v & 0x0Fu) : (byte_v >> 4);
        return fmaf(sc, static_cast<float>(nib), mn);
    } else if (embd_type == QWEN4_TYPE_Q4_0) {
        const auto* blk = reinterpret_cast<const block_q4_0*>(row_ptr) + (d >> 5);
        const int s = d & 31;
        uint16_t dh;
        __builtin_memcpy(&dh, &blk->d, 2);
        const uint8_t b = blk->qs[s & 15];
        const int nib = (s < 16) ? int(b & 0x0Fu) : int(b >> 4);
        return fp16_to_f32(dh) * static_cast<float>(nib - 8);
    } else if (embd_type == QWEN4_TYPE_IQ4_NL) {
        const auto* blk = reinterpret_cast<const block_iq4_nl*>(row_ptr) + (d >> 5);
        const int s = d & 31;
        uint16_t dh;
        __builtin_memcpy(&dh, &blk->d, 2);
        const uint8_t b = blk->qs[s & 15];
        const int nib = (s < 16) ? int(b & 0x0Fu) : int(b >> 4);
        return fp16_to_f32(dh) * static_cast<float>(Q4M_KVALUES_IQ4NL[nib]);
    } else if (embd_type == QWEN4_TYPE_Q4_K) {
        const auto* blk = reinterpret_cast<const block_q4_K*>(row_ptr) + (d >> 8);
        const int s  = d & 255;
        const int g  = s >> 6;          // 0..3 (64 elems each)
        const int gl = s & 63;          // 0..63
        const int sb = g * 2 + (gl >> 5);
        uint8_t sc_u, mn_u;
        get_scale_min_k4_ops(sb, blk->scales, sc_u, mn_u);
        uint16_t dh, dmh;
        __builtin_memcpy(&dh, &blk->d, 2);
        __builtin_memcpy(&dmh, &blk->dmin, 2);
        const float sc = fp16_to_f32(dh) * static_cast<float>(sc_u);
        const float mn = fp16_to_f32(dmh) * static_cast<float>(mn_u);
        const uint8_t b = blk->qs[g * 32 + (gl & 31)];
        const int nib = (gl < 32) ? int(b & 0x0Fu) : int(b >> 4);
        return fmaf(sc, static_cast<float>(nib), -mn);
    } else if (embd_type == QWEN4_TYPE_Q5_K) {
        const auto* blk = reinterpret_cast<const block_q5_K*>(row_ptr) + (d >> 8);
        const int s  = d & 255;
        const int g  = s >> 6;
        const int gl = s & 63;
        const int sb = g * 2 + (gl >> 5);
        uint8_t sc_u, mn_u;
        get_scale_min_k4_ops(sb, blk->scales, sc_u, mn_u);
        uint16_t dh, dmh;
        __builtin_memcpy(&dh, &blk->d, 2);
        __builtin_memcpy(&dmh, &blk->dmin, 2);
        const float sc = fp16_to_f32(dh) * static_cast<float>(sc_u);
        const float mn = fp16_to_f32(dmh) * static_cast<float>(mn_u);
        const uint8_t b = blk->qs[g * 32 + (gl & 31)];
        const int nib = (gl < 32) ? int(b & 0x0Fu) : int(b >> 4);
        const int hb  = ((blk->qh[gl & 31] >> sb) & 1) << 4;
        return fmaf(sc, static_cast<float>(nib | hb), -mn);
    } else if (embd_type == QWEN4_TYPE_Q6_K) {
        const auto* blk = reinterpret_cast<const block_q6_K*>(row_ptr) + (d >> 8);
        const int s   = d & 255;
        const int h128 = s >> 7;        // 0 or 1
        const int l128 = s & 127;       // 0..127
        const int q32  = l128 >> 5;     // 0..3
        const int l32  = l128 & 31;     // 0..31
        const uint8_t ql_b = blk->ql[h128 * 64 + ((q32 & 1) ? 32 : 0) + l32];
        const uint8_t qh_b = blk->qh[h128 * 32 + l32];
        const int lo4 = (q32 < 2) ? int(ql_b & 0x0Fu) : int(ql_b >> 4);
        const int hi2 = int((qh_b >> (q32 * 2)) & 0x03u) << 4;
        const int q6  = (lo4 | hi2) - 32;
        uint16_t dh;
        __builtin_memcpy(&dh, &blk->d, 2);
        return fp16_to_f32(dh) * static_cast<float>(blk->scales[s >> 4]) * static_cast<float>(q6);
    }
    return 0.0f;
}

// GPU-resident token embedding gather -> replicated [M, hc, n_embd] and/or flat [M, n_embd].
// Flagship Q8_0 fast path broadcasts 1 scale load per Wave32 + 32 coalesced int8 loads!
// grid((n_embd + 255) / 256, M), block(256)
__global__ __launch_bounds__(256)
void k_token_embd_gather(
    const uint8_t* __restrict__ tok_embd,
    int embd_type,
    size_t row_bytes,
    const uint32_t* __restrict__ token_ids,
    float* __restrict__ out_hc_opt,
    float* __restrict__ out_flat_opt,
    int M,
    int hc,
    int n_embd,
    int vocab_size
) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || d >= n_embd) return;

    const uint32_t raw_tok = token_ids[m];
    const uint32_t tok_id  = (raw_tok < static_cast<uint32_t>(vocab_size)) ? raw_tok : 0u;
    const uint8_t* row_ptr = tok_embd + size_t(tok_id) * row_bytes;

    float val;
    if (embd_type == QWEN4_TYPE_Q8_0) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const auto* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + (d >> 5);
        float sc = 0.0f;
        if (lane == 0) {
            uint16_t dh;
            __builtin_memcpy(&dh, &blk->d, 2);
            sc = fp16_to_f32(dh);
        }
        sc = __shfl(sc, 0, WAVE_SIZE);
        val = sc * static_cast<float>(blk->qs[lane]);
    } else {
        val = decode_embd_elem_generic(row_ptr, embd_type, d);
    }

    if (out_flat_opt != nullptr) {
        out_flat_opt[size_t(m) * n_embd + d] = val;
    }
    if (out_hc_opt != nullptr) {
        float* dst_hc = out_hc_opt + size_t(m) * hc * n_embd;
        for (int c = 0; c < hc; ++c) {
            dst_hc[size_t(c) * n_embd + d] = val;
        }
    }
}

// 1 Wave32 decodes ONE 128-dim PLE head row (64-bit size_t row byte offsets for >20 GiB table!)
// Writes 32 coalesced float4s (128 floats) into dst_head128!
__device__ __forceinline__ void decode_ple_head128_wave(
    const uint8_t* __restrict__ ple_table,
    int ple_table_type,
    uint64_t row_id,
    float* __restrict__ dst_head128,
    int lane
) {
    const int sub = lane >> 3; // 0..3 (which 32-elem block)
    const int sl  = lane & 7;  // 0..7 (4 elems per lane)
    float4 out4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (ple_table_type == QWEN4_TYPE_Q8_0) {
        // Flagship Q8_0: 4 x 34B = 136 B/row. 1 scalar d load per 8 lanes + 4B qs load!
        const auto* blks = reinterpret_cast<const block_q8_0*>(
            ple_table + size_t(row_id) * (4u * sizeof(block_q8_0)));
        float sc = 0.0f;
        if (sl == 0) {
            uint16_t dh;
            __builtin_memcpy(&dh, &blks[sub].d, 2);
            sc = fp16_to_f32(dh);
        }
        sc = __shfl(sc, sub * 8, WAVE_SIZE);
        uint32_t q4;
        __builtin_memcpy(&q4, blks[sub].qs + sl * 4, 4);
        const float4 f4 = unpack_i8x4_f32(q4);
        out4 = make_float4(f4.x * sc, f4.y * sc, f4.z * sc, f4.w * sc);
    } else if (ple_table_type == QWEN4_TYPE_IQ4_NL) {
        // IQ4_NL: 4 x 18B = 72 B/row. Low nibbles = elems 0..15, high nibbles = elems 16..31.
        const auto* blks = reinterpret_cast<const block_iq4_nl*>(
            ple_table + size_t(row_id) * (4u * sizeof(block_iq4_nl)));
        float sc = 0.0f;
        if (sl == 0) {
            uint16_t dh;
            __builtin_memcpy(&dh, &blks[sub].d, 2);
            sc = fp16_to_f32(dh);
        }
        sc = __shfl(sc, sub * 8, WAVE_SIZE);
        const int hi_half = sl >> 2;
        const int q_off   = (sl & 3) * 4;
        uint8_t b0 = blks[sub].qs[q_off + 0];
        uint8_t b1 = blks[sub].qs[q_off + 1];
        uint8_t b2 = blks[sub].qs[q_off + 2];
        uint8_t b3 = blks[sub].qs[q_off + 3];
        if (hi_half == 0) {
            out4 = make_float4(
                sc * static_cast<float>(Q4M_KVALUES_IQ4NL[b0 & 0x0Fu]),
                sc * static_cast<float>(Q4M_KVALUES_IQ4NL[b1 & 0x0Fu]),
                sc * static_cast<float>(Q4M_KVALUES_IQ4NL[b2 & 0x0Fu]),
                sc * static_cast<float>(Q4M_KVALUES_IQ4NL[b3 & 0x0Fu]));
        } else {
            out4 = make_float4(
                sc * static_cast<float>(Q4M_KVALUES_IQ4NL[b0 >> 4]),
                sc * static_cast<float>(Q4M_KVALUES_IQ4NL[b1 >> 4]),
                sc * static_cast<float>(Q4M_KVALUES_IQ4NL[b2 >> 4]),
                sc * static_cast<float>(Q4M_KVALUES_IQ4NL[b3 >> 4]));
        }
    } else if (ple_table_type == QWEN4_TYPE_BF16) {
        const auto* rp = reinterpret_cast<const uint16_t*>(ple_table + size_t(row_id) * (128u * 2u));
        const uint2 raw = *reinterpret_cast<const uint2*>(rp + lane * 4);
        out4 = make_float4(
            bf16_to_f32(uint16_t(raw.x)),       bf16_to_f32(uint16_t(raw.x >> 16)),
            bf16_to_f32(uint16_t(raw.y)),       bf16_to_f32(uint16_t(raw.y >> 16)));
    } else if (ple_table_type == QWEN4_TYPE_F16) {
        const auto* rp = reinterpret_cast<const uint16_t*>(ple_table + size_t(row_id) * (128u * 2u));
        const uint2 raw = *reinterpret_cast<const uint2*>(rp + lane * 4);
        out4 = make_float4(
            fp16_to_f32(uint16_t(raw.x)),       fp16_to_f32(uint16_t(raw.x >> 16)),
            fp16_to_f32(uint16_t(raw.y)),       fp16_to_f32(uint16_t(raw.y >> 16)));
    } else if (ple_table_type == QWEN4_TYPE_F32) {
        const auto* rp = reinterpret_cast<const float*>(ple_table + size_t(row_id) * (128u * 4u));
        out4 = *reinterpret_cast<const float4*>(rp + lane * 4);
    } else if (ple_table_type == QWEN4_TYPE_Q4_0) {
        const auto* blks = reinterpret_cast<const block_q4_0*>(
            ple_table + size_t(row_id) * (4u * sizeof(block_q4_0)));
        float sc = 0.0f;
        if (sl == 0) {
            uint16_t dh;
            __builtin_memcpy(&dh, &blks[sub].d, 2);
            sc = fp16_to_f32(dh);
        }
        sc = __shfl(sc, sub * 8, WAVE_SIZE);
        const int hi_half = sl >> 2;
        const int q_off   = (sl & 3) * 4;
        uint8_t b0 = blks[sub].qs[q_off + 0];
        uint8_t b1 = blks[sub].qs[q_off + 1];
        uint8_t b2 = blks[sub].qs[q_off + 2];
        uint8_t b3 = blks[sub].qs[q_off + 3];
        if (hi_half == 0) {
            out4 = make_float4(
                sc * static_cast<float>(int(b0 & 0x0Fu) - 8),
                sc * static_cast<float>(int(b1 & 0x0Fu) - 8),
                sc * static_cast<float>(int(b2 & 0x0Fu) - 8),
                sc * static_cast<float>(int(b3 & 0x0Fu) - 8));
        } else {
            out4 = make_float4(
                sc * static_cast<float>(int(b0 >> 4) - 8),
                sc * static_cast<float>(int(b1 >> 4) - 8),
                sc * static_cast<float>(int(b2 >> 4) - 8),
                sc * static_cast<float>(int(b3 >> 4) - 8));
        }
    }

    *reinterpret_cast<float4*>(dst_head128 + lane * 4) = out4;
}

__device__ __forceinline__ uint64_t ple_compute_row_id(
    uint32_t t0,
    uint32_t p1,
    uint32_t p2,
    uint32_t eos_token_id,
    int head,
    const int64_t* __restrict__ d_multipliers,
    const int64_t* __restrict__ d_vocab_sizes,
    const int64_t* __restrict__ d_offsets
) {
    // Exact HF modeling_qwen4_moe.py:839 EOS window boundary reset:
    // t0 == eos does NOT cut its own predecessor window!
    // If p1 == eos -> u1 = eos, u2 = eos; else u1 = p1, u2 = p2.
    const uint32_t u1 = p1;
    const uint32_t u2 = (p1 == eos_token_id) ? eos_token_id : p2;

    const uint64_t m0 = static_cast<uint64_t>(d_multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(d_multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(d_multipliers[2]);
    const uint64_t h2 = (uint64_t(t0) * m0) ^ (uint64_t(u1) * m1);
    const uint64_t hv = (head < 8) ? h2 : (h2 ^ (uint64_t(u2) * m2));
    const uint64_t vsz = static_cast<uint64_t>(d_vocab_sizes[head]);
    const uint64_t off = static_cast<uint64_t>(d_offsets[head]);
    return (vsz > 0u) ? ((hv % vsz) + off) : off;
}

// Single-launch race-free M=1 GPU PLE N-gram hash + gather + optional history advance!
// grid(1), block(512) = 16 waves = 16 heads! 100% HIP-Graph-safe!
__global__ __launch_bounds__(512)
void k_ple_ngram_gather_m1(
    const uint8_t* __restrict__ ple_table,
    int ple_table_type,
    const int64_t* __restrict__ d_multipliers,
    const int64_t* __restrict__ d_vocab_sizes,
    const int64_t* __restrict__ d_offsets,
    const uint32_t* __restrict__ d_tokens,
    uint32_t* __restrict__ d_hist,
    float* __restrict__ out_ple,
    uint32_t eos_token_id,
    int update_hist
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int head = tid >> 5;  // 0..15
    const int lane = tid & 31;

    const uint32_t t0 = d_tokens[0];
    const uint32_t p2 = d_hist[0];
    const uint32_t p1 = d_hist[1];

    const uint64_t row_id = ple_compute_row_id(
        t0, p1, p2, eos_token_id, head, d_multipliers, d_vocab_sizes, d_offsets);
    decode_ple_head128_wave(ple_table, ple_table_type, row_id, out_ple + size_t(head) * 128, lane);

    if (update_hist) {
        __syncthreads();
        if (tid == 0) {
            d_hist[0] = p1;
            d_hist[1] = t0;
        }
    }
}

// Multi-token (M > 1 verify or prefill T) GPU PLE N-gram hash + gather (reads d_hist read-only).
// grid(M, 4), block(128) = 4 waves/WG -> 4 x 4 = 16 heads per token!
__global__ __launch_bounds__(128)
void k_ple_ngram_gather_multi(
    const uint8_t* __restrict__ ple_table,
    int ple_table_type,
    const int64_t* __restrict__ d_multipliers,
    const int64_t* __restrict__ d_vocab_sizes,
    const int64_t* __restrict__ d_offsets,
    const uint32_t* __restrict__ d_tokens,
    const uint32_t* __restrict__ d_hist,
    float* __restrict__ out_ple,
    int M,
    uint32_t eos_token_id
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int head = static_cast<int>(blockIdx.y) * 4 + (tid >> 5);
    const int lane = tid & 31;
    if (m >= M || head >= 16) return;

    const uint32_t t0 = d_tokens[m];
    const uint32_t p1 = (m >= 1) ? d_tokens[m - 1] : d_hist[1];
    const uint32_t p2 = (m >= 2) ? d_tokens[m - 2] : ((m == 1) ? d_hist[1] : d_hist[0]);

    const uint64_t row_id = ple_compute_row_id(
        t0, p1, p2, eos_token_id, head, d_multipliers, d_vocab_sizes, d_offsets);
    decode_ple_head128_wave(
        ple_table, ple_table_type, row_id,
        out_ple + size_t(m) * 2048 + size_t(head) * 128, lane);
}

// Single-launch race-free Batched B=1..8 GPU PLE N-gram hash + gather + per-slot history advance!
// grid(B), block(512) = 16 waves = 16 heads per sequence!
__global__ __launch_bounds__(512)
void k_ple_ngram_gather_batched(
    const uint8_t* __restrict__ ple_table,
    int ple_table_type,
    const int64_t* __restrict__ d_multipliers,
    const int64_t* __restrict__ d_vocab_sizes,
    const int64_t* __restrict__ d_offsets,
    const uint32_t* __restrict__ d_tokens,
    uint32_t* __restrict__ d_hist_pool,
    const int32_t* __restrict__ d_slot_ids,
    float* __restrict__ out_ple,
    int B,
    uint32_t eos_token_id,
    int update_hist
) {
    const int b    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int head = tid >> 5;  // 0..15
    const int lane = tid & 31;
    if (b >= B) return;

    const int slot = d_slot_ids[b];
    uint32_t* hist = d_hist_pool + size_t(slot) * 2;
    const uint32_t t0 = d_tokens[b];
    const uint32_t p2 = hist[0];
    const uint32_t p1 = hist[1];

    const uint64_t row_id = ple_compute_row_id(
        t0, p1, p2, eos_token_id, head, d_multipliers, d_vocab_sizes, d_offsets);
    decode_ple_head128_wave(
        ple_table, ple_table_type, row_id,
        out_ple + size_t(b) * 2048 + size_t(head) * 128, lane);

    if (update_hist) {
        __syncthreads();
        if (tid == 0) {
            hist[0] = p1;
            hist[1] = t0;
        }
    }
}

__global__ __launch_bounds__(32)
void k_ple_hist_update_linear(
    uint32_t* __restrict__ d_hist,
    const uint32_t* __restrict__ d_tokens,
    int L
) {
    if (threadIdx.x != 0 || L <= 0) return;
    if (L == 1) {
        const uint32_t prev = d_hist[1];
        d_hist[0] = prev;
        d_hist[1] = d_tokens[0];
    } else {
        d_hist[0] = d_tokens[L - 2];
        d_hist[1] = d_tokens[L - 1];
    }
}

// Layer-1 PLE Gated Injection + RMSNorm (register-cached single-load fast path for n_embd=2048!)
// grid(M, hc), block(256)
__global__ __launch_bounds__(256)
void k_ple_gate_and_norm(
    const float* __restrict__ hidden,       // [M, hc, n_embd]
    const float* __restrict__ key,          // [M, hc, n_embd]
    const float* __restrict__ value,        // [M, n_embd]
    const float* __restrict__ w_norm_key,   // [hc * n_embd]
    const float* __restrict__ w_norm_query, // [hc * n_embd]
    const float* __restrict__ w_norm_conv,  // [hc * n_embd]
    float* __restrict__ gated_out,          // [M, hc, n_embd]
    float* __restrict__ norm_out,           // [M, hc, n_embd]
    int hc,
    int n_embd,
    float eps
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int c    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t mc_off = (size_t(m) * hc + c) * n_embd;
    const size_t w_off  = size_t(c) * n_embd;
    const float* h_row  = hidden + mc_off;
    const float* k_row  = key + mc_off;
    const float* v_row  = value + size_t(m) * n_embd;
    const float* wk_row = w_norm_key + w_off;
    const float* wq_row = w_norm_query + w_off;
    const float* wc_row = w_norm_conv + w_off;

    __shared__ float s_k[8];
    __shared__ float s_q[8];
    __shared__ float s_v[8];
    __shared__ float s_dot[8];
    __shared__ float s_gate[2];

    if (n_embd == 2048) {
        // Register-cached single load pass: 8 floats/thread for k, q, v -> 3x less DRAM traffic!
        float kr[8], qr[8], vr[8];
        float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int d = it * 256 + tid;
            const float kv = k_row[d];
            const float qv = h_row[d];
            const float vv = v_row[d];
            kr[it] = kv; qr[it] = qv; vr[it] = vv;
            sq_k = fmaf(kv, kv, sq_k);
            sq_q = fmaf(qv, qv, sq_q);
            sq_v = fmaf(vv, vv, sq_v);
        }
        sq_k = wave32_sum(sq_k);
        sq_q = wave32_sum(sq_q);
        sq_v = wave32_sum(sq_v);
        if (lane == 0) { s_k[wave] = sq_k; s_q[wave] = sq_q; s_v[wave] = sq_v; }
        __syncthreads();

        if (wave == 0) {
            float tk = wave32_sum((lane < 8) ? s_k[lane] : 0.0f);
            float tq = wave32_sum((lane < 8) ? s_q[lane] : 0.0f);
            float tv = wave32_sum((lane < 8) ? s_v[lane] : 0.0f);
            if (lane == 0) {
                s_k[0] = rsqrtf(tk * (1.0f / 2048.0f) + eps);
                s_q[0] = rsqrtf(tq * (1.0f / 2048.0f) + eps);
                s_v[0] = tv;
            }
        }
        __syncthreads();

        const float inv_k  = s_k[0];
        const float inv_q  = s_q[0];
        const float sum_v2 = s_v[0];

        float dot = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int d = it * 256 + tid;
            const float kn = kr[it] * inv_k * wk_row[d];
            const float qn = qr[it] * inv_q * wq_row[d];
            dot = fmaf(kn, qn, dot);
        }
        dot = wave32_sum(dot);
        if (lane == 0) s_dot[wave] = dot;
        __syncthreads();

        if (wave == 0) {
            float td = wave32_sum((lane < 8) ? s_dot[lane] : 0.0f);
            if (lane == 0) {
                const float s    = td * rsqrtf(2048.0f);
                const float sgn  = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
                const float mag  = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float gate = sigmoid_f32(sgn * mag);
                s_gate[0] = gate;
                s_gate[1] = rsqrtf((sum_v2 * gate * gate) * (1.0f / 2048.0f) + eps);
            }
        }
        __syncthreads();

        const float gate      = s_gate[0];
        const float inv_gated = s_gate[1];
        float* g_dst = gated_out + mc_off;
        float* n_dst = norm_out + mc_off;

        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int d = it * 256 + tid;
            const float g = vr[it] * gate;
            g_dst[d] = g;
            n_dst[d] = g * inv_gated * wc_row[d];
        }
        return;
    }

    float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kv = k_row[d];
        const float qv = h_row[d];
        const float vv = v_row[d];
        sq_k = fmaf(kv, kv, sq_k);
        sq_q = fmaf(qv, qv, sq_q);
        sq_v = fmaf(vv, vv, sq_v);
    }
    sq_k = wave32_sum(sq_k);
    sq_q = wave32_sum(sq_q);
    sq_v = wave32_sum(sq_v);
    if (lane == 0) { s_k[wave] = sq_k; s_q[wave] = sq_q; s_v[wave] = sq_v; }
    __syncthreads();

    if (wave == 0) {
        float tk = wave32_sum((lane < 8) ? s_k[lane] : 0.0f);
        float tq = wave32_sum((lane < 8) ? s_q[lane] : 0.0f);
        float tv = wave32_sum((lane < 8) ? s_v[lane] : 0.0f);
        if (lane == 0) {
            s_k[0] = rsqrtf(tk / float(n_embd) + eps);
            s_q[0] = rsqrtf(tq / float(n_embd) + eps);
            s_v[0] = tv;
        }
    }
    __syncthreads();

    const float inv_k  = s_k[0];
    const float inv_q  = s_q[0];
    const float sum_v2 = s_v[0];

    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kn = k_row[d] * inv_k * wk_row[d];
        const float qn = h_row[d] * inv_q * wq_row[d];
        dot = fmaf(kn, qn, dot);
    }
    dot = wave32_sum(dot);
    if (lane == 0) s_dot[wave] = dot;
    __syncthreads();

    if (wave == 0) {
        float td = wave32_sum((lane < 8) ? s_dot[lane] : 0.0f);
        if (lane == 0) {
            const float s    = td * rsqrtf(float(n_embd));
            const float sgn  = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const float mag  = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float gate = sigmoid_f32(sgn * mag);
            s_gate[0] = gate;
            s_gate[1] = rsqrtf((sum_v2 * gate * gate) / float(n_embd) + eps);
        }
    }
    __syncthreads();

    const float gate      = s_gate[0];
    const float inv_gated = s_gate[1];
    float* g_dst = gated_out + mc_off;
    float* n_dst = norm_out + mc_off;

    for (int d = tid; d < n_embd; d += 256) {
        const float g = v_row[d] * gate;
        g_dst[d] = g;
        n_dst[d] = g * inv_gated * wc_row[d];
    }
}

__device__ __forceinline__ float load_conv_w_elem(const void* w_conv1d, int conv_w_type, size_t idx) {
    if (conv_w_type == QWEN4_TYPE_F32) {
        return static_cast<const float*>(w_conv1d)[idx];
    } else if (conv_w_type == QWEN4_TYPE_F16) {
        return fp16_to_f32(static_cast<const uint16_t*>(w_conv1d)[idx]);
    } else {
        return bf16_to_f32(static_cast<const uint16_t*>(w_conv1d)[idx]);
    }
}

__global__ __launch_bounds__(256)
void k_ple_dilated_conv_add(
    const float* __restrict__ hidden,
    const float* __restrict__ gated,
    const float* __restrict__ norm_in,
    const void* __restrict__ w_conv1d,
    int conv_w_type,
    const float* __restrict__ conv_hist,
    float* __restrict__ out_hc,
    int M,
    int hc_dim,
    int kern,
    int dilation,
    int hist
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (ch >= hc_dim) return;

    const int t0    = static_cast<int>(blockIdx.y) * 64;
    const int t_end = min(M, t0 + 64);

    float w[8];
    for (int k = 0; k < kern; ++k) {
        w[k] = load_conv_w_elem(w_conv1d, conv_w_type, size_t(ch) * kern + k);
    }

    for (int t = t0; t < t_end; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            const int p_idx = hist + t - (kern - 1 - k) * dilation;
            const float x_val = (p_idx < hist)
                ? conv_hist[size_t(p_idx) * hc_dim + ch]
                : norm_in[size_t(p_idx - hist) * hc_dim + ch];
            acc = fmaf(x_val, w[k], acc);
        }
        const size_t off = size_t(t) * hc_dim + ch;
        out_hc[off] = hidden[off] + (gated[off] + silu_f32(acc));
    }
}

__global__ __launch_bounds__(256)
void k_ple_conv_hist_update(
    float* __restrict__ conv_hist,
    const float* __restrict__ norm_in,
    int hc_dim,
    int hist_len,
    int L
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (ch >= hc_dim) return;

    float nh[16];
    for (int i = 0; i < hist_len; ++i) {
        const int src = L + i;
        nh[i] = (src < hist_len)
            ? conv_hist[size_t(src) * hc_dim + ch]
            : norm_in[size_t(src - hist_len) * hc_dim + ch];
    }
    for (int i = 0; i < hist_len; ++i) {
        conv_hist[size_t(i) * hc_dim + ch] = nh[i];
    }
}

__global__ __launch_bounds__(256)
void k_ple_dilated_conv_add_update_batched(
    const float* __restrict__ hidden,
    const float* __restrict__ gated,
    const float* __restrict__ norm_in,
    const void* __restrict__ w_conv1d,
    int conv_w_type,
    float* __restrict__ conv_hist_pool,
    size_t hist_slot_stride_floats,
    const int32_t* __restrict__ d_slot_ids,
    float* __restrict__ out_hc,
    int B,
    int hc_dim,
    int kern,
    int dilation,
    int hist,
    int update_hist
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int b  = static_cast<int>(blockIdx.y);
    if (b >= B || ch >= hc_dim) return;

    const int slot = d_slot_ids[b];
    float* conv_hist = conv_hist_pool + size_t(slot) * hist_slot_stride_floats;

    const size_t off = size_t(b) * hc_dim + ch;
    const float cur_norm = norm_in[off];

    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        const float wk = load_conv_w_elem(w_conv1d, conv_w_type, size_t(ch) * kern + k);
        const int p_idx = hist - (kern - 1 - k) * dilation;
        const float x_val = (p_idx < hist)
            ? conv_hist[size_t(p_idx) * hc_dim + ch]
            : cur_norm;
        acc = fmaf(x_val, wk, acc);
    }
    out_hc[off] = hidden[off] + (gated[off] + silu_f32(acc));

    if (update_hist && hist > 0) {
        float nh[16];
        for (int i = 0; i < hist - 1; ++i) {
            nh[i] = conv_hist[size_t(i + 1) * hc_dim + ch];
        }
        nh[hist - 1] = cur_norm;
        for (int i = 0; i < hist; ++i) {
            conv_hist[size_t(i) * hc_dim + ch] = nh[i];
        }
    }
}

// ============================================================================
// 3. 30L Gated DeltaNet (16K / 32V / D=128, QKV=8192, VAL=4096, conv=4, sigmoid(z))
//    P0 CRITICAL: Direct HF repeat_interleave(2) mapping `kh = vh >> 1` EVERYWHERE!
//    0.0 ULP determinism: `#pragma clang fp reassociate(off)` on k_sq, sk, and o_acc
//    across serial M=1, verify M<=8, batched B<=8, and commit L!
// ============================================================================

template <bool UPDATE_HIST>
__global__ __launch_bounds__(256)
void k_dn_conv1d_small(
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    int conv_dim,
    int T
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (ch >= conv_dim) return;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + size_t(ch) * 4);
    float h0 = conv_hist[size_t(0) * conv_dim + ch];
    float h1 = conv_hist[size_t(1) * conv_dim + ch];
    float h2 = conv_hist[size_t(2) * conv_dim + ch];

    for (int t = 0; t < T; ++t) {
        const size_t off = size_t(t) * conv_dim + ch;
        const float x = qkv[off];
        const float y = fmaf(h0, w.x, fmaf(h1, w.y, fmaf(h2, w.z, x * w.w)));
        conv_out[off] = silu_f32(y);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    if constexpr (UPDATE_HIST) {
        conv_hist[size_t(0) * conv_dim + ch] = h0;
        conv_hist[size_t(1) * conv_dim + ch] = h1;
        conv_hist[size_t(2) * conv_dim + ch] = h2;
    }
}

__global__ __launch_bounds__(256)
void k_dn_conv1d_prefill_tiled(
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    int conv_dim,
    int T
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (ch >= conv_dim) return;

    const int t0    = static_cast<int>(blockIdx.y) * 64;
    const int t_end = min(T, t0 + 64);

    const float4 w = *reinterpret_cast<const float4*>(conv_w + size_t(ch) * 4);

    float h0, h1, h2;
    if (t0 == 0) {
        h0 = conv_hist[size_t(0) * conv_dim + ch];
        h1 = conv_hist[size_t(1) * conv_dim + ch];
        h2 = conv_hist[size_t(2) * conv_dim + ch];
    } else {
        h0 = (t0 >= 3) ? qkv[size_t(t0 - 3) * conv_dim + ch] : conv_hist[size_t(t0) * conv_dim + ch];
        h1 = (t0 >= 2) ? qkv[size_t(t0 - 2) * conv_dim + ch] : conv_hist[size_t(t0 + 1) * conv_dim + ch];
        h2 = qkv[size_t(t0 - 1) * conv_dim + ch];
    }

    for (int t = t0; t < t_end; ++t) {
        const size_t off = size_t(t) * conv_dim + ch;
        const float x = qkv[off];
        const float y = fmaf(h0, w.x, fmaf(h1, w.y, fmaf(h2, w.z, x * w.w)));
        conv_out[off] = silu_f32(y);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

__global__ __launch_bounds__(256)
void k_dn_conv1d_hist_tail(
    float* __restrict__ conv_hist,
    const float* __restrict__ qkv,
    int conv_dim,
    int T
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (ch >= conv_dim) return;
    conv_hist[size_t(0) * conv_dim + ch] = qkv[size_t(T - 3) * conv_dim + ch];
    conv_hist[size_t(1) * conv_dim + ch] = qkv[size_t(T - 2) * conv_dim + ch];
    conv_hist[size_t(2) * conv_dim + ch] = qkv[size_t(T - 1) * conv_dim + ch];
}

__global__ __launch_bounds__(256)
void k_dn_conv1d_commit_batched(
    float* __restrict__ conv_hist_all,
    const float* __restrict__ qkv_mixed_all,
    int conv_dim,
    size_t hist_layer_stride,
    size_t qkv_layer_stride,
    int L
) {
    const int ch    = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    if (ch >= conv_dim) return;

    float* hist      = conv_hist_all + size_t(layer) * hist_layer_stride;
    const float* qkv = qkv_mixed_all + size_t(layer) * qkv_layer_stride;

    float h0 = hist[size_t(0) * conv_dim + ch];
    float h1 = hist[size_t(1) * conv_dim + ch];
    float h2 = hist[size_t(2) * conv_dim + ch];

    if (L == 1) {
        h0 = h1; h1 = h2; h2 = qkv[ch];
    } else if (L == 2) {
        h0 = h2;
        h1 = qkv[size_t(0) * conv_dim + ch];
        h2 = qkv[size_t(1) * conv_dim + ch];
    } else {
        h0 = qkv[size_t(L - 3) * conv_dim + ch];
        h1 = qkv[size_t(L - 2) * conv_dim + ch];
        h2 = qkv[size_t(L - 1) * conv_dim + ch];
    }

    hist[size_t(0) * conv_dim + ch] = h0;
    hist[size_t(1) * conv_dim + ch] = h1;
    hist[size_t(2) * conv_dim + ch] = h2;
}

template <bool UPDATE_HIST>
__global__ __launch_bounds__(256)
void k_dn_conv1d_batched(
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_hist_pool,
    size_t hist_slot_stride_floats,
    size_t hist_layer_off_floats,
    const int32_t* __restrict__ d_slot_ids,
    float* __restrict__ conv_out,
    int conv_dim,
    int B
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int b  = static_cast<int>(blockIdx.y);
    if (b >= B || ch >= conv_dim) return;

    const int slot = d_slot_ids[b];
    float* conv_hist = conv_hist_pool + size_t(slot) * hist_slot_stride_floats + hist_layer_off_floats;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + size_t(ch) * 4);
    const float h0 = conv_hist[size_t(0) * conv_dim + ch];
    const float h1 = conv_hist[size_t(1) * conv_dim + ch];
    const float h2 = conv_hist[size_t(2) * conv_dim + ch];

    const size_t off = size_t(b) * conv_dim + ch;
    const float x = qkv[off];
    const float y = fmaf(h0, w.x, fmaf(h1, w.y, fmaf(h2, w.z, x * w.w)));
    conv_out[off] = silu_f32(y);

    if constexpr (UPDATE_HIST) {
        conv_hist[size_t(0) * conv_dim + ch] = h1;
        conv_hist[size_t(1) * conv_dim + ch] = h2;
        conv_hist[size_t(2) * conv_dim + ch] = x;
    }
}

template <bool STATE_F16>
__device__ __forceinline__ void dn_load_state_tile(
    const void* __restrict__ state_vh_raw,
    int col_block,
    float s_stage[128][17],
    float s_reg[16]
) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;

    if constexpr (!STATE_F16) {
        const auto* st = static_cast<const float*>(state_vh_raw);
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx4 = iter * 128 + tid;
            const int r    = idx4 >> 2;
            const int c4   = (idx4 & 3) * 4;
            const float4 v = *reinterpret_cast<const float4*>(&st[size_t(r) * 128 + col_block + c4]);
            s_stage[r][c4 + 0] = v.x;
            s_stage[r][c4 + 1] = v.y;
            s_stage[r][c4 + 2] = v.z;
            s_stage[r][c4 + 3] = v.w;
        }
    } else {
        const auto* st = static_cast<const _Float16*>(state_vh_raw);
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx4 = iter * 128 + tid;
            const int r    = idx4 >> 2;
            const int c4   = (idx4 & 3) * 4;
            const uint64_t raw = *reinterpret_cast<const uint64_t*>(&st[size_t(r) * 128 + col_block + c4]);
            uint16_t h[4];
            __builtin_memcpy(h, &raw, 8);
            s_stage[r][c4 + 0] = fp16_to_f32(h[0]);
            s_stage[r][c4 + 1] = fp16_to_f32(h[1]);
            s_stage[r][c4 + 2] = fp16_to_f32(h[2]);
            s_stage[r][c4 + 3] = fp16_to_f32(h[3]);
        }
    }
    __syncthreads();

    const int v_local = wave * 4 + v_sub;
    const int k_base  = k_sub * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_reg[i] = s_stage[k_base + i][v_local];
    }
    __syncthreads();
}

template <bool STATE_F16>
__device__ __forceinline__ void dn_store_state_tile(
    void* __restrict__ state_vh_raw,
    int col_block,
    float s_stage[128][17],
    const float s_reg[16]
) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;

    const int v_local = wave * 4 + v_sub;
    const int k_base  = k_sub * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_stage[k_base + i][v_local] = s_reg[i];
    }
    __syncthreads();

    if constexpr (!STATE_F16) {
        auto* st = static_cast<float*>(state_vh_raw);
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx4 = iter * 128 + tid;
            const int r    = idx4 >> 2;
            const int c4   = (idx4 & 3) * 4;
            const float4 v = make_float4(
                s_stage[r][c4 + 0], s_stage[r][c4 + 1], s_stage[r][c4 + 2], s_stage[r][c4 + 3]);
            *reinterpret_cast<float4*>(&st[size_t(r) * 128 + col_block + c4]) = v;
        }
    } else {
        auto* st = static_cast<_Float16*>(state_vh_raw);
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx4 = iter * 128 + tid;
            const int r    = idx4 >> 2;
            const int c4   = (idx4 & 3) * 4;
            uint16_t h[4] = {
                fp32_to_fp16(s_stage[r][c4 + 0]), fp32_to_fp16(s_stage[r][c4 + 1]),
                fp32_to_fp16(s_stage[r][c4 + 2]), fp32_to_fp16(s_stage[r][c4 + 3])
            };
            uint64_t raw;
            __builtin_memcpy(&raw, h, 8);
            *reinterpret_cast<uint64_t*>(&st[size_t(r) * 128 + col_block + c4]) = raw;
        }
    }
}

// Column-parallel register-held FP32 recurrence (serial M=1 & verify M<=32)
// CRITICAL P0: kh = vh >> 1 (direct HF repeat_interleave(2): 0,1->K0, 2,3->K1, ..., 30,31->K15!)
// grid(32 v_heads, 8 col_blocks), block(128)
template <bool STATE_F16, bool UPDATE_STATE>
__global__ __launch_bounds__(128, 4)
void k_dn_recurrence_core(
    const float* __restrict__ conv_out,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    void* __restrict__ state_raw,
    float* __restrict__ o_out,
    int T,
    float eps
) {
    const int vh        = static_cast<int>(blockIdx.x);
    const int kh        = vh >> 1; // P0 CRITICAL: HF repeat_interleave(2)!
    const int col_block = static_cast<int>(blockIdx.y) * 16;

    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;
    const int col   = col_block + wave * 4 + v_sub;

    __shared__ union {
        float stage[128][17];
        struct {
            alignas(16) float q[8][128];
            alignas(16) float k[8][128];
        } qk;
    } smem;
    __shared__ float s_v[8][16];
    __shared__ float s_decay[8];
    __shared__ float s_beta[8];

    const size_t vh_bytes = size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM) * (STATE_F16 ? 2u : 4u);
    void* state_vh = static_cast<uint8_t*>(state_raw) + vh_bytes;
    float s[16];
    dn_load_state_tile<STATE_F16>(state_vh, col_block, smem.stage, s);

    const float dt_b   = ssm_dt_bias[vh];
    const float a_val  = ssm_a[vh];
    const float eps_sq = eps * eps;

    for (int t_base = 0; t_base < T; t_base += 8) {
        const int n_cur = min(8, T - t_base);

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b = pass * 4 + wave;
            if (b < n_cur) {
                const int t = t_base + b;
                const float* qkv_t = conv_out + size_t(t) * DN_QKV_DIM;
                const float4 q4 = *reinterpret_cast<const float4*>(&qkv_t[kh * 128 + lane * 4]);
                const float4 k4 = *reinterpret_cast<const float4*>(&qkv_t[2048 + kh * 128 + lane * 4]);

                float q_sq, k_sq;
                {
                    #pragma clang fp reassociate(off)
                    q_sq = fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
                    k_sq = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
                    q_sq = wave32_sum(q_sq);
                    k_sq = wave32_sum(k_sq);
                }

                const float q_scale = rsqrtf(fmaxf(q_sq, eps_sq)) * DN_INV_SQRT_D;
                const float k_scale = rsqrtf(fmaxf(k_sq, eps_sq));

                *reinterpret_cast<float4*>(&smem.qk.q[b][lane * 4]) =
                    make_float4(q4.x * q_scale, q4.y * q_scale, q4.z * q_scale, q4.w * q_scale);
                *reinterpret_cast<float4*>(&smem.qk.k[b][lane * 4]) =
                    make_float4(k4.x * k_scale, k4.y * k_scale, k4.z * k_scale, k4.w * k_scale);

                if (lane < 16) {
                    s_v[b][lane] = qkv_t[4096 + vh * 128 + col_block + lane];
                }
                if (lane == 0) {
                    const float a_in = alpha_raw[size_t(t) * DN_V_HEADS + vh] + dt_b;
                    const float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
                    s_decay[b] = expf(a_val * sp);
                    s_beta[b]  = sigmoid_f32(beta_raw[size_t(t) * DN_V_HEADS + vh]);
                }
            }
        }
        __syncthreads();

        for (int b = 0; b < n_cur; ++b) {
            const float decay = s_decay[b];
            const float beta  = s_beta[b];
            const float v_val = s_v[b][wave * 4 + v_sub];
            const float4* k_ptr4 = reinterpret_cast<const float4*>(&smem.qk.k[b][k_sub * 16]);
            const float4* q_ptr4 = reinterpret_cast<const float4*>(&smem.qk.q[b][k_sub * 16]);

            float sk = 0.0f;
            {
                #pragma clang fp reassociate(off)
                #pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    const float4 kv = k_ptr4[c4];
                    const int i = c4 * 4;
                    s[i + 0] *= decay; sk = fmaf(s[i + 0], kv.x, sk);
                    s[i + 1] *= decay; sk = fmaf(s[i + 1], kv.y, sk);
                    s[i + 2] *= decay; sk = fmaf(s[i + 2], kv.z, sk);
                    s[i + 3] *= decay; sk = fmaf(s[i + 3], kv.w, sk);
                }
                sk = k8_sum(sk);
            }
            const float delta = beta * (v_val - sk);

            float o_acc = 0.0f;
            {
                #pragma clang fp reassociate(off)
                #pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    const float4 kv = k_ptr4[c4];
                    const float4 qv = q_ptr4[c4];
                    const int i = c4 * 4;
                    s[i + 0] = fmaf(kv.x, delta, s[i + 0]); o_acc = fmaf(s[i + 0], qv.x, o_acc);
                    s[i + 1] = fmaf(kv.y, delta, s[i + 1]); o_acc = fmaf(s[i + 1], qv.y, o_acc);
                    s[i + 2] = fmaf(kv.z, delta, s[i + 2]); o_acc = fmaf(s[i + 2], qv.z, o_acc);
                    s[i + 3] = fmaf(kv.w, delta, s[i + 3]); o_acc = fmaf(s[i + 3], qv.w, o_acc);
                }
                o_acc = k8_sum(o_acc);
            }

            if (k_sub == 0) {
                o_out[size_t(t_base + b) * DN_VAL_DIM + vh * DN_HEAD_DIM + col] = o_acc;
            }
        }
        __syncthreads();
    }

    if constexpr (UPDATE_STATE) {
        dn_store_state_tile<STATE_F16>(state_vh, col_block, smem.stage, s);
    }
}

// Ping-pong zero-copy verify recurrence: reads state_in_raw (untouched!) and writes
// final post-T state directly to state_out_raw (0.00 ms pointer flip on full-accept!).
// grid(32 v_heads, 8 col_blocks), block(128)
template <bool STATE_F16>
__global__ __launch_bounds__(128, 4)
void k_dn_recurrence_core_pingpong(
    const float* __restrict__ conv_out,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    const void* __restrict__ state_in_raw,
    void* __restrict__ state_out_raw,
    float* __restrict__ o_out,
    int T,
    float eps
) {
    const int vh        = static_cast<int>(blockIdx.x);
    const int kh        = vh >> 1; // P0 CRITICAL: HF repeat_interleave(2)!
    const int col_block = static_cast<int>(blockIdx.y) * 16;

    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;
    const int col   = col_block + wave * 4 + v_sub;

    __shared__ union {
        float stage[128][17];
        struct {
            alignas(16) float q[8][128];
            alignas(16) float k[8][128];
        } qk;
    } smem;
    __shared__ float s_v[8][16];
    __shared__ float s_decay[8];
    __shared__ float s_beta[8];

    const size_t vh_bytes = size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM) * (STATE_F16 ? 2u : 4u);
    const void* state_in_vh = static_cast<const uint8_t*>(state_in_raw) + vh_bytes;
    void* state_out_vh      = static_cast<uint8_t*>(state_out_raw) + vh_bytes;
    float s[16];
    dn_load_state_tile<STATE_F16>(state_in_vh, col_block, smem.stage, s);

    const float dt_b   = ssm_dt_bias[vh];
    const float a_val  = ssm_a[vh];
    const float eps_sq = eps * eps;

    for (int t_base = 0; t_base < T; t_base += 8) {
        const int n_cur = min(8, T - t_base);

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b = pass * 4 + wave;
            if (b < n_cur) {
                const int t = t_base + b;
                const float* qkv_t = conv_out + size_t(t) * DN_QKV_DIM;
                const float4 q4 = *reinterpret_cast<const float4*>(&qkv_t[kh * 128 + lane * 4]);
                const float4 k4 = *reinterpret_cast<const float4*>(&qkv_t[2048 + kh * 128 + lane * 4]);

                float q_sq, k_sq;
                {
                    #pragma clang fp reassociate(off)
                    q_sq = fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
                    k_sq = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
                    q_sq = wave32_sum(q_sq);
                    k_sq = wave32_sum(k_sq);
                }

                const float q_scale = rsqrtf(fmaxf(q_sq, eps_sq)) * DN_INV_SQRT_D;
                const float k_scale = rsqrtf(fmaxf(k_sq, eps_sq));

                *reinterpret_cast<float4*>(&smem.qk.q[b][lane * 4]) =
                    make_float4(q4.x * q_scale, q4.y * q_scale, q4.z * q_scale, q4.w * q_scale);
                *reinterpret_cast<float4*>(&smem.qk.k[b][lane * 4]) =
                    make_float4(k4.x * k_scale, k4.y * k_scale, k4.z * k_scale, k4.w * k_scale);

                if (lane < 16) {
                    s_v[b][lane] = qkv_t[4096 + vh * 128 + col_block + lane];
                }
                if (lane == 0) {
                    const float a_in = alpha_raw[size_t(t) * DN_V_HEADS + vh] + dt_b;
                    const float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
                    s_decay[b] = expf(a_val * sp);
                    s_beta[b]  = sigmoid_f32(beta_raw[size_t(t) * DN_V_HEADS + vh]);
                }
            }
        }
        __syncthreads();

        for (int b = 0; b < n_cur; ++b) {
            const float decay = s_decay[b];
            const float beta  = s_beta[b];
            const float v_val = s_v[b][wave * 4 + v_sub];
            const float4* k_ptr4 = reinterpret_cast<const float4*>(&smem.qk.k[b][k_sub * 16]);
            const float4* q_ptr4 = reinterpret_cast<const float4*>(&smem.qk.q[b][k_sub * 16]);

            float sk = 0.0f;
            {
                #pragma clang fp reassociate(off)
                #pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    const float4 kv = k_ptr4[c4];
                    const int i = c4 * 4;
                    s[i + 0] *= decay; sk = fmaf(s[i + 0], kv.x, sk);
                    s[i + 1] *= decay; sk = fmaf(s[i + 1], kv.y, sk);
                    s[i + 2] *= decay; sk = fmaf(s[i + 2], kv.z, sk);
                    s[i + 3] *= decay; sk = fmaf(s[i + 3], kv.w, sk);
                }
                sk = k8_sum(sk);
            }
            const float delta = beta * (v_val - sk);

            float o_acc = 0.0f;
            {
                #pragma clang fp reassociate(off)
                #pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    const float4 kv = k_ptr4[c4];
                    const float4 qv = q_ptr4[c4];
                    const int i = c4 * 4;
                    s[i + 0] = fmaf(kv.x, delta, s[i + 0]); o_acc = fmaf(s[i + 0], qv.x, o_acc);
                    s[i + 1] = fmaf(kv.y, delta, s[i + 1]); o_acc = fmaf(s[i + 1], qv.y, o_acc);
                    s[i + 2] = fmaf(kv.z, delta, s[i + 2]); o_acc = fmaf(s[i + 2], qv.z, o_acc);
                    s[i + 3] = fmaf(kv.w, delta, s[i + 3]); o_acc = fmaf(s[i + 3], qv.w, o_acc);
                }
                o_acc = k8_sum(o_acc);
            }

            if (k_sub == 0) {
                o_out[size_t(t_base + b) * DN_VAL_DIM + vh * DN_HEAD_DIM + col] = o_acc;
            }
        }
        __syncthreads();
    }

    dn_store_state_tile<STATE_F16>(state_out_vh, col_block, smem.stage, s);
}

// Batched B=1..8 30L Gated DeltaNet S-matrix recurrence (1 independent token per seq, per-slot S!)
// CRITICAL P0: kh = vh >> 1 (direct HF repeat_interleave(2)!)
// grid(32 v_heads, 8 col_blocks, B), block(128)
template <bool STATE_F16, bool UPDATE_STATE>
__global__ __launch_bounds__(128, 4)
void k_dn_recurrence_batched(
    const float* __restrict__ conv_out,      // [B, 8192]
    const float* __restrict__ alpha_raw,     // [B, 32]
    const float* __restrict__ beta_raw,      // [B, 32]
    const float* __restrict__ ssm_dt_bias,   // [32]
    const float* __restrict__ ssm_a,         // [32]
    void* __restrict__ state_pool,           // [max_slots, 30, 32, 128, 128]
    size_t state_slot_stride_bytes,
    size_t state_layer_off_bytes,
    const int32_t* __restrict__ d_slot_ids,  // [B]
    float* __restrict__ o_out,               // [B, 4096]
    int B,
    float eps
) {
    const int vh        = static_cast<int>(blockIdx.x);
    const int col_block = static_cast<int>(blockIdx.y) * 16;
    const int b         = static_cast<int>(blockIdx.z);
    if (b >= B) return;

    const int kh    = vh >> 1; // P0 CRITICAL: HF repeat_interleave(2)!
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;
    const int col   = col_block + wave * 4 + v_sub;

    __shared__ union {
        float stage[128][17];
        struct {
            alignas(16) float q[128];
            alignas(16) float k[128];
        } qk;
    } smem;
    __shared__ float s_v[16];
    __shared__ float s_decay;
    __shared__ float s_beta;

    const int slot = d_slot_ids[b];
    const size_t vh_bytes = size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM) * (STATE_F16 ? 2u : 4u);
    void* state_vh = static_cast<uint8_t*>(state_pool)
        + size_t(slot) * state_slot_stride_bytes + state_layer_off_bytes + vh_bytes;

    float s[16];
    dn_load_state_tile<STATE_F16>(state_vh, col_block, smem.stage, s);

    if (wave == 0) {
        const float eps_sq = eps * eps;
        const float* qkv_b = conv_out + size_t(b) * DN_QKV_DIM;
        const float4 q4 = *reinterpret_cast<const float4*>(&qkv_b[kh * 128 + lane * 4]);
        const float4 k4 = *reinterpret_cast<const float4*>(&qkv_b[2048 + kh * 128 + lane * 4]);

        float q_sq, k_sq;
        {
            #pragma clang fp reassociate(off)
            q_sq = fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
            k_sq = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
            q_sq = wave32_sum(q_sq);
            k_sq = wave32_sum(k_sq);
        }

        const float q_scale = rsqrtf(fmaxf(q_sq, eps_sq)) * DN_INV_SQRT_D;
        const float k_scale = rsqrtf(fmaxf(k_sq, eps_sq));

        *reinterpret_cast<float4*>(&smem.qk.q[lane * 4]) =
            make_float4(q4.x * q_scale, q4.y * q_scale, q4.z * q_scale, q4.w * q_scale);
        *reinterpret_cast<float4*>(&smem.qk.k[lane * 4]) =
            make_float4(k4.x * k_scale, k4.y * k_scale, k4.z * k_scale, k4.w * k_scale);

        if (lane < 16) s_v[lane] = qkv_b[4096 + vh * 128 + col_block + lane];
        if (lane == 0) {
            const float a_in = alpha_raw[size_t(b) * DN_V_HEADS + vh] + ssm_dt_bias[vh];
            const float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
            s_decay = expf(ssm_a[vh] * sp);
            s_beta  = sigmoid_f32(beta_raw[size_t(b) * DN_V_HEADS + vh]);
        }
    }
    __syncthreads();

    const float decay = s_decay;
    const float beta  = s_beta;
    const float v_val = s_v[wave * 4 + v_sub];
    const float4* k_ptr4 = reinterpret_cast<const float4*>(&smem.qk.k[k_sub * 16]);
    const float4* q_ptr4 = reinterpret_cast<const float4*>(&smem.qk.q[k_sub * 16]);

    float sk = 0.0f;
    {
        #pragma clang fp reassociate(off)
        #pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            const float4 kv = k_ptr4[c4];
            const int i = c4 * 4;
            s[i + 0] *= decay; sk = fmaf(s[i + 0], kv.x, sk);
            s[i + 1] *= decay; sk = fmaf(s[i + 1], kv.y, sk);
            s[i + 2] *= decay; sk = fmaf(s[i + 2], kv.z, sk);
            s[i + 3] *= decay; sk = fmaf(s[i + 3], kv.w, sk);
        }
        sk = k8_sum(sk);
    }
    const float delta = beta * (v_val - sk);

    float o_acc = 0.0f;
    {
        #pragma clang fp reassociate(off)
        #pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            const float4 kv = k_ptr4[c4];
            const float4 qv = q_ptr4[c4];
            const int i = c4 * 4;
            s[i + 0] = fmaf(kv.x, delta, s[i + 0]); o_acc = fmaf(s[i + 0], qv.x, o_acc);
            s[i + 1] = fmaf(kv.y, delta, s[i + 1]); o_acc = fmaf(s[i + 1], qv.y, o_acc);
            s[i + 2] = fmaf(kv.z, delta, s[i + 2]); o_acc = fmaf(s[i + 2], qv.z, o_acc);
            s[i + 3] = fmaf(kv.w, delta, s[i + 3]); o_acc = fmaf(s[i + 3], qv.w, o_acc);
        }
        o_acc = k8_sum(o_acc);
    }

    if (k_sub == 0) {
        o_out[size_t(b) * DN_VAL_DIM + vh * DN_HEAD_DIM + col] = o_acc;
    }
    __syncthreads();

    if constexpr (UPDATE_STATE) {
        dn_store_state_tile<STATE_F16>(state_vh, col_block, smem.stage, s);
    }
}

// In-place SSM RMSNormGated: raw 1-centered ssm_norm_w[128] (NOT 1+w!) and SIGMOID(z_gate)!
// grid(32, ceil(T/4)), block(128)
__global__ __launch_bounds__(128)
void k_dn_ssm_norm_sigmoid_inplace(
    float* __restrict__ core_io,
    const float* __restrict__ z_gate,
    const float* __restrict__ ssm_norm_w,
    int T,
    float eps
) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int vh   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y) * 4 + wave;
    if (vh >= DN_V_HEADS || t >= T) return;

    const size_t base = size_t(t) * DN_VAL_DIM + size_t(vh) * DN_HEAD_DIM + size_t(lane) * 4;
    const float4 o4 = *reinterpret_cast<const float4*>(&core_io[base]);
    const float4 w4 = *reinterpret_cast<const float4*>(&ssm_norm_w[lane * 4]);
    const float4 z4 = *reinterpret_cast<const float4*>(&z_gate[base]);

    float sq;
    {
        #pragma clang fp reassociate(off)
        sq = fmaf(o4.x, o4.x, fmaf(o4.y, o4.y, fmaf(o4.z, o4.z, o4.w * o4.w)));
        sq = wave32_sum(sq);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float4 out4;
    out4.x = (o4.x * inv_rms * w4.x) * sigmoid_f32(z4.x);
    out4.y = (o4.y * inv_rms * w4.y) * sigmoid_f32(z4.y);
    out4.z = (o4.z * inv_rms * w4.z) * sigmoid_f32(z4.z);
    out4.w = (o4.w * inv_rms * w4.w) * sigmoid_f32(z4.w);
    *reinterpret_cast<float4*>(&core_io[base]) = out4;
}

__device__ __forceinline__ Half16 sreg_to_wmma_bfrag(const Float8& s, int lane_hi) {
    uint32_t out_u[8];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        float a0 = s[2 * m];
        float a1 = s[2 * m + 1];
        asm volatile("" : "+v"(a0), "+v"(a1) :: "memory");
        Half2 h_self{static_cast<_Float16>(a0), static_cast<_Float16>(a1)};
        uint32_t u_self;
        __builtin_memcpy(&u_self, &h_self, 4);
        const uint32_t u_other = __shfl_xor(u_self, 16, WAVE_SIZE);
        const uint32_t u_even  = lane_hi ? u_other : u_self;
        const uint32_t u_odd   = lane_hi ? u_self  : u_other;
        out_u[2 * m + 0] = __builtin_amdgcn_perm(u_odd, u_even, 0x05040100u);
        out_u[2 * m + 1] = __builtin_amdgcn_perm(u_odd, u_even, 0x07060302u);
    }
    Half16 out;
    __builtin_memcpy(&out, out_u, 32);
    return out;
}

__device__ __forceinline__ Half16 load_scaled_k_col(
    const _Float16 s_K[16][128],
    const float s_scale[16],
    int k_tile,
    int lane16
) {
    Half16 ks;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        ks[k] = static_cast<_Float16>(static_cast<float>(s_K[k][(k_tile ^ (k & 7)) * 16 + lane16]) * s_scale[k]);
    }
    return ks;
}

__device__ __forceinline__ void invert_unit_lower_16x16_wave(
    float A[16][17],
    _Float16 T16[16][24],
    int nc,
    int lane
) {
    if (lane < 4) {
        const int b = lane * 4;
        const float a10 = A[b + 1][b + 0];
        const float a20 = A[b + 2][b + 0], a21 = A[b + 2][b + 1];
        const float a30 = A[b + 3][b + 0], a31 = A[b + 3][b + 1], a32 = A[b + 3][b + 2];

        const float t10 = -a10;
        const float t21 = -a21;
        const float t20 = -(a20 + a21 * t10);
        const float t32 = -a32;
        const float t31 = -(a31 + a32 * t21);
        const float t30 = -(a30 + a31 * t10 + a32 * t20);

        A[b + 0][b + 0] = (b + 0 < nc) ? 1.0f : 0.0f;
        A[b + 1][b + 0] = t10; A[b + 1][b + 1] = (b + 1 < nc) ? 1.0f : 0.0f;
        A[b + 2][b + 0] = t20; A[b + 2][b + 1] = t21; A[b + 2][b + 2] = (b + 2 < nc) ? 1.0f : 0.0f;
        A[b + 3][b + 0] = t30; A[b + 3][b + 1] = t31; A[b + 3][b + 2] = t32; A[b + 3][b + 3] = (b + 3 < nc) ? 1.0f : 0.0f;
    }
    {
        const int g     = lane >> 4;
        const int idx   = lane & 15;
        const int b     = g * 8;
        const int r_loc = idx >> 2;
        const int c_loc = idx & 3;
        float m = 0.0f;
        for (int k = c_loc; k < 4; ++k) {
            m = fmaf(A[b + 4 + r_loc][b + k], A[b + k][b + c_loc], m);
        }
        A[b + 4 + r_loc][b + c_loc] = m;
        float res = 0.0f;
        for (int k = 0; k <= r_loc; ++k) {
            res = fmaf(A[b + 4 + r_loc][b + 4 + k], A[b + 4 + k][b + c_loc], res);
        }
        A[b + 4 + r_loc][b + c_loc] = -res;
    }
    {
        const int c      = lane & 7;
        const int r_pair = (lane >> 3) * 2;
        float m0 = 0.0f, m1 = 0.0f;
        for (int k = c; k < 8; ++k) {
            const float tkc = A[k][c];
            m0 = fmaf(A[8 + r_pair + 0][k], tkc, m0);
            m1 = fmaf(A[8 + r_pair + 1][k], tkc, m1);
        }
        A[8 + r_pair + 0][c] = m0;
        A[8 + r_pair + 1][c] = m1;
        float t0 = 0.0f, t1 = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const float mkc = A[8 + k][c];
            if (k <= r_pair + 0) t0 = fmaf(A[8 + r_pair + 0][8 + k], mkc, t0);
            if (k <= r_pair + 1) t1 = fmaf(A[8 + r_pair + 1][8 + k], mkc, t1);
        }
        A[8 + r_pair + 0][c] = -t0;
        A[8 + r_pair + 1][c] = -t1;
    }
    const int c16 = lane & 15;
    const int hi  = lane >> 4;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + hi;
        T16[r][c16] = static_cast<_Float16>((c16 <= r && r < nc) ? A[r][c16] : 0.0f);
    }
}

// Chunk-16 WY/UT WMMA DeltaNet Prefill (zero spills, 32 V-heads, kh = vh >> 1!)
// grid(32), block(256)
template <bool STATE_F16>
__global__ __launch_bounds__(256, 3)
void k_dn_prefill_chunk16_wmma(
    const float* __restrict__ conv_out,
    const float* __restrict__ z_gate,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_norm_w,
    void* __restrict__ state_raw,
    float* __restrict__ core_out,
    int T,
    float eps
) {
    const int vh = static_cast<int>(blockIdx.x);
    const int kh = vh >> 1; // P0 CRITICAL: HF repeat_interleave(2)!

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int v_col   = wave * 16 + lane16;

    __shared__ alignas(16) _Float16 s_K[16][128];
    __shared__ alignas(16) _Float16 s_QW[16][128];
    __shared__ union {
        alignas(16) float V[16][128];
        struct {
            alignas(16) _Float16 VnewT[128][20];
            alignas(16) _Float16 Mqk[16][24];
        } post;
    } u2;
    __shared__ union {
        alignas(16) float    part[4][16][16];
        alignas(16) _Float16 part_f16[8][16][16];
        struct {
            alignas(16) _Float16 T16[16][24];
            alignas(16) float    A[16][17];
        } wy;
        alignas(16) float ssq[16][9];
    } u1;
    __shared__ float s_G[16];
    __shared__ float s_expG[16];
    __shared__ float s_invG[16];
    __shared__ float s_beta[16];
    __shared__ float s_scale[16];
    __shared__ float s_G_end;
    __shared__ int   s_fast_exp;

    const float norm_w_val = (ssm_norm_w != nullptr) ? ssm_norm_w[v_col] : 1.0f;
    const int st_row_off   = lane_hi * 128 + v_col;
    Float8 S0, S1, S2, S3, S4, S5, S6, S7;

    if constexpr (!STATE_F16) {
        const float* st_in = static_cast<const float*>(state_raw) + size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM);
        #define Q4M_DN_LOAD_F32(SREG) do { \
            for (int j = 0; j < 8; ++j) (SREG)[j] = st_in[st_row_off + j * 256]; \
            st_in += 2048; \
            __builtin_amdgcn_sched_barrier(0); \
        } while (0)
        Q4M_DN_LOAD_F32(S0); Q4M_DN_LOAD_F32(S1); Q4M_DN_LOAD_F32(S2); Q4M_DN_LOAD_F32(S3);
        Q4M_DN_LOAD_F32(S4); Q4M_DN_LOAD_F32(S5); Q4M_DN_LOAD_F32(S6); Q4M_DN_LOAD_F32(S7);
        #undef Q4M_DN_LOAD_F32
    } else {
        const _Float16* st_in = static_cast<const _Float16*>(state_raw) + size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM);
        #define Q4M_DN_LOAD_F16(SREG) do { \
            for (int j = 0; j < 8; ++j) (SREG)[j] = static_cast<float>(st_in[st_row_off + j * 256]); \
            st_in += 2048; \
            __builtin_amdgcn_sched_barrier(0); \
        } while (0)
        Q4M_DN_LOAD_F16(S0); Q4M_DN_LOAD_F16(S1); Q4M_DN_LOAD_F16(S2); Q4M_DN_LOAD_F16(S3);
        Q4M_DN_LOAD_F16(S4); Q4M_DN_LOAD_F16(S5); Q4M_DN_LOAD_F16(S6); Q4M_DN_LOAD_F16(S7);
        #undef Q4M_DN_LOAD_F16
    }

    const float dt_b   = ssm_dt_bias[vh];
    const float a_val  = ssm_a[vh];
    const float eps_sq = eps * eps;

    for (int t0 = 0; t0 < T; t0 += 16) {
        const int nc = min(16, T - t0);

        {
            const int t_loc0 = wave;
            const int t_loc1 = wave + 8;
            const int c_swz0 = ((lane >> 2) ^ (t_loc0 & 7)) * 16 + (lane & 3) * 4;
            const int c_swz1 = ((lane >> 2) ^ (t_loc1 & 7)) * 16 + (lane & 3) * 4;

            float4 k4_0 = {0, 0, 0, 0}, k4_1 = {0, 0, 0, 0};
            if (t_loc0 < nc) {
                const float* qkv0 = conv_out + size_t(t0 + t_loc0) * DN_QKV_DIM;
                k4_0 = *reinterpret_cast<const float4*>(&qkv0[2048 + kh * 128 + lane * 4]);
                *reinterpret_cast<float4*>(&u2.V[t_loc0][lane * 4]) =
                    *reinterpret_cast<const float4*>(&qkv0[4096 + vh * 128 + lane * 4]);
            } else {
                *reinterpret_cast<float4*>(&u2.V[t_loc0][lane * 4]) = make_float4(0, 0, 0, 0);
            }
            if (t_loc1 < nc) {
                const float* qkv1 = conv_out + size_t(t0 + t_loc1) * DN_QKV_DIM;
                k4_1 = *reinterpret_cast<const float4*>(&qkv1[2048 + kh * 128 + lane * 4]);
                *reinterpret_cast<float4*>(&u2.V[t_loc1][lane * 4]) =
                    *reinterpret_cast<const float4*>(&qkv1[4096 + vh * 128 + lane * 4]);
            } else {
                *reinterpret_cast<float4*>(&u2.V[t_loc1][lane * 4]) = make_float4(0, 0, 0, 0);
            }

            if (wave == 0 && lane < 16) {
                float gv = 0.0f, bv = 0.0f;
                if (lane < nc) {
                    const float ai = alpha_raw[size_t(t0 + lane) * DN_V_HEADS + vh] + dt_b;
                    const float sp = (ai > 20.0f) ? ai : log1pf(expf(ai));
                    gv = a_val * sp;
                    bv = sigmoid_f32(beta_raw[size_t(t0 + lane) * DN_V_HEADS + vh]);
                }
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const float prev = __shfl_up(gv, off, WAVE_SIZE);
                    if (lane >= off) gv += prev;
                }
                s_G[lane] = gv;
                const float eg = expf(gv);
                const bool safe_exp = (gv > -60.0f && gv < 60.0f);
                s_expG[lane]  = eg;
                s_invG[lane]  = safe_exp ? (1.0f / eg) : 0.0f;
                s_beta[lane]  = bv;
                s_scale[lane] = bv * eg;
                int bad = (lane < nc && !safe_exp) ? 1 : 0;
                bad |= __shfl_xor(bad, 8, WAVE_SIZE);
                bad |= __shfl_xor(bad, 4, WAVE_SIZE);
                bad |= __shfl_xor(bad, 2, WAVE_SIZE);
                bad |= __shfl_xor(bad, 1, WAVE_SIZE);
                if (lane == nc - 1) {
                    s_G_end    = gv;
                    s_fast_exp = (bad == 0) ? 1 : 0;
                }
            }

            if (t_loc0 < nc) {
                const float ks0 = rsqrtf(fmaxf(wave32_sum(k4_0.x*k4_0.x + k4_0.y*k4_0.y + k4_0.z*k4_0.z + k4_0.w*k4_0.w), eps_sq));
                s_K[t_loc0][c_swz0 + 0] = static_cast<_Float16>(k4_0.x * ks0);
                s_K[t_loc0][c_swz0 + 1] = static_cast<_Float16>(k4_0.y * ks0);
                s_K[t_loc0][c_swz0 + 2] = static_cast<_Float16>(k4_0.z * ks0);
                s_K[t_loc0][c_swz0 + 3] = static_cast<_Float16>(k4_0.w * ks0);
            } else {
                *reinterpret_cast<uint64_t*>(&s_K[t_loc0][c_swz0]) = 0ULL;
            }
            if (t_loc1 < nc) {
                const float ks1 = rsqrtf(fmaxf(wave32_sum(k4_1.x*k4_1.x + k4_1.y*k4_1.y + k4_1.z*k4_1.z + k4_1.w*k4_1.w), eps_sq));
                s_K[t_loc1][c_swz1 + 0] = static_cast<_Float16>(k4_1.x * ks1);
                s_K[t_loc1][c_swz1 + 1] = static_cast<_Float16>(k4_1.y * ks1);
                s_K[t_loc1][c_swz1 + 2] = static_cast<_Float16>(k4_1.z * ks1);
                s_K[t_loc1][c_swz1 + 3] = static_cast<_Float16>(k4_1.w * ks1);
            } else {
                *reinterpret_cast<uint64_t*>(&s_K[t_loc1][c_swz1]) = 0ULL;
            }
        }
        __syncthreads();

        if (wave < 4) {
            Float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int swz0 = ((2 * wave + 0) ^ (lane16 & 7)) * 16;
            const int swz1 = ((2 * wave + 1) ^ (lane16 & 7)) * 16;
            const Half16 a0 = load_half16_lds(&s_K[lane16][swz0]);
            const Half16 a1 = load_half16_lds(&s_K[lane16][swz1]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, a0, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, a1, acc);
            #pragma unroll
            for (int j = 0; j < 8; ++j) u1.part[wave][2 * j + lane_hi][lane16] = acc[j];
        }
        __syncthreads();

        if (wave == 0) {
            const int fast    = s_fast_exp;
            const float invGs = s_invG[lane16];
            const float Gs    = s_G[lane16];
            float a_reg[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int tr = 2 * j + lane_hi;
                const float dot = (u1.part[0][tr][lane16] + u1.part[1][tr][lane16])
                                + (u1.part[2][tr][lane16] + u1.part[3][tr][lane16]);
                if (lane16 < tr && tr < nc) {
                    const float dec = fast ? (s_expG[tr] * invGs) : expf(s_G[tr] - Gs);
                    a_reg[j] = s_beta[tr] * dec * dot;
                } else {
                    a_reg[j] = 0.0f;
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) u1.wy.A[2 * j + lane_hi][lane16] = a_reg[j];
            invert_unit_lower_16x16_wave(u1.wy.A, u1.wy.T16, nc, lane);
        }
        __syncthreads();

        Float8 u_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        {
            const Half16 tf = load_half16_lds(&u1.wy.T16[lane16][0]);
            const Half16 kb = load_scaled_k_col(s_K, s_scale, wave, lane16);
            Float8 w_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            w_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tf, kb, w_acc);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int tr = 2 * j + lane_hi;
                s_QW[tr][(wave ^ (tr & 7)) * 16 + lane16] = static_cast<_Float16>(w_acc[j]);
            }
            __builtin_amdgcn_sched_barrier(0);
            Half16 vf;
            #pragma unroll
            for (int k = 0; k < 16; ++k) vf[k] = static_cast<_Float16>(u2.V[k][v_col] * s_beta[k]);
            u_reg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tf, vf, u_reg);
        }
        __syncthreads();

        {
            Float8 ws = {0, 0, 0, 0, 0, 0, 0, 0};
            #define Q4M_DN_WS(KT, SREG) do { \
                ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32( \
                    load_half16_lds(&s_QW[lane16][((KT) ^ (lane16 & 7)) * 16]), \
                    sreg_to_wmma_bfrag(SREG, lane_hi), ws); \
                __builtin_amdgcn_sched_barrier(0); \
            } while (0)
            Q4M_DN_WS(0, S0); Q4M_DN_WS(1, S1); Q4M_DN_WS(2, S2); Q4M_DN_WS(3, S3);
            Q4M_DN_WS(4, S4); Q4M_DN_WS(5, S5); Q4M_DN_WS(6, S6); Q4M_DN_WS(7, S7);
            #undef Q4M_DN_WS
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                u2.post.VnewT[v_col][2 * j + lane_hi] = static_cast<_Float16>(u_reg[j] - ws[j]);
            }
        }
        __syncthreads();

        {
            const int t_loc0 = wave;
            const int t_loc1 = wave + 8;
            const int c_swz0 = ((lane >> 2) ^ (t_loc0 & 7)) * 16 + (lane & 3) * 4;
            const int c_swz1 = ((lane >> 2) ^ (t_loc1 & 7)) * 16 + (lane & 3) * 4;
            float4 q4_0 = {0, 0, 0, 0}, q4_1 = {0, 0, 0, 0};
            if (t_loc0 < nc) q4_0 = *reinterpret_cast<const float4*>(&conv_out[size_t(t0 + t_loc0) * DN_QKV_DIM + kh * 128 + lane * 4]);
            if (t_loc1 < nc) q4_1 = *reinterpret_cast<const float4*>(&conv_out[size_t(t0 + t_loc1) * DN_QKV_DIM + kh * 128 + lane * 4]);
            if (t_loc0 < nc) {
                const float qs0 = rsqrtf(fmaxf(wave32_sum(q4_0.x*q4_0.x + q4_0.y*q4_0.y + q4_0.z*q4_0.z + q4_0.w*q4_0.w), eps_sq)) * DN_INV_SQRT_D;
                s_QW[t_loc0][c_swz0 + 0] = static_cast<_Float16>(q4_0.x * qs0);
                s_QW[t_loc0][c_swz0 + 1] = static_cast<_Float16>(q4_0.y * qs0);
                s_QW[t_loc0][c_swz0 + 2] = static_cast<_Float16>(q4_0.z * qs0);
                s_QW[t_loc0][c_swz0 + 3] = static_cast<_Float16>(q4_0.w * qs0);
            } else {
                *reinterpret_cast<uint64_t*>(&s_QW[t_loc0][c_swz0]) = 0ULL;
            }
            if (t_loc1 < nc) {
                const float qs1 = rsqrtf(fmaxf(wave32_sum(q4_1.x*q4_1.x + q4_1.y*q4_1.y + q4_1.z*q4_1.z + q4_1.w*q4_1.w), eps_sq)) * DN_INV_SQRT_D;
                s_QW[t_loc1][c_swz1 + 0] = static_cast<_Float16>(q4_1.x * qs1);
                s_QW[t_loc1][c_swz1 + 1] = static_cast<_Float16>(q4_1.y * qs1);
                s_QW[t_loc1][c_swz1 + 2] = static_cast<_Float16>(q4_1.z * qs1);
                s_QW[t_loc1][c_swz1 + 3] = static_cast<_Float16>(q4_1.w * qs1);
            } else {
                *reinterpret_cast<uint64_t*>(&s_QW[t_loc1][c_swz1]) = 0ULL;
            }
        }
        __syncthreads();

        {
            const int swz = (wave ^ (lane16 & 7)) * 16;
            Float8 qk = {0, 0, 0, 0, 0, 0, 0, 0};
            qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                load_half16_lds(&s_QW[lane16][swz]),
                load_half16_lds(&s_K[lane16][swz]), qk);
            #pragma unroll
            for (int j = 0; j < 8; ++j) u1.part_f16[wave][2 * j + lane_hi][lane16] = static_cast<_Float16>(qk[j]);
        }
        __syncthreads();

        if (wave == 0) {
            const int fast    = s_fast_exp;
            const float invGs = s_invG[lane16];
            const float Gs    = s_G[lane16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int tr = 2 * j + lane_hi;
                const float dot = ((static_cast<float>(u1.part_f16[0][tr][lane16]) + static_cast<float>(u1.part_f16[1][tr][lane16]))
                                 + (static_cast<float>(u1.part_f16[2][tr][lane16]) + static_cast<float>(u1.part_f16[3][tr][lane16])))
                                + ((static_cast<float>(u1.part_f16[4][tr][lane16]) + static_cast<float>(u1.part_f16[5][tr][lane16]))
                                 + (static_cast<float>(u1.part_f16[6][tr][lane16]) + static_cast<float>(u1.part_f16[7][tr][lane16])));
                if (lane16 <= tr && tr < nc) {
                    const float dec = fast ? (s_expG[tr] * invGs) : expf(s_G[tr] - Gs);
                    u2.post.Mqk[tr][lane16] = static_cast<_Float16>(dec * dot);
                } else {
                    u2.post.Mqk[tr][lane16] = static_cast<_Float16>(0.0f);
                }
            }
        } else if (wave == 1 && lane < 16) {
            float sc = 0.0f;
            if (lane < nc) sc = s_fast_exp ? (s_expG[nc - 1] * s_invG[lane]) : expf(s_G_end - s_G[lane]);
            s_scale[lane] = sc;
        }
        __syncthreads();

        {
            Float8 qs_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #define Q4M_DN_QS(KT, SREG) do { \
                qs_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32( \
                    load_half16_lds(&s_QW[lane16][((KT) ^ (lane16 & 7)) * 16]), \
                    sreg_to_wmma_bfrag(SREG, lane_hi), qs_acc); \
                __builtin_amdgcn_sched_barrier(0); \
            } while (0)
            Q4M_DN_QS(0, S0); Q4M_DN_QS(1, S1); Q4M_DN_QS(2, S2); Q4M_DN_QS(3, S3);
            Q4M_DN_QS(4, S4); Q4M_DN_QS(5, S5); Q4M_DN_QS(6, S6); Q4M_DN_QS(7, S7);
            #undef Q4M_DN_QS

            {
                const Half16 vn0 = load_half16_lds(&u2.post.VnewT[v_col][0]);
                const Half16 mf  = load_half16_lds(&u2.post.Mqk[lane16][0]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) qs_acc[j] *= s_expG[2 * j + lane_hi];
                qs_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mf, vn0, qs_acc);
                __builtin_amdgcn_sched_barrier(0);
            }

            if (z_gate != nullptr) {
                float z_reg[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tr = 2 * j + lane_hi;
                    z_reg[j] = (tr < nc) ? z_gate[size_t(t0 + tr) * DN_VAL_DIM + vh * DN_HEAD_DIM + v_col] : 0.0f;
                    const float s16 = halfwave16_sum(qs_acc[j] * qs_acc[j]);
                    if (lane16 == 0) u1.ssq[tr][wave] = s16;
                }
                __syncthreads();
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tr = 2 * j + lane_hi;
                    if (tr < nc) {
                        const float tot_sq = ((u1.ssq[tr][0] + u1.ssq[tr][1]) + (u1.ssq[tr][2] + u1.ssq[tr][3]))
                                           + ((u1.ssq[tr][4] + u1.ssq[tr][5]) + (u1.ssq[tr][6] + u1.ssq[tr][7]));
                        const float inv_rms = rsqrtf(tot_sq * (1.0f / 128.0f) + eps);
                        core_out[size_t(t0 + tr) * DN_VAL_DIM + vh * DN_HEAD_DIM + v_col] =
                            (qs_acc[j] * inv_rms) * norm_w_val * sigmoid_f32(z_reg[j]);
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tr = 2 * j + lane_hi;
                    if (tr < nc) core_out[size_t(t0 + tr) * DN_VAL_DIM + vh * DN_HEAD_DIM + v_col] = qs_acc[j];
                }
            }

            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            const Half16 vn = load_half16_lds(&u2.post.VnewT[v_col][0]);
            const float decay_end = s_expG[nc - 1];
            #define Q4M_DN_UPD(SREG, KT) do { \
                (SREG) *= decay_end; \
                (SREG) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_scaled_k_col(s_K, s_scale, KT, lane16), vn, (SREG)); \
                __builtin_amdgcn_sched_barrier(0); \
            } while (0)
            Q4M_DN_UPD(S0, 0); Q4M_DN_UPD(S1, 1); Q4M_DN_UPD(S2, 2); Q4M_DN_UPD(S3, 3);
            Q4M_DN_UPD(S4, 4); Q4M_DN_UPD(S5, 5); Q4M_DN_UPD(S6, 6); Q4M_DN_UPD(S7, 7);
            #undef Q4M_DN_UPD
        }
        __syncthreads();
    }

    if constexpr (!STATE_F16) {
        float* st_out = static_cast<float*>(state_raw) + size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM);
        asm volatile("" : "+s"(st_out));
        #define Q4M_DN_STORE_F32(SREG) do { \
            for (int j = 0; j < 8; ++j) st_out[st_row_off + j * 256] = (SREG)[j]; \
            st_out += 2048; \
            __builtin_amdgcn_sched_barrier(0); \
        } while (0)
        Q4M_DN_STORE_F32(S0); Q4M_DN_STORE_F32(S1); Q4M_DN_STORE_F32(S2); Q4M_DN_STORE_F32(S3);
        Q4M_DN_STORE_F32(S4); Q4M_DN_STORE_F32(S5); Q4M_DN_STORE_F32(S6); Q4M_DN_STORE_F32(S7);
        #undef Q4M_DN_STORE_F32
    } else {
        _Float16* st_out = static_cast<_Float16*>(state_raw) + size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM);
        asm volatile("" : "+s"(st_out));
        #define Q4M_DN_STORE_F16(SREG) do { \
            for (int j = 0; j < 8; ++j) st_out[st_row_off + j * 256] = static_cast<_Float16>((SREG)[j]); \
            st_out += 2048; \
            __builtin_amdgcn_sched_barrier(0); \
        } while (0)
        Q4M_DN_STORE_F16(S0); Q4M_DN_STORE_F16(S1); Q4M_DN_STORE_F16(S2); Q4M_DN_STORE_F16(S3);
        Q4M_DN_STORE_F16(S4); Q4M_DN_STORE_F16(S5); Q4M_DN_STORE_F16(S6); Q4M_DN_STORE_F16(S7);
        #undef Q4M_DN_STORE_F16
    }
}

// Batched linear-chain S-state replay commit across all 30 layers: grid(32, 8, n_layers), block(128)
// CRITICAL P0: kh = vh >> 1 + IDENTICAL `#pragma clang fp reassociate(off)` order as k_dn_recurrence_core!
template <bool STATE_F16>
__global__ __launch_bounds__(128, 4)
void k_dn_state_commit_batched(
    const float* __restrict__ conv_out_all,
    const float* __restrict__ alpha_raw_all,
    const float* __restrict__ beta_raw_all,
    const float* const* __restrict__ ssm_dt_ptrs,
    const float* const* __restrict__ ssm_a_ptrs,
    void* __restrict__ states_all,
    size_t conv_out_layer_stride,
    size_t ab_layer_stride,
    size_t state_layer_stride_elems,
    int L,
    float eps
) {
    const int vh        = static_cast<int>(blockIdx.x);
    const int col_block = static_cast<int>(blockIdx.y) * 16;
    const int layer     = static_cast<int>(blockIdx.z);
    const int kh        = vh >> 1; // P0 CRITICAL: HF repeat_interleave(2)!

    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;

    __shared__ union {
        float stage[128][17];
        alignas(16) float k[128];
    } smem;
    __shared__ float s_v[16];
    __shared__ float s_decay;
    __shared__ float s_beta;

    const size_t elem_bytes = STATE_F16 ? 2u : 4u;
    void* state_vh = static_cast<uint8_t*>(states_all)
        + (size_t(layer) * state_layer_stride_elems + size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM)) * elem_bytes;

    float s[16];
    dn_load_state_tile<STATE_F16>(state_vh, col_block, smem.stage, s);

    const float* conv_out  = conv_out_all + size_t(layer) * conv_out_layer_stride;
    const float* alpha_raw = alpha_raw_all + size_t(layer) * ab_layer_stride;
    const float* beta_raw  = beta_raw_all + size_t(layer) * ab_layer_stride;
    const float dt_b       = ssm_dt_ptrs[layer][vh];
    const float a_val      = ssm_a_ptrs[layer][vh];
    const float eps_sq     = eps * eps;

    for (int t = 0; t < L; ++t) {
        const float* qkv_t = conv_out + size_t(t) * DN_QKV_DIM;
        if (wave == 0) {
            const float4 k4 = *reinterpret_cast<const float4*>(&qkv_t[2048 + kh * 128 + lane * 4]);
            float k_sq;
            {
                #pragma clang fp reassociate(off)
                k_sq = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
                k_sq = wave32_sum(k_sq);
            }
            const float k_scale = rsqrtf(fmaxf(k_sq, eps_sq));
            *reinterpret_cast<float4*>(&smem.k[lane * 4]) =
                make_float4(k4.x * k_scale, k4.y * k_scale, k4.z * k_scale, k4.w * k_scale);
            if (lane < 16) s_v[lane] = qkv_t[4096 + vh * 128 + col_block + lane];
            if (lane == 0) {
                const float ai = alpha_raw[size_t(t) * DN_V_HEADS + vh] + dt_b;
                const float sp = (ai > 20.0f) ? ai : log1pf(expf(ai));
                s_decay = expf(a_val * sp);
                s_beta  = sigmoid_f32(beta_raw[size_t(t) * DN_V_HEADS + vh]);
            }
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta  = s_beta;
        const float v_val = s_v[wave * 4 + v_sub];
        const float4* k_ptr4 = reinterpret_cast<const float4*>(&smem.k[k_sub * 16]);

        float sk = 0.0f;
        {
            #pragma clang fp reassociate(off)
            #pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
                const float4 kv = k_ptr4[c4];
                const int i = c4 * 4;
                s[i + 0] *= decay; sk = fmaf(s[i + 0], kv.x, sk);
                s[i + 1] *= decay; sk = fmaf(s[i + 1], kv.y, sk);
                s[i + 2] *= decay; sk = fmaf(s[i + 2], kv.z, sk);
                s[i + 3] *= decay; sk = fmaf(s[i + 3], kv.w, sk);
            }
            sk = k8_sum(sk);
        }
        const float delta = beta * (v_val - sk);
        {
            #pragma clang fp reassociate(off)
            #pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
                const float4 kv = k_ptr4[c4];
                const int i = c4 * 4;
                s[i + 0] = fmaf(kv.x, delta, s[i + 0]);
                s[i + 1] = fmaf(kv.y, delta, s[i + 1]);
                s[i + 2] = fmaf(kv.z, delta, s[i + 2]);
                s[i + 3] = fmaf(kv.w, delta, s[i + 3]);
            }
        }
        __syncthreads();
    }

    dn_store_state_tile<STATE_F16>(state_vh, col_block, smem.stage, s);
}

// ============================================================================
// 4. 10L QSA Lightning Indexer (4x Pooled-Block Cache) + Sparse Top-2051 GQA
//    (16Q / 2KV / GQA=8 / D=256, scale=1/16, partial RoPE64 [11,11,10,0], base=1e7)
//    P0 EXACT:
//      - Indexer 4-token block pooling: FP32 mean -> BF16 cast -> k_layernorm -> RoPE64 at 4*b
//      - Indexer score: sum_{h=0..3} relu(q_h . k_blk) / sqrt(128)
//      - Split-K attention reductions protected by `#pragma clang fp reassociate(off)`
// ============================================================================

__device__ __forceinline__ size_t qwen4m_paged_kv_slot(
    const int32_t* __restrict__ bt,
    int logical_pos
) {
    return (size_t(bt[logical_pos >> 6]) << 6) + size_t(logical_pos & 63);
}

__device__ __forceinline__ size_t qwen4m_paged_idx_blk(
    const int32_t* __restrict__ bt,
    int logical_blk
) {
    return (size_t(bt[logical_blk >> 4]) << 4) + size_t(logical_blk & 15);
}

// Main QSA Q/Gate/K/V prep & cache write (16 Q, 2 KV, D=256, IMRoPE n_rot=64 [11,11,10,0], 1e7)
// grid(M, 18), block(256)
template <int KV_TYPE, bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(256)
void k_qsa_main_prep(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_4d,
    float* __restrict__ q_rot_out,
    float* __restrict__ gate_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    float eps,
    const int32_t* __restrict__ d_block_tables_opt = nullptr,
    int max_pages_per_seq = 0
) {
    const int tok = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y); // 0..15 -> Q+Gate, 16..17 -> K+V
    const int tid = static_cast<int>(threadIdx.x);
    if (tok >= M) return;

    const int q_pos = IS_BATCHED
        ? d_pos_opt[tok]
        : (((d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val) + tok);

    __shared__ float s_head[QSA_HEAD_DIM];
    __shared__ float s_red[8];

    const int lane = tid & 31;
    const int wave = tid >> 5;
    constexpr int half_rot = 32; // n_rot = 64

    if (h < QSA_Q_HEADS) {
        const size_t src_base = (size_t(tok) * QSA_Q_HEADS + h) * (2 * QSA_HEAD_DIM);
        const size_t dst_base = (size_t(tok) * QSA_Q_HEADS + h) * QSA_HEAD_DIM;
        const float qv = q_full[src_base + tid];
        gate_out[dst_base + tid] = q_full[src_base + QSA_HEAD_DIM + tid];

        float sq = wave32_sum(qv * qv);
        if (lane == 0) s_red[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();

        s_head[tid] = qv * s_red[0] * q_norm_w[tid];
        __syncthreads();

        if (tid < half_rot) {
            const int sec = select_imrope_axis(tid);
            const double p = (!IS_BATCHED && pos_4d != nullptr)
                ? double(pos_4d[tok * 4 + sec])
                : ((sec < 3) ? double(q_pos) : 0.0);
            float s, c;
            imrope_sincos_f64(p, tid, s, c);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid]            = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();
        q_rot_out[dst_base + tid] = s_head[tid];
    } else {
        const int kv_h = h - QSA_Q_HEADS;
        const size_t src_base = (size_t(tok) * QSA_KV_HEADS + kv_h) * QSA_HEAD_DIM;
        const float kv = k_in[src_base + tid];

        float sq = wave32_sum(kv * kv);
        if (lane == 0) s_red[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();

        s_head[tid] = kv * s_red[0] * k_norm_w[tid];
        __syncthreads();

        if (tid < half_rot) {
            const int sec = select_imrope_axis(tid);
            const double p = (!IS_BATCHED && pos_4d != nullptr)
                ? double(pos_4d[tok * 4 + sec])
                : ((sec < 3) ? double(q_pos) : 0.0);
            float s, c;
            imrope_sincos_f64(p, tid, s, c);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid]            = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();

        const int32_t* bt = IS_PAGED
            ? (IS_BATCHED ? (d_block_tables_opt + size_t(tok) * max_pages_per_seq) : d_block_tables_opt)
            : nullptr;
        const size_t slot = IS_PAGED ? qwen4m_paged_kv_slot(bt, q_pos) : size_t(q_pos);
        const float k_val = s_head[tid];
        const float v_val = v_in[src_base + tid];

        if constexpr (KV_TYPE == QWEN4M_KV_F16) {
            auto* kc = static_cast<uint16_t*>(k_cache);
            auto* vc = static_cast<uint16_t*>(v_cache);
            const size_t idx = (slot * QSA_KV_HEADS + kv_h) * QSA_HEAD_DIM + tid;
            kc[idx] = fp32_to_fp16(k_val);
            vc[idx] = fp32_to_fp16(v_val);
        } else {
            auto* kc = static_cast<block_q8_0*>(k_cache);
            auto* vc = static_cast<block_q8_0*>(v_cache);
            const size_t blk_idx = (slot * QSA_KV_HEADS + kv_h) * 8 + wave;
            const float k_amax = wave32_max(fabsf(k_val));
            const float v_amax = wave32_max(fabsf(v_val));
            const float kd  = k_amax * (1.0f / 127.0f);
            const float vd  = v_amax * (1.0f / 127.0f);
            const float kid = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
            const float vid = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
            kc[blk_idx].qs[lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(k_val * kid))));
            vc[blk_idx].qs[lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v_val * vid))));
            if (lane == 0) {
                const uint16_t kh_u = fp32_to_fp16(kd);
                const uint16_t vh_u = fp32_to_fp16(vd);
                __builtin_memcpy(&kc[blk_idx].d, &kh_u, 2);
                __builtin_memcpy(&vc[blk_idx].d, &vh_u, 2);
            }
        }
    }
}

// Indexer Q RMSNorm + IMRoPE (4 heads x 128 dims, n_rot=64): grid(M, 4), block(128)
template <bool IS_BATCHED = false>
__global__ __launch_bounds__(128)
void k_qsa_idx_q_prep(
    const float* __restrict__ q_idx_in,
    const float* __restrict__ idx_q_norm_w,
    const int32_t* __restrict__ pos_4d,
    float* __restrict__ q_idx_rot_out,
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    float eps
) {
    const int tok = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y); // 0..3
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    if (tok >= M) return;

    const int q_pos = IS_BATCHED
        ? d_pos_opt[tok]
        : (((d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val) + tok);

    const int lane = tid & 31;
    const int wave = tid >> 5;
    constexpr int half_rot = 32;

    __shared__ float s_q[QSA_IDX_DIM];
    __shared__ float s_red[4];

    const size_t base = (size_t(tok) * QSA_IDX_HEADS + h) * QSA_IDX_DIM;
    const float v = q_idx_in[base + tid];
    float sq = wave32_sum(v * v);
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    s_q[tid] = v * s_red[0] * idx_q_norm_w[tid];
    __syncthreads();

    if (tid < half_rot) {
        const int sec = select_imrope_axis(tid);
        const double p = (!IS_BATCHED && pos_4d != nullptr)
            ? double(pos_4d[tok * 4 + sec])
            : ((sec < 3) ? double(q_pos) : 0.0);
        float s, c;
        imrope_sincos_f64(p, tid, s, c);
        const float x0 = s_q[tid];
        const float x1 = s_q[tid + half_rot];
        s_q[tid]            = x0 * c - x1 * s;
        s_q[tid + half_rot] = x0 * s + x1 * c;
    }
    __syncthreads();
    q_idx_rot_out[base + tid] = s_q[tid];
}

// Emits newly completed 4-token pooled Indexer K blocks:
//   EXACT HF modeling_qwen4_moe.py:1345:
//   FP32 mean(4 raw keys) -> BF16 cast (`f32_round_bf16`) -> RMSNorm(idx_k_norm_w) -> IMRoPE at 4*b!
template <int IDX_KV_TYPE, bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(128)
void k_qsa_idx_pool_blocks(
    const float* __restrict__ k_idx_tail,
    const float* __restrict__ k_idx_raw_in,
    const float* __restrict__ idx_k_norm_w,
    void* __restrict__ k_idx_pooled_cache,
    int first_blk,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    float eps,
    const int32_t* __restrict__ d_block_tables_opt = nullptr,
    int max_pages_per_seq = 0,
    const int32_t* __restrict__ d_slot_ids_opt = nullptr,
    size_t tail_slot_stride_floats = 0,
    size_t tail_layer_off_floats = 0
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int lane = tid & 31;
    const int wave = tid >> 5;
    constexpr int half_rot = 32;

    int b = 0;
    float sum = 0.0f;
    const int32_t* bt = d_block_tables_opt;

    if constexpr (IS_BATCHED) {
        const int seq   = static_cast<int>(blockIdx.x);
        const int q_pos = d_pos_opt[seq];
        if (((q_pos + 1) & 3) != 0) return;
        b = q_pos >> 2;
        if constexpr (IS_PAGED) {
            bt = d_block_tables_opt + size_t(seq) * max_pages_per_seq;
        }
        const int slot = d_slot_ids_opt[seq];
        const float* seq_tail = k_idx_tail + size_t(slot) * tail_slot_stride_floats + tail_layer_off_floats;
        sum = seq_tail[size_t(0) * QSA_IDX_DIM + tid]
            + seq_tail[size_t(1) * QSA_IDX_DIM + tid]
            + seq_tail[size_t(2) * QSA_IDX_DIM + tid]
            + k_idx_raw_in[size_t(seq) * QSA_IDX_DIM + tid];
    } else {
        const int base_pos = (d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val;
        if (d_pos_opt != nullptr) {
            const int m_cnt = (first_blk > 0) ? first_blk : 1;
            const int f_blk = base_pos >> 2;
            const int e_blk = (base_pos + m_cnt) >> 2;
            b = f_blk + static_cast<int>(blockIdx.x);
            if (b >= e_blk) return;
        } else {
            b = first_blk + static_cast<int>(blockIdx.x);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = b * 4 + j;
            const float kv = (pos < base_pos)
                ? k_idx_tail[size_t(j) * QSA_IDX_DIM + tid]
                : k_idx_raw_in[size_t(pos - base_pos) * QSA_IDX_DIM + tid];
            sum += kv;
        }
    }

    __shared__ float s_k[QSA_IDX_DIM];
    __shared__ float s_red[4];

    // P0 EXACT: FP32 mean -> BF16 cast -> k_layernorm!
    const float mean_v = f32_round_bf16(sum * 0.25f);

    float sq = wave32_sum(mean_v * mean_v);
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    s_k[tid] = mean_v * s_red[0] * idx_k_norm_w[tid];
    __syncthreads();

    if (tid < half_rot) {
        const int sec = select_imrope_axis(tid);
        const double p = (sec < 3) ? double(b * 4) : 0.0;
        float s, c;
        imrope_sincos_f64(p, tid, s, c);
        const float x0 = s_k[tid];
        const float x1 = s_k[tid + half_rot];
        s_k[tid]            = x0 * c - x1 * s;
        s_k[tid + half_rot] = x0 * s + x1 * c;
    }
    __syncthreads();

    const size_t phys_blk = IS_PAGED ? qwen4m_paged_idx_blk(bt, b) : size_t(b);
    const float val = s_k[tid];
    if constexpr (IDX_KV_TYPE == QWEN4M_KV_F16) {
        auto* dst = static_cast<uint16_t*>(k_idx_pooled_cache);
        dst[phys_blk * QSA_IDX_DIM + tid] = fp32_to_fp16(val);
    } else {
        auto* dst = static_cast<block_q8_0*>(k_idx_pooled_cache);
        const size_t blk_idx = phys_blk * 4 + wave;
        const float amax = wave32_max(fabsf(val));
        const float d    = amax * (1.0f / 127.0f);
        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        dst[blk_idx].qs[lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(val * inv))));
        if (lane == 0) {
            const uint16_t dh = fp32_to_fp16(d);
            __builtin_memcpy(&dst[blk_idx].d, &dh, 2);
        }
    }
}

__global__ __launch_bounds__(128)
void k_qsa_idx_update_tail(
    float* __restrict__ k_idx_tail,
    const float* __restrict__ k_idx_raw_in,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    int L
) {
    const int base_pos = (d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val;
    const int tid      = static_cast<int>(threadIdx.x);
    const int new_end  = base_pos + L;
    const int tail_cnt = new_end & 3;
    const int tail_pos = new_end - tail_cnt;
    for (int j = 0; j < tail_cnt; ++j) {
        const int pos = tail_pos + j;
        if (pos >= base_pos) {
            k_idx_tail[size_t(j) * QSA_IDX_DIM + tid] = k_idx_raw_in[size_t(pos - base_pos) * QSA_IDX_DIM + tid];
        }
    }
}

__global__ __launch_bounds__(128)
void k_qsa_idx_update_tail_batched(
    float* __restrict__ k_idx_tail_pool,
    size_t tail_slot_stride_floats,
    size_t tail_layer_off_floats,
    const float* __restrict__ k_idx_raw_in,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_slot_ids,
    int B
) {
    const int seq = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (seq >= B) return;

    const int q_pos = d_pos[seq];
    const int tail_slot = q_pos & 3;
    if (tail_slot < 3) {
        const int slot = d_slot_ids[seq];
        float* seq_tail = k_idx_tail_pool + size_t(slot) * tail_slot_stride_floats + tail_layer_off_floats;
        seq_tail[size_t(tail_slot) * QSA_IDX_DIM + tid] = k_idx_raw_in[size_t(seq) * QSA_IDX_DIM + tid];
    }
}

// Indexer scoring: score = sum_{h=0..3} relu(q_h . k_blk) / sqrt(128)!
template <int IDX_KV_TYPE, int M_TILE, bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(256)
void k_qsa_idx_score(
    const float* __restrict__ q_idx_rot,
    const void* __restrict__ k_idx_pooled_cache,
    float* __restrict__ scores,
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    int max_blocks_val,
    int top_k_blocks,
    const int32_t* __restrict__ d_block_tables_opt = nullptr,
    int max_pages_per_seq = 0
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0   = static_cast<int>(blockIdx.y) * M_TILE;

    int base_pos = 0;
    int max_blocks = 0;
    int score_row_stride = 0;
    const int32_t* bt = d_block_tables_opt;

    if constexpr (IS_BATCHED) {
        if (m0 >= M) return;
        const int q_pos = d_pos_opt[m0];
        max_blocks = (q_pos + 1) >> 2;
        if (max_blocks <= top_k_blocks) return;
        score_row_stride = max_blocks_val;
        if constexpr (IS_PAGED) {
            bt = d_block_tables_opt + size_t(m0) * max_pages_per_seq;
        }
    } else {
        base_pos   = (d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val;
        max_blocks = (d_pos_opt != nullptr) ? ((base_pos + M) >> 2) : max_blocks_val;
        if (d_pos_opt != nullptr && max_blocks <= top_k_blocks) return;
        score_row_stride = max_blocks;
    }

    __shared__ alignas(16) float s_q[M_TILE][QSA_IDX_HEADS][QSA_IDX_DIM];
    const int total_q = M_TILE * QSA_IDX_HEADS * QSA_IDX_DIM;
    for (int idx = tid; idx < total_q; idx += 256) {
        const int mt  = idx / (QSA_IDX_HEADS * QSA_IDX_DIM);
        const int rem = idx % (QSA_IDX_HEADS * QSA_IDX_DIM);
        const int gm  = m0 + mt;
        s_q[mt][rem / QSA_IDX_DIM][rem % QSA_IDX_DIM] =
            (gm < M) ? q_idx_rot[size_t(gm) * (QSA_IDX_HEADS * QSA_IDX_DIM) + rem] : 0.0f;
    }
    __syncthreads();

    float4 q_reg[QSA_IDX_HEADS];
    if constexpr (M_TILE == 1) {
        #pragma unroll
        for (int h = 0; h < QSA_IDX_HEADS; ++h) {
            q_reg[h] = *reinterpret_cast<const float4*>(&s_q[0][h][lane * 4]);
        }
    }

    const int stride = static_cast<int>(gridDim.x) * 8;
    for (int b = static_cast<int>(blockIdx.x) * 8 + wave; b < max_blocks; b += stride) {
        const size_t pb = IS_PAGED ? qwen4m_paged_idx_blk(bt, b) : size_t(b);
        float4 k4;
        if constexpr (IDX_KV_TYPE == QWEN4M_KV_F16) {
            const auto* kp = static_cast<const uint16_t*>(k_idx_pooled_cache) + pb * QSA_IDX_DIM + lane * 4;
            const uint64_t raw = *reinterpret_cast<const uint64_t*>(kp);
            uint16_t h[4];
            __builtin_memcpy(h, &raw, 8);
            k4 = make_float4(fp16_to_f32(h[0]), fp16_to_f32(h[1]), fp16_to_f32(h[2]), fp16_to_f32(h[3]));
        } else {
            const auto* kb = static_cast<const block_q8_0*>(k_idx_pooled_cache) + pb * 4 + (lane >> 3);
            const int sub = (lane & 7) * 4;
            uint16_t dh;
            __builtin_memcpy(&dh, &kb->d, 2);
            const float d = fp16_to_f32(dh);
            k4 = make_float4(
                d * float(kb->qs[sub + 0]), d * float(kb->qs[sub + 1]),
                d * float(kb->qs[sub + 2]), d * float(kb->qs[sub + 3])
            );
        }

        if constexpr (M_TILE == 1) {
            const int n_complete = IS_BATCHED ? max_blocks : ((base_pos + m0 + 1) >> 2);
            if (b < n_complete) {
                float sc = 0.0f;
                #pragma unroll
                for (int h = 0; h < QSA_IDX_HEADS; ++h) {
                    const float4 q4 = q_reg[h];
                    float d = fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
                    d = wave32_sum(d);
                    sc += fmaxf(0.0f, d);
                }
                if (lane == 0) scores[size_t(m0) * score_row_stride + b] = sc * QSA_IDX_SCALE;
            }
        } else {
            #pragma unroll
            for (int mt = 0; mt < M_TILE; ++mt) {
                const int gm = m0 + mt;
                if (gm < M) {
                    const int n_complete = (base_pos + gm + 1) >> 2;
                    if (b < n_complete) {
                        float sc = 0.0f;
                        #pragma unroll
                        for (int h = 0; h < QSA_IDX_HEADS; ++h) {
                            const float4 q4 = *reinterpret_cast<const float4*>(&s_q[mt][h][lane * 4]);
                            float d = fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
                            d = wave32_sum(d);
                            sc += fmaxf(0.0f, d);
                        }
                        if (lane == 0) scores[size_t(gm) * score_row_stride + b] = sc * QSA_IDX_SCALE;
                    }
                }
            }
        }
    }
}

// Fast 64x64 FP16 WMMA Indexer Scoring for Prefill (M > 8), scaled by QSA_IDX_SCALE = 1/sqrt(128)!
template <int IDX_KV_TYPE, bool IS_PAGED = false>
__global__ __launch_bounds__(256, 2)
void k_qsa_idx_score_wmma(
    const float* __restrict__ q_idx_rot,
    const void* __restrict__ k_idx_pooled_cache,
    float* __restrict__ scores,
    int M,
    int base_pos,
    int max_blocks,
    const int32_t* __restrict__ d_block_table_opt = nullptr
) {
    const int b0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * 64;

    const int max_m  = min(M - 1, m0 + 63);
    const int max_nc = (base_pos + max_m + 1) >> 2;
    if (b0 >= max_nc) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 1;
    const int wn      = wave & 1;

    __shared__ alignas(16) _Float16 s_K[64][136];
    __shared__ alignas(16) _Float16 s_Q[64][40];

    if constexpr (IDX_KV_TYPE == QWEN4M_KV_F16) {
        const auto* kf = static_cast<const _Float16*>(k_idx_pooled_cache);
        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid;
            const int r   = idx >> 4;
            const int c8  = (idx & 15) * 8;
            const int gb  = b0 + r;
            Half8 kv = {0, 0, 0, 0, 0, 0, 0, 0};
            if (gb < max_blocks) {
                const size_t pb = IS_PAGED ? qwen4m_paged_idx_blk(d_block_table_opt, gb) : size_t(gb);
                kv = *reinterpret_cast<const Half8*>(kf + pb * QSA_IDX_DIM + c8);
            }
            *reinterpret_cast<Half8*>(&s_K[r][c8]) = kv;
        }
    } else {
        const auto* kq = static_cast<const block_q8_0*>(k_idx_pooled_cache);
        const int r   = tid >> 2;
        const int blk = tid & 3;
        const int gb  = b0 + r;
        if (gb < max_blocks) {
            const size_t pb = IS_PAGED ? qwen4m_paged_idx_blk(d_block_table_opt, gb) : size_t(gb);
            const block_q8_0& kb = kq[pb * 4 + blk];
            uint16_t dh;
            __builtin_memcpy(&dh, &kb.d, 2);
            const _Float16 d = bits_to_f16(dh);
            int32_t rq[8];
            __builtin_memcpy(rq, kb.qs, 32);
            const int8_t* qs = reinterpret_cast<const int8_t*>(rq);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                Half8 hv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) hv[i] = static_cast<_Float16>(qs[q * 8 + i]) * d;
                *reinterpret_cast<Half8*>(&s_K[r][blk * 32 + q * 8]) = hv;
            }
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_K[r][blk * 32 + q * 8]) = z;
        }
    }
    __syncthreads();

    Float8 sc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 sc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    #pragma unroll 1
    for (int h = 0; h < QSA_IDX_HEADS; ++h) {
        Float8 d0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 d1 = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll 1
        for (int k0 = 0; k0 < QSA_IDX_DIM; k0 += 32) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = it * 256 + tid;
                const int r   = idx >> 3;
                const int c4  = (idx & 7) * 4;
                const int gm  = m0 + r;
                _Float16* qdst = &s_Q[r][c4];
                if (gm < M) {
                    const float4 qv = *reinterpret_cast<const float4*>(
                        q_idx_rot + (size_t(gm) * QSA_IDX_HEADS + h) * QSA_IDX_DIM + k0 + c4);
                    qdst[0] = static_cast<_Float16>(qv.x);
                    qdst[1] = static_cast<_Float16>(qv.y);
                    qdst[2] = static_cast<_Float16>(qv.z);
                    qdst[3] = static_cast<_Float16>(qv.w);
                } else {
                    qdst[0] = 0; qdst[1] = 0; qdst[2] = 0; qdst[3] = 0;
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                const Half16 a   = load_half16_lds(&s_Q[wm * 16 + lane16][ks * 16]);
                const Half16 bk0 = load_half16_lds(&s_K[wn * 32 +  0 + lane16][k0 + ks * 16]);
                const Half16 bk1 = load_half16_lds(&s_K[wn * 32 + 16 + lane16][k0 + ks * 16]);
                d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bk0, d0);
                d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bk1, d1);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sc0[j] += fmaxf(0.0f, d0[j]);
            sc1[j] += fmaxf(0.0f, d1[j]);
        }
    }

    const int gb0 = b0 + wn * 32 + lane16;
    const int gb1 = gb0 + 16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int gm = m0 + wm * 16 + 2 * j + lane_hi;
        if (gm < M) {
            const int n_complete = (base_pos + gm + 1) >> 2;
            if (gb0 < n_complete) scores[size_t(gm) * max_blocks + gb0] = sc0[j] * QSA_IDX_SCALE;
            if (gb1 < n_complete) scores[size_t(gm) * max_blocks + gb1] = sc1[j] * QSA_IDX_SCALE;
        }
    }
}

// Exact 4-pass MSB Radix-Histogram Top-K over non-negative scores (deterministic ascending block IDs!)
template <bool IS_BATCHED = false>
__global__ __launch_bounds__(256)
void k_qsa_idx_radix_topk(
    const float* __restrict__ scores,
    int32_t* __restrict__ out_selected_blocks,
    int32_t* __restrict__ out_n_selected,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    int max_blocks_val,
    int top_k_blocks
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    int n_complete = 0;
    int score_row_stride = 0;
    if constexpr (IS_BATCHED) {
        const int q_pos = d_pos_opt[m];
        n_complete = (q_pos + 1) >> 2;
        score_row_stride = max_blocks_val;
    } else {
        const int base_pos = (d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val;
        n_complete = (base_pos + m + 1) >> 2;
        score_row_stride = (d_pos_opt != nullptr) ? ((base_pos + static_cast<int>(gridDim.x)) >> 2) : max_blocks_val;
    }
    int32_t* dst = out_selected_blocks + size_t(m) * top_k_blocks;

    if (n_complete <= top_k_blocks) {
        if (tid == 0) out_n_selected[m] = n_complete;
        for (int b = tid; b < n_complete; b += 256) {
            dst[b] = b;
        }
        return;
    }

    if (tid == 0) out_n_selected[m] = top_k_blocks;

    const float* row = scores + size_t(m) * score_row_stride;

    __shared__ int32_t  s_hist[8][256];
    __shared__ uint32_t s_chosen;
    __shared__ int32_t  s_rem;
    __shared__ int32_t  s_w_eq[8];
    __shared__ int32_t  s_w_tk[8];
    __shared__ int32_t  s_out_pos;
    __shared__ int32_t  s_eq_left;

    uint32_t prefix = 0u;
    uint32_t mask   = 0u;
    int remaining   = top_k_blocks;

    auto score_u32 = [](float v) -> uint32_t {
        return (v >= 1.0e-37f) ? __float_as_uint(v) : 0u;
    };

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s_hist[w][tid] = 0;
        __syncthreads();

        if (pass == 0) {
            for (int b = tid; b < n_complete; b += 256) {
                const uint32_t u = score_u32(row[b]);
                const uint32_t bkt = (u >> 24) & 0xFFu;
                if (bkt != 0u) atomicAdd(&s_hist[wave][bkt], 1);
            }
        } else {
            for (int b = tid; b < n_complete; b += 256) {
                const uint32_t u = score_u32(row[b]);
                if ((u & mask) == prefix) {
                    const uint32_t bkt = (u >> shift) & 0xFFu;
                    atomicAdd(&s_hist[wave][bkt], 1);
                }
            }
        }
        __syncthreads();

        int sum_bkt = s_hist[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) sum_bkt += s_hist[w][tid];
        s_hist[0][tid] = sum_bkt;
        __syncthreads();

        if (tid == 0) {
            if (pass == 0) {
                int nz = 0;
                for (int bkt = 1; bkt < 256; ++bkt) nz += s_hist[0][bkt];
                s_hist[0][0] = n_complete - nz;
            }
            int rem = remaining;
            uint32_t chosen = 0u;
            for (int bucket = 255; bucket >= 0; --bucket) {
                const int cnt = s_hist[0][bucket];
                if (bucket == 0 || cnt >= rem) {
                    chosen = uint32_t(bucket);
                    break;
                }
                rem -= cnt;
            }
            s_chosen = chosen;
            s_rem    = rem;
        }
        __syncthreads();

        prefix   |= (s_chosen << shift);
        mask     |= (0xFFu << shift);
        remaining = s_rem;
        if (pass == 0 && s_chosen == 0u) break;
    }

    const uint32_t thresh = prefix;
    if (tid == 0) {
        s_out_pos = 0;
        s_eq_left = remaining;
    }
    __syncthreads();

    for (int b0 = 0; b0 < n_complete; b0 += 256) {
        const int b = b0 + tid;
        const bool valid = (b < n_complete);
        const uint32_t u = valid ? score_u32(row[b]) : 0u;
        const int is_gt  = (valid && u > thresh) ? 1 : 0;
        const int is_eq  = (valid && u == thresh) ? 1 : 0;

        int inc_eq = is_eq;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up(inc_eq, off, 32);
            if (lane >= off) inc_eq += prev;
        }
        if (lane == 31) s_w_eq[wave] = inc_eq;
        __syncthreads();

        if (wave == 0 && lane < 8) {
            int wv = s_w_eq[lane];
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int prev = __shfl_up(wv, off, 32);
                if (lane >= off) wv += prev;
            }
            s_w_eq[lane] = wv;
        }
        __syncthreads();

        const int eq_rank = ((wave > 0) ? s_w_eq[wave - 1] : 0) + inc_eq - is_eq;
        const int take    = is_gt | ((is_eq && (eq_rank < s_eq_left)) ? 1 : 0);

        int inc_tk = take;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up(inc_tk, off, 32);
            if (lane >= off) inc_tk += prev;
        }
        if (lane == 31) s_w_tk[wave] = inc_tk;
        __syncthreads();

        if (wave == 0 && lane < 8) {
            int wv = s_w_tk[lane];
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int prev = __shfl_up(wv, off, 32);
                if (lane >= off) wv += prev;
            }
            s_w_tk[lane] = wv;
        }
        __syncthreads();

        const int tk_rank = ((wave > 0) ? s_w_tk[wave - 1] : 0) + inc_tk - take;
        if (take) {
            dst[s_out_pos + tk_rank] = b;
        }
        __syncthreads();

        if (tid == 0) {
            s_out_pos += s_w_tk[7];
            s_eq_left = max(0, s_eq_left - s_w_eq[7]);
        }
        __syncthreads();
    }
}

// ============================================================================
// 4B. 8-Head-Shared Split-K Sparse & Dense GQA Attention (16Q / 2KV / D=256)
//     grid(M, 2 kv_heads, n_splits), block(256) = 8 waves (1 wave/Q head!)
// ============================================================================
template <int KV_TYPE>
__device__ __forceinline__ float load_kv_elem_256(
    const void* __restrict__ cache,
    int tok_pos,
    int kv_h,
    int d
) {
    if constexpr (KV_TYPE == QWEN4M_KV_F16) {
        const auto* c = static_cast<const uint16_t*>(cache);
        return fp16_to_f32(c[(size_t(tok_pos) * QSA_KV_HEADS + kv_h) * QSA_HEAD_DIM + d]);
    } else {
        const auto* c = static_cast<const block_q8_0*>(cache);
        const block_q8_0& blk = c[(size_t(tok_pos) * QSA_KV_HEADS + kv_h) * 8 + (d >> 5)];
        uint16_t dh;
        __builtin_memcpy(&dh, &blk.d, 2);
        return fp16_to_f32(dh) * float(blk.qs[d & 31]);
    }
}

template <int KV_TYPE, bool SPARSE, bool SINGLE_SPLIT, bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(256, 3)
void k_qsa_gqa_splitk(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_opt,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ n_selected,
    float* __restrict__ attn_out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    int top_k_blocks,
    int n_splits,
    const int32_t* __restrict__ d_block_tables_opt = nullptr,
    int max_pages_per_seq = 0
) {
    const int m     = static_cast<int>(blockIdx.x);
    const int kv_h  = static_cast<int>(blockIdx.y); // 0..1
    const int split = static_cast<int>(blockIdx.z); // 0..n_splits-1

    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int q_loc = tid >> 5;                      // 0..7 (1 wave per Q head!)
    const int lane  = tid & 31;                      // 0..31 (8 dims/lane -> 256 dims!)
    const int q_h   = kv_h * QSA_GQA_RATIO + q_loc;

    const int q_pos       = IS_BATCHED
        ? d_pos_opt[m]
        : (((d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val) + m);
    const int n_comp_all  = (q_pos + 1) >> 2;
    const int tail_start  = n_comp_all * 4;
    const int tail_len    = (q_pos + 1) & 3;
    const int n_blks      = SPARSE ? n_selected[m] : n_comp_all;
    const int total_items = n_blks * 4 + tail_len;

    const int items_per_split = (total_items + n_splits - 1) / n_splits;
    const int item_start      = split * items_per_split;
    const int item_end        = min(total_items, item_start + items_per_split);

    const float* qp = q_rot + (size_t(m) * QSA_Q_HEADS + q_h) * QSA_HEAD_DIM + lane * 8;
    const float4 q0 = *reinterpret_cast<const float4*>(qp + 0);
    const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);

    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i  = NEG_MASK_SCORE;
    float l_i  = 0.0f;

    __shared__ alignas(16) float s_k[8][QSA_HEAD_DIM];
    __shared__ alignas(16) float s_v[8][QSA_HEAD_DIM];
    __shared__ int32_t s_pos[8];

    const int32_t* sel_row = SPARSE ? (selected_blocks + size_t(m) * top_k_blocks) : nullptr;
    const int32_t* bt = IS_PAGED
        ? (IS_BATCHED ? (d_block_tables_opt + size_t(m) * max_pages_per_seq) : d_block_tables_opt)
        : nullptr;

    for (int it0 = item_start; it0 < item_end; it0 += 8) {
        const int n_cur = min(8, item_end - it0);
        if (tid < n_cur) {
            const int it = it0 + tid;
            int tok_pos;
            if (it < n_blks * 4) {
                const int blk_id = SPARSE ? sel_row[it >> 2] : (it >> 2);
                tok_pos = blk_id * 4 + (it & 3);
            } else {
                tok_pos = tail_start + (it - n_blks * 4);
            }
            if constexpr (IS_PAGED) {
                tok_pos = (bt[tok_pos >> 6] << 6) + (tok_pos & 63);
            }
            s_pos[tid] = tok_pos;
        }
        __syncthreads();

        const int total_elems = n_cur * QSA_HEAD_DIM;
        for (int idx = tid; idx < total_elems; idx += 256) {
            const int r  = idx >> 8;
            const int d  = idx & 255;
            const int tp = s_pos[r];
            s_k[r][d] = load_kv_elem_256<KV_TYPE>(k_cache, tp, kv_h, d);
            s_v[r][d] = load_kv_elem_256<KV_TYPE>(v_cache, tp, kv_h, d);
        }
        __syncthreads();

        for (int r = 0; r < n_cur; ++r) {
            const float4 k0 = *reinterpret_cast<const float4*>(&s_k[r][lane * 8 + 0]);
            const float4 k1 = *reinterpret_cast<const float4*>(&s_k[r][lane * 8 + 4]);
            float dot;
            {
                #pragma clang fp reassociate(off)
                dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
                dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
                dot = wave32_sum(dot);
            }
            const float sc = dot * QSA_SCALE;

            const float m_new = (l_i > 0.0f) ? fmaxf(m_i, sc) : sc;
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float p     = expf(sc - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            const float4 v0 = *reinterpret_cast<const float4*>(&s_v[r][lane * 8 + 0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&s_v[r][lane * 8 + 4]);
            o[0] = fmaf(p, v0.x, o[0] * alpha);
            o[1] = fmaf(p, v0.y, o[1] * alpha);
            o[2] = fmaf(p, v0.z, o[2] * alpha);
            o[3] = fmaf(p, v0.w, o[3] * alpha);
            o[4] = fmaf(p, v1.x, o[4] * alpha);
            o[5] = fmaf(p, v1.y, o[5] * alpha);
            o[6] = fmaf(p, v1.z, o[6] * alpha);
            o[7] = fmaf(p, v1.w, o[7] * alpha);
        }
        __syncthreads();
    }

    if constexpr (SINGLE_SPLIT) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const size_t base = (size_t(m) * QSA_Q_HEADS + q_h) * QSA_HEAD_DIM + lane * 8;
        float4 out0 = make_float4(o[0] * inv_l, o[1] * inv_l, o[2] * inv_l, o[3] * inv_l);
        float4 out1 = make_float4(o[4] * inv_l, o[5] * inv_l, o[6] * inv_l, o[7] * inv_l);
        if (gate_opt != nullptr) {
            const float4 g0 = *reinterpret_cast<const float4*>(&gate_opt[base + 0]);
            const float4 g1 = *reinterpret_cast<const float4*>(&gate_opt[base + 4]);
            out0.x *= sigmoid_f32(g0.x); out0.y *= sigmoid_f32(g0.y);
            out0.z *= sigmoid_f32(g0.z); out0.w *= sigmoid_f32(g0.w);
            out1.x *= sigmoid_f32(g1.x); out1.y *= sigmoid_f32(g1.y);
            out1.z *= sigmoid_f32(g1.z); out1.w *= sigmoid_f32(g1.w);
        }
        *reinterpret_cast<float4*>(&attn_out[base + 0]) = out0;
        *reinterpret_cast<float4*>(&attn_out[base + 4]) = out1;
    } else {
        const size_t mh    = size_t(m) * QSA_Q_HEADS + q_h;
        const size_t s_idx = mh * n_splits + split;
        if (lane == 0) {
            partial_m[s_idx] = m_i;
            partial_l[s_idx] = l_i;
        }
        float* op = partial_o + s_idx * QSA_HEAD_DIM + lane * 8;
        *reinterpret_cast<float4*>(op + 0) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(op + 4) = make_float4(o[4], o[5], o[6], o[7]);
    }
}

// Split-K Stage-2 reduction + fused * sigmoid(gate): grid(M, 16), block(256)
// Protected with `#pragma clang fp reassociate(off)` for 0.0 ULP determinism!
__global__ __launch_bounds__(256)
void k_qsa_splitk_reduce(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ gate_opt,
    float* __restrict__ attn_out,
    int n_splits
) {
    const int m   = static_cast<int>(blockIdx.x);
    const int q_h = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(threadIdx.x);

    const size_t mh = size_t(m) * QSA_Q_HEADS + q_h;
    const float* pm = partial_m + mh * n_splits;
    const float* pl = partial_l + mh * n_splits;

    float g_m = NEG_MASK_SCORE;
    for (int s = 0; s < n_splits; ++s) {
        if (pl[s] > 0.0f) g_m = fmaxf(g_m, pm[s]);
    }

    float g_l = 0.0f;
    float g_o = 0.0f;
    {
        #pragma clang fp reassociate(off)
        for (int s = 0; s < n_splits; ++s) {
            const float ls = pl[s];
            if (ls > 0.0f) {
                const float w = expf(pm[s] - g_m);
                g_l = fmaf(ls, w, g_l);
                g_o = fmaf(partial_o[(mh * n_splits + s) * QSA_HEAD_DIM + d], w, g_o);
            }
        }
    }

    float res = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const size_t out_idx = mh * QSA_HEAD_DIM + d;
    if (gate_opt != nullptr) {
        res *= sigmoid_f32(gate_opt[out_idx]);
    }
    attn_out[out_idx] = res;
}

// Fast Tiled WMMA Dense Causal Flash Attention Prefill (16Q / 2KV / D=256)
template <int KV_TYPE, bool IS_PAGED = false>
__device__ __forceinline__ void load_qsa_kv_tile_256(
    const void* __restrict__ cache,
    int kv_h,
    int kv_start,
    int kv_end,
    _Float16 s_kv[32][264],
    const int32_t* __restrict__ d_block_table_opt = nullptr
) {
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (KV_TYPE == QWEN4M_KV_F16) {
        const auto* c_f16 = static_cast<const _Float16*>(cache);
        #pragma unroll 1
        for (int iter = 0; iter < 8; ++iter) {
            const int idx    = iter * 128 + tid;
            const int r      = idx >> 5;
            const int c8     = (idx & 31) * 8;
            const int kv_pos = kv_start + r;
            Half8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (kv_pos < kv_end) {
                const size_t phys = IS_PAGED ? qwen4m_paged_kv_slot(d_block_table_opt, kv_pos) : size_t(kv_pos);
                v = *reinterpret_cast<const Half8*>(&c_f16[(phys * QSA_KV_HEADS + kv_h) * QSA_HEAD_DIM + c8]);
            }
            *reinterpret_cast<Half8*>(&s_kv[r][c8]) = v;
        }
    } else {
        const auto* c_q8 = static_cast<const block_q8_0*>(cache);
        #pragma unroll 1
        for (int iter = 0; iter < 2; ++iter) {
            const int idx    = iter * 128 + tid;
            const int r      = idx >> 3;
            const int blk    = idx & 7;
            const int kv_pos = kv_start + r;
            if (kv_pos < kv_end) {
                const size_t phys = IS_PAGED ? qwen4m_paged_kv_slot(d_block_table_opt, kv_pos) : size_t(kv_pos);
                const block_q8_0& wb = c_q8[(phys * QSA_KV_HEADS + kv_h) * 8 + blk];
                uint16_t dh;
                __builtin_memcpy(&dh, &wb.d, 2);
                const _Float16 d = bits_to_f16(dh);
                int32_t raw_q[8];
                __builtin_memcpy(raw_q, wb.qs, 32);
                const int8_t* qs = reinterpret_cast<const int8_t*>(raw_q);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    Half8 hv;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) hv[i] = static_cast<_Float16>(qs[q * 8 + i]) * d;
                    *reinterpret_cast<Half8*>(&s_kv[r][blk * 32 + q * 8]) = hv;
                }
            } else {
                const Half8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_kv[r][blk * 32 + q * 8]) = zero;
            }
        }
    }
}

template <int KV_TYPE, bool IS_PAGED = false>
__global__ __launch_bounds__(128, 2)
void k_qsa_dense_prefill_wmma(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ attn_out,
    int T,
    int base_pos,
    const int32_t* __restrict__ d_block_table_opt = nullptr
) {
    const int q_start = static_cast<int>(blockIdx.x) * 32;
    const int q_head  = static_cast<int>(blockIdx.y);
    const int kv_h    = q_head / QSA_GQA_RATIO;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_r  = wave >> 1;
    const int wave_d  = wave & 1;

    __shared__ alignas(16) _Float16 s_kv[32][264];
    __shared__ union {
        alignas(16) float scores[16][32];
        alignas(16) _Float16 probs[16][40];
    } s_sp[2];
    __shared__ float s_scalar[2][16];

    #pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
        const int idx   = iter * 128 + tid;
        const int r     = idx >> 6;
        const int d4    = (idx & 63) * 4;
        const int q_idx = q_start + r;
        _Float16* dst   = &s_kv[r][d4];
        if (q_idx < T) {
            const float4 qv = *reinterpret_cast<const float4*>(&q_rot[(size_t(q_idx) * QSA_Q_HEADS + q_head) * QSA_HEAD_DIM + d4]);
            dst[0] = static_cast<_Float16>(qv.x);
            dst[1] = static_cast<_Float16>(qv.y);
            dst[2] = static_cast<_Float16>(qv.z);
            dst[3] = static_cast<_Float16>(qv.w);
        } else {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }
    }
    __syncthreads();

    Half16 Q_reg[8];
    const int q_local_row = wave_r * 16 + lane16;
    const int d_wave_base = wave_d * 128;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) Q_reg[dt] = load_half16_lds(&s_kv[q_local_row][d_wave_base + dt * 16]);
    __syncthreads();

    Float8 O_reg[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) O_reg[dt] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i[8], l_i[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { m_i[j] = NEG_MASK_SCORE; l_i[j] = 0.0f; }

    const int max_q_in_tile = min(T - 1, q_start + 31);
    const int total_kv_end  = base_pos + max_q_in_tile + 1;
    const int min_q_pos     = base_pos + q_start;

    for (int kv_start = 0; kv_start < total_kv_end; kv_start += 32) {
        load_qsa_kv_tile_256<KV_TYPE, IS_PAGED>(k_cache, kv_h, kv_start, total_kv_end, s_kv, d_block_table_opt);
        __syncthreads();

        Float8 s0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 s1 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const Half16 k0 = load_half16_lds(&s_kv[lane16][d_wave_base + dt * 16]);
            const Half16 k1 = load_half16_lds(&s_kv[16 + lane16][d_wave_base + dt * 16]);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_reg[dt], k0, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_reg[dt], k1, s1);
        }

        if (wave_d == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                s_sp[wave_r].scores[r][lane16]      = s0[j];
                s_sp[wave_r].scores[r][16 + lane16] = s1[j];
            }
        }
        __syncthreads();

        const bool need_causal = (kv_start + 31 >= min_q_pos);
        if (wave_d == 0) {
            float sc0[8], sc1[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                sc0[j] = (s0[j] + s_sp[wave_r].scores[r][lane16]) * QSA_SCALE;
                sc1[j] = (s1[j] + s_sp[wave_r].scores[r][16 + lane16]) * QSA_SCALE;
                if (need_causal) {
                    const int q_pos = base_pos + q_start + wave_r * 16 + r;
                    if (kv_start + lane16 > q_pos)      sc0[j] = NEG_MASK_SCORE;
                    if (kv_start + 16 + lane16 > q_pos) sc1[j] = NEG_MASK_SCORE;
                }
            }
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                const float tmax = halfwave16_max(fmaxf(sc0[j], sc1[j]));
                float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f;
                if (tmax > NEG_MASK_THRESH) {
                    const float m_new = (l_i[j] > 0.0f) ? fmaxf(m_i[j], tmax) : tmax;
                    alpha = (l_i[j] > 0.0f) ? expf(m_i[j] - m_new) : 0.0f;
                    p0 = (sc0[j] > NEG_MASK_THRESH) ? expf(sc0[j] - m_new) : 0.0f;
                    p1 = (sc1[j] > NEG_MASK_THRESH) ? expf(sc1[j] - m_new) : 0.0f;
                    l_i[j] = l_i[j] * alpha + halfwave16_sum(p0 + p1);
                    m_i[j] = m_new;
                }
                s_sp[wave_r].probs[r][lane16]      = static_cast<_Float16>(p0);
                s_sp[wave_r].probs[r][16 + lane16] = static_cast<_Float16>(p1);
                if (lane16 == 0) s_scalar[wave_r][r] = alpha;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) O_reg[dt][j] *= alpha;
            }
        }

        load_qsa_kv_tile_256<KV_TYPE, IS_PAGED>(v_cache, kv_h, kv_start, total_kv_end, s_kv, d_block_table_opt);
        __syncthreads();

        if (wave_d == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float alpha = s_scalar[wave_r][2 * j + lane_hi];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) O_reg[dt][j] *= alpha;
            }
        }

        const Half16 p0_frag = load_half16_lds(&s_sp[wave_r].probs[lane16][0]);
        const Half16 p1_frag = load_half16_lds(&s_sp[wave_r].probs[lane16][16]);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d = d_wave_base + dt * 16 + lane16;
            Half16 v_frag;
            #pragma unroll
            for (int k = 0; k < 16; ++k) v_frag[k] = s_kv[k][d];
            O_reg[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_frag, v_frag, O_reg[dt]);
            #pragma unroll
            for (int k = 0; k < 16; ++k) v_frag[k] = s_kv[16 + k][d];
            O_reg[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_frag, v_frag, O_reg[dt]);
        }
        __syncthreads();
    }

    if (wave_d == 0 && lane16 == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = 2 * j + lane_hi;
            s_scalar[wave_r][r] = (l_i[j] > 0.0f) ? (1.0f / l_i[j]) : 0.0f;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + lane_hi;
        const int q_idx = q_start + wave_r * 16 + r;
        if (q_idx < T) {
            const float inv_l = s_scalar[wave_r][r];
            const size_t row_base = (size_t(q_idx) * QSA_Q_HEADS + q_head) * QSA_HEAD_DIM;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d = d_wave_base + dt * 16 + lane16;
                float v = O_reg[dt][j] * inv_l;
                if (gate != nullptr) v *= sigmoid_f32(gate[row_base + d]);
                attn_out[row_base + d] = v;
            }
        }
    }
}

template <int KV_TYPE>
__device__ __forceinline__ void load_qsa_kv_tile_256_indexed(
    const void* __restrict__ cache,
    int kv_h,
    const int32_t s_pos[32],
    int n_cur,
    _Float16 s_kv[32][264]
) {
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (KV_TYPE == QWEN4M_KV_F16) {
        const auto* c_f16 = static_cast<const _Float16*>(cache);
        #pragma unroll 1
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + tid;
            const int r   = idx >> 5;
            const int c8  = (idx & 31) * 8;
            Half8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (r < n_cur) {
                const int tp = s_pos[r];
                v = *reinterpret_cast<const Half8*>(&c_f16[(size_t(tp) * QSA_KV_HEADS + kv_h) * QSA_HEAD_DIM + c8]);
            }
            *reinterpret_cast<Half8*>(&s_kv[r][c8]) = v;
        }
    } else {
        const auto* c_q8 = static_cast<const block_q8_0*>(cache);
        #pragma unroll 1
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * 128 + tid;
            const int r   = idx >> 3;
            const int blk = idx & 7;
            if (r < n_cur) {
                const int tp = s_pos[r];
                const block_q8_0& wb = c_q8[(size_t(tp) * QSA_KV_HEADS + kv_h) * 8 + blk];
                uint16_t dh;
                __builtin_memcpy(&dh, &wb.d, 2);
                const _Float16 d = bits_to_f16(dh);
                int32_t raw_q[8];
                __builtin_memcpy(raw_q, wb.qs, 32);
                const int8_t* qs = reinterpret_cast<const int8_t*>(raw_q);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    Half8 hv;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) hv[i] = static_cast<_Float16>(qs[q * 8 + i]) * d;
                    *reinterpret_cast<Half8*>(&s_kv[r][blk * 32 + q * 8]) = hv;
                }
            } else {
                const Half8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_kv[r][blk * 32 + q * 8]) = zero;
            }
        }
    }
}

// Fast GQA-8 FP16 WMMA Sparse Prefill Attention (M > 8, 16Q / 2KV / D=256):
// Packs all 8 Q heads sharing 1 KV head into rows 0..7 of a 16x256 WMMA matrix!
// grid(M, 2 kv_heads), block(128) = 4 waves (64 dims/wave)
template <int KV_TYPE, bool IS_PAGED = false>
__global__ __launch_bounds__(128, 3)
void k_qsa_sparse_prefill_gqa8_wmma(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_opt,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ n_selected,
    float* __restrict__ attn_out,
    int base_pos,
    int top_k_blocks,
    const int32_t* __restrict__ d_block_table_opt = nullptr
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int kv_h = static_cast<int>(blockIdx.y);

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int d_base  = wave * 64;

    __shared__ alignas(16) _Float16 s_kv[32][264];
    __shared__ union {
        alignas(16) float part[3][8][32];
        alignas(16) _Float16 probs[16][40];
    } s_sp;
    __shared__ alignas(16) int32_t s_pos[32];
    __shared__ alignas(16) float   s_alpha[16];

    // Load 8 GQA Q heads for token m into s_kv[0..7][0..255], zero rows 8..15
    #pragma unroll 1
    for (int iter = 0; iter < 4; ++iter) {
        const int idx = iter * 128 + tid; // 0..511 -> 8 heads x 64 float4
        const int r   = idx >> 6;         // 0..7
        const int d4  = (idx & 63) * 4;
        const int q_h = kv_h * QSA_GQA_RATIO + r;
        const float4 qv = *reinterpret_cast<const float4*>(
            q_rot + (size_t(m) * QSA_Q_HEADS + q_h) * QSA_HEAD_DIM + d4);
        _Float16* dst = &s_kv[r][d4];
        dst[0] = static_cast<_Float16>(qv.x);
        dst[1] = static_cast<_Float16>(qv.y);
        dst[2] = static_cast<_Float16>(qv.z);
        dst[3] = static_cast<_Float16>(qv.w);
    }
    {
        const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * 128 + tid;
            const int r   = 8 + (idx >> 5); // 8..15
            const int c8  = (idx & 31) * 8;
            *reinterpret_cast<Half8*>(&s_kv[r][c8]) = z;
        }
    }
    __syncthreads();

    const Half16 Q0 = load_half16_lds(&s_kv[lane16][d_base +  0]);
    const Half16 Q1 = load_half16_lds(&s_kv[lane16][d_base + 16]);
    const Half16 Q2 = load_half16_lds(&s_kv[lane16][d_base + 32]);
    const Half16 Q3 = load_half16_lds(&s_kv[lane16][d_base + 48]);
    __syncthreads();

    Float8 O0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 O1 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 O2 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 O3 = {0, 0, 0, 0, 0, 0, 0, 0};

    float m_i[4], l_i[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { m_i[j] = NEG_MASK_SCORE; l_i[j] = 0.0f; }

    const int q_pos       = base_pos + m;
    const int n_comp_all  = (q_pos + 1) >> 2;
    const int tail_start  = n_comp_all * 4;
    const int tail_len    = (q_pos + 1) & 3;
    const int n_blks      = n_selected[m];
    const int total_items = n_blks * 4 + tail_len;
    const int32_t* sel_row = selected_blocks + size_t(m) * top_k_blocks;

    for (int it0 = 0; it0 < total_items; it0 += 32) {
        const int n_cur = min(32, total_items - it0);
        if (tid < 32) {
            if (tid < n_cur) {
                const int it = it0 + tid;
                int tp = (it < n_blks * 4)
                    ? (sel_row[it >> 2] * 4 + (it & 3))
                    : (tail_start + (it - n_blks * 4));
                if constexpr (IS_PAGED) {
                    tp = (d_block_table_opt[tp >> 6] << 6) + (tp & 63);
                }
                s_pos[tid] = tp;
            } else {
                s_pos[tid] = 0;
            }
        }
        __syncthreads();

        load_qsa_kv_tile_256_indexed<KV_TYPE>(k_cache, kv_h, s_pos, n_cur, s_kv);
        __syncthreads();

        Float8 s0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 s1 = {0, 0, 0, 0, 0, 0, 0, 0};
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q0, load_half16_lds(&s_kv[     lane16][d_base +  0]), s0);
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q0, load_half16_lds(&s_kv[16 + lane16][d_base +  0]), s1);
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q1, load_half16_lds(&s_kv[     lane16][d_base + 16]), s0);
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q1, load_half16_lds(&s_kv[16 + lane16][d_base + 16]), s1);
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q2, load_half16_lds(&s_kv[     lane16][d_base + 32]), s0);
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q2, load_half16_lds(&s_kv[16 + lane16][d_base + 32]), s1);
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q3, load_half16_lds(&s_kv[     lane16][d_base + 48]), s0);
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q3, load_half16_lds(&s_kv[16 + lane16][d_base + 48]), s1);

        if (wave > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = 2 * j + lane_hi;
                s_sp.part[wave - 1][r][lane16]      = s0[j];
                s_sp.part[wave - 1][r][16 + lane16] = s1[j];
            }
        }
        __syncthreads();

        if (wave == 0) {
            float sc0[4], sc1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = 2 * j + lane_hi;
                const float tot0 = (s0[j] + s_sp.part[0][r][lane16])
                                 + (s_sp.part[1][r][lane16] + s_sp.part[2][r][lane16]);
                const float tot1 = (s1[j] + s_sp.part[0][r][16 + lane16])
                                 + (s_sp.part[1][r][16 + lane16] + s_sp.part[2][r][16 + lane16]);
                sc0[j] = (lane16 < n_cur)      ? (tot0 * QSA_SCALE) : NEG_MASK_SCORE;
                sc1[j] = (16 + lane16 < n_cur) ? (tot1 * QSA_SCALE) : NEG_MASK_SCORE;
            }
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = 2 * j + lane_hi;
                const float tmax = halfwave16_max(fmaxf(sc0[j], sc1[j]));
                float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f;
                if (tmax > NEG_MASK_THRESH) {
                    const float m_new = (l_i[j] > 0.0f) ? fmaxf(m_i[j], tmax) : tmax;
                    alpha = (l_i[j] > 0.0f) ? expf(m_i[j] - m_new) : 0.0f;
                    p0 = (sc0[j] > NEG_MASK_THRESH) ? expf(sc0[j] - m_new) : 0.0f;
                    p1 = (sc1[j] > NEG_MASK_THRESH) ? expf(sc1[j] - m_new) : 0.0f;
                    l_i[j] = l_i[j] * alpha + halfwave16_sum(p0 + p1);
                    m_i[j] = m_new;
                }
                s_sp.probs[r][lane16]      = static_cast<_Float16>(p0);
                s_sp.probs[r][16 + lane16] = static_cast<_Float16>(p1);
                if (lane16 == 0) s_alpha[r] = alpha;
                O0[j] *= alpha; O1[j] *= alpha; O2[j] *= alpha; O3[j] *= alpha;
            }
            #pragma unroll
            for (int r0 = 8; r0 < 16; r0 += 2) {
                s_sp.probs[r0 + lane_hi][lane16]      = 0;
                s_sp.probs[r0 + lane_hi][16 + lane16] = 0;
            }
        }

        load_qsa_kv_tile_256_indexed<KV_TYPE>(v_cache, kv_h, s_pos, n_cur, s_kv);
        __syncthreads();

        if (wave > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float alpha = s_alpha[2 * j + lane_hi];
                O0[j] *= alpha; O1[j] *= alpha; O2[j] *= alpha; O3[j] *= alpha;
            }
        }

        const Half16 p0_frag = load_half16_lds(&s_sp.probs[lane16][0]);
        const Half16 p1_frag = load_half16_lds(&s_sp.probs[lane16][16]);
        auto pv_tile = [&](Float8& oreg, int doff) {
            const int d = d_base + doff + lane16;
            Half16 vf;
            #pragma unroll
            for (int k = 0; k < 16; ++k) vf[k] = s_kv[k][d];
            oreg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_frag, vf, oreg);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int k = 0; k < 16; ++k) vf[k] = s_kv[16 + k][d];
            oreg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_frag, vf, oreg);
            __builtin_amdgcn_sched_barrier(0);
        };
        pv_tile(O0,  0);
        pv_tile(O1, 16);
        pv_tile(O2, 32);
        pv_tile(O3, 48);
        __syncthreads();
    }

    if (wave == 0 && lane16 == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_alpha[2 * j + lane_hi] = (l_i[j] > 0.0f) ? (1.0f / l_i[j]) : 0.0f;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = 2 * j + lane_hi;
        const float inv_l = s_alpha[r];
        const size_t row_base = (size_t(m) * QSA_Q_HEADS + kv_h * QSA_GQA_RATIO + r) * QSA_HEAD_DIM;
        #define Q4M_QSA_SP_ST(OREG, DOFF) do { \
            const int d = d_base + (DOFF) + lane16; \
            float v = (OREG)[j] * inv_l; \
            if (gate_opt != nullptr) v *= sigmoid_f32(gate_opt[row_base + d]); \
            attn_out[row_base + d] = v; \
        } while (0)
        Q4M_QSA_SP_ST(O0,  0);
        Q4M_QSA_SP_ST(O1, 16);
        Q4M_QSA_SP_ST(O2, 32);
        Q4M_QSA_SP_ST(O3, 48);
        #undef Q4M_QSA_SP_ST
    }
}

// ============================================================================
// 5. Native 1-Layer MTP Helpers (`mtp.pre_fc_norm_embedding`, UNGROUPED 8192
//    `mtp.pre_fc_norm_hidden`, and broadcast-add `h_proj[m,c,d] + e_proj[m,d]`)
// ============================================================================

// General ungrouped RMSNorm (single-pass register-cached for dim==2048 & dim==8192!)
// grid(M), block(256)
__global__ __launch_bounds__(256)
void k_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w_opt,
    float* __restrict__ out,
    int dim,
    float eps
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* x_row = x + size_t(m) * dim;
    float* o_row       = out + size_t(m) * dim;
    __shared__ float s_red[8];

    if (dim == 2048) {
        float xv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const float v = x_row[it * 256 + tid];
            xv[it] = v;
            sq = fmaf(v, v, sq);
        }
        sq = wave32_sum(sq);
        if (lane == 0) s_red[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float tot = wave32_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int d = it * 256 + tid;
            const float wv = (w_opt != nullptr) ? w_opt[d] : 1.0f;
            o_row[d] = xv[it] * inv_rms * wv;
        }
        return;
    }

    if (dim == 8192) {
        // UNGROUPED over ALL 8192 floats (8 float4s = 32 floats/thread, 1 DRAM pass!)
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        float4* o4       = reinterpret_cast<float4*>(o_row);
        float4 xv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const float4 v = x4[it * 256 + tid];
            xv[it] = v;
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        sq = wave32_sum(sq);
        if (lane == 0) s_red[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float tot = wave32_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 8192.0f) + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];
        const float4* w4 = (w_opt != nullptr) ? reinterpret_cast<const float4*>(w_opt) : nullptr;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int i = it * 256 + tid;
            const float4 v = xv[it];
            if (w4 != nullptr) {
                const float4 w = w4[i];
                o4[i] = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
            } else {
                o4[i] = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float v = x_row[d];
        sq = fmaf(v, v, sq);
    }
    sq = wave32_sum(sq);
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float tot = wave32_sum((lane < 8) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    for (int d = tid; d < dim; d += 256) {
        const float wv = (w_opt != nullptr) ? w_opt[d] : 1.0f;
        o_row[d] = x_row[d] * inv_rms * wv;
    }
}

// Fused 1-launch MTP pre-FC norm:
//   blockIdx.y == 0: embd [M, n_embd] (ungrouped n_embd=2048) + optional Q8_1 (GROUP128 or FAST32)
//   blockIdx.y == 1: hidden_hc [M, hc*n_embd] (UNGROUPED full 8192!) + optional Q8_1 for [M*hc, n_embd]
// grid(M, 2), block(256)
__global__ __launch_bounds__(256)
void k_mtp_pre_fc_norm(
    const float* __restrict__ embd,
    const float* __restrict__ w_norm_embd,
    const float* __restrict__ hidden_hc,
    const float* __restrict__ w_norm_hid,
    float* __restrict__ embd_norm_out,
    void* __restrict__ embd_q8_opt,
    float* __restrict__ hid_norm_out,
    void* __restrict__ hid_q8_opt,
    int q8_out_fmt,
    int hc,
    int n_embd,
    float eps
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int kind = static_cast<int>(blockIdx.y); // 0 = embd, 1 = hidden_hc
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[8];
    const int n_blks_c = n_embd >> 5;

    if (kind == 0) {
        const float* x_row = embd + size_t(m) * n_embd;
        float* o_row       = embd_norm_out + size_t(m) * n_embd;
        if (n_embd == 2048) {
            float xv[8];
            float sq = 0.0f;
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const float v = x_row[it * 256 + tid];
                xv[it] = v;
                sq = fmaf(v, v, sq);
            }
            sq = wave32_sum(sq);
            if (lane == 0) s_red[wave] = sq;
            __syncthreads();
            if (wave == 0) {
                float tot = wave32_sum((lane < 8) ? s_red[lane] : 0.0f);
                if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float inv_rms = s_red[0];
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int d = it * 256 + tid;
                const float val = xv[it] * inv_rms * w_norm_embd[d];
                o_row[d] = val;
                if (embd_q8_opt != nullptr) {
                    store_wave32_q8_out(embd_q8_opt, q8_out_fmt, size_t(m), it * 8 + wave, 2048, lane, val);
                }
            }
            return;
        }

        float sq = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float v = x_row[d];
            sq = fmaf(v, v, sq);
        }
        sq = wave32_sum(sq);
        if (lane == 0) s_red[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float tot = wave32_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(tot / float(n_embd) + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];
        for (int d0 = 0; d0 < n_embd; d0 += 256) {
            const int blk = (d0 >> 5) + wave;
            if (blk < n_blks_c) {
                const int d = d0 + tid;
                const float val = x_row[d] * inv_rms * w_norm_embd[d];
                o_row[d] = val;
                if (embd_q8_opt != nullptr) {
                    store_wave32_q8_out(embd_q8_opt, q8_out_fmt, size_t(m), blk, n_embd, lane, val);
                }
            }
        }
    } else {
        // UNGROUPED RMSNorm over full hc * n_embd (8192)!
        const int hc_dim   = hc * n_embd;
        const float* x_row = hidden_hc + size_t(m) * hc_dim;
        float* o_row       = hid_norm_out + size_t(m) * hc_dim;

        float sq = 0.0f;
        for (int d = tid; d < hc_dim; d += 256) {
            const float v = x_row[d];
            sq = fmaf(v, v, sq);
        }
        sq = wave32_sum(sq);
        if (lane == 0) s_red[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float tot = wave32_sum((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = rsqrtf(tot / float(hc_dim) + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];

        const int total_blks = hc * n_blks_c;
        for (int d0 = 0; d0 < hc_dim; d0 += 256) {
            const int blk_all = (d0 >> 5) + wave;
            if (blk_all < total_blks) {
                const int d   = d0 + tid;
                const float val = x_row[d] * inv_rms * w_norm_hid[d];
                o_row[d] = val;
                if (hid_q8_opt != nullptr) {
                    const int c     = blk_all / n_blks_c;
                    const int blk_c = blk_all % n_blks_c;
                    store_wave32_q8_out(hid_q8_opt, q8_out_fmt, size_t(m) * hc + c, blk_c, n_embd, lane, val);
                }
            }
        }
    }
}

// MTP residual broadcast-add: out_hc[m, c, d] = h_proj[m, c, d] + e_proj[m, d]
// grid(ceil(n_embd / 1024), M) or scalar grid(ceil(n_embd / 256), M), block(256)
__global__ __launch_bounds__(256)
void k_hc_broadcast_add(
    const float* __restrict__ h_proj,
    const float* __restrict__ e_proj,
    float* __restrict__ out_hc,
    int M,
    int hc,
    int n_embd
) {
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;

    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        const int d4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        if (d4 >= n4) return;
        const float4 e = reinterpret_cast<const float4*>(e_proj + size_t(m) * n_embd)[d4];
        const float* hp_m = h_proj + size_t(m) * hc * n_embd;
        float* op_m       = out_hc + size_t(m) * hc * n_embd;
        for (int c = 0; c < hc; ++c) {
            const float4 h = reinterpret_cast<const float4*>(hp_m + size_t(c) * n_embd)[d4];
            reinterpret_cast<float4*>(op_m + size_t(c) * n_embd)[d4] =
                make_float4(h.x + e.x, h.y + e.y, h.z + e.z, h.w + e.w);
        }
    } else {
        const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        if (d >= n_embd) return;
        const float e = e_proj[size_t(m) * n_embd + d];
        const float* hp_m = h_proj + size_t(m) * hc * n_embd;
        float* op_m       = out_hc + size_t(m) * hc * n_embd;
        for (int c = 0; c < hc; ++c) {
            op_m[size_t(c) * n_embd + d] = hp_m[size_t(c) * n_embd + d] + e;
        }
    }
}

// ============================================================================
// 6. Batched / Speculative & Single-Graph Glue Helpers
// ============================================================================

__device__ __forceinline__ bool better_argmax(float v, uint32_t id, float best_v, uint32_t best_id) {
    return (v > best_v) || (v == best_v && id < best_id);
}

// Workspace-free single-launch deterministic argmax over [B, V] logits (HIP-Graph-safe!)
// grid(B), block(512) = 16 waves/row, vectorized float4 scan + deterministic smaller-ID tie-break!
__global__ __launch_bounds__(512)
void k_argmax_token(
    const float* __restrict__ d_logits,
    uint32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_vals_opt,
    int V
) {
    const int b    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* row = d_logits + size_t(b) * V;
    float best_v     = NEG_MASK_SCORE;
    uint32_t best_id = 0xFFFFFFFFu;

    const int n4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < n4; i += 512) {
        const float4 v4 = row4[i];
        const uint32_t base = static_cast<uint32_t>(i * 4);
        if (better_argmax(v4.x, base + 0u, best_v, best_id)) { best_v = v4.x; best_id = base + 0u; }
        if (better_argmax(v4.y, base + 1u, best_v, best_id)) { best_v = v4.y; best_id = base + 1u; }
        if (better_argmax(v4.z, base + 2u, best_v, best_id)) { best_v = v4.z; best_id = base + 2u; }
        if (better_argmax(v4.w, base + 3u, best_v, best_id)) { best_v = v4.w; best_id = base + 3u; }
    }
    const int tail_start = n4 * 4;
    if (tail_start + tid < V) {
        const uint32_t idx = static_cast<uint32_t>(tail_start + tid);
        const float v = row[idx];
        if (better_argmax(v, idx, best_v, best_id)) { best_v = v; best_id = idx; }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov    = __shfl_xor(best_v, off, WAVE_SIZE);
        const uint32_t oi = __shfl_xor(best_id, off, WAVE_SIZE);
        if (better_argmax(ov, oi, best_v, best_id)) { best_v = ov; best_id = oi; }
    }

    __shared__ float    s_val[16];
    __shared__ uint32_t s_id[16];
    if (lane == 0) {
        s_val[wave] = best_v;
        s_id[wave]  = best_id;
    }
    __syncthreads();

    if (wave == 0) {
        float wv    = (lane < 16) ? s_val[lane] : NEG_MASK_SCORE;
        uint32_t wi = (lane < 16) ? s_id[lane]  : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov    = __shfl_xor(wv, off, WAVE_SIZE);
            const uint32_t oi = __shfl_xor(wi, off, WAVE_SIZE);
            if (better_argmax(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            d_out_tokens[b] = (wi == 0xFFFFFFFFu) ? 0u : wi;
            if (d_out_vals_opt != nullptr) d_out_vals_opt[b] = wv;
        }
    }
}

__global__ __launch_bounds__(32)
void k_copy_sampled_to_next_token(
    const uint32_t* __restrict__ d_sampled_tokens,
    uint32_t* __restrict__ d_next_tokens,
    int32_t* __restrict__ d_pos_opt,
    int B,
    int pos_delta
) {
    const int b = static_cast<int>(threadIdx.x);
    if (b >= B) return;
    d_next_tokens[b] = d_sampled_tokens[b];
    if (d_pos_opt != nullptr && pos_delta != 0) {
        d_pos_opt[b] += pos_delta;
    }
}

__global__ __launch_bounds__(32)
void k_copy_top256_argmax_to_next_token(
    const uint32_t* __restrict__ d_top256_packed,
    uint32_t* __restrict__ d_next_tokens,
    int32_t* __restrict__ d_pos_opt,
    int B,
    int pos_delta
) {
    const int b = static_cast<int>(threadIdx.x);
    if (b >= B) return;
    d_next_tokens[b] = d_top256_packed[size_t(b) * 516u + 1u];
    if (d_pos_opt != nullptr && pos_delta != 0) {
        d_pos_opt[b] += pos_delta;
    }
}

// ============================================================================
// 7. High-BW Coalesced BF16 GEMV/WMMA + Zero-LDS Wave32 MoE Router Top-K
// ============================================================================

// Peak-BW Coalesced uint4 BF16 GEMV (M <= 8, 1 full row per WG -> 256 WGs for router, 512 for idx_q!).
// 256 threads x 8 BF16 = 2048 elems (4 KiB contiguous burst in ONE single pass, ZERO K-loop barriers,
// ZERO x LDS staging — x_f32 is 8-64 KiB and stays 100% L1/L2 resident!).
// Exact identical accumulation order across M_MAX = 1, 4, 8 -> 100.000% bit-exact M=1 == MTP!
// grid(N), block(256)
template <int M_MAX>
__global__ __launch_bounds__(256)
void k_gemv_bf16_u4(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K,
    int add_residual
) {
    const int row  = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wave = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    const uint16_t* wr = w_bf16 + size_t(row) * K;
    float acc[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) acc[t] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 2048) {
        const int k = k0 + tid * 8;
        if (k < K) {
            const uint4 r = *reinterpret_cast<const uint4*>(wr + k);
            const float w0 = bf16_to_f32(uint16_t(r.x));
            const float w1 = bf16_to_f32(uint16_t(r.x >> 16));
            const float w2 = bf16_to_f32(uint16_t(r.y));
            const float w3 = bf16_to_f32(uint16_t(r.y >> 16));
            const float w4 = bf16_to_f32(uint16_t(r.z));
            const float w5 = bf16_to_f32(uint16_t(r.z >> 16));
            const float w6 = bf16_to_f32(uint16_t(r.w));
            const float w7 = bf16_to_f32(uint16_t(r.w >> 16));
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const float* xt = x_f32 + size_t(t) * K + k;
                    const float4 xa = *reinterpret_cast<const float4*>(xt);
                    const float4 xb = *reinterpret_cast<const float4*>(xt + 4);
                    acc[t] = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xa.z, fmaf(w3, xa.w, acc[t]))));
                    acc[t] = fmaf(w4, xb.x, fmaf(w5, xb.y, fmaf(w6, xb.z, fmaf(w7, xb.w, acc[t]))));
                }
            }
        }
    }

    __shared__ float s_red[M_MAX][8];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float v = wave32_sum(acc[t]);
            if (lane == 0) s_red[t][wave] = v;
        }
    }
    __syncthreads();

    if (wave == 0) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v = wave32_sum((lane < 8) ? s_red[t][lane] : 0.0f);
                if (lane == 0) {
                    const size_t idx = size_t(t) * N + row;
                    if (add_residual) out_f32[idx] += v;
                    else              out_f32[idx]  = v;
                }
            }
        }
    }
}

// Native BF16 WMMA Prefill GEMM (M > 8, BM=64, BN=64, BK=64 -> 18 KiB LDS, 3 WGs/CU!).
// Loads BF16 weights with zero dequant conversion via uint4 straight to LDS!
// grid((N + 63) / 64, (M + 63) / 64), block(256)
__global__ __launch_bounds__(256, 3)
void k_gemm_bf16_prefill_wmma(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K,
    int add_residual
) {
    const int n0      = static_cast<int>(blockIdx.x) * 64;
    const int m0      = static_cast<int>(blockIdx.y) * 64;
    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 2;
    const int wn      = wave & 3;

    __shared__ alignas(16) uint16_t s_X[64][72];
    __shared__ alignas(16) uint16_t s_W[64][72];

    Float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int w_nr  = tid >> 1;
    const int w_kh  = tid & 1;
    const int gn_ld = n0 + w_nr;
    const uint16_t* w_rp = (tid < 128 && gn_ld < N) ? (w_bf16 + size_t(gn_ld) * K) : nullptr;

    const int xt    = tid - 128;
    const int x_mr  = xt >> 1;
    const int x_kh  = xt & 1;
    const int gm_ld = m0 + x_mr;
    const float* x_rp = (tid >= 128 && gm_ld < M) ? (x_f32 + size_t(gm_ld) * K) : nullptr;

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
        if (tid < 128) {
            uint16_t* wdst = &s_W[w_nr][w_kh * 32];
            const int gk0 = k0 + w_kh * 32;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int gk = gk0 + it * 8;
                if (w_rp != nullptr && gk < K) {
                    *reinterpret_cast<uint4*>(wdst + it * 8) = *reinterpret_cast<const uint4*>(w_rp + gk);
                } else {
                    *reinterpret_cast<uint4*>(wdst + it * 8) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            uint16_t* xdst = &s_X[x_mr][x_kh * 32];
            const int gk0 = k0 + x_kh * 32;
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int gk = gk0 + it * 4;
                if (x_rp != nullptr && gk < K) {
                    const float4 xv = *reinterpret_cast<const float4*>(x_rp + gk);
                    const uint32_t b01 = uint32_t(f32_to_bf16_rne(xv.x)) | (uint32_t(f32_to_bf16_rne(xv.y)) << 16);
                    const uint32_t b23 = uint32_t(f32_to_bf16_rne(xv.z)) | (uint32_t(f32_to_bf16_rne(xv.w)) << 16);
                    *reinterpret_cast<uint2*>(xdst + it * 4) = make_uint2(b01, b23);
                } else {
                    *reinterpret_cast<uint2*>(xdst + it * 4) = make_uint2(0, 0);
                }
            }
        }
        __syncthreads();

        const int m_sub = wm * 32;
        const int n_sub = wn * 16;
        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            if (k0 + ks * 16 < K) {
                const int ko = ks * 16;
                const Bf16_16 b  = load_bf16_16_lds(&s_W[n_sub + lane16][ko]);
                const Bf16_16 a0 = load_bf16_16_lds(&s_X[m_sub +  0 + lane16][ko]);
                const Bf16_16 a1 = load_bf16_16_lds(&s_X[m_sub + 16 + lane16][ko]);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b, c0);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b, c1);
            }
        }
        __syncthreads();
    }

    const int gn = n0 + wn * 16 + lane16;
    if (gn < N) {
        const int m_sub = m0 + wm * 32;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gm0 = m_sub + 2 * j + lane_hi;
            const int gm1 = gm0 + 16;
            if (gm0 < M) {
                const size_t i0 = size_t(gm0) * N + gn;
                if (add_residual) out_f32[i0] += c0[j];
                else              out_f32[i0]  = c0[j];
            }
            if (gm1 < M) {
                const size_t i1 = size_t(gm1) * N + gn;
                if (add_residual) out_f32[i1] += c1[j];
                else              out_f32[i1]  = c1[j];
            }
        }
    }
}

// Zero-LDS Wave32 Softmax + Exact Top-K + Optional M=1 Ascending CSR Schedule (n_experts <= 256!)
// 1 Wave32 per token, ZERO shared memory, ZERO __syncthreads(), deterministic tie-break (smaller ID).
// grid(M), block(32)
__global__ __launch_bounds__(32)
void k_moe_softmax_topk_wave32(
    const float* __restrict__ router_logits, // [M, n_experts]
    int32_t* __restrict__ out_expert_ids,    // [M, top_k]
    float* __restrict__ out_expert_weights,  // [M, top_k]
    int32_t* __restrict__ out_unique_experts_m1_opt,
    int32_t* __restrict__ out_offsets_m1_opt,
    int32_t* __restrict__ out_pair_tokens_m1_opt,
    int32_t* __restrict__ out_pair_slots_m1_opt,
    int32_t* __restrict__ out_n_unique_m1_opt,
    int n_experts,
    int top_k,
    int norm_topk_prob,
    float weights_scale
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const float* logits = router_logits + size_t(m) * n_experts;

    float vals[8];
    float lmax = NEG_MASK_SCORE;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int e = r * 32 + lane;
        const float v = (e < n_experts) ? logits[e] : NEG_MASK_SCORE;
        vals[r] = v;
        if (e < n_experts) lmax = fmaxf(lmax, v);
    }
    const float max_v = wave32_max(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int e = r * 32 + lane;
        if (e < n_experts) {
            const float ev = expf(vals[r] - max_v);
            vals[r] = ev;
            lsum += ev;
        } else {
            vals[r] = -2.0f;
        }
    }
    const float tot_sum = wave32_sum(lsum);
    const float inv_sum = (tot_sum > 0.0f) ? (1.0f / tot_sum) : 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r * 32 + lane < n_experts) vals[r] *= inv_sum;
    }

    float   my_w  = 0.0f;
    int32_t my_id = 0;
    float   wsum  = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float   bv = -1.0f;
        int32_t bi = 0x7FFFFFFF;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int32_t e = r * 32 + lane;
            const float   v = vals[r];
            if (e < n_experts && ((v > bv) || (v == bv && e < bi))) {
                bv = v;
                bi = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(bv, off, WAVE_SIZE);
            const int32_t oi = __shfl_xor(bi, off, WAVE_SIZE);
            if ((ov > bv) || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        wsum += bv;
        if (lane == k) {
            my_w  = bv;
            my_id = bi;
        }
        // Mask out selected expert in-register
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r * 32 + lane == bi) vals[r] = -2.0f;
        }
    }

    if (lane < top_k) {
        float w = my_w;
        if (norm_topk_prob) {
            w /= fmaxf(wsum, 1e-20f);
        }
        if (weights_scale != 0.0f && weights_scale != 1.0f) {
            w *= weights_scale;
        }
        out_expert_ids[size_t(m) * top_k + lane]     = my_id;
        out_expert_weights[size_t(m) * top_k + lane] = w;
    }

    if (out_unique_experts_m1_opt != nullptr && m == 0) {
        int rank = 0;
        for (int j = 0; j < top_k; ++j) {
            const int32_t oj = __shfl(my_id, j, WAVE_SIZE);
            if (oj < my_id) ++rank;
        }
        if (lane < top_k) {
            out_unique_experts_m1_opt[rank] = my_id;
            out_offsets_m1_opt[rank]        = rank;
            out_pair_tokens_m1_opt[rank]    = 0;
            out_pair_slots_m1_opt[rank]     = lane;
        }
        if (lane == 0) {
            out_offsets_m1_opt[top_k] = top_k;
            *out_n_unique_m1_opt      = top_k;
        }
    }
}

// Single-launch fused Wave32 Softmax + Top-K + Compact CSR Schedule for M = 2..8 & n_experts <= 256!
// Eliminates 40 separate k_q4m_moe_build_schedule_256 launches per verify/batched step!
// Uses exact identical Wave32 softmax+topk math as k_moe_softmax_topk_wave32 -> 100% bit-exact!
// grid(1), block(256)
__global__ __launch_bounds__(256)
void k_moe_softmax_topk_sched_fused(
    const float* __restrict__ router_logits, // [M, n_experts]
    int32_t* __restrict__ out_expert_ids,    // [M, top_k]
    float* __restrict__ out_expert_weights,  // [M, top_k]
    int32_t* __restrict__ out_unique_experts,
    int32_t* __restrict__ out_offsets,
    int32_t* __restrict__ out_pair_tokens,
    int32_t* __restrict__ out_pair_slots,
    int32_t* __restrict__ out_n_unique,
    int M,
    int n_experts,
    int top_k,
    int norm_topk_prob,
    float weights_scale
) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5; // 0..7 -> token m = wave!
    const int lane  = tid & 31;
    const int total = M * top_k;

    __shared__ int32_t s_count[256];
    __shared__ int32_t s_cursor[256];
    __shared__ int32_t s_wsum_cnt[8];
    __shared__ int32_t s_wsum_act[8];
    __shared__ int32_t s_eids[128]; // M <= 8, top_k <= 16 -> <= 128

    s_count[tid] = 0;
    __syncthreads();

    if (wave < M) {
        const int m = wave;
        const float* logits = router_logits + size_t(m) * n_experts;

        float vals[8];
        float lmax = NEG_MASK_SCORE;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = r * 32 + lane;
            const float v = (e < n_experts) ? logits[e] : NEG_MASK_SCORE;
            vals[r] = v;
            if (e < n_experts) lmax = fmaxf(lmax, v);
        }
        const float max_v = wave32_max(lmax);

        float lsum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = r * 32 + lane;
            if (e < n_experts) {
                const float ev = expf(vals[r] - max_v);
                vals[r] = ev;
                lsum += ev;
            } else {
                vals[r] = -2.0f;
            }
        }
        const float tot_sum = wave32_sum(lsum);
        const float inv_sum = (tot_sum > 0.0f) ? (1.0f / tot_sum) : 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r * 32 + lane < n_experts) vals[r] *= inv_sum;
        }

        float   my_w  = 0.0f;
        int32_t my_id = 0;
        float   wsum  = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            float   bv = -1.0f;
            int32_t bi = 0x7FFFFFFF;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t e = r * 32 + lane;
                const float   v = vals[r];
                if (e < n_experts && ((v > bv) || (v == bv && e < bi))) {
                    bv = v;
                    bi = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor(bv, off, WAVE_SIZE);
                const int32_t oi = __shfl_xor(bi, off, WAVE_SIZE);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            wsum += bv;
            if (lane == k) {
                my_w  = bv;
                my_id = bi;
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r * 32 + lane == bi) vals[r] = -2.0f;
            }
        }

        if (lane < top_k) {
            float w = my_w;
            if (norm_topk_prob) {
                w /= fmaxf(wsum, 1e-20f);
            }
            if (weights_scale != 0.0f && weights_scale != 1.0f) {
                w *= weights_scale;
            }
            const int p = m * top_k + lane;
            out_expert_ids[p]     = my_id;
            out_expert_weights[p] = w;
            s_eids[p]             = my_id;
            if (my_id >= 0 && my_id < n_experts) {
                atomicAdd(&s_count[my_id], 1);
            }
        }
    }
    __syncthreads();

    const int cnt = (tid < n_experts) ? s_count[tid] : 0;
    const int act = (cnt > 0) ? 1 : 0;

    int inc_cnt = cnt;
    int inc_act = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int pc = __shfl_up(inc_cnt, off, WAVE_SIZE);
        const int pa = __shfl_up(inc_act, off, WAVE_SIZE);
        if (lane >= off) {
            inc_cnt += pc;
            inc_act += pa;
        }
    }
    if (lane == 31) {
        s_wsum_cnt[wave] = inc_cnt;
        s_wsum_act[wave] = inc_act;
    }
    __syncthreads();

    if (wave == 0 && lane < 8) {
        int wc = s_wsum_cnt[lane];
        int wa = s_wsum_act[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int pc = __shfl_up(wc, off, WAVE_SIZE);
            const int pa = __shfl_up(wa, off, WAVE_SIZE);
            if (lane >= off) {
                wc += pc;
                wa += pa;
            }
        }
        s_wsum_cnt[lane] = wc;
        s_wsum_act[lane] = wa;
    }
    __syncthreads();

    const int base_cnt = (wave > 0) ? s_wsum_cnt[wave - 1] : 0;
    const int base_act = (wave > 0) ? s_wsum_act[wave - 1] : 0;
    const int excl_cnt = base_cnt + inc_cnt - cnt;
    const int excl_act = base_act + inc_act - act;

    s_cursor[tid] = excl_cnt;
    if (tid < n_experts && act != 0) {
        out_unique_experts[excl_act] = tid;
        out_offsets[excl_act]        = excl_cnt;
    }
    if (tid == 0) {
        const int total_u = s_wsum_act[7];
        out_offsets[total_u] = total;
        *out_n_unique        = total_u;
    }
    __syncthreads();

    if (tid < total) {
        const int eid = s_eids[tid];
        if (eid >= 0 && eid < n_experts) {
            const int pos = atomicAdd(&s_cursor[eid], 1);
            out_pair_tokens[pos] = tid / top_k;
            out_pair_slots[pos]  = tid % top_k;
        }
    }
}

// Compact CSR schedule builder for n_experts <= 256 (grid(1), block(256))
__global__ __launch_bounds__(256)
void k_q4m_moe_build_schedule_256(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ out_unique_experts,
    int32_t* __restrict__ out_offsets,
    int32_t* __restrict__ out_pair_tokens,
    int32_t* __restrict__ out_pair_slots,
    int32_t* __restrict__ out_n_unique,
    int M,
    int n_experts,
    int top_k
) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int total = M * top_k;

    __shared__ int32_t s_count[256];
    __shared__ int32_t s_cursor[256];
    __shared__ int32_t s_wsum_cnt[8];
    __shared__ int32_t s_wsum_act[8];

    s_count[tid] = 0;
    __syncthreads();

    for (int p = tid; p < total; p += 256) {
        const int eid = expert_ids[p];
        if (eid >= 0 && eid < n_experts) {
            atomicAdd(&s_count[eid], 1);
        }
    }
    __syncthreads();

    const int cnt = (tid < n_experts) ? s_count[tid] : 0;
    const int act = (cnt > 0) ? 1 : 0;

    int inc_cnt = cnt;
    int inc_act = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int pc = __shfl_up(inc_cnt, off, WAVE_SIZE);
        const int pa = __shfl_up(inc_act, off, WAVE_SIZE);
        if (lane >= off) {
            inc_cnt += pc;
            inc_act += pa;
        }
    }
    if (lane == 31) {
        s_wsum_cnt[wave] = inc_cnt;
        s_wsum_act[wave] = inc_act;
    }
    __syncthreads();

    if (wave == 0 && lane < 8) {
        int wc = s_wsum_cnt[lane];
        int wa = s_wsum_act[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int pc = __shfl_up(wc, off, WAVE_SIZE);
            const int pa = __shfl_up(wa, off, WAVE_SIZE);
            if (lane >= off) {
                wc += pc;
                wa += pa;
            }
        }
        s_wsum_cnt[lane] = wc;
        s_wsum_act[lane] = wa;
    }
    __syncthreads();

    const int base_cnt = (wave > 0) ? s_wsum_cnt[wave - 1] : 0;
    const int base_act = (wave > 0) ? s_wsum_act[wave - 1] : 0;
    const int excl_cnt = base_cnt + inc_cnt - cnt;
    const int excl_act = base_act + inc_act - act;

    s_cursor[tid] = excl_cnt;
    if (tid < n_experts && act != 0) {
        out_unique_experts[excl_act] = tid;
        out_offsets[excl_act]        = excl_cnt;
    }
    if (tid == 0) {
        const int total_u = s_wsum_act[7];
        out_offsets[total_u] = total;
        *out_n_unique        = total_u;
    }
    __syncthreads();

    for (int p = tid; p < total; p += 256) {
        const int eid = expert_ids[p];
        if (eid >= 0 && eid < n_experts) {
            const int pos = atomicAdd(&s_cursor[eid], 1);
            out_pair_tokens[pos] = p / top_k;
            out_pair_slots[pos]  = p % top_k;
        }
    }
}

} // namespace

// ============================================================================
// Public C ABI (`qwen4m_*` — zero symbol collision with `qwen4exp_*` / `qwen38_*`)
// ============================================================================
extern "C" {

size_t qwen4m_q8_group_row_bytes(int K) {
    if (K <= 0) return 0;
    return size_t((K + 127) / 128) * sizeof(q4m_q8_1_group);
}

size_t qwen4m_hc_mix_workspace_bytes(int M, int hc, int n_embd, int hc_lr) {
    if (M <= 0 || hc <= 0 || n_embd <= 0 || hc_lr <= 0) return 0;
    const size_t hc_dim = size_t(hc) * size_t(n_embd);
    size_t total = 0;
    total += align_up_256(size_t(M) * hc_dim * sizeof(float));        // xn
    total += align_up_256(size_t(M) * size_t(hc_lr) * sizeof(float)); // lo
    total += align_up_256(size_t(M) * hc_dim * sizeof(float));        // gate_raw (also hosts xn_q8 + split-k)
    total += align_up_256(size_t(M) * size_t(hc) * sizeof(float));    // inj_raw
    return total;
}

size_t qwen4m_ple_workspace_bytes(int M, int hc, int n_embd) {
    if (M <= 0 || hc <= 0 || n_embd <= 0) return 0;
    const size_t hc_dim = size_t(hc) * size_t(n_embd);
    size_t total = 0;
    total += align_up_256(size_t(M) * hc_dim * sizeof(float));           // key
    total += align_up_256(size_t(M) * size_t(n_embd) * sizeof(float));   // value
    total += align_up_256(size_t(M) * hc_dim * sizeof(float));           // gated
    total += align_up_256(size_t(M) * hc_dim * sizeof(float));           // norm_out
    total += align_up_256(size_t(M) * qwen4m_q8_group_row_bytes(n_embd));// ple_q8 (for Q8_0 multi_decode!)
    return total;
}

size_t qwen4m_deltanet_state_bytes(int state_is_f16) {
    const size_t elem = state_is_f16 ? 2u : 4u;
    return size_t(DN_V_HEADS) * size_t(DN_HEAD_DIM) * size_t(DN_HEAD_DIM) * elem;
}

size_t qwen4m_qsa_kv_slot_bytes(int kv_type) {
    if (kv_type == QWEN4M_KV_F16) {
        return size_t(QSA_KV_HEADS) * size_t(QSA_HEAD_DIM) * 2u; // 1024 B
    }
    return size_t(QSA_KV_HEADS) * size_t(QSA_HEAD_DIM / 32) * sizeof(block_q8_0); // 544 B
}

size_t qwen4m_qsa_idx_block_bytes(int idx_kv_type) {
    if (idx_kv_type == QWEN4M_KV_F16) {
        return size_t(QSA_IDX_DIM) * 2u; // 256 B
    }
    return size_t(QSA_IDX_DIM / 32) * sizeof(block_q8_0); // 136 B
}

size_t qwen4m_qsa_indexer_workspace_bytes(int M, int max_blocks) {
    if (M <= 0 || max_blocks <= 0) return 0;
    return align_up_256(size_t(M) * size_t(max_blocks) * sizeof(float));
}

size_t qwen4m_qsa_attn_workspace_bytes(int max_m) {
    if (max_m <= 0) return 0;
    const size_t mhs = size_t(max_m) * size_t(QSA_Q_HEADS) * size_t(QSA_MAX_SPLITS);
    size_t total = 0;
    total += align_up_256(mhs * size_t(QSA_HEAD_DIM) * sizeof(float)); // partial_o
    total += align_up_256(mhs * sizeof(float));                        // partial_m
    total += align_up_256(mhs * sizeof(float));                        // partial_l
    return total;
}

// ============================================================================
// 1. 4-Stream Hyper-Connections
// ============================================================================
int qwen4m_hc_init_from_embd(
    const float* embd,
    float* res_hc,
    int M,
    int hc,
    int n_embd,
    qwen4m_stream_t stream
) {
    if (!embd || !res_hc || M <= 0 || hc <= 0 || n_embd <= 0) return -1;
    hipLaunchKernelGGL(
        k_hc_init_from_embd,
        dim3((n_embd + 255) / 256, M), dim3(256), 0, static_cast<hipStream_t>(stream),
        embd, res_hc, M, hc, n_embd);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_hc_mean_streams(
    const float* res_hc,
    float* out_mean,
    int M,
    int hc,
    int n_embd,
    qwen4m_stream_t stream
) {
    if (!res_hc || !out_mean || M <= 0 || hc <= 0 || n_embd <= 0) return -1;
    hipLaunchKernelGGL(
        k_hc_mean_streams,
        dim3((n_embd + 255) / 256, M), dim3(256), 0, static_cast<hipStream_t>(stream),
        res_hc, out_mean, M, hc, n_embd);
    return static_cast<int>(hipGetLastError());
}

static inline bool is_hc_ultra_type(int t) {
    return t == QWEN4_TYPE_Q8_0
        || t == QWEN4_TYPE_ABYSS_Q4_128Z6
        || t == QWEN4_TYPE_ABYSS_Q5_128Z6
        || t == QWEN4_TYPE_ABYSS_Q4_G32
        || t == QWEN4_TYPE_ABYSS_Q5_G32
        || t == QWEN4_TYPE_BF16;
}

static inline bool is_hc_prefill_wmma_type(int t) {
    return t == QWEN4_TYPE_Q8_0
        || t == QWEN4_TYPE_ABYSS_Q4_128Z6
        || t == QWEN4_TYPE_ABYSS_Q5_128Z6
        || t == QWEN4_TYPE_ABYSS_Q4_G32
        || t == QWEN4_TYPE_ABYSS_Q5_G32
        || t == QWEN4_TYPE_F16
        || t == QWEN4_TYPE_BF16;
}

static inline bool is_hc_inj_fast_type(int t) {
    return t == QWEN4_TYPE_F32
        || t == QWEN4_TYPE_F16
        || t == QWEN4_TYPE_BF16
        || t == QWEN4_TYPE_Q8_0;
}

static inline size_t hc_weight_row_bytes(int wtype, int K) {
    return qwen4_native_type_is_supported(wtype)
        ? qwen4_native_row_bytes(wtype, K)
        : qwen4_row_bytes(wtype, K);
}

static inline int hc_mix_q8_1_impl(
    float* res_hc,
    const float* prev_block_out_opt,
    const float* prev_inject_w_opt,
    const float* w_norm,
    const void* w_down,
    int down_type,
    const void* w_up,
    int up_type,
    const void* w_inject_opt,
    int inject_type,
    float* mixed_out,
    void* mixed_q8_out,
    int q8_out_fmt,
    float* inject_w_out_opt,
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int hc_lr,
    float eps,
    qwen4m_stream_t stream
) {
    if (!res_hc || !w_norm || !w_down || !w_up || !mixed_out || !workspace) return -1;
    if (M <= 0 || hc <= 0 || n_embd <= 0 || hc_lr <= 0) return -1;

    hipStream_t st      = static_cast<hipStream_t>(stream);
    const int hc_dim    = hc * n_embd;
    auto* ws            = static_cast<uint8_t*>(workspace);
    const size_t sz_xn  = align_up_256(size_t(M) * size_t(hc_dim) * sizeof(float));
    const size_t sz_lo  = align_up_256(size_t(M) * size_t(hc_lr) * sizeof(float));
    const size_t sz_gt  = align_up_256(size_t(M) * size_t(hc_dim) * sizeof(float));
    const size_t ws_tot = qwen4m_hc_mix_workspace_bytes(M, hc, n_embd, hc_lr);

    auto* xn       = reinterpret_cast<float*>(ws);
    auto* lo       = reinterpret_cast<float*>(ws + sz_xn);
    auto* gate_raw = reinterpret_cast<float*>(ws + sz_xn + sz_lo);
    auto* inj_raw  = reinterpret_cast<float*>(ws + sz_xn + sz_lo + sz_gt);

    const bool has_inj  = (w_inject_opt != nullptr && inject_w_out_opt != nullptr);
    const bool has_comb = (prev_block_out_opt != nullptr && prev_inject_w_opt != nullptr);

    // ------------------------------------------------------------------------
    // FAST PATH A (Decode / Verify / Batched M <= 8): 3-Launch Ultra Path!
    // Flagship Q8_0 runs pure hardware sudot4 on Q8_0 x q8_1_group with:
    //   - Optional fused prev-block hc_combine inside Launch 1 (0 extra launches!)
    //   - 16 lanes/row Split-K=4 coalesced down_inject (Launch 2)
    //   - 8 lanes/row 1088B/wave coalesced up_collapse + 0 s_gate LDS (Launch 3)
    // ------------------------------------------------------------------------
    const bool down_is_native = qwen4_native_type_is_supported(down_type);
    const bool up_is_native   = qwen4_native_type_is_supported(up_type);
    if (M <= 8 && hc == 4 && (n_embd & 31) == 0 && (hc_lr & 63) == 0 && hc_lr <= 320
        && is_hc_ultra_type(down_type) && is_hc_ultra_type(up_type)
        && (!has_inj || is_hc_inj_fast_type(inject_type)))
    {
        const bool down_is_q8_0  = (down_type == QWEN4_TYPE_Q8_0);
        const bool down_needs_q8 = (down_is_q8_0 || down_is_native);
        const int  xn_q8_fmt     = down_is_q8_0 ? QWEN4M_Q8_FMT_GROUP128 : QWEN4M_Q8_FMT_FAST32;
        const size_t sz_xnq8 = down_is_q8_0
            ? align_up_256(size_t(M) * qwen4m_q8_group_row_bytes(hc_dim))
            : (down_is_native ? align_up_256(size_t(M) * size_t(hc_dim >> 5) * sizeof(qwen4_block_q8_1_t)) : 0u);

        const size_t avail_tail = (ws_tot > sz_xn + sz_xnq8) ? (ws_tot - sz_xn - sz_xnq8) : 0u;
        // Fixed M-independent split_k guarantees bit-identical lo_part / inj_part / q8_1_group
        // between M=1 serial decode and M=2..8 MTP speculative verification!
        const int n_tiles_down = max(1, (hc_dim + 255) >> 8);
        int split_k = min(8, n_tiles_down);
        while (split_k > 1) {
            const size_t need_lo  = align_up_256(size_t(M) * size_t(split_k) * size_t(hc_lr) * sizeof(float));
            const size_t need_inj = has_inj ? align_up_256(size_t(M) * size_t(split_k) * 4u * sizeof(float)) : 0u;
            if (need_lo + need_inj <= avail_tail) break;
            split_k >>= 1;
        }
        const size_t sz_lo_part = align_up_256(size_t(M) * size_t(split_k) * size_t(hc_lr) * sizeof(float));
        const size_t sz_inj_p   = has_inj ? align_up_256(size_t(M) * size_t(split_k) * 4u * sizeof(float)) : 0u;

        if (sz_lo_part + sz_inj_p <= avail_tail) {
            void*  xn_q8_ptr = down_needs_q8 ? static_cast<void*>(ws + sz_xn) : nullptr;
            auto*  lo_part   = reinterpret_cast<float*>(ws + sz_xn + sz_xnq8);
            float* inj_part  = has_inj ? reinterpret_cast<float*>(ws + sz_xn + sz_xnq8 + sz_lo_part) : nullptr;

            // Launch 1: Optional fused prev hc_combine + single-pass RMSNorm(2048) + optional xn_q8
            hipLaunchKernelGGL(
                k_hc_ultra_norm_q8,
                dim3(hc, M), dim3(256), 0, st,
                res_hc, has_comb ? prev_block_out_opt : nullptr, has_comb ? prev_inject_w_opt : nullptr,
                w_norm, xn, xn_q8_ptr, xn_q8_fmt, hc, n_embd, eps);
            int rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;

            // Launch 2: Split-K w_down + fused Split-K w_inject
            const size_t rb_down = hc_weight_row_bytes(down_type, hc_dim);
            const int down_wgs   = (hc_lr + 31) >> 5;
            const int gx         = down_wgs + (has_inj ? 1 : 0);
            if (down_is_q8_0) {
                const auto* wd  = static_cast<const uint8_t*>(w_down);
                const auto* xqg = static_cast<const q4m_q8_1_group*>(xn_q8_ptr);
                if (M == 1) {
                    hipLaunchKernelGGL((k_hc_ultra_down_inject_q8_group<1>),
                        dim3(gx, split_k), dim3(256), 0, st,
                        wd, w_inject_opt, inject_type, xn, xqg, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
                } else if (M <= 4) {
                    hipLaunchKernelGGL((k_hc_ultra_down_inject_q8_group<4>),
                        dim3(gx, split_k), dim3(256), 0, st,
                        wd, w_inject_opt, inject_type, xn, xqg, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
                } else {
                    hipLaunchKernelGGL((k_hc_ultra_down_inject_q8_group<8>),
                        dim3(gx, split_k), dim3(256), 0, st,
                        wd, w_inject_opt, inject_type, xn, xqg, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
                }
                rc = static_cast<int>(hipGetLastError());
            } else if (down_is_native) {
                const auto* xqf = static_cast<const qwen4_block_q8_1_t*>(xn_q8_ptr);
                switch (down_type) {
                    case QWEN4_TYPE_ABYSS_Q4_128Z6: rc = launch_hc_ultra_down_native<QWEN4_TYPE_ABYSS_Q4_128Z6>(w_down, w_inject_opt, inject_type, xn, xqf, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs, split_k, st); break;
                    case QWEN4_TYPE_ABYSS_Q5_128Z6: rc = launch_hc_ultra_down_native<QWEN4_TYPE_ABYSS_Q5_128Z6>(w_down, w_inject_opt, inject_type, xn, xqf, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs, split_k, st); break;
                    case QWEN4_TYPE_ABYSS_Q4_G32:   rc = launch_hc_ultra_down_native<QWEN4_TYPE_ABYSS_Q4_G32>  (w_down, w_inject_opt, inject_type, xn, xqf, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs, split_k, st); break;
                    case QWEN4_TYPE_ABYSS_Q5_G32:   rc = launch_hc_ultra_down_native<QWEN4_TYPE_ABYSS_Q5_G32>  (w_down, w_inject_opt, inject_type, xn, xqf, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs, split_k, st); break;
                    default: rc = -1; break;
                }
            } else { // BF16 exact FP32
                const auto* wd = static_cast<const uint8_t*>(w_down);
                if (M == 1) {
                    hipLaunchKernelGGL((k_hc_ultra_down_inject_bf16_f32<1>),
                        dim3(gx, split_k), dim3(256), 0, st,
                        wd, w_inject_opt, inject_type, xn, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
                } else if (M <= 4) {
                    hipLaunchKernelGGL((k_hc_ultra_down_inject_bf16_f32<4>),
                        dim3(gx, split_k), dim3(256), 0, st,
                        wd, w_inject_opt, inject_type, xn, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
                } else {
                    hipLaunchKernelGGL((k_hc_ultra_down_inject_bf16_f32<8>),
                        dim3(gx, split_k), dim3(256), 0, st,
                        wd, w_inject_opt, inject_type, xn, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
                }
                rc = static_cast<int>(hipGetLastError());
            }
            if (rc != 0) return rc;

            // Launch 3: Split-K Reduce + silu(lo/4) + w_up + sigmoid*xn + 1/4 collapse + direct Q8_1!
            const size_t rb_up = hc_weight_row_bytes(up_type, hc_lr);
            const int up_grid  = n_embd >> 5;
            const auto* wu     = static_cast<const uint8_t*>(w_up);
            if (up_type == QWEN4_TYPE_Q8_0) {
                if (M == 1) {
                    hipLaunchKernelGGL((k_hc_ultra_up_collapse_q8_group<1>),
                        dim3(up_grid), dim3(256), 0, st,
                        lo_part, wu, xn, mixed_out, mixed_q8_out, q8_out_fmt, inj_part, inject_w_out_opt, M, n_embd, hc_lr, split_k, rb_up);
                } else if (M <= 4) {
                    hipLaunchKernelGGL((k_hc_ultra_up_collapse_q8_group<4>),
                        dim3(up_grid), dim3(256), 0, st,
                        lo_part, wu, xn, mixed_out, mixed_q8_out, q8_out_fmt, inj_part, inject_w_out_opt, M, n_embd, hc_lr, split_k, rb_up);
                } else {
                    hipLaunchKernelGGL((k_hc_ultra_up_collapse_q8_group<8>),
                        dim3(up_grid), dim3(256), 0, st,
                        lo_part, wu, xn, mixed_out, mixed_q8_out, q8_out_fmt, inj_part, inject_w_out_opt, M, n_embd, hc_lr, split_k, rb_up);
                }
                return static_cast<int>(hipGetLastError());
            } else if (up_is_native) {
                switch (up_type) {
                    case QWEN4_TYPE_ABYSS_Q4_128Z6: return launch_hc_ultra_up_native<QWEN4_TYPE_ABYSS_Q4_128Z6>(lo_part, wu, xn, mixed_out, mixed_q8_out, q8_out_fmt, inj_part, inject_w_out_opt, M, n_embd, hc_lr, split_k, rb_up, up_grid, st);
                    case QWEN4_TYPE_ABYSS_Q5_128Z6: return launch_hc_ultra_up_native<QWEN4_TYPE_ABYSS_Q5_128Z6>(lo_part, wu, xn, mixed_out, mixed_q8_out, q8_out_fmt, inj_part, inject_w_out_opt, M, n_embd, hc_lr, split_k, rb_up, up_grid, st);
                    case QWEN4_TYPE_ABYSS_Q4_G32:   return launch_hc_ultra_up_native<QWEN4_TYPE_ABYSS_Q4_G32>  (lo_part, wu, xn, mixed_out, mixed_q8_out, q8_out_fmt, inj_part, inject_w_out_opt, M, n_embd, hc_lr, split_k, rb_up, up_grid, st);
                    case QWEN4_TYPE_ABYSS_Q5_G32:   return launch_hc_ultra_up_native<QWEN4_TYPE_ABYSS_Q5_G32>  (lo_part, wu, xn, mixed_out, mixed_q8_out, q8_out_fmt, inj_part, inject_w_out_opt, M, n_embd, hc_lr, split_k, rb_up, up_grid, st);
                    default: return -1;
                }
            } else { // BF16 exact FP32
                if (M == 1) {
                    hipLaunchKernelGGL((k_hc_ultra_up_collapse_bf16_f32<1>),
                        dim3(up_grid), dim3(256), 0, st,
                        lo_part, wu, xn, mixed_out, mixed_q8_out, q8_out_fmt, inj_part, inject_w_out_opt, M, n_embd, hc_lr, split_k, rb_up);
                } else if (M <= 4) {
                    hipLaunchKernelGGL((k_hc_ultra_up_collapse_bf16_f32<4>),
                        dim3(up_grid), dim3(256), 0, st,
                        lo_part, wu, xn, mixed_out, mixed_q8_out, q8_out_fmt, inj_part, inject_w_out_opt, M, n_embd, hc_lr, split_k, rb_up);
                } else {
                    hipLaunchKernelGGL((k_hc_ultra_up_collapse_bf16_f32<8>),
                        dim3(up_grid), dim3(256), 0, st,
                        lo_part, wu, xn, mixed_out, mixed_q8_out, q8_out_fmt, inj_part, inject_w_out_opt, M, n_embd, hc_lr, split_k, rb_up);
                }
                return static_cast<int>(hipGetLastError());
            }
        }
    }

    // ------------------------------------------------------------------------
    // FAST PATH B (Prefill M > 8): 3-Launch Fused FP16-xn WMMA + Fused Q8_1 Epilogue!
    // ------------------------------------------------------------------------
    if (M > 8 && hc == 4 && (n_embd & 63) == 0 && (hc_lr & 31) == 0
        && is_hc_prefill_wmma_type(down_type) && is_hc_prefill_wmma_type(up_type)
        && (!has_inj || is_hc_inj_fast_type(inject_type)))
    {
        auto* xn_f16 = reinterpret_cast<_Float16*>(ws); // occupies first half of sz_xn!
        hipLaunchKernelGGL(
            k_hc_grouped_rmsnorm_inject_prefill,
            dim3(M), dim3(256), 0, st,
            res_hc, has_comb ? prev_block_out_opt : nullptr, has_comb ? prev_inject_w_opt : nullptr,
            w_norm, has_inj ? w_inject_opt : nullptr, inject_type,
            xn_f16, has_inj ? inject_w_out_opt : nullptr, n_embd, eps);
        int rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        const size_t rb_down = hc_weight_row_bytes(down_type, hc_dim);
        const dim3 grid_down((hc_lr + 63) / 64, (M + 63) / 64);
        const auto* wd = static_cast<const uint8_t*>(w_down);
        switch (down_type) {
            case QWEN4_TYPE_Q8_0:          hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_Q8_0>),          grid_down, dim3(256), 0, st, wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down); break;
            case QWEN4_TYPE_ABYSS_Q4_128Z6:hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_ABYSS_Q4_128Z6>),grid_down, dim3(256), 0, st, wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down); break;
            case QWEN4_TYPE_ABYSS_Q5_128Z6:hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_ABYSS_Q5_128Z6>),grid_down, dim3(256), 0, st, wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down); break;
            case QWEN4_TYPE_ABYSS_Q4_G32:  hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_ABYSS_Q4_G32>),  grid_down, dim3(256), 0, st, wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down); break;
            case QWEN4_TYPE_ABYSS_Q5_G32:  hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_ABYSS_Q5_G32>),  grid_down, dim3(256), 0, st, wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down); break;
            case QWEN4_TYPE_F16:           hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_F16>),           grid_down, dim3(256), 0, st, wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down); break;
            default:                       hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_BF16>),          grid_down, dim3(256), 0, st, wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down); break;
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        const size_t rb_up = hc_weight_row_bytes(up_type, hc_lr);
        const dim3 grid_up((M + 63) / 64, (n_embd + 63) / 64);
        const auto* wu = static_cast<const uint8_t*>(w_up);
        switch (up_type) {
            case QWEN4_TYPE_Q8_0:          hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_Q8_0>),          grid_up, dim3(256), 0, st, lo, wu, xn_f16, mixed_out, mixed_q8_out, q8_out_fmt, M, n_embd, hc_lr, rb_up); break;
            case QWEN4_TYPE_ABYSS_Q4_128Z6:hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_ABYSS_Q4_128Z6>),grid_up, dim3(256), 0, st, lo, wu, xn_f16, mixed_out, mixed_q8_out, q8_out_fmt, M, n_embd, hc_lr, rb_up); break;
            case QWEN4_TYPE_ABYSS_Q5_128Z6:hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_ABYSS_Q5_128Z6>),grid_up, dim3(256), 0, st, lo, wu, xn_f16, mixed_out, mixed_q8_out, q8_out_fmt, M, n_embd, hc_lr, rb_up); break;
            case QWEN4_TYPE_ABYSS_Q4_G32:  hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_ABYSS_Q4_G32>),  grid_up, dim3(256), 0, st, lo, wu, xn_f16, mixed_out, mixed_q8_out, q8_out_fmt, M, n_embd, hc_lr, rb_up); break;
            case QWEN4_TYPE_ABYSS_Q5_G32:  hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_ABYSS_Q5_G32>),  grid_up, dim3(256), 0, st, lo, wu, xn_f16, mixed_out, mixed_q8_out, q8_out_fmt, M, n_embd, hc_lr, rb_up); break;
            case QWEN4_TYPE_F16:           hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_F16>),           grid_up, dim3(256), 0, st, lo, wu, xn_f16, mixed_out, mixed_q8_out, q8_out_fmt, M, n_embd, hc_lr, rb_up); break;
            default:                       hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_BF16>),          grid_up, dim3(256), 0, st, lo, wu, xn_f16, mixed_out, mixed_q8_out, q8_out_fmt, M, n_embd, hc_lr, rb_up); break;
        }
        return static_cast<int>(hipGetLastError());
    }

    // ------------------------------------------------------------------------
    // GENERAL FALLBACK PATH (arbitrary GGUF types / non-standard shapes)
    // ------------------------------------------------------------------------
    if (has_comb) {
        int rc_c = qwen4m_hc_combine(res_hc, prev_block_out_opt, prev_inject_w_opt, M, hc, n_embd, stream);
        if (rc_c != 0) return rc_c;
    }
    const bool use_q8_down = (M <= 16) && ((n_embd & 31) == 0) && ops_type_supports_q8_1(down_type);
    const bool use_q8_up   = (M <= 16) && ((hc_lr & 31) == 0) && (M * hc_lr <= 4096) && ops_type_supports_q8_1(up_type);

    int rc = 0;
    if (use_q8_down) {
        auto* xn_q8 = reinterpret_cast<qwen4_block_q8_1_t*>(gate_raw);
        hipLaunchKernelGGL(
            k_hc_grouped_rmsnorm_q8_1,
            dim3(M, hc), dim3(256), 0, st,
            res_hc, w_norm, xn, xn_q8, nullptr, hc, n_embd, hc_lr, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
        rc = ops_gemm_q8_1(w_down, down_type, xn_q8, lo, M, hc_lr, hc_dim, 0, stream);
    } else {
        hipLaunchKernelGGL(
            k_hc_grouped_rmsnorm,
            dim3(M, hc), dim3(256), 0, st,
            res_hc, w_norm, xn, hc, n_embd, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
        rc = ops_gemm_f32(w_down, down_type, xn, lo, M, hc_lr, hc_dim, 0, stream);
    }
    if (rc != 0) return rc;

    if (use_q8_up) {
        hipLaunchKernelGGL(
            k_scale_silu_to_q8_1_inplace,
            dim3(1), dim3(256), 0, st,
            lo, M * hc_lr, 1.0f / float(hc));
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
        rc = ops_gemm_q8_1(w_up, up_type, lo, gate_raw, M, hc_dim, hc_lr, 0, stream);
    } else {
        const int total_lo = M * hc_lr;
        hipLaunchKernelGGL(
            k_scale_silu_inplace,
            dim3((total_lo + 255) / 256), dim3(256), 0, st,
            lo, total_lo, 1.0f / float(hc));
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
        rc = ops_gemm_f32(w_up, up_type, lo, gate_raw, M, hc_dim, hc_lr, 0, stream);
    }
    if (rc != 0) return rc;

    if (mixed_q8_out != nullptr && (n_embd & 31) == 0) {
        const int n_blks_row = n_embd >> 5;
        hipLaunchKernelGGL(
            k_hc_gate_collapse_q8_1,
            dim3((n_blks_row + 7) / 8, M), dim3(256), 0, st,
            xn, gate_raw, mixed_out, mixed_q8_out, q8_out_fmt, M, hc, n_embd);
    } else {
        hipLaunchKernelGGL(
            k_hc_gate_collapse,
            dim3((n_embd + 255) / 256, M), dim3(256), 0, st,
            xn, gate_raw, mixed_out, M, hc, n_embd);
    }
    rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (has_inj) {
        if (is_hc_inj_fast_type(inject_type)) {
            hipLaunchKernelGGL(
                k_hc_inject_fused,
                dim3(hc, M), dim3(256), 0, st,
                w_inject_opt, inject_type, xn, inject_w_out_opt, hc, hc_dim);
        } else {
            rc = ops_gemm_f32(w_inject_opt, inject_type, xn, inj_raw, M, hc, hc_dim, 0, stream);
            if (rc != 0) return rc;
            hipLaunchKernelGGL(
                k_inject_2sigmoid_inplace,
                dim3((M * hc + 255) / 256), dim3(256), 0, st,
                inj_raw, M * hc, 1.0f / float(hc));
            rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;
            rc = static_cast<int>(hipMemcpyAsync(
                inject_w_out_opt, inj_raw, size_t(M) * size_t(hc) * sizeof(float), hipMemcpyDeviceToDevice, st));
            return rc;
        }
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4m_hc_mix_q8_1(
    const float* res_hc,
    const float* w_norm,
    const void* w_down,
    int down_type,
    const void* w_up,
    int up_type,
    const void* w_inject_opt,
    int inject_type,
    float* mixed_out,
    void* mixed_q8_out,
    int q8_out_fmt,
    float* inject_w_out_opt,
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int hc_lr,
    float eps,
    qwen4m_stream_t stream
) {
    return hc_mix_q8_1_impl(
        const_cast<float*>(res_hc), nullptr, nullptr,
        w_norm, w_down, down_type, w_up, up_type, w_inject_opt, inject_type,
        mixed_out, mixed_q8_out, q8_out_fmt, inject_w_out_opt, workspace,
        M, hc, n_embd, hc_lr, eps, stream);
}

int qwen4m_hc_combine_and_mix_q8_1(
    float* res_hc,
    const float* prev_block_out_opt,
    const float* prev_inject_w_opt,
    const float* w_norm,
    const void* w_down,
    int down_type,
    const void* w_up,
    int up_type,
    const void* w_inject_opt,
    int inject_type,
    float* mixed_out,
    void* mixed_q8_out,
    int q8_out_fmt,
    float* inject_w_out_opt,
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int hc_lr,
    float eps,
    qwen4m_stream_t stream
) {
    return hc_mix_q8_1_impl(
        res_hc, prev_block_out_opt, prev_inject_w_opt,
        w_norm, w_down, down_type, w_up, up_type, w_inject_opt, inject_type,
        mixed_out, mixed_q8_out, q8_out_fmt, inject_w_out_opt, workspace,
        M, hc, n_embd, hc_lr, eps, stream);
}

int qwen4m_hc_mix_f32(
    const float* res_hc,
    const float* w_norm,
    const void* w_down,
    int down_type,
    const void* w_up,
    int up_type,
    const void* w_inject_opt,
    int inject_type,
    float* mixed_out,
    float* inject_w_out_opt,
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int hc_lr,
    float eps,
    qwen4m_stream_t stream
) {
    return qwen4m_hc_mix_q8_1(
        res_hc, w_norm, w_down, down_type, w_up, up_type,
        w_inject_opt, inject_type, mixed_out, nullptr, QWEN4M_Q8_FMT_GROUP128,
        inject_w_out_opt, workspace, M, hc, n_embd, hc_lr, eps, stream);
}

int qwen4m_hc_combine(
    float* res_hc,
    const float* block_out,
    const float* inject_w,
    int M,
    int hc,
    int n_embd,
    qwen4m_stream_t stream
) {
    if (!res_hc || !block_out || !inject_w || M <= 0 || hc <= 0 || n_embd <= 0) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (hc == 4 && (n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        hipLaunchKernelGGL(
            k_hc_combine_prefill_f4,
            dim3((n4 + 255) / 256, M), dim3(256), 0, st,
            res_hc, block_out, inject_w, M, n_embd);
    } else {
        hipLaunchKernelGGL(
            k_hc_combine,
            dim3((n_embd + 255) / 256, M), dim3(256), 0, st,
            res_hc, block_out, inject_w, M, hc, n_embd);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_output_hc_mix(
    const float* res_hc,
    const float* w_norm,
    const void* w_down,
    int down_type,
    const void* w_up,
    int up_type,
    float* out_embd,
    void* out_q8_opt,
    int q8_out_fmt,
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int hc_lr,
    float eps,
    qwen4m_stream_t stream
) {
    return qwen4m_hc_mix_q8_1(
        res_hc, w_norm, w_down, down_type, w_up, up_type,
        nullptr, 0, out_embd, out_q8_opt, q8_out_fmt, nullptr,
        workspace, M, hc, n_embd, hc_lr, eps, stream);
}

int qwen4m_hc_combine_and_output_mix(
    float* res_hc,
    const float* prev_block_out_opt,
    const float* prev_inject_w_opt,
    const float* w_norm,
    const void* w_down,
    int down_type,
    const void* w_up,
    int up_type,
    float* out_embd,
    void* out_q8_opt,
    int q8_out_fmt,
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int hc_lr,
    float eps,
    qwen4m_stream_t stream
) {
    return qwen4m_hc_combine_and_mix_q8_1(
        res_hc, prev_block_out_opt, prev_inject_w_opt,
        w_norm, w_down, down_type, w_up, up_type,
        nullptr, 0, out_embd, out_q8_opt, q8_out_fmt, nullptr,
        workspace, M, hc, n_embd, hc_lr, eps, stream);
}

// ============================================================================
// 2. GPU-Resident Token Embedding Gather + GPU PLE Hash/Gather + Layer-1 PLE
// ============================================================================
int qwen4m_token_embd_gather(
    const void* tok_embd,
    int embd_type,
    const uint32_t* token_ids,
    float* out_hc_opt,
    float* out_flat_opt,
    int M,
    int hc,
    int n_embd,
    int vocab_size,
    qwen4m_stream_t stream
) {
    if (!tok_embd || !token_ids || (!out_hc_opt && !out_flat_opt)) return -1;
    if (M <= 0 || hc <= 0 || n_embd <= 0 || vocab_size <= 0) return -1;
    const size_t row_bytes = hc_weight_row_bytes(embd_type, n_embd);
    if (row_bytes == 0) return -1;

    hipLaunchKernelGGL(
        k_token_embd_gather,
        dim3((n_embd + 255) / 256, M), dim3(256), 0, static_cast<hipStream_t>(stream),
        static_cast<const uint8_t*>(tok_embd), embd_type, row_bytes,
        token_ids, out_hc_opt, out_flat_opt, M, hc, n_embd, vocab_size);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_ple_ngram_gather(
    const void* ple_table,
    int ple_table_type,
    const int64_t* d_multipliers,
    const int64_t* d_vocab_sizes,
    const int64_t* d_offsets,
    const uint32_t* d_tokens,
    uint32_t* d_hist,
    float* out_ple,
    int M,
    uint32_t eos_token_id,
    int update_hist,
    qwen4m_stream_t stream
) {
    if (!ple_table || !d_multipliers || !d_vocab_sizes || !d_offsets || !d_tokens || !d_hist || !out_ple) return -1;
    if (M <= 0) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const auto* tbl = static_cast<const uint8_t*>(ple_table);

    if (M == 1) {
        hipLaunchKernelGGL(
            k_ple_ngram_gather_m1,
            dim3(1), dim3(512), 0, st,
            tbl, ple_table_type, d_multipliers, d_vocab_sizes, d_offsets,
            d_tokens, d_hist, out_ple, eos_token_id, update_hist);
        return static_cast<int>(hipGetLastError());
    }

    hipLaunchKernelGGL(
        k_ple_ngram_gather_multi,
        dim3(M, 4), dim3(128), 0, st,
        tbl, ple_table_type, d_multipliers, d_vocab_sizes, d_offsets,
        d_tokens, d_hist, out_ple, M, eos_token_id);
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (update_hist) {
        hipLaunchKernelGGL(
            k_ple_hist_update_linear,
            dim3(1), dim3(32), 0, st,
            d_hist, d_tokens, M);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4m_ple_ngram_gather_batched(
    const void* ple_table,
    int ple_table_type,
    const int64_t* d_multipliers,
    const int64_t* d_vocab_sizes,
    const int64_t* d_offsets,
    const uint32_t* d_tokens,
    uint32_t* d_hist_pool,
    const int32_t* d_slot_ids,
    float* out_ple,
    int B,
    uint32_t eos_token_id,
    int update_hist,
    qwen4m_stream_t stream
) {
    if (!ple_table || !d_multipliers || !d_vocab_sizes || !d_offsets || !d_tokens || !d_hist_pool || !d_slot_ids || !out_ple) return -1;
    if (B <= 0 || B > 8) return -1;
    hipLaunchKernelGGL(
        k_ple_ngram_gather_batched,
        dim3(B), dim3(512), 0, static_cast<hipStream_t>(stream),
        static_cast<const uint8_t*>(ple_table), ple_table_type,
        d_multipliers, d_vocab_sizes, d_offsets, d_tokens,
        d_hist_pool, d_slot_ids, out_ple, B, eos_token_id, update_hist);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_ple_hist_commit(
    uint32_t* d_hist,
    const uint32_t* d_tokens,
    int L,
    qwen4m_stream_t stream
) {
    if (!d_hist || !d_tokens || L <= 0) return -1;
    hipLaunchKernelGGL(
        k_ple_hist_update_linear,
        dim3(1), dim3(32), 0, static_cast<hipStream_t>(stream),
        d_hist, d_tokens, L);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_ple_forward(
    const float* hidden,
    const float* ple_emb,
    const void* w_ple_key,
    int key_type,
    const void* w_ple_value,
    int val_type,
    const float* w_norm_key,
    const float* w_norm_query,
    const float* w_norm_conv,
    const void* w_conv1d,
    int conv_w_type,
    float* conv_hist,
    float* out_hc,
    float* norm_out_save_opt,
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int kern,
    int dilation,
    float eps,
    int update_hist,
    qwen4m_stream_t stream
) {
    if (!hidden || !ple_emb || !w_ple_key || !w_ple_value || !w_norm_key || !w_norm_query
        || !w_norm_conv || !w_conv1d || !conv_hist || !out_hc || !workspace) return -1;
    if (M <= 0 || hc <= 0 || n_embd <= 0 || kern <= 0 || kern > 8 || dilation <= 0) return -1;

    hipStream_t st     = static_cast<hipStream_t>(stream);
    const int hc_dim   = hc * n_embd;
    const int hist_len = (kern - 1) * dilation;
    if (hist_len > 16) return -1;

    auto* ws = static_cast<uint8_t*>(workspace);
    const size_t sz_hc  = align_up_256(size_t(M) * size_t(hc_dim) * sizeof(float));
    const size_t sz_val = align_up_256(size_t(M) * size_t(n_embd) * sizeof(float));
    auto* key_buf   = reinterpret_cast<float*>(ws);
    auto* val_buf   = reinterpret_cast<float*>(ws + sz_hc);
    auto* gated_buf = reinterpret_cast<float*>(ws + sz_hc + sz_val);
    auto* norm_buf  = norm_out_save_opt ? norm_out_save_opt : reinterpret_cast<float*>(ws + 2 * sz_hc + sz_val);
    void* ple_q8    = static_cast<void*>(ws + 3 * sz_hc + sz_val);

    int rc = 0;
    if (key_type == QWEN4_TYPE_Q8_0 && val_type == QWEN4_TYPE_Q8_0 && (n_embd & 31) == 0) {
        // Flagship Q8_0 fast path: quantize ple_emb once + fuse key[8192] & value[2048] into ONE sudot4/WMMA launch!
        rc = qwen38_quantize_q8_1(ple_emb, ple_q8, M, n_embd, stream);
        if (rc != 0) return rc;
        const void* w_ptrs[2]  = { w_ple_key, w_ple_value };
        float*      o_ptrs[2]  = { key_buf,   val_buf };
        const int   n_rows[2]  = { hc_dim,    n_embd };
        rc = qwen38_gemm_q8_multi_decode(2, w_ptrs, o_ptrs, n_rows, ple_q8, M, n_embd, stream);
        if (rc != 0) return rc;
    } else {
        rc = ops_gemm_f32(w_ple_key, key_type, ple_emb, key_buf, M, hc_dim, n_embd, 0, stream);
        if (rc != 0) return rc;
        rc = ops_gemm_f32(w_ple_value, val_type, ple_emb, val_buf, M, n_embd, n_embd, 0, stream);
        if (rc != 0) return rc;
    }

    hipLaunchKernelGGL(
        k_ple_gate_and_norm,
        dim3(M, hc), dim3(256), 0, st,
        hidden, key_buf, val_buf, w_norm_key, w_norm_query, w_norm_conv,
        gated_buf, norm_buf, hc, n_embd, eps);
    rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL(
        k_ple_dilated_conv_add,
        dim3((hc_dim + 255) / 256, (M + 63) / 64), dim3(256), 0, st,
        hidden, gated_buf, norm_buf, w_conv1d, conv_w_type, conv_hist, out_hc,
        M, hc_dim, kern, dilation, hist_len);
    rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (update_hist && hist_len > 0) {
        hipLaunchKernelGGL(
            k_ple_conv_hist_update,
            dim3((hc_dim + 255) / 256), dim3(256), 0, st,
            conv_hist, norm_buf, hc_dim, hist_len, M);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4m_ple_conv_commit(
    float* conv_hist,
    const float* norm_out,
    int hc_dim,
    int hist_len,
    int L,
    qwen4m_stream_t stream
) {
    if (!conv_hist || !norm_out || hc_dim <= 0 || hist_len <= 0 || hist_len > 16 || L <= 0) return -1;
    hipLaunchKernelGGL(
        k_ple_conv_hist_update,
        dim3((hc_dim + 255) / 256), dim3(256), 0, static_cast<hipStream_t>(stream),
        conv_hist, norm_out, hc_dim, hist_len, L);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_ple_forward_batched(
    const float* hidden,
    const float* ple_emb,
    const void* w_ple_key,
    int key_type,
    const void* w_ple_value,
    int val_type,
    const float* w_norm_key,
    const float* w_norm_query,
    const float* w_norm_conv,
    const void* w_conv1d,
    int conv_w_type,
    float* conv_hist_pool,
    size_t hist_slot_stride_floats,
    const int32_t* d_slot_ids,
    float* out_hc,
    void* workspace,
    int B,
    int hc,
    int n_embd,
    int kern,
    int dilation,
    float eps,
    int update_hist,
    qwen4m_stream_t stream
) {
    if (!hidden || !ple_emb || !w_ple_key || !w_ple_value || !w_norm_key || !w_norm_query
        || !w_norm_conv || !w_conv1d || !conv_hist_pool || !d_slot_ids || !out_hc || !workspace) return -1;
    if (B <= 0 || B > 8 || hc <= 0 || n_embd <= 0 || kern <= 0 || kern > 8 || dilation <= 0) return -1;

    hipStream_t st     = static_cast<hipStream_t>(stream);
    const int hc_dim   = hc * n_embd;
    const int hist_len = (kern - 1) * dilation;
    if (hist_len > 16) return -1;

    auto* ws = static_cast<uint8_t*>(workspace);
    const size_t sz_hc  = align_up_256(size_t(B) * size_t(hc_dim) * sizeof(float));
    const size_t sz_val = align_up_256(size_t(B) * size_t(n_embd) * sizeof(float));
    auto* key_buf   = reinterpret_cast<float*>(ws);
    auto* val_buf   = reinterpret_cast<float*>(ws + sz_hc);
    auto* gated_buf = reinterpret_cast<float*>(ws + sz_hc + sz_val);
    auto* norm_buf  = reinterpret_cast<float*>(ws + 2 * sz_hc + sz_val);
    void* ple_q8    = static_cast<void*>(ws + 3 * sz_hc + sz_val);

    int rc = 0;
    if (key_type == QWEN4_TYPE_Q8_0 && val_type == QWEN4_TYPE_Q8_0 && (n_embd & 31) == 0) {
        rc = qwen38_quantize_q8_1(ple_emb, ple_q8, B, n_embd, stream);
        if (rc != 0) return rc;
        const void* w_ptrs[2] = { w_ple_key, w_ple_value };
        float*      o_ptrs[2] = { key_buf,   val_buf };
        const int   n_rows[2] = { hc_dim,    n_embd };
        rc = qwen38_gemm_q8_multi_decode(2, w_ptrs, o_ptrs, n_rows, ple_q8, B, n_embd, stream);
        if (rc != 0) return rc;
    } else {
        rc = ops_gemm_f32(w_ple_key, key_type, ple_emb, key_buf, B, hc_dim, n_embd, 0, stream);
        if (rc != 0) return rc;
        rc = ops_gemm_f32(w_ple_value, val_type, ple_emb, val_buf, B, n_embd, n_embd, 0, stream);
        if (rc != 0) return rc;
    }

    hipLaunchKernelGGL(
        k_ple_gate_and_norm,
        dim3(B, hc), dim3(256), 0, st,
        hidden, key_buf, val_buf, w_norm_key, w_norm_query, w_norm_conv,
        gated_buf, norm_buf, hc, n_embd, eps);
    rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL(
        k_ple_dilated_conv_add_update_batched,
        dim3((hc_dim + 255) / 256, B), dim3(256), 0, st,
        hidden, gated_buf, norm_buf, w_conv1d, conv_w_type,
        conv_hist_pool, hist_slot_stride_floats, d_slot_ids, out_hc,
        B, hc_dim, kern, dilation, hist_len, update_hist);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 3. 30L Gated DeltaNet (`kh = vh >> 1`, raw 1-centered norm, sigmoid(z))
// ============================================================================
int qwen4m_deltanet_conv1d_prefill(
    const float* qkv_mixed,
    const float* conv_w,
    float* conv_hist,
    float* conv_out,
    int conv_dim,
    int T,
    qwen4m_stream_t stream
) {
    if (!qkv_mixed || !conv_w || !conv_hist || !conv_out || conv_dim <= 0 || T <= 0) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (T <= 32) {
        hipLaunchKernelGGL(
            (k_dn_conv1d_small<true>),
            dim3((conv_dim + 255) / 256), dim3(256), 0, st,
            qkv_mixed, conv_w, conv_hist, conv_out, conv_dim, T);
    } else {
        const int n_t_tiles = (T + 63) / 64;
        hipLaunchKernelGGL(
            k_dn_conv1d_prefill_tiled,
            dim3((conv_dim + 255) / 256, n_t_tiles), dim3(256), 0, st,
            qkv_mixed, conv_w, conv_hist, conv_out, conv_dim, T);
        int rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
        // Separate race-free conv_hist update after all tiled blocks finish reading conv_hist (T > 32 >= 3).
        hipLaunchKernelGGL(
            k_dn_conv1d_hist_tail,
            dim3((conv_dim + 255) / 256), dim3(256), 0, st,
            conv_hist, qkv_mixed, conv_dim, T);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_deltanet_conv1d_decode(
    const float* qkv_mixed,
    const float* conv_w,
    float* conv_hist,
    float* conv_out,
    int conv_dim,
    int M,
    int update_hist,
    qwen4m_stream_t stream
) {
    if (!qkv_mixed || !conv_w || !conv_hist || !conv_out || conv_dim <= 0 || M <= 0 || M > 32) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (update_hist) {
        hipLaunchKernelGGL(
            (k_dn_conv1d_small<true>),
            dim3((conv_dim + 255) / 256), dim3(256), 0, st,
            qkv_mixed, conv_w, conv_hist, conv_out, conv_dim, M);
    } else {
        hipLaunchKernelGGL(
            (k_dn_conv1d_small<false>),
            dim3((conv_dim + 255) / 256), dim3(256), 0, st,
            qkv_mixed, conv_w, conv_hist, conv_out, conv_dim, M);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_deltanet_conv1d_commit_batched(
    float* conv_hist_all,
    const float* qkv_mixed_all,
    int n_layers,
    int conv_dim,
    size_t hist_layer_stride,
    size_t qkv_layer_stride,
    int L,
    qwen4m_stream_t stream
) {
    if (!conv_hist_all || !qkv_mixed_all || n_layers <= 0 || conv_dim <= 0 || L <= 0 || L > 32) return -1;
    hipLaunchKernelGGL(
        k_dn_conv1d_commit_batched,
        dim3((conv_dim + 255) / 256, n_layers), dim3(256), 0, static_cast<hipStream_t>(stream),
        conv_hist_all, qkv_mixed_all, conv_dim, hist_layer_stride, qkv_layer_stride, L);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_deltanet_conv1d_batched(
    const float* qkv_mixed,
    const float* conv_w,
    float* conv_hist_pool,
    size_t hist_slot_stride_floats,
    size_t hist_layer_off_floats,
    const int32_t* d_slot_ids,
    float* conv_out,
    int conv_dim,
    int B,
    int update_hist,
    qwen4m_stream_t stream
) {
    if (!qkv_mixed || !conv_w || !conv_hist_pool || !d_slot_ids || !conv_out || conv_dim <= 0 || B <= 0 || B > 8) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (update_hist) {
        hipLaunchKernelGGL(
            (k_dn_conv1d_batched<true>),
            dim3((conv_dim + 255) / 256, B), dim3(256), 0, st,
            qkv_mixed, conv_w, conv_hist_pool, hist_slot_stride_floats, hist_layer_off_floats, d_slot_ids, conv_out, conv_dim, B);
    } else {
        hipLaunchKernelGGL(
            (k_dn_conv1d_batched<false>),
            dim3((conv_dim + 255) / 256, B), dim3(256), 0, st,
            qkv_mixed, conv_w, conv_hist_pool, hist_slot_stride_floats, hist_layer_off_floats, d_slot_ids, conv_out, conv_dim, B);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_deltanet_prefill(
    const float* conv_out,
    const float* z_gate,
    const float* alpha_raw,
    const float* beta_raw,
    const float* ssm_dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    void* state,
    int state_is_f16,
    float* core_out,
    int T,
    float eps,
    qwen4m_stream_t stream
) {
    if (!conv_out || !alpha_raw || !beta_raw || !ssm_dt_bias || !ssm_a || !state || !core_out || T <= 0) return -1;
    if (z_gate && !ssm_norm_w) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (T >= 16) {
        if (state_is_f16) {
            hipLaunchKernelGGL(
                (k_dn_prefill_chunk16_wmma<true>),
                dim3(DN_V_HEADS), dim3(256), 0, st,
                conv_out, z_gate, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, ssm_norm_w, state, core_out, T, eps);
        } else {
            hipLaunchKernelGGL(
                (k_dn_prefill_chunk16_wmma<false>),
                dim3(DN_V_HEADS), dim3(256), 0, st,
                conv_out, z_gate, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, ssm_norm_w, state, core_out, T, eps);
        }
        return static_cast<int>(hipGetLastError());
    }

    if (state_is_f16) {
        hipLaunchKernelGGL(
            (k_dn_recurrence_core<true, true>),
            dim3(DN_V_HEADS, 8), dim3(128), 0, st,
            conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state, core_out, T, eps);
    } else {
        hipLaunchKernelGGL(
            (k_dn_recurrence_core<false, true>),
            dim3(DN_V_HEADS, 8), dim3(128), 0, st,
            conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state, core_out, T, eps);
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (z_gate != nullptr) {
        hipLaunchKernelGGL(
            k_dn_ssm_norm_sigmoid_inplace,
            dim3(DN_V_HEADS, (T + 3) / 4), dim3(128), 0, st,
            core_out, z_gate, ssm_norm_w, T, eps);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4m_deltanet_decode(
    const float* conv_out,
    const float* z_gate,
    const float* alpha_raw,
    const float* beta_raw,
    const float* ssm_dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    void* state,
    int state_is_f16,
    float* core_out,
    int M,
    float eps,
    int update_state,
    qwen4m_stream_t stream
) {
    if (!conv_out || !alpha_raw || !beta_raw || !ssm_dt_bias || !ssm_a || !state || !core_out || M <= 0 || M > 32) return -1;
    if (z_gate && !ssm_norm_w) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (state_is_f16) {
        if (update_state) {
            hipLaunchKernelGGL((k_dn_recurrence_core<true, true>), dim3(DN_V_HEADS, 8), dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state, core_out, M, eps);
        } else {
            hipLaunchKernelGGL((k_dn_recurrence_core<true, false>), dim3(DN_V_HEADS, 8), dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state, core_out, M, eps);
        }
    } else {
        if (update_state) {
            hipLaunchKernelGGL((k_dn_recurrence_core<false, true>), dim3(DN_V_HEADS, 8), dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state, core_out, M, eps);
        } else {
            hipLaunchKernelGGL((k_dn_recurrence_core<false, false>), dim3(DN_V_HEADS, 8), dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state, core_out, M, eps);
        }
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (z_gate != nullptr) {
        hipLaunchKernelGGL(
            k_dn_ssm_norm_sigmoid_inplace,
            dim3(DN_V_HEADS, (M + 3) / 4), dim3(128), 0, st,
            core_out, z_gate, ssm_norm_w, M, eps);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4m_deltanet_decode_pingpong(
    const float* conv_out,
    const float* z_gate,
    const float* alpha_raw,
    const float* beta_raw,
    const float* ssm_dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    const void* state_in,
    void* state_out,
    int state_is_f16,
    float* core_out,
    int M,
    float eps,
    qwen4m_stream_t stream
) {
    if (!conv_out || !alpha_raw || !beta_raw || !ssm_dt_bias || !ssm_a || !state_in || !state_out || !core_out) return -1;
    if (M <= 0 || M > 32) return -1;
    if (z_gate && !ssm_norm_w) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (state_is_f16) {
        hipLaunchKernelGGL((k_dn_recurrence_core_pingpong<true>), dim3(DN_V_HEADS, 8), dim3(128), 0, st,
            conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state_in, state_out, core_out, M, eps);
    } else {
        hipLaunchKernelGGL((k_dn_recurrence_core_pingpong<false>), dim3(DN_V_HEADS, 8), dim3(128), 0, st,
            conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state_in, state_out, core_out, M, eps);
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (z_gate != nullptr) {
        hipLaunchKernelGGL(
            k_dn_ssm_norm_sigmoid_inplace,
            dim3(DN_V_HEADS, (M + 3) / 4), dim3(128), 0, st,
            core_out, z_gate, ssm_norm_w, M, eps);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4m_deltanet_decode_batched(
    const float* conv_out,
    const float* z_gate,
    const float* alpha_raw,
    const float* beta_raw,
    const float* ssm_dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    void* state_pool,
    size_t state_slot_stride_bytes,
    size_t state_layer_off_bytes,
    const int32_t* d_slot_ids,
    int state_is_f16,
    float* core_out,
    int B,
    float eps,
    int update_state,
    qwen4m_stream_t stream
) {
    if (!conv_out || !alpha_raw || !beta_raw || !ssm_dt_bias || !ssm_a || !state_pool || !d_slot_ids || !core_out) return -1;
    if (B <= 0 || B > 8) return -1;
    if (z_gate && !ssm_norm_w) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (state_is_f16) {
        if (update_state) {
            hipLaunchKernelGGL((k_dn_recurrence_batched<true, true>), dim3(DN_V_HEADS, 8, B), dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state_pool, state_slot_stride_bytes, state_layer_off_bytes, d_slot_ids, core_out, B, eps);
        } else {
            hipLaunchKernelGGL((k_dn_recurrence_batched<true, false>), dim3(DN_V_HEADS, 8, B), dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state_pool, state_slot_stride_bytes, state_layer_off_bytes, d_slot_ids, core_out, B, eps);
        }
    } else {
        if (update_state) {
            hipLaunchKernelGGL((k_dn_recurrence_batched<false, true>), dim3(DN_V_HEADS, 8, B), dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state_pool, state_slot_stride_bytes, state_layer_off_bytes, d_slot_ids, core_out, B, eps);
        } else {
            hipLaunchKernelGGL((k_dn_recurrence_batched<false, false>), dim3(DN_V_HEADS, 8, B), dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state_pool, state_slot_stride_bytes, state_layer_off_bytes, d_slot_ids, core_out, B, eps);
        }
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (z_gate != nullptr) {
        hipLaunchKernelGGL(
            k_dn_ssm_norm_sigmoid_inplace,
            dim3(DN_V_HEADS, (B + 3) / 4), dim3(128), 0, st,
            core_out, z_gate, ssm_norm_w, B, eps);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4m_deltanet_state_commit_batched(
    const float* conv_out_all,
    const float* alpha_raw_all,
    const float* beta_raw_all,
    const float* const* ssm_dt_ptrs,
    const float* const* ssm_a_ptrs,
    void* states_all,
    int state_is_f16,
    int n_layers,
    size_t conv_out_layer_stride,
    size_t ab_layer_stride,
    size_t state_layer_stride_elems,
    int L,
    float eps,
    qwen4m_stream_t stream
) {
    if (!conv_out_all || !alpha_raw_all || !beta_raw_all || !ssm_dt_ptrs || !ssm_a_ptrs || !states_all) return -1;
    if (n_layers <= 0 || L <= 0 || L > 32) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (state_is_f16) {
        hipLaunchKernelGGL((k_dn_state_commit_batched<true>), dim3(DN_V_HEADS, 8, n_layers), dim3(128), 0, st,
            conv_out_all, alpha_raw_all, beta_raw_all, ssm_dt_ptrs, ssm_a_ptrs, states_all,
            conv_out_layer_stride, ab_layer_stride, state_layer_stride_elems, L, eps);
    } else {
        hipLaunchKernelGGL((k_dn_state_commit_batched<false>), dim3(DN_V_HEADS, 8, n_layers), dim3(128), 0, st,
            conv_out_all, alpha_raw_all, beta_raw_all, ssm_dt_ptrs, ssm_a_ptrs, states_all,
            conv_out_layer_stride, ab_layer_stride, state_layer_stride_elems, L, eps);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_deltanet_state_copy(
    void* dst_states,
    const void* src_states,
    int n_layers,
    int state_is_f16,
    qwen4m_stream_t stream
) {
    if (!dst_states || !src_states || n_layers <= 0) return -1;
    const size_t bytes = size_t(n_layers) * qwen4m_deltanet_state_bytes(state_is_f16);
    return static_cast<int>(hipMemcpyAsync(dst_states, src_states, bytes, hipMemcpyDeviceToDevice, static_cast<hipStream_t>(stream)));
}

// ============================================================================
// 4. 10L QSA Lightning Indexer + Sparse/Dense Attention (Contiguous, Graph, Paged, Batched)
// ============================================================================
int qwen4m_qsa_prep_and_store(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* pos_4d,
    float* q_rot_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const float* q_idx_in,
    const float* k_idx_raw_in,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* q_idx_rot_out,
    void* k_idx_pooled_cache,
    float* k_idx_tail,
    int kv_type,
    int idx_kv_type,
    int M,
    int base_pos,
    float eps,
    int update_tail,
    qwen4m_stream_t stream
) {
    if (M <= 0 || base_pos < 0) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    int rc = 0;

    if (q_full != nullptr) {
        if (!k_in || !v_in || !q_norm_w || !k_norm_w || !q_rot_out || !gate_out || !k_cache || !v_cache) return -1;
        if (kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4M_KV_F16, false, false>), dim3(M, QSA_Q_HEADS + QSA_KV_HEADS), dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_rot_out, gate_out, k_cache, v_cache, M, base_pos, nullptr, eps);
        } else {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4M_KV_Q8_0, false, false>), dim3(M, QSA_Q_HEADS + QSA_KV_HEADS), dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_rot_out, gate_out, k_cache, v_cache, M, base_pos, nullptr, eps);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    if (q_idx_in != nullptr) {
        if (!k_idx_raw_in || !idx_q_norm_w || !idx_k_norm_w || !q_idx_rot_out || !k_idx_pooled_cache || !k_idx_tail) return -1;
        hipLaunchKernelGGL((k_qsa_idx_q_prep<false>), dim3(M, QSA_IDX_HEADS), dim3(128), 0, st,
            q_idx_in, idx_q_norm_w, pos_4d, q_idx_rot_out, M, base_pos, nullptr, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        const int first_blk    = base_pos >> 2;
        const int end_blk      = (base_pos + M) >> 2;
        const int n_new_blocks = end_blk - first_blk;
        if (n_new_blocks > 0) {
            if (idx_kv_type == QWEN4M_KV_F16) {
                hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4M_KV_F16, false, false>), dim3(n_new_blocks), dim3(128), 0, st,
                    k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, first_blk, base_pos, nullptr, eps);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4M_KV_Q8_0, false, false>), dim3(n_new_blocks), dim3(128), 0, st,
                    k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, first_blk, base_pos, nullptr, eps);
            }
            rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;
        }
        if (update_tail) {
            hipLaunchKernelGGL(k_qsa_idx_update_tail, dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, base_pos, nullptr, M);
            return static_cast<int>(hipGetLastError());
        }
    }
    return 0;
}

int qwen4m_qsa_idx_tail_commit(
    float* k_idx_tail,
    const float* k_idx_raw_in,
    int base_pos,
    int accepted_len,
    qwen4m_stream_t stream
) {
    if (!k_idx_tail || !k_idx_raw_in || base_pos < 0 || accepted_len <= 0) return -1;
    hipLaunchKernelGGL(
        k_qsa_idx_update_tail,
        dim3(1), dim3(128), 0, static_cast<hipStream_t>(stream),
        k_idx_tail, k_idx_raw_in, base_pos, nullptr, accepted_len);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_qsa_idx_tail_commit_graph(
    float* k_idx_tail,
    const float* k_idx_raw_in,
    const int32_t* d_pos,
    int accepted_len,
    qwen4m_stream_t stream
) {
    if (!k_idx_tail || !k_idx_raw_in || !d_pos || accepted_len <= 0) return -1;
    hipLaunchKernelGGL(
        k_qsa_idx_update_tail,
        dim3(1), dim3(128), 0, static_cast<hipStream_t>(stream),
        k_idx_tail, k_idx_raw_in, 0, d_pos, accepted_len);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_qsa_indexer_topk(
    const float* q_idx_rot,
    const void* k_idx_pooled_cache,
    int32_t* out_selected_blocks,
    int32_t* out_n_selected,
    void* workspace,
    int idx_kv_type,
    int M,
    int base_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
) {
    if (!q_idx_rot || !k_idx_pooled_cache || !out_selected_blocks || !out_n_selected || !workspace) return -1;
    if (M <= 0 || base_pos < 0 || top_k_blocks <= 0) return -1;

    hipStream_t st       = static_cast<hipStream_t>(stream);
    const int max_blocks = (base_pos + M) >> 2;
    auto* scores         = static_cast<float*>(workspace);

    if (max_blocks > top_k_blocks) {
        if (M > 8) {
            const dim3 grid((max_blocks + 63) / 64, (M + 63) / 64);
            if (idx_kv_type == QWEN4M_KV_F16) {
                hipLaunchKernelGGL((k_qsa_idx_score_wmma<QWEN4M_KV_F16, false>), grid, dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, max_blocks);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_score_wmma<QWEN4M_KV_Q8_0, false>), grid, dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, max_blocks);
            }
        } else if (M == 1) {
            const int gx = min(160, (max_blocks + 7) / 8);
            if (idx_kv_type == QWEN4M_KV_F16) {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_F16, 1, false, false>), dim3(gx, 1), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_Q8_0, 1, false, false>), dim3(gx, 1), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks);
            }
        } else {
            const int gx = min(160, (max_blocks + 7) / 8);
            const int gy = (M + 7) / 8;
            if (idx_kv_type == QWEN4M_KV_F16) {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_F16, 8, false, false>), dim3(gx, gy), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_Q8_0, 8, false, false>), dim3(gx, gy), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks);
            }
        }
        int rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    hipLaunchKernelGGL((k_qsa_idx_radix_topk<false>), dim3(M), dim3(256), 0, st,
        scores, out_selected_blocks, out_n_selected, base_pos, nullptr, max_blocks, top_k_blocks);
    return static_cast<int>(hipGetLastError());
}

// Deterministic M-independent Split-K count: guarantees 0.0 ULP bit-exactness between
// M=1 serial decode and M=2..8 MTP verification at EVERY sequence position 0..262144!
static inline int choose_qsa_splits(int /*M*/, int /*total_items*/, bool has_ws) {
    return has_ws ? 16 : 1;
}

int qwen4m_qsa_sparse_attn(
    const float* q_rot,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    int M,
    int base_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
) {
    if (!q_rot || !k_cache || !v_cache || !attn_out || M <= 0 || base_pos < 0) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);

    const int max_ctx_len = base_pos + M;
    const bool use_sparse = (selected_blocks_opt != nullptr && n_selected_opt != nullptr && top_k_blocks > 0
                             && max_ctx_len > top_k_blocks * 4 + 3);

    // Dense WMMA Flash Attention Prefill (M >= 16)
    if (!use_sparse && M >= 16) {
        const dim3 grid((M + 31) / 32, QSA_Q_HEADS);
        if (kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_dense_prefill_wmma<QWEN4M_KV_F16, false>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, attn_out, M, base_pos);
        } else {
            hipLaunchKernelGGL((k_qsa_dense_prefill_wmma<QWEN4M_KV_Q8_0, false>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, attn_out, M, base_pos);
        }
        return static_cast<int>(hipGetLastError());
    }

    // Sparse GQA-8 WMMA Prefill (M > 8)
    if (use_sparse && M > 8) {
        if (kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_sparse_prefill_gqa8_wmma<QWEN4M_KV_F16, false>), dim3(M, QSA_KV_HEADS), dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, base_pos, top_k_blocks);
        } else {
            hipLaunchKernelGGL((k_qsa_sparse_prefill_gqa8_wmma<QWEN4M_KV_Q8_0, false>), dim3(M, QSA_KV_HEADS), dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, base_pos, top_k_blocks);
        }
        return static_cast<int>(hipGetLastError());
    }

    const int eff_items = use_sparse ? (top_k_blocks * 4 + 3) : max_ctx_len;
    const size_t need_ws = qwen4m_qsa_attn_workspace_bytes(M);
    const bool has_ws = (workspace_opt != nullptr && workspace_bytes >= need_ws);
    const int n_splits = choose_qsa_splits(M, eff_items, has_ws);

    if (n_splits == 1) {
        if (kv_type == QWEN4M_KV_F16) {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, true, true, false, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, false, true, false, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1);
            }
        } else {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, true, true, false, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, false, true, false, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1);
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    auto* ws = static_cast<uint8_t*>(workspace_opt);
    const size_t mhs = size_t(M) * size_t(QSA_Q_HEADS) * size_t(n_splits);
    const size_t sz_o = align_up_256(mhs * size_t(QSA_HEAD_DIM) * sizeof(float));
    const size_t sz_m = align_up_256(mhs * sizeof(float));
    auto* partial_o = reinterpret_cast<float*>(ws);
    auto* partial_m = reinterpret_cast<float*>(ws + sz_o);
    auto* partial_l = reinterpret_cast<float*>(ws + sz_o + sz_m);

    if (kv_type == QWEN4M_KV_F16) {
        if (use_sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, true, false, false, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt, nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, false, false, false, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr, nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits);
        }
    } else {
        if (use_sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, true, false, false, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt, nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, false, false, false, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr, nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits);
        }
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL(
        k_qsa_splitk_reduce,
        dim3(M, QSA_Q_HEADS), dim3(256), 0, st,
        partial_o, partial_m, partial_l, gate_opt, attn_out, n_splits);
    return static_cast<int>(hipGetLastError());
}

// --- HIP-Graph-Safe M=1 Contiguous Variants ---
int qwen4m_qsa_prep_and_store_graph(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* pos_4d,
    float* q_rot_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const float* q_idx_in,
    const float* k_idx_raw_in,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* q_idx_rot_out,
    void* k_idx_pooled_cache,
    float* k_idx_tail,
    int kv_type,
    int idx_kv_type,
    const int32_t* d_pos,
    float eps,
    int update_tail,
    qwen4m_stream_t stream
) {
    if (!d_pos) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    int rc = 0;

    if (q_full != nullptr) {
        if (!k_in || !v_in || !q_norm_w || !k_norm_w || !q_rot_out || !gate_out || !k_cache || !v_cache) return -1;
        if (kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4M_KV_F16, false, false>), dim3(1, QSA_Q_HEADS + QSA_KV_HEADS), dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_rot_out, gate_out, k_cache, v_cache, 1, 0, d_pos, eps);
        } else {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4M_KV_Q8_0, false, false>), dim3(1, QSA_Q_HEADS + QSA_KV_HEADS), dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_rot_out, gate_out, k_cache, v_cache, 1, 0, d_pos, eps);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    if (q_idx_in != nullptr) {
        if (!k_idx_raw_in || !idx_q_norm_w || !idx_k_norm_w || !q_idx_rot_out || !k_idx_pooled_cache || !k_idx_tail) return -1;
        hipLaunchKernelGGL((k_qsa_idx_q_prep<false>), dim3(1, QSA_IDX_HEADS), dim3(128), 0, st,
            q_idx_in, idx_q_norm_w, pos_4d, q_idx_rot_out, 1, 0, d_pos, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        if (idx_kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4M_KV_F16, false, false>), dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, 0, 0, d_pos, eps);
        } else {
            hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4M_KV_Q8_0, false, false>), dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, 0, 0, d_pos, eps);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        if (update_tail) {
            hipLaunchKernelGGL(k_qsa_idx_update_tail, dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, 0, d_pos, 1);
            return static_cast<int>(hipGetLastError());
        }
    }
    return 0;
}

int qwen4m_qsa_indexer_topk_graph(
    const float* q_idx_rot,
    const void* k_idx_pooled_cache,
    int32_t* out_selected_blocks,
    int32_t* out_n_selected,
    void* workspace,
    int idx_kv_type,
    const int32_t* d_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
) {
    if (!q_idx_rot || !k_idx_pooled_cache || !out_selected_blocks || !out_n_selected || !workspace || !d_pos) return -1;
    if (top_k_blocks <= 0) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    auto* scores   = static_cast<float*>(workspace);

    if (idx_kv_type == QWEN4M_KV_F16) {
        hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_F16, 1, false, false>), dim3(160, 1), dim3(256), 0, st,
            q_idx_rot, k_idx_pooled_cache, scores, 1, 0, d_pos, 0, top_k_blocks);
    } else {
        hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_Q8_0, 1, false, false>), dim3(160, 1), dim3(256), 0, st,
            q_idx_rot, k_idx_pooled_cache, scores, 1, 0, d_pos, 0, top_k_blocks);
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL((k_qsa_idx_radix_topk<false>), dim3(1), dim3(256), 0, st,
        scores, out_selected_blocks, out_n_selected, 0, d_pos, 0, top_k_blocks);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_qsa_sparse_attn_graph(
    const float* q_rot,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    const int32_t* d_pos,
    int top_k_blocks,
    int use_sparse,
    int fixed_n_splits,
    qwen4m_stream_t stream
) {
    if (!q_rot || !k_cache || !v_cache || !attn_out || !d_pos) return -1;
    if (use_sparse && (!selected_blocks_opt || !n_selected_opt || top_k_blocks <= 0)) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);

    int n_splits = max(1, min(fixed_n_splits, QSA_MAX_SPLITS));
    if (n_splits > 1) {
        if (!workspace_opt || workspace_bytes < qwen4m_qsa_attn_workspace_bytes(1)) return -1;
    }

    if (n_splits == 1) {
        if (kv_type == QWEN4M_KV_F16) {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, true, true, false, false>), dim3(1, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, false, true, false, false>), dim3(1, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            }
        } else {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, true, true, false, false>), dim3(1, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, false, true, false, false>), dim3(1, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    auto* ws = static_cast<uint8_t*>(workspace_opt);
    const size_t mhs  = size_t(QSA_Q_HEADS) * size_t(n_splits);
    const size_t sz_o = align_up_256(mhs * size_t(QSA_HEAD_DIM) * sizeof(float));
    const size_t sz_m = align_up_256(mhs * sizeof(float));
    auto* partial_o   = reinterpret_cast<float*>(ws);
    auto* partial_m   = reinterpret_cast<float*>(ws + sz_o);
    auto* partial_l   = reinterpret_cast<float*>(ws + sz_o + sz_m);

    if (kv_type == QWEN4M_KV_F16) {
        if (use_sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, true, false, false, false>), dim3(1, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, false, false, false, false>), dim3(1, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits);
        }
    } else {
        if (use_sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, true, false, false, false>), dim3(1, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, false, false, false, false>), dim3(1, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits);
        }
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL(
        k_qsa_splitk_reduce,
        dim3(1, QSA_Q_HEADS), dim3(256), 0, st,
        partial_o, partial_m, partial_l, gate_opt, attn_out, n_splits);
    return static_cast<int>(hipGetLastError());
}

// --- HIP-Graph-Safe M=1..8 Linear-Verify Contiguous Variants ---
int qwen4m_qsa_prep_and_store_verify_graph(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* pos_4d,
    float* q_rot_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const float* q_idx_in,
    const float* k_idx_raw_in,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* q_idx_rot_out,
    void* k_idx_pooled_cache,
    float* k_idx_tail,
    int kv_type,
    int idx_kv_type,
    int M,
    const int32_t* d_pos,
    float eps,
    int update_tail,
    qwen4m_stream_t stream
) {
    if (!d_pos || M <= 0 || M > 8) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    int rc = 0;

    if (q_full != nullptr) {
        if (!k_in || !v_in || !q_norm_w || !k_norm_w || !q_rot_out || !gate_out || !k_cache || !v_cache) return -1;
        if (kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4M_KV_F16, false, false>), dim3(M, QSA_Q_HEADS + QSA_KV_HEADS), dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_rot_out, gate_out, k_cache, v_cache, M, 0, d_pos, eps);
        } else {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4M_KV_Q8_0, false, false>), dim3(M, QSA_Q_HEADS + QSA_KV_HEADS), dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_rot_out, gate_out, k_cache, v_cache, M, 0, d_pos, eps);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    if (q_idx_in != nullptr) {
        if (!k_idx_raw_in || !idx_q_norm_w || !idx_k_norm_w || !q_idx_rot_out || !k_idx_pooled_cache || !k_idx_tail) return -1;
        hipLaunchKernelGGL((k_qsa_idx_q_prep<false>), dim3(M, QSA_IDX_HEADS), dim3(128), 0, st,
            q_idx_in, idx_q_norm_w, pos_4d, q_idx_rot_out, M, 0, d_pos, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        const int max_new_blks = (M + 3) / 4 + 1;
        if (idx_kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4M_KV_F16, false, false>), dim3(max_new_blks), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, M, 0, d_pos, eps);
        } else {
            hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4M_KV_Q8_0, false, false>), dim3(max_new_blks), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, M, 0, d_pos, eps);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        if (update_tail) {
            hipLaunchKernelGGL(k_qsa_idx_update_tail, dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, 0, d_pos, M);
            return static_cast<int>(hipGetLastError());
        }
    }
    return 0;
}

int qwen4m_qsa_indexer_topk_verify_graph(
    const float* q_idx_rot,
    const void* k_idx_pooled_cache,
    int32_t* out_selected_blocks,
    int32_t* out_n_selected,
    void* workspace,
    int idx_kv_type,
    int M,
    const int32_t* d_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
) {
    if (!q_idx_rot || !k_idx_pooled_cache || !out_selected_blocks || !out_n_selected || !workspace || !d_pos) return -1;
    if (M <= 0 || M > 8 || top_k_blocks <= 0) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    auto* scores   = static_cast<float*>(workspace);

    if (M == 1) {
        if (idx_kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_F16, 1, false, false>), dim3(160, 1), dim3(256), 0, st,
                q_idx_rot, k_idx_pooled_cache, scores, 1, 0, d_pos, 0, top_k_blocks);
        } else {
            hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_Q8_0, 1, false, false>), dim3(160, 1), dim3(256), 0, st,
                q_idx_rot, k_idx_pooled_cache, scores, 1, 0, d_pos, 0, top_k_blocks);
        }
    } else {
        if (idx_kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_F16, 8, false, false>), dim3(160, 1), dim3(256), 0, st,
                q_idx_rot, k_idx_pooled_cache, scores, M, 0, d_pos, 0, top_k_blocks);
        } else {
            hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_Q8_0, 8, false, false>), dim3(160, 1), dim3(256), 0, st,
                q_idx_rot, k_idx_pooled_cache, scores, M, 0, d_pos, 0, top_k_blocks);
        }
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL((k_qsa_idx_radix_topk<false>), dim3(M), dim3(256), 0, st,
        scores, out_selected_blocks, out_n_selected, 0, d_pos, 0, top_k_blocks);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_qsa_sparse_attn_verify_graph(
    const float* q_rot,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    int M,
    const int32_t* d_pos,
    int top_k_blocks,
    int use_sparse,
    int fixed_n_splits,
    qwen4m_stream_t stream
) {
    if (!q_rot || !k_cache || !v_cache || !attn_out || !d_pos || M <= 0 || M > 8) return -1;
    if (use_sparse && (!selected_blocks_opt || !n_selected_opt || top_k_blocks <= 0)) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);

    int n_splits = max(1, min(fixed_n_splits, QSA_MAX_SPLITS));
    if (n_splits > 1) {
        if (!workspace_opt || workspace_bytes < qwen4m_qsa_attn_workspace_bytes(M)) return -1;
    }

    if (n_splits == 1) {
        if (kv_type == QWEN4M_KV_F16) {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, true, true, false, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, false, true, false, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            }
        } else {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, true, true, false, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, false, true, false, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    auto* ws = static_cast<uint8_t*>(workspace_opt);
    const size_t mhs  = size_t(M) * size_t(QSA_Q_HEADS) * size_t(n_splits);
    const size_t sz_o = align_up_256(mhs * size_t(QSA_HEAD_DIM) * sizeof(float));
    const size_t sz_m = align_up_256(mhs * sizeof(float));
    auto* partial_o   = reinterpret_cast<float*>(ws);
    auto* partial_m   = reinterpret_cast<float*>(ws + sz_o);
    auto* partial_l   = reinterpret_cast<float*>(ws + sz_o + sz_m);

    if (kv_type == QWEN4M_KV_F16) {
        if (use_sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, true, false, false, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, false, false, false, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits);
        }
    } else {
        if (use_sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, true, false, false, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, false, false, false, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits);
        }
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL(
        k_qsa_splitk_reduce,
        dim3(M, QSA_Q_HEADS), dim3(256), 0, st,
        partial_o, partial_m, partial_l, gate_opt, attn_out, n_splits);
    return static_cast<int>(hipGetLastError());
}

// --- Paged KV (page_size = 64) & Batched B = 1..8 QSA Variants ---
int qwen4m_qsa_prep_and_store_paged(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* pos_4d,
    float* q_rot_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const int32_t* d_block_table,
    const float* q_idx_in,
    const float* k_idx_raw_in,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* q_idx_rot_out,
    void* k_idx_pooled_cache,
    float* k_idx_tail,
    int kv_type,
    int idx_kv_type,
    int M,
    int base_pos,
    float eps,
    int update_tail,
    qwen4m_stream_t stream
) {
    if (!d_block_table || M <= 0 || base_pos < 0) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    int rc = 0;

    if (q_full != nullptr) {
        if (!k_in || !v_in || !q_norm_w || !k_norm_w || !q_rot_out || !gate_out || !k_cache || !v_cache) return -1;
        if (kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4M_KV_F16, true, false>), dim3(M, QSA_Q_HEADS + QSA_KV_HEADS), dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_rot_out, gate_out, k_cache, v_cache, M, base_pos, nullptr, eps, d_block_table, 0);
        } else {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4M_KV_Q8_0, true, false>), dim3(M, QSA_Q_HEADS + QSA_KV_HEADS), dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_rot_out, gate_out, k_cache, v_cache, M, base_pos, nullptr, eps, d_block_table, 0);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    if (q_idx_in != nullptr) {
        if (!k_idx_raw_in || !idx_q_norm_w || !idx_k_norm_w || !q_idx_rot_out || !k_idx_pooled_cache || !k_idx_tail) return -1;
        hipLaunchKernelGGL((k_qsa_idx_q_prep<false>), dim3(M, QSA_IDX_HEADS), dim3(128), 0, st,
            q_idx_in, idx_q_norm_w, pos_4d, q_idx_rot_out, M, base_pos, nullptr, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        const int first_blk    = base_pos >> 2;
        const int end_blk      = (base_pos + M) >> 2;
        const int n_new_blocks = end_blk - first_blk;
        if (n_new_blocks > 0) {
            if (idx_kv_type == QWEN4M_KV_F16) {
                hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4M_KV_F16, true, false>), dim3(n_new_blocks), dim3(128), 0, st,
                    k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, first_blk, base_pos, nullptr, eps, d_block_table, 0);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4M_KV_Q8_0, true, false>), dim3(n_new_blocks), dim3(128), 0, st,
                    k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, first_blk, base_pos, nullptr, eps, d_block_table, 0);
            }
            rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;
        }
        if (update_tail) {
            hipLaunchKernelGGL(k_qsa_idx_update_tail, dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, base_pos, nullptr, M);
            return static_cast<int>(hipGetLastError());
        }
    }
    return 0;
}

int qwen4m_qsa_prep_and_store_batched(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_rot_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const int32_t* d_block_tables,
    int max_pages_per_seq,
    const int32_t* d_pos,
    const int32_t* d_slot_ids,
    const float* q_idx_in,
    const float* k_idx_raw_in,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* q_idx_rot_out,
    void* k_idx_pooled_cache,
    float* k_idx_tail_pool,
    size_t tail_slot_stride_floats,
    size_t tail_layer_off_floats,
    int kv_type,
    int idx_kv_type,
    int B,
    float eps,
    int update_tail,
    qwen4m_stream_t stream
) {
    if (!d_block_tables || max_pages_per_seq <= 0 || !d_pos || !d_slot_ids || B <= 0 || B > 8) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    int rc = 0;

    if (q_full != nullptr) {
        if (!k_in || !v_in || !q_norm_w || !k_norm_w || !q_rot_out || !gate_out || !k_cache || !v_cache) return -1;
        if (kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4M_KV_F16, true, true>), dim3(B, QSA_Q_HEADS + QSA_KV_HEADS), dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, nullptr, q_rot_out, gate_out, k_cache, v_cache, B, 0, d_pos, eps, d_block_tables, max_pages_per_seq);
        } else {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4M_KV_Q8_0, true, true>), dim3(B, QSA_Q_HEADS + QSA_KV_HEADS), dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, nullptr, q_rot_out, gate_out, k_cache, v_cache, B, 0, d_pos, eps, d_block_tables, max_pages_per_seq);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    if (q_idx_in != nullptr) {
        if (!k_idx_raw_in || !idx_q_norm_w || !idx_k_norm_w || !q_idx_rot_out || !k_idx_pooled_cache || !k_idx_tail_pool) return -1;
        hipLaunchKernelGGL((k_qsa_idx_q_prep<true>), dim3(B, QSA_IDX_HEADS), dim3(128), 0, st,
            q_idx_in, idx_q_norm_w, nullptr, q_idx_rot_out, B, 0, d_pos, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        if (idx_kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4M_KV_F16, true, true>), dim3(B), dim3(128), 0, st,
                k_idx_tail_pool, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, 0, 0, d_pos, eps,
                d_block_tables, max_pages_per_seq, d_slot_ids, tail_slot_stride_floats, tail_layer_off_floats);
        } else {
            hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4M_KV_Q8_0, true, true>), dim3(B), dim3(128), 0, st,
                k_idx_tail_pool, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, 0, 0, d_pos, eps,
                d_block_tables, max_pages_per_seq, d_slot_ids, tail_slot_stride_floats, tail_layer_off_floats);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        if (update_tail) {
            hipLaunchKernelGGL(k_qsa_idx_update_tail_batched, dim3(B), dim3(128), 0, st,
                k_idx_tail_pool, tail_slot_stride_floats, tail_layer_off_floats, k_idx_raw_in, d_pos, d_slot_ids, B);
            return static_cast<int>(hipGetLastError());
        }
    }
    return 0;
}

int qwen4m_qsa_indexer_topk_paged(
    const float* q_idx_rot,
    const void* k_idx_pooled_cache,
    const int32_t* d_block_table,
    int32_t* out_selected_blocks,
    int32_t* out_n_selected,
    void* workspace,
    int idx_kv_type,
    int M,
    int base_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
) {
    if (!q_idx_rot || !k_idx_pooled_cache || !d_block_table || !out_selected_blocks || !out_n_selected || !workspace) return -1;
    if (M <= 0 || base_pos < 0 || top_k_blocks <= 0) return -1;

    hipStream_t st       = static_cast<hipStream_t>(stream);
    const int max_blocks = (base_pos + M) >> 2;
    auto* scores         = static_cast<float*>(workspace);

    if (max_blocks > top_k_blocks) {
        if (M > 8) {
            const dim3 grid((max_blocks + 63) / 64, (M + 63) / 64);
            if (idx_kv_type == QWEN4M_KV_F16) {
                hipLaunchKernelGGL((k_qsa_idx_score_wmma<QWEN4M_KV_F16, true>), grid, dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, max_blocks, d_block_table);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_score_wmma<QWEN4M_KV_Q8_0, true>), grid, dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, max_blocks, d_block_table);
            }
        } else if (M == 1) {
            const int gx = min(160, (max_blocks + 7) / 8);
            if (idx_kv_type == QWEN4M_KV_F16) {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_F16, 1, true, false>), dim3(gx, 1), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks, d_block_table, 0);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_Q8_0, 1, true, false>), dim3(gx, 1), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks, d_block_table, 0);
            }
        } else {
            const int gx = min(160, (max_blocks + 7) / 8);
            const int gy = (M + 7) / 8;
            if (idx_kv_type == QWEN4M_KV_F16) {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_F16, 8, true, false>), dim3(gx, gy), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks, d_block_table, 0);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_Q8_0, 8, true, false>), dim3(gx, gy), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks, d_block_table, 0);
            }
        }
        int rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    hipLaunchKernelGGL((k_qsa_idx_radix_topk<false>), dim3(M), dim3(256), 0, st,
        scores, out_selected_blocks, out_n_selected, base_pos, nullptr, max_blocks, top_k_blocks);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_qsa_indexer_topk_batched(
    const float* q_idx_rot,
    const void* k_idx_pooled_cache,
    const int32_t* d_block_tables,
    int max_pages_per_seq,
    const int32_t* d_pos,
    int32_t* out_selected_blocks,
    int32_t* out_n_selected,
    void* workspace,
    int score_row_stride,
    int idx_kv_type,
    int B,
    int top_k_blocks,
    qwen4m_stream_t stream
) {
    if (!q_idx_rot || !k_idx_pooled_cache || !d_block_tables || max_pages_per_seq <= 0 || !d_pos
        || !out_selected_blocks || !out_n_selected || !workspace || score_row_stride <= 0 || B <= 0 || B > 8 || top_k_blocks <= 0) return -1;

    hipStream_t st = static_cast<hipStream_t>(stream);
    auto* scores   = static_cast<float*>(workspace);
    const int gx   = max(1, min(160 / B, (score_row_stride + 7) / 8));

    if (idx_kv_type == QWEN4M_KV_F16) {
        hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_F16, 1, true, true>), dim3(gx, B), dim3(256), 0, st,
            q_idx_rot, k_idx_pooled_cache, scores, B, 0, d_pos, score_row_stride, top_k_blocks, d_block_tables, max_pages_per_seq);
    } else {
        hipLaunchKernelGGL((k_qsa_idx_score<QWEN4M_KV_Q8_0, 1, true, true>), dim3(gx, B), dim3(256), 0, st,
            q_idx_rot, k_idx_pooled_cache, scores, B, 0, d_pos, score_row_stride, top_k_blocks, d_block_tables, max_pages_per_seq);
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL((k_qsa_idx_radix_topk<true>), dim3(B), dim3(256), 0, st,
        scores, out_selected_blocks, out_n_selected, 0, d_pos, score_row_stride, top_k_blocks);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_qsa_sparse_attn_paged(
    const float* q_rot,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* d_block_table,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    int M,
    int base_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
) {
    if (!q_rot || !k_cache || !v_cache || !d_block_table || !attn_out || M <= 0 || base_pos < 0) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);

    const int max_ctx_len = base_pos + M;
    const bool use_sparse = (selected_blocks_opt != nullptr && n_selected_opt != nullptr && top_k_blocks > 0
                             && max_ctx_len > top_k_blocks * 4 + 3);

    if (!use_sparse && M >= 16) {
        const dim3 grid((M + 31) / 32, QSA_Q_HEADS);
        if (kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_dense_prefill_wmma<QWEN4M_KV_F16, true>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, attn_out, M, base_pos, d_block_table);
        } else {
            hipLaunchKernelGGL((k_qsa_dense_prefill_wmma<QWEN4M_KV_Q8_0, true>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, attn_out, M, base_pos, d_block_table);
        }
        return static_cast<int>(hipGetLastError());
    }

    if (use_sparse && M > 8) {
        if (kv_type == QWEN4M_KV_F16) {
            hipLaunchKernelGGL((k_qsa_sparse_prefill_gqa8_wmma<QWEN4M_KV_F16, true>), dim3(M, QSA_KV_HEADS), dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, base_pos, top_k_blocks, d_block_table);
        } else {
            hipLaunchKernelGGL((k_qsa_sparse_prefill_gqa8_wmma<QWEN4M_KV_Q8_0, true>), dim3(M, QSA_KV_HEADS), dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, base_pos, top_k_blocks, d_block_table);
        }
        return static_cast<int>(hipGetLastError());
    }

    const int eff_items  = use_sparse ? (top_k_blocks * 4 + 3) : max_ctx_len;
    const size_t need_ws = qwen4m_qsa_attn_workspace_bytes(M);
    const bool has_ws    = (workspace_opt != nullptr && workspace_bytes >= need_ws);
    const int n_splits   = choose_qsa_splits(M, eff_items, has_ws);

    if (n_splits == 1) {
        if (kv_type == QWEN4M_KV_F16) {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, true, true, true, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1, d_block_table, 0);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, false, true, true, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1, d_block_table, 0);
            }
        } else {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, true, true, true, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1, d_block_table, 0);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, false, true, true, false>), dim3(M, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1, d_block_table, 0);
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    auto* ws = static_cast<uint8_t*>(workspace_opt);
    const size_t mhs  = size_t(M) * size_t(QSA_Q_HEADS) * size_t(n_splits);
    const size_t sz_o = align_up_256(mhs * size_t(QSA_HEAD_DIM) * sizeof(float));
    const size_t sz_m = align_up_256(mhs * sizeof(float));
    auto* partial_o   = reinterpret_cast<float*>(ws);
    auto* partial_m   = reinterpret_cast<float*>(ws + sz_o);
    auto* partial_l   = reinterpret_cast<float*>(ws + sz_o + sz_m);

    if (kv_type == QWEN4M_KV_F16) {
        if (use_sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, true, false, true, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt, nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits, d_block_table, 0);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, false, false, true, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr, nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits, d_block_table, 0);
        }
    } else {
        if (use_sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, true, false, true, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt, nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits, d_block_table, 0);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, false, false, true, false>), dim3(M, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr, nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits, d_block_table, 0);
        }
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL(
        k_qsa_splitk_reduce,
        dim3(M, QSA_Q_HEADS), dim3(256), 0, st,
        partial_o, partial_m, partial_l, gate_opt, attn_out, n_splits);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_qsa_sparse_attn_batched(
    const float* q_rot,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* d_block_tables,
    int max_pages_per_seq,
    const int32_t* d_pos,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    int B,
    int top_k_blocks,
    int use_sparse,
    int fixed_n_splits,
    qwen4m_stream_t stream
) {
    if (!q_rot || !k_cache || !v_cache || !d_block_tables || max_pages_per_seq <= 0 || !d_pos || !attn_out || B <= 0 || B > 8) return -1;
    if (use_sparse && (!selected_blocks_opt || !n_selected_opt || top_k_blocks <= 0)) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);

    int n_splits = max(1, min(fixed_n_splits, QSA_MAX_SPLITS));
    if (n_splits > 1) {
        if (!workspace_opt || workspace_bytes < qwen4m_qsa_attn_workspace_bytes(B)) return -1;
    }

    if (n_splits == 1) {
        if (kv_type == QWEN4M_KV_F16) {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, true, true, true, true>), dim3(B, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1, d_block_tables, max_pages_per_seq);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, false, true, true, true>), dim3(B, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1, d_block_tables, max_pages_per_seq);
            }
        } else {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, true, true, true, true>), dim3(B, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1, d_block_tables, max_pages_per_seq);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, false, true, true, true>), dim3(B, QSA_KV_HEADS, 1), dim3(256), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1, d_block_tables, max_pages_per_seq);
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    auto* ws = static_cast<uint8_t*>(workspace_opt);
    const size_t mhs  = size_t(B) * size_t(QSA_Q_HEADS) * size_t(n_splits);
    const size_t sz_o = align_up_256(mhs * size_t(QSA_HEAD_DIM) * sizeof(float));
    const size_t sz_m = align_up_256(mhs * sizeof(float));
    auto* partial_o   = reinterpret_cast<float*>(ws);
    auto* partial_m   = reinterpret_cast<float*>(ws + sz_o);
    auto* partial_l   = reinterpret_cast<float*>(ws + sz_o + sz_m);

    if (kv_type == QWEN4M_KV_F16) {
        if (use_sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, true, false, true, true>), dim3(B, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits, d_block_tables, max_pages_per_seq);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_F16, false, false, true, true>), dim3(B, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits, d_block_tables, max_pages_per_seq);
        }
    } else {
        if (use_sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, true, false, true, true>), dim3(B, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits, d_block_tables, max_pages_per_seq);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4M_KV_Q8_0, false, false, true, true>), dim3(B, QSA_KV_HEADS, n_splits), dim3(256), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr, nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, n_splits, d_block_tables, max_pages_per_seq);
        }
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL(
        k_qsa_splitk_reduce,
        dim3(B, QSA_Q_HEADS), dim3(256), 0, st,
        partial_o, partial_m, partial_l, gate_opt, attn_out, n_splits);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 5. Native 1-Layer MTP Helpers
// ============================================================================
int qwen4m_rmsnorm_f32(
    const float* x,
    const float* w_opt,
    float* out,
    int M,
    int dim,
    float eps,
    qwen4m_stream_t stream
) {
    if (!x || !out || M <= 0 || dim <= 0) return -1;
    hipLaunchKernelGGL(
        k_rmsnorm_f32,
        dim3(M), dim3(256), 0, static_cast<hipStream_t>(stream),
        x, w_opt, out, dim, eps);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_mtp_pre_fc_norm(
    const float* embd,
    const float* w_norm_embd,
    const float* hidden_hc,
    const float* w_norm_hid,
    float* embd_norm_out,
    void* embd_q8_opt,
    float* hid_norm_out,
    void* hid_q8_opt,
    int q8_out_fmt,
    int M,
    int hc,
    int n_embd,
    float eps,
    qwen4m_stream_t stream
) {
    if (!embd || !w_norm_embd || !hidden_hc || !w_norm_hid || !embd_norm_out || !hid_norm_out) return -1;
    if (M <= 0 || hc <= 0 || n_embd <= 0) return -1;
    if ((embd_q8_opt != nullptr || hid_q8_opt != nullptr) && (n_embd & 31) != 0) return -1;

    hipLaunchKernelGGL(
        k_mtp_pre_fc_norm,
        dim3(M, 2), dim3(256), 0, static_cast<hipStream_t>(stream),
        embd, w_norm_embd, hidden_hc, w_norm_hid,
        embd_norm_out, embd_q8_opt, hid_norm_out, hid_q8_opt,
        q8_out_fmt, hc, n_embd, eps);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_hc_broadcast_add(
    const float* h_proj,
    const float* e_proj,
    float* out_hc,
    int M,
    int hc,
    int n_embd,
    qwen4m_stream_t stream
) {
    if (!h_proj || !e_proj || !out_hc || M <= 0 || hc <= 0 || n_embd <= 0) return -1;
    const int gx = ((n_embd & 3) == 0) ? (((n_embd >> 2) + 255) / 256) : ((n_embd + 255) / 256);
    hipLaunchKernelGGL(
        k_hc_broadcast_add,
        dim3(gx, M), dim3(256), 0, static_cast<hipStream_t>(stream),
        h_proj, e_proj, out_hc, M, hc, n_embd);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 6. Batched / Speculative & Single-Graph Glue Helpers
// ============================================================================
int qwen4m_argmax_token(
    const float* d_logits,
    uint32_t* d_out_tokens,
    float* d_out_vals_opt,
    int B,
    int V,
    qwen4m_stream_t stream
) {
    if (!d_logits || !d_out_tokens || B <= 0 || B > 32 || V <= 0) return -1;
    hipLaunchKernelGGL(
        k_argmax_token,
        dim3(B), dim3(512), 0, static_cast<hipStream_t>(stream),
        d_logits, d_out_tokens, d_out_vals_opt, V);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_copy_sampled_to_next_token(
    const uint32_t* d_sampled_tokens,
    uint32_t* d_next_tokens,
    int32_t* d_pos_opt,
    int B,
    int pos_delta,
    qwen4m_stream_t stream
) {
    if (!d_sampled_tokens || !d_next_tokens || B <= 0 || B > 32) return -1;
    hipLaunchKernelGGL(
        k_copy_sampled_to_next_token,
        dim3(1), dim3(32), 0, static_cast<hipStream_t>(stream),
        d_sampled_tokens, d_next_tokens, d_pos_opt, B, pos_delta);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_copy_top256_argmax_to_next_token(
    const uint32_t* d_top256_packed,
    uint32_t* d_next_tokens,
    int32_t* d_pos_opt,
    int B,
    int pos_delta,
    qwen4m_stream_t stream
) {
    if (!d_top256_packed || !d_next_tokens || B <= 0 || B > 8) return -1;
    hipLaunchKernelGGL(
        k_copy_top256_argmax_to_next_token,
        dim3(1), dim3(32), 0, static_cast<hipStream_t>(stream),
        d_top256_packed, d_next_tokens, d_pos_opt, B, pos_delta);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 7. High-BW BF16 GEMV/WMMA (Indexer + Router) & Fused Wave32 BF16 MoE Router
// ============================================================================
int qwen4m_gemm_bf16(
    const void* w_bf16,
    const float* x_f32,
    float* out_f32,
    int M,
    int N,
    int K,
    int add_residual,
    qwen4m_stream_t stream
) {
    if (!w_bf16 || !x_f32 || !out_f32 || M <= 0 || N <= 0 || K <= 0) return -1;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const auto* wb = static_cast<const uint16_t*>(w_bf16);

    if (M <= 8 && (K & 7) == 0) {
        const dim3 grid(N);
        if (M == 1) {
            hipLaunchKernelGGL((k_gemv_bf16_u4<1>), grid, dim3(256), 0, st, wb, x_f32, out_f32, M, N, K, add_residual);
        } else if (M <= 4) {
            hipLaunchKernelGGL((k_gemv_bf16_u4<4>), grid, dim3(256), 0, st, wb, x_f32, out_f32, M, N, K, add_residual);
        } else {
            hipLaunchKernelGGL((k_gemv_bf16_u4<8>), grid, dim3(256), 0, st, wb, x_f32, out_f32, M, N, K, add_residual);
        }
        return static_cast<int>(hipGetLastError());
    }
    if (M > 8 && (K & 15) == 0) {
        const dim3 grid((N + 63) / 64, (M + 63) / 64);
        hipLaunchKernelGGL(k_gemm_bf16_prefill_wmma, grid, dim3(256), 0, st, wb, x_f32, out_f32, M, N, K, add_residual);
        return static_cast<int>(hipGetLastError());
    }
    return qwen4_gemm_f32(w_bf16, QWEN4_TYPE_BF16, x_f32, out_f32, M, N, K, add_residual, stream);
}

int qwen4m_moe_router_topk_bf16(
    const float* x,
    const void* gate_inp_bf16,
    int32_t* out_expert_ids,
    float* out_expert_weights,
    int32_t* out_unique_experts,
    int32_t* out_offsets,
    int32_t* out_pair_tokens,
    int32_t* out_pair_slots,
    int32_t* out_n_unique,
    void* workspace,
    int M,
    int K,
    int n_experts,
    int top_k,
    int norm_topk_prob,
    float weights_scale,
    qwen4m_stream_t stream
) {
    if (!x || !gate_inp_bf16 || !out_expert_ids || !out_expert_weights || !workspace) return -1;
    if (M <= 0 || K <= 0 || n_experts <= 0 || n_experts > 256 || top_k <= 0 || top_k > 16 || top_k > n_experts) return -1;

    hipStream_t st = static_cast<hipStream_t>(stream);
    auto* router_logits = static_cast<float*>(workspace);

    int rc = qwen4m_gemm_bf16(gate_inp_bf16, x, router_logits, M, n_experts, K, 0, stream);
    if (rc != 0) return rc;

    const bool want_sched = (out_unique_experts && out_offsets && out_pair_tokens && out_pair_slots && out_n_unique);
    if (want_sched && M >= 2 && M <= 8) {
        hipLaunchKernelGGL(
            k_moe_softmax_topk_sched_fused,
            dim3(1), dim3(256), 0, st,
            router_logits, out_expert_ids, out_expert_weights,
            out_unique_experts, out_offsets, out_pair_tokens, out_pair_slots, out_n_unique,
            M, n_experts, top_k, norm_topk_prob, weights_scale);
        return static_cast<int>(hipGetLastError());
    }

    const bool fuse_m1 = (M == 1 && want_sched);
    hipLaunchKernelGGL(
        k_moe_softmax_topk_wave32,
        dim3(M), dim3(32), 0, st,
        router_logits, out_expert_ids, out_expert_weights,
        fuse_m1 ? out_unique_experts : nullptr,
        fuse_m1 ? out_offsets : nullptr,
        fuse_m1 ? out_pair_tokens : nullptr,
        fuse_m1 ? out_pair_slots : nullptr,
        fuse_m1 ? out_n_unique : nullptr,
        n_experts, top_k, norm_topk_prob, weights_scale);
    rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (want_sched && !fuse_m1) {
        hipLaunchKernelGGL(
            k_q4m_moe_build_schedule_256,
            dim3(1), dim3(256), 0, st,
            out_expert_ids, out_unique_experts, out_offsets,
            out_pair_tokens, out_pair_slots, out_n_unique,
            M, n_experts, top_k);
        rc = static_cast<int>(hipGetLastError());
    }
    return rc;
}

} // extern "C"
