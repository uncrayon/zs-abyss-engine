#include "qwen4exp_ops.h"
#include "qwen4exp_quant.h"
#include "qwen4exp_native_quant.h"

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

constexpr int   DN_V_HEADS        = 48;
constexpr int   DN_K_HEADS        = 16;
constexpr int   DN_HEAD_DIM       = 128;
constexpr int   DN_QKV_DIM        = 10240;
constexpr int   DN_VAL_DIM        = 6144;
constexpr float DN_INV_SQRT_D     = 0.08838834764831845f; // 1 / sqrt(128)

constexpr int   QSA_Q_HEADS       = QWEN4_QSA_Q_HEADS;    // 24
constexpr int   QSA_KV_HEADS      = QWEN4_QSA_KV_HEADS;   // 2
constexpr int   QSA_GQA_RATIO     = QSA_Q_HEADS / QSA_KV_HEADS; // 12
constexpr int   QSA_HEAD_DIM      = QWEN4_QSA_HEAD_DIM;   // 256
constexpr float QSA_SCALE         = 0.0625f;              // 1 / sqrt(256)
constexpr int   QSA_IDX_HEADS     = QWEN4_QSA_IDX_HEADS;  // 4
constexpr int   QSA_IDX_DIM       = QWEN4_QSA_IDX_DIM;    // 128
constexpr int   QSA_MAX_SPLITS    = 20;

using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));
using Half2  = _Float16 __attribute__((ext_vector_type(2)));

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

// Exact bit-identical 4-int (0..31) -> 4 FP16 unpack + scale/min FMA (6 VALU ops!)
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

// Exact bit-identical 4 signed int8 (-128..127) -> 4 FP16 unpack + scale mul (7 VALU ops!)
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

// Dequantizes 16 elements (half_t=0 -> 0..15, half_t=1 -> 16..31) of sub32 block `kb` into FP16 LDS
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

// Dequantizes a full 32-element sub-block `kb` into FP16 LDS in a single load (for HC down prefill!)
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

__device__ __forceinline__ float fdot2_h2(Half2 a, Half2 b, float acc) {
    return __builtin_amdgcn_fdot2(a, b, acc, false);
}

__device__ __forceinline__ float qw8_sum(float v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 8);
    }
    return v;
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
    } else { // QWEN4_TYPE_ABYSS_Q5_G32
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
    }
    return w;
}

__device__ __forceinline__ float dot_ops_sub32(const OpsSub32W& w, uint4 xlo, uint4 xhi, float2 xds, float acc) {
    int32_t id = dot4_i8(w.qlo.x, xlo.x, 0);
    id         = dot4_i8(w.qlo.y, xlo.y, id);
    id         = dot4_i8(w.qlo.z, xlo.z, id);
    id         = dot4_i8(w.qlo.w, xlo.w, id);
    id         = dot4_i8(w.qhi.x, xhi.x, id);
    id         = dot4_i8(w.qhi.y, xhi.y, id);
    id         = dot4_i8(w.qhi.z, xhi.z, id);
    id         = dot4_i8(w.qhi.w, xhi.w, id);
    return fmaf(w.d * xds.x, static_cast<float>(id), fmaf(w.m, xds.y, acc));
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

__device__ __forceinline__ int select_imrope_axis(int pair_idx) {
    // sections = [11, 11, 10, 0], is_imrope = true
    if (pair_idx < 33 && (pair_idx % 3) == 1) return 1;
    if (pair_idx < 30 && (pair_idx % 3) == 2) return 2;
    if (pair_idx < 33 && (pair_idx % 3) == 0) return 0;
    return 3;
}

// ============================================================================
// 1. 4-Stream Hyper-Connection Kernels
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

// Per-stream RMSNorm over n_embd, scaled by flat w_norm[hc * n_embd]: grid(M, hc), block(256)
__global__ __launch_bounds__(256)
void k_hc_grouped_rmsnorm(
    const float* __restrict__ x,      // [M, hc, n_embd]
    const float* __restrict__ w_norm, // [hc * n_embd]
    float* __restrict__ xn,           // [M, hc, n_embd]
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

    float sum_sq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float v = x_row[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = wave32_sum(sum_sq);
    __shared__ float s_red[8];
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

// Fused grouped RMSNorm + direct Q8_1 quantization into xn_q8_1 (reuses unused gate_raw scratch!)
// Also zeros lo[m, 0..hc_lr) when lo_zero_opt != NULL (eliminates 97 hipMemsetAsync blit launches!)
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

    float sum_sq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float v = x_row[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = wave32_sum(sum_sq);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wave] = sum_sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / float(n_embd) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    const int n_blks_c = n_embd >> 5;
    qwen4_block_q8_1_t* q_row = xn_q8_1 + mc * n_blks_c;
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

// Dedicated 1-launch fused HC inject projection + 2*sigmoid(dot / hc) for F32/F16/BF16!
// grid(hc, M), block(256) -> ZERO hipMemsetAsync, ZERO atomicAdd, ZERO k_inject_2sigmoid launch!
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

// Fused scale + SiLU + in-place Q8_1 quantization of lo[M, hc_lr] (M=2..8, hc_lr<=512, hc_lr%32==0)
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
    int M, int N, int K, int add_residual, qwen4_stream_t stream
) {
    if (qwen4_native_type_is_supported(weight_type)) {
        return qwen4_native_gemm_f32(w, weight_type, x, out, M, N, K, add_residual, stream);
    }
    return qwen4_gemm_f32(w, weight_type, x, out, M, N, K, add_residual, stream);
}

static inline int ops_gemm_q8_1(
    const void* w, int weight_type, const void* x_q8_1, float* out,
    int M, int N, int K, int add_residual, qwen4_stream_t stream
) {
    if (qwen4_native_type_is_supported(weight_type)) {
        return qwen4_native_gemm_q8_1(w, weight_type, x_q8_1, out, M, N, K, add_residual, stream);
    }
    return qwen4_gemm_q8_1(w, weight_type, x_q8_1, out, M, N, K, add_residual, stream);
}

// Fused gate sigmoid + mean collapse across hc streams: grid(ceil(n_embd/256), M), block(256)
__global__ __launch_bounds__(256)
void k_hc_gate_collapse(
    const float* __restrict__ xn,       // [M, hc, n_embd]
    const float* __restrict__ gate_raw, // [M, hc, n_embd]
    float* __restrict__ mixed_out,      // [M, n_embd]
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

// Top Fusion #2a: Fused gate sigmoid + mean collapse + Wave32 Q8_1 quantization!
// Each Wave32 computes 32 contiguous dims -> quantizes directly into 1 qwen4_block_q8_1_t (0 LDS, 0 barriers!)
__global__ __launch_bounds__(256)
void k_hc_gate_collapse_q8_1(
    const float* __restrict__ xn,       // [M, hc, n_embd]
    const float* __restrict__ gate_raw, // [M, hc, n_embd]
    float* __restrict__ mixed_out,      // [M, n_embd]
    qwen4_block_q8_1_t* __restrict__ mixed_q8_1, // [M, n_embd/32]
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

    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
    const float dx   = amax * (1.0f / 127.0f);
    const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(val * invd))));
    const float sx   = dx * wave32_sum(static_cast<float>(qi));

    qwen4_block_q8_1_t& dst = mixed_q8_1[size_t(m) * n_blks_row + blk];
    dst.qs[lane] = static_cast<int8_t>(qi);
    if (lane == 0) {
        dst.d = dx;
        dst.s = sx;
    }
}

// ============================================================================
// Pass 4 Ultra-Fused 3-Launch Coalesced HC Mix (102..105 + Q8_0, hc=4, M<=8)
// Cuts 97x hc_mix_q8_1 from 6 launches -> 3 launches, eliminates gate_raw DRAM
// traffic completely, fuses Split-K w_inject into w_down, and stream-coalesces w_up!
// ============================================================================

// Launch 1: Register-cached RMSNorm + optional xn_q8_1 (no zeroing needed: Launch 2 overwrites partials!)
__global__ __launch_bounds__(256)
void k_hc_ultra_norm_q8(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn,
    qwen4_block_q8_1_t* __restrict__ xn_q8_opt,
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
    const float* x_row = res_hc + mc * n_embd;
    const float* w_row = w_norm + size_t(c) * n_embd;
    float* o_row       = xn + mc * n_embd;
    const int n_blks_c = n_embd >> 5;
    qwen4_block_q8_1_t* q_row = (xn_q8_opt != nullptr) ? (xn_q8_opt + mc * n_blks_c) : nullptr;

    __shared__ float s_red[8];

    if (n_embd == 2560) {
        // Keep all 10 floats/thread in registers -> zero 2nd read of res_hc!
        float xv[10];
        float sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 10; ++it) {
            const float v = x_row[it * 256 + tid];
            xv[it] = v;
            sq = fmaf(v, v, sq);
        }
        sq = wave32_sum(sq);
        if (lane == 0) s_red[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 2560.0f) + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];

        #pragma unroll
        for (int it = 0; it < 10; ++it) {
            const int d   = it * 256 + tid;
            const float val = xv[it] * inv_rms * w_row[d];
            o_row[d] = val;
            if (q_row != nullptr) {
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
            if (q_row != nullptr) {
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
}

template <int M_MAX>
__device__ __forceinline__ void hc_splitk_inject_branch(
    const void* __restrict__ w_inject,
    int inject_type,
    const float* __restrict__ xn,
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
    const int sub  = wave >> 2; // 2 waves per output row -> reduced deterministically in LDS!

    __shared__ float s_inj[M_MAX][4][2];

    const int n4    = hc_dim >> 2;
    const int i_beg = (sk * n4) / split_k;
    const int i_end = ((sk + 1) * n4) / split_k;

    float acc[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) acc[t] = 0.0f;

    if (oc < hc) {
        if (inject_type == QWEN4_TYPE_F32) {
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

// Launch 2A: Deterministic Zero-Atomic Native (102..105) Split-K Sub32 w_down + fused Split-K w_inject!
// Zero-LDS at M_MAX == 1, LDS Sub32 at M_MAX == 4/8! Writes partial sums [M, split_k, hc_lr] (NO atomicAdd!).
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
        hc_splitk_inject_branch<M_MAX>(w_inject_opt, inject_type, xn, inj_part_opt, M, hc, hc_dim, sk, split_k);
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
                sum = dot_ops_sub32(w, q4[0], q4[1], make_float2(xb.d, xb.s), sum);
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
            if (t < M) sum[t] = dot_ops_sub32(w, s_xlo[t][lane8], s_xhi[t][lane8], s_xds[t][lane8], sum[t]);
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

// Launch 2B: Deterministic Zero-Atomic Exact FP32 Q8_0 Split-K w_down + fused Split-K w_inject!
template <int M_MAX>
__global__ __launch_bounds__(256)
void k_hc_ultra_down_inject_q8_0_f32(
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
        hc_splitk_inject_branch<M_MAX>(w_inject_opt, inject_type, xn, inj_part_opt, M, hc, hc_dim, sk, split_k);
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
        const auto* blks = reinterpret_cast<const block_q8_0*>(w_down + size_t(row) * rb_down);
        float sum = 0.0f;
        for (int tile = t_beg; tile < t_end; ++tile) {
            const int kb = tile * 8 + lane8;
            if (kb < n_blks_row) {
                sum += dot_q8_0_block_f32(&blks[kb], xn + kb * 32);
            }
        }
        const float v = qw8_sum(sum);
        if (lane8 == 0) {
            lo_part[size_t(sk) * hc_lr + row] = v;
        }
        return;
    }

    __shared__ alignas(8) Half2 s_x[M_MAX][128];
    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    const auto* blks = (row < hc_lr)
        ? reinterpret_cast<const block_q8_0*>(w_down + size_t(row) * rb_down)
        : nullptr;

    for (int tile = t_beg; tile < t_end; ++tile) {
        if (tid < 128) {
            const int gk = tile * 256 + tid * 2;
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const float2 xv = (gk + 1 < hc_dim)
                        ? *reinterpret_cast<const float2*>(xn + size_t(t) * hc_dim + gk)
                        : make_float2(0.0f, 0.0f);
                    s_x[t][tid] = Half2{ static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y) };
                }
            }
        }
        __syncthreads();

        const int kb = tile * 8 + lane8;
        if (blks != nullptr && kb < n_blks_row) {
            const block_q8_0* blk = &blks[kb];
            uint16_t dh;
            __builtin_memcpy(&dh, &blk->d, 2);
            const float d = fp16_to_f32(dh);
            uint32_t qs[8];
            __builtin_memcpy(qs, blk->qs, 32);
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const Half2* sx = &s_x[t][lane8 * 16];
                    float a = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t v = qs[i];
                        const Half2 h0 = Half2{
                            static_cast<_Float16>(static_cast<int32_t>(v << 24) >> 24),
                            static_cast<_Float16>(static_cast<int32_t>(v << 16) >> 24) };
                        const Half2 h1 = Half2{
                            static_cast<_Float16>(static_cast<int32_t>(v <<  8) >> 24),
                            static_cast<_Float16>(static_cast<int32_t>(v)       >> 24) };
                        a = fdot2_h2(h0, sx[i * 2 + 0], a);
                        a = fdot2_h2(h1, sx[i * 2 + 1], a);
                    }
                    sum[t] = fmaf(d, a, sum[t]);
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

// Launch 3A: Deterministic Split-K Reduce + Stream-coalesced silu(lo/4)->Q8_1 + w_up(102/103) + sigmoid*xn + 1/4 collapse + mixed_q8_1 + finish inject!
template <int UP_TYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_hc_ultra_up_collapse_native(
    const float* __restrict__ lo_part,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    qwen4_block_q8_1_t* __restrict__ mixed_q8_1,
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
        const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(v * invd))));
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

    // Stream-coalesced: waves 0..1 -> c=0, 2..3 -> c=1, 4..5 -> c=2, 6..7 -> c=3!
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
            if (t < M) gacc[t] = dot_ops_sub32(w, s_lo_xlo[t][kb], s_lo_xhi[t][kb], s_lo_ds[t][kb], gacc[t]);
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
        if (mixed_q8_1 != nullptr) {
            float amax = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
            const float dx   = amax * (1.0f / 127.0f);
            const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(val * invd))));
            const float sx   = dx * wave32_sum(static_cast<float>(qi));
            qwen4_block_q8_1_t& dst = mixed_q8_1[size_t(wave) * (n_embd >> 5) + blk];
            dst.qs[lane] = static_cast<int8_t>(qi);
            if (lane == 0) { dst.d = dx; dst.s = sx; }
        }
    }
}

// Launch 3B: Deterministic Split-K Reduce + Stream-coalesced silu(lo/4) + Q8_0 w_up + sigmoid*xn + collapse + mixed_q8_1!
// M_MAX == 1 uses exact FP32 (4.40ms, 157 GB/s); M_MAX == 4/8 uses exact FP16 fdot2 (<2e-4 err, 5 KiB LDS)!
template <int M_MAX>
__global__ __launch_bounds__(256)
void k_hc_ultra_up_collapse_q8_0_f32(
    const float* __restrict__ lo_part,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    qwen4_block_q8_1_t* __restrict__ mixed_q8_1,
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

    __shared__ float s_gate[M_MAX][4][32];

    const int c     = tid >> 6;
    const int d_loc = (tid & 63) >> 1;
    const int l2    = tid & 1;
    const int d     = blk * 32 + d_loc;
    const auto* blks = reinterpret_cast<const block_q8_0*>(w_up + size_t(c * n_embd + d) * rb_up);
    const int n_steps = hc_lr >> 6;

    if constexpr (M_MAX == 1) {
        __shared__ alignas(16) float s_lo[320];
        for (int idx = tid; idx < hc_lr; idx += 256) {
            float lv = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) {
                lv += lo_part[size_t(sk) * hc_lr + idx];
            }
            s_lo[idx] = silu_f32(lv * 0.25f);
        }
        __syncthreads();

        float gacc = 0.0f;
        for (int step = 0; step < n_steps; ++step) {
            const int kb = step * 2 + l2;
            gacc += dot_q8_0_block_f32(&blks[kb], &s_lo[kb * 32]);
        }
        const float g = gacc + __shfl_xor(gacc, 1, 2);
        if (l2 == 0) {
            s_gate[0][c][d_loc] = xn[size_t(c) * n_embd + d] * sigmoid_f32(g);
        }
        __syncthreads();
    } else {
        __shared__ alignas(8) Half2 s_lo_h2[M_MAX][160]; // 320 FP16 = 640 B/token (5 KiB @ M=8!)
        const int half_lr = hc_lr >> 1;
        const int tot_h2  = M * half_lr;
        for (int idx = tid; idx < tot_h2; idx += 256) {
            const int t  = idx / half_lr;
            const int k2 = idx % half_lr;
            float lx = 0.0f, ly = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) {
                const float2 pv = *reinterpret_cast<const float2*>(
                    lo_part + (size_t(t) * split_k + sk) * hc_lr + k2 * 2);
                lx += pv.x;
                ly += pv.y;
            }
            s_lo_h2[t][k2] = Half2{
                static_cast<_Float16>(silu_f32(lx * 0.25f)),
                static_cast<_Float16>(silu_f32(ly * 0.25f))
            };
        }
        __syncthreads();

        float gacc[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) gacc[t] = 0.0f;

        for (int step = 0; step < n_steps; ++step) {
            const int kb = step * 2 + l2;
            const block_q8_0* blk_q = &blks[kb];
            uint16_t dh;
            __builtin_memcpy(&dh, &blk_q->d, 2);
            const float dw = fp16_to_f32(dh);
            uint32_t qs[8];
            __builtin_memcpy(qs, blk_q->qs, 32);
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const Half2* sx = &s_lo_h2[t][kb * 16];
                    float a = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t v = qs[i];
                        const Half2 h0 = Half2{
                            static_cast<_Float16>(static_cast<int32_t>(v << 24) >> 24),
                            static_cast<_Float16>(static_cast<int32_t>(v << 16) >> 24) };
                        const Half2 h1 = Half2{
                            static_cast<_Float16>(static_cast<int32_t>(v <<  8) >> 24),
                            static_cast<_Float16>(static_cast<int32_t>(v)       >> 24) };
                        a = fdot2_h2(h0, sx[i * 2 + 0], a);
                        a = fdot2_h2(h1, sx[i * 2 + 1], a);
                    }
                    gacc[t] = fmaf(dw, a, gacc[t]);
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
    }

    if (wave < M) {
        const float val = 0.25f * ((s_gate[wave][0][lane] + s_gate[wave][1][lane])
                                 + (s_gate[wave][2][lane] + s_gate[wave][3][lane]));
        mixed_out[size_t(wave) * n_embd + blk * 32 + lane] = val;
        if (mixed_q8_1 != nullptr) {
            float amax = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, WAVE_SIZE));
            const float dx   = amax * (1.0f / 127.0f);
            const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(val * invd))));
            const float sx   = dx * wave32_sum(static_cast<float>(qi));
            qwen4_block_q8_1_t& dst = mixed_q8_1[size_t(wave) * (n_embd >> 5) + blk];
            dst.qs[lane] = static_cast<int8_t>(qi);
            if (lane == 0) { dst.d = dx; dst.s = sx; }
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

// In-place combine: res_hc[m, c, d] += block_out[m, d] * inject_w[m, c]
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
// 1B. Prefill (M > 8) Fused Hyper-Connection Kernels (Zero M <= 8 Impact!)
// ============================================================================

// Fused per-stream RMSNorm (all 4 streams, register-cached for n_embd==2560) + w_inject!
// Emits compact FP16 xn_f16 (20.97 MiB @ M=1024 -> fits 100% inside 32 MiB MALL!)
// Eliminates 4x redundant xn reads (8.06 GB/chunk), halves xn traffic, & skips 96 inject launches!
// grid(M), block(256)
__global__ __launch_bounds__(256)
void k_hc_grouped_rmsnorm_inject_prefill(
    const float* __restrict__ res_hc,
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

    const bool do_inj = (w_inject_opt != nullptr && inject_w_out_opt != nullptr);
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
        } else { // BF16
            const auto* wb = static_cast<const uint16_t*>(w_inject_opt);
            inj0 = fmaf(bf16_to_f32(wb[size_t(0) * hc_dim + col]), val, inj0);
            inj1 = fmaf(bf16_to_f32(wb[size_t(1) * hc_dim + col]), val, inj1);
            inj2 = fmaf(bf16_to_f32(wb[size_t(2) * hc_dim + col]), val, inj2);
            inj3 = fmaf(bf16_to_f32(wb[size_t(3) * hc_dim + col]), val, inj3);
        }
    };

    if (n_embd == 2560) {
        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const size_t mc = size_t(m) * 4 + c;
            const float* x_row = res_hc + mc * 2560;
            const float* w_row = w_norm + size_t(c) * 2560;
            _Float16* o_row    = xn_f16 + mc * 2560;

            float xv[10];
            float sq = 0.0f;
            #pragma unroll
            for (int it = 0; it < 10; ++it) {
                const float v = x_row[it * 256 + tid];
                xv[it] = v;
                sq = fmaf(v, v, sq);
            }
            sq = wave32_sum(sq);
            if (lane == 0) s_red[wave] = sq;
            __syncthreads();
            if (wave == 0) {
                float tot = (lane < 8) ? s_red[lane] : 0.0f;
                tot = wave32_sum(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 2560.0f) + eps);
            }
            __syncthreads();
            const float inv_rms = s_red[0];

            const size_t c_base = size_t(c) * 2560;
            #pragma unroll
            for (int it = 0; it < 10; ++it) {
                const int d = it * 256 + tid;
                const float val = xv[it] * inv_rms * w_row[d];
                o_row[d] = static_cast<_Float16>(val);
                if (do_inj) accum_inj(c_base + d, val);
            }
            __syncthreads();
        }
    } else {
        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const size_t mc = size_t(m) * 4 + c;
            const float* x_row = res_hc + mc * n_embd;
            const float* w_row = w_norm + size_t(c) * n_embd;
            _Float16* o_row    = xn_f16 + mc * n_embd;

            float sq = 0.0f;
            for (int d = tid; d < n_embd; d += 256) {
                const float v = x_row[d];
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

// High-Reuse Tall-K HC Down WMMA reading compact FP16 xn_f16 (BM=64, BN=64, BK=64, 8 waves = 256t)!
// N-fastest grid(5, M/64) shares 1.31 MiB of xn_f16 across all 5 N-tiles in 4 MiB L2 / 32 MiB MALL!
// Split-wave load: waves 0..3 dequant s_W[64][64] while waves 4..7 stream s_X[64][64] concurrently!
// 18.0 KiB LDS -> 3 WGs/CU = 24 waves/CU, ~60 VGPRs, 0 spills!
// grid((hc_lr + 63) / 64, (M + 63) / 64), block(256)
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
    const int tid     = threadIdx.x; // 0..255
    const int wave    = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 2;   // 0..1 -> 2 x 32 = 64 M rows
    const int wn      = wave & 3;    // 0..3 -> 4 x 16 = 64 N cols

    __shared__ alignas(16) _Float16 s_X[64][72]; //  9,216 B
    __shared__ alignas(16) _Float16 s_W[64][72]; //  9,216 B -> 18,432 B (18.0 KiB)!

    Float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_tiles_k = hc_dim >> 6;
    const int w_nr = tid >> 1;      // 0..63 (for tid < 128)
    const int w_kh = tid & 1;       // 0..1
    const int gn_ld = n0 + w_nr;
    const uint8_t* w_rp = (tid < 128 && gn_ld < hc_lr)
        ? (w_down + size_t(gn_ld) * rb_down)
        : nullptr;

    const int xt = tid - 128;       // 0..127 (for tid >= 128)
    const int x_mr = xt >> 1;       // 0..63
    const int x_kh = xt & 1;        // 0..1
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

// Fused silu(lo/4) + w_up WMMA + sigmoid(gate)*xn_f16 + 0.25 collapse directly into mixed_out!
// BM=64, BN=64, BK=64, 8 waves (2x4 -> 32x16/wave), 18.0 KiB LDS -> 3 WGs/CU = 24 waves/CU!
// Outer k0 loop (5 iters) loads s_X[64][64] ONCE for all 4 streams -> 2x fewer w_up dequants!
// grid((M+63)/64, (n_embd+63)/64), block(256)
template <int UP_TYPE>
__global__ __launch_bounds__(256, 3)
void k_hc_up_collapse_wmma_prefill(
    const float* __restrict__ lo,
    const uint8_t* __restrict__ w_up,
    const _Float16* __restrict__ xn_f16,
    float* __restrict__ mixed_out,
    int M,
    int n_embd,
    int hc_lr,
    size_t rb_up
) {
    // 2D MALL swizzle (group 4 M-tiles together for w_up reuse in L2/MALL)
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

    const int tid     = threadIdx.x; // 0..255
    const int wave    = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 2;   // 0..1 -> 2 x 32 = 64 M rows
    const int wn      = wave & 3;    // 0..3 -> 4 x 16 = 64 N cols

    __shared__ alignas(16) _Float16 s_X[64][72]; //  9,216 B
    __shared__ alignas(16) _Float16 s_W[64][72]; //  9,216 B -> 18,432 B (18.0 KiB)!

    Float8 g0_0 = {0, 0, 0, 0, 0, 0, 0, 0}, g1_0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 g0_1 = {0, 0, 0, 0, 0, 0, 0, 0}, g1_1 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 g0_2 = {0, 0, 0, 0, 0, 0, 0, 0}, g1_2 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 g0_3 = {0, 0, 0, 0, 0, 0, 0, 0}, g1_3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int w_row  = tid >> 2;       // 0..63
    const int w_q    = tid & 3;        // 0..3
    const int kb_off = w_q >> 1;       // 0..1
    const int half_t = w_q & 1;        // 0..1
    const int gd_ld  = d0 + w_row;
    const int gd     = d0 + wn * 16 + lane16;
    const int m_sub  = wm * 32;
    const int n_sub  = wn * 16;

    auto run_stream = [&](int c, int k0, Float8& g0, Float8& g1) {
        const int kb = (k0 >> 5) + kb_off;
        _Float16* wdst = &s_W[w_row][kb_off * 32 + half_t * 16];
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
                const Half16 b  = load_half16_lds(&s_W[n_sub + lane16][ko]);
                const Half16 a0 = load_half16_lds(&s_X[m_sub +  0 + lane16][ko]);
                const Half16 a1 = load_half16_lds(&s_X[m_sub + 16 + lane16][ko]);
                g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, g0);
                g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, g1);
            }
        }
        __syncthreads();
    };

    #pragma unroll 1
    for (int k0 = 0; k0 < hc_lr; k0 += 64) {
        // Load & apply silu(lo * 0.25f) ONCE into s_X[64][64] for all 4 streams!
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid;
            const int r   = idx >> 4;
            const int c4  = (idx & 15) << 2;
            const int gm  = m0 + r;
            const int gk  = k0 + c4;
            _Float16* dst = &s_X[r][c4];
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
            const int gm0 = m0 + m_sub + 2 * j + lane_hi;
            if (gm0 < M) {
                const _Float16* xp = xn_f16 + size_t(gm0) * 4 * stride_c + gd;
                float acc = static_cast<float>(xp[0 * stride_c]) * sigmoid_f32(g0_0[j]);
                acc = fmaf(static_cast<float>(xp[1 * stride_c]), sigmoid_f32(g0_1[j]), acc);
                acc = fmaf(static_cast<float>(xp[2 * stride_c]), sigmoid_f32(g0_2[j]), acc);
                acc = fmaf(static_cast<float>(xp[3 * stride_c]), sigmoid_f32(g0_3[j]), acc);
                mixed_out[size_t(gm0) * n_embd + gd] = acc * 0.25f;
            }
            const int gm1 = gm0 + 16;
            if (gm1 < M) {
                const _Float16* xp = xn_f16 + size_t(gm1) * 4 * stride_c + gd;
                float acc = static_cast<float>(xp[0 * stride_c]) * sigmoid_f32(g1_0[j]);
                acc = fmaf(static_cast<float>(xp[1 * stride_c]), sigmoid_f32(g1_1[j]), acc);
                acc = fmaf(static_cast<float>(xp[2 * stride_c]), sigmoid_f32(g1_2[j]), acc);
                acc = fmaf(static_cast<float>(xp[3 * stride_c]), sigmoid_f32(g1_3[j]), acc);
                mixed_out[size_t(gm1) * n_embd + gd] = acc * 0.25f;
            }
        }
    }
}

// Vectorized float4 in-place combine for prefill M > 8 (hc == 4, n_embd % 4 == 0)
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
// 2. Layer-1 PLE Gated Injection + Dilated Conv1D Kernels
// ============================================================================
// 1 WG per (m, c): computes grouped_rmsnorm(key), grouped_rmsnorm(hidden),
// dot/sqrt(n_embd), signed-sqrt sigmoid gate, gated = value * gate,
// and normalized = grouped_rmsnorm(gated, w_norm_conv)!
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
    const int m    = blockIdx.x;
    const int c    = blockIdx.y;
    const int tid  = threadIdx.x;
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

    // Pass 1: sum_sq(k), sum_sq(q), sum_sq(v)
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
    if (lane == 0) {
        s_k[wave] = sq_k;
        s_q[wave] = sq_q;
        s_v[wave] = sq_v;
    }
    __syncthreads();

    if (wave == 0) {
        float tk = (lane < 8) ? s_k[lane] : 0.0f;
        float tq = (lane < 8) ? s_q[lane] : 0.0f;
        float tv = (lane < 8) ? s_v[lane] : 0.0f;
        tk = wave32_sum(tk);
        tq = wave32_sum(tq);
        tv = wave32_sum(tv);
        if (lane == 0) {
            s_k[0] = rsqrtf(tk / float(n_embd) + eps);
            s_q[0] = rsqrtf(tq / float(n_embd) + eps);
            s_v[0] = tv; // raw sum(value^2) -> sum((value*gate)^2) = gate^2 * sum(value^2)!
        }
    }
    __syncthreads();

    const float inv_k = s_k[0];
    const float inv_q = s_q[0];
    const float sum_v2 = s_v[0];

    // Pass 2: dot product of normed key and normed query
    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kn = k_row[d] * inv_k * wk_row[d];
        const float qn = h_row[d] * inv_q * wq_row[d];
        dot = fmaf(kn, qn, dot);
    }
    dot = wave32_sum(dot);
    if (lane == 0) s_k[wave] = dot;
    __syncthreads();

    if (wave == 0) {
        float td = (lane < 8) ? s_k[lane] : 0.0f;
        td = wave32_sum(td);
        if (lane == 0) {
            const float s = td * rsqrtf(float(n_embd));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float gate = sigmoid_f32(sgn * mag);
            s_k[0] = gate;
            s_q[0] = rsqrtf((sum_v2 * gate * gate) / float(n_embd) + eps);
        }
    }
    __syncthreads();

    const float gate      = s_k[0];
    const float inv_gated = s_q[0];
    float* g_dst = gated_out + mc_off;
    float* n_dst = norm_out + mc_off;

    // Pass 3: write gated and grouped_rmsnorm(gated, w_norm_conv)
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

// Causal dilated depthwise Conv1D (kern, dilation, hist=(kern-1)*dilation) + SiLU + residual add!
// Computes out_hc[t, ch] = hidden[t, ch] + gated[t, ch] + silu(conv(padded)[t, ch]).
// grid(ceil(hc_dim/256), ceil(M/64)), block(256)
__global__ __launch_bounds__(256)
void k_ple_dilated_conv_add(
    const float* __restrict__ hidden,    // [M, hc_dim]
    const float* __restrict__ gated,     // [M, hc_dim]
    const float* __restrict__ norm_in,   // [M, hc_dim]
    const void* __restrict__ w_conv1d,   // [hc_dim, kern]
    int conv_w_type,
    const float* __restrict__ conv_hist, // [hist, hc_dim] (read-only here)
    float* __restrict__ out_hc,          // [M, hc_dim] (may alias hidden!)
    int M,
    int hc_dim,
    int kern,
    int dilation,
    int hist
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= hc_dim) return;

    const int t0 = blockIdx.y * 64;
    const int t_end = min(M, t0 + 64);

    float w[8]; // kern <= 8 (4 for qwen4exp)
    for (int k = 0; k < kern; ++k) {
        w[k] = load_conv_w_elem(w_conv1d, conv_w_type, size_t(ch) * kern + k);
    }

    for (int t = t0; t < t_end; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            // tap k reads position t - (kern - 1 - k) * dilation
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

// Shifts conv_hist[hist_len, hc_dim] by L rows from norm_in[0..L-1, hc_dim]
__global__ __launch_bounds__(256)
void k_ple_conv_hist_update(
    float* __restrict__ conv_hist,
    const float* __restrict__ norm_in,
    int hc_dim,
    int hist_len,
    int L
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= hc_dim) return;

    // Buffer new hist in registers (hist_len <= 16; 9 for qwen4exp) so in-place shift is race-free
    float nh[16];
    for (int i = 0; i < hist_len; ++i) {
        // New row i corresponds to padded[L + i] where padded = [old_hist (0..hist_len-1), norm_in (0..L-1)]
        const int src = L + i;
        nh[i] = (src < hist_len)
            ? conv_hist[size_t(src) * hc_dim + ch]
            : norm_in[size_t(src - hist_len) * hc_dim + ch];
    }
    for (int i = 0; i < hist_len; ++i) {
        conv_hist[size_t(i) * hc_dim + ch] = nh[i];
    }
}

// Fused batched B=1..8 Layer-1 PLE dilated Conv1D + SiLU + residual + in-place per-slot hist shift!
// grid((hc_dim + 255) / 256, B), block(256)
__global__ __launch_bounds__(256)
void k_ple_dilated_conv_add_update_batched(
    const float* __restrict__ hidden,        // [B, hc_dim]
    const float* __restrict__ gated,         // [B, hc_dim]
    const float* __restrict__ norm_in,       // [B, hc_dim]
    const void* __restrict__ w_conv1d,       // [hc_dim, kern]
    int conv_w_type,
    float* __restrict__ conv_hist_pool,      // [max_slots, hist, hc_dim]
    size_t hist_slot_stride_floats,
    const int32_t* __restrict__ d_slot_ids,  // [B]
    float* __restrict__ out_hc,              // [B, hc_dim] (may alias hidden!)
    int B,
    int hc_dim,
    int kern,
    int dilation,
    int hist,
    int update_hist
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int b  = blockIdx.y;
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
// 3. 36L Gated DeltaNet Kernels (16K/48V/D=128, conv=4, SIGMOID gate!, F32 & FP16 S)
// ============================================================================
__global__ __launch_bounds__(256)
void k_dn_conv1d_small(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    int conv_dim,
    int T,
    int update_hist
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= conv_dim) return;

    const float4 w = *reinterpret_cast<const float4*>(&conv_w[size_t(c) * 4]);
    float h0 = conv_hist[size_t(0) * conv_dim + c];
    float h1 = conv_hist[size_t(1) * conv_dim + c];
    float h2 = conv_hist[size_t(2) * conv_dim + c];

    for (int t = 0; t < T; ++t) {
        const float x = qkv_mixed[size_t(t) * conv_dim + c];
        float acc = h0 * w.x;
        acc = fmaf(h1, w.y, acc);
        acc = fmaf(h2, w.z, acc);
        acc = fmaf(x,  w.w, acc);
        conv_out[size_t(t) * conv_dim + c] = silu_f32(acc);
        h0 = h1; h1 = h2; h2 = x;
    }

    if (update_hist) {
        conv_hist[size_t(0) * conv_dim + c] = h0;
        conv_hist[size_t(1) * conv_dim + c] = h1;
        conv_hist[size_t(2) * conv_dim + c] = h2;
    }
}

__global__ __launch_bounds__(256)
void k_dn_conv1d_prefill_tiled(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    int conv_dim,
    int T
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= conv_dim) return;

    const int t0 = blockIdx.y * 64;
    const int t_end = min(T, t0 + 64);

    const float4 w = *reinterpret_cast<const float4*>(&conv_w[size_t(c) * 4]);
    float h0 = (t0 >= 3) ? qkv_mixed[size_t(t0 - 3) * conv_dim + c] : conv_hist[size_t(t0 + 0) * conv_dim + c];
    float h1 = (t0 >= 2) ? qkv_mixed[size_t(t0 - 2) * conv_dim + c] : conv_hist[size_t(t0 + 1) * conv_dim + c];
    float h2 = (t0 >= 1) ? qkv_mixed[size_t(t0 - 1) * conv_dim + c] : conv_hist[size_t(t0 + 2) * conv_dim + c];

    for (int t = t0; t < t_end; ++t) {
        const float x = qkv_mixed[size_t(t) * conv_dim + c];
        float acc = h0 * w.x;
        acc = fmaf(h1, w.y, acc);
        acc = fmaf(h2, w.z, acc);
        acc = fmaf(x,  w.w, acc);
        conv_out[size_t(t) * conv_dim + c] = silu_f32(acc);
        h0 = h1; h1 = h2; h2 = x;
    }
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
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int layer = blockIdx.y;
    if (c >= conv_dim) return;

    float* hist      = conv_hist_all + size_t(layer) * hist_layer_stride;
    const float* qkv = qkv_mixed_all + size_t(layer) * qkv_layer_stride;

    float nh0, nh1, nh2;
    if (L >= 3) {
        nh0 = qkv[size_t(L - 3) * conv_dim + c];
        nh1 = qkv[size_t(L - 2) * conv_dim + c];
        nh2 = qkv[size_t(L - 1) * conv_dim + c];
    } else if (L == 2) {
        nh0 = hist[size_t(2) * conv_dim + c];
        nh1 = qkv[size_t(0) * conv_dim + c];
        nh2 = qkv[size_t(1) * conv_dim + c];
    } else {
        nh0 = hist[size_t(1) * conv_dim + c];
        nh1 = hist[size_t(2) * conv_dim + c];
        nh2 = qkv[size_t(0) * conv_dim + c];
    }
    hist[size_t(0) * conv_dim + c] = nh0;
    hist[size_t(1) * conv_dim + c] = nh1;
    hist[size_t(2) * conv_dim + c] = nh2;
}

// Batched B=1..8 36L Gated DeltaNet Conv1D + SiLU (1 independent token per seq, per-slot hist!)
// grid((conv_dim + 255) / 256, B), block(256)
__global__ __launch_bounds__(256)
void k_dn_conv1d_batched(
    const float* __restrict__ qkv_mixed,     // [B, conv_dim]
    const float* __restrict__ conv_w,        // [conv_dim, 4]
    float* __restrict__ conv_hist_pool,      // [max_slots, 36, 3, conv_dim]
    size_t hist_slot_stride_floats,
    size_t hist_layer_off_floats,
    const int32_t* __restrict__ d_slot_ids,  // [B]
    float* __restrict__ conv_out,            // [B, conv_dim]
    int conv_dim,
    int B,
    int update_hist
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || c >= conv_dim) return;

    const int slot = d_slot_ids[b];
    float* conv_hist = conv_hist_pool + size_t(slot) * hist_slot_stride_floats + hist_layer_off_floats;

    const float4 w = *reinterpret_cast<const float4*>(&conv_w[size_t(c) * 4]);
    const float h0 = conv_hist[size_t(0) * conv_dim + c];
    const float h1 = conv_hist[size_t(1) * conv_dim + c];
    const float h2 = conv_hist[size_t(2) * conv_dim + c];
    const float x  = qkv_mixed[size_t(b) * conv_dim + c];

    float acc = h0 * w.x;
    acc = fmaf(h1, w.y, acc);
    acc = fmaf(h2, w.z, acc);
    acc = fmaf(x,  w.w, acc);
    conv_out[size_t(b) * conv_dim + c] = silu_f32(acc);

    if (update_hist) {
        conv_hist[size_t(0) * conv_dim + c] = h1;
        conv_hist[size_t(1) * conv_dim + c] = h2;
        conv_hist[size_t(2) * conv_dim + c] = x;
    }
}

// Coalesced 128-thread load/store of S[vh, 0..127, col_block..col_block+15] for FP32 or FP16 storage
template <bool STATE_F16>
__device__ __forceinline__ void dn_load_state_tile(
    const void* __restrict__ state_vh_raw,
    int col_block,
    float s_stage[128][17],
    float s_reg[16]
) {
    const int tid   = threadIdx.x;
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
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
            s_stage[r][c4 + 0] = fp16_to_f32(h[0]);
            s_stage[r][c4 + 1] = fp16_to_f32(h[1]);
            s_stage[r][c4 + 2] = fp16_to_f32(h[2]);
            s_stage[r][c4 + 3] = fp16_to_f32(h[3]);
        }
    }
    __syncthreads();

    const int local_col = wave * 4 + v_sub;
    const int r_base    = k_sub * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_reg[i] = s_stage[r_base + i][local_col];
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
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;

    const int local_col = wave * 4 + v_sub;
    const int r_base    = k_sub * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_stage[r_base + i][local_col] = s_reg[i];
    }
    __syncthreads();

    if constexpr (!STATE_F16) {
        auto* st = static_cast<float*>(state_vh_raw);
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx4 = iter * 128 + tid;
            const int r    = idx4 >> 2;
            const int c4   = (idx4 & 3) * 4;
            float4 v = make_float4(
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

// Column-parallel register-held FP32 recurrence (serial/linear-chain decode & small T)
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
    const int vh        = blockIdx.x;
    const int kh        = vh % DN_K_HEADS;
    const int col_block = blockIdx.y * 16;

    const int tid   = threadIdx.x;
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

                float q_sq = fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
                float k_sq = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
                q_sq = wave32_sum(q_sq);
                k_sq = wave32_sum(k_sq);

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

// Batched B=1..8 36L Gated DeltaNet S-matrix recurrence (1 independent token per seq, per-slot S!)
// grid(48 v_heads, 8 col_blocks, B), block(128)
template <bool STATE_F16, bool UPDATE_STATE>
__global__ __launch_bounds__(128, 4)
void k_dn_recurrence_batched(
    const float* __restrict__ conv_out,      // [B, 10240]
    const float* __restrict__ alpha_raw,     // [B, 48]
    const float* __restrict__ beta_raw,      // [B, 48]
    const float* __restrict__ ssm_dt_bias,   // [48]
    const float* __restrict__ ssm_a,         // [48]
    void* __restrict__ state_pool,           // [max_slots, 36, 48, 128, 128]
    size_t state_slot_stride_bytes,
    size_t state_layer_off_bytes,
    const int32_t* __restrict__ d_slot_ids,  // [B]
    float* __restrict__ o_out,               // [B, 6144]
    int B,
    float eps
) {
    const int vh        = blockIdx.x;
    const int col_block = blockIdx.y * 16;
    const int b         = blockIdx.z;
    if (b >= B) return;

    const int kh    = vh % DN_K_HEADS;
    const int tid   = threadIdx.x;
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
        const float* qkv_t = conv_out + size_t(b) * DN_QKV_DIM;
        const float4 q4 = *reinterpret_cast<const float4*>(&qkv_t[kh * 128 + lane * 4]);
        const float4 k4 = *reinterpret_cast<const float4*>(&qkv_t[2048 + kh * 128 + lane * 4]);

        float q_sq = fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
        float k_sq = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
        q_sq = wave32_sum(q_sq);
        k_sq = wave32_sum(k_sq);

        const float q_scale = rsqrtf(fmaxf(q_sq, eps_sq)) * DN_INV_SQRT_D;
        const float k_scale = rsqrtf(fmaxf(k_sq, eps_sq));

        *reinterpret_cast<float4*>(&smem.qk.q[lane * 4]) =
            make_float4(q4.x * q_scale, q4.y * q_scale, q4.z * q_scale, q4.w * q_scale);
        *reinterpret_cast<float4*>(&smem.qk.k[lane * 4]) =
            make_float4(k4.x * k_scale, k4.y * k_scale, k4.z * k_scale, k4.w * k_scale);

        if (lane < 16) {
            s_v[lane] = qkv_t[4096 + vh * 128 + col_block + lane];
        }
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

// In-place SSM RMSNorm + SIGMOID(z_gate) epilogue (qwen4exp.cpp:408 — SIGMOID, NOT SiLU!)
__global__ __launch_bounds__(128)
void k_dn_ssm_norm_sigmoid_inplace(
    float* __restrict__ core_io,
    const float* __restrict__ z_gate,
    const float* __restrict__ ssm_norm_w,
    int T,
    float eps
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vh   = blockIdx.x;
    const int t    = blockIdx.y * 4 + wave;
    if (vh >= DN_V_HEADS || t >= T) return;

    const size_t base = size_t(t) * DN_VAL_DIM + size_t(vh) * DN_HEAD_DIM + size_t(lane) * 4;
    const float4 o4 = *reinterpret_cast<const float4*>(&core_io[base]);
    const float4 w4 = *reinterpret_cast<const float4*>(&ssm_norm_w[lane * 4]);
    const float4 z4 = *reinterpret_cast<const float4*>(&z_gate[base]);

    float sq = fmaf(o4.x, o4.x, fmaf(o4.y, o4.y, fmaf(o4.z, o4.z, o4.w * o4.w)));
    sq = wave32_sum(sq);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float4 out4;
    out4.x = (o4.x * inv_rms * w4.x) * sigmoid_f32(z4.x);
    out4.y = (o4.y * inv_rms * w4.y) * sigmoid_f32(z4.y);
    out4.z = (o4.z * inv_rms * w4.z) * sigmoid_f32(z4.z);
    out4.w = (o4.w * inv_rms * w4.w) * sigmoid_f32(z4.w);
    *reinterpret_cast<float4*>(&core_io[base]) = out4;
}

// Helpers for Chunk-16 WY/UT WMMA DeltaNet Prefill (0 spills, exact FP32 blocked inverse)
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
        const int c = lane & 7;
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
    const int kh = blockIdx.x / 3;
    const int vh = kh + (blockIdx.x % 3) * DN_K_HEADS;

    const int tid     = threadIdx.x;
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
        alignas(16) float part[4][16][16];
        alignas(16) _Float16 part_f16[8][16][16];
        struct {
            alignas(16) _Float16 T16[16][24];
            alignas(16) float A[16][17];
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
        #define DN4_LOAD_F32(SREG) do { \
            for (int j = 0; j < 8; ++j) (SREG)[j] = st_in[st_row_off + j * 256]; \
            st_in += 2048; \
            __builtin_amdgcn_sched_barrier(0); \
        } while (0)
        DN4_LOAD_F32(S0); DN4_LOAD_F32(S1); DN4_LOAD_F32(S2); DN4_LOAD_F32(S3);
        DN4_LOAD_F32(S4); DN4_LOAD_F32(S5); DN4_LOAD_F32(S6); DN4_LOAD_F32(S7);
        #undef DN4_LOAD_F32
    } else {
        const _Float16* st_in = static_cast<const _Float16*>(state_raw) + size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM);
        #define DN4_LOAD_F16(SREG) do { \
            for (int j = 0; j < 8; ++j) (SREG)[j] = static_cast<float>(st_in[st_row_off + j * 256]); \
            st_in += 2048; \
            __builtin_amdgcn_sched_barrier(0); \
        } while (0)
        DN4_LOAD_F16(S0); DN4_LOAD_F16(S1); DN4_LOAD_F16(S2); DN4_LOAD_F16(S3);
        DN4_LOAD_F16(S4); DN4_LOAD_F16(S5); DN4_LOAD_F16(S6); DN4_LOAD_F16(S7);
        #undef DN4_LOAD_F16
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
            float4 v4_0 = {0, 0, 0, 0}, v4_1 = {0, 0, 0, 0};
            if (t_loc0 < nc) {
                const float* qkv0 = conv_out + size_t(t0 + t_loc0) * DN_QKV_DIM;
                k4_0 = *reinterpret_cast<const float4*>(&qkv0[2048 + kh * 128 + lane * 4]);
                v4_0 = *reinterpret_cast<const float4*>(&qkv0[4096 + vh * 128 + lane * 4]);
            }
            if (t_loc1 < nc) {
                const float* qkv1 = conv_out + size_t(t0 + t_loc1) * DN_QKV_DIM;
                k4_1 = *reinterpret_cast<const float4*>(&qkv1[2048 + kh * 128 + lane * 4]);
                v4_1 = *reinterpret_cast<const float4*>(&qkv1[4096 + vh * 128 + lane * 4]);
            }

            if (wave == 0 && lane < 16) {
                float g = 0.0f, b = 0.0f;
                if (lane < nc) {
                    const int t = t0 + lane;
                    const float ai = alpha_raw[size_t(t) * DN_V_HEADS + vh] + dt_b;
                    const float sp = (ai > 20.0f) ? ai : log1pf(expf(ai));
                    g = a_val * sp;
                    b = sigmoid_f32(beta_raw[size_t(t) * DN_V_HEADS + vh]);
                }
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const float prev = __shfl_up(g, off, WAVE_SIZE);
                    if (lane >= off) g += prev;
                }
                s_G[lane] = g;
                const float eg = expf(g);
                const bool safe_exp = (g > -60.0f && g < 60.0f);
                s_expG[lane]  = eg;
                s_invG[lane]  = safe_exp ? (1.0f / eg) : 0.0f;
                s_beta[lane]  = b;
                s_scale[lane] = b * eg;
                int bad = (lane < nc && !safe_exp) ? 1 : 0;
                bad |= __shfl_xor(bad, 8, WAVE_SIZE);
                bad |= __shfl_xor(bad, 4, WAVE_SIZE);
                bad |= __shfl_xor(bad, 2, WAVE_SIZE);
                bad |= __shfl_xor(bad, 1, WAVE_SIZE);
                if (lane == nc - 1) {
                    s_G_end    = g;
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
            *reinterpret_cast<float4*>(&u2.V[t_loc0][lane * 4]) = v4_0;

            if (t_loc1 < nc) {
                const float ks1 = rsqrtf(fmaxf(wave32_sum(k4_1.x*k4_1.x + k4_1.y*k4_1.y + k4_1.z*k4_1.z + k4_1.w*k4_1.w), eps_sq));
                s_K[t_loc1][c_swz1 + 0] = static_cast<_Float16>(k4_1.x * ks1);
                s_K[t_loc1][c_swz1 + 1] = static_cast<_Float16>(k4_1.y * ks1);
                s_K[t_loc1][c_swz1 + 2] = static_cast<_Float16>(k4_1.z * ks1);
                s_K[t_loc1][c_swz1 + 3] = static_cast<_Float16>(k4_1.w * ks1);
            } else {
                *reinterpret_cast<uint64_t*>(&s_K[t_loc1][c_swz1]) = 0ULL;
            }
            *reinterpret_cast<float4*>(&u2.V[t_loc1][lane * 4]) = v4_1;
        }
        __syncthreads();

        if (wave < 4) {
            Float8 kk = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 1
            for (int dt = 0; dt < 2; ++dt) {
                const Half16 ka = load_half16_lds(&s_K[lane16][((wave * 2 + dt) ^ (lane16 & 7)) * 16]);
                kk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, ka, kk);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) u1.part[wave][2 * j + lane_hi][lane16] = kk[j];
        }
        __syncthreads();

        if (wave == 0) {
            const int fast    = s_fast_exp;
            const float invGs = s_invG[lane16];
            const float Gs    = s_G[lane16];
            Float8 a_reg;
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
            #define DN4_WS(KT, SREG) do { \
                ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32( \
                    load_half16_lds(&s_QW[lane16][((KT) ^ (lane16 & 7)) * 16]), \
                    sreg_to_wmma_bfrag(SREG, lane_hi), ws); \
                __builtin_amdgcn_sched_barrier(0); \
            } while (0)
            DN4_WS(0, S0); DN4_WS(1, S1); DN4_WS(2, S2); DN4_WS(3, S3);
            DN4_WS(4, S4); DN4_WS(5, S5); DN4_WS(6, S6); DN4_WS(7, S7);
            #undef DN4_WS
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
            #define DN4_QS(KT, SREG) do { \
                qs_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32( \
                    load_half16_lds(&s_QW[lane16][((KT) ^ (lane16 & 7)) * 16]), \
                    sreg_to_wmma_bfrag(SREG, lane_hi), qs_acc); \
                __builtin_amdgcn_sched_barrier(0); \
            } while (0)
            DN4_QS(0, S0); DN4_QS(1, S1); DN4_QS(2, S2); DN4_QS(3, S3);
            DN4_QS(4, S4); DN4_QS(5, S5); DN4_QS(6, S6); DN4_QS(7, S7);
            #undef DN4_QS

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
                        // CRITICAL qwen4exp.cpp:408 difference: SIGMOID output gate, NOT SiLU!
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
            #define DN4_UPD(SREG, KT) do { \
                (SREG) *= decay_end; \
                (SREG) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_scaled_k_col(s_K, s_scale, KT, lane16), vn, (SREG)); \
                __builtin_amdgcn_sched_barrier(0); \
            } while (0)
            DN4_UPD(S0, 0); DN4_UPD(S1, 1); DN4_UPD(S2, 2); DN4_UPD(S3, 3);
            DN4_UPD(S4, 4); DN4_UPD(S5, 5); DN4_UPD(S6, 6); DN4_UPD(S7, 7);
            #undef DN4_UPD
        }
        __syncthreads();
    }

    if constexpr (!STATE_F16) {
        float* st_out = static_cast<float*>(state_raw) + size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM);
        asm volatile("" : "+s"(st_out));
        #define DN4_STORE_F32(SREG) do { \
            for (int j = 0; j < 8; ++j) st_out[st_row_off + j * 256] = (SREG)[j]; \
            st_out += 2048; \
            __builtin_amdgcn_sched_barrier(0); \
        } while (0)
        DN4_STORE_F32(S0); DN4_STORE_F32(S1); DN4_STORE_F32(S2); DN4_STORE_F32(S3);
        DN4_STORE_F32(S4); DN4_STORE_F32(S5); DN4_STORE_F32(S6); DN4_STORE_F32(S7);
        #undef DN4_STORE_F32
    } else {
        _Float16* st_out = static_cast<_Float16*>(state_raw) + size_t(vh) * (DN_HEAD_DIM * DN_HEAD_DIM);
        asm volatile("" : "+s"(st_out));
        #define DN4_STORE_F16(SREG) do { \
            for (int j = 0; j < 8; ++j) st_out[st_row_off + j * 256] = static_cast<_Float16>((SREG)[j]); \
            st_out += 2048; \
            __builtin_amdgcn_sched_barrier(0); \
        } while (0)
        DN4_STORE_F16(S0); DN4_STORE_F16(S1); DN4_STORE_F16(S2); DN4_STORE_F16(S3);
        DN4_STORE_F16(S4); DN4_STORE_F16(S5); DN4_STORE_F16(S6); DN4_STORE_F16(S7);
        #undef DN4_STORE_F16
    }
}

// Batched linear-chain S-state replay commit across all 36 layers: grid(48, 8, n_layers), block(128)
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
    const int vh        = blockIdx.x;
    const int col_block = blockIdx.y * 16;
    const int layer     = blockIdx.z;
    const int kh        = vh % DN_K_HEADS;

    const int tid   = threadIdx.x;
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
            float k_sq = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
            k_sq = wave32_sum(k_sq);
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
        #pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            const float4 kv = k_ptr4[c4];
            const int i = c4 * 4;
            s[i + 0] = fmaf(kv.x, delta, s[i + 0]);
            s[i + 1] = fmaf(kv.y, delta, s[i + 1]);
            s[i + 2] = fmaf(kv.z, delta, s[i + 2]);
            s[i + 3] = fmaf(kv.w, delta, s[i + 3]);
        }
        __syncthreads();
    }

    dn_store_state_tile<STATE_F16>(state_vh, col_block, smem.stage, s);
}

// ============================================================================
// 4. 12L QSA Lightning Indexer (4x Pooled-Block Cache) + Sparse Top-2051 GQA
// ============================================================================

// Unified Paged KV (page_size = 64 -> 16 pooled indexer blocks / page), 64-bit safe!
__device__ __forceinline__ size_t qwen4_paged_kv_slot(
    const int32_t* __restrict__ bt,
    int logical_pos
) {
    return (size_t(bt[logical_pos >> 6]) << 6) + size_t(logical_pos & 63);
}

__device__ __forceinline__ size_t qwen4_paged_idx_blk(
    const int32_t* __restrict__ bt,
    int logical_blk
) {
    return (size_t(bt[logical_blk >> 4]) << 4) + size_t(logical_blk & 15);
}

// Main QSA Q/Gate/K/V prep & cache write (24 Q, 2 KV, D=256, IMRoPE n_rot=64 [11,11,10,0], 1e7)
// grid(M, 26), block(256)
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
    const int tok = blockIdx.x;
    const int h   = blockIdx.y; // 0..23 -> Q+Gate, 24..25 -> K+V
    const int tid = threadIdx.x;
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
            const float p = (!IS_BATCHED && pos_4d != nullptr)
                ? float(pos_4d[tok * 4 + sec])
                : ((sec < 3) ? float(q_pos) : 0.0f);
            const float theta = p * powf(1e7f, -(float(2 * tid) * (1.0f / 64.0f)));
            float s, c;
            sincosf(theta, &s, &c);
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
            const float p = (!IS_BATCHED && pos_4d != nullptr)
                ? float(pos_4d[tok * 4 + sec])
                : ((sec < 3) ? float(q_pos) : 0.0f);
            const float theta = p * powf(1e7f, -(float(2 * tid) * (1.0f / 64.0f)));
            float s, c;
            sincosf(theta, &s, &c);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid]            = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();

        const int32_t* bt = IS_PAGED
            ? (IS_BATCHED ? (d_block_tables_opt + size_t(tok) * max_pages_per_seq) : d_block_tables_opt)
            : nullptr;
        const size_t slot = IS_PAGED ? qwen4_paged_kv_slot(bt, q_pos) : size_t(q_pos);
        const float k_val = s_head[tid];
        const float v_val = v_in[src_base + tid];

        if constexpr (KV_TYPE == QWEN4_KV_F16) {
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
                kc[blk_idx].d = fp32_to_fp16(kd);
                vc[blk_idx].d = fp32_to_fp16(vd);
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
    const int tok = blockIdx.x;
    const int h   = blockIdx.y; // 0..3
    const int tid = threadIdx.x; // 0..127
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
        const float p = (!IS_BATCHED && pos_4d != nullptr)
            ? float(pos_4d[tok * 4 + sec])
            : ((sec < 3) ? float(q_pos) : 0.0f);
        const float theta = p * powf(1e7f, -(float(2 * tid) * (1.0f / 64.0f)));
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = s_q[tid];
        const float x1 = s_q[tid + half_rot];
        s_q[tid]            = x0 * c - x1 * s;
        s_q[tid + half_rot] = x0 * s + x1 * c;
    }
    __syncthreads();
    q_idx_rot_out[base + tid] = s_q[tid];
}

// Emits newly completed 4-token pooled Indexer K blocks:
//   mean(4 raw keys) -> RMSNorm(idx_k_norm_w) -> IMRoPE at pos 4*b -> F16 or Q8_0 cache!
// Single-seq: grid(n_new_blocks), block(128). Batched: grid(B), block(128).
template <int IDX_KV_TYPE, bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(128)
void k_qsa_idx_pool_blocks(
    const float* __restrict__ k_idx_tail,    // single: [3, 128]; batched: tail_pool
    const float* __restrict__ k_idx_raw_in,  // [M, 128] FP32
    const float* __restrict__ idx_k_norm_w,  // [128] FP32
    void* __restrict__ k_idx_pooled_cache,   // [max_blocks, 128] F16 or Q8_0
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
    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int wave = tid >> 5;
    constexpr int half_rot = 32;

    int b = 0;
    float sum = 0.0f;
    const int32_t* bt = d_block_tables_opt;

    if constexpr (IS_BATCHED) {
        const int seq   = blockIdx.x;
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
            if (((base_pos + 1) & 3) != 0) return;
            b = base_pos >> 2;
        } else {
            b = first_blk + blockIdx.x;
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

    const float mean_v = sum * 0.25f;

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

    // Block b uses position 4 * b for all 4 mrope sections (exact match to llama-memory-hybrid-idx.cpp:374!)
    if (tid < half_rot) {
        const int sec = select_imrope_axis(tid);
        const float p = (sec < 3) ? float(b * 4) : 0.0f;
        const float theta = p * powf(1e7f, -(float(2 * tid) * (1.0f / 64.0f)));
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = s_k[tid];
        const float x1 = s_k[tid + half_rot];
        s_k[tid]            = x0 * c - x1 * s;
        s_k[tid + half_rot] = x0 * s + x1 * c;
    }
    __syncthreads();

    const size_t phys_blk = IS_PAGED ? qwen4_paged_idx_blk(bt, b) : size_t(b);
    const float val = s_k[tid];
    if constexpr (IDX_KV_TYPE == QWEN4_KV_F16) {
        auto* dst = static_cast<uint16_t*>(k_idx_pooled_cache);
        dst[phys_blk * QSA_IDX_DIM + tid] = fp32_to_fp16(val);
    } else {
        auto* dst = static_cast<block_q8_0*>(k_idx_pooled_cache);
        const size_t blk_idx = phys_blk * 4 + wave;
        const float amax = wave32_max(fabsf(val));
        const float d    = amax * (1.0f / 127.0f);
        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        dst[blk_idx].qs[lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(val * inv))));
        if (lane == 0) dst[blk_idx].d = fp32_to_fp16(d);
    }
}

// Updates k_idx_tail [3, 128] with trailing (base_pos + L) % 4 raw keys (race-free single WG!)
__global__ __launch_bounds__(128)
void k_qsa_idx_update_tail(
    float* __restrict__ k_idx_tail,
    const float* __restrict__ k_idx_raw_in,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    int L
) {
    const int base_pos = (d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val;
    const int tid      = threadIdx.x; // 0..127
    const int new_end  = base_pos + L;
    const int tail_cnt = new_end & 3;
    const int tail_pos = new_end - tail_cnt; // multiple of 4
    for (int j = 0; j < tail_cnt; ++j) {
        const int pos = tail_pos + j;
        if (pos >= base_pos) {
            k_idx_tail[size_t(j) * QSA_IDX_DIM + tid] = k_idx_raw_in[size_t(pos - base_pos) * QSA_IDX_DIM + tid];
        }
        // If pos < base_pos, slot j in k_idx_tail already holds that exact raw key!
    }
}

// Batched B=1..8 per-slot partial tail update (1 independent token per seq): grid(B), block(128)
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
    const int seq = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    if (seq >= B) return;

    const int q_pos = d_pos[seq];
    const int tail_slot = q_pos & 3;
    if (tail_slot < 3) {
        const int slot = d_slot_ids[seq];
        float* seq_tail = k_idx_tail_pool + size_t(slot) * tail_slot_stride_floats + tail_layer_off_floats;
        seq_tail[size_t(tail_slot) * QSA_IDX_DIM + tid] = k_idx_raw_in[size_t(seq) * QSA_IDX_DIM + tid];
    }
}

// Indexer scoring: persistent WG grid loads s_q ONCE and streams all pooled K blocks at ~200 GB/s!
// grid(min(160, ceil(max_blocks / 8)), ceil(M / M_TILE)), block(256) = 8 waves
template <int IDX_KV_TYPE, int M_TILE, bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(256)
void k_qsa_idx_score(
    const float* __restrict__ q_idx_rot,
    const void* __restrict__ k_idx_pooled_cache,
    float* __restrict__ scores, // [M, score_row_stride]
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    int max_blocks_val,         // linear/paged single-seq: max_blocks; batched: score_row_stride!
    int top_k_blocks,
    const int32_t* __restrict__ d_block_tables_opt = nullptr,
    int max_pages_per_seq = 0
) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0   = blockIdx.y * M_TILE;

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
        max_blocks = (d_pos_opt != nullptr) ? ((base_pos + 1) >> 2) : max_blocks_val;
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

    // Keep M_TILE==1 Q in registers (16 VGPRs!) for ZERO LDS reads during persistent block loop!
    float4 q_reg[QSA_IDX_HEADS];
    if constexpr (M_TILE == 1) {
        #pragma unroll
        for (int h = 0; h < QSA_IDX_HEADS; ++h) {
            q_reg[h] = *reinterpret_cast<const float4*>(&s_q[0][h][lane * 4]);
        }
    }

    const int stride = gridDim.x * 8;
    for (int b = blockIdx.x * 8 + wave; b < max_blocks; b += stride) {
        const size_t pb = IS_PAGED ? qwen4_paged_idx_blk(bt, b) : size_t(b);
        float4 k4;
        if constexpr (IDX_KV_TYPE == QWEN4_KV_F16) {
            const auto* kp = static_cast<const uint16_t*>(k_idx_pooled_cache) + pb * QSA_IDX_DIM + lane * 4;
            const uint64_t raw = *reinterpret_cast<const uint64_t*>(kp);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
            k4 = make_float4(fp16_to_f32(h[0]), fp16_to_f32(h[1]), fp16_to_f32(h[2]), fp16_to_f32(h[3]));
        } else {
            const auto* kb = static_cast<const block_q8_0*>(k_idx_pooled_cache) + pb * 4 + (lane >> 3);
            const int sub = (lane & 7) * 4;
            const float d = fp16_to_f32(kb->d);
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
                if (lane == 0) scores[size_t(m0) * score_row_stride + b] = sc;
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
                        if (lane == 0) scores[size_t(gm) * score_row_stride + b] = sc;
                    }
                }
            }
        }
    }
}

// Fast 64x64 FP16 WMMA Indexer Scoring for Prefill (M > 8):
// Loads k_idx_pooled[64, 128] ONCE into LDS and shares across all 64 query tokens & 4 heads!
// 16x less DRAM traffic & ~14x higher throughput than scalar k_qsa_idx_score at 250K ctx!
// grid((max_blocks+63)/64, (M+63)/64), block(256) = 8 waves (4x2 -> 16x32/wave), 22.0 KiB LDS
template <int IDX_KV_TYPE, bool IS_PAGED = false>
__global__ __launch_bounds__(256, 2)
void k_qsa_idx_score_wmma(
    const float* __restrict__ q_idx_rot,         // [M, 4, 128]
    const void* __restrict__ k_idx_pooled_cache, // [max_blocks, 128] F16 or Q8_0
    float* __restrict__ scores,                  // [M, max_blocks]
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

    const int tid     = threadIdx.x; // 0..255
    const int wave    = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 1;   // 0..3 -> 4 x 16 = 64 M rows
    const int wn      = wave & 1;    // 0..1 -> 2 x 32 = 64 B cols

    __shared__ alignas(16) _Float16 s_K[64][136]; // 17,408 B
    __shared__ alignas(16) _Float16 s_Q[64][40];  //  5,120 B -> 22,528 B total!

    // 1. Load 64 x 128 pooled K blocks into s_K ONCE for all 4 indexer heads!
    if constexpr (IDX_KV_TYPE == QWEN4_KV_F16) {
        const auto* kf = static_cast<const _Float16*>(k_idx_pooled_cache);
        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid; // 0..1023 -> 64 rows x 16 Half8
            const int r   = idx >> 4;
            const int c8  = (idx & 15) * 8;
            const int gb  = b0 + r;
            Half8 kv = {0, 0, 0, 0, 0, 0, 0, 0};
            if (gb < max_blocks) {
                const size_t pb = IS_PAGED ? qwen4_paged_idx_blk(d_block_table_opt, gb) : size_t(gb);
                kv = *reinterpret_cast<const Half8*>(kf + pb * QSA_IDX_DIM + c8);
            }
            *reinterpret_cast<Half8*>(&s_K[r][c8]) = kv;
        }
    } else {
        const auto* kq = static_cast<const block_q8_0*>(k_idx_pooled_cache);
        const int r   = tid >> 2; // 0..63
        const int blk = tid & 3;  // 0..3 -> 256 blocks total, 1 block/thread!
        const int gb  = b0 + r;
        if (gb < max_blocks) {
            const size_t pb = IS_PAGED ? qwen4_paged_idx_blk(d_block_table_opt, gb) : size_t(gb);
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
            // 64 x 32 floats = 512 float4 -> 2 iters x 256 threads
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
            if (gb0 < n_complete) scores[size_t(gm) * max_blocks + gb0] = sc0[j];
            if (gb1 < n_complete) scores[size_t(gm) * max_blocks + gb1] = sc1[j];
        }
    }
}

// Exact 4-pass MSB Radix-Histogram Top-K over non-negative scores (deterministic ascending block IDs!)
// grid(M), block(256)
template <bool IS_BATCHED = false>
__global__ __launch_bounds__(256)
void k_qsa_idx_radix_topk(
    const float* __restrict__ scores, // [M, score_row_stride]
    int32_t* __restrict__ out_selected_blocks, // [M, top_k_blocks]
    int32_t* __restrict__ out_n_selected,      // [M]
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    int max_blocks_val,
    int top_k_blocks
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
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
        score_row_stride = (d_pos_opt != nullptr) ? ((base_pos + 1) >> 2) : max_blocks_val;
    }
    int32_t* dst = out_selected_blocks + size_t(m) * top_k_blocks;

    // Fast path: all complete blocks fit inside budget
    if (n_complete <= top_k_blocks) {
        if (tid == 0) out_n_selected[m] = n_complete;
        for (int b = tid; b < n_complete; b += 256) {
            dst[b] = b;
        }
        return;
    }

    if (tid == 0) out_n_selected[m] = top_k_blocks;

    const float* row = scores + size_t(m) * score_row_stride;

    __shared__ int32_t  s_hist[8][256]; // 8 sub-histograms (1 per wave) -> minimal LDS atomic contention!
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
        // Any value >= 1e-37 has top byte >= 0x01, so top byte == 0 iff score_u32 == 0u.
        return (v >= 1.0e-37f) ? __float_as_uint(v) : 0u;
    };

    // 4 passes x 8 bits = exact 32-bit IEEE-754 threshold of the top_k_blocks-th largest score
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s_hist[w][tid] = 0;
        __syncthreads();

        if (pass == 0) {
            // Skip atomicAdd on bucket 0 (ReLU zeros!) and derive bucket 0 by subtraction!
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

        // Merge 8 sub-histograms into s_hist[0][tid]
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
        // Early exit if threshold is 0 (all remaining tied elements are 0.0f!)
        if (pass == 0 && s_chosen == 0u) break;
    }

    const uint32_t thresh = prefix;
    if (tid == 0) {
        s_out_pos = 0;
        s_eq_left = remaining;
    }
    __syncthreads();

    // Deterministic ascending-block-ID gather (zero global atomics!)
    for (int b0 = 0; b0 < n_complete; b0 += 256) {
        const int b = b0 + tid;
        const bool valid = (b < n_complete);
        const uint32_t u = valid ? score_u32(row[b]) : 0u;
        const int is_gt  = (valid && u > thresh) ? 1 : 0;
        const int is_eq  = (valid && u == thresh) ? 1 : 0;

        // Wave + WG prefix sum of is_eq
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

        // Wave + WG prefix sum of take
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
// 4B. 12-Head-Shared Split-K Sparse & Dense GQA Attention (24Q / 2KV / D=256)
//     grid(M, 2 kv_heads, n_splits), block(384) = 12 waves (1 wave/Q head!)
//     Streams K/V cache ONLY ONCE for all 12 Q heads sharing kv_h!
// ============================================================================
template <int KV_TYPE>
__device__ __forceinline__ float load_kv_elem_256(
    const void* __restrict__ cache,
    int tok_pos,
    int kv_h,
    int d
) {
    if constexpr (KV_TYPE == QWEN4_KV_F16) {
        const auto* c = static_cast<const uint16_t*>(cache);
        return fp16_to_f32(c[(size_t(tok_pos) * QSA_KV_HEADS + kv_h) * QSA_HEAD_DIM + d]);
    } else {
        const auto* c = static_cast<const block_q8_0*>(cache);
        const block_q8_0& blk = c[(size_t(tok_pos) * QSA_KV_HEADS + kv_h) * 8 + (d >> 5)];
        return fp16_to_f32(blk.d) * float(blk.qs[d & 31]);
    }
}

template <int KV_TYPE, bool SPARSE, bool SINGLE_SPLIT, bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(384, 2)
void k_qsa_gqa_splitk(
    const float* __restrict__ q_rot,              // [M, 24, 256]
    const float* __restrict__ gate_opt,           // optional [M, 24, 256] (used if SINGLE_SPLIT)
    const void* __restrict__ k_cache,             // [max_ctx, 2, 256]
    const void* __restrict__ v_cache,             // [max_ctx, 2, 256]
    const int32_t* __restrict__ selected_blocks,  // [M, top_k_blocks] (used if SPARSE)
    const int32_t* __restrict__ n_selected,       // [M] (used if SPARSE)
    float* __restrict__ attn_out,                 // [M, 24, 256] (used if SINGLE_SPLIT)
    float* __restrict__ partial_o,                // [M, 24, n_splits, 256] (used if !SINGLE_SPLIT)
    float* __restrict__ partial_m,                // [M, 24, n_splits]
    float* __restrict__ partial_l,                // [M, 24, n_splits]
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    int top_k_blocks,
    int n_splits,
    const int32_t* __restrict__ d_block_tables_opt = nullptr,
    int max_pages_per_seq = 0
) {
    const int m     = blockIdx.x;
    const int kv_h  = blockIdx.y; // 0..1
    const int split = blockIdx.z; // 0..n_splits-1

    const int tid   = threadIdx.x; // 0..383
    const int q_loc = tid >> 5;    // 0..11 (1 wave per Q head!)
    const int lane  = tid & 31;    // 0..31 (8 dims/lane -> 256 dims!)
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

    // Load Q[m, q_h, lane*8 .. lane*8+7] into registers ONCE
    const float* qp = q_rot + (size_t(m) * QSA_Q_HEADS + q_h) * QSA_HEAD_DIM + lane * 8;
    const float4 q0 = *reinterpret_cast<const float4*>(qp + 0);
    const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);

    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i  = NEG_MASK_SCORE;
    float l_i  = 0.0f;

    __shared__ alignas(16) float s_k[8][QSA_HEAD_DIM]; // 8 KiB
    __shared__ alignas(16) float s_v[8][QSA_HEAD_DIM]; // 8 KiB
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

        // Cooperatively load n_cur x 256 K and V floats into LDS (384 threads -> ~5.3 floats/thread)
        const int total_elems = n_cur * QSA_HEAD_DIM;
        for (int idx = tid; idx < total_elems; idx += 384) {
            const int r = idx >> 8;
            const int d = idx & 255;
            const int tp = s_pos[r];
            s_k[r][d] = load_kv_elem_256<KV_TYPE>(k_cache, tp, kv_h, d);
            s_v[r][d] = load_kv_elem_256<KV_TYPE>(v_cache, tp, kv_h, d);
        }
        __syncthreads();

        // All 12 Q-head waves attend to the SAME 8 cached K/V tokens in LDS!
        for (int r = 0; r < n_cur; ++r) {
            const float4 k0 = *reinterpret_cast<const float4*>(&s_k[r][lane * 8 + 0]);
            const float4 k1 = *reinterpret_cast<const float4*>(&s_k[r][lane * 8 + 4]);
            float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
            dot       = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
            const float sc = wave32_sum(dot) * QSA_SCALE;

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
        const size_t mh = size_t(m) * QSA_Q_HEADS + q_h;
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

// Split-K Stage-2 reduction + fused * sigmoid(gate): grid(M, 24), block(256)
__global__ __launch_bounds__(256)
void k_qsa_splitk_reduce(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ gate_opt,
    float* __restrict__ attn_out,
    int n_splits
) {
    const int m   = blockIdx.x;
    const int q_h = blockIdx.y;
    const int d   = threadIdx.x; // 0..255

    const size_t mh = size_t(m) * QSA_Q_HEADS + q_h;
    const float* pm = partial_m + mh * n_splits;
    const float* pl = partial_l + mh * n_splits;

    float g_m = NEG_MASK_SCORE;
    for (int s = 0; s < n_splits; ++s) {
        if (pl[s] > 0.0f) g_m = fmaxf(g_m, pm[s]);
    }

    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = pl[s];
        if (ls > 0.0f) {
            const float w = expf(pm[s] - g_m);
            g_l += ls * w;
            g_o = fmaf(partial_o[(mh * n_splits + s) * QSA_HEAD_DIM + d], w, g_o);
        }
    }

    float res = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const size_t out_idx = mh * QSA_HEAD_DIM + d;
    if (gate_opt != nullptr) {
        res *= sigmoid_f32(gate_opt[out_idx]);
    }
    attn_out[out_idx] = res;
}

// Fast Tiled WMMA Dense Causal Flash Attention Prefill (24Q / 2KV / D=256) for M >= 16 dense
template <int KV_TYPE, bool IS_PAGED = false>
__device__ __forceinline__ void load_qsa_kv_tile_256(
    const void* __restrict__ cache,
    int kv_h,
    int kv_start,
    int kv_end,
    _Float16 s_kv[32][264],
    const int32_t* __restrict__ d_block_table_opt = nullptr
) {
    const int tid = threadIdx.x;
    if constexpr (KV_TYPE == QWEN4_KV_F16) {
        const auto* c_f16 = static_cast<const _Float16*>(cache);
        #pragma unroll 1
        for (int iter = 0; iter < 8; ++iter) {
            const int idx    = iter * 128 + tid;
            const int r      = idx >> 5;
            const int c8     = (idx & 31) * 8;
            const int kv_pos = kv_start + r;
            Half8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (kv_pos < kv_end) {
                const size_t phys = IS_PAGED ? qwen4_paged_kv_slot(d_block_table_opt, kv_pos) : size_t(kv_pos);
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
                const size_t phys = IS_PAGED ? qwen4_paged_kv_slot(d_block_table_opt, kv_pos) : size_t(kv_pos);
                const block_q8_0& wb = c_q8[(phys * QSA_KV_HEADS + kv_h) * 8 + blk];
                const _Float16 d = bits_to_f16(wb.d);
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
    const int q_start = blockIdx.x * 32;
    const int q_head  = blockIdx.y;
    const int kv_h    = q_head / QSA_GQA_RATIO;

    const int tid     = threadIdx.x;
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

    // Finalize: publish inv_l from wave_d=0 to wave_d=1 and write output (* sigmoid(gate))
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

// Fast Indexed KV Tile Loader for Sparse GQA-12 WMMA Prefill (32 tokens x 256 dims, 128 threads)
template <int KV_TYPE>
__device__ __forceinline__ void load_qsa_kv_tile_256_indexed(
    const void* __restrict__ cache,
    int kv_h,
    const int32_t s_pos[32],
    int n_cur,
    _Float16 s_kv[32][264]
) {
    const int tid = threadIdx.x;
    if constexpr (KV_TYPE == QWEN4_KV_F16) {
        const auto* c_f16 = static_cast<const _Float16*>(cache);
        #pragma unroll 1
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + tid;
            const int r   = idx >> 5;       // 0..31
            const int c8  = (idx & 31) * 8; // 0..248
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
            const int r   = idx >> 3; // 0..31
            const int blk = idx & 7;  // 0..7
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

// Fast GQA-12 FP16 WMMA Sparse Prefill Attention (M > 8, 24Q / 2KV / D=256):
// Treats the 12 Q heads sharing 1 KV head as rows 0..11 of a 16x256 WMMA matrix!
// 4 waves split D=256 (64 dims/wave -> 4 Q_reg + 4 O_reg -> 0 spills!), 21.2 KiB LDS -> 3 WGs/CU!
// grid(M, 2 kv_heads), block(128)
template <int KV_TYPE, bool IS_PAGED = false>
__global__ __launch_bounds__(128, 3)
void k_qsa_sparse_prefill_gqa12_wmma(
    const float* __restrict__ q_rot,             // [M, 24, 256]
    const float* __restrict__ gate_opt,          // optional [M, 24, 256]
    const void* __restrict__ k_cache,            // [max_ctx, 2, 256]
    const void* __restrict__ v_cache,            // [max_ctx, 2, 256]
    const int32_t* __restrict__ selected_blocks, // [M, top_k_blocks]
    const int32_t* __restrict__ n_selected,      // [M]
    float* __restrict__ attn_out,                // [M, 24, 256]
    int base_pos,
    int top_k_blocks,
    const int32_t* __restrict__ d_block_table_opt = nullptr
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int kv_h = static_cast<int>(blockIdx.y); // 0..1

    const int tid     = threadIdx.x; // 0..127
    const int wave    = tid >> 5;    // 0..3 -> 64 dims/wave
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int d_base  = wave * 64;

    // 16,896 + 4,608 + 128 + 64 = 21,696 B -> 3 WGs/CU = 12 waves/CU!
    __shared__ alignas(16) _Float16 s_kv[32][264];
    __shared__ union {
        alignas(16) float part[3][12][32];
        alignas(16) _Float16 probs[16][40];
    } s_sp;
    __shared__ alignas(16) int32_t s_pos[32];
    __shared__ alignas(16) float   s_alpha[16];

    // 1. Load 12 GQA Q heads for token m into s_kv[0..11][0..255], zero rows 12..15
    #pragma unroll 1
    for (int iter = 0; iter < 6; ++iter) {
        const int idx = iter * 128 + tid; // 0..767 -> 12 heads x 64 float4
        const int r   = idx >> 6;         // 0..11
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
        const int r  = 12 + (tid >> 5);     // 12..15
        const int c8 = (tid & 31) * 8;      // 0..248
        *reinterpret_cast<Half8*>(&s_kv[r][c8]) = z;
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

    float m_i[6], l_i[6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) { m_i[j] = NEG_MASK_SCORE; l_i[j] = 0.0f; }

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

        // 2. Load 32 K tokens into s_kv
        load_qsa_kv_tile_256_indexed<KV_TYPE>(k_cache, kv_h, s_pos, n_cur, s_kv);
        __syncthreads();

        // 3. Q @ K^T across 4 waves (each wave accumulates its 64-dim slice)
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
            for (int j = 0; j < 6; ++j) {
                const int r = 2 * j + lane_hi;
                s_sp.part[wave - 1][r][lane16]      = s0[j];
                s_sp.part[wave - 1][r][16 + lane16] = s1[j];
            }
        }
        __syncthreads();

        // 4. Wave 0 reduces scores & performs online softmax for rows 0..11
        if (wave == 0) {
            float sc0[6], sc1[6];
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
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
            for (int j = 0; j < 6; ++j) {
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
            s_sp.probs[12 + lane_hi][lane16] = 0; s_sp.probs[12 + lane_hi][16 + lane16] = 0;
            s_sp.probs[14 + lane_hi][lane16] = 0; s_sp.probs[14 + lane_hi][16 + lane16] = 0;
        }

        // 5. Load 32 V tokens into s_kv (overlaps waves 1..3 with wave 0 softmax!)
        load_qsa_kv_tile_256_indexed<KV_TYPE>(v_cache, kv_h, s_pos, n_cur, s_kv);
        __syncthreads();

        if (wave > 0) {
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                const float alpha = s_alpha[2 * j + lane_hi];
                O0[j] *= alpha; O1[j] *= alpha; O2[j] *= alpha; O3[j] *= alpha;
            }
        }

        // 6. P @ V WMMA (8 WMMAs/wave for 64 output dims)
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

    // 7. Epilogue: publish inv_l & write attn_out (* sigmoid(gate_opt))
    if (wave == 0 && lane16 == 0) {
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            s_alpha[2 * j + lane_hi] = (l_i[j] > 0.0f) ? (1.0f / l_i[j]) : 0.0f;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int r = 2 * j + lane_hi;
        const float inv_l = s_alpha[r];
        const size_t row_base = (size_t(m) * QSA_Q_HEADS + kv_h * QSA_GQA_RATIO + r) * QSA_HEAD_DIM;
        #define QSA_SP_ST(OREG, DOFF) do { \
            const int d = d_base + (DOFF) + lane16; \
            float v = (OREG)[j] * inv_l; \
            if (gate_opt != nullptr) v *= sigmoid_f32(gate_opt[row_base + d]); \
            attn_out[row_base + d] = v; \
        } while (0)
        QSA_SP_ST(O0,  0);
        QSA_SP_ST(O1, 16);
        QSA_SP_ST(O2, 32);
        QSA_SP_ST(O3, 48);
        #undef QSA_SP_ST
    }
}

} // namespace

// ============================================================================
// Extern "C" Public ABI Implementation
// ============================================================================
extern "C" {

size_t qwen4_hc_mix_workspace_bytes(int M, int hc, int n_embd, int hc_lr) {
    if (M <= 0 || hc <= 0 || n_embd <= 0 || hc_lr <= 0) return 0;
    const size_t hc_dim = size_t(hc) * size_t(n_embd);
    const size_t s_xn = align_up_256(size_t(M) * hc_dim * sizeof(float));
    const size_t s_lo = align_up_256(size_t(M) * size_t(hc_lr) * sizeof(float));
    const size_t s_up = align_up_256(size_t(M) * hc_dim * sizeof(float));
    return s_xn + s_lo + s_up;
}

size_t qwen4_ple_workspace_bytes(int M, int hc, int n_embd) {
    if (M <= 0 || hc <= 0 || n_embd <= 0) return 0;
    const size_t hc_dim = size_t(hc) * size_t(n_embd);
    const size_t s_key   = align_up_256(size_t(M) * hc_dim * sizeof(float));
    const size_t s_val   = align_up_256(size_t(M) * size_t(n_embd) * sizeof(float));
    const size_t s_gated = align_up_256(size_t(M) * hc_dim * sizeof(float));
    const size_t s_norm  = align_up_256(size_t(M) * hc_dim * sizeof(float));
    return s_key + s_val + s_gated + s_norm;
}

size_t qwen4_deltanet_state_bytes(int state_is_f16) {
    return size_t(DN_V_HEADS) * DN_HEAD_DIM * DN_HEAD_DIM * (state_is_f16 ? 2u : 4u);
}

size_t qwen4_qsa_kv_slot_bytes(int kv_type) {
    if (kv_type == QWEN4_KV_F16)  return size_t(QSA_KV_HEADS) * QSA_HEAD_DIM * 2u;
    if (kv_type == QWEN4_KV_Q8_0) return size_t(QSA_KV_HEADS) * (QSA_HEAD_DIM / 32) * sizeof(block_q8_0);
    return 0;
}

size_t qwen4_qsa_idx_block_bytes(int idx_kv_type) {
    if (idx_kv_type == QWEN4_KV_F16)  return size_t(QSA_IDX_DIM) * 2u;
    if (idx_kv_type == QWEN4_KV_Q8_0) return size_t(QSA_IDX_DIM / 32) * sizeof(block_q8_0);
    return 0;
}

size_t qwen4_qsa_indexer_workspace_bytes(int M, int max_blocks) {
    if (M <= 0 || max_blocks <= 0) return 0;
    const int eff_m = (M > 512) ? 512 : M;
    return align_up_256(size_t(eff_m) * size_t(max_blocks) * sizeof(float));
}

size_t qwen4_qsa_attn_workspace_bytes(int max_m) {
    if (max_m <= 0) return 0;
    const size_t mh_splits = size_t(max_m) * QSA_Q_HEADS * QSA_MAX_SPLITS;
    const size_t s_o = align_up_256(mh_splits * QSA_HEAD_DIM * sizeof(float));
    const size_t s_m = align_up_256(mh_splits * sizeof(float));
    const size_t s_l = align_up_256(mh_splits * sizeof(float));
    return s_o + s_m + s_l;
}

// ============================================================================
// 1. Hyper-Connections C ABI
// ============================================================================
int qwen4_hc_init_from_embd(
    const float* embd,
    float* res_hc,
    int M,
    int hc,
    int n_embd,
    qwen4_stream_t stream
) {
    if (!embd || !res_hc || M <= 0 || hc <= 0 || n_embd <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    dim3 grid((n_embd + 255) / 256, M);
    hipLaunchKernelGGL(k_hc_init_from_embd, grid, dim3(256), 0, st, embd, res_hc, M, hc, n_embd);
    return static_cast<int>(hipGetLastError());
}

int qwen4_hc_mean_streams(
    const float* res_hc,
    float* out_mean,
    int M,
    int hc,
    int n_embd,
    qwen4_stream_t stream
) {
    if (!res_hc || !out_mean || M <= 0 || hc <= 0 || n_embd <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    dim3 grid((n_embd + 255) / 256, M);
    hipLaunchKernelGGL(k_hc_mean_streams, grid, dim3(256), 0, st, res_hc, out_mean, M, hc, n_embd);
    return static_cast<int>(hipGetLastError());
}

int qwen4_hc_mix_q8_1(
    const float* res_hc,
    const float* w_norm,
    const void* w_down,
    int down_type,
    const void* w_up,
    int up_type,
    const void* w_inject_opt,
    int inject_type,
    float* mixed_out,
    void* mixed_q8_1_out,
    float* inject_w_out_opt,
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int hc_lr,
    float eps,
    qwen4_stream_t stream
) {
    if (!res_hc || !w_norm || !w_down || !w_up || !mixed_out || !workspace ||
        M <= 0 || hc <= 0 || n_embd <= 0 || hc_lr <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (mixed_q8_1_out != nullptr && (n_embd & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    auto st = reinterpret_cast<hipStream_t>(stream);
    const int hc_dim = hc * n_embd;

    const size_t s_xn = align_up_256(size_t(M) * hc_dim * sizeof(float));
    const size_t s_lo = align_up_256(size_t(M) * hc_lr * sizeof(float));
    auto* base     = static_cast<uint8_t*>(workspace);
    auto* xn       = reinterpret_cast<float*>(base);
    auto* lo       = reinterpret_cast<float*>(base + s_xn);
    auto* gate_raw = reinterpret_cast<float*>(base + s_xn + s_lo);

    // Pass 4 Ultra-Fused 3-Launch Fast Path (hc=4, M<=8, n_embd%32==0, hc_lr<=320 && hc_lr%64==0):
    // Supports ALL Abyss-Native (102..105 + 102/103) AND Q8_0+Q8_0 (UD-Q4_K_XL / Abyss-Mix)!
    const bool has_inj = (w_inject_opt != nullptr && inject_w_out_opt != nullptr);
    const bool inj_ok  = (!has_inj || inject_type == QWEN4_TYPE_F32 ||
                          inject_type == QWEN4_TYPE_F16 || inject_type == QWEN4_TYPE_BF16);
    const bool down_is_native = (qwen4_native_type_is_supported(down_type) != 0);
    const bool down_ok = (down_is_native || down_type == QWEN4_TYPE_Q8_0);
    const bool up_ok   = (up_type == QWEN4_TYPE_ABYSS_Q4_G32 || up_type == QWEN4_TYPE_ABYSS_Q5_G32 ||
                          up_type == QWEN4_TYPE_Q8_0);

    if (hc == 4 && M <= 8 && (n_embd & 31) == 0 && (hc_dim & 255) == 0 &&
        hc_lr <= 320 && (hc_lr & 63) == 0 && inj_ok && down_ok && up_ok) {
        const size_t rb_down = down_is_native ? qwen4_native_row_bytes(down_type, hc_dim) : qwen4_row_bytes(down_type, hc_dim);
        const size_t rb_up   = (up_type == QWEN4_TYPE_Q8_0) ? qwen4_row_bytes(up_type, hc_lr) : qwen4_native_row_bytes(up_type, hc_lr);
        if (rb_down > 0 && rb_up > 0) {
            auto* xn_q8_ptr = down_is_native ? reinterpret_cast<qwen4_block_q8_1_t*>(gate_raw) : nullptr;
            // Launch 1: Register-cached RMSNorm + optional xn_q8_1 (0 zeroing needed!)
            hipLaunchKernelGGL(k_hc_ultra_norm_q8, dim3(hc, M), dim3(256), 0, st,
                res_hc, w_norm, xn, xn_q8_ptr, hc, n_embd, eps);
            int rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;

            // Launch 2: Deterministic Zero-Atomic Split-K w_down + fused Split-K w_inject!
            // Partials [M, split_k, hc_lr] + [M, split_k, hc] fit inside the free tail of gate_raw!
            const size_t s_up        = align_up_256(size_t(M) * hc_dim * sizeof(float));
            const size_t xn_q8_bytes = down_is_native
                ? align_up_256(size_t(M) * size_t(hc_dim >> 5) * sizeof(qwen4_block_q8_1_t))
                : 0u;
            const size_t avail_tail  = (s_up > xn_q8_bytes) ? (s_up - xn_q8_bytes) : 0u;
            const int down_wgs = (hc_lr + 31) / 32;
            const int n_tiles  = hc_dim >> 8;
            int split_k = 8;
            if (split_k > n_tiles) split_k = n_tiles;
            auto tail_need = [&](int sk) -> size_t {
                if (sk <= 1) return 0u;
                const size_t lo_b  = align_up_256(size_t(M) * size_t(sk) * size_t(hc_lr) * sizeof(float));
                const size_t inj_b = has_inj ? align_up_256(size_t(M) * size_t(sk) * size_t(hc) * sizeof(float)) : 0u;
                return lo_b + inj_b;
            };
            while (split_k > 1 && ((n_tiles % split_k) != 0 || tail_need(split_k) > avail_tail)) {
                --split_k;
            }
            const size_t lo_part_bytes = align_up_256(size_t(M) * size_t(split_k) * size_t(hc_lr) * sizeof(float));
            auto* tail_u8   = reinterpret_cast<uint8_t*>(gate_raw) + xn_q8_bytes;
            float* lo_part  = (split_k > 1) ? reinterpret_cast<float*>(tail_u8) : lo;
            float* inj_part = has_inj
                ? ((split_k > 1) ? reinterpret_cast<float*>(tail_u8 + lo_part_bytes) : inject_w_out_opt)
                : nullptr;

            if (down_type == QWEN4_TYPE_ABYSS_Q4_128Z6) {
                rc = launch_hc_ultra_down_native<QWEN4_TYPE_ABYSS_Q4_128Z6>(w_down, w_inject_opt, inject_type, xn, xn_q8_ptr, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs, split_k, st);
            } else if (down_type == QWEN4_TYPE_ABYSS_Q5_128Z6) {
                rc = launch_hc_ultra_down_native<QWEN4_TYPE_ABYSS_Q5_128Z6>(w_down, w_inject_opt, inject_type, xn, xn_q8_ptr, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs, split_k, st);
            } else if (down_type == QWEN4_TYPE_ABYSS_Q4_G32) {
                rc = launch_hc_ultra_down_native<QWEN4_TYPE_ABYSS_Q4_G32>(w_down, w_inject_opt, inject_type, xn, xn_q8_ptr, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs, split_k, st);
            } else if (down_type == QWEN4_TYPE_ABYSS_Q5_G32) {
                rc = launch_hc_ultra_down_native<QWEN4_TYPE_ABYSS_Q5_G32>(w_down, w_inject_opt, inject_type, xn, xn_q8_ptr, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs, split_k, st);
            } else { // Q8_0 exact FP32
                const int gx = down_wgs + (has_inj ? 1 : 0);
                const auto* wd = static_cast<const uint8_t*>(w_down);
                if (M == 1)      hipLaunchKernelGGL((k_hc_ultra_down_inject_q8_0_f32<1>), dim3(gx, split_k), dim3(256), 0, st, wd, w_inject_opt, inject_type, xn, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
                else if (M <= 4) hipLaunchKernelGGL((k_hc_ultra_down_inject_q8_0_f32<4>), dim3(gx, split_k), dim3(256), 0, st, wd, w_inject_opt, inject_type, xn, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
                else             hipLaunchKernelGGL((k_hc_ultra_down_inject_q8_0_f32<8>), dim3(gx, split_k), dim3(256), 0, st, wd, w_inject_opt, inject_type, xn, lo_part, inj_part, M, hc, hc_lr, hc_dim, rb_down, down_wgs);
                rc = static_cast<int>(hipGetLastError());
            }
            if (rc != 0) return rc;

            // Launch 3: Deterministic Split-K Reduce + Stream-coalesced silu(lo/4) + w_up + sigmoid*xn + 1/4 collapse + mixed_q8_1 + finish inject!
            const int up_grid = n_embd >> 5;
            const auto* wu = static_cast<const uint8_t*>(w_up);
            auto* mq8 = static_cast<qwen4_block_q8_1_t*>(mixed_q8_1_out);
            float* inj_out = has_inj ? inject_w_out_opt : nullptr;
            if (up_type == QWEN4_TYPE_ABYSS_Q4_G32) {
                if (M == 1)      hipLaunchKernelGGL((k_hc_ultra_up_collapse_native<QWEN4_TYPE_ABYSS_Q4_G32, 1>), dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
                else if (M <= 4) hipLaunchKernelGGL((k_hc_ultra_up_collapse_native<QWEN4_TYPE_ABYSS_Q4_G32, 4>), dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
                else             hipLaunchKernelGGL((k_hc_ultra_up_collapse_native<QWEN4_TYPE_ABYSS_Q4_G32, 8>), dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
            } else if (up_type == QWEN4_TYPE_ABYSS_Q5_G32) {
                if (M == 1)      hipLaunchKernelGGL((k_hc_ultra_up_collapse_native<QWEN4_TYPE_ABYSS_Q5_G32, 1>), dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
                else if (M <= 4) hipLaunchKernelGGL((k_hc_ultra_up_collapse_native<QWEN4_TYPE_ABYSS_Q5_G32, 4>), dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
                else             hipLaunchKernelGGL((k_hc_ultra_up_collapse_native<QWEN4_TYPE_ABYSS_Q5_G32, 8>), dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
            } else { // Q8_0 exact FP32
                if (M == 1)      hipLaunchKernelGGL((k_hc_ultra_up_collapse_q8_0_f32<1>), dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
                else if (M <= 4) hipLaunchKernelGGL((k_hc_ultra_up_collapse_q8_0_f32<4>), dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
                else             hipLaunchKernelGGL((k_hc_ultra_up_collapse_q8_0_f32<8>), dim3(up_grid), dim3(256), 0, st, lo_part, wu, xn, mixed_out, mq8, inj_part, inj_out, M, n_embd, hc_lr, split_k, rb_up);
            }
            return static_cast<int>(hipGetLastError());
        }
    }

    // Prefill (M > 8) 3-Launch Fused FP16-xn HC Mix (hc=4, mixed_q8_1_out==nullptr):
    // 1) k_hc_grouped_rmsnorm_inject_prefill -> compact FP16 xn_f16 (20.97 MiB @ M=1024 -> fits 32 MiB MALL!)
    // 2) k_hc_down_wmma_f16x_prefill (BM=64, BN=64, BK=64, N-fastest -> 100% L2/MALL hit on xn_f16!)
    // 3) k_hc_up_collapse_wmma_prefill (BM=64, BN=64, BK=64, fuses silu(lo/4)+w_up+sigmoid*xn_f16+collapse!)
    auto hc_prefill_type_ok = [](int wt, int k_dim) -> bool {
        if (wt == QWEN4_TYPE_Q4_K || wt == QWEN4_TYPE_Q5_K || wt == QWEN4_TYPE_Q6_K) {
            return (k_dim & 255) == 0;
        }
        return wt == QWEN4_TYPE_ABYSS_Q4_G32 || wt == QWEN4_TYPE_ABYSS_Q5_G32 ||
               wt == QWEN4_TYPE_ABYSS_Q4_128Z6 || wt == QWEN4_TYPE_ABYSS_Q5_128Z6 ||
               wt == QWEN4_TYPE_Q5_1 || wt == QWEN4_TYPE_Q8_0 ||
               wt == QWEN4_TYPE_F16 || wt == QWEN4_TYPE_BF16;
    };
    if (M > 8 && hc == 4 && mixed_q8_1_out == nullptr && inj_ok &&
        (hc_lr & 31) == 0 && (n_embd & 63) == 0 && (hc_dim & 63) == 0 &&
        hc_prefill_type_ok(down_type, hc_dim) && hc_prefill_type_ok(up_type, hc_lr)) {
        const size_t rb_down = qwen4_native_type_is_supported(down_type)
            ? qwen4_native_row_bytes(down_type, hc_dim)
            : qwen4_row_bytes(down_type, hc_dim);
        const size_t rb_up = qwen4_native_type_is_supported(up_type)
            ? qwen4_native_row_bytes(up_type, hc_lr)
            : qwen4_row_bytes(up_type, hc_lr);
        if (rb_down > 0 && rb_up > 0) {
            auto* xn_f16 = reinterpret_cast<_Float16*>(xn);
            hipLaunchKernelGGL(k_hc_grouped_rmsnorm_inject_prefill, dim3(M), dim3(256), 0, st,
                res_hc, w_norm, has_inj ? w_inject_opt : nullptr, inject_type,
                xn_f16, has_inj ? inject_w_out_opt : nullptr, n_embd, eps);
            int rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;

            const auto* wd = static_cast<const uint8_t*>(w_down);
            dim3 down_grid((hc_lr + 63) / 64, (M + 63) / 64);
            switch (down_type) {
                case QWEN4_TYPE_ABYSS_Q4_G32:
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_ABYSS_Q4_G32>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
                case QWEN4_TYPE_ABYSS_Q5_G32:
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_ABYSS_Q5_G32>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
                case QWEN4_TYPE_ABYSS_Q4_128Z6:
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_ABYSS_Q4_128Z6>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
                case QWEN4_TYPE_ABYSS_Q5_128Z6:
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_ABYSS_Q5_128Z6>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
                case QWEN4_TYPE_Q5_1:
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_Q5_1>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
                case QWEN4_TYPE_Q4_K:
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_Q4_K>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
                case QWEN4_TYPE_Q5_K:
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_Q5_K>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
                case QWEN4_TYPE_Q6_K:
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_Q6_K>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
                case QWEN4_TYPE_Q8_0:
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_Q8_0>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
                case QWEN4_TYPE_F16:
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_F16>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
                default: // BF16
                    hipLaunchKernelGGL((k_hc_down_wmma_f16x_prefill<QWEN4_TYPE_BF16>), down_grid, dim3(256), 0, st,
                        wd, xn_f16, lo, M, hc_lr, hc_dim, rb_down);
                    break;
            }
            rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;

            const auto* wu = static_cast<const uint8_t*>(w_up);
            dim3 up_grid((M + 63) / 64, n_embd / 64);
            switch (up_type) {
                case QWEN4_TYPE_ABYSS_Q4_G32:
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_ABYSS_Q4_G32>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
                case QWEN4_TYPE_ABYSS_Q5_G32:
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_ABYSS_Q5_G32>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
                case QWEN4_TYPE_ABYSS_Q4_128Z6:
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_ABYSS_Q4_128Z6>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
                case QWEN4_TYPE_ABYSS_Q5_128Z6:
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_ABYSS_Q5_128Z6>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
                case QWEN4_TYPE_Q5_1:
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_Q5_1>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
                case QWEN4_TYPE_Q4_K:
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_Q4_K>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
                case QWEN4_TYPE_Q5_K:
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_Q5_K>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
                case QWEN4_TYPE_Q6_K:
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_Q6_K>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
                case QWEN4_TYPE_Q8_0:
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_Q8_0>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
                case QWEN4_TYPE_F16:
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_F16>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
                default: // BF16
                    hipLaunchKernelGGL((k_hc_up_collapse_wmma_prefill<QWEN4_TYPE_BF16>), up_grid, dim3(256), 0, st,
                        lo, wu, xn_f16, mixed_out, M, n_embd, hc_lr, rb_up);
                    break;
            }
            return static_cast<int>(hipGetLastError());
        }
    }

    // Use Q8_1 sudot4 for 4/5-bit quantized HC down weights (preserves exact FP32/Half4 for Q8_0/BF16/F16/F32!)
    // and for M=2..8 Abyss-Native HC up weights (7.5x faster than FP32 short-K at M=8!).
    const bool use_down_q8 = (M <= 8 && (n_embd & 31) == 0 && (hc_dim & 31) == 0 &&
                              down_type != QWEN4_TYPE_Q8_0 && ops_type_supports_q8_1(down_type));
    const bool use_up_q8   = (M > 1 && M <= 8 && hc_lr <= 512 && (hc_lr & 31) == 0 &&
                              qwen4_native_type_is_supported(up_type));
    const bool use_inj_q8  = (use_down_q8 && w_inject_opt != nullptr && inject_w_out_opt != nullptr &&
                              inject_type != QWEN4_TYPE_Q8_0 && ops_type_supports_q8_1(inject_type));

    // 1. Per-stream RMSNorm + gamma[hc_dim] (+ fused xn_q8_1 in unused gate_raw + zero lo -> skips hipMemset!)
    if (use_down_q8) {
        hipLaunchKernelGGL(k_hc_grouped_rmsnorm_q8_1, dim3(M, hc), dim3(256), 0, st,
            res_hc, w_norm, xn, reinterpret_cast<qwen4_block_q8_1_t*>(gate_raw), lo, hc, n_embd, hc_lr, eps);
    } else {
        hipLaunchKernelGGL(k_hc_grouped_rmsnorm, dim3(M, hc), dim3(256), 0, st,
            res_hc, w_norm, xn, hc, n_embd, eps);
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    // 2. lo = (w_down @ xn) using balanced Split-K sudot4 (add_residual=1 since lo was zeroed in step 1!)
    if (use_down_q8) {
        rc = ops_gemm_q8_1(w_down, down_type, gate_raw, lo, M, hc_lr, hc_dim, 1, stream);
    } else {
        rc = ops_gemm_f32(w_down, down_type, xn, lo, M, hc_lr, hc_dim, 0, stream);
    }
    if (rc != 0) return rc;

    // 3. Optional inject weights BEFORE w_up while xn is hot in L2 (1 fused launch for F32/F16/BF16!)
    if (w_inject_opt != nullptr && inject_w_out_opt != nullptr) {
        if ((hc_dim & 3) == 0 && (inject_type == QWEN4_TYPE_F32 || inject_type == QWEN4_TYPE_F16 || inject_type == QWEN4_TYPE_BF16)) {
            hipLaunchKernelGGL(k_hc_inject_fused, dim3(hc, M), dim3(256), 0, st,
                w_inject_opt, inject_type, xn, inject_w_out_opt, hc, hc_dim);
            rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;
        } else {
            if (use_inj_q8) {
                rc = ops_gemm_q8_1(w_inject_opt, inject_type, gate_raw, inject_w_out_opt, M, hc, hc_dim, 0, stream);
            } else {
                rc = ops_gemm_f32(w_inject_opt, inject_type, xn, inject_w_out_opt, M, hc, hc_dim, 0, stream);
            }
            if (rc != 0) return rc;
            const int inj_elems = M * hc;
            hipLaunchKernelGGL(k_inject_2sigmoid_inplace, dim3((inj_elems + 255) / 256), dim3(256), 0, st,
                inject_w_out_opt, inj_elems, 1.0f / float(hc));
            rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;
        }
    }

    // 4. lo = silu(lo / hc) + gate_raw = w_up @ lo (8-lane quarter-wave short-K kernel!)
    const int lo_elems = M * hc_lr;
    if (use_up_q8) {
        hipLaunchKernelGGL(k_scale_silu_to_q8_1_inplace, dim3(1), dim3(256), 0, st,
            lo, lo_elems, 1.0f / float(hc));
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
        rc = ops_gemm_q8_1(w_up, up_type, lo, gate_raw, M, hc_dim, hc_lr, 0, stream);
    } else {
        hipLaunchKernelGGL(k_scale_silu_inplace, dim3((lo_elems + 255) / 256), dim3(256), 0, st,
            lo, lo_elems, 1.0f / float(hc));
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
        rc = ops_gemm_f32(w_up, up_type, lo, gate_raw, M, hc_dim, hc_lr, 0, stream);
    }
    if (rc != 0) return rc;

    // 5. Fused sigmoid(gate_raw) * xn + mean across hc streams -> mixed_out (+ optional Q8_1!)
    if (mixed_q8_1_out != nullptr) {
        hipLaunchKernelGGL(k_hc_gate_collapse_q8_1, dim3((n_embd + 255) / 256, M), dim3(256), 0, st,
            xn, gate_raw, mixed_out, static_cast<qwen4_block_q8_1_t*>(mixed_q8_1_out), M, hc, n_embd);
    } else {
        hipLaunchKernelGGL(k_hc_gate_collapse, dim3((n_embd + 255) / 256, M), dim3(256), 0, st,
            xn, gate_raw, mixed_out, M, hc, n_embd);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4_hc_mix(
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
    qwen4_stream_t stream
) {
    return qwen4_hc_mix_q8_1(
        res_hc, w_norm, w_down, down_type, w_up, up_type,
        w_inject_opt, inject_type, mixed_out, nullptr, inject_w_out_opt,
        workspace, M, hc, n_embd, hc_lr, eps, stream);
}

int qwen4_hc_combine(
    float* res_hc,
    const float* block_out,
    const float* inject_w,
    int M,
    int hc,
    int n_embd,
    qwen4_stream_t stream
) {
    if (!res_hc || !block_out || !inject_w || M <= 0 || hc <= 0 || n_embd <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    if (M > 8 && hc == 4 && (n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        hipLaunchKernelGGL(k_hc_combine_prefill_f4, dim3((n4 + 255) / 256, M), dim3(256), 0, st,
            res_hc, block_out, inject_w, M, n_embd);
        return static_cast<int>(hipGetLastError());
    }
    hipLaunchKernelGGL(k_hc_combine, dim3((n_embd + 255) / 256, M), dim3(256), 0, st,
        res_hc, block_out, inject_w, M, hc, n_embd);
    return static_cast<int>(hipGetLastError());
}

int qwen4_output_hc_mix(
    const float* res_hc,
    const float* w_norm,
    const void* w_down,
    int down_type,
    const void* w_up,
    int up_type,
    float* out_embd,
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int hc_lr,
    float eps,
    qwen4_stream_t stream
) {
    return qwen4_hc_mix(
        res_hc, w_norm, w_down, down_type, w_up, up_type,
        nullptr, 0, out_embd, nullptr, workspace,
        M, hc, n_embd, hc_lr, eps, stream);
}

// ============================================================================
// 2. Layer-1 PLE C ABI
// ============================================================================
int qwen4_ple_forward(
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
    qwen4_stream_t stream
) {
    if (!hidden || !ple_emb || !w_ple_key || !w_ple_value ||
        !w_norm_key || !w_norm_query || !w_norm_conv || !w_conv1d ||
        !conv_hist || !out_hc || !workspace ||
        M <= 0 || hc <= 0 || n_embd <= 0 || kern <= 0 || kern > 8 || dilation <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (conv_w_type != QWEN4_TYPE_F32 && conv_w_type != QWEN4_TYPE_F16 && conv_w_type != QWEN4_TYPE_BF16) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int hist = (kern - 1) * dilation;
    if (hist > 16) return static_cast<int>(hipErrorInvalidValue);

    auto st = reinterpret_cast<hipStream_t>(stream);
    const int hc_dim = hc * n_embd;

    const size_t s_key   = align_up_256(size_t(M) * hc_dim * sizeof(float));
    const size_t s_val   = align_up_256(size_t(M) * n_embd * sizeof(float));
    const size_t s_gated = align_up_256(size_t(M) * hc_dim * sizeof(float));
    auto* base  = static_cast<uint8_t*>(workspace);
    auto* key   = reinterpret_cast<float*>(base);
    auto* val   = reinterpret_cast<float*>(base + s_key);
    auto* gated = reinterpret_cast<float*>(base + s_key + s_val);
    auto* norm  = (norm_out_save_opt != nullptr)
        ? norm_out_save_opt
        : reinterpret_cast<float*>(base + s_key + s_val + s_gated);

    const bool key_q8 = M <= 8 && (n_embd & 31) == 0
        && ops_type_supports_q8_1(key_type)
        && (M > 1 || qwen4_native_type_is_supported(key_type));
    const bool val_q8 = M <= 8 && (n_embd & 31) == 0
        && ops_type_supports_q8_1(val_type)
        && (M > 1 || qwen4_native_type_is_supported(val_type));
    int rc = 0;
    if (key_q8 || val_q8) {
        // Reuse `gated` scratch (`M * hc * n_embd * 4 B >= M * (n_embd/32) * 40 B`) before k_ple_gate_and_norm.
        rc = qwen4_quantize_x_q8_1(ple_emb, gated, M, n_embd, stream);
        if (rc != 0) return rc;
    }
    rc = key_q8
        ? ops_gemm_q8_1(w_ple_key, key_type, gated, key, M, hc_dim, n_embd, 0, stream)
        : ops_gemm_f32(w_ple_key, key_type, ple_emb, key, M, hc_dim, n_embd, 0, stream);
    if (rc != 0) return rc;
    rc = val_q8
        ? ops_gemm_q8_1(w_ple_value, val_type, gated, val, M, n_embd, n_embd, 0, stream)
        : ops_gemm_f32(w_ple_value, val_type, ple_emb, val, M, n_embd, n_embd, 0, stream);
    if (rc != 0) return rc;

    hipLaunchKernelGGL(k_ple_gate_and_norm, dim3(M, hc), dim3(256), 0, st,
        hidden, key, val, w_norm_key, w_norm_query, w_norm_conv, gated, norm, hc, n_embd, eps);
    rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    dim3 conv_grid((hc_dim + 255) / 256, (M + 63) / 64);
    hipLaunchKernelGGL(k_ple_dilated_conv_add, conv_grid, dim3(256), 0, st,
        hidden, gated, norm, w_conv1d, conv_w_type, conv_hist, out_hc,
        M, hc_dim, kern, dilation, hist);
    rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (update_hist && hist > 0) {
        hipLaunchKernelGGL(k_ple_conv_hist_update, dim3((hc_dim + 255) / 256), dim3(256), 0, st,
            conv_hist, norm, hc_dim, hist, M);
        rc = static_cast<int>(hipGetLastError());
    }
    return rc;
}

int qwen4_ple_conv_commit(
    float* conv_hist,
    const float* norm_out,
    int hc_dim,
    int hist_len,
    int L,
    qwen4_stream_t stream
) {
    if (!conv_hist || !norm_out || hc_dim <= 0 || hist_len <= 0 || hist_len > 16 || L <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_ple_conv_hist_update, dim3((hc_dim + 255) / 256), dim3(256), 0, st,
        conv_hist, norm_out, hc_dim, hist_len, L);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 3. Gated DeltaNet C ABI
// ============================================================================
int qwen4_deltanet_conv1d_prefill(
    const float* qkv_mixed,
    const float* conv_w,
    float* conv_hist,
    float* conv_out,
    int conv_dim,
    int T,
    qwen4_stream_t stream
) {
    if (!qkv_mixed || !conv_w || !conv_hist || !conv_out || conv_dim <= 0 || T <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    const int gx = (conv_dim + 255) / 256;
    if (T <= 64) {
        hipLaunchKernelGGL(k_dn_conv1d_small, dim3(gx), dim3(256), 0, st,
            qkv_mixed, conv_w, conv_hist, conv_out, conv_dim, T, 1);
    } else {
        hipLaunchKernelGGL(k_dn_conv1d_prefill_tiled, dim3(gx, (T + 63) / 64), dim3(256), 0, st,
            qkv_mixed, conv_w, conv_hist, conv_out, conv_dim, T);
        hipLaunchKernelGGL(k_dn_conv1d_commit_batched, dim3(gx, 1), dim3(256), 0, st,
            conv_hist, qkv_mixed, conv_dim, size_t(3) * conv_dim, size_t(T) * conv_dim, T);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4_deltanet_conv1d_decode(
    const float* qkv_mixed,
    const float* conv_w,
    float* conv_hist,
    float* conv_out,
    int conv_dim,
    int M,
    int update_hist,
    qwen4_stream_t stream
) {
    if (!qkv_mixed || !conv_w || !conv_hist || !conv_out || conv_dim <= 0 || M <= 0 || M > 32) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_dn_conv1d_small, dim3((conv_dim + 255) / 256), dim3(256), 0, st,
        qkv_mixed, conv_w, conv_hist, conv_out, conv_dim, M, update_hist ? 1 : 0);
    return static_cast<int>(hipGetLastError());
}

int qwen4_deltanet_conv1d_commit_batched(
    float* conv_hist_all,
    const float* qkv_mixed_all,
    int n_layers,
    int conv_dim,
    size_t hist_layer_stride,
    size_t qkv_layer_stride,
    int L,
    qwen4_stream_t stream
) {
    if (!conv_hist_all || !qkv_mixed_all || n_layers <= 0 || conv_dim <= 0 || L <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_dn_conv1d_commit_batched, dim3((conv_dim + 255) / 256, n_layers), dim3(256), 0, st,
        conv_hist_all, qkv_mixed_all, conv_dim, hist_layer_stride, qkv_layer_stride, L);
    return static_cast<int>(hipGetLastError());
}

int qwen4_deltanet_prefill(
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
    qwen4_stream_t stream
) {
    if (!conv_out || !alpha_raw || !beta_raw || !ssm_dt_bias || !ssm_a || !state || !core_out || T <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (z_gate != nullptr && ssm_norm_w == nullptr) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);

    if (T >= 8) {
        if (state_is_f16) {
            hipLaunchKernelGGL((k_dn_prefill_chunk16_wmma<true>), dim3(DN_V_HEADS), dim3(256), 0, st,
                conv_out, z_gate, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, ssm_norm_w,
                state, core_out, T, eps);
        } else {
            hipLaunchKernelGGL((k_dn_prefill_chunk16_wmma<false>), dim3(DN_V_HEADS), dim3(256), 0, st,
                conv_out, z_gate, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, ssm_norm_w,
                state, core_out, T, eps);
        }
        return static_cast<int>(hipGetLastError());
    }

    return qwen4_deltanet_decode(
        conv_out, z_gate, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, ssm_norm_w,
        state, state_is_f16, core_out, T, eps, 1, stream);
}

int qwen4_deltanet_decode(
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
    qwen4_stream_t stream
) {
    if (!conv_out || !alpha_raw || !beta_raw || !ssm_dt_bias || !ssm_a || !state || !core_out || M <= 0 || M > 32) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (z_gate != nullptr && ssm_norm_w == nullptr) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);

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
        hipLaunchKernelGGL(k_dn_ssm_norm_sigmoid_inplace, dim3(DN_V_HEADS, (M + 3) / 4), dim3(128), 0, st,
            core_out, z_gate, ssm_norm_w, M, eps);
        rc = static_cast<int>(hipGetLastError());
    }
    return rc;
}

int qwen4_deltanet_state_commit_batched(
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
    qwen4_stream_t stream
) {
    if (!conv_out_all || !alpha_raw_all || !beta_raw_all || !ssm_dt_ptrs || !ssm_a_ptrs ||
        !states_all || n_layers <= 0 || L <= 0 || L > 32) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    dim3 grid(DN_V_HEADS, 8, n_layers);
    if (state_is_f16) {
        hipLaunchKernelGGL((k_dn_state_commit_batched<true>), grid, dim3(128), 0, st,
            conv_out_all, alpha_raw_all, beta_raw_all, ssm_dt_ptrs, ssm_a_ptrs, states_all,
            conv_out_layer_stride, ab_layer_stride, state_layer_stride_elems, L, eps);
    } else {
        hipLaunchKernelGGL((k_dn_state_commit_batched<false>), grid, dim3(128), 0, st,
            conv_out_all, alpha_raw_all, beta_raw_all, ssm_dt_ptrs, ssm_a_ptrs, states_all,
            conv_out_layer_stride, ab_layer_stride, state_layer_stride_elems, L, eps);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4_deltanet_state_copy(
    void* dst_states,
    const void* src_states,
    int n_layers,
    int state_is_f16,
    qwen4_stream_t stream
) {
    if (!dst_states || !src_states || n_layers <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t nbytes = size_t(n_layers) * qwen4_deltanet_state_bytes(state_is_f16);
    return static_cast<int>(hipMemcpyAsync(
        dst_states, src_states, nbytes, hipMemcpyDeviceToDevice, reinterpret_cast<hipStream_t>(stream)));
}

// ============================================================================
// 4. QSA Lightning Indexer & Sparse GQA C ABI
// ============================================================================
int qwen4_qsa_prep_and_store(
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
    qwen4_stream_t stream
) {
    if (M <= 0 || base_pos < 0 || (!q_full && !q_idx_in)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    int rc = 0;

    if (q_full != nullptr) {
        if (!k_in || !v_in || !q_norm_w || !k_norm_w ||
            !q_rot_out || !gate_out || !k_cache || !v_cache) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        dim3 main_grid(M, QSA_Q_HEADS + QSA_KV_HEADS);
        if (kv_type == QWEN4_KV_F16) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4_KV_F16>), main_grid, dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
                q_rot_out, gate_out, k_cache, v_cache, M, base_pos, nullptr, eps);
        } else if (kv_type == QWEN4_KV_Q8_0) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4_KV_Q8_0>), main_grid, dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
                q_rot_out, gate_out, k_cache, v_cache, M, base_pos, nullptr, eps);
        } else {
            return static_cast<int>(hipErrorInvalidValue);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    if (q_idx_in != nullptr) {
        if (!k_idx_raw_in || !idx_q_norm_w || !idx_k_norm_w || !q_idx_rot_out ||
            !k_idx_pooled_cache || !k_idx_tail) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        // 1. Indexer Q norm + IMRoPE
        hipLaunchKernelGGL((k_qsa_idx_q_prep<false>), dim3(M, QSA_IDX_HEADS), dim3(128), 0, st,
            q_idx_in, idx_q_norm_w, pos_4d, q_idx_rot_out, M, base_pos, nullptr, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        // 2. Pool any newly completed 4-token blocks covering [base_pos .. base_pos + M - 1]
        const int first_blk    = base_pos >> 2;
        const int total_blks   = (base_pos + M) >> 2;
        const int n_new_blocks = total_blks - first_blk;
        if (n_new_blocks > 0) {
            if (idx_kv_type == QWEN4_KV_F16) {
                hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4_KV_F16>), dim3(n_new_blocks), dim3(128), 0, st,
                    k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, first_blk, base_pos, nullptr, eps);
            } else if (idx_kv_type == QWEN4_KV_Q8_0) {
                hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4_KV_Q8_0>), dim3(n_new_blocks), dim3(128), 0, st,
                    k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, first_blk, base_pos, nullptr, eps);
            } else {
                return static_cast<int>(hipErrorInvalidValue);
            }
            rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;
        }

        // 3. Update partial tail buffer (0..3 tokens) after block pooling completes
        if (update_tail) {
            hipLaunchKernelGGL(k_qsa_idx_update_tail, dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, base_pos, nullptr, M);
            rc = static_cast<int>(hipGetLastError());
        }
    }
    return rc;
}

int qwen4_qsa_idx_tail_commit(
    float* k_idx_tail,
    const float* k_idx_raw_in,
    int base_pos,
    int accepted_len,
    qwen4_stream_t stream
) {
    if (!k_idx_tail || !k_idx_raw_in || base_pos < 0 || accepted_len <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_qsa_idx_update_tail, dim3(1), dim3(128), 0, st,
        k_idx_tail, k_idx_raw_in, base_pos, nullptr, accepted_len);
    return static_cast<int>(hipGetLastError());
}

int qwen4_qsa_indexer_topk(
    const float* q_idx_rot,
    const void* k_idx_pooled_cache,
    int32_t* out_selected_blocks,
    int32_t* out_n_selected,
    void* workspace,
    int idx_kv_type,
    int M,
    int base_pos,
    int top_k_blocks,
    qwen4_stream_t stream
) {
    if (!q_idx_rot || !k_idx_pooled_cache || !out_selected_blocks || !out_n_selected ||
        M <= 0 || base_pos < 0 || top_k_blocks <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);

    // Prefill (M > 8): 64x64 FP16 WMMA indexer scoring + bounded 512-token slicing (caps d_qsa_idx_ws <= 128 MiB!)
    if (M > 8) {
        if (idx_kv_type != QWEN4_KV_F16 && idx_kv_type != QWEN4_KV_Q8_0) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        constexpr int IDX_SLICE_M = 512;
        for (int m_off = 0; m_off < M; m_off += IDX_SLICE_M) {
            const int m_cur            = (M - m_off < IDX_SLICE_M) ? (M - m_off) : IDX_SLICE_M;
            const int slice_base_pos   = base_pos + m_off;
            const int slice_max_blocks = (slice_base_pos + m_cur) >> 2;
            const float* q_slice       = q_idx_rot + size_t(m_off) * (QSA_IDX_HEADS * QSA_IDX_DIM);
            int32_t* sel_slice         = out_selected_blocks + size_t(m_off) * top_k_blocks;
            int32_t* nsel_slice        = out_n_selected + m_off;

            if (slice_max_blocks > top_k_blocks) {
                if (!workspace) return static_cast<int>(hipErrorInvalidValue);
                auto* scores = static_cast<float*>(workspace);
                dim3 wgrid((slice_max_blocks + 63) / 64, (m_cur + 63) / 64);
                if (idx_kv_type == QWEN4_KV_F16) {
                    hipLaunchKernelGGL((k_qsa_idx_score_wmma<QWEN4_KV_F16>), wgrid, dim3(256), 0, st,
                        q_slice, k_idx_pooled_cache, scores, m_cur, slice_base_pos, slice_max_blocks);
                } else {
                    hipLaunchKernelGGL((k_qsa_idx_score_wmma<QWEN4_KV_Q8_0>), wgrid, dim3(256), 0, st,
                        q_slice, k_idx_pooled_cache, scores, m_cur, slice_base_pos, slice_max_blocks);
                }
                int rc = static_cast<int>(hipGetLastError());
                if (rc != 0) return rc;
            }

            hipLaunchKernelGGL((k_qsa_idx_radix_topk<false>), dim3(m_cur), dim3(256), 0, st,
                static_cast<const float*>(workspace), sel_slice, nsel_slice,
                slice_base_pos, nullptr, slice_max_blocks, top_k_blocks);
            int rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;
        }
        return 0;
    }

    const int max_blocks = (base_pos + M) >> 2;

    if (max_blocks > top_k_blocks) {
        if (!workspace) return static_cast<int>(hipErrorInvalidValue);
        auto* scores = static_cast<float*>(workspace);
        const int raw_gx = (max_blocks + 7) / 8;
        const int gx = (raw_gx < 160) ? raw_gx : 160;

        if (idx_kv_type == QWEN4_KV_F16) {
            if (M == 1) {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_F16, 1>), dim3(gx, 1), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_F16, 4>), dim3(gx, (M + 3) / 4), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks);
            }
        } else if (idx_kv_type == QWEN4_KV_Q8_0) {
            if (M == 1) {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_Q8_0, 1>), dim3(gx, 1), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_Q8_0, 4>), dim3(gx, (M + 3) / 4), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks);
            }
        } else {
            return static_cast<int>(hipErrorInvalidValue);
        }
        int rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    hipLaunchKernelGGL((k_qsa_idx_radix_topk<false>), dim3(M), dim3(256), 0, st,
        static_cast<const float*>(workspace), out_selected_blocks, out_n_selected,
        base_pos, nullptr, max_blocks, top_k_blocks);
    return static_cast<int>(hipGetLastError());
}

int qwen4_qsa_sparse_attn(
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
    qwen4_stream_t stream
) {
    if (!q_rot || !k_cache || !v_cache || !attn_out || M <= 0 || base_pos < 0 || top_k_blocks <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (kv_type != QWEN4_KV_F16 && kv_type != QWEN4_KV_Q8_0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);

    const bool use_sparse = (selected_blocks_opt != nullptr && n_selected_opt != nullptr &&
                             (base_pos + M) > (top_k_blocks * 4 + 3));

    // Fast WMMA tiled prefill path for dense causal attention when M >= 16
    if (!use_sparse && M >= 16) {
        dim3 grid((M + 31) / 32, QSA_Q_HEADS);
        if (kv_type == QWEN4_KV_F16) {
            hipLaunchKernelGGL((k_qsa_dense_prefill_wmma<QWEN4_KV_F16>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, attn_out, M, base_pos);
        } else {
            hipLaunchKernelGGL((k_qsa_dense_prefill_wmma<QWEN4_KV_Q8_0>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, attn_out, M, base_pos);
        }
        return static_cast<int>(hipGetLastError());
    }

    // Fast GQA-12 FP16 WMMA sparse prefill path when M > 8 (6-7x faster than scalar splitk!)
    if (use_sparse && M > 8) {
        dim3 grid(M, QSA_KV_HEADS);
        if (kv_type == QWEN4_KV_F16) {
            hipLaunchKernelGGL((k_qsa_sparse_prefill_gqa12_wmma<QWEN4_KV_F16>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                attn_out, base_pos, top_k_blocks);
        } else {
            hipLaunchKernelGGL((k_qsa_sparse_prefill_gqa12_wmma<QWEN4_KV_Q8_0>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                attn_out, base_pos, top_k_blocks);
        }
        return static_cast<int>(hipGetLastError());
    }

    // Choose Split-K count to saturate 40 CUs on gfx1151 cleanly
    const int max_attend = use_sparse ? (top_k_blocks * 4 + 3) : (base_pos + M);
    int n_splits = 1;
    if (workspace_opt != nullptr && max_attend >= 256) {
        const size_t need = qwen4_qsa_attn_workspace_bytes(M);
        if (workspace_bytes >= need) {
            int target = (M == 1) ? 20 : ((M <= 4) ? 8 : ((M <= 8) ? 4 : 1));
            int cap_by_len = max_attend / 64;
            n_splits = max(1, min(QSA_MAX_SPLITS, min(target, cap_by_len)));
        }
    }

    float* partial_o = nullptr;
    float* partial_m = nullptr;
    float* partial_l = nullptr;
    if (n_splits > 1) {
        const size_t mh_splits = size_t(M) * QSA_Q_HEADS * n_splits;
        const size_t s_o = align_up_256(mh_splits * QSA_HEAD_DIM * sizeof(float));
        const size_t s_m = align_up_256(mh_splits * sizeof(float));
        auto* base = static_cast<uint8_t*>(workspace_opt);
        partial_o = reinterpret_cast<float*>(base);
        partial_m = reinterpret_cast<float*>(base + s_o);
        partial_l = reinterpret_cast<float*>(base + s_o + s_m);
    }

    dim3 grid(M, QSA_KV_HEADS, n_splits);
    if (n_splits == 1) {
        if (kv_type == QWEN4_KV_F16) {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_F16, true, true>), grid, dim3(384), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                    attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_F16, false, true>), grid, dim3(384), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr,
                    attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1);
            }
        } else {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_Q8_0, true, true>), grid, dim3(384), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                    attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_Q8_0, false, true>), grid, dim3(384), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr,
                    attn_out, nullptr, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1);
            }
        }
        return static_cast<int>(hipGetLastError());
    } else {
        if (kv_type == QWEN4_KV_F16) {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_F16, true, false>), grid, dim3(384), 0, st,
                    q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                    nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_F16, false, false>), grid, dim3(384), 0, st,
                    q_rot, nullptr, k_cache, v_cache, nullptr, nullptr,
                    nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits);
            }
        } else {
            if (use_sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_Q8_0, true, false>), grid, dim3(384), 0, st,
                    q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                    nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_Q8_0, false, false>), grid, dim3(384), 0, st,
                    q_rot, nullptr, k_cache, v_cache, nullptr, nullptr,
                    nullptr, partial_o, partial_m, partial_l, base_pos, nullptr, top_k_blocks, n_splits);
            }
        }
        int rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        hipLaunchKernelGGL(k_qsa_splitk_reduce, dim3(M, QSA_Q_HEADS), dim3(256), 0, st,
            partial_o, partial_m, partial_l, gate_opt, attn_out, n_splits);
        return static_cast<int>(hipGetLastError());
    }
}

// ============================================================================
// 5. HIP-Graph-Safe M=1 Device-Pos QSA C ABI (Fixed Launch Topology!)
// ============================================================================
int qwen4_qsa_prep_and_store_graph(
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
    qwen4_stream_t stream
) {
    if (!d_pos || (!q_full && !q_idx_in)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    int rc = 0;

    if (q_full != nullptr) {
        if (!k_in || !v_in || !q_norm_w || !k_norm_w ||
            !q_rot_out || !gate_out || !k_cache || !v_cache) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        dim3 main_grid(1, QSA_Q_HEADS + QSA_KV_HEADS);
        if (kv_type == QWEN4_KV_F16) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4_KV_F16>), main_grid, dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
                q_rot_out, gate_out, k_cache, v_cache, 1, 0, d_pos, eps);
        } else if (kv_type == QWEN4_KV_Q8_0) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4_KV_Q8_0>), main_grid, dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
                q_rot_out, gate_out, k_cache, v_cache, 1, 0, d_pos, eps);
        } else {
            return static_cast<int>(hipErrorInvalidValue);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    if (q_idx_in != nullptr) {
        if (!k_idx_raw_in || !idx_q_norm_w || !idx_k_norm_w || !q_idx_rot_out ||
            !k_idx_pooled_cache || !k_idx_tail) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        // 1. Indexer Q norm + IMRoPE (M=1 fixed)
        hipLaunchKernelGGL((k_qsa_idx_q_prep<false>), dim3(1, QSA_IDX_HEADS), dim3(128), 0, st,
            q_idx_in, idx_q_norm_w, pos_4d, q_idx_rot_out, 1, 0, d_pos, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        // 2. Always launch pool kernel with dim3(1): early-returns on device if ((*d_pos + 1) & 3) != 0!
        if (idx_kv_type == QWEN4_KV_F16) {
            hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4_KV_F16>), dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, 0, 0, d_pos, eps);
        } else if (idx_kv_type == QWEN4_KV_Q8_0) {
            hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4_KV_Q8_0>), dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache, 0, 0, d_pos, eps);
        } else {
            return static_cast<int>(hipErrorInvalidValue);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        // 3. Update partial tail buffer (0..3 tokens) after block pooling completes
        if (update_tail) {
            hipLaunchKernelGGL(k_qsa_idx_update_tail, dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, 0, d_pos, 1);
            rc = static_cast<int>(hipGetLastError());
        }
    }
    return rc;
}

int qwen4_qsa_indexer_topk_graph(
    const float* q_idx_rot,
    const void* k_idx_pooled_cache,
    int32_t* out_selected_blocks,
    int32_t* out_n_selected,
    void* workspace,
    int idx_kv_type,
    const int32_t* d_pos,
    int top_k_blocks,
    qwen4_stream_t stream
) {
    if (!q_idx_rot || !k_idx_pooled_cache || !out_selected_blocks || !out_n_selected ||
        !workspace || !d_pos || top_k_blocks <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    auto* scores = static_cast<float*>(workspace);

    if (idx_kv_type == QWEN4_KV_F16) {
        hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_F16, 1>), dim3(160, 1), dim3(256), 0, st,
            q_idx_rot, k_idx_pooled_cache, scores, 1, 0, d_pos, 0, top_k_blocks);
    } else if (idx_kv_type == QWEN4_KV_Q8_0) {
        hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_Q8_0, 1>), dim3(160, 1), dim3(256), 0, st,
            q_idx_rot, k_idx_pooled_cache, scores, 1, 0, d_pos, 0, top_k_blocks);
    } else {
        return static_cast<int>(hipErrorInvalidValue);
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL((k_qsa_idx_radix_topk<false>), dim3(1), dim3(256), 0, st,
        scores, out_selected_blocks, out_n_selected, 0, d_pos, 0, top_k_blocks);
    return static_cast<int>(hipGetLastError());
}

int qwen4_qsa_sparse_attn_graph(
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
    qwen4_stream_t stream
) {
    if (!q_rot || !k_cache || !v_cache || !attn_out || !d_pos ||
        top_k_blocks <= 0 || fixed_n_splits <= 0 || fixed_n_splits > QSA_MAX_SPLITS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (kv_type != QWEN4_KV_F16 && kv_type != QWEN4_KV_Q8_0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool sparse = (use_sparse != 0);
    if (sparse && (!selected_blocks_opt || !n_selected_opt)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    dim3 grid(1, QSA_KV_HEADS, fixed_n_splits);

    if (fixed_n_splits == 1) {
        if (kv_type == QWEN4_KV_F16) {
            if (sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_F16, true, true>), grid, dim3(384), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                    attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_F16, false, true>), grid, dim3(384), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr,
                    attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            }
        } else {
            if (sparse) {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_Q8_0, true, true>), grid, dim3(384), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                    attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            } else {
                hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_Q8_0, false, true>), grid, dim3(384), 0, st,
                    q_rot, gate_opt, k_cache, v_cache, nullptr, nullptr,
                    attn_out, nullptr, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t need = qwen4_qsa_attn_workspace_bytes(1);
    if (!workspace_opt || workspace_bytes < need) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t mh_splits = size_t(QSA_Q_HEADS) * fixed_n_splits;
    const size_t s_o = align_up_256(mh_splits * QSA_HEAD_DIM * sizeof(float));
    const size_t s_m = align_up_256(mh_splits * sizeof(float));
    auto* base = static_cast<uint8_t*>(workspace_opt);
    float* partial_o = reinterpret_cast<float*>(base);
    float* partial_m = reinterpret_cast<float*>(base + s_o);
    float* partial_l = reinterpret_cast<float*>(base + s_o + s_m);

    if (kv_type == QWEN4_KV_F16) {
        if (sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_F16, true, false>), grid, dim3(384), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, fixed_n_splits);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_F16, false, false>), grid, dim3(384), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr,
                nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, fixed_n_splits);
        }
    } else {
        if (sparse) {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_Q8_0, true, false>), grid, dim3(384), 0, st,
                q_rot, nullptr, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, fixed_n_splits);
        } else {
            hipLaunchKernelGGL((k_qsa_gqa_splitk<QWEN4_KV_Q8_0, false, false>), grid, dim3(384), 0, st,
                q_rot, nullptr, k_cache, v_cache, nullptr, nullptr,
                nullptr, partial_o, partial_m, partial_l, 0, d_pos, top_k_blocks, fixed_n_splits);
        }
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL(k_qsa_splitk_reduce, dim3(1, QSA_Q_HEADS), dim3(256), 0, st,
        partial_o, partial_m, partial_l, gate_opt, attn_out, fixed_n_splits);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 6. Paged KV (page_size=64 -> 16 pooled indexer blocks/page) & Batched B<=8 C ABIs
// ============================================================================

int qwen4_ple_forward_batched(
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
    qwen4_stream_t stream
) {
    if (!hidden || !ple_emb || !w_ple_key || !w_ple_value ||
        !w_norm_key || !w_norm_query || !w_norm_conv || !w_conv1d ||
        !conv_hist_pool || !d_slot_ids || !out_hc || !workspace ||
        B <= 0 || B > 8 || hc <= 0 || n_embd <= 0 || kern <= 0 || kern > 8 || dilation <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (conv_w_type != QWEN4_TYPE_F32 && conv_w_type != QWEN4_TYPE_F16 && conv_w_type != QWEN4_TYPE_BF16) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int hist = (kern - 1) * dilation;
    if (hist > 16) return static_cast<int>(hipErrorInvalidValue);

    auto st = reinterpret_cast<hipStream_t>(stream);
    const int hc_dim = hc * n_embd;

    const size_t s_key   = align_up_256(size_t(B) * hc_dim * sizeof(float));
    const size_t s_val   = align_up_256(size_t(B) * n_embd * sizeof(float));
    const size_t s_gated = align_up_256(size_t(B) * hc_dim * sizeof(float));
    auto* base  = static_cast<uint8_t*>(workspace);
    auto* key   = reinterpret_cast<float*>(base);
    auto* val   = reinterpret_cast<float*>(base + s_key);
    auto* gated = reinterpret_cast<float*>(base + s_key + s_val);
    auto* norm  = reinterpret_cast<float*>(base + s_key + s_val + s_gated);

    const bool key_q8 = (n_embd & 31) == 0
        && ops_type_supports_q8_1(key_type)
        && (B > 1 || qwen4_native_type_is_supported(key_type));
    const bool val_q8 = (n_embd & 31) == 0
        && ops_type_supports_q8_1(val_type)
        && (B > 1 || qwen4_native_type_is_supported(val_type));
    int rc = 0;
    if (key_q8 || val_q8) {
        // Reuse `gated` scratch (`B * hc * n_embd * 4 B >= B * (n_embd/32) * 40 B`) before k_ple_gate_and_norm.
        rc = qwen4_quantize_x_q8_1(ple_emb, gated, B, n_embd, stream);
        if (rc != 0) return rc;
    }
    rc = key_q8
        ? ops_gemm_q8_1(w_ple_key, key_type, gated, key, B, hc_dim, n_embd, 0, stream)
        : ops_gemm_f32(w_ple_key, key_type, ple_emb, key, B, hc_dim, n_embd, 0, stream);
    if (rc != 0) return rc;
    rc = val_q8
        ? ops_gemm_q8_1(w_ple_value, val_type, gated, val, B, n_embd, n_embd, 0, stream)
        : ops_gemm_f32(w_ple_value, val_type, ple_emb, val, B, n_embd, n_embd, 0, stream);
    if (rc != 0) return rc;

    hipLaunchKernelGGL(k_ple_gate_and_norm, dim3(B, hc), dim3(256), 0, st,
        hidden, key, val, w_norm_key, w_norm_query, w_norm_conv, gated, norm, hc, n_embd, eps);
    rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL(k_ple_dilated_conv_add_update_batched, dim3((hc_dim + 255) / 256, B), dim3(256), 0, st,
        hidden, gated, norm, w_conv1d, conv_w_type, conv_hist_pool, hist_slot_stride_floats,
        d_slot_ids, out_hc, B, hc_dim, kern, dilation, hist, update_hist ? 1 : 0);
    return static_cast<int>(hipGetLastError());
}

int qwen4_deltanet_conv1d_batched(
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
    qwen4_stream_t stream
) {
    if (!qkv_mixed || !conv_w || !conv_hist_pool || !d_slot_ids || !conv_out ||
        conv_dim <= 0 || B <= 0 || B > 8) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_dn_conv1d_batched, dim3((conv_dim + 255) / 256, B), dim3(256), 0, st,
        qkv_mixed, conv_w, conv_hist_pool, hist_slot_stride_floats, hist_layer_off_floats,
        d_slot_ids, conv_out, conv_dim, B, update_hist ? 1 : 0);
    return static_cast<int>(hipGetLastError());
}

int qwen4_deltanet_decode_batched(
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
    qwen4_stream_t stream
) {
    if (!conv_out || !alpha_raw || !beta_raw || !ssm_dt_bias || !ssm_a ||
        !state_pool || !d_slot_ids || !core_out || B <= 0 || B > 8) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (z_gate != nullptr && ssm_norm_w == nullptr) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    dim3 grid(DN_V_HEADS, 8, B);
    if (state_is_f16) {
        if (update_state) {
            hipLaunchKernelGGL((k_dn_recurrence_batched<true, true>), grid, dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state_pool,
                state_slot_stride_bytes, state_layer_off_bytes, d_slot_ids, core_out, B, eps);
        } else {
            hipLaunchKernelGGL((k_dn_recurrence_batched<true, false>), grid, dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state_pool,
                state_slot_stride_bytes, state_layer_off_bytes, d_slot_ids, core_out, B, eps);
        }
    } else {
        if (update_state) {
            hipLaunchKernelGGL((k_dn_recurrence_batched<false, true>), grid, dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state_pool,
                state_slot_stride_bytes, state_layer_off_bytes, d_slot_ids, core_out, B, eps);
        } else {
            hipLaunchKernelGGL((k_dn_recurrence_batched<false, false>), grid, dim3(128), 0, st,
                conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state_pool,
                state_slot_stride_bytes, state_layer_off_bytes, d_slot_ids, core_out, B, eps);
        }
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (z_gate != nullptr) {
        hipLaunchKernelGGL(k_dn_ssm_norm_sigmoid_inplace, dim3(DN_V_HEADS, (B + 3) / 4), dim3(128), 0, st,
            core_out, z_gate, ssm_norm_w, B, eps);
        rc = static_cast<int>(hipGetLastError());
    }
    return rc;
}

int qwen4_qsa_prep_and_store_paged(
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
    qwen4_stream_t stream
) {
    if (!d_block_table) {
        return qwen4_qsa_prep_and_store(
            q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_rot_out, gate_out, k_cache, v_cache,
            q_idx_in, k_idx_raw_in, idx_q_norm_w, idx_k_norm_w, q_idx_rot_out, k_idx_pooled_cache,
            k_idx_tail, kv_type, idx_kv_type, M, base_pos, eps, update_tail, stream);
    }
    if (M <= 0 || base_pos < 0 || (!q_full && !q_idx_in)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    int rc = 0;

    if (q_full != nullptr) {
        if (!k_in || !v_in || !q_norm_w || !k_norm_w ||
            !q_rot_out || !gate_out || !k_cache || !v_cache) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        dim3 main_grid(M, QSA_Q_HEADS + QSA_KV_HEADS);
        if (kv_type == QWEN4_KV_F16) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4_KV_F16, true, false>), main_grid, dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
                q_rot_out, gate_out, k_cache, v_cache, M, base_pos, nullptr, eps, d_block_table, 0);
        } else if (kv_type == QWEN4_KV_Q8_0) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4_KV_Q8_0, true, false>), main_grid, dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
                q_rot_out, gate_out, k_cache, v_cache, M, base_pos, nullptr, eps, d_block_table, 0);
        } else {
            return static_cast<int>(hipErrorInvalidValue);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    if (q_idx_in != nullptr) {
        if (!k_idx_raw_in || !idx_q_norm_w || !idx_k_norm_w || !q_idx_rot_out ||
            !k_idx_pooled_cache || !k_idx_tail) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        hipLaunchKernelGGL((k_qsa_idx_q_prep<false>), dim3(M, QSA_IDX_HEADS), dim3(128), 0, st,
            q_idx_in, idx_q_norm_w, pos_4d, q_idx_rot_out, M, base_pos, nullptr, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        const int first_blk = base_pos >> 2;
        const int end_blk   = (base_pos + M) >> 2;
        const int n_new_blk = end_blk - first_blk;
        if (n_new_blk > 0) {
            if (idx_kv_type == QWEN4_KV_F16) {
                hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4_KV_F16, true, false>), dim3(n_new_blk), dim3(128), 0, st,
                    k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache,
                    first_blk, base_pos, nullptr, eps, d_block_table, 0, nullptr, 0, 0);
            } else if (idx_kv_type == QWEN4_KV_Q8_0) {
                hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4_KV_Q8_0, true, false>), dim3(n_new_blk), dim3(128), 0, st,
                    k_idx_tail, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache,
                    first_blk, base_pos, nullptr, eps, d_block_table, 0, nullptr, 0, 0);
            } else {
                return static_cast<int>(hipErrorInvalidValue);
            }
            rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;
        }

        if (update_tail) {
            hipLaunchKernelGGL(k_qsa_idx_update_tail, dim3(1), dim3(128), 0, st,
                k_idx_tail, k_idx_raw_in, base_pos, nullptr, M);
            rc = static_cast<int>(hipGetLastError());
        }
    }
    return rc;
}

int qwen4_qsa_prep_and_store_batched(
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
    qwen4_stream_t stream
) {
    if (!d_block_tables || !d_pos || !d_slot_ids || B <= 0 || B > 8 || max_pages_per_seq <= 0 ||
        (!q_full && !q_idx_in)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    int rc = 0;

    if (q_full != nullptr) {
        if (!k_in || !v_in || !q_norm_w || !k_norm_w ||
            !q_rot_out || !gate_out || !k_cache || !v_cache) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        dim3 main_grid(B, QSA_Q_HEADS + QSA_KV_HEADS);
        if (kv_type == QWEN4_KV_F16) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4_KV_F16, true, true>), main_grid, dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, nullptr,
                q_rot_out, gate_out, k_cache, v_cache, B, 0, d_pos, eps, d_block_tables, max_pages_per_seq);
        } else if (kv_type == QWEN4_KV_Q8_0) {
            hipLaunchKernelGGL((k_qsa_main_prep<QWEN4_KV_Q8_0, true, true>), main_grid, dim3(256), 0, st,
                q_full, k_in, v_in, q_norm_w, k_norm_w, nullptr,
                q_rot_out, gate_out, k_cache, v_cache, B, 0, d_pos, eps, d_block_tables, max_pages_per_seq);
        } else {
            return static_cast<int>(hipErrorInvalidValue);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    if (q_idx_in != nullptr) {
        if (!k_idx_raw_in || !idx_q_norm_w || !idx_k_norm_w || !q_idx_rot_out ||
            !k_idx_pooled_cache || !k_idx_tail_pool) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        hipLaunchKernelGGL((k_qsa_idx_q_prep<true>), dim3(B, QSA_IDX_HEADS), dim3(128), 0, st,
            q_idx_in, idx_q_norm_w, nullptr, q_idx_rot_out, B, 0, d_pos, eps);
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        if (idx_kv_type == QWEN4_KV_F16) {
            hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4_KV_F16, true, true>), dim3(B), dim3(128), 0, st,
                k_idx_tail_pool, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache,
                0, 0, d_pos, eps, d_block_tables, max_pages_per_seq, d_slot_ids,
                tail_slot_stride_floats, tail_layer_off_floats);
        } else if (idx_kv_type == QWEN4_KV_Q8_0) {
            hipLaunchKernelGGL((k_qsa_idx_pool_blocks<QWEN4_KV_Q8_0, true, true>), dim3(B), dim3(128), 0, st,
                k_idx_tail_pool, k_idx_raw_in, idx_k_norm_w, k_idx_pooled_cache,
                0, 0, d_pos, eps, d_block_tables, max_pages_per_seq, d_slot_ids,
                tail_slot_stride_floats, tail_layer_off_floats);
        } else {
            return static_cast<int>(hipErrorInvalidValue);
        }
        rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;

        if (update_tail) {
            hipLaunchKernelGGL(k_qsa_idx_update_tail_batched, dim3(B), dim3(128), 0, st,
                k_idx_tail_pool, tail_slot_stride_floats, tail_layer_off_floats,
                k_idx_raw_in, d_pos, d_slot_ids, B);
            rc = static_cast<int>(hipGetLastError());
        }
    }
    return rc;
}

int qwen4_qsa_indexer_topk_paged(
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
    qwen4_stream_t stream
) {
    if (!d_block_table) {
        return qwen4_qsa_indexer_topk(
            q_idx_rot, k_idx_pooled_cache, out_selected_blocks, out_n_selected,
            workspace, idx_kv_type, M, base_pos, top_k_blocks, stream);
    }
    if (!q_idx_rot || !k_idx_pooled_cache || !out_selected_blocks || !out_n_selected ||
        M <= 0 || base_pos < 0 || top_k_blocks <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);

    if (M > 8) {
        if (idx_kv_type != QWEN4_KV_F16 && idx_kv_type != QWEN4_KV_Q8_0) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        constexpr int IDX_SLICE_M = 512;
        for (int m_off = 0; m_off < M; m_off += IDX_SLICE_M) {
            const int m_cur            = (M - m_off < IDX_SLICE_M) ? (M - m_off) : IDX_SLICE_M;
            const int slice_base_pos   = base_pos + m_off;
            const int slice_max_blocks = (slice_base_pos + m_cur) >> 2;
            const float* q_slice       = q_idx_rot + size_t(m_off) * (QSA_IDX_HEADS * QSA_IDX_DIM);
            int32_t* sel_slice         = out_selected_blocks + size_t(m_off) * top_k_blocks;
            int32_t* nsel_slice        = out_n_selected + m_off;

            if (slice_max_blocks > top_k_blocks) {
                if (!workspace) return static_cast<int>(hipErrorInvalidValue);
                auto* scores = static_cast<float*>(workspace);
                dim3 wgrid((slice_max_blocks + 63) / 64, (m_cur + 63) / 64);
                if (idx_kv_type == QWEN4_KV_F16) {
                    hipLaunchKernelGGL((k_qsa_idx_score_wmma<QWEN4_KV_F16, true>), wgrid, dim3(256), 0, st,
                        q_slice, k_idx_pooled_cache, scores, m_cur, slice_base_pos, slice_max_blocks, d_block_table);
                } else {
                    hipLaunchKernelGGL((k_qsa_idx_score_wmma<QWEN4_KV_Q8_0, true>), wgrid, dim3(256), 0, st,
                        q_slice, k_idx_pooled_cache, scores, m_cur, slice_base_pos, slice_max_blocks, d_block_table);
                }
                int rc = static_cast<int>(hipGetLastError());
                if (rc != 0) return rc;
            }

            hipLaunchKernelGGL((k_qsa_idx_radix_topk<false>), dim3(m_cur), dim3(256), 0, st,
                static_cast<const float*>(workspace), sel_slice, nsel_slice,
                slice_base_pos, nullptr, slice_max_blocks, top_k_blocks);
            int rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;
        }
        return 0;
    }

    const int max_blocks = (base_pos + M) >> 2;
    if (max_blocks > top_k_blocks) {
        if (!workspace) return static_cast<int>(hipErrorInvalidValue);
        auto* scores = static_cast<float*>(workspace);
        const int raw_gx = (max_blocks + 7) / 8;
        const int gx = (raw_gx < 160) ? raw_gx : 160;

        if (idx_kv_type == QWEN4_KV_F16) {
            if (M == 1) {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_F16, 1, true, false>), dim3(gx, 1), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks, d_block_table, 0);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_F16, 4, true, false>), dim3(gx, (M + 3) / 4), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks, d_block_table, 0);
            }
        } else if (idx_kv_type == QWEN4_KV_Q8_0) {
            if (M == 1) {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_Q8_0, 1, true, false>), dim3(gx, 1), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks, d_block_table, 0);
            } else {
                hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_Q8_0, 4, true, false>), dim3(gx, (M + 3) / 4), dim3(256), 0, st,
                    q_idx_rot, k_idx_pooled_cache, scores, M, base_pos, nullptr, max_blocks, top_k_blocks, d_block_table, 0);
            }
        } else {
            return static_cast<int>(hipErrorInvalidValue);
        }
        int rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
    }

    hipLaunchKernelGGL((k_qsa_idx_radix_topk<false>), dim3(M), dim3(256), 0, st,
        static_cast<const float*>(workspace), out_selected_blocks, out_n_selected,
        base_pos, nullptr, max_blocks, top_k_blocks);
    return static_cast<int>(hipGetLastError());
}

int qwen4_qsa_indexer_topk_batched(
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
    qwen4_stream_t stream
) {
    if (!q_idx_rot || !k_idx_pooled_cache || !d_block_tables || !d_pos ||
        !out_selected_blocks || !out_n_selected || !workspace ||
        B <= 0 || B > 8 || max_pages_per_seq <= 0 || score_row_stride <= 0 || top_k_blocks <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    auto* scores = static_cast<float*>(workspace);
    const int gx = (B == 1) ? 160 : ((B <= 2) ? 80 : 40);

    if (idx_kv_type == QWEN4_KV_F16) {
        hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_F16, 1, true, true>), dim3(gx, B), dim3(256), 0, st,
            q_idx_rot, k_idx_pooled_cache, scores, B, 0, d_pos, score_row_stride, top_k_blocks,
            d_block_tables, max_pages_per_seq);
    } else if (idx_kv_type == QWEN4_KV_Q8_0) {
        hipLaunchKernelGGL((k_qsa_idx_score<QWEN4_KV_Q8_0, 1, true, true>), dim3(gx, B), dim3(256), 0, st,
            q_idx_rot, k_idx_pooled_cache, scores, B, 0, d_pos, score_row_stride, top_k_blocks,
            d_block_tables, max_pages_per_seq);
    } else {
        return static_cast<int>(hipErrorInvalidValue);
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL((k_qsa_idx_radix_topk<true>), dim3(B), dim3(256), 0, st,
        scores, out_selected_blocks, out_n_selected, 0, d_pos, score_row_stride, top_k_blocks);
    return static_cast<int>(hipGetLastError());
}

int qwen4_qsa_sparse_attn_paged(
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
    qwen4_stream_t stream
) {
    if (!d_block_table) {
        return qwen4_qsa_sparse_attn(
            q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt, attn_out,
            workspace_opt, workspace_bytes, kv_type, M, base_pos, top_k_blocks, stream);
    }
    if (!q_rot || !k_cache || !v_cache || !attn_out || M <= 0 || base_pos < 0 || top_k_blocks <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (kv_type != QWEN4_KV_F16 && kv_type != QWEN4_KV_Q8_0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    const bool use_sparse = (selected_blocks_opt != nullptr && n_selected_opt != nullptr &&
                             (base_pos + M) > (top_k_blocks * 4 + 3));

    if (!use_sparse && M >= 16) {
        dim3 grid((M + 31) / 32, QSA_Q_HEADS);
        if (kv_type == QWEN4_KV_F16) {
            hipLaunchKernelGGL((k_qsa_dense_prefill_wmma<QWEN4_KV_F16, true>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, attn_out, M, base_pos, d_block_table);
        } else {
            hipLaunchKernelGGL((k_qsa_dense_prefill_wmma<QWEN4_KV_Q8_0, true>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, attn_out, M, base_pos, d_block_table);
        }
        return static_cast<int>(hipGetLastError());
    }

    if (use_sparse && M > 8) {
        dim3 grid(M, QSA_KV_HEADS);
        if (kv_type == QWEN4_KV_F16) {
            hipLaunchKernelGGL((k_qsa_sparse_prefill_gqa12_wmma<QWEN4_KV_F16, true>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                attn_out, base_pos, top_k_blocks, d_block_table);
        } else {
            hipLaunchKernelGGL((k_qsa_sparse_prefill_gqa12_wmma<QWEN4_KV_Q8_0, true>), grid, dim3(128), 0, st,
                q_rot, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
                attn_out, base_pos, top_k_blocks, d_block_table);
        }
        return static_cast<int>(hipGetLastError());
    }

    const int max_attend = use_sparse ? (top_k_blocks * 4 + 3) : (base_pos + M);
    int n_splits = 1;
    if (workspace_opt != nullptr && max_attend >= 256) {
        const size_t need = qwen4_qsa_attn_workspace_bytes(M);
        if (workspace_bytes >= need) {
            int target = (M == 1) ? 20 : ((M <= 4) ? 8 : ((M <= 8) ? 4 : 1));
            int cap_by_len = max_attend / 64;
            n_splits = max(1, min(QSA_MAX_SPLITS, min(target, cap_by_len)));
        }
    }

    float* partial_o = nullptr;
    float* partial_m = nullptr;
    float* partial_l = nullptr;
    if (n_splits > 1) {
        const size_t mh_splits = size_t(M) * QSA_Q_HEADS * n_splits;
        const size_t s_o = align_up_256(mh_splits * QSA_HEAD_DIM * sizeof(float));
        const size_t s_m = align_up_256(mh_splits * sizeof(float));
        auto* base = static_cast<uint8_t*>(workspace_opt);
        partial_o = reinterpret_cast<float*>(base);
        partial_m = reinterpret_cast<float*>(base + s_o);
        partial_l = reinterpret_cast<float*>(base + s_o + s_m);
    }

    dim3 grid(M, QSA_KV_HEADS, n_splits);
#define LAUNCH_QSA_PAGED(KVT, SP, SS)                                                                   \
    hipLaunchKernelGGL((k_qsa_gqa_splitk<KVT, SP, SS, true, false>), grid, dim3(384), 0, st,            \
        q_rot, (SS) ? gate_opt : nullptr, k_cache, v_cache,                                             \
        (SP) ? selected_blocks_opt : nullptr, (SP) ? n_selected_opt : nullptr,                          \
        (SS) ? attn_out : nullptr, (SS) ? nullptr : partial_o, (SS) ? nullptr : partial_m,              \
        (SS) ? nullptr : partial_l, base_pos, nullptr, top_k_blocks, n_splits, d_block_table, 0)

    if (n_splits == 1) {
        if (kv_type == QWEN4_KV_F16) {
            if (use_sparse) LAUNCH_QSA_PAGED(QWEN4_KV_F16, true, true);
            else            LAUNCH_QSA_PAGED(QWEN4_KV_F16, false, true);
        } else {
            if (use_sparse) LAUNCH_QSA_PAGED(QWEN4_KV_Q8_0, true, true);
            else            LAUNCH_QSA_PAGED(QWEN4_KV_Q8_0, false, true);
        }
        return static_cast<int>(hipGetLastError());
    } else {
        if (kv_type == QWEN4_KV_F16) {
            if (use_sparse) LAUNCH_QSA_PAGED(QWEN4_KV_F16, true, false);
            else            LAUNCH_QSA_PAGED(QWEN4_KV_F16, false, false);
        } else {
            if (use_sparse) LAUNCH_QSA_PAGED(QWEN4_KV_Q8_0, true, false);
            else            LAUNCH_QSA_PAGED(QWEN4_KV_Q8_0, false, false);
        }
        int rc = static_cast<int>(hipGetLastError());
        if (rc != 0) return rc;
        hipLaunchKernelGGL(k_qsa_splitk_reduce, dim3(M, QSA_Q_HEADS), dim3(256), 0, st,
            partial_o, partial_m, partial_l, gate_opt, attn_out, n_splits);
        return static_cast<int>(hipGetLastError());
    }
#undef LAUNCH_QSA_PAGED
}

int qwen4_qsa_sparse_attn_batched(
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
    qwen4_stream_t stream
) {
    if (!q_rot || !k_cache || !v_cache || !d_block_tables || !d_pos || !attn_out ||
        B <= 0 || B > 8 || max_pages_per_seq <= 0 || top_k_blocks <= 0 ||
        fixed_n_splits <= 0 || fixed_n_splits > QSA_MAX_SPLITS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (kv_type != QWEN4_KV_F16 && kv_type != QWEN4_KV_Q8_0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool sparse = (use_sparse != 0);
    if (sparse && (!selected_blocks_opt || !n_selected_opt)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    dim3 grid(B, QSA_KV_HEADS, fixed_n_splits);

#define LAUNCH_QSA_BAT(KVT, SP, SS)                                                                     \
    hipLaunchKernelGGL((k_qsa_gqa_splitk<KVT, SP, SS, true, true>), grid, dim3(384), 0, st,             \
        q_rot, (SS) ? gate_opt : nullptr, k_cache, v_cache,                                             \
        (SP) ? selected_blocks_opt : nullptr, (SP) ? n_selected_opt : nullptr,                          \
        (SS) ? attn_out : nullptr, (SS) ? nullptr : partial_o, (SS) ? nullptr : partial_m,              \
        (SS) ? nullptr : partial_l, 0, d_pos, top_k_blocks, fixed_n_splits,                             \
        d_block_tables, max_pages_per_seq)

    if (fixed_n_splits == 1) {
        float* partial_o = nullptr;
        float* partial_m = nullptr;
        float* partial_l = nullptr;
        if (kv_type == QWEN4_KV_F16) {
            if (sparse) LAUNCH_QSA_BAT(QWEN4_KV_F16, true, true);
            else        LAUNCH_QSA_BAT(QWEN4_KV_F16, false, true);
        } else {
            if (sparse) LAUNCH_QSA_BAT(QWEN4_KV_Q8_0, true, true);
            else        LAUNCH_QSA_BAT(QWEN4_KV_Q8_0, false, true);
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t need = qwen4_qsa_attn_workspace_bytes(B);
    if (!workspace_opt || workspace_bytes < need) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t mh_splits = size_t(B) * QSA_Q_HEADS * fixed_n_splits;
    const size_t s_o = align_up_256(mh_splits * QSA_HEAD_DIM * sizeof(float));
    const size_t s_m = align_up_256(mh_splits * sizeof(float));
    auto* base = static_cast<uint8_t*>(workspace_opt);
    float* partial_o = reinterpret_cast<float*>(base);
    float* partial_m = reinterpret_cast<float*>(base + s_o);
    float* partial_l = reinterpret_cast<float*>(base + s_o + s_m);

    if (kv_type == QWEN4_KV_F16) {
        if (sparse) LAUNCH_QSA_BAT(QWEN4_KV_F16, true, false);
        else        LAUNCH_QSA_BAT(QWEN4_KV_F16, false, false);
    } else {
        if (sparse) LAUNCH_QSA_BAT(QWEN4_KV_Q8_0, true, false);
        else        LAUNCH_QSA_BAT(QWEN4_KV_Q8_0, false, false);
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    hipLaunchKernelGGL(k_qsa_splitk_reduce, dim3(B, QSA_Q_HEADS), dim3(256), 0, st,
        partial_o, partial_m, partial_l, gate_opt, attn_out, fixed_n_splits);
    return static_cast<int>(hipGetLastError());
#undef LAUNCH_QSA_BAT
}

} // extern "C"

namespace {

__global__ __launch_bounds__(256, 2)
void k_qwen4_sample_top256_pass1(
    const float* __restrict__ d_logits,
    float* __restrict__ d_part_max,
    uint32_t* __restrict__ d_part_argmax,
    uint32_t* __restrict__ d_out_packed,
    int V
) {
    const int split = int(blockIdx.x);
    const int row   = int(blockIdx.y);
    const int tid   = int(threadIdx.x);

    const float* logits = d_logits + size_t(row) * size_t(V);
    const int stride = QWEN4_SAMPLE_TOP256_SPLITS * 256;

    float best_v = -INFINITY;
    uint32_t best_id = 0xFFFFFFFFu;
    for (int i = split * 256 + tid; i < V; i += stride) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && uint32_t(i) < best_id)) {
            best_v = v;
            best_id = uint32_t(i);
        }
    }

    __shared__ float s_val[256];
    __shared__ uint32_t s_id[256];
    s_val[tid] = best_v;
    s_id[tid]  = best_id;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float ov = s_val[tid + off];
            const uint32_t oid = s_id[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oid < s_id[tid])) {
                s_val[tid] = ov;
                s_id[tid]  = oid;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_part_max[row * QWEN4_SAMPLE_TOP256_SPLITS + split]    = s_val[0];
        d_part_argmax[row * QWEN4_SAMPLE_TOP256_SPLITS + split] = s_id[0];
        if (split == 0) {
            uint32_t* row_out = d_out_packed + size_t(row) * QWEN4_SAMPLE_TOP256_ROW_WORDS;
            reinterpret_cast<float*>(row_out)[2] = 0.0f;
            row_out[3] = 0u;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_qwen4_sample_top256_pass2(
    const float* __restrict__ d_logits,
    const float* __restrict__ d_sample_params,
    const float* __restrict__ d_part_max,
    const uint32_t* __restrict__ d_part_argmax,
    uint32_t* __restrict__ d_out_packed,
    int V
) {
    const int split = int(blockIdx.x);
    const int row   = int(blockIdx.y);
    const int tid   = int(threadIdx.x);

    __shared__ float s_val[256];
    __shared__ uint32_t s_id[32];
    if (tid < QWEN4_SAMPLE_TOP256_SPLITS) {
        s_val[tid] = d_part_max[row * QWEN4_SAMPLE_TOP256_SPLITS + tid];
        s_id[tid]  = d_part_argmax[row * QWEN4_SAMPLE_TOP256_SPLITS + tid];
    }
    __syncthreads();

    for (int off = 16; off > 0; off >>= 1) {
        if (tid < off) {
            const float ov = s_val[tid + off];
            const uint32_t oid = s_id[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oid < s_id[tid])) {
                s_val[tid] = ov;
                s_id[tid]  = oid;
            }
        }
        __syncthreads();
    }

    const float g_max = s_val[0];
    const uint32_t g_argmax = (s_id[0] == 0xFFFFFFFFu) ? 0u : s_id[0];
    uint32_t* row_out = d_out_packed + size_t(row) * QWEN4_SAMPLE_TOP256_ROW_WORDS;
    if (split == 0 && tid == 0) {
        reinterpret_cast<float*>(row_out)[0] = g_max;
        row_out[1] = g_argmax;
    }

    const float temp = d_sample_params[row * 2 + 0];
    if (!(temp > 1e-6f) || !isfinite(g_max)) {
        return;
    }

    const float inv_temp = 1.0f / temp;
    const float cutoff   = g_max + d_sample_params[row * 2 + 1];
    const float* logits  = d_logits + size_t(row) * size_t(V);
    uint32_t* cand_ids   = row_out + 4;
    float* cand_vals     = reinterpret_cast<float*>(row_out + 4 + QWEN4_SAMPLE_TOP256_CAP);

    float local_sum = 0.0f;
    const int stride = QWEN4_SAMPLE_TOP256_SPLITS * 256;
    for (int i = split * 256 + tid; i < V; i += stride) {
        const float v = logits[i];
        const float scaled = (v - g_max) * inv_temp;
        if (scaled > -20.0f) {
            local_sum += expf(scaled);
            if (v >= cutoff) {
                if (*reinterpret_cast<const volatile uint32_t*>(row_out + 3) <= uint32_t(QWEN4_SAMPLE_TOP256_CAP)) {
                    const uint32_t pos = atomicAdd(row_out + 3, 1u);
                    if (pos < uint32_t(QWEN4_SAMPLE_TOP256_CAP)) {
                        cand_ids[pos]  = uint32_t(i);
                        cand_vals[pos] = v;
                    }
                }
            }
        }
    }

    __syncthreads();
    s_val[tid] = local_sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_val[tid] += s_val[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0 && s_val[0] > 0.0f) {
        atomicAdd(reinterpret_cast<float*>(row_out + 2), s_val[0]);
    }
}

} // anonymous namespace

extern "C" {

int qwen4_logits_sample_top256_batched(
    const float* d_logits,
    const float* d_sample_params,
    float* d_part_max,
    uint32_t* d_part_argmax,
    uint32_t* d_out_packed,
    int B,
    int V,
    qwen4_stream_t stream
) {
    if (!d_logits || !d_sample_params || !d_part_max || !d_part_argmax || !d_out_packed ||
        B <= 0 || B > 8 || V <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    const dim3 grid(QWEN4_SAMPLE_TOP256_SPLITS, B);
    hipLaunchKernelGGL(k_qwen4_sample_top256_pass1, grid, dim3(256), 0, st,
        d_logits, d_part_max, d_part_argmax, d_out_packed, V);
    hipLaunchKernelGGL(k_qwen4_sample_top256_pass2, grid, dim3(256), 0, st,
        d_logits, d_sample_params, d_part_max, d_part_argmax, d_out_packed, V);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
