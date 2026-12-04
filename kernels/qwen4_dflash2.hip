#include "qwen4_dflash2.h"
#include "qwen4exp_quant.h"
#include "qwen4exp_native_quant.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace {

// ============================================================================
// Constants & Vector Types (RadixArk/Qwen4-35B-A3B-Dflash2 on gfx1151)
// ============================================================================
constexpr int   DF_WAVE_SIZE      = 32;
constexpr float NEG_MASK_SCORE    = -1e30f;
constexpr float NEG_MASK_THRESH   = -1e29f;
constexpr float NEG_INF_SAFE      = -3.402823466e+38f;

constexpr int   DF_Q_HEADS        = QWEN4M_DFLASH_Q_HEADS;    // 16
constexpr int   DF_KV_HEADS       = QWEN4M_DFLASH_KV_HEADS;   // 2
constexpr int   DF_GQA_RATIO      = QWEN4M_DFLASH_GQA_RATIO;  // 8
constexpr int   DF_HEAD_DIM       = QWEN4M_DFLASH_HEAD_DIM;   // 128
constexpr float DF_SCALE          = 0.08838834764831845f;     // 1 / sqrt(128)
constexpr int   DF_MAX_SPLITS     = QWEN4M_DFLASH_MAX_SPLITS; // 32
constexpr int   DF_MAX_M          = QWEN4M_DFLASH_BLOCK_SIZE; // 8
constexpr int   DF_MAX_TREE       = 32;

constexpr int   SEL_RANK          = QWEN4M_DFLASH_SEL_RANK;   // 256
constexpr int   SEL_TOPK          = QWEN4M_DFLASH_SEL_TOPK;   // 16
constexpr int   LM_TOP16_WGS      = 160; // 4 WGs/CU x 40 CUs on gfx1151

static_assert(DF_Q_HEADS == 16 && DF_KV_HEADS == 2 && DF_GQA_RATIO == 8, "GQA=8 16Q/2KV");
static_assert(DF_HEAD_DIM == 128, "head_dim == 128");
static_assert(SEL_RANK == 256 && SEL_TOPK == 16, "rank-256 top-16 selector");

using Int4    = int      __attribute__((ext_vector_type(4)));
using Int8    = int      __attribute__((ext_vector_type(8)));
using Float8  = float    __attribute__((ext_vector_type(8)));
using Half16  = _Float16 __attribute__((ext_vector_type(16)));
using Half8   = _Float16 __attribute__((ext_vector_type(8)));
using Bf16_16 = short    __attribute__((ext_vector_type(16)));

// ============================================================================
// Self-Contained Quantization Block Layouts
// ============================================================================
struct __attribute__((packed)) df_block_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
struct __attribute__((packed)) df_block_q5_0 {
    uint16_t d;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
struct __attribute__((packed)) df_block_q5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
struct __attribute__((packed)) df_block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
struct __attribute__((packed)) df_block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
struct __attribute__((packed)) df_block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
struct __attribute__((packed)) df_block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
struct __attribute__((packed)) df_block_iq4_nl {
    uint16_t d;
    uint8_t  qs[16];
};

static_assert(sizeof(df_block_q4_0)   == 18,  "df_block_q4_0");
static_assert(sizeof(df_block_q5_0)   == 22,  "df_block_q5_0");
static_assert(sizeof(df_block_q5_1)   == 24,  "df_block_q5_1");
static_assert(sizeof(df_block_q8_0)   == 34,  "df_block_q8_0");
static_assert(sizeof(df_block_q4_K)   == 144, "df_block_q4_K");
static_assert(sizeof(df_block_q5_K)   == 176, "df_block_q5_K");
static_assert(sizeof(df_block_q6_K)   == 210, "df_block_q6_K");
static_assert(sizeof(df_block_iq4_nl) == 18,  "df_block_iq4_nl");

// Unified Q8_1 group: EXACT match to kernels/qwen38_gemm.hip, kernels/qwen4_ops.hip,
// and kernels/qwen4_q8_moe.hip (144 bytes / 128 elems, alignas(16)).
struct alignas(16) q8_1_group {
    int32_t qs[32]; // 4 x 32-elem sub-blocks; sub-block s at qs[s*8 .. s*8+7]
    float   d[4];   // FP32 scale for sub-block s = 0..3
};
static_assert(sizeof(q8_1_group) == 144, "q8_1_group must be 144 bytes");

struct alignas(8) Top16Pair {
    float    val;
    uint32_t id;
};
static_assert(sizeof(Top16Pair) == 8, "Top16Pair must be 8 bytes");

__device__ __constant__ int8_t DF_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Exact FP64 RoPE inverse frequencies for rope_theta = 1e7, head_dim = 128 (64 pairs):
//   freq[i] = (1e7)^(-2*i / 128) for i = 0..63
__device__ __constant__ double DF_ROPE_10M_FREQ_F64[64] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01, 4.69758881670649164e-01,
    3.65174127254837722e-01, 2.83873596475875456e-01, 2.20673406908458991e-01, 1.71543789634287902e-01,
    1.33352143216332403e-01, 1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02, 2.28757320031839559e-02,
    1.77827941003892293e-02, 1.38237222735789964e-02, 1.07460782832131743e-02, 8.35362546957826163e-03,
    6.49381631576211298e-03, 5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03, 1.11397385999480246e-03,
    8.65964323360065387e-04, 6.73170382414498242e-04, 5.23299114681494734e-04, 4.06794432108304740e-04,
    3.16227766016837939e-04, 2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05, 5.42469093701132573e-05,
    4.21696503428582224e-05, 3.27812115139345850e-05, 2.54829674797934641e-05, 1.98095677855033870e-05,
    1.53992652605949185e-05, 1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06, 2.64164832038609264e-06,
    2.05352502645714607e-06, 1.59633854428794220e-06, 1.24093776075171953e-06, 9.64661619911199141e-07,
    7.49894209332455848e-07, 5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07, 1.28639694493697462e-07
};

// ============================================================================
// Host & Device Helpers
// ============================================================================
static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

static size_t df_row_bytes(int qtype, int K) {
    if (K <= 0) return 0;
    switch (qtype) {
        case QWEN4_TYPE_F32:           return size_t(K) * 4u;
        case QWEN4_TYPE_F16:
        case QWEN4_TYPE_BF16:          return size_t(K) * 2u;
        case QWEN4_TYPE_Q4_0:          return (K % 32  == 0) ? size_t(K / 32)  * sizeof(df_block_q4_0) : 0;
        case QWEN4_TYPE_Q5_0:          return (K % 32  == 0) ? size_t(K / 32)  * sizeof(df_block_q5_0) : 0;
        case QWEN4_TYPE_Q5_1:          return (K % 32  == 0) ? size_t(K / 32)  * sizeof(df_block_q5_1) : 0;
        case QWEN4_TYPE_Q8_0:          return (K % 32  == 0) ? size_t(K / 32)  * sizeof(df_block_q8_0) : 0;
        case QWEN4_TYPE_IQ4_NL:        return (K % 32  == 0) ? size_t(K / 32)  * sizeof(df_block_iq4_nl) : 0;
        case QWEN4_TYPE_Q4_K:          return (K % 256 == 0) ? size_t(K / 256) * sizeof(df_block_q4_K) : 0;
        case QWEN4_TYPE_Q5_K:          return (K % 256 == 0) ? size_t(K / 256) * sizeof(df_block_q5_K) : 0;
        case QWEN4_TYPE_Q6_K:          return (K % 256 == 0) ? size_t(K / 256) * sizeof(df_block_q6_K) : 0;
        case QWEN4_TYPE_ABYSS_Q4_G32:  return (K % 32  == 0) ? size_t(K / 32)  * sizeof(qwen4_block_abyss_q4_g32_t) : 0;
        case QWEN4_TYPE_ABYSS_Q5_G32:  return (K % 32  == 0) ? size_t(K / 32)  * sizeof(qwen4_block_abyss_q5_g32_t) : 0;
        case QWEN4_TYPE_ABYSS_Q4_128Z6: return (K % 128 == 0) ? size_t(K / 128) * sizeof(qwen4_block_abyss_q4_128z6_t) : 0;
        case QWEN4_TYPE_ABYSS_Q5_128Z6: return (K % 128 == 0) ? size_t(K / 128) * sizeof(qwen4_block_abyss_q5_128z6_t) : 0;
        default:                       return 0;
    }
}

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t f32_to_fp16(float f) {
    return __half_as_ushort(__float2half(f));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const void* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float4 unpack_i8x4_f32(uint32_t v) {
    return make_float4(
        float(int32_t(v << 24) >> 24),
        float(int32_t(v << 16) >> 24),
        float(int32_t(v <<  8) >> 24),
        float(int32_t(v)       >> 24)
    );
}

__device__ __forceinline__ float sum4_f32(float4 a) {
    return (a.x + a.y) + (a.z + a.w);
}

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, DF_WAVE_SIZE);
    }
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, DF_WAVE_SIZE));
    }
    return v;
}

__device__ __forceinline__ float halfwave16_max(float v) {
    #pragma clang fp reassociate(off)
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, DF_WAVE_SIZE));
    }
    return v;
}

__device__ __forceinline__ float halfwave16_sum(float v) {
    #pragma clang fp reassociate(off)
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, DF_WAVE_SIZE);
    }
    return v;
}

__device__ __forceinline__ float sub8_max(float v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 8));
    }
    return v;
}

__device__ __forceinline__ int32_t pack_q8_4(float x0, float x1, float x2, float x3, float inv_scale) {
    const int32_t q0 = max(-127, min(127, __float2int_rn(x0 * inv_scale)));
    const int32_t q1 = max(-127, min(127, __float2int_rn(x1 * inv_scale)));
    const int32_t q2 = max(-127, min(127, __float2int_rn(x2 * inv_scale)));
    const int32_t q3 = max(-127, min(127, __float2int_rn(x3 * inv_scale)));
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
}

__device__ __forceinline__ int32_t pack4_i8_wave(int32_t q) {
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor(b0, 1, DF_WAVE_SIZE);
    const uint32_t b2 = __shfl_xor(b0, 2, DF_WAVE_SIZE);
    const uint32_t b3 = __shfl_xor(b1, 2, DF_WAVE_SIZE);
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ int32_t dot4_i8(int32_t a, int32_t b, int32_t acc) {
#if defined(__gfx1151__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return acc + int32_t(pa[0]) * int32_t(pb[0]) + int32_t(pa[1]) * int32_t(pb[1])
               + int32_t(pa[2]) * int32_t(pb[2]) + int32_t(pa[3]) * int32_t(pb[3]);
#endif
}

__device__ __forceinline__ Int8 wmma_i8_16x16x16(Int4 a, Int4 b, Int8 c) {
#if defined(__gfx1151__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

__device__ __forceinline__ Bf16_16 load_bf16_16_lds(const uint16_t* ptr) {
    Bf16_16 out;
    __builtin_memcpy(&out, ptr, sizeof(Bf16_16));
    return out;
}

__device__ __forceinline__ bool pair_is_better(float av, uint32_t aid, float bv, uint32_t bid) {
    return (av > bv) || (av == bv && aid < bid);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

// ============================================================================
// Sub-32 Hardware sudot4 Block Loader (Q8_0, Q4_0, ABYSS 102..105)
// ============================================================================
struct DfSub32W {
    int32_t q[8]; // 8 x int8x4 = 32 elements matching q8_1_group sub-block layout
    float   d;
    float   m;
};

template <int QTYPE>
__device__ __forceinline__ DfSub32W df_load_sub32(const uint8_t* __restrict__ rp, int kb) {
    DfSub32W w{};
    if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
        const auto* blk = reinterpret_cast<const df_block_q8_0*>(rp) + kb;
        w.d = fp16_to_f32(blk->d);
        w.m = 0.0f;
        __builtin_memcpy(w.q, blk->qs, 32);
    } else if constexpr (QTYPE == QWEN4_TYPE_Q4_0) {
        const auto* blk = reinterpret_cast<const df_block_q4_0*>(rp) + kb;
        w.d = fp16_to_f32(blk->d);
        w.m = 0.0f; // handled via exact integer (-8 * sum_q)
        uint32_t raw[4];
        __builtin_memcpy(raw, blk->qs, 16);
        w.q[0] = static_cast<int32_t>(raw[0] & 0x0F0F0F0Fu);
        w.q[1] = static_cast<int32_t>(raw[1] & 0x0F0F0F0Fu);
        w.q[2] = static_cast<int32_t>(raw[2] & 0x0F0F0F0Fu);
        w.q[3] = static_cast<int32_t>(raw[3] & 0x0F0F0F0Fu);
        w.q[4] = static_cast<int32_t>((raw[0] >> 4) & 0x0F0F0F0Fu);
        w.q[5] = static_cast<int32_t>((raw[1] >> 4) & 0x0F0F0F0Fu);
        w.q[6] = static_cast<int32_t>((raw[2] >> 4) & 0x0F0F0F0Fu);
        w.q[7] = static_cast<int32_t>((raw[3] >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(rp) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float d = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        w.d = d;
        w.m = -d * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        w.q[0] = static_cast<int32_t>(qa.x & 0x0F0F0F0Fu);
        w.q[1] = static_cast<int32_t>(qa.y & 0x0F0F0F0Fu);
        w.q[2] = static_cast<int32_t>(qb.x & 0x0F0F0F0Fu);
        w.q[3] = static_cast<int32_t>(qb.y & 0x0F0F0F0Fu);
        w.q[4] = static_cast<int32_t>((qa.x >> 4) & 0x0F0F0F0Fu);
        w.q[5] = static_cast<int32_t>((qa.y >> 4) & 0x0F0F0F0Fu);
        w.q[6] = static_cast<int32_t>((qb.x >> 4) & 0x0F0F0F0Fu);
        w.q[7] = static_cast<int32_t>((qb.y >> 4) & 0x0F0F0F0Fu);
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
        w.q[0] = static_cast<int32_t>((qa.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u));
        w.q[1] = static_cast<int32_t>((qa.y & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u));
        w.q[2] = static_cast<int32_t>((qb.x & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u));
        w.q[3] = static_cast<int32_t>((qb.y & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u));
        w.q[4] = static_cast<int32_t>(((qa.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u));
        w.q[5] = static_cast<int32_t>(((qa.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u));
        w.q[6] = static_cast<int32_t>(((qb.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u));
        w.q[7] = static_cast<int32_t>(((qb.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u));
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        w.d = fp16_to_f32(static_cast<uint16_t>(dm));
        w.m = fp16_to_f32(static_cast<uint16_t>(dm >> 16));
        const uint32_t q0 = blk->qs[0], q1 = blk->qs[1], q2 = blk->qs[2], q3 = blk->qs[3];
        w.q[0] = static_cast<int32_t>(q0 & 0x0F0F0F0Fu);
        w.q[1] = static_cast<int32_t>(q1 & 0x0F0F0F0Fu);
        w.q[2] = static_cast<int32_t>(q2 & 0x0F0F0F0Fu);
        w.q[3] = static_cast<int32_t>(q3 & 0x0F0F0F0Fu);
        w.q[4] = static_cast<int32_t>((q0 >> 4) & 0x0F0F0F0Fu);
        w.q[5] = static_cast<int32_t>((q1 >> 4) & 0x0F0F0F0Fu);
        w.q[6] = static_cast<int32_t>((q2 >> 4) & 0x0F0F0F0Fu);
        w.q[7] = static_cast<int32_t>((q3 >> 4) & 0x0F0F0F0Fu);
    } else { // QWEN4_TYPE_ABYSS_Q5_G32
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const uint32_t qh = blk->qh;
        w.d = fp16_to_f32(static_cast<uint16_t>(dm));
        w.m = fp16_to_f32(static_cast<uint16_t>(dm >> 16));
        const uint32_t q0 = blk->qs[0], q1 = blk->qs[1], q2 = blk->qs[2], q3 = blk->qs[3];
        w.q[0] = static_cast<int32_t>((q0 & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u));
        w.q[1] = static_cast<int32_t>((q1 & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u));
        w.q[2] = static_cast<int32_t>((q2 & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u));
        w.q[3] = static_cast<int32_t>((q3 & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u));
        w.q[4] = static_cast<int32_t>(((q0 >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u));
        w.q[5] = static_cast<int32_t>(((q1 >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u));
        w.q[6] = static_cast<int32_t>(((q2 >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u));
        w.q[7] = static_cast<int32_t>(((q3 >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u));
    }
    return w;
}

template <int QTYPE>
__device__ __forceinline__ float df_dot_sub32(
    const DfSub32W& w,
    const int32_t a[8],
    float sa,
    int32_t a_sum_q,
    float acc
) {
    int32_t id = (QTYPE == QWEN4_TYPE_Q4_0) ? (-8 * a_sum_q) : 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        id = dot4_i8(w.q[j], a[j], id);
    }
    if constexpr (QTYPE == QWEN4_TYPE_Q8_0 || QTYPE == QWEN4_TYPE_Q4_0) {
        return __fmaf_rn(w.d * sa, static_cast<float>(id), acc);
    } else {
        const float x_s = sa * static_cast<float>(a_sum_q);
        return __fmaf_rn(w.d * sa, static_cast<float>(id), __fmaf_rn(w.m, x_s, acc));
    }
}

__device__ __forceinline__ int32_t sum_q8_block(Int4 q0, Int4 q1) {
    int32_t s = 0;
    s = dot4_i8(0x01010101, q0[0], s);
    s = dot4_i8(0x01010101, q0[1], s);
    s = dot4_i8(0x01010101, q0[2], s);
    s = dot4_i8(0x01010101, q0[3], s);
    s = dot4_i8(0x01010101, q1[0], s);
    s = dot4_i8(0x01010101, q1[1], s);
    s = dot4_i8(0x01010101, q1[2], s);
    s = dot4_i8(0x01010101, q1[3], s);
    return s;
}

// ============================================================================
// Per-Lane 8-Element Weight Loader for 256-Elem Tile (General Top-16 & Selector)
// ============================================================================
struct DfLaneWeights8 {
    float4 w0;
    float4 w1;
    float  m0;
    float  m1;
    int    off0;
    int    off1;
};

template <int QTYPE>
__device__ __forceinline__ DfLaneWeights8 df_load_lane_weights_256(
    const uint8_t* __restrict__ row_ptr,
    int tile,
    int K,
    int lane
) {
    DfLaneWeights8 lw{};
    lw.w0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    lw.w1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    lw.m0 = 0.0f;
    lw.m1 = 0.0f;

    if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 8;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 4;
        if (kb * 32 < K) {
            const auto* blk = reinterpret_cast<const df_block_q8_0*>(row_ptr) + kb;
            const float d   = fp16_to_f32(blk->d);
            const float4 v0 = unpack_i8x4_f32(load_u32_unaligned(blk->qs + j));
            const float4 v1 = unpack_i8x4_f32(load_u32_unaligned(blk->qs + j + 4));
            lw.w0 = make_float4(d * v0.x, d * v0.y, d * v0.z, d * v0.w);
            lw.w1 = make_float4(d * v1.x, d * v1.y, d * v1.z, d * v1.w);
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_BF16) {
        lw.off0 = lane * 8;
        lw.off1 = lane * 8 + 4;
        const int gk0 = tile * 256 + lw.off0;
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_ptr);
        if (gk0 + 7 < K) {
            const uint4 raw = *reinterpret_cast<const uint4*>(bp + gk0);
            lw.w0 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(raw.x)), bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(raw.y)), bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)));
            lw.w1 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(raw.z)), bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)),
                bf16_to_f32(static_cast<uint16_t>(raw.w)), bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)));
        } else {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 8; ++i) if (gk0 + i < K) tmp[i] = bf16_to_f32(bp[gk0 + i]);
            lw.w0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            lw.w1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_F16) {
        lw.off0 = lane * 8;
        lw.off1 = lane * 8 + 4;
        const int gk0 = tile * 256 + lw.off0;
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(row_ptr);
        if (gk0 + 7 < K) {
            const uint4 raw = *reinterpret_cast<const uint4*>(hp + gk0);
            lw.w0 = make_float4(
                fp16_to_f32(static_cast<uint16_t>(raw.x)), fp16_to_f32(static_cast<uint16_t>(raw.x >> 16)),
                fp16_to_f32(static_cast<uint16_t>(raw.y)), fp16_to_f32(static_cast<uint16_t>(raw.y >> 16)));
            lw.w1 = make_float4(
                fp16_to_f32(static_cast<uint16_t>(raw.z)), fp16_to_f32(static_cast<uint16_t>(raw.z >> 16)),
                fp16_to_f32(static_cast<uint16_t>(raw.w)), fp16_to_f32(static_cast<uint16_t>(raw.w >> 16)));
        } else {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 8; ++i) if (gk0 + i < K) tmp[i] = fp16_to_f32(hp[gk0 + i]);
            lw.w0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            lw.w1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q4_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const auto* blk = reinterpret_cast<const df_block_q4_0*>(row_ptr) + kb;
            const float d   = fp16_to_f32(blk->d);
            const uint32_t q4 = load_u32_unaligned(blk->qs + j);
            lw.w0 = make_float4(
                d * float(int((q4 >>  0) & 0xFu) - 8), d * float(int((q4 >>  8) & 0xFu) - 8),
                d * float(int((q4 >> 16) & 0xFu) - 8), d * float(int((q4 >> 24) & 0xFu) - 8));
            lw.w1 = make_float4(
                d * float(int((q4 >>  4) & 0xFu) - 8), d * float(int((q4 >> 12) & 0xFu) - 8),
                d * float(int((q4 >> 20) & 0xFu) - 8), d * float(int((q4 >> 28) & 0xFu) - 8));
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_IQ4_NL) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const auto* blk = reinterpret_cast<const df_block_iq4_nl*>(row_ptr) + kb;
            const float d   = fp16_to_f32(blk->d);
            const uint32_t q4 = load_u32_unaligned(blk->qs + j);
            lw.w0 = make_float4(
                d * float(DF_IQ4NL_LUT[(q4 >>  0) & 0xFu]), d * float(DF_IQ4NL_LUT[(q4 >>  8) & 0xFu]),
                d * float(DF_IQ4NL_LUT[(q4 >> 16) & 0xFu]), d * float(DF_IQ4NL_LUT[(q4 >> 24) & 0xFu]));
            lw.w1 = make_float4(
                d * float(DF_IQ4NL_LUT[(q4 >>  4) & 0xFu]), d * float(DF_IQ4NL_LUT[(q4 >> 12) & 0xFu]),
                d * float(DF_IQ4NL_LUT[(q4 >> 20) & 0xFu]), d * float(DF_IQ4NL_LUT[(q4 >> 28) & 0xFu]));
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const auto* blk = reinterpret_cast<const df_block_q5_0*>(row_ptr) + kb;
            const float d   = fp16_to_f32(blk->d);
            const uint32_t ql = load_u32_unaligned(blk->qs + j);
            const uint32_t qh = load_u32_unaligned(blk->qh);
            lw.w0 = make_float4(
                d * float(int(((ql >>  0) & 0xFu) | (((qh >> (j + 0)) & 1u) << 4)) - 16),
                d * float(int(((ql >>  8) & 0xFu) | (((qh >> (j + 1)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 16) & 0xFu) | (((qh >> (j + 2)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 24) & 0xFu) | (((qh >> (j + 3)) & 1u) << 4)) - 16));
            lw.w1 = make_float4(
                d * float(int(((ql >>  4) & 0xFu) | (((qh >> (j + 16)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 12) & 0xFu) | (((qh >> (j + 17)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 20) & 0xFu) | (((qh >> (j + 18)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 28) & 0xFu) | (((qh >> (j + 19)) & 1u) << 4)) - 16));
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_1) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const auto* blk = reinterpret_cast<const df_block_q5_1*>(row_ptr) + kb;
            const float d   = fp16_to_f32(blk->d);
            const float m   = fp16_to_f32(blk->m);
            const uint32_t ql = load_u32_unaligned(blk->qs + j);
            const uint32_t qh = load_u32_unaligned(blk->qh);
            lw.m0 = m; lw.m1 = m;
            lw.w0 = make_float4(
                d * float(((ql >>  0) & 0xFu) | (((qh >> (j + 0)) & 1u) << 4)),
                d * float(((ql >>  8) & 0xFu) | (((qh >> (j + 1)) & 1u) << 4)),
                d * float(((ql >> 16) & 0xFu) | (((qh >> (j + 2)) & 1u) << 4)),
                d * float(((ql >> 24) & 0xFu) | (((qh >> (j + 3)) & 1u) << 4)));
            lw.w1 = make_float4(
                d * float(((ql >>  4) & 0xFu) | (((qh >> (j + 16)) & 1u) << 4)),
                d * float(((ql >> 12) & 0xFu) | (((qh >> (j + 17)) & 1u) << 4)),
                d * float(((ql >> 20) & 0xFu) | (((qh >> (j + 18)) & 1u) << 4)),
                d * float(((ql >> 28) & 0xFu) | (((qh >> (j + 19)) & 1u) << 4)));
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q4_K) {
        const auto* blk = reinterpret_cast<const df_block_q4_K*>(row_ptr) + tile;
        const int pair = lane >> 3;
        const int j    = (lane & 7) * 4;
        lw.off0 = pair * 64 + j;
        lw.off1 = lw.off0 + 32;
        uint4 hdr;
        __builtin_memcpy(&hdr, blk, 16);
        const uint32_t q4 = load_u32_unaligned(blk->qs + lane * 4);
        const float d     = fp16_to_f32(static_cast<uint16_t>(hdr.x));
        const float dmin  = fp16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
        const int sh      = (pair & 1) * 16;
        uint32_t sc_pair, mn_pair;
        if (pair < 2) {
            sc_pair = (hdr.y >> sh) & 0x3F3Fu;
            mn_pair = (hdr.z >> sh) & 0x3F3Fu;
        } else {
            const uint32_t w16 = (hdr.w >> sh) & 0xFFFFu;
            sc_pair = (w16 & 0x0F0Fu)        | (((hdr.y >> sh) & 0xC0C0u) >> 2);
            mn_pair = ((w16 >> 4) & 0x0F0Fu) | (((hdr.z >> sh) & 0xC0C0u) >> 2);
        }
        const float d0 = d * float(sc_pair & 0xFFu);
        const float d1 = d * float((sc_pair >> 8) & 0xFFu);
        lw.m0 = -dmin * float(mn_pair & 0xFFu);
        lw.m1 = -dmin * float((mn_pair >> 8) & 0xFFu);
        lw.w0 = make_float4(
            d0 * float((q4 >>  0) & 0xFu), d0 * float((q4 >>  8) & 0xFu),
            d0 * float((q4 >> 16) & 0xFu), d0 * float((q4 >> 24) & 0xFu));
        lw.w1 = make_float4(
            d1 * float((q4 >>  4) & 0xFu), d1 * float((q4 >> 12) & 0xFu),
            d1 * float((q4 >> 20) & 0xFu), d1 * float((q4 >> 28) & 0xFu));
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_K) {
        const auto* blk = reinterpret_cast<const df_block_q5_K*>(row_ptr) + tile;
        const int pair = lane >> 3;
        const int j    = (lane & 7) * 4;
        lw.off0 = pair * 64 + j;
        lw.off1 = lw.off0 + 32;
        uint4 hdr;
        __builtin_memcpy(&hdr, blk, 16);
        const uint32_t ql = load_u32_unaligned(blk->qs + lane * 4);
        const uint32_t qh = load_u32_unaligned(blk->qh + j);
        const float d     = fp16_to_f32(static_cast<uint16_t>(hdr.x));
        const float dmin  = fp16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
        const int sh      = (pair & 1) * 16;
        uint32_t sc_pair, mn_pair;
        if (pair < 2) {
            sc_pair = (hdr.y >> sh) & 0x3F3Fu;
            mn_pair = (hdr.z >> sh) & 0x3F3Fu;
        } else {
            const uint32_t w16 = (hdr.w >> sh) & 0xFFFFu;
            sc_pair = (w16 & 0x0F0Fu)        | (((hdr.y >> sh) & 0xC0C0u) >> 2);
            mn_pair = ((w16 >> 4) & 0x0F0Fu) | (((hdr.z >> sh) & 0xC0C0u) >> 2);
        }
        const float d0 = d * float(sc_pair & 0xFFu);
        const float d1 = d * float((sc_pair >> 8) & 0xFFu);
        lw.m0 = -dmin * float(mn_pair & 0xFFu);
        lw.m1 = -dmin * float((mn_pair >> 8) & 0xFFu);
        const uint32_t s0 = static_cast<uint32_t>(pair * 2);
        const uint32_t s1 = s0 + 1u;
        lw.w0 = make_float4(
            d0 * float(((ql >>  0) & 0xFu) | (((qh >> ( 0 + s0)) & 1u) << 4)),
            d0 * float(((ql >>  8) & 0xFu) | (((qh >> ( 8 + s0)) & 1u) << 4)),
            d0 * float(((ql >> 16) & 0xFu) | (((qh >> (16 + s0)) & 1u) << 4)),
            d0 * float(((ql >> 24) & 0xFu) | (((qh >> (24 + s0)) & 1u) << 4)));
        lw.w1 = make_float4(
            d1 * float(((ql >>  4) & 0xFu) | (((qh >> ( 0 + s1)) & 1u) << 4)),
            d1 * float(((ql >> 12) & 0xFu) | (((qh >> ( 8 + s1)) & 1u) << 4)),
            d1 * float(((ql >> 20) & 0xFu) | (((qh >> (16 + s1)) & 1u) << 4)),
            d1 * float(((ql >> 28) & 0xFu) | (((qh >> (24 + s1)) & 1u) << 4)));
    } else if constexpr (QTYPE == QWEN4_TYPE_Q6_K) {
        const auto* blk = reinterpret_cast<const df_block_q6_K*>(row_ptr) + tile;
        const int half    = lane >> 4;
        const int qgrp    = (lane >> 3) & 1;
        const int l       = (lane & 7) * 4;
        const int is      = l >> 4;
        const int sc_base = half * 8 + is;
        lw.off0 = half * 128 + qgrp * 32 + l;
        lw.off1 = lw.off0 + 64;
        const float d     = fp16_to_f32(blk->d);
        const uint32_t ql = load_u32_unaligned(blk->ql + half * 64 + qgrp * 32 + l);
        const uint32_t qh = load_u32_unaligned(blk->qh + half * 32 + l);
        const float d0    = d * float(blk->scales[sc_base + qgrp * 2 + 0]);
        const float d1    = d * float(blk->scales[sc_base + qgrp * 2 + 4]);
        const uint32_t sh0 = static_cast<uint32_t>(qgrp * 2);
        const uint32_t sh1 = sh0 + 4u;
        lw.w0 = make_float4(
            d0 * float(int(((ql >>  0) & 0xFu) | (((qh >> ( 0 + sh0)) & 3u) << 4)) - 32),
            d0 * float(int(((ql >>  8) & 0xFu) | (((qh >> ( 8 + sh0)) & 3u) << 4)) - 32),
            d0 * float(int(((ql >> 16) & 0xFu) | (((qh >> (16 + sh0)) & 3u) << 4)) - 32),
            d0 * float(int(((ql >> 24) & 0xFu) | (((qh >> (24 + sh0)) & 3u) << 4)) - 32));
        lw.w1 = make_float4(
            d1 * float(int(((ql >>  4) & 0xFu) | (((qh >> ( 0 + sh1)) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 12) & 0xFu) | (((qh >> ( 8 + sh1)) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 20) & 0xFu) | (((qh >> (16 + sh1)) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 28) & 0xFu) | (((qh >> (24 + sh1)) & 3u) << 4)) - 32));
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32 || QTYPE == QWEN4_TYPE_ABYSS_Q5_G32 ||
                         QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6 || QTYPE == QWEN4_TYPE_ABYSS_Q5_128Z6) {
        const int b_loc = lane >> 2;
        const int j     = lane & 3;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j * 4;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            float d = 0.0f, m = 0.0f;
            uint32_t q_lo = 0u, q_hi = 0u;
            if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
                const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(row_ptr) + kb;
                const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
                d = fp16_to_f32(static_cast<uint16_t>(dm));
                m = fp16_to_f32(static_cast<uint16_t>(dm >> 16));
                const uint32_t qs = blk->qs[j];
                q_lo = qs & 0x0F0F0F0Fu;
                q_hi = (qs >> 4) & 0x0F0F0F0Fu;
            } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
                const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(row_ptr) + kb;
                const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
                const uint32_t qh = blk->qh;
                const uint32_t qs = blk->qs[j];
                d = fp16_to_f32(static_cast<uint16_t>(dm));
                m = fp16_to_f32(static_cast<uint16_t>(dm >> 16));
                q_lo = (qs & 0x0F0F0F0Fu)        | ((qh << (4 - j)) & 0x10101010u);
                q_hi = ((qs >> 4) & 0x0F0F0F0Fu) | ((qh >> j)       & 0x10101010u);
            } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
                const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(row_ptr) + (kb >> 2);
                const int sb = kb & 3;
                const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
                const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
                d = d_sup * float((meta.x >> (sb * 6)) & 0x3Fu);
                m = -d * (float((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
                const uint32_t qs = blk->qs[sb * 4 + j];
                q_lo = qs & 0x0F0F0F0Fu;
                q_hi = (qs >> 4) & 0x0F0F0F0Fu;
            } else { // QWEN4_TYPE_ABYSS_Q5_128Z6
                const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(row_ptr) + (kb >> 2);
                const int sb = kb & 3;
                const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
                const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
                d = d_sup * float((meta.x >> (sb * 6)) & 0x3Fu);
                m = -d * (float((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
                const uint32_t qh = blk->qh[sb];
                const uint32_t qs = blk->qs[sb * 4 + j];
                q_lo = (qs & 0x0F0F0F0Fu)        | ((qh << (4 - j)) & 0x10101010u);
                q_hi = ((qs >> 4) & 0x0F0F0F0Fu) | ((qh >> j)       & 0x10101010u);
            }
            lw.m0 = m; lw.m1 = m;
            lw.w0 = make_float4(
                d * float((q_lo >>  0) & 0x1Fu), d * float((q_lo >>  8) & 0x1Fu),
                d * float((q_lo >> 16) & 0x1Fu), d * float((q_lo >> 24) & 0x1Fu));
            lw.w1 = make_float4(
                d * float((q_hi >>  0) & 0x1Fu), d * float((q_hi >>  8) & 0x1Fu),
                d * float((q_hi >> 16) & 0x1Fu), d * float((q_hi >> 24) & 0x1Fu));
        }
    } else { // QWEN4_TYPE_F32
        lw.off0 = lane * 8;
        lw.off1 = lane * 8 + 4;
        const int gk0 = tile * 256 + lw.off0;
        const float* fp = reinterpret_cast<const float*>(row_ptr);
        if (gk0 + 7 < K) {
            lw.w0 = *reinterpret_cast<const float4*>(fp + gk0);
            lw.w1 = *reinterpret_cast<const float4*>(fp + gk0 + 4);
        } else {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 8; ++i) if (gk0 + i < K) tmp[i] = fp[gk0 + i];
            lw.w0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            lw.w1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
    }
    return lw;
}

template <int QTYPE>
__device__ __forceinline__ float df_accum_lane_weights_8(
    const DfLaneWeights8& lw,
    const float* __restrict__ sx,
    float acc
) {
    const float4 x0 = *reinterpret_cast<const float4*>(sx + lw.off0);
    const float4 x1 = *reinterpret_cast<const float4*>(sx + lw.off1);
    acc = fmaf(lw.w0.x, x0.x, fmaf(lw.w0.y, x0.y, fmaf(lw.w0.z, x0.z, fmaf(lw.w0.w, x0.w, acc))));
    acc = fmaf(lw.w1.x, x1.x, fmaf(lw.w1.y, x1.y, fmaf(lw.w1.z, x1.z, fmaf(lw.w1.w, x1.w, acc))));
    if constexpr (QTYPE == QWEN4_TYPE_Q4_K || QTYPE == QWEN4_TYPE_Q5_K || QTYPE == QWEN4_TYPE_Q5_1 ||
                  QTYPE == QWEN4_TYPE_ABYSS_Q4_G32 || QTYPE == QWEN4_TYPE_ABYSS_Q5_G32 ||
                  QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6 || QTYPE == QWEN4_TYPE_ABYSS_Q5_128Z6) {
        acc = fmaf(lw.m0, sum4_f32(x0), fmaf(lw.m1, sum4_f32(x1), acc));
    }
    return acc;
}

// ============================================================================
// 1. Target Feature Capture (4-Stream HC Mean) & GPU Compaction
// ============================================================================
__global__ __launch_bounds__(256)
void k_df_capture_hc4_mean_vec4(
    const float4* __restrict__ res_hc,
    float4* __restrict__ features,
    int M,
    int hidden_dim4,
    int n_capture_layers,
    int feat_slot
) {
    const size_t idx   = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(M) * size_t(hidden_dim4);
    if (idx >= total) return;

    const size_t m  = idx / size_t(hidden_dim4);
    const size_t c4 = idx % size_t(hidden_dim4);
    const size_t base = m * 4u * size_t(hidden_dim4) + c4;
    const float4 v0 = res_hc[base + 0u * size_t(hidden_dim4)];
    const float4 v1 = res_hc[base + 1u * size_t(hidden_dim4)];
    const float4 v2 = res_hc[base + 2u * size_t(hidden_dim4)];
    const float4 v3 = res_hc[base + 3u * size_t(hidden_dim4)];
    features[(m * size_t(n_capture_layers) + size_t(feat_slot)) * size_t(hidden_dim4) + c4] = make_float4(
        0.25f * ((v0.x + v1.x) + (v2.x + v3.x)),
        0.25f * ((v0.y + v1.y) + (v2.y + v3.y)),
        0.25f * ((v0.z + v1.z) + (v2.z + v3.z)),
        0.25f * ((v0.w + v1.w) + (v2.w + v3.w))
    );
}

__global__ __launch_bounds__(256)
void k_df_capture_hc_mean_generic_vec4(
    const float4* __restrict__ res_hc,
    float4* __restrict__ features,
    int M,
    int hc,
    int hidden_dim4,
    int n_capture_layers,
    int feat_slot
) {
    const size_t idx   = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(M) * size_t(hidden_dim4);
    if (idx >= total) return;

    const size_t m  = idx / size_t(hidden_dim4);
    const size_t c4 = idx % size_t(hidden_dim4);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < hc; ++s) {
        const float4 v = res_hc[(m * size_t(hc) + size_t(s)) * size_t(hidden_dim4) + c4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    features[(m * size_t(n_capture_layers) + size_t(feat_slot)) * size_t(hidden_dim4) + c4] = make_float4(
        acc.x * inv_hc, acc.y * inv_hc, acc.z * inv_hc, acc.w * inv_hc
    );
}

__global__ __launch_bounds__(256)
void k_df_compact_features_vec4(
    const float4* __restrict__ features,
    const int32_t* __restrict__ accepted_nodes,
    float4* __restrict__ inject_features,
    int feat_dim4
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    if (c >= feat_dim4) return;
    const int src_node = accepted_nodes[k];
    inject_features[size_t(k) * size_t(feat_dim4) + size_t(c)] =
        features[size_t(src_node) * size_t(feat_dim4) + size_t(c)];
}

// ============================================================================
// 2. Noise Block Embedding Gather (Direct from Borrowed Target token_embd)
// ============================================================================
template <int EMBD_TYPE>
__device__ __forceinline__ float df_decode_embd_elem(const uint8_t* __restrict__ row_ptr, int d) {
    if constexpr (EMBD_TYPE == QWEN4_TYPE_BF16) {
        return bf16_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[d]);
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_F16) {
        return fp16_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[d]);
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_F32) {
        return reinterpret_cast<const float*>(row_ptr)[d];
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_Q8_0) {
        const auto* blk = reinterpret_cast<const df_block_q8_0*>(row_ptr) + (d >> 5);
        return fp16_to_f32(blk->d) * static_cast<float>(blk->qs[d & 31]);
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_ABYSS_Q5_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(row_ptr) + (d >> 7);
        const int sb = (d >> 5) & 3;
        const int s  = d & 31;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float sc = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float mn = -sc * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
        const uint32_t qh   = blk->qh[sb];
        const int j         = (s & 15) >> 2;
        const int b         = s & 3;
        const uint32_t word = blk->qs[sb * 4 + j];
        const uint32_t bv   = (word >> (b * 8)) & 0xFFu;
        const uint32_t nib  = (s < 16) ? (bv & 0x0Fu) : (bv >> 4);
        const int qh_bit    = (b << 3) | ((s >> 4) << 2) | j;
        const uint32_t hi   = (qh >> qh_bit) & 1u;
        return fmaf(sc, static_cast<float>(nib | (hi << 4)), mn);
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(row_ptr) + (d >> 7);
        const int sb = (d >> 5) & 3;
        const int s  = d & 31;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float sc = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float mn = -sc * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
        const int j         = (s & 15) >> 2;
        const int b         = s & 3;
        const uint32_t word = blk->qs[sb * 4 + j];
        const uint32_t bv   = (word >> (b * 8)) & 0xFFu;
        const uint32_t nib  = (s < 16) ? (bv & 0x0Fu) : (bv >> 4);
        return fmaf(sc, static_cast<float>(nib), mn);
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(row_ptr) + (d >> 5);
        const int s = d & 31;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const float sc = fp16_to_f32(static_cast<uint16_t>(dm));
        const float mn = fp16_to_f32(static_cast<uint16_t>(dm >> 16));
        const int j         = (s & 15) >> 2;
        const int b         = s & 3;
        const uint32_t word = blk->qs[j];
        const uint32_t bv   = (word >> (b * 8)) & 0xFFu;
        const uint32_t nib  = (s < 16) ? (bv & 0x0Fu) : (bv >> 4);
        const int qh_bit    = (b << 3) | ((s >> 4) << 2) | j;
        const uint32_t hi   = (blk->qh >> qh_bit) & 1u;
        return fmaf(sc, static_cast<float>(nib | (hi << 4)), mn);
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(row_ptr) + (d >> 5);
        const int s = d & 31;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const float sc = fp16_to_f32(static_cast<uint16_t>(dm));
        const float mn = fp16_to_f32(static_cast<uint16_t>(dm >> 16));
        const int j         = (s & 15) >> 2;
        const int b         = s & 3;
        const uint32_t word = blk->qs[j];
        const uint32_t bv   = (word >> (b * 8)) & 0xFFu;
        const uint32_t nib  = (s < 16) ? (bv & 0x0Fu) : (bv >> 4);
        return fmaf(sc, static_cast<float>(nib), mn);
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_Q4_0) {
        const auto* blk = reinterpret_cast<const df_block_q4_0*>(row_ptr) + (d >> 5);
        const int s = d & 31;
        const uint8_t b = blk->qs[s & 15];
        const int nib = (s < 16) ? int(b & 0x0Fu) : int(b >> 4);
        return fp16_to_f32(blk->d) * static_cast<float>(nib - 8);
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_IQ4_NL) {
        const auto* blk = reinterpret_cast<const df_block_iq4_nl*>(row_ptr) + (d >> 5);
        const int s = d & 31;
        const uint8_t b = blk->qs[s & 15];
        const int nib = (s < 16) ? int(b & 0x0Fu) : int(b >> 4);
        return fp16_to_f32(blk->d) * static_cast<float>(DF_IQ4NL_LUT[nib]);
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_Q4_K) {
        const auto* blk = reinterpret_cast<const df_block_q4_K*>(row_ptr) + (d >> 8);
        const int s  = d & 255;
        const int g  = s >> 6;
        const int gl = s & 63;
        const int sb = g * 2 + (gl >> 5);
        uint8_t sc_u = 0, mn_u = 0;
        get_scale_min_k4(sb, blk->scales, sc_u, mn_u);
        const float sc = fp16_to_f32(blk->d) * static_cast<float>(sc_u);
        const float mn = fp16_to_f32(blk->dmin) * static_cast<float>(mn_u);
        const uint8_t b = blk->qs[g * 32 + (gl & 31)];
        const int nib = (gl < 32) ? int(b & 0x0Fu) : int(b >> 4);
        return fmaf(sc, static_cast<float>(nib), -mn);
    } else if constexpr (EMBD_TYPE == QWEN4_TYPE_Q5_K) {
        const auto* blk = reinterpret_cast<const df_block_q5_K*>(row_ptr) + (d >> 8);
        const int s  = d & 255;
        const int g  = s >> 6;
        const int gl = s & 63;
        const int sb = g * 2 + (gl >> 5);
        uint8_t sc_u = 0, mn_u = 0;
        get_scale_min_k4(sb, blk->scales, sc_u, mn_u);
        const float sc = fp16_to_f32(blk->d) * static_cast<float>(sc_u);
        const float mn = fp16_to_f32(blk->dmin) * static_cast<float>(mn_u);
        const uint8_t b = blk->qs[g * 32 + (gl & 31)];
        const int nib = (gl < 32) ? int(b & 0x0Fu) : int(b >> 4);
        const int hb  = ((blk->qh[gl & 31] >> sb) & 1) << 4;
        return fmaf(sc, static_cast<float>(nib | hb), -mn);
    } else { // QWEN4_TYPE_Q6_K
        const auto* blk = reinterpret_cast<const df_block_q6_K*>(row_ptr) + (d >> 8);
        const int s    = d & 255;
        const int h128 = s >> 7;
        const int l128 = s & 127;
        const int q32  = l128 >> 5;
        const int l32  = l128 & 31;
        const uint8_t ql_b = blk->ql[h128 * 64 + ((q32 & 1) ? 32 : 0) + l32];
        const uint8_t qh_b = blk->qh[h128 * 32 + l32];
        const int lo4 = (q32 < 2) ? int(ql_b & 0x0Fu) : int(ql_b >> 4);
        const int hi2 = int((qh_b >> (q32 * 2)) & 0x03u) << 4;
        const int q6  = (lo4 | hi2) - 32;
        return fp16_to_f32(blk->d) * static_cast<float>(blk->scales[s >> 4]) * static_cast<float>(q6);
    }
}

// Grid: ((hidden_size + 255) / 256, 2)
//   blockIdx.y == 0: decodes anchor_token -> row 0
//   blockIdx.y == 1: decodes mask_token_id ONCE -> rows 1 .. block_size-1
template <int EMBD_TYPE>
__global__ __launch_bounds__(256)
void k_df_embed_noise_block(
    const uint8_t* __restrict__ tok_embd,
    size_t row_bytes,
    uint32_t anchor_token,
    const qwen4m_dflash_graph_meta_t* __restrict__ d_meta_opt,
    uint32_t mask_token_id,
    float* __restrict__ out,
    int block_size,
    int hidden_size,
    int vocab_size
) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (d >= hidden_size) return;

    const uint32_t max_id = static_cast<uint32_t>(vocab_size - 1);
    if (blockIdx.y == 0u) {
        const uint32_t raw_id = (d_meta_opt != nullptr) ? d_meta_opt->anchor_token : anchor_token;
        const uint32_t tok = (raw_id <= max_id) ? raw_id : max_id;
        out[d] = df_decode_embd_elem<EMBD_TYPE>(tok_embd + size_t(tok) * row_bytes, d);
    } else {
        const uint32_t tok = (mask_token_id <= max_id) ? mask_token_id : max_id;
        const float val = df_decode_embd_elem<EMBD_TYPE>(tok_embd + size_t(tok) * row_bytes, d);
        for (int r = 1; r < block_size; ++r) {
            out[size_t(r) * size_t(hidden_size) + size_t(d)] = val;
        }
    }
}

// ============================================================================
// 3. Unified q8_1_group Quantizer, Single-Pass RMSNorm (+ Q8_1), Dynamic Conv2 (+ Q8_1)
// ============================================================================
__global__ __launch_bounds__(256)
void k_df_quantize_q8_1(
    const float* __restrict__ x,
    q8_1_group* __restrict__ out,
    int M,
    int K,
    int row_groups
) {
    const int global_wave  = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
    const int total_groups = M * row_groups;
    if (global_wave >= total_groups) return;

    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int sub      = lane >> 3;
    const int sub_lane = lane & 7;
    const int m        = global_wave / row_groups;
    const int g        = global_wave % row_groups;
    const int col      = (g * 4 + sub) * 32 + sub_lane * 4;

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < K) {
        v = *reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + size_t(col));
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = sub8_max(amax);
    const float d   = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    q8_1_group& dst = out[size_t(m) * size_t(row_groups) + size_t(g)];
    dst.qs[sub * 8 + sub_lane] = pack_q8_4(v.x, v.y, v.z, v.w, inv);
    if (sub_lane == 0) dst.d[sub] = d;
}

// Single-pass register-cached RMSNorm specialized for hidden_size == 2048:
// Reads x ONCE, computes inv_rms, emits out_f32 (optional) AND out_q8_1 (optional) in 1 launch!
template <bool EMIT_F32, bool EMIT_Q8>
__global__ __launch_bounds__(256)
void k_df_rmsnorm_2048(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    q8_1_group* __restrict__ out_q8,
    float eps
) {
    const int m        = static_cast<int>(blockIdx.x);
    const int tid      = static_cast<int>(threadIdx.x);
    const int wave     = tid >> 5;  // 0..7
    const int lane     = tid & 31;  // 0..31
    const int sub      = lane >> 3; // 0..3
    const int sub_lane = lane & 7;  // 0..7

    const float* xm = x + size_t(m) * 2048u;
    // 16 q8_1_groups per row -> wave owns groups (wave) and (wave + 8)
    const int g0   = wave;
    const int g1   = wave + 8;
    const int col0 = (g0 * 4 + sub) * 32 + sub_lane * 4;
    const int col1 = (g1 * 4 + sub) * 32 + sub_lane * 4;

    const float4 v0 = *reinterpret_cast<const float4*>(xm + col0);
    const float4 v1 = *reinterpret_cast<const float4*>(xm + col1);

    float sq = 0.0f;
    sq = __fmaf_rn(v0.x, v0.x, sq); sq = __fmaf_rn(v0.y, v0.y, sq);
    sq = __fmaf_rn(v0.z, v0.z, sq); sq = __fmaf_rn(v0.w, v0.w, sq);
    sq = __fmaf_rn(v1.x, v1.x, sq); sq = __fmaf_rn(v1.y, v1.y, sq);
    sq = __fmaf_rn(v1.z, v1.z, sq); sq = __fmaf_rn(v1.w, v1.w, sq);
    sq = wave32_sum(sq);

    __shared__ float s_red[8];
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    const float4 w0 = *reinterpret_cast<const float4*>(w + col0);
    const float4 w1 = *reinterpret_cast<const float4*>(w + col1);
    const float4 y0 = make_float4(v0.x * inv_rms * w0.x, v0.y * inv_rms * w0.y,
                                  v0.z * inv_rms * w0.z, v0.w * inv_rms * w0.w);
    const float4 y1 = make_float4(v1.x * inv_rms * w1.x, v1.y * inv_rms * w1.y,
                                  v1.z * inv_rms * w1.z, v1.w * inv_rms * w1.w);

    if constexpr (EMIT_F32) {
        float* om = out_f32 + size_t(m) * 2048u;
        *reinterpret_cast<float4*>(om + col0) = y0;
        *reinterpret_cast<float4*>(om + col1) = y1;
    }
    if constexpr (EMIT_Q8) {
        q8_1_group* qm = out_q8 + size_t(m) * 16u;
        {
            float amax = sub8_max(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))));
            const float d   = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qm[g0].qs[sub * 8 + sub_lane] = pack_q8_4(y0.x, y0.y, y0.z, y0.w, inv);
            if (sub_lane == 0) qm[g0].d[sub] = d;
        }
        {
            float amax = sub8_max(fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
            const float d   = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qm[g1].qs[sub * 8 + sub_lane] = pack_q8_4(y1.x, y1.y, y1.z, y1.w, inv);
            if (sub_lane == 0) qm[g1].d[sub] = d;
        }
    }
}

template <bool EMIT_F32, bool EMIT_Q8>
__global__ __launch_bounds__(256)
void k_df_rmsnorm_generic(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    q8_1_group* __restrict__ out_q8,
    int hidden_size,
    int row_groups,
    float eps
) {
    const int m        = static_cast<int>(blockIdx.x);
    const int tid      = static_cast<int>(threadIdx.x);
    const int wave     = tid >> 5;
    const int lane     = tid & 31;
    const int sub      = lane >> 3;
    const int sub_lane = lane & 7;

    const float* xm = x + size_t(m) * size_t(hidden_size);
    float sq = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
        const float v = xm[d];
        sq = __fmaf_rn(v, v, sq);
    }
    sq = wave32_sum(sq);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    if constexpr (EMIT_Q8) {
        q8_1_group* qm = out_q8 + size_t(m) * size_t(row_groups);
        float* om = EMIT_F32 ? (out_f32 + size_t(m) * size_t(hidden_size)) : nullptr;
        for (int g = wave; g < row_groups; g += 8) {
            const int col = (g * 4 + sub) * 32 + sub_lane * 4;
            float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (col < hidden_size) {
                const float4 vx = *reinterpret_cast<const float4*>(xm + col);
                const float4 vw = *reinterpret_cast<const float4*>(w + col);
                y = make_float4(vx.x * inv_rms * vw.x, vx.y * inv_rms * vw.y,
                                vx.z * inv_rms * vw.z, vx.w * inv_rms * vw.w);
                if constexpr (EMIT_F32) {
                    *reinterpret_cast<float4*>(om + col) = y;
                }
            }
            float amax = sub8_max(fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
            const float d   = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qm[g].qs[sub * 8 + sub_lane] = pack_q8_4(y.x, y.y, y.z, y.w, inv);
            if (sub_lane == 0) qm[g].d[sub] = d;
        }
    } else if constexpr (EMIT_F32) {
        float* om = out_f32 + size_t(m) * size_t(hidden_size);
        for (int d = tid; d < hidden_size; d += 256) {
            om[d] = xm[d] * inv_rms * w[d];
        }
    }
}

// Dynamic Grouped Conv2 (group_size multiple of 4, hidden_size multiple of 4):
// 1 wave (32 lanes) = 1 full q8_1_group (128 channels = 32 float4s).
// Fuses optional residual add AND optional q8_1_group emission in a single launch!
template <bool EMIT_F32, bool EMIT_Q8>
__global__ __launch_bounds__(256)
void k_df_conv2_vec4(
    const float* __restrict__ x,
    const float* __restrict__ dynamic,
    const float* __restrict__ base,
    const float* __restrict__ residual,
    float* __restrict__ out_f32,
    q8_1_group* __restrict__ out_q8,
    int hidden_size,
    int group_size,
    int n_groups,
    int block_size,
    int n_tokens,
    int row_groups,
    int side
) {
    const int global_wave  = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
    const int total_groups = n_tokens * row_groups;
    if (global_wave >= total_groups) return;

    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int sub      = lane >> 3;
    const int sub_lane = lane & 7;
    const int tok      = global_wave / row_groups;
    const int g        = global_wave % row_groups;
    const int col      = (g * 4 + sub) * 32 + sub_lane * 4;

    float4 res = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < hidden_size) {
        const int blk_pos = tok % block_size;
        const int grp     = col / group_size;

        const float* dyn_tok   = dynamic + size_t(tok) * size_t(4 * n_groups) + size_t(side) * size_t(2 * n_groups);
        const float* base_side = base    + size_t(side) * size_t(2 * hidden_size);
        const size_t x_off     = size_t(tok) * size_t(hidden_size) + size_t(col);

        const float  d0 = dyn_tok[grp];
        const float4 b0 = *reinterpret_cast<const float4*>(base_side + col);
        const float4 x0 = *reinterpret_cast<const float4*>(x + x_off);

        res.x = (d0 + b0.x) * x0.x;
        res.y = (d0 + b0.y) * x0.y;
        res.z = (d0 + b0.z) * x0.z;
        res.w = (d0 + b0.w) * x0.w;

        if (blk_pos > 0) {
            const float  d1  = dyn_tok[n_groups + grp];
            const float4 b1  = *reinterpret_cast<const float4*>(base_side + hidden_size + col);
            const float4 xm1 = *reinterpret_cast<const float4*>(x + size_t(tok - 1) * size_t(hidden_size) + size_t(col));
            res.x = fmaf(d1 + b1.x, xm1.x, res.x);
            res.y = fmaf(d1 + b1.y, xm1.y, res.y);
            res.z = fmaf(d1 + b1.z, xm1.z, res.z);
            res.w = fmaf(d1 + b1.w, xm1.w, res.w);
        }

        if (residual != nullptr) {
            const float4 r = *reinterpret_cast<const float4*>(residual + x_off);
            res.x += r.x; res.y += r.y; res.z += r.z; res.w += r.w;
        }
        if constexpr (EMIT_F32) {
            *reinterpret_cast<float4*>(out_f32 + x_off) = res;
        }
    }

    if constexpr (EMIT_Q8) {
        float amax = sub8_max(fmaxf(fmaxf(fabsf(res.x), fabsf(res.y)), fmaxf(fabsf(res.z), fabsf(res.w))));
        const float d   = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        q8_1_group& dst = out_q8[size_t(tok) * size_t(row_groups) + size_t(g)];
        dst.qs[sub * 8 + sub_lane] = pack_q8_4(res.x, res.y, res.z, res.w, inv);
        if (sub_lane == 0) dst.d[sub] = d;
    }
}

__global__ __launch_bounds__(256)
void k_df_conv2_scalar(
    const float* __restrict__ x,
    const float* __restrict__ dynamic,
    const float* __restrict__ base,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int hidden_size,
    int group_size,
    int n_groups,
    int block_size,
    int n_tokens,
    int side
) {
    const int idx   = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = n_tokens * hidden_size;
    if (idx >= total) return;

    const int tok     = idx / hidden_size;
    const int col     = idx % hidden_size;
    const int blk_pos = tok % block_size;
    const int grp     = col / group_size;

    const float* dyn_tok   = dynamic + size_t(tok) * size_t(4 * n_groups) + size_t(side) * size_t(2 * n_groups);
    const float* base_side = base    + size_t(side) * size_t(2 * hidden_size);

    float res = (dyn_tok[grp] + base_side[col]) * x[idx];
    if (blk_pos > 0) {
        const float w1 = dyn_tok[n_groups + grp] + base_side[hidden_size + col];
        res = fmaf(w1, x[size_t(tok - 1) * size_t(hidden_size) + size_t(col)], res);
    }
    if (residual != nullptr) res += residual[idx];
    out[idx] = res;
}

__global__ __launch_bounds__(256)
void k_df_add_inplace(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n_elems
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n_elems) return;
    dst[idx] += src[idx];
}

// ============================================================================
// 4. Peak-BW GEMM Suite (Q8_0, ABYSS 102..105, BF16, F16, F32)
// ============================================================================

// 4A. Decode sudot4 GEMM consuming unified q8_1_group (M <= 8, 2 rows/wave or 1 row/wave for small N)
template <int QTYPE, int M_MAX, int WAVES, int ROWS_PER_WAVE>
__global__ __launch_bounds__(WAVES * 32)
void k_df_gemm_q8_1_decode(
    const uint8_t* __restrict__ w_raw,
    const q8_1_group* __restrict__ acts,
    float* __restrict__ out,
    int M,
    int N,
    int n_kb,
    int row_groups,
    size_t row_stride_bytes,
    int add_residual
) {
    constexpr bool NEED_SUM = (QTYPE != QWEN4_TYPE_Q8_0);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * WAVES + wave) * ROWS_PER_WAVE;

    __shared__ int32_t a_q[M_MAX][8][32];
    __shared__ float   a_d[M_MAX][32];
    __shared__ int32_t a_sum[NEED_SUM ? M_MAX : 1][NEED_SUM ? 32 : 1];

    float acc[ROWS_PER_WAVE][M_MAX];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) acc[r][t] = 0.0f;
    }

    for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
        const int kb  = kb0 + lane;
        const int g   = kb >> 2;
        const int sub = kb & 3;

        #pragma unroll
        for (int t = wave; t < M_MAX; t += WAVES) {
            if (t < M && kb < n_kb) {
                const q8_1_group& grp = acts[size_t(t) * size_t(row_groups) + size_t(g)];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                const Int4 q0 = qp[0], q1 = qp[1];
                a_q[t][0][lane] = q0[0]; a_q[t][1][lane] = q0[1];
                a_q[t][2][lane] = q0[2]; a_q[t][3][lane] = q0[3];
                a_q[t][4][lane] = q1[0]; a_q[t][5][lane] = q1[1];
                a_q[t][6][lane] = q1[2]; a_q[t][7][lane] = q1[3];
                a_d[t][lane]    = grp.d[sub];
                if constexpr (NEED_SUM) {
                    a_sum[t][lane] = sum_q8_block(q0, q1);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_q[t][j][lane] = 0;
                a_d[t][lane] = 0.0f;
                if constexpr (NEED_SUM) a_sum[t][lane] = 0;
            }
        }

        // Overlap global weight DRAM loads with barrier!
        DfSub32W ws[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int gr = row0 + r;
            if (kb < n_kb && gr < N) {
                ws[r] = df_load_sub32<QTYPE>(w_raw + size_t(gr) * row_stride_bytes, kb);
            } else {
                ws[r] = DfSub32W{};
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            const float sa = a_d[t][lane];
            const int32_t sq = NEED_SUM ? a_sum[t][lane] : 0;
            int32_t av[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) av[j] = a_q[t][j][lane];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                acc[r][t] = df_dot_sub32<QTYPE>(ws[r], av, sa, sq, acc[r][t]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int gr = row0 + r;
        if (gr < N) {
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const float val = wave32_sum(acc[r][t]);
                    if (lane == 0) {
                        const size_t off = size_t(t) * size_t(N) + size_t(gr);
                        if (add_residual) out[off] += val;
                        else              out[off]  = val;
                    }
                }
            }
        }
    }
}

// 4B. Multi-Matrix Single-Launch Decode GEMM (Q+K+V or K+V sharing x_q8_1!)
struct DfMultiMatArgs {
    const uint8_t* w[4];
    float*         out[4];
    int            n_rows[4];
    int            wg_start[4];
    int            n_mats;
};

template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_df_gemm_multi_q8_1(
    DfMultiMatArgs args,
    const q8_1_group* __restrict__ acts,
    int M,
    int n_kb,
    int row_groups,
    size_t row_stride_bytes
) {
    constexpr bool NEED_SUM = (QTYPE != QWEN4_TYPE_Q8_0);
    int mat = 0;
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < args.n_mats && static_cast<int>(blockIdx.x) >= args.wg_start[i]) {
            mat = i;
        }
    }
    const uint8_t* __restrict__ w_raw = args.w[mat];
    float* __restrict__ out           = args.out[mat];
    const int N                       = args.n_rows[mat];
    const int local_wg                = static_cast<int>(blockIdx.x) - args.wg_start[mat];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row  = (local_wg * 8 + wave) * 2;
    const bool has0 = (row < N);
    const bool has1 = (row + 1 < N);

    __shared__ int32_t a_q[M_MAX][8][32];
    __shared__ float   a_d[M_MAX][32];
    __shared__ int32_t a_sum[NEED_SUM ? M_MAX : 1][NEED_SUM ? 32 : 1];

    float sum0[M_MAX], sum1[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

    for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
        const int kb  = kb0 + lane;
        const int g   = kb >> 2;
        const int sub = kb & 3;

        #pragma unroll
        for (int t = wave; t < M_MAX; t += 8) {
            if (t < M && kb < n_kb) {
                const q8_1_group& grp = acts[size_t(t) * size_t(row_groups) + size_t(g)];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                const Int4 q0 = qp[0], q1 = qp[1];
                a_q[t][0][lane] = q0[0]; a_q[t][1][lane] = q0[1];
                a_q[t][2][lane] = q0[2]; a_q[t][3][lane] = q0[3];
                a_q[t][4][lane] = q1[0]; a_q[t][5][lane] = q1[1];
                a_q[t][6][lane] = q1[2]; a_q[t][7][lane] = q1[3];
                a_d[t][lane]    = grp.d[sub];
                if constexpr (NEED_SUM) a_sum[t][lane] = sum_q8_block(q0, q1);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_q[t][j][lane] = 0;
                a_d[t][lane] = 0.0f;
                if constexpr (NEED_SUM) a_sum[t][lane] = 0;
            }
        }

        DfSub32W w0{}, w1{};
        if (kb < n_kb) {
            if (has0) w0 = df_load_sub32<QTYPE>(w_raw + size_t(row) * row_stride_bytes, kb);
            if (has1) w1 = df_load_sub32<QTYPE>(w_raw + size_t(row + 1) * row_stride_bytes, kb);
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            const float sa = a_d[t][lane];
            const int32_t sq = NEED_SUM ? a_sum[t][lane] : 0;
            int32_t av[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) av[j] = a_q[t][j][lane];
            sum0[t] = df_dot_sub32<QTYPE>(w0, av, sa, sq, sum0[t]);
            sum1[t] = df_dot_sub32<QTYPE>(w1, av, sa, sq, sum1[t]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float v0 = wave32_sum(sum0[t]);
            const float v1 = wave32_sum(sum1[t]);
            if (lane == 0) {
                if (has0) out[size_t(t) * size_t(N) + size_t(row)]     = v0;
                if (has1) out[size_t(t) * size_t(N) + size_t(row + 1)] = v1;
            }
        }
    }
}

// 4C. Fused FFN Gate + Up + SwiGLU -> unified q8_1_group (+ optional FP32)
//     16 waves (512t), 2 rows/wave = 32 contiguous output rows = 1 Q8_1 sub-block!
//     Loads 1 row at a time inside K-loop -> low VGPRs, 0 spills, 200+ GB/s!
template <int QTYPE, int M_MAX, bool EMIT_Q8, bool EMIT_F32>
__global__ __launch_bounds__(512)
void k_df_ffn_gate_up_swiglu_q8(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const q8_1_group* __restrict__ acts,
    q8_1_group* __restrict__ out_q8,
    float* __restrict__ out_f32,
    int M,
    int N_ff,
    int n_kb,
    int in_row_groups,
    int out_row_groups,
    size_t row_stride_bytes
) {
    constexpr bool NEED_SUM = (QTYPE != QWEN4_TYPE_Q8_0);
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int wave     = static_cast<int>(threadIdx.x) >> 5; // 0..15
    const int out_blk  = static_cast<int>(blockIdx.x);       // 0 .. N_ff/32 - 1
    const int row_base = out_blk * 32;
    const int row0     = row_base + wave * 2;

    __shared__ int32_t a_q[M_MAX][8][32];
    __shared__ float   a_d[M_MAX][32];
    __shared__ int32_t a_sum[NEED_SUM ? M_MAX : 1][NEED_SUM ? 32 : 1];
    __shared__ float   s_swiglu[M_MAX][33];

    float g_acc[2][M_MAX];
    float u_acc[2][M_MAX];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) { g_acc[r][t] = 0.0f; u_acc[r][t] = 0.0f; }
    }

    for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
        const int kb  = kb0 + lane;
        const int g   = kb >> 2;
        const int sub = kb & 3;

        if (wave < M_MAX) {
            if (wave < M && kb < n_kb) {
                const q8_1_group& grp = acts[size_t(wave) * size_t(in_row_groups) + size_t(g)];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                const Int4 q0 = qp[0], q1 = qp[1];
                a_q[wave][0][lane] = q0[0]; a_q[wave][1][lane] = q0[1];
                a_q[wave][2][lane] = q0[2]; a_q[wave][3][lane] = q0[3];
                a_q[wave][4][lane] = q1[0]; a_q[wave][5][lane] = q1[1];
                a_q[wave][6][lane] = q1[2]; a_q[wave][7][lane] = q1[3];
                a_d[wave][lane]    = grp.d[sub];
                if constexpr (NEED_SUM) a_sum[wave][lane] = sum_q8_block(q0, q1);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_q[wave][j][lane] = 0;
                a_d[wave][lane] = 0.0f;
                if constexpr (NEED_SUM) a_sum[wave][lane] = 0;
            }
        }
        __syncthreads();

        // Process row 0 then row 1: halves live weight VGPRs -> 0 spills!
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int gr = row0 + r;
            DfSub32W wg{}, wu{};
            if (kb < n_kb && gr < N_ff) {
                wg = df_load_sub32<QTYPE>(w_gate + size_t(gr) * row_stride_bytes, kb);
                wu = df_load_sub32<QTYPE>(w_up   + size_t(gr) * row_stride_bytes, kb);
            }
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                const float sa = a_d[t][lane];
                const int32_t sq = NEED_SUM ? a_sum[t][lane] : 0;
                int32_t av[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) av[j] = a_q[t][j][lane];
                g_acc[r][t] = df_dot_sub32<QTYPE>(wg, av, sa, sq, g_acc[r][t]);
                u_acc[r][t] = df_dot_sub32<QTYPE>(wu, av, sa, sq, u_acc[r][t]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int local_r = wave * 2 + r;
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float gv = wave32_sum(g_acc[r][t]);
                const float uv = wave32_sum(u_acc[r][t]);
                if (lane == 0) {
                    s_swiglu[t][local_r] = silu_f32(gv) * uv;
                }
            }
        }
    }
    __syncthreads();

    if (wave < M) {
        const float v = s_swiglu[wave][lane];
        if constexpr (EMIT_Q8) {
            const float amax = wave32_max(fabsf(v));
            const float d    = amax * (1.0f / 127.0f);
            const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t q  = max(-127, min(127, __float2int_rn(v * inv)));
            const int32_t pk = pack4_i8_wave(q);

            const int out_g   = out_blk >> 2;
            const int out_sub = out_blk & 3;
            q8_1_group& dst   = out_q8[size_t(wave) * size_t(out_row_groups) + size_t(out_g)];
            if ((lane & 3) == 0) dst.qs[out_sub * 8 + (lane >> 2)] = pk;
            if (lane == 0)       dst.d[out_sub] = d;
            if (out_blk == (N_ff >> 5) - 1 && (N_ff & 127) != 0) {
                for (int s = out_sub + 1; s < 4; ++s) {
                    if (lane < 8) dst.qs[s * 8 + lane] = 0;
                    if (lane == 0) dst.d[s] = 0.0f;
                }
            }
        }
        if constexpr (EMIT_F32) {
            out_f32[size_t(wave) * size_t(N_ff) + size_t(row_base + lane)] = v;
        }
    }
}

// 4D. High-BW Vectorized BF16 / F16 / F32 Decode GEMM (M <= 8, 256 elems/tile)
template <int QTYPE, int M_MAX, int WAVES, int ROWS_PER_WAVE>
__global__ __launch_bounds__(WAVES * 32)
void k_df_gemm_float_decode(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * WAVES + wave) * ROWS_PER_WAVE;

    __shared__ alignas(16) float s_x[M_MAX][256];

    float acc[ROWS_PER_WAVE][M_MAX];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) acc[r][t] = 0.0f;
    }

    const int n_tiles = (K + 255) >> 8;
    for (int tile = 0; tile < n_tiles; ++tile) {
        for (int i = tid; i < 256; i += WAVES * 32) {
            const int gk = tile * 256 + i;
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                s_x[t][i] = (t < M && gk < K) ? x_f32[size_t(t) * size_t(K) + size_t(gk)] : 0.0f;
            }
        }

        DfLaneWeights8 lw[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int gr = row0 + r;
            if (gr < N) {
                lw[r] = df_load_lane_weights_256<QTYPE>(w_raw + size_t(gr) * row_stride_bytes, tile, K, lane);
            } else {
                lw[r] = DfLaneWeights8{};
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                acc[r][t] = df_accum_lane_weights_8<QTYPE>(lw[r], s_x[t], acc[r][t]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int gr = row0 + r;
        if (gr < N) {
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const float val = wave32_sum(acc[r][t]);
                    if (lane == 0) {
                        const size_t off = size_t(t) * size_t(N) + size_t(gr);
                        if (add_residual) out[off] += val;
                        else              out[off]  = val;
                    }
                }
            }
        }
    }
}

template <int QTYPE, int M_MAX, bool EMIT_Q8, bool EMIT_F32>
__global__ __launch_bounds__(512)
void k_df_ffn_gate_up_swiglu_float(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x_f32,
    q8_1_group* __restrict__ out_q8,
    float* __restrict__ out_f32,
    int M,
    int N_ff,
    int K,
    int out_row_groups,
    size_t row_stride_bytes
) {
    const int tid      = static_cast<int>(threadIdx.x);
    const int wave     = tid >> 5; // 0..15
    const int lane     = tid & 31;
    const int out_blk  = static_cast<int>(blockIdx.x);
    const int row_base = out_blk * 32;
    const int row0     = row_base + wave * 2;

    __shared__ alignas(16) float s_x[M_MAX][256];
    __shared__ float s_swiglu[M_MAX][33];

    float g_acc[2][M_MAX];
    float u_acc[2][M_MAX];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) { g_acc[r][t] = 0.0f; u_acc[r][t] = 0.0f; }
    }

    const int n_tiles = (K + 255) >> 8;
    for (int tile = 0; tile < n_tiles; ++tile) {
        if (tid < 256) {
            const int gk = tile * 256 + tid;
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                s_x[t][tid] = (t < M && gk < K) ? x_f32[size_t(t) * size_t(K) + size_t(gk)] : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int gr = row0 + r;
            DfLaneWeights8 lwg{}, lwu{};
            if (gr < N_ff) {
                lwg = df_load_lane_weights_256<QTYPE>(w_gate + size_t(gr) * row_stride_bytes, tile, K, lane);
                lwu = df_load_lane_weights_256<QTYPE>(w_up   + size_t(gr) * row_stride_bytes, tile, K, lane);
            }
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                g_acc[r][t] = df_accum_lane_weights_8<QTYPE>(lwg, s_x[t], g_acc[r][t]);
                u_acc[r][t] = df_accum_lane_weights_8<QTYPE>(lwu, s_x[t], u_acc[r][t]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int local_r = wave * 2 + r;
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float gv = wave32_sum(g_acc[r][t]);
                const float uv = wave32_sum(u_acc[r][t]);
                if (lane == 0) s_swiglu[t][local_r] = silu_f32(gv) * uv;
            }
        }
    }
    __syncthreads();

    if (wave < M) {
        const float v = s_swiglu[wave][lane];
        if constexpr (EMIT_Q8) {
            const float amax = wave32_max(fabsf(v));
            const float d    = amax * (1.0f / 127.0f);
            const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t q  = max(-127, min(127, __float2int_rn(v * inv)));
            const int32_t pk = pack4_i8_wave(q);
            const int out_g   = out_blk >> 2;
            const int out_sub = out_blk & 3;
            q8_1_group& dst   = out_q8[size_t(wave) * size_t(out_row_groups) + size_t(out_g)];
            if ((lane & 3) == 0) dst.qs[out_sub * 8 + (lane >> 2)] = pk;
            if (lane == 0)       dst.d[out_sub] = d;
        }
        if constexpr (EMIT_F32) {
            out_f32[size_t(wave) * size_t(N_ff) + size_t(row_base + lane)] = v;
        }
    }
}

// 4E. Prefill INT8 WMMA GEMM for Q8_0 (M > 16: fc 10240->2048 & K/V 2048->256)
template <int BM, int BN, int WAVES_M, int WAVES_N, int BK_BLOCKS>
__global__ __launch_bounds__(WAVES_M * WAVES_N * 32, 2)
void k_df_prefill_wmma_q8_0(
    const df_block_q8_0* __restrict__ w_raw,
    const q8_1_group* __restrict__ acts,
    float* __restrict__ out,
    int M,
    int N,
    int n_kb,
    int row_groups,
    int add_residual
) {
    constexpr int THREADS = WAVES_M * WAVES_N * 32;
    constexpr int WM = (BM / WAVES_M) / 16;
    constexpr int WN = (BN / WAVES_N) / 16;

    const int m_base  = static_cast<int>(blockIdx.x) * BM;
    const int n_base  = static_cast<int>(blockIdx.y) * BN;
    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave / WAVES_N;
    const int wave_n  = wave % WAVES_N;

    __shared__ alignas(16) Int4 s_a_q[BK_BLOCKS][BM][3];
    __shared__ float            s_a_d[BK_BLOCKS][BM];
    __shared__ alignas(16) Int4 s_w_q[BK_BLOCKS][BN][3];
    __shared__ float            s_w_d[BK_BLOCKS][BN];

    Float8 acc[WM][WN];
    #pragma unroll
    for (int tm = 0; tm < WM; ++tm)
        #pragma unroll
        for (int tn = 0; tn < WN; ++tn)
            acc[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int kb0 = 0; kb0 < n_kb; kb0 += BK_BLOCKS) {
        #pragma unroll
        for (int idx = tid; idx < BM * BK_BLOCKS; idx += THREADS) {
            const int m  = idx / BK_BLOCKS;
            const int b  = idx % BK_BLOCKS;
            const int gm = m_base + m;
            const int kb = kb0 + b;
            if (gm < M && kb < n_kb) {
                const q8_1_group& grp = acts[size_t(gm) * size_t(row_groups) + size_t(kb >> 2)];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(kb & 3) * 8]);
                s_a_q[b][m][0] = qp[0];
                s_a_q[b][m][1] = qp[1];
                s_a_d[b][m]    = grp.d[kb & 3];
            } else {
                s_a_q[b][m][0] = {0, 0, 0, 0};
                s_a_q[b][m][1] = {0, 0, 0, 0};
                s_a_d[b][m]    = 0.0f;
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BN * BK_BLOCKS; idx += THREADS) {
            const int r  = idx / BK_BLOCKS;
            const int b  = idx % BK_BLOCKS;
            const int gr = n_base + r;
            const int kb = kb0 + b;
            if (gr < N && kb < n_kb) {
                const df_block_q8_0& wb = w_raw[size_t(gr) * size_t(n_kb) + size_t(kb)];
                int32_t tmp[8];
                __builtin_memcpy(tmp, wb.qs, 32);
                s_w_q[b][r][0] = {tmp[0], tmp[1], tmp[2], tmp[3]};
                s_w_q[b][r][1] = {tmp[4], tmp[5], tmp[6], tmp[7]};
                s_w_d[b][r]    = fp16_to_f32(wb.d);
            } else {
                s_w_q[b][r][0] = {0, 0, 0, 0};
                s_w_q[b][r][1] = {0, 0, 0, 0};
                s_w_d[b][r]    = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int b = 0; b < BK_BLOCKS; ++b) {
            Int4 af0[WM], af1[WM];
            Float8 sa[WM];
            #pragma unroll
            for (int tm = 0; tm < WM; ++tm) {
                const int am_base = (wave_m * WM + tm) * 16;
                const int am      = am_base + lane16;
                af0[tm] = s_a_q[b][am][0];
                af1[tm] = s_a_q[b][am][1];
                #pragma unroll
                for (int j = 0; j < 8; ++j) sa[tm][j] = s_a_d[b][am_base + 2 * j + lane_hi];
            }
            #pragma unroll
            for (int tn = 0; tn < WN; ++tn) {
                const int wn   = (wave_n * WN + tn) * 16 + lane16;
                const Int4 wf0 = s_w_q[b][wn][0];
                const Int4 wf1 = s_w_q[b][wn][1];
                const float sw = s_w_d[b][wn];
                Int8 dots[WM];
                #pragma unroll
                for (int tm = 0; tm < WM; ++tm) {
                    Int8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                    dots[tm] = wmma_i8_16x16x16(af0[tm], wf0, z);
                }
                #pragma unroll
                for (int tm = 0; tm < WM; ++tm) {
                    dots[tm] = wmma_i8_16x16x16(af1[tm], wf1, dots[tm]);
                }
                #pragma unroll
                for (int tm = 0; tm < WM; ++tm) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[tm][tn][j] = __fmaf_rn(sa[tm][j] * sw, static_cast<float>(dots[tm][j]), acc[tm][tn][j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tm = 0; tm < WM; ++tm) {
        const int m_tile_base = m_base + (wave_m * WM + tm) * 16;
        #pragma unroll
        for (int tn = 0; tn < WN; ++tn) {
            const int gn = n_base + (wave_n * WN + tn) * 16 + lane16;
            if (gn < N) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int gm = m_tile_base + 2 * j + lane_hi;
                    if (gm < M) {
                        const size_t off = size_t(gm) * size_t(N) + size_t(gn);
                        if (add_residual) out[off] += acc[tm][tn][j];
                        else              out[off]  = acc[tm][tn][j];
                    }
                }
            }
        }
    }
}

// 4F. Prefill BF16/F16 WMMA GEMM (M > 16: fast BF16/F16 context injection!)
template <bool IS_BF16>
__global__ __launch_bounds__(256, 2)
void k_df_prefill_wmma_bf16_f16(
    const uint16_t* __restrict__ w_raw,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    int add_residual
) {
    // Tile: BM=64, BN=64, BK=32; 8 waves = 2x4 (WM=2, WN=1 -> 32x16 per wave -> low VGPRs, 0 spills!)
    const int m_base  = static_cast<int>(blockIdx.x) * 64;
    const int n_base  = static_cast<int>(blockIdx.y) * 64;
    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 2; // 0..1
    const int wave_n  = wave & 3;  // 0..3

    __shared__ alignas(16) uint16_t s_a[64][40];
    __shared__ alignas(16) uint16_t s_w[64][40];

    Float8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 32) {
        // 64 * 32 = 2048 elements = 8 elements per thread (2 x 4-elem loads)
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * 256 + tid;
            const int r   = idx >> 3;
            const int c4  = (idx & 7) * 4;
            const int gm  = m_base + r;
            const int gn  = n_base + r;
            const int gk  = k0 + c4;

            if (gm < M && gk + 3 < K) {
                const float4 xv = *reinterpret_cast<const float4*>(x_f32 + size_t(gm) * size_t(K) + size_t(gk));
                if constexpr (IS_BF16) {
                    s_a[r][c4 + 0] = f32_to_bf16_rne(xv.x);
                    s_a[r][c4 + 1] = f32_to_bf16_rne(xv.y);
                    s_a[r][c4 + 2] = f32_to_bf16_rne(xv.z);
                    s_a[r][c4 + 3] = f32_to_bf16_rne(xv.w);
                } else {
                    s_a[r][c4 + 0] = f32_to_fp16(xv.x);
                    s_a[r][c4 + 1] = f32_to_fp16(xv.y);
                    s_a[r][c4 + 2] = f32_to_fp16(xv.z);
                    s_a[r][c4 + 3] = f32_to_fp16(xv.w);
                }
            } else {
                for (int q = 0; q < 4; ++q) {
                    if (gm < M && gk + q < K) {
                        const float v = x_f32[size_t(gm) * size_t(K) + size_t(gk + q)];
                        s_a[r][c4 + q] = IS_BF16 ? f32_to_bf16_rne(v) : f32_to_fp16(v);
                    } else {
                        s_a[r][c4 + q] = 0u;
                    }
                }
            }

            if (gn < N && gk + 3 < K) {
                const uint2 wv = *reinterpret_cast<const uint2*>(w_raw + size_t(gn) * size_t(K) + size_t(gk));
                *reinterpret_cast<uint2*>(&s_w[r][c4]) = wv;
            } else {
                for (int q = 0; q < 4; ++q) {
                    s_w[r][c4 + q] = (gn < N && gk + q < K) ? w_raw[size_t(gn) * size_t(K) + size_t(gk + q)] : 0u;
                }
            }
        }
        __syncthreads();

        const int m_sub = wave_m * 32;
        const int n_sub = wave_n * 16;
        #pragma unroll
        for (int ko = 0; ko < 32; ko += 16) {
            if constexpr (IS_BF16) {
                const Bf16_16 b  = load_bf16_16_lds(&s_w[n_sub + lane16][ko]);
                const Bf16_16 a0 = load_bf16_16_lds(&s_a[m_sub +  0 + lane16][ko]);
                const Bf16_16 a1 = load_bf16_16_lds(&s_a[m_sub + 16 + lane16][ko]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b, acc1);
            } else {
                const Half16 b  = load_half16_lds(reinterpret_cast<const _Float16*>(&s_w[n_sub + lane16][ko]));
                const Half16 a0 = load_half16_lds(reinterpret_cast<const _Float16*>(&s_a[m_sub +  0 + lane16][ko]));
                const Half16 a1 = load_half16_lds(reinterpret_cast<const _Float16*>(&s_a[m_sub + 16 + lane16][ko]));
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
            }
        }
        __syncthreads();
    }

    const int gn = n_base + wave_n * 16 + lane16;
    if (gn < N) {
        const int m0 = m_base + wave_m * 32;
        const int m1 = m0 + 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gm0 = m0 + 2 * j + lane_hi;
            if (gm0 < M) {
                const size_t off = size_t(gm0) * size_t(N) + size_t(gn);
                if (add_residual) out[off] += acc0[j]; else out[off] = acc0[j];
            }
            const int gm1 = m1 + 2 * j + lane_hi;
            if (gm1 < M) {
                const size_t off = size_t(gm1) * size_t(N) + size_t(gn);
                if (add_residual) out[off] += acc1[j]; else out[off] = acc1[j];
            }
        }
    }
}

// ============================================================================
// 5. QK-Norm (D=128, raw w) + Full-128 NeoX RoPE (theta=1e7 FP64 LUT) + SWA Ring Store
// ============================================================================
template <bool KV_F16, bool THETA_10M>
__global__ __launch_bounds__(128)
void k_df_k_norm_rope_and_store_swa(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_opt,
    void* __restrict__ k_ring,
    void* __restrict__ v_ring,
    int t_start,
    int n_active,
    int inject_pos,
    int ring_write_pos,
    int ring_cap,
    float rope_theta,
    float eps
) {
    const int local_t = static_cast<int>(blockIdx.x);
    const int kv_h    = static_cast<int>(blockIdx.y); // 0..1
    const int tid     = static_cast<int>(threadIdx.x); // 0..127
    if (local_t >= n_active) return;

    const int tok  = t_start + local_t;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    __shared__ float s_head[DF_HEAD_DIM];
    __shared__ float s_red[4];

    const size_t off = (size_t(tok) * DF_KV_HEADS + size_t(kv_h)) * DF_HEAD_DIM;
    const float kv   = k_in[off + size_t(tid)];
    const float sq   = wave32_sum(kv * kv);
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    s_head[tid] = kv * s_red[0] * k_norm_w[tid];
    __syncthreads();

    constexpr int half_rot      = 64;
    constexpr double TWO_PI     = 6.283185307179586476925286766559;
    constexpr double INV_TWO_PI = 0.15915494309189533576888376337251;
    if (tid < half_rot) {
        const double p    = (pos_opt != nullptr) ? double(pos_opt[tok]) : double(inject_pos + tok);
        const double freq = THETA_10M
            ? DF_ROPE_10M_FREQ_F64[tid]
            : pow(double(rope_theta), -double(2 * tid) * (1.0 / 128.0));
        const double raw  = p * freq;
        const double red  = raw - floor(raw * INV_TWO_PI) * TWO_PI;
        float s, c;
        sincosf(static_cast<float>(red), &s, &c);
        const float x0 = s_head[tid];
        const float x1 = s_head[tid + half_rot];
        s_head[tid]            = x0 * c - x1 * s;
        s_head[tid + half_rot] = x0 * s + x1 * c;
    }
    __syncthreads();

    const float k_rot = s_head[tid];
    const float v_val = v_in[off + size_t(tid)];
    const int slot    = ((ring_cap & (ring_cap - 1)) == 0)
        ? ((ring_write_pos + tok) & (ring_cap - 1))
        : ((ring_write_pos + tok) % ring_cap);
    const size_t ring_off = (size_t(slot) * DF_KV_HEADS + size_t(kv_h)) * DF_HEAD_DIM + size_t(tid);
    if constexpr (KV_F16) {
        static_cast<uint16_t*>(k_ring)[ring_off] = f32_to_fp16(k_rot);
        static_cast<uint16_t*>(v_ring)[ring_off] = f32_to_fp16(v_val);
    } else {
        static_cast<float*>(k_ring)[ring_off] = k_rot;
        static_cast<float*>(v_ring)[ring_off] = v_val;
    }
}

template <bool THETA_10M>
__global__ __launch_bounds__(128)
void k_df_qk_norm_rope_noise(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    int base_pos,
    const qwen4m_dflash_graph_meta_t* __restrict__ d_meta_opt,
    float rope_theta,
    float eps
) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y); // 0..15 = Q, 16..17 = K
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int eff_base_pos = (d_meta_opt != nullptr) ? d_meta_opt->base_pos : base_pos;

    __shared__ float s_head[DF_HEAD_DIM];
    __shared__ float s_red[4];

    const bool is_q = (h < DF_Q_HEADS);
    const size_t off = is_q
        ? (size_t(tok) * DF_Q_HEADS + size_t(h)) * DF_HEAD_DIM
        : (size_t(tok) * DF_KV_HEADS + size_t(h - DF_Q_HEADS)) * DF_HEAD_DIM;
    const float* src = is_q ? (q_in + off) : (k_in + off);
    const float* nw  = is_q ? q_norm_w : k_norm_w;
    float* dst       = is_q ? (q_out + off) : (k_out + off);

    const float v  = src[tid];
    const float sq = wave32_sum(v * v);
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    s_head[tid] = v * s_red[0] * nw[tid];
    __syncthreads();

    constexpr int half_rot      = 64;
    constexpr double TWO_PI     = 6.283185307179586476925286766559;
    constexpr double INV_TWO_PI = 0.15915494309189533576888376337251;
    if (tid < half_rot) {
        const double p    = double(eff_base_pos + tok);
        const double freq = THETA_10M
            ? DF_ROPE_10M_FREQ_F64[tid]
            : pow(double(rope_theta), -double(2 * tid) * (1.0 / 128.0));
        const double raw  = p * freq;
        const double red  = raw - floor(raw * INV_TWO_PI) * TWO_PI;
        float s, c;
        sincosf(static_cast<float>(red), &s, &c);
        const float x0 = s_head[tid];
        const float x1 = s_head[tid + half_rot];
        s_head[tid]            = x0 * c - x1 * s;
        s_head[tid + half_rot] = x0 * s + x1 * c;
    }
    __syncthreads();

    dst[tid] = s_head[tid];
}

// ============================================================================
// 6. GQA=8 SWA Attention (16Q / 2KV / D=128, 4-Wave WMMA FP16, Circular Ring,
//    Split-K Graph-Safe, Runtime is_causal Flag, #pragma clang fp reassociate(off))
// ============================================================================
template <bool KV_F16>
__device__ __forceinline__ void load_df_kv_tile_128_w4(
    const void* __restrict__ ring,
    const float* __restrict__ noise,
    int kv_h,
    int swa_len,
    uint32_t ring_start,
    int ring_cap,
    int kv_start,
    int kv_end,
    _Float16 s_kv[32][136]
) {
    const int tid = static_cast<int>(threadIdx.x); // 0..127 (4 waves)
    const bool pow2 = ((ring_cap & (ring_cap - 1)) == 0);
    const uint32_t ring_mask = static_cast<uint32_t>(ring_cap - 1);

    // 32 rows x 16 Half8 chunks = 512 loads -> 4 iters per thread!
    #pragma unroll 1
    for (int iter = 0; iter < 4; ++iter) {
        const int idx    = iter * 128 + tid;
        const int r      = idx >> 4;        // 0..31
        const int c8     = (idx & 15) * 8;  // 0, 8, ..., 120
        const int kv_pos = kv_start + r;
        Half8 hv;
        if (kv_pos < swa_len) {
            const uint32_t slot = pow2
                ? ((ring_start + static_cast<uint32_t>(kv_pos)) & ring_mask)
                : ((ring_start + static_cast<uint32_t>(kv_pos)) % static_cast<uint32_t>(ring_cap));
            const size_t off = (size_t(slot) * DF_KV_HEADS + size_t(kv_h)) * DF_HEAD_DIM + size_t(c8);
            if constexpr (KV_F16) {
                hv = *reinterpret_cast<const Half8*>(&static_cast<const _Float16*>(ring)[off]);
            } else {
                const float* fp = static_cast<const float*>(ring) + off;
                const float4 v0 = *reinterpret_cast<const float4*>(fp);
                const float4 v1 = *reinterpret_cast<const float4*>(fp + 4);
                hv = {
                    static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                    static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                    static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                    static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
                };
            }
        } else if (kv_pos < kv_end) {
            const int n_idx  = kv_pos - swa_len;
            const size_t off = (size_t(n_idx) * DF_KV_HEADS + size_t(kv_h)) * DF_HEAD_DIM + size_t(c8);
            const float4 v0  = *reinterpret_cast<const float4*>(noise + off);
            const float4 v1  = *reinterpret_cast<const float4*>(noise + off + 4);
            hv = {
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
            };
        } else {
            hv = {0, 0, 0, 0, 0, 0, 0, 0};
        }
        *reinterpret_cast<Half8*>(&s_kv[r][c8]) = hv;
    }
}

template <bool KV_F16, bool SPLIT_K, bool IS_CAUSAL>
__global__ __launch_bounds__(128, 3)
void k_df_swa_attn_wmma(
    const float* __restrict__ q_rot,
    const void* __restrict__ k_ring,
    const void* __restrict__ v_ring,
    const float* __restrict__ k_noise,
    const float* __restrict__ v_noise,
    float* __restrict__ attn_out,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int swa_len,
    int ring_write_pos,
    const qwen4m_dflash_graph_meta_t* __restrict__ d_meta_opt,
    int ring_cap,
    int M,
    int kv_per_split,
    int fixed_n_splits
) {
    #pragma clang fp reassociate(off)
    const int kv_h     = static_cast<int>(blockIdx.x); // 0..1
    const int split_id = static_cast<int>(blockIdx.y); // 0..fixed_n_splits-1

    const int tid     = static_cast<int>(threadIdx.x); // 0..127 (4 waves = 64 Q rows!)
    const int wave    = tid >> 5;                      // 0..3 -> 16 Q rows/wave
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;

    const int eff_swa_len  = (d_meta_opt != nullptr) ? d_meta_opt->swa_len        : swa_len;
    const int eff_ring_pos = (d_meta_opt != nullptr) ? d_meta_opt->ring_write_pos : ring_write_pos;
    const uint32_t ring_start = ((ring_cap & (ring_cap - 1)) == 0)
        ? (static_cast<uint32_t>(eff_ring_pos - eff_swa_len) & static_cast<uint32_t>(ring_cap - 1))
        : static_cast<uint32_t>((((eff_ring_pos - eff_swa_len) % ring_cap) + ring_cap) % ring_cap);

    const int total_q  = DF_GQA_RATIO * M; // up to 64 (8 GQA heads x 8 noise tokens)
    const int total_kv = eff_swa_len + M;
    const int eff_kv_per_split = (SPLIT_K && d_meta_opt != nullptr)
        ? ((((total_kv + fixed_n_splits - 1) / fixed_n_splits) + 31) & ~31)
        : kv_per_split;
    const int kv_begin = SPLIT_K ? (split_id * eff_kv_per_split) : 0;
    const int kv_end   = SPLIT_K ? min(total_kv, kv_begin + eff_kv_per_split) : total_kv;

    // Fast exit for empty splits in fixed-split HIP graphs!
    if constexpr (SPLIT_K) {
        if (kv_begin >= kv_end) {
            if (lane16 == 0) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int pq = wave * 16 + 2 * j + lane_hi;
                    if (pq < total_q) {
                        const int tok = pq >> 3;
                        const int qh  = kv_h * DF_GQA_RATIO + (pq & 7);
                        const size_t q_slot = (size_t(split_id) * size_t(M) + size_t(tok)) * DF_Q_HEADS + size_t(qh);
                        part_ml[q_slot] = make_float2(NEG_MASK_SCORE, 0.0f);
                    }
                }
            }
            return;
        }
    }

    __shared__ alignas(16) _Float16 s_kv[32][136];
    __shared__ alignas(16) _Float16 s_probs[4][16][40];

    // Load Q directly into Wave32 WMMA A registers (each wave owns 16 rows: wave*16 + lane16)!
    Half16 Q_reg[8];
    const int q_local_row = wave * 16 + lane16;
    if (q_local_row < total_q) {
        const int tok = q_local_row >> 3;
        const int qh  = kv_h * DF_GQA_RATIO + (q_local_row & 7);
        const float* qp = q_rot + (size_t(tok) * DF_Q_HEADS + size_t(qh)) * DF_HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const float4 a = *reinterpret_cast<const float4*>(qp + dt * 16 +  0);
            const float4 b = *reinterpret_cast<const float4*>(qp + dt * 16 +  4);
            const float4 c = *reinterpret_cast<const float4*>(qp + dt * 16 +  8);
            const float4 d = *reinterpret_cast<const float4*>(qp + dt * 16 + 12);
            Q_reg[dt] = Half16{
                static_cast<_Float16>(a.x), static_cast<_Float16>(a.y), static_cast<_Float16>(a.z), static_cast<_Float16>(a.w),
                static_cast<_Float16>(b.x), static_cast<_Float16>(b.y), static_cast<_Float16>(b.z), static_cast<_Float16>(b.w),
                static_cast<_Float16>(c.x), static_cast<_Float16>(c.y), static_cast<_Float16>(c.z), static_cast<_Float16>(c.w),
                static_cast<_Float16>(d.x), static_cast<_Float16>(d.y), static_cast<_Float16>(d.z), static_cast<_Float16>(d.w)
            };
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            Q_reg[dt] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    Float8 O_reg[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) O_reg[dt] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i[8], l_i[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_i[j] = NEG_MASK_SCORE;
        l_i[j] = 0.0f;
    }

    for (int kv_start = kv_begin; kv_start < kv_end; kv_start += 32) {
        load_df_kv_tile_128_w4<KV_F16>(k_ring, k_noise, kv_h, eff_swa_len, ring_start, ring_cap, kv_start, kv_end, s_kv);
        __syncthreads();

        Float8 s0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 s1 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const Half16 k0 = load_half16_lds(&s_kv[lane16][dt * 16]);
            const Half16 k1 = load_half16_lds(&s_kv[16 + lane16][dt * 16]);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_reg[dt], k0, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_reg[dt], k1, s1);
        }

        const int  kv_idx0 = kv_start + lane16;
        const int  kv_idx1 = kv_start + 16 + lane16;
        const bool base_v0 = (kv_idx0 < kv_end);
        const bool base_v1 = (kv_idx1 < kv_end);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = 2 * j + lane_hi;
            bool vis0 = base_v0;
            bool vis1 = base_v1;
            if constexpr (IS_CAUSAL) {
                // pq = wave*16 + 2*j + lane_hi -> q_tok = pq >> 3 = (wave << 1) + (j >> 2) (uniform per j!)
                const int max_kv = eff_swa_len + (wave << 1) + (j >> 2);
                vis0 = vis0 && (kv_idx0 <= max_kv);
                vis1 = vis1 && (kv_idx1 <= max_kv);
            }
            const float sc0  = vis0 ? (s0[j] * DF_SCALE) : NEG_MASK_SCORE;
            const float sc1  = vis1 ? (s1[j] * DF_SCALE) : NEG_MASK_SCORE;
            const float tmax = halfwave16_max(fmaxf(sc0, sc1));
            float alpha = 1.0f;
            float p0 = 0.0f;
            float p1 = 0.0f;
            if (tmax > NEG_MASK_THRESH) {
                const float m_new = (l_i[j] > 0.0f) ? fmaxf(m_i[j], tmax) : tmax;
                alpha = (l_i[j] > 0.0f) ? expf(m_i[j] - m_new) : 0.0f;
                p0 = (sc0 > NEG_MASK_THRESH) ? expf(sc0 - m_new) : 0.0f;
                p1 = (sc1 > NEG_MASK_THRESH) ? expf(sc1 - m_new) : 0.0f;
                const float psum = halfwave16_sum(p0 + p1);
                l_i[j] = l_i[j] * alpha + psum;
                m_i[j] = m_new;
            }
            s_probs[wave][r][lane16]      = static_cast<_Float16>(p0);
            s_probs[wave][r][16 + lane16] = static_cast<_Float16>(p1);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) O_reg[dt][j] *= alpha;
        }
        __syncthreads();

        load_df_kv_tile_128_w4<KV_F16>(v_ring, v_noise, kv_h, eff_swa_len, ring_start, ring_cap, kv_start, kv_end, s_kv);
        __syncthreads();

        const Half16 p0_frag = load_half16_lds(&s_probs[wave][lane16][0]);
        const Half16 p1_frag = load_half16_lds(&s_probs[wave][lane16][16]);

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d = dt * 16 + lane16;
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

    if constexpr (SPLIT_K) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int pq = wave * 16 + 2 * j + lane_hi;
            if (pq < total_q) {
                const int tok = pq >> 3;
                const int qh  = kv_h * DF_GQA_RATIO + (pq & 7);
                const size_t q_slot = (size_t(split_id) * size_t(M) + size_t(tok)) * DF_Q_HEADS + size_t(qh);
                if (lane16 == 0) part_ml[q_slot] = make_float2(m_i[j], l_i[j]);
                const size_t o_base = q_slot * DF_HEAD_DIM;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) part_o[o_base + size_t(dt * 16 + lane16)] = O_reg[dt][j];
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int pq = wave * 16 + 2 * j + lane_hi;
            if (pq < total_q) {
                const int tok = pq >> 3;
                const int qh  = kv_h * DF_GQA_RATIO + (pq & 7);
                const float inv_l = 1.0f / fmaxf(l_i[j], 1e-12f);
                const size_t out_base = (size_t(tok) * DF_Q_HEADS + size_t(qh)) * DF_HEAD_DIM;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) attn_out[out_base + size_t(dt * 16 + lane16)] = O_reg[dt][j] * inv_l;
            }
        }
    }
}

// Split-K Reduce: 1 WG (128 threads) = 1 head (128 dims = EXACTLY 1 q8_1_group!)
// Fuses optional unified q8_1_group emission directly into the reduce (0 extra launch!).
template <bool EMIT_Q8>
__global__ __launch_bounds__(128)
void k_df_swa_splitk_reduce(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    float* __restrict__ attn_out,
    q8_1_group* __restrict__ attn_out_q8,
    int M,
    int n_splits
) {
    #pragma clang fp reassociate(off)
    const int qh  = static_cast<int>(blockIdx.x); // 0..15
    const int tok = static_cast<int>(blockIdx.y); // 0..M-1
    const int d   = static_cast<int>(threadIdx.x); // 0..127

    const size_t stride_ml = size_t(M) * DF_Q_HEADS;
    const size_t base_ml   = size_t(tok) * DF_Q_HEADS + size_t(qh);

    float m_global = NEG_MASK_SCORE;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = part_ml[size_t(s) * stride_ml + base_ml];
        if (ml.y > 0.0f) m_global = fmaxf(m_global, ml.x);
    }

    float l_global = 0.0f;
    float acc = 0.0f;
    if (m_global > NEG_MASK_THRESH) {
        for (int s = 0; s < n_splits; ++s) {
            const size_t slot = size_t(s) * stride_ml + base_ml;
            const float2 ml   = part_ml[slot];
            if (ml.y > 0.0f) {
                const float w = expf(ml.x - m_global);
                l_global = fmaf(w, ml.y, l_global);
                acc      = fmaf(w, part_o[slot * DF_HEAD_DIM + size_t(d)], acc);
            }
        }
    }
    const float val = acc / fmaxf(l_global, 1e-12f);
    attn_out[base_ml * DF_HEAD_DIM + size_t(d)] = val;

    if constexpr (EMIT_Q8) {
        const int sub  = d >> 5;  // 0..3 (4 waves = 4 sub-blocks of 32!)
        const int lane = d & 31;  // 0..31
        const float amax = wave32_max(fabsf(val));
        const float sc   = amax * (1.0f / 127.0f);
        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q  = max(-127, min(127, __float2int_rn(val * inv)));
        const int32_t pk = pack4_i8_wave(q);
        q8_1_group& dst  = attn_out_q8[size_t(tok) * DF_Q_HEADS + size_t(qh)];
        if ((lane & 3) == 0) dst.qs[sub * 8 + (lane >> 2)] = pk;
        if (lane == 0)       dst.d[sub] = sc;
    }
}

// ============================================================================
// 7. Borrowed Target LM-Head Exact Top-16 (Zero Full-Vocab Write!)
// ============================================================================

// Helper: update per-wave LDS top-16 table on lane==0 (99.9% fail threshold check immediately!)
__device__ __forceinline__ void update_wave_top16(
    float val,
    uint32_t id,
    float* __restrict__ top_v,
    uint32_t* __restrict__ top_id,
    float& min_v,
    uint32_t& min_id,
    int& min_slot
) {
    if (pair_is_better(val, id, min_v, min_id)) {
        top_v[min_slot]  = val;
        top_id[min_slot] = id;
        float    nv = top_v[0];
        uint32_t ni = top_id[0];
        int      ns = 0;
        #pragma unroll
        for (int k = 1; k < SEL_TOPK; ++k) {
            const float    cv = top_v[k];
            const uint32_t ci = top_id[k];
            if (pair_is_better(nv, ni, cv, ci)) {
                nv = cv; ni = ci; ns = k;
            }
        }
        min_v    = nv;
        min_id   = ni;
        min_slot = ns;
    }
}

// 7A. Ultra-Fast LDS-Cached 0-Barrier, 0-Bank-Conflict Persistent Stage-1 for K <= 2048 (n_kb <= 64)!
//     Preloads ALL M x 64 activation blocks ONCE into LDS as [M_MAX][2][8][32] (lane innermost ->
//     ZERO LDS bank conflicts!) -> ZERO __syncthreads() across all 248,320 vocab rows!
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_df_lm_head_top16_cached_sub32(
    const uint8_t* __restrict__ w_raw,
    const q8_1_group* __restrict__ acts,
    Top16Pair* __restrict__ partials, // [M, gridDim.x, 16]
    int M,
    int V,
    int n_kb,
    int row_groups,
    size_t row_stride_bytes
) {
    constexpr bool NEED_SUM = (QTYPE != QWEN4_TYPE_Q8_0);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int wg   = static_cast<int>(blockIdx.x);

    __shared__ int32_t  s_aq[M_MAX][2][8][32];
    __shared__ float    s_ad[M_MAX][2][32];
    __shared__ int32_t  s_asum[NEED_SUM ? M_MAX : 1][NEED_SUM ? 2 : 1][NEED_SUM ? 32 : 1];
    __shared__ float    s_top_v[8][M_MAX][SEL_TOPK];
    __shared__ uint32_t s_top_id[8][M_MAX][SEL_TOPK];
    __shared__ float    s_min_v[8][M_MAX];
    __shared__ uint32_t s_min_id[8][M_MAX];
    __shared__ int      s_min_slot[8][M_MAX];

    // 1. One-time cooperative preload of ALL M x n_kb (<= 64) activation blocks!
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        const int kb = ch * 32 + lane;
        #pragma unroll
        for (int t = wave; t < M_MAX; t += 8) {
            if (t < M && kb < n_kb) {
                const q8_1_group& grp = acts[size_t(t) * size_t(row_groups) + size_t(kb >> 2)];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(kb & 3) * 8]);
                const Int4 q0 = qp[0], q1 = qp[1];
                s_aq[t][ch][0][lane] = q0[0]; s_aq[t][ch][1][lane] = q0[1];
                s_aq[t][ch][2][lane] = q0[2]; s_aq[t][ch][3][lane] = q0[3];
                s_aq[t][ch][4][lane] = q1[0]; s_aq[t][ch][5][lane] = q1[1];
                s_aq[t][ch][6][lane] = q1[2]; s_aq[t][ch][7][lane] = q1[3];
                s_ad[t][ch][lane]    = grp.d[kb & 3];
                if constexpr (NEED_SUM) s_asum[t][ch][lane] = sum_q8_block(q0, q1);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_aq[t][ch][j][lane] = 0;
                s_ad[t][ch][lane] = 0.0f;
                if constexpr (NEED_SUM) s_asum[t][ch][lane] = 0;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (lane < SEL_TOPK) {
            s_top_v[wave][t][lane]  = NEG_INF_SAFE;
            s_top_id[wave][t][lane] = 0xFFFFFFFFu;
        }
        if (lane == 0) {
            s_min_v[wave][t]    = NEG_INF_SAFE;
            s_min_id[wave][t]   = 0xFFFFFFFFu;
            s_min_slot[wave][t] = 0;
        }
    }
    __syncthreads();

    // 2. Completely barrier-free persistent vocab scan (2 rows/wave = 16 rows/WG)!
    const int stride_rows = static_cast<int>(gridDim.x) * 16;
    const bool has_ch1    = (n_kb > 32);

    for (int row_base = wg * 16; row_base < V; row_base += stride_rows) {
        const int row0  = row_base + wave * 2;
        const bool has0 = (row0 < V);
        const bool has1 = (row0 + 1 < V);
        if (!has0) continue;

        float sum0[M_MAX], sum1[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

        // Chunk 0: kb = 0..31
        {
            const int kb = lane;
            DfSub32W w0{}, w1{};
            if (kb < n_kb) {
                w0 = df_load_sub32<QTYPE>(w_raw + size_t(row0) * row_stride_bytes, kb);
                if (has1) w1 = df_load_sub32<QTYPE>(w_raw + size_t(row0 + 1) * row_stride_bytes, kb);
            }
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                const float sa   = s_ad[t][0][lane];
                const int32_t sq = NEED_SUM ? s_asum[t][0][lane] : 0;
                int32_t av[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) av[j] = s_aq[t][0][j][lane];
                sum0[t] = df_dot_sub32<QTYPE>(w0, av, sa, sq, sum0[t]);
                sum1[t] = df_dot_sub32<QTYPE>(w1, av, sa, sq, sum1[t]);
            }
        }

        // Chunk 1: kb = 32..63
        if (has_ch1) {
            const int kb = 32 + lane;
            DfSub32W w0{}, w1{};
            if (kb < n_kb) {
                w0 = df_load_sub32<QTYPE>(w_raw + size_t(row0) * row_stride_bytes, kb);
                if (has1) w1 = df_load_sub32<QTYPE>(w_raw + size_t(row0 + 1) * row_stride_bytes, kb);
            }
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                const float sa   = s_ad[t][1][lane];
                const int32_t sq = NEED_SUM ? s_asum[t][1][lane] : 0;
                int32_t av[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) av[j] = s_aq[t][1][j][lane];
                sum0[t] = df_dot_sub32<QTYPE>(w0, av, sa, sq, sum0[t]);
                sum1[t] = df_dot_sub32<QTYPE>(w1, av, sa, sq, sum1[t]);
            }
        }

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v0 = wave32_sum(sum0[t]);
                const float v1 = has1 ? wave32_sum(sum1[t]) : NEG_INF_SAFE;
                if (lane == 0) {
                    float    mv = s_min_v[wave][t];
                    uint32_t mi = s_min_id[wave][t];
                    int      ms = s_min_slot[wave][t];
                    update_wave_top16(v0, static_cast<uint32_t>(row0), s_top_v[wave][t], s_top_id[wave][t], mv, mi, ms);
                    if (has1) {
                        update_wave_top16(v1, static_cast<uint32_t>(row0 + 1), s_top_v[wave][t], s_top_id[wave][t], mv, mi, ms);
                    }
                    s_min_v[wave][t]    = mv;
                    s_min_id[wave][t]   = mi;
                    s_min_slot[wave][t] = ms;
                }
            }
        }
    }
    __syncthreads();

    // 3. Merge 8 waves x 16 = 128 candidates per token -> WG exact top-16 (1 wave per token!)
    if (wave < M) {
        const int t = wave;
        Top16Pair* dst = partials + (size_t(t) * size_t(gridDim.x) + size_t(wg)) * SEL_TOPK;
        float    cv[4];
        uint32_t ci[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int idx = c * 32 + lane;
            cv[c] = s_top_v[idx >> 4][t][idx & 15];
            ci[c] = s_top_id[idx >> 4][t][idx & 15];
        }
        for (int k = 0; k < SEL_TOPK; ++k) {
            float    bv   = NEG_INF_SAFE;
            uint32_t bi   = 0xFFFFFFFFu;
            int      bidx = -1;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (pair_is_better(cv[c], ci[c], bv, bi)) {
                    bv = cv[c]; bi = ci[c]; bidx = c * 32 + lane;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov = __shfl_xor(bv, off, DF_WAVE_SIZE);
                const uint32_t oi = __shfl_xor(bi, off, DF_WAVE_SIZE);
                const int      ox = __shfl_xor(bidx, off, DF_WAVE_SIZE);
                if (pair_is_better(ov, oi, bv, bi)) {
                    bv = ov; bi = oi; bidx = ox;
                }
            }
            const int win_idx = __shfl(bidx, 0, DF_WAVE_SIZE);
            if (lane == 0) dst[k] = Top16Pair{ bv, bi };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c * 32 + lane == win_idx) {
                    cv[c] = NEG_INF_SAFE;
                    ci[c] = 0xFFFFFFFFu;
                }
            }
        }
    }
}

// 7A2. Dedicated Peak-BW Zero-Bank-Conflict Persistent BF16 Stage-1 (2 rows/wave, 16 rows/WG)!
//      Uses s_x[M_MAX][8][32] (lane innermost -> ZERO bank conflicts!) + float4 cooperative x loads!
template <int M_MAX>
__global__ __launch_bounds__(256)
void k_df_lm_head_top16_bf16(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    Top16Pair* __restrict__ partials,
    int M,
    int V,
    int K
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int wg   = static_cast<int>(blockIdx.x);

    __shared__ float    s_x[M_MAX][8][32];
    __shared__ float    s_top_v[8][M_MAX][SEL_TOPK];
    __shared__ uint32_t s_top_id[8][M_MAX][SEL_TOPK];
    __shared__ float    s_min_v[8][M_MAX];
    __shared__ uint32_t s_min_id[8][M_MAX];
    __shared__ int      s_min_slot[8][M_MAX];

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (lane < SEL_TOPK) {
            s_top_v[wave][t][lane]  = NEG_INF_SAFE;
            s_top_id[wave][t][lane] = 0xFFFFFFFFu;
        }
        if (lane == 0) {
            s_min_v[wave][t]    = NEG_INF_SAFE;
            s_min_id[wave][t]   = 0xFFFFFFFFu;
            s_min_slot[wave][t] = 0;
        }
    }
    __syncthreads();

    const int n_tiles     = (K + 255) >> 8;
    const int stride_rows = static_cast<int>(gridDim.x) * 16;

    for (int row_base = wg * 16; row_base < V; row_base += stride_rows) {
        const int row0  = row_base + wave * 2;
        const bool has0 = (row0 < V);
        const bool has1 = (row0 + 1 < V);

        float sum0[M_MAX], sum1[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int gk0 = tile * 256 + lane * 8;
            #pragma unroll
            for (int t = wave; t < M_MAX; t += 8) {
                if (t < M && gk0 + 7 < K) {
                    const float4 a = *reinterpret_cast<const float4*>(x_f32 + size_t(t) * size_t(K) + size_t(gk0));
                    const float4 b = *reinterpret_cast<const float4*>(x_f32 + size_t(t) * size_t(K) + size_t(gk0 + 4));
                    s_x[t][0][lane] = a.x; s_x[t][1][lane] = a.y; s_x[t][2][lane] = a.z; s_x[t][3][lane] = a.w;
                    s_x[t][4][lane] = b.x; s_x[t][5][lane] = b.y; s_x[t][6][lane] = b.z; s_x[t][7][lane] = b.w;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_x[t][j][lane] = (t < M && gk0 + j < K) ? x_f32[size_t(t) * size_t(K) + size_t(gk0 + j)] : 0.0f;
                    }
                }
            }

            uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
            if (gk0 + 7 < K) {
                if (has0) r0 = *reinterpret_cast<const uint4*>(w_bf16 + size_t(row0)     * size_t(K) + size_t(gk0));
                if (has1) r1 = *reinterpret_cast<const uint4*>(w_bf16 + size_t(row0 + 1) * size_t(K) + size_t(gk0));
            }
            __syncthreads();

            const float w0[8] = {
                bf16_to_f32(static_cast<uint16_t>(r0.x)), bf16_to_f32(static_cast<uint16_t>(r0.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(r0.y)), bf16_to_f32(static_cast<uint16_t>(r0.y >> 16)),
                bf16_to_f32(static_cast<uint16_t>(r0.z)), bf16_to_f32(static_cast<uint16_t>(r0.z >> 16)),
                bf16_to_f32(static_cast<uint16_t>(r0.w)), bf16_to_f32(static_cast<uint16_t>(r0.w >> 16))
            };
            const float w1[8] = {
                bf16_to_f32(static_cast<uint16_t>(r1.x)), bf16_to_f32(static_cast<uint16_t>(r1.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(r1.y)), bf16_to_f32(static_cast<uint16_t>(r1.y >> 16)),
                bf16_to_f32(static_cast<uint16_t>(r1.z)), bf16_to_f32(static_cast<uint16_t>(r1.z >> 16)),
                bf16_to_f32(static_cast<uint16_t>(r1.w)), bf16_to_f32(static_cast<uint16_t>(r1.w >> 16))
            };

            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float xv = s_x[t][j][lane];
                    sum0[t] = __fmaf_rn(w0[j], xv, sum0[t]);
                    sum1[t] = __fmaf_rn(w1[j], xv, sum1[t]);
                }
            }
            __syncthreads();
        }

        if (has0) {
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const float v0 = wave32_sum(sum0[t]);
                    const float v1 = has1 ? wave32_sum(sum1[t]) : NEG_INF_SAFE;
                    if (lane == 0) {
                        float    mv = s_min_v[wave][t];
                        uint32_t mi = s_min_id[wave][t];
                        int      ms = s_min_slot[wave][t];
                        update_wave_top16(v0, static_cast<uint32_t>(row0), s_top_v[wave][t], s_top_id[wave][t], mv, mi, ms);
                        if (has1) {
                            update_wave_top16(v1, static_cast<uint32_t>(row0 + 1), s_top_v[wave][t], s_top_id[wave][t], mv, mi, ms);
                        }
                        s_min_v[wave][t]    = mv;
                        s_min_id[wave][t]   = mi;
                        s_min_slot[wave][t] = ms;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (wave < M) {
        const int t = wave;
        Top16Pair* dst = partials + (size_t(t) * size_t(gridDim.x) + size_t(wg)) * SEL_TOPK;
        float    cv[4];
        uint32_t ci[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int idx = c * 32 + lane;
            cv[c] = s_top_v[idx >> 4][t][idx & 15];
            ci[c] = s_top_id[idx >> 4][t][idx & 15];
        }
        for (int k = 0; k < SEL_TOPK; ++k) {
            float    bv   = NEG_INF_SAFE;
            uint32_t bi   = 0xFFFFFFFFu;
            int      bidx = -1;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (pair_is_better(cv[c], ci[c], bv, bi)) {
                    bv = cv[c]; bi = ci[c]; bidx = c * 32 + lane;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov = __shfl_xor(bv, off, DF_WAVE_SIZE);
                const uint32_t oi = __shfl_xor(bi, off, DF_WAVE_SIZE);
                const int      ox = __shfl_xor(bidx, off, DF_WAVE_SIZE);
                if (pair_is_better(ov, oi, bv, bi)) {
                    bv = ov; bi = oi; bidx = ox;
                }
            }
            const int win_idx = __shfl(bidx, 0, DF_WAVE_SIZE);
            if (lane == 0) dst[k] = Top16Pair{ bv, bi };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c * 32 + lane == win_idx) {
                    cv[c] = NEG_INF_SAFE;
                    ci[c] = 0xFFFFFFFFu;
                }
            }
        }
    }
}

// 7B. General FP32 Stage-1 for BF16, F16, F32, K-quants, or K > 2048
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_df_lm_head_top16_stage1_safe(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    Top16Pair* __restrict__ partials,
    int M,
    int V,
    int K,
    size_t row_stride_bytes
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wg   = static_cast<int>(blockIdx.x);

    __shared__ alignas(16) float s_x[M_MAX][256];
    __shared__ float    s_top_v[8][M_MAX][SEL_TOPK];
    __shared__ uint32_t s_top_id[8][M_MAX][SEL_TOPK];
    __shared__ float    s_min_v[8][M_MAX];
    __shared__ uint32_t s_min_id[8][M_MAX];
    __shared__ int      s_min_slot[8][M_MAX];

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (lane < SEL_TOPK) {
            s_top_v[wave][t][lane]  = NEG_INF_SAFE;
            s_top_id[wave][t][lane] = 0xFFFFFFFFu;
        }
        if (lane == 0) {
            s_min_v[wave][t]    = NEG_INF_SAFE;
            s_min_id[wave][t]   = 0xFFFFFFFFu;
            s_min_slot[wave][t] = 0;
        }
    }
    __syncthreads();

    const int n_tiles     = (K + 255) >> 8;
    const int stride_rows = static_cast<int>(gridDim.x) * 8;

    for (int row_base = wg * 8; row_base < V; row_base += stride_rows) {
        const int  row = row_base + wave;
        const bool has = (row < V);
        const uint8_t* row_ptr = has ? (w_raw + size_t(row) * row_stride_bytes) : w_raw;

        float acc[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) acc[t] = 0.0f;

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int gk = tile * 256 + tid;
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                s_x[t][tid] = (t < M && gk < K) ? x[size_t(t) * size_t(K) + size_t(gk)] : 0.0f;
            }
            DfLaneWeights8 lw{};
            if (has) lw = df_load_lane_weights_256<QTYPE>(row_ptr, tile, K, lane);
            __syncthreads();

            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                acc[t] = df_accum_lane_weights_8<QTYPE>(lw, s_x[t], acc[t]);
            }
            __syncthreads();
        }

        if (has) {
            const uint32_t urow = static_cast<uint32_t>(row);
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const float val = wave32_sum(acc[t]);
                    if (lane == 0) {
                        float    mv = s_min_v[wave][t];
                        uint32_t mi = s_min_id[wave][t];
                        int      ms = s_min_slot[wave][t];
                        update_wave_top16(val, urow, s_top_v[wave][t], s_top_id[wave][t], mv, mi, ms);
                        s_min_v[wave][t]    = mv;
                        s_min_id[wave][t]   = mi;
                        s_min_slot[wave][t] = ms;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (wave < M) {
        const int t = wave;
        Top16Pair* dst = partials + (size_t(t) * size_t(gridDim.x) + size_t(wg)) * SEL_TOPK;
        float    cv[4];
        uint32_t ci[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int idx = c * 32 + lane;
            cv[c] = s_top_v[idx >> 4][t][idx & 15];
            ci[c] = s_top_id[idx >> 4][t][idx & 15];
        }
        for (int k = 0; k < SEL_TOPK; ++k) {
            float    bv   = NEG_INF_SAFE;
            uint32_t bi   = 0xFFFFFFFFu;
            int      bidx = -1;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (pair_is_better(cv[c], ci[c], bv, bi)) {
                    bv = cv[c]; bi = ci[c]; bidx = c * 32 + lane;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov = __shfl_xor(bv, off, DF_WAVE_SIZE);
                const uint32_t oi = __shfl_xor(bi, off, DF_WAVE_SIZE);
                const int      ox = __shfl_xor(bidx, off, DF_WAVE_SIZE);
                if (pair_is_better(ov, oi, bv, bi)) {
                    bv = ov; bi = oi; bidx = ox;
                }
            }
            const int win_idx = __shfl(bidx, 0, DF_WAVE_SIZE);
            if (lane == 0) dst[k] = Top16Pair{ bv, bi };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c * 32 + lane == win_idx) {
                    cv[c] = NEG_INF_SAFE;
                    ci[c] = 0xFFFFFFFFu;
                }
            }
        }
    }
}

// 7C. Stage 2: Exact sorted Top-16 merge over (n_wgs * 16) candidates per token (no softcap!)
__global__ __launch_bounds__(256)
void k_df_lm_head_top16_stage2(
    Top16Pair* __restrict__ partials,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int n_cands
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    Top16Pair* row = partials + size_t(m) * size_t(n_cands);
    __shared__ float    s_v[8];
    __shared__ uint32_t s_i[8];
    __shared__ int      s_idx[8];

    for (int k = 0; k < SEL_TOPK; ++k) {
        float    bv   = NEG_INF_SAFE;
        uint32_t bi   = 0xFFFFFFFFu;
        int      bidx = -1;
        for (int c = tid; c < n_cands; c += 256) {
            const Top16Pair p = row[c];
            if (pair_is_better(p.val, p.id, bv, bi)) {
                bv = p.val; bi = p.id; bidx = c;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float    ov = __shfl_xor(bv, off, DF_WAVE_SIZE);
            const uint32_t oi = __shfl_xor(bi, off, DF_WAVE_SIZE);
            const int      ox = __shfl_xor(bidx, off, DF_WAVE_SIZE);
            if (pair_is_better(ov, oi, bv, bi)) {
                bv = ov; bi = oi; bidx = ox;
            }
        }
        if (lane == 0) {
            s_v[wave]   = bv;
            s_i[wave]   = bi;
            s_idx[wave] = bidx;
        }
        __syncthreads();

        if (tid == 0) {
            float    fv   = s_v[0];
            uint32_t fi   = s_i[0];
            int      fidx = s_idx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (pair_is_better(s_v[w], s_i[w], fv, fi)) {
                    fv = s_v[w]; fi = s_i[w]; fidx = s_idx[w];
                }
            }
            out_ids[size_t(m) * SEL_TOPK + size_t(k)]  = fi;
            out_vals[size_t(m) * SEL_TOPK + size_t(k)] = fv;
            if (fidx >= 0) row[fidx] = Top16Pair{ NEG_INF_SAFE, 0xFFFFFFFFu };
        }
        __threadfence_block();
        __syncthreads();
    }
}

// ============================================================================
// 8. Rank-256 Candidate Selector Transitions (Top-16 x Top-16, No Softcapping)
// ============================================================================
template <int QTYPE>
__device__ __forceinline__ void dequant_row_rank256_typed(
    const uint8_t* __restrict__ base_ptr,
    size_t row_stride_bytes,
    uint32_t row_id,
    int lane,
    float* __restrict__ dst_256,
    const float* __restrict__ gate_opt
) {
    const uint8_t* rp = base_ptr + size_t(row_id) * row_stride_bytes;
    const DfLaneWeights8 lw = df_load_lane_weights_256<QTYPE>(rp, 0, SEL_RANK, lane);
    const float v0[4] = { lw.w0.x + lw.m0, lw.w0.y + lw.m0, lw.w0.z + lw.m0, lw.w0.w + lw.m0 };
    const float v1[4] = { lw.w1.x + lw.m1, lw.w1.y + lw.m1, lw.w1.z + lw.m1, lw.w1.w + lw.m1 };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int o0 = lw.off0 + i;
        const int o1 = lw.off1 + i;
        dst_256[o0] = (gate_opt != nullptr) ? (v0[i] * gate_opt[o0]) : v0[i];
        dst_256[o1] = (gate_opt != nullptr) ? (v1[i] * gate_opt[o1]) : v1[i];
    }
}

__device__ __noinline__ void dequant_row_rank256_generic(
    const uint8_t* __restrict__ base_ptr,
    int qtype,
    size_t row_stride_bytes,
    uint32_t row_id,
    int lane,
    float* __restrict__ dst_256,
    const float* __restrict__ gate_opt
) {
    switch (qtype) {
        case QWEN4_TYPE_Q8_0:           dequant_row_rank256_typed<QWEN4_TYPE_Q8_0>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_BF16:           dequant_row_rank256_typed<QWEN4_TYPE_BF16>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_F16:            dequant_row_rank256_typed<QWEN4_TYPE_F16>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_Q4_0:           dequant_row_rank256_typed<QWEN4_TYPE_Q4_0>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_Q5_0:           dequant_row_rank256_typed<QWEN4_TYPE_Q5_0>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_Q5_1:           dequant_row_rank256_typed<QWEN4_TYPE_Q5_1>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_IQ4_NL:         dequant_row_rank256_typed<QWEN4_TYPE_IQ4_NL>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_Q4_K:           dequant_row_rank256_typed<QWEN4_TYPE_Q4_K>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_Q5_K:           dequant_row_rank256_typed<QWEN4_TYPE_Q5_K>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_Q6_K:           dequant_row_rank256_typed<QWEN4_TYPE_Q6_K>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_ABYSS_Q4_G32:   dequant_row_rank256_typed<QWEN4_TYPE_ABYSS_Q4_G32>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_ABYSS_Q5_G32:   dequant_row_rank256_typed<QWEN4_TYPE_ABYSS_Q5_G32>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_ABYSS_Q4_128Z6: dequant_row_rank256_typed<QWEN4_TYPE_ABYSS_Q4_128Z6>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        case QWEN4_TYPE_ABYSS_Q5_128Z6: dequant_row_rank256_typed<QWEN4_TYPE_ABYSS_Q5_128Z6>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
        default:                        dequant_row_rank256_typed<QWEN4_TYPE_F32>(base_ptr, row_stride_bytes, row_id, lane, dst_256, gate_opt); break;
    }
}

template <int QTYPE>
__global__ __launch_bounds__(256)
void k_df_selector_transitions_same(
    const float* __restrict__ gate,
    const uint32_t* __restrict__ top16_ids,
    const float* __restrict__ top16_vals,
    const uint8_t* __restrict__ pred_raw,
    size_t pred_row_bytes,
    const uint8_t* __restrict__ succ_raw,
    size_t succ_row_bytes,
    uint32_t anchor_token,
    const qwen4m_dflash_graph_meta_t* __restrict__ d_meta_opt,
    float* __restrict__ transitions_out,
    int vocab_size,
    int gate_has_row0
) {
    const int pos_idx = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;

    __shared__ float s_succ[SEL_TOPK][SEL_RANK + 1];
    __shared__ float s_pred[SEL_TOPK][SEL_RANK + 1];
    __shared__ float s_gate[SEL_RANK];
    __shared__ float s_unary[SEL_TOPK];
    __shared__ float s_row0[SEL_TOPK];

    const int gate_row = gate_has_row0 ? (pos_idx + 1) : pos_idx;
    s_gate[tid] = gate[size_t(gate_row) * SEL_RANK + size_t(tid)];
    if (tid < SEL_TOPK) s_unary[tid] = top16_vals[size_t(pos_idx) * SEL_TOPK + size_t(tid)];
    __syncthreads();

    const uint32_t max_id = static_cast<uint32_t>(vocab_size - 1);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int v = wave * 2 + sub;
        const uint32_t raw_id = top16_ids[size_t(pos_idx) * SEL_TOPK + size_t(v)];
        const uint32_t sid    = (raw_id <= max_id) ? raw_id : max_id;
        dequant_row_rank256_typed<QTYPE>(succ_raw, succ_row_bytes, sid, lane, s_succ[v], nullptr);
    }

    if (pos_idx == 0) {
        if (wave == 0) {
            const uint32_t eff_anchor = (d_meta_opt != nullptr) ? d_meta_opt->anchor_token : anchor_token;
            const uint32_t pid = (eff_anchor <= max_id) ? eff_anchor : max_id;
            dequant_row_rank256_typed<QTYPE>(pred_raw, pred_row_bytes, pid, lane, s_pred[0], s_gate);
        }
    } else {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int u = wave * 2 + sub;
            const uint32_t raw_id = top16_ids[size_t(pos_idx - 1) * SEL_TOPK + size_t(u)];
            const uint32_t pid    = (raw_id <= max_id) ? raw_id : max_id;
            dequant_row_rank256_typed<QTYPE>(pred_raw, pred_row_bytes, pid, lane, s_pred[u], s_gate);
        }
    }
    __syncthreads();

    const int u = tid >> 4;
    const int v = tid & 15;
    float* out_pos = transitions_out + size_t(pos_idx) * (SEL_TOPK * SEL_TOPK);

    if (pos_idx == 0) {
        if (u == 0) {
            float dot = 0.0f;
            #pragma unroll 8
            for (int r = 0; r < SEL_RANK; ++r) {
                dot = fmaf(s_succ[v][r], s_pred[0][r], dot);
            }
            s_row0[v] = dot + s_unary[v];
        }
        __syncthreads();
        out_pos[u * SEL_TOPK + v] = s_row0[v];
    } else {
        float dot = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < SEL_RANK; ++r) {
            dot = fmaf(s_succ[v][r], s_pred[u][r], dot);
        }
        out_pos[u * SEL_TOPK + v] = dot + s_unary[v];
    }
}

__global__ __launch_bounds__(256)
void k_df_selector_transitions_mixed(
    const float* __restrict__ gate,
    const uint32_t* __restrict__ top16_ids,
    const float* __restrict__ top16_vals,
    const uint8_t* __restrict__ pred_raw,
    int pred_type,
    size_t pred_row_bytes,
    const uint8_t* __restrict__ succ_raw,
    int succ_type,
    size_t succ_row_bytes,
    uint32_t anchor_token,
    const qwen4m_dflash_graph_meta_t* __restrict__ d_meta_opt,
    float* __restrict__ transitions_out,
    int vocab_size,
    int gate_has_row0
) {
    const int pos_idx = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;

    __shared__ float s_succ[SEL_TOPK][SEL_RANK + 1];
    __shared__ float s_pred[SEL_TOPK][SEL_RANK + 1];
    __shared__ float s_gate[SEL_RANK];
    __shared__ float s_unary[SEL_TOPK];
    __shared__ float s_row0[SEL_TOPK];

    const int gate_row = gate_has_row0 ? (pos_idx + 1) : pos_idx;
    s_gate[tid] = gate[size_t(gate_row) * SEL_RANK + size_t(tid)];
    if (tid < SEL_TOPK) s_unary[tid] = top16_vals[size_t(pos_idx) * SEL_TOPK + size_t(tid)];
    __syncthreads();

    const uint32_t max_id = static_cast<uint32_t>(vocab_size - 1);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int v = wave * 2 + sub;
        const uint32_t raw_id = top16_ids[size_t(pos_idx) * SEL_TOPK + size_t(v)];
        const uint32_t sid    = (raw_id <= max_id) ? raw_id : max_id;
        dequant_row_rank256_generic(succ_raw, succ_type, succ_row_bytes, sid, lane, s_succ[v], nullptr);
    }

    if (pos_idx == 0) {
        if (wave == 0) {
            const uint32_t eff_anchor = (d_meta_opt != nullptr) ? d_meta_opt->anchor_token : anchor_token;
            const uint32_t pid = (eff_anchor <= max_id) ? eff_anchor : max_id;
            dequant_row_rank256_generic(pred_raw, pred_type, pred_row_bytes, pid, lane, s_pred[0], s_gate);
        }
    } else {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int u = wave * 2 + sub;
            const uint32_t raw_id = top16_ids[size_t(pos_idx - 1) * SEL_TOPK + size_t(u)];
            const uint32_t pid    = (raw_id <= max_id) ? raw_id : max_id;
            dequant_row_rank256_generic(pred_raw, pred_type, pred_row_bytes, pid, lane, s_pred[u], s_gate);
        }
    }
    __syncthreads();

    const int u = tid >> 4;
    const int v = tid & 15;
    float* out_pos = transitions_out + size_t(pos_idx) * (SEL_TOPK * SEL_TOPK);

    if (pos_idx == 0) {
        if (u == 0) {
            float dot = 0.0f;
            #pragma unroll 8
            for (int r = 0; r < SEL_RANK; ++r) {
                dot = fmaf(s_succ[v][r], s_pred[0][r], dot);
            }
            s_row0[v] = dot + s_unary[v];
        }
        __syncthreads();
        out_pos[u * SEL_TOPK + v] = s_row0[v];
    } else {
        float dot = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < SEL_RANK; ++r) {
            dot = fmaf(s_succ[v][r], s_pred[u][r], dot);
        }
        out_pos[u * SEL_TOPK + v] = dot + s_unary[v];
    }
}

// ============================================================================
// Internal Host Dispatch Helpers
// ============================================================================
static inline bool is_sub32_sudot4_type(int qtype) {
    return qtype == QWEN4_TYPE_Q8_0 ||
           qtype == QWEN4_TYPE_Q4_0 ||
           qtype == QWEN4_TYPE_ABYSS_Q4_G32 ||
           qtype == QWEN4_TYPE_ABYSS_Q5_G32 ||
           qtype == QWEN4_TYPE_ABYSS_Q4_128Z6 ||
           qtype == QWEN4_TYPE_ABYSS_Q5_128Z6;
}

template <int QTYPE>
static int launch_gemm_q8_1_typed(
    const uint8_t* w_u8,
    const q8_1_group* xq,
    float* out,
    int M,
    int N,
    int K,
    size_t row_stride,
    int add_residual,
    hipStream_t st
) {
    const int n_kb       = K >> 5;
    const int row_groups = (K + 127) >> 7;

    // Prefill INT8 WMMA for Q8_0 when M > 16!
    if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
        if (M > 16) {
            const auto* w_q8 = reinterpret_cast<const df_block_q8_0*>(w_u8);
            if (N <= 64) {
                dim3 grid((M + 31) / 32, (N + 63) / 64);
                hipLaunchKernelGGL((k_df_prefill_wmma_q8_0<32, 64, 2, 2, 2>), grid, dim3(128), 0, st,
                                   w_q8, xq, out, M, N, n_kb, row_groups, add_residual);
            } else if (M < 256) {
                dim3 grid((M + 31) / 32, (N + 127) / 128);
                hipLaunchKernelGGL((k_df_prefill_wmma_q8_0<32, 128, 1, 4, 2>), grid, dim3(128), 0, st,
                                   w_q8, xq, out, M, N, n_kb, row_groups, add_residual);
            } else {
                dim3 grid((M + 127) / 128, (N + 127) / 128);
                hipLaunchKernelGGL((k_df_prefill_wmma_q8_0<128, 128, 4, 2, 2>), grid, dim3(256), 0, st,
                                   w_q8, xq, out, M, N, n_kb, row_groups, add_residual);
            }
            return static_cast<int>(hipGetLastError());
        }
    }

    // Small-N CU saturation: N <= 512 uses 4 waves x 1 row/wave = 4 rows/WG (64..128 WGs across 40 CUs!)
    const bool small_n = (N <= 512);
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mc = (M - m0 < 8) ? (M - m0) : 8;
        const q8_1_group* xm = xq + size_t(m0) * size_t(row_groups);
        float* om            = out + size_t(m0) * size_t(N);
        if (small_n) {
            const dim3 grid((N + 3) / 4);
            if (mc == 1)      hipLaunchKernelGGL((k_df_gemm_q8_1_decode<QTYPE, 1, 4, 1>), grid, dim3(128), 0, st, w_u8, xm, om, mc, N, n_kb, row_groups, row_stride, add_residual);
            else if (mc <= 4) hipLaunchKernelGGL((k_df_gemm_q8_1_decode<QTYPE, 4, 4, 1>), grid, dim3(128), 0, st, w_u8, xm, om, mc, N, n_kb, row_groups, row_stride, add_residual);
            else if (mc == 7) hipLaunchKernelGGL((k_df_gemm_q8_1_decode<QTYPE, 7, 4, 1>), grid, dim3(128), 0, st, w_u8, xm, om, mc, N, n_kb, row_groups, row_stride, add_residual);
            else              hipLaunchKernelGGL((k_df_gemm_q8_1_decode<QTYPE, 8, 4, 1>), grid, dim3(128), 0, st, w_u8, xm, om, mc, N, n_kb, row_groups, row_stride, add_residual);
        } else {
            const dim3 grid((N + 15) / 16);
            if (mc == 1)      hipLaunchKernelGGL((k_df_gemm_q8_1_decode<QTYPE, 1, 8, 2>), grid, dim3(256), 0, st, w_u8, xm, om, mc, N, n_kb, row_groups, row_stride, add_residual);
            else if (mc <= 4) hipLaunchKernelGGL((k_df_gemm_q8_1_decode<QTYPE, 4, 8, 2>), grid, dim3(256), 0, st, w_u8, xm, om, mc, N, n_kb, row_groups, row_stride, add_residual);
            else if (mc == 7) hipLaunchKernelGGL((k_df_gemm_q8_1_decode<QTYPE, 7, 8, 2>), grid, dim3(256), 0, st, w_u8, xm, om, mc, N, n_kb, row_groups, row_stride, add_residual);
            else              hipLaunchKernelGGL((k_df_gemm_q8_1_decode<QTYPE, 8, 8, 2>), grid, dim3(256), 0, st, w_u8, xm, om, mc, N, n_kb, row_groups, row_stride, add_residual);
        }
        hipError_t e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}

template <int QTYPE>
static int launch_gemm_float_typed(
    const uint8_t* w_u8,
    const float* x_f32,
    float* out,
    int M,
    int N,
    int K,
    size_t row_stride,
    int add_residual,
    hipStream_t st
) {
    if constexpr (QTYPE == QWEN4_TYPE_BF16 || QTYPE == QWEN4_TYPE_F16) {
        if (M > 16) {
            dim3 grid((M + 63) / 64, (N + 63) / 64);
            hipLaunchKernelGGL((k_df_prefill_wmma_bf16_f16<QTYPE == QWEN4_TYPE_BF16>), grid, dim3(256), 0, st,
                               reinterpret_cast<const uint16_t*>(w_u8), x_f32, out, M, N, K, add_residual);
            return static_cast<int>(hipGetLastError());
        }
    }

    const bool small_n = (N <= 512);
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mc    = (M - m0 < 8) ? (M - m0) : 8;
        const float* xm = x_f32 + size_t(m0) * size_t(K);
        float* om       = out   + size_t(m0) * size_t(N);
        if (small_n) {
            const dim3 grid((N + 3) / 4);
            if (mc == 1)      hipLaunchKernelGGL((k_df_gemm_float_decode<QTYPE, 1, 4, 1>), grid, dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            else if (mc <= 4) hipLaunchKernelGGL((k_df_gemm_float_decode<QTYPE, 4, 4, 1>), grid, dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            else if (mc == 7) hipLaunchKernelGGL((k_df_gemm_float_decode<QTYPE, 7, 4, 1>), grid, dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            else              hipLaunchKernelGGL((k_df_gemm_float_decode<QTYPE, 8, 4, 1>), grid, dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
        } else {
            const dim3 grid((N + 15) / 16);
            if (mc == 1)      hipLaunchKernelGGL((k_df_gemm_float_decode<QTYPE, 1, 8, 2>), grid, dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            else if (mc <= 4) hipLaunchKernelGGL((k_df_gemm_float_decode<QTYPE, 4, 8, 2>), grid, dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            else if (mc == 7) hipLaunchKernelGGL((k_df_gemm_float_decode<QTYPE, 7, 8, 2>), grid, dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            else              hipLaunchKernelGGL((k_df_gemm_float_decode<QTYPE, 8, 8, 2>), grid, dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
        }
        hipError_t e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}

template <int QTYPE>
static int launch_lm_head_top16_typed(
    const uint8_t* w_u8,
    const q8_1_group* xq_opt,
    const float* x_f32_opt,
    uint32_t* out_ids,
    float* out_vals,
    Top16Pair* partials,
    int M,
    int V,
    int K,
    size_t row_stride,
    hipStream_t st
) {
    const int n_kb       = K >> 5;
    const int row_groups = (K + 127) >> 7;
    const int max_wgs16  = (V + 15) / 16;
    const int grid_sub32 = (max_wgs16 < LM_TOP16_WGS) ? max_wgs16 : LM_TOP16_WGS;
    const int max_wgs8   = (V + 7) / 8;
    const int grid_safe  = (max_wgs8 < LM_TOP16_WGS) ? max_wgs8 : LM_TOP16_WGS;

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mc       = (M - m0 < 8) ? (M - m0) : 8;
        uint32_t* id_m     = out_ids  + size_t(m0) * SEL_TOPK;
        float*    val_m    = out_vals + size_t(m0) * SEL_TOPK;
        Top16Pair* part_m  = partials + size_t(m0) * (LM_TOP16_WGS * SEL_TOPK);
        int stage1_wgs     = grid_safe;

        if constexpr (QTYPE == QWEN4_TYPE_Q8_0 || QTYPE == QWEN4_TYPE_Q4_0 ||
                      QTYPE == QWEN4_TYPE_ABYSS_Q4_G32 || QTYPE == QWEN4_TYPE_ABYSS_Q5_G32 ||
                      QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6 || QTYPE == QWEN4_TYPE_ABYSS_Q5_128Z6) {
            if (n_kb <= 64 && (K & 31) == 0 && (xq_opt != nullptr || x_f32_opt != nullptr)) {
                stage1_wgs = grid_sub32;
                const q8_1_group* xm = nullptr;
                if (xq_opt != nullptr) {
                    xm = xq_opt + size_t(m0) * size_t(row_groups);
                } else {
                    const size_t part_bytes = align_up_256(size_t(M) * LM_TOP16_WGS * SEL_TOPK * sizeof(Top16Pair));
                    auto* scratch_q8 = reinterpret_cast<q8_1_group*>(reinterpret_cast<uint8_t*>(partials) + part_bytes);
                    const int total_g = mc * row_groups;
                    hipLaunchKernelGGL(k_df_quantize_q8_1, dim3((total_g + 7) / 8), dim3(256), 0, st,
                                       x_f32_opt + size_t(m0) * size_t(K), scratch_q8, mc, K, row_groups);
                    hipError_t qe = hipGetLastError();
                    if (qe != hipSuccess) return static_cast<int>(qe);
                    xm = scratch_q8;
                }

                if (mc == 1)      hipLaunchKernelGGL((k_df_lm_head_top16_cached_sub32<QTYPE, 1>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xm, part_m, mc, V, n_kb, row_groups, row_stride);
                else if (mc <= 4) hipLaunchKernelGGL((k_df_lm_head_top16_cached_sub32<QTYPE, 4>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xm, part_m, mc, V, n_kb, row_groups, row_stride);
                else if (mc == 7) hipLaunchKernelGGL((k_df_lm_head_top16_cached_sub32<QTYPE, 7>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xm, part_m, mc, V, n_kb, row_groups, row_stride);
                else              hipLaunchKernelGGL((k_df_lm_head_top16_cached_sub32<QTYPE, 8>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xm, part_m, mc, V, n_kb, row_groups, row_stride);
            } else {
                if (!x_f32_opt) return static_cast<int>(hipErrorInvalidValue);
                const float* xf = x_f32_opt + size_t(m0) * size_t(K);
                if (mc == 1)      hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 1>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
                else if (mc <= 4) hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 4>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
                else if (mc == 7) hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 7>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
                else              hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 8>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
            }
        } else if constexpr (QTYPE == QWEN4_TYPE_BF16) {
            if (!x_f32_opt) return static_cast<int>(hipErrorInvalidValue);
            const float* xf = x_f32_opt + size_t(m0) * size_t(K);
            if ((K & 7) == 0) {
                stage1_wgs = grid_sub32;
                const auto* w_bf = reinterpret_cast<const uint16_t*>(w_u8);
                if (mc == 1)      hipLaunchKernelGGL((k_df_lm_head_top16_bf16<1>), dim3(stage1_wgs), dim3(256), 0, st, w_bf, xf, part_m, mc, V, K);
                else if (mc <= 4) hipLaunchKernelGGL((k_df_lm_head_top16_bf16<4>), dim3(stage1_wgs), dim3(256), 0, st, w_bf, xf, part_m, mc, V, K);
                else if (mc == 7) hipLaunchKernelGGL((k_df_lm_head_top16_bf16<7>), dim3(stage1_wgs), dim3(256), 0, st, w_bf, xf, part_m, mc, V, K);
                else              hipLaunchKernelGGL((k_df_lm_head_top16_bf16<8>), dim3(stage1_wgs), dim3(256), 0, st, w_bf, xf, part_m, mc, V, K);
            } else {
                if (mc == 1)      hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 1>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
                else if (mc <= 4) hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 4>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
                else if (mc == 7) hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 7>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
                else              hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 8>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
            }
        } else {
            if (!x_f32_opt) return static_cast<int>(hipErrorInvalidValue);
            const float* xf = x_f32_opt + size_t(m0) * size_t(K);
            if (mc == 1)      hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 1>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
            else if (mc <= 4) hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 4>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
            else if (mc == 7) hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 7>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
            else              hipLaunchKernelGGL((k_df_lm_head_top16_stage1_safe<QTYPE, 8>), dim3(stage1_wgs), dim3(256), 0, st, w_u8, xf, part_m, mc, V, K, row_stride);
        }

        hipError_t e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);

        hipLaunchKernelGGL(k_df_lm_head_top16_stage2, dim3(mc), dim3(256), 0, st,
                           part_m, id_m, val_m, stage1_wgs * SEL_TOPK);
        e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}

static int launch_swa_attn_internal(
    const float* q_rot,
    const void* k_ring,
    const void* v_ring,
    const float* k_noise,
    const float* v_noise,
    float* attn_out,
    void* attn_out_q8_opt,
    void* workspace,
    size_t workspace_bytes,
    int kv_is_f16,
    int swa_len,
    int ring_write_pos,
    const qwen4m_dflash_graph_meta_t* d_meta_opt,
    int ring_cap,
    int M,
    int fixed_n_splits,
    int is_causal,
    hipStream_t st
) {
    const bool use_graph = (d_meta_opt != nullptr);
    int n_splits = 1;
    int kv_per_split = 0;

    if (use_graph) {
        if (fixed_n_splits < 1 || fixed_n_splits > DF_MAX_SPLITS) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        n_splits = fixed_n_splits;
        if (n_splits > 1) {
            const size_t req_ws = qwen4m_dflash_swa_workspace_bytes(M, DF_Q_HEADS, DF_HEAD_DIM);
            if (!workspace || workspace_bytes < req_ws) {
                return static_cast<int>(hipErrorInvalidValue);
            }
        }
    } else {
        const int total_kv = swa_len + M;
        const size_t req_ws = qwen4m_dflash_swa_workspace_bytes(M, DF_Q_HEADS, DF_HEAD_DIM);
        const bool can_split = (workspace != nullptr && workspace_bytes >= req_ws);
        if (can_split && total_kv > 64) {
            const int max_useful = (total_kv + 31) / 32;
            int target = 20; // 2 KV heads x 20 splits = 40 WGs (100% of 40 CUs!)
            if (total_kv <= 256)       target = 8;
            else if (total_kv <= 1024) target = 16;
            n_splits = (max_useful < target) ? max_useful : target;
            if (n_splits > DF_MAX_SPLITS) n_splits = DF_MAX_SPLITS;
            kv_per_split = (((total_kv + n_splits - 1) / n_splits) + 31) & ~31;
            n_splits = (total_kv + kv_per_split - 1) / kv_per_split;
        }
    }

    const bool do_split  = (n_splits > 1);
    const bool f16       = (kv_is_f16 != 0);
    const bool causal    = (is_causal != 0);
    float*  part_o       = do_split ? static_cast<float*>(workspace) : nullptr;
    const size_t o_bytes = align_up_256(size_t(DF_MAX_SPLITS) * size_t(M) * DF_Q_HEADS * DF_HEAD_DIM * sizeof(float));
    float2* part_ml      = do_split ? reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace) + o_bytes) : nullptr;

    dim3 grid(DF_KV_HEADS, n_splits);
    #define LAUNCH_SWA_WMMA(F16B, SPLB, CAUSB) \
        hipLaunchKernelGGL((k_df_swa_attn_wmma<F16B, SPLB, CAUSB>), grid, dim3(128), 0, st, \
            q_rot, k_ring, v_ring, k_noise, v_noise, attn_out, part_o, part_ml, \
            swa_len, ring_write_pos, d_meta_opt, ring_cap, M, kv_per_split, n_splits)

    if (f16) {
        if (do_split) {
            if (causal) LAUNCH_SWA_WMMA(true,  true,  true);
            else        LAUNCH_SWA_WMMA(true,  true,  false);
        } else {
            if (causal) LAUNCH_SWA_WMMA(true,  false, true);
            else        LAUNCH_SWA_WMMA(true,  false, false);
        }
    } else {
        if (do_split) {
            if (causal) LAUNCH_SWA_WMMA(false, true,  true);
            else        LAUNCH_SWA_WMMA(false, true,  false);
        } else {
            if (causal) LAUNCH_SWA_WMMA(false, false, true);
            else        LAUNCH_SWA_WMMA(false, false, false);
        }
    }
    #undef LAUNCH_SWA_WMMA

    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    if (do_split) {
        if (attn_out_q8_opt != nullptr) {
            hipLaunchKernelGGL((k_df_swa_splitk_reduce<true>), dim3(DF_Q_HEADS, M), dim3(DF_HEAD_DIM), 0, st,
                               part_o, part_ml, attn_out, static_cast<q8_1_group*>(attn_out_q8_opt), M, n_splits);
        } else {
            hipLaunchKernelGGL((k_df_swa_splitk_reduce<false>), dim3(DF_Q_HEADS, M), dim3(DF_HEAD_DIM), 0, st,
                               part_o, part_ml, attn_out, nullptr, M, n_splits);
        }
        return static_cast<int>(hipGetLastError());
    } else if (attn_out_q8_opt != nullptr) {
        const int row_groups = DF_Q_HEADS; // 2048 / 128 == 16
        const int total_g    = M * row_groups;
        hipLaunchKernelGGL(k_df_quantize_q8_1, dim3((total_g + 7) / 8), dim3(256), 0, st,
                           attn_out, static_cast<q8_1_group*>(attn_out_q8_opt), M, QWEN4M_DFLASH_Q_DIM, row_groups);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

static int launch_selector_transitions_internal(
    const float* gate,
    const uint32_t* top16_ids,
    const float* top16_vals,
    const void* selector_pred,
    int pred_type,
    const void* selector_succ,
    int succ_type,
    uint32_t anchor_token,
    const qwen4m_dflash_graph_meta_t* d_meta_opt,
    float* transitions_out,
    int n_draft,
    int vocab_size,
    int gate_has_row0,
    hipStream_t st
) {
    if (n_draft == 0) return 0;
    if (n_draft < 0 || vocab_size <= 0 || !gate || !top16_ids || !top16_vals ||
        !selector_pred || !selector_succ || !transitions_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t pred_rb = df_row_bytes(pred_type, SEL_RANK);
    const size_t succ_rb = df_row_bytes(succ_type, SEL_RANK);
    if (pred_rb == 0 || succ_rb == 0) return static_cast<int>(hipErrorInvalidValue);

    const auto* pr = static_cast<const uint8_t*>(selector_pred);
    const auto* sr = static_cast<const uint8_t*>(selector_succ);

    if (pred_type == succ_type) {
        #define LAUNCH_SEL_SAME(QT) \
            hipLaunchKernelGGL((k_df_selector_transitions_same<QT>), dim3(n_draft), dim3(256), 0, st, \
                gate, top16_ids, top16_vals, pr, pred_rb, sr, succ_rb, \
                anchor_token, d_meta_opt, transitions_out, vocab_size, gate_has_row0)
        switch (pred_type) {
            case QWEN4_TYPE_Q8_0:           LAUNCH_SEL_SAME(QWEN4_TYPE_Q8_0); break;
            case QWEN4_TYPE_BF16:           LAUNCH_SEL_SAME(QWEN4_TYPE_BF16); break;
            case QWEN4_TYPE_F16:            LAUNCH_SEL_SAME(QWEN4_TYPE_F16); break;
            case QWEN4_TYPE_F32:            LAUNCH_SEL_SAME(QWEN4_TYPE_F32); break;
            case QWEN4_TYPE_ABYSS_Q5_128Z6: LAUNCH_SEL_SAME(QWEN4_TYPE_ABYSS_Q5_128Z6); break;
            case QWEN4_TYPE_ABYSS_Q4_128Z6: LAUNCH_SEL_SAME(QWEN4_TYPE_ABYSS_Q4_128Z6); break;
            default:
                hipLaunchKernelGGL(k_df_selector_transitions_mixed, dim3(n_draft), dim3(256), 0, st,
                    gate, top16_ids, top16_vals, pr, pred_type, pred_rb, sr, succ_type, succ_rb,
                    anchor_token, d_meta_opt, transitions_out, vocab_size, gate_has_row0);
                break;
        }
        #undef LAUNCH_SEL_SAME
    } else {
        hipLaunchKernelGGL(k_df_selector_transitions_mixed, dim3(n_draft), dim3(256), 0, st,
            gate, top16_ids, top16_vals, pr, pred_type, pred_rb, sr, succ_type, succ_rb,
            anchor_token, d_meta_opt, transitions_out, vocab_size, gate_has_row0);
    }
    return static_cast<int>(hipGetLastError());
}

static int launch_embed_noise_internal(
    const void* tok_embd,
    int embd_type,
    uint32_t anchor_token,
    const qwen4m_dflash_graph_meta_t* d_meta_opt,
    uint32_t mask_token_id,
    float* out,
    int block_size,
    int hidden_size,
    int vocab_size,
    hipStream_t st
) {
    if (block_size <= 0 || hidden_size <= 0 || vocab_size <= 0 || !tok_embd || !out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t rb = df_row_bytes(embd_type, hidden_size);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);

    const auto* raw = static_cast<const uint8_t*>(tok_embd);
    const dim3 grid((hidden_size + 255) / 256, (block_size > 1) ? 2 : 1);

    #define LAUNCH_EMBD(ET) \
        hipLaunchKernelGGL((k_df_embed_noise_block<ET>), grid, dim3(256), 0, st, \
            raw, rb, anchor_token, d_meta_opt, mask_token_id, out, block_size, hidden_size, vocab_size)

    switch (embd_type) {
        case QWEN4_TYPE_Q8_0:           LAUNCH_EMBD(QWEN4_TYPE_Q8_0); break;
        case QWEN4_TYPE_BF16:           LAUNCH_EMBD(QWEN4_TYPE_BF16); break;
        case QWEN4_TYPE_F16:            LAUNCH_EMBD(QWEN4_TYPE_F16); break;
        case QWEN4_TYPE_F32:            LAUNCH_EMBD(QWEN4_TYPE_F32); break;
        case QWEN4_TYPE_ABYSS_Q5_128Z6: LAUNCH_EMBD(QWEN4_TYPE_ABYSS_Q5_128Z6); break;
        case QWEN4_TYPE_ABYSS_Q4_128Z6: LAUNCH_EMBD(QWEN4_TYPE_ABYSS_Q4_128Z6); break;
        case QWEN4_TYPE_ABYSS_Q5_G32:   LAUNCH_EMBD(QWEN4_TYPE_ABYSS_Q5_G32); break;
        case QWEN4_TYPE_ABYSS_Q4_G32:   LAUNCH_EMBD(QWEN4_TYPE_ABYSS_Q4_G32); break;
        case QWEN4_TYPE_Q4_0:           LAUNCH_EMBD(QWEN4_TYPE_Q4_0); break;
        case QWEN4_TYPE_IQ4_NL:         LAUNCH_EMBD(QWEN4_TYPE_IQ4_NL); break;
        case QWEN4_TYPE_Q4_K:           LAUNCH_EMBD(QWEN4_TYPE_Q4_K); break;
        case QWEN4_TYPE_Q5_K:           LAUNCH_EMBD(QWEN4_TYPE_Q5_K); break;
        case QWEN4_TYPE_Q6_K:           LAUNCH_EMBD(QWEN4_TYPE_Q6_K); break;
        default: return static_cast<int>(hipErrorInvalidValue);
    }
    #undef LAUNCH_EMBD
    return static_cast<int>(hipGetLastError());
}

} // namespace

// ============================================================================
// Extern "C" Public ABI Implementation (`qwen4m_dflash_*`)
// ============================================================================
extern "C" {

size_t qwen4m_dflash_q8_1_group_row_bytes(int K) {
    if (K <= 0) return 0;
    return size_t((K + 127) / 128) * sizeof(q8_1_group);
}

size_t qwen4m_dflash_swa_workspace_bytes(int max_m, int n_head, int head_dim) {
    if (max_m <= 0 || n_head <= 0 || head_dim <= 0) return 0;
    const size_t o_bytes  = align_up_256(size_t(DF_MAX_SPLITS) * size_t(max_m) * size_t(n_head) * size_t(head_dim) * sizeof(float));
    const size_t ml_bytes = align_up_256(size_t(DF_MAX_SPLITS) * size_t(max_m) * size_t(n_head) * sizeof(float2));
    return o_bytes + ml_bytes;
}

size_t qwen4m_dflash_lm_head_top16_workspace_bytes(int M, int V, int K) {
    (void)V;
    if (M <= 0 || K <= 0) return 0;
    const size_t part_b = align_up_256(size_t(M) * LM_TOP16_WGS * SEL_TOPK * sizeof(Top16Pair));
    const size_t xq_b   = align_up_256(size_t(M) * qwen4m_dflash_q8_1_group_row_bytes(K));
    return part_b + xq_b;
}

// ----------------------------------------------------------------------------
// 1. Target Feature Capture & Compaction
// ----------------------------------------------------------------------------
int qwen4m_dflash_capture_hc_mean(
    const float* res_hc,
    float* features,
    int M,
    int hc,
    int hidden_dim,
    int n_capture_layers,
    int feat_slot,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || hc <= 0 || hidden_dim <= 0 || (hidden_dim & 3) != 0 ||
        n_capture_layers <= 0 || feat_slot < 0 || feat_slot >= n_capture_layers ||
        !res_hc || !features) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int hidden_dim4 = hidden_dim >> 2;
    const size_t total    = size_t(M) * size_t(hidden_dim4);
    const dim3 grid(static_cast<unsigned int>((total + 255u) / 256u));
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (hc == 4) {
        hipLaunchKernelGGL(k_df_capture_hc4_mean_vec4, grid, dim3(256), 0, st,
            reinterpret_cast<const float4*>(res_hc), reinterpret_cast<float4*>(features),
            M, hidden_dim4, n_capture_layers, feat_slot);
    } else {
        hipLaunchKernelGGL(k_df_capture_hc_mean_generic_vec4, grid, dim3(256), 0, st,
            reinterpret_cast<const float4*>(res_hc), reinterpret_cast<float4*>(features),
            M, hc, hidden_dim4, n_capture_layers, feat_slot);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_dflash_compact_features(
    const float* features,
    const int32_t* accepted_nodes,
    float* inject_features,
    int L,
    int feat_dim,
    qwen4m_stream_t stream
) {
    if (L == 0) return 0;
    if (L < 0 || L > DF_MAX_TREE || feat_dim <= 0 || (feat_dim & 3) != 0 ||
        !features || !accepted_nodes || !inject_features) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int feat_dim4 = feat_dim >> 2;
    hipLaunchKernelGGL(k_df_compact_features_vec4,
        dim3((feat_dim4 + 255) / 256, L), dim3(256), 0, static_cast<hipStream_t>(stream),
        reinterpret_cast<const float4*>(features), accepted_nodes,
        reinterpret_cast<float4*>(inject_features), feat_dim4);
    return static_cast<int>(hipGetLastError());
}

// ----------------------------------------------------------------------------
// 2. Context Injection
// ----------------------------------------------------------------------------
int qwen4m_dflash_fc_norm(
    const void* w_fc,
    int fc_type,
    const float* hidden_norm_w,
    const float* features,
    void* tmp_x_q8_1_opt,
    float* h_ctx_out,
    void* h_ctx_q8_1_out_opt,
    int M,
    int hidden_size,
    int fc_in_dim,
    float eps,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || hidden_size <= 0 || fc_in_dim <= 0 ||
        !w_fc || !hidden_norm_w || !features || !h_ctx_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    const void* x_q8_ptr = nullptr;
    if (is_sub32_sudot4_type(fc_type)) {
        if (!tmp_x_q8_1_opt || (fc_in_dim & 31) != 0) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        int qrc = qwen4m_dflash_quantize_q8_1(features, tmp_x_q8_1_opt, M, fc_in_dim, stream);
        if (qrc != 0) return qrc;
        x_q8_ptr = tmp_x_q8_1_opt;
    }

    int grc = qwen4m_dflash_gemm(
        w_fc, fc_type, x_q8_ptr, features, h_ctx_out,
        M, hidden_size, fc_in_dim, 0, stream);
    if (grc != 0) return grc;

    return qwen4m_dflash_rmsnorm(
        h_ctx_out, hidden_norm_w, h_ctx_out, h_ctx_q8_1_out_opt,
        M, hidden_size, eps, stream);
}

int qwen4m_dflash_k_norm_rope_and_store_swa(
    const float* k_in,
    const float* v_in,
    const float* k_norm_w,
    const int32_t* pos_opt,
    void* k_ring,
    void* v_ring,
    int kv_is_f16,
    int M,
    int inject_pos,
    int ring_write_pos,
    int ring_cap,
    float rope_theta,
    float eps,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || ring_cap <= 0 || !k_in || !v_in || !k_norm_w || !k_ring || !v_ring) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int t_start  = (M > ring_cap) ? (M - ring_cap) : 0;
    const int n_active = M - t_start;
    const bool is_10m  = (fabsf(rope_theta - QWEN4M_DFLASH_ROPE_THETA) < 1.0f);
    const dim3 grid(n_active, DF_KV_HEADS);
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (kv_is_f16) {
        if (is_10m) {
            hipLaunchKernelGGL((k_df_k_norm_rope_and_store_swa<true, true>), grid, dim3(128), 0, st,
                k_in, v_in, k_norm_w, pos_opt, k_ring, v_ring,
                t_start, n_active, inject_pos, ring_write_pos, ring_cap, rope_theta, eps);
        } else {
            hipLaunchKernelGGL((k_df_k_norm_rope_and_store_swa<true, false>), grid, dim3(128), 0, st,
                k_in, v_in, k_norm_w, pos_opt, k_ring, v_ring,
                t_start, n_active, inject_pos, ring_write_pos, ring_cap, rope_theta, eps);
        }
    } else {
        if (is_10m) {
            hipLaunchKernelGGL((k_df_k_norm_rope_and_store_swa<false, true>), grid, dim3(128), 0, st,
                k_in, v_in, k_norm_w, pos_opt, k_ring, v_ring,
                t_start, n_active, inject_pos, ring_write_pos, ring_cap, rope_theta, eps);
        } else {
            hipLaunchKernelGGL((k_df_k_norm_rope_and_store_swa<false, false>), grid, dim3(128), 0, st,
                k_in, v_in, k_norm_w, pos_opt, k_ring, v_ring,
                t_start, n_active, inject_pos, ring_write_pos, ring_cap, rope_theta, eps);
        }
    }
    return static_cast<int>(hipGetLastError());
}

// ----------------------------------------------------------------------------
// 3. Noise Embed, Quantize, RMSNorm, Dynamic Conv2, Residual Add
// ----------------------------------------------------------------------------
int qwen4m_dflash_embed_noise_block(
    const void* tok_embd,
    int embd_type,
    uint32_t anchor_token,
    uint32_t mask_token_id,
    float* out,
    int block_size,
    int hidden_size,
    int vocab_size,
    qwen4m_stream_t stream
) {
    return launch_embed_noise_internal(
        tok_embd, embd_type, anchor_token, nullptr, mask_token_id,
        out, block_size, hidden_size, vocab_size, static_cast<hipStream_t>(stream));
}

int qwen4m_dflash_embed_noise_block_graph(
    const void* tok_embd,
    int embd_type,
    const qwen4m_dflash_graph_meta_t* d_meta,
    uint32_t mask_token_id,
    float* out,
    int block_size,
    int hidden_size,
    int vocab_size,
    qwen4m_stream_t stream
) {
    if (!d_meta) return static_cast<int>(hipErrorInvalidValue);
    return launch_embed_noise_internal(
        tok_embd, embd_type, 0u, d_meta, mask_token_id,
        out, block_size, hidden_size, vocab_size, static_cast<hipStream_t>(stream));
}

int qwen4m_dflash_quantize_q8_1(
    const float* x,
    void* out_q8_1,
    int M,
    int K,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || K <= 0 || (K & 31) != 0 || !x || !out_q8_1) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int row_groups   = (K + 127) >> 7;
    const int total_groups = M * row_groups;
    hipLaunchKernelGGL(k_df_quantize_q8_1, dim3((total_groups + 7) / 8), dim3(256), 0,
        static_cast<hipStream_t>(stream), x, static_cast<q8_1_group*>(out_q8_1), M, K, row_groups);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_dflash_rmsnorm(
    const float* x,
    const float* w,
    float* out_f32_opt,
    void* out_q8_1_opt,
    int M,
    int hidden_size,
    float eps,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || hidden_size <= 0 || !x || !w || (!out_f32_opt && !out_q8_1_opt)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (out_q8_1_opt != nullptr && (hidden_size & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = static_cast<hipStream_t>(stream);
    auto* q8 = static_cast<q8_1_group*>(out_q8_1_opt);

    if (hidden_size == QWEN4M_DFLASH_HIDDEN) {
        if (out_f32_opt && q8) {
            hipLaunchKernelGGL((k_df_rmsnorm_2048<true, true>), dim3(M), dim3(256), 0, st, x, w, out_f32_opt, q8, eps);
        } else if (out_f32_opt) {
            hipLaunchKernelGGL((k_df_rmsnorm_2048<true, false>), dim3(M), dim3(256), 0, st, x, w, out_f32_opt, nullptr, eps);
        } else {
            hipLaunchKernelGGL((k_df_rmsnorm_2048<false, true>), dim3(M), dim3(256), 0, st, x, w, nullptr, q8, eps);
        }
        return static_cast<int>(hipGetLastError());
    }

    const int row_groups = (hidden_size + 127) >> 7;
    if (out_f32_opt && q8) {
        hipLaunchKernelGGL((k_df_rmsnorm_generic<true, true>), dim3(M), dim3(256), 0, st, x, w, out_f32_opt, q8, hidden_size, row_groups, eps);
    } else if (out_f32_opt) {
        hipLaunchKernelGGL((k_df_rmsnorm_generic<true, false>), dim3(M), dim3(256), 0, st, x, w, out_f32_opt, nullptr, hidden_size, row_groups, eps);
    } else {
        hipLaunchKernelGGL((k_df_rmsnorm_generic<false, true>), dim3(M), dim3(256), 0, st, x, w, nullptr, q8, hidden_size, row_groups, eps);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_dflash_conv2(
    const float* x,
    const float* dynamic,
    const float* base,
    const float* residual_opt,
    float* out_f32_opt,
    void* out_q8_1_opt,
    int hidden_size,
    int group_size,
    int block_size,
    int n_tokens,
    int side,
    qwen4m_stream_t stream
) {
    if (n_tokens == 0) return 0;
    if (n_tokens < 0 || hidden_size <= 0 || group_size <= 0 || (hidden_size % group_size) != 0 ||
        block_size <= 0 || (side != 0 && side != 1) ||
        !x || !dynamic || !base || (!out_f32_opt && !out_q8_1_opt)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int n_groups = hidden_size / group_size;
    hipStream_t st     = static_cast<hipStream_t>(stream);
    auto* q8           = static_cast<q8_1_group*>(out_q8_1_opt);

    if ((hidden_size & 3) == 0 && (group_size & 3) == 0) {
        if (q8 != nullptr && (hidden_size & 31) != 0) {
            return static_cast<int>(hipErrorInvalidValue);
        }
        const int row_groups   = (hidden_size + 127) >> 7;
        const int total_groups = n_tokens * row_groups;
        const dim3 grid((total_groups + 7) / 8);
        if (out_f32_opt && q8) {
            hipLaunchKernelGGL((k_df_conv2_vec4<true, true>), grid, dim3(256), 0, st,
                x, dynamic, base, residual_opt, out_f32_opt, q8,
                hidden_size, group_size, n_groups, block_size, n_tokens, row_groups, side);
        } else if (out_f32_opt) {
            hipLaunchKernelGGL((k_df_conv2_vec4<true, false>), grid, dim3(256), 0, st,
                x, dynamic, base, residual_opt, out_f32_opt, nullptr,
                hidden_size, group_size, n_groups, block_size, n_tokens, row_groups, side);
        } else {
            hipLaunchKernelGGL((k_df_conv2_vec4<false, true>), grid, dim3(256), 0, st,
                x, dynamic, base, residual_opt, nullptr, q8,
                hidden_size, group_size, n_groups, block_size, n_tokens, row_groups, side);
        }
        return static_cast<int>(hipGetLastError());
    }

    if (q8 != nullptr) return static_cast<int>(hipErrorInvalidValue);
    const int total = n_tokens * hidden_size;
    hipLaunchKernelGGL(k_df_conv2_scalar, dim3((total + 255) / 256), dim3(256), 0, st,
        x, dynamic, base, residual_opt, out_f32_opt,
        hidden_size, group_size, n_groups, block_size, n_tokens, side);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_dflash_add_inplace(
    float* dst,
    const float* src,
    int n_elems,
    qwen4m_stream_t stream
) {
    if (n_elems == 0) return 0;
    if (n_elems < 0 || !dst || !src) return static_cast<int>(hipErrorInvalidValue);
    hipLaunchKernelGGL(k_df_add_inplace, dim3((n_elems + 255) / 256), dim3(256), 0,
        static_cast<hipStream_t>(stream), dst, src, n_elems);
    return static_cast<int>(hipGetLastError());
}

// ----------------------------------------------------------------------------
// 4. Peak-BW GEMM Suite
// ----------------------------------------------------------------------------
int qwen4m_dflash_gemm(
    const void* w,
    int weight_type,
    const void* x_q8_1_opt,
    const float* x_f32_opt,
    float* out,
    int M,
    int N,
    int K,
    int add_residual,
    qwen4m_stream_t stream
) {
    if (M == 0 || N == 0) return 0;
    if (M < 0 || N < 0 || K <= 0 || !w || !out) return static_cast<int>(hipErrorInvalidValue);
    const size_t rb = df_row_bytes(weight_type, K);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);

    const auto* w_u8 = static_cast<const uint8_t*>(w);
    hipStream_t st   = static_cast<hipStream_t>(stream);

    if (is_sub32_sudot4_type(weight_type) && x_q8_1_opt != nullptr) {
        const auto* xq = static_cast<const q8_1_group*>(x_q8_1_opt);
        switch (weight_type) {
            case QWEN4_TYPE_Q8_0:           return launch_gemm_q8_1_typed<QWEN4_TYPE_Q8_0>(w_u8, xq, out, M, N, K, rb, add_residual, st);
            case QWEN4_TYPE_Q4_0:           return launch_gemm_q8_1_typed<QWEN4_TYPE_Q4_0>(w_u8, xq, out, M, N, K, rb, add_residual, st);
            case QWEN4_TYPE_ABYSS_Q4_G32:   return launch_gemm_q8_1_typed<QWEN4_TYPE_ABYSS_Q4_G32>(w_u8, xq, out, M, N, K, rb, add_residual, st);
            case QWEN4_TYPE_ABYSS_Q5_G32:   return launch_gemm_q8_1_typed<QWEN4_TYPE_ABYSS_Q5_G32>(w_u8, xq, out, M, N, K, rb, add_residual, st);
            case QWEN4_TYPE_ABYSS_Q4_128Z6: return launch_gemm_q8_1_typed<QWEN4_TYPE_ABYSS_Q4_128Z6>(w_u8, xq, out, M, N, K, rb, add_residual, st);
            case QWEN4_TYPE_ABYSS_Q5_128Z6: return launch_gemm_q8_1_typed<QWEN4_TYPE_ABYSS_Q5_128Z6>(w_u8, xq, out, M, N, K, rb, add_residual, st);
            default: break;
        }
    }

    if (!x_f32_opt) return static_cast<int>(hipErrorInvalidValue);
    switch (weight_type) {
        case QWEN4_TYPE_BF16:           return launch_gemm_float_typed<QWEN4_TYPE_BF16>(w_u8, x_f32_opt, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_F16:            return launch_gemm_float_typed<QWEN4_TYPE_F16>(w_u8, x_f32_opt, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_F32:            return launch_gemm_float_typed<QWEN4_TYPE_F32>(w_u8, x_f32_opt, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_Q8_0:           return launch_gemm_float_typed<QWEN4_TYPE_Q8_0>(w_u8, x_f32_opt, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_Q4_0:           return launch_gemm_float_typed<QWEN4_TYPE_Q4_0>(w_u8, x_f32_opt, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_ABYSS_Q4_128Z6: return launch_gemm_float_typed<QWEN4_TYPE_ABYSS_Q4_128Z6>(w_u8, x_f32_opt, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_ABYSS_Q5_128Z6: return launch_gemm_float_typed<QWEN4_TYPE_ABYSS_Q5_128Z6>(w_u8, x_f32_opt, out, M, N, K, rb, add_residual, st);
        default: return static_cast<int>(hipErrorInvalidValue);
    }
}

int qwen4m_dflash_gemm_multi(
    int n_mats,
    const void* const* w_ptrs,
    const int* weight_types,
    float* const* out_ptrs,
    const int* n_rows,
    const void* x_q8_1_opt,
    const float* x_f32_opt,
    int M,
    int K,
    qwen4m_stream_t stream
) {
    if (M == 0 || n_mats == 0) return 0;
    if (M < 0 || n_mats < 0 || n_mats > 4 || K <= 0 || !w_ptrs || !weight_types || !out_ptrs || !n_rows) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    hipStream_t st = static_cast<hipStream_t>(stream);
    // Group contiguous same-type sudot4 runs (all-same -> 1 launch; q5 Q=105, K=V=8 -> 2 launches!)
    int idx = 0;
    while (idx < n_mats) {
        const int wt = weight_types[idx];
        const size_t rb = df_row_bytes(wt, K);
        if (rb == 0) return static_cast<int>(hipErrorInvalidValue);

        int run_end = idx + 1;
        while (run_end < n_mats && weight_types[run_end] == wt) {
            ++run_end;
        }
        const int run_len = run_end - idx;

        if (run_len >= 2 && M <= 8 && is_sub32_sudot4_type(wt) && x_q8_1_opt != nullptr) {
            DfMultiMatArgs args{};
            args.n_mats = run_len;
            int total_wgs = 0;
            for (int i = 0; i < run_len; ++i) {
                args.w[i]        = static_cast<const uint8_t*>(w_ptrs[idx + i]);
                args.out[i]      = out_ptrs[idx + i];
                args.n_rows[i]   = n_rows[idx + i];
                args.wg_start[i] = total_wgs;
                total_wgs       += (n_rows[idx + i] + 15) / 16;
            }
            if (total_wgs > 0) {
                const int n_kb       = K >> 5;
                const int row_groups = (K + 127) >> 7;
                const auto* xq       = static_cast<const q8_1_group*>(x_q8_1_opt);

                #define LAUNCH_MULTI(QT) do { \
                    if (M == 1)      hipLaunchKernelGGL((k_df_gemm_multi_q8_1<QT, 1>), dim3(total_wgs), dim3(256), 0, st, args, xq, M, n_kb, row_groups, rb); \
                    else if (M <= 4) hipLaunchKernelGGL((k_df_gemm_multi_q8_1<QT, 4>), dim3(total_wgs), dim3(256), 0, st, args, xq, M, n_kb, row_groups, rb); \
                    else if (M == 7) hipLaunchKernelGGL((k_df_gemm_multi_q8_1<QT, 7>), dim3(total_wgs), dim3(256), 0, st, args, xq, M, n_kb, row_groups, rb); \
                    else             hipLaunchKernelGGL((k_df_gemm_multi_q8_1<QT, 8>), dim3(total_wgs), dim3(256), 0, st, args, xq, M, n_kb, row_groups, rb); \
                } while (0)

                switch (wt) {
                    case QWEN4_TYPE_Q8_0:           LAUNCH_MULTI(QWEN4_TYPE_Q8_0); break;
                    case QWEN4_TYPE_Q4_0:           LAUNCH_MULTI(QWEN4_TYPE_Q4_0); break;
                    case QWEN4_TYPE_ABYSS_Q4_G32:   LAUNCH_MULTI(QWEN4_TYPE_ABYSS_Q4_G32); break;
                    case QWEN4_TYPE_ABYSS_Q5_G32:   LAUNCH_MULTI(QWEN4_TYPE_ABYSS_Q5_G32); break;
                    case QWEN4_TYPE_ABYSS_Q4_128Z6: LAUNCH_MULTI(QWEN4_TYPE_ABYSS_Q4_128Z6); break;
                    case QWEN4_TYPE_ABYSS_Q5_128Z6: LAUNCH_MULTI(QWEN4_TYPE_ABYSS_Q5_128Z6); break;
                    default: return static_cast<int>(hipErrorInvalidValue);
                }
                #undef LAUNCH_MULTI
                hipError_t e = hipGetLastError();
                if (e != hipSuccess) return static_cast<int>(e);
            }
        } else {
            for (int i = idx; i < run_end; ++i) {
                int rc = qwen4m_dflash_gemm(w_ptrs[i], wt, x_q8_1_opt, x_f32_opt,
                                            out_ptrs[i], M, n_rows[i], K, 0, stream);
                if (rc != 0) return rc;
            }
        }
        idx = run_end;
    }
    return 0;
}

int qwen4m_dflash_ffn_gate_up_swiglu(
    const void* w_gate,
    const void* w_up,
    int weight_type,
    const void* x_q8_1_opt,
    const float* x_f32_opt,
    void* out_q8_1_opt,
    float* out_f32_opt,
    int M,
    int N_ff,
    int K,
    qwen4m_stream_t stream
) {
    if (M == 0 || N_ff == 0) return 0;
    if (M < 0 || N_ff < 0 || K <= 0 || (N_ff & 31) != 0 || (K & 31) != 0 ||
        !w_gate || !w_up || (!out_q8_1_opt && !out_f32_opt)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t rb = df_row_bytes(weight_type, K);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);

    const auto* wg       = static_cast<const uint8_t*>(w_gate);
    const auto* wu       = static_cast<const uint8_t*>(w_up);
    auto* oq             = static_cast<q8_1_group*>(out_q8_1_opt);
    hipStream_t st       = static_cast<hipStream_t>(stream);
    const int n_kb       = K >> 5;
    const int in_groups  = (K + 127) >> 7;
    const int out_groups = (N_ff + 127) >> 7;
    const dim3 grid(N_ff / 32);

    if (is_sub32_sudot4_type(weight_type) && x_q8_1_opt != nullptr) {
        const auto* xq = static_cast<const q8_1_group*>(x_q8_1_opt);
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc        = (M - m0 < 8) ? (M - m0) : 8;
            const q8_1_group* xm = xq + size_t(m0) * size_t(in_groups);
            q8_1_group* oqm      = oq ? (oq + size_t(m0) * size_t(out_groups)) : nullptr;
            float* ofm           = out_f32_opt ? (out_f32_opt + size_t(m0) * size_t(N_ff)) : nullptr;

            #define LAUNCH_FFN_Q8_EMIT(QT, MMAX) do { \
                if (oqm && ofm) hipLaunchKernelGGL((k_df_ffn_gate_up_swiglu_q8<QT, MMAX, true, true>),  grid, dim3(512), 0, st, wg, wu, xm, oqm, ofm, mc, N_ff, n_kb, in_groups, out_groups, rb); \
                else if (oqm)   hipLaunchKernelGGL((k_df_ffn_gate_up_swiglu_q8<QT, MMAX, true, false>), grid, dim3(512), 0, st, wg, wu, xm, oqm, nullptr, mc, N_ff, n_kb, in_groups, out_groups, rb); \
                else            hipLaunchKernelGGL((k_df_ffn_gate_up_swiglu_q8<QT, MMAX, false, true>), grid, dim3(512), 0, st, wg, wu, xm, nullptr, ofm, mc, N_ff, n_kb, in_groups, out_groups, rb); \
            } while (0)
            #define LAUNCH_FFN_Q8(QT) do { \
                if (mc == 1)      LAUNCH_FFN_Q8_EMIT(QT, 1); \
                else if (mc <= 4) LAUNCH_FFN_Q8_EMIT(QT, 4); \
                else              LAUNCH_FFN_Q8_EMIT(QT, 8); \
            } while (0)

            switch (weight_type) {
                case QWEN4_TYPE_Q8_0:           LAUNCH_FFN_Q8(QWEN4_TYPE_Q8_0); break;
                case QWEN4_TYPE_ABYSS_Q4_G32:   LAUNCH_FFN_Q8(QWEN4_TYPE_ABYSS_Q4_G32); break;
                case QWEN4_TYPE_ABYSS_Q5_G32:   LAUNCH_FFN_Q8(QWEN4_TYPE_ABYSS_Q5_G32); break;
                case QWEN4_TYPE_ABYSS_Q4_128Z6: LAUNCH_FFN_Q8(QWEN4_TYPE_ABYSS_Q4_128Z6); break;
                case QWEN4_TYPE_ABYSS_Q5_128Z6: LAUNCH_FFN_Q8(QWEN4_TYPE_ABYSS_Q5_128Z6); break;
                default: return static_cast<int>(hipErrorInvalidValue);
            }
            #undef LAUNCH_FFN_Q8
            #undef LAUNCH_FFN_Q8_EMIT
            hipError_t e = hipGetLastError();
            if (e != hipSuccess) return static_cast<int>(e);
        }
        return 0;
    }

    if (!x_f32_opt) return static_cast<int>(hipErrorInvalidValue);
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mc    = (M - m0 < 8) ? (M - m0) : 8;
        const float* xm = x_f32_opt + size_t(m0) * size_t(K);
        q8_1_group* oqm = oq ? (oq + size_t(m0) * size_t(out_groups)) : nullptr;
        float* ofm      = out_f32_opt ? (out_f32_opt + size_t(m0) * size_t(N_ff)) : nullptr;

        #define LAUNCH_FFN_FL_EMIT(QT, MMAX) do { \
            if (oqm && ofm) hipLaunchKernelGGL((k_df_ffn_gate_up_swiglu_float<QT, MMAX, true, true>),  grid, dim3(512), 0, st, wg, wu, xm, oqm, ofm, mc, N_ff, K, out_groups, rb); \
            else if (oqm)   hipLaunchKernelGGL((k_df_ffn_gate_up_swiglu_float<QT, MMAX, true, false>), grid, dim3(512), 0, st, wg, wu, xm, oqm, nullptr, mc, N_ff, K, out_groups, rb); \
            else            hipLaunchKernelGGL((k_df_ffn_gate_up_swiglu_float<QT, MMAX, false, true>), grid, dim3(512), 0, st, wg, wu, xm, nullptr, ofm, mc, N_ff, K, out_groups, rb); \
        } while (0)
        #define LAUNCH_FFN_FL(QT) do { \
            if (mc == 1)      LAUNCH_FFN_FL_EMIT(QT, 1); \
            else if (mc <= 4) LAUNCH_FFN_FL_EMIT(QT, 4); \
            else              LAUNCH_FFN_FL_EMIT(QT, 8); \
        } while (0)

        switch (weight_type) {
            case QWEN4_TYPE_BF16: LAUNCH_FFN_FL(QWEN4_TYPE_BF16); break;
            case QWEN4_TYPE_F16:  LAUNCH_FFN_FL(QWEN4_TYPE_F16); break;
            case QWEN4_TYPE_F32:  LAUNCH_FFN_FL(QWEN4_TYPE_F32); break;
            default: return static_cast<int>(hipErrorInvalidValue);
        }
        #undef LAUNCH_FFN_FL
        #undef LAUNCH_FFN_FL_EMIT
        hipError_t e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}

// ----------------------------------------------------------------------------
// 5. Noise QK-Norm + RoPE (1e7) & GQA=8 SWA Attention
// ----------------------------------------------------------------------------
int qwen4m_dflash_qk_norm_rope_noise(
    const float* q_in,
    const float* k_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* k_out,
    int M,
    int base_pos,
    float rope_theta,
    float eps,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || !q_in || !k_in || !q_norm_w || !k_norm_w || !q_out || !k_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool is_10m = (fabsf(rope_theta - QWEN4M_DFLASH_ROPE_THETA) < 1.0f);
    const dim3 grid(M, DF_Q_HEADS + DF_KV_HEADS);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (is_10m) {
        hipLaunchKernelGGL((k_df_qk_norm_rope_noise<true>), grid, dim3(128), 0, st,
            q_in, k_in, q_norm_w, k_norm_w, q_out, k_out, base_pos, nullptr, rope_theta, eps);
    } else {
        hipLaunchKernelGGL((k_df_qk_norm_rope_noise<false>), grid, dim3(128), 0, st,
            q_in, k_in, q_norm_w, k_norm_w, q_out, k_out, base_pos, nullptr, rope_theta, eps);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_dflash_qk_norm_rope_noise_graph(
    const float* q_in,
    const float* k_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* k_out,
    const qwen4m_dflash_graph_meta_t* d_meta,
    int M,
    float rope_theta,
    float eps,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || !q_in || !k_in || !q_norm_w || !k_norm_w || !q_out || !k_out || !d_meta) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool is_10m = (fabsf(rope_theta - QWEN4M_DFLASH_ROPE_THETA) < 1.0f);
    const dim3 grid(M, DF_Q_HEADS + DF_KV_HEADS);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (is_10m) {
        hipLaunchKernelGGL((k_df_qk_norm_rope_noise<true>), grid, dim3(128), 0, st,
            q_in, k_in, q_norm_w, k_norm_w, q_out, k_out, 0, d_meta, rope_theta, eps);
    } else {
        hipLaunchKernelGGL((k_df_qk_norm_rope_noise<false>), grid, dim3(128), 0, st,
            q_in, k_in, q_norm_w, k_norm_w, q_out, k_out, 0, d_meta, rope_theta, eps);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_dflash_swa_attn(
    const float* q_rot,
    const void* k_ring,
    const void* v_ring,
    const float* k_noise,
    const float* v_noise,
    float* attn_out,
    void* attn_out_q8_opt,
    void* workspace,
    size_t workspace_bytes,
    int kv_is_f16,
    int swa_len,
    int ring_write_pos,
    int ring_cap,
    int M,
    int is_causal,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 1 || M > DF_MAX_M || swa_len < 0 || ring_cap <= 0 || swa_len > ring_cap ||
        !q_rot || !k_noise || !v_noise || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (swa_len > 0 && (!k_ring || !v_ring)) return static_cast<int>(hipErrorInvalidValue);
    return launch_swa_attn_internal(
        q_rot, k_ring, v_ring, k_noise, v_noise, attn_out, attn_out_q8_opt,
        workspace, workspace_bytes, kv_is_f16, swa_len, ring_write_pos, nullptr,
        ring_cap, M, 1, is_causal, static_cast<hipStream_t>(stream));
}

int qwen4m_dflash_swa_attn_graph(
    const float* q_rot,
    const void* k_ring,
    const void* v_ring,
    const float* k_noise,
    const float* v_noise,
    float* attn_out,
    void* attn_out_q8_opt,
    void* workspace,
    size_t workspace_bytes,
    int kv_is_f16,
    const qwen4m_dflash_graph_meta_t* d_meta,
    int ring_cap,
    int M,
    int fixed_n_splits,
    int is_causal,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 1 || M > DF_MAX_M || ring_cap <= 0 ||
        !q_rot || !k_ring || !v_ring || !k_noise || !v_noise || !attn_out || !d_meta) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    return launch_swa_attn_internal(
        q_rot, k_ring, v_ring, k_noise, v_noise, attn_out, attn_out_q8_opt,
        workspace, workspace_bytes, kv_is_f16, 0, 0, d_meta,
        ring_cap, M, fixed_n_splits, is_causal, static_cast<hipStream_t>(stream));
}

// ----------------------------------------------------------------------------
// 6. Borrowed Target LM-Head Exact Top-16
// ----------------------------------------------------------------------------
int qwen4m_dflash_lm_head_top16(
    const void* w_output,
    int weight_type,
    const void* x_q8_1_opt,
    const float* x_f32_opt,
    uint32_t* out_top16_ids,
    float* out_top16_vals,
    void* workspace,
    int M,
    int V,
    int K,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || V < SEL_TOPK || K <= 0 ||
        !w_output || (!x_q8_1_opt && !x_f32_opt) ||
        !out_top16_ids || !out_top16_vals || !workspace) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t rb = df_row_bytes(weight_type, K);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);

    const auto* w_u8  = static_cast<const uint8_t*>(w_output);
    const auto* xq    = static_cast<const q8_1_group*>(x_q8_1_opt);
    auto* partials    = static_cast<Top16Pair*>(workspace);
    hipStream_t st    = static_cast<hipStream_t>(stream);

    switch (weight_type) {
        case QWEN4_TYPE_Q8_0:           return launch_lm_head_top16_typed<QWEN4_TYPE_Q8_0>(w_u8, xq, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_Q4_0:           return launch_lm_head_top16_typed<QWEN4_TYPE_Q4_0>(w_u8, xq, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_BF16:           return launch_lm_head_top16_typed<QWEN4_TYPE_BF16>(w_u8, nullptr, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_F16:            return launch_lm_head_top16_typed<QWEN4_TYPE_F16>(w_u8, nullptr, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_F32:            return launch_lm_head_top16_typed<QWEN4_TYPE_F32>(w_u8, nullptr, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_ABYSS_Q4_G32:   return launch_lm_head_top16_typed<QWEN4_TYPE_ABYSS_Q4_G32>(w_u8, xq, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_ABYSS_Q5_G32:   return launch_lm_head_top16_typed<QWEN4_TYPE_ABYSS_Q5_G32>(w_u8, xq, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_ABYSS_Q4_128Z6: return launch_lm_head_top16_typed<QWEN4_TYPE_ABYSS_Q4_128Z6>(w_u8, xq, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_ABYSS_Q5_128Z6: return launch_lm_head_top16_typed<QWEN4_TYPE_ABYSS_Q5_128Z6>(w_u8, xq, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_Q4_K:           return launch_lm_head_top16_typed<QWEN4_TYPE_Q4_K>(w_u8, nullptr, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_Q5_K:           return launch_lm_head_top16_typed<QWEN4_TYPE_Q5_K>(w_u8, nullptr, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_Q6_K:           return launch_lm_head_top16_typed<QWEN4_TYPE_Q6_K>(w_u8, nullptr, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_Q5_0:           return launch_lm_head_top16_typed<QWEN4_TYPE_Q5_0>(w_u8, nullptr, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_Q5_1:           return launch_lm_head_top16_typed<QWEN4_TYPE_Q5_1>(w_u8, nullptr, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        case QWEN4_TYPE_IQ4_NL:         return launch_lm_head_top16_typed<QWEN4_TYPE_IQ4_NL>(w_u8, nullptr, x_f32_opt, out_top16_ids, out_top16_vals, partials, M, V, K, rb, st);
        default: return static_cast<int>(hipErrorInvalidValue);
    }
}

// ----------------------------------------------------------------------------
// 7. Rank-256 Candidate Selector Transitions
// ----------------------------------------------------------------------------
int qwen4m_dflash_selector_transitions(
    const float* gate,
    const uint32_t* top16_ids,
    const float* top16_vals,
    const void* selector_pred,
    int pred_type,
    const void* selector_succ,
    int succ_type,
    uint32_t anchor_token,
    float* transitions_out,
    int n_draft,
    int vocab_size,
    int gate_has_row0,
    qwen4m_stream_t stream
) {
    return launch_selector_transitions_internal(
        gate, top16_ids, top16_vals, selector_pred, pred_type, selector_succ, succ_type,
        anchor_token, nullptr, transitions_out, n_draft, vocab_size, gate_has_row0,
        static_cast<hipStream_t>(stream));
}

int qwen4m_dflash_selector_transitions_graph(
    const float* gate,
    const uint32_t* top16_ids,
    const float* top16_vals,
    const void* selector_pred,
    int pred_type,
    const void* selector_succ,
    int succ_type,
    const qwen4m_dflash_graph_meta_t* d_meta,
    float* transitions_out,
    int n_draft,
    int vocab_size,
    int gate_has_row0,
    qwen4m_stream_t stream
) {
    if (!d_meta) return static_cast<int>(hipErrorInvalidValue);
    return launch_selector_transitions_internal(
        gate, top16_ids, top16_vals, selector_pred, pred_type, selector_succ, succ_type,
        0u, d_meta, transitions_out, n_draft, vocab_size, gate_has_row0,
        static_cast<hipStream_t>(stream));
}

int qwen4m_dflash_selector_full_graph(
    const void* h_q8_1_opt,
    const float* h_f32_opt,
    const void* w_sel_hidden,
    int sel_hidden_type,
    float* gate_scratch,
    const uint32_t* top16_ids,
    const float* top16_vals,
    const void* selector_pred,
    int pred_type,
    const void* selector_succ,
    int succ_type,
    const qwen4m_dflash_graph_meta_t* d_meta,
    float* transitions_out,
    int n_draft,
    int hidden_size,
    int vocab_size,
    qwen4m_stream_t stream
) {
    if (n_draft == 0) return 0;
    if (!gate_scratch || !w_sel_hidden || !d_meta) return static_cast<int>(hipErrorInvalidValue);

    int grc = qwen4m_dflash_gemm(
        w_sel_hidden, sel_hidden_type, h_q8_1_opt, h_f32_opt,
        gate_scratch, n_draft, SEL_RANK, hidden_size, 0, stream);
    if (grc != 0) return grc;

    return launch_selector_transitions_internal(
        gate_scratch, top16_ids, top16_vals, selector_pred, pred_type, selector_succ, succ_type,
        0u, d_meta, transitions_out, n_draft, vocab_size, 0,
        static_cast<hipStream_t>(stream));
}

} // extern "C"
