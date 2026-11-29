#include "qwen4exp_dflash2.h"
#include "qwen4exp_quant.h"
#include "qwen4exp_native_quant.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int WAVE_SIZE = 32;
constexpr float NEG_MASK_SCORE  = -1e30f;
constexpr float NEG_MASK_THRESH = -1e29f;

constexpr int DF_Q_HEADS    = QWEN4_DFLASH_Q_HEADS;    // 32
constexpr int DF_KV_HEADS   = QWEN4_DFLASH_KV_HEADS;   // 8
constexpr int DF_GQA_RATIO  = DF_Q_HEADS / DF_KV_HEADS;// 4
constexpr int DF_HEAD_DIM   = QWEN4_DFLASH_HEAD_DIM;   // 128
constexpr float DF_SCALE    = 0.08838834764831845f;    // 1 / sqrt(128)
constexpr int DF_MAX_SPLITS = 16;
constexpr int DF_MAX_M      = QWEN4_DFLASH_BLOCK_SIZE; // 8
constexpr int DF_MAX_TREE   = 32;

constexpr int SEL_RANK      = QWEN4_DFLASH_SEL_RANK;   // 256
constexpr int SEL_TOPK      = QWEN4_DFLASH_SEL_TOPK;   // 16
constexpr int LM_TOP16_WGS  = 160;                     // 4 WGs/CU x 40 CUs on gfx1151

using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));

// ============================================================================
// Packed GGUF Quant Block Structs (self-contained for zero cross-TU coupling)
// ============================================================================
struct __attribute__((packed)) block_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
struct __attribute__((packed)) block_q5_0 {
    uint16_t d;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
struct __attribute__((packed)) block_q5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
struct __attribute__((packed)) block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
struct __attribute__((packed)) block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
struct __attribute__((packed)) block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};

static_assert(sizeof(block_q4_0) == 18, "block_q4_0");
static_assert(sizeof(block_q5_0) == 22, "block_q5_0");
static_assert(sizeof(block_q5_1) == 24, "block_q5_1");
static_assert(sizeof(block_q8_0) == 34, "block_q8_0");
static_assert(sizeof(block_q4_K) == 144, "block_q4_K");
static_assert(sizeof(block_q5_K) == 176, "block_q5_K");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K");

struct alignas(8) Top16Pair {
    float    val;
    uint32_t id;
};

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    union { uint16_t u; _Float16 f; } u = { h };
    return static_cast<float>(u.f);
}

__device__ __forceinline__ uint16_t f32_to_fp16(float f) {
    union { _Float16 f; uint16_t u; } u = { static_cast<_Float16>(f) };
    return u.u;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t load_u16_unaligned(const void* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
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
        v += __shfl_xor(v, off, WAVE_SIZE);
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

__device__ __forceinline__ float qw8_sum(float v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 8);
    }
    return v;
}

__device__ __forceinline__ int32_t dot4_i8(uint32_t w, uint32_t x, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w), true, static_cast<int32_t>(x), acc, false);
}

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

__device__ __forceinline__ bool pair_is_better(float av, uint32_t aid, float bv, uint32_t bid) {
    return (av > bv) || (av == bv && aid < bid);
}

// ============================================================================
// Per-Lane 8-Element Weight Loader for 256-Elem Tile (used by Top-16 & Selector)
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
    DfLaneWeights8 lw;
    lw.w0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    lw.w1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    lw.m0 = 0.0f;
    lw.m1 = 0.0f;

    if constexpr (QTYPE == QWEN4_TYPE_Q4_K) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row_ptr) + tile;
        const int pair = lane >> 3;
        const int j    = (lane & 7) * 4;
        lw.off0 = pair * 64 + j;
        lw.off1 = lw.off0 + 32;

        uint4 hdr;
        __builtin_memcpy(&hdr, blk, 16);
        const uint32_t q4 = load_u32_unaligned(blk->qs + lane * 4);
        const float d    = fp16_to_f32(uint16_t(hdr.x));
        const float dmin = fp16_to_f32(uint16_t(hdr.x >> 16));
        const int sh = (pair & 1) * 16;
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
            d0 * float((q4 >>  0) & 0xFu),
            d0 * float((q4 >>  8) & 0xFu),
            d0 * float((q4 >> 16) & 0xFu),
            d0 * float((q4 >> 24) & 0xFu)
        );
        lw.w1 = make_float4(
            d1 * float((q4 >>  4) & 0xFu),
            d1 * float((q4 >> 12) & 0xFu),
            d1 * float((q4 >> 20) & 0xFu),
            d1 * float((q4 >> 28) & 0xFu)
        );
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_K) {
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row_ptr) + tile;
        const int pair = lane >> 3;
        const int j    = (lane & 7) * 4;
        lw.off0 = pair * 64 + j;
        lw.off1 = lw.off0 + 32;

        uint4 hdr;
        __builtin_memcpy(&hdr, blk, 16);
        const uint32_t ql = load_u32_unaligned(blk->qs + lane * 4);
        const uint32_t qh = load_u32_unaligned(blk->qh + j);
        const float d    = fp16_to_f32(uint16_t(hdr.x));
        const float dmin = fp16_to_f32(uint16_t(hdr.x >> 16));
        const int sh = (pair & 1) * 16;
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

        const uint32_t s0 = uint32_t(pair * 2);
        const uint32_t s1 = s0 + 1u;
        lw.w0 = make_float4(
            d0 * float(((ql >>  0) & 0xFu) | (((qh >> (0  + s0)) & 1u) << 4)),
            d0 * float(((ql >>  8) & 0xFu) | (((qh >> (8  + s0)) & 1u) << 4)),
            d0 * float(((ql >> 16) & 0xFu) | (((qh >> (16 + s0)) & 1u) << 4)),
            d0 * float(((ql >> 24) & 0xFu) | (((qh >> (24 + s0)) & 1u) << 4))
        );
        lw.w1 = make_float4(
            d1 * float(((ql >>  4) & 0xFu) | (((qh >> (0  + s1)) & 1u) << 4)),
            d1 * float(((ql >> 12) & 0xFu) | (((qh >> (8  + s1)) & 1u) << 4)),
            d1 * float(((ql >> 20) & 0xFu) | (((qh >> (16 + s1)) & 1u) << 4)),
            d1 * float(((ql >> 28) & 0xFu) | (((qh >> (24 + s1)) & 1u) << 4))
        );
    } else if constexpr (QTYPE == QWEN4_TYPE_Q6_K) {
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row_ptr) + tile;
        const int half = lane >> 4;
        const int qgrp = (lane >> 3) & 1;
        const int l    = (lane & 7) * 4;
        const int is   = l >> 4;
        const int sc_base = half * 8 + is;
        lw.off0 = half * 128 + qgrp * 32 + l;
        lw.off1 = lw.off0 + 64;

        const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
        const uint32_t ql = load_u32_unaligned(blk->ql + half * 64 + qgrp * 32 + l);
        const uint32_t qh = load_u32_unaligned(blk->qh + half * 32 + l);

        const float d0 = d * float(blk->scales[sc_base + qgrp * 2 + 0]);
        const float d1 = d * float(blk->scales[sc_base + qgrp * 2 + 4]);
        const uint32_t sh0 = uint32_t(qgrp * 2);
        const uint32_t sh1 = sh0 + 4u;

        lw.w0 = make_float4(
            d0 * float(int(((ql >>  0) & 0xFu) | (((qh >> (0  + sh0)) & 3u) << 4)) - 32),
            d0 * float(int(((ql >>  8) & 0xFu) | (((qh >> (8  + sh0)) & 3u) << 4)) - 32),
            d0 * float(int(((ql >> 16) & 0xFu) | (((qh >> (16 + sh0)) & 3u) << 4)) - 32),
            d0 * float(int(((ql >> 24) & 0xFu) | (((qh >> (24 + sh0)) & 3u) << 4)) - 32)
        );
        lw.w1 = make_float4(
            d1 * float(int(((ql >>  4) & 0xFu) | (((qh >> (0  + sh1)) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 12) & 0xFu) | (((qh >> (8  + sh1)) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 20) & 0xFu) | (((qh >> (16 + sh1)) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 28) & 0xFu) | (((qh >> (24 + sh1)) & 3u) << 4)) - 32)
        );
    } else if constexpr (QTYPE == QWEN4_TYPE_Q4_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(row_ptr) + kb;
            const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
            const uint32_t q4 = load_u32_unaligned(blk->qs + j);
            lw.w0 = make_float4(
                d * float(int((q4 >>  0) & 0xFu) - 8),
                d * float(int((q4 >>  8) & 0xFu) - 8),
                d * float(int((q4 >> 16) & 0xFu) - 8),
                d * float(int((q4 >> 24) & 0xFu) - 8)
            );
            lw.w1 = make_float4(
                d * float(int((q4 >>  4) & 0xFu) - 8),
                d * float(int((q4 >> 12) & 0xFu) - 8),
                d * float(int((q4 >> 20) & 0xFu) - 8),
                d * float(int((q4 >> 28) & 0xFu) - 8)
            );
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const block_q5_0* blk = reinterpret_cast<const block_q5_0*>(row_ptr) + kb;
            const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
            const uint32_t ql = load_u32_unaligned(blk->qs + j);
            const uint32_t qh = load_u32_unaligned(blk->qh);
            lw.w0 = make_float4(
                d * float(int(((ql >>  0) & 0xFu) | (((qh >> (j + 0)) & 1u) << 4)) - 16),
                d * float(int(((ql >>  8) & 0xFu) | (((qh >> (j + 1)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 16) & 0xFu) | (((qh >> (j + 2)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 24) & 0xFu) | (((qh >> (j + 3)) & 1u) << 4)) - 16)
            );
            lw.w1 = make_float4(
                d * float(int(((ql >>  4) & 0xFu) | (((qh >> (j + 16)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 12) & 0xFu) | (((qh >> (j + 17)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 20) & 0xFu) | (((qh >> (j + 18)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 28) & 0xFu) | (((qh >> (j + 19)) & 1u) << 4)) - 16)
            );
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_1) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const block_q5_1* blk = reinterpret_cast<const block_q5_1*>(row_ptr) + kb;
            const float d = fp16_to_f32(blk->d);
            const float m = fp16_to_f32(blk->m);
            const uint32_t ql = load_u32_unaligned(blk->qs + j);
            const uint32_t qh = load_u32_unaligned(blk->qh);
            lw.m0 = m;
            lw.m1 = m;
            lw.w0 = make_float4(
                d * float(((ql >>  0) & 0xFu) | (((qh >> (j + 0)) & 1u) << 4)),
                d * float(((ql >>  8) & 0xFu) | (((qh >> (j + 1)) & 1u) << 4)),
                d * float(((ql >> 16) & 0xFu) | (((qh >> (j + 2)) & 1u) << 4)),
                d * float(((ql >> 24) & 0xFu) | (((qh >> (j + 3)) & 1u) << 4))
            );
            lw.w1 = make_float4(
                d * float(((ql >>  4) & 0xFu) | (((qh >> (j + 16)) & 1u) << 4)),
                d * float(((ql >> 12) & 0xFu) | (((qh >> (j + 17)) & 1u) << 4)),
                d * float(((ql >> 20) & 0xFu) | (((qh >> (j + 18)) & 1u) << 4)),
                d * float(((ql >> 28) & 0xFu) | (((qh >> (j + 19)) & 1u) << 4))
            );
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 8;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 4;
        if (kb * 32 < K) {
            const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + kb;
            const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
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
                bf16_to_f32(uint16_t(raw.x)), bf16_to_f32(uint16_t(raw.x >> 16)),
                bf16_to_f32(uint16_t(raw.y)), bf16_to_f32(uint16_t(raw.y >> 16))
            );
            lw.w1 = make_float4(
                bf16_to_f32(uint16_t(raw.z)), bf16_to_f32(uint16_t(raw.z >> 16)),
                bf16_to_f32(uint16_t(raw.w)), bf16_to_f32(uint16_t(raw.w >> 16))
            );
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
                fp16_to_f32(uint16_t(raw.x)), fp16_to_f32(uint16_t(raw.x >> 16)),
                fp16_to_f32(uint16_t(raw.y)), fp16_to_f32(uint16_t(raw.y >> 16))
            );
            lw.w1 = make_float4(
                fp16_to_f32(uint16_t(raw.z)), fp16_to_f32(uint16_t(raw.z >> 16)),
                fp16_to_f32(uint16_t(raw.w)), fp16_to_f32(uint16_t(raw.w >> 16))
            );
        } else {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 8; ++i) if (gk0 + i < K) tmp[i] = fp16_to_f32(hp[gk0 + i]);
            lw.w0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            lw.w1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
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
                const uint32_t qs = blk->qs[j];
                d = fp16_to_f32(uint16_t(dm));
                m = fp16_to_f32(uint16_t(dm >> 16));
                q_lo = qs & 0x0F0F0F0Fu;
                q_hi = (qs >> 4) & 0x0F0F0F0Fu;
            } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
                const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(row_ptr) + kb;
                const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
                const uint32_t qh = blk->qh;
                const uint32_t qs = blk->qs[j];
                d = fp16_to_f32(uint16_t(dm));
                m = fp16_to_f32(uint16_t(dm >> 16));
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
            lw.m0 = m;
            lw.m1 = m;
            lw.w0 = make_float4(
                d * float((q_lo >>  0) & 0x1Fu),
                d * float((q_lo >>  8) & 0x1Fu),
                d * float((q_lo >> 16) & 0x1Fu),
                d * float((q_lo >> 24) & 0x1Fu)
            );
            lw.w1 = make_float4(
                d * float((q_hi >>  0) & 0x1Fu),
                d * float((q_hi >>  8) & 0x1Fu),
                d * float((q_hi >> 16) & 0x1Fu),
                d * float((q_hi >> 24) & 0x1Fu)
            );
        }
    } else { // F32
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
// 1. Target 4-Stream HC Mean Feature Capture & GPU Compaction
// ============================================================================

__global__ __launch_bounds__(256)
void k_dflash_capture_hc_mean_vec4(
    const float4* __restrict__ res_hc,
    float4* __restrict__ features,
    int M,
    int hc,
    int hidden_dim4,
    int n_capture_layers,
    int feat_slot
) {
    const size_t idx   = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(M) * hidden_dim4;
    if (idx >= total) return;

    const size_t m  = idx / hidden_dim4;
    const size_t c4 = idx % hidden_dim4;
    const float inv_hc = 1.0f / float(hc);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < hc; ++s) {
        const float4 v = res_hc[(m * hc + s) * hidden_dim4 + c4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    acc.x *= inv_hc; acc.y *= inv_hc; acc.z *= inv_hc; acc.w *= inv_hc;
    features[(m * n_capture_layers + feat_slot) * hidden_dim4 + c4] = acc;
}

__global__ __launch_bounds__(256)
void k_dflash_compact_features_vec4(
    const float4* __restrict__ features,
    const int32_t* __restrict__ accepted_nodes,
    float4* __restrict__ inject_features,
    int feat_dim4
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (c >= feat_dim4) return;
    const int src_node = accepted_nodes[k];
    inject_features[size_t(k) * feat_dim4 + c] = features[size_t(src_node) * feat_dim4 + c];
}

// ============================================================================
// 2. Small Drafter Helpers (RMSNorm, SwiGLU, Add)
// ============================================================================

__global__ __launch_bounds__(256)
void k_dflash_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int hidden_size,
    float eps
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* xm = x + size_t(m) * hidden_size;
    float* om       = out + size_t(m) * hidden_size;

    float sq = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
        const float v = xm[d];
        sq = fmaf(v, v, sq);
    }
    sq = wave32_sum(sq);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / float(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    for (int d = tid; d < hidden_size; d += 256) {
        om[d] = xm[d] * inv_rms * w[d];
    }
}

__global__ __launch_bounds__(256)
void k_dflash_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n_elems
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    const float g = gate[idx];
    const float silu_g = g / (1.0f + expf(-g));
    out[idx] = silu_g * up[idx];
}

__global__ __launch_bounds__(256)
void k_dflash_add_inplace(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n_elems
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    dst[idx] += src[idx];
}

// ============================================================================
// 3. DFlash2 Dynamic Grouped Conv2 (group_size=16, n_groups=160, k=2)
// ============================================================================

__global__ __launch_bounds__(256)
void k_dflash_conv2_vec4(
    const float4* __restrict__ x,
    const float* __restrict__ dynamic,
    const float4* __restrict__ base,
    const float4* __restrict__ residual,
    float4* __restrict__ out,
    int hidden_dim4,
    int group_size4,
    int n_groups,
    int block_size,
    int n_tokens,
    int side
) {
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * hidden_dim4;
    if (idx >= total) return;

    const int tok     = idx / hidden_dim4;
    const int col4    = idx % hidden_dim4;
    const int blk_pos = tok % block_size;
    const int grp     = col4 / group_size4;

    const float*  dyn_tok   = dynamic + size_t(tok) * (4 * n_groups) + size_t(side) * (2 * n_groups);
    const float4* base_side = base    + size_t(side) * (2 * hidden_dim4);

    const float  d0 = dyn_tok[grp];
    const float4 b0 = base_side[col4];
    const float4 x0 = x[idx];

    float4 res;
    res.x = (d0 + b0.x) * x0.x;
    res.y = (d0 + b0.y) * x0.y;
    res.z = (d0 + b0.z) * x0.z;
    res.w = (d0 + b0.w) * x0.w;

    if (blk_pos > 0) {
        const float  d1  = dyn_tok[n_groups + grp];
        const float4 b1  = base_side[hidden_dim4 + col4];
        const float4 xm1 = x[size_t(tok - 1) * hidden_dim4 + col4];
        res.x = fmaf(d1 + b1.x, xm1.x, res.x);
        res.y = fmaf(d1 + b1.y, xm1.y, res.y);
        res.z = fmaf(d1 + b1.z, xm1.z, res.z);
        res.w = fmaf(d1 + b1.w, xm1.w, res.w);
    }

    if (residual != nullptr) {
        const float4 r = residual[idx];
        res.x += r.x; res.y += r.y; res.z += r.z; res.w += r.w;
    }
    out[idx] = res;
}

__global__ __launch_bounds__(256)
void k_dflash_conv2_scalar(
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
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * hidden_size;
    if (idx >= total) return;

    const int tok     = idx / hidden_size;
    const int col     = idx % hidden_size;
    const int blk_pos = tok % block_size;
    const int grp     = col / group_size;

    const float* dyn_tok   = dynamic + size_t(tok) * (4 * n_groups) + size_t(side) * (2 * n_groups);
    const float* base_side = base    + size_t(side) * (2 * hidden_size);

    float res = (dyn_tok[grp] + base_side[col]) * x[idx];
    if (blk_pos > 0) {
        const float w1 = dyn_tok[n_groups + grp] + base_side[hidden_size + col];
        res = fmaf(w1, x[size_t(tok - 1) * hidden_size + col], res);
    }
    if (residual != nullptr) res += residual[idx];
    out[idx] = res;
}

// ============================================================================
// 4. DFlash2 QK-Norm (d=128) + NeoX RoPE (parameterized rope_theta, FP64 phase)
//    + 2048-Slot GPU SWA Ring Buffer Append (F16 or F32)
// ============================================================================

template <bool KV_F16>
__global__ __launch_bounds__(128)
void k_dflash_qk_rope_and_cache(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_4d,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    void* __restrict__ k_ring,
    void* __restrict__ v_ring,
    int t_start,
    int n_active,
    int base_pos,
    const int32_t* __restrict__ d_base_pos_opt,
    int ring_write_pos,
    int ring_cap,
    float rope_theta,
    float eps,
    bool has_q
) {
    const int local_t = blockIdx.x;
    const int h       = blockIdx.y;
    const int tid     = threadIdx.x; // 0..127
    if (local_t >= n_active) return;

    const int tok  = t_start + local_t;
    const int eff_base_pos = (d_base_pos_opt != nullptr) ? *d_base_pos_opt : base_pos;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    __shared__ float s_head[DF_HEAD_DIM];
    __shared__ float s_red[4];

    constexpr int half_rot = 64;
    constexpr double TWO_PI     = 6.283185307179586476925286766559;
    constexpr double INV_TWO_PI = 0.15915494309189533576888376337251;

    if (has_q && h < DF_Q_HEADS) {
        const size_t off = (size_t(tok) * DF_Q_HEADS + h) * DF_HEAD_DIM;
        const float qv   = q_in[off + tid];
        float sq = wave32_sum(qv * qv);
        if (lane == 0) s_red[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();

        s_head[tid] = qv * s_red[0] * q_norm_w[tid];
        __syncthreads();

        if (tid < half_rot) {
            const double p = (pos_4d != nullptr)
                ? double(pos_4d[tok * 4 + 0])
                : double(eff_base_pos + tok);
            const double freq = pow(double(rope_theta), -double(2 * tid) * (1.0 / 128.0));
            const double raw  = p * freq;
            const double red  = raw - floor(raw * INV_TWO_PI) * TWO_PI;
            float s, c;
            sincosf(float(red), &s, &c);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid]            = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();
        q_out[off + tid] = s_head[tid];
    } else {
        const int kv_h   = has_q ? (h - DF_Q_HEADS) : h;
        const size_t off = (size_t(tok) * DF_KV_HEADS + kv_h) * DF_HEAD_DIM;
        const float kv   = k_in[off + tid];
        float sq = wave32_sum(kv * kv);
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

        if (tid < half_rot) {
            const double p = (pos_4d != nullptr)
                ? double(pos_4d[tok * 4 + 0])
                : double(eff_base_pos + tok);
            const double freq = pow(double(rope_theta), -double(2 * tid) * (1.0 / 128.0));
            const double raw  = p * freq;
            const double red  = raw - floor(raw * INV_TWO_PI) * TWO_PI;
            float s, c;
            sincosf(float(red), &s, &c);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid]            = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();

        const float k_rot = s_head[tid];
        if (k_out != nullptr) k_out[off + tid] = k_rot;
        if (k_ring != nullptr && v_ring != nullptr) {
            const int slot = (ring_write_pos + tok) % ring_cap;
            const size_t ring_off = (size_t(slot) * DF_KV_HEADS + kv_h) * DF_HEAD_DIM + tid;
            const float v_val = v_in[off + tid];
            if constexpr (KV_F16) {
                static_cast<uint16_t*>(k_ring)[ring_off] = f32_to_fp16(k_rot);
                static_cast<uint16_t*>(v_ring)[ring_off] = f32_to_fp16(v_val);
            } else {
                static_cast<float*>(k_ring)[ring_off] = k_rot;
                static_cast<float*>(v_ring)[ring_off] = v_val;
            }
        }
    }
}

// ============================================================================
// 5. DFlash2 Non-Causal SWA Attention (32Q / 8KV / D=128, M <= 8, WMMA Split-K)
// ============================================================================

template <bool KV_F16>
__device__ __forceinline__ void load_dflash_kv_tile_128(
    const void* __restrict__ ring,
    const float* __restrict__ noise,
    int kv_h,
    int swa_len,
    int kv_start,
    int kv_end,
    _Float16 s_kv[32][136]
) {
    const int tid = threadIdx.x;
    #pragma unroll 1
    for (int iter = 0; iter < 8; ++iter) {
        const int idx    = iter * 64 + tid;
        const int r      = idx >> 4;
        const int c8     = (idx & 15) * 8;
        const int kv_pos = kv_start + r;
        Half8 hv;
        if (kv_pos < swa_len) {
            const size_t off = (size_t(kv_pos) * DF_KV_HEADS + kv_h) * DF_HEAD_DIM + c8;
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
            const size_t off = (size_t(n_idx) * DF_KV_HEADS + kv_h) * DF_HEAD_DIM + c8;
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

template <bool KV_F16, bool SPLIT_K>
__global__ __launch_bounds__(64, 4)
void k_dflash_swa_attn_wmma(
    const float* __restrict__ q_rot,
    const void* __restrict__ k_ring,
    const void* __restrict__ v_ring,
    const float* __restrict__ k_noise,
    const float* __restrict__ v_noise,
    float* __restrict__ attn_out,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int swa_len,
    const int32_t* __restrict__ d_swa_len_opt,
    int M,
    int kv_per_split,
    int fixed_n_splits
) {
    const int kv_h     = blockIdx.x;
    const int split_id = blockIdx.y;

    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;

    const int eff_swa_len = (d_swa_len_opt != nullptr) ? *d_swa_len_opt : swa_len;
    const int total_q  = DF_GQA_RATIO * M;
    const int total_kv = eff_swa_len + M;
    const int eff_kv_per_split = (SPLIT_K && d_swa_len_opt != nullptr)
        ? ((((total_kv + fixed_n_splits - 1) / fixed_n_splits) + 31) & ~31)
        : kv_per_split;
    const int kv_begin = SPLIT_K ? (split_id * eff_kv_per_split) : 0;
    const int kv_end   = SPLIT_K ? min(total_kv, kv_begin + eff_kv_per_split) : total_kv;

    __shared__ alignas(16) _Float16 s_kv[32][136];
    __shared__ alignas(16) _Float16 s_probs[2][16][40];

    #pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
        const int idx = iter * 64 + tid;
        const int pq  = idx >> 5;
        const int d4  = (idx & 31) * 4;
        _Float16* dst = &s_kv[pq][d4];
        if (pq < total_q) {
            const int tok = pq >> 2;
            const int qh  = kv_h * DF_GQA_RATIO + (pq & 3);
            const float4 qv = *reinterpret_cast<const float4*>(&q_rot[(size_t(tok) * DF_Q_HEADS + qh) * DF_HEAD_DIM + d4]);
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
    const int q_local_row = wave * 16 + lane16;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        Q_reg[dt] = load_half16_lds(&s_kv[q_local_row][dt * 16]);
    }
    __syncthreads();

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
        load_dflash_kv_tile_128<KV_F16>(k_ring, k_noise, kv_h, eff_swa_len, kv_start, kv_end, s_kv);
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

        const bool vis0 = (kv_start + lane16) < kv_end;
        const bool vis1 = (kv_start + 16 + lane16) < kv_end;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = 2 * j + lane_hi;
            const float sc0 = vis0 ? (s0[j] * DF_SCALE) : NEG_MASK_SCORE;
            const float sc1 = vis1 ? (s1[j] * DF_SCALE) : NEG_MASK_SCORE;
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

        load_dflash_kv_tile_128<KV_F16>(v_ring, v_noise, kv_h, eff_swa_len, kv_start, kv_end, s_kv);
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
                const int tok = pq >> 2;
                const int qh  = kv_h * DF_GQA_RATIO + (pq & 3);
                const size_t q_slot = (size_t(split_id) * M + tok) * DF_Q_HEADS + qh;
                if (lane16 == 0) part_ml[q_slot] = make_float2(m_i[j], l_i[j]);
                const size_t o_base = q_slot * DF_HEAD_DIM;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) part_o[o_base + dt * 16 + lane16] = O_reg[dt][j];
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int pq = wave * 16 + 2 * j + lane_hi;
            if (pq < total_q) {
                const int tok = pq >> 2;
                const int qh  = kv_h * DF_GQA_RATIO + (pq & 3);
                const float inv_l = 1.0f / fmaxf(l_i[j], 1e-12f);
                const size_t out_base = (size_t(tok) * DF_Q_HEADS + qh) * DF_HEAD_DIM;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) attn_out[out_base + dt * 16 + lane16] = O_reg[dt][j] * inv_l;
            }
        }
    }
}

__global__ __launch_bounds__(128)
void k_dflash_swa_splitk_reduce(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    float* __restrict__ attn_out,
    int M,
    int n_splits
) {
    const int qh  = blockIdx.x;
    const int tok = blockIdx.y;
    const int d   = threadIdx.x;

    const size_t stride_ml = size_t(M) * DF_Q_HEADS;
    const size_t base_ml   = size_t(tok) * DF_Q_HEADS + qh;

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
                acc      = fmaf(w, part_o[slot * DF_HEAD_DIM + d], acc);
            }
        }
    }
    attn_out[base_ml * DF_HEAD_DIM + d] = acc / fmaxf(l_global, 1e-12f);
}

// ============================================================================
// 6. Multi-Quant Borrowed Target LM-Head + Exact Top-16 (0 Full-Vocab Write!)
// ============================================================================
// 6A. Low-LDS (8 KiB) Sub32 sudot4 Stage-1 for Abyss-Native 102/103/104/105 (3.2-3.8x faster!)
struct DfSub32W {
    uint4 qlo;
    uint4 qhi;
    float d;
    float m;
};

template <int QTYPE>
__device__ __forceinline__ DfSub32W df_load_sub32_native(const uint8_t* __restrict__ rp, int kb) {
    DfSub32W w;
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

template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_dflash_lm_head_top16_stage1_sub32(
    const uint8_t* __restrict__ w_raw,
    const qwen4_block_q8_1_t* __restrict__ xq_all,
    Top16Pair* __restrict__ partials, // [M, gridDim.x, 16]
    int M,
    int V,
    int K,
    size_t row_stride_bytes
) {
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int qw    = tid >> 3; // 0..31 quarter-waves = 32 rows/iter!
    const int lane8 = tid & 7;

    __shared__ alignas(16) uint4  s_xlo[M_MAX][8];
    __shared__ alignas(16) uint4  s_xhi[M_MAX][8];
    __shared__ alignas(8)  float2 s_xds[M_MAX][8];
    __shared__ float              s_top_val[8][M_MAX][SEL_TOPK];
    __shared__ uint32_t           s_top_id[8][M_MAX][SEL_TOPK];

    float    min_val[M_MAX];
    uint32_t min_id[M_MAX];
    int      min_slot[M_MAX];

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (lane < SEL_TOPK) {
            s_top_val[wave][t][lane] = -FLT_MAX;
            s_top_id[wave][t][lane]  = 0xFFFFFFFFu;
        }
        min_val[t]  = -FLT_MAX;
        min_id[t]   = 0xFFFFFFFFu;
        min_slot[t] = 0;
    }
    __syncthreads();

    const int n_tiles     = (K + 255) >> 8;
    const int n_blks_row  = K >> 5;
    const int stride_rows = gridDim.x * 32;

    for (int row_base = blockIdx.x * 32; row_base < V; row_base += stride_rows) {
        const int  row = row_base + qw;
        const bool has = (row < V);
        const uint8_t* row_ptr = has ? (w_raw + size_t(row) * row_stride_bytes) : w_raw;

        float acc[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) acc[t] = 0.0f;

        for (int tile = 0; tile < n_tiles; ++tile) {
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
            const DfSub32W w = (has && kb < n_blks_row)
                ? df_load_sub32_native<QTYPE>(row_ptr, kb)
                : DfSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
            __syncthreads();

            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const uint4  xlo = s_xlo[t][lane8];
                    const uint4  xhi = s_xhi[t][lane8];
                    const float2 xds = s_xds[t][lane8];
                    int32_t id = dot4_i8(w.qlo.x, xlo.x, 0);
                    id         = dot4_i8(w.qlo.y, xlo.y, id);
                    id         = dot4_i8(w.qlo.z, xlo.z, id);
                    id         = dot4_i8(w.qlo.w, xlo.w, id);
                    id         = dot4_i8(w.qhi.x, xhi.x, id);
                    id         = dot4_i8(w.qhi.y, xhi.y, id);
                    id         = dot4_i8(w.qhi.z, xhi.z, id);
                    id         = dot4_i8(w.qhi.w, xhi.w, id);
                    acc[t]     = fmaf(w.d * xds.x, static_cast<float>(id), fmaf(w.m, xds.y, acc[t]));
                }
            }
            __syncthreads();
        }

        // Gather the 4 row results of this wave into lane 0 and update wave's shared Top-16!
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float val = has ? qw8_sum(acc[t]) : -FLT_MAX;
                const float v0 = __shfl(val,  0, WAVE_SIZE);
                const float v1 = __shfl(val,  8, WAVE_SIZE);
                const float v2 = __shfl(val, 16, WAVE_SIZE);
                const float v3 = __shfl(val, 24, WAVE_SIZE);
                if (lane == 0) {
                    const int r0 = row_base + wave * 4;
                    const float vs[4] = { v0, v1, v2, v3 };
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int r = r0 + sub;
                        const uint32_t ur = static_cast<uint32_t>(r);
                        if (r < V && pair_is_better(vs[sub], ur, min_val[t], min_id[t])) {
                            s_top_val[wave][t][min_slot[t]] = vs[sub];
                            s_top_id[wave][t][min_slot[t]]  = ur;
                            float    nv = s_top_val[wave][t][0];
                            uint32_t ni = s_top_id[wave][t][0];
                            int      ns = 0;
                            #pragma unroll
                            for (int k = 1; k < SEL_TOPK; ++k) {
                                const float    cv = s_top_val[wave][t][k];
                                const uint32_t ci = s_top_id[wave][t][k];
                                if (pair_is_better(nv, ni, cv, ci)) {
                                    nv = cv; ni = ci; ns = k;
                                }
                            }
                            min_val[t]  = nv;
                            min_id[t]   = ni;
                            min_slot[t] = ns;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (wave < M) {
        const int t = wave;
        Top16Pair* dst = partials + (size_t(t) * gridDim.x + blockIdx.x) * SEL_TOPK;
        float    cv[4];
        uint32_t ci[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int idx = c * 32 + lane;
            cv[c] = s_top_val[idx >> 4][t][idx & 15];
            ci[c] = s_top_id[idx >> 4][t][idx & 15];
        }
        for (int k = 0; k < SEL_TOPK; ++k) {
            float    bv   = -FLT_MAX;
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
                const float    ov = __shfl_xor(bv, off, WAVE_SIZE);
                const uint32_t oi = __shfl_xor(bi, off, WAVE_SIZE);
                const int      ox = __shfl_xor(bidx, off, WAVE_SIZE);
                if (pair_is_better(ov, oi, bv, bi)) {
                    bv = ov; bi = oi; bidx = ox;
                }
            }
            const int win_idx = __shfl(bidx, 0, WAVE_SIZE);
            if (lane == 0) {
                dst[k] = { bv, bi };
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c * 32 + lane == win_idx) {
                    cv[c] = -FLT_MAX;
                    ci[c] = 0xFFFFFFFFu;
                }
            }
        }
    }
}

// 6B. General exact FP32 Stage-1 for standard GGUF / F16 / BF16 / F32 types
// Uniform block loop bound so all 8 waves hit every __syncthreads() identically!
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_dflash_lm_head_top16_stage1_safe(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    Top16Pair* __restrict__ partials, // [M, LM_TOP16_WGS, 16]
    int M,
    int V,
    int K,
    size_t row_stride_bytes
) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_x[M_MAX][256];
    __shared__ float    s_top_val[8][M_MAX][SEL_TOPK];
    __shared__ uint32_t s_top_id[8][M_MAX][SEL_TOPK];

    float    min_val[M_MAX];
    uint32_t min_id[M_MAX];
    int      min_slot[M_MAX];

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (lane < SEL_TOPK) {
            s_top_val[wave][t][lane] = -FLT_MAX;
            s_top_id[wave][t][lane]  = 0xFFFFFFFFu;
        }
        min_val[t]  = -FLT_MAX;
        min_id[t]   = 0xFFFFFFFFu;
        min_slot[t] = 0;
    }
    __syncthreads();

    const int n_tiles     = (K + 255) >> 8;
    const int stride_rows = gridDim.x * 8;

    // Uniform block loop bound so all 8 waves hit every __syncthreads() together!
    for (int row_base = blockIdx.x * 8; row_base < V; row_base += stride_rows) {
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
                s_x[t][tid] = (t < M && gk < K) ? x[size_t(t) * K + gk] : 0.0f;
            }
            DfLaneWeights8 lw;
            if (has) {
                lw = df_load_lane_weights_256<QTYPE>(row_ptr, tile, K, lane);
            } else {
                lw.w0 = make_float4(0, 0, 0, 0); lw.w1 = make_float4(0, 0, 0, 0);
                lw.m0 = 0.0f; lw.m1 = 0.0f; lw.off0 = 0; lw.off1 = 0;
            }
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
                    if (lane == 0 && pair_is_better(val, urow, min_val[t], min_id[t])) {
                        s_top_val[wave][t][min_slot[t]] = val;
                        s_top_id[wave][t][min_slot[t]]  = urow;
                        float    nv = s_top_val[wave][t][0];
                        uint32_t ni = s_top_id[wave][t][0];
                        int      ns = 0;
                        #pragma unroll
                        for (int k = 1; k < SEL_TOPK; ++k) {
                            const float    cv = s_top_val[wave][t][k];
                            const uint32_t ci = s_top_id[wave][t][k];
                            if (pair_is_better(nv, ni, cv, ci)) {
                                nv = cv; ni = ci; ns = k;
                            }
                        }
                        min_val[t]  = nv;
                        min_id[t]   = ni;
                        min_slot[t] = ns;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Wave t reduces token t across all 8 waves x 16 = 128 candidates in REGISTERS (0 LDS write hazards!)
    if (wave < M) {
        const int t = wave;
        Top16Pair* dst = partials + (size_t(t) * gridDim.x + blockIdx.x) * SEL_TOPK;
        float    cv[4];
        uint32_t ci[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int idx = c * 32 + lane;
            cv[c] = s_top_val[idx >> 4][t][idx & 15];
            ci[c] = s_top_id[idx >> 4][t][idx & 15];
        }
        for (int k = 0; k < SEL_TOPK; ++k) {
            float    bv   = -FLT_MAX;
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
                const float    ov = __shfl_xor(bv, off, WAVE_SIZE);
                const uint32_t oi = __shfl_xor(bi, off, WAVE_SIZE);
                const int      ox = __shfl_xor(bidx, off, WAVE_SIZE);
                if (pair_is_better(ov, oi, bv, bi)) {
                    bv = ov; bi = oi; bidx = ox;
                }
            }
            const int win_idx = __shfl(bidx, 0, WAVE_SIZE);
            if (lane == 0) {
                dst[k] = { bv, bi };
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c * 32 + lane == win_idx) {
                    cv[c] = -FLT_MAX;
                    ci[c] = 0xFFFFFFFFu;
                }
            }
        }
    }
}

// Stage 2: merge LM_TOP16_WGS * 16 = 2,560 candidates per token into exact sorted Top-16
// grid(M), block(256)
__global__ __launch_bounds__(256)
void k_dflash_lm_head_top16_stage2(
    Top16Pair* __restrict__ partials, // [M, n_wgs, 16] (mutated in-place as scratch)
    uint32_t* __restrict__ out_ids,   // [M, 16]
    float* __restrict__ out_vals,     // [M, 16]
    int n_cands
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    Top16Pair* row = partials + size_t(m) * n_cands;
    __shared__ float    s_v[8];
    __shared__ uint32_t s_i[8];
    __shared__ int      s_idx[8];
    __shared__ int      s_win_idx;

    for (int k = 0; k < SEL_TOPK; ++k) {
        float    bv   = -FLT_MAX;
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
            const float    ov = __shfl_xor(bv, off, WAVE_SIZE);
            const uint32_t oi = __shfl_xor(bi, off, WAVE_SIZE);
            const int      ox = __shfl_xor(bidx, off, WAVE_SIZE);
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
            out_ids[size_t(m) * SEL_TOPK + k]  = fi;
            out_vals[size_t(m) * SEL_TOPK + k] = fv;
            s_win_idx = fidx;
            if (fidx >= 0) row[fidx] = { -FLT_MAX, 0xFFFFFFFFu };
        }
        __threadfence_block();
        __syncthreads();
        (void)s_win_idx;
    }
}

// ============================================================================
// 7. Multi-Quant Rank-256 Candidate Selector Transitions (Top-16 x Top-16)
// ============================================================================

__device__ __forceinline__ void dequant_row_rank256_wave32(
    const uint8_t* __restrict__ base_ptr,
    int qtype,
    size_t row_stride_bytes,
    uint32_t row_id,
    int lane,
    float* __restrict__ dst_256,
    const float* __restrict__ gate_opt
) {
    const uint8_t* rp = base_ptr + size_t(row_id) * row_stride_bytes;
    DfLaneWeights8 lw;
    switch (qtype) {
        case QWEN4_TYPE_Q8_0: lw = df_load_lane_weights_256<QWEN4_TYPE_Q8_0>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_Q4_0: lw = df_load_lane_weights_256<QWEN4_TYPE_Q4_0>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_Q5_K: lw = df_load_lane_weights_256<QWEN4_TYPE_Q5_K>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_Q6_K: lw = df_load_lane_weights_256<QWEN4_TYPE_Q6_K>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_Q4_K: lw = df_load_lane_weights_256<QWEN4_TYPE_Q4_K>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_Q5_0: lw = df_load_lane_weights_256<QWEN4_TYPE_Q5_0>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_Q5_1: lw = df_load_lane_weights_256<QWEN4_TYPE_Q5_1>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_BF16:          lw = df_load_lane_weights_256<QWEN4_TYPE_BF16>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_F16:           lw = df_load_lane_weights_256<QWEN4_TYPE_F16>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_ABYSS_Q4_G32:  lw = df_load_lane_weights_256<QWEN4_TYPE_ABYSS_Q4_G32>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_ABYSS_Q5_G32:  lw = df_load_lane_weights_256<QWEN4_TYPE_ABYSS_Q5_G32>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_ABYSS_Q4_128Z6: lw = df_load_lane_weights_256<QWEN4_TYPE_ABYSS_Q4_128Z6>(rp, 0, SEL_RANK, lane); break;
        case QWEN4_TYPE_ABYSS_Q5_128Z6: lw = df_load_lane_weights_256<QWEN4_TYPE_ABYSS_Q5_128Z6>(rp, 0, SEL_RANK, lane); break;
        default:                       lw = df_load_lane_weights_256<QWEN4_TYPE_F32>(rp, 0, SEL_RANK, lane); break;
    }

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

__global__ __launch_bounds__(256)
void k_dflash_selector_transitions_multi(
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
    const uint32_t* __restrict__ d_anchor_opt,
    float* __restrict__ transitions_out,
    int vocab_size,
    int gate_has_row0
) {
    const int pos_idx = blockIdx.x;
    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;

    __shared__ float s_succ[SEL_TOPK][SEL_RANK + 1];
    __shared__ float s_pred[SEL_TOPK][SEL_RANK + 1];
    __shared__ float s_gate[SEL_RANK];
    __shared__ float s_unary[SEL_TOPK];
    __shared__ float s_row0[SEL_TOPK];

    const int gate_row = gate_has_row0 ? (pos_idx + 1) : pos_idx;
    s_gate[tid] = gate[size_t(gate_row) * SEL_RANK + tid];
    if (tid < SEL_TOPK) s_unary[tid] = top16_vals[size_t(pos_idx) * SEL_TOPK + tid];
    __syncthreads();

    const uint32_t max_id = static_cast<uint32_t>(vocab_size - 1);

    // 1. Dequantize 16 successor rows (8 waves x 2 rows/wave)
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int v = wave * 2 + sub;
        const uint32_t raw_id = top16_ids[size_t(pos_idx) * SEL_TOPK + v];
        const uint32_t sid = (raw_id < max_id) ? raw_id : max_id;
        dequant_row_rank256_wave32(succ_raw, succ_type, succ_row_bytes, sid, lane, s_succ[v], nullptr);
    }

    // 2. Dequantize predecessor rows and multiply by s_gate
    if (pos_idx == 0) {
        if (wave == 0) {
            const uint32_t eff_anchor = (d_anchor_opt != nullptr) ? *d_anchor_opt : anchor_token;
            const uint32_t pid = (eff_anchor < max_id) ? eff_anchor : max_id;
            dequant_row_rank256_wave32(pred_raw, pred_type, pred_row_bytes, pid, lane, s_pred[0], s_gate);
        }
    } else {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int u = wave * 2 + sub;
            const uint32_t raw_id = top16_ids[size_t(pos_idx - 1) * SEL_TOPK + u];
            const uint32_t pid = (raw_id < max_id) ? raw_id : max_id;
            dequant_row_rank256_wave32(pred_raw, pred_type, pred_row_bytes, pid, lane, s_pred[u], s_gate);
        }
    }
    __syncthreads();

    // 3. Compute 16 x 16 transitions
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

static size_t df_row_bytes(int qtype, int K) {
    switch (qtype) {
        case QWEN4_TYPE_F32:  return size_t(K) * 4;
        case QWEN4_TYPE_F16:
        case QWEN4_TYPE_BF16: return size_t(K) * 2;
        case QWEN4_TYPE_Q4_0: return (K % 32 == 0)  ? size_t(K / 32)  * sizeof(block_q4_0) : 0;
        case QWEN4_TYPE_Q5_0: return (K % 32 == 0)  ? size_t(K / 32)  * sizeof(block_q5_0) : 0;
        case QWEN4_TYPE_Q5_1: return (K % 32 == 0)  ? size_t(K / 32)  * sizeof(block_q5_1) : 0;
        case QWEN4_TYPE_Q8_0: return (K % 32 == 0)  ? size_t(K / 32)  * sizeof(block_q8_0) : 0;
        case QWEN4_TYPE_Q4_K:           return (K % 256 == 0) ? size_t(K / 256) * sizeof(block_q4_K) : 0;
        case QWEN4_TYPE_Q5_K:           return (K % 256 == 0) ? size_t(K / 256) * sizeof(block_q5_K) : 0;
        case QWEN4_TYPE_Q6_K:           return (K % 256 == 0) ? size_t(K / 256) * sizeof(block_q6_K) : 0;
        case QWEN4_TYPE_ABYSS_Q4_G32:   return (K % 32 == 0)  ? size_t(K / 32)  * sizeof(qwen4_block_abyss_q4_g32_t) : 0;
        case QWEN4_TYPE_ABYSS_Q5_G32:   return (K % 32 == 0)  ? size_t(K / 32)  * sizeof(qwen4_block_abyss_q5_g32_t) : 0;
        case QWEN4_TYPE_ABYSS_Q4_128Z6: return (K % 128 == 0) ? size_t(K / 128) * sizeof(qwen4_block_abyss_q4_128z6_t) : 0;
        case QWEN4_TYPE_ABYSS_Q5_128Z6: return (K % 128 == 0) ? size_t(K / 128) * sizeof(qwen4_block_abyss_q5_128z6_t) : 0;
        default:                        return 0;
    }
}

template <int QTYPE>
int launch_lm_head_top16_typed(
    const void* w_out,
    const float* x,
    uint32_t* out_ids,
    float* out_vals,
    Top16Pair* partials,
    int M,
    int V,
    int K,
    size_t row_stride,
    hipStream_t st
) {
    const auto* w_u8 = static_cast<const uint8_t*>(w_out);
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mc = (M - m0 < 8) ? (M - m0) : 8;
        const float* xm    = x + size_t(m0) * K;
        uint32_t* id_m     = out_ids  + size_t(m0) * SEL_TOPK;
        float*    val_m    = out_vals + size_t(m0) * SEL_TOPK;
        Top16Pair* part_m  = partials + size_t(m0) * (LM_TOP16_WGS * SEL_TOPK);
        int stage1_wgs = LM_TOP16_WGS;
        if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32   || QTYPE == QWEN4_TYPE_ABYSS_Q5_G32 ||
                      QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6 || QTYPE == QWEN4_TYPE_ABYSS_Q5_128Z6) {
            if (K <= 4096 && (K & 31) == 0) {
                // Pre-quantize x[mc, K] ONCE into unused tail [15360*mc .. 20480*mc) of existing workspace!
                // 120 WGs (3 WGs/CU x 40 CUs) x 16 pairs x 8 B = 15,360 B/tok -> leaves 5,120 B/tok (>= 3,200 B @ K=2560)!
                constexpr int LM_SUB32_WGS = 120;
                stage1_wgs = LM_SUB32_WGS;
                const size_t part_bytes = size_t(mc) * LM_SUB32_WGS * SEL_TOPK * sizeof(Top16Pair);
                auto* xq_buf = reinterpret_cast<qwen4_block_q8_1_t*>(reinterpret_cast<uint8_t*>(part_m) + part_bytes);
                int qrc = qwen4_native_quantize_x_q8_1(xm, xq_buf, mc, K, reinterpret_cast<qwen4_stream_t>(st));
                if (qrc != 0) return qrc;
                if (mc == 1) {
                    hipLaunchKernelGGL((k_dflash_lm_head_top16_stage1_sub32<QTYPE, 1>),
                        dim3(LM_SUB32_WGS), dim3(256), 0, st,
                        w_u8, xq_buf, part_m, mc, V, K, row_stride);
                } else {
                    hipLaunchKernelGGL((k_dflash_lm_head_top16_stage1_sub32<QTYPE, 8>),
                        dim3(LM_SUB32_WGS), dim3(256), 0, st,
                        w_u8, xq_buf, part_m, mc, V, K, row_stride);
                }
            } else {
                if (mc == 1) {
                    hipLaunchKernelGGL((k_dflash_lm_head_top16_stage1_safe<QTYPE, 1>),
                        dim3(LM_TOP16_WGS), dim3(256), 0, st,
                        w_u8, xm, part_m, mc, V, K, row_stride);
                } else {
                    hipLaunchKernelGGL((k_dflash_lm_head_top16_stage1_safe<QTYPE, 8>),
                        dim3(LM_TOP16_WGS), dim3(256), 0, st,
                        w_u8, xm, part_m, mc, V, K, row_stride);
                }
            }
        } else {
            if (mc == 1) {
                hipLaunchKernelGGL((k_dflash_lm_head_top16_stage1_safe<QTYPE, 1>),
                    dim3(LM_TOP16_WGS), dim3(256), 0, st,
                    w_u8, xm, part_m, mc, V, K, row_stride);
            } else {
                hipLaunchKernelGGL((k_dflash_lm_head_top16_stage1_safe<QTYPE, 8>),
                    dim3(LM_TOP16_WGS), dim3(256), 0, st,
                    w_u8, xm, part_m, mc, V, K, row_stride);
            }
        }
        hipError_t e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);

        hipLaunchKernelGGL(k_dflash_lm_head_top16_stage2,
            dim3(mc), dim3(256), 0, st,
            part_m, id_m, val_m, stage1_wgs * SEL_TOPK);
        e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}

} // namespace

// ============================================================================
// Extern "C" Public ABI Implementation
// ============================================================================
extern "C" {

size_t qwen4_dflash_swa_workspace_bytes(int max_m, int n_head, int head_dim) {
    if (max_m <= 0 || n_head <= 0 || head_dim <= 0) return 0;
    const size_t o_bytes  = align_up_256(size_t(DF_MAX_SPLITS) * max_m * n_head * head_dim * sizeof(float));
    const size_t ml_bytes = align_up_256(size_t(DF_MAX_SPLITS) * max_m * n_head * sizeof(float2));
    return o_bytes + ml_bytes;
}

size_t qwen4_dflash_lm_head_top16_workspace_bytes(int M, int V) {
    (void)V;
    if (M <= 0) return 0;
    return size_t(M) * LM_TOP16_WGS * SEL_TOPK * sizeof(Top16Pair);
}

int qwen4_dflash_capture_hc_mean(
    const float* res_hc,
    float* features,
    int M,
    int hc,
    int hidden_dim,
    int n_capture_layers,
    int feat_slot,
    qwen4_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || hc <= 0 || hidden_dim <= 0 || (hidden_dim & 3) != 0 ||
        n_capture_layers <= 0 || feat_slot < 0 || feat_slot >= n_capture_layers || !res_hc || !features) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int hidden_dim4 = hidden_dim >> 2;
    const size_t total = size_t(M) * hidden_dim4;
    hipLaunchKernelGGL(k_dflash_capture_hc_mean_vec4,
        dim3(static_cast<unsigned int>((total + 255) / 256)), dim3(256), 0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const float4*>(res_hc),
        reinterpret_cast<float4*>(features),
        M, hc, hidden_dim4, n_capture_layers, feat_slot);
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_compact_features(
    const float* features,
    const int32_t* accepted_nodes,
    float* inject_features,
    int L,
    int feat_dim,
    qwen4_stream_t stream
) {
    if (L == 0) return 0;
    if (L < 0 || L > DF_MAX_TREE || feat_dim <= 0 || (feat_dim & 3) != 0 ||
        !features || !accepted_nodes || !inject_features) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int feat_dim4 = feat_dim >> 2;
    hipLaunchKernelGGL(k_dflash_compact_features_vec4,
        dim3((feat_dim4 + 255) / 256, L), dim3(256), 0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const float4*>(features),
        accepted_nodes,
        reinterpret_cast<float4*>(inject_features),
        feat_dim4);
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_rmsnorm(
    const float* x,
    const float* w,
    float* out,
    int M,
    int hidden_size,
    float eps,
    qwen4_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || hidden_size <= 0 || !x || !w || !out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(k_dflash_rmsnorm, dim3(M), dim3(256), 0,
        reinterpret_cast<hipStream_t>(stream), x, w, out, hidden_size, eps);
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_swiglu(
    const float* gate,
    const float* up,
    float* out,
    int n_elems,
    qwen4_stream_t stream
) {
    if (n_elems == 0) return 0;
    if (n_elems < 0 || !gate || !up || !out) return static_cast<int>(hipErrorInvalidValue);
    hipLaunchKernelGGL(k_dflash_swiglu, dim3((n_elems + 255) / 256), dim3(256), 0,
        reinterpret_cast<hipStream_t>(stream), gate, up, out, n_elems);
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_add_inplace(
    float* dst,
    const float* src,
    int n_elems,
    qwen4_stream_t stream
) {
    if (n_elems == 0) return 0;
    if (n_elems < 0 || !dst || !src) return static_cast<int>(hipErrorInvalidValue);
    hipLaunchKernelGGL(k_dflash_add_inplace, dim3((n_elems + 255) / 256), dim3(256), 0,
        reinterpret_cast<hipStream_t>(stream), dst, src, n_elems);
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_conv2(
    const float* x,
    const float* dynamic,
    const float* base,
    const float* residual_opt,
    float* out,
    int hidden_size,
    int group_size,
    int block_size,
    int n_tokens,
    int side,
    qwen4_stream_t stream
) {
    if (n_tokens == 0) return 0;
    if (n_tokens < 0 || hidden_size <= 0 || group_size <= 0 || block_size <= 0 ||
        (side != 0 && side != 1) || (hidden_size % group_size) != 0 ||
        !x || !dynamic || !base || !out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const int n_groups = hidden_size / group_size;
    if ((hidden_size & 3) == 0 && (group_size & 3) == 0) {
        const int hidden_dim4 = hidden_size >> 2;
        const int group_size4 = group_size >> 2;
        const int total       = n_tokens * hidden_dim4;
        hipLaunchKernelGGL(k_dflash_conv2_vec4, dim3((total + 255) / 256), dim3(256), 0, st,
            reinterpret_cast<const float4*>(x), dynamic,
            reinterpret_cast<const float4*>(base),
            reinterpret_cast<const float4*>(residual_opt),
            reinterpret_cast<float4*>(out),
            hidden_dim4, group_size4, n_groups, block_size, n_tokens, side);
    } else {
        const int total = n_tokens * hidden_size;
        hipLaunchKernelGGL(k_dflash_conv2_scalar, dim3((total + 255) / 256), dim3(256), 0, st,
            x, dynamic, base, residual_opt, out,
            hidden_size, group_size, n_groups, block_size, n_tokens, side);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_qk_rope_and_cache(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* pos_4d,
    float* q_out,
    float* k_out,
    void* k_ring,
    void* v_ring,
    int kv_is_f16,
    int n_tokens,
    int base_pos,
    int ring_write_pos,
    int ring_cap,
    float rope_theta,
    float eps,
    qwen4_stream_t stream
) {
    if (n_tokens == 0) return 0;
    const bool has_q    = (q_in != nullptr);
    const bool has_ring = (k_ring != nullptr || v_ring != nullptr);
    if (n_tokens < 0 || !k_in || !k_norm_w || rope_theta <= 0.0f) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (has_q && (!q_out || !q_norm_w)) return static_cast<int>(hipErrorInvalidValue);
    if (has_ring && (!k_ring || !v_ring || !v_in || ring_cap <= 0 || ring_write_pos < 0)) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    int t_start = 0;
    if (!has_q && k_out == nullptr && has_ring && n_tokens > ring_cap) {
        t_start = n_tokens - ring_cap;
    }
    const int n_active = n_tokens - t_start;
    const int grid_h   = has_q ? (DF_Q_HEADS + DF_KV_HEADS) : DF_KV_HEADS;
    hipStream_t st     = reinterpret_cast<hipStream_t>(stream);

    if (kv_is_f16) {
        hipLaunchKernelGGL((k_dflash_qk_rope_and_cache<true>),
            dim3(n_active, grid_h), dim3(DF_HEAD_DIM), 0, st,
            q_in, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_out, k_out, k_ring, v_ring,
            t_start, n_active, base_pos, nullptr, ring_write_pos, ring_cap, rope_theta, eps, has_q);
    } else {
        hipLaunchKernelGGL((k_dflash_qk_rope_and_cache<false>),
            dim3(n_active, grid_h), dim3(DF_HEAD_DIM), 0, st,
            q_in, k_in, v_in, q_norm_w, k_norm_w, pos_4d, q_out, k_out, k_ring, v_ring,
            t_start, n_active, base_pos, nullptr, ring_write_pos, ring_cap, rope_theta, eps, has_q);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_swa_attn(
    const float* q_rot,
    const void* k_ring,
    const void* v_ring,
    const float* k_noise,
    const float* v_noise,
    float* attn_out,
    void* workspace,
    size_t workspace_bytes,
    int kv_is_f16,
    int swa_len,
    int M,
    qwen4_stream_t stream
) {
    if (M <= 0 || M > DF_MAX_M || swa_len < 0 || swa_len > QWEN4_DFLASH_SWA_WINDOW ||
        !q_rot || !k_noise || !v_noise || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (swa_len > 0 && (!k_ring || !v_ring)) return static_cast<int>(hipErrorInvalidValue);

    hipStream_t st     = reinterpret_cast<hipStream_t>(stream);
    const int total_kv = swa_len + M;
    int n_splits = 1;
    const size_t req_ws = qwen4_dflash_swa_workspace_bytes(M, DF_Q_HEADS, DF_HEAD_DIM);
    if (workspace != nullptr && workspace_bytes >= req_ws && total_kv > 128) {
        n_splits = min(DF_MAX_SPLITS, max(1, (total_kv + 127) / 128));
    }

    if (n_splits <= 1) {
        if (kv_is_f16) {
            hipLaunchKernelGGL((k_dflash_swa_attn_wmma<true, false>),
                dim3(DF_KV_HEADS, 1), dim3(64), 0, st,
                q_rot, k_ring, v_ring, k_noise, v_noise, attn_out, nullptr, nullptr,
                swa_len, nullptr, M, total_kv, 1);
        } else {
            hipLaunchKernelGGL((k_dflash_swa_attn_wmma<false, false>),
                dim3(DF_KV_HEADS, 1), dim3(64), 0, st,
                q_rot, k_ring, v_ring, k_noise, v_noise, attn_out, nullptr, nullptr,
                swa_len, nullptr, M, total_kv, 1);
        }
        return static_cast<int>(hipGetLastError());
    }

    const int kv_per_split  = (((total_kv + n_splits - 1) / n_splits) + 31) & ~31;
    const int actual_splits = (total_kv + kv_per_split - 1) / kv_per_split;
    const size_t part_o_bytes = align_up_256(size_t(actual_splits) * M * DF_Q_HEADS * DF_HEAD_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace) + part_o_bytes);

    if (kv_is_f16) {
        hipLaunchKernelGGL((k_dflash_swa_attn_wmma<true, true>),
            dim3(DF_KV_HEADS, actual_splits), dim3(64), 0, st,
            q_rot, k_ring, v_ring, k_noise, v_noise, nullptr, part_o, part_ml,
            swa_len, nullptr, M, kv_per_split, actual_splits);
    } else {
        hipLaunchKernelGGL((k_dflash_swa_attn_wmma<false, true>),
            dim3(DF_KV_HEADS, actual_splits), dim3(64), 0, st,
            q_rot, k_ring, v_ring, k_noise, v_noise, nullptr, part_o, part_ml,
            swa_len, nullptr, M, kv_per_split, actual_splits);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(k_dflash_swa_splitk_reduce,
        dim3(DF_Q_HEADS, M), dim3(DF_HEAD_DIM), 0, st,
        part_o, part_ml, attn_out, M, actual_splits);
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_lm_head_top16(
    const void* w_output,
    int weight_type,
    const float* x,
    uint32_t* out_top16_ids,
    float* out_top16_vals,
    void* workspace,
    int M,
    int V,
    int K,
    qwen4_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || V < SEL_TOPK || K <= 0 || !w_output || !x || !out_top16_ids || !out_top16_vals || !workspace) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t row_stride = df_row_bytes(weight_type, K);
    if (row_stride == 0) return static_cast<int>(hipErrorInvalidValue);

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    auto* parts    = static_cast<Top16Pair*>(workspace);

    switch (weight_type) {
        case QWEN4_TYPE_Q8_0: return launch_lm_head_top16_typed<QWEN4_TYPE_Q8_0>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_Q6_K: return launch_lm_head_top16_typed<QWEN4_TYPE_Q6_K>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_Q5_K: return launch_lm_head_top16_typed<QWEN4_TYPE_Q5_K>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_Q4_K: return launch_lm_head_top16_typed<QWEN4_TYPE_Q4_K>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_Q4_0: return launch_lm_head_top16_typed<QWEN4_TYPE_Q4_0>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_Q5_0: return launch_lm_head_top16_typed<QWEN4_TYPE_Q5_0>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_Q5_1: return launch_lm_head_top16_typed<QWEN4_TYPE_Q5_1>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_BF16:           return launch_lm_head_top16_typed<QWEN4_TYPE_BF16>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_F16:            return launch_lm_head_top16_typed<QWEN4_TYPE_F16>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_F32:            return launch_lm_head_top16_typed<QWEN4_TYPE_F32>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_ABYSS_Q4_G32:   return launch_lm_head_top16_typed<QWEN4_TYPE_ABYSS_Q4_G32>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_ABYSS_Q5_G32:   return launch_lm_head_top16_typed<QWEN4_TYPE_ABYSS_Q5_G32>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_ABYSS_Q4_128Z6: return launch_lm_head_top16_typed<QWEN4_TYPE_ABYSS_Q4_128Z6>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        case QWEN4_TYPE_ABYSS_Q5_128Z6: return launch_lm_head_top16_typed<QWEN4_TYPE_ABYSS_Q5_128Z6>(w_output, x, out_top16_ids, out_top16_vals, parts, M, V, K, row_stride, st);
        default:                        return static_cast<int>(hipErrorInvalidValue);
    }
}

int qwen4_dflash_selector_transitions(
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
    qwen4_stream_t stream
) {
    if (n_draft == 0) return 0;
    if (n_draft < 0 || vocab_size <= 0 || !gate || !top16_ids || !top16_vals ||
        !selector_pred || !selector_succ || !transitions_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t pred_rb = df_row_bytes(pred_type, SEL_RANK);
    const size_t succ_rb = df_row_bytes(succ_type, SEL_RANK);
    if (pred_rb == 0 || succ_rb == 0) return static_cast<int>(hipErrorInvalidValue);

    hipLaunchKernelGGL(k_dflash_selector_transitions_multi,
        dim3(n_draft), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        gate, top16_ids, top16_vals,
        static_cast<const uint8_t*>(selector_pred), pred_type, pred_rb,
        static_cast<const uint8_t*>(selector_succ), succ_type, succ_rb,
        anchor_token, nullptr, transitions_out, vocab_size, gate_has_row0);
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_qk_rope_and_cache_graph(
    const float* q_in,
    const float* k_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* k_out,
    int kv_is_f16,
    int n_tokens,
    const int32_t* d_base_pos,
    float rope_theta,
    float eps,
    qwen4_stream_t stream
) {
    if (n_tokens <= 0 || !q_in || !k_in || !q_norm_w || !k_norm_w || !q_out || !k_out ||
        !d_base_pos || rope_theta <= 0.0f) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int grid_h = DF_Q_HEADS + DF_KV_HEADS;
    hipStream_t st   = reinterpret_cast<hipStream_t>(stream);
    if (kv_is_f16) {
        hipLaunchKernelGGL((k_dflash_qk_rope_and_cache<true>),
            dim3(n_tokens, grid_h), dim3(DF_HEAD_DIM), 0, st,
            q_in, k_in, nullptr, q_norm_w, k_norm_w, nullptr, q_out, k_out, nullptr, nullptr,
            0, n_tokens, 0, d_base_pos, 0, QWEN4_DFLASH_SWA_WINDOW, rope_theta, eps, true);
    } else {
        hipLaunchKernelGGL((k_dflash_qk_rope_and_cache<false>),
            dim3(n_tokens, grid_h), dim3(DF_HEAD_DIM), 0, st,
            q_in, k_in, nullptr, q_norm_w, k_norm_w, nullptr, q_out, k_out, nullptr, nullptr,
            0, n_tokens, 0, d_base_pos, 0, QWEN4_DFLASH_SWA_WINDOW, rope_theta, eps, true);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_swa_attn_graph(
    const float* q_rot,
    const void* k_ring,
    const void* v_ring,
    const float* k_noise,
    const float* v_noise,
    float* attn_out,
    void* workspace,
    size_t workspace_bytes,
    int kv_is_f16,
    const int32_t* d_swa_len,
    int M,
    int fixed_n_splits,
    qwen4_stream_t stream
) {
    if (M <= 0 || M > DF_MAX_M || fixed_n_splits <= 0 || fixed_n_splits > DF_MAX_SPLITS ||
        !q_rot || !k_ring || !v_ring || !k_noise || !v_noise || !attn_out || !d_swa_len) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (fixed_n_splits == 1) {
        if (kv_is_f16) {
            hipLaunchKernelGGL((k_dflash_swa_attn_wmma<true, false>),
                dim3(DF_KV_HEADS, 1), dim3(64), 0, st,
                q_rot, k_ring, v_ring, k_noise, v_noise, attn_out, nullptr, nullptr,
                0, d_swa_len, M, 0, 1);
        } else {
            hipLaunchKernelGGL((k_dflash_swa_attn_wmma<false, false>),
                dim3(DF_KV_HEADS, 1), dim3(64), 0, st,
                q_rot, k_ring, v_ring, k_noise, v_noise, attn_out, nullptr, nullptr,
                0, d_swa_len, M, 0, 1);
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t req_ws = qwen4_dflash_swa_workspace_bytes(M, DF_Q_HEADS, DF_HEAD_DIM);
    if (!workspace || workspace_bytes < req_ws) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t part_o_bytes = align_up_256(size_t(fixed_n_splits) * M * DF_Q_HEADS * DF_HEAD_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace) + part_o_bytes);

    if (kv_is_f16) {
        hipLaunchKernelGGL((k_dflash_swa_attn_wmma<true, true>),
            dim3(DF_KV_HEADS, fixed_n_splits), dim3(64), 0, st,
            q_rot, k_ring, v_ring, k_noise, v_noise, nullptr, part_o, part_ml,
            0, d_swa_len, M, 0, fixed_n_splits);
    } else {
        hipLaunchKernelGGL((k_dflash_swa_attn_wmma<false, true>),
            dim3(DF_KV_HEADS, fixed_n_splits), dim3(64), 0, st,
            q_rot, k_ring, v_ring, k_noise, v_noise, nullptr, part_o, part_ml,
            0, d_swa_len, M, 0, fixed_n_splits);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(k_dflash_swa_splitk_reduce,
        dim3(DF_Q_HEADS, M), dim3(DF_HEAD_DIM), 0, st,
        part_o, part_ml, attn_out, M, fixed_n_splits);
    return static_cast<int>(hipGetLastError());
}

int qwen4_dflash_selector_transitions_graph(
    const float* gate,
    const uint32_t* top16_ids,
    const float* top16_vals,
    const void* selector_pred,
    int pred_type,
    const void* selector_succ,
    int succ_type,
    const uint32_t* d_anchor_token,
    float* transitions_out,
    int n_draft,
    int vocab_size,
    int gate_has_row0,
    qwen4_stream_t stream
) {
    if (n_draft == 0) return 0;
    if (n_draft < 0 || vocab_size <= 0 || !gate || !top16_ids || !top16_vals ||
        !selector_pred || !selector_succ || !transitions_out || !d_anchor_token) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t pred_rb = df_row_bytes(pred_type, SEL_RANK);
    const size_t succ_rb = df_row_bytes(succ_type, SEL_RANK);
    if (pred_rb == 0 || succ_rb == 0) return static_cast<int>(hipErrorInvalidValue);

    hipLaunchKernelGGL(k_dflash_selector_transitions_multi,
        dim3(n_draft), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        gate, top16_ids, top16_vals,
        static_cast<const uint8_t*>(selector_pred), pred_type, pred_rb,
        static_cast<const uint8_t*>(selector_succ), succ_type, succ_rb,
        0u, d_anchor_token, transitions_out, vocab_size, gate_has_row0);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
