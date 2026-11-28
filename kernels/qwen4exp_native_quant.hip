#include "qwen4exp_native_quant.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int WAVE_SIZE         = 32;
constexpr int LM_PERSISTENT_WGS = 160; // 4 WGs/CU x 40 CUs on gfx1151

static_assert(sizeof(qwen4_block_abyss_q4_g32_t) == 20, "ABYSS_Q4_G32 must be 20 bytes");
static_assert(sizeof(qwen4_block_abyss_q5_g32_t) == 24, "ABYSS_Q5_G32 must be 24 bytes");
static_assert(sizeof(qwen4_block_abyss_q4_128z6_t) == 72, "ABYSS_Q4_128Z6 must be 72 bytes");
static_assert(sizeof(qwen4_block_abyss_q5_128z6_t) == 88, "ABYSS_Q5_128Z6 must be 88 bytes");
static_assert(sizeof(qwen4_block_q8_1_t) == 40, "Q8_1 block must be 40 bytes");

using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));
using Half2  = _Float16 __attribute__((ext_vector_type(2)));

struct alignas(8) ArgmaxPair {
    float    val;
    uint32_t id;
};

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

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, WAVE_SIZE);
    }
    return v;
}

__device__ __forceinline__ float halfwave16_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 16);
    }
    return v;
}

__device__ __forceinline__ float quarterwave8_sum(float v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 8);
    }
    return v;
}

__device__ __forceinline__ float q4_sum(float v) {
    v += __shfl_xor(v, 2, 4);
    v += __shfl_xor(v, 1, 4);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, WAVE_SIZE));
    }
    return v;
}

__device__ __forceinline__ float wave32_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor(v, off, WAVE_SIZE));
    }
    return v;
}

// Hardware RDNA3.5 (gfx1151) v_dot4_i32_iu8 (4x int8 MAC -> int32 in 1 VALU!)
// Since Q4 q in [0..15] and Q5 q in [0..31] have bit 7 == 0, signed/unsigned int8 match identically.
__device__ __forceinline__ int32_t dot4_i8(uint32_t w_u4, uint32_t x_i4, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w_u4), true, static_cast<int32_t>(x_i4), acc, false);
}

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

// ============================================================================
// Core Per-Lane Weight Unpackers (ALL 4 Native Types: 102, 103, 104, 105)
//   - load_native_kb_w8<QTYPE>(row_ptr, kb, j): 32-elem sub-block kb, word j=0..3
//   - load_native_lane_w8<QTYPE>(row_ptr, tile, K, lane): 256-elem Wave32 tile
//   - load_native_hw16_w8<QTYPE>(row_ptr, step128, K, lane16): 128-elem Half-Wave16 tile
// ============================================================================
struct NativeLaneW8 {
    uint32_t q_lo;
    uint32_t q_hi;
    float    d;
    float    m;
};

template <int QTYPE>
__device__ __forceinline__ NativeLaneW8 load_native_kb_w8(
    const uint8_t* __restrict__ row_ptr,
    int kb,
    int j
) {
    NativeLaneW8 w;
    if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(row_ptr) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const uint32_t qs = blk->qs[j];
        w.d    = fp16_to_f32(uint16_t(dm));
        w.m    = fp16_to_f32(uint16_t(dm >> 16));
        w.q_lo = qs & 0x0F0F0F0Fu;
        w.q_hi = (qs >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(row_ptr) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const uint32_t qh = blk->qh;
        const uint32_t qs = blk->qs[j];
        w.d    = fp16_to_f32(uint16_t(dm));
        w.m    = fp16_to_f32(uint16_t(dm >> 16));
        w.q_lo = (qs & 0x0F0F0F0Fu)        | ((qh << (4 - j)) & 0x10101010u);
        w.q_hi = ((qs >> 4) & 0x0F0F0F0Fu) | ((qh >> j)       & 0x10101010u);
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(row_ptr) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const uint16_t dsup_h = static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u));
        const float d_sup = fp16_to_f32(dsup_h);
        const float d = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float m = -d * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
        const uint32_t qs = blk->qs[sb * 4 + j];
        w.d    = d;
        w.m    = m;
        w.q_lo = qs & 0x0F0F0F0Fu;
        w.q_hi = (qs >> 4) & 0x0F0F0F0Fu;
    } else { // QWEN4_TYPE_ABYSS_Q5_128Z6
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(row_ptr) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const uint16_t dsup_h = static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u));
        const float d_sup = fp16_to_f32(dsup_h);
        const float d = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float m = -d * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
        const uint32_t qh = blk->qh[sb];
        const uint32_t qs = blk->qs[sb * 4 + j];
        w.d    = d;
        w.m    = m;
        w.q_lo = (qs & 0x0F0F0F0Fu)        | ((qh << (4 - j)) & 0x10101010u);
        w.q_hi = ((qs >> 4) & 0x0F0F0F0Fu) | ((qh >> j)       & 0x10101010u);
    }
    return w;
}

template <int QTYPE>
__device__ __forceinline__ NativeLaneW8 load_native_lane_w8(
    const uint8_t* __restrict__ row_ptr,
    int tile,
    int K,
    int lane
) {
    const int kb = tile * 8 + (lane >> 2);
    if (kb * 32 >= K) return { 0u, 0u, 0.0f, 0.0f };
    return load_native_kb_w8<QTYPE>(row_ptr, kb, lane & 3);
}

template <int QTYPE>
__device__ __forceinline__ NativeLaneW8 load_native_hw16_w8(
    const uint8_t* __restrict__ row_ptr,
    int step128,
    int K,
    int lane16
) {
    const int kb = step128 * 4 + (lane16 >> 2);
    if (kb * 32 >= K) return { 0u, 0u, 0.0f, 0.0f };
    return load_native_kb_w8<QTYPE>(row_ptr, kb, lane16 & 3);
}

// ============================================================================
// Sub32 (1 lane = full 32-elem sub-block, uint4 qs -> 8 chained sudot4s!)
// Cuts FP32 scale/cvt ops 4x, removes j==0 branch, keeps VGPRs <= 50 @ M=8!
// ============================================================================
struct NativeSub32W {
    uint4 qlo;
    uint4 qhi;
    float d;
    float m;
};

template <int QTYPE>
__device__ __forceinline__ NativeSub32W load_native_sub32(
    const uint8_t* __restrict__ row_ptr,
    int kb
) {
    NativeSub32W w;
    if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(row_ptr) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        w.d = fp16_to_f32(uint16_t(dm));
        w.m = fp16_to_f32(uint16_t(dm >> 16));
        const uint32_t q0 = blk->qs[0], q1 = blk->qs[1], q2 = blk->qs[2], q3 = blk->qs[3];
        w.qlo = make_uint4(q0 & 0x0F0F0F0Fu, q1 & 0x0F0F0F0Fu, q2 & 0x0F0F0F0Fu, q3 & 0x0F0F0F0Fu);
        w.qhi = make_uint4((q0 >> 4) & 0x0F0F0F0Fu, (q1 >> 4) & 0x0F0F0F0Fu, (q2 >> 4) & 0x0F0F0F0Fu, (q3 >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(row_ptr) + kb;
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
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(row_ptr) + (kb >> 2);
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
    } else { // QWEN4_TYPE_ABYSS_Q5_128Z6
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(row_ptr) + (kb >> 2);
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
    }
    return w;
}

__device__ __forceinline__ float dot_native_sub32(
    const NativeSub32W& w,
    uint4 xlo,
    uint4 xhi,
    float2 xds,
    float acc
) {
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

__device__ __forceinline__ float dot_native_sub32_f32(
    const NativeSub32W& w,
    const float* __restrict__ xf,
    float acc
) {
    const uint32_t ql[4] = { w.qlo.x, w.qlo.y, w.qlo.z, w.qlo.w };
    const uint32_t qh[4] = { w.qhi.x, w.qhi.y, w.qhi.z, w.qhi.w };
    float dot = 0.0f;
    float sx  = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 x0 = *reinterpret_cast<const float4*>(xf + j * 4);
        const float4 x1 = *reinterpret_cast<const float4*>(xf + 16 + j * 4);
        sx += (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
        const uint32_t a = ql[j];
        const uint32_t b = qh[j];
        dot = fmaf(float((a >>  0) & 0x1Fu), x0.x,
              fmaf(float((a >>  8) & 0x1Fu), x0.y,
              fmaf(float((a >> 16) & 0x1Fu), x0.z,
              fmaf(float((a >> 24) & 0x1Fu), x0.w, dot))));
        dot = fmaf(float((b >>  0) & 0x1Fu), x1.x,
              fmaf(float((b >>  8) & 0x1Fu), x1.y,
              fmaf(float((b >> 16) & 0x1Fu), x1.z,
              fmaf(float((b >> 24) & 0x1Fu), x1.w, dot))));
    }
    return fmaf(w.d, dot, fmaf(w.m, sx, acc));
}

template <int N_BLKS>
__device__ __forceinline__ void quantize_tile_sub32_wave32(
    const float* __restrict__ x_row,
    int kb_base,
    int K,
    int lane,
    uint4* s_xlo_tok,
    uint4* s_xhi_tok,
    float2* s_xds_tok
) {
    #pragma unroll
    for (int b_loc = 0; b_loc < N_BLKS; ++b_loc) {
        const int gk = (kb_base + b_loc) * 32 + lane;
        const float xv = (gk < K) ? x_row[gk] : 0.0f;
        const float amax = wave32_max(fabsf(xv));
        const float dx   = amax * (1.0f / 127.0f);
        const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(xv * invd))));
        const float sx   = dx * wave32_sum(static_cast<float>(qi));
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
        const uint32_t b1 = __shfl_down(b0, 1, WAVE_SIZE);
        const uint32_t b2 = __shfl_down(b0, 2, WAVE_SIZE);
        const uint32_t b3 = __shfl_down(b0, 3, WAVE_SIZE);
        const uint32_t w_lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t w_hi = __shfl_down(w_lo, 16, WAVE_SIZE);
        if ((lane & 3) == 0 && lane < 16) {
            reinterpret_cast<uint32_t*>(&s_xlo_tok[b_loc])[lane >> 2] = w_lo;
            reinterpret_cast<uint32_t*>(&s_xhi_tok[b_loc])[lane >> 2] = w_hi;
        }
        if (lane == 0) {
            s_xds_tok[b_loc] = make_float2(dx, sx);
        }
    }
}

// ============================================================================
// 1. GPU Weight Quantizers / Dequantizers & Q8_1 Activation Quantizer
// ============================================================================

// 1A. ABYSS_Q4_G32 (102) & ABYSS_Q5_G32 (103) — preserved bit-identical to Phase 2!
template <int QTYPE>
__global__ __launch_bounds__(256)
void k_native_quantize_weights_g32(
    const float* __restrict__ src_f32,
    uint8_t* __restrict__ dst_raw,
    int N,
    int K
) {
    const int n_blks_row = K >> 5;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t blk_idx = size_t(blockIdx.x) * 8 + wave;
    const size_t total_blks = size_t(N) * n_blks_row;
    if (blk_idx >= total_blks) return;

    const float v = src_f32[blk_idx * 32 + lane];
    const float vmin = wave32_min(v);
    const float vmax = wave32_max(v);

    constexpr float QMAX = (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) ? 15.0f : 31.0f;
    constexpr int   IMAX = (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) ? 15 : 31;

    const uint16_t m_h = f32_to_fp16(vmin);
    const float    m_f = fp16_to_f32(m_h);
    const float  range = vmax - m_f;
    const uint16_t d_h = f32_to_fp16(range > 0.0f ? (range / QMAX) : 0.0f);
    const float    d_f = fp16_to_f32(d_h);
    const float   invd = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;

    const uint32_t q = static_cast<uint32_t>(max(0, min(IMAX, static_cast<int>(rintf((v - m_f) * invd)))));
    const uint32_t q_lo_nib = q & 0xFu;

    const uint32_t q_hi_nib = __shfl_down(q_lo_nib, 16, WAVE_SIZE);
    const uint32_t byte_val = q_lo_nib | (q_hi_nib << 4);
    const uint32_t b1 = __shfl_down(byte_val, 1, WAVE_SIZE);
    const uint32_t b2 = __shfl_down(byte_val, 2, WAVE_SIZE);
    const uint32_t b3 = __shfl_down(byte_val, 3, WAVE_SIZE);
    const uint32_t qs_word = byte_val | (b1 << 8) | (b2 << 16) | (b3 << 24);

    if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        auto* blk = reinterpret_cast<qwen4_block_abyss_q4_g32_t*>(dst_raw) + blk_idx;
        if (lane == 0) { blk->d = d_h; blk->m = m_h; }
        if ((lane & 3) == 0 && lane < 16) blk->qs[lane >> 2] = qs_word;
    } else {
        const int j = (lane & 15) >> 2;
        const int b = lane & 3;
        const int is_hi = lane >> 4;
        const int bit_pos = 8 * b + is_hi * 4 + j;
        uint32_t qh_contrib = ((q >> 4) & 1u) << bit_pos;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qh_contrib |= __shfl_xor(qh_contrib, off, WAVE_SIZE);
        auto* blk = reinterpret_cast<qwen4_block_abyss_q5_g32_t*>(dst_raw) + blk_idx;
        if (lane == 0) { blk->d = d_h; blk->m = m_h; blk->qh = qh_contrib; }
        if ((lane & 3) == 0 && lane < 16) blk->qs[lane >> 2] = qs_word;
    }
}

// 1B. ABYSS_Q4_128Z6 (104) & ABYSS_Q5_128Z6 (105) — MSE + Closed-Form LS Scale Refit!
//     block(256) = 8 waves = 2 blocks of 128 weights (4 sub-blocks of 32 per block).
template <int QTYPE>
__global__ __launch_bounds__(256)
void k_native_quantize_weights_128z6(
    const float* __restrict__ src_f32,
    uint8_t* __restrict__ dst_raw,
    int N,
    int K
) {
    constexpr bool  IS_Q5 = (QTYPE == QWEN4_TYPE_ABYSS_Q5_128Z6);
    constexpr float NLEV  = IS_Q5 ? 31.0f : 15.0f;
    constexpr int   ILEV  = IS_Q5 ? 31 : 15;
    constexpr float ZDIV  = IS_Q5 ? 2.0f : 4.0f;

    const int wave = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    const int grp  = wave >> 2;         // 0..1 (which 128-elem block in WG)
    const int sb   = wave & 3;          // 0..3 (which 32-elem sub-block)

    const size_t total_blks = size_t(N) * (K >> 7);
    const size_t blk_idx    = size_t(blockIdx.x) * 2 + grp;
    const bool   valid      = (blk_idx < total_blks);

    __shared__ float    s_dsub[2][4];
    __shared__ float    s_msub[2][4];
    __shared__ uint32_t s_dq[2][4];
    __shared__ uint32_t s_zq[2][4];

    const float v = valid ? src_f32[(blk_idx * 4 + sb) * 32 + lane] : 0.0f;
    const float xmin = wave32_min(v);
    const float xmax = wave32_max(v);
    const float mid  = 0.5f * (xmin + xmax);
    const float half = 0.5f * (xmax - xmin);
    const float xm   = wave32_sum(v) * (1.0f / 32.0f);
    const float vx   = v - xm;

    float best_err = FLT_MAX;
    float best_d   = 0.0f;
    float best_m   = 0.0f;

    const float shrinks[4] = { 1.00f, 0.92f, 0.84f, 0.76f };
    #pragma unroll
    for (int si = 0; si < 4; ++si) {
        const float lo   = mid - half * shrinks[si];
        const float hi   = mid + half * shrinks[si];
        const float d0   = (hi - lo) * (1.0f / NLEV);
        const float inv0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
        const float qf   = fminf(NLEV, fmaxf(0.0f, rintf((v - lo) * inv0)));
        const float qm   = wave32_sum(qf) * (1.0f / 32.0f);
        const float dq   = qf - qm;
        const float den  = wave32_sum(dq * dq);
        const float num  = wave32_sum(dq * vx);
        const float d_ls = (den > 1e-12f) ? fmaxf(num / den, 0.0f) : 0.0f;
        const float m_ls = fminf(xm - d_ls * qm, 0.0f);
        const float diff = fmaf(qf, d_ls, m_ls) - v;
        const float err  = wave32_sum(diff * diff);
        if (err < best_err) {
            best_err = err;
            best_d   = d_ls;
            best_m   = m_ls;
        }
    }

    if (lane == 0) {
        s_dsub[grp][sb] = best_d;
        s_msub[grp][sb] = best_m;
    }
    __syncthreads();

    const float d_max   = fmaxf(fmaxf(s_dsub[grp][0], s_dsub[grp][1]),
                                fmaxf(s_dsub[grp][2], s_dsub[grp][3]));
    const uint16_t d_sup_h = f32_to_fp16(d_max * (1.0f / 63.0f));
    const float    d_sup   = fp16_to_f32(d_sup_h);

    const float d_sub = s_dsub[grp][sb];
    const float m_sub = s_msub[grp][sb];
    const uint32_t dq_u = static_cast<uint32_t>(max(0, min(63, static_cast<int>(
        rintf(d_sup > 0.0f ? (d_sub / d_sup) : 0.0f)))));
    const float d_q = d_sup * static_cast<float>(dq_u);
    const uint32_t zq_u = static_cast<uint32_t>(max(0, min(63, static_cast<int>(
        rintf(d_q > 0.0f ? ((-m_sub / d_q) * ZDIV) : 0.0f)))));
    const float m_q  = -d_q * (static_cast<float>(zq_u) * (1.0f / ZDIV));
    const float invd = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;

    const uint32_t q = static_cast<uint32_t>(max(0, min(ILEV, static_cast<int>(rintf((v - m_q) * invd)))));
    const uint32_t q_lo_nib = q & 0xFu;
    const uint32_t q_hi_nib = __shfl_down(q_lo_nib, 16, WAVE_SIZE);
    const uint32_t byte_val = q_lo_nib | (q_hi_nib << 4);
    const uint32_t b1 = __shfl_down(byte_val, 1, WAVE_SIZE);
    const uint32_t b2 = __shfl_down(byte_val, 2, WAVE_SIZE);
    const uint32_t b3 = __shfl_down(byte_val, 3, WAVE_SIZE);
    const uint32_t qs_word = byte_val | (b1 << 8) | (b2 << 16) | (b3 << 24);

    if (lane == 0) {
        s_dq[grp][sb] = dq_u;
        s_zq[grp][sb] = zq_u;
    }

    if constexpr (!IS_Q5) {
        if (valid && (lane & 3) == 0 && lane < 16) {
            auto* blk = reinterpret_cast<qwen4_block_abyss_q4_128z6_t*>(dst_raw) + blk_idx;
            blk->qs[sb * 4 + (lane >> 2)] = qs_word;
        }
    } else {
        const int j = (lane & 15) >> 2;
        const int b = lane & 3;
        const int is_hi = lane >> 4;
        const int bit_pos = 8 * b + is_hi * 4 + j;
        uint32_t qh_contrib = ((q >> 4) & 1u) << bit_pos;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qh_contrib |= __shfl_xor(qh_contrib, off, WAVE_SIZE);
        if (valid) {
            auto* blk = reinterpret_cast<qwen4_block_abyss_q5_128z6_t*>(dst_raw) + blk_idx;
            if (lane == 0) blk->qh[sb] = qh_contrib;
            if ((lane & 3) == 0 && lane < 16) blk->qs[sb * 4 + (lane >> 2)] = qs_word;
        }
    }
    __syncthreads();

    if (valid && sb == 0 && lane == 0) {
        const uint32_t meta0 = (s_dq[grp][0]) | (s_dq[grp][1] << 6) | (s_dq[grp][2] << 12) | (s_dq[grp][3] << 18)
                             | (static_cast<uint32_t>(d_sup_h & 0xFFu) << 24);
        const uint32_t meta1 = (s_zq[grp][0]) | (s_zq[grp][1] << 6) | (s_zq[grp][2] << 12) | (s_zq[grp][3] << 18)
                             | (static_cast<uint32_t>(d_sup_h & 0xFF00u) << 16);
        if constexpr (!IS_Q5) {
            auto* blk = reinterpret_cast<qwen4_block_abyss_q4_128z6_t*>(dst_raw) + blk_idx;
            blk->meta0 = meta0;
            blk->meta1 = meta1;
        } else {
            auto* blk = reinterpret_cast<qwen4_block_abyss_q5_128z6_t*>(dst_raw) + blk_idx;
            blk->meta0 = meta0;
            blk->meta1 = meta1;
        }
    }
}

template <int QTYPE>
__global__ __launch_bounds__(256)
void k_native_dequantize_weights(
    const uint8_t* __restrict__ src_raw,
    float* __restrict__ dst_f32,
    int N,
    int K
) {
    const int n_sub_row = K >> 5;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t sub_idx = size_t(blockIdx.x) * 8 + wave;
    const size_t total_subs = size_t(N) * n_sub_row;
    if (sub_idx >= total_subs) return;

    const int j     = (lane & 15) >> 2;
    const int b     = lane & 3;
    const int is_hi = lane >> 4;
    float val = 0.0f;

    if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(src_raw) + sub_idx;
        const float d = fp16_to_f32(blk->d);
        const float m = fp16_to_f32(blk->m);
        const uint32_t q4 = (blk->qs[j] >> (8 * b + is_hi * 4)) & 0xFu;
        val = fmaf(d, float(q4), m);
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(src_raw) + sub_idx;
        const float d = fp16_to_f32(blk->d);
        const float m = fp16_to_f32(blk->m);
        const uint32_t ql = (blk->qs[j] >> (8 * b + is_hi * 4)) & 0xFu;
        const uint32_t hb = (blk->qh >> (8 * b + is_hi * 4 + j)) & 1u;
        val = fmaf(d, float(ql | (hb << 4)), m);
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(src_raw) + (sub_idx >> 2);
        const int sb = static_cast<int>(sub_idx & 3);
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float d = d_sup * float((meta.x >> (sb * 6)) & 0x3Fu);
        const float m = -d * (float((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
        const uint32_t q4 = (blk->qs[sb * 4 + j] >> (8 * b + is_hi * 4)) & 0xFu;
        val = fmaf(d, float(q4), m);
    } else { // QWEN4_TYPE_ABYSS_Q5_128Z6
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(src_raw) + (sub_idx >> 2);
        const int sb = static_cast<int>(sub_idx & 3);
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float d = d_sup * float((meta.x >> (sb * 6)) & 0x3Fu);
        const float m = -d * (float((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
        const uint32_t ql = (blk->qs[sb * 4 + j] >> (8 * b + is_hi * 4)) & 0xFu;
        const uint32_t hb = (blk->qh[sb] >> (8 * b + is_hi * 4 + j)) & 1u;
        val = fmaf(d, float(ql | (hb << 4)), m);
    }
    dst_f32[sub_idx * 32 + lane] = val;
}

__global__ __launch_bounds__(256)
void k_native_quantize_x_q8_1(
    const float* __restrict__ x_f32,
    qwen4_block_q8_1_t* __restrict__ x_q8_1,
    int M,
    int K
) {
    const int n_blks_row = K >> 5;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t blk_idx = size_t(blockIdx.x) * 8 + wave;
    const size_t total_blks = size_t(M) * n_blks_row;
    if (blk_idx >= total_blks) return;

    const float xv   = x_f32[blk_idx * 32 + lane];
    const float amax = wave32_max(fabsf(xv));
    const float dx   = amax * (1.0f / 127.0f);
    const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t qv = max(-127, min(127, static_cast<int32_t>(rintf(xv * invd))));
    const float sx   = dx * wave32_sum(static_cast<float>(qv));
    const int8_t qi  = static_cast<int8_t>(qv);

    qwen4_block_q8_1_t& dst = x_q8_1[blk_idx];
    if (lane == 0) {
        dst.d = dx;
        dst.s = sx;
    }
    dst.qs[lane] = qi;
}

// ============================================================================
// 2A-0. Zero-LDS, Zero-Barrier M=1 Decode GEMV (RPW rows/wave)
//       RPW=4 for G32 (223.7 GB/s), RPW=2 for 128Z6 (230.5 / 221.5 GB/s!)
// ============================================================================
template <int QTYPE, bool PREQUANT, int RPW>
__global__ __launch_bounds__(256)
void k_native_decode_m1_zero_lds(
    const uint8_t* __restrict__ w_raw,
    const void* __restrict__ x_any,
    float* __restrict__ out,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int wave  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int b_loc = lane >> 2;
    const int j     = lane & 3;
    const int row0  = (blockIdx.x * 8 + wave) * RPW;
    if (row0 >= N) return;

    float sum[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) sum[r] = 0.0f;
    const int n_tiles = (K + 255) >> 8;

    if constexpr (PREQUANT) {
        const auto* xq_all = static_cast<const qwen4_block_q8_1_t*>(x_any);
        for (int tile = 0; tile < n_tiles; ++tile) {
            const int kb = tile * 8 + b_loc;
            uint32_t xlo = 0u, xhi = 0u;
            float dx = 0.0f, sx = 0.0f;
            if (kb * 32 < K) {
                const qwen4_block_q8_1_t& xb = xq_all[kb];
                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(xb.qs);
                xlo = q32[j];
                xhi = q32[4 + j];
                dx  = xb.d;
                sx  = xb.s;
            }
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int gr = row0 + r;
                if (gr < N) {
                    const NativeLaneW8 lw = load_native_lane_w8<QTYPE>(w_raw + size_t(gr) * row_stride_bytes, tile, K, lane);
                    int32_t idot = dot4_i8(lw.q_lo, xlo, 0);
                    idot         = dot4_i8(lw.q_hi, xhi, idot);
                    float a = fmaf(lw.d * dx, float(idot), sum[r]);
                    if (j == 0) a = fmaf(lw.m, sx, a);
                    sum[r] = a;
                }
            }
        }
    } else {
        const float* xf = static_cast<const float*>(x_any);
        for (int tile = 0; tile < n_tiles; ++tile) {
            const int kb = tile * 8 + b_loc;
            float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kb * 32 < K) {
                const int gk0 = kb * 32 + j * 4;
                x0 = *reinterpret_cast<const float4*>(xf + gk0);
                x1 = *reinterpret_cast<const float4*>(xf + gk0 + 16);
            }
            const float sx = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int gr = row0 + r;
                if (gr < N) {
                    const NativeLaneW8 lw = load_native_lane_w8<QTYPE>(w_raw + size_t(gr) * row_stride_bytes, tile, K, lane);
                    float dot = fmaf(float((lw.q_lo >>  0) & 0x1Fu), x0.x,
                                fmaf(float((lw.q_lo >>  8) & 0x1Fu), x0.y,
                                fmaf(float((lw.q_lo >> 16) & 0x1Fu), x0.z,
                                     float((lw.q_lo >> 24) & 0x1Fu) * x0.w)));
                    dot       = fmaf(float((lw.q_hi >>  0) & 0x1Fu), x1.x,
                                fmaf(float((lw.q_hi >>  8) & 0x1Fu), x1.y,
                                fmaf(float((lw.q_hi >> 16) & 0x1Fu), x1.z,
                                fmaf(float((lw.q_hi >> 24) & 0x1Fu), x1.w, dot))));
                    sum[r] = fmaf(lw.d, dot, fmaf(lw.m, sx, sum[r]));
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int gr = row0 + r;
        if (gr < N) {
            const float val = wave32_sum(sum[r]);
            if (lane == 0) {
                if (add_residual) out[gr] += val;
                else              out[gr]  = val;
            }
        }
    }
}

// ============================================================================
// 2A. Deterministic Zero-Atomic Small-N Sub32 Kernels (N < 2560, 0 hipMemset!)
//     - N <= 192 (e.g. N=48 ssm_alpha/beta, N=128 idx_k): 1 row/WG, block(128)
//     - 192 < N < 2560 (e.g. N=512 attn_k/v/idx_q, N=320/640): 4 rows/WG, block(128)
//     100% bit-exact deterministic M=1 == M=1 AND M=1 == M=8!
// ============================================================================
template <int QTYPE, int M_MAX, bool PREQUANT>
__global__ __launch_bounds__(128)
void k_native_decode_1row_sub32(
    const uint8_t* __restrict__ w_raw,
    const void* __restrict__ x_any,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int row  = blockIdx.x;
    if (row >= N) return;
    const int tid  = threadIdx.x; // 0..127 = 4 waves
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* rp    = w_raw + size_t(row) * row_stride_bytes;
    const int n_blks_row = K >> 5;

    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    for (int kb = tid; kb < n_blks_row; kb += 128) {
        const NativeSub32W w = load_native_sub32<QTYPE>(rp, kb);
        if constexpr (PREQUANT) {
            const auto* xq_all = static_cast<const qwen4_block_q8_1_t*>(x_any);
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const auto& xb = xq_all[size_t(t) * n_blks_row + kb];
                    const auto* q4 = reinterpret_cast<const uint4*>(xb.qs);
                    sum[t] = dot_native_sub32(w, q4[0], q4[1], make_float2(xb.d, xb.s), sum[t]);
                }
            }
        } else {
            const float* xf_all = static_cast<const float*>(x_any);
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    sum[t] = dot_native_sub32_f32(w, xf_all + size_t(t) * K + size_t(kb) * 32, sum[t]);
                }
            }
        }
    }

    __shared__ float s_red[M_MAX][4];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float v = wave32_sum(sum[t]);
            if (lane == 0) s_red[t][wave] = v;
        }
    }
    __syncthreads();

    if (tid < M) {
        const float val = (s_red[tid][0] + s_red[tid][1]) + (s_red[tid][2] + s_red[tid][3]);
        const size_t off = size_t(tid) * N + row;
        if (add_residual) out[off] += val;
        else              out[off]  = val;
    }
}

template <int QTYPE, int M_MAX, bool PREQUANT>
__global__ __launch_bounds__(128)
void k_native_decode_4row_sub32(
    const uint8_t* __restrict__ w_raw,
    const void* __restrict__ x_any,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int tid        = threadIdx.x; // 0..127 = 4 waves = 4 rows/WG!
    const int wave       = tid >> 5;
    const int lane       = tid & 31;    // 1 lane = 32-elem sub-block (1024 elems/step!)
    const int row        = blockIdx.x * 4 + wave;
    const int n_blks_row = K >> 5;

    if constexpr (M_MAX == 1) {
        if (row >= N) return;
        const uint8_t* rp = w_raw + size_t(row) * row_stride_bytes;
        float acc = 0.0f;
        for (int kb = lane; kb < n_blks_row; kb += 32) {
            const NativeSub32W w = load_native_sub32<QTYPE>(rp, kb);
            if constexpr (PREQUANT) {
                const auto& xb = static_cast<const qwen4_block_q8_1_t*>(x_any)[kb];
                const auto* q4 = reinterpret_cast<const uint4*>(xb.qs);
                acc = dot_native_sub32(w, q4[0], q4[1], make_float2(xb.d, xb.s), acc);
            } else {
                acc = dot_native_sub32_f32(w, static_cast<const float*>(x_any) + size_t(kb) * 32, acc);
            }
        }
        const float val = wave32_sum(acc);
        if (lane == 0) {
            if (add_residual) out[row] += val;
            else              out[row]  = val;
        }
        return;
    }

    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    if constexpr (PREQUANT) {
        __shared__ alignas(16) uint4  s_xlo[M_MAX][32];
        __shared__ alignas(16) uint4  s_xhi[M_MAX][32];
        __shared__ alignas(8)  float2 s_xds[M_MAX][32];

        const int n_steps = (n_blks_row + 31) >> 5;
        for (int step = 0; step < n_steps; ++step) {
            const int kb_base = step * 32;
            for (int idx = tid; idx < M * 32; idx += 128) {
                const int t    = idx >> 5;
                const int bloc = idx & 31;
                const int kb   = kb_base + bloc;
                if (kb < n_blks_row) {
                    const auto& xb = static_cast<const qwen4_block_q8_1_t*>(x_any)[size_t(t) * n_blks_row + kb];
                    const auto* q4 = reinterpret_cast<const uint4*>(xb.qs);
                    s_xlo[t][bloc] = q4[0];
                    s_xhi[t][bloc] = q4[1];
                    s_xds[t][bloc] = make_float2(xb.d, xb.s);
                } else {
                    s_xlo[t][bloc] = make_uint4(0, 0, 0, 0);
                    s_xhi[t][bloc] = make_uint4(0, 0, 0, 0);
                    s_xds[t][bloc] = make_float2(0.0f, 0.0f);
                }
            }
            const int kb = kb_base + lane;
            const NativeSub32W w = (row < N && kb < n_blks_row)
                ? load_native_sub32<QTYPE>(w_raw + size_t(row) * row_stride_bytes, kb)
                : NativeSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
            __syncthreads();

            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    sum[t] = dot_native_sub32(w, s_xlo[t][lane], s_xhi[t][lane], s_xds[t][lane], sum[t]);
                }
            }
            __syncthreads();
        }
    } else {
        if (row >= N) return;
        const uint8_t* rp   = w_raw + size_t(row) * row_stride_bytes;
        const float* xf_all = static_cast<const float*>(x_any);
        for (int kb = lane; kb < n_blks_row; kb += 32) {
            const NativeSub32W w = load_native_sub32<QTYPE>(rp, kb);
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    sum[t] = dot_native_sub32_f32(w, xf_all + size_t(t) * K + size_t(kb) * 32, sum[t]);
                }
            }
        }
    }

    if (row < N) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float val = wave32_sum(sum[t]);
                if (lane == 0) {
                    const size_t off = size_t(t) * N + row;
                    if (add_residual) out[off] += val;
                    else              out[off]  = val;
                }
            }
        }
    }
}

// 8-lane quarter-wave zero-LDS short-K FP32 GEMV (K <= 512, K % 64 == 0, e.g. hc_up K=320!)
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_native_decode_shortk_f32(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int tid   = threadIdx.x;
    const int qw    = tid >> 3;
    const int lane8 = tid & 7;
    const int sb    = lane8 >> 2;
    const int j     = lane8 & 3;
    const int row   = blockIdx.x * 32 + qw;
    if (row >= N) return;

    const uint8_t* rp = w_raw + size_t(row) * row_stride_bytes;
    const int n_steps = K >> 6;

    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
        const int kb = step * 2 + sb;
        const NativeLaneW8 lw = load_native_kb_w8<QTYPE>(rp, kb, j);
        const float4 fv0 = make_float4(float((lw.q_lo >> 0) & 0x1Fu), float((lw.q_lo >> 8) & 0x1Fu),
                                       float((lw.q_lo >> 16) & 0x1Fu), float((lw.q_lo >> 24) & 0x1Fu));
        const float4 fv1 = make_float4(float((lw.q_hi >> 0) & 0x1Fu), float((lw.q_hi >> 8) & 0x1Fu),
                                       float((lw.q_hi >> 16) & 0x1Fu), float((lw.q_hi >> 24) & 0x1Fu));
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float* xf = x + size_t(t) * K + kb * 32 + j * 4;
                const float4 x0 = *reinterpret_cast<const float4*>(xf);
                const float4 x1 = *reinterpret_cast<const float4*>(xf + 16);
                const float sx  = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                float dot = fmaf(fv0.x, x0.x, fmaf(fv0.y, x0.y, fmaf(fv0.z, x0.z, fv0.w * x0.w)));
                dot       = fmaf(fv1.x, x1.x, fmaf(fv1.y, x1.y, fmaf(fv1.z, x1.z, fmaf(fv1.w, x1.w, dot))));
                sum[t]    = fmaf(lw.d, dot, fmaf(lw.m, sx, sum[t]));
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float val = quarterwave8_sum(sum[t]);
            if (lane8 == 0) {
                const size_t off = size_t(t) * N + row;
                if (add_residual) out[off] += val;
                else              out[off]  = val;
            }
        }
    }
}

// 8-lane quarter-wave zero-LDS short-K Q8_1 sudot4 GEMV (K <= 512, K % 64 == 0, e.g. hc_up K=320!)
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_native_decode_shortk_q8_1(
    const uint8_t* __restrict__ w_raw,
    const qwen4_block_q8_1_t* __restrict__ xq_all,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int tid   = threadIdx.x;
    const int qw    = tid >> 3; // 0..31 quarter-waves/WG = 32 rows/WG!
    const int lane8 = tid & 7;  // 8 lanes = 64 weights/step (K=320 -> 5 exact full steps!)
    const int sb    = lane8 >> 2;
    const int j     = lane8 & 3;
    const int row   = blockIdx.x * 32 + qw;
    if (row >= N) return;

    const uint8_t* rp    = w_raw + size_t(row) * row_stride_bytes;
    const int n_steps    = K >> 6;
    const int n_blks_row = K >> 5;

    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
        const int kb = step * 2 + sb;
        const NativeLaneW8 lw = load_native_kb_w8<QTYPE>(rp, kb, j);
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const auto& xb = xq_all[size_t(t) * n_blks_row + kb];
                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(xb.qs);
                int32_t id = dot4_i8(lw.q_lo, q32[j], 0);
                id         = dot4_i8(lw.q_hi, q32[4 + j], id);
                float a    = fmaf(lw.d * xb.d, float(id), sum[t]);
                if (j == 0) a = fmaf(lw.m, xb.s, a);
                sum[t] = a;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float val = quarterwave8_sum(sum[t]);
            if (lane8 == 0) {
                const size_t off = size_t(t) * N + row;
                if (add_residual) out[off] += val;
                else              out[off]  = val;
            }
        }
    }
}

// 16-lane half-wave zero-LDS M=1 GEMV for K <= 1024, K % 128 == 0 (e.g. shexp_down K=640 -> 5 exact steps!)
template <int QTYPE, bool PREQUANT>
__global__ __launch_bounds__(256)
void k_native_decode_hw16_m1(
    const uint8_t* __restrict__ w_raw,
    const void* __restrict__ x_any,
    float* __restrict__ out,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int tid    = threadIdx.x;
    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const int sb     = lane16 >> 2;
    const int j      = lane16 & 3;
    const int row    = blockIdx.x * 16 + hw;
    if (row >= N) return;

    const uint8_t* rp = w_raw + size_t(row) * row_stride_bytes;
    const int n_steps = K >> 7;
    float sum = 0.0f;

    if constexpr (PREQUANT) {
        const auto* xq_all = static_cast<const qwen4_block_q8_1_t*>(x_any);
        for (int step = 0; step < n_steps; ++step) {
            const int kb = step * 4 + sb;
            const NativeLaneW8 lw = load_native_kb_w8<QTYPE>(rp, kb, j);
            const auto& xb = xq_all[kb];
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(xb.qs);
            int32_t id = dot4_i8(lw.q_lo, q32[j], 0);
            id         = dot4_i8(lw.q_hi, q32[4 + j], id);
            sum        = fmaf(lw.d * xb.d, float(id), sum);
            if (j == 0) sum = fmaf(lw.m, xb.s, sum);
        }
    } else {
        const float* xf = static_cast<const float*>(x_any);
        for (int step = 0; step < n_steps; ++step) {
            const int kb = step * 4 + sb;
            const NativeLaneW8 lw = load_native_kb_w8<QTYPE>(rp, kb, j);
            const float* xp = xf + kb * 32 + j * 4;
            const float4 x0 = *reinterpret_cast<const float4*>(xp);
            const float4 x1 = *reinterpret_cast<const float4*>(xp + 16);
            const float sx  = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
            float dot = fmaf(float((lw.q_lo >>  0) & 0x1Fu), x0.x,
                        fmaf(float((lw.q_lo >>  8) & 0x1Fu), x0.y,
                        fmaf(float((lw.q_lo >> 16) & 0x1Fu), x0.z,
                             float((lw.q_lo >> 24) & 0x1Fu) * x0.w)));
            dot       = fmaf(float((lw.q_hi >>  0) & 0x1Fu), x1.x,
                        fmaf(float((lw.q_hi >>  8) & 0x1Fu), x1.y,
                        fmaf(float((lw.q_hi >> 16) & 0x1Fu), x1.z,
                        fmaf(float((lw.q_hi >> 24) & 0x1Fu), x1.w, dot))));
            sum       = fmaf(lw.d, dot, fmaf(lw.m, sx, sum));
        }
    }

    const float val = halfwave16_sum(sum);
    if (lane16 == 0) {
        if (add_residual) out[row] += val;
        else              out[row]  = val;
    }
}

// 4-lane Sub32 M=2..8 GEMV for K <= 1024, K % 128 == 0 (shexp_down K=640 -> 5 exact steps, 2.06-2.72x faster!)
template <int QTYPE, int M_MAX, bool PREQUANT>
__global__ __launch_bounds__(128)
void k_native_decode_sub32_k128(
    const uint8_t* __restrict__ w_raw,
    const void* __restrict__ x_any,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int r_loc = tid >> 2; // 0..31 rows/WG -> 80 WGs for N=2560!
    const int l4    = tid & 3;  // 4 lanes x 32 = 128 weights/step!
    const int row   = blockIdx.x * 32 + r_loc;

    __shared__ alignas(16) uint4  s_xlo[M_MAX][4];
    __shared__ alignas(16) uint4  s_xhi[M_MAX][4];
    __shared__ alignas(8)  float2 s_xds[M_MAX][4];

    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    const int n_steps    = K >> 7;
    const int n_blks_row = K >> 5;

    for (int step = 0; step < n_steps; ++step) {
        if constexpr (PREQUANT) {
            if (tid < M * 4) {
                const int t  = tid >> 2;
                const int b  = tid & 3;
                const int kb = step * 4 + b;
                const auto& xb = static_cast<const qwen4_block_q8_1_t*>(x_any)[size_t(t) * n_blks_row + kb];
                const auto* q4 = reinterpret_cast<const uint4*>(xb.qs);
                s_xlo[t][b] = q4[0];
                s_xhi[t][b] = q4[1];
                s_xds[t][b] = make_float2(xb.d, xb.s);
            }
        } else {
            for (int t = wave; t < M; t += 4) {
                quantize_tile_sub32_wave32<4>(static_cast<const float*>(x_any) + size_t(t) * K,
                    step * 4, K, lane, s_xlo[t], s_xhi[t], s_xds[t]);
            }
        }
        const NativeSub32W w = (row < N)
            ? load_native_sub32<QTYPE>(w_raw + size_t(row) * row_stride_bytes, step * 4 + l4)
            : NativeSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                sum[t] = dot_native_sub32(w, s_xlo[t][l4], s_xhi[t][l4], s_xds[t][l4], sum[t]);
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float val = q4_sum(sum[t]);
                if (l4 == 0) {
                    const size_t off = size_t(t) * N + row;
                    if (add_residual) out[off] += val;
                    else              out[off]  = val;
                }
            }
        }
    }
}

// 8-lane Sub32 M=2..8 GEMV (256 weights/tile, 32 rows/WG, Split-K capable, ~49 VGPRs, 0 spills!)
// 1.46x-2.86x faster than 4-lane/sub-block across gdn_in, gdn_o, qsa_kv, hc_down!
template <int QTYPE, int M_MAX, bool PREQUANT>
__global__ __launch_bounds__(256)
void k_native_decode_sub32(
    const uint8_t* __restrict__ w_raw,
    const void* __restrict__ x_any,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int qw    = tid >> 3; // 0..31 quarter-waves = 32 rows/WG!
    const int lane8 = tid & 7;  // 0..7 sub-blocks inside 256-elem tile!
    const int row   = blockIdx.x * 32 + qw;

    __shared__ alignas(16) uint4  s_xlo[M_MAX][8];
    __shared__ alignas(16) uint4  s_xhi[M_MAX][8];
    __shared__ alignas(8)  float2 s_xds[M_MAX][8];

    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    const int n_tiles    = (K + 255) >> 8;
    const int n_blks_row = K >> 5;

    for (int tile = 0; tile < n_tiles; ++tile) {
        if constexpr (PREQUANT) {
            if (tid < M * 8) {
                const int t    = tid >> 3;
                const int bloc = tid & 7;
                const int kb   = tile * 8 + bloc;
                if (kb < n_blks_row) {
                    const auto& xb = static_cast<const qwen4_block_q8_1_t*>(x_any)[size_t(t) * n_blks_row + kb];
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
        } else {
            if (wave < M) {
                quantize_tile_sub32_wave32<8>(static_cast<const float*>(x_any) + size_t(wave) * K,
                    tile * 8, K, lane, s_xlo[wave], s_xhi[wave], s_xds[wave]);
            }
        }

        const int kb = tile * 8 + lane8;
        const NativeSub32W w = (row < N && kb < n_blks_row)
            ? load_native_sub32<QTYPE>(w_raw + size_t(row) * row_stride_bytes, kb)
            : NativeSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                sum[t] = dot_native_sub32(w, s_xlo[t][lane8], s_xhi[t][lane8], s_xds[t][lane8], sum[t]);
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float val = quarterwave8_sum(sum[t]);
                if (lane8 == 0) {
                    const size_t off = size_t(t) * N + row;
                    if (add_residual) out[off] += val;
                    else              out[off]  = val;
                }
            }
        }
    }
}

// ============================================================================
// 2A-2. Pass 5 High-BW Shared-Expert Gate+Up+SwiGLU -> h_q8_1 (Sub32 + 2x K-Half)
//       grid(ceil(N_ff/32)) = 20 WGs across ALL 20 WGPs, block(512) = 16 waves/WG
//       = 320 waves across all 40 CUs! Full M=1..8 in 1 launch (ZERO double-read!),
//       ZERO x-LDS / 1-barrier M=1, 100% bit-exact deterministic M=1 == M=8!
// ============================================================================
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(512)
void k_native_shexp_gate_up_q8_1(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const qwen4_block_q8_1_t* __restrict__ xq_all,
    qwen4_block_q8_1_t* __restrict__ h_q8_1_out,
    float* __restrict__ h_f32_out,
    int M,
    int N_ff,
    int K,
    size_t row_stride_bytes
) {
    const int tid    = threadIdx.x; // 0..511 = 16 waves = 64 quarter-waves
    const int wave   = tid >> 5;    // 0..15
    const int lane   = tid & 31;
    const int qw     = tid >> 3;    // 0..63
    const int r_loc  = qw & 31;     // 0..31 rows in this Q8_1 block
    const int k_half = qw >> 5;     // 0..1 K-split half inside WG (deterministic LDS add!)
    const int lane8  = tid & 7;     // 0..7 Sub32 lanes = 256 weights/tile
    const int blk_ff = blockIdx.x;
    const int row    = blk_ff * 32 + r_loc;

    const int n_tiles    = (K + 255) >> 8;
    const int n_steps    = (n_tiles + 1) >> 1; // 2 tiles (512 elems) per step!
    const int n_blks_row = K >> 5;
    const int n_h_blks   = N_ff >> 5;

    __shared__ float s_g[M_MAX][2][32];
    __shared__ float s_u[M_MAX][2][32];

    if constexpr (M_MAX == 1) {
        float ga = 0.0f;
        float ua = 0.0f;
        if (row < N_ff) {
            const uint8_t* rp_g = w_gate + size_t(row) * row_stride_bytes;
            const uint8_t* rp_u = w_up   + size_t(row) * row_stride_bytes;
            for (int step = 0; step < n_steps; ++step) {
                const int kb = (step * 2 + k_half) * 8 + lane8;
                if (kb < n_blks_row) {
                    const NativeSub32W wg = load_native_sub32<QTYPE>(rp_g, kb);
                    const NativeSub32W wu = load_native_sub32<QTYPE>(rp_u, kb);
                    const auto& xb = xq_all[kb];
                    const auto* q4 = reinterpret_cast<const uint4*>(xb.qs);
                    const float2 xds = make_float2(xb.d, xb.s);
                    ga = dot_native_sub32(wg, q4[0], q4[1], xds, ga);
                    ua = dot_native_sub32(wu, q4[0], q4[1], xds, ua);
                }
            }
        }
        const float gv = quarterwave8_sum(ga);
        const float uv = quarterwave8_sum(ua);
        if (lane8 == 0) {
            s_g[0][k_half][r_loc] = gv;
            s_u[0][k_half][r_loc] = uv;
        }
        __syncthreads();

        if (wave == 0) {
            const int gr = blk_ff * 32 + lane;
            const float g_tot = s_g[0][0][lane] + s_g[0][1][lane];
            const float u_tot = s_u[0][0][lane] + s_u[0][1][lane];
            const float hv    = (gr < N_ff) ? (silu_f32(g_tot) * u_tot) : 0.0f;
            if (h_f32_out != nullptr && gr < N_ff) h_f32_out[gr] = hv;
            if (h_q8_1_out != nullptr && blk_ff < n_h_blks) {
                const float amax = wave32_max(fabsf(hv));
                const float d    = amax * (1.0f / 127.0f);
                const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(hv * invd))));
                const float s    = d * wave32_sum(static_cast<float>(qi));
                qwen4_block_q8_1_t& dst = h_q8_1_out[blk_ff];
                dst.qs[lane] = static_cast<int8_t>(qi);
                if (lane == 0) { dst.d = d; dst.s = s; }
            }
        }
        return;
    }

    __shared__ alignas(16) uint4  s_xlo[M_MAX][16];
    __shared__ alignas(16) uint4  s_xhi[M_MAX][16];
    __shared__ alignas(8)  float2 s_xds[M_MAX][16];

    float ga[M_MAX], ua[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) { ga[t] = 0.0f; ua[t] = 0.0f; }

    const uint8_t* rp_g = (row < N_ff) ? (w_gate + size_t(row) * row_stride_bytes) : nullptr;
    const uint8_t* rp_u = (row < N_ff) ? (w_up   + size_t(row) * row_stride_bytes) : nullptr;
    const int loc_b     = k_half * 8 + lane8;

    for (int step = 0; step < n_steps; ++step) {
        if (tid < M * 16) {
            const int t    = tid >> 4;
            const int bloc = tid & 15;
            const int kb   = step * 16 + bloc;
            if (kb < n_blks_row) {
                const auto& xb = xq_all[size_t(t) * n_blks_row + kb];
                const auto* q4 = reinterpret_cast<const uint4*>(xb.qs);
                s_xlo[t][bloc] = q4[0];
                s_xhi[t][bloc] = q4[1];
                s_xds[t][bloc] = make_float2(xb.d, xb.s);
            } else {
                s_xlo[t][bloc] = make_uint4(0, 0, 0, 0);
                s_xhi[t][bloc] = make_uint4(0, 0, 0, 0);
                s_xds[t][bloc] = make_float2(0.0f, 0.0f);
            }
        }
        const int kb = step * 16 + loc_b;
        const bool valid_k = (rp_g != nullptr && kb < n_blks_row);
        const NativeSub32W wg = valid_k
            ? load_native_sub32<QTYPE>(rp_g, kb)
            : NativeSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
        const NativeSub32W wu = valid_k
            ? load_native_sub32<QTYPE>(rp_u, kb)
            : NativeSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const uint4  xlo = s_xlo[t][loc_b];
                const uint4  xhi = s_xhi[t][loc_b];
                const float2 xds = s_xds[t][loc_b];
                ga[t] = dot_native_sub32(wg, xlo, xhi, xds, ga[t]);
                ua[t] = dot_native_sub32(wu, xlo, xhi, xds, ua[t]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float gv = quarterwave8_sum(ga[t]);
            const float uv = quarterwave8_sum(ua[t]);
            if (lane8 == 0) {
                s_g[t][k_half][r_loc] = gv;
                s_u[t][k_half][r_loc] = uv;
            }
        }
    }
    __syncthreads();

    if (wave < M) {
        const int gr = blk_ff * 32 + lane;
        const float g_tot = s_g[wave][0][lane] + s_g[wave][1][lane];
        const float u_tot = s_u[wave][0][lane] + s_u[wave][1][lane];
        const float hv    = (gr < N_ff) ? (silu_f32(g_tot) * u_tot) : 0.0f;
        if (h_f32_out != nullptr && gr < N_ff) {
            h_f32_out[size_t(wave) * N_ff + gr] = hv;
        }
        if (h_q8_1_out != nullptr && blk_ff < n_h_blks) {
            const float amax = wave32_max(fabsf(hv));
            const float d    = amax * (1.0f / 127.0f);
            const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(hv * invd))));
            const float s    = d * wave32_sum(static_cast<float>(qi));
            qwen4_block_q8_1_t& dst = h_q8_1_out[size_t(wave) * n_h_blks + blk_ff];
            dst.qs[lane] = static_cast<int8_t>(qi);
            if (lane == 0) { dst.d = d; dst.s = s; }
        }
    }
}

// ============================================================================
// 2B. High-Throughput Tiled FP16 WMMA Prefill GEMM & MoE Helpers (M > 8 ONLY!)
//     Zero impact on M <= 8 decode kernels! Single-buffered LDS <= 20.5 KiB, 0 spills.
// ============================================================================

// Exact 6-VALU Q4/Q5 byte-packed uint32 -> 4 contiguous _Float16 via v_perm_b32 + v_pk_fma_f16!
__device__ __forceinline__ uint2 unpack4_q_to_h4_fast(uint32_t qw, Half2 hd, Half2 hm) {
    const uint32_t u01 = __builtin_amdgcn_perm(0x64006400u, qw, 0x05010500u);
    const uint32_t u23 = __builtin_amdgcn_perm(0x64006400u, qw, 0x05030502u);
    union { uint32_t u; Half2 h; } c01 = { u01 }, c23 = { u23 };
    const Half2 neg1024 = { static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f) };
    union { Half2 h; uint32_t u; } r01 = { (c01.h + neg1024) * hd + hm };
    union { Half2 h; uint32_t u; } r23 = { (c23.h + neg1024) * hd + hm };
    return make_uint2(r01.u, r23.u);
}

struct NativeSupMeta {
    uint32_t m0;
    uint32_t m1;
    float    d_sup;
};

template <int QTYPE>
__device__ __forceinline__ NativeSupMeta load_native_sup_meta(const uint8_t* __restrict__ rp, int sup) {
    NativeSupMeta sm = { 0u, 0u, 0.0f };
    if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const uint2 meta = *reinterpret_cast<const uint2*>(
            &(reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(rp) + sup)->meta0);
        sm.m0    = meta.x;
        sm.m1    = meta.y;
        sm.d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q5_128Z6) {
        const uint2 meta = *reinterpret_cast<const uint2*>(
            &(reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(rp) + sup)->meta0);
        sm.m0    = meta.x;
        sm.m1    = meta.y;
        sm.d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
    }
    return sm;
}

// Unpack ALL 32 elements of sub-block `kb` into `dst32[0..31]` (for 1-thread-per-subblock loaders).
template <int QTYPE>
__device__ __forceinline__ void dequant_native_sub32_to_lds(
    const uint8_t* __restrict__ rp,
    int kb,
    const NativeSupMeta& sm,
    _Float16* __restrict__ dst32
) {
    float d = 0.0f, m = 0.0f;
    uint32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;

    if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        d = fp16_to_f32(uint16_t(dm));
        m = fp16_to_f32(uint16_t(dm >> 16));
        const uint32_t q0 = blk->qs[0], q1 = blk->qs[1], q2 = blk->qs[2], q3 = blk->qs[3];
        lo0 = q0 & 0x0F0F0F0Fu; lo1 = q1 & 0x0F0F0F0Fu; lo2 = q2 & 0x0F0F0F0Fu; lo3 = q3 & 0x0F0F0F0Fu;
        hi0 = (q0 >> 4) & 0x0F0F0F0Fu; hi1 = (q1 >> 4) & 0x0F0F0F0Fu; hi2 = (q2 >> 4) & 0x0F0F0F0Fu; hi3 = (q3 >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const uint32_t qh = blk->qh;
        d = fp16_to_f32(uint16_t(dm));
        m = fp16_to_f32(uint16_t(dm >> 16));
        const uint32_t q0 = blk->qs[0], q1 = blk->qs[1], q2 = blk->qs[2], q3 = blk->qs[3];
        lo0 = (q0 & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u);
        lo1 = (q1 & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u);
        lo2 = (q2 & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u);
        lo3 = (q3 & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u);
        hi0 = ((q0 >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u);
        hi1 = ((q1 >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u);
        hi2 = ((q2 >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u);
        hi3 = ((q3 >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u);
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const int sb = kb & 3;
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(rp) + (kb >> 2);
        d = sm.d_sup * static_cast<float>((sm.m0 >> (sb * 6)) & 0x3Fu);
        m = -d * (static_cast<float>((sm.m1 >> (sb * 6)) & 0x3Fu) * 0.25f);
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        lo0 = qa.x & 0x0F0F0F0Fu; lo1 = qa.y & 0x0F0F0F0Fu; lo2 = qb.x & 0x0F0F0F0Fu; lo3 = qb.y & 0x0F0F0F0Fu;
        hi0 = (qa.x >> 4) & 0x0F0F0F0Fu; hi1 = (qa.y >> 4) & 0x0F0F0F0Fu; hi2 = (qb.x >> 4) & 0x0F0F0F0Fu; hi3 = (qb.y >> 4) & 0x0F0F0F0Fu;
    } else { // QWEN4_TYPE_ABYSS_Q5_128Z6
        const int sb = kb & 3;
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(rp) + (kb >> 2);
        d = sm.d_sup * static_cast<float>((sm.m0 >> (sb * 6)) & 0x3Fu);
        m = -d * (static_cast<float>((sm.m1 >> (sb * 6)) & 0x3Fu) * 0.5f);
        const uint32_t qh = blk->qh[sb];
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        lo0 = (qa.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u);
        lo1 = (qa.y & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u);
        lo2 = (qb.x & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u);
        lo3 = (qb.y & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u);
        hi0 = ((qa.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u);
        hi1 = ((qa.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u);
        hi2 = ((qb.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u);
        hi3 = ((qb.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u);
    }

    const _Float16 hd_s = static_cast<_Float16>(d);
    const _Float16 hm_s = static_cast<_Float16>(m);
    const Half2 hd = { hd_s, hd_s };
    const Half2 hm = { hm_s, hm_s };
    uint2* dst2 = reinterpret_cast<uint2*>(dst32);
    dst2[0] = unpack4_q_to_h4_fast(lo0, hd, hm);
    dst2[1] = unpack4_q_to_h4_fast(lo1, hd, hm);
    dst2[2] = unpack4_q_to_h4_fast(lo2, hd, hm);
    dst2[3] = unpack4_q_to_h4_fast(lo3, hd, hm);
    dst2[4] = unpack4_q_to_h4_fast(hi0, hd, hm);
    dst2[5] = unpack4_q_to_h4_fast(hi1, hd, hm);
    dst2[6] = unpack4_q_to_h4_fast(hi2, hd, hm);
    dst2[7] = unpack4_q_to_h4_fast(hi3, hd, hm);
}

// Unpack 16 elements (`b_half=0`: lo 0..15, `b_half=1`: hi 16..31) of sub-block `kb` into `dst16[0..15]`.
template <int QTYPE>
__device__ __forceinline__ void dequant_native_q16_to_lds(
    const uint8_t* __restrict__ rp,
    int kb,
    int b_half,
    const NativeSupMeta& sm,
    _Float16* __restrict__ dst16
) {
    float d = 0.0f, m = 0.0f;
    uint32_t q0, q1, q2, q3;
    const int sh = b_half * 4;

    if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        d = fp16_to_f32(uint16_t(dm));
        m = fp16_to_f32(uint16_t(dm >> 16));
        q0 = (blk->qs[0] >> sh) & 0x0F0F0F0Fu;
        q1 = (blk->qs[1] >> sh) & 0x0F0F0F0Fu;
        q2 = (blk->qs[2] >> sh) & 0x0F0F0F0Fu;
        q3 = (blk->qs[3] >> sh) & 0x0F0F0F0Fu;
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_g32_t*>(rp) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const uint32_t qh = blk->qh;
        d = fp16_to_f32(uint16_t(dm));
        m = fp16_to_f32(uint16_t(dm >> 16));
        q0 = (blk->qs[0] >> sh) & 0x0F0F0F0Fu;
        q1 = (blk->qs[1] >> sh) & 0x0F0F0F0Fu;
        q2 = (blk->qs[2] >> sh) & 0x0F0F0F0Fu;
        q3 = (blk->qs[3] >> sh) & 0x0F0F0F0Fu;
        if (b_half == 0) {
            q0 |= ((qh << 4) & 0x10101010u); q1 |= ((qh << 3) & 0x10101010u);
            q2 |= ((qh << 2) & 0x10101010u); q3 |= ((qh << 1) & 0x10101010u);
        } else {
            q0 |= ((qh >> 0) & 0x10101010u); q1 |= ((qh >> 1) & 0x10101010u);
            q2 |= ((qh >> 2) & 0x10101010u); q3 |= ((qh >> 3) & 0x10101010u);
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6) {
        const int sb = kb & 3;
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q4_128z6_t*>(rp) + (kb >> 2);
        d = sm.d_sup * static_cast<float>((sm.m0 >> (sb * 6)) & 0x3Fu);
        m = -d * (static_cast<float>((sm.m1 >> (sb * 6)) & 0x3Fu) * 0.25f);
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        q0 = (qa.x >> sh) & 0x0F0F0F0Fu; q1 = (qa.y >> sh) & 0x0F0F0F0Fu;
        q2 = (qb.x >> sh) & 0x0F0F0F0Fu; q3 = (qb.y >> sh) & 0x0F0F0F0Fu;
    } else { // QWEN4_TYPE_ABYSS_Q5_128Z6
        const int sb = kb & 3;
        const auto* blk = reinterpret_cast<const qwen4_block_abyss_q5_128z6_t*>(rp) + (kb >> 2);
        d = sm.d_sup * static_cast<float>((sm.m0 >> (sb * 6)) & 0x3Fu);
        m = -d * (static_cast<float>((sm.m1 >> (sb * 6)) & 0x3Fu) * 0.5f);
        const uint32_t qh = blk->qh[sb];
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        q0 = (qa.x >> sh) & 0x0F0F0F0Fu; q1 = (qa.y >> sh) & 0x0F0F0F0Fu;
        q2 = (qb.x >> sh) & 0x0F0F0F0Fu; q3 = (qb.y >> sh) & 0x0F0F0F0Fu;
        if (b_half == 0) {
            q0 |= ((qh << 4) & 0x10101010u); q1 |= ((qh << 3) & 0x10101010u);
            q2 |= ((qh << 2) & 0x10101010u); q3 |= ((qh << 1) & 0x10101010u);
        } else {
            q0 |= ((qh >> 0) & 0x10101010u); q1 |= ((qh >> 1) & 0x10101010u);
            q2 |= ((qh >> 2) & 0x10101010u); q3 |= ((qh >> 3) & 0x10101010u);
        }
    }

    const _Float16 hd_s = static_cast<_Float16>(d);
    const _Float16 hm_s = static_cast<_Float16>(m);
    const Half2 hd = { hd_s, hd_s };
    const Half2 hm = { hm_s, hm_s };
    uint2* dst2 = reinterpret_cast<uint2*>(dst16);
    dst2[0] = unpack4_q_to_h4_fast(q0, hd, hm);
    dst2[1] = unpack4_q_to_h4_fast(q1, hd, hm);
    dst2[2] = unpack4_q_to_h4_fast(q2, hd, hm);
    dst2[3] = unpack4_q_to_h4_fast(q3, hd, hm);
}

// 2B-1. Dense Prefill WMMA: 64x64 Tile, BK=64, 4 Waves (128t), 18.4 KiB LDS, ~85 VGPRs, 0 spills!
// Supports ALL 4 Native Types (102, 103, 104, 105) and arbitrary K % block_size == 0!
template <int QTYPE>
__global__ __launch_bounds__(128, 4)
void k_native_prefill_wmma_64x64_bk64(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    // 2D MALL tile swizzle (group 4 N-tiles across M so W & X stay hot in 32 MiB MALL!)
    const int tile_id   = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);
    const int grp_n     = 4;
    const int num_m     = int(gridDim.x);
    const int grp_size  = grp_n * num_m;
    const int grp_id    = tile_id / grp_size;
    const int first_n   = grp_id * grp_n;
    const int cur_grp_n = min(grp_n, int(gridDim.y) - first_n);
    const int in_grp    = tile_id - grp_id * grp_size;
    const int bm        = (in_grp / cur_grp_n) * 64;
    const int bn        = (first_n + (in_grp % cur_grp_n)) * 64;

    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 1;
    const int wave_n  = wave & 1;

    __shared__ alignas(16) _Float16 s_A[64][72];
    __shared__ alignas(16) _Float16 s_B[64][72];

    Float8 c00 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c01 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c10 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c11 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int r_load  = tid >> 1; // 0..63
    const int h_load  = tid & 1;  // 0..1 -> 32 elems/thread
    const int gm_load = bm + r_load;
    const int gn_load = bn + r_load;
    const float* xp_base = (gm_load < M) ? (x + size_t(gm_load) * K + h_load * 32) : nullptr;
    const uint8_t* rp    = (gn_load < N) ? (w_raw + size_t(gn_load) * row_stride_bytes) : nullptr;
    const int n_blks_row = K >> 5;
    const int n_sup      = (K + 127) >> 7;

    for (int sup = 0; sup < n_sup; ++sup) {
        NativeSupMeta sm = { 0u, 0u, 0.0f };
        if (rp != nullptr && (sup << 2) < n_blks_row) {
            sm = load_native_sup_meta<QTYPE>(rp, sup);
        }

        #pragma unroll 1
        for (int half128 = 0; half128 < 2; ++half128) {
            const int k0 = (sup << 7) + (half128 << 6);
            if (k0 >= K) break;
            const int kb = (sup << 2) + half128 * 2 + h_load;

            _Float16* adst = &s_A[r_load][h_load * 32];
            if (xp_base != nullptr && kb < n_blks_row) {
                const float* xp = xp_base + k0;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float4 v = *reinterpret_cast<const float4*>(xp + q * 4);
                    adst[q * 4 + 0] = static_cast<_Float16>(v.x);
                    adst[q * 4 + 1] = static_cast<_Float16>(v.y);
                    adst[q * 4 + 2] = static_cast<_Float16>(v.z);
                    adst[q * 4 + 3] = static_cast<_Float16>(v.w);
                }
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(adst + q * 8) = z;
            }

            if (rp != nullptr && kb < n_blks_row) {
                dequant_native_sub32_to_lds<QTYPE>(rp, kb, sm, &s_B[r_load][h_load * 32]);
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_B[r_load][h_load * 32 + q * 8]) = z;
            }
            __syncthreads();

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const Half16 a0 = load_half16_lds(&s_A[wave_m * 32 +  0 + lane16][ko]);
                const Half16 a1 = load_half16_lds(&s_A[wave_m * 32 + 16 + lane16][ko]);
                const Half16 b0 = load_half16_lds(&s_B[wave_n * 32 +  0 + lane16][ko]);
                const Half16 b1 = load_half16_lds(&s_B[wave_n * 32 + 16 + lane16][ko]);
                c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
                c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
            }
            __syncthreads();
        }
    }

    const int gn0 = bn + wave_n * 32 + lane16;
    const int gn1 = gn0 + 16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int gm0 = bm + wave_m * 32 + (2 * j + lane_hi);
        const int gm1 = gm0 + 16;
        if (gm0 < M) {
            if (gn0 < N) {
                const size_t off = size_t(gm0) * N + gn0;
                if (add_residual) out[off] += c00[j]; else out[off] = c00[j];
            }
            if (gn1 < N) {
                const size_t off = size_t(gm0) * N + gn1;
                if (add_residual) out[off] += c01[j]; else out[off] = c01[j];
            }
        }
        if (gm1 < M) {
            if (gn0 < N) {
                const size_t off = size_t(gm1) * N + gn0;
                if (add_residual) out[off] += c10[j]; else out[off] = c10[j];
            }
            if (gn1 < N) {
                const size_t off = size_t(gm1) * N + gn1;
                if (add_residual) out[off] += c11[j]; else out[off] = c11[j];
            }
        }
    }
}

// 2B-2. Large-Matrix Dense Prefill WMMA: 128x128 Tile, BK=32, 8 Waves (256t), 20.5 KiB LDS, ~110 VGPRs, 0 spills!
// Hits ~28.4 TFLOPS on attn_qkv (10240x2560), attn_q (12288x2560), ssm_out/attn_output (2560x6144)!
template <int QTYPE>
__global__ __launch_bounds__(256, 2)
void k_native_prefill_wmma_128x128_bk32(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int tile_id   = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);
    const int grp_n     = 4;
    const int num_m     = int(gridDim.x);
    const int grp_size  = grp_n * num_m;
    const int grp_id    = tile_id / grp_size;
    const int first_n   = grp_id * grp_n;
    const int cur_grp_n = min(grp_n, int(gridDim.y) - first_n);
    const int in_grp    = tile_id - grp_id * grp_size;
    const int bm        = (in_grp / cur_grp_n) * 128;
    const int bn        = (first_n + (in_grp % cur_grp_n)) * 128;

    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 2; // 0..1 -> 64 M rows/wave
    const int wave_n  = wave & 3;  // 0..3 -> 32 N rows/wave

    __shared__ alignas(16) _Float16 s_A[128][40];
    __shared__ alignas(16) _Float16 s_B[128][40];

    Float8 a00 = {0,0,0,0,0,0,0,0}, a01 = {0,0,0,0,0,0,0,0};
    Float8 a10 = {0,0,0,0,0,0,0,0}, a11 = {0,0,0,0,0,0,0,0};
    Float8 a20 = {0,0,0,0,0,0,0,0}, a21 = {0,0,0,0,0,0,0,0};
    Float8 a30 = {0,0,0,0,0,0,0,0}, a31 = {0,0,0,0,0,0,0,0};

    const int r_load  = tid >> 1; // 0..127
    const int h_load  = tid & 1;  // 0..1 -> 16 elems/thread
    const int gm_load = bm + r_load;
    const int gn_load = bn + r_load;
    const float* xp_base = (gm_load < M) ? (x + size_t(gm_load) * K + h_load * 16) : nullptr;
    const uint8_t* rp    = (gn_load < N) ? (w_raw + size_t(gn_load) * row_stride_bytes) : nullptr;
    const int n_sup      = K >> 7; // guaranteed K % 128 == 0 by launcher!

    for (int sup = 0; sup < n_sup; ++sup) {
        NativeSupMeta sm = { 0u, 0u, 0.0f };
        if (rp != nullptr) sm = load_native_sup_meta<QTYPE>(rp, sup);

        #pragma unroll 1
        for (int sb = 0; sb < 4; ++sb) {
            const int k0 = (sup << 7) + (sb << 5);
            const int kb = (sup << 2) + sb;
            _Float16* adst = &s_A[r_load][h_load * 16];
            if (xp_base != nullptr) {
                const float* xp = xp_base + k0;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 v = *reinterpret_cast<const float4*>(xp + q * 4);
                    adst[q * 4 + 0] = static_cast<_Float16>(v.x);
                    adst[q * 4 + 1] = static_cast<_Float16>(v.y);
                    adst[q * 4 + 2] = static_cast<_Float16>(v.z);
                    adst[q * 4 + 3] = static_cast<_Float16>(v.w);
                }
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<Half8*>(adst + 0) = z;
                *reinterpret_cast<Half8*>(adst + 8) = z;
            }

            if (rp != nullptr) {
                dequant_native_q16_to_lds<QTYPE>(rp, kb, h_load, sm, &s_B[r_load][h_load * 16]);
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<Half8*>(&s_B[r_load][h_load * 16 + 0]) = z;
                *reinterpret_cast<Half8*>(&s_B[r_load][h_load * 16 + 8]) = z;
            }
            __syncthreads();

            #pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = ks * 16;
                const Half16 b0 = load_half16_lds(&s_B[wave_n * 32 +  0 + lane16][ko]);
                const Half16 b1 = load_half16_lds(&s_B[wave_n * 32 + 16 + lane16][ko]);
                const Half16 f0 = load_half16_lds(&s_A[wave_m * 64 +  0 + lane16][ko]);
                a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b0, a00);
                a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b1, a01);
                const Half16 f1 = load_half16_lds(&s_A[wave_m * 64 + 16 + lane16][ko]);
                a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f1, b0, a10);
                a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f1, b1, a11);
                const Half16 f2 = load_half16_lds(&s_A[wave_m * 64 + 32 + lane16][ko]);
                a20 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f2, b0, a20);
                a21 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f2, b1, a21);
                const Half16 f3 = load_half16_lds(&s_A[wave_m * 64 + 48 + lane16][ko]);
                a30 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f3, b0, a30);
                a31 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f3, b1, a31);
            }
            __syncthreads();
        }
    }

    const int gn0 = bn + wave_n * 32 + lane16;
    const int gn1 = gn0 + 16;
    auto store2 = [&](int im, Float8 c0, Float8 c1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gm = bm + wave_m * 64 + im * 16 + (2 * j + lane_hi);
            if (gm < M) {
                if (gn0 < N) {
                    const size_t off = size_t(gm) * N + gn0;
                    if (add_residual) out[off] += c0[j]; else out[off] = c0[j];
                }
                if (gn1 < N) {
                    const size_t off = size_t(gm) * N + gn1;
                    if (add_residual) out[off] += c1[j]; else out[off] = c1[j];
                }
            }
        }
    };
    store2(0, a00, a01);
    store2(1, a10, a11);
    store2(2, a20, a21);
    store2(3, a30, a31);
}

// 2B-3. Dense Shared-Expert (n_experts==1, top_k==1, M > 8) Fused Gate+Up+SwiGLU WMMA!
// grid((M+63)/64, (N_ff+63)/64), block(256) = 8 waves, 18.9 KiB LDS, ~115 VGPRs, 0 spills!
// Saturates all 40 CUs instead of launching only 10 WGs (grid.y=1), cutting shexp_proj ~10x!
template <int GATE_TYPE, int UP_TYPE>
__global__ __launch_bounds__(256, 3)
void k_native_shexp_gu_wmma_prefill(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ x,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ h_out,
    int N_ff,
    int K,
    int top_k,
    size_t gate_row_bytes,
    size_t gate_exp_bytes,
    size_t up_row_bytes,
    size_t up_exp_bytes
) {
    if (*n_unique_ptr <= 0) return;
    const int eid     = unique_experts[0];
    const int p_start = offsets[0];
    const int cnt     = offsets[1] - p_start;
    const int bm      = int(blockIdx.x) * 64;
    if (bm >= cnt) return;

    const int cur_c   = min(64, cnt - bm);
    const int cur_c16 = (cur_c + 15) & ~15;
    const int n_base  = int(blockIdx.y) * 64;

    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 2; // 0..1 -> 32 M/wave
    const int wave_n  = wave & 3;  // 0..3 -> 16 N/wave

    __shared__ alignas(16) _Float16 s_A[64][72];
    __shared__ alignas(16) _Float16 s_W[64][72];
    __shared__ int32_t s_tok[64];
    __shared__ int32_t s_slot[64];

    if (tid < cur_c) {
        const int p = p_start + bm + tid;
        const int t = pair_tokens[p];
        s_tok[tid]  = t;
        s_slot[tid] = t * top_k + pair_slots[p];
    }
    __syncthreads();

    const int r_load  = tid >> 2;       // 0..63
    const int q_load  = tid & 3;        // 0..3 -> 16 elems/thread
    const int b_sub   = (tid >> 1) & 1; // 0..1
    const int b_half  = tid & 1;        // 0..1
    const int gn_load = n_base + r_load;
    const uint8_t* gp = (gn_load < N_ff) ? (w_gate_exps + size_t(eid) * gate_exp_bytes + size_t(gn_load) * gate_row_bytes) : nullptr;
    const uint8_t* up = (gn_load < N_ff) ? (w_up_exps   + size_t(eid) * up_exp_bytes   + size_t(gn_load) * up_row_bytes)   : nullptr;

    Float8 g0 = {0,0,0,0,0,0,0,0}, g1 = {0,0,0,0,0,0,0,0};
    Float8 u0 = {0,0,0,0,0,0,0,0}, u1 = {0,0,0,0,0,0,0,0};
    const int m_base_w   = wave_m * 32;
    const bool w_has0    = (m_base_w < cur_c);
    const bool w_has1    = (m_base_w + 16 < cur_c);
    const int n_blks_row = K >> 5;
    const int n_sup      = (K + 127) >> 7;

    for (int sup = 0; sup < n_sup; ++sup) {
        NativeSupMeta gsm = { 0u, 0u, 0.0f }, usm = { 0u, 0u, 0.0f };
        if (gp != nullptr && (sup << 2) < n_blks_row) {
            gsm = load_native_sup_meta<GATE_TYPE>(gp, sup);
            usm = load_native_sup_meta<UP_TYPE>(up, sup);
        }

        #pragma unroll 1
        for (int half128 = 0; half128 < 2; ++half128) {
            const int k0 = (sup << 7) + (half128 << 6);
            if (k0 >= K) break;
            const int kb = (sup << 2) + half128 * 2 + b_sub;

            _Float16* adst = &s_A[r_load][q_load * 16];
            if (r_load < cur_c && k0 + q_load * 16 + 15 < K) {
                const float* xp = x + size_t(s_tok[r_load]) * K + k0 + q_load * 16;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 v = *reinterpret_cast<const float4*>(xp + q * 4);
                    adst[q * 4 + 0] = static_cast<_Float16>(v.x);
                    adst[q * 4 + 1] = static_cast<_Float16>(v.y);
                    adst[q * 4 + 2] = static_cast<_Float16>(v.z);
                    adst[q * 4 + 3] = static_cast<_Float16>(v.w);
                }
            } else if (r_load < cur_c16) {
                const Half8 z = {0,0,0,0,0,0,0,0};
                *reinterpret_cast<Half8*>(adst + 0) = z;
                *reinterpret_cast<Half8*>(adst + 8) = z;
            }

            if (gp != nullptr && kb < n_blks_row) {
                dequant_native_q16_to_lds<GATE_TYPE>(gp, kb, b_half, gsm, &s_W[r_load][q_load * 16]);
            } else {
                const Half8 z = {0,0,0,0,0,0,0,0};
                *reinterpret_cast<Half8*>(&s_W[r_load][q_load * 16 + 0]) = z;
                *reinterpret_cast<Half8*>(&s_W[r_load][q_load * 16 + 8]) = z;
            }
            __syncthreads();

            if (w_has0) {
                #pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 16;
                    const Half16 b = load_half16_lds(&s_W[wave_n * 16 + lane16][ko]);
                    g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[m_base_w + lane16][ko]), b, g0);
                    if (w_has1) g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[m_base_w + 16 + lane16][ko]), b, g1);
                }
            }
            __syncthreads();

            if (up != nullptr && kb < n_blks_row) {
                dequant_native_q16_to_lds<UP_TYPE>(up, kb, b_half, usm, &s_W[r_load][q_load * 16]);
            } else {
                const Half8 z = {0,0,0,0,0,0,0,0};
                *reinterpret_cast<Half8*>(&s_W[r_load][q_load * 16 + 0]) = z;
                *reinterpret_cast<Half8*>(&s_W[r_load][q_load * 16 + 8]) = z;
            }
            __syncthreads();

            if (w_has0) {
                #pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 16;
                    const Half16 b = load_half16_lds(&s_W[wave_n * 16 + lane16][ko]);
                    u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[m_base_w + lane16][ko]), b, u0);
                    if (w_has1) u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[m_base_w + 16 + lane16][ko]), b, u1);
                }
            }
            __syncthreads();
        }
    }

    const int gn = n_base + wave_n * 16 + lane16;
    if (gn < N_ff && w_has0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = m_base_w + 2 * j + lane_hi;
            if (r < cur_c) h_out[size_t(s_slot[r]) * N_ff + gn] = silu_f32(g0[j]) * u0[j];
        }
        if (w_has1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = m_base_w + 16 + 2 * j + lane_hi;
                if (r < cur_c) h_out[size_t(s_slot[r]) * N_ff + gn] = silu_f32(g1[j]) * u1[j];
            }
        }
    }
}

// 2B-4. 512-Expert MoE Gate+Up+SwiGLU WMMA (M > 8 ONLY!): M_TILE=64, BN=64, BK=64, 8 waves (256t)!
// Streams each active expert's weights ONCE up to 64 tokens; dynamic w_has0/w_has1 skip for small cnt!
template <int GATE_TYPE, int UP_TYPE>
__global__ __launch_bounds__(256, 3)
void k_native_moe_gu_wmma_m64_8w(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ x,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ h_out,
    int N_ff,
    int K,
    int top_k,
    size_t gate_row_bytes,
    size_t gate_exp_bytes,
    size_t up_row_bytes,
    size_t up_exp_bytes
) {
    const int u = int(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int n_base  = int(blockIdx.x) * 64;
    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 2; // 0..1 -> 32 M/wave
    const int wave_n  = wave & 3;  // 0..3 -> 16 N/wave

    __shared__ alignas(16) _Float16 s_A[64][72];
    __shared__ alignas(16) _Float16 s_W[64][72];
    __shared__ int32_t s_tok[64];
    __shared__ int32_t s_slot[64];

    const int r_load  = tid >> 2;
    const int q_load  = tid & 3;
    const int b_sub   = (tid >> 1) & 1;
    const int b_half  = tid & 1;
    const int gn_load = n_base + r_load;
    const uint8_t* gp = (gn_load < N_ff) ? (w_gate_exps + size_t(eid) * gate_exp_bytes + size_t(gn_load) * gate_row_bytes) : nullptr;
    const uint8_t* up = (gn_load < N_ff) ? (w_up_exps   + size_t(eid) * up_exp_bytes   + size_t(gn_load) * up_row_bytes)   : nullptr;
    const int n_blks_row = K >> 5;
    const int n_sup      = (K + 127) >> 7;

    for (int c0 = 0; c0 < cnt; c0 += 64) {
        const int cur_c   = min(64, cnt - c0);
        const int cur_c16 = (cur_c + 15) & ~15;
        if (tid < cur_c) {
            const int p = p_start + c0 + tid;
            const int t = pair_tokens[p];
            s_tok[tid]  = t;
            s_slot[tid] = t * top_k + pair_slots[p];
        }
        __syncthreads();

        Float8 g0 = {0,0,0,0,0,0,0,0}, g1 = {0,0,0,0,0,0,0,0};
        Float8 u0 = {0,0,0,0,0,0,0,0}, u1 = {0,0,0,0,0,0,0,0};
        const int m_base_w = wave_m * 32;
        const bool w_has0  = (m_base_w < cur_c);
        const bool w_has1  = (m_base_w + 16 < cur_c);

        for (int sup = 0; sup < n_sup; ++sup) {
            NativeSupMeta gsm = { 0u, 0u, 0.0f }, usm = { 0u, 0u, 0.0f };
            if (gp != nullptr && (sup << 2) < n_blks_row) {
                gsm = load_native_sup_meta<GATE_TYPE>(gp, sup);
                usm = load_native_sup_meta<UP_TYPE>(up, sup);
            }

            #pragma unroll 1
            for (int half128 = 0; half128 < 2; ++half128) {
                const int k0 = (sup << 7) + (half128 << 6);
                if (k0 >= K) break;
                const int kb = (sup << 2) + half128 * 2 + b_sub;

                _Float16* adst = &s_A[r_load][q_load * 16];
                if (r_load < cur_c && k0 + q_load * 16 + 15 < K) {
                    const float* xp = x + size_t(s_tok[r_load]) * K + k0 + q_load * 16;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 v = *reinterpret_cast<const float4*>(xp + q * 4);
                        adst[q * 4 + 0] = static_cast<_Float16>(v.x);
                        adst[q * 4 + 1] = static_cast<_Float16>(v.y);
                        adst[q * 4 + 2] = static_cast<_Float16>(v.z);
                        adst[q * 4 + 3] = static_cast<_Float16>(v.w);
                    }
                } else if (r_load < cur_c16) {
                    const Half8 z = {0,0,0,0,0,0,0,0};
                    *reinterpret_cast<Half8*>(adst + 0) = z;
                    *reinterpret_cast<Half8*>(adst + 8) = z;
                }

                if (gp != nullptr && kb < n_blks_row) {
                    dequant_native_q16_to_lds<GATE_TYPE>(gp, kb, b_half, gsm, &s_W[r_load][q_load * 16]);
                } else {
                    const Half8 z = {0,0,0,0,0,0,0,0};
                    *reinterpret_cast<Half8*>(&s_W[r_load][q_load * 16 + 0]) = z;
                    *reinterpret_cast<Half8*>(&s_W[r_load][q_load * 16 + 8]) = z;
                }
                __syncthreads();

                if (w_has0) {
                    #pragma unroll 1
                    for (int ks = 0; ks < 4; ++ks) {
                        const int ko = ks * 16;
                        const Half16 b = load_half16_lds(&s_W[wave_n * 16 + lane16][ko]);
                        g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[m_base_w + lane16][ko]), b, g0);
                        if (w_has1) g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[m_base_w + 16 + lane16][ko]), b, g1);
                    }
                }
                __syncthreads();

                if (up != nullptr && kb < n_blks_row) {
                    dequant_native_q16_to_lds<UP_TYPE>(up, kb, b_half, usm, &s_W[r_load][q_load * 16]);
                } else {
                    const Half8 z = {0,0,0,0,0,0,0,0};
                    *reinterpret_cast<Half8*>(&s_W[r_load][q_load * 16 + 0]) = z;
                    *reinterpret_cast<Half8*>(&s_W[r_load][q_load * 16 + 8]) = z;
                }
                __syncthreads();

                if (w_has0) {
                    #pragma unroll 1
                    for (int ks = 0; ks < 4; ++ks) {
                        const int ko = ks * 16;
                        const Half16 b = load_half16_lds(&s_W[wave_n * 16 + lane16][ko]);
                        u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[m_base_w + lane16][ko]), b, u0);
                        if (w_has1) u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[m_base_w + 16 + lane16][ko]), b, u1);
                    }
                }
                __syncthreads();
            }
        }

        const int gn = n_base + wave_n * 16 + lane16;
        if (gn < N_ff && w_has0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = m_base_w + 2 * j + lane_hi;
                if (r < cur_c) h_out[size_t(s_slot[r]) * N_ff + gn] = silu_f32(g0[j]) * u0[j];
            }
            if (w_has1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r = m_base_w + 16 + 2 * j + lane_hi;
                    if (r < cur_c) h_out[size_t(s_slot[r]) * N_ff + gn] = silu_f32(g1[j]) * u1[j];
                }
            }
        }
        __syncthreads();
    }
}

// 2B-5. 512-Expert MoE Down WMMA (M > 8 ONLY!): M_TILE=32 (4w, 14.1 KiB LDS) & M_TILE=64 (8w, 18.9 KiB LDS)!
template <int DOWN_TYPE, bool USE_TMP>
__global__ __launch_bounds__(128, 4)
void k_native_moe_down_wmma_m32_4w(
    const uint8_t* __restrict__ w_down_exps,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ out_or_tmp,
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = int(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int n_base  = int(blockIdx.x) * 64;
    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;

    __shared__ alignas(16) _Float16 s_A[32][72];
    __shared__ alignas(16) _Float16 s_W[64][72];
    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_slot[32];
    __shared__ float   s_wt[32];

    const int r_load     = tid >> 1;
    const int h_load     = tid & 1;
    const int gn_load    = n_base + r_load;
    const uint8_t* dp    = (gn_load < N_out) ? (w_down_exps + size_t(eid) * exp_bytes + size_t(gn_load) * row_bytes) : nullptr;
    const int n_blks_row = N_ff >> 5;
    const int n_sup      = (N_ff + 127) >> 7;

    for (int c0 = 0; c0 < cnt; c0 += 32) {
        const int cur_c   = min(32, cnt - c0);
        const int cur_c16 = (cur_c + 15) & ~15;
        if (tid < cur_c) {
            const int p    = p_start + c0 + tid;
            const int t    = pair_tokens[p];
            const int flat = t * top_k + pair_slots[p];
            s_tok[tid]  = t;
            s_slot[tid] = flat;
            s_wt[tid]   = expert_weights[flat];
        }
        __syncthreads();

        Float8 a0 = {0,0,0,0,0,0,0,0}, a1 = {0,0,0,0,0,0,0,0};

        for (int sup = 0; sup < n_sup; ++sup) {
            NativeSupMeta sm = { 0u, 0u, 0.0f };
            if (dp != nullptr && (sup << 2) < n_blks_row) sm = load_native_sup_meta<DOWN_TYPE>(dp, sup);

            #pragma unroll 1
            for (int half128 = 0; half128 < 2; ++half128) {
                const int k0 = (sup << 7) + (half128 << 6);
                if (k0 >= N_ff) break;
                const int kb = (sup << 2) + half128 * 2 + h_load;

                const int a_row = tid >> 2;
                const int a_q   = (tid & 3) * 16;
                _Float16* adst  = &s_A[a_row][a_q];
                if (a_row < cur_c && k0 + a_q + 15 < N_ff) {
                    const float* hp = h_in + size_t(s_slot[a_row]) * N_ff + k0 + a_q;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 v = *reinterpret_cast<const float4*>(hp + q * 4);
                        adst[q * 4 + 0] = static_cast<_Float16>(v.x);
                        adst[q * 4 + 1] = static_cast<_Float16>(v.y);
                        adst[q * 4 + 2] = static_cast<_Float16>(v.z);
                        adst[q * 4 + 3] = static_cast<_Float16>(v.w);
                    }
                } else if (a_row < cur_c16) {
                    const Half8 z = {0,0,0,0,0,0,0,0};
                    *reinterpret_cast<Half8*>(adst + 0) = z;
                    *reinterpret_cast<Half8*>(adst + 8) = z;
                }

                if (dp != nullptr && kb < n_blks_row) {
                    dequant_native_sub32_to_lds<DOWN_TYPE>(dp, kb, sm, &s_W[r_load][h_load * 32]);
                } else {
                    const Half8 z = {0,0,0,0,0,0,0,0};
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_W[r_load][h_load * 32 + q * 8]) = z;
                }
                __syncthreads();

                #pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 16;
                    const Half16 b = load_half16_lds(&s_W[wave * 16 + lane16][ko]);
                    a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[lane16][ko]), b, a0);
                    if (cur_c > 16) a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[16 + lane16][ko]), b, a1);
                }
                __syncthreads();
            }
        }

        const int gn = n_base + wave * 16 + lane16;
        if (gn < N_out) {
            auto wm16 = [&](int ro, Float8 av) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r = ro + 2 * j + lane_hi;
                    if (r < cur_c) {
                        const float val = av[j] * s_wt[r];
                        if constexpr (USE_TMP) out_or_tmp[size_t(s_slot[r]) * N_out + gn] = val;
                        else                   atomicAdd(&out_or_tmp[size_t(s_tok[r]) * N_out + gn], val);
                    }
                }
            };
            wm16(0, a0);
            if (cur_c > 16) wm16(16, a1);
        }
        __syncthreads();
    }
}

template <int DOWN_TYPE, bool USE_TMP>
__global__ __launch_bounds__(256, 3)
void k_native_moe_down_wmma_m64_8w(
    const uint8_t* __restrict__ w_down_exps,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ out_or_tmp,
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = int(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int n_base  = int(blockIdx.x) * 64;
    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 2;
    const int wave_n  = wave & 3;

    __shared__ alignas(16) _Float16 s_A[64][72];
    __shared__ alignas(16) _Float16 s_W[64][72];
    __shared__ int32_t s_tok[64];
    __shared__ int32_t s_slot[64];
    __shared__ float   s_wt[64];

    const int r_load     = tid >> 2;
    const int q_load     = tid & 3;
    const int b_sub      = (tid >> 1) & 1;
    const int b_half     = tid & 1;
    const int gn_load    = n_base + r_load;
    const uint8_t* dp    = (gn_load < N_out) ? (w_down_exps + size_t(eid) * exp_bytes + size_t(gn_load) * row_bytes) : nullptr;
    const int n_blks_row = N_ff >> 5;
    const int n_sup      = (N_ff + 127) >> 7;

    for (int c0 = 0; c0 < cnt; c0 += 64) {
        const int cur_c   = min(64, cnt - c0);
        const int cur_c16 = (cur_c + 15) & ~15;
        if (tid < cur_c) {
            const int p    = p_start + c0 + tid;
            const int t    = pair_tokens[p];
            const int flat = t * top_k + pair_slots[p];
            s_tok[tid]  = t;
            s_slot[tid] = flat;
            s_wt[tid]   = expert_weights[flat];
        }
        __syncthreads();

        Float8 a0 = {0,0,0,0,0,0,0,0}, a1 = {0,0,0,0,0,0,0,0};
        const int m_base_w = wave_m * 32;
        const bool w_has0  = (m_base_w < cur_c);
        const bool w_has1  = (m_base_w + 16 < cur_c);

        for (int sup = 0; sup < n_sup; ++sup) {
            NativeSupMeta sm = { 0u, 0u, 0.0f };
            if (dp != nullptr && (sup << 2) < n_blks_row) sm = load_native_sup_meta<DOWN_TYPE>(dp, sup);

            #pragma unroll 1
            for (int half128 = 0; half128 < 2; ++half128) {
                const int k0 = (sup << 7) + (half128 << 6);
                if (k0 >= N_ff) break;
                const int kb = (sup << 2) + half128 * 2 + b_sub;

                _Float16* adst = &s_A[r_load][q_load * 16];
                if (r_load < cur_c && k0 + q_load * 16 + 15 < N_ff) {
                    const float* hp = h_in + size_t(s_slot[r_load]) * N_ff + k0 + q_load * 16;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 v = *reinterpret_cast<const float4*>(hp + q * 4);
                        adst[q * 4 + 0] = static_cast<_Float16>(v.x);
                        adst[q * 4 + 1] = static_cast<_Float16>(v.y);
                        adst[q * 4 + 2] = static_cast<_Float16>(v.z);
                        adst[q * 4 + 3] = static_cast<_Float16>(v.w);
                    }
                } else if (r_load < cur_c16) {
                    const Half8 z = {0,0,0,0,0,0,0,0};
                    *reinterpret_cast<Half8*>(adst + 0) = z;
                    *reinterpret_cast<Half8*>(adst + 8) = z;
                }

                if (dp != nullptr && kb < n_blks_row) {
                    dequant_native_q16_to_lds<DOWN_TYPE>(dp, kb, b_half, sm, &s_W[r_load][q_load * 16]);
                } else {
                    const Half8 z = {0,0,0,0,0,0,0,0};
                    *reinterpret_cast<Half8*>(&s_W[r_load][q_load * 16 + 0]) = z;
                    *reinterpret_cast<Half8*>(&s_W[r_load][q_load * 16 + 8]) = z;
                }
                __syncthreads();

                if (w_has0) {
                    #pragma unroll 1
                    for (int ks = 0; ks < 4; ++ks) {
                        const int ko = ks * 16;
                        const Half16 b = load_half16_lds(&s_W[wave_n * 16 + lane16][ko]);
                        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[m_base_w + lane16][ko]), b, a0);
                        if (w_has1) a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[m_base_w + 16 + lane16][ko]), b, a1);
                    }
                }
                __syncthreads();
            }
        }

        const int gn = n_base + wave_n * 16 + lane16;
        if (gn < N_out && w_has0) {
            auto wm16 = [&](int ro, Float8 av) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r = ro + 2 * j + lane_hi;
                    if (r < cur_c) {
                        const float val = av[j] * s_wt[r];
                        if constexpr (USE_TMP) out_or_tmp[size_t(s_slot[r]) * N_out + gn] = val;
                        else                   atomicAdd(&out_or_tmp[size_t(s_tok[r]) * N_out + gn], val);
                    }
                }
            };
            wm16(m_base_w, a0);
            if (w_has1) wm16(m_base_w + 16, a1);
        }
        __syncthreads();
    }
}

// Prefill Reduce + Shared-Expert Gate Add (M > 8): 1 WG per token -> reads x[m] ONCE instead of 10x!
__global__ __launch_bounds__(256)
void k_native_moe_reduce_and_shexp_prefill(
    const float* __restrict__ down_tmp,
    const float* __restrict__ x_opt,
    const void* __restrict__ w_shexp_gate_opt,
    int shexp_gate_type,
    const float* __restrict__ shexp_out_opt,
    float* __restrict__ out,
    int N_out,
    int top_k
) {
    const int m    = int(blockIdx.x);
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[8];
    __shared__ float s_gate;

    if (shexp_out_opt != nullptr) {
        if (w_shexp_gate_opt != nullptr && x_opt != nullptr) {
            float dot = 0.0f;
            const float* xm = x_opt + size_t(m) * N_out;
            for (int k = tid; k < N_out; k += 256) {
                float wv = 0.0f;
                if (shexp_gate_type == 0)      wv = static_cast<const float*>(w_shexp_gate_opt)[k];
                else if (shexp_gate_type == 1) wv = fp16_to_f32(static_cast<const uint16_t*>(w_shexp_gate_opt)[k]);
                else                           wv = bf16_to_f32(static_cast<const uint16_t*>(w_shexp_gate_opt)[k]);
                dot = fmaf(xm[k], wv, dot);
            }
            dot = wave32_sum(dot);
            if (lane == 0) s_red[wave] = dot;
            __syncthreads();
            if (wave == 0) {
                float tot = (lane < 8) ? s_red[lane] : 0.0f;
                tot = wave32_sum(tot);
                if (lane == 0) s_gate = sigmoid_f32(tot);
            }
        } else if (tid == 0) {
            s_gate = 1.0f;
        }
    } else if (tid == 0) {
        s_gate = 0.0f;
    }
    __syncthreads();

    const float gate_val = s_gate;
    float* out_m         = out + size_t(m) * N_out;
    const float* shexp_m = (shexp_out_opt != nullptr) ? (shexp_out_opt + size_t(m) * N_out) : nullptr;

    if (down_tmp != nullptr) {
        const float* tmp_m = down_tmp + size_t(m) * top_k * N_out;
        for (int d = tid; d < N_out; d += 256) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) acc += tmp_m[size_t(k) * N_out + d];
            if (shexp_m != nullptr) acc = fmaf(gate_val, shexp_m[d], acc);
            out_m[d] = acc;
        }
    } else if (shexp_m != nullptr) {
        for (int d = tid; d < N_out; d += 256) {
            out_m[d] = fmaf(gate_val, shexp_m[d], out_m[d]);
        }
    }
}

// ============================================================================
// 3. Persistent Zero-Write LM-Head Argmax (Sub32 sudot4) & Logits Argmax (102..105)
// ============================================================================
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_native_lm_head_argmax_stage1(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    ArgmaxPair* __restrict__ partials,
    int M,
    int V,
    int K,
    size_t row_stride_bytes
) {
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int qw    = tid >> 3; // 0..31 quarter-waves = 32 rows/iter!
    const int lane8 = tid & 7;  // 0..7 sub-blocks inside 256-elem tile

    __shared__ alignas(16) uint4  s_xlo[M_MAX][8];
    __shared__ alignas(16) uint4  s_xhi[M_MAX][8];
    __shared__ alignas(8)  float2 s_xds[M_MAX][8];
    __shared__ ArgmaxPair s_qw_best[M_MAX][32];

    float    best_v[M_MAX];
    uint32_t best_i[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        best_v[t] = -FLT_MAX;
        best_i[t] = 0xFFFFFFFFu;
    }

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
            if (wave < M) {
                quantize_tile_sub32_wave32<8>(x + size_t(wave) * K, tile * 8, K, lane,
                    s_xlo[wave], s_xhi[wave], s_xds[wave]);
            }
            const int kb = tile * 8 + lane8;
            const NativeSub32W w = (has && kb < n_blks_row)
                ? load_native_sub32<QTYPE>(row_ptr, kb)
                : NativeSub32W{make_uint4(0,0,0,0), make_uint4(0,0,0,0), 0.0f, 0.0f};
            __syncthreads();

            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    acc[t] = dot_native_sub32(w, s_xlo[t][lane8], s_xhi[t][lane8], s_xds[t][lane8], acc[t]);
                }
            }
            __syncthreads();
        }

        if (has) {
            const uint32_t urow = static_cast<uint32_t>(row);
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const float val = quarterwave8_sum(acc[t]);
                    if (lane8 == 0 && ((val > best_v[t]) || (val == best_v[t] && urow < best_i[t]))) {
                        best_v[t] = val;
                        best_i[t] = urow;
                    }
                }
            }
        }
    }

    if (lane8 == 0) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            s_qw_best[t][qw] = { best_v[t], best_i[t] };
        }
    }
    __syncthreads();

    if (wave < M) {
        const ArgmaxPair p = s_qw_best[wave][lane];
        float    bv = p.val;
        uint32_t bi = p.id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float    ov = __shfl_xor(bv, off, WAVE_SIZE);
            const uint32_t oi = __shfl_xor(bi, off, WAVE_SIZE);
            if ((ov > bv) || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            partials[size_t(wave) * gridDim.x + blockIdx.x] = { bv, bi };
        }
    }
}

__global__ __launch_bounds__(256)
void k_native_argmax_stage2(
    const ArgmaxPair* __restrict__ partials,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals_opt,
    int n_wgs
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float    bv = -FLT_MAX;
    uint32_t bi = 0xFFFFFFFFu;
    const ArgmaxPair* row = partials + size_t(m) * n_wgs;
    for (int i = tid; i < n_wgs; i += 256) {
        const ArgmaxPair p = row[i];
        if ((p.val > bv) || (p.val == bv && p.id < bi)) { bv = p.val; bi = p.id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    ov = __shfl_xor(bv, off, WAVE_SIZE);
        const uint32_t oi = __shfl_xor(bi, off, WAVE_SIZE);
        if ((ov > bv) || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ ArgmaxPair s_w[8];
    if (lane == 0) s_w[wave] = { bv, bi };
    __syncthreads();
    if (tid == 0) {
        ArgmaxPair best = s_w[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if ((s_w[w].val > best.val) || (s_w[w].val == best.val && s_w[w].id < best.id)) best = s_w[w];
        }
        out_ids[m] = best.id;
        if (out_vals_opt != nullptr) out_vals_opt[m] = best.val;
    }
}

__global__ __launch_bounds__(256)
void k_native_argmax_from_logits(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals_opt,
    int V
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* row = logits + size_t(m) * V;
    float    bv = -FLT_MAX;
    uint32_t bi = 0xFFFFFFFFu;
    for (int v = tid; v < V; v += 256) {
        const float val = row[v];
        const uint32_t uv = static_cast<uint32_t>(v);
        if ((val > bv) || (val == bv && uv < bi)) { bv = val; bi = uv; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    ov = __shfl_xor(bv, off, WAVE_SIZE);
        const uint32_t oi = __shfl_xor(bi, off, WAVE_SIZE);
        if ((ov > bv) || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ ArgmaxPair s_w[8];
    if (lane == 0) s_w[wave] = { bv, bi };
    __syncthreads();
    if (tid == 0) {
        ArgmaxPair best = s_w[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if ((s_w[w].val > best.val) || (s_w[w].val == best.val && s_w[w].id < best.id)) best = s_w[w];
        }
        out_ids[m] = best.id;
        if (out_vals_opt != nullptr) out_vals_opt[m] = best.val;
    }
}

// ============================================================================
// 4. Roofline 512xTop-10 Grouped Coalesced MoE (ALL 4 Native Types: 102..105)
//    4A. Top Fusion #1A: Gate+Up+SwiGLU -> direct h_q8_1 (1 WG = 32 rows = 1 Q8_1 blk!)
//    4B. Top Fusion #1B: 16-lane Half-Wave sudot4 Down (N_ff=640 = 5 exact full steps!)
//    4C. Backward-compatible FP32 h_out/h_in MoE (upgraded to hw16 down + multi-WG reduce!)
// ============================================================================

template <int QTYPE, int C_TILE, bool X_IS_Q8_1>
__global__ __launch_bounds__(256)
void k_native_moe_gate_up_to_q8_1(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const void* __restrict__ x_any,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    qwen4_block_q8_1_t* __restrict__ h_q8_1_out,
    int N_ff,
    int K,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = blockIdx.y;
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int tid    = threadIdx.x;
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int b_loc  = lane >> 2;
    const int j      = lane & 3;
    const int blk_ff = blockIdx.x;             // 0 .. N_ff/32 - 1
    const int row0   = blk_ff * 32 + wave * 4; // 8 waves x 4 rows = 32 contiguous rows/WG!

    const uint8_t* g_base = w_gate_exps + size_t(eid) * exp_bytes;
    const uint8_t* u_base = w_up_exps   + size_t(eid) * exp_bytes;
    const uint8_t* gptr[4];
    const uint8_t* uptr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int gr = min(row0 + r, N_ff - 1);
        gptr[r] = g_base + size_t(gr) * row_bytes;
        uptr[r] = u_base + size_t(gr) * row_bytes;
    }

    const int n_tiles    = (K + 255) >> 8;
    const int n_blks_row = K >> 5;
    const int n_h_blks   = N_ff >> 5;
    __shared__ float s_h[C_TILE][32];

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);
        int tok[C_TILE], slot[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const int p = p_start + c0 + c;
                const int t = pair_tokens[p];
                tok[c]  = t;
                slot[c] = t * top_k + pair_slots[p];
            } else { tok[c] = 0; slot[c] = -1; }
        }

        float ga[4][C_TILE], ua[4][C_TILE];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) { ga[r][c] = 0.0f; ua[r][c] = 0.0f; }

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int kb = tile * 8 + b_loc;
            NativeLaneW8 lwg[4], lwu[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                lwg[r] = load_native_lane_w8<QTYPE>(gptr[r], tile, K, lane);
                lwu[r] = load_native_lane_w8<QTYPE>(uptr[r], tile, K, lane);
            }

            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c && kb < n_blks_row) {
                    if constexpr (X_IS_Q8_1) {
                        const auto& xb = static_cast<const qwen4_block_q8_1_t*>(x_any)[size_t(tok[c]) * n_blks_row + kb];
                        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(xb.qs);
                        const uint32_t xlo = q32[j], xhi = q32[4 + j];
                        const float dx = xb.d, sx = xb.s;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int32_t dg = dot4_i8(lwg[r].q_lo, xlo, 0);
                            dg         = dot4_i8(lwg[r].q_hi, xhi, dg);
                            float g    = fmaf(lwg[r].d * dx, float(dg), ga[r][c]);
                            if (j == 0) g = fmaf(lwg[r].m, sx, g);
                            ga[r][c] = g;

                            int32_t du = dot4_i8(lwu[r].q_lo, xlo, 0);
                            du         = dot4_i8(lwu[r].q_hi, xhi, du);
                            float u_v  = fmaf(lwu[r].d * dx, float(du), ua[r][c]);
                            if (j == 0) u_v = fmaf(lwu[r].m, sx, u_v);
                            ua[r][c] = u_v;
                        }
                    } else {
                        const float* xf = static_cast<const float*>(x_any) + size_t(tok[c]) * K + kb * 32 + j * 4;
                        const float4 x0 = *reinterpret_cast<const float4*>(xf);
                        const float4 x1 = *reinterpret_cast<const float4*>(xf + 16);
                        const float sx  = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            float dg = fmaf(float((lwg[r].q_lo >>  0) & 0x1Fu), x0.x,
                                       fmaf(float((lwg[r].q_lo >>  8) & 0x1Fu), x0.y,
                                       fmaf(float((lwg[r].q_lo >> 16) & 0x1Fu), x0.z,
                                            float((lwg[r].q_lo >> 24) & 0x1Fu) * x0.w)));
                            dg       = fmaf(float((lwg[r].q_hi >>  0) & 0x1Fu), x1.x,
                                       fmaf(float((lwg[r].q_hi >>  8) & 0x1Fu), x1.y,
                                       fmaf(float((lwg[r].q_hi >> 16) & 0x1Fu), x1.z,
                                       fmaf(float((lwg[r].q_hi >> 24) & 0x1Fu), x1.w, dg))));
                            ga[r][c] = fmaf(lwg[r].d, dg, fmaf(lwg[r].m, sx, ga[r][c]));

                            float du = fmaf(float((lwu[r].q_lo >>  0) & 0x1Fu), x0.x,
                                       fmaf(float((lwu[r].q_lo >>  8) & 0x1Fu), x0.y,
                                       fmaf(float((lwu[r].q_lo >> 16) & 0x1Fu), x0.z,
                                            float((lwu[r].q_lo >> 24) & 0x1Fu) * x0.w)));
                            du       = fmaf(float((lwu[r].q_hi >>  0) & 0x1Fu), x1.x,
                                       fmaf(float((lwu[r].q_hi >>  8) & 0x1Fu), x1.y,
                                       fmaf(float((lwu[r].q_hi >> 16) & 0x1Fu), x1.z,
                                       fmaf(float((lwu[r].q_hi >> 24) & 0x1Fu), x1.w, du))));
                            ua[r][c] = fmaf(lwu[r].d, du, fmaf(lwu[r].m, sx, ua[r][c]));
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int gr = row0 + r;
            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c) {
                    const float gv = wave32_sum(ga[r][c]);
                    const float uv = wave32_sum(ua[r][c]);
                    if (lane == 0) {
                        s_h[c][wave * 4 + r] = (gr < N_ff) ? (silu_f32(gv) * uv) : 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        if (wave < cur_c && blk_ff < n_h_blks) {
            const float v    = s_h[wave][lane];
            const float amax = wave32_max(fabsf(v));
            const float d    = amax * (1.0f / 127.0f);
            const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(v * invd))));
            const float s    = d * wave32_sum(static_cast<float>(qi));
            qwen4_block_q8_1_t& dst = h_q8_1_out[size_t(slot[wave]) * n_h_blks + blk_ff];
            dst.qs[lane] = static_cast<int8_t>(qi);
            if (lane == 0) { dst.d = d; dst.s = s; }
        }
        __syncthreads();
    }
}

// 16-Lane Half-Wave Down Projection (128 weights/step -> N_ff=640 = EXACT 5 full steps, 100% active lanes!)
// Supports BOTH pre-quantized h_q8_1 (H_IS_Q8_1=true -> hardware sudot4!) AND FP32 h_in (H_IS_Q8_1=false)!
template <int QTYPE, int C_TILE, bool H_IS_Q8_1, bool USE_TMP>
__global__ __launch_bounds__(256)
void k_native_moe_down_hw16(
    const uint8_t* __restrict__ w_down_exps,
    const void* __restrict__ h_any,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ out_or_tmp,
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = blockIdx.y;
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int tid    = threadIdx.x;
    const int hw     = tid >> 4;   // 0..15 half-waves per WG
    const int lane16 = tid & 15;   // 0..15 -> 16 lanes = 128 weights (4 x 32-elem sub-blocks)!
    const int sb     = lane16 >> 2;
    const int j      = lane16 & 3;
    const int row0   = (blockIdx.x * 16 + hw) * 2;
    if (row0 >= N_out) return;
    const bool has1  = (row0 + 1 < N_out);

    const uint8_t* d0 = w_down_exps + size_t(eid) * exp_bytes + size_t(row0) * row_bytes;
    const uint8_t* d1 = has1 ? (d0 + row_bytes) : d0;
    const int n_steps    = (N_ff + 127) >> 7;
    const int n_blks_row = N_ff >> 5;

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);
        int tok[C_TILE], slot[C_TILE];
        float wt[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const int p = p_start + c0 + c;
                const int t = pair_tokens[p];
                const int f = t * top_k + pair_slots[p];
                tok[c] = t; slot[c] = f; wt[c] = expert_weights[f];
            } else { tok[c] = 0; slot[c] = -1; wt[c] = 0.0f; }
        }

        float a0[C_TILE], a1[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }

        for (int step = 0; step < n_steps; ++step) {
            const int kb = step * 4 + sb;
            const NativeLaneW8 w0 = load_native_hw16_w8<QTYPE>(d0, step, N_ff, lane16);
            const NativeLaneW8 w1 = load_native_hw16_w8<QTYPE>(d1, step, N_ff, lane16);

            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c && kb < n_blks_row) {
                    if constexpr (H_IS_Q8_1) {
                        const auto& hb = static_cast<const qwen4_block_q8_1_t*>(h_any)[size_t(slot[c]) * n_blks_row + kb];
                        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(hb.qs);
                        const uint32_t hlo = q32[j], hhi = q32[4 + j];
                        const float dh = hb.d, sh = hb.s;

                        int32_t d_0 = dot4_i8(w0.q_lo, hlo, 0); d_0 = dot4_i8(w0.q_hi, hhi, d_0);
                        float v0 = fmaf(w0.d * dh, float(d_0), a0[c]);
                        if (j == 0) v0 = fmaf(w0.m, sh, v0);
                        a0[c] = v0;

                        int32_t d_1 = dot4_i8(w1.q_lo, hlo, 0); d_1 = dot4_i8(w1.q_hi, hhi, d_1);
                        float v1 = fmaf(w1.d * dh, float(d_1), a1[c]);
                        if (j == 0) v1 = fmaf(w1.m, sh, v1);
                        a1[c] = v1;
                    } else {
                        const float* hf = static_cast<const float*>(h_any) + size_t(slot[c]) * N_ff + kb * 32 + j * 4;
                        const float4 x0 = *reinterpret_cast<const float4*>(hf);
                        const float4 x1 = *reinterpret_cast<const float4*>(hf + 16);
                        const float sx  = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                        auto acc_f = [&](const NativeLaneW8& lw, float a) {
                            float dot = fmaf(float((lw.q_lo >>  0) & 0x1Fu), x0.x,
                                        fmaf(float((lw.q_lo >>  8) & 0x1Fu), x0.y,
                                        fmaf(float((lw.q_lo >> 16) & 0x1Fu), x0.z,
                                             float((lw.q_lo >> 24) & 0x1Fu) * x0.w)));
                            dot       = fmaf(float((lw.q_hi >>  0) & 0x1Fu), x1.x,
                                        fmaf(float((lw.q_hi >>  8) & 0x1Fu), x1.y,
                                        fmaf(float((lw.q_hi >> 16) & 0x1Fu), x1.z,
                                        fmaf(float((lw.q_hi >> 24) & 0x1Fu), x1.w, dot))));
                            return fmaf(lw.d, dot, fmaf(lw.m, sx, a));
                        };
                        a0[c] = acc_f(w0, a0[c]);
                        a1[c] = acc_f(w1, a1[c]);
                    }
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const float v0 = halfwave16_sum(a0[c]) * wt[c];
                const float v1 = halfwave16_sum(a1[c]) * wt[c];
                if (lane16 == 0) {
                    if constexpr (USE_TMP) {
                        float* dst = out_or_tmp + size_t(slot[c]) * N_out;
                        dst[row0] = v0;
                        if (has1) dst[row0 + 1] = v1;
                    } else {
                        float* dst = out_or_tmp + size_t(tok[c]) * N_out;
                        atomicAdd(&dst[row0], v0);
                        if (has1) atomicAdd(&dst[row0 + 1], v1);
                    }
                }
            }
        }
    }
}

// Backward-compatible Gate+Up+SwiGLU -> FP32 h_out (ALL 4 native types, zero-LDS, zero-barrier!)
template <int GATE_TYPE, int UP_TYPE, int C_TILE, bool PREQUANT>
__global__ __launch_bounds__(256)
void k_native_moe_gate_up_fast(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const void* __restrict__ x_any,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ h_out,
    int N_ff,
    int K,
    int top_k,
    size_t gate_row_bytes,
    size_t gate_exp_bytes,
    size_t up_row_bytes,
    size_t up_exp_bytes
) {
    const int u = blockIdx.y;
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int wave  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int b_loc = lane >> 2;
    const int j     = lane & 3;
    const int row0  = (blockIdx.x * 8 + wave) * 2;
    if (row0 >= N_ff) return;
    const bool has1 = (row0 + 1 < N_ff);

    const uint8_t* g0 = w_gate_exps + size_t(eid) * gate_exp_bytes + size_t(row0) * gate_row_bytes;
    const uint8_t* u0 = w_up_exps   + size_t(eid) * up_exp_bytes   + size_t(row0) * up_row_bytes;
    const uint8_t* g1 = has1 ? (g0 + gate_row_bytes) : g0;
    const uint8_t* u1 = has1 ? (u0 + up_row_bytes)   : u0;
    const int n_tiles    = (K + 255) >> 8;
    const int n_blks_row = K >> 5;

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);
        int tok[C_TILE], slot[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const int p = p_start + c0 + c;
                const int t = pair_tokens[p];
                tok[c]  = t;
                slot[c] = t * top_k + pair_slots[p];
            } else { tok[c] = 0; slot[c] = -1; }
        }

        float ga0[C_TILE], ga1[C_TILE], ua0[C_TILE], ua1[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) { ga0[c] = 0; ga1[c] = 0; ua0[c] = 0; ua1[c] = 0; }

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int kb = tile * 8 + b_loc;
            const NativeLaneW8 wg0 = load_native_lane_w8<GATE_TYPE>(g0, tile, K, lane);
            const NativeLaneW8 wu0 = load_native_lane_w8<UP_TYPE>(u0, tile, K, lane);
            const NativeLaneW8 wg1 = load_native_lane_w8<GATE_TYPE>(g1, tile, K, lane);
            const NativeLaneW8 wu1 = load_native_lane_w8<UP_TYPE>(u1, tile, K, lane);

            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c && kb < n_blks_row) {
                    if constexpr (PREQUANT) {
                        const auto& xb = static_cast<const qwen4_block_q8_1_t*>(x_any)[size_t(tok[c]) * n_blks_row + kb];
                        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(xb.qs);
                        const uint32_t xlo = q32[j], xhi = q32[4 + j];
                        const float dx = xb.d, sx = xb.s;
                        auto acc_fn = [&](const NativeLaneW8& lw, float a) {
                            int32_t id = dot4_i8(lw.q_lo, xlo, 0);
                            id = dot4_i8(lw.q_hi, xhi, id);
                            a = fmaf(lw.d * dx, float(id), a);
                            if (j == 0) a = fmaf(lw.m, sx, a);
                            return a;
                        };
                        ga0[c] = acc_fn(wg0, ga0[c]); ua0[c] = acc_fn(wu0, ua0[c]);
                        ga1[c] = acc_fn(wg1, ga1[c]); ua1[c] = acc_fn(wu1, ua1[c]);
                    } else {
                        const float* xf = static_cast<const float*>(x_any) + size_t(tok[c]) * K + kb * 32 + j * 4;
                        const float4 x0 = *reinterpret_cast<const float4*>(xf);
                        const float4 x1 = *reinterpret_cast<const float4*>(xf + 16);
                        const float sx  = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                        auto acc_f = [&](const NativeLaneW8& lw, float a) {
                            float dot = fmaf(float((lw.q_lo >>  0) & 0x1Fu), x0.x,
                                        fmaf(float((lw.q_lo >>  8) & 0x1Fu), x0.y,
                                        fmaf(float((lw.q_lo >> 16) & 0x1Fu), x0.z,
                                             float((lw.q_lo >> 24) & 0x1Fu) * x0.w)));
                            dot       = fmaf(float((lw.q_hi >>  0) & 0x1Fu), x1.x,
                                        fmaf(float((lw.q_hi >>  8) & 0x1Fu), x1.y,
                                        fmaf(float((lw.q_hi >> 16) & 0x1Fu), x1.z,
                                        fmaf(float((lw.q_hi >> 24) & 0x1Fu), x1.w, dot))));
                            return fmaf(lw.d, dot, fmaf(lw.m, sx, a));
                        };
                        ga0[c] = acc_f(wg0, ga0[c]); ua0[c] = acc_f(wu0, ua0[c]);
                        ga1[c] = acc_f(wg1, ga1[c]); ua1[c] = acc_f(wu1, ua1[c]);
                    }
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const float gv0 = wave32_sum(ga0[c]), uv0 = wave32_sum(ua0[c]);
                const float gv1 = wave32_sum(ga1[c]), uv1 = wave32_sum(ua1[c]);
                if (lane == 0) {
                    float* hr = h_out + size_t(slot[c]) * N_ff;
                    hr[row0] = silu_f32(gv0) * uv0;
                    if (has1) hr[row0 + 1] = silu_f32(gv1) * uv1;
                }
            }
        }
    }
}

// Multi-WG Reduce + Shared-Expert Sigmoid Gate Add: grid(ceil(N_out/256), M), block(256)
// Eliminates the 1-WG M=1 reduce bottleneck (10x more parallel for N_out=2560)!
__global__ __launch_bounds__(256)
void k_native_moe_reduce_and_shexp(
    const float* __restrict__ down_tmp,
    const float* __restrict__ x_opt,
    const void* __restrict__ w_shexp_gate_opt,
    int shexp_gate_type,
    const float* __restrict__ shexp_out_opt,
    float* __restrict__ out,
    int N_out,
    int top_k
) {
    const int d    = blockIdx.x * 256 + threadIdx.x;
    const int m    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[8];
    __shared__ float s_gate;

    if (shexp_out_opt != nullptr) {
        if (w_shexp_gate_opt != nullptr && x_opt != nullptr) {
            float dot = 0.0f;
            const float* xm = x_opt + size_t(m) * N_out;
            for (int k = tid; k < N_out; k += 256) {
                float wv = 0.0f;
                if (shexp_gate_type == 0)      wv = static_cast<const float*>(w_shexp_gate_opt)[k];
                else if (shexp_gate_type == 1) wv = fp16_to_f32(static_cast<const uint16_t*>(w_shexp_gate_opt)[k]);
                else                           wv = bf16_to_f32(static_cast<const uint16_t*>(w_shexp_gate_opt)[k]);
                dot = fmaf(xm[k], wv, dot);
            }
            dot = wave32_sum(dot);
            if (lane == 0) s_red[wave] = dot;
            __syncthreads();
            if (wave == 0) {
                float tot = (lane < 8) ? s_red[lane] : 0.0f;
                tot = wave32_sum(tot);
                if (lane == 0) s_gate = sigmoid_f32(tot);
            }
        } else if (tid == 0) {
            s_gate = 1.0f;
        }
    } else if (tid == 0) {
        s_gate = 0.0f;
    }
    __syncthreads();

    if (d >= N_out) return;
    const float gate_val = s_gate;
    float* out_m = out + size_t(m) * N_out;
    const float* shexp_m = (shexp_out_opt != nullptr) ? (shexp_out_opt + size_t(m) * N_out) : nullptr;

    if (down_tmp != nullptr) {
        const float* tmp_m = down_tmp + size_t(m) * top_k * N_out;
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) acc += tmp_m[size_t(k) * N_out + d];
        if (shexp_m != nullptr) acc = fmaf(gate_val, shexp_m[d], acc);
        out_m[d] = acc;
    } else if (shexp_m != nullptr) {
        out_m[d] = fmaf(gate_val, shexp_m[d], out_m[d]);
    }
}

// ============================================================================
// Typed Launch Helpers (Dispatching ALL 4 Native Types 102, 103, 104, 105)
// ============================================================================
template <int QTYPE, bool PREQUANT>
int launch_native_gemm_typed(
    const void* w,
    const void* x_any,
    float* out,
    int M,
    int N,
    int K,
    size_t row_stride,
    int add_residual,
    hipStream_t st
) {
    const auto* w_u8 = static_cast<const uint8_t*>(w);
    constexpr int RPW_M1 = (QTYPE == QWEN4_TYPE_ABYSS_Q4_128Z6 || QTYPE == QWEN4_TYPE_ABYSS_Q5_128Z6) ? 2 : 4;

    if (PREQUANT || M <= 8 || N <= 16) {
        const size_t x_row_elems = PREQUANT ? size_t(K / 32) : size_t(K);
        const size_t x_elem_sz   = PREQUANT ? sizeof(qwen4_block_q8_1_t) : sizeof(float);

        if constexpr (QTYPE == QWEN4_TYPE_ABYSS_Q4_G32 || QTYPE == QWEN4_TYPE_ABYSS_Q5_G32) {
            if (K <= 512 && (K & 63) == 0) {
                const int grid = (N + 31) / 32;
                for (int m0 = 0; m0 < M; m0 += 8) {
                    const int mc = (M - m0 < 8) ? (M - m0) : 8;
                    float* om = out + size_t(m0) * N;
                    if constexpr (PREQUANT) {
                        const auto* xm = static_cast<const qwen4_block_q8_1_t*>(x_any) + size_t(m0) * x_row_elems;
                        if (mc == 1)      hipLaunchKernelGGL((k_native_decode_shortk_q8_1<QTYPE, 1>), dim3(grid), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                        else if (mc <= 4) hipLaunchKernelGGL((k_native_decode_shortk_q8_1<QTYPE, 4>), dim3(grid), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                        else              hipLaunchKernelGGL((k_native_decode_shortk_q8_1<QTYPE, 8>), dim3(grid), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                    } else {
                        const float* xm = static_cast<const float*>(x_any) + size_t(m0) * K;
                        if (mc == 1)      hipLaunchKernelGGL((k_native_decode_shortk_f32<QTYPE, 1>), dim3(grid), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                        else if (mc <= 4) hipLaunchKernelGGL((k_native_decode_shortk_f32<QTYPE, 4>), dim3(grid), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                        else              hipLaunchKernelGGL((k_native_decode_shortk_f32<QTYPE, 8>), dim3(grid), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                    }
                }
                return static_cast<int>(hipGetLastError());
            }
        }

        // Exact 128-elem step path for K <= 1024, K % 128 == 0, N >= 1024 (e.g. shexp_down N=2560, K=640!)
        if (K <= 1024 && (K & 127) == 0 && N >= 1024) {
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = (M - m0 < 8) ? (M - m0) : 8;
                const void* xm = static_cast<const uint8_t*>(x_any) + size_t(m0) * x_row_elems * x_elem_sz;
                float* om = out + size_t(m0) * N;
                if (mc == 1) {
                    hipLaunchKernelGGL((k_native_decode_hw16_m1<QTYPE, PREQUANT>),
                        dim3((N + 15) / 16), dim3(256), 0, st, w_u8, xm, om, N, K, row_stride, add_residual);
                } else if (mc <= 4) {
                    hipLaunchKernelGGL((k_native_decode_sub32_k128<QTYPE, 4, PREQUANT>),
                        dim3((N + 31) / 32), dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                } else {
                    hipLaunchKernelGGL((k_native_decode_sub32_k128<QTYPE, 8, PREQUANT>),
                        dim3((N + 31) / 32), dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                }
            }
            return static_cast<int>(hipGetLastError());
        }

        // Deterministic Zero-Atomic Small-N Paths (N < 2560 -> 0 Split-K, 0 atomicAdd, 0 hipMemset!)
        if (N <= 192) {
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = (M - m0 < 8) ? (M - m0) : 8;
                const void* xm = static_cast<const uint8_t*>(x_any) + size_t(m0) * x_row_elems * x_elem_sz;
                float* om = out + size_t(m0) * N;
                if (mc == 1)      hipLaunchKernelGGL((k_native_decode_1row_sub32<QTYPE, 1, PREQUANT>), dim3(N), dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                else if (mc <= 4) hipLaunchKernelGGL((k_native_decode_1row_sub32<QTYPE, 4, PREQUANT>), dim3(N), dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                else              hipLaunchKernelGGL((k_native_decode_1row_sub32<QTYPE, 8, PREQUANT>), dim3(N), dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            }
            return static_cast<int>(hipGetLastError());
        }
        if (N < 2560) {
            const int g4 = (N + 3) / 4;
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = (M - m0 < 8) ? (M - m0) : 8;
                const void* xm = static_cast<const uint8_t*>(x_any) + size_t(m0) * x_row_elems * x_elem_sz;
                float* om = out + size_t(m0) * N;
                if (mc == 1)      hipLaunchKernelGGL((k_native_decode_4row_sub32<QTYPE, 1, PREQUANT>), dim3(g4), dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                else if (mc <= 4) hipLaunchKernelGGL((k_native_decode_4row_sub32<QTYPE, 4, PREQUANT>), dim3(g4), dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                else              hipLaunchKernelGGL((k_native_decode_4row_sub32<QTYPE, 8, PREQUANT>), dim3(g4), dim3(128), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            }
            return static_cast<int>(hipGetLastError());
        }

        // Large-N Path (N >= 2560 -> base_wgs >= 80, split_k == 1, 0 atomicAdd, 0 hipMemset!)
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = (M - m0 < 8) ? (M - m0) : 8;
            const void* xm = static_cast<const uint8_t*>(x_any) + size_t(m0) * x_row_elems * x_elem_sz;
            float* om = out + size_t(m0) * N;
            const int base_wgs = (mc == 1) ? ((N + 8 * RPW_M1 - 1) / (8 * RPW_M1)) : ((N + 31) / 32);
            if (mc == 1) {
                hipLaunchKernelGGL((k_native_decode_m1_zero_lds<QTYPE, PREQUANT, RPW_M1>),
                    dim3(base_wgs), dim3(256), 0, st, w_u8, xm, om, N, K, row_stride, add_residual);
            } else if (mc <= 4) {
                hipLaunchKernelGGL((k_native_decode_sub32<QTYPE, 4, PREQUANT>),
                    dim3(base_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            } else {
                hipLaunchKernelGGL((k_native_decode_sub32<QTYPE, 8, PREQUANT>),
                    dim3(base_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    // M > 8 Prefill WMMA dispatch (0 impact on M <= 8 decode!)
    if (M >= 128 && N >= 2560 && (K & 127) == 0) {
        const int gx = (M + 127) / 128;
        const int gy = (N + 127) / 128;
        if (gx * gy >= 80) {
            hipLaunchKernelGGL((k_native_prefill_wmma_128x128_bk32<QTYPE>), dim3(gx, gy), dim3(256), 0, st,
                w_u8, static_cast<const float*>(x_any), out, M, N, K, row_stride, add_residual);
            return static_cast<int>(hipGetLastError());
        }
    }
    dim3 grid((M + 63) / 64, (N + 63) / 64);
    hipLaunchKernelGGL((k_native_prefill_wmma_64x64_bk64<QTYPE>), grid, dim3(128), 0, st,
        w_u8, static_cast<const float*>(x_any), out, M, N, K, row_stride, add_residual);
    return static_cast<int>(hipGetLastError());
}

template <int QTYPE>
int launch_native_shexp_typed(
    const void* w_gate,
    const void* w_up,
    const void* x_q8_1,
    void* h_q8_1_out,
    float* h_f32_out_opt,
    int M,
    int N_ff,
    int K,
    size_t row_stride,
    hipStream_t st
) {
    const auto* wg = static_cast<const uint8_t*>(w_gate);
    const auto* wu = static_cast<const uint8_t*>(w_up);
    const auto* xq = static_cast<const qwen4_block_q8_1_t*>(x_q8_1);
    auto*       hq = static_cast<qwen4_block_q8_1_t*>(h_q8_1_out);
    const size_t x_blks_row = size_t(K / 32);
    const size_t h_blks_row = size_t(N_ff / 32);
    const int grid = (N_ff + 31) / 32;

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mc = (M - m0 < 8) ? (M - m0) : 8;
        const auto* xm = xq + size_t(m0) * x_blks_row;
        auto*       hm = hq ? (hq + size_t(m0) * h_blks_row) : nullptr;
        float*      fm = h_f32_out_opt ? (h_f32_out_opt + size_t(m0) * N_ff) : nullptr;
        if (mc == 1) {
            hipLaunchKernelGGL((k_native_shexp_gate_up_q8_1<QTYPE, 1>),
                dim3(grid), dim3(512), 0, st, wg, wu, xm, hm, fm, mc, N_ff, K, row_stride);
        } else if (mc <= 4) {
            hipLaunchKernelGGL((k_native_shexp_gate_up_q8_1<QTYPE, 4>),
                dim3(grid), dim3(512), 0, st, wg, wu, xm, hm, fm, mc, N_ff, K, row_stride);
        } else {
            hipLaunchKernelGGL((k_native_shexp_gate_up_q8_1<QTYPE, 8>),
                dim3(grid), dim3(512), 0, st, wg, wu, xm, hm, fm, mc, N_ff, K, row_stride);
        }
    }
    return static_cast<int>(hipGetLastError());
}

template <int QTYPE>
int launch_native_lm_head_argmax_typed(
    const uint8_t* w_u8,
    const float* x,
    ArgmaxPair* parts,
    int M, int V, int K, size_t rb, hipStream_t st
) {
    if (M == 1)      hipLaunchKernelGGL((k_native_lm_head_argmax_stage1<QTYPE, 1>), dim3(LM_PERSISTENT_WGS), dim3(256), 0, st, w_u8, x, parts, M, V, K, rb);
    else if (M <= 4) hipLaunchKernelGGL((k_native_lm_head_argmax_stage1<QTYPE, 4>), dim3(LM_PERSISTENT_WGS), dim3(256), 0, st, w_u8, x, parts, M, V, K, rb);
    else             hipLaunchKernelGGL((k_native_lm_head_argmax_stage1<QTYPE, 8>), dim3(LM_PERSISTENT_WGS), dim3(256), 0, st, w_u8, x, parts, M, V, K, rb);
    return static_cast<int>(hipGetLastError());
}

template <int QTYPE, bool X_IS_Q8_1>
int launch_native_moe_gu_to_q8_1_typed(
    const uint8_t* wg, const uint8_t* wu, const void* x_any,
    const int32_t* unique_experts, const int32_t* offsets,
    const int32_t* pair_tokens, const int32_t* pair_slots, const int32_t* n_unique,
    qwen4_block_q8_1_t* h_q8_1_out,
    int M, int N_ff, int K, int n_experts, int top_k,
    size_t rb, hipStream_t st
) {
    const size_t eb = size_t(N_ff) * rb;
    const int max_u = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    dim3 grid((N_ff + 31) / 32, max_u);
    if (M == 1) {
        hipLaunchKernelGGL((k_native_moe_gate_up_to_q8_1<QTYPE, 1, X_IS_Q8_1>),
            grid, dim3(256), 0, st, wg, wu, x_any, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
            h_q8_1_out, N_ff, K, top_k, rb, eb);
    } else {
        hipLaunchKernelGGL((k_native_moe_gate_up_to_q8_1<QTYPE, 4, X_IS_Q8_1>),
            grid, dim3(256), 0, st, wg, wu, x_any, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
            h_q8_1_out, N_ff, K, top_k, rb, eb);
    }
    return static_cast<int>(hipGetLastError());
}

template <int QTYPE, bool H_IS_Q8_1, bool USE_TMP>
int launch_native_moe_down_hw16_typed(
    const uint8_t* wd, const void* h_any, const float* expert_weights,
    const int32_t* unique_experts, const int32_t* offsets,
    const int32_t* pair_tokens, const int32_t* pair_slots, const int32_t* n_unique,
    float* target,
    int M, int N_out, int N_ff, int n_experts, int top_k,
    size_t rb, hipStream_t st
) {
    const size_t eb = size_t(N_out) * rb;
    const int max_u = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    dim3 grid((N_out + 31) / 32, max_u); // 16 half-waves x 2 rows = 32 rows/WG!
    if (M == 1) {
        hipLaunchKernelGGL((k_native_moe_down_hw16<QTYPE, 1, H_IS_Q8_1, USE_TMP>),
            grid, dim3(256), 0, st, wd, h_any, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
            target, N_out, N_ff, top_k, rb, eb);
    } else if (M < 8) {
        hipLaunchKernelGGL((k_native_moe_down_hw16<QTYPE, 4, H_IS_Q8_1, USE_TMP>),
            grid, dim3(256), 0, st, wd, h_any, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
            target, N_out, N_ff, top_k, rb, eb);
    } else {
        hipLaunchKernelGGL((k_native_moe_down_hw16<QTYPE, 8, H_IS_Q8_1, USE_TMP>),
            grid, dim3(256), 0, st, wd, h_any, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
            target, N_out, N_ff, top_k, rb, eb);
    }
    return static_cast<int>(hipGetLastError());
}

#define QWEN4_NATIVE_DISPATCH(WTYPE, FN, ...) \
    switch (WTYPE) { \
        case QWEN4_TYPE_ABYSS_Q4_G32:   return FN<QWEN4_TYPE_ABYSS_Q4_G32>(__VA_ARGS__); \
        case QWEN4_TYPE_ABYSS_Q5_G32:   return FN<QWEN4_TYPE_ABYSS_Q5_G32>(__VA_ARGS__); \
        case QWEN4_TYPE_ABYSS_Q4_128Z6: return FN<QWEN4_TYPE_ABYSS_Q4_128Z6>(__VA_ARGS__); \
        case QWEN4_TYPE_ABYSS_Q5_128Z6: return FN<QWEN4_TYPE_ABYSS_Q5_128Z6>(__VA_ARGS__); \
        default:                        return static_cast<int>(hipErrorInvalidValue); \
    }

} // namespace

// ============================================================================
// Extern "C" Public ABI Implementation
// ============================================================================
extern "C" {

int qwen4_native_type_is_supported(int weight_type) {
    return (weight_type == QWEN4_TYPE_ABYSS_Q4_G32   ||
            weight_type == QWEN4_TYPE_ABYSS_Q5_G32   ||
            weight_type == QWEN4_TYPE_ABYSS_Q4_128Z6 ||
            weight_type == QWEN4_TYPE_ABYSS_Q5_128Z6) ? 1 : 0;
}

int qwen4_native_type_block_size(int weight_type) {
    if (weight_type == QWEN4_TYPE_ABYSS_Q4_G32   || weight_type == QWEN4_TYPE_ABYSS_Q5_G32)   return 32;
    if (weight_type == QWEN4_TYPE_ABYSS_Q4_128Z6 || weight_type == QWEN4_TYPE_ABYSS_Q5_128Z6) return 128;
    return 0;
}

size_t qwen4_native_type_block_bytes(int weight_type) {
    switch (weight_type) {
        case QWEN4_TYPE_ABYSS_Q4_G32:   return sizeof(qwen4_block_abyss_q4_g32_t);
        case QWEN4_TYPE_ABYSS_Q5_G32:   return sizeof(qwen4_block_abyss_q5_g32_t);
        case QWEN4_TYPE_ABYSS_Q4_128Z6: return sizeof(qwen4_block_abyss_q4_128z6_t);
        case QWEN4_TYPE_ABYSS_Q5_128Z6: return sizeof(qwen4_block_abyss_q5_128z6_t);
        default:                        return 0;
    }
}

size_t qwen4_native_row_bytes(int weight_type, int K) {
    const int bs = qwen4_native_type_block_size(weight_type);
    if (bs <= 0 || K <= 0 || (K % bs) != 0) return 0;
    return size_t(K / bs) * qwen4_native_type_block_bytes(weight_type);
}

size_t qwen4_native_q8_1_row_bytes(int K) {
    if (K <= 0 || (K & 31) != 0) return 0;
    return size_t(K / 32) * sizeof(qwen4_block_q8_1_t);
}

size_t qwen4_native_lm_head_workspace_bytes(int M, int V) {
    (void)V;
    if (M <= 0) return 0;
    return size_t(M) * LM_PERSISTENT_WGS * sizeof(ArgmaxPair);
}

size_t qwen4_native_moe_down_workspace_bytes(int M, int N_out, int top_k) {
    if (M <= 0 || N_out <= 0 || top_k <= 0) return 0;
    return size_t(M) * size_t(top_k) * size_t(N_out) * sizeof(float);
}

size_t qwen4_native_moe_h_q8_1_bytes(int M, int N_ff, int top_k) {
    if (M <= 0 || N_ff <= 0 || (N_ff & 31) != 0 || top_k <= 0) return 0;
    return size_t(M) * size_t(top_k) * qwen4_native_q8_1_row_bytes(N_ff);
}

int qwen4_native_quantize_weights_f32(
    const float* src_f32,
    void* dst_native,
    int weight_type,
    int N,
    int K,
    qwen4_stream_t stream
) {
    if (!src_f32 || !dst_native || N <= 0 || qwen4_native_row_bytes(weight_type, K) == 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    auto* dst = static_cast<uint8_t*>(dst_native);
    if (weight_type == QWEN4_TYPE_ABYSS_Q4_G32 || weight_type == QWEN4_TYPE_ABYSS_Q5_G32) {
        const size_t total_blks = size_t(N) * (K / 32);
        const unsigned int grid = static_cast<unsigned int>((total_blks + 7) / 8);
        if (weight_type == QWEN4_TYPE_ABYSS_Q4_G32) {
            hipLaunchKernelGGL((k_native_quantize_weights_g32<QWEN4_TYPE_ABYSS_Q4_G32>),
                dim3(grid), dim3(256), 0, st, src_f32, dst, N, K);
        } else {
            hipLaunchKernelGGL((k_native_quantize_weights_g32<QWEN4_TYPE_ABYSS_Q5_G32>),
                dim3(grid), dim3(256), 0, st, src_f32, dst, N, K);
        }
    } else {
        const size_t total_blks = size_t(N) * (K / 128);
        const unsigned int grid = static_cast<unsigned int>((total_blks + 1) / 2);
        if (weight_type == QWEN4_TYPE_ABYSS_Q4_128Z6) {
            hipLaunchKernelGGL((k_native_quantize_weights_128z6<QWEN4_TYPE_ABYSS_Q4_128Z6>),
                dim3(grid), dim3(256), 0, st, src_f32, dst, N, K);
        } else {
            hipLaunchKernelGGL((k_native_quantize_weights_128z6<QWEN4_TYPE_ABYSS_Q5_128Z6>),
                dim3(grid), dim3(256), 0, st, src_f32, dst, N, K);
        }
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4_native_dequantize_weights_f32(
    const void* src_native,
    int weight_type,
    float* dst_f32,
    int N,
    int K,
    qwen4_stream_t stream
) {
    if (!src_native || !dst_f32 || N <= 0 || qwen4_native_row_bytes(weight_type, K) == 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t total_subs = size_t(N) * (K / 32);
    const unsigned int grid = static_cast<unsigned int>((total_subs + 7) / 8);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* src = static_cast<const uint8_t*>(src_native);
    switch (weight_type) {
        case QWEN4_TYPE_ABYSS_Q4_G32:
            hipLaunchKernelGGL((k_native_dequantize_weights<QWEN4_TYPE_ABYSS_Q4_G32>), dim3(grid), dim3(256), 0, st, src, dst_f32, N, K); break;
        case QWEN4_TYPE_ABYSS_Q5_G32:
            hipLaunchKernelGGL((k_native_dequantize_weights<QWEN4_TYPE_ABYSS_Q5_G32>), dim3(grid), dim3(256), 0, st, src, dst_f32, N, K); break;
        case QWEN4_TYPE_ABYSS_Q4_128Z6:
            hipLaunchKernelGGL((k_native_dequantize_weights<QWEN4_TYPE_ABYSS_Q4_128Z6>), dim3(grid), dim3(256), 0, st, src, dst_f32, N, K); break;
        case QWEN4_TYPE_ABYSS_Q5_128Z6:
            hipLaunchKernelGGL((k_native_dequantize_weights<QWEN4_TYPE_ABYSS_Q5_128Z6>), dim3(grid), dim3(256), 0, st, src, dst_f32, N, K); break;
        default: return static_cast<int>(hipErrorInvalidValue);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4_native_quantize_x_q8_1(
    const float* x_f32,
    void* x_q8_1,
    int M,
    int K,
    qwen4_stream_t stream
) {
    if (!x_f32 || !x_q8_1 || M <= 0 || K <= 0 || (K & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t total_blks = size_t(M) * (K / 32);
    hipLaunchKernelGGL(k_native_quantize_x_q8_1,
        dim3(static_cast<unsigned int>((total_blks + 7) / 8)), dim3(256), 0,
        reinterpret_cast<hipStream_t>(stream),
        x_f32, static_cast<qwen4_block_q8_1_t*>(x_q8_1), M, K);
    return static_cast<int>(hipGetLastError());
}

int qwen4_native_gemm_f32(
    const void* w,
    int weight_type,
    const float* x,
    float* out,
    int M,
    int N,
    int K,
    int add_residual,
    qwen4_stream_t stream
) {
    if (!w || !x || !out || M <= 0 || N <= 0 || K <= 0) return static_cast<int>(hipErrorInvalidValue);
    const size_t rb = qwen4_native_row_bytes(weight_type, K);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    switch (weight_type) {
        case QWEN4_TYPE_ABYSS_Q4_G32:   return launch_native_gemm_typed<QWEN4_TYPE_ABYSS_Q4_G32, false>(w, x, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_ABYSS_Q5_G32:   return launch_native_gemm_typed<QWEN4_TYPE_ABYSS_Q5_G32, false>(w, x, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_ABYSS_Q4_128Z6: return launch_native_gemm_typed<QWEN4_TYPE_ABYSS_Q4_128Z6, false>(w, x, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_ABYSS_Q5_128Z6: return launch_native_gemm_typed<QWEN4_TYPE_ABYSS_Q5_128Z6, false>(w, x, out, M, N, K, rb, add_residual, st);
        default:                        return static_cast<int>(hipErrorInvalidValue);
    }
}

int qwen4_native_gemm_q8_1(
    const void* w,
    int weight_type,
    const void* x_q8_1,
    float* out,
    int M,
    int N,
    int K,
    int add_residual,
    qwen4_stream_t stream
) {
    if (!w || !x_q8_1 || !out || M <= 0 || N <= 0 || K <= 0) return static_cast<int>(hipErrorInvalidValue);
    const size_t rb = qwen4_native_row_bytes(weight_type, K);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    switch (weight_type) {
        case QWEN4_TYPE_ABYSS_Q4_G32:   return launch_native_gemm_typed<QWEN4_TYPE_ABYSS_Q4_G32, true>(w, x_q8_1, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_ABYSS_Q5_G32:   return launch_native_gemm_typed<QWEN4_TYPE_ABYSS_Q5_G32, true>(w, x_q8_1, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_ABYSS_Q4_128Z6: return launch_native_gemm_typed<QWEN4_TYPE_ABYSS_Q4_128Z6, true>(w, x_q8_1, out, M, N, K, rb, add_residual, st);
        case QWEN4_TYPE_ABYSS_Q5_128Z6: return launch_native_gemm_typed<QWEN4_TYPE_ABYSS_Q5_128Z6, true>(w, x_q8_1, out, M, N, K, rb, add_residual, st);
        default:                        return static_cast<int>(hipErrorInvalidValue);
    }
}

int qwen4_native_shexp_gate_up_swiglu_q8_1(
    const void* w_gate,
    int gate_type,
    const void* w_up,
    int up_type,
    const void* x_q8_1,
    void* h_q8_1_out,
    float* h_f32_out_opt,
    int M,
    int N_ff,
    int K,
    qwen4_stream_t stream
) {
    if (!w_gate || !w_up || !x_q8_1 || (!h_q8_1_out && !h_f32_out_opt) ||
        gate_type != up_type || M <= 0 || N_ff <= 0 || (N_ff & 31) != 0 || K <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t rb = qwen4_native_row_bytes(gate_type, K);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    QWEN4_NATIVE_DISPATCH(gate_type, launch_native_shexp_typed,
        w_gate, w_up, x_q8_1, h_q8_1_out, h_f32_out_opt, M, N_ff, K, rb, st);
}

int qwen4_native_lm_head_logits(
    const void* w_output,
    int weight_type,
    const float* x,
    float* out_logits_opt,
    uint32_t* out_argmax_ids_opt,
    float* out_argmax_vals_opt,
    void* workspace,
    int M,
    int V,
    int K,
    qwen4_stream_t stream
) {
    if (!w_output || !x || M <= 0 || V <= 0 || K <= 0) return static_cast<int>(hipErrorInvalidValue);
    const size_t rb = qwen4_native_row_bytes(weight_type, K);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    if (out_logits_opt == nullptr && out_argmax_ids_opt != nullptr && M <= 8) {
        if (!workspace) return static_cast<int>(hipErrorInvalidValue);
        auto* parts = static_cast<ArgmaxPair*>(workspace);
        const auto* w_u8 = static_cast<const uint8_t*>(w_output);
        int rc = 0;
        switch (weight_type) {
            case QWEN4_TYPE_ABYSS_Q4_G32:   rc = launch_native_lm_head_argmax_typed<QWEN4_TYPE_ABYSS_Q4_G32>(w_u8, x, parts, M, V, K, rb, st); break;
            case QWEN4_TYPE_ABYSS_Q5_G32:   rc = launch_native_lm_head_argmax_typed<QWEN4_TYPE_ABYSS_Q5_G32>(w_u8, x, parts, M, V, K, rb, st); break;
            case QWEN4_TYPE_ABYSS_Q4_128Z6: rc = launch_native_lm_head_argmax_typed<QWEN4_TYPE_ABYSS_Q4_128Z6>(w_u8, x, parts, M, V, K, rb, st); break;
            case QWEN4_TYPE_ABYSS_Q5_128Z6: rc = launch_native_lm_head_argmax_typed<QWEN4_TYPE_ABYSS_Q5_128Z6>(w_u8, x, parts, M, V, K, rb, st); break;
            default: return static_cast<int>(hipErrorInvalidValue);
        }
        if (rc != 0) return rc;
        hipLaunchKernelGGL(k_native_argmax_stage2, dim3(M), dim3(256), 0, st,
            parts, out_argmax_ids_opt, out_argmax_vals_opt, LM_PERSISTENT_WGS);
        return static_cast<int>(hipGetLastError());
    }

    if (!out_logits_opt) return static_cast<int>(hipErrorInvalidValue);
    int rc = qwen4_native_gemm_f32(w_output, weight_type, x, out_logits_opt, M, V, K, 0, stream);
    if (rc != 0) return rc;

    if (out_argmax_ids_opt != nullptr) {
        hipLaunchKernelGGL(k_native_argmax_from_logits, dim3(M), dim3(256), 0, st,
            out_logits_opt, out_argmax_ids_opt, out_argmax_vals_opt, V);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4_native_moe_gate_up_swiglu(
    const void* w_gate_exps,
    int gate_type,
    const void* w_up_exps,
    int up_type,
    const float* x,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    float* h_out,
    int M,
    int N_ff,
    int K,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
) {
    if (!w_gate_exps || !w_up_exps || !x || !unique_experts || !offsets || !pair_tokens || !pair_slots || !n_unique || !h_out ||
        M <= 0 || N_ff <= 0 || K <= 0 || n_experts <= 0 || top_k <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t g_rb = qwen4_native_row_bytes(gate_type, K);
    const size_t u_rb = qwen4_native_row_bytes(up_type, K);
    if (g_rb == 0 || u_rb == 0) return static_cast<int>(hipErrorInvalidValue);

    const size_t g_eb = size_t(N_ff) * g_rb;
    const size_t u_eb = size_t(N_ff) * u_rb;
    const int max_u   = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    dim3 grid((N_ff + 15) / 16, max_u);
    hipStream_t st    = reinterpret_cast<hipStream_t>(stream);
    const auto* wg    = static_cast<const uint8_t*>(w_gate_exps);
    const auto* wu    = static_cast<const uint8_t*>(w_up_exps);

    #define LAUNCH_MOE_GU(GT, UT) do { \
        if (M > 8) { \
            if (n_experts == 1 && top_k == 1) { \
                dim3 sgrid((M + 63) / 64, (N_ff + 63) / 64); \
                hipLaunchKernelGGL((k_native_shexp_gu_wmma_prefill<GT, UT>), sgrid, dim3(256), 0, st, \
                    wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique, \
                    h_out, N_ff, K, top_k, g_rb, g_eb, u_rb, u_eb); \
            } else { \
                dim3 wgrid((N_ff + 63) / 64, max_u); \
                hipLaunchKernelGGL((k_native_moe_gu_wmma_m64_8w<GT, UT>), wgrid, dim3(256), 0, st, \
                    wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique, \
                    h_out, N_ff, K, top_k, g_rb, g_eb, u_rb, u_eb); \
            } \
        } else if (M == 1) { \
            hipLaunchKernelGGL((k_native_moe_gate_up_fast<GT, UT, 1, false>), grid, dim3(256), 0, st, \
                wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique, \
                h_out, N_ff, K, top_k, g_rb, g_eb, u_rb, u_eb); \
        } else if (M < 8) { \
            hipLaunchKernelGGL((k_native_moe_gate_up_fast<GT, UT, 4, false>), grid, dim3(256), 0, st, \
                wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique, \
                h_out, N_ff, K, top_k, g_rb, g_eb, u_rb, u_eb); \
        } else { \
            hipLaunchKernelGGL((k_native_moe_gate_up_fast<GT, UT, 8, false>), grid, dim3(256), 0, st, \
                wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique, \
                h_out, N_ff, K, top_k, g_rb, g_eb, u_rb, u_eb); \
        } \
    } while (0)

    if (gate_type == QWEN4_TYPE_ABYSS_Q4_G32 && up_type == QWEN4_TYPE_ABYSS_Q4_G32)            LAUNCH_MOE_GU(QWEN4_TYPE_ABYSS_Q4_G32, QWEN4_TYPE_ABYSS_Q4_G32);
    else if (gate_type == QWEN4_TYPE_ABYSS_Q5_G32 && up_type == QWEN4_TYPE_ABYSS_Q5_G32)       LAUNCH_MOE_GU(QWEN4_TYPE_ABYSS_Q5_G32, QWEN4_TYPE_ABYSS_Q5_G32);
    else if (gate_type == QWEN4_TYPE_ABYSS_Q4_128Z6 && up_type == QWEN4_TYPE_ABYSS_Q4_128Z6)   LAUNCH_MOE_GU(QWEN4_TYPE_ABYSS_Q4_128Z6, QWEN4_TYPE_ABYSS_Q4_128Z6);
    else if (gate_type == QWEN4_TYPE_ABYSS_Q5_128Z6 && up_type == QWEN4_TYPE_ABYSS_Q5_128Z6)   LAUNCH_MOE_GU(QWEN4_TYPE_ABYSS_Q5_128Z6, QWEN4_TYPE_ABYSS_Q5_128Z6);
    else if (gate_type == QWEN4_TYPE_ABYSS_Q4_G32 && up_type == QWEN4_TYPE_ABYSS_Q5_G32)       LAUNCH_MOE_GU(QWEN4_TYPE_ABYSS_Q4_G32, QWEN4_TYPE_ABYSS_Q5_G32);
    else if (gate_type == QWEN4_TYPE_ABYSS_Q5_G32 && up_type == QWEN4_TYPE_ABYSS_Q4_G32)       LAUNCH_MOE_GU(QWEN4_TYPE_ABYSS_Q5_G32, QWEN4_TYPE_ABYSS_Q4_G32);
    else return static_cast<int>(hipErrorInvalidValue);
    #undef LAUNCH_MOE_GU
    return static_cast<int>(hipGetLastError());
}

int qwen4_native_moe_gate_up_swiglu_q8_1(
    const void* w_gate_exps,
    int gate_type,
    const void* w_up_exps,
    int up_type,
    const void* x_q8_1,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    float* h_out,
    int M,
    int N_ff,
    int K,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
) {
    if (!w_gate_exps || !w_up_exps || !x_q8_1 || !unique_experts || !offsets || !pair_tokens || !pair_slots || !n_unique || !h_out ||
        M <= 0 || N_ff <= 0 || K <= 0 || n_experts <= 0 || top_k <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t g_rb = qwen4_native_row_bytes(gate_type, K);
    const size_t u_rb = qwen4_native_row_bytes(up_type, K);
    if (g_rb == 0 || u_rb == 0) return static_cast<int>(hipErrorInvalidValue);

    const size_t g_eb = size_t(N_ff) * g_rb;
    const size_t u_eb = size_t(N_ff) * u_rb;
    const int max_u   = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    dim3 grid((N_ff + 15) / 16, max_u);
    hipStream_t st    = reinterpret_cast<hipStream_t>(stream);
    const auto* wg    = static_cast<const uint8_t*>(w_gate_exps);
    const auto* wu    = static_cast<const uint8_t*>(w_up_exps);

    #define LAUNCH_MOE_GUQ(GT, UT) do { \
        if (M == 1) { \
            hipLaunchKernelGGL((k_native_moe_gate_up_fast<GT, UT, 1, true>), grid, dim3(256), 0, st, \
                wg, wu, x_q8_1, unique_experts, offsets, pair_tokens, pair_slots, n_unique, \
                h_out, N_ff, K, top_k, g_rb, g_eb, u_rb, u_eb); \
        } else if (M < 8) { \
            hipLaunchKernelGGL((k_native_moe_gate_up_fast<GT, UT, 4, true>), grid, dim3(256), 0, st, \
                wg, wu, x_q8_1, unique_experts, offsets, pair_tokens, pair_slots, n_unique, \
                h_out, N_ff, K, top_k, g_rb, g_eb, u_rb, u_eb); \
        } else { \
            hipLaunchKernelGGL((k_native_moe_gate_up_fast<GT, UT, 8, true>), grid, dim3(256), 0, st, \
                wg, wu, x_q8_1, unique_experts, offsets, pair_tokens, pair_slots, n_unique, \
                h_out, N_ff, K, top_k, g_rb, g_eb, u_rb, u_eb); \
        } \
    } while (0)

    if (gate_type == QWEN4_TYPE_ABYSS_Q4_G32 && up_type == QWEN4_TYPE_ABYSS_Q4_G32)            LAUNCH_MOE_GUQ(QWEN4_TYPE_ABYSS_Q4_G32, QWEN4_TYPE_ABYSS_Q4_G32);
    else if (gate_type == QWEN4_TYPE_ABYSS_Q5_G32 && up_type == QWEN4_TYPE_ABYSS_Q5_G32)       LAUNCH_MOE_GUQ(QWEN4_TYPE_ABYSS_Q5_G32, QWEN4_TYPE_ABYSS_Q5_G32);
    else if (gate_type == QWEN4_TYPE_ABYSS_Q4_128Z6 && up_type == QWEN4_TYPE_ABYSS_Q4_128Z6)   LAUNCH_MOE_GUQ(QWEN4_TYPE_ABYSS_Q4_128Z6, QWEN4_TYPE_ABYSS_Q4_128Z6);
    else if (gate_type == QWEN4_TYPE_ABYSS_Q5_128Z6 && up_type == QWEN4_TYPE_ABYSS_Q5_128Z6)   LAUNCH_MOE_GUQ(QWEN4_TYPE_ABYSS_Q5_128Z6, QWEN4_TYPE_ABYSS_Q5_128Z6);
    else if (gate_type == QWEN4_TYPE_ABYSS_Q4_G32 && up_type == QWEN4_TYPE_ABYSS_Q5_G32)       LAUNCH_MOE_GUQ(QWEN4_TYPE_ABYSS_Q4_G32, QWEN4_TYPE_ABYSS_Q5_G32);
    else if (gate_type == QWEN4_TYPE_ABYSS_Q5_G32 && up_type == QWEN4_TYPE_ABYSS_Q4_G32)       LAUNCH_MOE_GUQ(QWEN4_TYPE_ABYSS_Q5_G32, QWEN4_TYPE_ABYSS_Q4_G32);
    else return static_cast<int>(hipErrorInvalidValue);
    #undef LAUNCH_MOE_GUQ
    return static_cast<int>(hipGetLastError());
}

int qwen4_native_moe_gate_up_swiglu_to_q8_1(
    const void* w_gate_exps,
    int gate_type,
    const void* w_up_exps,
    int up_type,
    const void* x_any,
    int x_is_q8_1,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    void* h_q8_1_out,
    int M,
    int N_ff,
    int K,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
) {
    if (!w_gate_exps || !w_up_exps || !x_any || !unique_experts || !offsets || !pair_tokens || !pair_slots ||
        !n_unique || !h_q8_1_out || gate_type != up_type ||
        M <= 0 || N_ff <= 0 || (N_ff & 31) != 0 || K <= 0 || n_experts <= 0 || top_k <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t rb = qwen4_native_row_bytes(gate_type, K);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* wg = static_cast<const uint8_t*>(w_gate_exps);
    const auto* wu = static_cast<const uint8_t*>(w_up_exps);
    auto*       hq = static_cast<qwen4_block_q8_1_t*>(h_q8_1_out);

    if (x_is_q8_1 != 0) {
        switch (gate_type) {
            case QWEN4_TYPE_ABYSS_Q4_G32:   return launch_native_moe_gu_to_q8_1_typed<QWEN4_TYPE_ABYSS_Q4_G32, true>(wg, wu, x_any, unique_experts, offsets, pair_tokens, pair_slots, n_unique, hq, M, N_ff, K, n_experts, top_k, rb, st);
            case QWEN4_TYPE_ABYSS_Q5_G32:   return launch_native_moe_gu_to_q8_1_typed<QWEN4_TYPE_ABYSS_Q5_G32, true>(wg, wu, x_any, unique_experts, offsets, pair_tokens, pair_slots, n_unique, hq, M, N_ff, K, n_experts, top_k, rb, st);
            case QWEN4_TYPE_ABYSS_Q4_128Z6: return launch_native_moe_gu_to_q8_1_typed<QWEN4_TYPE_ABYSS_Q4_128Z6, true>(wg, wu, x_any, unique_experts, offsets, pair_tokens, pair_slots, n_unique, hq, M, N_ff, K, n_experts, top_k, rb, st);
            case QWEN4_TYPE_ABYSS_Q5_128Z6: return launch_native_moe_gu_to_q8_1_typed<QWEN4_TYPE_ABYSS_Q5_128Z6, true>(wg, wu, x_any, unique_experts, offsets, pair_tokens, pair_slots, n_unique, hq, M, N_ff, K, n_experts, top_k, rb, st);
            default:                        return static_cast<int>(hipErrorInvalidValue);
        }
    } else {
        switch (gate_type) {
            case QWEN4_TYPE_ABYSS_Q4_G32:   return launch_native_moe_gu_to_q8_1_typed<QWEN4_TYPE_ABYSS_Q4_G32, false>(wg, wu, x_any, unique_experts, offsets, pair_tokens, pair_slots, n_unique, hq, M, N_ff, K, n_experts, top_k, rb, st);
            case QWEN4_TYPE_ABYSS_Q5_G32:   return launch_native_moe_gu_to_q8_1_typed<QWEN4_TYPE_ABYSS_Q5_G32, false>(wg, wu, x_any, unique_experts, offsets, pair_tokens, pair_slots, n_unique, hq, M, N_ff, K, n_experts, top_k, rb, st);
            case QWEN4_TYPE_ABYSS_Q4_128Z6: return launch_native_moe_gu_to_q8_1_typed<QWEN4_TYPE_ABYSS_Q4_128Z6, false>(wg, wu, x_any, unique_experts, offsets, pair_tokens, pair_slots, n_unique, hq, M, N_ff, K, n_experts, top_k, rb, st);
            case QWEN4_TYPE_ABYSS_Q5_128Z6: return launch_native_moe_gu_to_q8_1_typed<QWEN4_TYPE_ABYSS_Q5_128Z6, false>(wg, wu, x_any, unique_experts, offsets, pair_tokens, pair_slots, n_unique, hq, M, N_ff, K, n_experts, top_k, rb, st);
            default:                        return static_cast<int>(hipErrorInvalidValue);
        }
    }
}

int qwen4_native_moe_down_accum(
    const void* w_down_exps,
    int down_type,
    const float* h_in,
    const float* expert_weights,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    const float* x_opt,
    const void* w_shexp_gate_opt,
    int shexp_gate_type,
    const float* shexp_out_opt,
    float* out,
    void* workspace_opt,
    int M,
    int N_out,
    int N_ff,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
) {
    if (!w_down_exps || !h_in || !expert_weights || !unique_experts || !offsets || !pair_tokens || !pair_slots || !n_unique || !out ||
        M <= 0 || N_out <= 0 || N_ff <= 0 || n_experts <= 0 || top_k <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t d_rb = qwen4_native_row_bytes(down_type, N_ff);
    if (d_rb == 0) return static_cast<int>(hipErrorInvalidValue);

    hipStream_t st     = reinterpret_cast<hipStream_t>(stream);
    const auto* wd     = static_cast<const uint8_t*>(w_down_exps);
    const bool use_tmp = (workspace_opt != nullptr);

    if (!use_tmp) {
        hipError_t e = hipMemsetAsync(out, 0, size_t(M) * N_out * sizeof(float), st);
        if (e != hipSuccess) return static_cast<int>(e);
    }

    float* target = use_tmp ? static_cast<float*>(workspace_opt) : out;
    int rc = 0;
    if (M > 8) {
        const size_t d_eb = size_t(N_out) * d_rb;
        const int max_u   = (M * top_k < n_experts) ? (M * top_k) : n_experts;
        dim3 wgrid((N_out + 63) / 64, max_u);
        #define LAUNCH_MOE_DN_WMMA(DT, UTMP) do { \
            if (M <= 1024) { \
                hipLaunchKernelGGL((k_native_moe_down_wmma_m32_4w<DT, UTMP>), wgrid, dim3(128), 0, st, \
                    wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, \
                    target, N_out, N_ff, top_k, d_rb, d_eb); \
            } else { \
                hipLaunchKernelGGL((k_native_moe_down_wmma_m64_8w<DT, UTMP>), wgrid, dim3(256), 0, st, \
                    wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, \
                    target, N_out, N_ff, top_k, d_rb, d_eb); \
            } \
        } while (0)
        if (use_tmp) {
            switch (down_type) {
                case QWEN4_TYPE_ABYSS_Q4_G32:   LAUNCH_MOE_DN_WMMA(QWEN4_TYPE_ABYSS_Q4_G32, true); break;
                case QWEN4_TYPE_ABYSS_Q5_G32:   LAUNCH_MOE_DN_WMMA(QWEN4_TYPE_ABYSS_Q5_G32, true); break;
                case QWEN4_TYPE_ABYSS_Q4_128Z6: LAUNCH_MOE_DN_WMMA(QWEN4_TYPE_ABYSS_Q4_128Z6, true); break;
                case QWEN4_TYPE_ABYSS_Q5_128Z6: LAUNCH_MOE_DN_WMMA(QWEN4_TYPE_ABYSS_Q5_128Z6, true); break;
                default: return static_cast<int>(hipErrorInvalidValue);
            }
        } else {
            switch (down_type) {
                case QWEN4_TYPE_ABYSS_Q4_G32:   LAUNCH_MOE_DN_WMMA(QWEN4_TYPE_ABYSS_Q4_G32, false); break;
                case QWEN4_TYPE_ABYSS_Q5_G32:   LAUNCH_MOE_DN_WMMA(QWEN4_TYPE_ABYSS_Q5_G32, false); break;
                case QWEN4_TYPE_ABYSS_Q4_128Z6: LAUNCH_MOE_DN_WMMA(QWEN4_TYPE_ABYSS_Q4_128Z6, false); break;
                case QWEN4_TYPE_ABYSS_Q5_128Z6: LAUNCH_MOE_DN_WMMA(QWEN4_TYPE_ABYSS_Q5_128Z6, false); break;
                default: return static_cast<int>(hipErrorInvalidValue);
            }
        }
        #undef LAUNCH_MOE_DN_WMMA
        rc = static_cast<int>(hipGetLastError());
    } else if (use_tmp) {
        switch (down_type) {
            case QWEN4_TYPE_ABYSS_Q4_G32:   rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q4_G32, false, true>(wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q5_G32:   rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q5_G32, false, true>(wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q4_128Z6: rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q4_128Z6, false, true>(wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q5_128Z6: rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q5_128Z6, false, true>(wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            default: return static_cast<int>(hipErrorInvalidValue);
        }
    } else {
        switch (down_type) {
            case QWEN4_TYPE_ABYSS_Q4_G32:   rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q4_G32, false, false>(wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q5_G32:   rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q5_G32, false, false>(wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q4_128Z6: rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q4_128Z6, false, false>(wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q5_128Z6: rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q5_128Z6, false, false>(wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            default: return static_cast<int>(hipErrorInvalidValue);
        }
    }
    if (rc != 0) return rc;

    if (use_tmp || shexp_out_opt != nullptr) {
        if (M > 8) {
            hipLaunchKernelGGL(k_native_moe_reduce_and_shexp_prefill, dim3(M), dim3(256), 0, st,
                use_tmp ? static_cast<const float*>(workspace_opt) : nullptr,
                x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt, out, N_out, top_k);
        } else {
            hipLaunchKernelGGL(k_native_moe_reduce_and_shexp, dim3((N_out + 255) / 256, M), dim3(256), 0, st,
                use_tmp ? static_cast<const float*>(workspace_opt) : nullptr,
                x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt, out, N_out, top_k);
        }
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4_native_moe_down_accum_q8_1(
    const void* w_down_exps,
    int down_type,
    const void* h_q8_1_in,
    const float* expert_weights,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    const float* x_opt,
    const void* w_shexp_gate_opt,
    int shexp_gate_type,
    const float* shexp_out_opt,
    float* out,
    void* workspace_opt,
    int M,
    int N_out,
    int N_ff,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
) {
    if (!w_down_exps || !h_q8_1_in || !expert_weights || !unique_experts || !offsets || !pair_tokens || !pair_slots || !n_unique || !out ||
        M <= 0 || N_out <= 0 || N_ff <= 0 || n_experts <= 0 || top_k <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t d_rb = qwen4_native_row_bytes(down_type, N_ff);
    if (d_rb == 0) return static_cast<int>(hipErrorInvalidValue);

    hipStream_t st     = reinterpret_cast<hipStream_t>(stream);
    const auto* wd     = static_cast<const uint8_t*>(w_down_exps);
    const bool use_tmp = (workspace_opt != nullptr);

    if (!use_tmp) {
        hipError_t e = hipMemsetAsync(out, 0, size_t(M) * N_out * sizeof(float), st);
        if (e != hipSuccess) return static_cast<int>(e);
    }

    float* target = use_tmp ? static_cast<float*>(workspace_opt) : out;
    int rc = 0;
    if (use_tmp) {
        switch (down_type) {
            case QWEN4_TYPE_ABYSS_Q4_G32:   rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q4_G32, true, true>(wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q5_G32:   rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q5_G32, true, true>(wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q4_128Z6: rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q4_128Z6, true, true>(wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q5_128Z6: rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q5_128Z6, true, true>(wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            default: return static_cast<int>(hipErrorInvalidValue);
        }
    } else {
        switch (down_type) {
            case QWEN4_TYPE_ABYSS_Q4_G32:   rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q4_G32, true, false>(wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q5_G32:   rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q5_G32, true, false>(wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q4_128Z6: rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q4_128Z6, true, false>(wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            case QWEN4_TYPE_ABYSS_Q5_128Z6: rc = launch_native_moe_down_hw16_typed<QWEN4_TYPE_ABYSS_Q5_128Z6, true, false>(wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, M, N_out, N_ff, n_experts, top_k, d_rb, st); break;
            default: return static_cast<int>(hipErrorInvalidValue);
        }
    }
    if (rc != 0) return rc;

    if (use_tmp || shexp_out_opt != nullptr) {
        hipLaunchKernelGGL(k_native_moe_reduce_and_shexp, dim3((N_out + 255) / 256, M), dim3(256), 0, st,
            use_tmp ? static_cast<const float*>(workspace_opt) : nullptr,
            x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt, out, N_out, top_k);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

} // extern "C"
