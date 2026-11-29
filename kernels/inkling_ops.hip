#include "inkling_ops.h"
#include "inkling_quant.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr float INKLING_ATTN_SCALE  = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)
constexpr float NEG_MASK_SCORE      = -1.0e30f;
constexpr float NEG_MASK_THRESH     = -1.0e29f;
constexpr int   ATTN_GQA_RATIO      = 3; // 24Q / 8KV

using Float8 = float __attribute__((ext_vector_type(8)));
using Half2  = _Float16 __attribute__((ext_vector_type(2)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));

// Packed block_q8_0 for KV cache (34 bytes / 32 elems, exact match to ggml & Rust)
struct __attribute__((packed)) kv_block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(kv_block_q8_0) == 34, "kv_block_q8_0 must be 34 bytes");

struct __attribute__((packed)) embd_block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};

struct __attribute__((packed)) embd_block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};

struct __attribute__((packed)) embd_block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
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

__device__ __forceinline__ uint16_t load_u16_unaligned(const void* ptr) {
    uint16_t v;
    __builtin_memcpy(&v, ptr, 2);
    return v;
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const void* ptr) {
    uint32_t v;
    __builtin_memcpy(&v, ptr, 4);
    return v;
}

__device__ __forceinline__ float read_typed_f32(const void* ptr, int dtype, size_t idx) {
    if (dtype == INKLING_TYPE_F32) {
        return static_cast<const float*>(ptr)[idx];
    } else if (dtype == INKLING_TYPE_BF16) {
        return bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    } else { // F16
        return fp16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    }
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
    const float e = exp2f(-2.8853900817779268f * fabsf(x));
    return copysignf((1.0f - e) / (1.0f + e), x);
}

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float halfwave16_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

__device__ __forceinline__ float halfwave16_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 16));
    v = fmaxf(v, __shfl_xor(v, 4, 16));
    v = fmaxf(v, __shfl_xor(v, 2, 16));
    v = fmaxf(v, __shfl_xor(v, 1, 16));
    return v;
}

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

__device__ __forceinline__ float compute_log_tau(int pos, int floor_n, float alpha) {
    const float ratio = fmaxf(1.0f, static_cast<float>(pos + 1) / static_cast<float>(floor_n));
    return 1.0f + alpha * logf(ratio);
}

__device__ __forceinline__ int kv_slot_index(int pos, int kv_cap) {
    return (kv_cap > 0) ? (pos % kv_cap) : pos;
}

template <bool IS_PAGED>
__device__ __forceinline__ int kv_slot_index_paged(
    int pos, int kv_cap, const int32_t* __restrict__ block_table
) {
    if constexpr (IS_PAGED) {
        return (block_table[pos >> 6] << 6) | (pos & 63);
    } else {
        return (kv_cap > 0) ? (pos % kv_cap) : pos;
    }
}

// ============================================================================
// 1. Embedding Lookup + Optional RMSNorm & Basic Utilities
// ============================================================================
__device__ __forceinline__ float decode_embd_elem(
    const uint8_t* __restrict__ row_ptr, int embd_type, int d
) {
    if (embd_type == INKLING_TYPE_F32) {
        return reinterpret_cast<const float*>(row_ptr)[d];
    } else if (embd_type == INKLING_TYPE_BF16) {
        return bf16_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[d]);
    } else if (embd_type == INKLING_TYPE_F16) {
        return fp16_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[d]);
    } else if (embd_type == INKLING_TYPE_Q8_0) {
        const auto* blk = reinterpret_cast<const kv_block_q8_0*>(row_ptr) + (d >> 5);
        return fp16_to_f32(load_u16_unaligned(&blk->d)) * static_cast<float>(blk->qs[d & 31]);
    } else if (embd_type == INKLING_TYPE_ABYSS_Q5_128Z6) {
        const auto* blk = reinterpret_cast<const inkling_block_abyss_q5_128z6_t*>(row_ptr) + (d >> 7);
        const int sb = (d >> 5) & 3;
        const int loc = d & 31;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float sc = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float mn = -sc * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
        const int hi = loc >> 4;
        const int j  = (loc & 15) >> 2;
        const int b  = loc & 3;
        const uint32_t qs = blk->qs[sb * 4 + j];
        const uint32_t qh = blk->qh[sb];
        const uint32_t lo4 = (qs >> (b * 8 + hi * 4)) & 0xFu;
        const uint32_t b5  = (qh >> (b * 8 + hi * 4 + j)) & 1u;
        return fmaf(sc, static_cast<float>(lo4 | (b5 << 4)), mn);
    } else if (embd_type == INKLING_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const inkling_block_abyss_q4_128z6_t*>(row_ptr) + (d >> 7);
        const int sb = (d >> 5) & 3;
        const int loc = d & 31;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float sc = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        const float mn = -sc * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
        const int hi = loc >> 4;
        const int j  = (loc & 15) >> 2;
        const int b  = loc & 3;
        const uint32_t qs = blk->qs[sb * 4 + j];
        const uint32_t lo4 = (qs >> (b * 8 + hi * 4)) & 0xFu;
        return fmaf(sc, static_cast<float>(lo4), mn);
    } else if (embd_type == INKLING_TYPE_Q6_K) {
        const auto* blk = reinterpret_cast<const embd_block_q6_K*>(row_ptr) + (d >> 8);
        const int rem   = d & 255;
        const int half  = rem >> 7;
        const int r128  = rem & 127;
        const int q4s   = r128 >> 5;
        const int qset  = q4s & 1;
        const int hi    = q4s >> 1;
        const int l     = r128 & 31;
        const float sc  = fp16_to_f32(load_u16_unaligned(&blk->d)) * float(blk->scales[half * 8 + (l >> 4) + qset * 2 + hi * 4]);
        const uint8_t ql = blk->ql[half * 64 + qset * 32 + l];
        const uint8_t qh = blk->qh[half * 32 + l];
        const int q = int(((ql >> (hi * 4)) & 0xFu) | (((qh >> (qset * 2 + hi * 4)) & 3u) << 4)) - 32;
        return sc * static_cast<float>(q);
    } else if (embd_type == INKLING_TYPE_Q4_K) {
        const auto* blk = reinterpret_cast<const embd_block_q4_K*>(row_ptr) + (d >> 8);
        const int rem   = d & 255;
        const int sub32 = rem >> 5;
        const int pair  = sub32 >> 1;
        const int hi    = sub32 & 1;
        const int l     = rem & 31;
        uint4 hdr;
        __builtin_memcpy(&hdr, blk, 16);
        const float dd   = fp16_to_f32(uint16_t(hdr.x));
        const float dmin = fp16_to_f32(uint16_t(hdr.x >> 16));
        const int sh = (pair & 1) * 16;
        uint32_t sc_pair, mn_pair;
        if (pair < 2) {
            sc_pair = (hdr.y >> sh) & 0x3F3Fu;
            mn_pair = (hdr.z >> sh) & 0x3F3Fu;
        } else {
            const uint32_t w16 = (hdr.w >> sh) & 0xFFFFu;
            sc_pair = (w16 & 0x0F0Fu) | (((hdr.y >> sh) & 0xC0C0u) >> 2);
            mn_pair = ((w16 >> 4) & 0x0F0Fu) | (((hdr.z >> sh) & 0xC0C0u) >> 2);
        }
        const float ds = dd * float(hi ? (sc_pair >> 8) : (sc_pair & 0xFFu));
        const float dm = -dmin * float(hi ? (mn_pair >> 8) : (mn_pair & 0xFFu));
        const uint8_t qb = blk->qs[pair * 32 + l];
        return fmaf(ds, float((qb >> (hi * 4)) & 0xFu), dm);
    } else if (embd_type == INKLING_TYPE_Q5_K) {
        const auto* blk = reinterpret_cast<const embd_block_q5_K*>(row_ptr) + (d >> 8);
        const int rem   = d & 255;
        const int sub32 = rem >> 5;
        const int pair  = sub32 >> 1;
        const int hi    = sub32 & 1;
        const int l     = rem & 31;
        uint4 hdr;
        __builtin_memcpy(&hdr, blk, 16);
        const float dd   = fp16_to_f32(uint16_t(hdr.x));
        const float dmin = fp16_to_f32(uint16_t(hdr.x >> 16));
        const int sh = (pair & 1) * 16;
        uint32_t sc_pair, mn_pair;
        if (pair < 2) {
            sc_pair = (hdr.y >> sh) & 0x3F3Fu;
            mn_pair = (hdr.z >> sh) & 0x3F3Fu;
        } else {
            const uint32_t w16 = (hdr.w >> sh) & 0xFFFFu;
            sc_pair = (w16 & 0x0F0Fu) | (((hdr.y >> sh) & 0xC0C0u) >> 2);
            mn_pair = ((w16 >> 4) & 0x0F0Fu) | (((hdr.z >> sh) & 0xC0C0u) >> 2);
        }
        const float ds = dd * float(hi ? (sc_pair >> 8) : (sc_pair & 0xFFu));
        const float dm = -dmin * float(hi ? (mn_pair >> 8) : (mn_pair & 0xFFu));
        const uint8_t ql = blk->qs[pair * 32 + l];
        const uint8_t qh = blk->qh[l];
        const int hsh = pair * 2 + hi;
        const uint32_t q = ((ql >> (hi * 4)) & 0xFu) | (((qh >> hsh) & 1u) << 4);
        return fmaf(ds, static_cast<float>(q), dm);
    }
    return 0.0f;
}

__global__ __launch_bounds__(256)
void k_inkling_embed_rmsnorm(
    const uint8_t* __restrict__ tok_embd,
    int embd_type,
    size_t row_bytes,
    const int32_t* __restrict__ token_ids,
    const void* __restrict__ tok_norm_w_opt,
    int norm_w_type,
    float* __restrict__ out,
    int H,
    float eps
) {
    const int m    = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int32_t tok_id = token_ids[m];
    const uint8_t* rp    = tok_embd + size_t(tok_id) * row_bytes;
    float* dst           = out + size_t(m) * H;

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = decode_embd_elem(rp, embd_type, d);
        dst[d] = v;
        sq = fmaf(v, v, sq);
    }
    if (tok_norm_w_opt == nullptr) return;

    __shared__ float s_w[8];
    const float wsum = wave32_sum(sq);
    if (lane == 0) s_w[wave] = wsum;
    __syncthreads();

    float total_sq = 0.0f;
    if (wave == 0) {
        total_sq = wave32_sum(lane < 8 ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(total_sq / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv_rms = s_w[0];
    for (int d = tid; d < H; d += 256) {
        dst[d] = dst[d] * inv_rms * read_typed_f32(tok_norm_w_opt, norm_w_type, d);
    }
}

__global__ __launch_bounds__(256)
void k_inkling_rmsnorm_f32(
    const float* __restrict__ x,
    const void* __restrict__ w_opt,
    int w_type,
    float* __restrict__ out,
    int H,
    float eps
) {
    const int m    = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* src = x + size_t(m) * H;
    float* dst       = out + size_t(m) * H;

    float sq = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (int i = tid; i < H4; i += 256) {
            const float4 v = src4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (int d = tid; d < H; d += 256) {
            const float v = src[d];
            sq = fmaf(v, v, sq);
        }
    }
    __shared__ float s_w[8];
    const float wsum = wave32_sum(sq);
    if (lane == 0) s_w[wave] = wsum;
    __syncthreads();
    if (wave == 0) {
        const float tot = wave32_sum(lane < 8 ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv_rms = s_w[0];
    if ((H & 3) == 0 && (w_opt == nullptr || w_type == INKLING_TYPE_F32)) {
        const int H4 = H >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const float4* w4   = (w_opt != nullptr) ? reinterpret_cast<const float4*>(w_opt) : nullptr;
        float4* dst4       = reinterpret_cast<float4*>(dst);
        for (int i = tid; i < H4; i += 256) {
            const float4 v = src4[i];
            if (w4 != nullptr) {
                const float4 g = w4[i];
                dst4[i] = make_float4(v.x * inv_rms * g.x, v.y * inv_rms * g.y,
                                      v.z * inv_rms * g.z, v.w * inv_rms * g.w);
            } else {
                dst4[i] = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
            }
        }
    } else if ((H & 3) == 0 && w_type == INKLING_TYPE_BF16) {
        const int H4 = H >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const uint2*  w2   = reinterpret_cast<const uint2*>(w_opt);
        float4* dst4       = reinterpret_cast<float4*>(dst);
        for (int i = tid; i < H4; i += 256) {
            const float4 v = src4[i];
            const uint2 raw = w2[i];
            dst4[i] = make_float4(
                v.x * inv_rms * bf16_to_f32(uint16_t(raw.x)),
                v.y * inv_rms * bf16_to_f32(uint16_t(raw.x >> 16)),
                v.z * inv_rms * bf16_to_f32(uint16_t(raw.y)),
                v.w * inv_rms * bf16_to_f32(uint16_t(raw.y >> 16)));
        }
    } else {
        for (int d = tid; d < H; d += 256) {
            const float g = (w_opt != nullptr) ? read_typed_f32(w_opt, w_type, d) : 1.0f;
            dst[d] = src[d] * inv_rms * g;
        }
    }
}

__global__ __launch_bounds__(256)
void k_inkling_copy_f32(const float* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ __launch_bounds__(256)
void k_inkling_add_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// ============================================================================
// 2. Fused Block Attention Residuals (block_size=6) + Optional Final RMSNorm
//    Exact match to inkling2.cpp:179-192 (attn_res_normalize_values = true!)
//    Zero-LDS-cache (~1 KiB LDS -> 8 WGs/CU = 16 waves/SIMD!), float4 vectorized,
//    1 barrier/state, and single-pass multi-query mix (82 KB/WG stays 100% hot in L2!).
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_inkling_attn_res_mix(
    const float* __restrict__ blocks_buf_opt,
    size_t block_stride_floats,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries, // [n_queries, H]
    int n_queries,
    const void* __restrict__ w_norm_0_opt,
    const void* __restrict__ w_norm_1_opt,
    const void* __restrict__ w_norm_2_opt,
    int norm_w_type,
    float* __restrict__ out, // [n_queries, M, H]
    int M,
    int H,
    float eps
) {
    const int m        = int(blockIdx.x);
    const int tid      = int(threadIdx.x);
    const int wave     = tid >> 5;
    const int lane     = tid & 31;
    const int n_states = n_blocks + 1;
    const float q_scale = rsqrtf(static_cast<float>(H));
    const bool vec4    = ((H & 3) == 0);
    const int H4       = H >> 2;

    __shared__ float s_w[9][8]; // [0]: sq, [1..8]: qdot[0..7]
    __shared__ float s_inv_rms[16];
    __shared__ float s_scores[8][16];
    __shared__ float s_weff[8][16]; // softmax(score) * inv_rms[s]

    // Pass 1: single float4 read per state computes BOTH inv_rms[s] AND all qdot[0..n_queries-1] in 1 barrier!
    for (int s = 0; s < n_states; ++s) {
        const float* ptr_s = (s < n_blocks)
            ? (blocks_buf_opt + size_t(s) * block_stride_floats + size_t(m) * H)
            : (cur + size_t(m) * H);

        float sq = 0.0f;
        float qdot[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) qdot[q] = 0.0f;

        if (vec4) {
            const float4* ptr4 = reinterpret_cast<const float4*>(ptr_s);
            for (int i = tid; i < H4; i += 256) {
                const float4 v = ptr4[i];
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
                for (int q = 0; q < n_queries; ++q) {
                    const float4 qv = reinterpret_cast<const float4*>(queries + size_t(q) * H)[i];
                    qdot[q] = fmaf(v.x, qv.x, fmaf(v.y, qv.y, fmaf(v.z, qv.z, fmaf(v.w, qv.w, qdot[q]))));
                }
            }
        } else {
            for (int d = tid; d < H; d += 256) {
                const float v = ptr_s[d];
                sq = fmaf(v, v, sq);
                for (int q = 0; q < n_queries; ++q) {
                    qdot[q] = fmaf(v, queries[size_t(q) * H + d], qdot[q]);
                }
            }
        }

        const float w_sq = wave32_sum(sq);
        if (lane == 0) s_w[0][wave] = w_sq;
        for (int q = 0; q < n_queries; ++q) {
            const float w_d = wave32_sum(qdot[q]);
            if (lane == 0) s_w[1 + q][wave] = w_d;
        }
        __syncthreads();

        if (wave == 0 && lane < 8) {
            float tot_sq = s_w[0][lane];
            tot_sq += __shfl_xor(tot_sq, 4, 8);
            tot_sq += __shfl_xor(tot_sq, 2, 8);
            tot_sq += __shfl_xor(tot_sq, 1, 8);
            const float ir = rsqrtf(tot_sq / static_cast<float>(H) + 1e-6f);
            if (lane == 0) s_inv_rms[s] = ir;
            for (int q = 0; q < n_queries; ++q) {
                float td = s_w[1 + q][lane];
                td += __shfl_xor(td, 4, 8);
                td += __shfl_xor(td, 2, 8);
                td += __shfl_xor(td, 1, 8);
                if (lane == 0) s_scores[q][s] = td * ir * q_scale;
            }
        }
        __syncthreads();
    }

    // Softmax over states [0..n_states-1] for each query q
    if (tid < n_queries) {
        const int q = tid;
        float mx = NEG_MASK_SCORE;
        for (int s = 0; s < n_states; ++s) mx = fmaxf(mx, s_scores[q][s]);
        float lsum = 0.0f;
        float ex[16];
        for (int s = 0; s < n_states; ++s) {
            ex[s] = expf(s_scores[q][s] - mx);
            lsum += ex[s];
        }
        const float inv_l = 1.0f / lsum;
        for (int s = 0; s < n_states; ++s) {
            s_weff[q][s] = (ex[s] * inv_l) * s_inv_rms[s];
        }
    }
    __syncthreads();

    // Pass 2: mix values from L2 cache (float4 vectorized, single-pass across all 3 queries on Full layers!)
    const void* norms[3] = {
        w_norm_0_opt,
        w_norm_1_opt ? w_norm_1_opt : w_norm_0_opt,
        w_norm_2_opt ? w_norm_2_opt : w_norm_0_opt
    };

    auto apply_norm_vec4 = [&](float* dst, const void* wn, float sq_sum) {
        const float w_sq = wave32_sum(sq_sum);
        if (lane == 0) s_w[0][wave] = w_sq;
        __syncthreads();
        if (wave == 0 && lane < 8) {
            float tot = s_w[0][lane];
            tot += __shfl_xor(tot, 4, 8);
            tot += __shfl_xor(tot, 2, 8);
            tot += __shfl_xor(tot, 1, 8);
            if (lane == 0) s_w[0][0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float inv_r = s_w[0][0];
        float4* dst4 = reinterpret_cast<float4*>(dst);
        if (norm_w_type == INKLING_TYPE_F32) {
            const float4* w4 = reinterpret_cast<const float4*>(wn);
            for (int i = tid; i < H4; i += 256) {
                const float4 v = dst4[i];
                const float4 g = w4[i];
                dst4[i] = make_float4(v.x * inv_r * g.x, v.y * inv_r * g.y,
                                      v.z * inv_r * g.z, v.w * inv_r * g.w);
            }
        } else if (norm_w_type == INKLING_TYPE_BF16) {
            const uint2* w2 = reinterpret_cast<const uint2*>(wn);
            for (int i = tid; i < H4; i += 256) {
                const float4 v = dst4[i];
                const uint2 raw = w2[i];
                dst4[i] = make_float4(
                    v.x * inv_r * bf16_to_f32(uint16_t(raw.x)),
                    v.y * inv_r * bf16_to_f32(uint16_t(raw.x >> 16)),
                    v.z * inv_r * bf16_to_f32(uint16_t(raw.y)),
                    v.w * inv_r * bf16_to_f32(uint16_t(raw.y >> 16)));
            }
        } else {
            for (int d = tid; d < H; d += 256) {
                dst[d] = dst[d] * inv_r * read_typed_f32(wn, norm_w_type, d);
            }
        }
        __syncthreads();
    };

    if (vec4 && n_queries == 3) {
        float* d0 = out + (size_t(0) * M + m) * H;
        float* d1 = out + (size_t(1) * M + m) * H;
        float* d2 = out + (size_t(2) * M + m) * H;
        float4* d04 = reinterpret_cast<float4*>(d0);
        float4* d14 = reinterpret_cast<float4*>(d1);
        float4* d24 = reinterpret_cast<float4*>(d2);
        float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
        for (int i = tid; i < H4; i += 256) {
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < n_states; ++s) {
                const float4* p4 = reinterpret_cast<const float4*>(
                    (s < n_blocks)
                        ? (blocks_buf_opt + size_t(s) * block_stride_floats + size_t(m) * H)
                        : (cur + size_t(m) * H));
                const float4 v = p4[i];
                const float w0 = s_weff[0][s];
                const float w1 = s_weff[1][s];
                const float w2 = s_weff[2][s];
                a0.x = fmaf(w0, v.x, a0.x); a0.y = fmaf(w0, v.y, a0.y); a0.z = fmaf(w0, v.z, a0.z); a0.w = fmaf(w0, v.w, a0.w);
                a1.x = fmaf(w1, v.x, a1.x); a1.y = fmaf(w1, v.y, a1.y); a1.z = fmaf(w1, v.z, a1.z); a1.w = fmaf(w1, v.w, a1.w);
                a2.x = fmaf(w2, v.x, a2.x); a2.y = fmaf(w2, v.y, a2.y); a2.z = fmaf(w2, v.z, a2.z); a2.w = fmaf(w2, v.w, a2.w);
            }
            d04[i] = a0; d14[i] = a1; d24[i] = a2;
            if (norms[0] != nullptr) sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
            if (norms[1] != nullptr) sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
            if (norms[2] != nullptr) sq2 = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, sq2))));
        }
        if (norms[0] != nullptr) apply_norm_vec4(d0, norms[0], sq0);
        if (norms[1] != nullptr) apply_norm_vec4(d1, norms[1], sq1);
        if (norms[2] != nullptr) apply_norm_vec4(d2, norms[2], sq2);
    } else if (vec4 && n_queries == 4 && norms[0] == nullptr) {
        // Single-pass 4-query cross-pass message mix (24x in loop_ctrl: 4x fewer state reads!)
        float4* d04 = reinterpret_cast<float4*>(out + (size_t(0) * M + m) * H);
        float4* d14 = reinterpret_cast<float4*>(out + (size_t(1) * M + m) * H);
        float4* d24 = reinterpret_cast<float4*>(out + (size_t(2) * M + m) * H);
        float4* d34 = reinterpret_cast<float4*>(out + (size_t(3) * M + m) * H);
        for (int i = tid; i < H4; i += 256) {
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < n_states; ++s) {
                const float4* p4 = reinterpret_cast<const float4*>(
                    (s < n_blocks)
                        ? (blocks_buf_opt + size_t(s) * block_stride_floats + size_t(m) * H)
                        : (cur + size_t(m) * H));
                const float4 v = p4[i];
                const float w0 = s_weff[0][s];
                const float w1 = s_weff[1][s];
                const float w2 = s_weff[2][s];
                const float w3 = s_weff[3][s];
                a0.x = fmaf(w0, v.x, a0.x); a0.y = fmaf(w0, v.y, a0.y); a0.z = fmaf(w0, v.z, a0.z); a0.w = fmaf(w0, v.w, a0.w);
                a1.x = fmaf(w1, v.x, a1.x); a1.y = fmaf(w1, v.y, a1.y); a1.z = fmaf(w1, v.z, a1.z); a1.w = fmaf(w1, v.w, a1.w);
                a2.x = fmaf(w2, v.x, a2.x); a2.y = fmaf(w2, v.y, a2.y); a2.z = fmaf(w2, v.z, a2.z); a2.w = fmaf(w2, v.w, a2.w);
                a3.x = fmaf(w3, v.x, a3.x); a3.y = fmaf(w3, v.y, a3.y); a3.z = fmaf(w3, v.z, a3.z); a3.w = fmaf(w3, v.w, a3.w);
            }
            d04[i] = a0; d14[i] = a1; d24[i] = a2; d34[i] = a3;
        }
    } else if (vec4 && n_queries == 1 && H4 <= 768) {
        // Register-cached 1-query mix + fused RMSNorm (89x/prefill: eliminates 37.7 MB/call dst DRAM round-trip!)
        float* dst = out + size_t(m) * H;
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const void* wn = norms[0];
        float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < n_states; ++s) {
            const float4* p4 = reinterpret_cast<const float4*>(
                (s < n_blocks)
                    ? (blocks_buf_opt + size_t(s) * block_stride_floats + size_t(m) * H)
                    : (cur + size_t(m) * H));
            const float w = s_weff[0][s];
            if (tid < H4) {
                const float4 v = p4[tid];
                r0.x = fmaf(w, v.x, r0.x); r0.y = fmaf(w, v.y, r0.y); r0.z = fmaf(w, v.z, r0.z); r0.w = fmaf(w, v.w, r0.w);
            }
            if (tid + 256 < H4) {
                const float4 v = p4[tid + 256];
                r1.x = fmaf(w, v.x, r1.x); r1.y = fmaf(w, v.y, r1.y); r1.z = fmaf(w, v.z, r1.z); r1.w = fmaf(w, v.w, r1.w);
            }
            if (tid + 512 < H4) {
                const float4 v = p4[tid + 512];
                r2.x = fmaf(w, v.x, r2.x); r2.y = fmaf(w, v.y, r2.y); r2.z = fmaf(w, v.z, r2.z); r2.w = fmaf(w, v.w, r2.w);
            }
        }
        if (wn == nullptr) {
            if (tid < H4)       dst4[tid]       = r0;
            if (tid + 256 < H4) dst4[tid + 256] = r1;
            if (tid + 512 < H4) dst4[tid + 512] = r2;
        } else {
            float sq = 0.0f;
            if (tid < H4)       sq = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, fmaf(r0.w, r0.w, sq))));
            if (tid + 256 < H4) sq = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sq))));
            if (tid + 512 < H4) sq = fmaf(r2.x, r2.x, fmaf(r2.y, r2.y, fmaf(r2.z, r2.z, fmaf(r2.w, r2.w, sq))));
            const float w_sq = wave32_sum(sq);
            if (lane == 0) s_w[0][wave] = w_sq;
            __syncthreads();
            if (wave == 0 && lane < 8) {
                float tot = s_w[0][lane];
                tot += __shfl_xor(tot, 4, 8);
                tot += __shfl_xor(tot, 2, 8);
                tot += __shfl_xor(tot, 1, 8);
                if (lane == 0) s_w[0][0] = rsqrtf(tot / static_cast<float>(H) + eps);
            }
            __syncthreads();
            const float inv_r = s_w[0][0];
            auto write_scaled = [&](int idx, float4 rv) {
                if (norm_w_type == INKLING_TYPE_F32) {
                    const float4 g = reinterpret_cast<const float4*>(wn)[idx];
                    dst4[idx] = make_float4(rv.x * inv_r * g.x, rv.y * inv_r * g.y,
                                            rv.z * inv_r * g.z, rv.w * inv_r * g.w);
                } else if (norm_w_type == INKLING_TYPE_BF16) {
                    const uint2 raw = reinterpret_cast<const uint2*>(wn)[idx];
                    dst4[idx] = make_float4(
                        rv.x * inv_r * bf16_to_f32(uint16_t(raw.x)),
                        rv.y * inv_r * bf16_to_f32(uint16_t(raw.x >> 16)),
                        rv.z * inv_r * bf16_to_f32(uint16_t(raw.y)),
                        rv.w * inv_r * bf16_to_f32(uint16_t(raw.y >> 16)));
                } else {
                    const int d0 = idx * 4;
                    dst4[idx] = make_float4(
                        rv.x * inv_r * read_typed_f32(wn, norm_w_type, d0 + 0),
                        rv.y * inv_r * read_typed_f32(wn, norm_w_type, d0 + 1),
                        rv.z * inv_r * read_typed_f32(wn, norm_w_type, d0 + 2),
                        rv.w * inv_r * read_typed_f32(wn, norm_w_type, d0 + 3));
                }
            };
            if (tid < H4)       write_scaled(tid,       r0);
            if (tid + 256 < H4) write_scaled(tid + 256, r1);
            if (tid + 512 < H4) write_scaled(tid + 512, r2);
        }
    } else if (vec4) {
        for (int q = 0; q < n_queries; ++q) {
            float* dst = out + (size_t(q) * M + m) * H;
            float4* dst4 = reinterpret_cast<float4*>(dst);
            const void* wn = (q < 3) ? norms[q] : nullptr;
            float sq = 0.0f;
            for (int i = tid; i < H4; i += 256) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < n_states; ++s) {
                    const float4* p4 = reinterpret_cast<const float4*>(
                        (s < n_blocks)
                            ? (blocks_buf_opt + size_t(s) * block_stride_floats + size_t(m) * H)
                            : (cur + size_t(m) * H));
                    const float4 v = p4[i];
                    const float w  = s_weff[q][s];
                    acc.x = fmaf(w, v.x, acc.x); acc.y = fmaf(w, v.y, acc.y);
                    acc.z = fmaf(w, v.z, acc.z); acc.w = fmaf(w, v.w, acc.w);
                }
                dst4[i] = acc;
                if (wn != nullptr) {
                    sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq))));
                }
            }
            if (wn != nullptr) apply_norm_vec4(dst, wn, sq);
        }
    } else {
        for (int q = 0; q < n_queries; ++q) {
            float* dst = out + (size_t(q) * M + m) * H;
            const void* wn = (q < 3) ? norms[q] : nullptr;
            float sq = 0.0f;
            for (int d = tid; d < H; d += 256) {
                float acc = 0.0f;
                for (int s = 0; s < n_states; ++s) {
                    const float* ptr_s = (s < n_blocks)
                        ? (blocks_buf_opt + size_t(s) * block_stride_floats + size_t(m) * H)
                        : (cur + size_t(m) * H);
                    acc = fmaf(s_weff[q][s], ptr_s[d], acc);
                }
                dst[d] = acc;
                if (wn != nullptr) sq = fmaf(acc, acc, sq);
            }
            if (wn != nullptr) {
                const float w_sq = wave32_sum(sq);
                if (lane == 0) s_w[0][wave] = w_sq;
                __syncthreads();
                if (wave == 0) {
                    const float tot = wave32_sum(lane < 8 ? s_w[0][lane] : 0.0f);
                    if (lane == 0) s_w[0][0] = rsqrtf(tot / static_cast<float>(H) + eps);
                }
                __syncthreads();
                const float inv_r = s_w[0][0];
                for (int d = tid; d < H; d += 256) {
                    dst[d] = dst[d] * inv_r * read_typed_f32(wn, norm_w_type, d);
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// 3. Fused Cross-Pass Rank-64 Gated Loop Controller + RMSNorm
// ============================================================================
__global__ __launch_bounds__(256)
void k_inkling_loop_ctrl_norm_concat(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    float* __restrict__ concat_norm_out, // [M, 2*H]
    int H,
    float eps
) {
    const int m    = int(blockIdx.x);
    const int half = int(blockIdx.y); // 0 -> cur, 1 -> msg
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* src = (half == 0 ? cur : msg) + size_t(m) * H;
    float* dst       = concat_norm_out + size_t(m) * (2 * H) + half * H;

    float sq = 0.0f;
    const bool fast_reg = ((H & 3) == 0) && ((H >> 2) <= 768);
    float4 rv0 = make_float4(0, 0, 0, 0), rv1 = make_float4(0, 0, 0, 0), rv2 = make_float4(0, 0, 0, 0);
    if (fast_reg) {
        const int H4 = H >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        if (tid < H4) {
            rv0 = src4[tid];
            sq = fmaf(rv0.x, rv0.x, fmaf(rv0.y, rv0.y, fmaf(rv0.z, rv0.z, fmaf(rv0.w, rv0.w, sq))));
        }
        if (tid + 256 < H4) {
            rv1 = src4[tid + 256];
            sq = fmaf(rv1.x, rv1.x, fmaf(rv1.y, rv1.y, fmaf(rv1.z, rv1.z, fmaf(rv1.w, rv1.w, sq))));
        }
        if (tid + 512 < H4) {
            rv2 = src4[tid + 512];
            sq = fmaf(rv2.x, rv2.x, fmaf(rv2.y, rv2.y, fmaf(rv2.z, rv2.z, fmaf(rv2.w, rv2.w, sq))));
        }
    } else if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (int i = tid; i < H4; i += 256) {
            const float4 v = src4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (int d = tid; d < H; d += 256) {
            const float v = src[d];
            sq = fmaf(v, v, sq);
        }
    }
    __shared__ float s_w[8];
    const float wsum = wave32_sum(sq);
    if (lane == 0) s_w[wave] = wsum;
    __syncthreads();
    if (wave == 0 && lane < 8) {
        float tot = s_w[lane];
        tot += __shfl_xor(tot, 4, 8);
        tot += __shfl_xor(tot, 2, 8);
        tot += __shfl_xor(tot, 1, 8);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv_rms = s_w[0];
    if (fast_reg) {
        const int H4 = H >> 2;
        float4* dst4 = reinterpret_cast<float4*>(dst);
        if (tid < H4)       dst4[tid]       = make_float4(rv0.x * inv_rms, rv0.y * inv_rms, rv0.z * inv_rms, rv0.w * inv_rms);
        if (tid + 256 < H4) dst4[tid + 256] = make_float4(rv1.x * inv_rms, rv1.y * inv_rms, rv1.z * inv_rms, rv1.w * inv_rms);
        if (tid + 512 < H4) dst4[tid + 512] = make_float4(rv2.x * inv_rms, rv2.y * inv_rms, rv2.z * inv_rms, rv2.w * inv_rms);
    } else if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        float4* dst4       = reinterpret_cast<float4*>(dst);
        for (int i = tid; i < H4; i += 256) {
            const float4 v = src4[i];
            dst4[i] = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
        }
    } else {
        for (int d = tid; d < H; d += 256) dst[d] = src[d] * inv_rms;
    }
}

template <int W_TYPE>
__device__ __forceinline__ _Float16 read_typed_fp16(const void* ptr, size_t idx) {
    if constexpr (W_TYPE == INKLING_TYPE_BF16) {
        return static_cast<_Float16>(bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]));
    } else if constexpr (W_TYPE == INKLING_TYPE_F16) {
        return static_cast<const _Float16*>(ptr)[idx];
    } else {
        return static_cast<_Float16>(static_cast<const float*>(ptr)[idx]);
    }
}

template <int W_TYPE>
__device__ __forceinline__ void load_typed_32_to_lds(const void* ptr, size_t off, _Float16* dst) {
    if constexpr (W_TYPE == INKLING_TYPE_BF16) {
        const uint16_t* bp = static_cast<const uint16_t*>(ptr) + off;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 raw = *reinterpret_cast<const uint4*>(bp + q * 8);
            const Half8 h8 = {
                static_cast<_Float16>(bf16_to_f32(uint16_t(raw.x))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(raw.x >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(raw.y))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(raw.y >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(raw.z))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(raw.z >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(raw.w))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(raw.w >> 16)))
            };
            *reinterpret_cast<Half8*>(dst + q * 8) = h8;
        }
    } else if constexpr (W_TYPE == INKLING_TYPE_F16) {
        const _Float16* hp = static_cast<const _Float16*>(ptr) + off;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            *reinterpret_cast<Half8*>(dst + q * 8) = *reinterpret_cast<const Half8*>(hp + q * 8);
        }
    } else {
        const float* fp = static_cast<const float*>(ptr) + off;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v0 = *reinterpret_cast<const float4*>(fp + q * 8 + 0);
            const float4 v1 = *reinterpret_cast<const float4*>(fp + q * 8 + 4);
            const Half8 h8 = {
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
            };
            *reinterpret_cast<Half8*>(dst + q * 8) = h8;
        }
    }
}

// Fused Prefill norm_concat + W_down GEMM (M > 8, rank <= 64, F32/F16/BF16):
// Exploits linearity: W_down @ [cur*inv_cur, msg*inv_msg] = inv_cur*(W_down_cur @ cur) + inv_msg*(W_down_msg @ msg)
// BM=16, BN=64, BK=64, 128t (4 waves), 11.6 KiB LDS, 0 spills, eliminates 37.7 MB concat_norm DRAM round-trip!
template <int DOWN_TYPE>
__global__ __launch_bounds__(128, 4)
void k_inkling_loop_ctrl_norm_down_wmma(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const void* __restrict__ w_down, // [rank, 2*H]
    float* __restrict__ gate_out,    // [M, rank]
    int M,
    int H,
    int rank,
    float eps
) {
    const int bm      = int(blockIdx.x) * 16;
    const int tid     = int(threadIdx.x); // 0..127
    const int wave    = tid >> 5;         // 0..3 -> 16 N cols/wave
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;

    __shared__ alignas(16) _Float16 s_A[16][72];
    __shared__ alignas(16) _Float16 s_B[64][72];
    __shared__ float s_inv_cur[16];
    __shared__ float s_inv_msg[16];

    const int a_row  = tid >> 3;        // 0..15
    const int a_col8 = (tid & 7) * 8;   // 0..56
    const int b_row  = tid >> 1;        // 0..63
    const int b_col  = (tid & 1) * 32;  // 0 or 32
    const int gm_a   = bm + a_row;
    const size_t w_stride = size_t(2) * H;
    const bool h_aligned8 = ((H & 7) == 0);
    const bool h_aligned4 = ((H & 3) == 0);

    // Loop 1: cur @ W_down_cur^T + RMS(cur)
    Float8 acc_cur = {0,0,0,0,0,0,0,0};
    float sq_cur = 0.0f;
    for (int k0 = 0; k0 < H; k0 += 64) {
        if (b_row < rank && k0 + b_col + 31 < H && h_aligned8) {
            load_typed_32_to_lds<DOWN_TYPE>(w_down, size_t(b_row) * w_stride + k0 + b_col, &s_B[b_row][b_col]);
        } else {
            for (int q = 0; q < 32; ++q) {
                s_B[b_row][b_col + q] = (b_row < rank && k0 + b_col + q < H)
                    ? read_typed_fp16<DOWN_TYPE>(w_down, size_t(b_row) * w_stride + k0 + b_col + q)
                    : static_cast<_Float16>(0.0f);
            }
        }
        if (gm_a < M && k0 + a_col8 + 7 < H && h_aligned4) {
            const float* cp = cur + size_t(gm_a) * H + k0 + a_col8;
            const float4 v0 = *reinterpret_cast<const float4*>(cp + 0);
            const float4 v1 = *reinterpret_cast<const float4*>(cp + 4);
            sq_cur = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, sq_cur))));
            sq_cur = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq_cur))));
            *reinterpret_cast<Half8*>(&s_A[a_row][a_col8]) = Half8{
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)};
        } else {
            for (int q = 0; q < 8; ++q) {
                const float v = (gm_a < M && k0 + a_col8 + q < H) ? cur[size_t(gm_a) * H + k0 + a_col8 + q] : 0.0f;
                sq_cur = fmaf(v, v, sq_cur);
                s_A[a_row][a_col8 + q] = static_cast<_Float16>(v);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const Half16 a = load_half16_lds(&s_A[lane16][ks * 16]);
            const Half16 b = load_half16_lds(&s_B[wave * 16 + lane16][ks * 16]);
            acc_cur = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc_cur);
        }
        __syncthreads();
    }
    sq_cur += __shfl_xor(sq_cur, 4, 8);
    sq_cur += __shfl_xor(sq_cur, 2, 8);
    sq_cur += __shfl_xor(sq_cur, 1, 8);
    if ((tid & 7) == 0) s_inv_cur[a_row] = rsqrtf(sq_cur / static_cast<float>(H) + eps);

    // Loop 2: msg @ W_down_msg^T + RMS(msg)
    Float8 acc_msg = {0,0,0,0,0,0,0,0};
    float sq_msg = 0.0f;
    for (int k0 = 0; k0 < H; k0 += 64) {
        if (b_row < rank && k0 + b_col + 31 < H && h_aligned8) {
            load_typed_32_to_lds<DOWN_TYPE>(w_down, size_t(b_row) * w_stride + H + k0 + b_col, &s_B[b_row][b_col]);
        } else {
            for (int q = 0; q < 32; ++q) {
                s_B[b_row][b_col + q] = (b_row < rank && k0 + b_col + q < H)
                    ? read_typed_fp16<DOWN_TYPE>(w_down, size_t(b_row) * w_stride + H + k0 + b_col + q)
                    : static_cast<_Float16>(0.0f);
            }
        }
        if (gm_a < M && k0 + a_col8 + 7 < H && h_aligned4) {
            const float* mp = msg + size_t(gm_a) * H + k0 + a_col8;
            const float4 v0 = *reinterpret_cast<const float4*>(mp + 0);
            const float4 v1 = *reinterpret_cast<const float4*>(mp + 4);
            sq_msg = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, sq_msg))));
            sq_msg = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq_msg))));
            *reinterpret_cast<Half8*>(&s_A[a_row][a_col8]) = Half8{
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)};
        } else {
            for (int q = 0; q < 8; ++q) {
                const float v = (gm_a < M && k0 + a_col8 + q < H) ? msg[size_t(gm_a) * H + k0 + a_col8 + q] : 0.0f;
                sq_msg = fmaf(v, v, sq_msg);
                s_A[a_row][a_col8 + q] = static_cast<_Float16>(v);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const Half16 a = load_half16_lds(&s_A[lane16][ks * 16]);
            const Half16 b = load_half16_lds(&s_B[wave * 16 + lane16][ks * 16]);
            acc_msg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc_msg);
        }
        __syncthreads();
    }
    sq_msg += __shfl_xor(sq_msg, 4, 8);
    sq_msg += __shfl_xor(sq_msg, 2, 8);
    sq_msg += __shfl_xor(sq_msg, 1, 8);
    if ((tid & 7) == 0) s_inv_msg[a_row] = rsqrtf(sq_msg / static_cast<float>(H) + eps);
    __syncthreads();

    const int gn = wave * 16 + lane16;
    if (gn < rank) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = 2 * j + lane_hi;
            const int gm = bm + r;
            if (gm < M) {
                gate_out[size_t(gm) * rank + gn] =
                    fmaf(acc_msg[j], s_inv_msg[r], acc_cur[j] * s_inv_cur[r]);
            }
        }
    }
}

// Single-Launch Super-Fused Prefill Loop Controller (M > 8, rank <= 64, F32/F16/BF16):
// Persistent grid <= 68 WGs (256t, BM=16, BK=128, BN=128, 24.5 KiB LDS -> 2 WGs/CU):
// Caps concurrent working set at <= 30.1 MB (< 32 MiB MALL!) so cur, msg, and out hit MALL
// across Stage A (norm_down), Stage B (gain/forget WMMA + coalesced float4 blend), and Stage C (RMSNorm)!
template <int W_TYPE>
__global__ __launch_bounds__(256, 2)
void k_inkling_loop_ctrl_fused_wmma(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const void* __restrict__ w_down,      // [rank, 2*H]
    const void* __restrict__ w_gain,      // [H, rank]
    const void* __restrict__ w_forget,    // [H, rank]
    const void* __restrict__ w_norm_opt,  // [H] or nullptr
    int norm_w_type,
    float* __restrict__ out,              // [M, H]
    int M,
    int H,
    int rank,
    float eps
) {
    const int tid     = int(threadIdx.x); // 0..255
    const int wave    = tid >> 5;         // 0..7
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int a_row   = tid >> 4;         // 0..15 (16 rows x 16 threads/row)
    const int a_col8  = (tid & 15) * 8;   // 0..120
    const int b_row   = tid >> 2;         // 0..63 (64 rows x 4 threads/row)
    const int b_col   = (tid & 3) * 32;   // 0, 32, 64, 96
    const int wave_k  = wave >> 2;        // 0..1 (K-half: 0 or 64)
    const int wave_n  = wave & 3;         // 0..3 (N-quarter: 0,16,32,48)
    const int w_row   = tid >> 1;         // 0..127 (128 rows x 2 threads/row)
    const int w_col   = (tid & 1) * 32;   // 0 or 32
    const size_t w_stride = size_t(2) * H;
    const int n_tiles = (M + 15) >> 4;
    const bool h_aligned8    = ((H & 7) == 0);
    const bool h_aligned4    = ((H & 3) == 0);
    const bool rank_aligned8 = ((rank & 7) == 0);

    __shared__ alignas(16) _Float16 s_G[16][80]; // 2,560 B (bank-conflict-free)
    __shared__ union {
        struct {
            alignas(16) _Float16 s_A[16][136];   // 4,352 B
            alignas(16) _Float16 s_B[64][136];   // 17,408 B
        } a; // 21,760 B
        struct {
            alignas(16) _Float16 s_W[128][72];   // 18,432 B
        } b;
        struct {
            alignas(16) float s_g[16][128];      // 8,192 B
            alignas(16) float s_f[16][128];      // 8,192 B
        } gf; // 16,384 B
        alignas(16) float s_red[4][16][16];      // 4,096 B
    } smem;
    __shared__ float s_inv_cur[16];
    __shared__ float s_inv_msg[16];
    __shared__ float s_inv_out[16];

    for (int tile = int(blockIdx.x); tile < n_tiles; tile += int(gridDim.x)) {
        const int bm   = tile * 16;
        const int gm_a = bm + a_row;

        // ---- Stage A, Loop 1: cur @ W_down_cur^T + RMS(cur) ----
        Float8 acc_cur = {0,0,0,0,0,0,0,0};
        float sq_cur = 0.0f;
        for (int k0 = 0; k0 < H; k0 += 128) {
            if (b_row < rank && k0 + b_col + 31 < H && h_aligned8) {
                load_typed_32_to_lds<W_TYPE>(w_down, size_t(b_row) * w_stride + k0 + b_col, &smem.a.s_B[b_row][b_col]);
            } else {
                for (int q = 0; q < 32; ++q) {
                    smem.a.s_B[b_row][b_col + q] = (b_row < rank && k0 + b_col + q < H)
                        ? read_typed_fp16<W_TYPE>(w_down, size_t(b_row) * w_stride + k0 + b_col + q)
                        : static_cast<_Float16>(0.0f);
                }
            }
            if (gm_a < M && k0 + a_col8 + 7 < H && h_aligned4) {
                const float* cp = cur + size_t(gm_a) * H + k0 + a_col8;
                const float4 v0 = *reinterpret_cast<const float4*>(cp + 0);
                const float4 v1 = *reinterpret_cast<const float4*>(cp + 4);
                sq_cur = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, sq_cur))));
                sq_cur = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq_cur))));
                *reinterpret_cast<Half8*>(&smem.a.s_A[a_row][a_col8]) = Half8{
                    static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                    static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                    static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                    static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)};
            } else {
                for (int q = 0; q < 8; ++q) {
                    const float v = (gm_a < M && k0 + a_col8 + q < H) ? cur[size_t(gm_a) * H + k0 + a_col8 + q] : 0.0f;
                    sq_cur = fmaf(v, v, sq_cur);
                    smem.a.s_A[a_row][a_col8 + q] = static_cast<_Float16>(v);
                }
            }
            __syncthreads();
            const int ko_base = wave_k * 64;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const Half16 a = load_half16_lds(&smem.a.s_A[lane16][ko_base + ks * 16]);
                const Half16 b = load_half16_lds(&smem.a.s_B[wave_n * 16 + lane16][ko_base + ks * 16]);
                acc_cur = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc_cur);
            }
            __syncthreads();
        }
        sq_cur = halfwave16_sum(sq_cur);
        if ((tid & 15) == 0) s_inv_cur[a_row] = rsqrtf(sq_cur / static_cast<float>(H) + eps);
        if (wave_k == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem.s_red[wave_n][2 * j + lane_hi][lane16] = acc_cur[j];
        }
        __syncthreads();
        if (wave_k == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                acc_cur[j] = (acc_cur[j] + smem.s_red[wave_n][r][lane16]) * s_inv_cur[r];
            }
        }
        __syncthreads();

        // ---- Stage A, Loop 2: msg @ W_down_msg^T + RMS(msg) -> s_G[16][64] ----
        Float8 acc_msg = {0,0,0,0,0,0,0,0};
        float sq_msg = 0.0f;
        for (int k0 = 0; k0 < H; k0 += 128) {
            if (b_row < rank && k0 + b_col + 31 < H && h_aligned8) {
                load_typed_32_to_lds<W_TYPE>(w_down, size_t(b_row) * w_stride + H + k0 + b_col, &smem.a.s_B[b_row][b_col]);
            } else {
                for (int q = 0; q < 32; ++q) {
                    smem.a.s_B[b_row][b_col + q] = (b_row < rank && k0 + b_col + q < H)
                        ? read_typed_fp16<W_TYPE>(w_down, size_t(b_row) * w_stride + H + k0 + b_col + q)
                        : static_cast<_Float16>(0.0f);
                }
            }
            if (gm_a < M && k0 + a_col8 + 7 < H && h_aligned4) {
                const float* mp = msg + size_t(gm_a) * H + k0 + a_col8;
                const float4 v0 = *reinterpret_cast<const float4*>(mp + 0);
                const float4 v1 = *reinterpret_cast<const float4*>(mp + 4);
                sq_msg = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, sq_msg))));
                sq_msg = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq_msg))));
                *reinterpret_cast<Half8*>(&smem.a.s_A[a_row][a_col8]) = Half8{
                    static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                    static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                    static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                    static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)};
            } else {
                for (int q = 0; q < 8; ++q) {
                    const float v = (gm_a < M && k0 + a_col8 + q < H) ? msg[size_t(gm_a) * H + k0 + a_col8 + q] : 0.0f;
                    sq_msg = fmaf(v, v, sq_msg);
                    smem.a.s_A[a_row][a_col8 + q] = static_cast<_Float16>(v);
                }
            }
            __syncthreads();
            const int ko_base = wave_k * 64;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const Half16 a = load_half16_lds(&smem.a.s_A[lane16][ko_base + ks * 16]);
                const Half16 b = load_half16_lds(&smem.a.s_B[wave_n * 16 + lane16][ko_base + ks * 16]);
                acc_msg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc_msg);
            }
            __syncthreads();
        }
        sq_msg = halfwave16_sum(sq_msg);
        if ((tid & 15) == 0) s_inv_msg[a_row] = rsqrtf(sq_msg / static_cast<float>(H) + eps);
        if (wave_k == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem.s_red[wave_n][2 * j + lane_hi][lane16] = acc_msg[j];
        }
        __syncthreads();
        if (wave_k == 0) {
            const int gn = wave_n * 16 + lane16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                const float gval = (gn < rank)
                    ? fmaf(acc_msg[j] + smem.s_red[wave_n][r][lane16], s_inv_msg[r], acc_cur[j])
                    : 0.0f;
                s_G[r][gn] = static_cast<_Float16>(gval);
            }
        }
        __syncthreads();

        // ---- Stage B: gain/forget WMMA + coalesced float4 blend + sq_out ----
        auto load_w128 = [&](const void* wptr, int hn) {
            const int gn_ld = hn + w_row;
            if (gn_ld < H && w_col + 31 < rank && rank_aligned8) {
                load_typed_32_to_lds<W_TYPE>(wptr, size_t(gn_ld) * rank + w_col, &smem.b.s_W[w_row][w_col]);
            } else {
                for (int q = 0; q < 32; ++q) {
                    smem.b.s_W[w_row][w_col + q] = (gn_ld < H && w_col + q < rank)
                        ? read_typed_fp16<W_TYPE>(wptr, size_t(gn_ld) * rank + w_col + q)
                        : static_cast<_Float16>(0.0f);
                }
            }
        };

        float sq_out = 0.0f;
        for (int hn = 0; hn < H; hn += 128) {
            load_w128(w_gain, hn);
            __syncthreads();
            Float8 gv = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const Half16 a = load_half16_lds(&s_G[lane16][ks * 16]);
                const Half16 b = load_half16_lds(&smem.b.s_W[wave * 16 + lane16][ks * 16]);
                gv = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, gv);
            }
            __syncthreads();
            load_w128(w_forget, hn);
            __syncthreads();
            Float8 fv = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const Half16 a = load_half16_lds(&s_G[lane16][ks * 16]);
                const Half16 b = load_half16_lds(&smem.b.s_W[wave * 16 + lane16][ks * 16]);
                fv = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, fv);
            }
            __syncthreads();
            const int lc = wave * 16 + lane16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                smem.gf.s_g[r][lc] = gv[j];
                smem.gf.s_f[r][lc] = fv[j];
            }
            __syncthreads();
            if (gm_a < M && hn + a_col8 + 7 < H && h_aligned4) {
                const size_t off = size_t(gm_a) * H + hn + a_col8;
                const float4 c0 = *reinterpret_cast<const float4*>(cur + off + 0);
                const float4 c1 = *reinterpret_cast<const float4*>(cur + off + 4);
                const float4 m0 = *reinterpret_cast<const float4*>(msg + off + 0);
                const float4 m1 = *reinterpret_cast<const float4*>(msg + off + 4);
                const float4 g0 = *reinterpret_cast<const float4*>(&smem.gf.s_g[a_row][a_col8 + 0]);
                const float4 g1 = *reinterpret_cast<const float4*>(&smem.gf.s_g[a_row][a_col8 + 4]);
                const float4 f0 = *reinterpret_cast<const float4*>(&smem.gf.s_f[a_row][a_col8 + 0]);
                const float4 f1 = *reinterpret_cast<const float4*>(&smem.gf.s_f[a_row][a_col8 + 4]);
                const float4 y0 = make_float4(
                    (c0.x - fast_tanh_f32(f0.x) * c0.x) + fast_tanh_f32(g0.x) * m0.x,
                    (c0.y - fast_tanh_f32(f0.y) * c0.y) + fast_tanh_f32(g0.y) * m0.y,
                    (c0.z - fast_tanh_f32(f0.z) * c0.z) + fast_tanh_f32(g0.z) * m0.z,
                    (c0.w - fast_tanh_f32(f0.w) * c0.w) + fast_tanh_f32(g0.w) * m0.w);
                const float4 y1 = make_float4(
                    (c1.x - fast_tanh_f32(f1.x) * c1.x) + fast_tanh_f32(g1.x) * m1.x,
                    (c1.y - fast_tanh_f32(f1.y) * c1.y) + fast_tanh_f32(g1.y) * m1.y,
                    (c1.z - fast_tanh_f32(f1.z) * c1.z) + fast_tanh_f32(g1.z) * m1.z,
                    (c1.w - fast_tanh_f32(f1.w) * c1.w) + fast_tanh_f32(g1.w) * m1.w);
                *reinterpret_cast<float4*>(out + off + 0) = y0;
                *reinterpret_cast<float4*>(out + off + 4) = y1;
                sq_out = fmaf(y0.x, y0.x, fmaf(y0.y, y0.y, fmaf(y0.z, y0.z, fmaf(y0.w, y0.w, sq_out))));
                sq_out = fmaf(y1.x, y1.x, fmaf(y1.y, y1.y, fmaf(y1.z, y1.z, fmaf(y1.w, y1.w, sq_out))));
            } else if (gm_a < M) {
                for (int q = 0; q < 8; ++q) {
                    const int d = hn + a_col8 + q;
                    if (d < H) {
                        const size_t idx = size_t(gm_a) * H + d;
                        const float cv = cur[idx];
                        const float mv = msg[idx];
                        const float y = (cv - fast_tanh_f32(smem.gf.s_f[a_row][a_col8 + q]) * cv)
                                      + fast_tanh_f32(smem.gf.s_g[a_row][a_col8 + q]) * mv;
                        out[idx] = y;
                        sq_out = fmaf(y, y, sq_out);
                    }
                }
            }
            __syncthreads();
        }

        // ---- Stage C: Optional Fused RMSNorm in-place (100% MALL hit on out[bm..bm+15, :]) ----
        if (w_norm_opt != nullptr) {
            sq_out = halfwave16_sum(sq_out);
            if ((tid & 15) == 0) s_inv_out[a_row] = rsqrtf(sq_out / static_cast<float>(H) + eps);
            __syncthreads();

            const int rows_this = min(16, M - bm);
            if (h_aligned4 && norm_w_type == INKLING_TYPE_BF16) {
                const int H4 = H >> 2;
                const uint2* w2 = reinterpret_cast<const uint2*>(w_norm_opt);
                float4* out4    = reinterpret_cast<float4*>(out);
                for (int i = tid; i < H4; i += 256) {
                    const uint2 raw = w2[i];
                    const float4 g = make_float4(
                        bf16_to_f32(uint16_t(raw.x)), bf16_to_f32(uint16_t(raw.x >> 16)),
                        bf16_to_f32(uint16_t(raw.y)), bf16_to_f32(uint16_t(raw.y >> 16)));
                    for (int r = 0; r < rows_this; ++r) {
                        const float inv = s_inv_out[r];
                        float4* p = out4 + size_t(bm + r) * H4 + i;
                        const float4 v = *p;
                        *p = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
                    }
                }
            } else if (h_aligned4 && norm_w_type == INKLING_TYPE_F32) {
                const int H4 = H >> 2;
                const float4* w4 = reinterpret_cast<const float4*>(w_norm_opt);
                float4* out4     = reinterpret_cast<float4*>(out);
                for (int i = tid; i < H4; i += 256) {
                    const float4 g = w4[i];
                    for (int r = 0; r < rows_this; ++r) {
                        const float inv = s_inv_out[r];
                        float4* p = out4 + size_t(bm + r) * H4 + i;
                        const float4 v = *p;
                        *p = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
                    }
                }
            } else if (h_aligned4 && norm_w_type == INKLING_TYPE_F16) {
                const int H4 = H >> 2;
                const uint2* w2 = reinterpret_cast<const uint2*>(w_norm_opt);
                float4* out4    = reinterpret_cast<float4*>(out);
                for (int i = tid; i < H4; i += 256) {
                    const uint2 raw = w2[i];
                    const float4 g = make_float4(
                        fp16_to_f32(uint16_t(raw.x)), fp16_to_f32(uint16_t(raw.x >> 16)),
                        fp16_to_f32(uint16_t(raw.y)), fp16_to_f32(uint16_t(raw.y >> 16)));
                    for (int r = 0; r < rows_this; ++r) {
                        const float inv = s_inv_out[r];
                        float4* p = out4 + size_t(bm + r) * H4 + i;
                        const float4 v = *p;
                        *p = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
                    }
                }
            } else {
                for (int d = tid; d < H; d += 256) {
                    const float g = read_typed_f32(w_norm_opt, norm_w_type, d);
                    for (int r = 0; r < rows_this; ++r) {
                        const size_t idx = size_t(bm + r) * H + d;
                        out[idx] = out[idx] * s_inv_out[r] * g;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Multi-CU Parallel Loop-Controller Apply (M <= 8, ZERO workspace!):
// grid((H + 63) / 64, M) = 36*M WGs saturating all 40 CUs; 4 coalesced lanes/row -> ~35x faster than dim3(1)!
template <int GF_TYPE>
__global__ __launch_bounds__(256, 4)
void k_inkling_loop_ctrl_apply_parallel(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gate,
    const void* __restrict__ w_gain,
    const void* __restrict__ w_forget,
    float* __restrict__ out,
    int H,
    int rank
) {
    const int d   = int(blockIdx.x) * 64 + (int(threadIdx.x) >> 2);
    const int l4  = int(threadIdx.x) & 3;
    const int m   = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ alignas(16) float s_gate[256];
    const float* gsrc = gate + size_t(m) * rank;
    if (tid < rank) s_gate[tid] = gsrc[tid];
    __syncthreads();

    if (d >= H) return;

    float gd = 0.0f;
    float fd = 0.0f;
    const size_t row_off = size_t(d) * rank;

    if ((rank & 3) == 0) {
        for (int r = l4 * 4; r < rank; r += 16) {
            const float4 gv = *reinterpret_cast<const float4*>(&s_gate[r]);
            if constexpr (GF_TYPE == INKLING_TYPE_F32) {
                const float4 wg = *reinterpret_cast<const float4*>(static_cast<const float*>(w_gain) + row_off + r);
                const float4 wf = *reinterpret_cast<const float4*>(static_cast<const float*>(w_forget) + row_off + r);
                gd = fmaf(wg.x, gv.x, fmaf(wg.y, gv.y, fmaf(wg.z, gv.z, fmaf(wg.w, gv.w, gd))));
                fd = fmaf(wf.x, gv.x, fmaf(wf.y, gv.y, fmaf(wf.z, gv.z, fmaf(wf.w, gv.w, fd))));
            } else if constexpr (GF_TYPE == INKLING_TYPE_BF16) {
                const uint2 raw_g = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(w_gain) + row_off + r);
                const uint2 raw_f = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(w_forget) + row_off + r);
                gd = fmaf(bf16_to_f32(uint16_t(raw_g.x)),       gv.x,
                     fmaf(bf16_to_f32(uint16_t(raw_g.x >> 16)), gv.y,
                     fmaf(bf16_to_f32(uint16_t(raw_g.y)),       gv.z,
                     fmaf(bf16_to_f32(uint16_t(raw_g.y >> 16)), gv.w, gd))));
                fd = fmaf(bf16_to_f32(uint16_t(raw_f.x)),       gv.x,
                     fmaf(bf16_to_f32(uint16_t(raw_f.x >> 16)), gv.y,
                     fmaf(bf16_to_f32(uint16_t(raw_f.y)),       gv.z,
                     fmaf(bf16_to_f32(uint16_t(raw_f.y >> 16)), gv.w, fd))));
            } else {
                const uint2 raw_g = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(w_gain) + row_off + r);
                const uint2 raw_f = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(w_forget) + row_off + r);
                gd = fmaf(fp16_to_f32(uint16_t(raw_g.x)),       gv.x,
                     fmaf(fp16_to_f32(uint16_t(raw_g.x >> 16)), gv.y,
                     fmaf(fp16_to_f32(uint16_t(raw_g.y)),       gv.z,
                     fmaf(fp16_to_f32(uint16_t(raw_g.y >> 16)), gv.w, gd))));
                fd = fmaf(fp16_to_f32(uint16_t(raw_f.x)),       gv.x,
                     fmaf(fp16_to_f32(uint16_t(raw_f.x >> 16)), gv.y,
                     fmaf(fp16_to_f32(uint16_t(raw_f.y)),       gv.z,
                     fmaf(fp16_to_f32(uint16_t(raw_f.y >> 16)), gv.w, fd))));
            }
        }
    } else {
        for (int r = l4; r < rank; r += 4) {
            const float gv = s_gate[r];
            float wg, wf;
            if constexpr (GF_TYPE == INKLING_TYPE_F32) {
                wg = static_cast<const float*>(w_gain)[row_off + r];
                wf = static_cast<const float*>(w_forget)[row_off + r];
            } else if constexpr (GF_TYPE == INKLING_TYPE_BF16) {
                wg = bf16_to_f32(static_cast<const uint16_t*>(w_gain)[row_off + r]);
                wf = bf16_to_f32(static_cast<const uint16_t*>(w_forget)[row_off + r]);
            } else {
                wg = fp16_to_f32(static_cast<const uint16_t*>(w_gain)[row_off + r]);
                wf = fp16_to_f32(static_cast<const uint16_t*>(w_forget)[row_off + r]);
            }
            gd = fmaf(wg, gv, gd);
            fd = fmaf(wf, gv, fd);
        }
    }
    gd += __shfl_xor(gd, 2, 4);
    gd += __shfl_xor(gd, 1, 4);
    fd += __shfl_xor(fd, 2, 4);
    fd += __shfl_xor(fd, 1, 4);

    if (l4 == 0) {
        const size_t idx = size_t(m) * H + d;
        const float cv = cur[idx];
        const float mv = msg[idx];
        out[idx] = (cv - tanhf(fd) * cv) + tanhf(gd) * mv;
    }
}

// Fused 1-Pass Prefill WMMA Loop Controller Apply (M > 8, rank <= 64, ZERO gain/forget DRAM traffic!):
// BM=64, BN=64, K=rank<=64 (single K tile!), 4 waves (128t), 18.4 KiB LDS, 0 spills!
template <int GF_TYPE>
__global__ __launch_bounds__(128, 3)
void k_inkling_loop_ctrl_apply_wmma(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gate,
    const void* __restrict__ w_gain,
    const void* __restrict__ w_forget,
    float* __restrict__ out,
    int M,
    int H,
    int rank
) {
    // 2D MALL tile swizzle: group 4 M-tiles (256 rows) across H so cur/msg/out stay hot in MALL for rmsnorm!
    const int tile_id   = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);
    const int grp_m     = 4;
    const int num_n     = int(gridDim.y);
    const int grp_size  = grp_m * num_n;
    const int grp_id    = tile_id / grp_size;
    const int first_m   = grp_id * grp_m;
    const int cur_grp_m = min(grp_m, int(gridDim.x) - first_m);
    const int in_grp    = tile_id - grp_id * grp_size;
    const int bn        = (in_grp / cur_grp_m) * 64;
    const int bm        = (first_m + (in_grp % cur_grp_m)) * 64;
    const int tid     = int(threadIdx.x); // 0..127
    const int wave    = tid >> 5;         // 0..3
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 1;        // 0..1 -> 32 M/wave
    const int wave_n  = wave & 1;         // 0..1 -> 32 N/wave

    __shared__ alignas(16) _Float16 s_G[64][72];
    __shared__ alignas(16) _Float16 s_W[64][72];

    const int r_load = tid >> 1; // 0..63
    const int h_load = tid & 1;  // 0..1 -> 32 cols/thread
    const int c0     = h_load * 32;

    // 1. Load gate[bm..bm+63, 0..rank-1] ONCE into s_G
    const int gm_ld = bm + r_load;
    _Float16* gdst  = &s_G[r_load][c0];
    if (gm_ld < M && c0 + 31 < rank) {
        const float* gp = gate + size_t(gm_ld) * rank + c0;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v0 = *reinterpret_cast<const float4*>(gp + q * 8 + 0);
            const float4 v1 = *reinterpret_cast<const float4*>(gp + q * 8 + 4);
            const Half8 h8 = {
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
            };
            *reinterpret_cast<Half8*>(gdst + q * 8) = h8;
        }
    } else if (gm_ld < M) {
        const float* gp = gate + size_t(gm_ld) * rank;
        for (int q = 0; q < 32; ++q) {
            gdst[q] = (c0 + q < rank) ? static_cast<_Float16>(gp[c0 + q]) : static_cast<_Float16>(0.0f);
        }
    } else {
        const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(gdst + q * 8) = z;
    }

    auto load_w32 = [&](const void* wptr, int gn_ld, _Float16* wdst) {
        if (gn_ld < H && c0 + 31 < rank) {
            const size_t ro = size_t(gn_ld) * rank + c0;
            if constexpr (GF_TYPE == INKLING_TYPE_BF16) {
                const uint16_t* bp = static_cast<const uint16_t*>(wptr) + ro;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(bp + q * 8);
                    const Half8 h8 = {
                        static_cast<_Float16>(bf16_to_f32(uint16_t(raw.x))),
                        static_cast<_Float16>(bf16_to_f32(uint16_t(raw.x >> 16))),
                        static_cast<_Float16>(bf16_to_f32(uint16_t(raw.y))),
                        static_cast<_Float16>(bf16_to_f32(uint16_t(raw.y >> 16))),
                        static_cast<_Float16>(bf16_to_f32(uint16_t(raw.z))),
                        static_cast<_Float16>(bf16_to_f32(uint16_t(raw.z >> 16))),
                        static_cast<_Float16>(bf16_to_f32(uint16_t(raw.w))),
                        static_cast<_Float16>(bf16_to_f32(uint16_t(raw.w >> 16)))
                    };
                    *reinterpret_cast<Half8*>(wdst + q * 8) = h8;
                }
            } else if constexpr (GF_TYPE == INKLING_TYPE_F16) {
                const _Float16* hp = static_cast<const _Float16*>(wptr) + ro;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    *reinterpret_cast<Half8*>(wdst + q * 8) = *reinterpret_cast<const Half8*>(hp + q * 8);
                }
            } else {
                const float* fp = static_cast<const float*>(wptr) + ro;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 v0 = *reinterpret_cast<const float4*>(fp + q * 8 + 0);
                    const float4 v1 = *reinterpret_cast<const float4*>(fp + q * 8 + 4);
                    const Half8 h8 = {
                        static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                        static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                        static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                        static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
                    };
                    *reinterpret_cast<Half8*>(wdst + q * 8) = h8;
                }
            }
        } else if (gn_ld < H) {
            const size_t ro = size_t(gn_ld) * rank;
            for (int q = 0; q < 32; ++q) {
                if (c0 + q < rank) {
                    if constexpr (GF_TYPE == INKLING_TYPE_BF16) {
                        wdst[q] = static_cast<_Float16>(bf16_to_f32(static_cast<const uint16_t*>(wptr)[ro + c0 + q]));
                    } else if constexpr (GF_TYPE == INKLING_TYPE_F16) {
                        wdst[q] = static_cast<const _Float16*>(wptr)[ro + c0 + q];
                    } else {
                        wdst[q] = static_cast<_Float16>(static_cast<const float*>(wptr)[ro + c0 + q]);
                    }
                } else {
                    wdst[q] = static_cast<_Float16>(0.0f);
                }
            }
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(wdst + q * 8) = z;
        }
    };

    const int gn_ld = bn + r_load;
    const int n_ks  = (rank + 15) >> 4;

    // 2. Load w_gain -> WMMA g00..g11
    load_w32(w_gain, gn_ld, &s_W[r_load][c0]);
    __syncthreads();

    Float8 g00 = {0,0,0,0,0,0,0,0}, g01 = {0,0,0,0,0,0,0,0};
    Float8 g10 = {0,0,0,0,0,0,0,0}, g11 = {0,0,0,0,0,0,0,0};
    #pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        const int ko = ks * 16;
        const Half16 a0 = load_half16_lds(&s_G[wave_m * 32 +  0 + lane16][ko]);
        const Half16 a1 = load_half16_lds(&s_G[wave_m * 32 + 16 + lane16][ko]);
        const Half16 b0 = load_half16_lds(&s_W[wave_n * 32 +  0 + lane16][ko]);
        const Half16 b1 = load_half16_lds(&s_W[wave_n * 32 + 16 + lane16][ko]);
        g00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, g00);
        g01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, g01);
        g10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, g10);
        g11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, g11);
    }
    __syncthreads();

    // 3. Load w_forget -> WMMA f00..f11 (reusing s_G in LDS!)
    load_w32(w_forget, gn_ld, &s_W[r_load][c0]);
    __syncthreads();

    Float8 f00 = {0,0,0,0,0,0,0,0}, f01 = {0,0,0,0,0,0,0,0};
    Float8 f10 = {0,0,0,0,0,0,0,0}, f11 = {0,0,0,0,0,0,0,0};
    #pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        const int ko = ks * 16;
        const Half16 a0 = load_half16_lds(&s_G[wave_m * 32 +  0 + lane16][ko]);
        const Half16 a1 = load_half16_lds(&s_G[wave_m * 32 + 16 + lane16][ko]);
        const Half16 b0 = load_half16_lds(&s_W[wave_n * 32 +  0 + lane16][ko]);
        const Half16 b1 = load_half16_lds(&s_W[wave_n * 32 + 16 + lane16][ko]);
        f00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, f00);
        f01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, f01);
        f10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, f10);
        f11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, f11);
    }

    // 4. Register-fused tanh blend directly to out[M, H] (ZERO gain/forget DRAM traffic!)
    const int gn0 = bn + wave_n * 32 + lane16;
    const int gn1 = gn0 + 16;
    auto write_cell = [&](int gm, int gn, float gv, float fv) {
        if (gm < M && gn < H) {
            const size_t idx = size_t(gm) * H + gn;
            const float cv = cur[idx];
            const float mv = msg[idx];
            out[idx] = (cv - fast_tanh_f32(fv) * cv) + fast_tanh_f32(gv) * mv;
        }
    };
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        const int gm0 = bm + wave_m * 32 + (2 * j + lane_hi);
        const int gm1 = gm0 + 16;
        write_cell(gm0, gn0, g00[j], f00[j]);
        write_cell(gm0, gn1, g01[j], f01[j]);
        write_cell(gm1, gn0, g10[j], f10[j]);
        write_cell(gm1, gn1, g11[j], f11[j]);
    }
}

// Prefill blend + optional RMSNorm after WMMA W_gain & W_forget GEMMs
__global__ __launch_bounds__(256)
void k_inkling_loop_ctrl_blend_rmsnorm(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gain_raw,
    const float* __restrict__ forget_raw,
    const void* __restrict__ w_norm_opt,
    int norm_w_type,
    float* __restrict__ out,
    int H,
    float eps
) {
    const int m    = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const size_t off = size_t(m) * H;
    const float* csrc = cur + off;
    const float* msrc = msg + off;
    const float* gsrc = gain_raw + off;
    const float* fsrc = forget_raw + off;
    float* dst        = out + off;

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float cv = csrc[d];
        const float mv = msrc[d];
        const float blended = (cv - tanhf(fsrc[d]) * cv) + tanhf(gsrc[d]) * mv;
        dst[d] = blended;
        sq = fmaf(blended, blended, sq);
    }
    if (w_norm_opt == nullptr) return;

    __shared__ float s_w[8];
    const float w_sq = wave32_sum(sq);
    if (lane == 0) s_w[wave] = w_sq;
    __syncthreads();
    if (wave == 0) {
        const float tot = wave32_sum(lane < 8 ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv_rms = s_w[0];
    for (int d = tid; d < H; d += 256) {
        dst[d] = dst[d] * inv_rms * read_typed_f32(w_norm_opt, norm_w_type, d);
    }
}

// ============================================================================
// 4. Short Causal Convolution (k=4, hist=3) + Dynamic Taps + Residual
//    Exact match to inkling2.cpp:196-238 (note: dynamic taps indexed by lag 3-k!)
// ============================================================================
__global__ __launch_bounds__(256)
void k_inkling_sconv_residual_m1(
    const float* __restrict__ cur_in,
    const void* __restrict__ w_static,
    int w_type,
    const float* __restrict__ dyn_taps_opt,
    const float* __restrict__ add_res_opt,
    float* __restrict__ conv_hist, // [3, channels]
    float* __restrict__ out,
    int channels,
    int head_dim_dyn,
    int update_hist
) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= channels) return;

    const float h0 = conv_hist[size_t(0) * channels + c];
    const float h1 = conv_hist[size_t(1) * channels + c];
    const float h2 = conv_hist[size_t(2) * channels + c];
    const float x0 = cur_in[c];

    float w0 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 0);
    float w1 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 1);
    float w2 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 2);
    float w3 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 3);
    float scale = 0.44721359549995793f; // 1 / sqrt(5)

    if (dyn_taps_opt != nullptr) {
        const int h = c / head_dim_dyn;
        // inkling2.cpp:226: lag=0 -> current (k=3), lag=1 -> t-1 (k=2), lag=2 -> t-2 (k=1), lag=3 -> t-3 (k=0)
        w3 += dyn_taps_opt[h * 4 + 0];
        w2 += dyn_taps_opt[h * 4 + 1];
        w1 += dyn_taps_opt[h * 4 + 2];
        w0 += dyn_taps_opt[h * 4 + 3];
        scale = 0.3333333333333333f; // 1 / sqrt(9) = 1/3
    }

    const float conv = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x0 * w3)));
    float y = (x0 + conv) * scale;
    if (add_res_opt != nullptr) y += add_res_opt[c];
    out[c] = y;

    if (update_hist) {
        conv_hist[size_t(0) * channels + c] = h1;
        conv_hist[size_t(1) * channels + c] = h2;
        conv_hist[size_t(2) * channels + c] = x0;
    }
}

// High-BW Prefill Register-Streaming float4 SConv + Residual (T_CHUNK=32, 4x fewer cur_in reads, 32x fewer w reads!)
__global__ __launch_bounds__(256, 4)
void k_inkling_sconv_residual_prefill_vec4(
    const float* __restrict__ cur_in,
    const void* __restrict__ w_static,
    int w_type,
    const float* __restrict__ add_res_opt,
    const float* __restrict__ conv_hist, // read-only [3, channels]
    float* __restrict__ out,
    int M,
    int channels
) {
    const int C4 = channels >> 2;
    const int c4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t0 = int(blockIdx.y) * 32;
    if (c4 >= C4 || t0 >= M) return;
    const int t1 = min(t0 + 32, M);

    // Load 4 taps x 4 channels ONCE into registers for all 32 tokens!
    float4 w0, w1, w2, w3;
    const int c0 = c4 * 4;
    if (w_type == INKLING_TYPE_F32) {
        const float4* wf4 = reinterpret_cast<const float4*>(w_static);
        const float4 a = wf4[c0 + 0];
        const float4 b = wf4[c0 + 1];
        const float4 c = wf4[c0 + 2];
        const float4 d = wf4[c0 + 3];
        w0 = make_float4(a.x, b.x, c.x, d.x);
        w1 = make_float4(a.y, b.y, c.y, d.y);
        w2 = make_float4(a.z, b.z, c.z, d.z);
        w3 = make_float4(a.w, b.w, c.w, d.w);
    } else {
        auto ld4 = [&](int tap) {
            return make_float4(
                read_typed_f32(w_static, w_type, size_t(c0 + 0) * 4 + tap),
                read_typed_f32(w_static, w_type, size_t(c0 + 1) * 4 + tap),
                read_typed_f32(w_static, w_type, size_t(c0 + 2) * 4 + tap),
                read_typed_f32(w_static, w_type, size_t(c0 + 3) * 4 + tap));
        };
        w0 = ld4(0); w1 = ld4(1); w2 = ld4(2); w3 = ld4(3);
    }

    const float4* hist4 = reinterpret_cast<const float4*>(conv_hist);
    const float4* in4   = reinterpret_cast<const float4*>(cur_in);
    const float4* res4  = add_res_opt ? reinterpret_cast<const float4*>(add_res_opt) : nullptr;
    float4* out4        = reinterpret_cast<float4*>(out);

    auto read_pad4 = [&](int idx) -> float4 {
        return (idx < 3) ? hist4[size_t(idx) * C4 + c4]
                         : in4[size_t(idx - 3) * C4 + c4];
    };

    float4 x0 = read_pad4(t0 + 0);
    float4 x1 = read_pad4(t0 + 1);
    float4 x2 = read_pad4(t0 + 2);
    constexpr float SCALE = 0.44721359549995793f;

    for (int t = t0; t < t1; ++t) {
        const size_t off = size_t(t) * C4 + c4;
        const float4 x3 = in4[off];
        float4 y = make_float4(
            (x3.x + fmaf(x0.x, w0.x, fmaf(x1.x, w1.x, fmaf(x2.x, w2.x, x3.x * w3.x)))) * SCALE,
            (x3.y + fmaf(x0.y, w0.y, fmaf(x1.y, w1.y, fmaf(x2.y, w2.y, x3.y * w3.y)))) * SCALE,
            (x3.z + fmaf(x0.z, w0.z, fmaf(x1.z, w1.z, fmaf(x2.z, w2.z, x3.z * w3.z)))) * SCALE,
            (x3.w + fmaf(x0.w, w0.w, fmaf(x1.w, w1.w, fmaf(x2.w, w2.w, x3.w * w3.w)))) * SCALE);
        if (res4 != nullptr) {
            const float4 rv = res4[off];
            y.x += rv.x; y.y += rv.y; y.z += rv.z; y.w += rv.w;
        }
        out4[off] = y;
        x0 = x1; x1 = x2; x2 = x3;
    }
}

__global__ __launch_bounds__(256)
void k_inkling_sconv_residual_multi(
    const float* __restrict__ cur_in,
    const void* __restrict__ w_static,
    int w_type,
    const float* __restrict__ dyn_taps_opt,
    const float* __restrict__ add_res_opt,
    const float* __restrict__ conv_hist, // read-only [3, channels]
    float* __restrict__ out,
    int M,
    int channels,
    int n_heads_dyn,
    int head_dim_dyn
) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (c >= channels || t >= M) return;

    auto read_pad = [&](int idx) -> float {
        return (idx < 3) ? conv_hist[size_t(idx) * channels + c]
                         : cur_in[size_t(idx - 3) * channels + c];
    };

    const float x0 = read_pad(t + 0);
    const float x1 = read_pad(t + 1);
    const float x2 = read_pad(t + 2);
    const float x3 = cur_in[size_t(t) * channels + c];

    float w0 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 0);
    float w1 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 1);
    float w2 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 2);
    float w3 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 3);
    float scale = 0.44721359549995793f;

    if (dyn_taps_opt != nullptr) {
        const int h = c / head_dim_dyn;
        const float* dt = dyn_taps_opt + size_t(t) * (n_heads_dyn * 4) + h * 4;
        w3 += dt[0];
        w2 += dt[1];
        w1 += dt[2];
        w0 += dt[3];
        scale = 0.3333333333333333f;
    }

    const float conv = fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, x3 * w3)));
    float y = (x3 + conv) * scale;
    if (add_res_opt != nullptr) y += add_res_opt[size_t(t) * channels + c];
    out[size_t(t) * channels + c] = y;
}

__global__ __launch_bounds__(256)
void k_inkling_sconv_commit_batched(
    float* __restrict__ hist_all,
    const float* __restrict__ raw_in_all,
    int n_streams,
    int channels,
    size_t hist_stride_floats,
    size_t raw_stride_floats,
    int L
) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int s = int(blockIdx.y);
    if (c >= channels || s >= n_streams) return;

    float* hist      = hist_all + size_t(s) * hist_stride_floats;
    const float* raw = raw_in_all + size_t(s) * raw_stride_floats;

    const float old0 = hist[size_t(0) * channels + c];
    const float old1 = hist[size_t(1) * channels + c];
    const float old2 = hist[size_t(2) * channels + c];

    auto get_pad = [&](int idx) -> float {
        if (idx == 0) return old0;
        if (idx == 1) return old1;
        if (idx == 2) return old2;
        return raw[size_t(idx - 3) * channels + c];
    };

    // Final 3 elements of [old0, old1, old2, raw[0..L-1]] are at indices L, L+1, L+2
    hist[size_t(0) * channels + c] = get_pad(L + 0);
    hist[size_t(1) * channels + c] = get_pad(L + 1);
    hist[size_t(2) * channels + c] = get_pad(L + 2);
}

// ============================================================================
// 5. Fused Attention Prep (Q/R Clip+Tau + K/V SConv+Clip/RMSNorm + KV Store)
//    Single-launch for M==1 (incl. _graph!) and race-free 2-step for M>1!
// ============================================================================
template <int KV_TYPE, bool IS_GRAPH, bool IS_PAGED = false>
__global__ __launch_bounds__(128, 4)
void k_inkling_attn_prep_and_store(
    const float* __restrict__ q_in,
    const float* __restrict__ k_raw_in,
    const float* __restrict__ v_raw_in,
    const float* __restrict__ r_in,
    const float* __restrict__ q_clip_scale,
    const float* __restrict__ r_clip_scale,
    const void* __restrict__ k_conv_w,
    const void* __restrict__ v_conv_w,
    int conv_w_type,
    const float* __restrict__ k_dyn_taps_opt,
    const float* __restrict__ v_dyn_taps_opt,
    float* __restrict__ k_conv_hist,
    float* __restrict__ v_conv_hist,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int kv_cap,
    int is_swa,
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos,
    float qk_clip,
    float rel_clip,
    int log_scale_floor,
    float log_scale_alpha,
    float rms_eps,
    int update_hist_inline, // only 1 when M == 1 && update_conv_hist != 0
    const int32_t* __restrict__ block_table = nullptr
) {
    const int blk  = int(blockIdx.x); // 0..23: Q+R heads, 24..31: K+V heads
    const int t    = int(blockIdx.y); // 0..M-1
    const int tid  = int(threadIdx.x); // 0..127 (4 waves = 128 dims!)
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (t >= M) return;

    const int base_pos = IS_GRAPH ? *d_pos : base_pos_val;
    const int q_pos    = base_pos + t;

    __shared__ float s_w[4];

    if (blk < INKLING_Q_HEADS) {
        const int qh = blk;
        const float tau = is_swa ? 1.0f : compute_log_tau(q_pos, log_scale_floor, log_scale_alpha);

        // Q L2 clip: scale -> L2 norm + 1e-6 -> clamp(threshold/norm, 0, 1) -> * tau
        const size_t q_off = (size_t(t) * INKLING_Q_HEADS + qh) * INKLING_HEAD_DIM + tid;
        const float qv = q_in[q_off] * q_clip_scale[size_t(qh) * INKLING_HEAD_DIM + tid];
        const float w_sq = wave32_sum(qv * qv);
        if (lane == 0) s_w[wave] = w_sq;
        __syncthreads();
        const float l2_q = sqrtf((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + 1e-6f;
        const float q_fac = fminf(qk_clip / l2_q, 1.0f) * tau;
        q_out[q_off] = qv * q_fac;

        // R L2 clip (first 16 lanes of wave 0!)
        if (tid < INKLING_D_REL) {
            const size_t r_off = (size_t(t) * INKLING_Q_HEADS + qh) * INKLING_D_REL + tid;
            const float rv = r_in[r_off] * r_clip_scale[size_t(qh) * INKLING_D_REL + tid];
            const float r_sq = halfwave16_sum(rv * rv);
            const float r_fac = fminf(rel_clip / (sqrtf(r_sq) + 1e-6f), 1.0f) * tau;
            r_out[r_off] = rv * r_fac;
        }
        return;
    }

    // K + V head: sconv (+ optional dynamic Full taps) + K L2 clip + V RMSNorm + KV Cache Store!
    const int kvh  = blk - INKLING_Q_HEADS;
    const int kv_dim = INKLING_KV_HEADS * INKLING_HEAD_DIM; // 1024
    const int ch   = kvh * INKLING_HEAD_DIM + tid;          // 0..1023
    const int slot = kv_slot_index_paged<IS_PAGED>(q_pos, kv_cap, block_table);

    auto read_pad = [&](const float* hist, const float* raw, int idx) -> float {
        return (idx < 3) ? hist[size_t(idx) * kv_dim + ch]
                         : raw[size_t(idx - 3) * kv_dim + ch];
    };

    // ---- K sconv + L2 clip ----
    const float kx0 = read_pad(k_conv_hist, k_raw_in, t + 0);
    const float kx1 = read_pad(k_conv_hist, k_raw_in, t + 1);
    const float kx2 = read_pad(k_conv_hist, k_raw_in, t + 2);
    const float kx3 = k_raw_in[size_t(t) * kv_dim + ch];

    float kw0 = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 0);
    float kw1 = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 1);
    float kw2 = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 2);
    float kw3 = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 3);
    float k_scale = 0.44721359549995793f;
    if (k_dyn_taps_opt != nullptr) {
        const float* dt = k_dyn_taps_opt + size_t(t) * (INKLING_KV_HEADS * 4) + kvh * 4;
        kw3 += dt[0]; kw2 += dt[1]; kw1 += dt[2]; kw0 += dt[3];
        k_scale = 0.3333333333333333f;
    }
    float kv = (kx3 + fmaf(kx0, kw0, fmaf(kx1, kw1, fmaf(kx2, kw2, kx3 * kw3)))) * k_scale;

    const float kw_sq = wave32_sum(kv * kv);
    if (lane == 0) s_w[wave] = kw_sq;
    __syncthreads();
    const float k_l2  = sqrtf((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + 1e-6f;
    kv *= fminf(qk_clip / k_l2, 1.0f);

    // ---- V sconv + parameterless RMSNorm ----
    const float vx0 = read_pad(v_conv_hist, v_raw_in, t + 0);
    const float vx1 = read_pad(v_conv_hist, v_raw_in, t + 1);
    const float vx2 = read_pad(v_conv_hist, v_raw_in, t + 2);
    const float vx3 = v_raw_in[size_t(t) * kv_dim + ch];

    float vw0 = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 0);
    float vw1 = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 1);
    float vw2 = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 2);
    float vw3 = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 3);
    float v_scale = 0.44721359549995793f;
    if (v_dyn_taps_opt != nullptr) {
        const float* dt = v_dyn_taps_opt + size_t(t) * (INKLING_KV_HEADS * 4) + kvh * 4;
        vw3 += dt[0]; vw2 += dt[1]; vw1 += dt[2]; vw0 += dt[3];
        v_scale = 0.3333333333333333f;
    }
    float vv = (vx3 + fmaf(vx0, vw0, fmaf(vx1, vw1, fmaf(vx2, vw2, vx3 * vw3)))) * v_scale;

    __syncthreads();
    const float vw_sq = wave32_sum(vv * vv);
    if (lane == 0) s_w[wave] = vw_sq;
    __syncthreads();
    const float v_inv_rms = rsqrtf(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) * (1.0f / 128.0f) + rms_eps);
    vv *= v_inv_rms;

    // Inline M==1 history shift (zero race!)
    if (update_hist_inline) {
        k_conv_hist[size_t(0) * kv_dim + ch] = kx1;
        k_conv_hist[size_t(1) * kv_dim + ch] = kx2;
        k_conv_hist[size_t(2) * kv_dim + ch] = kx3;
        v_conv_hist[size_t(0) * kv_dim + ch] = vx1;
        v_conv_hist[size_t(1) * kv_dim + ch] = vx2;
        v_conv_hist[size_t(2) * kv_dim + ch] = vx3;
    }

    // Store K and V into cache
    if constexpr (KV_TYPE == INKLING_KV_F16) {
        const size_t coff = (size_t(slot) * INKLING_KV_HEADS + kvh) * INKLING_HEAD_DIM + tid;
        static_cast<_Float16*>(k_cache)[coff] = static_cast<_Float16>(kv);
        static_cast<_Float16*>(v_cache)[coff] = static_cast<_Float16>(vv);
    } else { // Q8_0 (4 waves = 4 exact 32-elem blocks per 128-dim head!)
        const size_t boff = (size_t(slot) * INKLING_KV_HEADS + kvh) * 4 + wave;
        auto* kblk = static_cast<kv_block_q8_0*>(k_cache) + boff;
        const float kamax = wave32_max(fabsf(kv));
        const float kd = kamax * (1.0f / 127.0f);
        const float kinv = (kd > 0.0f) ? (127.0f / kamax) : 0.0f;
        kblk->qs[lane] = static_cast<int8_t>(max(-127, min(127, static_cast<int32_t>(rintf(kv * kinv)))));
        if (lane == 0) kblk->d = f32_to_fp16(kd);

        auto* vblk = static_cast<kv_block_q8_0*>(v_cache) + boff;
        const float vamax = wave32_max(fabsf(vv));
        const float vd = vamax * (1.0f / 127.0f);
        const float vinv = (vd > 0.0f) ? (127.0f / vamax) : 0.0f;
        vblk->qs[lane] = static_cast<int8_t>(max(-127, min(127, static_cast<int32_t>(rintf(vv * vinv)))));
        if (lane == 0) vblk->d = f32_to_fp16(vd);
    }
}

// Prefill T_CHUNK=8 Register-Streaming Attn Prep + KV Store (8x fewer WGs, 3x fewer K/V reads, 1 barrier/tok!)
template <int KV_TYPE, bool IS_PAGED = false>
__global__ __launch_bounds__(128, 4)
void k_inkling_attn_prep_and_store_prefill(
    const float* __restrict__ q_in,
    const float* __restrict__ k_raw_in,
    const float* __restrict__ v_raw_in,
    const float* __restrict__ r_in,
    const float* __restrict__ q_clip_scale,
    const float* __restrict__ r_clip_scale,
    const void* __restrict__ k_conv_w,
    const void* __restrict__ v_conv_w,
    int conv_w_type,
    const float* __restrict__ k_dyn_taps_opt,
    const float* __restrict__ v_dyn_taps_opt,
    const float* __restrict__ k_conv_hist,
    const float* __restrict__ v_conv_hist,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int kv_cap,
    int is_swa,
    int M,
    int base_pos,
    float qk_clip,
    float rel_clip,
    int log_scale_floor,
    float log_scale_alpha,
    float rms_eps,
    const int32_t* __restrict__ block_table = nullptr
) {
    const int blk  = int(blockIdx.x); // 0..23: Q+R heads, 24..31: K+V heads
    const int t0   = int(blockIdx.y) * 8;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (t0 >= M) return;
    const int t1 = min(t0 + 8, M);

    __shared__ float s_w[2][8]; // double-buffered so 1 __syncthreads() per token!

    if (blk < INKLING_Q_HEADS) {
        const int qh = blk;
        const float q_sc = q_clip_scale[size_t(qh) * INKLING_HEAD_DIM + tid];
        const float r_sc = (tid < INKLING_D_REL) ? r_clip_scale[size_t(qh) * INKLING_D_REL + tid] : 0.0f;
        for (int t = t0; t < t1; ++t) {
            const int buf = t & 1;
            const int q_pos = base_pos + t;
            const float tau = is_swa ? 1.0f : compute_log_tau(q_pos, log_scale_floor, log_scale_alpha);

            const size_t q_off = (size_t(t) * INKLING_Q_HEADS + qh) * INKLING_HEAD_DIM + tid;
            const float qv = q_in[q_off] * q_sc;
            const float w_sq = wave32_sum(qv * qv);
            if (lane == 0) s_w[buf][wave] = w_sq;
            __syncthreads();
            const float l2_q = sqrtf((s_w[buf][0] + s_w[buf][1]) + (s_w[buf][2] + s_w[buf][3])) + 1e-6f;
            q_out[q_off] = qv * (fminf(qk_clip / l2_q, 1.0f) * tau);

            if (tid < INKLING_D_REL) {
                const size_t r_off = (size_t(t) * INKLING_Q_HEADS + qh) * INKLING_D_REL + tid;
                const float rv = r_in[r_off] * r_sc;
                const float r_sq = halfwave16_sum(rv * rv);
                r_out[r_off] = rv * (fminf(rel_clip / (sqrtf(r_sq) + 1e-6f), 1.0f) * tau);
            }
        }
        return;
    }

    const int kvh    = blk - INKLING_Q_HEADS;
    const int kv_dim = INKLING_KV_HEADS * INKLING_HEAD_DIM;
    const int ch     = kvh * INKLING_HEAD_DIM + tid;

    const float kw0_b = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 0);
    const float kw1_b = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 1);
    const float kw2_b = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 2);
    const float kw3_b = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 3);
    const float vw0_b = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 0);
    const float vw1_b = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 1);
    const float vw2_b = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 2);
    const float vw3_b = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 3);

    auto read_pad = [&](const float* hist, const float* raw, int idx) -> float {
        return (idx < 3) ? hist[size_t(idx) * kv_dim + ch]
                         : raw[size_t(idx - 3) * kv_dim + ch];
    };
    float kx0 = read_pad(k_conv_hist, k_raw_in, t0 + 0);
    float kx1 = read_pad(k_conv_hist, k_raw_in, t0 + 1);
    float kx2 = read_pad(k_conv_hist, k_raw_in, t0 + 2);
    float vx0 = read_pad(v_conv_hist, v_raw_in, t0 + 0);
    float vx1 = read_pad(v_conv_hist, v_raw_in, t0 + 1);
    float vx2 = read_pad(v_conv_hist, v_raw_in, t0 + 2);

    const float k_scale = (k_dyn_taps_opt != nullptr) ? 0.3333333333333333f : 0.44721359549995793f;
    const float v_scale = (v_dyn_taps_opt != nullptr) ? 0.3333333333333333f : 0.44721359549995793f;

    for (int t = t0; t < t1; ++t) {
        const int buf = t & 1;
        const float kx3 = k_raw_in[size_t(t) * kv_dim + ch];
        const float vx3 = v_raw_in[size_t(t) * kv_dim + ch];

        float kw0 = kw0_b, kw1 = kw1_b, kw2 = kw2_b, kw3 = kw3_b;
        if (k_dyn_taps_opt != nullptr) {
            const float* dt = k_dyn_taps_opt + size_t(t) * (INKLING_KV_HEADS * 4) + kvh * 4;
            kw3 += dt[0]; kw2 += dt[1]; kw1 += dt[2]; kw0 += dt[3];
        }
        float vw0 = vw0_b, vw1 = vw1_b, vw2 = vw2_b, vw3 = vw3_b;
        if (v_dyn_taps_opt != nullptr) {
            const float* dt = v_dyn_taps_opt + size_t(t) * (INKLING_KV_HEADS * 4) + kvh * 4;
            vw3 += dt[0]; vw2 += dt[1]; vw1 += dt[2]; vw0 += dt[3];
        }

        float kv = (kx3 + fmaf(kx0, kw0, fmaf(kx1, kw1, fmaf(kx2, kw2, kx3 * kw3)))) * k_scale;
        float vv = (vx3 + fmaf(vx0, vw0, fmaf(vx1, vw1, fmaf(vx2, vw2, vx3 * vw3)))) * v_scale;

        // Share 1 SINGLE __syncthreads() across BOTH K L2-clip and V RMSNorm!
        const float kw_sq = wave32_sum(kv * kv);
        const float vw_sq = wave32_sum(vv * vv);
        if (lane == 0) {
            s_w[buf][wave]     = kw_sq;
            s_w[buf][4 + wave] = vw_sq;
        }
        __syncthreads();

        const float k_l2 = sqrtf((s_w[buf][0] + s_w[buf][1]) + (s_w[buf][2] + s_w[buf][3])) + 1e-6f;
        kv *= fminf(qk_clip / k_l2, 1.0f);
        const float v_inv_rms = rsqrtf(((s_w[buf][4] + s_w[buf][5]) + (s_w[buf][6] + s_w[buf][7])) * (1.0f / 128.0f) + rms_eps);
        vv *= v_inv_rms;

        const int slot = kv_slot_index_paged<IS_PAGED>(base_pos + t, kv_cap, block_table);
        if constexpr (KV_TYPE == INKLING_KV_F16) {
            const size_t coff = (size_t(slot) * INKLING_KV_HEADS + kvh) * INKLING_HEAD_DIM + tid;
            static_cast<_Float16*>(k_cache)[coff] = static_cast<_Float16>(kv);
            static_cast<_Float16*>(v_cache)[coff] = static_cast<_Float16>(vv);
        } else {
            const size_t boff = (size_t(slot) * INKLING_KV_HEADS + kvh) * 4 + wave;
            auto* kblk = static_cast<kv_block_q8_0*>(k_cache) + boff;
            const float kamax = wave32_max(fabsf(kv));
            const float kd = kamax * (1.0f / 127.0f);
            const float kinv = (kd > 0.0f) ? (127.0f / kamax) : 0.0f;
            kblk->qs[lane] = static_cast<int8_t>(max(-127, min(127, static_cast<int32_t>(rintf(kv * kinv)))));
            if (lane == 0) kblk->d = f32_to_fp16(kd);

            auto* vblk = static_cast<kv_block_q8_0*>(v_cache) + boff;
            const float vamax = wave32_max(fabsf(vv));
            const float vd = vamax * (1.0f / 127.0f);
            const float vinv = (vd > 0.0f) ? (127.0f / vamax) : 0.0f;
            vblk->qs[lane] = static_cast<int8_t>(max(-127, min(127, static_cast<int32_t>(rintf(vv * vinv)))));
            if (lane == 0) vblk->d = f32_to_fp16(vd);
        }

        kx0 = kx1; kx1 = kx2; kx2 = kx3;
        vx0 = vx1; vx1 = vx2; vx2 = vx3;
    }
}

// ============================================================================
// 6. Zero-kq_b Fused Relative-Bias FlashAttention (24Q / 8KV / D=128)
//    - Decode (M=1..8 & _graph): 3-Q-head-shared Split-K (96t = 3 waves, 1 VGPR for R!)
//    - Prefill (M>8): 32x32 FP16 WMMA with inline 3-WMMA R @ rel_bias^T!
// ============================================================================

template <int KV_TYPE>
__device__ __forceinline__ float4 load_kv_f4(const void* __restrict__ cache, int slot, int kv_h, int d4) {
    if constexpr (KV_TYPE == INKLING_KV_F16) {
        const auto* ptr = static_cast<const _Float16*>(cache)
                        + (size_t(slot) * INKLING_KV_HEADS + kv_h) * INKLING_HEAD_DIM + d4;
        const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        return make_float4(
            fp16_to_f32(uint16_t(raw.x)), fp16_to_f32(uint16_t(raw.x >> 16)),
            fp16_to_f32(uint16_t(raw.y)), fp16_to_f32(uint16_t(raw.y >> 16)));
    } else { // Q8_0
        const int b = d4 >> 5;
        const int j = d4 & 31;
        const auto* blk = static_cast<const kv_block_q8_0*>(cache)
                        + (size_t(slot) * INKLING_KV_HEADS + kv_h) * 4 + b;
        const float sc = fp16_to_f32(load_u16_unaligned(&blk->d));
        const uint32_t q4 = load_u32_unaligned(blk->qs + j);
        return make_float4(
            sc * float(int32_t(q4 << 24) >> 24),
            sc * float(int32_t(q4 << 16) >> 24),
            sc * float(int32_t(q4 <<  8) >> 24),
            sc * float(int32_t(q4)       >> 24));
    }
}

// High-BW Shared-KV 4-Token-Tiled GQA x M Split-K Decode (M = 1..8 & _graph!)
// Reads each KV slot ONCE into LDS across ALL 3 GQA Q-heads AND ALL M_TILE queries (up to 24x less KV traffic!)
// 4x memory-level parallelism (all 4 K+V loads issued up front), batched tile softmax (__expf), zero % modulo!
template <int KV_TYPE, int M_TILE, bool IS_GRAPH, bool IS_PAGED = false>
__global__ __launch_bounds__(96, 4)
void k_inkling_flash_attn_decode_splitk(
    const float* __restrict__ q,        // [M, 24, 128]
    const float* __restrict__ r,        // [M, 24, 16]
    const float* __restrict__ rel_bias, // [n_extent, 16]
    const float* __restrict__ sinks,    // [M, 24]
    const float* __restrict__ gate_opt, // [M, 24, 128]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ attn_out,       // [M, 24, 128] (written when n_splits == 1)
    float* __restrict__ split_ml,       // [M, 24, n_splits, 2]
    float* __restrict__ split_o,        // [M, 24, n_splits, 128]
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos,
    int n_splits,
    const int32_t* __restrict__ block_table = nullptr
) {
    const int kv_h = int(blockIdx.x); // 0..7
    const int sp   = int(blockIdx.z); // 0..n_splits-1
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;        // 0..2 -> 3 GQA Q heads!
    const int lane = tid & 31;        // 0..31 -> 4 dims/lane!
    const int d0   = lane * 4;
    const int q_h  = kv_h * ATTN_GQA_RATIO + wave;

    const int base_pos = IS_GRAPH ? *d_pos : base_pos_val;
    const int kv_min   = is_swa ? max(0, base_pos - swa_window + 1) : 0;
    const int kv_max   = base_pos + M;

    // Absolute-position-aligned Split-K striping: EVERY token t in M=1..8 maps each KV tile
    // to the EXACT SAME split sp in the EXACT SAME order -> 0.000e+00 bit-exact M=1 == M=8 parity!
    const int stripe    = (n_splits <= 8) ? 16 : ((n_splits <= 16) ? 32 : 64);
    const int blk_min   = kv_min / stripe;
    const int blk_max   = (kv_max + stripe - 1) / stripe;
    const int rem       = blk_min % n_splits;
    const int first_blk = blk_min + ((sp >= rem) ? (sp - rem) : (sp - rem + n_splits));

    // 4 * 128 * 4 * 2 = 4,096 B LDS -> 12+ WGs/CU!
    __shared__ alignas(16) float s_k[4][INKLING_HEAD_DIM];
    __shared__ alignas(16) float s_v[4][INKLING_HEAD_DIM];

    float4 qv[M_TILE];
    float  rv[M_TILE];
    float  m_val[M_TILE];
    float  l_val[M_TILE];
    float4 o_acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        if (t < M) {
            const size_t q_base = (size_t(t) * INKLING_Q_HEADS + q_h) * INKLING_HEAD_DIM;
            qv[t]    = *reinterpret_cast<const float4*>(q + q_base + d0);
            rv[t]    = r[(size_t(t) * INKLING_Q_HEADS + q_h) * INKLING_D_REL + (lane & 15)];
            m_val[t] = (sp == 0) ? sinks[size_t(t) * INKLING_Q_HEADS + q_h] : NEG_MASK_SCORE;
            l_val[t] = (sp == 0) ? 1.0f : 0.0f;
        } else {
            qv[t]    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            rv[t]    = 0.0f;
            m_val[t] = NEG_MASK_SCORE;
            l_val[t] = 0.0f;
        }
        o_acc[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int blk = first_blk; blk < blk_max; blk += n_splits) {
        const int b_lo = blk * stripe;
        const int b_hi = min(kv_max, b_lo + stripe);
        int cur_slot   = (kv_cap > 0) ? (b_lo % kv_cap) : b_lo;

        for (int kp0 = b_lo; kp0 < b_hi; kp0 += 4) {
            const int n_cur = min(4, b_hi - kp0);
            int slots[4];
            if constexpr (IS_PAGED) {
                const int phys_base = (block_table[kp0 >> 6] << 6) | (kp0 & 63);
                #pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    slots[tk] = phys_base + tk;
                }
            } else {
                #pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    slots[tk] = cur_slot;
                    if (tk < n_cur) {
                        ++cur_slot;
                        if (kv_cap > 0 && cur_slot == kv_cap) cur_slot = 0;
                    }
                }
            }

            // Wave 0 loads 4 K rows, Wave 1 loads 4 V rows IN PARALLEL (4x MLP!)
            if (wave == 0) {
                float4 k0 = (0 < n_cur) ? load_kv_f4<KV_TYPE>(k_cache, slots[0], kv_h, d0) : make_float4(0,0,0,0);
                float4 k1 = (1 < n_cur) ? load_kv_f4<KV_TYPE>(k_cache, slots[1], kv_h, d0) : make_float4(0,0,0,0);
                float4 k2 = (2 < n_cur) ? load_kv_f4<KV_TYPE>(k_cache, slots[2], kv_h, d0) : make_float4(0,0,0,0);
                float4 k3 = (3 < n_cur) ? load_kv_f4<KV_TYPE>(k_cache, slots[3], kv_h, d0) : make_float4(0,0,0,0);
                if (0 < n_cur) *reinterpret_cast<float4*>(&s_k[0][d0]) = k0;
                if (1 < n_cur) *reinterpret_cast<float4*>(&s_k[1][d0]) = k1;
                if (2 < n_cur) *reinterpret_cast<float4*>(&s_k[2][d0]) = k2;
                if (3 < n_cur) *reinterpret_cast<float4*>(&s_k[3][d0]) = k3;
            } else if (wave == 1) {
                float4 v0 = (0 < n_cur) ? load_kv_f4<KV_TYPE>(v_cache, slots[0], kv_h, d0) : make_float4(0,0,0,0);
                float4 v1 = (1 < n_cur) ? load_kv_f4<KV_TYPE>(v_cache, slots[1], kv_h, d0) : make_float4(0,0,0,0);
                float4 v2 = (2 < n_cur) ? load_kv_f4<KV_TYPE>(v_cache, slots[2], kv_h, d0) : make_float4(0,0,0,0);
                float4 v3 = (3 < n_cur) ? load_kv_f4<KV_TYPE>(v_cache, slots[3], kv_h, d0) : make_float4(0,0,0,0);
                if (0 < n_cur) *reinterpret_cast<float4*>(&s_v[0][d0]) = v0;
                if (1 < n_cur) *reinterpret_cast<float4*>(&s_v[1][d0]) = v1;
                if (2 < n_cur) *reinterpret_cast<float4*>(&s_v[2][d0]) = v2;
                if (3 < n_cur) *reinterpret_cast<float4*>(&s_v[3][d0]) = v3;
            }
            __syncthreads();

            const bool any_rb = ((base_pos - (kp0 + n_cur - 1)) < n_extent) && ((base_pos + M - 1 - kp0) >= 0);

            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                if (t >= M) break;
                const int q_pos = base_pos + t;
                float sc[4] = { NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE };

                #pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    if (tk < n_cur) {
                        const int dist = q_pos - (kp0 + tk);
                        if (dist >= 0 && (!is_swa || dist < swa_window)) {
                            const float4 kv = *reinterpret_cast<const float4*>(&s_k[tk][d0]);
                            const float qk_p = fmaf(qv[t].x, kv.x, fmaf(qv[t].y, kv.y, fmaf(qv[t].z, kv.z, qv[t].w * kv.w)));
                            float s = wave32_sum(qk_p) * INKLING_ATTN_SCALE;
                            if (any_rb && dist < n_extent) {
                                s += halfwave16_sum(rv[t] * rel_bias[size_t(dist) * INKLING_D_REL + (lane & 15)]);
                            }
                            sc[tk] = s;
                        }
                    }
                }

                const float tmax = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
                if (tmax > NEG_MASK_THRESH) {
                    const float m_new = (l_val[t] > 0.0f) ? fmaxf(m_val[t], tmax) : tmax;
                    if (l_val[t] > 0.0f && m_new > m_val[t]) {
                        const float alpha = __expf(m_val[t] - m_new);
                        l_val[t]   *= alpha;
                        o_acc[t].x *= alpha;
                        o_acc[t].y *= alpha;
                        o_acc[t].z *= alpha;
                        o_acc[t].w *= alpha;
                    }
                    m_val[t] = m_new;
                    #pragma unroll
                    for (int tk = 0; tk < 4; ++tk) {
                        if (sc[tk] > NEG_MASK_THRESH) {
                            const float p = __expf(sc[tk] - m_val[t]);
                            l_val[t] += p;
                            const float4 vv = *reinterpret_cast<const float4*>(&s_v[tk][d0]);
                            o_acc[t].x = fmaf(p, vv.x, o_acc[t].x);
                            o_acc[t].y = fmaf(p, vv.y, o_acc[t].y);
                            o_acc[t].z = fmaf(p, vv.z, o_acc[t].z);
                            o_acc[t].w = fmaf(p, vv.w, o_acc[t].w);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        if (t >= M) break;
        if (n_splits == 1) {
            const float inv_l = (l_val[t] > 0.0f) ? (1.0f / l_val[t]) : 0.0f;
            float4 res = make_float4(o_acc[t].x * inv_l, o_acc[t].y * inv_l, o_acc[t].z * inv_l, o_acc[t].w * inv_l);
            const size_t q_base = (size_t(t) * INKLING_Q_HEADS + q_h) * INKLING_HEAD_DIM;
            if (gate_opt != nullptr) {
                const float4 gv = *reinterpret_cast<const float4*>(gate_opt + q_base + d0);
                res.x *= sigmoid_f32(gv.x);
                res.y *= sigmoid_f32(gv.y);
                res.z *= sigmoid_f32(gv.z);
                res.w *= sigmoid_f32(gv.w);
            }
            *reinterpret_cast<float4*>(attn_out + q_base + d0) = res;
        } else {
            const size_t sp_idx = (size_t(t) * INKLING_Q_HEADS + q_h) * n_splits + sp;
            if (lane == 0) {
                split_ml[sp_idx * 2 + 0] = m_val[t];
                split_ml[sp_idx * 2 + 1] = l_val[t];
            }
            *reinterpret_cast<float4*>(split_o + sp_idx * INKLING_HEAD_DIM + d0) = o_acc[t];
        }
    }
}

__global__ __launch_bounds__(128)
void k_inkling_flash_attn_splitk_reduce(
    const float* __restrict__ split_ml, // [M, 24, n_splits, 2]
    const float* __restrict__ split_o,  // [M, 24, n_splits, 128]
    const float* __restrict__ gate_opt, // [M, 24, 128]
    float* __restrict__ attn_out,       // [M, 24, 128]
    int n_splits
) {
    const int q_h = int(blockIdx.x);
    const int m   = int(blockIdx.y);
    const int d   = int(threadIdx.x); // 0..127

    const size_t base_sp = (size_t(m) * INKLING_Q_HEADS + q_h) * n_splits;
    float m_tot = NEG_MASK_SCORE;
    for (int s = 0; s < n_splits; ++s) {
        if (split_ml[(base_sp + s) * 2 + 1] > 0.0f) {
            m_tot = fmaxf(m_tot, split_ml[(base_sp + s) * 2 + 0]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = split_ml[(base_sp + s) * 2 + 1];
        if (ls > 0.0f) {
            const float w = expf(split_ml[(base_sp + s) * 2 + 0] - m_tot);
            l_tot += ls * w;
            o_tot = fmaf(w, split_o[(base_sp + s) * INKLING_HEAD_DIM + d], o_tot);
        }
    }
    float res = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    const size_t out_off = (size_t(m) * INKLING_Q_HEADS + q_h) * INKLING_HEAD_DIM + d;
    if (gate_opt != nullptr) res *= sigmoid_f32(gate_opt[out_off]);
    attn_out[out_off] = res;
}

// XOR-swizzled chunk index for s_vt[128][32]:
// 0-way bank conflict on ds_load_b128 (Half8) in P@V (all 8 lanes hit 8 distinct 4-bank groups!)
// and 4x lower write conflict vs unswizzled transpose!
__device__ __forceinline__ int fa_vt_swiz_chunk(int d, int c) {
    return c ^ ((d >> 1) & 3) ^ ((d >> 3) & 3);
}

// Fast 32x128 Transposed V Tile Loader for 96-thread (3-wave) WMMA Prefill FlashAttention
template <int KV_TYPE, bool IS_PAGED = false>
__device__ __forceinline__ void load_v_tile_transposed_32x128_96t(
    const void* __restrict__ cache,
    int kv_h,
    int kv_start,
    int kv_end,
    int kv_cap,
    _Float16 s_vt[128][32],
    const int32_t* __restrict__ block_table = nullptr
) {
    const int tid = int(threadIdx.x); // 0..95
    const int paged_base = IS_PAGED ? ((block_table[kv_start >> 6] << 6) | (kv_start & 63)) : 0;
    if constexpr (KV_TYPE == INKLING_KV_F16) {
        const auto* c_f16 = static_cast<const _Float16*>(cache);
        #pragma unroll 1
        for (int iter = 0; iter < 6; ++iter) {
            const int idx = iter * 96 + tid;
            if (idx < 512) {
                const int r   = idx >> 4;       // 0..31
                const int c8  = (idx & 15) * 8; // 0..120
                const int kp  = kv_start + r;
                Half8 v = {0, 0, 0, 0, 0, 0, 0, 0};
                if (kp < kv_end) {
                    const int slot = IS_PAGED ? (paged_base + r) : kv_slot_index(kp, kv_cap);
                    v = *reinterpret_cast<const Half8*>(&c_f16[(size_t(slot) * INKLING_KV_HEADS + kv_h) * INKLING_HEAD_DIM + c8]);
                }
                const int rc = r >> 3;
                const int rl = r & 7;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int d = c8 + q;
                    s_vt[d][(fa_vt_swiz_chunk(d, rc) << 3) | rl] = v[q];
                }
            }
        }
    } else {
        const auto* c_q8 = static_cast<const kv_block_q8_0*>(cache);
        #pragma unroll 1
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * 96 + tid;
            if (idx < 128) {
                const int r   = idx >> 2; // 0..31
                const int blk = idx & 3;  // 0..3
                const int kp  = kv_start + r;
                const int rc  = r >> 3;
                const int rl  = r & 7;
                const int d0  = blk * 32;
                if (kp < kv_end) {
                    const int slot = IS_PAGED ? (paged_base + r) : kv_slot_index(kp, kv_cap);
                    const kv_block_q8_0* b = c_q8 + (size_t(slot) * INKLING_KV_HEADS + kv_h) * 4 + blk;
                    const float sc = fp16_to_f32(load_u16_unaligned(&b->d));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t q4 = load_u32_unaligned(b->qs + j * 4);
                        const int dj = d0 + j * 4;
                        s_vt[dj + 0][(fa_vt_swiz_chunk(dj + 0, rc) << 3) | rl] = static_cast<_Float16>(sc * float(int32_t(q4 << 24) >> 24));
                        s_vt[dj + 1][(fa_vt_swiz_chunk(dj + 1, rc) << 3) | rl] = static_cast<_Float16>(sc * float(int32_t(q4 << 16) >> 24));
                        s_vt[dj + 2][(fa_vt_swiz_chunk(dj + 2, rc) << 3) | rl] = static_cast<_Float16>(sc * float(int32_t(q4 <<  8) >> 24));
                        s_vt[dj + 3][(fa_vt_swiz_chunk(dj + 3, rc) << 3) | rl] = static_cast<_Float16>(sc * float(int32_t(q4)       >> 24));
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int d = d0 + j;
                        s_vt[d][(fa_vt_swiz_chunk(d, rc) << 3) | rl] = static_cast<_Float16>(0.0f);
                    }
                }
            }
        }
    }
}

// Fast 32x128 KV Tile Loader for 96-thread (3-wave, 3-GQA-head-shared) WMMA Prefill FlashAttention
template <int KV_TYPE, bool IS_PAGED = false>
__device__ __forceinline__ void load_kv_tile_32x128_96t(
    const void* __restrict__ cache,
    int kv_h,
    int kv_start,
    int kv_end,
    int kv_cap,
    _Float16 s_kv[32][136],
    const int32_t* __restrict__ block_table = nullptr
) {
    const int tid = int(threadIdx.x); // 0..95
    const int paged_base = IS_PAGED ? ((block_table[kv_start >> 6] << 6) | (kv_start & 63)) : 0;
    if constexpr (KV_TYPE == INKLING_KV_F16) {
        const auto* c_f16 = static_cast<const _Float16*>(cache);
        #pragma unroll 1
        for (int iter = 0; iter < 6; ++iter) {
            const int idx = iter * 96 + tid;
            if (idx < 512) {
                const int r   = idx >> 4;       // 0..31
                const int c8  = (idx & 15) * 8; // 0..120
                const int kp  = kv_start + r;
                Half8 v = {0, 0, 0, 0, 0, 0, 0, 0};
                if (kp < kv_end) {
                    const int slot = IS_PAGED ? (paged_base + r) : kv_slot_index(kp, kv_cap);
                    v = *reinterpret_cast<const Half8*>(&c_f16[(size_t(slot) * INKLING_KV_HEADS + kv_h) * INKLING_HEAD_DIM + c8]);
                }
                *reinterpret_cast<Half8*>(&s_kv[r][c8]) = v;
            }
        }
    } else {
        const auto* c_q8 = static_cast<const kv_block_q8_0*>(cache);
        #pragma unroll 1
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * 96 + tid;
            if (idx < 128) {
                const int r   = idx >> 2; // 0..31
                const int blk = idx & 3;  // 0..3
                const int kp  = kv_start + r;
                _Float16* dst = &s_kv[r][blk * 32];
                if (kp < kv_end) {
                    const int slot = IS_PAGED ? (paged_base + r) : kv_slot_index(kp, kv_cap);
                    const kv_block_q8_0* b = c_q8 + (size_t(slot) * INKLING_KV_HEADS + kv_h) * 4 + blk;
                    const float sc = fp16_to_f32(load_u16_unaligned(&b->d));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t q4 = load_u32_unaligned(b->qs + j * 4);
                        dst[j * 4 + 0] = static_cast<_Float16>(sc * float(int32_t(q4 << 24) >> 24));
                        dst[j * 4 + 1] = static_cast<_Float16>(sc * float(int32_t(q4 << 16) >> 24));
                        dst[j * 4 + 2] = static_cast<_Float16>(sc * float(int32_t(q4 <<  8) >> 24));
                        dst[j * 4 + 3] = static_cast<_Float16>(sc * float(int32_t(q4)       >> 24));
                    }
                } else {
                    const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) *reinterpret_cast<Half8*>(dst + j * 8) = z;
                }
            }
        }
    }
}

// Zero-Idle-Wave 3-GQA-Head-Shared Full-D FlashAttention-2 Prefill WMMA (3 waves = 96t, BM=16 x 3 GQA, BN=32, D=128)
// Each wave owns FULL D=128 (0% idle waves, 0 s_scores/s_scalar LDS, V-load overlapped with log2 softmax, 14.1 KiB LDS!)
template <int KV_TYPE, bool IS_PAGED = false>
__global__ __launch_bounds__(96, 4)
void k_inkling_flash_attn_prefill_wmma(
    const float* __restrict__ q,        // [M, 24, 128]
    const float* __restrict__ r,        // [M, 24, 16]
    const float* __restrict__ rel_bias, // [n_extent, 16]
    const float* __restrict__ sinks,    // [M, 24]
    const float* __restrict__ gate_opt, // [M, 24, 128]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ attn_out,       // [M, 24, 128]
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int T,
    int base_pos,
    const int32_t* __restrict__ block_table = nullptr
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float SCALE_LOG2 = INKLING_ATTN_SCALE * LOG2E;

    // Launch longest causal Q-blocks FIRST to eliminate end-of-layer wave tail!
    const int q_start = (int(gridDim.x) - 1 - int(blockIdx.x)) * 16;
    const int kv_h    = int(blockIdx.y);

    const int tid     = int(threadIdx.x); // 0..95
    const int wave    = tid >> 5;         // 0..2 -> GQA head within kv_h!
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int q_head  = kv_h * ATTN_GQA_RATIO + wave;

    // Total LDS = 8,704 + 6,912 + 3,840 + 1,536 = 20,992 B (20.5 KiB -> fits 3 WGs/CU = 9 waves/CU!)
    // Q0..Q3 live in registers (32 VGPRs); Q4..Q7 live in s_Q_hi (saves 32 VGPRs -> 0 spills, 0 ScratchSize!)
    // s_kv[32][136] (K) and XOR-swizzled s_vt[128][32] (V -> 0-conflict ds_load_b128 in P@V!) share the same 8.5 KiB union!
    __shared__ union {
        alignas(16) _Float16 k[32][136];
        alignas(16) _Float16 vt[128][32];
    } s_kv_u;
    __shared__ alignas(16) _Float16 s_Q_hi[3][16][72];
    __shared__ union {
        alignas(16) _Float16 rb[48][16];       // 1,536 B (live during R@rb^T)
        alignas(16) _Float16 probs[3][16][40]; // 3,840 B (live during P@V)
    } s_rp;
    __shared__ alignas(16) _Float16 s_R[3][16][16]; // 1,536 B (keeps R out of VGPRs!)

    // Load Q0..Q3 into registers, Q4..Q7 into s_Q_hi, and R into s_R!
    Half16 Q0, Q1, Q2, Q3;
    const Half16 z16 = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    auto load_q_chunk = [&](const float* qp) -> Half16 {
        const float4 v0 = *reinterpret_cast<const float4*>(qp +  0);
        const float4 v1 = *reinterpret_cast<const float4*>(qp +  4);
        const float4 v2 = *reinterpret_cast<const float4*>(qp +  8);
        const float4 v3 = *reinterpret_cast<const float4*>(qp + 12);
        return Half16{
            static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
            static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
            static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
            static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w),
            static_cast<_Float16>(v2.x), static_cast<_Float16>(v2.y),
            static_cast<_Float16>(v2.z), static_cast<_Float16>(v2.w),
            static_cast<_Float16>(v3.x), static_cast<_Float16>(v3.y),
            static_cast<_Float16>(v3.z), static_cast<_Float16>(v3.w)
        };
    };
    const int q_row_idx = q_start + lane16;
    if (q_row_idx < T) {
        const float* qp = &q[(size_t(q_row_idx) * INKLING_Q_HEADS + q_head) * INKLING_HEAD_DIM];
        Q0 = load_q_chunk(qp +  0); Q1 = load_q_chunk(qp + 16);
        Q2 = load_q_chunk(qp + 32); Q3 = load_q_chunk(qp + 48);
        if (lane_hi == 0) {
            #pragma unroll 1
            for (int dt = 0; dt < 4; ++dt) {
                const Half16 qh = load_q_chunk(qp + 64 + dt * 16);
                *reinterpret_cast<Half8*>(&s_Q_hi[wave][lane16][dt * 16 + 0]) = Half8{qh[0],qh[1],qh[2],qh[3],qh[4],qh[5],qh[6],qh[7]};
                *reinterpret_cast<Half8*>(&s_Q_hi[wave][lane16][dt * 16 + 8]) = Half8{qh[8],qh[9],qh[10],qh[11],qh[12],qh[13],qh[14],qh[15]};
            }
            const float* rp = &r[(size_t(q_row_idx) * INKLING_Q_HEADS + q_head) * INKLING_D_REL];
            const Half16 rv = load_q_chunk(rp);
            *reinterpret_cast<Half8*>(&s_R[wave][lane16][0]) = Half8{rv[0],rv[1],rv[2],rv[3],rv[4],rv[5],rv[6],rv[7]};
            *reinterpret_cast<Half8*>(&s_R[wave][lane16][8]) = Half8{rv[8],rv[9],rv[10],rv[11],rv[12],rv[13],rv[14],rv[15]};
        }
    } else {
        Q0 = z16; Q1 = z16; Q2 = z16; Q3 = z16;
        if (lane_hi == 0) {
            const Half8 z8 = {0,0,0,0,0,0,0,0};
            #pragma unroll 1
            for (int dt = 0; dt < 8; ++dt) *reinterpret_cast<Half8*>(&s_Q_hi[wave][lane16][dt * 8]) = z8;
            *reinterpret_cast<Half8*>(&s_R[wave][lane16][0]) = z8;
            *reinterpret_cast<Half8*>(&s_R[wave][lane16][8]) = z8;
        }
    }

    Float8 O0 = {0,0,0,0,0,0,0,0}, O1 = {0,0,0,0,0,0,0,0};
    Float8 O2 = {0,0,0,0,0,0,0,0}, O3 = {0,0,0,0,0,0,0,0};
    Float8 O4 = {0,0,0,0,0,0,0,0}, O5 = {0,0,0,0,0,0,0,0};
    Float8 O6 = {0,0,0,0,0,0,0,0}, O7 = {0,0,0,0,0,0,0,0};

    // Initialize online softmax in log2 space with exact per-query sink logit * LOG2E!
    float m_i[8], l_i[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q_idx = q_start + 2 * j + lane_hi;
        m_i[j] = (q_idx < T) ? (sinks[size_t(q_idx) * INKLING_Q_HEADS + q_head] * LOG2E) : NEG_MASK_SCORE;
        l_i[j] = (q_idx < T) ? 1.0f : 0.0f;
    }

    const int max_q_in_tile = min(T - 1, q_start + 15);
    const int total_kv_end  = base_pos + max_q_in_tile + 1;
    const int min_q_pos     = base_pos + q_start;
    const int max_q_pos     = base_pos + max_q_in_tile;
    const int kv_loop_start = is_swa ? (max(0, min_q_pos - swa_window + 1) & ~31) : 0;

    for (int kv_start = kv_loop_start; kv_start < total_kv_end; kv_start += 32) {
        load_kv_tile_32x128_96t<KV_TYPE, IS_PAGED>(k_cache, kv_h, kv_start, total_kv_end, kv_cap, s_kv_u.k, block_table);

        const int d_lo = max(0, min_q_pos - (kv_start + 31));
        const int d_hi = min(n_extent - 1, max_q_pos - kv_start);
        const bool has_rel = (d_lo <= d_hi);
        if (has_rel) {
            // 96 threads x 2 iters = 192 float4s = exact 48 x 16 rel_bias tile!
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx  = it * 96 + tid;
                const int dr   = idx >> 2;      // 0..47
                const int dc4  = (idx & 3) * 4; // 0, 4, 8, 12
                const int dist = d_lo + dr;
                _Float16* rdst = &s_rp.rb[dr][dc4];
                if (dist >= 0 && dist < n_extent) {
                    const float4 bv = *reinterpret_cast<const float4*>(&rel_bias[size_t(dist) * INKLING_D_REL + dc4]);
                    rdst[0] = static_cast<_Float16>(bv.x * LOG2E);
                    rdst[1] = static_cast<_Float16>(bv.y * LOG2E);
                    rdst[2] = static_cast<_Float16>(bv.z * LOG2E);
                    rdst[3] = static_cast<_Float16>(bv.w * LOG2E);
                } else {
                    rdst[0] = 0; rdst[1] = 0; rdst[2] = 0; rdst[3] = 0;
                }
            }
        }
        __syncthreads();

        // Full-D Q @ K^T across all 8 chunks (Q0..Q3 from regs, Q4..Q7 streamed from s_Q_hi -> 0 spills!)
        Float8 s0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 s1 = {0, 0, 0, 0, 0, 0, 0, 0};
        auto qk_step = [&](const Half16& qf, int d_off) {
            const Half16 k0 = load_half16_lds(&s_kv_u.k[     lane16][d_off]);
            const Half16 k1 = load_half16_lds(&s_kv_u.k[16 + lane16][d_off]);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, k0, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, k1, s1);
        };
        qk_step(Q0,  0); qk_step(Q1, 16); qk_step(Q2, 32); qk_step(Q3, 48);
        #pragma unroll 1
        for (int dt = 0; dt < 4; ++dt) {
            const Half16 qh = load_half16_lds(&s_Q_hi[wave][lane16][dt * 16]);
            qk_step(qh, 64 + dt * 16);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0[j] *= SCALE_LOG2;
            s1[j] *= SCALE_LOG2;
        }

        // Streaming 1-register R @ rb^T (saves 16 VGPRs vs holding rb0..rb2!)
        if (has_rel) {
            const Half16 r_frag = load_half16_lds(&s_R[wave][lane16][0]);
            #pragma unroll 1
            for (int rb_blk = 0; rb_blk < 3; ++rb_blk) {
                Float8 rb = {0, 0, 0, 0, 0, 0, 0, 0};
                rb = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(r_frag, load_half16_lds(&s_rp.rb[rb_blk * 16 + lane16][0]), rb);
                const int lo_b = rb_blk * 16;
                const int hi_b = lo_b + 16;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int q_pos = min_q_pos + 2 * j + lane_hi;
                    const int dist0 = q_pos - (kv_start + lane16);
                    const int dist1 = dist0 - 16;
                    const int idx0  = dist0 - d_lo;
                    const int idx1  = dist1 - d_lo;
                    const float a0  = __shfl(rb[j], (lane_hi << 4) | (idx0 & 15), 32);
                    const float a1  = __shfl(rb[j], (lane_hi << 4) | (idx1 & 15), 32);
                    if (idx0 >= lo_b && idx0 < hi_b && dist0 >= 0 && dist0 < n_extent) s0[j] += a0;
                    if (idx1 >= lo_b && idx1 < hi_b && dist1 >= 0 && dist1 < n_extent) s1[j] += a1;
                }
            }
        }
        __syncthreads(); // s_kv_u and s_rp.rb are now BOTH completely free!

        // Issue V tile loads: XOR-swizzled transposed s_vt for F16 (0-conflict ds_load_b128 in P@V!),
        // row-major s_kv for Q8_0 (keeps Q8_0 at 0 spills!) while running online log2 softmax!
        if constexpr (KV_TYPE == INKLING_KV_F16) {
            load_v_tile_transposed_32x128_96t<INKLING_KV_F16, IS_PAGED>(v_cache, kv_h, kv_start, total_kv_end, kv_cap, s_kv_u.vt, block_table);
        } else {
            load_kv_tile_32x128_96t<KV_TYPE, IS_PAGED>(v_cache, kv_h, kv_start, total_kv_end, kv_cap, s_kv_u.k, block_table);
        }

        const bool is_interior = (kv_start + 31 <= min_q_pos) && (!is_swa || (max_q_pos - kv_start) < swa_window);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row   = 2 * j + lane_hi;
            const int q_pos = min_q_pos + row;
            const int dist0 = q_pos - (kv_start + lane16);
            const int dist1 = dist0 - 16;

            float v0 = s0[j];
            float v1 = s1[j];
            if (!is_interior) {
                if (dist0 < 0 || (is_swa && dist0 >= swa_window) || (kv_start + lane16) >= total_kv_end) v0 = NEG_MASK_SCORE;
                if (dist1 < 0 || (is_swa && dist1 >= swa_window) || (kv_start + 16 + lane16) >= total_kv_end) v1 = NEG_MASK_SCORE;
            }

            const float tmax = halfwave16_max(fmaxf(v0, v1));
            float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f;
            if (is_interior || tmax > NEG_MASK_THRESH) {
                const float m_new = (l_i[j] > 0.0f) ? fmaxf(m_i[j], tmax) : tmax;
                alpha = (l_i[j] > 0.0f) ? exp2f(m_i[j] - m_new) : 0.0f;
                p0 = (is_interior || v0 > NEG_MASK_THRESH) ? exp2f(v0 - m_new) : 0.0f;
                p1 = (is_interior || v1 > NEG_MASK_THRESH) ? exp2f(v1 - m_new) : 0.0f;
                l_i[j] = l_i[j] * alpha + halfwave16_sum(p0 + p1);
                m_i[j] = m_new;
            }
            s_rp.probs[wave][row][lane16]      = static_cast<_Float16>(p0);
            s_rp.probs[wave][row][16 + lane16] = static_cast<_Float16>(p1);
            O0[j] *= alpha; O1[j] *= alpha; O2[j] *= alpha; O3[j] *= alpha;
            O4[j] *= alpha; O5[j] *= alpha; O6[j] *= alpha; O7[j] *= alpha;
        }
        __syncthreads();

        // Full-D P @ V: 0-bank-conflict ds_load_b128 (Half8) from s_vt for F16, row-major s_kv for Q8_0 (0 spills!)
        const Half16 p0_frag = load_half16_lds(&s_rp.probs[wave][lane16][0]);
        const Half16 p1_frag = load_half16_lds(&s_rp.probs[wave][lane16][16]);
        auto pv_step = [&](Float8& o_acc, int d_off) {
            const int d = d_off + lane16;
            if constexpr (KV_TYPE == INKLING_KV_F16) {
                const Half8 va = *reinterpret_cast<const Half8*>(&s_kv_u.vt[d][fa_vt_swiz_chunk(d, 0) << 3]);
                const Half8 vb = *reinterpret_cast<const Half8*>(&s_kv_u.vt[d][fa_vt_swiz_chunk(d, 1) << 3]);
                const Half16 vf0 = Half16{va[0],va[1],va[2],va[3],va[4],va[5],va[6],va[7],vb[0],vb[1],vb[2],vb[3],vb[4],vb[5],vb[6],vb[7]};
                o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_frag, vf0, o_acc);
                const Half8 vc = *reinterpret_cast<const Half8*>(&s_kv_u.vt[d][fa_vt_swiz_chunk(d, 2) << 3]);
                const Half8 vd = *reinterpret_cast<const Half8*>(&s_kv_u.vt[d][fa_vt_swiz_chunk(d, 3) << 3]);
                const Half16 vf1 = Half16{vc[0],vc[1],vc[2],vc[3],vc[4],vc[5],vc[6],vc[7],vd[0],vd[1],vd[2],vd[3],vd[4],vd[5],vd[6],vd[7]};
                o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_frag, vf1, o_acc);
            } else {
                Half16 v_frag;
                #pragma unroll
                for (int k = 0; k < 16; ++k) v_frag[k] = s_kv_u.k[k][d];
                o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_frag, v_frag, o_acc);
                #pragma unroll
                for (int k = 0; k < 16; ++k) v_frag[k] = s_kv_u.k[16 + k][d];
                o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_frag, v_frag, o_acc);
            }
        };
        pv_step(O0,   0); pv_step(O1,  16); pv_step(O2,  32); pv_step(O3,  48);
        pv_step(O4,  64); pv_step(O5,  80); pv_step(O6,  96); pv_step(O7, 112);
        __syncthreads();
    }

    // Direct register epilogue — ZERO epilogue barrier!
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row   = 2 * j + lane_hi;
        const int q_idx = q_start + row;
        if (q_idx < T) {
            const float inv_l = (l_i[j] > 0.0f) ? (1.0f / l_i[j]) : 0.0f;
            const size_t row_base = (size_t(q_idx) * INKLING_Q_HEADS + q_head) * INKLING_HEAD_DIM;
            auto store_o = [&](float val, int d_off) {
                const int d = d_off + lane16;
                float v = val * inv_l;
                if (gate_opt != nullptr) v *= sigmoid_f32(gate_opt[row_base + d]);
                attn_out[row_base + d] = v;
            };
            store_o(O0[j],   0); store_o(O1[j],  16); store_o(O2[j],  32); store_o(O3[j],  48);
            store_o(O4[j],  64); store_o(O5[j],  80); store_o(O6[j],  96); store_o(O7[j], 112);
        }
    }
}

// ============================================================================
// 7. Continuous Batching: Batched B <= 8 (and B = 1 Zero-Recapture Graph!)
//    SConv, Attention Prep/Store, and Paged/Pooled Split-K FlashAttention
// ============================================================================

__global__ __launch_bounds__(256)
void k_inkling_sconv_residual_batched(
    const float* __restrict__ cur_in,
    const void* __restrict__ w_static,
    int w_type,
    const float* __restrict__ dyn_taps_opt,
    const float* __restrict__ add_res_opt,
    float* __restrict__ conv_hist_pool,
    size_t hist_slot_stride_floats,
    size_t hist_layer_offset_floats,
    const int32_t* __restrict__ d_slot_ids,
    float* __restrict__ out,
    int B,
    int channels,
    int n_heads_dyn,
    int head_dim_dyn,
    int update_hist
) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int b = int(blockIdx.y);
    if (c >= channels || b >= B) return;

    const int slot = d_slot_ids[b];
    float* conv_hist = conv_hist_pool + size_t(slot) * hist_slot_stride_floats + hist_layer_offset_floats;

    const float h0 = conv_hist[size_t(0) * channels + c];
    const float h1 = conv_hist[size_t(1) * channels + c];
    const float h2 = conv_hist[size_t(2) * channels + c];
    const float x0 = cur_in[size_t(b) * channels + c];

    float w0 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 0);
    float w1 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 1);
    float w2 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 2);
    float w3 = read_typed_f32(w_static, w_type, size_t(c) * 4 + 3);
    float scale = 0.44721359549995793f;

    if (dyn_taps_opt != nullptr) {
        const int h = c / head_dim_dyn;
        const float* dt = dyn_taps_opt + size_t(b) * (n_heads_dyn * 4) + h * 4;
        w3 += dt[0];
        w2 += dt[1];
        w1 += dt[2];
        w0 += dt[3];
        scale = 0.3333333333333333f;
    }

    const float conv = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x0 * w3)));
    float y = (x0 + conv) * scale;
    if (add_res_opt != nullptr) y += add_res_opt[size_t(b) * channels + c];
    out[size_t(b) * channels + c] = y;

    if (update_hist) {
        conv_hist[size_t(0) * channels + c] = h1;
        conv_hist[size_t(1) * channels + c] = h2;
        conv_hist[size_t(2) * channels + c] = x0;
    }
}

template <int KV_TYPE, bool IS_PAGED>
__global__ __launch_bounds__(128, 4)
void k_inkling_attn_prep_and_store_batched(
    const float* __restrict__ q_in,
    const float* __restrict__ k_raw_in,
    const float* __restrict__ v_raw_in,
    const float* __restrict__ r_in,
    const float* __restrict__ q_clip_scale,
    const float* __restrict__ r_clip_scale,
    const void* __restrict__ k_conv_w,
    const void* __restrict__ v_conv_w,
    int conv_w_type,
    const float* __restrict__ k_dyn_taps_opt,
    const float* __restrict__ v_dyn_taps_opt,
    float* __restrict__ kv_conv_hist_pool,
    size_t kv_hist_slot_stride_floats,
    size_t k_hist_layer_off_floats,
    size_t v_hist_layer_off_floats,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    void* __restrict__ k_cache_base,
    void* __restrict__ v_cache_base,
    size_t cache_slot_stride_bytes,
    const int32_t* __restrict__ d_block_tables_opt,
    int max_pages_per_seq,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_slot_ids,
    int kv_cap,
    int is_swa,
    int B,
    float qk_clip,
    float rel_clip,
    int log_scale_floor,
    float log_scale_alpha,
    float rms_eps,
    int update_conv_hist
) {
    const int blk  = int(blockIdx.x); // 0..23: Q+R heads, 24..31: K+V heads
    const int b    = int(blockIdx.y); // 0..B-1
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (b >= B) return;

    const int q_pos = d_pos[b];
    __shared__ float s_w[4];

    if (blk < INKLING_Q_HEADS) {
        const int qh = blk;
        const float tau = is_swa ? 1.0f : compute_log_tau(q_pos, log_scale_floor, log_scale_alpha);

        const size_t q_off = (size_t(b) * INKLING_Q_HEADS + qh) * INKLING_HEAD_DIM + tid;
        const float qv = q_in[q_off] * q_clip_scale[size_t(qh) * INKLING_HEAD_DIM + tid];
        const float w_sq = wave32_sum(qv * qv);
        if (lane == 0) s_w[wave] = w_sq;
        __syncthreads();
        const float l2_q = sqrtf((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + 1e-6f;
        q_out[q_off] = qv * (fminf(qk_clip / l2_q, 1.0f) * tau);

        if (tid < INKLING_D_REL) {
            const size_t r_off = (size_t(b) * INKLING_Q_HEADS + qh) * INKLING_D_REL + tid;
            const float rv = r_in[r_off] * r_clip_scale[size_t(qh) * INKLING_D_REL + tid];
            const float r_sq = halfwave16_sum(rv * rv);
            r_out[r_off] = rv * (fminf(rel_clip / (sqrtf(r_sq) + 1e-6f), 1.0f) * tau);
        }
        return;
    }

    const int kvh    = blk - INKLING_Q_HEADS;
    const int kv_dim = INKLING_KV_HEADS * INKLING_HEAD_DIM;
    const int ch     = kvh * INKLING_HEAD_DIM + tid;
    const int seq_slot = d_slot_ids[b];

    float* k_conv_hist = kv_conv_hist_pool + size_t(seq_slot) * kv_hist_slot_stride_floats + k_hist_layer_off_floats;
    float* v_conv_hist = kv_conv_hist_pool + size_t(seq_slot) * kv_hist_slot_stride_floats + v_hist_layer_off_floats;

    const float kx0 = k_conv_hist[size_t(0) * kv_dim + ch];
    const float kx1 = k_conv_hist[size_t(1) * kv_dim + ch];
    const float kx2 = k_conv_hist[size_t(2) * kv_dim + ch];
    const float kx3 = k_raw_in[size_t(b) * kv_dim + ch];

    float kw0 = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 0);
    float kw1 = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 1);
    float kw2 = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 2);
    float kw3 = read_typed_f32(k_conv_w, conv_w_type, size_t(ch) * 4 + 3);
    float k_scale = 0.44721359549995793f;
    if (k_dyn_taps_opt != nullptr) {
        const float* dt = k_dyn_taps_opt + size_t(b) * (INKLING_KV_HEADS * 4) + kvh * 4;
        kw3 += dt[0]; kw2 += dt[1]; kw1 += dt[2]; kw0 += dt[3];
        k_scale = 0.3333333333333333f;
    }
    float kv = (kx3 + fmaf(kx0, kw0, fmaf(kx1, kw1, fmaf(kx2, kw2, kx3 * kw3)))) * k_scale;

    const float kw_sq = wave32_sum(kv * kv);
    if (lane == 0) s_w[wave] = kw_sq;
    __syncthreads();
    const float k_l2 = sqrtf((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + 1e-6f;
    kv *= fminf(qk_clip / k_l2, 1.0f);

    const float vx0 = v_conv_hist[size_t(0) * kv_dim + ch];
    const float vx1 = v_conv_hist[size_t(1) * kv_dim + ch];
    const float vx2 = v_conv_hist[size_t(2) * kv_dim + ch];
    const float vx3 = v_raw_in[size_t(b) * kv_dim + ch];

    float vw0 = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 0);
    float vw1 = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 1);
    float vw2 = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 2);
    float vw3 = read_typed_f32(v_conv_w, conv_w_type, size_t(ch) * 4 + 3);
    float v_scale = 0.44721359549995793f;
    if (v_dyn_taps_opt != nullptr) {
        const float* dt = v_dyn_taps_opt + size_t(b) * (INKLING_KV_HEADS * 4) + kvh * 4;
        vw3 += dt[0]; vw2 += dt[1]; vw1 += dt[2]; vw0 += dt[3];
        v_scale = 0.3333333333333333f;
    }
    float vv = (vx3 + fmaf(vx0, vw0, fmaf(vx1, vw1, fmaf(vx2, vw2, vx3 * vw3)))) * v_scale;

    __syncthreads();
    const float vw_sq = wave32_sum(vv * vv);
    if (lane == 0) s_w[wave] = vw_sq;
    __syncthreads();
    const float v_inv_rms = rsqrtf(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) * (1.0f / 128.0f) + rms_eps);
    vv *= v_inv_rms;

    if (update_conv_hist) {
        k_conv_hist[size_t(0) * kv_dim + ch] = kx1;
        k_conv_hist[size_t(1) * kv_dim + ch] = kx2;
        k_conv_hist[size_t(2) * kv_dim + ch] = kx3;
        v_conv_hist[size_t(0) * kv_dim + ch] = vx1;
        v_conv_hist[size_t(1) * kv_dim + ch] = vx2;
        v_conv_hist[size_t(2) * kv_dim + ch] = vx3;
    }

    void* k_cache = static_cast<uint8_t*>(k_cache_base) + size_t(seq_slot) * cache_slot_stride_bytes;
    void* v_cache = static_cast<uint8_t*>(v_cache_base) + size_t(seq_slot) * cache_slot_stride_bytes;
    const int32_t* bt = IS_PAGED ? (d_block_tables_opt + size_t(b) * max_pages_per_seq) : nullptr;
    const int kv_slot = kv_slot_index_paged<IS_PAGED>(q_pos, kv_cap, bt);

    if constexpr (KV_TYPE == INKLING_KV_F16) {
        const size_t coff = (size_t(kv_slot) * INKLING_KV_HEADS + kvh) * INKLING_HEAD_DIM + tid;
        static_cast<_Float16*>(k_cache)[coff] = static_cast<_Float16>(kv);
        static_cast<_Float16*>(v_cache)[coff] = static_cast<_Float16>(vv);
    } else {
        const size_t boff = (size_t(kv_slot) * INKLING_KV_HEADS + kvh) * 4 + wave;
        auto* kblk = static_cast<kv_block_q8_0*>(k_cache) + boff;
        const float kamax = wave32_max(fabsf(kv));
        const float kd = kamax * (1.0f / 127.0f);
        const float kinv = (kd > 0.0f) ? (127.0f / kamax) : 0.0f;
        kblk->qs[lane] = static_cast<int8_t>(max(-127, min(127, static_cast<int32_t>(rintf(kv * kinv)))));
        if (lane == 0) kblk->d = f32_to_fp16(kd);

        auto* vblk = static_cast<kv_block_q8_0*>(v_cache) + boff;
        const float vamax = wave32_max(fabsf(vv));
        const float vd = vamax * (1.0f / 127.0f);
        const float vinv = (vd > 0.0f) ? (127.0f / vamax) : 0.0f;
        vblk->qs[lane] = static_cast<int8_t>(max(-127, min(127, static_cast<int32_t>(rintf(vv * vinv)))));
        if (lane == 0) vblk->d = f32_to_fp16(vd);
    }
}

template <int KV_TYPE, bool IS_PAGED>
__global__ __launch_bounds__(96, 4)
void k_inkling_flash_attn_decode_batched(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ rel_bias,
    const float* __restrict__ sinks,
    const float* __restrict__ gate_opt,
    const void* __restrict__ k_cache_base,
    const void* __restrict__ v_cache_base,
    size_t cache_slot_stride_bytes,
    const int32_t* __restrict__ d_block_tables_opt,
    int max_pages_per_seq,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_slot_ids,
    float* __restrict__ attn_out,
    float* __restrict__ split_ml,
    float* __restrict__ split_o,
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int B,
    int n_splits
) {
    const int kv_h = int(blockIdx.x); // 0..7
    const int b    = int(blockIdx.y); // 0..B-1
    const int sp   = int(blockIdx.z); // 0..n_splits-1
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;        // 0..2 -> 3 GQA Q heads
    const int lane = tid & 31;        // 0..31 -> 4 dims/lane
    const int d0   = lane * 4;
    const int q_h  = kv_h * ATTN_GQA_RATIO + wave;
    if (b >= B) return;

    const int q_pos    = d_pos[b];
    const int seq_slot = d_slot_ids[b];
    const void* k_cache = static_cast<const uint8_t*>(k_cache_base) + size_t(seq_slot) * cache_slot_stride_bytes;
    const void* v_cache = static_cast<const uint8_t*>(v_cache_base) + size_t(seq_slot) * cache_slot_stride_bytes;
    const int32_t* bt = IS_PAGED ? (d_block_tables_opt + size_t(b) * max_pages_per_seq) : nullptr;

    const int kv_min   = is_swa ? max(0, q_pos - swa_window + 1) : 0;
    const int kv_max   = q_pos + 1;

    const int stripe    = (n_splits <= 8) ? 16 : ((n_splits <= 16) ? 32 : 64);
    const int blk_min   = kv_min / stripe;
    const int blk_max   = (kv_max + stripe - 1) / stripe;
    const int rem       = blk_min % n_splits;
    const int first_blk = blk_min + ((sp >= rem) ? (sp - rem) : (sp - rem + n_splits));

    __shared__ alignas(16) float s_k[4][INKLING_HEAD_DIM];
    __shared__ alignas(16) float s_v[4][INKLING_HEAD_DIM];

    const size_t q_base = (size_t(b) * INKLING_Q_HEADS + q_h) * INKLING_HEAD_DIM;
    const float4 qv = *reinterpret_cast<const float4*>(q + q_base + d0);
    const float  rv = r[(size_t(b) * INKLING_Q_HEADS + q_h) * INKLING_D_REL + (lane & 15)];
    float  m_val = (sp == 0) ? sinks[size_t(b) * INKLING_Q_HEADS + q_h] : NEG_MASK_SCORE;
    float  l_val = (sp == 0) ? 1.0f : 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int blk = first_blk; blk < blk_max; blk += n_splits) {
        const int b_lo = blk * stripe;
        const int b_hi = min(kv_max, b_lo + stripe);
        int cur_slot   = (!IS_PAGED && kv_cap > 0) ? (b_lo % kv_cap) : b_lo;

        for (int kp0 = b_lo; kp0 < b_hi; kp0 += 4) {
            const int n_cur = min(4, b_hi - kp0);
            int slots[4];
            if constexpr (IS_PAGED) {
                const int phys_base = (bt[kp0 >> 6] << 6) | (kp0 & 63);
                #pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    slots[tk] = phys_base + tk;
                }
            } else {
                #pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    slots[tk] = cur_slot;
                    if (tk < n_cur) {
                        ++cur_slot;
                        if (kv_cap > 0 && cur_slot == kv_cap) cur_slot = 0;
                    }
                }
            }

            if (wave == 0) {
                float4 k0 = (0 < n_cur) ? load_kv_f4<KV_TYPE>(k_cache, slots[0], kv_h, d0) : make_float4(0,0,0,0);
                float4 k1 = (1 < n_cur) ? load_kv_f4<KV_TYPE>(k_cache, slots[1], kv_h, d0) : make_float4(0,0,0,0);
                float4 k2 = (2 < n_cur) ? load_kv_f4<KV_TYPE>(k_cache, slots[2], kv_h, d0) : make_float4(0,0,0,0);
                float4 k3 = (3 < n_cur) ? load_kv_f4<KV_TYPE>(k_cache, slots[3], kv_h, d0) : make_float4(0,0,0,0);
                if (0 < n_cur) *reinterpret_cast<float4*>(&s_k[0][d0]) = k0;
                if (1 < n_cur) *reinterpret_cast<float4*>(&s_k[1][d0]) = k1;
                if (2 < n_cur) *reinterpret_cast<float4*>(&s_k[2][d0]) = k2;
                if (3 < n_cur) *reinterpret_cast<float4*>(&s_k[3][d0]) = k3;
            } else if (wave == 1) {
                float4 v0 = (0 < n_cur) ? load_kv_f4<KV_TYPE>(v_cache, slots[0], kv_h, d0) : make_float4(0,0,0,0);
                float4 v1 = (1 < n_cur) ? load_kv_f4<KV_TYPE>(v_cache, slots[1], kv_h, d0) : make_float4(0,0,0,0);
                float4 v2 = (2 < n_cur) ? load_kv_f4<KV_TYPE>(v_cache, slots[2], kv_h, d0) : make_float4(0,0,0,0);
                float4 v3 = (3 < n_cur) ? load_kv_f4<KV_TYPE>(v_cache, slots[3], kv_h, d0) : make_float4(0,0,0,0);
                if (0 < n_cur) *reinterpret_cast<float4*>(&s_v[0][d0]) = v0;
                if (1 < n_cur) *reinterpret_cast<float4*>(&s_v[1][d0]) = v1;
                if (2 < n_cur) *reinterpret_cast<float4*>(&s_v[2][d0]) = v2;
                if (3 < n_cur) *reinterpret_cast<float4*>(&s_v[3][d0]) = v3;
            }
            __syncthreads();

            const bool any_rb = ((q_pos - (kp0 + n_cur - 1)) < n_extent) && ((q_pos - kp0) >= 0);
            float sc[4] = { NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE };

            #pragma unroll
            for (int tk = 0; tk < 4; ++tk) {
                if (tk < n_cur) {
                    const int dist = q_pos - (kp0 + tk);
                    if (dist >= 0 && (!is_swa || dist < swa_window)) {
                        const float4 kv = *reinterpret_cast<const float4*>(&s_k[tk][d0]);
                        const float qk_p = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                        float s = wave32_sum(qk_p) * INKLING_ATTN_SCALE;
                        if (any_rb && dist < n_extent) {
                            s += halfwave16_sum(rv * rel_bias[size_t(dist) * INKLING_D_REL + (lane & 15)]);
                        }
                        sc[tk] = s;
                    }
                }
            }

            const float tmax = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            if (tmax > NEG_MASK_THRESH) {
                const float m_new = (l_val > 0.0f) ? fmaxf(m_val, tmax) : tmax;
                if (l_val > 0.0f && m_new > m_val) {
                    const float alpha = __expf(m_val - m_new);
                    l_val   *= alpha;
                    o_acc.x *= alpha;
                    o_acc.y *= alpha;
                    o_acc.z *= alpha;
                    o_acc.w *= alpha;
                }
                m_val = m_new;
                #pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    if (sc[tk] > NEG_MASK_THRESH) {
                        const float p = __expf(sc[tk] - m_val);
                        l_val += p;
                        const float4 vv = *reinterpret_cast<const float4*>(&s_v[tk][d0]);
                        o_acc.x = fmaf(p, vv.x, o_acc.x);
                        o_acc.y = fmaf(p, vv.y, o_acc.y);
                        o_acc.z = fmaf(p, vv.z, o_acc.z);
                        o_acc.w = fmaf(p, vv.w, o_acc.w);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (n_splits == 1) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float4 res = make_float4(o_acc.x * inv_l, o_acc.y * inv_l, o_acc.z * inv_l, o_acc.w * inv_l);
        if (gate_opt != nullptr) {
            const float4 gv = *reinterpret_cast<const float4*>(gate_opt + q_base + d0);
            res.x *= sigmoid_f32(gv.x);
            res.y *= sigmoid_f32(gv.y);
            res.z *= sigmoid_f32(gv.z);
            res.w *= sigmoid_f32(gv.w);
        }
        *reinterpret_cast<float4*>(attn_out + q_base + d0) = res;
    } else {
        const size_t sp_idx = (size_t(b) * INKLING_Q_HEADS + q_h) * n_splits + sp;
        if (lane == 0) {
            split_ml[sp_idx * 2 + 0] = m_val;
            split_ml[sp_idx * 2 + 1] = l_val;
        }
        *reinterpret_cast<float4*>(split_o + sp_idx * INKLING_HEAD_DIM + d0) = o_acc;
    }
}

} // namespace

// ============================================================================
// Extern "C" Public API Implementation
// ============================================================================
extern "C" {

size_t inkling_kv_slot_bytes(int kv_type) {
    if (kv_type == INKLING_KV_F16)  return size_t(INKLING_KV_HEADS) * INKLING_HEAD_DIM * 2;
    if (kv_type == INKLING_KV_Q8_0) return size_t(INKLING_KV_HEADS) * (INKLING_HEAD_DIM / 32) * sizeof(kv_block_q8_0);
    return 0;
}

size_t inkling_flash_attn_workspace_bytes(int max_m) {
    if (max_m <= 0) return 0;
    const size_t n_sp_total = size_t(max_m) * INKLING_Q_HEADS * INKLING_ATTN_MAX_SPLITS;
    const size_t ml_bytes = ((n_sp_total * 2 * sizeof(float) + 255) & ~size_t(255));
    const size_t o_bytes  = n_sp_total * INKLING_HEAD_DIM * sizeof(float);
    return ml_bytes + o_bytes;
}

size_t inkling_loop_ctrl_workspace_bytes(int M, int H) {
    if (M <= 0 || H <= 0) return 0;
    return 2 * size_t(M) * size_t(H) * sizeof(float);
}

int inkling_embed_rmsnorm(
    const void* tok_embd, int embd_type, const int32_t* token_ids,
    const void* tok_norm_w_opt, int norm_w_type, float* out,
    int M, int H, float eps, inkling_stream_t stream
) {
    if (!tok_embd || !token_ids || !out || M <= 0 || H <= 0) return -1;
    const size_t rb = inkling_row_bytes(embd_type, H);
    if (rb == 0) return -1;
    hipLaunchKernelGGL(k_inkling_embed_rmsnorm, dim3(M), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(tok_embd), embd_type, rb, token_ids,
                       tok_norm_w_opt, norm_w_type, out, H, eps);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_rmsnorm_f32(
    const float* x, const void* w_opt, int w_type, float* out,
    int M, int H, float eps, inkling_stream_t stream
) {
    if (!x || !out || M <= 0 || H <= 0) return -1;
    hipLaunchKernelGGL(k_inkling_rmsnorm_f32, dim3(M), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       x, w_opt, w_type, out, H, eps);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_push_block_f32(
    const float* cur, float* blocks_buf, int block_idx, size_t block_stride_floats,
    int M, int H, inkling_stream_t stream
) {
    if (!cur || !blocks_buf || block_idx < 0 || M <= 0 || H <= 0) return -1;
    const size_t n = size_t(M) * size_t(H);
    if (block_stride_floats < n) return -1;
    float* dst = blocks_buf + size_t(block_idx) * block_stride_floats;
    hipLaunchKernelGGL(k_inkling_copy_f32, dim3((n + 255) / 256), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream), cur, dst, n);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_add_f32(const float* a, const float* b, float* out, size_t n, inkling_stream_t stream) {
    if (!a || !b || !out || n == 0) return -1;
    hipLaunchKernelGGL(k_inkling_add_f32, dim3((n + 255) / 256), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream), a, b, out, n);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_attn_res_mix(
    const float* blocks_buf_opt, size_t block_stride_floats, int n_blocks,
    const float* cur, const float* queries, int n_queries,
    const void* w_norm_0_opt, const void* w_norm_1_opt, const void* w_norm_2_opt,
    int norm_w_type, float* out, int M, int H, float eps, inkling_stream_t stream
) {
    if (!cur || !queries || !out || M <= 0 || H <= 0 || n_blocks < 0 || n_blocks > 15 || n_queries <= 0 || n_queries > 8) return -1;
    if (n_blocks > 0 && (!blocks_buf_opt || block_stride_floats < size_t(M) * size_t(H))) return -1;
    hipLaunchKernelGGL(k_inkling_attn_res_mix, dim3(M), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       blocks_buf_opt, block_stride_floats, n_blocks, cur, queries, n_queries,
                       w_norm_0_opt, w_norm_1_opt, w_norm_2_opt, norm_w_type, out, M, H, eps);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_loop_ctrl_norm_concat(
    const float* cur, const float* msg, float* concat_norm_out,
    int M, int H, float eps, inkling_stream_t stream
) {
    if (!cur || !msg || !concat_norm_out || M <= 0 || H <= 0) return -1;
    hipLaunchKernelGGL(k_inkling_loop_ctrl_norm_concat, dim3(M, 2), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       cur, msg, concat_norm_out, H, eps);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_loop_ctrl_norm_down(
    const float* cur, const float* msg, const void* w_down, int down_type,
    float* gate_out, int M, int H, int rank, float eps, inkling_stream_t stream
) {
    if (!cur || !msg || !w_down || !gate_out || M <= 0 || H <= 0 || rank <= 0 || rank > 64) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);
    const dim3 grid((M + 15) / 16);
    if (down_type == INKLING_TYPE_BF16) {
        hipLaunchKernelGGL((k_inkling_loop_ctrl_norm_down_wmma<INKLING_TYPE_BF16>), grid, dim3(128), 0, st,
                           cur, msg, w_down, gate_out, M, H, rank, eps);
    } else if (down_type == INKLING_TYPE_F16) {
        hipLaunchKernelGGL((k_inkling_loop_ctrl_norm_down_wmma<INKLING_TYPE_F16>), grid, dim3(128), 0, st,
                           cur, msg, w_down, gate_out, M, H, rank, eps);
    } else if (down_type == INKLING_TYPE_F32) {
        hipLaunchKernelGGL((k_inkling_loop_ctrl_norm_down_wmma<INKLING_TYPE_F32>), grid, dim3(128), 0, st,
                           cur, msg, w_down, gate_out, M, H, rank, eps);
    } else {
        return -1;
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_loop_ctrl_fused(
    const float* cur, const float* msg,
    const void* w_down, const void* w_gain, const void* w_forget, int w_type,
    const void* w_norm_opt, int norm_w_type,
    float* out, int M, int H, int rank, float eps, inkling_stream_t stream
) {
    if (!cur || !msg || !w_down || !w_gain || !w_forget || !out ||
        M <= 0 || H <= 0 || rank <= 0 || rank > 64) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);
    // Cap concurrent WGs at 68 (<= 30.1 MB active cur+msg+out < 32 MiB MALL!)
    const int n_tiles = (M + 15) / 16;
    const dim3 grid(n_tiles < 68 ? n_tiles : 68);
    if (w_type == INKLING_TYPE_BF16) {
        hipLaunchKernelGGL((k_inkling_loop_ctrl_fused_wmma<INKLING_TYPE_BF16>), grid, dim3(256), 0, st,
                           cur, msg, w_down, w_gain, w_forget, w_norm_opt, norm_w_type, out, M, H, rank, eps);
    } else if (w_type == INKLING_TYPE_F16) {
        hipLaunchKernelGGL((k_inkling_loop_ctrl_fused_wmma<INKLING_TYPE_F16>), grid, dim3(256), 0, st,
                           cur, msg, w_down, w_gain, w_forget, w_norm_opt, norm_w_type, out, M, H, rank, eps);
    } else if (w_type == INKLING_TYPE_F32) {
        hipLaunchKernelGGL((k_inkling_loop_ctrl_fused_wmma<INKLING_TYPE_F32>), grid, dim3(256), 0, st,
                           cur, msg, w_down, w_gain, w_forget, w_norm_opt, norm_w_type, out, M, H, rank, eps);
    } else {
        return -1;
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_loop_ctrl_apply_norm(
    const float* cur, const float* msg, const float* gate,
    const void* w_gain, const void* w_forget, int gf_type,
    const void* w_norm_opt, int norm_w_type, float* out, void* workspace_opt,
    int M, int H, int rank, float eps, inkling_stream_t stream
) {
    if (!cur || !msg || !gate || !w_gain || !w_forget || !out || M <= 0 || H <= 0 || rank <= 0 || rank > 256) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);

    if (M > 8 && rank <= 64 &&
        (gf_type == INKLING_TYPE_F32 || gf_type == INKLING_TYPE_BF16 || gf_type == INKLING_TYPE_F16)) {
        // High-occupancy 2D-grid 1-pass WMMA (1,152 WGs on M=2048!) + vectorized float4 RMSNorm!
        const dim3 grid((M + 63) / 64, (H + 63) / 64);
        if (gf_type == INKLING_TYPE_F32) {
            hipLaunchKernelGGL((k_inkling_loop_ctrl_apply_wmma<INKLING_TYPE_F32>), grid, dim3(128), 0, st,
                               cur, msg, gate, w_gain, w_forget, out, M, H, rank);
        } else if (gf_type == INKLING_TYPE_BF16) {
            hipLaunchKernelGGL((k_inkling_loop_ctrl_apply_wmma<INKLING_TYPE_BF16>), grid, dim3(128), 0, st,
                               cur, msg, gate, w_gain, w_forget, out, M, H, rank);
        } else {
            hipLaunchKernelGGL((k_inkling_loop_ctrl_apply_wmma<INKLING_TYPE_F16>), grid, dim3(128), 0, st,
                               cur, msg, gate, w_gain, w_forget, out, M, H, rank);
        }
        if (w_norm_opt != nullptr) {
            hipLaunchKernelGGL(k_inkling_rmsnorm_f32, dim3(M), dim3(256), 0, st,
                               out, w_norm_opt, norm_w_type, out, H, eps);
        }
        return (hipGetLastError() == hipSuccess) ? 0 : -2;
    }

    if (M > 8 && workspace_opt != nullptr) {
        auto* gain_buf   = static_cast<float*>(workspace_opt);
        auto* forget_buf = gain_buf + size_t(M) * size_t(H);
        int rc = inkling_gemm_f32(w_gain, gf_type, gate, gain_buf, M, H, rank, 0, stream);
        if (rc != 0) return rc;
        rc = inkling_gemm_f32(w_forget, gf_type, gate, forget_buf, M, H, rank, 0, stream);
        if (rc != 0) return rc;
        hipLaunchKernelGGL(k_inkling_loop_ctrl_blend_rmsnorm, dim3(M), dim3(256), 0, st,
                           cur, msg, gain_buf, forget_buf, w_norm_opt, norm_w_type, out, H, eps);
        return (hipGetLastError() == hipSuccess) ? 0 : -2;
    }

    // Multi-CU parallel decode path (M <= 8, ZERO workspace, saturates all 40 CUs!)
    const dim3 pgrid((H + 63) / 64, M);
    if (gf_type == INKLING_TYPE_F32) {
        hipLaunchKernelGGL((k_inkling_loop_ctrl_apply_parallel<INKLING_TYPE_F32>), pgrid, dim3(256), 0, st,
                           cur, msg, gate, w_gain, w_forget, out, H, rank);
    } else if (gf_type == INKLING_TYPE_BF16) {
        hipLaunchKernelGGL((k_inkling_loop_ctrl_apply_parallel<INKLING_TYPE_BF16>), pgrid, dim3(256), 0, st,
                           cur, msg, gate, w_gain, w_forget, out, H, rank);
    } else if (gf_type == INKLING_TYPE_F16) {
        hipLaunchKernelGGL((k_inkling_loop_ctrl_apply_parallel<INKLING_TYPE_F16>), pgrid, dim3(256), 0, st,
                           cur, msg, gate, w_gain, w_forget, out, H, rank);
    } else {
        return -1;
    }
    if (w_norm_opt != nullptr) {
        hipLaunchKernelGGL(k_inkling_rmsnorm_f32, dim3(M), dim3(256), 0, st,
                           out, w_norm_opt, norm_w_type, out, H, eps);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_sconv_residual(
    const float* cur_in, const void* w_static, int w_type,
    const float* dyn_taps_opt, const float* add_res_opt,
    float* conv_hist, float* out, int M, int channels,
    int n_heads_dyn, int update_hist, inkling_stream_t stream
) {
    if (!cur_in || !w_static || !conv_hist || !out || M <= 0 || channels <= 0) return -1;
    if (dyn_taps_opt != nullptr && (n_heads_dyn <= 0 || (channels % n_heads_dyn) != 0)) return -1;
    const int head_dim_dyn = dyn_taps_opt ? (channels / n_heads_dyn) : 1;
    auto st = reinterpret_cast<hipStream_t>(stream);

    if (M == 1) {
        hipLaunchKernelGGL(k_inkling_sconv_residual_m1, dim3((channels + 255) / 256), dim3(256), 0, st,
                           cur_in, w_static, w_type, dyn_taps_opt, add_res_opt, conv_hist, out,
                           channels, head_dim_dyn, update_hist);
    } else {
        if (M > 8 && dyn_taps_opt == nullptr && (channels & 3) == 0) {
            const int C4 = channels >> 2;
            hipLaunchKernelGGL(k_inkling_sconv_residual_prefill_vec4,
                               dim3((C4 + 255) / 256, (M + 31) / 32), dim3(256), 0, st,
                               cur_in, w_static, w_type, add_res_opt, conv_hist, out, M, channels);
        } else {
            hipLaunchKernelGGL(k_inkling_sconv_residual_multi, dim3((channels + 255) / 256, M), dim3(256), 0, st,
                               cur_in, w_static, w_type, dyn_taps_opt, add_res_opt, conv_hist, out,
                               M, channels, n_heads_dyn, head_dim_dyn);
        }
        if (update_hist) {
            hipLaunchKernelGGL(k_inkling_sconv_commit_batched, dim3((channels + 255) / 256, 1), dim3(256), 0, st,
                               conv_hist, cur_in, 1, channels, size_t(3) * channels, size_t(M) * channels, M);
        }
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_sconv_commit_batched(
    float* hist_all, const float* raw_in_all, int n_streams, int channels,
    size_t hist_stride_floats, size_t raw_stride_floats, int L, inkling_stream_t stream
) {
    if (!hist_all || !raw_in_all || n_streams <= 0 || channels <= 0 || L <= 0) return -1;
    hipLaunchKernelGGL(k_inkling_sconv_commit_batched, dim3((channels + 255) / 256, n_streams), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       hist_all, raw_in_all, n_streams, channels, hist_stride_floats, raw_stride_floats, L);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

static int launch_attn_prep_impl(
    const float* q_in, const float* k_raw_in, const float* v_raw_in, const float* r_in,
    const float* q_clip_scale, const float* r_clip_scale,
    const void* k_conv_w, const void* v_conv_w, int conv_w_type,
    const float* k_dyn_taps_opt, const float* v_dyn_taps_opt,
    float* k_conv_hist, float* v_conv_hist,
    float* q_out, float* r_out, void* k_cache, void* v_cache,
    int kv_type, int kv_cap, int is_swa, int M, int base_pos, const int32_t* d_pos,
    float qk_clip, float rel_clip, int log_scale_floor, float log_scale_alpha,
    float rms_eps, int update_conv_hist, inkling_stream_t stream
) {
    if (!q_in || !k_raw_in || !v_raw_in || !r_in || !q_clip_scale || !r_clip_scale ||
        !k_conv_w || !v_conv_w || !k_conv_hist || !v_conv_hist || !q_out || !r_out ||
        !k_cache || !v_cache || M <= 0) return -1;
    if (d_pos == nullptr && base_pos < 0) return -1;
    if (kv_type != INKLING_KV_F16 && kv_type != INKLING_KV_Q8_0) return -1;

    auto st = reinterpret_cast<hipStream_t>(stream);
    const int inline_upd = (M == 1 && update_conv_hist) ? 1 : 0;
    const dim3 grid(INKLING_Q_HEADS + INKLING_KV_HEADS, M);

    if (d_pos != nullptr) {
        if (kv_type == INKLING_KV_F16) {
            hipLaunchKernelGGL((k_inkling_attn_prep_and_store<INKLING_KV_F16, true>), grid, dim3(128), 0, st,
                q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
                k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
                k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
                kv_cap, is_swa, M, 0, d_pos, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, inline_upd);
        } else {
            hipLaunchKernelGGL((k_inkling_attn_prep_and_store<INKLING_KV_Q8_0, true>), grid, dim3(128), 0, st,
                q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
                k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
                k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
                kv_cap, is_swa, M, 0, d_pos, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, inline_upd);
        }
    } else if (M > 8) {
        const dim3 pgrid(INKLING_Q_HEADS + INKLING_KV_HEADS, (M + 7) / 8);
        if (kv_type == INKLING_KV_F16) {
            hipLaunchKernelGGL((k_inkling_attn_prep_and_store_prefill<INKLING_KV_F16>), pgrid, dim3(128), 0, st,
                q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
                k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
                k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
                kv_cap, is_swa, M, base_pos, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps);
        } else {
            hipLaunchKernelGGL((k_inkling_attn_prep_and_store_prefill<INKLING_KV_Q8_0>), pgrid, dim3(128), 0, st,
                q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
                k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
                k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
                kv_cap, is_swa, M, base_pos, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps);
        }
    } else {
        if (kv_type == INKLING_KV_F16) {
            hipLaunchKernelGGL((k_inkling_attn_prep_and_store<INKLING_KV_F16, false>), grid, dim3(128), 0, st,
                q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
                k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
                k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
                kv_cap, is_swa, M, base_pos, nullptr, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, inline_upd);
        } else {
            hipLaunchKernelGGL((k_inkling_attn_prep_and_store<INKLING_KV_Q8_0, false>), grid, dim3(128), 0, st,
                q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
                k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
                k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
                kv_cap, is_swa, M, base_pos, nullptr, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, inline_upd);
        }
    }

    if (M > 1 && update_conv_hist) {
        const int kv_dim = INKLING_KV_HEADS * INKLING_HEAD_DIM;
        hipLaunchKernelGGL(k_inkling_sconv_commit_batched, dim3((kv_dim + 255) / 256, 1), dim3(256), 0, st,
                           k_conv_hist, k_raw_in, 1, kv_dim, size_t(3) * kv_dim, size_t(M) * kv_dim, M);
        hipLaunchKernelGGL(k_inkling_sconv_commit_batched, dim3((kv_dim + 255) / 256, 1), dim3(256), 0, st,
                           v_conv_hist, v_raw_in, 1, kv_dim, size_t(3) * kv_dim, size_t(M) * kv_dim, M);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_attn_prep_and_store(
    const float* q_in, const float* k_raw_in, const float* v_raw_in, const float* r_in,
    const float* q_clip_scale, const float* r_clip_scale,
    const void* k_conv_w, const void* v_conv_w, int conv_w_type,
    const float* k_dyn_taps_opt, const float* v_dyn_taps_opt,
    float* k_conv_hist, float* v_conv_hist,
    float* q_out, float* r_out, void* k_cache, void* v_cache,
    int kv_type, int kv_cap, int is_swa, int M, int base_pos,
    float qk_clip, float rel_clip, int log_scale_floor, float log_scale_alpha,
    float rms_eps, int update_conv_hist, inkling_stream_t stream
) {
    return launch_attn_prep_impl(
        q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
        k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
        k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
        kv_type, kv_cap, is_swa, M, base_pos, nullptr,
        qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, update_conv_hist, stream);
}

int inkling_attn_prep_and_store_graph(
    const float* q_in, const float* k_raw_in, const float* v_raw_in, const float* r_in,
    const float* q_clip_scale, const float* r_clip_scale,
    const void* k_conv_w, const void* v_conv_w, int conv_w_type,
    const float* k_dyn_taps_opt, const float* v_dyn_taps_opt,
    float* k_conv_hist, float* v_conv_hist,
    float* q_out, float* r_out, void* k_cache, void* v_cache,
    int kv_type, int kv_cap, int is_swa, int M, const int32_t* d_pos,
    float qk_clip, float rel_clip, int log_scale_floor, float log_scale_alpha,
    float rms_eps, int update_conv_hist, inkling_stream_t stream
) {
    if (!d_pos) return -1;
    return launch_attn_prep_impl(
        q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
        k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
        k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
        kv_type, kv_cap, is_swa, M, 0, d_pos,
        qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, update_conv_hist, stream);
}

int inkling_flash_attn(
    const float* q, const float* r, const float* rel_bias, const float* sinks,
    const float* gate_opt, const void* k_cache, const void* v_cache,
    float* attn_out, void* workspace_opt, size_t workspace_bytes,
    int kv_type, int kv_cap, int is_swa, int swa_window, int n_extent,
    int M, int base_pos, inkling_stream_t stream
) {
    if (!q || !r || !rel_bias || !sinks || !k_cache || !v_cache || !attn_out || M <= 0 || base_pos < 0) return -1;
    if (kv_type != INKLING_KV_F16 && kv_type != INKLING_KV_Q8_0) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);

    if (M > 8) {
        const dim3 grid((M + 15) / 16, INKLING_KV_HEADS);
        if (kv_type == INKLING_KV_F16) {
            hipLaunchKernelGGL((k_inkling_flash_attn_prefill_wmma<INKLING_KV_F16>), grid, dim3(96), 0, st,
                q, r, rel_bias, sinks, gate_opt, k_cache, v_cache, attn_out,
                kv_cap, is_swa, swa_window, n_extent, M, base_pos);
        } else {
            hipLaunchKernelGGL((k_inkling_flash_attn_prefill_wmma<INKLING_KV_Q8_0>), grid, dim3(96), 0, st,
                q, r, rel_bias, sinks, gate_opt, k_cache, v_cache, attn_out,
                kv_cap, is_swa, swa_window, n_extent, M, base_pos);
        }
        return (hipGetLastError() == hipSuccess) ? 0 : -2;
    }

    const int eff_kv = is_swa ? min(base_pos + M, swa_window) : (base_pos + M);
    int n_splits = 1;
    if (workspace_opt != nullptr && workspace_bytes >= inkling_flash_attn_workspace_bytes(M)) {
        // Match _graph's eff_splits = 8 for ALL eff_kv <= 1024 (all 40 SWA layers!) -> 0.000e+00 bit-exact M=1(graph) == M=8(verify)!
        if (eff_kv <= 1024)      n_splits = 8;
        else if (eff_kv < 4096)  n_splits = 16;
        else if (eff_kv < 16384) n_splits = 32;
        else                     n_splits = INKLING_ATTN_MAX_SPLITS;
    }

    float* split_ml = nullptr;
    float* split_o  = nullptr;
    if (n_splits > 1) {
        const size_t n_sp_total = size_t(M) * INKLING_Q_HEADS * INKLING_ATTN_MAX_SPLITS;
        const size_t ml_bytes = ((n_sp_total * 2 * sizeof(float) + 255) & ~size_t(255));
        split_ml = static_cast<float*>(workspace_opt);
        split_o  = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace_opt) + ml_bytes);
    }

    const dim3 grid(INKLING_KV_HEADS, 1, n_splits);
#define LAUNCH_FA_DEC(KVT, MT)                                                                    \
    hipLaunchKernelGGL((k_inkling_flash_attn_decode_splitk<KVT, MT, false>), grid, dim3(96), 0, st,\
        q, r, rel_bias, sinks, gate_opt, k_cache, v_cache, attn_out, split_ml, split_o,           \
        kv_cap, is_swa, swa_window, n_extent, M, base_pos, nullptr, n_splits)

    if (kv_type == INKLING_KV_F16) {
        if (M == 1)      LAUNCH_FA_DEC(INKLING_KV_F16, 1);
        else if (M <= 4) LAUNCH_FA_DEC(INKLING_KV_F16, 4);
        else             LAUNCH_FA_DEC(INKLING_KV_F16, 8);
    } else {
        if (M == 1)      LAUNCH_FA_DEC(INKLING_KV_Q8_0, 1);
        else if (M <= 4) LAUNCH_FA_DEC(INKLING_KV_Q8_0, 4);
        else             LAUNCH_FA_DEC(INKLING_KV_Q8_0, 8);
    }
#undef LAUNCH_FA_DEC

    if (n_splits > 1) {
        hipLaunchKernelGGL(k_inkling_flash_attn_splitk_reduce, dim3(INKLING_Q_HEADS, M), dim3(128), 0, st,
            split_ml, split_o, gate_opt, attn_out, n_splits);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_flash_attn_graph(
    const float* q, const float* r, const float* rel_bias, const float* sinks,
    const float* gate_opt, const void* k_cache, const void* v_cache,
    float* attn_out, void* workspace_opt, size_t workspace_bytes,
    int kv_type, int kv_cap, int is_swa, int swa_window, int n_extent,
    int M, const int32_t* d_pos, int fixed_n_splits, inkling_stream_t stream
) {
    if (!q || !r || !rel_bias || !sinks || !k_cache || !v_cache || !attn_out || !d_pos || M <= 0 || M > 8) return -1;
    if (kv_type != INKLING_KV_F16 && kv_type != INKLING_KV_Q8_0) return -1;
    if (fixed_n_splits < 1 || fixed_n_splits > INKLING_ATTN_MAX_SPLITS) return -1;

    // Upgrade low-occupancy fixed_n_splits=1..4 to 8 splits (64 WGs -> saturates 40 CUs!) when workspace permits!
    int eff_splits = fixed_n_splits;
    if (eff_splits < 8 && workspace_opt != nullptr && workspace_bytes >= inkling_flash_attn_workspace_bytes(M)) {
        eff_splits = 8;
    }
    if (eff_splits > 1 && (!workspace_opt || workspace_bytes < inkling_flash_attn_workspace_bytes(M))) return -1;

    auto st = reinterpret_cast<hipStream_t>(stream);
    float* split_ml = nullptr;
    float* split_o  = nullptr;
    if (eff_splits > 1) {
        const size_t n_sp_total = size_t(M) * INKLING_Q_HEADS * INKLING_ATTN_MAX_SPLITS;
        const size_t ml_bytes = ((n_sp_total * 2 * sizeof(float) + 255) & ~size_t(255));
        split_ml = static_cast<float*>(workspace_opt);
        split_o  = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace_opt) + ml_bytes);
    }

    const dim3 grid(INKLING_KV_HEADS, 1, eff_splits);
#define LAUNCH_FA_GRP(KVT, MT)                                                                    \
    hipLaunchKernelGGL((k_inkling_flash_attn_decode_splitk<KVT, MT, true>), grid, dim3(96), 0, st,\
        q, r, rel_bias, sinks, gate_opt, k_cache, v_cache, attn_out, split_ml, split_o,           \
        kv_cap, is_swa, swa_window, n_extent, M, 0, d_pos, eff_splits)

    if (kv_type == INKLING_KV_F16) {
        if (M == 1)      LAUNCH_FA_GRP(INKLING_KV_F16, 1);
        else if (M <= 4) LAUNCH_FA_GRP(INKLING_KV_F16, 4);
        else             LAUNCH_FA_GRP(INKLING_KV_F16, 8);
    } else {
        if (M == 1)      LAUNCH_FA_GRP(INKLING_KV_Q8_0, 1);
        else if (M <= 4) LAUNCH_FA_GRP(INKLING_KV_Q8_0, 4);
        else             LAUNCH_FA_GRP(INKLING_KV_Q8_0, 8);
    }
#undef LAUNCH_FA_GRP

    if (eff_splits > 1) {
        hipLaunchKernelGGL(k_inkling_flash_attn_splitk_reduce, dim3(INKLING_Q_HEADS, M), dim3(128), 0, st,
            split_ml, split_o, gate_opt, attn_out, eff_splits);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_sconv_residual_batched(
    const float* cur_in, const void* w_static, int w_type,
    const float* dyn_taps_opt, const float* add_res_opt,
    float* conv_hist_pool, size_t hist_slot_stride_floats, size_t hist_layer_offset_floats,
    const int32_t* d_slot_ids, float* out, int B, int channels, int n_heads_dyn,
    int update_hist, inkling_stream_t stream
) {
    if (!cur_in || !w_static || !conv_hist_pool || !d_slot_ids || !out || B <= 0 || channels <= 0) return -1;
    if (dyn_taps_opt != nullptr && (n_heads_dyn <= 0 || (channels % n_heads_dyn) != 0)) return -1;
    const int head_dim_dyn = dyn_taps_opt ? (channels / n_heads_dyn) : 1;
    auto st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_inkling_sconv_residual_batched, dim3((channels + 255) / 256, B), dim3(256), 0, st,
        cur_in, w_static, w_type, dyn_taps_opt, add_res_opt, conv_hist_pool,
        hist_slot_stride_floats, hist_layer_offset_floats, d_slot_ids, out,
        B, channels, n_heads_dyn, head_dim_dyn, update_hist);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_attn_prep_and_store_paged(
    const float* q_in, const float* k_raw_in, const float* v_raw_in, const float* r_in,
    const float* q_clip_scale, const float* r_clip_scale,
    const void* k_conv_w, const void* v_conv_w, int conv_w_type,
    const float* k_dyn_taps_opt, const float* v_dyn_taps_opt,
    float* k_conv_hist, float* v_conv_hist,
    float* q_out, float* r_out, void* k_cache, void* v_cache,
    const int32_t* d_block_table_opt,
    int kv_type, int kv_cap, int is_swa, int M, int base_pos,
    float qk_clip, float rel_clip, int log_scale_floor, float log_scale_alpha,
    float rms_eps, int update_conv_hist, inkling_stream_t stream
) {
    if (d_block_table_opt == nullptr || is_swa != 0) {
        return launch_attn_prep_impl(
            q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
            k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
            k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
            kv_type, kv_cap, is_swa, M, base_pos, nullptr,
            qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, update_conv_hist, stream);
    }
    if (!q_in || !k_raw_in || !v_raw_in || !r_in || !q_clip_scale || !r_clip_scale ||
        !k_conv_w || !v_conv_w || !k_conv_hist || !v_conv_hist || !q_out || !r_out ||
        !k_cache || !v_cache || M <= 0 || base_pos < 0) return -1;
    if (kv_type != INKLING_KV_F16 && kv_type != INKLING_KV_Q8_0) return -1;

    auto st = reinterpret_cast<hipStream_t>(stream);
    const int inline_upd = (M == 1 && update_conv_hist) ? 1 : 0;

    if (M > 8) {
        const dim3 pgrid(INKLING_Q_HEADS + INKLING_KV_HEADS, (M + 7) / 8);
        if (kv_type == INKLING_KV_F16) {
            hipLaunchKernelGGL((k_inkling_attn_prep_and_store_prefill<INKLING_KV_F16, true>), pgrid, dim3(128), 0, st,
                q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
                k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
                k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
                kv_cap, is_swa, M, base_pos, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, d_block_table_opt);
        } else {
            hipLaunchKernelGGL((k_inkling_attn_prep_and_store_prefill<INKLING_KV_Q8_0, true>), pgrid, dim3(128), 0, st,
                q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
                k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
                k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
                kv_cap, is_swa, M, base_pos, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, d_block_table_opt);
        }
    } else {
        const dim3 grid(INKLING_Q_HEADS + INKLING_KV_HEADS, M);
        if (kv_type == INKLING_KV_F16) {
            hipLaunchKernelGGL((k_inkling_attn_prep_and_store<INKLING_KV_F16, false, true>), grid, dim3(128), 0, st,
                q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
                k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
                k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
                kv_cap, is_swa, M, base_pos, nullptr, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, inline_upd, d_block_table_opt);
        } else {
            hipLaunchKernelGGL((k_inkling_attn_prep_and_store<INKLING_KV_Q8_0, false, true>), grid, dim3(128), 0, st,
                q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
                k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
                k_conv_hist, v_conv_hist, q_out, r_out, k_cache, v_cache,
                kv_cap, is_swa, M, base_pos, nullptr, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps, inline_upd, d_block_table_opt);
        }
    }

    if (M > 1 && update_conv_hist) {
        const int kv_dim = INKLING_KV_HEADS * INKLING_HEAD_DIM;
        hipLaunchKernelGGL(k_inkling_sconv_commit_batched, dim3((kv_dim + 255) / 256, 1), dim3(256), 0, st,
                           k_conv_hist, k_raw_in, 1, kv_dim, size_t(3) * kv_dim, size_t(M) * kv_dim, M);
        hipLaunchKernelGGL(k_inkling_sconv_commit_batched, dim3((kv_dim + 255) / 256, 1), dim3(256), 0, st,
                           v_conv_hist, v_raw_in, 1, kv_dim, size_t(3) * kv_dim, size_t(M) * kv_dim, M);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_attn_prep_and_store_batched(
    const float* q_in, const float* k_raw_in, const float* v_raw_in, const float* r_in,
    const float* q_clip_scale, const float* r_clip_scale,
    const void* k_conv_w, const void* v_conv_w, int conv_w_type,
    const float* k_dyn_taps_opt, const float* v_dyn_taps_opt,
    float* kv_conv_hist_pool, size_t kv_hist_slot_stride_floats,
    size_t k_hist_layer_off_floats, size_t v_hist_layer_off_floats,
    float* q_out, float* r_out, void* k_cache_base, void* v_cache_base,
    size_t cache_slot_stride_bytes, const int32_t* d_block_tables_opt, int max_pages_per_seq,
    const int32_t* d_pos, const int32_t* d_slot_ids,
    int kv_type, int kv_cap, int is_swa, int B,
    float qk_clip, float rel_clip, int log_scale_floor, float log_scale_alpha,
    float rms_eps, int update_conv_hist, inkling_stream_t stream
) {
    if (!q_in || !k_raw_in || !v_raw_in || !r_in || !q_clip_scale || !r_clip_scale ||
        !k_conv_w || !v_conv_w || !kv_conv_hist_pool || !q_out || !r_out ||
        !k_cache_base || !v_cache_base || !d_pos || !d_slot_ids || B <= 0) return -1;
    if (kv_type != INKLING_KV_F16 && kv_type != INKLING_KV_Q8_0) return -1;
    const bool is_paged = (d_block_tables_opt != nullptr && is_swa == 0);
    auto st = reinterpret_cast<hipStream_t>(stream);
    const dim3 grid(INKLING_Q_HEADS + INKLING_KV_HEADS, B);

#define LAUNCH_PREP_BAT(KVT, PGD)                                                                  \
    hipLaunchKernelGGL((k_inkling_attn_prep_and_store_batched<KVT, PGD>), grid, dim3(128), 0, st,  \
        q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,                                \
        k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,                           \
        kv_conv_hist_pool, kv_hist_slot_stride_floats, k_hist_layer_off_floats,                    \
        v_hist_layer_off_floats, q_out, r_out, k_cache_base, v_cache_base,                         \
        cache_slot_stride_bytes, d_block_tables_opt, max_pages_per_seq, d_pos, d_slot_ids,         \
        kv_cap, is_swa, B, qk_clip, rel_clip, log_scale_floor, log_scale_alpha, rms_eps,           \
        update_conv_hist)

    if (kv_type == INKLING_KV_F16) {
        if (is_paged) LAUNCH_PREP_BAT(INKLING_KV_F16, true);
        else          LAUNCH_PREP_BAT(INKLING_KV_F16, false);
    } else {
        if (is_paged) LAUNCH_PREP_BAT(INKLING_KV_Q8_0, true);
        else          LAUNCH_PREP_BAT(INKLING_KV_Q8_0, false);
    }
#undef LAUNCH_PREP_BAT
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_flash_attn_paged(
    const float* q, const float* r, const float* rel_bias, const float* sinks,
    const float* gate_opt, const void* k_cache, const void* v_cache,
    const int32_t* d_block_table_opt,
    float* attn_out, void* workspace_opt, size_t workspace_bytes,
    int kv_type, int kv_cap, int is_swa, int swa_window, int n_extent,
    int M, int base_pos, inkling_stream_t stream
) {
    if (d_block_table_opt == nullptr || is_swa != 0) {
        return inkling_flash_attn(
            q, r, rel_bias, sinks, gate_opt, k_cache, v_cache, attn_out,
            workspace_opt, workspace_bytes, kv_type, kv_cap, is_swa, swa_window, n_extent,
            M, base_pos, stream);
    }
    if (!q || !r || !rel_bias || !sinks || !k_cache || !v_cache || !attn_out || M <= 0 || base_pos < 0) return -1;
    if (kv_type != INKLING_KV_F16 && kv_type != INKLING_KV_Q8_0) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);

    if (M > 8) {
        const dim3 grid((M + 15) / 16, INKLING_KV_HEADS);
        if (kv_type == INKLING_KV_F16) {
            hipLaunchKernelGGL((k_inkling_flash_attn_prefill_wmma<INKLING_KV_F16, true>), grid, dim3(96), 0, st,
                q, r, rel_bias, sinks, gate_opt, k_cache, v_cache, attn_out,
                kv_cap, is_swa, swa_window, n_extent, M, base_pos, d_block_table_opt);
        } else {
            hipLaunchKernelGGL((k_inkling_flash_attn_prefill_wmma<INKLING_KV_Q8_0, true>), grid, dim3(96), 0, st,
                q, r, rel_bias, sinks, gate_opt, k_cache, v_cache, attn_out,
                kv_cap, is_swa, swa_window, n_extent, M, base_pos, d_block_table_opt);
        }
        return (hipGetLastError() == hipSuccess) ? 0 : -2;
    }

    const int eff_kv = base_pos + M;
    int n_splits = 1;
    if (workspace_opt != nullptr && workspace_bytes >= inkling_flash_attn_workspace_bytes(M)) {
        if (eff_kv <= 1024)      n_splits = 8;
        else if (eff_kv < 4096)  n_splits = 16;
        else if (eff_kv < 16384) n_splits = 32;
        else                     n_splits = INKLING_ATTN_MAX_SPLITS;
    }

    float* split_ml = nullptr;
    float* split_o  = nullptr;
    if (n_splits > 1) {
        const size_t n_sp_total = size_t(M) * INKLING_Q_HEADS * INKLING_ATTN_MAX_SPLITS;
        const size_t ml_bytes = ((n_sp_total * 2 * sizeof(float) + 255) & ~size_t(255));
        split_ml = static_cast<float*>(workspace_opt);
        split_o  = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace_opt) + ml_bytes);
    }

    const dim3 grid(INKLING_KV_HEADS, 1, n_splits);
#define LAUNCH_FA_PAGED(KVT, MT)                                                                         \
    hipLaunchKernelGGL((k_inkling_flash_attn_decode_splitk<KVT, MT, false, true>), grid, dim3(96), 0, st,\
        q, r, rel_bias, sinks, gate_opt, k_cache, v_cache, attn_out, split_ml, split_o,                  \
        kv_cap, is_swa, swa_window, n_extent, M, base_pos, nullptr, n_splits, d_block_table_opt)

    if (kv_type == INKLING_KV_F16) {
        if (M == 1)      LAUNCH_FA_PAGED(INKLING_KV_F16, 1);
        else if (M <= 4) LAUNCH_FA_PAGED(INKLING_KV_F16, 4);
        else             LAUNCH_FA_PAGED(INKLING_KV_F16, 8);
    } else {
        if (M == 1)      LAUNCH_FA_PAGED(INKLING_KV_Q8_0, 1);
        else if (M <= 4) LAUNCH_FA_PAGED(INKLING_KV_Q8_0, 4);
        else             LAUNCH_FA_PAGED(INKLING_KV_Q8_0, 8);
    }
#undef LAUNCH_FA_PAGED

    if (n_splits > 1) {
        hipLaunchKernelGGL(k_inkling_flash_attn_splitk_reduce, dim3(INKLING_Q_HEADS, M), dim3(128), 0, st,
            split_ml, split_o, gate_opt, attn_out, n_splits);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_flash_attn_batched(
    const float* q, const float* r, const float* rel_bias, const float* sinks,
    const float* gate_opt, const void* k_cache_base, const void* v_cache_base,
    size_t cache_slot_stride_bytes, const int32_t* d_block_tables_opt, int max_pages_per_seq,
    const int32_t* d_pos, const int32_t* d_slot_ids,
    float* attn_out, void* workspace_opt, size_t workspace_bytes,
    int kv_type, int kv_cap, int is_swa, int swa_window, int n_extent,
    int B, int fixed_n_splits, inkling_stream_t stream
) {
    if (!q || !r || !rel_bias || !sinks || !k_cache_base || !v_cache_base || !d_pos || !d_slot_ids ||
        !attn_out || B <= 0 || B > 8) return -1;
    if (kv_type != INKLING_KV_F16 && kv_type != INKLING_KV_Q8_0) return -1;
    if (fixed_n_splits < 1 || fixed_n_splits > INKLING_ATTN_MAX_SPLITS) return -1;

    int eff_splits = fixed_n_splits;
    if (B == 1 && eff_splits < 8 && workspace_opt != nullptr &&
        workspace_bytes >= inkling_flash_attn_workspace_bytes(B)) {
        eff_splits = 8;
    }
    if (eff_splits > 1 && (!workspace_opt || workspace_bytes < inkling_flash_attn_workspace_bytes(B))) {
        return -1;
    }

    auto st = reinterpret_cast<hipStream_t>(stream);
    float* split_ml = nullptr;
    float* split_o  = nullptr;
    if (eff_splits > 1) {
        const size_t n_sp_total = size_t(B) * INKLING_Q_HEADS * INKLING_ATTN_MAX_SPLITS;
        const size_t ml_bytes = ((n_sp_total * 2 * sizeof(float) + 255) & ~size_t(255));
        split_ml = static_cast<float*>(workspace_opt);
        split_o  = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace_opt) + ml_bytes);
    }

    const bool is_paged = (d_block_tables_opt != nullptr && is_swa == 0);
    const dim3 grid(INKLING_KV_HEADS, B, eff_splits);
#define LAUNCH_FA_BAT(KVT, PGD)                                                                       \
    hipLaunchKernelGGL((k_inkling_flash_attn_decode_batched<KVT, PGD>), grid, dim3(96), 0, st,        \
        q, r, rel_bias, sinks, gate_opt, k_cache_base, v_cache_base, cache_slot_stride_bytes,         \
        d_block_tables_opt, max_pages_per_seq, d_pos, d_slot_ids, attn_out, split_ml, split_o,        \
        kv_cap, is_swa, swa_window, n_extent, B, eff_splits)

    if (kv_type == INKLING_KV_F16) {
        if (is_paged) LAUNCH_FA_BAT(INKLING_KV_F16, true);
        else          LAUNCH_FA_BAT(INKLING_KV_F16, false);
    } else {
        if (is_paged) LAUNCH_FA_BAT(INKLING_KV_Q8_0, true);
        else          LAUNCH_FA_BAT(INKLING_KV_Q8_0, false);
    }
#undef LAUNCH_FA_BAT

    if (eff_splits > 1) {
        hipLaunchKernelGGL(k_inkling_flash_attn_splitk_reduce, dim3(INKLING_Q_HEADS, B), dim3(128), 0, st,
            split_ml, split_o, gate_opt, attn_out, eff_splits);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

} // extern "C"

namespace {

__global__ __launch_bounds__(256, 2)
void k_inkling_sample_top256_pass1(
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
    const int stride = INKLING_SAMPLE_TOP256_SPLITS * 256;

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
        d_part_max[row * INKLING_SAMPLE_TOP256_SPLITS + split]    = s_val[0];
        d_part_argmax[row * INKLING_SAMPLE_TOP256_SPLITS + split] = s_id[0];
        if (split == 0) {
            uint32_t* row_out = d_out_packed + size_t(row) * INKLING_SAMPLE_TOP256_ROW_WORDS;
            reinterpret_cast<float*>(row_out)[2] = 0.0f;
            row_out[3] = 0u;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_inkling_sample_top256_pass2(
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
    if (tid < INKLING_SAMPLE_TOP256_SPLITS) {
        s_val[tid] = d_part_max[row * INKLING_SAMPLE_TOP256_SPLITS + tid];
        s_id[tid]  = d_part_argmax[row * INKLING_SAMPLE_TOP256_SPLITS + tid];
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
    uint32_t* row_out = d_out_packed + size_t(row) * INKLING_SAMPLE_TOP256_ROW_WORDS;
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
    float* cand_vals     = reinterpret_cast<float*>(row_out + 4 + INKLING_SAMPLE_TOP256_CAP);

    float local_sum = 0.0f;
    const int stride = INKLING_SAMPLE_TOP256_SPLITS * 256;
    for (int i = split * 256 + tid; i < V; i += stride) {
        const float v = logits[i];
        const float scaled = (v - g_max) * inv_temp;
        if (scaled > -20.0f) {
            local_sum += expf(scaled);
            if (v >= cutoff) {
                if (*reinterpret_cast<const volatile uint32_t*>(row_out + 3) <= uint32_t(INKLING_SAMPLE_TOP256_CAP)) {
                    const uint32_t pos = atomicAdd(row_out + 3, 1u);
                    if (pos < uint32_t(INKLING_SAMPLE_TOP256_CAP)) {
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

int inkling_logits_sample_top256_batched(
    const float* d_logits,
    const float* d_sample_params,
    float* d_part_max,
    uint32_t* d_part_argmax,
    uint32_t* d_out_packed,
    int B,
    int V,
    inkling_stream_t stream
) {
    if (!d_logits || !d_sample_params || !d_part_max || !d_part_argmax || !d_out_packed ||
        B <= 0 || B > 8 || V <= 0) {
        return -1;
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    const dim3 grid(INKLING_SAMPLE_TOP256_SPLITS, B);
    hipLaunchKernelGGL(k_inkling_sample_top256_pass1, grid, dim3(256), 0, st,
        d_logits, d_part_max, d_part_argmax, d_out_packed, V);
    hipLaunchKernelGGL(k_inkling_sample_top256_pass2, grid, dim3(256), 0, st,
        d_logits, d_sample_params, d_part_max, d_part_argmax, d_out_packed, V);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

} // extern "C"
