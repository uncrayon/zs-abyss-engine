#include "qwen38_ops.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int WAVE_SIZE = 32;
constexpr float NEG_MASK_SCORE = -1e30f;
constexpr float NEG_MASK_THRESH = -1e29f;

constexpr int DF_Q_HEADS = 32;
constexpr int DF_KV_HEADS = 8;
constexpr int DF_GQA_RATIO = 4;
constexpr int DF_HEAD_DIM = 128;
constexpr float DF_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
constexpr int DF_MAX_SPLITS = 16;
constexpr int DF_MAX_M = 8;

constexpr int SEL_RANK = 256;
constexpr int SEL_BLOCKS = SEL_RANK / 32; // 8 Q8_0 blocks per row
constexpr int SEL_TOPK = 16;

using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));

struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

__device__ __forceinline__ float fp16_to_fp32(uint16_t h) {
    union { uint16_t u; _Float16 f; } u = { h };
    return static_cast<float>(u.f);
}

__device__ __forceinline__ uint16_t fp32_to_fp16(float f) {
    union { _Float16 f; uint16_t u; } u = { static_cast<_Float16>(f) };
    return u.u;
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

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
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
// 1. Feature Capture & Compaction (0 D2H!)
// ============================================================================

__global__ __launch_bounds__(256)
void k_capture_feature_vec4(
    const float4* __restrict__ hidden,
    float4* __restrict__ features,
    int M,
    int hidden_dim4,
    int n_capture_layers,
    int feat_slot
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * hidden_dim4;
    if (idx >= total) return;

    const size_t m = idx / hidden_dim4;
    const size_t c = idx % hidden_dim4;
    const size_t dst = ((m * n_capture_layers + feat_slot) * hidden_dim4) + c;
    features[dst] = hidden[idx];
}

__global__ __launch_bounds__(256)
void k_capture_feature_scalar(
    const float* __restrict__ hidden,
    float* __restrict__ features,
    int M,
    int hidden_dim,
    int n_capture_layers,
    int feat_slot
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * hidden_dim;
    if (idx >= total) return;

    const size_t m = idx / hidden_dim;
    const size_t c = idx % hidden_dim;
    const size_t dst = ((m * n_capture_layers + feat_slot) * hidden_dim) + c;
    features[dst] = hidden[idx];
}

__global__ __launch_bounds__(256)
void k_compact_features_vec4(
    const float4* __restrict__ features,
    const int32_t* __restrict__ accepted_nodes,
    float4* __restrict__ inject_features,
    int feat_dim4
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (c >= feat_dim4) return;

    const int src_node = accepted_nodes[k];
    inject_features[(size_t)k * feat_dim4 + c] = features[(size_t)src_node * feat_dim4 + c];
}

__global__ __launch_bounds__(256)
void k_compact_features_scalar(
    const float* __restrict__ features,
    const int32_t* __restrict__ accepted_nodes,
    float* __restrict__ inject_features,
    int feat_dim
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (c >= feat_dim) return;

    const int src_node = accepted_nodes[k];
    inject_features[(size_t)k * feat_dim + c] = features[(size_t)src_node * feat_dim + c];
}

// ============================================================================
// 2. DFlash2 Dynamic Conv2 (group_size=16, n_groups=320, k=2, optional residual)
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
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * hidden_dim4;
    if (idx >= total) return;

    const int tok = idx / hidden_dim4;
    const int col4 = idx % hidden_dim4;
    const int blk_pos = tok % block_size;
    const int grp = col4 / group_size4;

    const float* dyn_tok = dynamic + (size_t)tok * (4 * n_groups) + (size_t)side * (2 * n_groups);
    const float4* base_side = base + (size_t)side * (2 * hidden_dim4);

    const float d0 = dyn_tok[grp];
    const float4 b0 = base_side[col4];
    const float4 x0 = x[idx];

    float4 res;
    res.x = (d0 + b0.x) * x0.x;
    res.y = (d0 + b0.y) * x0.y;
    res.z = (d0 + b0.z) * x0.z;
    res.w = (d0 + b0.w) * x0.w;

    if (blk_pos > 0) {
        const float d1 = dyn_tok[n_groups + grp];
        const float4 b1 = base_side[hidden_dim4 + col4];
        const float4 xm1 = x[(size_t)(tok - 1) * hidden_dim4 + col4];
        res.x = fmaf(d1 + b1.x, xm1.x, res.x);
        res.y = fmaf(d1 + b1.y, xm1.y, res.y);
        res.z = fmaf(d1 + b1.z, xm1.z, res.z);
        res.w = fmaf(d1 + b1.w, xm1.w, res.w);
    }

    if (residual != nullptr) {
        const float4 r = residual[idx];
        res.x += r.x;
        res.y += r.y;
        res.z += r.z;
        res.w += r.w;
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
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * hidden_size;
    if (idx >= total) return;

    const int tok = idx / hidden_size;
    const int col = idx % hidden_size;
    const int blk_pos = tok % block_size;
    const int grp = col / group_size;

    const float* dyn_tok = dynamic + (size_t)tok * (4 * n_groups) + (size_t)side * (2 * n_groups);
    const float* base_side = base + (size_t)side * (2 * hidden_size);

    float res = (dyn_tok[grp] + base_side[col]) * x[idx];
    if (blk_pos > 0) {
        const float w1 = dyn_tok[n_groups + grp] + base_side[hidden_size + col];
        res = fmaf(w1, x[(size_t)(tok - 1) * hidden_size + col], res);
    }
    if (residual != nullptr) {
        res += residual[idx];
    }
    out[idx] = res;
}

// ============================================================================
// 3. DFlash2 QK-Norm (d=128) + NeoX mRoPE (n_rot=128, sections=[64,0,0,0], 1e7)
//    + Optional 2048-slot GPU SWA Ring Buffer Append (F16 or F32)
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
    int ring_write_pos,
    int ring_cap,
    float eps,
    bool has_q
) {
    const int local_t = blockIdx.x;
    const int h       = blockIdx.y; // if has_q: 0..31 = Q, 32..39 = K; else: 0..7 = K
    const int tid     = threadIdx.x; // 0..127
    if (local_t >= n_active) return;

    const int tok = t_start + local_t;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    __shared__ float s_head[DF_HEAD_DIM];
    __shared__ float s_red[4];

    constexpr int half_rot = 64; // n_rot = 128, sections = [64, 0, 0, 0], is_imrope = false (all pairs use axis 0)

    if (has_q && h < DF_Q_HEADS) {
        const size_t off = ((size_t)tok * DF_Q_HEADS + h) * DF_HEAD_DIM;
        const float qv = q_in[off + tid];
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
            const float p = (pos_4d != nullptr)
                ? static_cast<float>(pos_4d[tok * 4 + 0])
                : static_cast<float>(base_pos + tok);
            const float theta = p * powf(1e7f, -(static_cast<float>(2 * tid) * (1.0f / 128.0f)));
            float s, c;
            sincosf(theta, &s, &c);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid] = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();
        q_out[off + tid] = s_head[tid];
    } else {
        const int kv_h = has_q ? (h - DF_Q_HEADS) : h;
        const size_t off = ((size_t)tok * DF_KV_HEADS + kv_h) * DF_HEAD_DIM;
        const float kv = k_in[off + tid];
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
            const float p = (pos_4d != nullptr)
                ? static_cast<float>(pos_4d[tok * 4 + 0])
                : static_cast<float>(base_pos + tok);
            const float theta = p * powf(1e7f, -(static_cast<float>(2 * tid) * (1.0f / 128.0f)));
            float s, c;
            sincosf(theta, &s, &c);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid] = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();

        const float k_rot = s_head[tid];
        if (k_out != nullptr) {
            k_out[off + tid] = k_rot;
        }
        if (k_ring != nullptr && v_ring != nullptr) {
            const int slot = (ring_write_pos + tok) % ring_cap;
            const size_t ring_off = ((size_t)slot * DF_KV_HEADS + kv_h) * DF_HEAD_DIM + tid;
            const float v_val = v_in[off + tid];
            if constexpr (KV_F16) {
                static_cast<uint16_t*>(k_ring)[ring_off] = fp32_to_fp16(k_rot);
                static_cast<uint16_t*>(v_ring)[ring_off] = fp32_to_fp16(v_val);
            } else {
                static_cast<float*>(k_ring)[ring_off] = k_rot;
                static_cast<float*>(v_ring)[ring_off] = v_val;
            }
        }
    }
}

// ============================================================================
// 4. DFlash2 Non-Causal SWA Attention (32 Q / 8 KV, D=128, M <= 8, Split-K WMMA)
//    4 Q-heads x M<=8 noise tokens = <= 32 queries per KV head -> 1 block (2 waves)!
//    No D-split needed because D=128 fits directly in 64 VGPRs per wave!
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
    // 64 threads load 32 rows x 128 dims = 4096 elements -> 64 elements/thread (8x Half8 or 16x float4)
    const int tid = threadIdx.x;
    #pragma unroll 1
    for (int iter = 0; iter < 8; ++iter) {
        const int idx = iter * 64 + tid; // 0..511
        const int r = idx >> 4;          // 0..31
        const int c8 = (idx & 15) * 8;   // 0..120 step 8
        const int kv_pos = kv_start + r;
        Half8 hv;
        if (kv_pos < swa_len) {
            const size_t off = ((size_t)kv_pos * DF_KV_HEADS + kv_h) * DF_HEAD_DIM + c8;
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
            const int n_idx = kv_pos - swa_len;
            const size_t off = ((size_t)n_idx * DF_KV_HEADS + kv_h) * DF_HEAD_DIM + c8;
            const float4 v0 = *reinterpret_cast<const float4*>(noise + off);
            const float4 v1 = *reinterpret_cast<const float4*>(noise + off + 4);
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
    float* __restrict__ part_o,   // [n_splits, M, 32, 128]
    float2* __restrict__ part_ml, // [n_splits, M, 32]
    int swa_len,
    int M,
    int kv_per_split
) {
    const int kv_h     = blockIdx.x; // 0..7
    const int split_id = blockIdx.y; // 0..n_splits-1

    const int tid = threadIdx.x; // 0..63
    const int wave = tid >> 5;   // 0 -> packed_q 0..15, 1 -> packed_q 16..31
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_hi = lane >> 4;

    const int total_q = DF_GQA_RATIO * M; // <= 32
    const int total_kv = swa_len + M;
    const int kv_begin = SPLIT_K ? (split_id * kv_per_split) : 0;
    const int kv_end   = SPLIT_K ? min(total_kv, kv_begin + kv_per_split) : total_kv;

    // Total LDS: 32*136*2 (8,704 B) + 2*16*40*2 (2,560 B) = 11,264 B (~11 KB -> 5 WGs/WGP!)
    __shared__ alignas(16) _Float16 s_kv[32][136];
    __shared__ alignas(16) _Float16 s_probs[2][16][40];

    // 1. Load packed Q[0..total_q-1] FP32 -> FP16 via s_kv
    #pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
        const int idx = iter * 64 + tid; // 0..1023
        const int pq = idx >> 5;         // 0..31
        const int d4 = (idx & 31) * 4;   // 0..124 step 4
        _Float16* dst = &s_kv[pq][d4];
        if (pq < total_q) {
            const int tok = pq >> 2;
            const int qh  = kv_h * DF_GQA_RATIO + (pq & 3);
            const float4 qv = *reinterpret_cast<const float4*>(&q_rot[((size_t)tok * DF_Q_HEADS + qh) * DF_HEAD_DIM + d4]);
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
    for (int dt = 0; dt < 8; ++dt) {
        O_reg[dt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
    float m_i[8], l_i[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_i[j] = NEG_MASK_SCORE;
        l_i[j] = 0.0f;
    }

    for (int kv_start = kv_begin; kv_start < kv_end; kv_start += 32) {
        load_dflash_kv_tile_128<KV_F16>(k_ring, k_noise, kv_h, swa_len, kv_start, kv_end, s_kv);
        __syncthreads();

        // Full Q @ K^T in-wave (zero cross-wave sync needed!)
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
            for (int dt = 0; dt < 8; ++dt) {
                O_reg[dt][j] *= alpha;
            }
        }
        __syncthreads();

        load_dflash_kv_tile_128<KV_F16>(v_ring, v_noise, kv_h, swa_len, kv_start, kv_end, s_kv);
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
                const size_t q_slot = ((size_t)split_id * M + tok) * DF_Q_HEADS + qh;
                if (lane16 == 0) {
                    part_ml[q_slot] = make_float2(m_i[j], l_i[j]);
                }
                const size_t o_base = q_slot * DF_HEAD_DIM;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    part_o[o_base + dt * 16 + lane16] = O_reg[dt][j];
                }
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
                const size_t out_base = ((size_t)tok * DF_Q_HEADS + qh) * DF_HEAD_DIM;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    attn_out[out_base + dt * 16 + lane16] = O_reg[dt][j] * inv_l;
                }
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
    const int qh  = blockIdx.x; // 0..31
    const int tok = blockIdx.y; // 0..M-1
    const int d   = threadIdx.x; // 0..127

    const size_t stride_ml = (size_t)M * DF_Q_HEADS;
    const size_t base_ml   = (size_t)tok * DF_Q_HEADS + qh;

    float m_global = NEG_MASK_SCORE;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = part_ml[(size_t)s * stride_ml + base_ml];
        if (ml.y > 0.0f) {
            m_global = fmaxf(m_global, ml.x);
        }
    }

    float l_global = 0.0f;
    float acc = 0.0f;
    if (m_global > NEG_MASK_THRESH) {
        for (int s = 0; s < n_splits; ++s) {
            const size_t slot = (size_t)s * stride_ml + base_ml;
            const float2 ml = part_ml[slot];
            if (ml.y > 0.0f) {
                const float w = expf(ml.x - m_global);
                l_global = fmaf(w, ml.y, l_global);
                acc = fmaf(w, part_o[slot * DF_HEAD_DIM + d], acc);
            }
        }
    }

    attn_out[base_ml * DF_HEAD_DIM + d] = acc / fmaxf(l_global, 1e-12f);
}

// ============================================================================
// 5. DFlash2 Rank-256 Selector Transition Scoring on GPU
//    grid(n_draft), block(256)
// ============================================================================

__global__ __launch_bounds__(256)
void k_dflash_selector_transitions(
    const float* __restrict__ gate,
    const uint32_t* __restrict__ top16_ids,
    const float* __restrict__ top16_vals,
    const block_q8_0* __restrict__ pred_q8,
    const block_q8_0* __restrict__ succ_q8,
    uint32_t anchor_token,
    float* __restrict__ transitions_out,
    int vocab_size,
    int gate_has_row0
) {
    const int pos_idx = blockIdx.x; // 0..n_draft-1 (corresponds to draft pos = pos_idx + 1)
    const int tid = threadIdx.x;    // 0..255
    const int wave = tid >> 5;      // 0..7
    const int lane = tid & 31;

    // Padded stride 257 eliminates bank conflicts during 16x16 dot products!
    // Total LDS: 2 * 16 * 257 * 4 + 256 * 4 + 32 * 4 = 34,048 bytes (~33.25 KB)
    __shared__ float s_succ[SEL_TOPK][SEL_RANK + 1];
    __shared__ float s_pred[SEL_TOPK][SEL_RANK + 1];
    __shared__ float s_gate[SEL_RANK];
    __shared__ float s_unary[SEL_TOPK];
    __shared__ float s_row0[SEL_TOPK];

    const int gate_row = gate_has_row0 ? (pos_idx + 1) : pos_idx;
    s_gate[tid] = gate[(size_t)gate_row * SEL_RANK + tid];
    if (tid < SEL_TOPK) {
        s_unary[tid] = top16_vals[(size_t)pos_idx * SEL_TOPK + tid];
    }
    __syncthreads();

    const uint32_t max_id = static_cast<uint32_t>(vocab_size - 1);

    // 1. Dequantize 16 successor rows (8 waves x 2 rows/wave)
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int v = wave * 2 + sub;
        const uint32_t raw_id = top16_ids[(size_t)pos_idx * SEL_TOPK + v];
        const uint32_t sid = (raw_id < max_id) ? raw_id : max_id;
        const block_q8_0* row = succ_q8 + (size_t)sid * SEL_BLOCKS;
        #pragma unroll
        for (int b = 0; b < SEL_BLOCKS; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            s_succ[v][b * 32 + lane] = static_cast<float>(row[b].qs[lane]) * d;
        }
    }

    // 2. Dequantize predecessor rows and multiply by s_gate
    if (pos_idx == 0) {
        if (wave == 0) {
            const uint32_t pid = (anchor_token < max_id) ? anchor_token : max_id;
            const block_q8_0* row = pred_q8 + (size_t)pid * SEL_BLOCKS;
            #pragma unroll
            for (int b = 0; b < SEL_BLOCKS; ++b) {
                const float d = fp16_to_fp32(row[b].d);
                const int r = b * 32 + lane;
                s_pred[0][r] = (static_cast<float>(row[b].qs[lane]) * d) * s_gate[r];
            }
        }
    } else {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int u = wave * 2 + sub;
            const uint32_t raw_id = top16_ids[(size_t)(pos_idx - 1) * SEL_TOPK + u];
            const uint32_t pid = (raw_id < max_id) ? raw_id : max_id;
            const block_q8_0* row = pred_q8 + (size_t)pid * SEL_BLOCKS;
            #pragma unroll
            for (int b = 0; b < SEL_BLOCKS; ++b) {
                const float d = fp16_to_fp32(row[b].d);
                const int r = b * 32 + lane;
                s_pred[u][r] = (static_cast<float>(row[b].qs[lane]) * d) * s_gate[r];
            }
        }
    }
    __syncthreads();

    // 3. Compute 16 x 16 transitions
    const int u = tid >> 4; // 0..15
    const int v = tid & 15; // 0..15
    float* out_pos = transitions_out + (size_t)pos_idx * (SEL_TOPK * SEL_TOPK);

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

} // namespace

// ============================================================================
// Extern "C" API Implementation
// ============================================================================

extern "C" {

size_t qwen38_dflash_swa_workspace_bytes(int max_m, int n_head, int head_dim) {
    if (max_m <= 0 || n_head <= 0 || head_dim <= 0) return 0;
    const size_t o_bytes  = align_up_256(static_cast<size_t>(DF_MAX_SPLITS) * max_m * n_head * head_dim * sizeof(float));
    const size_t ml_bytes = align_up_256(static_cast<size_t>(DF_MAX_SPLITS) * max_m * n_head * sizeof(float2));
    return o_bytes + ml_bytes;
}

int qwen38_capture_feature(
    const float* hidden,
    float* features,
    int M,
    int hidden_dim,
    int n_capture_layers,
    int feat_slot,
    qwen38_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || hidden_dim <= 0 || n_capture_layers <= 0 || feat_slot < 0 || feat_slot >= n_capture_layers || !hidden || !features) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if ((hidden_dim & 3) == 0) {
        const int hidden_dim4 = hidden_dim >> 2;
        const size_t total = (size_t)M * hidden_dim4;
        const int grid = static_cast<int>((total + 255) / 256);
        hipLaunchKernelGGL(
            k_capture_feature_vec4,
            dim3(grid), dim3(256), 0, s,
            reinterpret_cast<const float4*>(hidden),
            reinterpret_cast<float4*>(features),
            M, hidden_dim4, n_capture_layers, feat_slot
        );
    } else {
        const size_t total = (size_t)M * hidden_dim;
        const int grid = static_cast<int>((total + 255) / 256);
        hipLaunchKernelGGL(
            k_capture_feature_scalar,
            dim3(grid), dim3(256), 0, s,
            hidden, features, M, hidden_dim, n_capture_layers, feat_slot
        );
    }
    return static_cast<int>(hipGetLastError());
}

int qwen38_compact_features(
    const float* features,
    const int32_t* accepted_nodes,
    float* inject_features,
    int L,
    int feat_dim,
    qwen38_stream_t stream
) {
    if (L == 0) return 0;
    if (L < 0 || L > QWEN38_MAX_TREE_NODES || feat_dim <= 0 || !features || !accepted_nodes || !inject_features) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if ((feat_dim & 3) == 0) {
        const int feat_dim4 = feat_dim >> 2;
        hipLaunchKernelGGL(
            k_compact_features_vec4,
            dim3((feat_dim4 + 255) / 256, L), dim3(256), 0, s,
            reinterpret_cast<const float4*>(features),
            accepted_nodes,
            reinterpret_cast<float4*>(inject_features),
            feat_dim4
        );
    } else {
        hipLaunchKernelGGL(
            k_compact_features_scalar,
            dim3((feat_dim + 255) / 256, L), dim3(256), 0, s,
            features, accepted_nodes, inject_features, feat_dim
        );
    }
    return static_cast<int>(hipGetLastError());
}

int qwen38_dflash_conv2(
    const float* x,
    const float* dynamic,
    const float* base,
    const float* residual,
    float* out,
    int hidden_size,
    int group_size,
    int block_size,
    int n_tokens,
    int side,
    qwen38_stream_t stream
) {
    if (n_tokens == 0) return 0;
    if (n_tokens < 0 || hidden_size <= 0 || group_size <= 0 || block_size <= 0 || (side != 0 && side != 1) || (hidden_size % group_size) != 0 || !x || !dynamic || !base || !out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int n_groups = hidden_size / group_size;
    if ((hidden_size & 3) == 0 && (group_size & 3) == 0) {
        const int hidden_dim4 = hidden_size >> 2;
        const int group_size4 = group_size >> 2;
        const int total = n_tokens * hidden_dim4;
        hipLaunchKernelGGL(
            k_dflash_conv2_vec4,
            dim3((total + 255) / 256), dim3(256), 0, s,
            reinterpret_cast<const float4*>(x),
            dynamic,
            reinterpret_cast<const float4*>(base),
            reinterpret_cast<const float4*>(residual),
            reinterpret_cast<float4*>(out),
            hidden_dim4, group_size4, n_groups, block_size, n_tokens, side
        );
    } else {
        const int total = n_tokens * hidden_size;
        hipLaunchKernelGGL(
            k_dflash_conv2_scalar,
            dim3((total + 255) / 256), dim3(256), 0, s,
            x, dynamic, base, residual, out,
            hidden_size, group_size, n_groups, block_size, n_tokens, side
        );
    }
    return static_cast<int>(hipGetLastError());
}

int qwen38_dflash_qk_rope_and_cache(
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
    float eps,
    qwen38_stream_t stream
) {
    if (n_tokens == 0) return 0;
    const bool has_q = (q_in != nullptr);
    const bool has_ring = (k_ring != nullptr || v_ring != nullptr);
    if (n_tokens < 0 || !k_in || !k_norm_w) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (has_q && (!q_out || !q_norm_w)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (has_ring && (!k_ring || !v_ring || !v_in || ring_cap <= 0 || ring_write_pos < 0)) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    // If only writing to ring buffer and n_tokens > ring_cap, skip tokens that would be overwritten.
    int t_start = 0;
    if (!has_q && k_out == nullptr && has_ring && n_tokens > ring_cap) {
        t_start = n_tokens - ring_cap;
    }
    const int n_active = n_tokens - t_start;
    const int grid_h = has_q ? (DF_Q_HEADS + DF_KV_HEADS) : DF_KV_HEADS;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    if (kv_is_f16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_dflash_qk_rope_and_cache<true>),
            dim3(n_active, grid_h), dim3(DF_HEAD_DIM), 0, s,
            q_in, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
            q_out, k_out, k_ring, v_ring,
            t_start, n_active, base_pos, ring_write_pos, ring_cap, eps, has_q
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_dflash_qk_rope_and_cache<false>),
            dim3(n_active, grid_h), dim3(DF_HEAD_DIM), 0, s,
            q_in, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
            q_out, k_out, k_ring, v_ring,
            t_start, n_active, base_pos, ring_write_pos, ring_cap, eps, has_q
        );
    }
    return static_cast<int>(hipGetLastError());
}

int qwen38_dflash_swa_attn(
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
    qwen38_stream_t stream
) {
    if (M <= 0 || M > DF_MAX_M || swa_len < 0 || swa_len > QWEN38_DFLASH_SWA_WINDOW || !q_rot || !k_noise || !v_noise || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (swa_len > 0 && (!k_ring || !v_ring)) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int total_kv = swa_len + M;
    int n_splits = 1;
    const size_t req_ws = qwen38_dflash_swa_workspace_bytes(M, DF_Q_HEADS, DF_HEAD_DIM);
    if (workspace != nullptr && workspace_bytes >= req_ws && total_kv > 128) {
        n_splits = min(DF_MAX_SPLITS, max(1, (total_kv + 127) / 128));
    }

    if (n_splits <= 1) {
        if (kv_is_f16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_dflash_swa_attn_wmma<true, false>),
                dim3(DF_KV_HEADS, 1), dim3(64), 0, s,
                q_rot, k_ring, v_ring, k_noise, v_noise, attn_out, nullptr, nullptr,
                swa_len, M, total_kv
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_dflash_swa_attn_wmma<false, false>),
                dim3(DF_KV_HEADS, 1), dim3(64), 0, s,
                q_rot, k_ring, v_ring, k_noise, v_noise, attn_out, nullptr, nullptr,
                swa_len, M, total_kv
            );
        }
        return static_cast<int>(hipGetLastError());
    }

    const int kv_per_split = (((total_kv + n_splits - 1) / n_splits) + 31) & ~31;
    const int actual_splits = (total_kv + kv_per_split - 1) / kv_per_split;
    const size_t part_o_bytes = align_up_256(static_cast<size_t>(actual_splits) * M * DF_Q_HEADS * DF_HEAD_DIM * sizeof(float));
    float* part_o = static_cast<float*>(workspace);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace) + part_o_bytes);

    if (kv_is_f16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_dflash_swa_attn_wmma<true, true>),
            dim3(DF_KV_HEADS, actual_splits), dim3(64), 0, s,
            q_rot, k_ring, v_ring, k_noise, v_noise, nullptr, part_o, part_ml,
            swa_len, M, kv_per_split
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_dflash_swa_attn_wmma<false, true>),
            dim3(DF_KV_HEADS, actual_splits), dim3(64), 0, s,
            q_rot, k_ring, v_ring, k_noise, v_noise, nullptr, part_o, part_ml,
            swa_len, M, kv_per_split
        );
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(
        k_dflash_swa_splitk_reduce,
        dim3(DF_Q_HEADS, M), dim3(DF_HEAD_DIM), 0, s,
        part_o, part_ml, attn_out, M, actual_splits
    );
    return static_cast<int>(hipGetLastError());
}

int qwen38_dflash_selector_transitions(
    const float* gate,
    const uint32_t* top16_ids,
    const float* top16_vals,
    const void* selector_pred_q8_0,
    const void* selector_succ_q8_0,
    uint32_t anchor_token,
    float* transitions_out,
    int n_draft,
    int vocab_size,
    int gate_has_row0,
    qwen38_stream_t stream
) {
    if (n_draft == 0) return 0;
    if (n_draft < 0 || vocab_size <= 0 || !gate || !top16_ids || !top16_vals || !selector_pred_q8_0 || !selector_succ_q8_0 || !transitions_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        k_dflash_selector_transitions,
        dim3(n_draft), dim3(256), 0, s,
        gate, top16_ids, top16_vals,
        static_cast<const block_q8_0*>(selector_pred_q8_0),
        static_cast<const block_q8_0*>(selector_succ_q8_0),
        anchor_token, transitions_out, vocab_size, gate_has_row0
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
