#include "qwen38_ops.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int WAVE_SIZE = 32;
constexpr float NEG_MASK_SCORE = -1e30f;
constexpr float NEG_MASK_THRESH = -1e29f;

constexpr int DN_V_HEADS = 48;
constexpr int DN_K_HEADS = 16;
constexpr int DN_HEAD_DIM = 128;
constexpr int DN_QKV_DIM = 10240;
constexpr int DN_VAL_DIM = 6144;
constexpr float DN_INV_SQRT_D = 0.08838834764831845f; // 1 / sqrt(128)

constexpr int FA_Q_HEADS = 24;
constexpr int FA_KV_HEADS = 4;
constexpr int FA_GQA_RATIO = 6;
constexpr int FA_HEAD_DIM = 256;
constexpr float FA_SCALE = 0.0625f; // 1 / sqrt(256)
constexpr float FA_LOG2E = 1.4426950408889634074f;
constexpr float FA_SCALE_LOG2E = FA_SCALE * FA_LOG2E;
constexpr int FA_MAX_SPLITS = 64;

using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));
using Half4  = _Float16 __attribute__((ext_vector_type(4)));
using Half2  = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

__device__ __forceinline__ uint16_t fp32_to_fp16(float f) {
    union { _Float16 f; uint16_t u; } u = { static_cast<_Float16>(f) };
    return u.u;
}

__device__ __forceinline__ _Float16 bits_to_f16(uint16_t bits) {
    union { uint16_t u; _Float16 f; } u = { bits };
    return u.f;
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

// 8-lane reduction across k_sub = lane >> 2 (lanes sharing v_sub = lane & 3).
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

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// ============================================================================
// 1. DeltaNet Conv1D + SiLU Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void k_deltanet_conv1d_prefill_small(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    int conv_dim,
    int T
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const float4 w = *reinterpret_cast<const float4*>(&conv_w[(size_t)c * 4]);
    float h0 = conv_hist[(size_t)0 * conv_dim + c];
    float h1 = conv_hist[(size_t)1 * conv_dim + c];
    float h2 = conv_hist[(size_t)2 * conv_dim + c];

    for (int t = 0; t < T; ++t) {
        const float x = qkv_mixed[(size_t)t * conv_dim + c];
        float acc = h0 * w.x;
        acc = fmaf(h1, w.y, acc);
        acc = fmaf(h2, w.z, acc);
        acc = fmaf(x,  w.w, acc);
        conv_out[(size_t)t * conv_dim + c] = silu_f32(acc);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    conv_hist[(size_t)0 * conv_dim + c] = h0;
    conv_hist[(size_t)1 * conv_dim + c] = h1;
    conv_hist[(size_t)2 * conv_dim + c] = h2;
}

constexpr int CONV_PREFILL_TB = 64;

__global__ __launch_bounds__(256)
void k_deltanet_conv1d_prefill_tiled(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    int conv_dim,
    int T
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const int t0 = blockIdx.y * CONV_PREFILL_TB;
    const int t_end = min(T, t0 + CONV_PREFILL_TB);
    if (t0 >= t_end) return;

    const float4 w = *reinterpret_cast<const float4*>(&conv_w[(size_t)c * 4]);
    float h0 = (t0 >= 3) ? qkv_mixed[(size_t)(t0 - 3) * conv_dim + c] : conv_hist[(size_t)(t0 + 0) * conv_dim + c];
    float h1 = (t0 >= 2) ? qkv_mixed[(size_t)(t0 - 2) * conv_dim + c] : conv_hist[(size_t)(t0 + 1) * conv_dim + c];
    float h2 = (t0 >= 1) ? qkv_mixed[(size_t)(t0 - 1) * conv_dim + c] : conv_hist[(size_t)(t0 + 2) * conv_dim + c];

    for (int t = t0; t < t_end; ++t) {
        const float x = qkv_mixed[(size_t)t * conv_dim + c];
        float acc = h0 * w.x;
        acc = fmaf(h1, w.y, acc);
        acc = fmaf(h2, w.z, acc);
        acc = fmaf(x,  w.w, acc);
        conv_out[(size_t)t * conv_dim + c] = silu_f32(acc);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

__global__ __launch_bounds__(256)
void k_deltanet_conv1d_update_hist_prefill(
    const float* __restrict__ qkv_mixed,
    float* __restrict__ conv_hist,
    int conv_dim,
    int T
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    float nh0, nh1, nh2;
    if (T >= 3) {
        nh0 = qkv_mixed[(size_t)(T - 3) * conv_dim + c];
        nh1 = qkv_mixed[(size_t)(T - 2) * conv_dim + c];
        nh2 = qkv_mixed[(size_t)(T - 1) * conv_dim + c];
    } else if (T == 2) {
        nh0 = conv_hist[(size_t)2 * conv_dim + c];
        nh1 = qkv_mixed[(size_t)0 * conv_dim + c];
        nh2 = qkv_mixed[(size_t)1 * conv_dim + c];
    } else {
        nh0 = conv_hist[(size_t)1 * conv_dim + c];
        nh1 = conv_hist[(size_t)2 * conv_dim + c];
        nh2 = qkv_mixed[(size_t)0 * conv_dim + c];
    }
    conv_hist[(size_t)0 * conv_dim + c] = nh0;
    conv_hist[(size_t)1 * conv_dim + c] = nh1;
    conv_hist[(size_t)2 * conv_dim + c] = nh2;
}

__global__ __launch_bounds__(64)
void k_deltanet_conv1d_tree(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const int32_t* __restrict__ parent,
    float* __restrict__ conv_out,
    int conv_dim,
    int M
) {
    __shared__ int32_t s_p1[QWEN38_MAX_TREE_NODES];
    __shared__ int32_t s_p2[QWEN38_MAX_TREE_NODES];
    __shared__ int32_t s_p3[QWEN38_MAX_TREE_NODES];

    if ((int)threadIdx.x < M) {
        const int i = threadIdx.x;
        const int p1 = (i == 0 || parent == nullptr) ? -1 : parent[i];
        const int p2 = (p1 <= 0) ? -1 : parent[p1];
        const int p3 = (p2 <= 0) ? -1 : parent[p2];
        s_p1[i] = p1;
        s_p2[i] = p2;
        s_p3[i] = p3;
    }
    __syncthreads();

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const float4 w = *reinterpret_cast<const float4*>(&conv_w[(size_t)c * 4]);
    const float h0 = conv_hist[(size_t)0 * conv_dim + c];
    const float h1 = conv_hist[(size_t)1 * conv_dim + c];
    const float h2 = conv_hist[(size_t)2 * conv_dim + c];

    for (int i = 0; i < M; ++i) {
        const int p1 = s_p1[i];
        const int p2 = s_p2[i];
        const int p3 = s_p3[i];
        float t0, t1, t2;
        if (p1 < 0) {
            t0 = h0;
            t1 = h1;
            t2 = h2;
        } else if (p2 < 0) {
            t0 = h1;
            t1 = h2;
            t2 = qkv_mixed[(size_t)p1 * conv_dim + c];
        } else if (p3 < 0) {
            t0 = h2;
            t1 = qkv_mixed[(size_t)p2 * conv_dim + c];
            t2 = qkv_mixed[(size_t)p1 * conv_dim + c];
        } else {
            t0 = qkv_mixed[(size_t)p3 * conv_dim + c];
            t1 = qkv_mixed[(size_t)p2 * conv_dim + c];
            t2 = qkv_mixed[(size_t)p1 * conv_dim + c];
        }
        const float x = qkv_mixed[(size_t)i * conv_dim + c];
        float acc = t0 * w.x;
        acc = fmaf(t1, w.y, acc);
        acc = fmaf(t2, w.z, acc);
        acc = fmaf(x,  w.w, acc);
        conv_out[(size_t)i * conv_dim + c] = silu_f32(acc);
    }
}

__global__ __launch_bounds__(256)
void k_deltanet_conv1d_commit_batched(
    float* __restrict__ conv_hist_all,
    const float* __restrict__ qkv_mixed_all,
    const int32_t* __restrict__ accepted_nodes,
    int conv_dim,
    size_t hist_layer_stride,
    size_t qkv_layer_stride,
    int L
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int layer = blockIdx.y;
    if (c >= conv_dim) return;

    float* hist = conv_hist_all + (size_t)layer * hist_layer_stride;
    const float* qkv = qkv_mixed_all + (size_t)layer * qkv_layer_stride;

    float nh0, nh1, nh2;
    if (L >= 3) {
        const int a0 = accepted_nodes[L - 3];
        const int a1 = accepted_nodes[L - 2];
        const int a2 = accepted_nodes[L - 1];
        nh0 = qkv[(size_t)a0 * conv_dim + c];
        nh1 = qkv[(size_t)a1 * conv_dim + c];
        nh2 = qkv[(size_t)a2 * conv_dim + c];
    } else if (L == 2) {
        const int a0 = accepted_nodes[0];
        const int a1 = accepted_nodes[1];
        nh0 = hist[(size_t)2 * conv_dim + c];
        nh1 = qkv[(size_t)a0 * conv_dim + c];
        nh2 = qkv[(size_t)a1 * conv_dim + c];
    } else {
        const int a0 = accepted_nodes[0];
        nh0 = hist[(size_t)1 * conv_dim + c];
        nh1 = hist[(size_t)2 * conv_dim + c];
        nh2 = qkv[(size_t)a0 * conv_dim + c];
    }

    hist[(size_t)0 * conv_dim + c] = nh0;
    hist[(size_t)1 * conv_dim + c] = nh1;
    hist[(size_t)2 * conv_dim + c] = nh2;
}

// ============================================================================
// 2. Column-Parallel Register-Held Gated DeltaNet Kernels
// ============================================================================

// Coalesced 128-thread load of S[vh, 0..127, col_block..col_block+15] into register s[16].
// Layout per wave (4 waves = 16 cols):
//   col = col_block + wave*4 + (lane & 3)
//   k_sub = lane >> 2 (0..7) -> owns 16 K-rows: r = k_sub*16 + i (i = 0..15)
__device__ __forceinline__ void load_state_tile_coalesced(
    const float* __restrict__ state_vh, // [128, 128]
    int col_block,
    float s_stage[128][17],
    float s_reg[16]
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;

    // 128 threads x 4 float4s = 2048 floats (100% coalesced 64B bursts per row)
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int idx4 = iter * 128 + tid;
        const int r = idx4 >> 2;
        const int c4 = (idx4 & 3) * 4;
        const float4 v = *reinterpret_cast<const float4*>(&state_vh[(size_t)r * 128 + col_block + c4]);
        s_stage[r][c4 + 0] = v.x;
        s_stage[r][c4 + 1] = v.y;
        s_stage[r][c4 + 2] = v.z;
        s_stage[r][c4 + 3] = v.w;
    }
    __syncthreads();

    const int local_col = wave * 4 + v_sub;
    const int r_base = k_sub * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_reg[i] = s_stage[r_base + i][local_col];
    }
    __syncthreads();
}

__device__ __forceinline__ void store_state_tile_coalesced(
    float* __restrict__ state_vh, // [128, 128]
    int col_block,
    float s_stage[128][17],
    const float s_reg[16]
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;

    const int local_col = wave * 4 + v_sub;
    const int r_base = k_sub * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_stage[r_base + i][local_col] = s_reg[i];
    }
    __syncthreads();

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int idx4 = iter * 128 + tid;
        const int r = idx4 >> 2;
        const int c4 = (idx4 & 3) * 4;
        float4 v;
        v.x = s_stage[r][c4 + 0];
        v.y = s_stage[r][c4 + 1];
        v.z = s_stage[r][c4 + 2];
        v.w = s_stage[r][c4 + 3];
        *reinterpret_cast<float4*>(&state_vh[(size_t)r * 128 + col_block + c4]) = v;
    }
}

// Prefill: grid(48, 8), block(128) = 1,536 waves, batches 8 tokens into LDS per barrier!
__global__ __launch_bounds__(128, 4)
void k_deltanet_prefill_core(
    const float* __restrict__ conv_out,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ state,
    float* __restrict__ o_out, // [T, 6144] unnormalized output -> normalized in-place by epilogue
    int T,
    float eps
) {
    const int vh = blockIdx.x;
    const int kh = vh % DN_K_HEADS; // CRITICAL Qwen3.8 invariant: kh = vh % 16!
    const int col_block = blockIdx.y * 16;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;
    const int col = col_block + wave * 4 + v_sub;

    // Union staging buffer (8.7 KB) with 8-token Q/K batch buffer (8.2 KB) -> total ~9.3 KB LDS!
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

    float* state_vh = state + (size_t)vh * (DN_HEAD_DIM * DN_HEAD_DIM);
    float s[16];
    load_state_tile_coalesced(state_vh, col_block, smem.stage, s);

    const float dt_b = ssm_dt_bias[vh];
    const float a_val = ssm_a[vh];
    const float eps_sq = eps * eps;

    for (int t_base = 0; t_base < T; t_base += 8) {
        const int n_cur = min(8, T - t_base);

        // Each of the 4 waves normalizes up to 2 tokens (b = wave, b = wave + 4) in parallel
        // with zero cross-wave synchronization!
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b = pass * 4 + wave;
            if (b < n_cur) {
                const int t = t_base + b;
                const float* qkv_t = conv_out + (size_t)t * DN_QKV_DIM;
                const float4 q4 = *reinterpret_cast<const float4*>(&qkv_t[kh * 128 + lane * 4]);
                const float4 k4 = *reinterpret_cast<const float4*>(&qkv_t[2048 + kh * 128 + lane * 4]);

                float q_sq = fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
                float k_sq = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
                q_sq = wave32_sum(q_sq);
                k_sq = wave32_sum(k_sq);

                const float q_scale = rsqrtf(fmaxf(q_sq, eps_sq)) * DN_INV_SQRT_D;
                const float k_scale = rsqrtf(fmaxf(k_sq, eps_sq));

                float4 qn = { q4.x * q_scale, q4.y * q_scale, q4.z * q_scale, q4.w * q_scale };
                float4 kn = { k4.x * k_scale, k4.y * k_scale, k4.z * k_scale, k4.w * k_scale };
                *reinterpret_cast<float4*>(&smem.qk.q[b][lane * 4]) = qn;
                *reinterpret_cast<float4*>(&smem.qk.k[b][lane * 4]) = kn;

                if (lane < 16) {
                    s_v[b][lane] = qkv_t[4096 + vh * 128 + col_block + lane];
                }
                if (lane == 0) {
                    const float a_in = alpha_raw[(size_t)t * DN_V_HEADS + vh] + dt_b;
                    const float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
                    s_decay[b] = expf(a_val * sp);
                    s_beta[b] = sigmoid_f32(beta_raw[(size_t)t * DN_V_HEADS + vh]);
                }
            }
        }
        __syncthreads();

        // Pure register recurrence for all n_cur tokens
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
                o_out[(size_t)(t_base + b) * DN_VAL_DIM + vh * DN_HEAD_DIM + col] = o_acc;
            }
        }
        __syncthreads();
    }

    store_state_tile_coalesced(state_vh, col_block, smem.stage, s);
}

// In-place SSM RMSNorm + SiLU(z_gate) epilogue: 1 Wave32 per (t, vh), 4 floats/lane, ZERO LDS!
__global__ __launch_bounds__(128)
void k_deltanet_ssm_norm_gate_inplace(
    float* __restrict__ core_io, // [T, 6144] in-place: reads o, writes (norm(o) * w) * SiLU(z)
    const float* __restrict__ z_gate,
    const float* __restrict__ ssm_norm_w,
    int T,
    float eps
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vh = blockIdx.x;
    const int t = blockIdx.y * 4 + wave;
    if (vh >= DN_V_HEADS || t >= T) return;

    const size_t base = (size_t)t * DN_VAL_DIM + (size_t)vh * DN_HEAD_DIM + (size_t)lane * 4;
    const float4 o4 = *reinterpret_cast<const float4*>(&core_io[base]);
    const float4 w4 = *reinterpret_cast<const float4*>(&ssm_norm_w[lane * 4]);
    const float4 z4 = *reinterpret_cast<const float4*>(&z_gate[base]);

    float sq = fmaf(o4.x, o4.x, fmaf(o4.y, o4.y, fmaf(o4.z, o4.z, o4.w * o4.w)));
    sq = wave32_sum(sq);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float4 out4;
    out4.x = (o4.x * inv_rms * w4.x) * silu_f32(z4.x);
    out4.y = (o4.y * inv_rms * w4.y) * silu_f32(z4.y);
    out4.z = (o4.z * inv_rms * w4.z) * silu_f32(z4.z);
    out4.w = (o4.w * inv_rms * w4.w) * silu_f32(z4.w);
    *reinterpret_cast<float4*>(&core_io[base]) = out4;
}

// Convert FP32 WMMA C-fragment S_reg (lane_hi=0 holds even rows, lane_hi=1 holds odd rows of col lane16)
// directly into FP16 WMMA B-fragment (all 16 rows of col lane16) via 4 shfl_xor + 8 v_perm_b32 (0 LDS bytes!).
__device__ __forceinline__ Half16 sreg_to_wmma_bfrag(const Float8& s, int lane_hi) {
    uint32_t out_u[8];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        float a0 = s[2 * m];
        float a1 = s[2 * m + 1];
        // Prevent LLVM from pre-converting all 8 S tiles to 32 VGPRs of FP16 or hoisting across barriers
        asm volatile("" : "+v"(a0), "+v"(a1) :: "memory");
        Half2 h_self{static_cast<_Float16>(a0), static_cast<_Float16>(a1)};
        uint32_t u_self;
        __builtin_memcpy(&u_self, &h_self, 4);
        const uint32_t u_other = __shfl_xor(u_self, 16, WAVE_SIZE);
        const uint32_t u_even = lane_hi ? u_other : u_self;
        const uint32_t u_odd  = lane_hi ? u_self  : u_other;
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

// Exact FP32 blocked 4x4 -> 8x8 -> 16x16 inversion of unit lower-triangular (I + A) on 1 Wave32.
// Eliminates catastrophic cancellation of Neumann series on collinear K vectors.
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
        const int g = lane >> 4;
        const int idx = lane & 15;
        const int b = g * 8;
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
    const int hi = lane >> 4;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + hi;
        T16[r][c16] = static_cast<_Float16>((c16 <= r && r < nc) ? A[r][c16] : 0.0f);
    }
}

// Single-wave 48-block Chunk-16 WY/UT WMMA Gated DeltaNet Prefill + Fused ssm_norm + SiLU(z_gate)!
//   grid(48) (kh-grouped 3-way L2/MALL sharing!), block(256) = 8 waves (16 V-cols/wave = all 128 V-cols!)
//   State S[128, 128] held in FP32 registers (Float8 S0..S7 = 64 VGPRs/lane), ZERO LDS for S!
//   Total LDS = 20,808 B (<= 21,845 B), VGPRs <= 240, 0 spills -> 3 WGs/WGP = 60 slots >= 48 blocks (1 wave!).
__global__ __launch_bounds__(256, 3)
void k_deltanet_prefill_chunk16_wmma(
    const float* __restrict__ conv_out,
    const float* __restrict__ z_gate,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_norm_w,
    float* __restrict__ state,
    float* __restrict__ core_out,
    int T,
    float eps
) {
    // kh-grouped scheduling: all 3 V-heads sharing kh = vh % 16 execute concurrently in L2/MALL
    const int kh = blockIdx.x / 3;
    const int vh = kh + (blockIdx.x % 3) * DN_K_HEADS;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_hi = lane >> 4;
    const int v_col = wave * 16 + lane16;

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

    const float norm_w_val = ssm_norm_w[v_col];

    const float* st_in = state + (size_t)vh * (DN_HEAD_DIM * DN_HEAD_DIM);
    const int st_row_off = lane_hi * 128 + v_col;
    Float8 S0, S1, S2, S3, S4, S5, S6, S7;
    #define DN_LOAD_ST(SREG) do { \
        for (int j = 0; j < 8; ++j) (SREG)[j] = st_in[st_row_off + j * 256]; \
        st_in += 2048; \
        __builtin_amdgcn_sched_barrier(0); \
    } while (0)
    DN_LOAD_ST(S0); DN_LOAD_ST(S1); DN_LOAD_ST(S2); DN_LOAD_ST(S3);
    DN_LOAD_ST(S4); DN_LOAD_ST(S5); DN_LOAD_ST(S6); DN_LOAD_ST(S7);
    #undef DN_LOAD_ST

    const float dt_b = ssm_dt_bias[vh];
    const float a_val = ssm_a[vh];
    const float eps_sq = eps * eps;

    for (int t0 = 0; t0 < T; t0 += 16) {
        const int nc = min(16, T - t0);

        // 1. Overlapped load of K (2 tokens/wave), V (2 tokens/wave, float4), alpha/beta + prefix sum
        {
            const int t_loc0 = wave;
            const int t_loc1 = wave + 8;
            const int c_swz0 = ((lane >> 2) ^ (t_loc0 & 7)) * 16 + (lane & 3) * 4;
            const int c_swz1 = ((lane >> 2) ^ (t_loc1 & 7)) * 16 + (lane & 3) * 4;

            float4 k4_0 = {0, 0, 0, 0}, k4_1 = {0, 0, 0, 0};
            float4 v4_0 = {0, 0, 0, 0}, v4_1 = {0, 0, 0, 0};
            if (t_loc0 < nc) {
                const float* qkv0 = conv_out + (size_t)(t0 + t_loc0) * DN_QKV_DIM;
                k4_0 = *reinterpret_cast<const float4*>(&qkv0[2048 + kh * 128 + lane * 4]);
                v4_0 = *reinterpret_cast<const float4*>(&qkv0[4096 + vh * 128 + lane * 4]);
            }
            if (t_loc1 < nc) {
                const float* qkv1 = conv_out + (size_t)(t0 + t_loc1) * DN_QKV_DIM;
                k4_1 = *reinterpret_cast<const float4*>(&qkv1[2048 + kh * 128 + lane * 4]);
                v4_1 = *reinterpret_cast<const float4*>(&qkv1[4096 + vh * 128 + lane * 4]);
            }

            if (wave == 0 && lane < 16) {
                float g = 0.0f, b = 0.0f;
                if (lane < nc) {
                    const int t = t0 + lane;
                    const float ai = alpha_raw[(size_t)t * DN_V_HEADS + vh] + dt_b;
                    const float sp = (ai > 20.0f) ? ai : log1pf(expf(ai));
                    g = a_val * sp;
                    b = sigmoid_f32(beta_raw[(size_t)t * DN_V_HEADS + vh]);
                }
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const float prev = __shfl_up(g, off, WAVE_SIZE);
                    if (lane >= off) g += prev;
                }
                s_G[lane] = g;
                const float eg = expf(g);
                const bool safe_exp = (g > -60.0f && g < 60.0f);
                s_expG[lane] = eg;
                s_invG[lane] = safe_exp ? (1.0f / eg) : 0.0f;
                s_beta[lane] = b;
                s_scale[lane] = b * eg;
                int bad = (lane < nc && !safe_exp) ? 1 : 0;
                bad |= __shfl_xor(bad, 8, WAVE_SIZE);
                bad |= __shfl_xor(bad, 4, WAVE_SIZE);
                bad |= __shfl_xor(bad, 2, WAVE_SIZE);
                bad |= __shfl_xor(bad, 1, WAVE_SIZE);
                if (lane == nc - 1) {
                    s_G_end = g;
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

        // 2. K @ K^T (waves 0..3 x 2 WMMAs)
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

        // 3. Wave 0: reduce K@K^T + exact FP32 blocked inverse T = (I + A)^{-1}
        if (wave == 0) {
            const int fast = s_fast_exp;
            const float invGs = s_invG[lane16];
            const float Gs = s_G[lane16];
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

        // 4. ALL 8 waves: W -> s_QW, U -> u_reg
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

        // 5. V_new = U - W @ S (register-held S0..S7, ZERO LDS for S!)
        {
            Float8 ws = {0, 0, 0, 0, 0, 0, 0, 0};
            #define DN_WS_STEP(KT, SREG) do { \
                ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32( \
                    load_half16_lds(&s_QW[lane16][((KT) ^ (lane16 & 7)) * 16]), \
                    sreg_to_wmma_bfrag(SREG, lane_hi), ws); \
                __builtin_amdgcn_sched_barrier(0); \
            } while (0)
            DN_WS_STEP(0, S0); DN_WS_STEP(1, S1); DN_WS_STEP(2, S2); DN_WS_STEP(3, S3);
            DN_WS_STEP(4, S4); DN_WS_STEP(5, S5); DN_WS_STEP(6, S6); DN_WS_STEP(7, S7);
            #undef DN_WS_STEP
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                u2.post.VnewT[v_col][2 * j + lane_hi] = static_cast<_Float16>(u_reg[j] - ws[j]);
            }
        }
        __syncthreads();

        // 6. Overlapped load & L2-normalize Q -> s_QW
        {
            const int t_loc0 = wave;
            const int t_loc1 = wave + 8;
            const int c_swz0 = ((lane >> 2) ^ (t_loc0 & 7)) * 16 + (lane & 3) * 4;
            const int c_swz1 = ((lane >> 2) ^ (t_loc1 & 7)) * 16 + (lane & 3) * 4;
            float4 q4_0 = {0, 0, 0, 0}, q4_1 = {0, 0, 0, 0};
            if (t_loc0 < nc) q4_0 = *reinterpret_cast<const float4*>(&conv_out[(size_t)(t0 + t_loc0) * DN_QKV_DIM + kh * 128 + lane * 4]);
            if (t_loc1 < nc) q4_1 = *reinterpret_cast<const float4*>(&conv_out[(size_t)(t0 + t_loc1) * DN_QKV_DIM + kh * 128 + lane * 4]);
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

        // 7a. Q @ K^T (8 waves x 1 WMMA) -> u1.part_f16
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

        // 7b. Wave 0 reduces Q@K^T -> Mqk, Wave 1 computes s_scale = exp(G_end - G)
        if (wave == 0) {
            const int fast = s_fast_exp;
            const float invGs = s_invG[lane16];
            const float Gs = s_G[lane16];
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

        // 7c. Q @ S + Mqk @ VnewT + Fused ssm_norm + SiLU(z_gate) -> core_out!
        {
            Float8 qs_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #define DN_QS_STEP(KT, SREG) do { \
                qs_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32( \
                    load_half16_lds(&s_QW[lane16][((KT) ^ (lane16 & 7)) * 16]), \
                    sreg_to_wmma_bfrag(SREG, lane_hi), qs_acc); \
                __builtin_amdgcn_sched_barrier(0); \
            } while (0)
            DN_QS_STEP(0, S0); DN_QS_STEP(1, S1); DN_QS_STEP(2, S2); DN_QS_STEP(3, S3);
            DN_QS_STEP(4, S4); DN_QS_STEP(5, S5); DN_QS_STEP(6, S6); DN_QS_STEP(7, S7);
            #undef DN_QS_STEP

            {
                const Half16 vn0 = load_half16_lds(&u2.post.VnewT[v_col][0]);
                const Half16 mf = load_half16_lds(&u2.post.Mqk[lane16][0]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) qs_acc[j] *= s_expG[2 * j + lane_hi];
                qs_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mf, vn0, qs_acc);
                __builtin_amdgcn_sched_barrier(0);
            }

            // Prefetch all 8 z_gate values in parallel BEFORE the RMSNorm barrier
            if (z_gate != nullptr) {
                float z_reg[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tr = 2 * j + lane_hi;
                    z_reg[j] = (tr < nc) ? z_gate[(size_t)(t0 + tr) * DN_VAL_DIM + vh * DN_HEAD_DIM + v_col] : 0.0f;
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
                        core_out[(size_t)(t0 + tr) * DN_VAL_DIM + vh * DN_HEAD_DIM + v_col] =
                            (qs_acc[j] * inv_rms) * norm_w_val * silu_f32(z_reg[j]);
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tr = 2 * j + lane_hi;
                    if (tr < nc) core_out[(size_t)(t0 + tr) * DN_VAL_DIM + vh * DN_HEAD_DIM + v_col] = qs_acc[j];
                }
            }

            // 8. Update FP32 state S0..S7 = exp(G_end) * S + K_sc^T @ V_new
            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            const Half16 vn = load_half16_lds(&u2.post.VnewT[v_col][0]);
            const float decay_end = s_expG[nc - 1];
            #define DN_UPD_S(SREG, KT) do { \
                (SREG) *= decay_end; \
                (SREG) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_scaled_k_col(s_K, s_scale, KT, lane16), vn, (SREG)); \
                __builtin_amdgcn_sched_barrier(0); \
            } while (0)
            DN_UPD_S(S0, 0); DN_UPD_S(S1, 1); DN_UPD_S(S2, 2); DN_UPD_S(S3, 3);
            DN_UPD_S(S4, 4); DN_UPD_S(S5, 5); DN_UPD_S(S6, 6); DN_UPD_S(S7, 7);
            #undef DN_UPD_S
        }
        __syncthreads();
    }

    float* st_out = state + (size_t)vh * (DN_HEAD_DIM * DN_HEAD_DIM);
    asm volatile("" : "+s"(st_out));
    #define DN_STORE_ST(SREG) do { \
        for (int j = 0; j < 8; ++j) st_out[st_row_off + j * 256] = (SREG)[j]; \
        st_out += 2048; \
        __builtin_amdgcn_sched_barrier(0); \
    } while (0)
    DN_STORE_ST(S0); DN_STORE_ST(S1); DN_STORE_ST(S2); DN_STORE_ST(S3);
    DN_STORE_ST(S4); DN_STORE_ST(S5); DN_STORE_ST(S6); DN_STORE_ST(S7);
    #undef DN_STORE_ST
}

// Heavy-Light DFS opcodes for zero-copy register-held tree verify
constexpr uint16_t DN_OP_STEP     = 0u << 8;
constexpr uint16_t DN_OP_PUSH     = 1u << 8;
constexpr uint16_t DN_OP_LOAD     = 2u << 8;
constexpr uint16_t DN_OP_POP_LOAD = 3u << 8;

static inline int deltanet_tree_max_ckpt(int M) {
    // Tight heavy-light DFS proof: stack depth d requires M >= 2^(d+1) - 1.
    if (M <= 2)  return 0;
    if (M <= 6)  return 1;
    if (M <= 14) return 2;
    if (M <= 30) return 3;
    return 4; // covers up to M = 62
}

// Zero-copy register-held Gated DeltaNet tree verify: grid(48, 8), block(128).
// Dynamic shared memory: max_ckpt * 2048 * sizeof(float) bytes (0..32 KB).
__global__ __launch_bounds__(128, 2)
void k_deltanet_tree_verify_core(
    const float* __restrict__ conv_out,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ state,
    const int32_t* __restrict__ parent,
    float* __restrict__ o_out,
    int M,
    float eps
) {
    extern __shared__ float s_ckpt[]; // [max_ckpt][16][128] -> zero bank conflict per thread!

    const int vh = blockIdx.x;
    const int kh = vh % DN_K_HEADS;
    const int col_block = blockIdx.y * 16;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_sub = lane & 3;
    const int k_sub = lane >> 2;
    const int col = col_block + wave * 4 + v_sub;

    // Static LDS: ~9.4 KB (staging overlaps nothing with s_ckpt; staging only needed at load!)
    // Actually we only need 1024 B for q/k + ops if we load S directly or reuse staging:
    // Reuse a single 8.7 KB union for load_stage and dfs plan + q/k!
    __shared__ union {
        float stage[128][17]; // 8,704 B, used ONLY during initial state load
        struct {
            alignas(16) float q[128];
            alignas(16) float k[128];
            float v[16];
            float decay;
            float beta;
            uint16_t ops[128];
            int n_ops;
            int8_t first_child[32];
            int8_t next_sib[32];
            int8_t sub_size[32];
            int8_t heavy[32];
            int8_t n_child[32];
            int8_t stk_node[32];
            int8_t stk_next[32];
            int8_t stk_started[32];
            int8_t stk_slot[32];
        } run;
    } smem;

    const float* state_vh = state + (size_t)vh * (DN_HEAD_DIM * DN_HEAD_DIM);
    float s[16];
    load_state_tile_coalesced(state_vh, col_block, smem.stage, s);

    // Build Heavy-Light DFS execution tape on thread 0 (M <= 32, takes < 1 us)
    if (tid == 0) {
        for (int i = 0; i < M; ++i) {
            smem.run.first_child[i] = -1;
            smem.run.next_sib[i] = -1;
            smem.run.sub_size[i] = 1;
            smem.run.heavy[i] = -1;
            smem.run.n_child[i] = 0;
        }
        for (int i = M - 1; i >= 1; --i) {
            const int p = (parent != nullptr) ? parent[i] : (i - 1);
            smem.run.sub_size[p] += smem.run.sub_size[i];
            smem.run.n_child[p] += 1;
            smem.run.next_sib[i] = smem.run.first_child[p];
            smem.run.first_child[p] = (int8_t)i;
            const int cur_h = smem.run.heavy[p];
            if (cur_h < 0 || smem.run.sub_size[i] > smem.run.sub_size[cur_h]) {
                smem.run.heavy[p] = (int8_t)i;
            }
        }

        int n_ops = 0;
        int ckpt_top = 0;
        int sp = -1;

        smem.run.ops[n_ops++] = DN_OP_STEP | 0u;
        if (smem.run.n_child[0] > 0) {
            int8_t slot = -1;
            if (smem.run.n_child[0] >= 2) {
                slot = (int8_t)(ckpt_top++);
                smem.run.ops[n_ops++] = DN_OP_PUSH | (uint16_t)slot;
            }
            ++sp;
            smem.run.stk_node[sp] = 0;
            smem.run.stk_next[sp] = smem.run.first_child[0];
            smem.run.stk_started[sp] = 0;
            smem.run.stk_slot[sp] = slot;
        }

        while (sp >= 0) {
            const int u = smem.run.stk_node[sp];
            int c = smem.run.stk_next[sp];
            const int h = smem.run.heavy[u];
            while (c >= 0 && c == h) {
                c = smem.run.next_sib[c];
            }
            if (c >= 0) {
                smem.run.stk_next[sp] = smem.run.next_sib[c];
                if (smem.run.stk_started[sp]) {
                    smem.run.ops[n_ops++] = DN_OP_LOAD | (uint16_t)smem.run.stk_slot[sp];
                }
                smem.run.stk_started[sp] = 1;
                smem.run.ops[n_ops++] = DN_OP_STEP | (uint16_t)c;
                if (smem.run.n_child[c] > 0) {
                    int8_t slot = -1;
                    if (smem.run.n_child[c] >= 2) {
                        slot = (int8_t)(ckpt_top++);
                        smem.run.ops[n_ops++] = DN_OP_PUSH | (uint16_t)slot;
                    }
                    ++sp;
                    smem.run.stk_node[sp] = (int8_t)c;
                    smem.run.stk_next[sp] = smem.run.first_child[c];
                    smem.run.stk_started[sp] = 0;
                    smem.run.stk_slot[sp] = slot;
                }
            } else {
                const int8_t slot = smem.run.stk_slot[sp];
                --sp;
                if (slot >= 0) {
                    smem.run.ops[n_ops++] = DN_OP_POP_LOAD | (uint16_t)slot;
                    --ckpt_top;
                }
                smem.run.ops[n_ops++] = DN_OP_STEP | (uint16_t)h;
                if (smem.run.n_child[h] > 0) {
                    int8_t h_slot = -1;
                    if (smem.run.n_child[h] >= 2) {
                        h_slot = (int8_t)(ckpt_top++);
                        smem.run.ops[n_ops++] = DN_OP_PUSH | (uint16_t)h_slot;
                    }
                    ++sp;
                    smem.run.stk_node[sp] = (int8_t)h;
                    smem.run.stk_next[sp] = smem.run.first_child[h];
                    smem.run.stk_started[sp] = 0;
                    smem.run.stk_slot[sp] = h_slot;
                }
            }
        }
        smem.run.n_ops = n_ops;
    }
    __syncthreads();

    const int n_ops = smem.run.n_ops;
    const float dt_b = ssm_dt_bias[vh];
    const float a_val = ssm_a[vh];
    const float eps_sq = eps * eps;

    for (int op_idx = 0; op_idx < n_ops; ++op_idx) {
        const uint16_t op = smem.run.ops[op_idx];
        const uint16_t kind = op & 0xFF00u;
        const int arg = (int)(op & 0x00FFu);

        if (kind == DN_OP_PUSH) {
            float* dst = s_ckpt + (size_t)arg * 2048 + tid;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst[i * 128] = s[i];
            }
        } else if (kind == DN_OP_LOAD || kind == DN_OP_POP_LOAD) {
            const float* src = s_ckpt + (size_t)arg * 2048 + tid;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                s[i] = src[i * 128];
            }
        } else {
            // DN_OP_STEP: wave 0 normalizes Q, wave 1 normalizes K, wave 2 computes decay/beta, wave 3 loads V
            const int m = arg;
            const float* qkv_m = conv_out + (size_t)m * DN_QKV_DIM;
            if (wave == 0) {
                const float4 q4 = *reinterpret_cast<const float4*>(&qkv_m[kh * 128 + lane * 4]);
                float q_sq = fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
                q_sq = wave32_sum(q_sq);
                const float q_scale = rsqrtf(fmaxf(q_sq, eps_sq)) * DN_INV_SQRT_D;
                float4 qn = { q4.x * q_scale, q4.y * q_scale, q4.z * q_scale, q4.w * q_scale };
                *reinterpret_cast<float4*>(&smem.run.q[lane * 4]) = qn;
            } else if (wave == 1) {
                const float4 k4 = *reinterpret_cast<const float4*>(&qkv_m[2048 + kh * 128 + lane * 4]);
                float k_sq = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
                k_sq = wave32_sum(k_sq);
                const float k_scale = rsqrtf(fmaxf(k_sq, eps_sq));
                float4 kn = { k4.x * k_scale, k4.y * k_scale, k4.z * k_scale, k4.w * k_scale };
                *reinterpret_cast<float4*>(&smem.run.k[lane * 4]) = kn;
            } else if (wave == 2) {
                if (lane == 0) {
                    const float a_in = alpha_raw[(size_t)m * DN_V_HEADS + vh] + dt_b;
                    const float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
                    smem.run.decay = expf(a_val * sp);
                    smem.run.beta = sigmoid_f32(beta_raw[(size_t)m * DN_V_HEADS + vh]);
                }
            } else {
                if (lane < 16) {
                    smem.run.v[lane] = qkv_m[4096 + vh * 128 + col_block + lane];
                }
            }
            __syncthreads();

            const float decay = smem.run.decay;
            const float beta  = smem.run.beta;
            const float v_val = smem.run.v[wave * 4 + v_sub];
            const float4* k_ptr4 = reinterpret_cast<const float4*>(&smem.run.k[k_sub * 16]);
            const float4* q_ptr4 = reinterpret_cast<const float4*>(&smem.run.q[k_sub * 16]);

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
                o_out[(size_t)m * DN_VAL_DIM + vh * DN_HEAD_DIM + col] = o_acc;
            }
            __syncthreads();
        }
    }
    // Writes ZERO states to global memory!
}

// Linear-coalesced 1-head-per-WG batched replay commit across ALL n_layers (48) DeltaNet layers!
// grid(48, n_layers), block(512) = 4 K-groups x 128 V-cols -> 100% contiguous 512B DRAM bursts!
// Only 2,696 B LDS, 0 spills -> ~188 GB/s (< 1.65 ms across all 48 layers @ L=6!).
__global__ __launch_bounds__(512, 2)
void k_deltanet_tree_commit_batched(
    const float* __restrict__ conv_out_all,
    const float* __restrict__ alpha_raw_all,
    const float* __restrict__ beta_raw_all,
    const float* const* __restrict__ ssm_dt_ptrs,
    const float* const* __restrict__ ssm_a_ptrs,
    const float* __restrict__ ssm_dt_single,
    const float* __restrict__ ssm_a_single,
    float* __restrict__ states_all,
    const int32_t* __restrict__ accepted_nodes,
    size_t conv_out_layer_stride,
    size_t ab_layer_stride,
    size_t state_layer_stride,
    int L,
    float eps
) {
    const int vh = blockIdx.x;
    const int kh = vh % DN_K_HEADS;
    const int layer = blockIdx.y;

    const int tid = threadIdx.x; // 0..511
    const int col = tid & 127;   // 0..127 contiguous across V-dim
    const int kg  = tid >> 7;    // 0..3 -> 32 K-rows each
    const int r0  = kg * 32;

    __shared__ alignas(16) float s_k[128];
    __shared__ float s_sk[4][128];
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ int32_t s_nodes[QWEN38_MAX_TREE_NODES];

    if (tid < L) {
        s_nodes[tid] = accepted_nodes[tid];
    }

    float* st = states_all + (size_t)layer * state_layer_stride + (size_t)vh * (DN_HEAD_DIM * DN_HEAD_DIM) + col;
    float s[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s[i] = st[(size_t)(r0 + i) * 128];
    }

    const float* conv_out = conv_out_all + (size_t)layer * conv_out_layer_stride;
    const float* alpha_raw = alpha_raw_all + (size_t)layer * ab_layer_stride;
    const float* beta_raw = beta_raw_all + (size_t)layer * ab_layer_stride;
    const float* dt_ptr = (ssm_dt_ptrs != nullptr) ? ssm_dt_ptrs[layer] : ssm_dt_single;
    const float* a_ptr  = (ssm_a_ptrs  != nullptr) ? ssm_a_ptrs[layer]  : ssm_a_single;

    const float dt_b = dt_ptr[vh];
    const float a_val = a_ptr[vh];
    const float eps_sq = eps * eps;
    __syncthreads();

    for (int step = 0; step < L; ++step) {
        const int m = s_nodes[step];
        const float* qkv_m = conv_out + (size_t)m * DN_QKV_DIM;
        if (tid < 32) {
            const float4 k4 = *reinterpret_cast<const float4*>(&qkv_m[2048 + kh * 128 + tid * 4]);
            const float k_sq = wave32_sum(fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w))));
            const float k_scale = rsqrtf(fmaxf(k_sq, eps_sq));
            *reinterpret_cast<float4*>(&s_k[tid * 4]) = { k4.x * k_scale, k4.y * k_scale, k4.z * k_scale, k4.w * k_scale };
        } else if (tid == 32) {
            const float a_in = alpha_raw[(size_t)m * DN_V_HEADS + vh] + dt_b;
            const float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
            s_decay = expf(a_val * sp);
            s_beta = sigmoid_f32(beta_raw[(size_t)m * DN_V_HEADS + vh]);
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta  = s_beta;
        const float* kp = &s_k[r0];
        // Match k_deltanet_tree_verify_core's exact 8x16 contiguous group FP reduction order:
        //   sk_lo = g_{2*kg}, sk_hi = g_{2*kg+1} -> s_sk[kg] = g_{2*kg} + g_{2*kg+1}
        //   sk_tot = ((g0+g1)+(g2+g3)) + ((g4+g5)+(g6+g7)) -> 0.0 ULP bit-identical to verify_core!
        {
            #pragma clang fp reassociate(off)
            float sk_lo = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                s[i] *= decay;
                sk_lo = fmaf(s[i], kp[i], sk_lo);
            }
            float sk_hi = 0.0f;
            #pragma unroll
            for (int i = 16; i < 32; ++i) {
                s[i] *= decay;
                sk_hi = fmaf(s[i], kp[i], sk_hi);
            }
            s_sk[kg][col] = sk_lo + sk_hi;
        }
        __syncthreads();

        float sk_tot;
        {
            #pragma clang fp reassociate(off)
            sk_tot = (s_sk[0][col] + s_sk[1][col]) + (s_sk[2][col] + s_sk[3][col]);
        }
        const float v_val = qkv_m[4096 + vh * 128 + col];
        const float delta = beta * (v_val - sk_tot);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s[i] = fmaf(kp[i], delta, s[i]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        st[(size_t)(r0 + i) * 128] = s[i];
    }
}

// ============================================================================
// 3. Target Full GQA Attention Prep, KV Commit, Flash Prefill & Flash Tree Decode
// ============================================================================

__device__ __forceinline__ int select_imrope_axis(int pair_idx) {
    // sections = [11, 11, 10, 0], is_imrope = true
    if (pair_idx < 33 && (pair_idx % 3) == 1) return 1;
    if (pair_idx < 30 && (pair_idx % 3) == 2) return 2;
    if (pair_idx < 33 && (pair_idx % 3) == 0) return 0;
    return 3;
}

template <int KV_TYPE>
__global__ __launch_bounds__(256)
void k_attn_prep(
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
    int n_tokens,
    int base_pos,
    float eps
) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y; // 0..23 -> Q+Gate, 24..27 -> K+V
    const int tid = threadIdx.x; // 0..255
    if (tok >= n_tokens) return;

    __shared__ float s_head[FA_HEAD_DIM];
    __shared__ float s_red[8];

    const int lane = tid & 31;
    const int wave = tid >> 5;
    constexpr int half_rot = 32; // n_rot = 64

    if (h < FA_Q_HEADS) {
        const size_t src_base = ((size_t)tok * FA_Q_HEADS + h) * (2 * FA_HEAD_DIM);
        const size_t dst_base = ((size_t)tok * FA_Q_HEADS + h) * FA_HEAD_DIM;
        const float qv = q_full[src_base + tid];
        gate_out[dst_base + tid] = q_full[src_base + FA_HEAD_DIM + tid];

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
            const float p = (pos_4d != nullptr)
                ? static_cast<float>(pos_4d[tok * 4 + sec])
                : ((sec < 3) ? static_cast<float>(base_pos + tok) : 0.0f);
            const float theta = p * powf(1e7f, -(static_cast<float>(2 * tid) * (1.0f / 64.0f)));
            float s, c;
            sincosf(theta, &s, &c);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid] = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();
        q_rot_out[dst_base + tid] = s_head[tid];
    } else {
        const int kv_h = h - FA_Q_HEADS;
        const size_t src_base = ((size_t)tok * FA_KV_HEADS + kv_h) * FA_HEAD_DIM;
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
            const float p = (pos_4d != nullptr)
                ? static_cast<float>(pos_4d[tok * 4 + sec])
                : ((sec < 3) ? static_cast<float>(base_pos + tok) : 0.0f);
            const float theta = p * powf(1e7f, -(static_cast<float>(2 * tid) * (1.0f / 64.0f)));
            float s, c;
            sincosf(theta, &s, &c);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid] = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();

        const int slot = base_pos + tok;
        const float k_val = s_head[tid];
        const float v_val = v_in[src_base + tid];

        if constexpr (KV_TYPE == QWEN38_KV_F16) {
            auto* kc = static_cast<uint16_t*>(k_cache);
            auto* vc = static_cast<uint16_t*>(v_cache);
            const size_t cache_idx = ((size_t)slot * FA_KV_HEADS + kv_h) * FA_HEAD_DIM + tid;
            kc[cache_idx] = fp32_to_fp16(k_val);
            vc[cache_idx] = fp32_to_fp16(v_val);
        } else {
            auto* kc = static_cast<block_q8_0*>(k_cache);
            auto* vc = static_cast<block_q8_0*>(v_cache);
            const size_t blk_idx = ((size_t)slot * FA_KV_HEADS + kv_h) * 8 + wave;
            const float k_amax = wave32_max(fabsf(k_val));
            const float v_amax = wave32_max(fabsf(v_val));
            const float kd = k_amax * (1.0f / 127.0f);
            const float vd = v_amax * (1.0f / 127.0f);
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

// Race-free batched KV tree commit for F16 and Q8_0 across all n_layers (16) in 1 launch!
// grid(4 kv_heads, n_layers), block(256)
template <int KV_TYPE>
__global__ __launch_bounds__(256)
void k_kv_tree_commit_batched(
    void* __restrict__ k_cache_all,
    void* __restrict__ v_cache_all,
    const int32_t* __restrict__ accepted_nodes,
    size_t kv_layer_stride_bytes,
    int base_pos,
    int L
) {
    const int kv_h = blockIdx.x;
    const int layer = blockIdx.y;
    const int tid = threadIdx.x; // 0..255

    __shared__ int32_t s_acc[QWEN38_MAX_TREE_NODES];
    if (tid < L) {
        s_acc[tid] = accepted_nodes[tid];
    }
    __syncthreads();

    uint8_t* k_base = static_cast<uint8_t*>(k_cache_all) + (size_t)layer * kv_layer_stride_bytes;
    uint8_t* v_base = static_cast<uint8_t*>(v_cache_all) + (size_t)layer * kv_layer_stride_bytes;

    if constexpr (KV_TYPE == QWEN38_KV_F16) {
        auto* kc = reinterpret_cast<uint16_t*>(k_base);
        auto* vc = reinterpret_cast<uint16_t*>(v_base);
        // Buffer all L values in registers so even arbitrary (non-monotonic) accepted_nodes is 100% race-free!
        uint16_t kt[QWEN38_MAX_TREE_NODES];
        uint16_t vt[QWEN38_MAX_TREE_NODES];
        for (int k = 0; k < L; ++k) {
            const size_t src = ((size_t)(base_pos + s_acc[k]) * FA_KV_HEADS + kv_h) * FA_HEAD_DIM + tid;
            kt[k] = kc[src];
            vt[k] = vc[src];
        }
        for (int k = 0; k < L; ++k) {
            if (s_acc[k] != k) {
                const size_t dst = ((size_t)(base_pos + k) * FA_KV_HEADS + kv_h) * FA_HEAD_DIM + tid;
                kc[dst] = kt[k];
                vc[dst] = vt[k];
            }
        }
    } else {
        auto* kc = reinterpret_cast<block_q8_0*>(k_base);
        auto* vc = reinterpret_cast<block_q8_0*>(v_base);
        const int wave = tid >> 5; // 0..7 blocks/head
        const int lane = tid & 31;
        int8_t kq[QWEN38_MAX_TREE_NODES];
        int8_t vq[QWEN38_MAX_TREE_NODES];
        uint16_t kd[QWEN38_MAX_TREE_NODES];
        uint16_t vd[QWEN38_MAX_TREE_NODES];
        for (int k = 0; k < L; ++k) {
            const size_t src = ((size_t)(base_pos + s_acc[k]) * FA_KV_HEADS + kv_h) * 8 + wave;
            kq[k] = kc[src].qs[lane];
            vq[k] = vc[src].qs[lane];
            if (lane == 0) {
                kd[k] = kc[src].d;
                vd[k] = vc[src].d;
            }
        }
        for (int k = 0; k < L; ++k) {
            if (s_acc[k] != k) {
                const size_t dst = ((size_t)(base_pos + k) * FA_KV_HEADS + kv_h) * 8 + wave;
                kc[dst].qs[lane] = kq[k];
                vc[dst].qs[lane] = vq[k];
                if (lane == 0) {
                    kc[dst].d = kd[k];
                    vc[dst].d = vd[k];
                }
            }
        }
    }
}

// Helper: Load 32 KV rows x 256 dims into LDS s_kv[32][264] FP16 (128 threads)
template <int KV_TYPE>
__device__ __forceinline__ void load_kv_tile_256(
    const void* __restrict__ cache,
    int kv_h,
    int kv_start,
    int kv_end,
    _Float16 s_kv[32][264]
) {
    const int tid = threadIdx.x;
    if constexpr (KV_TYPE == QWEN38_KV_F16) {
        const auto* c_f16 = static_cast<const _Float16*>(cache);
        // 32 rows x 32 Half8s = 1024 Half8s -> 8 Half8s/thread (128-bit coalesced!)
        #pragma unroll 1
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + tid;
            const int r = idx >> 5;      // 0..31
            const int c8 = (idx & 31) * 8; // 0..248 step 8
            const int kv_pos = kv_start + r;
            Half8 v;
            if (kv_pos < kv_end) {
                v = *reinterpret_cast<const Half8*>(&c_f16[((size_t)kv_pos * FA_KV_HEADS + kv_h) * FA_HEAD_DIM + c8]);
            } else {
                v = {0, 0, 0, 0, 0, 0, 0, 0};
            }
            *reinterpret_cast<Half8*>(&s_kv[r][c8]) = v;
        }
    } else {
        const auto* c_q8 = static_cast<const block_q8_0*>(cache);
        // 32 rows x 8 blocks/head = 256 blocks -> 2 blocks/thread
        #pragma unroll 1
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * 128 + tid;
            const int r = idx >> 3;      // 0..31
            const int blk = idx & 7;     // 0..7
            const int kv_pos = kv_start + r;
            if (kv_pos < kv_end) {
                const block_q8_0& wb = c_q8[((size_t)kv_pos * FA_KV_HEADS + kv_h) * 8 + blk];
                const _Float16 d = bits_to_f16(wb.d);
                int32_t raw_q[8];
                __builtin_memcpy(raw_q, wb.qs, 32);
                const int8_t* qs = reinterpret_cast<const int8_t*>(raw_q);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    Half8 hv;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        hv[i] = static_cast<_Float16>(qs[q * 8 + i]) * d;
                    }
                    *reinterpret_cast<Half8*>(&s_kv[r][blk * 32 + q * 8]) = hv;
                }
            } else {
                const Half8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    *reinterpret_cast<Half8*>(&s_kv[r][blk * 32 + q * 8]) = zero;
                }
            }
        }
    }
}

// Causal Tiled WMMA Flash Attention Prefill (24Q/4KV, D=256, Br=32, Bc=32, 4 waves = 2 Br x 2 D)
template <int KV_TYPE>
__global__ __launch_bounds__(128, 2)
void k_flash_attn_prefill_wmma(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ attn_out,
    int T,
    int base_pos
) {
    const int q_start = blockIdx.x * 32;
    const int q_head  = blockIdx.y;
    const int kv_h    = q_head / FA_GQA_RATIO;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_r = wave >> 1; // 0 -> rows 0..15, 1 -> rows 16..31
    const int wave_d = wave & 1;  // 0 -> dims 0..127, 1 -> dims 128..255

    // Total LDS: 16,896 + 4,096 + 128 = 21,120 bytes (~20.6 KB -> 3 WGs/WGP!)
    // Per-wave_r union ensures wave_r=0 and wave_r=1 have 100% disjoint 2,048 B regions.
    __shared__ alignas(16) _Float16 s_kv[32][264];
    __shared__ union {
        alignas(16) float scores[16][32];   // 2,048 B per wave_r
        alignas(16) _Float16 probs[16][40]; // 1,280 B per wave_r (16B aligned!)
    } s_sp[2];
    __shared__ float s_scalar[2][16]; // alpha or inv_l shared from wave_d=0 to wave_d=1

    // 1. Cooperatively load Q[q_start..q_start+31, q_head, 0..255] FP32 -> FP16 via s_kv
    #pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
        const int idx = iter * 128 + tid;
        const int r = idx >> 6;         // 0..31
        const int d4 = (idx & 63) * 4;  // 0..252 step 4
        const int q_idx = q_start + r;
        _Float16* dst = &s_kv[r][d4];
        if (q_idx < T) {
            const float4 qv = *reinterpret_cast<const float4*>(&q_rot[((size_t)q_idx * FA_Q_HEADS + q_head) * FA_HEAD_DIM + d4]);
            dst[0] = static_cast<_Float16>(qv.x);
            dst[1] = static_cast<_Float16>(qv.y);
            dst[2] = static_cast<_Float16>(qv.z);
            dst[3] = static_cast<_Float16>(qv.w);
        } else {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }
    }
    __syncthreads();

    // Load Q into registers once (Half16 Q_reg[8] = 64 VGPRs/lane)
    Half16 Q_reg[8];
    const int q_local_row = wave_r * 16 + lane16;
    const int d_wave_base = wave_d * 128;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        Q_reg[dt] = load_half16_lds(&s_kv[q_local_row][d_wave_base + dt * 16]);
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

    const int max_q_in_tile = min(T - 1, q_start + 31);
    const int max_kv_pos = base_pos + max_q_in_tile;
    const int total_kv_end = max_kv_pos + 1;
    const int min_q_pos = base_pos + q_start;

    for (int kv_start = 0; kv_start < total_kv_end; kv_start += 32) {
        // 2a. Load K tile into s_kv
        load_kv_tile_256<KV_TYPE>(k_cache, kv_h, kv_start, total_kv_end, s_kv);
        __syncthreads();

        // 2b. Partial Q @ K^T (16 x 32)
        Float8 s0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 s1 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const Half16 k0 = load_half16_lds(&s_kv[lane16][d_wave_base + dt * 16]);
            const Half16 k1 = load_half16_lds(&s_kv[16 + lane16][d_wave_base + dt * 16]);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_reg[dt], k0, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_reg[dt], k1, s1);
        }

        // Publish wave_d == 1 partial scores to s_sp[wave_r].scores
        if (wave_d == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                s_sp[wave_r].scores[r][lane16]      = s0[j];
                s_sp[wave_r].scores[r][16 + lane16] = s1[j];
            }
        }
        __syncthreads();

        // 2c. wave_d == 0 merges scores, runs online softmax, writes s_sp[wave_r].probs & s_scalar (alpha),
        //     and rescales its own O_reg; ALL 128 threads load V into s_kv!
        const bool need_causal = (kv_start + 31 >= min_q_pos);
        if (wave_d == 0) {
            // Read all 16 scores from s_sp[wave_r].scores BEFORE overwriting union with s_sp[wave_r].probs!
            float sc0[8], sc1[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                sc0[j] = (s0[j] + s_sp[wave_r].scores[r][lane16]) * FA_SCALE;
                sc1[j] = (s1[j] + s_sp[wave_r].scores[r][16 + lane16]) * FA_SCALE;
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
                float alpha = 1.0f;
                float p0 = 0.0f;
                float p1 = 0.0f;
                if (tmax > NEG_MASK_THRESH) {
                    const float m_new = (l_i[j] > 0.0f) ? fmaxf(m_i[j], tmax) : tmax;
                    alpha = (l_i[j] > 0.0f) ? expf(m_i[j] - m_new) : 0.0f;
                    p0 = (sc0[j] > NEG_MASK_THRESH) ? expf(sc0[j] - m_new) : 0.0f;
                    p1 = (sc1[j] > NEG_MASK_THRESH) ? expf(sc1[j] - m_new) : 0.0f;
                    const float psum = halfwave16_sum(p0 + p1);
                    l_i[j] = l_i[j] * alpha + psum;
                    m_i[j] = m_new;
                }
                s_sp[wave_r].probs[r][lane16]      = static_cast<_Float16>(p0);
                s_sp[wave_r].probs[r][16 + lane16] = static_cast<_Float16>(p1);
                if (lane16 == 0) {
                    s_scalar[wave_r][r] = alpha;
                }
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    O_reg[dt][j] *= alpha;
                }
            }
        }

        // Load V tile into s_kv (separate from s_sp — safe to run right here before barrier!)
        load_kv_tile_256<KV_TYPE>(v_cache, kv_h, kv_start, total_kv_end, s_kv);
        __syncthreads();

        // Rescale wave_d == 1 O_reg
        if (wave_d == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float alpha = s_scalar[wave_r][2 * j + lane_hi];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    O_reg[dt][j] *= alpha;
                }
            }
        }

        // 2d. O_reg += P @ V (16 x 32 @ 32 x 128 per D-wave)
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

    // 3. Epilogue: publish inv_l from wave_d=0, normalize + fused * sigmoid(gate)
    if (wave_d == 0 && lane16 == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_scalar[wave_r][2 * j + lane_hi] = 1.0f / fmaxf(l_i[j], 1e-12f);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + lane_hi;
        const int q_idx = q_start + wave_r * 16 + r;
        if (q_idx < T) {
            const float inv_l = s_scalar[wave_r][r];
            const size_t row_off = ((size_t)q_idx * FA_Q_HEADS + q_head) * FA_HEAD_DIM;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d = d_wave_base + dt * 16 + lane16;
                float val = O_reg[dt][j] * inv_l;
                if (gate != nullptr) {
                    val *= sigmoid_f32(gate[row_off + d]);
                }
                attn_out[row_off + d] = val;
            }
        }
    }
}

// ============================================================================
// Pure-FP32 Logical-Split Flash-Decoding Tree Attention (24Q/4KV, D=256)
//   - Zero FP16 truncation of Q, K, V, or softmax P (< 1e-8 vs FP64 CPU!).
//   - Logical KV indexing on tail splits + power-of-2 M-independent split size
//     guarantees 0.0 ULP bit-exact parity between M=1 serial and M=2..32 tree
//     decode across all depths 0..31!
//   - BQ=6 (64t, QPW=3) for M=1; BQ=32 (256t, QPW=4) for M>=2.
//   - LDS: 8 KB (F16 KV) / 16 KB (Q8_0 KV), 0 spills, 0 scratch bytes.
// ============================================================================

template <int KV_TYPE> struct TreeKvTileElem { using Type = float; };
template <> struct TreeKvTileElem<QWEN38_KV_F16> { using Type = _Float16; };

__device__ __forceinline__ int tree_nth_set_bit(uint32_t mask, int n) {
    uint32_t m = mask;
    for (int i = 0; i < n; ++i) {
        m &= (m - 1u);
    }
    return (m != 0u) ? (__ffs(static_cast<int>(m)) - 1) : -1;
}

template <int KV_TYPE, int THREADS>
__device__ __forceinline__ void load_tree_kv_tile8(
    const void* __restrict__ cache,
    int kv_h,
    int kv_start,
    typename TreeKvTileElem<KV_TYPE>::Type s_buf[8][FA_HEAD_DIM]
) {
    const int tid = threadIdx.x;
    if constexpr (KV_TYPE == QWEN38_KV_F16) {
        const auto* c_f16 = static_cast<const _Float16*>(cache);
        if constexpr (THREADS == 256) {
            const int r = tid >> 5;
            const int d8 = (tid & 31) * 8;
            *reinterpret_cast<Half8*>(&s_buf[r][d8]) =
                *reinterpret_cast<const Half8*>(&c_f16[((size_t)(kv_start + r) * FA_KV_HEADS + kv_h) * FA_HEAD_DIM + d8]);
        } else {
            #pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 64 + tid;
                const int r = idx >> 5;
                const int d8 = (idx & 31) * 8;
                *reinterpret_cast<Half8*>(&s_buf[r][d8]) =
                    *reinterpret_cast<const Half8*>(&c_f16[((size_t)(kv_start + r) * FA_KV_HEADS + kv_h) * FA_HEAD_DIM + d8]);
            }
        }
    } else {
        const auto* c_q8 = static_cast<const block_q8_0*>(cache);
        if constexpr (THREADS == 256) {
            const int blk_idx = tid >> 2;
            const int sub = tid & 3;
            const int r = blk_idx >> 3;
            const int blk = blk_idx & 7;
            const block_q8_0& wb = c_q8[((size_t)(kv_start + r) * FA_KV_HEADS + kv_h) * 8 + blk];
            const float d = static_cast<float>(bits_to_f16(wb.d));
            int32_t raw2[2];
            __builtin_memcpy(raw2, &wb.qs[sub * 8], 8);
            const int8_t* qs = reinterpret_cast<const int8_t*>(raw2);
            const int d8 = blk * 32 + sub * 8;
            *reinterpret_cast<float4*>(&s_buf[r][d8])     = { qs[0] * d, qs[1] * d, qs[2] * d, qs[3] * d };
            *reinterpret_cast<float4*>(&s_buf[r][d8 + 4]) = { qs[4] * d, qs[5] * d, qs[6] * d, qs[7] * d };
        } else {
            const int r = tid >> 3;
            const int blk = tid & 7;
            const block_q8_0& wb = c_q8[((size_t)(kv_start + r) * FA_KV_HEADS + kv_h) * 8 + blk];
            const float d = static_cast<float>(bits_to_f16(wb.d));
            #pragma unroll 1
            for (int q = 0; q < 8; ++q) {
                int32_t raw4;
                __builtin_memcpy(&raw4, &wb.qs[q * 4], 4);
                const int8_t* qs = reinterpret_cast<const int8_t*>(&raw4);
                *reinterpret_cast<float4*>(&s_buf[r][blk * 32 + q * 4]) = { qs[0] * d, qs[1] * d, qs[2] * d, qs[3] * d };
            }
        }
    }
}

template <int KV_TYPE>
__device__ __forceinline__ void read_tree_lds_lane8_f32(
    const typename TreeKvTileElem<KV_TYPE>::Type s_buf[8][FA_HEAD_DIM],
    int r,
    int lane,
    float4& v0,
    float4& v1
) {
    if constexpr (KV_TYPE == QWEN38_KV_F16) {
        const Half4 h0 = *reinterpret_cast<const Half4*>(&s_buf[r][lane * 4]);
        const Half4 h1 = *reinterpret_cast<const Half4*>(&s_buf[r][128 + lane * 4]);
        v0 = { static_cast<float>(h0[0]), static_cast<float>(h0[1]), static_cast<float>(h0[2]), static_cast<float>(h0[3]) };
        v1 = { static_cast<float>(h1[0]), static_cast<float>(h1[1]), static_cast<float>(h1[2]), static_cast<float>(h1[3]) };
    } else {
        v0 = *reinterpret_cast<const float4*>(&s_buf[r][lane * 4]);
        v1 = *reinterpret_cast<const float4*>(&s_buf[r][128 + lane * 4]);
    }
}

template <int KV_TYPE>
__device__ __forceinline__ void load_tree_kv_row_lane8_f32(
    const void* __restrict__ cache,
    int kv_h,
    int phys,
    int lane,
    float4& v0,
    float4& v1
) {
    if constexpr (KV_TYPE == QWEN38_KV_F16) {
        const auto* c_f16 = static_cast<const _Float16*>(cache);
        const _Float16* row = &c_f16[((size_t)phys * FA_KV_HEADS + kv_h) * FA_HEAD_DIM];
        const Half4 h0 = *reinterpret_cast<const Half4*>(row + lane * 4);
        const Half4 h1 = *reinterpret_cast<const Half4*>(row + 128 + lane * 4);
        v0 = { static_cast<float>(h0[0]), static_cast<float>(h0[1]), static_cast<float>(h0[2]), static_cast<float>(h0[3]) };
        v1 = { static_cast<float>(h1[0]), static_cast<float>(h1[1]), static_cast<float>(h1[2]), static_cast<float>(h1[3]) };
    } else {
        const auto* c_q8 = static_cast<const block_q8_0*>(cache);
        const block_q8_0* row = &c_q8[((size_t)phys * FA_KV_HEADS + kv_h) * 8];
        const int blk0 = lane >> 3;
        const int off0 = (lane & 7) * 4;
        const block_q8_0& b0 = row[blk0];
        const block_q8_0& b1 = row[4 + blk0];
        const float d0 = static_cast<float>(bits_to_f16(b0.d));
        const float d1 = static_cast<float>(bits_to_f16(b1.d));
        int32_t r0, r1;
        __builtin_memcpy(&r0, &b0.qs[off0], 4);
        __builtin_memcpy(&r1, &b1.qs[off0], 4);
        const int8_t* q0 = reinterpret_cast<const int8_t*>(&r0);
        const int8_t* q1 = reinterpret_cast<const int8_t*>(&r1);
        v0 = { q0[0] * d0, q0[1] * d0, q0[2] * d0, q0[3] * d0 };
        v1 = { q1[0] * d1, q1[1] * d1, q1[2] * d1, q1[3] * d1 };
    }
}

__device__ __forceinline__ float tree_dot8_f32(float4 a0, float4 a1, float4 b0, float4 b1) {
    #pragma clang fp reassociate(off)
    const float s0 = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a0.z, b0.z, a0.w * b0.w)));
    const float s1 = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, fmaf(a1.z, b1.z, a1.w * b1.w)));
    return s0 + s1;
}

__device__ __forceinline__ void tree_online_softmax_step_f32(
    float sc_log2,
    float4 v0,
    float4 v1,
    float& m_i,
    float& l_i,
    float4& o0,
    float4& o1
) {
    #pragma clang fp reassociate(off)
    if (l_i == 0.0f) {
        m_i = sc_log2;
        l_i = 1.0f;
        o0 = v0;
        o1 = v1;
    } else if (sc_log2 > m_i) {
        const float alpha = exp2f(m_i - sc_log2);
        m_i = sc_log2;
        l_i = fmaf(l_i, alpha, 1.0f);
        o0.x = fmaf(o0.x, alpha, v0.x); o0.y = fmaf(o0.y, alpha, v0.y);
        o0.z = fmaf(o0.z, alpha, v0.z); o0.w = fmaf(o0.w, alpha, v0.w);
        o1.x = fmaf(o1.x, alpha, v1.x); o1.y = fmaf(o1.y, alpha, v1.y);
        o1.z = fmaf(o1.z, alpha, v1.z); o1.w = fmaf(o1.w, alpha, v1.w);
    } else {
        const float p = exp2f(sc_log2 - m_i);
        l_i += p;
        o0.x = fmaf(p, v0.x, o0.x); o0.y = fmaf(p, v0.y, o0.y);
        o0.z = fmaf(p, v0.z, o0.z); o0.w = fmaf(p, v0.w, o0.w);
        o1.x = fmaf(p, v1.x, o1.x); o1.y = fmaf(p, v1.y, o1.y);
        o1.z = fmaf(p, v1.z, o1.z); o1.w = fmaf(p, v1.w, o1.w);
    }
}

template <int KV_TYPE, bool SPLIT_K, int THREADS, int QPW>
__global__ __launch_bounds__(THREADS, 3)
void k_flash_tree_attn_decode_fp32(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out, // used when !SPLIT_K
    float* __restrict__ part_o,   // [n_splits, M, 24, 256] used when SPLIT_K
    float2* __restrict__ part_ml, // [n_splits, M, 24] used when SPLIT_K (log2 max!)
    int M,
    int base_pos,
    int kv_per_split
) {
    constexpr int WAVES = THREADS / WAVE_SIZE;
    constexpr int BQ = WAVES * QPW;
    using TileT = typename TreeKvTileElem<KV_TYPE>::Type;

    const int q_block  = blockIdx.x;
    const int kv_h     = blockIdx.y;
    const int split_id = blockIdx.z;

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int total_q = FA_GQA_RATIO * M;
    const int q_wave_base = q_block * BQ + wave * QPW;
    const int total_kv_max = base_pos + M;

    const int kv_begin = SPLIT_K ? (split_id * kv_per_split) : 0;
    const int kv_end   = SPLIT_K ? min(total_kv_max, kv_begin + kv_per_split) : total_kv_max;

    __shared__ alignas(16) TileT s_K[8][FA_HEAD_DIM];
    __shared__ alignas(16) TileT s_V[8][FA_HEAD_DIM];

    float4 q0[QPW], q1[QPW];
    float4 o0[QPW], o1[QPW];
    float m_i[QPW], l_i[QPW];
    uint32_t q_mask[QPW];
    int q_vis_len[QPW];
    int q_tok[QPW], q_head[QPW];

    #pragma unroll
    for (int qi = 0; qi < QPW; ++qi) {
        const int pq = q_wave_base + qi;
        o0[qi] = {0, 0, 0, 0};
        o1[qi] = {0, 0, 0, 0};
        m_i[qi] = NEG_MASK_SCORE;
        l_i[qi] = 0.0f;
        if (pq < total_q) {
            const int tok = pq / FA_GQA_RATIO;
            const int qh  = kv_h * FA_GQA_RATIO + (pq % FA_GQA_RATIO);
            q_tok[qi] = tok;
            q_head[qi] = qh;
            const uint32_t msk = (tree_mask != nullptr)
                ? tree_mask[tok]
                : ((tok >= 31) ? 0xFFFFFFFFu : ((1u << (tok + 1)) - 1u));
            q_mask[qi] = msk;
            q_vis_len[qi] = base_pos + __popc(msk);
            const float* qp = &q_rot[((size_t)tok * FA_Q_HEADS + qh) * FA_HEAD_DIM];
            const float4 raw0 = *reinterpret_cast<const float4*>(&qp[lane * 4]);
            const float4 raw1 = *reinterpret_cast<const float4*>(&qp[128 + lane * 4]);
            q0[qi] = { raw0.x * FA_SCALE_LOG2E, raw0.y * FA_SCALE_LOG2E, raw0.z * FA_SCALE_LOG2E, raw0.w * FA_SCALE_LOG2E };
            q1[qi] = { raw1.x * FA_SCALE_LOG2E, raw1.y * FA_SCALE_LOG2E, raw1.z * FA_SCALE_LOG2E, raw1.w * FA_SCALE_LOG2E };
        } else {
            q_tok[qi] = -1;
            q_head[qi] = 0;
            q_mask[qi] = 0u;
            q_vis_len[qi] = 0;
            q0[qi] = {0, 0, 0, 0};
            q1[qi] = {0, 0, 0, 0};
        }
    }

    const int fast_end = min(kv_end, base_pos & ~7);

    // 1. FAST PATH: Full 8-token tiles strictly inside committed prefix [kv_begin .. fast_end)
    for (int kv_start = kv_begin; kv_start < fast_end; kv_start += 8) {
        load_tree_kv_tile8<KV_TYPE, THREADS>(k_cache, kv_h, kv_start, s_K);
        load_tree_kv_tile8<KV_TYPE, THREADS>(v_cache, kv_h, kv_start, s_V);
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 8; ++r) {
            float4 k0, k1, v0, v1;
            read_tree_lds_lane8_f32<KV_TYPE>(s_K, r, lane, k0, k1);
            read_tree_lds_lane8_f32<KV_TYPE>(s_V, r, lane, v0, v1);
            #pragma unroll
            for (int qi = 0; qi < QPW; ++qi) {
                const float sc = wave32_sum(tree_dot8_f32(q0[qi], q1[qi], k0, k1));
                tree_online_softmax_step_f32(sc, v0, v1, m_i[qi], l_i[qi], o0[qi], o1[qi]);
            }
        }
        __syncthreads();
    }

    // 2. TAIL PATH: Logical 1-token loop over [tail_start .. kv_end), mapping lp >= base_pos via tree_mask
    const int tail_start = max(kv_begin, fast_end);
    if (tail_start < kv_end) {
        #pragma unroll
        for (int qi = 0; qi < QPW; ++qi) {
            const int vlen = min(kv_end, q_vis_len[qi]);
            if (q_tok[qi] < 0 || tail_start >= vlen) continue;
            #pragma unroll 1
            for (int lp = tail_start; lp < vlen; ++lp) {
                const int phys = (lp < base_pos)
                    ? lp
                    : (base_pos + tree_nth_set_bit(q_mask[qi], lp - base_pos));
                float4 k0, k1, v0, v1;
                load_tree_kv_row_lane8_f32<KV_TYPE>(k_cache, kv_h, phys, lane, k0, k1);
                load_tree_kv_row_lane8_f32<KV_TYPE>(v_cache, kv_h, phys, lane, v0, v1);
                const float sc = wave32_sum(tree_dot8_f32(q0[qi], q1[qi], k0, k1));
                tree_online_softmax_step_f32(sc, v0, v1, m_i[qi], l_i[qi], o0[qi], o1[qi]);
            }
        }
    }

    if constexpr (SPLIT_K) {
        #pragma unroll
        for (int qi = 0; qi < QPW; ++qi) {
            if (q_tok[qi] >= 0) {
                const size_t q_slot = ((size_t)split_id * M + q_tok[qi]) * FA_Q_HEADS + q_head[qi];
                if (lane == 0) {
                    part_ml[q_slot] = make_float2(m_i[qi], l_i[qi]);
                }
                float* dst = &part_o[q_slot * FA_HEAD_DIM];
                *reinterpret_cast<float4*>(&dst[lane * 4])       = o0[qi];
                *reinterpret_cast<float4*>(&dst[128 + lane * 4]) = o1[qi];
            }
        }
    } else {
        #pragma unroll
        for (int qi = 0; qi < QPW; ++qi) {
            if (q_tok[qi] >= 0) {
                const float inv_l = 1.0f / fmaxf(l_i[qi], 1e-12f);
                const size_t row_off = ((size_t)q_tok[qi] * FA_Q_HEADS + q_head[qi]) * FA_HEAD_DIM;
                float4 r0 = { o0[qi].x * inv_l, o0[qi].y * inv_l, o0[qi].z * inv_l, o0[qi].w * inv_l };
                float4 r1 = { o1[qi].x * inv_l, o1[qi].y * inv_l, o1[qi].z * inv_l, o1[qi].w * inv_l };
                if (gate != nullptr) {
                    const float4 g0 = *reinterpret_cast<const float4*>(&gate[row_off + lane * 4]);
                    const float4 g1 = *reinterpret_cast<const float4*>(&gate[row_off + 128 + lane * 4]);
                    r0.x *= sigmoid_f32(g0.x); r0.y *= sigmoid_f32(g0.y);
                    r0.z *= sigmoid_f32(g0.z); r0.w *= sigmoid_f32(g0.w);
                    r1.x *= sigmoid_f32(g1.x); r1.y *= sigmoid_f32(g1.y);
                    r1.z *= sigmoid_f32(g1.z); r1.w *= sigmoid_f32(g1.w);
                }
                *reinterpret_cast<float4*>(&attn_out[row_off + lane * 4])       = r0;
                *reinterpret_cast<float4*>(&attn_out[row_off + 128 + lane * 4]) = r1;
            }
        }
    }
}

// Split-K final reduction (log2 max) + fused * sigmoid(gate): grid(24, M), block(256)
__global__ __launch_bounds__(256)
void k_flash_tree_splitk_reduce(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    const float* __restrict__ gate,
    float* __restrict__ attn_out,
    int M,
    int n_splits
) {
    const int qh  = blockIdx.x;
    const int tok = blockIdx.y;
    const int d   = threadIdx.x; // 0..255

    const size_t stride_ml = (size_t)M * FA_Q_HEADS;
    const size_t base_ml   = (size_t)tok * FA_Q_HEADS + qh;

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
        #pragma clang fp reassociate(off)
        for (int s = 0; s < n_splits; ++s) {
            const size_t slot = (size_t)s * stride_ml + base_ml;
            const float2 ml = part_ml[slot];
            if (ml.y > 0.0f) {
                const float w = exp2f(ml.x - m_global);
                l_global = fmaf(w, ml.y, l_global);
                acc = fmaf(w, part_o[slot * FA_HEAD_DIM + d], acc);
            }
        }
    }

    const size_t out_off = base_ml * FA_HEAD_DIM + d;
    float val = acc / fmaxf(l_global, 1e-12f);
    if (gate != nullptr) {
        val *= sigmoid_f32(gate[out_off]);
    }
    attn_out[out_off] = val;
}

// ============================================================================
// GQA x M-Tiled FP16 WMMA Split-K Long-Context Decode Tree Attention (24Q/4KV, D=256)
//   - Grid: (kv_head = 4, q_block = ceil(M / 16), split = actual_splits <= 64)
//   - Block: 384 threads = 12 waves = 6 GQA heads (wave_g) x 2 D-halves (wave_d)
//   - Reads KV cache ONCE from DRAM per layer for M = 1..16 (q_block = 1)
//   - Transposed WMMA formulation:
//       S^T = K @ Q^T  (16 K-tokens x 16 Q-rows -> 1 Q-row per lane16, 1 shfl_xor softmax!)
//       O^T = V^T @ P^T (zero-LDS register P^T conversion via sreg_to_wmma_bfrag!)
//   - Swizzled 16 KiB s_kv union (s_k[32][256] / s_vT[128][64] / s_out[12][16][20])
//     -> 0 bank conflicts on ds_load_b128 for BOTH K and V! Total LDS = 29.3 KiB.
//   - 0.000e+00 ULP bit-exact M=1 vs M=16/24 parity via unified WMMA kernel +
//     M-independent power-of-2 Split-K ladder + logical 32-token tail tiles!
// ============================================================================

template <int KV_TYPE, bool IS_TAIL>
__device__ __forceinline__ void load_wmma_k_tile32_pad(
    const void* __restrict__ k_cache,
    int kv_h,
    int kv_start,
    const int s_tail_phys[32],
    _Float16 s_k[32][264]
) {
    const int tid = threadIdx.x;
    if constexpr (KV_TYPE == QWEN38_KV_F16) {
        const auto* c_f16 = static_cast<const _Float16*>(k_cache);
        // 32 rows x 32 Half8 = 1024 Half8 across 384 threads
        #pragma unroll 1
        for (int idx = tid; idx < 1024; idx += 384) {
            const int r = idx >> 5;       // 0..31
            const int c8 = (idx & 31) * 8; // 0..248 step 8
            const int phys = IS_TAIL ? s_tail_phys[r] : (kv_start + r);
            Half8 v;
            if (!IS_TAIL || phys >= 0) {
                v = *reinterpret_cast<const Half8*>(
                    &c_f16[((size_t)phys * FA_KV_HEADS + kv_h) * FA_HEAD_DIM + c8]
                );
            } else {
                v = {0, 0, 0, 0, 0, 0, 0, 0};
            }
            *reinterpret_cast<Half8*>(&s_k[r][c8]) = v;
        }
    } else {
        const auto* c_q8 = static_cast<const block_q8_0*>(k_cache);
        // 32 rows x 8 blocks/head = 256 blocks -> 1 block per thread for tid < 256 (<= 240 VGPRs -> 2 WGs/WGP!)
        if (tid < 256) {
            const int r   = tid >> 3; // 0..31
            const int blk = tid & 7;  // 0..7
            const int phys = IS_TAIL ? s_tail_phys[r] : (kv_start + r);
            if (!IS_TAIL || phys >= 0) {
                const block_q8_0& wb = c_q8[((size_t)phys * FA_KV_HEADS + kv_h) * 8 + blk];
                const _Float16 d = bits_to_f16(wb.d);
                int32_t raw_q[8];
                __builtin_memcpy(raw_q, wb.qs, 32);
                const int8_t* qs = reinterpret_cast<const int8_t*>(raw_q);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    Half8 hv;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        hv[i] = static_cast<_Float16>(qs[q * 8 + i]) * d;
                    }
                    *reinterpret_cast<Half8*>(&s_k[r][blk * 32 + q * 8]) = hv;
                }
            } else {
                const Half8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    *reinterpret_cast<Half8*>(&s_k[r][blk * 32 + q * 8]) = zero;
                }
            }
        }
    }
}

// Helper: load 16 _Float16 from 8-byte aligned LDS via 4 x Half4 (ds_load_b64)
__device__ __forceinline__ Half16 load_half16_lds_b64(const _Float16* ptr) {
    const Half4 a = *reinterpret_cast<const Half4*>(ptr + 0);
    const Half4 b = *reinterpret_cast<const Half4*>(ptr + 4);
    const Half4 c = *reinterpret_cast<const Half4*>(ptr + 8);
    const Half4 d = *reinterpret_cast<const Half4*>(ptr + 12);
    return Half16{
        a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3],
        c[0], c[1], c[2], c[3], d[0], d[1], d[2], d[3]
    };
}

template <int KV_TYPE, bool IS_TAIL>
__device__ __forceinline__ void load_wmma_vT_tile32_pad(
    const void* __restrict__ v_cache,
    int kv_h,
    int kv_start,
    const int s_tail_phys[32],
    _Float16 s_vT[16][580] // 16 dt-groups x (16 rows x 36 _Float16 + 4 _Float16 pad) = 18,560 B
) {
    const int tid = threadIdx.x;
    if constexpr (KV_TYPE == QWEN38_KV_F16) {
        // Prioritize wave_d==1 waves (which skip softmax) to take the heavier 2-iter V-load slices!
        const int wave   = tid >> 5;
        const int v_wave = (wave & 1) ? (wave >> 1) : (FA_GQA_RATIO + (wave >> 1));
        const int v_tid  = v_wave * WAVE_SIZE + (tid & 31);
        const auto* c_f16 = static_cast<const _Float16*>(v_cache);
        // 16 token-pairs x 32 Half8s along D = 512 work items across 384 threads
        // v_tid < 128 (all wave_d==1!) execute 2 iters; all wave_d==0 execute only 1 iter!
        #pragma unroll 1
        for (int idx = v_tid; idx < 512; idx += 384) {
            const int r_pair = idx >> 5;       // 0..15 (tokens 2*r_pair, 2*r_pair+1)
            const int c      = idx & 31;       // 0..31
            const int c8     = c * 8;          // 0..248 step 8
            const int phys0  = IS_TAIL ? s_tail_phys[2 * r_pair + 0] : (kv_start + 2 * r_pair + 0);
            const int phys1  = IS_TAIL ? s_tail_phys[2 * r_pair + 1] : (kv_start + 2 * r_pair + 1);
            Half8 v0, v1;
            if (!IS_TAIL || phys0 >= 0) {
                v0 = *reinterpret_cast<const Half8*>(
                    &c_f16[((size_t)phys0 * FA_KV_HEADS + kv_h) * FA_HEAD_DIM + c8]
                );
            } else {
                v0 = {0, 0, 0, 0, 0, 0, 0, 0};
            }
            if (!IS_TAIL || phys1 >= 0) {
                v1 = *reinterpret_cast<const Half8*>(
                    &c_f16[((size_t)phys1 * FA_KV_HEADS + kv_h) * FA_HEAD_DIM + c8]
                );
            } else {
                v1 = {0, 0, 0, 0, 0, 0, 0, 0};
            }
            const int dt      = c >> 1;          // 0..15
            const int d_in_dt = (c & 1) * 8;     // 0 or 8
            const int k2      = r_pair * 2;      // 0..30 step 2
            _Float16* dst_base = &s_vT[dt][d_in_dt * 36 + k2];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                *reinterpret_cast<Half2*>(dst_base + i * 36) = Half2{v0[i], v1[i]};
            }
        }
    } else {
        const auto* c_q8 = static_cast<const block_q8_0*>(v_cache);
        // 16 token-pairs x 8 blocks x 2 halves (16 dims = 1 dt group each) = 256 work items
        // Use balanced tid < 256 (4 even + 4 odd waves across all 4 SIMDs, <= 240 VGPRs -> 2 WGs/WGP!)
        if (tid < 256) {
            const int r_pair = tid >> 4;        // 0..15
            const int blk    = (tid >> 1) & 7;  // 0..7
            const int half   = tid & 1;         // 0..1
            const int dt     = blk * 2 + half;  // 0..15 (exact 16 dims!)
            const int phys0  = IS_TAIL ? s_tail_phys[2 * r_pair + 0] : (kv_start + 2 * r_pair + 0);
            const int phys1  = IS_TAIL ? s_tail_phys[2 * r_pair + 1] : (kv_start + 2 * r_pair + 1);

            _Float16 d0 = static_cast<_Float16>(0.0f);
            _Float16 d1 = static_cast<_Float16>(0.0f);
            int32_t raw0[4] = {0, 0, 0, 0};
            int32_t raw1[4] = {0, 0, 0, 0};
            if (!IS_TAIL || phys0 >= 0) {
                const block_q8_0& wb0 = c_q8[((size_t)phys0 * FA_KV_HEADS + kv_h) * 8 + blk];
                d0 = bits_to_f16(wb0.d);
                __builtin_memcpy(raw0, &wb0.qs[half * 16], 16);
            }
            if (!IS_TAIL || phys1 >= 0) {
                const block_q8_0& wb1 = c_q8[((size_t)phys1 * FA_KV_HEADS + kv_h) * 8 + blk];
                d1 = bits_to_f16(wb1.d);
                __builtin_memcpy(raw1, &wb1.qs[half * 16], 16);
            }
            const int8_t* q0 = reinterpret_cast<const int8_t*>(raw0);
            const int8_t* q1 = reinterpret_cast<const int8_t*>(raw1);

            const int k2 = r_pair * 2;
            const Half2 d01{d0, d1};
            _Float16* dst_base = &s_vT[dt][k2];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const Half2 q01{static_cast<_Float16>(q0[i]), static_cast<_Float16>(q1[i])};
                *reinterpret_cast<Half2*>(dst_base + i * 36) = q01 * d01;
            }
        }
    }
}

__device__ __forceinline__ void store_half16_lds(_Float16* dst, const Half16& v) {
    const Half8 a{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
    const Half8 b{v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]};
    *reinterpret_cast<Half8*>(dst)     = a;
    *reinterpret_cast<Half8*>(dst + 8) = b;
}

template <bool IS_TAIL>
__device__ __forceinline__ void wmma_online_softmax_32(
    const Float8& s0_lo,
    const Float8& s1_lo,
    const float s_scores[2][8][32],
    _Float16 s_probs[2][16][24],
    float s_alpha[16],
    int kv_start,
    int vlen,
    int target_row,
    int lane,
    int lane16,
    int lane_hi,
    float& m_i,
    float& l_i,
    Float8 O_reg[8],
    Half16& p0_frag,
    Half16& p1_frag
) {
    #pragma clang fp reassociate(off)
    float sc0[8], sc1[8];
    float m_loc = NEG_MASK_SCORE;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float sum0 = (s0_lo[j] + s_scores[0][j][lane]) * FA_SCALE_LOG2E;
        const float sum1 = (s1_lo[j] + s_scores[1][j][lane]) * FA_SCALE_LOG2E;
        if constexpr (IS_TAIL) {
            const int k0 = 2 * j + lane_hi;
            const int k1 = 16 + k0;
            sc0[j] = (kv_start + k0 < vlen) ? sum0 : NEG_MASK_SCORE;
            sc1[j] = (kv_start + k1 < vlen) ? sum1 : NEG_MASK_SCORE;
        } else {
            sc0[j] = sum0;
            sc1[j] = sum1;
        }
        m_loc = fmaxf(m_loc, fmaxf(sc0[j], sc1[j]));
    }
    // Ensure all reads from s_scores finish BEFORE writing s_probs in the same union!
    asm volatile("" ::: "memory");

    const float tmax = fmaxf(m_loc, __shfl_xor(m_loc, 16, WAVE_SIZE));
    float alpha = 1.0f;
    Float8 p0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 p1 = {0, 0, 0, 0, 0, 0, 0, 0};

    if (tmax > NEG_MASK_THRESH) {
        const float m_new = (l_i > 0.0f) ? fmaxf(m_i, tmax) : tmax;
        alpha = (l_i > 0.0f) ? exp2f(m_i - m_new) : 0.0f;
        float psum0 = 0.0f;
        float psum1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (IS_TAIL) {
                p0[j] = (sc0[j] > NEG_MASK_THRESH) ? exp2f(sc0[j] - m_new) : 0.0f;
                p1[j] = (sc1[j] > NEG_MASK_THRESH) ? exp2f(sc1[j] - m_new) : 0.0f;
            } else {
                p0[j] = exp2f(sc0[j] - m_new);
                p1[j] = exp2f(sc1[j] - m_new);
            }
            psum0 += p0[j];
            psum1 += p1[j];
        }
        float psum = psum0 + psum1;
        psum += __shfl_xor(psum, 16, WAVE_SIZE);
        if (!IS_TAIL || lane16 == target_row) {
            l_i = fmaf(l_i, alpha, psum);
            m_i = m_new;
        }
    }

    if ((!IS_TAIL || lane16 == target_row) && alpha != 1.0f) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                O_reg[dt][j] *= alpha;
            }
        }
    }

    p0_frag = sreg_to_wmma_bfrag(p0, lane_hi);
    p1_frag = sreg_to_wmma_bfrag(p1, lane_hi);

    if (lane_hi == 0) {
        store_half16_lds(&s_probs[0][lane16][0], p0_frag);
        store_half16_lds(&s_probs[1][lane16][0], p1_frag);
        if (!IS_TAIL || lane16 == target_row) {
            s_alpha[lane16] = alpha;
        }
    }
}

template <int KV_TYPE, bool SPLIT_K>
__global__ __launch_bounds__(384, 1)
void k_flash_tree_attn_decode_wmma(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out, // used when !SPLIT_K
    float* __restrict__ part_o,   // [n_splits, M, 24, 256] used when SPLIT_K
    float2* __restrict__ part_ml, // [n_splits, M, 24] used when SPLIT_K (log2 max!)
    int M,
    int base_pos,
    int kv_per_split
) {
    const int kv_h     = blockIdx.x; // 0..3
    const int q_block  = blockIdx.y; // 0..ceil(M/16)-1
    const int split_id = blockIdx.z; // 0..actual_splits-1

    const int tid     = threadIdx.x; // 0..383
    const int wave    = tid >> 5;    // 0..11
    const int lane    = tid & 31;    // 0..31
    const int lane16  = lane & 15;   // 0..15 (Q-row within tile)
    const int lane_hi = lane >> 4;   // 0..1
    const int wave_g  = wave >> 1;   // 0..5 (GQA head offset)
    const int wave_d  = wave & 1;    // 0..1 (D-half: 0..127 or 128..255)

    const int q_head      = kv_h * FA_GQA_RATIO + wave_g;
    const int d_wave_base = wave_d * 128;
    const int q_start     = q_block * 16;
    const int n_q         = min(16, M - q_start);
    const int total_kv    = base_pos + M;

    const int kv_begin = SPLIT_K ? (split_id * kv_per_split) : 0;
    const int kv_end   = SPLIT_K ? min(total_kv, kv_begin + kv_per_split) : total_kv;

    // Total LDS = 18,560 + 12,288 + 384 + 64 + 64 + 128 = 31,488 B (<= 32 KiB -> 2 WGs/CU!)
    __shared__ union {
        alignas(16) _Float16 k[32][264];      // 16,896 B (padded stride 528B -> 0 bank conflicts!)
        alignas(16) _Float16 vT[16][580];     // 18,560 B (16 dt x (16x36 + 4) -> 0 bank conflicts R & W!)
        alignas(16) float    out[12][16][20]; // 15,360 B (16B-aligned epilogue staging)
    } s_kv;
    // Per-wave_g union ensures all 6 GQA waves have 100% disjoint 2,048 B regions!
    __shared__ union {
        alignas(16) float    scores[2][8][32];  // 2,048 B per wave_g
        alignas(16) _Float16 probs[2][16][24];  // 1,536 B per wave_g
    } s_sp[FA_GQA_RATIO]; // 12,288 B total
    __shared__ float    s_alpha[FA_GQA_RATIO][16]; // 384 B
    __shared__ uint32_t s_q_mask[16];              //  64 B
    __shared__ int      s_q_vis_len[16];           //  64 B
    __shared__ int      s_tail_phys[32];           // 128 B

    if (tid < 16) {
        if (tid < n_q) {
            const int tok = q_start + tid;
            const uint32_t msk = (tree_mask != nullptr)
                ? tree_mask[tok]
                : ((tok >= 31) ? 0xFFFFFFFFu : ((1u << (tok + 1)) - 1u));
            s_q_mask[tid] = msk;
            s_q_vis_len[tid] = base_pos + __popc(msk);
        } else {
            s_q_mask[tid] = 0u;
            s_q_vis_len[tid] = 0;
        }
    }
    __syncthreads();

    // Load Q[q_start + lane16, q_head, d_wave_base..+127] into registers ONCE (Half16 Q_reg[8] = 64 VGPRs)
    Half16 Q_reg[8];
    if (lane16 < n_q) {
        const float* qp = &q_rot[((size_t)(q_start + lane16) * FA_Q_HEADS + q_head) * FA_HEAD_DIM + d_wave_base];
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const float4 q0 = *reinterpret_cast<const float4*>(&qp[dt * 16 + 0]);
            const float4 q1 = *reinterpret_cast<const float4*>(&qp[dt * 16 + 4]);
            const float4 q2 = *reinterpret_cast<const float4*>(&qp[dt * 16 + 8]);
            const float4 q3 = *reinterpret_cast<const float4*>(&qp[dt * 16 + 12]);
            Q_reg[dt] = Half16{
                static_cast<_Float16>(q0.x), static_cast<_Float16>(q0.y),
                static_cast<_Float16>(q0.z), static_cast<_Float16>(q0.w),
                static_cast<_Float16>(q1.x), static_cast<_Float16>(q1.y),
                static_cast<_Float16>(q1.z), static_cast<_Float16>(q1.w),
                static_cast<_Float16>(q2.x), static_cast<_Float16>(q2.y),
                static_cast<_Float16>(q2.z), static_cast<_Float16>(q2.w),
                static_cast<_Float16>(q3.x), static_cast<_Float16>(q3.y),
                static_cast<_Float16>(q3.z), static_cast<_Float16>(q3.w)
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
    for (int dt = 0; dt < 8; ++dt) {
        O_reg[dt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
    float m_i = NEG_MASK_SCORE;
    float l_i = 0.0f;

    const int fast_end = min(kv_end, base_pos & ~31);

    // 1. FAST PATH: Full 32-token tiles strictly inside committed prefix [kv_begin .. fast_end)
    for (int kv_start = kv_begin; kv_start < fast_end; kv_start += 32) {
        load_wmma_k_tile32_pad<KV_TYPE, false>(k_cache, kv_h, kv_start, s_tail_phys, s_kv.k);
        __syncthreads();

        // S^T = K @ Q^T (16 K-tokens x 16 Q-rows x 2 halves = 16 WMMA ops/wave)
        Float8 s0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 s1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const _Float16* k_row0 = &s_kv.k[lane16][d_wave_base];
        const _Float16* k_row1 = &s_kv.k[16 + lane16][d_wave_base];
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const Half16 k0 = load_half16_lds(k_row0 + dt * 16);
            const Half16 k1 = load_half16_lds(k_row1 + dt * 16);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k0, Q_reg[dt], s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k1, Q_reg[dt], s1);
        }

        if (wave_d == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_sp[wave_g].scores[0][j][lane] = s0[j];
                s_sp[wave_g].scores[1][j][lane] = s1[j];
            }
        }
        __syncthreads();

        Half16 p0_frag, p1_frag;
        if (wave_d == 0) {
            wmma_online_softmax_32<false>(
                s0, s1,
                s_sp[wave_g].scores, s_sp[wave_g].probs, s_alpha[wave_g],
                kv_start, kv_end, 0, lane, lane16, lane_hi,
                m_i, l_i, O_reg, p0_frag, p1_frag
            );
        }

        // Load V transposed into s_kv.vT (s_kv is free after Barrier 2!)
        load_wmma_vT_tile32_pad<KV_TYPE, false>(v_cache, kv_h, kv_start, s_tail_phys, s_kv.vT);
        __syncthreads();

        if (wave_d == 1) {
            const float alpha = s_alpha[wave_g][lane16];
            if (alpha != 1.0f) {
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        O_reg[dt][j] *= alpha;
                    }
                }
            }
            p0_frag = load_half16_lds(&s_sp[wave_g].probs[0][lane16][0]);
            p1_frag = load_half16_lds(&s_sp[wave_g].probs[1][lane16][0]);
        }

        // O^T += V^T @ P^T (16 D-rows x 16 Q-rows x 8 dt tiles = 16 WMMA ops/wave)
        const _Float16* v_row = &s_kv.vT[wave_d * 8][lane16 * 36];
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const Half16 v0_frag = load_half16_lds_b64(v_row + dt * 580);
            const Half16 v1_frag = load_half16_lds_b64(v_row + dt * 580 + 16);
            O_reg[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v0_frag, p0_frag, O_reg[dt]);
            O_reg[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v1_frag, p1_frag, O_reg[dt]);
        }
        __syncthreads();
    }

    // 2. TAIL PATH: Exact 32-token logical WMMA tiles for [tail_start .. kv_end),
    //    guaranteeing 0.000e+00 ULP bit-exact M=1 vs M=16/24 parity across all boundaries!
    const int tail_start = max(kv_begin, fast_end);
    for (int kv_start = tail_start; kv_start < kv_end; kv_start += 32) {
        for (int q_row = 0; q_row < n_q; ++q_row) {
            const int vlen = min(kv_end, s_q_vis_len[q_row]);
            if (kv_start >= vlen) continue;

            if (tid < 32) {
                const int lp = kv_start + tid;
                int phys = -1;
                if (lp < vlen) {
                    phys = (lp < base_pos)
                        ? lp
                        : (base_pos + tree_nth_set_bit(s_q_mask[q_row], lp - base_pos));
                }
                s_tail_phys[tid] = phys;
            }
            __syncthreads();

            load_wmma_k_tile32_pad<KV_TYPE, true>(k_cache, kv_h, kv_start, s_tail_phys, s_kv.k);
            __syncthreads();

            Float8 s0 = {0, 0, 0, 0, 0, 0, 0, 0};
            Float8 s1 = {0, 0, 0, 0, 0, 0, 0, 0};
            const _Float16* k_row0 = &s_kv.k[lane16][d_wave_base];
            const _Float16* k_row1 = &s_kv.k[16 + lane16][d_wave_base];
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const Half16 k0 = load_half16_lds(k_row0 + dt * 16);
                const Half16 k1 = load_half16_lds(k_row1 + dt * 16);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k0, Q_reg[dt], s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k1, Q_reg[dt], s1);
            }

            if (wave_d == 1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_sp[wave_g].scores[0][j][lane] = s0[j];
                    s_sp[wave_g].scores[1][j][lane] = s1[j];
                }
            }
            __syncthreads();

            Half16 p0_frag, p1_frag;
            if (wave_d == 0) {
                wmma_online_softmax_32<true>(
                    s0, s1,
                    s_sp[wave_g].scores, s_sp[wave_g].probs, s_alpha[wave_g],
                    kv_start, vlen, q_row, lane, lane16, lane_hi,
                    m_i, l_i, O_reg, p0_frag, p1_frag
                );
            }

            load_wmma_vT_tile32_pad<KV_TYPE, true>(v_cache, kv_h, kv_start, s_tail_phys, s_kv.vT);
            __syncthreads();

            if (wave_d == 1) {
                if (lane16 == q_row) {
                    const float alpha = s_alpha[wave_g][q_row];
                    if (alpha != 1.0f) {
                        #pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                O_reg[dt][j] *= alpha;
                            }
                        }
                    }
                }
                p0_frag = load_half16_lds(&s_sp[wave_g].probs[0][lane16][0]);
                p1_frag = load_half16_lds(&s_sp[wave_g].probs[1][lane16][0]);
            }

            // Execute WMMA with full wave active (EXEC=all), commit ONLY lane16 == q_row!
            const _Float16* v_row = &s_kv.vT[wave_d * 8][lane16 * 36];
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const Half16 v0_frag = load_half16_lds_b64(v_row + dt * 580);
                const Half16 v1_frag = load_half16_lds_b64(v_row + dt * 580 + 16);
                Float8 acc = O_reg[dt];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v0_frag, p0_frag, acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v1_frag, p1_frag, acc);
                if (lane16 == q_row) {
                    O_reg[dt] = acc;
                }
            }
            __syncthreads();
        }
    }

    // 3. Coalesced Epilogue via s_kv.out[12][16][20] (float4 stores)
    if constexpr (SPLIT_K) {
        if (wave_d == 0 && lane_hi == 0 && lane16 < n_q) {
            const int tok = q_start + lane16;
            const size_t q_slot = ((size_t)split_id * M + tok) * FA_Q_HEADS + q_head;
            part_ml[q_slot] = make_float2(m_i, l_i);
        }
    } else {
        if (wave_d == 0 && lane_hi == 0) {
            s_alpha[wave_g][lane16] = 1.0f / fmaxf(l_i, 1e-12f);
        }
        __syncthreads();
    }

    const int r_sub = lane >> 2;      // 0..7
    const int c4    = (lane & 3) * 4; // 0, 4, 8, 12
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_kv.out[wave][lane16][2 * j + lane_hi] = O_reg[dt][j];
        }
        __syncthreads();

        const int d_off = d_wave_base + dt * 16 + c4;
        #pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int r = rp * 8 + r_sub;
            if (r < n_q) {
                const int tok = q_start + r;
                float4 ov = *reinterpret_cast<const float4*>(&s_kv.out[wave][r][c4]);
                if constexpr (SPLIT_K) {
                    const size_t q_slot = ((size_t)split_id * M + tok) * FA_Q_HEADS + q_head;
                    *reinterpret_cast<float4*>(&part_o[q_slot * FA_HEAD_DIM + d_off]) = ov;
                } else {
                    const float inv_l = s_alpha[wave_g][r];
                    ov.x *= inv_l; ov.y *= inv_l; ov.z *= inv_l; ov.w *= inv_l;
                    const size_t row_off = ((size_t)tok * FA_Q_HEADS + q_head) * FA_HEAD_DIM + d_off;
                    if (gate != nullptr) {
                        const float4 gv = *reinterpret_cast<const float4*>(&gate[row_off]);
                        ov.x *= sigmoid_f32(gv.x); ov.y *= sigmoid_f32(gv.y);
                        ov.z *= sigmoid_f32(gv.z); ov.w *= sigmoid_f32(gv.w);
                    }
                    *reinterpret_cast<float4*>(&attn_out[row_off]) = ov;
                }
            }
        }
        __syncthreads();
    }
}

static inline int pick_tree_kv_per_split(int total_kv) {
    // M-independent power-of-2 split size ladder keeping n_splits <= FA_MAX_SPLITS (64)
    int kps = 64;
    while (kps * FA_MAX_SPLITS < total_kv) {
        kps <<= 1;
    }
    return kps;
}

static inline int get_wmma_decode_min_ctx() {
    static const int min_ctx = []() {
        const char* env = std::getenv("ABYSS_WMMA_DECODE_MIN_CTX");
        if (!env || !env[0]) return 4096;
        char* end = nullptr;
        long v = std::strtol(env, &end, 10);
        if (end == env || v < 0) return 4096;
        return (v > 100000000L) ? 100000000 : static_cast<int>(v);
    }();
    return min_ctx;
}

} // namespace

// ============================================================================
// Extern "C" API Implementation
// ============================================================================

extern "C" {

size_t qwen38_kv_slot_bytes(int kv_type, int n_head_kv, int head_dim) {
    if (n_head_kv <= 0 || head_dim <= 0) return 0;
    if (kv_type == QWEN38_KV_Q8_0) {
        return static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim / 32) * sizeof(block_q8_0);
    }
    return static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim) * sizeof(uint16_t);
}

size_t qwen38_flash_tree_attn_workspace_bytes(int max_m, int n_head, int head_dim) {
    if (max_m <= 0 || n_head <= 0 || head_dim <= 0) return 0;
    const size_t o_bytes  = align_up_256(static_cast<size_t>(FA_MAX_SPLITS) * max_m * n_head * head_dim * sizeof(float));
    const size_t ml_bytes = align_up_256(static_cast<size_t>(FA_MAX_SPLITS) * max_m * n_head * sizeof(float2));
    return o_bytes + ml_bytes;
}

int qwen38_deltanet_conv1d_prefill(
    const float* qkv_mixed,
    const float* conv_w,
    float* conv_hist,
    float* conv_out,
    int conv_dim,
    int T,
    qwen38_stream_t stream
) {
    if (T == 0) return 0;
    if (T < 0 || conv_dim <= 0 || !qkv_mixed || !conv_w || !conv_hist || !conv_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int grid_c = (conv_dim + 255) / 256;
    if (T <= 64) {
        hipLaunchKernelGGL(
            k_deltanet_conv1d_prefill_small,
            dim3(grid_c), dim3(256), 0, s,
            qkv_mixed, conv_w, conv_hist, conv_out, conv_dim, T
        );
    } else {
        const int grid_t = (T + CONV_PREFILL_TB - 1) / CONV_PREFILL_TB;
        hipLaunchKernelGGL(
            k_deltanet_conv1d_prefill_tiled,
            dim3(grid_c, grid_t), dim3(256), 0, s,
            qkv_mixed, conv_w, conv_hist, conv_out, conv_dim, T
        );
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);
        hipLaunchKernelGGL(
            k_deltanet_conv1d_update_hist_prefill,
            dim3(grid_c), dim3(256), 0, s,
            qkv_mixed, conv_hist, conv_dim, T
        );
    }
    return static_cast<int>(hipGetLastError());
}

int qwen38_deltanet_conv1d_tree(
    const float* qkv_mixed,
    const float* conv_w,
    const float* conv_hist,
    const int32_t* parent,
    float* conv_out,
    int conv_dim,
    int M,
    qwen38_stream_t stream
) {
    if (M <= 0 || M > QWEN38_MAX_TREE_NODES || conv_dim <= 0 || !qkv_mixed || !conv_w || !conv_hist || !conv_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int grid_c = (conv_dim + 63) / 64;
    hipLaunchKernelGGL(
        k_deltanet_conv1d_tree,
        dim3(grid_c), dim3(64), 0, s,
        qkv_mixed, conv_w, conv_hist, parent, conv_out, conv_dim, M
    );
    return static_cast<int>(hipGetLastError());
}

int qwen38_deltanet_conv1d_commit(
    float* conv_hist,
    const float* qkv_mixed,
    const int32_t* accepted_nodes,
    int conv_dim,
    int L,
    qwen38_stream_t stream
) {
    return qwen38_deltanet_conv1d_commit_batched(
        conv_hist, qkv_mixed, accepted_nodes,
        1, conv_dim, 0, 0, L, stream
    );
}

int qwen38_deltanet_conv1d_commit_batched(
    float* conv_hist_all,
    const float* qkv_mixed_all,
    const int32_t* accepted_nodes,
    int n_layers,
    int conv_dim,
    size_t hist_layer_stride,
    size_t qkv_layer_stride,
    int L,
    qwen38_stream_t stream
) {
    if (L <= 0 || L > QWEN38_MAX_TREE_NODES || n_layers <= 0 || conv_dim <= 0 || !conv_hist_all || !qkv_mixed_all || !accepted_nodes) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int grid_c = (conv_dim + 255) / 256;
    hipLaunchKernelGGL(
        k_deltanet_conv1d_commit_batched,
        dim3(grid_c, n_layers), dim3(256), 0, s,
        conv_hist_all, qkv_mixed_all, accepted_nodes,
        conv_dim, hist_layer_stride, qkv_layer_stride, L
    );
    return static_cast<int>(hipGetLastError());
}

int qwen38_deltanet_prefill(
    const float* conv_out,
    const float* z_gate,
    const float* alpha_raw,
    const float* beta_raw,
    const float* ssm_dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    float* state,
    float* core_out,
    int T,
    float eps,
    qwen38_stream_t stream
) {
    if (T == 0) return 0;
    if (T < 0 || !conv_out || !z_gate || !alpha_raw || !beta_raw || !ssm_dt_bias || !ssm_a || !ssm_norm_w || !state || !core_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (T >= 32) {
        // Single-wave 48-block Chunk-16 WY/UT WMMA with fused ssm_norm + SiLU(z_gate) (< 42 ms across 48L @ T=1024)
        hipLaunchKernelGGL(
            k_deltanet_prefill_chunk16_wmma,
            dim3(DN_V_HEADS), dim3(256), 0, s,
            conv_out, z_gate, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, ssm_norm_w,
            state, core_out, T, eps
        );
        return static_cast<int>(hipGetLastError());
    }
    hipLaunchKernelGGL(
        k_deltanet_prefill_core,
        dim3(DN_V_HEADS, 8), dim3(128), 0, s,
        conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state, core_out, T, eps
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(
        k_deltanet_ssm_norm_gate_inplace,
        dim3(DN_V_HEADS, (T + 3) / 4), dim3(128), 0, s,
        core_out, z_gate, ssm_norm_w, T, eps
    );
    return static_cast<int>(hipGetLastError());
}

int qwen38_deltanet_tree_verify(
    const float* conv_out,
    const float* z_gate,
    const float* alpha_raw,
    const float* beta_raw,
    const float* ssm_dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    const float* state,
    const int32_t* parent,
    float* core_out,
    int M,
    float eps,
    qwen38_stream_t stream
) {
    if (M <= 0 || M > QWEN38_MAX_TREE_NODES || !conv_out || !z_gate || !alpha_raw || !beta_raw || !ssm_dt_bias || !ssm_a || !ssm_norm_w || !state || !core_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int max_ckpt = deltanet_tree_max_ckpt(M);
    const size_t dyn_lds = static_cast<size_t>(max_ckpt) * 2048 * sizeof(float);

    hipLaunchKernelGGL(
        k_deltanet_tree_verify_core,
        dim3(DN_V_HEADS, 8), dim3(128), dyn_lds, s,
        conv_out, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, state, parent, core_out, M, eps
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(
        k_deltanet_ssm_norm_gate_inplace,
        dim3(DN_V_HEADS, (M + 3) / 4), dim3(128), 0, s,
        core_out, z_gate, ssm_norm_w, M, eps
    );
    return static_cast<int>(hipGetLastError());
}

int qwen38_deltanet_tree_commit(
    const float* conv_out,
    const float* alpha_raw,
    const float* beta_raw,
    const float* ssm_dt_bias,
    const float* ssm_a,
    float* state,
    const int32_t* accepted_nodes,
    int L,
    float eps,
    qwen38_stream_t stream
) {
    if (L <= 0 || L > QWEN38_MAX_TREE_NODES || !conv_out || !alpha_raw || !beta_raw || !ssm_dt_bias || !ssm_a || !state || !accepted_nodes) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        k_deltanet_tree_commit_batched,
        dim3(DN_V_HEADS, 1), dim3(512), 0, s,
        conv_out, alpha_raw, beta_raw,
        nullptr, nullptr, ssm_dt_bias, ssm_a,
        state, accepted_nodes,
        0, 0, 0, L, eps
    );
    return static_cast<int>(hipGetLastError());
}

int qwen38_deltanet_tree_commit_batched(
    const float* conv_out_all,
    const float* alpha_raw_all,
    const float* beta_raw_all,
    const float* const* ssm_dt_ptrs,
    const float* const* ssm_a_ptrs,
    float* states_all,
    const int32_t* accepted_nodes,
    int n_layers,
    size_t conv_out_layer_stride,
    size_t ab_layer_stride,
    size_t state_layer_stride,
    int L,
    float eps,
    qwen38_stream_t stream
) {
    if (L <= 0 || L > QWEN38_MAX_TREE_NODES || n_layers <= 0 || !conv_out_all || !alpha_raw_all || !beta_raw_all || !ssm_dt_ptrs || !ssm_a_ptrs || !states_all || !accepted_nodes) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        k_deltanet_tree_commit_batched,
        dim3(DN_V_HEADS, n_layers), dim3(512), 0, s,
        conv_out_all, alpha_raw_all, beta_raw_all,
        ssm_dt_ptrs, ssm_a_ptrs, nullptr, nullptr,
        states_all, accepted_nodes,
        conv_out_layer_stride, ab_layer_stride, state_layer_stride, L, eps
    );
    return static_cast<int>(hipGetLastError());
}

int qwen38_attn_prep_prefill(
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
    int kv_type,
    int T,
    int base_pos,
    float eps,
    qwen38_stream_t stream
) {
    if (T == 0) return 0;
    if (T < 0 || base_pos < 0 || !q_full || !k_in || !v_in || !q_norm_w || !k_norm_w || !q_rot_out || !gate_out || !k_cache || !v_cache) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (kv_type == QWEN38_KV_Q8_0) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_attn_prep<QWEN38_KV_Q8_0>),
            dim3(T, FA_Q_HEADS + FA_KV_HEADS), dim3(FA_HEAD_DIM), 0, s,
            q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
            q_rot_out, gate_out, k_cache, v_cache, T, base_pos, eps
        );
    } else if (kv_type == QWEN38_KV_F16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_attn_prep<QWEN38_KV_F16>),
            dim3(T, FA_Q_HEADS + FA_KV_HEADS), dim3(FA_HEAD_DIM), 0, s,
            q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
            q_rot_out, gate_out, k_cache, v_cache, T, base_pos, eps
        );
    } else {
        return static_cast<int>(hipErrorInvalidValue);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen38_attn_prep_tree(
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
    int kv_type,
    int M,
    int base_pos,
    float eps,
    qwen38_stream_t stream
) {
    if (M <= 0 || M > QWEN38_MAX_TREE_NODES) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    return qwen38_attn_prep_prefill(
        q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d,
        q_rot_out, gate_out, k_cache, v_cache, kv_type, M, base_pos, eps, stream
    );
}

int qwen38_kv_tree_commit(
    void* k_cache,
    void* v_cache,
    const int32_t* accepted_nodes,
    int kv_type,
    int base_pos,
    int L,
    qwen38_stream_t stream
) {
    return qwen38_kv_tree_commit_batched(
        k_cache, v_cache, accepted_nodes,
        1, kv_type, 0, base_pos, L, stream
    );
}

int qwen38_kv_tree_commit_batched(
    void* k_cache_all,
    void* v_cache_all,
    const int32_t* accepted_nodes,
    int n_layers,
    int kv_type,
    size_t kv_layer_stride_bytes,
    int base_pos,
    int L,
    qwen38_stream_t stream
) {
    if (L <= 0 || L > QWEN38_MAX_TREE_NODES || n_layers <= 0 || base_pos < 0 || !k_cache_all || !v_cache_all || !accepted_nodes) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (kv_type == QWEN38_KV_Q8_0) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_kv_tree_commit_batched<QWEN38_KV_Q8_0>),
            dim3(FA_KV_HEADS, n_layers), dim3(FA_HEAD_DIM), 0, s,
            k_cache_all, v_cache_all, accepted_nodes, kv_layer_stride_bytes, base_pos, L
        );
    } else if (kv_type == QWEN38_KV_F16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_kv_tree_commit_batched<QWEN38_KV_F16>),
            dim3(FA_KV_HEADS, n_layers), dim3(FA_HEAD_DIM), 0, s,
            k_cache_all, v_cache_all, accepted_nodes, kv_layer_stride_bytes, base_pos, L
        );
    } else {
        return static_cast<int>(hipErrorInvalidValue);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen38_flash_attn_prefill(
    const float* q_rot,
    const float* gate,
    const void* k_cache,
    const void* v_cache,
    float* attn_out,
    int kv_type,
    int T,
    int base_pos,
    qwen38_stream_t stream
) {
    if (T == 0) return 0;
    if (T < 0 || base_pos < 0 || !q_rot || !k_cache || !v_cache || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const dim3 grid((T + 31) / 32, FA_Q_HEADS);
    if (kv_type == QWEN38_KV_Q8_0) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_flash_attn_prefill_wmma<QWEN38_KV_Q8_0>),
            grid, dim3(128), 0, s,
            q_rot, gate, k_cache, v_cache, attn_out, T, base_pos
        );
    } else if (kv_type == QWEN38_KV_F16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_flash_attn_prefill_wmma<QWEN38_KV_F16>),
            grid, dim3(128), 0, s,
            q_rot, gate, k_cache, v_cache, attn_out, T, base_pos
        );
    } else {
        return static_cast<int>(hipErrorInvalidValue);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen38_flash_tree_attn_decode(
    const float* q_rot,
    const float* gate,
    const void* k_cache,
    const void* v_cache,
    const uint32_t* tree_mask,
    float* attn_out,
    void* workspace,
    size_t workspace_bytes,
    int kv_type,
    int M,
    int base_pos,
    qwen38_stream_t stream
) {
    if (M <= 0 || M > QWEN38_MAX_TREE_NODES || base_pos < 0 || !q_rot || !k_cache || !v_cache || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (kv_type != QWEN38_KV_Q8_0 && kv_type != QWEN38_KV_F16) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int total_kv = base_pos + M;
    const int kv_per_split = pick_tree_kv_per_split(total_kv);
    const int actual_splits = (total_kv + kv_per_split - 1) / kv_per_split;
    const size_t req_ws = qwen38_flash_tree_attn_workspace_bytes(M, FA_Q_HEADS, FA_HEAD_DIM);
    const bool use_splitk = (workspace != nullptr && workspace_bytes >= req_ws && actual_splits > 1);
    const bool use_wmma = (total_kv > get_wmma_decode_min_ctx());

    if (use_wmma) {
        const int q_blocks = (M + 15) / 16;
        if (!use_splitk) {
            const dim3 grid(FA_KV_HEADS, q_blocks, 1);
            if (kv_type == QWEN38_KV_Q8_0) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_flash_tree_attn_decode_wmma<QWEN38_KV_Q8_0, false>),
                    grid, dim3(384), 0, s,
                    q_rot, gate, k_cache, v_cache, tree_mask,
                    attn_out, nullptr, nullptr, M, base_pos, total_kv
                );
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_flash_tree_attn_decode_wmma<QWEN38_KV_F16, false>),
                    grid, dim3(384), 0, s,
                    q_rot, gate, k_cache, v_cache, tree_mask,
                    attn_out, nullptr, nullptr, M, base_pos, total_kv
                );
            }
            return static_cast<int>(hipGetLastError());
        }

        const size_t part_o_bytes = align_up_256(static_cast<size_t>(actual_splits) * M * FA_Q_HEADS * FA_HEAD_DIM * sizeof(float));
        float* part_o = static_cast<float*>(workspace);
        float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace) + part_o_bytes);

        const dim3 grid(FA_KV_HEADS, q_blocks, actual_splits);
        if (kv_type == QWEN38_KV_Q8_0) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_flash_tree_attn_decode_wmma<QWEN38_KV_Q8_0, true>),
                grid, dim3(384), 0, s,
                q_rot, gate, k_cache, v_cache, tree_mask,
                nullptr, part_o, part_ml, M, base_pos, kv_per_split
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_flash_tree_attn_decode_wmma<QWEN38_KV_F16, true>),
                grid, dim3(384), 0, s,
                q_rot, gate, k_cache, v_cache, tree_mask,
                nullptr, part_o, part_ml, M, base_pos, kv_per_split
            );
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);

        hipLaunchKernelGGL(
            k_flash_tree_splitk_reduce,
            dim3(FA_Q_HEADS, M), dim3(FA_HEAD_DIM), 0, s,
            part_o, part_ml, gate, attn_out, M, actual_splits
        );
        return static_cast<int>(hipGetLastError());
    }

    if (!use_splitk) {
        if (M == 1) {
            const dim3 grid(1, FA_KV_HEADS, 1);
            if (kv_type == QWEN38_KV_Q8_0) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_flash_tree_attn_decode_fp32<QWEN38_KV_Q8_0, false, 64, 3>),
                    grid, dim3(64), 0, s,
                    q_rot, gate, k_cache, v_cache, tree_mask,
                    attn_out, nullptr, nullptr, M, base_pos, total_kv
                );
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_flash_tree_attn_decode_fp32<QWEN38_KV_F16, false, 64, 3>),
                    grid, dim3(64), 0, s,
                    q_rot, gate, k_cache, v_cache, tree_mask,
                    attn_out, nullptr, nullptr, M, base_pos, total_kv
                );
            }
        } else {
            const int q_blocks = (FA_GQA_RATIO * M + 31) / 32;
            const dim3 grid(q_blocks, FA_KV_HEADS, 1);
            if (kv_type == QWEN38_KV_Q8_0) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_flash_tree_attn_decode_fp32<QWEN38_KV_Q8_0, false, 256, 4>),
                    grid, dim3(256), 0, s,
                    q_rot, gate, k_cache, v_cache, tree_mask,
                    attn_out, nullptr, nullptr, M, base_pos, total_kv
                );
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_flash_tree_attn_decode_fp32<QWEN38_KV_F16, false, 256, 4>),
                    grid, dim3(256), 0, s,
                    q_rot, gate, k_cache, v_cache, tree_mask,
                    attn_out, nullptr, nullptr, M, base_pos, total_kv
                );
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t part_o_bytes = align_up_256(static_cast<size_t>(actual_splits) * M * FA_Q_HEADS * FA_HEAD_DIM * sizeof(float));
    float* part_o = static_cast<float*>(workspace);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace) + part_o_bytes);

    if (M == 1) {
        const dim3 grid(1, FA_KV_HEADS, actual_splits);
        if (kv_type == QWEN38_KV_Q8_0) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_flash_tree_attn_decode_fp32<QWEN38_KV_Q8_0, true, 64, 3>),
                grid, dim3(64), 0, s,
                q_rot, gate, k_cache, v_cache, tree_mask,
                nullptr, part_o, part_ml, M, base_pos, kv_per_split
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_flash_tree_attn_decode_fp32<QWEN38_KV_F16, true, 64, 3>),
                grid, dim3(64), 0, s,
                q_rot, gate, k_cache, v_cache, tree_mask,
                nullptr, part_o, part_ml, M, base_pos, kv_per_split
            );
        }
    } else {
        const int q_blocks = (FA_GQA_RATIO * M + 31) / 32;
        const dim3 grid(q_blocks, FA_KV_HEADS, actual_splits);
        if (kv_type == QWEN38_KV_Q8_0) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_flash_tree_attn_decode_fp32<QWEN38_KV_Q8_0, true, 256, 4>),
                grid, dim3(256), 0, s,
                q_rot, gate, k_cache, v_cache, tree_mask,
                nullptr, part_o, part_ml, M, base_pos, kv_per_split
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_flash_tree_attn_decode_fp32<QWEN38_KV_F16, true, 256, 4>),
                grid, dim3(256), 0, s,
                q_rot, gate, k_cache, v_cache, tree_mask,
                nullptr, part_o, part_ml, M, base_pos, kv_per_split
            );
        }
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(
        k_flash_tree_splitk_reduce,
        dim3(FA_Q_HEADS, M), dim3(FA_HEAD_DIM), 0, s,
        part_o, part_ml, gate, attn_out, M, actual_splits
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
