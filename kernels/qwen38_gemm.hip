#include "qwen38_gemm.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

// ============================================================================
// Internal Encapsulated Quantization Formats
// ============================================================================
struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "GGUF block_q8_0 must be 34 bytes");

// Unified Q8_1 group: 4 blocks of 32 elements = 128 elements in 144 bytes (16B aligned).
// Scales are stored directly in FP32 to avoid fp16 conversion overhead and scale loss.
struct alignas(16) q8_1_group {
    int32_t qs[32]; // block s (0..3) occupies qs[s*8 .. s*8+7] (16B aligned!)
    float d[4];     // FP32 scale for block s (0..3)
};
static_assert(sizeof(q8_1_group) == 144, "q8_1_group must be 144 bytes");

struct ArgmaxPair {
    float val;
    uint32_t id;
};
static_assert(sizeof(ArgmaxPair) == 8, "ArgmaxPair must be 8 bytes");

using Int4   = int __attribute__((ext_vector_type(4)));
using Int8   = int __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

constexpr int LM_PERSISTENT_WGS = 160; // 4 WGs/CU x 40 CUs on gfx1151
constexpr float NEG_INF_SAFE = -3.402823466e+38f; // -FLT_MAX, safe under -ffast-math

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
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

__device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ int32_t pack_q8_4(float x0, float x1, float x2, float x3, float inv_scale) {
    int32_t q0 = max(-127, min(127, __float2int_rn(x0 * inv_scale)));
    int32_t q1 = max(-127, min(127, __float2int_rn(x1 * inv_scale)));
    int32_t q2 = max(-127, min(127, __float2int_rn(x2 * inv_scale)));
    int32_t q3 = max(-127, min(127, __float2int_rn(x3 * inv_scale)));
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ bool better_pair(float v, uint32_t id, float best_v, uint32_t best_id) {
    return (v > best_v) || (v == best_v && id < best_id);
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
    return c;
#endif
}

// ============================================================================
// 1. RMSNorm, Q8_1 Quantization & Fused Norm / SwiGLU Kernels
// ============================================================================
__global__ __launch_bounds__(256)
void k_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int K,
    float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* row_x = x + size_t(m) * K;
    float* row_o = out + size_t(m) * K;

    float sum_sq = 0.0f;
    if ((K & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(row_x);
        const int n4 = K >> 2;
        for (int i = tid; i < n4; i += 256) {
            float4 v = x4[i];
            sum_sq = __fmaf_rn(v.x, v.x, sum_sq);
            sum_sq = __fmaf_rn(v.y, v.y, sum_sq);
            sum_sq = __fmaf_rn(v.z, v.z, sum_sq);
            sum_sq = __fmaf_rn(v.w, v.w, sum_sq);
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            float v = row_x[i];
            sum_sq = __fmaf_rn(v, v, sum_sq);
        }
    }

    sum_sq = wave32_sum(sum_sq);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[wave] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (wave == 0) {
        total = (lane < 8) ? s_sum[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / float(K) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    if ((K & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(row_x);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* o4 = reinterpret_cast<float4*>(row_o);
        const int n4 = K >> 2;
        for (int i = tid; i < n4; i += 256) {
            float4 vx = x4[i];
            float4 vw = w4[i];
            o4[i] = make_float4(
                vx.x * inv_rms * vw.x,
                vx.y * inv_rms * vw.y,
                vx.z * inv_rms * vw.z,
                vx.w * inv_rms * vw.w
            );
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            row_o[i] = row_x[i] * inv_rms * w[i];
        }
    }
}

// 1 wave (32 lanes) = 1 q8_1_group (4 blocks of 32 = 128 floats)
__global__ __launch_bounds__(256)
void k_quantize_q8_1(
    const float* __restrict__ x,
    q8_1_group* __restrict__ out,
    int M,
    int K,
    int row_groups
) {
    const int global_wave = (blockIdx.x * 8) + (threadIdx.x >> 5);
    const int total_groups = M * row_groups;
    if (global_wave >= total_groups) return;

    const int lane = threadIdx.x & 31;
    const int sub = lane >> 3;       // 0..3
    const int sub_lane = lane & 7;   // 0..7
    const int m = global_wave / row_groups;
    const int g = global_wave % row_groups;
    const int col = (g * 4 + sub) * 32 + sub_lane * 4;

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < K) {
        v = *reinterpret_cast<const float4*>(x + size_t(m) * K + col);
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = sub8_max(amax);

    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t packed = pack_q8_4(v.x, v.y, v.z, v.w, inv);

    q8_1_group& dst = out[size_t(m) * row_groups + g];
    dst.qs[sub * 8 + sub_lane] = packed;
    if (sub_lane == 0) dst.d[sub] = d;
}

// Fused optional residual add (in-place to hidden) + RMSNorm + Q8_1 quantize.
template<bool HAS_RESIDUAL>
__global__ __launch_bounds__(256)
void k_residual_rmsnorm_to_q8_1(
    float* __restrict__ hidden,
    const float* __restrict__ x_ro,       // used when !HAS_RESIDUAL
    const float* __restrict__ residual,   // used when HAS_RESIDUAL
    const float* __restrict__ w,
    q8_1_group* __restrict__ out,
    int K,
    int row_groups,
    float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane >> 3;
    const int sub_lane = lane & 7;

    float* h_row = HAS_RESIDUAL ? (hidden + size_t(m) * K) : nullptr;
    const float* x_row = HAS_RESIDUAL ? h_row : (x_ro + size_t(m) * K);
    const float* r_row = HAS_RESIDUAL ? (residual + size_t(m) * K) : nullptr;
    const int n4 = K >> 2;

    float sum_sq = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = reinterpret_cast<const float4*>(x_row)[i];
        if constexpr (HAS_RESIDUAL) {
            float4 r = reinterpret_cast<const float4*>(r_row)[i];
            v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
            reinterpret_cast<float4*>(h_row)[i] = v;
        }
        sum_sq = __fmaf_rn(v.x, v.x, sum_sq);
        sum_sq = __fmaf_rn(v.y, v.y, sum_sq);
        sum_sq = __fmaf_rn(v.z, v.z, sum_sq);
        sum_sq = __fmaf_rn(v.w, v.w, sum_sq);
    }

    sum_sq = wave32_sum(sum_sq);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[wave] = sum_sq;
    __syncthreads();

    if (wave == 0) {
        float total = (lane < 8) ? s_sum[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / float(K) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    q8_1_group* out_row = out + size_t(m) * row_groups;
    for (int g = wave; g < row_groups; g += 8) {
        const int col = (g * 4 + sub) * 32 + sub_lane * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < K) {
            float4 vx = *reinterpret_cast<const float4*>(x_row + col);
            float4 vw = *reinterpret_cast<const float4*>(w + col);
            v.x = vx.x * inv_rms * vw.x;
            v.y = vx.y * inv_rms * vw.y;
            v.z = vx.z * inv_rms * vw.z;
            v.w = vx.w * inv_rms * vw.w;
        }
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = sub8_max(amax);
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_row[g].qs[sub * 8 + sub_lane] = pack_q8_4(v.x, v.y, v.z, v.w, inv);
        if (sub_lane == 0) out_row[g].d[sub] = d;
    }
}

__global__ __launch_bounds__(256)
void k_swiglu_to_q8_1(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    q8_1_group* __restrict__ out,
    int M,
    int N,
    int row_groups
) {
    const int global_wave = (blockIdx.x * 8) + (threadIdx.x >> 5);
    const int total_groups = M * row_groups;
    if (global_wave >= total_groups) return;

    const int lane = threadIdx.x & 31;
    const int sub = lane >> 3;
    const int sub_lane = lane & 7;
    const int m = global_wave / row_groups;
    const int g = global_wave % row_groups;
    const int col = (g * 4 + sub) * 32 + sub_lane * 4;

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < N) {
        size_t off = size_t(m) * N + col;
        float4 vg = *reinterpret_cast<const float4*>(gate + off);
        float4 vu = *reinterpret_cast<const float4*>(up + off);
        v.x = silu_f32(vg.x) * vu.x;
        v.y = silu_f32(vg.y) * vu.y;
        v.z = silu_f32(vg.z) * vu.z;
        v.w = silu_f32(vg.w) * vu.w;
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = sub8_max(amax);
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    q8_1_group& dst = out[size_t(m) * row_groups + g];
    dst.qs[sub * 8 + sub_lane] = pack_q8_4(v.x, v.y, v.z, v.w, inv);
    if (sub_lane == 0) dst.d[sub] = d;
}

// ============================================================================
// 2. Prefill Single-Pass INT8 WMMA GEMM (Raw GGUF Q8_0 x Unified Q8_1)
//    Zero weight repack, zero split-K, ds_read_b128 aligned LDS, MALL-friendly.
// ============================================================================
template<int BM, int BN, int WAVES_M, int WAVES_N, int BK_BLOCKS>
__global__ __launch_bounds__(WAVES_M * WAVES_N * 32, 2)
void k_prefill_wmma(
    const block_q8_0* __restrict__ w_raw,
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

    // blockIdx.x = M tile, blockIdx.y = N tile -> consecutive M tiles share N weights in 32 MiB MALL!
    const int m_base = blockIdx.x * BM;
    const int n_base = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m = wave / WAVES_N;
    const int wave_n = wave % WAVES_N;

    // 48B padded stride (3 x Int4) -> 16B aligned ds_read_b128 + low bank conflicts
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
        const int g_base = kb0 >> 2;
        const int sub_base = kb0 & 3;
        // 1. Load A tile (16B aligned Int4 loads from unified q8_1_group)
        #pragma unroll
        for (int idx = tid; idx < BM * BK_BLOCKS; idx += THREADS) {
            const int m = idx / BK_BLOCKS;
            const int b = idx % BK_BLOCKS;
            const int gm = m_base + m;
            const int kb = kb0 + b;
            if (gm < M && kb < n_kb) {
                const int sub = (sub_base + b) & 3;
                const int g = g_base + ((sub_base + b) >> 2);
                const q8_1_group& grp = acts[size_t(gm) * row_groups + g];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                s_a_q[b][m][0] = qp[0];
                s_a_q[b][m][1] = qp[1];
                s_a_d[b][m] = grp.d[sub];
            } else {
                s_a_q[b][m][0] = {0, 0, 0, 0};
                s_a_q[b][m][1] = {0, 0, 0, 0};
                s_a_d[b][m] = 0.0f;
            }
        }
        // 2. Load raw GGUF Q8_0 W tile directly into LDS
        #pragma unroll
        for (int idx = tid; idx < BN * BK_BLOCKS; idx += THREADS) {
            const int r = idx / BK_BLOCKS;
            const int b = idx % BK_BLOCKS;
            const int gr = n_base + r;
            const int kb = kb0 + b;
            if (gr < N && kb < n_kb) {
                const block_q8_0& wb = w_raw[size_t(gr) * n_kb + kb];
                int32_t tmp[8];
                __builtin_memcpy(tmp, wb.qs, 32);
                s_w_q[b][r][0] = {tmp[0], tmp[1], tmp[2], tmp[3]};
                s_w_q[b][r][1] = {tmp[4], tmp[5], tmp[6], tmp[7]};
                s_w_d[b][r] = fp16_to_f32(wb.d);
            } else {
                s_w_q[b][r][0] = {0, 0, 0, 0};
                s_w_q[b][r][1] = {0, 0, 0, 0};
                s_w_d[b][r] = 0.0f;
            }
        }
        __syncthreads();

        // 3. Interleaved INT8 WMMA compute + FP32 scale-FMA (register-lean: ~125 VGPRs -> occ 10!)
        #pragma unroll
        for (int b = 0; b < BK_BLOCKS; ++b) {
            Int4 af0[WM], af1[WM];
            Float8 sa[WM];
            #pragma unroll
            for (int tm = 0; tm < WM; ++tm) {
                const int am_base = (wave_m * WM + tm) * 16;
                const int am = am_base + lane16;
                af0[tm] = s_a_q[b][am][0];
                af1[tm] = s_a_q[b][am][1];
                #pragma unroll
                for (int j = 0; j < 8; ++j) sa[tm][j] = s_a_d[b][am_base + 2 * j + lane_hi];
            }

            // Pipeline WM tiles per tn: loads 1 W tile at a time, interleaves WMMA, saves ~75 VGPRs!
            #pragma unroll
            for (int tn = 0; tn < WN; ++tn) {
                const int wn = (wave_n * WN + tn) * 16 + lane16;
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
                        acc[tm][tn][j] = __fmaf_rn(sa[tm][j] * sw, float(dots[tm][j]), acc[tm][tn][j]);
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
                        size_t off = size_t(gm) * N + gn;
                        if (add_residual) out[off] += acc[tm][tn][j];
                        else              out[off]  = acc[tm][tn][j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3A. Decode Verify High-BW sudot4 GEMM (2 rows/wave, WAVES waves/WG)
//     - WAVES=8  (256t, 16 rows/WG): default high-BW path
//     - WAVES=16 (512t, 32 rows/WG): halves activation L2 reloads for large-K (e.g. ffn_down 17408x5120)!
// ============================================================================
template<int M_MAX, int WAVES = 8>
__global__ __launch_bounds__(WAVES * 32)
void k_decode_sudot4(
    const block_q8_0* __restrict__ w_raw,
    const q8_1_group* __restrict__ acts,
    float* __restrict__ out,
    int M,
    int N,
    int n_kb,
    int row_groups,
    int add_residual
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5; // 0..WAVES-1
    const int row = (blockIdx.x * WAVES + wave) * 2;
    const bool has0 = (row < N);
    const bool has1 = (row + 1 < N);

    __shared__ int32_t a_q[M_MAX][8][32];
    __shared__ float   a_d[M_MAX][32];

    float sum0[M_MAX];
    float sum1[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

    for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
        const int kb = kb0 + lane;
        const int g = kb >> 2;
        const int sub = kb & 3;

        // Cooperative LDS staging of M tokens (16B aligned Int4 loads from q8_1_group)
        #pragma unroll
        for (int t = wave; t < M_MAX; t += WAVES) {
            if (t < M && kb < n_kb) {
                const q8_1_group& grp = acts[size_t(t) * row_groups + g];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                Int4 q0 = qp[0], q1 = qp[1];
                a_q[t][0][lane] = q0[0]; a_q[t][1][lane] = q0[1];
                a_q[t][2][lane] = q0[2]; a_q[t][3][lane] = q0[3];
                a_q[t][4][lane] = q1[0]; a_q[t][5][lane] = q1[1];
                a_q[t][6][lane] = q1[2]; a_q[t][7][lane] = q1[3];
                a_d[t][lane] = grp.d[sub];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_q[t][j][lane] = 0;
                a_d[t][lane] = 0.0f;
            }
        }

        // Overlap global weight DRAM reads with barrier!
        int32_t w0[8] = {}, w1[8] = {};
        float s0 = 0.0f, s1 = 0.0f;
        if (kb < n_kb) {
            if (has0) {
                const block_q8_0& b0 = w_raw[size_t(row) * n_kb + kb];
                __builtin_memcpy(w0, b0.qs, 32);
                s0 = fp16_to_f32(b0.d);
            }
            if (has1) {
                const block_q8_0& b1 = w_raw[size_t(row + 1) * n_kb + kb];
                __builtin_memcpy(w1, b1.qs, 32);
                s1 = fp16_to_f32(b1.d);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            const float sa = a_d[t][lane];
            int32_t d0 = 0, d1 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int32_t aw = a_q[t][j][lane];
                d0 = dot4_i8(w0[j], aw, d0);
                d1 = dot4_i8(w1[j], aw, d1);
            }
            sum0[t] = __fmaf_rn(s0 * sa, float(d0), sum0[t]);
            sum1[t] = __fmaf_rn(s1 * sa, float(d1), sum1[t]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float v0 = wave32_sum(sum0[t]);
            const float v1 = wave32_sum(sum1[t]);
            if (lane == 0) {
                if (has0) {
                    size_t off0 = size_t(t) * N + row;
                    if (add_residual) out[off0] += v0;
                    else              out[off0]  = v0;
                }
                if (has1) {
                    size_t off1 = size_t(t) * N + row + 1;
                    if (add_residual) out[off1] += v1;
                    else              out[off1]  = v1;
                }
            }
        }
    }
}

// ============================================================================
// 3B. Multi-Matrix Fused Decode Projection (up to 4 matrices sharing x_q8_1)
// ============================================================================
struct MultiMatArgs {
    const block_q8_0* w[4];
    float* out[4];
    int n_rows[4];
    int wg_start[4];
    int n_mats;
};

template<int M_MAX>
__global__ __launch_bounds__(256)
void k_decode_multi_sudot4(
    MultiMatArgs args,
    const q8_1_group* __restrict__ acts,
    int M,
    int n_kb,
    int row_groups
) {
    // Select which matrix owns this WG (each matrix starts at a WG boundary -> zero divergence!)
    int mat = 0;
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < args.n_mats && int(blockIdx.x) >= args.wg_start[i]) {
            mat = i;
        }
    }
    const block_q8_0* __restrict__ w_raw = args.w[mat];
    float* __restrict__ out = args.out[mat];
    const int N = args.n_rows[mat];
    const int local_wg = int(blockIdx.x) - args.wg_start[mat];

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int row = (local_wg * 8 + wave) * 2;
    const bool has0 = (row < N);
    const bool has1 = (row + 1 < N);

    __shared__ int32_t a_q[M_MAX][8][32];
    __shared__ float   a_d[M_MAX][32];

    float sum0[M_MAX];
    float sum1[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

    for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
        const int kb = kb0 + lane;
        const int g = kb >> 2;
        const int sub = kb & 3;

        #pragma unroll
        for (int t = wave; t < M_MAX; t += 8) {
            if (t < M && kb < n_kb) {
                const q8_1_group& grp = acts[size_t(t) * row_groups + g];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                Int4 q0 = qp[0], q1 = qp[1];
                a_q[t][0][lane] = q0[0]; a_q[t][1][lane] = q0[1];
                a_q[t][2][lane] = q0[2]; a_q[t][3][lane] = q0[3];
                a_q[t][4][lane] = q1[0]; a_q[t][5][lane] = q1[1];
                a_q[t][6][lane] = q1[2]; a_q[t][7][lane] = q1[3];
                a_d[t][lane] = grp.d[sub];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_q[t][j][lane] = 0;
                a_d[t][lane] = 0.0f;
            }
        }

        int32_t w0[8] = {}, w1[8] = {};
        float s0 = 0.0f, s1 = 0.0f;
        if (kb < n_kb) {
            if (has0) {
                const block_q8_0& b0 = w_raw[size_t(row) * n_kb + kb];
                __builtin_memcpy(w0, b0.qs, 32);
                s0 = fp16_to_f32(b0.d);
            }
            if (has1) {
                const block_q8_0& b1 = w_raw[size_t(row + 1) * n_kb + kb];
                __builtin_memcpy(w1, b1.qs, 32);
                s1 = fp16_to_f32(b1.d);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            const float sa = a_d[t][lane];
            int32_t d0 = 0, d1 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int32_t aw = a_q[t][j][lane];
                d0 = dot4_i8(w0[j], aw, d0);
                d1 = dot4_i8(w1[j], aw, d1);
            }
            sum0[t] = __fmaf_rn(s0 * sa, float(d0), sum0[t]);
            sum1[t] = __fmaf_rn(s1 * sa, float(d1), sum1[t]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float v0 = wave32_sum(sum0[t]);
            const float v1 = wave32_sum(sum1[t]);
            if (lane == 0) {
                if (has0) out[size_t(t) * N + row] = v0;
                if (has1) out[size_t(t) * N + row + 1] = v1;
            }
        }
    }
}

// ============================================================================
// 3C. Fused FFN Gate + Up + SwiGLU -> Q8_1 Decode Kernel (M = 1..24)
//     Each WG computes 32 contiguous rows (1 Q8_1 sub-block), ZERO FP32 gate/up writes!
//     - For M <= 16: 16 waves (512 threads), 2 rows/wave (both gate & up) -> 128 VGPRs clean
//     - For 17..24:  32 waves (1024 threads), 1 row/wave (both gate & up) -> zero spills!
// ============================================================================
template<int M_MAX, int WAVES>
__global__ __launch_bounds__(WAVES * 32)
void k_ffn_gate_up_swiglu_q8(
    const block_q8_0* __restrict__ w_gate,
    const block_q8_0* __restrict__ w_up,
    const q8_1_group* __restrict__ acts,
    q8_1_group* __restrict__ out_q8,
    int M,
    int N_ff,
    int n_kb,
    int in_row_groups,
    int out_row_groups
) {
    static_assert(WAVES == 16 || WAVES == 32);
    constexpr int ROWS_PER_WAVE = 32 / WAVES; // 2 (WAVES=16) or 1 (WAVES=32)

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int out_blk = blockIdx.x; // 0 .. N_ff/32 - 1
    const int row_base = out_blk * 32;
    const int row0 = row_base + wave * ROWS_PER_WAVE;

    __shared__ int32_t a_q[M_MAX][8][32];
    __shared__ float   a_d[M_MAX][32];
    __shared__ float   s_swiglu[M_MAX][33]; // +1 pad for zero bank conflicts
    __shared__ int8_t  s_q_bytes[M_MAX][32];

    float g_acc[ROWS_PER_WAVE][M_MAX];
    float u_acc[ROWS_PER_WAVE][M_MAX];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            g_acc[r][t] = 0.0f;
            u_acc[r][t] = 0.0f;
        }
    }

    for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
        const int kb = kb0 + lane;
        const int g = kb >> 2;
        const int sub = kb & 3;

        // Waves 0..M_MAX-1 cooperatively stage activations (1 wave per token when M_MAX <= WAVES!)
        if (wave < M_MAX) {
            if (wave < M && kb < n_kb) {
                const q8_1_group& grp = acts[size_t(wave) * in_row_groups + g];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                Int4 q0 = qp[0], q1 = qp[1];
                a_q[wave][0][lane] = q0[0]; a_q[wave][1][lane] = q0[1];
                a_q[wave][2][lane] = q0[2]; a_q[wave][3][lane] = q0[3];
                a_q[wave][4][lane] = q1[0]; a_q[wave][5][lane] = q1[1];
                a_q[wave][6][lane] = q1[2]; a_q[wave][7][lane] = q1[3];
                a_d[wave][lane] = grp.d[sub];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_q[wave][j][lane] = 0;
                a_d[wave][lane] = 0.0f;
            }
        }
        // If M_MAX > WAVES (never happens because WAVES=16 for M<=16 and WAVES=32 for M<=24)

        // Load gate & up weights in parallel with barrier!
        int32_t wg[ROWS_PER_WAVE][8], wu[ROWS_PER_WAVE][8];
        float sg[ROWS_PER_WAVE], su[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int gr = row0 + r;
            if (kb < n_kb && gr < N_ff) {
                const block_q8_0& bg = w_gate[size_t(gr) * n_kb + kb];
                const block_q8_0& bu = w_up[size_t(gr) * n_kb + kb];
                __builtin_memcpy(wg[r], bg.qs, 32);
                __builtin_memcpy(wu[r], bu.qs, 32);
                sg[r] = fp16_to_f32(bg.d);
                su[r] = fp16_to_f32(bu.d);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) { wg[r][j] = 0; wu[r][j] = 0; }
                sg[r] = 0.0f; su[r] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            const float sa = a_d[t][lane];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                int32_t dg = 0, du = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t aw = a_q[t][j][lane];
                    dg = dot4_i8(wg[r][j], aw, dg);
                    du = dot4_i8(wu[r][j], aw, du);
                }
                g_acc[r][t] = __fmaf_rn(sg[r] * sa, float(dg), g_acc[r][t]);
                u_acc[r][t] = __fmaf_rn(su[r] * sa, float(du), u_acc[r][t]);
            }
        }
        __syncthreads();
    }

    // Reduce along K, compute SwiGLU in registers, stage 32 outputs/token to LDS
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int local_r = wave * ROWS_PER_WAVE + r;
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

    // Waves 0..M-1 each quantize 1 full 32-element block -> write directly to out_q8!
    if (wave < M) {
        const float v = s_swiglu[wave][lane];
        const float amax = wave32_max(fabsf(v));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int8_t q = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))));
        s_q_bytes[wave][lane] = q;
        __builtin_amdgcn_wave_barrier();

        const int out_g = out_blk >> 2;
        const int out_sub = out_blk & 3;
        q8_1_group& dst = out_q8[size_t(wave) * out_row_groups + out_g];
        if (lane < 8) {
            dst.qs[out_sub * 8 + lane] = reinterpret_cast<const int32_t*>(s_q_bytes[wave])[lane];
        }
        if (lane == 0) {
            dst.d[out_sub] = d;
        }
    }
}

// ============================================================================
// 3D. Fused Target LM-Head + GPU Greedy Argmax (Persistent 160 WGs, ZERO logits write)
// ============================================================================
template<int M_MAX>
__global__ __launch_bounds__(256)
void k_lm_head_argmax_stage1(
    const block_q8_0* __restrict__ w_out,
    const q8_1_group* __restrict__ acts,
    ArgmaxPair* __restrict__ partials, // [M][LM_PERSISTENT_WGS]
    int M,
    int V,
    int n_kb,
    int row_groups
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5; // 0..7
    const int wg = blockIdx.x;

    __shared__ int32_t  a_q[M_MAX][8][32];
    __shared__ float    a_d[M_MAX][32];
    // Keep per-wave running argmax in LDS (not live VGPRs!) to save 2*M_MAX VGPRs!
    __shared__ float    s_v[M_MAX][8];
    __shared__ uint32_t s_id[M_MAX][8];

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            s_v[t][wave] = NEG_INF_SAFE;
            s_id[t][wave] = 0xFFFFFFFFu;
        }
    }

    const int stride_rows = gridDim.x * 16;
    for (int row_base = wg * 16; row_base < V; row_base += stride_rows) {
        const int row = row_base + wave * 2;
        const bool has0 = (row < V);
        const bool has1 = (row + 1 < V);

        float sum0[M_MAX];
        float sum1[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

        for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
            const int kb = kb0 + lane;
            const int g = kb >> 2;
            const int sub = kb & 3;

            #pragma unroll
            for (int t = wave; t < M_MAX; t += 8) {
                if (t < M && kb < n_kb) {
                    const q8_1_group& grp = acts[size_t(t) * row_groups + g];
                    const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                    Int4 q0 = qp[0], q1 = qp[1];
                    a_q[t][0][lane] = q0[0]; a_q[t][1][lane] = q0[1];
                    a_q[t][2][lane] = q0[2]; a_q[t][3][lane] = q0[3];
                    a_q[t][4][lane] = q1[0]; a_q[t][5][lane] = q1[1];
                    a_q[t][6][lane] = q1[2]; a_q[t][7][lane] = q1[3];
                    a_d[t][lane] = grp.d[sub];
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) a_q[t][j][lane] = 0;
                    a_d[t][lane] = 0.0f;
                }
            }

            int32_t w0[8] = {}, w1[8] = {};
            float s0 = 0.0f, s1 = 0.0f;
            if (kb < n_kb) {
                if (has0) {
                    const block_q8_0& b0 = w_out[size_t(row) * n_kb + kb];
                    __builtin_memcpy(w0, b0.qs, 32);
                    s0 = fp16_to_f32(b0.d);
                }
                if (has1) {
                    const block_q8_0& b1 = w_out[size_t(row + 1) * n_kb + kb];
                    __builtin_memcpy(w1, b1.qs, 32);
                    s1 = fp16_to_f32(b1.d);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                const float sa = a_d[t][lane];
                int32_t d0 = 0, d1 = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t aw = a_q[t][j][lane];
                    d0 = dot4_i8(w0[j], aw, d0);
                    d1 = dot4_i8(w1[j], aw, d1);
                }
                sum0[t] = __fmaf_rn(s0 * sa, float(d0), sum0[t]);
                sum1[t] = __fmaf_rn(s1 * sa, float(d1), sum1[t]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v0 = wave32_sum(sum0[t]);
                const float v1 = wave32_sum(sum1[t]);
                if (lane == 0) {
                    float bv = s_v[t][wave];
                    uint32_t bi = s_id[t][wave];
                    if (has0 && better_pair(v0, uint32_t(row), bv, bi)) {
                        bv = v0;
                        bi = uint32_t(row);
                    }
                    if (has1 && better_pair(v1, uint32_t(row + 1), bv, bi)) {
                        bv = v1;
                        bi = uint32_t(row + 1);
                    }
                    s_v[t][wave] = bv;
                    s_id[t][wave] = bi;
                }
            }
        }
    }

    // WG reduce across the 8 waves
    __syncthreads();

    if (wave == 0) {
        for (int t = lane; t < M; t += 32) {
            float bv = NEG_INF_SAFE;
            uint32_t bi = 0xFFFFFFFFu;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (better_pair(s_v[t][w], s_id[t][w], bv, bi)) {
                    bv = s_v[t][w];
                    bi = s_id[t][w];
                }
            }
            partials[size_t(t) * gridDim.x + wg] = {bv, bi};
        }
    }
}

// Final 1-wave-per-token reduce over LM_PERSISTENT_WGS partials
__global__ __launch_bounds__(32)
void k_lm_head_argmax_stage2(
    const ArgmaxPair* __restrict__ partials,
    uint32_t* __restrict__ out_ids,
    int n_partials
) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const ArgmaxPair* row = partials + size_t(t) * n_partials;

    float bv = NEG_INF_SAFE;
    uint32_t bi = 0xFFFFFFFFu;
    for (int i = lane; i < n_partials; i += 32) {
        ArgmaxPair p = row[i];
        if (better_pair(p.val, p.id, bv, bi)) {
            bv = p.val;
            bi = p.id;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        uint32_t oi = __shfl_xor(bi, off, 32);
        if (better_pair(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) out_ids[t] = bi;
}

// Standalone fast GPU argmax over already-materialized logits [M, V] (used when out_logits_opt != NULL)
__global__ __launch_bounds__(256)
void k_logits_argmax_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int V
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + size_t(m) * V;

    float bv = NEG_INF_SAFE;
    uint32_t bi = 0xFFFFFFFFu;
    for (int i = tid; i < V; i += 256) {
        float v = row[i];
        if (better_pair(v, uint32_t(i), bv, bi)) {
            bv = v;
            bi = uint32_t(i);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        uint32_t oi = __shfl_xor(bi, off, 32);
        if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    if (lane == 0) { s_v[wave] = bv; s_i[wave] = bi; }
    __syncthreads();
    if (wave == 0) {
        bv = (lane < 8) ? s_v[lane] : NEG_INF_SAFE;
        bi = (lane < 8) ? s_i[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            uint32_t oi = __shfl_xor(bi, off, 32);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[m] = bi;
    }
}

// ============================================================================
// 3E. Fused DFlash2 Draft LM-Head + Exact GPU Top-16 (Persistent 160 WGs, ZERO logits write)
// ============================================================================
template<int M_MAX>
__global__ __launch_bounds__(256)
void k_draft_lm_head_top16_stage1(
    const block_q8_0* __restrict__ w_out,
    const q8_1_group* __restrict__ acts,
    ArgmaxPair* __restrict__ partials, // [M][LM_PERSISTENT_WGS][16]
    int M,
    int V,
    int n_kb,
    int row_groups
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int tid = threadIdx.x;
    const int wg = blockIdx.x;

    __shared__ int32_t  a_q[M_MAX][8][32];
    __shared__ float    a_d[M_MAX][32];
    __shared__ float    s_top_v[M_MAX][16];
    __shared__ uint32_t s_top_id[M_MAX][16];
    __shared__ float    s_cand_v[M_MAX][16];
    __shared__ uint32_t s_cand_id[M_MAX][16];
    __shared__ int      s_any_hit[M_MAX];

    // Initialize top-16 table in LDS
    for (int idx = tid; idx < M_MAX * 16; idx += 256) {
        int t = idx >> 4;
        int k = idx & 15;
        s_top_v[t][k] = NEG_INF_SAFE;
        s_top_id[t][k] = 0xFFFFFFFFu;
    }
    if (tid < M_MAX) s_any_hit[tid] = 0;
    __syncthreads();

    const int stride_rows = gridDim.x * 16;
    for (int row_base = wg * 16; row_base < V; row_base += stride_rows) {
        const int row = row_base + wave * 2;
        const bool has0 = (row < V);
        const bool has1 = (row + 1 < V);

        float sum0[M_MAX];
        float sum1[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

        for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
            const int kb = kb0 + lane;
            const int g = kb >> 2;
            const int sub = kb & 3;

            #pragma unroll
            for (int t = wave; t < M_MAX; t += 8) {
                if (t < M && kb < n_kb) {
                    const q8_1_group& grp = acts[size_t(t) * row_groups + g];
                    const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                    Int4 q0 = qp[0], q1 = qp[1];
                    a_q[t][0][lane] = q0[0]; a_q[t][1][lane] = q0[1];
                    a_q[t][2][lane] = q0[2]; a_q[t][3][lane] = q0[3];
                    a_q[t][4][lane] = q1[0]; a_q[t][5][lane] = q1[1];
                    a_q[t][6][lane] = q1[2]; a_q[t][7][lane] = q1[3];
                    a_d[t][lane] = grp.d[sub];
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) a_q[t][j][lane] = 0;
                    a_d[t][lane] = 0.0f;
                }
            }

            int32_t w0[8] = {}, w1[8] = {};
            float s0 = 0.0f, s1 = 0.0f;
            if (kb < n_kb) {
                if (has0) {
                    const block_q8_0& b0 = w_out[size_t(row) * n_kb + kb];
                    __builtin_memcpy(w0, b0.qs, 32);
                    s0 = fp16_to_f32(b0.d);
                }
                if (has1) {
                    const block_q8_0& b1 = w_out[size_t(row + 1) * n_kb + kb];
                    __builtin_memcpy(w1, b1.qs, 32);
                    s1 = fp16_to_f32(b1.d);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                const float sa = a_d[t][lane];
                int32_t d0 = 0, d1 = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t aw = a_q[t][j][lane];
                    d0 = dot4_i8(w0[j], aw, d0);
                    d1 = dot4_i8(w1[j], aw, d1);
                }
                sum0[t] = __fmaf_rn(s0 * sa, float(d0), sum0[t]);
                sum1[t] = __fmaf_rn(s1 * sa, float(d1), sum1[t]);
            }
            __syncthreads();
        }

        // Threshold-filtered top-16 update: >95% of rows fail threshold immediately!
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v0 = wave32_sum(sum0[t]);
                const float v1 = wave32_sum(sum1[t]);
                if (lane == 0) {
                    const float thr_v = s_top_v[t][15];
                    const uint32_t thr_id = s_top_id[t][15];
                    const bool ok0 = has0 && better_pair(v0, uint32_t(row), thr_v, thr_id);
                    const bool ok1 = has1 && better_pair(v1, uint32_t(row + 1), thr_v, thr_id);
                    s_cand_v[t][2 * wave]     = ok0 ? v0 : NEG_INF_SAFE;
                    s_cand_id[t][2 * wave]    = ok0 ? uint32_t(row) : 0xFFFFFFFFu;
                    s_cand_v[t][2 * wave + 1] = ok1 ? v1 : NEG_INF_SAFE;
                    s_cand_id[t][2 * wave + 1]= ok1 ? uint32_t(row + 1) : 0xFFFFFFFFu;
                    if (ok0 || ok1) s_any_hit[t] = 1;
                }
            }
        }
        __syncthreads();

        // Parallel per-token insertion (1 wave per token; only runs when s_any_hit[t] != 0!)
        if (lane == 0) {
            for (int t = wave; t < M; t += 8) {
                if (s_any_hit[t]) {
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const float cv = s_cand_v[t][c];
                        const uint32_t cid = s_cand_id[t][c];
                        if (better_pair(cv, cid, s_top_v[t][15], s_top_id[t][15])) {
                            int pos = 15;
                            while (pos > 0 && better_pair(cv, cid, s_top_v[t][pos - 1], s_top_id[t][pos - 1])) {
                                s_top_v[t][pos] = s_top_v[t][pos - 1];
                                s_top_id[t][pos] = s_top_id[t][pos - 1];
                                --pos;
                            }
                            s_top_v[t][pos] = cv;
                            s_top_id[t][pos] = cid;
                        }
                    }
                    s_any_hit[t] = 0;
                }
            }
        }
        __syncthreads();
    }

    // Write this WG's exact top-16 per token to workspace
    for (int idx = tid; idx < M * 16; idx += 256) {
        const int t = idx >> 4;
        const int k = idx & 15;
        partials[(size_t(t) * gridDim.x + wg) * 16 + k] = {s_top_v[t][k], s_top_id[t][k]};
    }
}

// Final exact top-16 merge: 1 wave (32 threads) per token over (n_wgs * 16) candidates.
// For n_wgs = 160 -> 2,560 candidates = 80 items/lane (100% register-held!).
__global__ __launch_bounds__(32)
void k_draft_lm_head_top16_stage2(
    const ArgmaxPair* __restrict__ partials, // [M][n_wgs * 16]
    uint32_t* __restrict__ out_ids,          // [M][16]
    float* __restrict__ out_vals,            // [M][16]
    int n_candidates
) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const ArgmaxPair* row = partials + size_t(t) * n_candidates;

    // n_candidates = 160 * 16 = 2560 -> 80 per lane. Store in LDS (2560 * 8 = 20 KiB) for safe arbitrary n_candidates!
    __shared__ float    s_v[LM_PERSISTENT_WGS * 16];
    __shared__ uint32_t s_id[LM_PERSISTENT_WGS * 16];

    float    loc_v = NEG_INF_SAFE;
    uint32_t loc_id = 0xFFFFFFFFu;
    int      loc_pos = -1;
    for (int i = lane; i < n_candidates; i += 32) {
        ArgmaxPair p = row[i];
        s_v[i] = p.val;
        s_id[i] = p.id;
        if (better_pair(p.val, p.id, loc_v, loc_id)) {
            loc_v = p.val;
            loc_id = p.id;
            loc_pos = i;
        }
    }

    #pragma unroll
    for (int rank = 0; rank < 16; ++rank) {
        float    bv = loc_v;
        uint32_t bi = loc_id;
        int      bpos = loc_pos;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float    ov = __shfl_xor(bv, off, 32);
            uint32_t oi = __shfl_xor(bi, off, 32);
            int      opos = __shfl_xor(bpos, off, 32);
            if (better_pair(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bpos = opos;
            }
        }
        if (lane == 0) {
            out_ids[size_t(t) * 16 + rank] = bi;
            out_vals[size_t(t) * 16 + rank] = bv;
        }
        // Only the winning lane invalidates its entry and refreshes its local max!
        if (loc_pos == bpos && bpos >= 0) {
            s_v[bpos] = NEG_INF_SAFE;
            s_id[bpos] = 0xFFFFFFFFu;
            loc_v = NEG_INF_SAFE;
            loc_id = 0xFFFFFFFFu;
            loc_pos = -1;
            for (int i = lane; i < n_candidates; i += 32) {
                float v = s_v[i];
                uint32_t id = s_id[i];
                if (better_pair(v, id, loc_v, loc_id)) {
                    loc_v = v;
                    loc_id = id;
                    loc_pos = i;
                }
            }
        }
    }
}

// Helper to dispatch bucketed M_MAX in 1..24 cleanly
template<typename Fn>
int dispatch_decode_m(int M, Fn fn) {
    if (M <= 1)       return fn(std::integral_constant<int, 1>{});
    else if (M <= 4)  return fn(std::integral_constant<int, 4>{});
    else if (M == 7)  return fn(std::integral_constant<int, 7>{});
    else if (M <= 8)  return fn(std::integral_constant<int, 8>{});
    else if (M <= 12) return fn(std::integral_constant<int, 12>{});
    else if (M <= 16) return fn(std::integral_constant<int, 16>{});
    else if (M <= 20) return fn(std::integral_constant<int, 20>{});
    else              return fn(std::integral_constant<int, 24>{});
}

inline int launch_wmma_prefill(
    const void* w_q8_0,
    const void* x_q8_1,
    float* out_f32,
    int M,
    int N,
    int K,
    int add_residual,
    hipStream_t st
) {
    const int n_kb = K / 32;
    const int row_groups = (K + 127) / 128;
    const auto* w = static_cast<const block_q8_0*>(w_q8_0);
    const auto* a = static_cast<const q8_1_group*>(x_q8_1);

    if (N <= 64) {
        // Small N (e.g., ssm_alpha/beta N=48): 32x64 (2x2 waves = 128t, BK=2) saturates CUs!
        dim3 grid((M + 31) / 32, (N + 63) / 64);
        hipLaunchKernelGGL((k_prefill_wmma<32, 64, 2, 2, 2>), grid, dim3(128), 0, st,
                           w, a, out_f32, M, N, n_kb, row_groups, add_residual);
    } else if (M < 256) {
        // Medium M (25..255): 32x128 (1x4 waves = 128t, BK=2) minimizes M padding!
        dim3 grid((M + 31) / 32, (N + 127) / 128);
        hipLaunchKernelGGL((k_prefill_wmma<32, 128, 1, 4, 2>), grid, dim3(128), 0, st,
                           w, a, out_f32, M, N, n_kb, row_groups, add_residual);
    } else {
        // M >= 256 (e.g. M=512, 1024): 128x128 (4x2w=256t, BK=2, 154 VGPR, occ=8)
        dim3 grid((M + 127) / 128, (N + 127) / 128);
        hipLaunchKernelGGL((k_prefill_wmma<128, 128, 4, 2, 2>), grid, dim3(256), 0, st,
                           w, a, out_f32, M, N, n_kb, row_groups, add_residual);
    }
    return static_cast<int>(hipGetLastError());
}

} // namespace

// ============================================================================
// Extern "C" Public API Implementation
// ============================================================================
extern "C" {

size_t qwen38_q8_1_row_bytes(int K) {
    if (K <= 0) return 0;
    return size_t((K + 127) / 128) * sizeof(q8_1_group);
}

size_t qwen38_q8_1_decode_bytes(int M, int K) {
    if (M <= 0 || K <= 0) return 0;
    return size_t(M) * qwen38_q8_1_row_bytes(K);
}

size_t qwen38_q8_1_prefill_bytes(int M, int K) {
    return qwen38_q8_1_decode_bytes(M, K);
}

size_t qwen38_lm_head_argmax_workspace_bytes(int M, int V) {
    (void)V;
    if (M <= 0) return 0;
    return size_t(M) * LM_PERSISTENT_WGS * sizeof(ArgmaxPair);
}

size_t qwen38_draft_lm_head_top16_workspace_bytes(int M, int V) {
    (void)V;
    if (M <= 0) return 0;
    return size_t(M) * LM_PERSISTENT_WGS * 16 * sizeof(ArgmaxPair);
}

int qwen38_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int M,
    int K,
    float eps,
    qwen38_stream_t stream
) {
    if (M <= 0 || K <= 0) return 0;
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_rmsnorm_f32, dim3(M), dim3(256), 0, st, x, w, out, K, eps);
    return static_cast<int>(hipGetLastError());
}

int qwen38_quantize_q8_1(
    const float* x,
    void* out_q8_1,
    int M,
    int K,
    qwen38_stream_t stream
) {
    if (M <= 0 || K <= 0) return 0;
    if ((K & 31) != 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int row_groups = (K + 127) / 128;
    const int total_groups = M * row_groups;
    const int grid = (total_groups + 7) / 8; // 8 waves/WG, 1 group/wave
    hipLaunchKernelGGL(k_quantize_q8_1, dim3(grid), dim3(256), 0, st,
                       x, static_cast<q8_1_group*>(out_q8_1), M, K, row_groups);
    return static_cast<int>(hipGetLastError());
}

int qwen38_rmsnorm_to_q8_1(
    const float* x,
    const float* w,
    void* out_q8_1,
    int M,
    int K,
    float eps,
    qwen38_stream_t stream
) {
    if (M <= 0 || K <= 0) return 0;
    if ((K & 31) != 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int row_groups = (K + 127) / 128;
    hipLaunchKernelGGL((k_residual_rmsnorm_to_q8_1<false>), dim3(M), dim3(256), 0, st,
                       nullptr, x, nullptr, w, static_cast<q8_1_group*>(out_q8_1), K, row_groups, eps);
    return static_cast<int>(hipGetLastError());
}

int qwen38_residual_rmsnorm_to_q8_1(
    float* hidden,
    const float* residual_add,
    const float* w,
    void* out_q8_1,
    int M,
    int K,
    float eps,
    qwen38_stream_t stream
) {
    if (M <= 0 || K <= 0) return 0;
    if ((K & 31) != 0) return static_cast<int>(hipErrorInvalidValue);
    if (residual_add == nullptr) {
        return qwen38_rmsnorm_to_q8_1(hidden, w, out_q8_1, M, K, eps, stream);
    }
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int row_groups = (K + 127) / 128;
    hipLaunchKernelGGL((k_residual_rmsnorm_to_q8_1<true>), dim3(M), dim3(256), 0, st,
                       hidden, nullptr, residual_add, w, static_cast<q8_1_group*>(out_q8_1), K, row_groups, eps);
    return static_cast<int>(hipGetLastError());
}

int qwen38_swiglu_to_q8_1_prefill(
    const float* gate_f32,
    const float* up_f32,
    void* out_q8_1,
    int M,
    int N,
    qwen38_stream_t stream
) {
    if (M <= 0 || N <= 0) return 0;
    if ((N & 31) != 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int row_groups = (N + 127) / 128;
    const int total_groups = M * row_groups;
    const int grid = (total_groups + 7) / 8;
    hipLaunchKernelGGL(k_swiglu_to_q8_1, dim3(grid), dim3(256), 0, st,
                       gate_f32, up_f32, static_cast<q8_1_group*>(out_q8_1), M, N, row_groups);
    return static_cast<int>(hipGetLastError());
}

int qwen38_gemm_q8_prefill(
    const void* w_q8_0,
    const void* x_q8_1,
    float* out_f32,
    int M,
    int N,
    int K,
    int add_residual,
    qwen38_stream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((K & 31) != 0) return static_cast<int>(hipErrorInvalidValue);
    if (M <= 24) {
        return qwen38_gemm_q8_decode(w_q8_0, x_q8_1, out_f32, M, N, K, add_residual, stream);
    }
    return launch_wmma_prefill(w_q8_0, x_q8_1, out_f32, M, N, K, add_residual,
                               static_cast<hipStream_t>(stream));
}

int qwen38_gemm_q8_decode(
    const void* w_q8_0,
    const void* x_q8_1,
    float* out_f32,
    int M,
    int N,
    int K,
    int add_residual,
    qwen38_stream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((K & 31) != 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (M > 24) {
        return launch_wmma_prefill(w_q8_0, x_q8_1, out_f32, M, N, K, add_residual, st);
    }
    const int n_kb = K / 32;
    const int row_groups = (K + 127) / 128;
    const auto* w = static_cast<const block_q8_0*>(w_q8_0);
    const auto* a = static_cast<const q8_1_group*>(x_q8_1);

    // For large-K projections (e.g. ffn_down K=17408, fc K=25600) with M >= 8 and N >= 1280,
    // 16 waves/WG (32 rows/WG) halves L2 activation reloads while saturating all 40 CUs!
    const bool use_w16 = (K >= 8192 && M >= 8 && N >= 1280);
    return dispatch_decode_m(M, [&](auto m_tag) -> int {
        constexpr int M_MAX = decltype(m_tag)::value;
        if (use_w16) {
            const int grid = (N + 31) / 32;
            hipLaunchKernelGGL((k_decode_sudot4<M_MAX, 16>), dim3(grid), dim3(512), 0, st,
                               w, a, out_f32, M, N, n_kb, row_groups, add_residual);
        } else {
            const int grid = (N + 15) / 16;
            hipLaunchKernelGGL((k_decode_sudot4<M_MAX, 8>), dim3(grid), dim3(256), 0, st,
                               w, a, out_f32, M, N, n_kb, row_groups, add_residual);
        }
        return static_cast<int>(hipGetLastError());
    });
}

int qwen38_gemm_q8_multi_decode(
    int n_mats,
    const void* const* w_ptrs,
    float* const* out_ptrs,
    const int* n_rows,
    const void* x_q8_1,
    int M,
    int K,
    qwen38_stream_t stream
) {
    if (M <= 0 || K <= 0 || n_mats <= 0) return 0;
    if (n_mats > 4 || (K & 31) != 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (M > 24) {
        for (int i = 0; i < n_mats; ++i) {
            int rc = launch_wmma_prefill(w_ptrs[i], x_q8_1, out_ptrs[i], M, n_rows[i], K, 0, st);
            if (rc != 0) return rc;
        }
        return 0;
    }

    MultiMatArgs args{};
    args.n_mats = n_mats;
    int total_wgs = 0;
    for (int i = 0; i < n_mats; ++i) {
        args.w[i] = static_cast<const block_q8_0*>(w_ptrs[i]);
        args.out[i] = out_ptrs[i];
        args.n_rows[i] = n_rows[i];
        args.wg_start[i] = total_wgs;
        total_wgs += (n_rows[i] + 15) / 16;
    }
    if (total_wgs == 0) return 0;

    const int n_kb = K / 32;
    const int row_groups = (K + 127) / 128;
    const auto* a = static_cast<const q8_1_group*>(x_q8_1);

    return dispatch_decode_m(M, [&](auto m_tag) -> int {
        constexpr int M_MAX = decltype(m_tag)::value;
        hipLaunchKernelGGL((k_decode_multi_sudot4<M_MAX>), dim3(total_wgs), dim3(256), 0, st,
                           args, a, M, n_kb, row_groups);
        return static_cast<int>(hipGetLastError());
    });
}

int qwen38_ffn_gate_up_swiglu_q8_decode(
    const void* w_gate_q8_0,
    const void* w_up_q8_0,
    const void* x_q8_1,
    void* out_q8_1,
    int M,
    int N_ff,
    int K,
    qwen38_stream_t stream
) {
    if (M <= 0 || N_ff <= 0 || K <= 0) return 0;
    if (M > 24 || (N_ff & 31) != 0 || (K & 31) != 0) return static_cast<int>(hipErrorInvalidValue);

    hipStream_t st = static_cast<hipStream_t>(stream);
    const int n_kb = K / 32;
    const int in_row_groups = (K + 127) / 128;
    const int out_row_groups = (N_ff + 127) / 128;
    const int grid = N_ff / 32;
    const auto* wg = static_cast<const block_q8_0*>(w_gate_q8_0);
    const auto* wu = static_cast<const block_q8_0*>(w_up_q8_0);
    const auto* a = static_cast<const q8_1_group*>(x_q8_1);
    auto* out = static_cast<q8_1_group*>(out_q8_1);

    return dispatch_decode_m(M, [&](auto m_tag) -> int {
        constexpr int M_MAX = decltype(m_tag)::value;
        constexpr int WAVES = (M_MAX <= 16) ? 16 : 32;
        hipLaunchKernelGGL((k_ffn_gate_up_swiglu_q8<M_MAX, WAVES>), dim3(grid), dim3(WAVES * 32), 0, st,
                           wg, wu, a, out, M, N_ff, n_kb, in_row_groups, out_row_groups);
        return static_cast<int>(hipGetLastError());
    });
}

int qwen38_lm_head_argmax_q8(
    const void* w_output_q8_0,
    const void* x_q8_1,
    uint32_t* out_argmax_ids,
    float* out_logits_opt,
    void* workspace,
    int M,
    int V,
    int K,
    qwen38_stream_t stream
) {
    if (M <= 0 || V <= 0 || K <= 0) return 0;
    if ((K & 31) != 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (out_logits_opt != nullptr || M > 24) {
        if (out_logits_opt == nullptr) return static_cast<int>(hipErrorInvalidValue);
        int rc = qwen38_gemm_q8_prefill(w_output_q8_0, x_q8_1, out_logits_opt, M, V, K, 0, stream);
        if (rc != 0) return rc;
        if (out_argmax_ids != nullptr) {
            hipLaunchKernelGGL(k_logits_argmax_f32, dim3(M), dim3(256), 0, st,
                               out_logits_opt, out_argmax_ids, V);
            return static_cast<int>(hipGetLastError());
        }
        return 0;
    }

    if (out_argmax_ids == nullptr || workspace == nullptr) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    const int n_kb = K / 32;
    const int row_groups = (K + 127) / 128;
    const int max_wgs = (V + 15) / 16;
    const int grid = (max_wgs < LM_PERSISTENT_WGS) ? max_wgs : LM_PERSISTENT_WGS;
    const auto* w = static_cast<const block_q8_0*>(w_output_q8_0);
    const auto* a = static_cast<const q8_1_group*>(x_q8_1);
    auto* partials = static_cast<ArgmaxPair*>(workspace);

    int rc = dispatch_decode_m(M, [&](auto m_tag) -> int {
        constexpr int M_MAX = decltype(m_tag)::value;
        hipLaunchKernelGGL((k_lm_head_argmax_stage1<M_MAX>), dim3(grid), dim3(256), 0, st,
                           w, a, partials, M, V, n_kb, row_groups);
        return static_cast<int>(hipGetLastError());
    });
    if (rc != 0) return rc;

    hipLaunchKernelGGL(k_lm_head_argmax_stage2, dim3(M), dim3(32), 0, st,
                       partials, out_argmax_ids, grid);
    return static_cast<int>(hipGetLastError());
}

int qwen38_draft_lm_head_top16_q8(
    const void* w_output_q8_0,
    const void* x_q8_1,
    uint32_t* out_top16_ids,
    float* out_top16_vals,
    void* workspace,
    int M,
    int V,
    int K,
    qwen38_stream_t stream
) {
    if (M <= 0 || V <= 0 || K <= 0) return 0;
    if (M > 16 || (K & 31) != 0 || out_top16_ids == nullptr ||
        out_top16_vals == nullptr || workspace == nullptr) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    hipStream_t st = static_cast<hipStream_t>(stream);
    const int n_kb = K / 32;
    const int row_groups = (K + 127) / 128;
    const int max_wgs = (V + 15) / 16;
    const int grid = (max_wgs < LM_PERSISTENT_WGS) ? max_wgs : LM_PERSISTENT_WGS;
    const auto* w = static_cast<const block_q8_0*>(w_output_q8_0);
    const auto* a = static_cast<const q8_1_group*>(x_q8_1);
    auto* partials = static_cast<ArgmaxPair*>(workspace);

    int rc = 0;
    if (M <= 1) {
        hipLaunchKernelGGL((k_draft_lm_head_top16_stage1<1>), dim3(grid), dim3(256), 0, st,
                           w, a, partials, M, V, n_kb, row_groups);
        rc = static_cast<int>(hipGetLastError());
    } else if (M == 7) {
        hipLaunchKernelGGL((k_draft_lm_head_top16_stage1<7>), dim3(grid), dim3(256), 0, st,
                           w, a, partials, M, V, n_kb, row_groups);
        rc = static_cast<int>(hipGetLastError());
    } else if (M <= 8) {
        hipLaunchKernelGGL((k_draft_lm_head_top16_stage1<8>), dim3(grid), dim3(256), 0, st,
                           w, a, partials, M, V, n_kb, row_groups);
        rc = static_cast<int>(hipGetLastError());
    } else {
        hipLaunchKernelGGL((k_draft_lm_head_top16_stage1<16>), dim3(grid), dim3(256), 0, st,
                           w, a, partials, M, V, n_kb, row_groups);
        rc = static_cast<int>(hipGetLastError());
    }
    if (rc != 0) return rc;

    hipLaunchKernelGGL(k_draft_lm_head_top16_stage2, dim3(M), dim3(32), 0, st,
                       partials, out_top16_ids, out_top16_vals, grid * 16);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
