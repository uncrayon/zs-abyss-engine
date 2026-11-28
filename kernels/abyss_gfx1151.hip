#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

#define QK8_0 32
#define QK_ROCMFP4 32
#define WAVE_SIZE 32
#define TILE_M 16
#define SUB_N 4
#define TILE_N 16
#define TILE_B 32
#define TILE_K 64
#define FLASH_TILE_KV 64

struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};

struct __attribute__((packed)) block_q8_1 {
    uint16_t d;
    uint16_t s;
    int32_t  qs[8];
};

struct __attribute__((packed)) block_rocmfp4 {
    uint8_t qs[16];
    uint8_t e[2];
};

struct __attribute__((packed)) block_rocmfp4_fast {
    uint8_t qs[16];
    uint8_t e;
};

__constant__ float KVALUES_ROCMFP4[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  10.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -10.0f
};

__device__ __forceinline__ float fp16_to_fp32(uint16_t h) {
    union { uint16_t u; __half f; } u = { h };
    return __half2float(u.f);
}

__device__ __forceinline__ uint16_t fp32_to_fp16(float f) {
    union { __half f; uint16_t u; } u = { __float2half(f) };
    return u.u;
}

__device__ __forceinline__ float ue4m3_to_fp32(uint8_t b) {
    if (b == 0 || b >= 0x7Fu) return 0.0f;
    const uint32_t exp  = (b >> 3) & 0x1Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0) {
        return (float)mant * 0x1p-10f;
    }
    return __uint_as_float(((exp + 119u) << 23) | (mant << 20));
}

__device__ __forceinline__ float wave32_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor(val, offset, 32);
    }
    return val;
}

__device__ __forceinline__ float wave32_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor(val, offset, 32));
    }
    return val;
}

__global__ void kernel_quantize_f32_q8_1(
    const float * __restrict__ x,
    block_q8_1  * __restrict__ y,
    int n_blocks_per_row,
    int n_rows
) {
    const int block_idx = blockIdx.x;
    const int row_idx   = blockIdx.y;
    const int lane      = threadIdx.x;

    if (block_idx >= n_blocks_per_row || row_idx >= n_rows) return;

    const int global_block = row_idx * n_blocks_per_row + block_idx;
    const float v = x[(size_t)global_block * 32 + lane];
    const float amax = wave32_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int32_t q = __float2int_rn(v * id);
    const int32_t q_clamped = max(-127, min(127, q));

    const int32_t q0 = __shfl(q_clamped, (lane & ~3) + 0, 32) & 0xFF;
    const int32_t q1 = __shfl(q_clamped, (lane & ~3) + 1, 32) & 0xFF;
    const int32_t q2 = __shfl(q_clamped, (lane & ~3) + 2, 32) & 0xFF;
    const int32_t q3 = __shfl(q_clamped, (lane & ~3) + 3, 32) & 0xFF;
    const int32_t packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);

    const float sum_q = wave32_sum((float)q_clamped);

    if ((lane & 3) == 0) {
        y[global_block].qs[lane >> 2] = packed;
    }
    if (lane == 0) {
        y[global_block].d = fp32_to_fp16(d);
        y[global_block].s = fp32_to_fp16(d * sum_q);
    }
}

template <int M_MAX>
__global__ void kernel_gemm_q8_0_q8_1_wave32(
    const block_q8_0 * __restrict__ weights,
    const block_q8_1 * __restrict__ acts_q8_1,
    const float      * __restrict__ bias,
    float            * __restrict__ out,
    float            weight_scale,
    int              n_cols,
    int              n_rows,
    int              m_tokens
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= n_rows) return;

    const int n_blocks = n_cols >> 5;
    const block_q8_0 * w_row = weights + (size_t)row * n_blocks;

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = lane; b < n_blocks; b += 32) {
        const block_q8_0 wb = w_row[b];
        const float d_w = fp16_to_fp32(wb.d);

        int32_t w_packed[8];
        const int32_t * w_i32 = reinterpret_cast<const int32_t *>(wb.qs);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w_packed[j] = w_i32[j];
        }

        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < m_tokens) {
                const block_q8_1 ab = acts_q8_1[(size_t)m * n_blocks + b];
                const float d_a = fp16_to_fp32(ab.d);
                int32_t isum = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    #if defined(__gfx1151__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
                    isum = __builtin_amdgcn_sudot4(true, w_packed[j], true, ab.qs[j], isum, false);
                    #elif defined(__HIP_DEVICE_COMPILE__)
                    isum = __builtin_amdgcn_sdot4(w_packed[j], ab.qs[j], isum, false);
                    #else
                    const int8_t * wa = reinterpret_cast<const int8_t *>(&w_packed[j]);
                    const int8_t * aa = reinterpret_cast<const int8_t *>(&ab.qs[j]);
                    isum += (int32_t)wa[0]*aa[0] + (int32_t)wa[1]*aa[1] + (int32_t)wa[2]*aa[2] + (int32_t)wa[3]*aa[3];
                    #endif
                }
                acc[m] += (d_w * d_a) * (float)isum;
            }
        }
    }

    const float b_val = (bias != nullptr) ? bias[row] : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_tokens) {
            float sum = wave32_sum(acc[m]) * weight_scale + b_val;
            if (lane == 0) {
                out[(size_t)m * n_rows + row] = sum;
            }
        }
    }
}

__global__ void kernel_wmma_tiled_q8_0_q8_1_gfx1151(
    const block_q8_0 * __restrict__ weights,
    const block_q8_1 * __restrict__ acts_q8_1,
    const float      * __restrict__ bias,
    float            * __restrict__ out,
    float            weight_scale,
    int              n_cols,
    int              n_rows,
    int              m_tokens,
    int              m_offset
) {
    __shared__ block_q8_1 s_acts[TILE_M][TILE_B];
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = n_cols >> 5;
    const int row_base = blockIdx.x * TILE_N;
    const int m_tile_count = min(TILE_M, max(0, m_tokens - m_offset));

    float acc[SUB_N][TILE_M];
    #pragma unroll
    for (int sub_n = 0; sub_n < SUB_N; ++sub_n) {
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            acc[sub_n][m] = 0.0f;
        }
    }

    for (int b_base = 0; b_base < n_blocks; b_base += TILE_B) {
        const int tile_blocks = min(TILE_B, n_blocks - b_base);
        const int total_load = m_tile_count * tile_blocks;
        for (int idx = tid; idx < total_load; idx += 128) {
            const int m_local = idx / tile_blocks;
            const int k_blk   = idx % tile_blocks;
            s_acts[m_local][k_blk] = acts_q8_1[(size_t)(m_offset + m_local) * n_blocks + b_base + k_blk];
        }
        __syncthreads();

        if (lane < tile_blocks) {
            #pragma unroll
            for (int sub_n = 0; sub_n < SUB_N; ++sub_n) {
                const int row = row_base + wave_id * SUB_N + sub_n;
                if (row < n_rows) {
                    const block_q8_0 wb = weights[(size_t)row * n_blocks + (b_base + lane)];
                    const float d_w = fp16_to_fp32(wb.d);
                    const int32_t * w_i32 = reinterpret_cast<const int32_t *>(wb.qs);
                    int32_t w_packed[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        w_packed[j] = w_i32[j];
                    }
                    for (int m = 0; m < m_tile_count; ++m) {
                        const block_q8_1 ab = s_acts[m][lane];
                        const float d_a = fp16_to_fp32(ab.d);
                        int32_t isum = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            #if defined(__gfx1151__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
                            isum = __builtin_amdgcn_sudot4(true, w_packed[j], true, ab.qs[j], isum, false);
                            #elif defined(__HIP_DEVICE_COMPILE__)
                            isum = __builtin_amdgcn_sdot4(w_packed[j], ab.qs[j], isum, false);
                            #else
                            const int8_t * wa = reinterpret_cast<const int8_t *>(&w_packed[j]);
                            const int8_t * aa = reinterpret_cast<const int8_t *>(&ab.qs[j]);
                            isum += (int32_t)wa[0]*aa[0] + (int32_t)wa[1]*aa[1] + (int32_t)wa[2]*aa[2] + (int32_t)wa[3]*aa[3];
                            #endif
                        }
                        acc[sub_n][m] += (d_w * d_a) * (float)isum;
                    }
                }
            }
        }
        __syncthreads();
    }

    for (int sub_n = 0; sub_n < SUB_N; ++sub_n) {
        const int row = row_base + wave_id * SUB_N + sub_n;
        if (row < n_rows) {
            const float b_val = (bias != nullptr) ? bias[row] : 0.0f;
            for (int m = 0; m < m_tile_count; ++m) {
                float sum = wave32_sum(acc[sub_n][m]) * weight_scale + b_val;
                if (lane == 0) {
                    out[(size_t)(m_offset + m) * n_rows + row] = sum;
                }
            }
        }
    }
}

template <int M_MAX>
__global__ void kernel_gemm_rocmfp4_fast_wave32(
    const block_rocmfp4_fast * __restrict__ weights,
    const float              * __restrict__ acts,
    const float              * __restrict__ bias,
    float                    * __restrict__ out,
    float                    weight_scale,
    int                      n_cols,
    int                      n_rows,
    int                      m_tokens
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= n_rows) return;

    const int n_blocks = n_cols >> 5;
    const block_rocmfp4_fast * w_row = weights + (size_t)row * n_blocks;

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        acc[m] = 0.0f;
    }

    for (int b = lane; b < n_blocks; b += 32) {
        const block_rocmfp4_fast wb = w_row[b];
        const float scale = ue4m3_to_fp32(wb.e);
        const int base_col = b << 5;

        float w_deq[32];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = wb.qs[j];
            w_deq[j]      = KVALUES_ROCMFP4[byte & 0x0F] * scale;
            w_deq[j + 16] = KVALUES_ROCMFP4[byte >> 4]   * scale;
        }

        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < m_tokens) {
                const float4 * a4 = reinterpret_cast<const float4 *>(acts + (size_t)m * n_cols + base_col);
                float block_dot = 0.0f;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const float4 av = a4[g];
                    const int j = g << 2;
                    block_dot = fmaf(w_deq[j],     av.x, block_dot);
                    block_dot = fmaf(w_deq[j + 1], av.y, block_dot);
                    block_dot = fmaf(w_deq[j + 2], av.z, block_dot);
                    block_dot = fmaf(w_deq[j + 3], av.w, block_dot);
                }
                acc[m] += block_dot;
            }
        }
    }

    const float b_val = (bias != nullptr) ? bias[row] : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_tokens) {
            float sum = wave32_sum(acc[m]) * weight_scale + b_val;
            if (lane == 0) {
                out[(size_t)m * n_rows + row] = sum;
            }
        }
    }
}

__global__ void kernel_wmma_tiled_rocmfp4_fast_gfx1151(
    const block_rocmfp4_fast * __restrict__ weights,
    const float              * __restrict__ acts,
    const float              * __restrict__ bias,
    float                    * __restrict__ out,
    float                    weight_scale,
    int                      n_cols,
    int                      n_rows,
    int                      m_tokens,
    int                      m_offset
) {
    __shared__ float s_acts[TILE_M][TILE_K];
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + wave_id;
    const int n_blocks = n_cols >> 5;
    const int m_tile_count = min(TILE_M, max(0, m_tokens - m_offset));

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int col_tile = 0; col_tile < n_cols; col_tile += TILE_K) {
        for (int idx = tid; idx < TILE_M * TILE_K; idx += 128) {
            const int m = idx >> 6;
            const int k = idx & 63;
            s_acts[m][k] = (m < m_tile_count && (col_tile + k) < n_cols)
                ? acts[(size_t)(m_offset + m) * n_cols + col_tile + k]
                : 0.0f;
        }
        __syncthreads();

        if (row < n_rows) {
            for (int kb = 0; kb < 2; ++kb) {
                const int b = (col_tile >> 5) + kb;
                if (b < n_blocks) {
                    const block_rocmfp4_fast wb = weights[(size_t)row * n_blocks + b];
                    const float scale = ue4m3_to_fp32(wb.e);
                    const uint8_t byte = wb.qs[lane & 15];
                    const float w_val = KVALUES_ROCMFP4[(lane < 16) ? (byte & 0x0F) : (byte >> 4)] * scale;
                    #pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        if (m < m_tile_count) {
                            acc[m] = fmaf(w_val, s_acts[m][kb * 32 + lane], acc[m]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < n_rows) {
        const float b_val = (bias != nullptr) ? bias[row] : 0.0f;
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < m_tile_count) {
                float sum = wave32_sum(acc[m]) * weight_scale + b_val;
                if (lane == 0) {
                    out[(size_t)(m_offset + m) * n_rows + row] = sum;
                }
            }
        }
    }
}

__global__ void kernel_gemm_f16_f32(
    const uint16_t * __restrict__ weights,
    const float    * __restrict__ acts,
    const float    * __restrict__ bias,
    float          * __restrict__ out,
    float          weight_scale,
    int            n_cols,
    int            n_rows,
    int            m_tokens
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= n_rows) return;

    const uint16_t * w_row = weights + (size_t)row * n_cols;
    const float b_val = (bias != nullptr) ? bias[row] : 0.0f;

    for (int m = 0; m < m_tokens; ++m) {
        const float * a_row = acts + (size_t)m * n_cols;
        float acc = 0.0f;
        for (int c = lane; c < n_cols; c += 32) {
            acc = fmaf(fp16_to_fp32(w_row[c]), a_row[c], acc);
        }
        float sum = wave32_sum(acc) * weight_scale + b_val;
        if (lane == 0) {
            out[(size_t)m * n_rows + row] = sum;
        }
    }
}

__global__ void kernel_gemm_f32_f32(
    const float * __restrict__ weights,
    const float * __restrict__ acts,
    const float * __restrict__ bias,
    float       * __restrict__ out,
    float       weight_scale,
    int         n_cols,
    int         n_rows,
    int         m_tokens
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= n_rows) return;

    const float * w_row = weights + (size_t)row * n_cols;
    const float b_val = (bias != nullptr) ? bias[row] : 0.0f;

    for (int m = 0; m < m_tokens; ++m) {
        const float * a_row = acts + (size_t)m * n_cols;
        float acc = 0.0f;
        for (int c = lane; c < n_cols; c += 32) {
            acc = fmaf(w_row[c], a_row[c], acc);
        }
        float sum = wave32_sum(acc) * weight_scale + b_val;
        if (lane == 0) {
            out[(size_t)m * n_rows + row] = sum;
        }
    }
}

__global__ void kernel_rmsnorm_f32(
    const float * __restrict__ x,
    const float * __restrict__ weight,
    float       * __restrict__ out,
    int   dim,
    int   n_tokens,
    float eps
) {
    const int tok = blockIdx.x;
    if (tok >= n_tokens) return;

    const float * x_row   = x   + (size_t)tok * dim;
    float       * out_row = out + (size_t)tok * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x_row[i];
        sum_sq = fmaf(v, v, sum_sq);
    }

    __shared__ float s_sum[8];
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    sum_sq = wave32_sum(sum_sq);
    if (lane == 0) s_sum[wave_id] = sum_sq;
    __syncthreads();

    if (wave_id == 0) {
        float total = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0) {
            s_sum[0] = rsqrtf(total / (float)dim + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_sum[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

__global__ void kernel_swiglu_fused_f32(
    const float * __restrict__ gate,
    const float * __restrict__ up,
    float       * __restrict__ out,
    int n_elements
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    const float g = gate[idx];
    const float silu_g = g / (1.0f + expf(-g));
    out[idx] = silu_g * up[idx];
}

__global__ void kernel_add_f32(
    float       * __restrict__ dst,
    const float * __restrict__ src,
    int n_elements
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        dst[idx] += src[idx];
    }
}

__global__ void kernel_deltanet_conv1d_silu_f32(
    const float * __restrict__ qkv_mixed,
    const float * __restrict__ conv_w,
    float       * __restrict__ conv_hist_bank,
    float       * __restrict__ conv_out,
    const int   * __restrict__ parent_slot,
    const int   * __restrict__ out_slot,
    int conv_dim,
    int d_conv,
    int m_tokens
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const int hist_steps = max(0, d_conv - 1);
    const size_t hist_stride = (size_t)hist_steps * conv_dim;

    for (int m = 0; m < m_tokens; ++m) {
        const int src_slot = (parent_slot != nullptr) ? parent_slot[m] : 0;
        const int dst_slot = (out_slot != nullptr)    ? out_slot[m]    : 0;
        const float * hist_src = conv_hist_bank + (size_t)src_slot * hist_stride;
        float       * hist_dst = conv_hist_bank + (size_t)dst_slot * hist_stride;

        float acc = 0.0f;
        for (int tap = 0; tap < hist_steps; ++tap) {
            const float h_val = hist_src[(size_t)tap * conv_dim + c];
            acc = fmaf(h_val, conv_w[(size_t)c * d_conv + tap], acc);
        }
        const float qkv_val = qkv_mixed[(size_t)m * conv_dim + c];
        acc = fmaf(qkv_val, conv_w[(size_t)c * d_conv + hist_steps], acc);
        conv_out[(size_t)m * conv_dim + c] = acc / (1.0f + expf(-acc));

        if (hist_steps > 0) {
            float prev_taps[4];
            for (int tap = 0; tap < hist_steps - 1; ++tap) {
                prev_taps[tap] = hist_src[(size_t)(tap + 1) * conv_dim + c];
            }
            for (int tap = 0; tap < hist_steps - 1; ++tap) {
                hist_dst[(size_t)tap * conv_dim + c] = prev_taps[tap];
            }
            hist_dst[(size_t)(hist_steps - 1) * conv_dim + c] = qkv_val;
        }
    }
}

__global__ void kernel_gated_deltanet_tree_step_f32(
    const float * __restrict__ qkv_conv_silu,
    const float * __restrict__ z_gate,
    const float * __restrict__ alpha_raw,
    const float * __restrict__ beta_raw,
    const float * __restrict__ ssm_dt_bias,
    const float * __restrict__ ssm_a,
    const float * __restrict__ ssm_norm_w,
    float       * __restrict__ state_bank,
    const int   * __restrict__ parent_slot,
    const int   * __restrict__ out_slot,
    float       * __restrict__ attn_out,
    int   m_tokens,
    float eps
) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    if (h >= 48 || tid >= 128) return;

    const int k_head = h % 16;
    const float inv_sqrt_d = 0.08838834764831845f;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_reduce[4];

    const int lane    = tid & 31;
    const int wave_id = tid >> 5;

    for (int m = 0; m < m_tokens; ++m) {
        const int src_slot = (parent_slot != nullptr) ? parent_slot[m] : 0;
        const int dst_slot = (out_slot != nullptr)    ? out_slot[m]    : 0;

        const float * qkv_m = qkv_conv_silu + (size_t)m * 10240;
        const float q_raw = qkv_m[k_head * 128 + tid];
        const float k_raw = qkv_m[2048 + k_head * 128 + tid];
        const float v_val = qkv_m[4096 + h * 128 + tid];

        float q_sq = wave32_sum(q_raw * q_raw);
        float k_sq = wave32_sum(k_raw * k_raw);
        if (lane == 0) {
            s_reduce[wave_id] = q_sq;
        }
        __syncthreads();
        if (wave_id == 0) {
            float tot_q = (lane < 4) ? s_reduce[lane] : 0.0f;
            tot_q = wave32_sum(tot_q);
            if (lane == 0) s_reduce[0] = rsqrtf(fmaxf(tot_q, eps * eps)) * inv_sqrt_d;
        }
        __syncthreads();
        const float q_scale = s_reduce[0];
        __syncthreads();

        if (lane == 0) {
            s_reduce[wave_id] = k_sq;
        }
        __syncthreads();
        if (wave_id == 0) {
            float tot_k = (lane < 4) ? s_reduce[lane] : 0.0f;
            tot_k = wave32_sum(tot_k);
            if (lane == 0) s_reduce[0] = rsqrtf(fmaxf(tot_k, eps * eps));
        }
        __syncthreads();
        const float k_scale = s_reduce[0];

        s_q[tid] = q_raw * q_scale;
        s_k[tid] = k_raw * k_scale;
        __syncthreads();

        const float a_in = alpha_raw[m * 48 + h] + ssm_dt_bias[h];
        const float sp   = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
        const float decay = expf(ssm_a[h] * sp);
        const float beta  = 1.0f / (1.0f + expf(-beta_raw[m * 48 + h]));

        const float * S_in  = state_bank + (((size_t)src_slot * 48 + h) * 128 * 128) + tid;
        float       * S_out = state_bank + (((size_t)dst_slot * 48 + h) * 128 * 128) + tid;

        float sk = 0.0f;
        float s_col[128];
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) {
            const float sv = S_in[r * 128] * decay;
            s_col[r] = sv;
            sk = fmaf(sv, s_k[r], sk);
        }

        const float delta = beta * (v_val - sk);

        float o_val = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) {
            const float sv_new = fmaf(s_k[r], delta, s_col[r]);
            S_out[r * 128] = sv_new;
            o_val = fmaf(sv_new, s_q[r], o_val);
        }

        float o_sq = wave32_sum(o_val * o_val);
        if (lane == 0) s_reduce[wave_id] = o_sq;
        __syncthreads();
        if (wave_id == 0) {
            float tot_o = (lane < 4) ? s_reduce[lane] : 0.0f;
            tot_o = wave32_sum(tot_o);
            if (lane == 0) s_reduce[0] = rsqrtf(tot_o / 128.0f + eps);
        }
        __syncthreads();

        const float z_val = z_gate[(size_t)m * 6144 + h * 128 + tid];
        const float silu_z = z_val / (1.0f + expf(-z_val));
        attn_out[(size_t)m * 6144 + h * 128 + tid] = (o_val * s_reduce[0] * ssm_norm_w[tid]) * silu_z;
        __syncthreads();
    }
}

__global__ void kernel_dflash2_conv2_f32(
    const float * __restrict__ hidden,
    const float * __restrict__ dynamic,
    const float * __restrict__ base,
    float       * __restrict__ out,
    int   hidden_size,
    int   group_size,
    int   block_size,
    int   n_tokens,
    int   side
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * hidden_size;
    if (idx >= total) return;

    const int tok = idx / hidden_size;
    const int col = idx % hidden_size;
    const int blk_pos = tok % block_size;
    const int n_groups = hidden_size / group_size;
    const int grp = col / group_size;

    const float * dyn_tok = dynamic + (size_t)tok * (4 * n_groups) + (size_t)side * (2 * n_groups);
    const float * base_side = base + (size_t)side * (2 * hidden_size);

    const float w0 = dyn_tok[grp] + base_side[col];
    float res = w0 * hidden[idx];

    if (blk_pos > 0) {
        const float w1 = dyn_tok[n_groups + grp] + base_side[hidden_size + col];
        res = fmaf(w1, hidden[(size_t)(tok - 1) * hidden_size + col], res);
    }
    out[idx] = res;
}

__global__ void kernel_wide_topk16_stage1(
    const float * __restrict__ logits,
    float       * __restrict__ part_vals,
    int32_t     * __restrict__ part_idxs,
    int n_vocab,
    int n_chunks
) {
    const int chunk = blockIdx.x;
    const int tok   = blockIdx.y;
    const int tid   = threadIdx.x;

    const float * row = logits + (size_t)tok * n_vocab;
    const int chunk_start = chunk * 2048;
    const int chunk_end   = min(n_vocab, chunk_start + 2048);

    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];

    float   best_v = -FLT_MAX;
    int32_t best_i = -1;
    for (int i = chunk_start + tid; i < chunk_end; i += 256) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    if (tid == 0) {
        float   out_v[16];
        int32_t out_i[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            out_v[k] = -FLT_MAX;
            out_i[k] = 0;
        }
        for (int i = chunk_start; i < chunk_end; ++i) {
            const float v = row[i];
            if (v > out_v[15]) {
                int pos = 15;
                while (pos > 0 && v > out_v[pos - 1]) {
                    out_v[pos] = out_v[pos - 1];
                    out_i[pos] = out_i[pos - 1];
                    --pos;
                }
                out_v[pos] = v;
                out_i[pos] = i;
            }
        }
        float   * dst_v = part_vals + ((size_t)tok * n_chunks + chunk) * 16;
        int32_t * dst_i = part_idxs + ((size_t)tok * n_chunks + chunk) * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            dst_v[k] = out_v[k];
            dst_i[k] = out_i[k];
        }
    }
}

__global__ void kernel_wide_topk16_stage2(
    const float   * __restrict__ part_vals,
    const int32_t * __restrict__ part_idxs,
    float         * __restrict__ top_vals,
    int32_t       * __restrict__ top_idxs,
    int n_chunks
) {
    const int tok = blockIdx.x;
    if (threadIdx.x != 0) return;

    const float   * src_v = part_vals + (size_t)tok * n_chunks * 16;
    const int32_t * src_i = part_idxs + (size_t)tok * n_chunks * 16;

    float   out_v[16];
    int32_t out_i[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        out_v[k] = -FLT_MAX;
        out_i[k] = 0;
    }

    const int total = n_chunks * 16;
    for (int j = 0; j < total; ++j) {
        const float   v  = src_v[j];
        const int32_t id = src_i[j];
        if (v > out_v[15]) {
            int pos = 15;
            while (pos > 0 && v > out_v[pos - 1]) {
                out_v[pos] = out_v[pos - 1];
                out_i[pos] = out_i[pos - 1];
                --pos;
            }
            out_v[pos] = v;
            out_i[pos] = id;
        }
    }

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        top_vals[tok * 16 + k] = out_v[k];
        top_idxs[tok * 16 + k] = out_i[k];
    }
}

__global__ void kernel_tree_flash_decoding_gqa_f16(
    const float    * __restrict__ q_normed,
    const float    * __restrict__ gate,
    const uint16_t * __restrict__ k_cache_f16,
    const uint16_t * __restrict__ v_cache_f16,
    const uint16_t * __restrict__ tree_mask,
    float          * __restrict__ attn_out,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int base_n_past
) {
    const int q_head = blockIdx.x;
    const int tok    = blockIdx.y;
    const int tid    = threadIdx.x;
    if (q_head >= n_head || tok >= n_tokens || tid >= head_dim) return;

    const int gqa_ratio = n_head / n_head_kv;
    const int kv_h = q_head / gqa_ratio;
    const float scale = rsqrtf((float)head_dim);
    const float q_val = q_normed[(tok * n_head + q_head) * head_dim + tid];
    const uint16_t mask_bits = (tree_mask != nullptr) ? tree_mask[tok] : 0xFFFFu;
    const int max_kv = base_n_past + tok;

    __shared__ float s_red[8];
    const int lane = tid & 31;
    const int wave_id = tid >> 5;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc_o = 0.0f;

    for (int kv_idx = 0; kv_idx <= max_kv; ++kv_idx) {
        if (kv_idx >= base_n_past) {
            const int slot = kv_idx - base_n_past;
            if (slot < 16 && ((mask_bits >> slot) & 1u) == 0u) continue;
        }
        const size_t kv_offset = ((size_t)kv_idx * n_head_kv + kv_h) * head_dim + tid;
        const float k_val = fp16_to_fp32(k_cache_f16[kv_offset]);
        float partial = wave32_sum(q_val * k_val);
        if (lane == 0) s_red[wave_id] = partial;
        __syncthreads();
        if (wave_id == 0) {
            float tot = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = tot * scale;
        }
        __syncthreads();

        const float score = s_red[0];
        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        const float v_val = fp16_to_fp32(v_cache_f16[kv_offset]);
        acc_o = acc_o * alpha + p * v_val;
        m_i = m_new;
        __syncthreads();
    }

    const float g_val = gate[(tok * n_head + q_head) * head_dim + tid];
    const float sig_g = 1.0f / (1.0f + expf(-g_val));
    attn_out[(tok * n_head + q_head) * head_dim + tid] = (acc_o / fmaxf(l_i, 1e-12f)) * sig_g;
}

// Preserve the existing rounding before the Q8_0 dot and value FMAs.
__device__ __forceinline__ float mul_rounded(float x, float y) {
    float result;
    asm ("v_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(y));
    return result;
}

__global__ void kernel_tree_flash_decoding_gqa_q8_0(
    const float      * __restrict__ q_normed,
    const float      * __restrict__ gate,
    const block_q8_0 * __restrict__ k_cache_q8,
    const block_q8_0 * __restrict__ v_cache_q8,
    const uint16_t   * __restrict__ tree_mask,
    float            * __restrict__ attn_out,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int base_n_past
) {
    const int q_head = blockIdx.x;
    const int tok    = blockIdx.y;
    const int tid    = threadIdx.x;
    if (q_head >= n_head || tok >= n_tokens || tid >= head_dim) return;

    const int gqa_ratio = n_head / n_head_kv;
    const int kv_h = q_head / gqa_ratio;
    const int blocks_per_head = head_dim >> 5;
    const int blk_in_head = tid >> 5;
    const int lane = tid & 31;
    const int wave_id = tid >> 5;
    const float scale = rsqrtf((float)head_dim);
    const float q_val = q_normed[(tok * n_head + q_head) * head_dim + tid];
    const uint16_t mask_bits = (tree_mask != nullptr) ? tree_mask[tok] : 0xFFFFu;
    const int max_kv = base_n_past + tok;

    __shared__ float s_red[8];
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc_o = 0.0f;

    for (int kv_idx = 0; kv_idx <= max_kv; ++kv_idx) {
        if (kv_idx >= base_n_past) {
            const int slot = kv_idx - base_n_past;
            if (slot < 16 && ((mask_bits >> slot) & 1u) == 0u) continue;
        }
        const size_t blk_offset = ((size_t)kv_idx * n_head_kv + kv_h) * blocks_per_head + blk_in_head;
        const block_q8_0 &kb = k_cache_q8[blk_offset];
        const float scaled_q = mul_rounded(q_val, fp16_to_fp32(kb.d));
        const float k_quant = kb.qs[lane];
        const float partner = __shfl_xor(scaled_q * k_quant, 16, 32);
        float partial = fmaf(scaled_q, k_quant, partner);
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            partial += __shfl_xor(partial, offset, 32);
        }
        if (lane == 0) s_red[wave_id] = partial;
        __syncthreads();
        if (wave_id == 0) {
            float tot = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = tot * scale;
        }
        __syncthreads();

        const float score = s_red[0];
        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        const block_q8_0 &vb = v_cache_q8[blk_offset];
        const float scaled_p = mul_rounded(p, fp16_to_fp32(vb.d));
        acc_o = fmaf(scaled_p, float(vb.qs[lane]), mul_rounded(acc_o, alpha));
        m_i = m_new;
        __syncthreads();
    }

    const float g_val = gate[(tok * n_head + q_head) * head_dim + tid];
    const float sig_g = 1.0f / (1.0f + expf(-g_val));
    attn_out[(tok * n_head + q_head) * head_dim + tid] = (acc_o / fmaxf(l_i, 1e-12f)) * sig_g;
}

__global__ void kernel_fused_residual_rmsnorm_q8_1(
    float            * __restrict__ hidden_inout,
    const float      * __restrict__ residual,
    const float      * __restrict__ norm_weight,
    float            * __restrict__ normed_out,
    block_q8_1       * __restrict__ q8_1_out,
    int   dim,
    int   n_tokens,
    float eps
) {
    const int tok = blockIdx.x;
    if (tok >= n_tokens) return;

    float       * h_row = hidden_inout + (size_t)tok * dim;
    const float * r_row = (residual != nullptr) ? (residual + (size_t)tok * dim) : nullptr;
    float       * n_row = normed_out + (size_t)tok * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = h_row[i];
        if (r_row != nullptr) {
            v += r_row[i];
            h_row[i] = v;
        }
        sum_sq = fmaf(v, v, sum_sq);
    }

    __shared__ float s_sum[8];
    const int lane = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    sum_sq = wave32_sum(sum_sq);
    if (lane == 0) s_sum[wave_id] = sum_sq;
    __syncthreads();

    if (wave_id == 0) {
        float total = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();

    const float inv_rms = s_sum[0];
    const int n_blocks = dim >> 5;
    for (int b = wave_id; b < n_blocks; b += (blockDim.x >> 5)) {
        const int col = b * 32 + lane;
        const float y = h_row[col] * inv_rms * norm_weight[col];
        n_row[col] = y;
        if (q8_1_out != nullptr) {
            const float amax = wave32_max(fabsf(y));
            const float d = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t q = max(-127, min(127, __float2int_rn(y * id)));
            const int32_t q0 = __shfl(q, (lane & ~3) + 0, 32) & 0xFF;
            const int32_t q1 = __shfl(q, (lane & ~3) + 1, 32) & 0xFF;
            const int32_t q2 = __shfl(q, (lane & ~3) + 2, 32) & 0xFF;
            const int32_t q3 = __shfl(q, (lane & ~3) + 3, 32) & 0xFF;
            const float sum_q = wave32_sum((float)q);
            const size_t gb = (size_t)tok * n_blocks + b;
            if ((lane & 3) == 0) {
                q8_1_out[gb].qs[lane >> 2] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
            if (lane == 0) {
                q8_1_out[gb].d = fp32_to_fp16(d);
                q8_1_out[gb].s = fp32_to_fp16(d * sum_q);
            }
        }
    }
}

__device__ __forceinline__ int select_rope_axis(int pair_idx, int s0, int s1, int s2, int is_imrope) {
    if (is_imrope) {
        if (pair_idx < 3 * s1 && (pair_idx % 3) == 1) return 1;
        if (pair_idx < 3 * s2 && (pair_idx % 3) == 2) return 2;
        if (pair_idx < 3 * s0 && (pair_idx % 3) == 0) return 0;
        return 3;
    }
    if (pair_idx < s0) return 0;
    if (pair_idx < s0 + s1) return 1;
    if (pair_idx < s0 + s1 + s2) return 2;
    return 3;
}

template <bool PrepareOnly>
__global__ void kernel_fused_qkv_gate_imrope_kv_append(
    const float   * __restrict__ q_full,
    const float   * __restrict__ k_in,
    const float   * __restrict__ v_in,
    const float   * __restrict__ q_norm_w,
    const float   * __restrict__ k_norm_w,
    const int32_t * __restrict__ pos_4d,
    float         * __restrict__ q_out,
    float         * __restrict__ gate_out,
    uint16_t      * __restrict__ k_cache_f16,
    uint16_t      * __restrict__ v_cache_f16,
    block_q8_0    * __restrict__ k_cache_q8,
    block_q8_0    * __restrict__ v_cache_q8,
    float         * __restrict__ k_prepared,
    int   n_tokens,
    int   n_head,
    int   n_head_kv,
    int   head_dim,
    int   n_rot,
    int   s0,
    int   s1,
    int   s2,
    int   is_imrope,
    float freq_base,
    float eps,
    int   base_n_past
) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;
    if (tok >= n_tokens || h >= (n_head + n_head_kv) || tid >= head_dim) return;

    __shared__ float s_head[256];
    __shared__ float s_red[8];
    const int lane = tid & 31;
    const int wave_id = tid >> 5;
    const int half_rot = n_rot >> 1;

    if (h < n_head) {
        const size_t src_base = ((size_t)tok * n_head + h) * (2 * head_dim);
        const size_t dst_base = ((size_t)tok * n_head + h) * head_dim;
        const float qv = q_full[src_base + tid];
        gate_out[dst_base + tid] = q_full[src_base + head_dim + tid];
        float sq = wave32_sum(qv * qv);
        if (lane == 0) s_red[wave_id] = sq;
        __syncthreads();
        if (wave_id == 0) {
            float tot = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_head[tid] = qv * s_red[0] * q_norm_w[tid];
        __syncthreads();

        if (tid < half_rot) {
            const int sec = select_rope_axis(tid, s0, s1, s2, is_imrope);
            const float p = (float)pos_4d[tok * 4 + sec];
            const float theta = p * powf(freq_base, -((float)(2 * tid) / (float)n_rot));
            const float c = cosf(theta);
            const float s = sinf(theta);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid] = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();
        q_out[dst_base + tid] = s_head[tid];
    } else {
        const int kv_h = h - n_head;
        const size_t src_base = ((size_t)tok * n_head_kv + kv_h) * head_dim;
        const float kv = k_in[src_base + tid];
        float sq = wave32_sum(kv * kv);
        if (lane == 0) s_red[wave_id] = sq;
        __syncthreads();
        if (wave_id == 0) {
            float tot = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_head[tid] = kv * s_red[0] * k_norm_w[tid];
        __syncthreads();

        if (tid < half_rot) {
            const int sec = select_rope_axis(tid, s0, s1, s2, is_imrope);
            const float p = (float)pos_4d[tok * 4 + sec];
            const float theta = p * powf(freq_base, -((float)(2 * tid) / (float)n_rot));
            const float c = cosf(theta);
            const float s = sinf(theta);
            const float x0 = s_head[tid];
            const float x1 = s_head[tid + half_rot];
            s_head[tid] = x0 * c - x1 * s;
            s_head[tid + half_rot] = x0 * s + x1 * c;
        }
        __syncthreads();

        if constexpr (PrepareOnly) {
            k_prepared[src_base + tid] = s_head[tid];
        } else {
        if (k_cache_f16 != nullptr && v_cache_f16 != nullptr) {
            const size_t cache_idx = (((size_t)(base_n_past + tok) * n_head_kv + kv_h) * head_dim) + tid;
            k_cache_f16[cache_idx] = fp32_to_fp16(s_head[tid]);
            v_cache_f16[cache_idx] = fp32_to_fp16(v_in[src_base + tid]);
        }
        if (k_cache_q8 != nullptr && v_cache_q8 != nullptr) {
            const int blocks_per_head = head_dim >> 5;
            const size_t blk_idx = (((size_t)(base_n_past + tok) * n_head_kv + kv_h) * blocks_per_head) + wave_id;
            const float k_val = s_head[tid];
            const float v_val = v_in[src_base + tid];
            const float k_amax = wave32_max(fabsf(k_val));
            const float v_amax = wave32_max(fabsf(v_val));
            const float kd = k_amax / 127.0f;
            const float vd = v_amax / 127.0f;
            const float kid = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
            const float vid = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
            k_cache_q8[blk_idx].qs[lane] = (int8_t)max(-127, min(127, __float2int_rn(k_val * kid)));
            v_cache_q8[blk_idx].qs[lane] = (int8_t)max(-127, min(127, __float2int_rn(v_val * vid)));
            if (lane == 0) {
                k_cache_q8[blk_idx].d = fp32_to_fp16(kd);
                v_cache_q8[blk_idx].d = fp32_to_fp16(vd);
            }
        }
        }
    }
}

extern "C" {

int abyss_hip_device_count() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) return 0;
    return count;
}

int abyss_hip_init(int device_id, char * name_buf, int name_buf_len, size_t * free_mem, size_t * total_mem) {
    if (hipSetDevice(device_id) != hipSuccess) return -1;
    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, device_id) != hipSuccess) return -2;
    if (name_buf && name_buf_len > 0) {
        int i = 0;
        for (; i < name_buf_len - 1 && prop.name[i] != '\0'; ++i) {
            name_buf[i] = prop.name[i];
        }
        name_buf[i] = '\0';
    }
    if (free_mem && total_mem) {
        (void)hipMemGetInfo(free_mem, total_mem);
    }
    return 0;
}

void * abyss_hip_malloc(size_t bytes) {
    void * ptr = nullptr;
    if (bytes == 0) bytes = 4;
    if (hipMalloc(&ptr, bytes) != hipSuccess) return nullptr;
    return ptr;
}

void abyss_hip_free(void * ptr) {
    if (ptr) {
        (void)hipFree(ptr);
    }
}

int abyss_hip_memset(void * dst, int val, size_t bytes) {
    return (hipMemset(dst, val, bytes) == hipSuccess) ? 0 : -1;
}

int abyss_hip_memcpy_h2d(void * dst, const void * src, size_t bytes) {
    return (hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice) == hipSuccess) ? 0 : -1;
}

int abyss_hip_memcpy_d2h(void * dst, const void * src, size_t bytes) {
    return (hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost) == hipSuccess) ? 0 : -1;
}

int abyss_hip_memcpy_d2d(void * dst, const void * src, size_t bytes) {
    return (hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice) == hipSuccess) ? 0 : -1;
}

int abyss_hip_synchronize() {
    return (hipDeviceSynchronize() == hipSuccess) ? 0 : -1;
}

void abyss_launch_rmsnorm_f32(
    const float * d_x,
    const float * d_weight,
    float       * d_out,
    int dim,
    int n_tokens,
    float eps
) {
    hipLaunchKernelGGL(
        kernel_rmsnorm_f32,
        dim3(n_tokens),
        dim3(256),
        0, 0,
        d_x, d_weight, d_out, dim, n_tokens, eps
    );
}

void abyss_launch_swiglu_f32(
    const float * d_gate,
    const float * d_up,
    float       * d_out,
    int total_elements
) {
    const int threads = 256;
    const int blocks  = (total_elements + threads - 1) / threads;
    hipLaunchKernelGGL(
        kernel_swiglu_fused_f32,
        dim3(blocks),
        dim3(threads),
        0, 0,
        d_gate, d_up, d_out, total_elements
    );
}

void abyss_launch_add_f32(
    float       * d_dst,
    const float * d_src,
    int total_elements
) {
    const int threads = 256;
    const int blocks  = (total_elements + threads - 1) / threads;
    hipLaunchKernelGGL(
        kernel_add_f32,
        dim3(blocks),
        dim3(threads),
        0, 0,
        d_dst, d_src, total_elements
    );
}

void abyss_launch_gemm_q8_0(
    const void  * d_weights_q8_0,
    const float * d_acts_f32,
    void        * d_acts_q8_1_scratch,
    const float * d_bias,
    float       * d_out,
    float weight_scale,
    int n_cols,
    int n_rows,
    int m_tokens
) {
    const int n_blocks = n_cols >> 5;
    hipLaunchKernelGGL(
        kernel_quantize_f32_q8_1,
        dim3(n_blocks, m_tokens),
        dim3(32),
        0, 0,
        d_acts_f32,
        reinterpret_cast<block_q8_1 *>(d_acts_q8_1_scratch),
        n_blocks,
        m_tokens
    );

    if (m_tokens >= 8 && n_rows >= 64 && n_cols >= 64) {
        const int grid_n = (n_rows + TILE_N - 1) / TILE_N;
        for (int m_off = 0; m_off < m_tokens; m_off += TILE_M) {
            hipLaunchKernelGGL(
                kernel_wmma_tiled_q8_0_q8_1_gfx1151,
                dim3(grid_n), dim3(128), 0, 0,
                reinterpret_cast<const block_q8_0 *>(d_weights_q8_0),
                reinterpret_cast<const block_q8_1 *>(d_acts_q8_1_scratch),
                d_bias, d_out, weight_scale, n_cols, n_rows, m_tokens, m_off
            );
        }
        return;
    }

    const int grid = (n_rows + 3) / 4;
    if (m_tokens <= 1) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gemm_q8_0_q8_1_wave32<1>),
            dim3(grid), dim3(128), 0, 0,
            reinterpret_cast<const block_q8_0 *>(d_weights_q8_0),
            reinterpret_cast<const block_q8_1 *>(d_acts_q8_1_scratch),
            d_bias, d_out, weight_scale, n_cols, n_rows, m_tokens
        );
    } else if (m_tokens <= 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gemm_q8_0_q8_1_wave32<8>),
            dim3(grid), dim3(128), 0, 0,
            reinterpret_cast<const block_q8_0 *>(d_weights_q8_0),
            reinterpret_cast<const block_q8_1 *>(d_acts_q8_1_scratch),
            d_bias, d_out, weight_scale, n_cols, n_rows, m_tokens
        );
    } else {
        for (int m_off = 0; m_off < m_tokens; m_off += 16) {
            const int cur_m = min(16, m_tokens - m_off);
            const block_q8_1 * a_ptr = reinterpret_cast<const block_q8_1 *>(d_acts_q8_1_scratch) + (size_t)m_off * n_blocks;
            float * o_ptr = d_out + (size_t)m_off * n_rows;
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_gemm_q8_0_q8_1_wave32<16>),
                dim3(grid), dim3(128), 0, 0,
                reinterpret_cast<const block_q8_0 *>(d_weights_q8_0),
                a_ptr,
                d_bias, o_ptr, weight_scale, n_cols, n_rows, cur_m
            );
        }
    }
}

void abyss_launch_gemm_rocmfp4_fast(
    const void  * d_weights_fp4,
    const float * d_acts_f32,
    const float * d_bias,
    float       * d_out,
    float weight_scale,
    int n_cols,
    int n_rows,
    int m_tokens
) {
    const int grid = (n_rows + 3) / 4;
    if (m_tokens <= 1) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gemm_rocmfp4_fast_wave32<1>),
            dim3(grid), dim3(128), 0, 0,
            reinterpret_cast<const block_rocmfp4_fast *>(d_weights_fp4),
            d_acts_f32, d_bias, d_out, weight_scale, n_cols, n_rows, m_tokens
        );
    } else if (m_tokens <= 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gemm_rocmfp4_fast_wave32<8>),
            dim3(grid), dim3(128), 0, 0,
            reinterpret_cast<const block_rocmfp4_fast *>(d_weights_fp4),
            d_acts_f32, d_bias, d_out, weight_scale, n_cols, n_rows, m_tokens
        );
    } else {
        for (int m_off = 0; m_off < m_tokens; m_off += 16) {
            const int cur_m = min(16, m_tokens - m_off);
            const float * a_ptr = d_acts_f32 + (size_t)m_off * n_cols;
            float * o_ptr = d_out + (size_t)m_off * n_rows;
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_gemm_rocmfp4_fast_wave32<16>),
                dim3(grid), dim3(128), 0, 0,
                reinterpret_cast<const block_rocmfp4_fast *>(d_weights_fp4),
                a_ptr, d_bias, o_ptr, weight_scale, n_cols, n_rows, cur_m
            );
        }
    }
}

void abyss_launch_gemm_f16(
    const void  * d_weights_f16,
    const float * d_acts_f32,
    const float * d_bias,
    float       * d_out,
    float weight_scale,
    int n_cols,
    int n_rows,
    int m_tokens
) {
    const int grid = (n_rows + 3) / 4;
    hipLaunchKernelGGL(
        kernel_gemm_f16_f32,
        dim3(grid), dim3(128), 0, 0,
        reinterpret_cast<const uint16_t *>(d_weights_f16),
        d_acts_f32, d_bias, d_out, weight_scale, n_cols, n_rows, m_tokens
    );
}

void abyss_launch_gemm_f32(
    const void  * d_weights_f32,
    const float * d_acts_f32,
    const float * d_bias,
    float       * d_out,
    float weight_scale,
    int n_cols,
    int n_rows,
    int m_tokens
) {
    const int grid = (n_rows + 3) / 4;
    hipLaunchKernelGGL(
        kernel_gemm_f32_f32,
        dim3(grid), dim3(128), 0, 0,
        reinterpret_cast<const float *>(d_weights_f32),
        d_acts_f32, d_bias, d_out, weight_scale, n_cols, n_rows, m_tokens
    );
}

void abyss_launch_deltanet_conv1d_silu(
    const float * d_qkv_mixed,
    const float * d_conv_w,
    float       * d_conv_hist_bank,
    float       * d_conv_out,
    const int   * d_parent_slot,
    const int   * d_out_slot,
    int conv_dim,
    int d_conv,
    int m_tokens
) {
    const int threads = 256;
    const int blocks  = (conv_dim + threads - 1) / threads;
    hipLaunchKernelGGL(
        kernel_deltanet_conv1d_silu_f32,
        dim3(blocks), dim3(threads), 0, 0,
        d_qkv_mixed, d_conv_w, d_conv_hist_bank, d_conv_out,
        d_parent_slot, d_out_slot, conv_dim, d_conv, m_tokens
    );
}

void abyss_launch_gated_deltanet_tree_step(
    const float * d_qkv_conv_silu,
    const float * d_z_gate,
    const float * d_alpha_raw,
    const float * d_beta_raw,
    const float * d_ssm_dt_bias,
    const float * d_ssm_a,
    const float * d_ssm_norm_w,
    float       * d_state_bank,
    const int   * d_parent_slot,
    const int   * d_out_slot,
    float       * d_attn_out,
    int m_tokens,
    float eps
) {
    hipLaunchKernelGGL(
        kernel_gated_deltanet_tree_step_f32,
        dim3(48),
        dim3(128),
        0, 0,
        d_qkv_conv_silu, d_z_gate, d_alpha_raw, d_beta_raw,
        d_ssm_dt_bias, d_ssm_a, d_ssm_norm_w,
        d_state_bank, d_parent_slot, d_out_slot, d_attn_out,
        m_tokens, eps
    );
}

void abyss_launch_dflash2_conv2(
    const float * d_hidden,
    const float * d_dynamic,
    const float * d_base,
    float       * d_out,
    int hidden_size,
    int group_size,
    int block_size,
    int n_tokens,
    int side
) {
    const int total = n_tokens * hidden_size;
    const int threads = 256;
    const int blocks  = (total + threads - 1) / threads;
    hipLaunchKernelGGL(
        kernel_dflash2_conv2_f32,
        dim3(blocks), dim3(threads), 0, 0,
        d_hidden, d_dynamic, d_base, d_out,
        hidden_size, group_size, block_size, n_tokens, side
    );
}

void abyss_launch_wide_topk16(
    const float * d_logits,
    float       * d_part_vals,
    int32_t     * d_part_idxs,
    float       * d_top_vals,
    int32_t     * d_top_idxs,
    int n_vocab,
    int n_tokens
) {
    const int n_chunks = (n_vocab + 2047) / 2048;
    hipLaunchKernelGGL(
        kernel_wide_topk16_stage1,
        dim3(n_chunks, n_tokens), dim3(256), 0, 0,
        d_logits, d_part_vals, d_part_idxs, n_vocab, n_chunks
    );
    hipLaunchKernelGGL(
        kernel_wide_topk16_stage2,
        dim3(n_tokens), dim3(32), 0, 0,
        d_part_vals, d_part_idxs, d_top_vals, d_top_idxs, n_chunks
    );
}

void abyss_launch_wmma_tiled_q8_0(
    const void  * d_weights_q8_0,
    const void  * d_acts_q8_1,
    const float * d_bias,
    float       * d_out,
    float weight_scale,
    int n_cols,
    int n_rows,
    int m_tokens
) {
    const int grid_n = (n_rows + TILE_N - 1) / TILE_N;
    for (int m_off = 0; m_off < m_tokens; m_off += TILE_M) {
        hipLaunchKernelGGL(
            kernel_wmma_tiled_q8_0_q8_1_gfx1151,
            dim3(grid_n), dim3(128), 0, 0,
            reinterpret_cast<const block_q8_0 *>(d_weights_q8_0),
            reinterpret_cast<const block_q8_1 *>(d_acts_q8_1),
            d_bias, d_out, weight_scale, n_cols, n_rows, m_tokens, m_off
        );
    }
}

void abyss_launch_wmma_tiled_rocmfp4_fast(
    const void  * d_weights_fp4,
    const float * d_acts_f32,
    const float * d_bias,
    float       * d_out,
    float weight_scale,
    int n_cols,
    int n_rows,
    int m_tokens
) {
    const int grid_n = (n_rows + 3) / 4;
    for (int m_off = 0; m_off < m_tokens; m_off += TILE_M) {
        hipLaunchKernelGGL(
            kernel_wmma_tiled_rocmfp4_fast_gfx1151,
            dim3(grid_n), dim3(128), 0, 0,
            reinterpret_cast<const block_rocmfp4_fast *>(d_weights_fp4),
            d_acts_f32, d_bias, d_out, weight_scale, n_cols, n_rows, m_tokens, m_off
        );
    }
}

void abyss_launch_tree_flash_decoding_gqa_f16(
    const float    * d_q_normed,
    const float    * d_gate,
    const uint16_t * d_k_cache_f16,
    const uint16_t * d_v_cache_f16,
    const uint16_t * d_tree_mask,
    float          * d_attn_out,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int base_n_past
) {
    hipLaunchKernelGGL(
        kernel_tree_flash_decoding_gqa_f16,
        dim3(n_head, n_tokens), dim3(head_dim), 0, 0,
        d_q_normed, d_gate, d_k_cache_f16, d_v_cache_f16, d_tree_mask,
        d_attn_out, n_tokens, n_head, n_head_kv, head_dim, base_n_past
    );
}

void abyss_launch_tree_flash_decoding_gqa_q8_0(
    const float    * d_q_normed,
    const float    * d_gate,
    const void     * d_k_cache_q8,
    const void     * d_v_cache_q8,
    const uint16_t * d_tree_mask,
    float          * d_attn_out,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int base_n_past
) {
    hipLaunchKernelGGL(
        kernel_tree_flash_decoding_gqa_q8_0,
        dim3(n_head, n_tokens), dim3(head_dim), 0, 0,
        d_q_normed, d_gate,
        reinterpret_cast<const block_q8_0 *>(d_k_cache_q8),
        reinterpret_cast<const block_q8_0 *>(d_v_cache_q8),
        d_tree_mask, d_attn_out, n_tokens, n_head, n_head_kv, head_dim, base_n_past
    );
}

void abyss_launch_fused_residual_rmsnorm_q8_1(
    float       * d_hidden_inout,
    const float * d_residual,
    const float * d_norm_weight,
    float       * d_normed_out,
    void        * d_q8_1_out,
    int dim,
    int n_tokens,
    float eps
) {
    hipLaunchKernelGGL(
        kernel_fused_residual_rmsnorm_q8_1,
        dim3(n_tokens), dim3(256), 0, 0,
        d_hidden_inout, d_residual, d_norm_weight, d_normed_out,
        reinterpret_cast<block_q8_1 *>(d_q8_1_out),
        dim, n_tokens, eps
    );
}

void abyss_launch_fused_qkv_gate_imrope_kv_append(
    const float   * d_q_full,
    const float   * d_k_in,
    const float   * d_v_in,
    const float   * d_q_norm_w,
    const float   * d_k_norm_w,
    const int32_t * d_pos_4d,
    float         * d_q_out,
    float         * d_gate_out,
    uint16_t      * d_k_cache_f16,
    uint16_t      * d_v_cache_f16,
    void          * d_k_cache_q8,
    void          * d_v_cache_q8,
    int   n_tokens,
    int   n_head,
    int   n_head_kv,
    int   head_dim,
    int   n_rot,
    int   s0,
    int   s1,
    int   s2,
    int   is_imrope,
    float freq_base,
    float eps,
    int   base_n_past
) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_fused_qkv_gate_imrope_kv_append<false>),
        dim3(n_tokens, n_head + n_head_kv), dim3(head_dim), 0, 0,
        d_q_full, d_k_in, d_v_in, d_q_norm_w, d_k_norm_w, d_pos_4d,
        d_q_out, d_gate_out, d_k_cache_f16, d_v_cache_f16,
        reinterpret_cast<block_q8_0 *>(d_k_cache_q8),
        reinterpret_cast<block_q8_0 *>(d_v_cache_q8),
        nullptr,
        n_tokens, n_head, n_head_kv, head_dim, n_rot,
        s0, s1, s2, is_imrope, freq_base, eps, base_n_past
    );
}

int abyss_launch_qkv_imrope_prepare(
    const float *q_full, const float *k_in,
    const float *q_norm_w, const float *k_norm_w, const int32_t *pos_4d,
    float *q_out, float *gate_out, float *k_prepared,
    int n_tokens, int n_head, int n_head_kv, int head_dim, int n_rot,
    int s0, int s1, int s2, int is_imrope, float freq_base, float eps
) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_fused_qkv_gate_imrope_kv_append<true>),
        dim3(n_tokens, n_head + n_head_kv), dim3(head_dim), 0, 0,
        q_full, k_in, nullptr, q_norm_w, k_norm_w, pos_4d, q_out, gate_out,
        nullptr, nullptr, nullptr, nullptr, k_prepared,
        n_tokens, n_head, n_head_kv, head_dim, n_rot,
        s0, s1, s2, is_imrope, freq_base, eps, 0
    );
    return hipGetLastError();
}

}
