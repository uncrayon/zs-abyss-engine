#include "qwen4_q8_moe.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

// ============================================================================
// Internal Encapsulated Quantization Formats (EXACT match to qwen38_gemm.hip)
// ============================================================================
struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "GGUF block_q8_0 must be 34 bytes");

// Unified Q8_1 group: 4 blocks of 32 elements = 128 elements in 144 bytes (16B aligned).
// Matches kernels/qwen38_gemm.hip:22-26 verbatim for zero-conversion interop!
struct alignas(16) q8_1_group {
    int32_t qs[32]; // sub-block s (0..3) at qs[s*8 .. s*8+7] (16B aligned!)
    float d[4];     // FP32 scale for sub-block s (0..3)
};
static_assert(sizeof(q8_1_group) == 144, "q8_1_group must be 144 bytes");

using Int4   = int __attribute__((ext_vector_type(4)));
using Int8   = int __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

struct __attribute__((packed)) block_q4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(block_q4_0) == 18, "GGUF block_q4_0 must be 18 bytes");

struct ArgmaxPairQ4 {
    float val;
    uint32_t idx;
};

constexpr int LM_PERSISTENT_WGS = 160; // 4 WGs/CU x 40 CUs on gfx1151
constexpr int MOE_WMMA_MIN_CNT  = 5;   // cnt in [1..4] -> sudot4; cnt >= 5 -> INT8 WMMA

// ============================================================================
// Device Primitives
// ============================================================================
__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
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
        v += __shfl_xor(v, off, 32);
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

// 0-cycle compiler barrier on AMDGPU VGPR: prevents -ffast-math from reassociating
// or contracting FP ops across M=1 vs M>=2 so M=1 == MTP is 100.000% bit-exact!
__device__ __forceinline__ float fp_barrier(float x) {
    asm("" : "+v"(x));
    return x;
}

// Half-wave (16-lane) reductions using width=32 with mask < 16 (never crosses lane bit 4!).
__device__ __forceinline__ float halfwave16_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fp_barrier(v + __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float halfwave16_max(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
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
    (void)a;
    (void)b;
    return c;
#endif
}

// Pack 4 int8 values from 4 consecutive lanes (lane & 3 == 0..3) into an int32 on lane (lane & 3 == 0).
__device__ __forceinline__ int32_t pack4_i8_wave(int32_t q) {
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor(b0, 1, 32);
    const uint32_t b2 = __shfl_xor(b0, 2, 32);
    const uint32_t b3 = __shfl_xor(b1, 2, 32);
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Zero-pad trailing sub-blocks (out_sub+1..3) when N_ff is a multiple of 32 but not 128.
__device__ __forceinline__ void pad_trailing_q8_subblocks_wave(
    q8_1_group& dst, int out_blk, int n_out_blks, int N_ff, int lane
) {
    if (out_blk == n_out_blks - 1 && (N_ff & 127) != 0) {
        const int out_sub = out_blk & 3;
        for (int s = out_sub + 1; s < 4; ++s) {
            if (lane < 8) dst.qs[s * 8 + lane] = 0;
            if (lane == 0) dst.d[s] = 0.0f;
        }
    }
}

__device__ __forceinline__ void pad_trailing_q8_subblocks_halfwave(
    q8_1_group& dst, int out_blk, int n_out_blks, int N_ff, int lane16
) {
    if (out_blk == n_out_blks - 1 && (N_ff & 127) != 0) {
        const int out_sub = out_blk & 3;
        for (int s = out_sub + 1; s < 4; ++s) {
            if (lane16 < 8) dst.qs[s * 8 + lane16] = 0;
            if (lane16 == 0) dst.d[s] = 0.0f;
        }
    }
}

// ============================================================================
// 0. Fast GPU CSR Schedule Builder (M=1 single-wave sort; M>=2 512-thread scan)
// ============================================================================
__global__ __launch_bounds__(32)
void k_moe_build_schedule_m1(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ out_unique_experts,
    int32_t* __restrict__ out_offsets,
    int32_t* __restrict__ out_pair_tokens,
    int32_t* __restrict__ out_pair_slots,
    int32_t* __restrict__ out_n_unique,
    int top_k
) {
    const int lane = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_e[16];
    __shared__ int32_t s_s[16];

    if (lane == 0) {
        for (int k = 0; k < top_k; ++k) {
            const int32_t eid = topk_ids[k];
            int pos = k;
            while (pos > 0 && s_e[pos - 1] > eid) {
                s_e[pos] = s_e[pos - 1];
                s_s[pos] = s_s[pos - 1];
                --pos;
            }
            s_e[pos] = eid;
            s_s[pos] = k;
        }
    }
    __builtin_amdgcn_wave_barrier();

    if (lane < top_k) {
        out_unique_experts[lane] = s_e[lane];
        out_offsets[lane]        = lane;
        out_pair_tokens[lane]    = 0;
        out_pair_slots[lane]     = s_s[lane];
    }
    if (lane == 0) {
        out_offsets[top_k] = top_k;
        *out_n_unique      = top_k;
    }
}

__global__ __launch_bounds__(512)
void k_moe_build_schedule_general(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ out_unique_experts,
    int32_t* __restrict__ out_offsets,
    int32_t* __restrict__ out_pair_tokens,
    int32_t* __restrict__ out_pair_slots,
    int32_t* __restrict__ out_n_unique,
    int M,
    int n_experts,
    int top_k
) {
    const int tid   = static_cast<int>(threadIdx.x); // 0..511 (1 thread per expert)
    const int wave  = tid >> 5;                      // 0..15
    const int lane  = tid & 31;
    const int total = M * top_k;

    __shared__ int32_t s_count[512];
    __shared__ int32_t s_cursor[512];
    __shared__ int32_t s_wsum_cnt[16];
    __shared__ int32_t s_wsum_act[16];

    s_count[tid] = 0;
    __syncthreads();

    // 1. Histogram expert counts in LDS
    for (int p = tid; p < total; p += 512) {
        const int eid = topk_ids[p];
        if (eid >= 0 && eid < n_experts) {
            atomicAdd(&s_count[eid], 1);
        }
    }
    __syncthreads();

    // 2. Exclusive prefix sums for active-unique index & CSR offsets
    const int cnt = (tid < n_experts) ? s_count[tid] : 0;
    const int act = (cnt > 0) ? 1 : 0;

    int inc_cnt = cnt;
    int inc_act = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int pc = __shfl_up(inc_cnt, off, 32);
        const int pa = __shfl_up(inc_act, off, 32);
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

    if (wave == 0 && lane < 16) {
        int wc = s_wsum_cnt[lane];
        int wa = s_wsum_act[lane];
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int pc = __shfl_up(wc, off, 32);
            const int pa = __shfl_up(wa, off, 32);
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
        const int total_u = s_wsum_act[15];
        out_offsets[total_u] = total;
        *out_n_unique        = total_u;
    }
    __syncthreads();

    // 3. Scatter (token, slot) pairs into CSR order
    for (int p = tid; p < total; p += 512) {
        const int eid = topk_ids[p];
        if (eid >= 0 && eid < n_experts) {
            const int pos = atomicAdd(&s_cursor[eid], 1);
            out_pair_tokens[pos] = p / top_k;
            out_pair_slots[pos]  = p % top_k;
        }
    }
}

// ============================================================================
// 1. Decode / Verify / Batched Q8_0 MoE Gate + Up + SwiGLU -> q8_1_group
// ============================================================================

// 1A. Ultra-low-overhead M=1 (or direct ungrouped slot) kernel:
//     - 32 waves (1024t), 1 row/wave = ALL 32 rows of 1 Q8_1 sub-block issued simultaneously!
//     - ~46 VGPRs, Occ=16, ZERO serialized row loops, ZERO K-loop barriers -> 212+ GB/s cold-DRAM!
//     - Single __syncthreads() at the end to quantize all 32 SwiGLU rows into 1 Q8_1 sub-block!
template<bool HAS_SCHED, bool WRITE_F32>
__global__ __launch_bounds__(1024)
void k_moe_gate_up_swiglu_q8_0_m1(
    const block_q8_0* __restrict__ w_gate_exps,
    const block_q8_0* __restrict__ w_up_exps,
    const q8_1_group* __restrict__ x_q8,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    const int32_t* __restrict__ topk_ids,
    q8_1_group* __restrict__ h_q8_out,
    float* __restrict__ h_f32_out,
    int N_ff,
    int n_kb,
    int in_row_groups,
    int out_row_groups,
    int top_k,
    size_t exp_blocks
) {
    const int u = static_cast<int>(blockIdx.y);
    int eid, tok, slot;
    if constexpr (HAS_SCHED) {
        if (u >= *n_unique_ptr) return;
        const int p_start = offsets[u];
        if (offsets[u + 1] <= p_start) return;
        eid  = unique_experts[u];
        tok  = pair_tokens[p_start];
        slot = tok * top_k + pair_slots[p_start];
    } else {
        eid  = topk_ids[u];
        tok  = u / top_k;
        slot = u;
    }

    const int tid      = static_cast<int>(threadIdx.x);
    const int wave     = tid >> 5;  // 0..31 (32 waves = 1 row/wave!)
    const int lane     = tid & 31;
    const int out_blk  = static_cast<int>(blockIdx.x); // 0 .. N_ff/32 - 1
    const int row_base = out_blk * 32;
    const int row0     = row_base + wave;

    const block_q8_0* g_exp = w_gate_exps + size_t(eid) * exp_blocks;
    const block_q8_0* u_exp = w_up_exps   + size_t(eid) * exp_blocks;
    const q8_1_group* x_row = x_q8        + size_t(tok) * in_row_groups;

    float ga0 = 0.0f, ua0 = 0.0f;
    for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
        const int kb = kb0 + lane;
        if (kb < n_kb) {
            const q8_1_group& grp = x_row[kb >> 2];
            const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(kb & 3) * 8]);
            const Int4 q0 = qp[0];
            const Int4 q1 = qp[1];
            const float sa = grp.d[kb & 3];

            int32_t wg0[8], wu0[8];
            const block_q8_0& bg0 = g_exp[size_t(row0) * n_kb + kb];
            const block_q8_0& bu0 = u_exp[size_t(row0) * n_kb + kb];
            __builtin_memcpy(wg0, bg0.qs, 32);
            __builtin_memcpy(wu0, bu0.qs, 32);
            const float sg0 = fp16_to_f32(bg0.d);
            const float su0 = fp16_to_f32(bu0.d);

            int32_t dg0 = 0, du0 = 0;
            dg0 = dot4_i8(wg0[0], q0[0], dg0); du0 = dot4_i8(wu0[0], q0[0], du0);
            dg0 = dot4_i8(wg0[1], q0[1], dg0); du0 = dot4_i8(wu0[1], q0[1], du0);
            dg0 = dot4_i8(wg0[2], q0[2], dg0); du0 = dot4_i8(wu0[2], q0[2], du0);
            dg0 = dot4_i8(wg0[3], q0[3], dg0); du0 = dot4_i8(wu0[3], q0[3], du0);
            dg0 = dot4_i8(wg0[4], q1[0], dg0); du0 = dot4_i8(wu0[4], q1[0], du0);
            dg0 = dot4_i8(wg0[5], q1[1], dg0); du0 = dot4_i8(wu0[5], q1[1], du0);
            dg0 = dot4_i8(wg0[6], q1[2], dg0); du0 = dot4_i8(wu0[6], q1[2], du0);
            dg0 = dot4_i8(wg0[7], q1[3], dg0); du0 = dot4_i8(wu0[7], q1[3], du0);

            ga0 = __fmaf_rn(sg0 * sa, float(dg0), ga0);
            ua0 = __fmaf_rn(su0 * sa, float(du0), ua0);
        }
    }

    __shared__ float s_swiglu[32];
    const float gv0 = wave32_sum(ga0);
    const float uv0 = wave32_sum(ua0);
    if (lane == 0) {
        s_swiglu[wave] = silu_f32(gv0) * uv0;
    }
    __syncthreads();

    if (wave == 0) {
        const float v    = s_swiglu[lane];
        const float amax = wave32_max(fabsf(v));
        const float d    = amax * (1.0f / 127.0f);
        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q  = max(-127, min(127, __float2int_rn(v * inv)));
        const int32_t pk = pack4_i8_wave(q);

        const int out_g   = out_blk >> 2;
        const int out_sub = out_blk & 3;
        q8_1_group& dst   = h_q8_out[size_t(slot) * out_row_groups + out_g];
        if ((lane & 3) == 0) {
            dst.qs[out_sub * 8 + (lane >> 2)] = pk;
        }
        if (lane == 0) {
            dst.d[out_sub] = d;
        }
        pad_trailing_q8_subblocks_wave(dst, out_blk, N_ff >> 5, N_ff, lane);

        if constexpr (WRITE_F32) {
            h_f32_out[size_t(slot) * N_ff + row_base + lane] = v;
        }
    }
}

// 1B. Grouped-by-expert Decode / Verify / Batched (M = 2..24) & Prefill Small-Count Fallback:
//     - 16 waves (512t), 2 rows/wave = 32 rows/WG = 1 full Q8_1 sub-block!
//     - Loads each unique expert's w_gate & w_up ONCE for up to C_TILE tokens routed to it!
//     - Uniform fast path when cur_c == 1 skips LDS activation staging & K-loop barriers!
//     - For cur_c >= 2: stages q8_1_group into LDS + overlaps w_gate/w_up DRAM loads with barrier!
template<int C_TILE, bool WRITE_F32>
__global__ __launch_bounds__(512)
void k_moe_gate_up_swiglu_q8_0_grouped(
    const block_q8_0* __restrict__ w_gate_exps,
    const block_q8_0* __restrict__ w_up_exps,
    const q8_1_group* __restrict__ x_q8,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    q8_1_group* __restrict__ h_q8_out,
    float* __restrict__ h_f32_out,
    int N_ff,
    int n_kb,
    int in_row_groups,
    int out_row_groups,
    int top_k,
    size_t exp_blocks,
    int min_cnt,
    int max_cnt
) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt < min_cnt || cnt >= max_cnt) return;

    const int eid      = unique_experts[u];
    const int tid      = static_cast<int>(threadIdx.x);
    const int wave     = tid >> 5;  // 0..15 (16 waves, 2 rows/wave)
    const int lane     = tid & 31;
    const int out_blk  = static_cast<int>(blockIdx.x); // 0 .. N_ff/32 - 1
    const int row_base = out_blk * 32;
    const int row0     = row_base + wave * 2;
    const int n_out_blks = N_ff >> 5;

    const block_q8_0* g_exp = w_gate_exps + size_t(eid) * exp_blocks;
    const block_q8_0* u_exp = w_up_exps   + size_t(eid) * exp_blocks;

    __shared__ int32_t a_q[C_TILE][8][32];
    __shared__ float   a_d[C_TILE][32];
    __shared__ float   s_swiglu[C_TILE][33]; // +1 pad for zero bank conflicts
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);
        if (tid < cur_c) {
            const int p = p_start + c0 + tid;
            const int t = pair_tokens[p];
            s_tok[tid]  = t;
            s_slot[tid] = t * top_k + pair_slots[p];
        }
        __syncthreads();

        if (cur_c == 1) {
            // Uniform 1-token fast path: zero K-loop barriers, read x_q8 straight from L1!
            const q8_1_group* x_row = x_q8 + size_t(s_tok[0]) * in_row_groups;
            float ga0 = 0.0f, ua0 = 0.0f;
            float ga1 = 0.0f, ua1 = 0.0f;

            for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
                const int kb = kb0 + lane;
                if (kb < n_kb) {
                    const q8_1_group& grp = x_row[kb >> 2];
                    const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(kb & 3) * 8]);
                    const Int4 q0 = qp[0], q1 = qp[1];
                    const float sa = grp.d[kb & 3];

                    int32_t wg0[8], wu0[8], wg1[8], wu1[8];
                    const block_q8_0& bg0 = g_exp[size_t(row0 + 0) * n_kb + kb];
                    const block_q8_0& bu0 = u_exp[size_t(row0 + 0) * n_kb + kb];
                    const block_q8_0& bg1 = g_exp[size_t(row0 + 1) * n_kb + kb];
                    const block_q8_0& bu1 = u_exp[size_t(row0 + 1) * n_kb + kb];
                    __builtin_memcpy(wg0, bg0.qs, 32);
                    __builtin_memcpy(wu0, bu0.qs, 32);
                    __builtin_memcpy(wg1, bg1.qs, 32);
                    __builtin_memcpy(wu1, bu1.qs, 32);
                    const float sg0 = fp16_to_f32(bg0.d);
                    const float su0 = fp16_to_f32(bu0.d);
                    const float sg1 = fp16_to_f32(bg1.d);
                    const float su1 = fp16_to_f32(bu1.d);

                    int32_t dg0 = 0, du0 = 0, dg1 = 0, du1 = 0;
                    dg0 = dot4_i8(wg0[0], q0[0], dg0); du0 = dot4_i8(wu0[0], q0[0], du0);
                    dg1 = dot4_i8(wg1[0], q0[0], dg1); du1 = dot4_i8(wu1[0], q0[0], du1);
                    dg0 = dot4_i8(wg0[1], q0[1], dg0); du0 = dot4_i8(wu0[1], q0[1], du0);
                    dg1 = dot4_i8(wg1[1], q0[1], dg1); du1 = dot4_i8(wu1[1], q0[1], du1);
                    dg0 = dot4_i8(wg0[2], q0[2], dg0); du0 = dot4_i8(wu0[2], q0[2], du0);
                    dg1 = dot4_i8(wg1[2], q0[2], dg1); du1 = dot4_i8(wu1[2], q0[2], du1);
                    dg0 = dot4_i8(wg0[3], q0[3], dg0); du0 = dot4_i8(wu0[3], q0[3], du0);
                    dg1 = dot4_i8(wg1[3], q0[3], dg1); du1 = dot4_i8(wu1[3], q0[3], du1);
                    dg0 = dot4_i8(wg0[4], q1[0], dg0); du0 = dot4_i8(wu0[4], q1[0], du0);
                    dg1 = dot4_i8(wg1[4], q1[0], dg1); du1 = dot4_i8(wu1[4], q1[0], du1);
                    dg0 = dot4_i8(wg0[5], q1[1], dg0); du0 = dot4_i8(wu0[5], q1[1], du0);
                    dg1 = dot4_i8(wg1[5], q1[1], dg1); du1 = dot4_i8(wu1[5], q1[1], du1);
                    dg0 = dot4_i8(wg0[6], q1[2], dg0); du0 = dot4_i8(wu0[6], q1[2], du0);
                    dg1 = dot4_i8(wg1[6], q1[2], dg1); du1 = dot4_i8(wu1[6], q1[2], du1);
                    dg0 = dot4_i8(wg0[7], q1[3], dg0); du0 = dot4_i8(wu0[7], q1[3], du0);
                    dg1 = dot4_i8(wg1[7], q1[3], dg1); du1 = dot4_i8(wu1[7], q1[3], du1);

                    ga0 = __fmaf_rn(sg0 * sa, float(dg0), ga0);
                    ua0 = __fmaf_rn(su0 * sa, float(du0), ua0);
                    ga1 = __fmaf_rn(sg1 * sa, float(dg1), ga1);
                    ua1 = __fmaf_rn(su1 * sa, float(du1), ua1);
                }
            }

            const float gv0 = wave32_sum(ga0), uv0 = wave32_sum(ua0);
            const float gv1 = wave32_sum(ga1), uv1 = wave32_sum(ua1);
            if (lane == 0) {
                s_swiglu[0][wave * 2 + 0] = silu_f32(gv0) * uv0;
                s_swiglu[0][wave * 2 + 1] = silu_f32(gv1) * uv1;
            }
            __syncthreads();
        } else {
            // Multi-token grouped path: load w_gate & w_up ONCE, reuse across all cur_c tokens!
            float g_acc[2][C_TILE];
            float u_acc[2][C_TILE];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                #pragma unroll
                for (int c = 0; c < C_TILE; ++c) {
                    g_acc[r][c] = 0.0f;
                    u_acc[r][c] = 0.0f;
                }
            }

            for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
                const int kb  = kb0 + lane;
                const int g   = kb >> 2;
                const int sub = kb & 3;

                // Waves 0..C_TILE-1 cooperatively stage cur_c tokens into LDS (C_TILE <= 16 = WAVES!)
                if (wave < C_TILE) {
                    if (wave < cur_c && kb < n_kb) {
                        const q8_1_group& grp = x_q8[size_t(s_tok[wave]) * in_row_groups + g];
                        const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                        const Int4 q0 = qp[0], q1 = qp[1];
                        a_q[wave][0][lane] = q0[0]; a_q[wave][1][lane] = q0[1];
                        a_q[wave][2][lane] = q0[2]; a_q[wave][3][lane] = q0[3];
                        a_q[wave][4][lane] = q1[0]; a_q[wave][5][lane] = q1[1];
                        a_q[wave][6][lane] = q1[2]; a_q[wave][7][lane] = q1[3];
                        a_d[wave][lane]    = grp.d[sub];
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) a_q[wave][j][lane] = 0;
                        a_d[wave][lane] = 0.0f;
                    }
                }

                // Overlap global w_gate & w_up DRAM loads with __syncthreads()!
                int32_t wg[2][8], wu[2][8];
                float sg[2], su[2];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (kb < n_kb) {
                        const block_q8_0& bg = g_exp[size_t(row0 + r) * n_kb + kb];
                        const block_q8_0& bu = u_exp[size_t(row0 + r) * n_kb + kb];
                        __builtin_memcpy(wg[r], bg.qs, 32);
                        __builtin_memcpy(wu[r], bu.qs, 32);
                        sg[r] = fp16_to_f32(bg.d);
                        su[r] = fp16_to_f32(bu.d);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) { wg[r][j] = 0; wu[r][j] = 0; }
                        sg[r] = 0.0f;
                        su[r] = 0.0f;
                    }
                }
                __syncthreads();

                #pragma unroll
                for (int c = 0; c < C_TILE; ++c) {
                    const float sa = a_d[c][lane];
                    int32_t dg0 = 0, du0 = 0, dg1 = 0, du1 = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int32_t aw = a_q[c][j][lane];
                        dg0 = dot4_i8(wg[0][j], aw, dg0);
                        du0 = dot4_i8(wu[0][j], aw, du0);
                        dg1 = dot4_i8(wg[1][j], aw, dg1);
                        du1 = dot4_i8(wu[1][j], aw, du1);
                    }
                    g_acc[0][c] = __fmaf_rn(sg[0] * sa, float(dg0), g_acc[0][c]);
                    u_acc[0][c] = __fmaf_rn(su[0] * sa, float(du0), u_acc[0][c]);
                    g_acc[1][c] = __fmaf_rn(sg[1] * sa, float(dg1), g_acc[1][c]);
                    u_acc[1][c] = __fmaf_rn(su[1] * sa, float(du1), u_acc[1][c]);
                }
                __syncthreads();
            }

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int local_r = wave * 2 + r;
                #pragma unroll
                for (int c = 0; c < C_TILE; ++c) {
                    if (c < cur_c) {
                        const float gv = wave32_sum(g_acc[r][c]);
                        const float uv = wave32_sum(u_acc[r][c]);
                        if (lane == 0) {
                            s_swiglu[c][local_r] = silu_f32(gv) * uv;
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Waves 0..cur_c-1 quantize 32 SwiGLU outputs -> q8_1_group in parallel!
        if (wave < cur_c) {
            const float v    = s_swiglu[wave][lane];
            const float amax = wave32_max(fabsf(v));
            const float d    = amax * (1.0f / 127.0f);
            const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t q  = max(-127, min(127, __float2int_rn(v * inv)));
            const int32_t pk = pack4_i8_wave(q);

            const int out_g   = out_blk >> 2;
            const int out_sub = out_blk & 3;
            const int slot    = s_slot[wave];
            q8_1_group& dst   = h_q8_out[size_t(slot) * out_row_groups + out_g];
            if ((lane & 3) == 0) {
                dst.qs[out_sub * 8 + (lane >> 2)] = pk;
            }
            if (lane == 0) {
                dst.d[out_sub] = d;
            }
            pad_trailing_q8_subblocks_wave(dst, out_blk, n_out_blks, N_ff, lane);

            if constexpr (WRITE_F32) {
                h_f32_out[size_t(slot) * N_ff + row_base + lane] = v;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. Decode / Verify / Batched Q8_0 MoE Down + Weighted Accum
//    16-Lane Half-Wave sudot4 (1 full 32-elem Q8_0 block/lane -> K=512 = 1 step!)
// ============================================================================

// Shared helper to compute sigmoid(dot(w_shexp_gate, x_row)) across a 256-thread WG.
// Vectorized float4 / uint2 loads (4 elems/thread/iter) — identical tree across M=1, M=2..24, & prefill!
template<int THREADS>
__device__ __forceinline__ float compute_shexp_gate_wg(
    const float* __restrict__ x_row,
    const void* __restrict__ w_shexp_gate,
    int shexp_gate_type,
    int N_out,
    int tid
) {
    const int wave = tid >> 5;
    const int lane = tid & 31;
    constexpr int NWAVES = THREADS / 32;

    float dot = 0.0f;
    if ((N_out & 3) == 0) {
        const int n4 = N_out >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        if (shexp_gate_type == QWEN4M_GATE_TYPE_F32) {
            const float4* w4 = reinterpret_cast<const float4*>(w_shexp_gate);
            for (int i = tid; i < n4; i += THREADS) {
                const float4 wv = w4[i];
                const float4 xv = x4[i];
                dot = __fmaf_rn(wv.x, xv.x, dot);
                dot = __fmaf_rn(wv.y, xv.y, dot);
                dot = __fmaf_rn(wv.z, xv.z, dot);
                dot = __fmaf_rn(wv.w, xv.w, dot);
            }
        } else if (shexp_gate_type == QWEN4M_GATE_TYPE_F16) {
            const uint2* w2 = reinterpret_cast<const uint2*>(w_shexp_gate);
            for (int i = tid; i < n4; i += THREADS) {
                const uint2 raw = w2[i];
                const float4 xv = x4[i];
                dot = __fmaf_rn(fp16_to_f32(uint16_t(raw.x)),        xv.x, dot);
                dot = __fmaf_rn(fp16_to_f32(uint16_t(raw.x >> 16)),  xv.y, dot);
                dot = __fmaf_rn(fp16_to_f32(uint16_t(raw.y)),        xv.z, dot);
                dot = __fmaf_rn(fp16_to_f32(uint16_t(raw.y >> 16)),  xv.w, dot);
            }
        } else if (shexp_gate_type == QWEN4M_GATE_TYPE_BF16) {
            const uint2* w2 = reinterpret_cast<const uint2*>(w_shexp_gate);
            for (int i = tid; i < n4; i += THREADS) {
                const uint2 raw = w2[i];
                const float4 xv = x4[i];
                dot = __fmaf_rn(bf16_to_f32(uint16_t(raw.x)),        xv.x, dot);
                dot = __fmaf_rn(bf16_to_f32(uint16_t(raw.x >> 16)),  xv.y, dot);
                dot = __fmaf_rn(bf16_to_f32(uint16_t(raw.y)),        xv.z, dot);
                dot = __fmaf_rn(bf16_to_f32(uint16_t(raw.y >> 16)),  xv.w, dot);
            }
        }
    } else {
        if (shexp_gate_type == QWEN4M_GATE_TYPE_F32) {
            const float* wp = static_cast<const float*>(w_shexp_gate);
            for (int k = tid; k < N_out; k += THREADS) {
                dot = __fmaf_rn(wp[k], x_row[k], dot);
            }
        } else if (shexp_gate_type == QWEN4M_GATE_TYPE_F16) {
            const uint16_t* wp = static_cast<const uint16_t*>(w_shexp_gate);
            for (int k = tid; k < N_out; k += THREADS) {
                dot = __fmaf_rn(fp16_to_f32(wp[k]), x_row[k], dot);
            }
        } else if (shexp_gate_type == QWEN4M_GATE_TYPE_BF16) {
            const uint16_t* wp = static_cast<const uint16_t*>(w_shexp_gate);
            for (int k = tid; k < N_out; k += THREADS) {
                dot = __fmaf_rn(bf16_to_f32(wp[k]), x_row[k], dot);
            }
        }
    }
    dot = wave32_sum(dot);
    __shared__ float s_red[NWAVES];
    if (lane == 0) s_red[wave] = dot;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < NWAVES) ? s_red[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) s_red[0] = sigmoid_f32(tot);
    }
    __syncthreads();
    return s_red[0];
}

// 2A. M == 1 Single-Launch Fused Deterministic MoE Down + Weighted Sum + Optional Shared Expert:
//     - block(256) = 16 half-waves x 1 row/hw = 16 rows/WG -> 128 WGs for N_out=2048!
//       (Zero 40-CU tail starvation, ~36 VGPRs -> 2x occupancy, matches compute_shexp_gate_wg<256>!)
//     - Preloads all <=8 routed h_q8 rows (+ optional fused shexp_h_q8) into 5.2 KiB LDS ONCE
//       when n_kb == 16 (N_ff == 512), and uses IEEE-754 __fmul_rn + __fadd_rn so M==1 is
//       100.000% BIT-EXACT to M>=2 grouped MoE + reduce even under -ffast-math!
//     - When FUSED_SHEXP_DOWN == true, also computes w_down_shexp . shexp_h_q8 in-register
//       as the 9th expert (0 separate shexp_down launch, 0 shexp_out DRAM roundtrip!).
template<bool HAS_SCHED, bool FUSED_SHEXP_DOWN>
__global__ __launch_bounds__(256)
void k_moe_down_m1_fused_q8_0(
    const block_q8_0* __restrict__ w_down_exps,
    const q8_1_group* __restrict__ h_q8,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ x_opt,
    const void* __restrict__ w_shexp_gate_opt,
    int shexp_gate_type,
    const float* __restrict__ shexp_out_opt,
    const block_q8_0* __restrict__ w_down_shexp_opt,
    const q8_1_group* __restrict__ shexp_h_q8_opt,
    float* __restrict__ out,
    int accum,
    int N_out,
    int n_kb,
    int in_row_groups,
    int top_k,
    size_t exp_blocks
) {
    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int hw     = tid >> 4;                      // 0..15 half-waves
    const int lane16 = tid & 15;                      // 0..15 -> 16 blocks = 512 elems!
    const int row0   = static_cast<int>(blockIdx.x) * 16 + hw;
    const bool has0  = (row0 < N_out);

    const bool has_shexp = FUSED_SHEXP_DOWN
        ? (w_down_shexp_opt != nullptr && shexp_h_q8_opt != nullptr)
        : (shexp_out_opt != nullptr);

    float sh_gate = 1.0f;
    if (has_shexp && w_shexp_gate_opt != nullptr && x_opt != nullptr) {
        sh_gate = compute_shexp_gate_wg<256>(x_opt, w_shexp_gate_opt, shexp_gate_type, N_out, tid);
    }

    const int n_act = HAS_SCHED ? (*n_unique_ptr) : top_k;

    // Fast path for N_ff == 512 (n_kb == 16) & n_act <= 8: stage ALL active h_q8 rows (+ shexp_h_q8)
    // into 5.2 KiB LDS ONCE across the 16 half-waves -> ZERO h_q8 global loads in the 8-expert loop!
    __shared__ int32_t s_hq[9][8][16];
    __shared__ float   s_hd[9][16];
    __shared__ int32_t s_eid[8];
    __shared__ float   s_wt[8];

    if (n_kb == 16 && n_act <= 8) {
        if (hw < n_act) {
            int eid, slot;
            if constexpr (HAS_SCHED) {
                eid  = unique_experts[hw];
                slot = pair_slots[offsets[hw]];
            } else {
                eid  = topk_ids[hw];
                slot = hw;
            }
            if (lane16 == 0) {
                s_eid[hw] = eid;
                s_wt[hw]  = topk_w[slot];
            }
            const q8_1_group* h_row = h_q8 + size_t(slot) * in_row_groups;
            const q8_1_group& grp   = h_row[lane16 >> 2];
            const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(lane16 & 3) * 8]);
            const Int4 h0 = qp[0], h1 = qp[1];
            s_hq[hw][0][lane16] = h0[0]; s_hq[hw][1][lane16] = h0[1];
            s_hq[hw][2][lane16] = h0[2]; s_hq[hw][3][lane16] = h0[3];
            s_hq[hw][4][lane16] = h1[0]; s_hq[hw][5][lane16] = h1[1];
            s_hq[hw][6][lane16] = h1[2]; s_hq[hw][7][lane16] = h1[3];
            s_hd[hw][lane16]    = grp.d[lane16 & 3];
        } else if constexpr (FUSED_SHEXP_DOWN) {
            if (hw == 8 && has_shexp) {
                const q8_1_group& grp = shexp_h_q8_opt[lane16 >> 2];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(lane16 & 3) * 8]);
                const Int4 h0 = qp[0], h1 = qp[1];
                s_hq[8][0][lane16] = h0[0]; s_hq[8][1][lane16] = h0[1];
                s_hq[8][2][lane16] = h0[2]; s_hq[8][3][lane16] = h0[3];
                s_hq[8][4][lane16] = h1[0]; s_hq[8][5][lane16] = h1[1];
                s_hq[8][6][lane16] = h1[2]; s_hq[8][7][lane16] = h1[3];
                s_hd[8][lane16]    = grp.d[lane16 & 3];
            }
        }
        __syncthreads();

        if (!has0) return;

        float total0 = 0.0f;

        // Overlap 2 experts' weight DRAM loads when available to maximize LPDDR5X latency hiding!
        int s = 0;
        for (; s + 1 < n_act; s += 2) {
            const block_q8_0* w_exp_a = w_down_exps + size_t(s_eid[s]) * exp_blocks;
            const block_q8_0* w_exp_b = w_down_exps + size_t(s_eid[s + 1]) * exp_blocks;

            int32_t w0a[8], w0b[8];
            const block_q8_0& b0a = w_exp_a[size_t(row0) * 16 + lane16];
            __builtin_memcpy(w0a, b0a.qs, 32);
            const float sw0a = fp16_to_f32(b0a.d);

            const block_q8_0& b0b = w_exp_b[size_t(row0) * 16 + lane16];
            __builtin_memcpy(w0b, b0b.qs, 32);
            const float sw0b = fp16_to_f32(b0b.d);

            int32_t d0a = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                d0a = dot4_i8(w0a[j], s_hq[s][j][lane16], d0a);
            }
            const float sha = s_hd[s][lane16];
            const float p0a = fp_barrier(halfwave16_sum(fp_barrier(fp_barrier(sw0a * sha) * float(d0a))) * s_wt[s]);

            int32_t d0b = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                d0b = dot4_i8(w0b[j], s_hq[s + 1][j][lane16], d0b);
            }
            const float shb = s_hd[s + 1][lane16];
            const float p0b = fp_barrier(halfwave16_sum(fp_barrier(fp_barrier(sw0b * shb) * float(d0b))) * s_wt[s + 1]);

            total0 = fp_barrier(total0 + p0a);
            total0 = fp_barrier(total0 + p0b);
        }
        for (; s < n_act; ++s) {
            const block_q8_0* w_exp = w_down_exps + size_t(s_eid[s]) * exp_blocks;
            int32_t w0[8];
            const block_q8_0& b0 = w_exp[size_t(row0) * 16 + lane16];
            __builtin_memcpy(w0, b0.qs, 32);
            const float sw0 = fp16_to_f32(b0.d);
            int32_t d0 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                d0 = dot4_i8(w0[j], s_hq[s][j][lane16], d0);
            }
            const float sh = s_hd[s][lane16];
            const float p0 = fp_barrier(halfwave16_sum(fp_barrier(fp_barrier(sw0 * sh) * float(d0))) * s_wt[s]);
            total0 = fp_barrier(total0 + p0);
        }

        if constexpr (FUSED_SHEXP_DOWN) {
            if (has_shexp) {
                int32_t w0[8];
                const block_q8_0& b0 = w_down_shexp_opt[size_t(row0) * 16 + lane16];
                __builtin_memcpy(w0, b0.qs, 32);
                const float sw0 = fp16_to_f32(b0.d);
                int32_t d0 = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    d0 = dot4_i8(w0[j], s_hq[8][j][lane16], d0);
                }
                const float sh = s_hd[8][lane16];
                const float sh_v0 = halfwave16_sum(fp_barrier(fp_barrier(sw0 * sh) * float(d0)));
                if (lane16 == 0) {
                    total0 = __fmaf_rn(sh_gate, sh_v0, total0);
                }
            }
        } else {
            if (lane16 == 0 && shexp_out_opt != nullptr) {
                total0 = __fmaf_rn(sh_gate, shexp_out_opt[row0], total0);
            }
        }

        if (lane16 == 0) {
            if (accum) out[row0] = __fadd_rn(out[row0], total0);
            else       out[row0] = total0;
        }
        return;
    }

    if (!has0) return;

    float total0 = 0.0f;

    for (int s = 0; s < n_act; ++s) {
        int eid, slot;
        if constexpr (HAS_SCHED) {
            eid  = unique_experts[s];
            slot = pair_slots[offsets[s]];
        } else {
            eid  = topk_ids[s];
            slot = s;
        }
        const float wt = topk_w[slot];
        const block_q8_0* w_exp = w_down_exps + size_t(eid) * exp_blocks;
        const q8_1_group* h_row = h_q8        + size_t(slot) * in_row_groups;

        float acc0 = 0.0f;
        for (int kb0 = 0; kb0 < n_kb; kb0 += 16) {
            const int kb = kb0 + lane16;
            if (kb < n_kb) {
                const q8_1_group& grp = h_row[kb >> 2];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(kb & 3) * 8]);
                const Int4 h0 = qp[0], h1 = qp[1];
                const float sh = grp.d[kb & 3];

                int32_t w0[8];
                const block_q8_0& b0 = w_exp[size_t(row0) * n_kb + kb];
                __builtin_memcpy(w0, b0.qs, 32);
                const float sw0 = fp16_to_f32(b0.d);

                int32_t d0 = 0;
                d0 = dot4_i8(w0[0], h0[0], d0);
                d0 = dot4_i8(w0[1], h0[1], d0);
                d0 = dot4_i8(w0[2], h0[2], d0);
                d0 = dot4_i8(w0[3], h0[3], d0);
                d0 = dot4_i8(w0[4], h1[0], d0);
                d0 = dot4_i8(w0[5], h1[1], d0);
                d0 = dot4_i8(w0[6], h1[2], d0);
                d0 = dot4_i8(w0[7], h1[3], d0);
                acc0 = __fmaf_rn(fp_barrier(sw0 * sh), float(d0), acc0);
            }
        }

        const float p0 = fp_barrier(halfwave16_sum(acc0) * wt);
        total0 = fp_barrier(total0 + p0);
    }

    if constexpr (FUSED_SHEXP_DOWN) {
        if (has_shexp) {
            float sh_acc0 = 0.0f;
            for (int kb0 = 0; kb0 < n_kb; kb0 += 16) {
                const int kb = kb0 + lane16;
                if (kb < n_kb) {
                    const q8_1_group& grp = shexp_h_q8_opt[kb >> 2];
                    const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(kb & 3) * 8]);
                    const Int4 h0 = qp[0], h1 = qp[1];
                    const float sh = grp.d[kb & 3];
                    int32_t w0[8];
                    const block_q8_0& b0 = w_down_shexp_opt[size_t(row0) * n_kb + kb];
                    __builtin_memcpy(w0, b0.qs, 32);
                    const float sw0 = fp16_to_f32(b0.d);
                    int32_t d0 = 0;
                    d0 = dot4_i8(w0[0], h0[0], d0);
                    d0 = dot4_i8(w0[1], h0[1], d0);
                    d0 = dot4_i8(w0[2], h0[2], d0);
                    d0 = dot4_i8(w0[3], h0[3], d0);
                    d0 = dot4_i8(w0[4], h1[0], d0);
                    d0 = dot4_i8(w0[5], h1[1], d0);
                    d0 = dot4_i8(w0[6], h1[2], d0);
                    d0 = dot4_i8(w0[7], h1[3], d0);
                    sh_acc0 = __fmaf_rn(fp_barrier(sw0 * sh), float(d0), sh_acc0);
                }
            }
            const float sh_v0 = halfwave16_sum(sh_acc0);
            if (lane16 == 0) {
                total0 = __fmaf_rn(sh_gate, sh_v0, total0);
            }
        }
    } else {
        if (lane16 == 0 && shexp_out_opt != nullptr) {
            total0 = __fmaf_rn(sh_gate, shexp_out_opt[row0], total0);
        }
    }

    if (lane16 == 0) {
        if (accum) out[row0] = __fadd_rn(out[row0], total0);
        else       out[row0] = total0;
    }
}

// 2B. Grouped-by-Expert Decode (M = 2..24) & Prefill Small-Count Fallback MoE Down:
//     - block(256) = 16 half-waves x 2 rows/hw = 32 rows/WG!
//     - 1 full 32-elem block_q8_0 per lane -> K=N_ff=512 runs in 1 single step!
//     - Uniform fast path when cur_c == 1 skips LDS & barriers completely!
//     - For cur_c >= 2: stages h_q8_group in LDS (16 half-waves >= C_TILE -> 1 parallel step!),
//       overlaps w_down DRAM loads with __syncthreads(), reuses w_down across all cur_c tokens!
template<int C_TILE, bool USE_TMP>
__global__ __launch_bounds__(256)
void k_moe_down_grouped_hw16_q8_0(
    const block_q8_0* __restrict__ w_down_exps,
    const q8_1_group* __restrict__ h_q8,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ out_or_tmp,
    int N_out,
    int n_kb,
    int in_row_groups,
    int top_k,
    size_t exp_blocks,
    int min_cnt,
    int max_cnt
) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt < min_cnt || cnt >= max_cnt) return;

    const int eid    = unique_experts[u];
    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int hw     = tid >> 4;                      // 0..15 half-waves
    const int lane16 = tid & 15;                      // 0..15
    const int row0   = (static_cast<int>(blockIdx.x) * 16 + hw) * 2;
    const bool has0  = (row0 < N_out);
    const bool has1  = (row0 + 1 < N_out);

    const block_q8_0* w_exp = w_down_exps + size_t(eid) * exp_blocks;

    __shared__ int32_t a_q[C_TILE][8][16];
    __shared__ float   a_d[C_TILE][16];

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);

        if (cur_c == 1) {
            if (!has0) continue;
            const int p    = p_start + c0;
            const int t    = pair_tokens[p];
            const int slot = t * top_k + pair_slots[p];
            const float wt = topk_w[slot];
            const q8_1_group* h_row = h_q8 + size_t(slot) * in_row_groups;

            float acc0 = 0.0f, acc1 = 0.0f;
            for (int kb0 = 0; kb0 < n_kb; kb0 += 16) {
                const int kb = kb0 + lane16;
                if (kb < n_kb) {
                    const q8_1_group& grp = h_row[kb >> 2];
                    const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(kb & 3) * 8]);
                    const Int4 h0 = qp[0], h1 = qp[1];
                    const float sh = grp.d[kb & 3];

                    int32_t w0[8], w1[8] = {};
                    const block_q8_0& b0 = w_exp[size_t(row0) * n_kb + kb];
                    __builtin_memcpy(w0, b0.qs, 32);
                    const float sw0 = fp16_to_f32(b0.d);
                    float sw1 = 0.0f;
                    if (has1) {
                        const block_q8_0& b1 = w_exp[size_t(row0 + 1) * n_kb + kb];
                        __builtin_memcpy(w1, b1.qs, 32);
                        sw1 = fp16_to_f32(b1.d);
                    }

                    int32_t d0 = 0, d1 = 0;
                    d0 = dot4_i8(w0[0], h0[0], d0); d1 = dot4_i8(w1[0], h0[0], d1);
                    d0 = dot4_i8(w0[1], h0[1], d0); d1 = dot4_i8(w1[1], h0[1], d1);
                    d0 = dot4_i8(w0[2], h0[2], d0); d1 = dot4_i8(w1[2], h0[2], d1);
                    d0 = dot4_i8(w0[3], h0[3], d0); d1 = dot4_i8(w1[3], h0[3], d1);
                    d0 = dot4_i8(w0[4], h1[0], d0); d1 = dot4_i8(w1[4], h1[0], d1);
                    d0 = dot4_i8(w0[5], h1[1], d0); d1 = dot4_i8(w1[5], h1[1], d1);
                    d0 = dot4_i8(w0[6], h1[2], d0); d1 = dot4_i8(w1[6], h1[2], d1);
                    d0 = dot4_i8(w0[7], h1[3], d0); d1 = dot4_i8(w1[7], h1[3], d1);
                    acc0 = __fmaf_rn(fp_barrier(sw0 * sh), float(d0), acc0);
                    acc1 = __fmaf_rn(fp_barrier(sw1 * sh), float(d1), acc1);
                }
            }

            const float v0 = fp_barrier(halfwave16_sum(acc0) * wt);
            const float v1 = fp_barrier(halfwave16_sum(acc1) * wt);
            if (lane16 == 0) {
                if constexpr (USE_TMP) {
                    float* dst = out_or_tmp + size_t(slot) * N_out;
                    dst[row0] = v0;
                    if (has1) dst[row0 + 1] = v1;
                } else {
                    float* dst = out_or_tmp + size_t(t) * N_out;
                    atomicAdd(&dst[row0], v0);
                    if (has1) atomicAdd(&dst[row0 + 1], v1);
                }
            }
            continue;
        }

        int tok[C_TILE];
        int slot[C_TILE];
        float wt[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const int p = p_start + c0 + c;
                const int t = pair_tokens[p];
                const int f = t * top_k + pair_slots[p];
                tok[c]  = t;
                slot[c] = f;
                wt[c]   = topk_w[f];
            } else {
                tok[c]  = 0;
                slot[c] = -1;
                wt[c]   = 0.0f;
            }
        }

        float a0[C_TILE], a1[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }

        for (int kb0 = 0; kb0 < n_kb; kb0 += 16) {
            const int kb  = kb0 + lane16;
            const int g   = kb >> 2;
            const int sub = kb & 3;

            // Half-waves 0..C_TILE-1 stage cur_c activation slots into LDS in 1 step!
            if (hw < C_TILE) {
                if (hw < cur_c && kb < n_kb) {
                    const int p = p_start + c0 + hw;
                    const int f = pair_tokens[p] * top_k + pair_slots[p];
                    const q8_1_group& grp = h_q8[size_t(f) * in_row_groups + g];
                    const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                    const Int4 q0 = qp[0], q1 = qp[1];
                    a_q[hw][0][lane16] = q0[0]; a_q[hw][1][lane16] = q0[1];
                    a_q[hw][2][lane16] = q0[2]; a_q[hw][3][lane16] = q0[3];
                    a_q[hw][4][lane16] = q1[0]; a_q[hw][5][lane16] = q1[1];
                    a_q[hw][6][lane16] = q1[2]; a_q[hw][7][lane16] = q1[3];
                    a_d[hw][lane16]    = grp.d[sub];
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) a_q[hw][j][lane16] = 0;
                    a_d[hw][lane16] = 0.0f;
                }
            }

            // Overlap global w_down DRAM loads with __syncthreads()!
            int32_t w0[8] = {}, w1[8] = {};
            float sw0 = 0.0f, sw1 = 0.0f;
            if (kb < n_kb) {
                if (has0) {
                    const block_q8_0& b0 = w_exp[size_t(row0) * n_kb + kb];
                    __builtin_memcpy(w0, b0.qs, 32);
                    sw0 = fp16_to_f32(b0.d);
                }
                if (has1) {
                    const block_q8_0& b1 = w_exp[size_t(row0 + 1) * n_kb + kb];
                    __builtin_memcpy(w1, b1.qs, 32);
                    sw1 = fp16_to_f32(b1.d);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                const float sh = a_d[c][lane16];
                int32_t d0 = 0, d1 = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t aw = a_q[c][j][lane16];
                    d0 = dot4_i8(w0[j], aw, d0);
                    d1 = dot4_i8(w1[j], aw, d1);
                }
                a0[c] = __fmaf_rn(fp_barrier(sw0 * sh), float(d0), a0[c]);
                a1[c] = __fmaf_rn(fp_barrier(sw1 * sh), float(d1), a1[c]);
            }
            __syncthreads();
        }

        if (has0) {
            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c) {
                    const float v0 = fp_barrier(halfwave16_sum(a0[c]) * wt[c]);
                    const float v1 = fp_barrier(halfwave16_sum(a1[c]) * wt[c]);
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
}

// 2C. Deterministic Fixed-Order Reduction of down_tmp[M, top_k, N_out] + Optional Shared Expert Add
//     Supports accum == 0 (overwrite) and accum == 1 (add onto existing out).
//     - Decode (M <= 24):  grid(ceil(N_out/256), M), block(256)
//     - Prefill (M > 24):  grid(M), block(256) (computes shexp_gate dot ONCE per token!)
__global__ __launch_bounds__(256)
void k_moe_reduce_and_shexp_decode(
    const float* __restrict__ down_tmp,
    const float* __restrict__ x_opt,
    const void* __restrict__ w_shexp_gate_opt,
    int shexp_gate_type,
    const float* __restrict__ shexp_out_opt,
    float* __restrict__ out,
    int accum,
    int N_out,
    int top_k
) {
    const int d   = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    float sh_gate = 1.0f;
    if (shexp_out_opt != nullptr && w_shexp_gate_opt != nullptr && x_opt != nullptr) {
        sh_gate = compute_shexp_gate_wg<256>(
            x_opt + size_t(m) * N_out, w_shexp_gate_opt, shexp_gate_type, N_out, tid);
    }

    if (d >= N_out) return;
    float* o_row        = out + size_t(m) * N_out;
    const float* sh_row = (shexp_out_opt != nullptr) ? (shexp_out_opt + size_t(m) * N_out) : nullptr;

    if (down_tmp != nullptr) {
        const float* tmp_m = down_tmp + size_t(m) * top_k * N_out;
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc = fp_barrier(acc + tmp_m[size_t(k) * N_out + d]);
        }
        if (sh_row != nullptr) {
            acc = __fmaf_rn(sh_gate, sh_row[d], acc);
        }
        if (accum) o_row[d] = __fadd_rn(o_row[d], acc);
        else       o_row[d] = acc;
    } else if (sh_row != nullptr) {
        o_row[d] = __fmaf_rn(sh_gate, sh_row[d], o_row[d]);
    }
}

__global__ __launch_bounds__(256)
void k_moe_reduce_and_shexp_prefill(
    const float* __restrict__ down_tmp,
    const float* __restrict__ x_opt,
    const void* __restrict__ w_shexp_gate_opt,
    int shexp_gate_type,
    const float* __restrict__ shexp_out_opt,
    float* __restrict__ out,
    int accum,
    int N_out,
    int top_k
) {
    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    float sh_gate = 1.0f;
    if (shexp_out_opt != nullptr && w_shexp_gate_opt != nullptr && x_opt != nullptr) {
        sh_gate = compute_shexp_gate_wg<256>(
            x_opt + size_t(m) * N_out, w_shexp_gate_opt, shexp_gate_type, N_out, tid);
    }

    float* o_row        = out + size_t(m) * N_out;
    const float* sh_row = (shexp_out_opt != nullptr) ? (shexp_out_opt + size_t(m) * N_out) : nullptr;

    if (down_tmp != nullptr) {
        const float* tmp_m = down_tmp + size_t(m) * top_k * N_out;
        if ((N_out & 3) == 0) {
            const int n4 = N_out >> 2;
            float4* o4        = reinterpret_cast<float4*>(o_row);
            const float4* sh4 = (sh_row != nullptr) ? reinterpret_cast<const float4*>(sh_row) : nullptr;
            for (int d4 = tid; d4 < n4; d4 += 256) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                {
                    #pragma clang fp contract(off)
                    #pragma clang fp reassociate(off)
                    for (int k = 0; k < top_k; ++k) {
                        const float4 tv = reinterpret_cast<const float4*>(tmp_m + size_t(k) * N_out)[d4];
                        acc.x += tv.x;
                        acc.y += tv.y;
                        acc.z += tv.z;
                        acc.w += tv.w;
                    }
                }
                if (sh4 != nullptr) {
                    const float4 sv = sh4[d4];
                    acc.x = __fmaf_rn(sh_gate, sv.x, acc.x);
                    acc.y = __fmaf_rn(sh_gate, sv.y, acc.y);
                    acc.z = __fmaf_rn(sh_gate, sv.z, acc.z);
                    acc.w = __fmaf_rn(sh_gate, sv.w, acc.w);
                }
                if (accum) {
                    float4 ov = o4[d4];
                    ov.x += acc.x; ov.y += acc.y; ov.z += acc.z; ov.w += acc.w;
                    o4[d4] = ov;
                } else {
                    o4[d4] = acc;
                }
            }
        } else {
            for (int d = tid; d < N_out; d += 256) {
                float acc = 0.0f;
                {
                    #pragma clang fp contract(off)
                    #pragma clang fp reassociate(off)
                    for (int k = 0; k < top_k; ++k) {
                        acc += tmp_m[size_t(k) * N_out + d];
                    }
                }
                if (sh_row != nullptr) {
                    acc = __fmaf_rn(sh_gate, sh_row[d], acc);
                }
                if (accum) o_row[d] += acc;
                else       o_row[d]  = acc;
            }
        }
    } else if (sh_row != nullptr) {
        if ((N_out & 3) == 0) {
            const int n4 = N_out >> 2;
            float4* o4        = reinterpret_cast<float4*>(o_row);
            const float4* sh4 = reinterpret_cast<const float4*>(sh_row);
            for (int d4 = tid; d4 < n4; d4 += 256) {
                float4 ov = o4[d4];
                const float4 sv = sh4[d4];
                ov.x = __fmaf_rn(sh_gate, sv.x, ov.x);
                ov.y = __fmaf_rn(sh_gate, sv.y, ov.y);
                ov.z = __fmaf_rn(sh_gate, sv.z, ov.z);
                ov.w = __fmaf_rn(sh_gate, sv.w, ov.w);
                o4[d4] = ov;
            }
        } else {
            for (int d = tid; d < N_out; d += 256) {
                o_row[d] = __fmaf_rn(sh_gate, sh_row[d], o_row[d]);
            }
        }
    }
}

// ============================================================================
// 2C-2. High-CU Split-K=4 Q8_0 Shared-Expert Gate+Up+SwiGLU -> q8_1_group (M=1..8)
//       block(128) = 8 half-waves x 1 row/hw = 8 rows/WG -> 64 x 4 = 256 WGs for N_ff=512!
//       Zero LDS, zero K-loop barriers, ~36 VGPRs even at M=8 (reads L1-resident x_q8 directly),
//       100% CU saturation with zero tail wave and 100% BIT-EXACT across M=1..8!
// ============================================================================
template<int M_MAX>
__global__ __launch_bounds__(128)
void k_shexp_gate_up_splitk4_q8(
    const block_q8_0* __restrict__ w_gate,
    const block_q8_0* __restrict__ w_up,
    const q8_1_group* __restrict__ x_q8,
    float* __restrict__ tmp_gate, // [M, 4, N_ff]
    float* __restrict__ tmp_up,   // [M, 4, N_ff]
    int M,
    int N_ff,
    int n_kb,
    int in_row_groups
) {
    const int tid    = static_cast<int>(threadIdx.x); // 0..127
    const int hw     = tid >> 4;                      // 0..7 half-waves
    const int lane16 = tid & 15;                      // 0..15
    const int row    = static_cast<int>(blockIdx.x) * 8 + hw;
    const int sk     = static_cast<int>(blockIdx.y);  // 0..3
    if (row >= N_ff) return;

    const int kb_beg = (sk * n_kb) / 4;
    const int kb_end = ((sk + 1) * n_kb) / 4;

    float g[M_MAX], u[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) { g[t] = 0.0f; u[t] = 0.0f; }

    const block_q8_0* wg_row = w_gate + size_t(row) * n_kb;
    const block_q8_0* wu_row = w_up   + size_t(row) * n_kb;

    for (int kb0 = kb_beg; kb0 < kb_end; kb0 += 16) {
        const int kb = kb0 + lane16;
        if (kb < kb_end) {
            int32_t wg[8], wu[8];
            const block_q8_0& bg = wg_row[kb];
            const block_q8_0& bu = wu_row[kb];
            __builtin_memcpy(wg, bg.qs, 32);
            __builtin_memcpy(wu, bu.qs, 32);
            const float sg = fp16_to_f32(bg.d);
            const float su = fp16_to_f32(bu.d);

            const int grp_i = kb >> 2;
            const int sub_i = kb & 3;
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const q8_1_group& grp = x_q8[size_t(t) * in_row_groups + grp_i];
                    const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub_i * 8]);
                    const Int4 x0 = qp[0], x1 = qp[1];
                    const float sa = grp.d[sub_i];
                    int32_t dg = 0, du = 0;
                    dg = dot4_i8(wg[0], x0[0], dg); du = dot4_i8(wu[0], x0[0], du);
                    dg = dot4_i8(wg[1], x0[1], dg); du = dot4_i8(wu[1], x0[1], du);
                    dg = dot4_i8(wg[2], x0[2], dg); du = dot4_i8(wu[2], x0[2], du);
                    dg = dot4_i8(wg[3], x0[3], dg); du = dot4_i8(wu[3], x0[3], du);
                    dg = dot4_i8(wg[4], x1[0], dg); du = dot4_i8(wu[4], x1[0], du);
                    dg = dot4_i8(wg[5], x1[1], dg); du = dot4_i8(wu[5], x1[1], du);
                    dg = dot4_i8(wg[6], x1[2], dg); du = dot4_i8(wu[6], x1[2], du);
                    dg = dot4_i8(wg[7], x1[3], dg); du = dot4_i8(wu[7], x1[3], du);
                    g[t] = __fmaf_rn(sg * sa, float(dg), g[t]);
                    u[t] = __fmaf_rn(su * sa, float(du), u[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float vg = halfwave16_sum(g[t]);
            const float vu = halfwave16_sum(u[t]);
            if (lane16 == 0) {
                const size_t idx = (size_t(t) * 4 + sk) * N_ff + row;
                tmp_gate[idx] = vg;
                tmp_up[idx]   = vu;
            }
        }
    }
}

__global__ __launch_bounds__(32)
void k_shexp_splitk4_swiglu_to_q8(
    const float* __restrict__ tmp_gate, // [M, 4, N_ff]
    const float* __restrict__ tmp_up,   // [M, 4, N_ff]
    q8_1_group* __restrict__ out_q8,    // [M, out_row_groups]
    int N_ff,
    int out_row_groups
) {
    const int out_blk = static_cast<int>(blockIdx.x); // 0 .. N_ff/32 - 1
    const int m       = static_cast<int>(blockIdx.y);
    const int lane    = static_cast<int>(threadIdx.x);
    const int col     = out_blk * 32 + lane;

    const float* gm = tmp_gate + size_t(m) * 4 * N_ff + col;
    const float* um = tmp_up   + size_t(m) * 4 * N_ff + col;
    float g, u;
    {
        #pragma clang fp reassociate(off)
        g = (gm[0 * N_ff] + gm[1 * N_ff]) + (gm[2 * N_ff] + gm[3 * N_ff]);
        u = (um[0 * N_ff] + um[1 * N_ff]) + (um[2 * N_ff] + um[3 * N_ff]);
    }
    const float v    = silu_f32(g) * u;
    const float amax = wave32_max(fabsf(v));
    const float d    = amax * (1.0f / 127.0f);
    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q  = max(-127, min(127, __float2int_rn(v * inv)));
    const int32_t pk = pack4_i8_wave(q);

    const int out_g   = out_blk >> 2;
    const int out_sub = out_blk & 3;
    q8_1_group& dst   = out_q8[size_t(m) * out_row_groups + out_g];
    if ((lane & 3) == 0) {
        dst.qs[out_sub * 8 + (lane >> 2)] = pk;
    }
    if (lane == 0) {
        dst.d[out_sub] = d;
    }
    pad_trailing_q8_subblocks_wave(dst, out_blk, N_ff >> 5, N_ff, lane);
}

// ============================================================================
// 2C-3. Fast GPU Load-Time Q8_0 -> Q4_0 Requantizer & Peak-BW Q4_0 LM-Head Argmax
//       Used ONLY for MTP draft steps (target verify stays 100% pure Q8_0!)
// ============================================================================
__global__ __launch_bounds__(256)
void k_requant_q8_0_to_q4_0(
    const block_q8_0* __restrict__ src,
    block_q4_0* __restrict__ dst,
    size_t total_blocks
) {
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_blocks) return;

    const block_q8_0 b = src[idx];
    const float d8 = fp16_to_f32(b.d);

    float amax = 0.0f;
    float maxv = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = d8 * float(b.qs[j]);
        const float av = fabsf(v);
        if (av > amax) {
            amax = av;
            maxv = v;
        }
    }

    const float d4  = maxv * (-1.0f / 8.0f);
    const float id4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;

    block_q4_0 out_b;
    out_b.d = __half_as_ushort(__float2half(d4));
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float v0 = d8 * float(b.qs[j]);
        const float v1 = d8 * float(b.qs[j + 16]);
        const int q0 = max(0, min(15, static_cast<int>(v0 * id4 + 8.5f)));
        const int q1 = max(0, min(15, static_cast<int>(v1 * id4 + 8.5f)));
        out_b.qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
    dst[idx] = out_b;
}

template<int M_MAX>
__global__ __launch_bounds__(256)
void k_lm_head_argmax_q4_0_stage1(
    const block_q4_0* __restrict__ w_raw,
    const q8_1_group* __restrict__ acts,
    ArgmaxPairQ4* __restrict__ partials, // [M, gridDim.x]
    int M,
    int V,
    int n_kb,
    int row_groups
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wave = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    __shared__ int32_t s_aq[M_MAX][64][8];
    __shared__ float   s_ad[M_MAX][64];
    __shared__ int32_t s_asum[M_MAX][64];

    for (int t = 0; t < M_MAX; ++t) {
        for (int kb = tid; kb < n_kb; kb += 256) {
            if (t < M) {
                const q8_1_group& grp = acts[size_t(t) * row_groups + (kb >> 2)];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(kb & 3) * 8]);
                const Int4 q0 = qp[0], q1 = qp[1];
                s_aq[t][kb][0] = q0[0]; s_aq[t][kb][1] = q0[1];
                s_aq[t][kb][2] = q0[2]; s_aq[t][kb][3] = q0[3];
                s_aq[t][kb][4] = q1[0]; s_aq[t][kb][5] = q1[1];
                s_aq[t][kb][6] = q1[2]; s_aq[t][kb][7] = q1[3];
                s_ad[t][kb]    = grp.d[kb & 3];
                int32_t sum_q = 0;
                sum_q = dot4_i8(0x01010101, q0[0], sum_q);
                sum_q = dot4_i8(0x01010101, q0[1], sum_q);
                sum_q = dot4_i8(0x01010101, q0[2], sum_q);
                sum_q = dot4_i8(0x01010101, q0[3], sum_q);
                sum_q = dot4_i8(0x01010101, q1[0], sum_q);
                sum_q = dot4_i8(0x01010101, q1[1], sum_q);
                sum_q = dot4_i8(0x01010101, q1[2], sum_q);
                sum_q = dot4_i8(0x01010101, q1[3], sum_q);
                s_asum[t][kb] = sum_q;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_aq[t][kb][j] = 0;
                s_ad[t][kb]   = 0.0f;
                s_asum[t][kb] = 0;
            }
        }
    }
    __syncthreads();

    float best_val[M_MAX];
    uint32_t best_idx[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        best_val[t] = -FLT_MAX;
        best_idx[t] = 0u;
    }

    const int stride = static_cast<int>(gridDim.x) * 16;
    for (int base_row = static_cast<int>(blockIdx.x) * 16; base_row < V; base_row += stride) {
        const int row0  = base_row + wave * 2;
        const bool has0 = (row0 < V);
        const bool has1 = (row0 + 1 < V);
        if (!has0) continue;

        float acc0[M_MAX], acc1[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

        for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
            const int kb = kb0 + lane;
            if (kb < n_kb) {
                uint32_t q0_u[4], q1_u[4] = {};
                const block_q4_0& b0 = w_raw[size_t(row0) * n_kb + kb];
                __builtin_memcpy(q0_u, b0.qs, 16);
                const float sw0 = fp16_to_f32(b0.d);
                float sw1 = 0.0f;
                if (has1) {
                    const block_q4_0& b1 = w_raw[size_t(row0 + 1) * n_kb + kb];
                    __builtin_memcpy(q1_u, b1.qs, 16);
                    sw1 = fp16_to_f32(b1.d);
                }

                const int32_t w0_0 = int32_t(q0_u[0] & 0x0F0F0F0Fu);
                const int32_t w0_1 = int32_t(q0_u[1] & 0x0F0F0F0Fu);
                const int32_t w0_2 = int32_t(q0_u[2] & 0x0F0F0F0Fu);
                const int32_t w0_3 = int32_t(q0_u[3] & 0x0F0F0F0Fu);
                const int32_t w0_4 = int32_t((q0_u[0] >> 4) & 0x0F0F0F0Fu);
                const int32_t w0_5 = int32_t((q0_u[1] >> 4) & 0x0F0F0F0Fu);
                const int32_t w0_6 = int32_t((q0_u[2] >> 4) & 0x0F0F0F0Fu);
                const int32_t w0_7 = int32_t((q0_u[3] >> 4) & 0x0F0F0F0Fu);

                const int32_t w1_0 = int32_t(q1_u[0] & 0x0F0F0F0Fu);
                const int32_t w1_1 = int32_t(q1_u[1] & 0x0F0F0F0Fu);
                const int32_t w1_2 = int32_t(q1_u[2] & 0x0F0F0F0Fu);
                const int32_t w1_3 = int32_t(q1_u[3] & 0x0F0F0F0Fu);
                const int32_t w1_4 = int32_t((q1_u[0] >> 4) & 0x0F0F0F0Fu);
                const int32_t w1_5 = int32_t((q1_u[1] >> 4) & 0x0F0F0F0Fu);
                const int32_t w1_6 = int32_t((q1_u[2] >> 4) & 0x0F0F0F0Fu);
                const int32_t w1_7 = int32_t((q1_u[3] >> 4) & 0x0F0F0F0Fu);

                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float sa   = s_ad[t][kb];
                        const int32_t xs = s_asum[t][kb];
                        const int32_t a0 = s_aq[t][kb][0], a1 = s_aq[t][kb][1];
                        const int32_t a2 = s_aq[t][kb][2], a3 = s_aq[t][kb][3];
                        const int32_t a4 = s_aq[t][kb][4], a5 = s_aq[t][kb][5];
                        const int32_t a6 = s_aq[t][kb][6], a7 = s_aq[t][kb][7];
                        int32_t d0 = -8 * xs;
                        int32_t d1 = -8 * xs;
                        d0 = dot4_i8(w0_0, a0, d0); d1 = dot4_i8(w1_0, a0, d1);
                        d0 = dot4_i8(w0_1, a1, d0); d1 = dot4_i8(w1_1, a1, d1);
                        d0 = dot4_i8(w0_2, a2, d0); d1 = dot4_i8(w1_2, a2, d1);
                        d0 = dot4_i8(w0_3, a3, d0); d1 = dot4_i8(w1_3, a3, d1);
                        d0 = dot4_i8(w0_4, a4, d0); d1 = dot4_i8(w1_4, a4, d1);
                        d0 = dot4_i8(w0_5, a5, d0); d1 = dot4_i8(w1_5, a5, d1);
                        d0 = dot4_i8(w0_6, a6, d0); d1 = dot4_i8(w1_6, a6, d1);
                        d0 = dot4_i8(w0_7, a7, d0); d1 = dot4_i8(w1_7, a7, d1);
                        acc0[t] = __fmaf_rn(sw0 * sa, float(d0), acc0[t]);
                        acc1[t] = __fmaf_rn(sw1 * sa, float(d1), acc1[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v0 = wave32_sum(acc0[t]);
                const float v1 = wave32_sum(acc1[t]);
                if (lane == 0) {
                    if (v0 > best_val[t] || (v0 == best_val[t] && uint32_t(row0) < best_idx[t])) {
                        best_val[t] = v0;
                        best_idx[t] = uint32_t(row0);
                    }
                    if (has1 && (v1 > best_val[t] || (v1 == best_val[t] && uint32_t(row0 + 1) < best_idx[t]))) {
                        best_val[t] = v1;
                        best_idx[t] = uint32_t(row0 + 1);
                    }
                }
            }
        }
    }

    __shared__ float    s_bv[M_MAX][8];
    __shared__ uint32_t s_bi[M_MAX][8];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            s_bv[t][wave] = best_val[t];
            s_bi[t][wave] = best_idx[t];
        }
    }
    __syncthreads();

    if (wave == 0 && lane < 8) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                float v = s_bv[t][lane];
                uint32_t idx = s_bi[t][lane];
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_xor(v, off, 32);
                    const uint32_t oi = __shfl_xor(idx, off, 32);
                    if (ov > v || (ov == v && oi < idx)) {
                        v = ov;
                        idx = oi;
                    }
                }
                if (lane == 0) {
                    partials[size_t(t) * gridDim.x + blockIdx.x] = ArgmaxPairQ4{v, idx};
                }
            }
        }
    }
}

__global__ __launch_bounds__(32)
void k_lm_head_argmax_q4_0_stage2(
    const ArgmaxPairQ4* __restrict__ partials,
    uint32_t* __restrict__ out_argmax_ids,
    int n_blocks
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const ArgmaxPairQ4* row = partials + size_t(m) * n_blocks;

    float best_v = -FLT_MAX;
    uint32_t best_i = 0u;
    for (int i = lane; i < n_blocks; i += 32) {
        const ArgmaxPairQ4 p = row[i];
        if (p.val > best_v || (p.val == best_v && p.idx < best_i)) {
            best_v = p.val;
            best_i = p.idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov    = __shfl_xor(best_v, off, 32);
        const uint32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        out_argmax_ids[m] = best_i;
    }
}

// ============================================================================
// 2D. Dense 16-Lane Half-Wave Q8_0 Short-K Decode GEMM (K=512 shexp_down, etc.)
//     - block(128) = 8 half-waves x 2 rows/hw = 16 rows/WG -> 128 WGs for N=2048!
//     - M == 1 skips LDS & barriers completely; M = 2..24 stages M x 16 blocks in LDS!
// ============================================================================
__global__ __launch_bounds__(128)
void k_gemm_q8_hw16_m1(
    const block_q8_0* __restrict__ w_raw,
    const q8_1_group* __restrict__ acts,
    float* __restrict__ out,
    int N,
    int n_kb,
    int add_residual
) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const int row0   = (static_cast<int>(blockIdx.x) * 8 + hw) * 2;
    if (row0 >= N) return;
    const bool has1  = (row0 + 1 < N);

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int kb0 = 0; kb0 < n_kb; kb0 += 16) {
        const int kb = kb0 + lane16;
        if (kb < n_kb) {
            const q8_1_group& grp = acts[kb >> 2];
            const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[(kb & 3) * 8]);
            const Int4 q0 = qp[0], q1 = qp[1];
            const float sa = grp.d[kb & 3];

            int32_t w0[8], w1[8] = {};
            const block_q8_0& b0 = w_raw[size_t(row0) * n_kb + kb];
            __builtin_memcpy(w0, b0.qs, 32);
            const float sw0 = fp16_to_f32(b0.d);
            float sw1 = 0.0f;
            if (has1) {
                const block_q8_0& b1 = w_raw[size_t(row0 + 1) * n_kb + kb];
                __builtin_memcpy(w1, b1.qs, 32);
                sw1 = fp16_to_f32(b1.d);
            }

            int32_t d0 = 0, d1 = 0;
            d0 = dot4_i8(w0[0], q0[0], d0); d1 = dot4_i8(w1[0], q0[0], d1);
            d0 = dot4_i8(w0[1], q0[1], d0); d1 = dot4_i8(w1[1], q0[1], d1);
            d0 = dot4_i8(w0[2], q0[2], d0); d1 = dot4_i8(w1[2], q0[2], d1);
            d0 = dot4_i8(w0[3], q0[3], d0); d1 = dot4_i8(w1[3], q0[3], d1);
            d0 = dot4_i8(w0[4], q1[0], d0); d1 = dot4_i8(w1[4], q1[0], d1);
            d0 = dot4_i8(w0[5], q1[1], d0); d1 = dot4_i8(w1[5], q1[1], d1);
            d0 = dot4_i8(w0[6], q1[2], d0); d1 = dot4_i8(w1[6], q1[2], d1);
            d0 = dot4_i8(w0[7], q1[3], d0); d1 = dot4_i8(w1[7], q1[3], d1);
            sum0 = __fmaf_rn(fp_barrier(sw0 * sa), float(d0), sum0);
            sum1 = __fmaf_rn(fp_barrier(sw1 * sa), float(d1), sum1);
        }
    }

    const float v0 = halfwave16_sum(sum0);
    const float v1 = halfwave16_sum(sum1);
    if (lane16 == 0) {
        if (add_residual) {
            out[row0] += v0;
            if (has1) out[row0 + 1] += v1;
        } else {
            out[row0] = v0;
            if (has1) out[row0 + 1] = v1;
        }
    }
}

template<int M_MAX>
__global__ __launch_bounds__(128)
void k_gemm_q8_hw16_batched(
    const block_q8_0* __restrict__ w_raw,
    const q8_1_group* __restrict__ acts,
    float* __restrict__ out,
    int M,
    int N,
    int n_kb,
    int row_groups,
    int add_residual
) {
    const int tid    = static_cast<int>(threadIdx.x); // 0..127
    const int hw     = tid >> 4;                      // 0..7 half-waves
    const int lane16 = tid & 15;                      // 0..15
    const int row0   = (static_cast<int>(blockIdx.x) * 8 + hw) * 2;
    const bool has0  = (row0 < N);
    const bool has1  = (row0 + 1 < N);

    __shared__ int32_t a_q[M_MAX][8][16];
    __shared__ float   a_d[M_MAX][16];

    float sum0[M_MAX];
    float sum1[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

    for (int kb0 = 0; kb0 < n_kb; kb0 += 16) {
        const int kb  = kb0 + lane16;
        const int g   = kb >> 2;
        const int sub = kb & 3;

        #pragma unroll
        for (int t = hw; t < M_MAX; t += 8) {
            if (t < M && kb < n_kb) {
                const q8_1_group& grp = acts[size_t(t) * row_groups + g];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                const Int4 q0 = qp[0], q1 = qp[1];
                a_q[t][0][lane16] = q0[0]; a_q[t][1][lane16] = q0[1];
                a_q[t][2][lane16] = q0[2]; a_q[t][3][lane16] = q0[3];
                a_q[t][4][lane16] = q1[0]; a_q[t][5][lane16] = q1[1];
                a_q[t][6][lane16] = q1[2]; a_q[t][7][lane16] = q1[3];
                a_d[t][lane16]    = grp.d[sub];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_q[t][j][lane16] = 0;
                a_d[t][lane16] = 0.0f;
            }
        }

        // Overlap global weight DRAM loads with __syncthreads()!
        int32_t w0[8] = {}, w1[8] = {};
        float sw0 = 0.0f, sw1 = 0.0f;
        if (kb < n_kb) {
            if (has0) {
                const block_q8_0& b0 = w_raw[size_t(row0) * n_kb + kb];
                __builtin_memcpy(w0, b0.qs, 32);
                sw0 = fp16_to_f32(b0.d);
            }
            if (has1) {
                const block_q8_0& b1 = w_raw[size_t(row0 + 1) * n_kb + kb];
                __builtin_memcpy(w1, b1.qs, 32);
                sw1 = fp16_to_f32(b1.d);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            const float sa = a_d[t][lane16];
            int32_t d0 = 0, d1 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int32_t aw = a_q[t][j][lane16];
                d0 = dot4_i8(w0[j], aw, d0);
                d1 = dot4_i8(w1[j], aw, d1);
            }
            sum0[t] = __fmaf_rn(fp_barrier(sw0 * sa), float(d0), sum0[t]);
            sum1[t] = __fmaf_rn(fp_barrier(sw1 * sa), float(d1), sum1[t]);
        }
        __syncthreads();
    }

    if (has0) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v0 = halfwave16_sum(sum0[t]);
                const float v1 = halfwave16_sum(sum1[t]);
                if (lane16 == 0) {
                    const size_t off0 = size_t(t) * N + row0;
                    if (add_residual) {
                        out[off0] += v0;
                        if (has1) out[off0 + 1] += v1;
                    } else {
                        out[off0] = v0;
                        if (has1) out[off0 + 1] = v1;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. Prefill INT8 WMMA Grouped Q8_0 MoE (v_wmma_i32_16x16x16_iu8_w32)
//    Zero FP16 dequant, half LDS traffic, in-register SwiGLU -> q8_1_group!
// ============================================================================

// 3A. Grouped MoE Gate + Up + Fused In-Register SwiGLU -> q8_1_group
//     - BN = 64, WAVES_N = 2 -> WN = 2 (32 contiguous N_ff columns per wave = 1 Q8_1 sub-block!)
//     - Each half-wave (16 lanes, lane_hi fixed) holds ALL 32 columns of row r entirely in registers
//       -> ZERO LDS & ZERO barriers for SwiGLU -> q8_1_group quantize!
//     - BM = 32  (4w=128t, WM=1, BK=4, 19.8 KiB LDS) for M <= 640
//     - BM = 64  (8w=256t, WM=1, BK=4, 26.5 KiB LDS) for 640 < M <= 1280
//     - BM = 128 (8w=256t, WM=2, BK=2, 20.5 KiB LDS) for M > 1280 (zero weight reload at M=2048!)
template<int BM, int WAVES_M, int BK_BLOCKS, bool WRITE_F32>
__global__ __launch_bounds__(WAVES_M * 2 * 32, 2)
void k_moe_gate_up_wmma_q8_0(
    const block_q8_0* __restrict__ w_gate_exps,
    const block_q8_0* __restrict__ w_up_exps,
    const q8_1_group* __restrict__ x_q8,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    q8_1_group* __restrict__ h_q8_out,
    float* __restrict__ h_f32_out,
    int N_ff,
    int n_kb,
    int in_row_groups,
    int out_row_groups,
    int top_k,
    size_t exp_blocks,
    int min_cnt
) {
    constexpr int BN      = 64;
    constexpr int WAVES_N = 2;
    constexpr int WM      = (BM / WAVES_M) / 16;
    constexpr int THREADS = WAVES_M * WAVES_N * 32;
    static_assert(WM * WAVES_M * 16 == BM, "BM must be divisible by WAVES_M * 16");

    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt < min_cnt) return;

    const int eid     = unique_experts[u];
    const int n_base  = static_cast<int>(blockIdx.x) * BN;
    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 1; // 0 .. WAVES_M-1
    const int wave_n  = wave & 1;  // 0..1 -> each wave owns 32 contiguous N_ff columns!

    const block_q8_0* g_exp = w_gate_exps + size_t(eid) * exp_blocks;
    const block_q8_0* u_exp = w_up_exps   + size_t(eid) * exp_blocks;
    const int n_out_blks    = N_ff >> 5;

    // 48B padded stride (3 x Int4) -> 16B aligned ds_read_b128 with 0 bank conflicts!
    __shared__ alignas(16) Int4 s_a_q[BK_BLOCKS][BM][3];
    __shared__ float            s_a_d[BK_BLOCKS][BM];
    __shared__ alignas(16) Int4 s_w_q[BK_BLOCKS][BN][3];
    __shared__ float            s_w_d[BK_BLOCKS][BN];
    __shared__ int32_t          s_tok[BM];
    __shared__ int32_t          s_slot[BM];

    for (int c0 = 0; c0 < cnt; c0 += BM) {
        const int cur_c = min(BM, cnt - c0);
        if (tid < cur_c) {
            const int p = p_start + c0 + tid;
            const int t = pair_tokens[p];
            s_tok[tid]  = t;
            s_slot[tid] = t * top_k + pair_slots[p];
        }
        __syncthreads();

        const bool w_has = (wave_m * WM * 16 < cur_c);
        Float8 g0[WM], g1[WM], u0[WM], u1[WM];
        #pragma unroll
        for (int tm = 0; tm < WM; ++tm) {
            g0[tm] = {0, 0, 0, 0, 0, 0, 0, 0};
            g1[tm] = {0, 0, 0, 0, 0, 0, 0, 0};
            u0[tm] = {0, 0, 0, 0, 0, 0, 0, 0};
            u1[tm] = {0, 0, 0, 0, 0, 0, 0, 0};
        }

        #pragma unroll 1
        for (int kb0 = 0; kb0 < n_kb; kb0 += BK_BLOCKS) {
            // 1. Load A tile [BM, BK_BLOCKS] from unified q8_1_group (16B aligned Int4 loads)
            #pragma unroll
            for (int idx = tid; idx < BM * BK_BLOCKS; idx += THREADS) {
                const int m  = idx / BK_BLOCKS;
                const int b  = idx % BK_BLOCKS;
                const int kb = kb0 + b;
                if (m < cur_c && kb < n_kb) {
                    const q8_1_group& grp = x_q8[size_t(s_tok[m]) * in_row_groups + (kb >> 2)];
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

            // 2. Load raw GGUF Q8_0 Gate W tile [BN, BK_BLOCKS] directly into LDS (0 dequant!)
            #pragma unroll
            for (int idx = tid; idx < BN * BK_BLOCKS; idx += THREADS) {
                const int r  = idx / BK_BLOCKS;
                const int b  = idx % BK_BLOCKS;
                const int gr = n_base + r;
                const int kb = kb0 + b;
                if (gr < N_ff && kb < n_kb) {
                    const block_q8_0& wb = g_exp[size_t(gr) * n_kb + kb];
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

            // 3. INT8 WMMA Gate accumulate (reusing s_a_q!)
            if (w_has) {
                const int wn0 = wave_n * 32 + lane16;
                const int wn1 = wn0 + 16;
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

                    const Int4 wf0_0 = s_w_q[b][wn0][0];
                    const Int4 wf1_0 = s_w_q[b][wn0][1];
                    const float sw0  = s_w_d[b][wn0];
                    Int8 d0[WM];
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        Int8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                        d0[tm] = wmma_i8_16x16x16(af0[tm], wf0_0, z);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        d0[tm] = wmma_i8_16x16x16(af1[tm], wf1_0, d0[tm]);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            g0[tm][j] = __fmaf_rn(sa[tm][j] * sw0, float(d0[tm][j]), g0[tm][j]);
                        }
                    }

                    const Int4 wf0_1 = s_w_q[b][wn1][0];
                    const Int4 wf1_1 = s_w_q[b][wn1][1];
                    const float sw1  = s_w_d[b][wn1];
                    Int8 d1[WM];
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        Int8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                        d1[tm] = wmma_i8_16x16x16(af0[tm], wf0_1, z);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        d1[tm] = wmma_i8_16x16x16(af1[tm], wf1_1, d1[tm]);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            g1[tm][j] = __fmaf_rn(sa[tm][j] * sw1, float(d1[tm][j]), g1[tm][j]);
                        }
                    }
                }
            }
            __syncthreads();

            // 4. Load raw GGUF Q8_0 Up W tile [BN, BK_BLOCKS] reusing s_a_q & s_w_q!
            #pragma unroll
            for (int idx = tid; idx < BN * BK_BLOCKS; idx += THREADS) {
                const int r  = idx / BK_BLOCKS;
                const int b  = idx % BK_BLOCKS;
                const int gr = n_base + r;
                const int kb = kb0 + b;
                if (gr < N_ff && kb < n_kb) {
                    const block_q8_0& wb = u_exp[size_t(gr) * n_kb + kb];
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

            // 5. INT8 WMMA Up accumulate
            if (w_has) {
                const int wn0 = wave_n * 32 + lane16;
                const int wn1 = wn0 + 16;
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

                    const Int4 wf0_0 = s_w_q[b][wn0][0];
                    const Int4 wf1_0 = s_w_q[b][wn0][1];
                    const float sw0  = s_w_d[b][wn0];
                    Int8 d0[WM];
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        Int8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                        d0[tm] = wmma_i8_16x16x16(af0[tm], wf0_0, z);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        d0[tm] = wmma_i8_16x16x16(af1[tm], wf1_0, d0[tm]);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            u0[tm][j] = __fmaf_rn(sa[tm][j] * sw0, float(d0[tm][j]), u0[tm][j]);
                        }
                    }

                    const Int4 wf0_1 = s_w_q[b][wn1][0];
                    const Int4 wf1_1 = s_w_q[b][wn1][1];
                    const float sw1  = s_w_d[b][wn1];
                    Int8 d1[WM];
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        Int8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                        d1[tm] = wmma_i8_16x16x16(af0[tm], wf0_1, z);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        d1[tm] = wmma_i8_16x16x16(af1[tm], wf1_1, d1[tm]);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < WM; ++tm) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            u1[tm][j] = __fmaf_rn(sa[tm][j] * sw1, float(d1[tm][j]), u1[tm][j]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // 6. Zero-LDS In-Register Fused SwiGLU -> q8_1_group Quantization!
        const int n_wave = n_base + wave_n * 32;
        if (w_has && n_wave < N_ff) {
            const int out_blk = n_wave >> 5;
            const int out_g   = out_blk >> 2;
            const int out_sub = out_blk & 3;

            #pragma unroll
            for (int tm = 0; tm < WM; ++tm) {
                const int m_tile_base = (wave_m * WM + tm) * 16;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val0 = silu_f32(g0[tm][j]) * u0[tm][j];
                    const float val1 = silu_f32(g1[tm][j]) * u1[tm][j];
                    const float amax = halfwave16_max(fmaxf(fabsf(val0), fabsf(val1)));
                    const float d    = amax * (1.0f / 127.0f);
                    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

                    const int32_t q0  = max(-127, min(127, __float2int_rn(val0 * inv)));
                    const int32_t q1  = max(-127, min(127, __float2int_rn(val1 * inv)));
                    const int32_t pk0 = pack4_i8_wave(q0);
                    const int32_t pk1 = pack4_i8_wave(q1);

                    const int r = m_tile_base + 2 * j + lane_hi;
                    if (r < cur_c) {
                        const int slot  = s_slot[r];
                        q8_1_group& dst = h_q8_out[size_t(slot) * out_row_groups + out_g];
                        if ((lane16 & 3) == 0) {
                            dst.qs[out_sub * 8 + (lane16 >> 2)]     = pk0;
                            dst.qs[out_sub * 8 + 4 + (lane16 >> 2)] = pk1;
                        }
                        if (lane16 == 0) {
                            dst.d[out_sub] = d;
                        }
                        pad_trailing_q8_subblocks_halfwave(dst, out_blk, n_out_blks, N_ff, lane16);

                        if constexpr (WRITE_F32) {
                            float* fdst = h_f32_out + size_t(slot) * N_ff + n_wave;
                            fdst[lane16]      = val0;
                            fdst[lane16 + 16] = val1;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 3B. Grouped MoE Down INT8 WMMA consuming q8_1_group intermediate:
//     - BN = 128, WAVES_N = 2 -> WN = 4 (64 N_out columns per wave; 2x better h_q8 reuse!)
//     - BM = 32  (4w=128t, WM=1, BK=2, 16.6 KiB LDS) for M <= 640
//     - BM = 64  (8w=256t, WM=1, BK=2, 20.3 KiB LDS) for 640 < M <= 1280
//     - BM = 128 (8w=256t, WM=2, BK=2, 27.6 KiB LDS) for M > 1280 (zero weight reload at M=2048!)
template<int BM, int WAVES_M, int BK_BLOCKS, bool USE_TMP>
__global__ __launch_bounds__(WAVES_M * 2 * 32, 2)
void k_moe_down_wmma_q8_0(
    const block_q8_0* __restrict__ w_down_exps,
    const q8_1_group* __restrict__ h_q8,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ out_or_tmp,
    int N_out,
    int n_kb,
    int in_row_groups,
    int top_k,
    size_t exp_blocks,
    int min_cnt
) {
    constexpr int BN      = 128;
    constexpr int WAVES_N = 2;
    constexpr int WM      = (BM / WAVES_M) / 16;
    constexpr int WN      = 4;
    constexpr int THREADS = WAVES_M * WAVES_N * 32;
    static_assert(WM * WAVES_M * 16 == BM, "BM must be divisible by WAVES_M * 16");

    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt < min_cnt) return;

    const int eid     = unique_experts[u];
    const int n_base  = static_cast<int>(blockIdx.x) * BN;
    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 1; // 0 .. WAVES_M-1
    const int wave_n  = wave & 1;  // 0..1 -> 64 N_out columns/wave

    const block_q8_0* d_exp = w_down_exps + size_t(eid) * exp_blocks;

    __shared__ alignas(16) Int4 s_a_q[BK_BLOCKS][BM][3];
    __shared__ float            s_a_d[BK_BLOCKS][BM];
    __shared__ alignas(16) Int4 s_w_q[BK_BLOCKS][BN][3];
    __shared__ float            s_w_d[BK_BLOCKS][BN];
    __shared__ int32_t          s_tok[BM];
    __shared__ int32_t          s_slot[BM];
    __shared__ float            s_wt[BM];

    for (int c0 = 0; c0 < cnt; c0 += BM) {
        const int cur_c = min(BM, cnt - c0);
        if (tid < cur_c) {
            const int p    = p_start + c0 + tid;
            const int t    = pair_tokens[p];
            const int flat = t * top_k + pair_slots[p];
            s_tok[tid]  = t;
            s_slot[tid] = flat;
            s_wt[tid]   = topk_w[flat];
        }
        __syncthreads();

        const bool w_has = (wave_m * WM * 16 < cur_c);
        Float8 acc[WM][WN];
        #pragma unroll
        for (int tm = 0; tm < WM; ++tm)
            #pragma unroll
            for (int tn = 0; tn < WN; ++tn)
                acc[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll 1
        for (int kb0 = 0; kb0 < n_kb; kb0 += BK_BLOCKS) {
            // 1. Load A tile [BM, BK_BLOCKS] from h_q8_group
            #pragma unroll
            for (int idx = tid; idx < BM * BK_BLOCKS; idx += THREADS) {
                const int m  = idx / BK_BLOCKS;
                const int b  = idx % BK_BLOCKS;
                const int kb = kb0 + b;
                if (m < cur_c && kb < n_kb) {
                    const q8_1_group& grp = h_q8[size_t(s_slot[m]) * in_row_groups + (kb >> 2)];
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

            // 2. Load raw GGUF Q8_0 Down W tile [BN, BK_BLOCKS] directly into LDS
            #pragma unroll
            for (int idx = tid; idx < BN * BK_BLOCKS; idx += THREADS) {
                const int r  = idx / BK_BLOCKS;
                const int b  = idx % BK_BLOCKS;
                const int gr = n_base + r;
                const int kb = kb0 + b;
                if (gr < N_out && kb < n_kb) {
                    const block_q8_0& wb = d_exp[size_t(gr) * n_kb + kb];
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

            // 3. INT8 WMMA accumulate (1 W tile at a time -> 0 spills!)
            if (w_has) {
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
                                acc[tm][tn][j] = __fmaf_rn(sa[tm][j] * sw, float(dots[tm][j]), acc[tm][tn][j]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (w_has) {
            #pragma unroll
            for (int tm = 0; tm < WM; ++tm) {
                const int m_tile_base = (wave_m * WM + tm) * 16;
                #pragma unroll
                for (int tn = 0; tn < WN; ++tn) {
                    const int gn = n_base + (wave_n * WN + tn) * 16 + lane16;
                    if (gn < N_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int r = m_tile_base + 2 * j + lane_hi;
                            if (r < cur_c) {
                                const float val = acc[tm][tn][j] * s_wt[r];
                                if constexpr (USE_TMP) {
                                    out_or_tmp[size_t(s_slot[r]) * N_out + gn] = val;
                                } else {
                                    atomicAdd(&out_or_tmp[size_t(s_tok[r]) * N_out + gn], val);
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. Peak-BW Q8_0 LM-Head Full Logits (M = 1..16 sudot4; M > 24 INT8 WMMA)
// ============================================================================

// 4A. Ultra-fast LDS-Cached Persistent Logits Kernel (K <= 2048, M <= 8):
//     Loads ALL n_kb <= 64 activation blocks into LDS ONCE before the V-loop ->
//     ZERO __syncthreads() & ZERO activation global loads across all 248,320 vocab rows!
template<int M_MAX>
__global__ __launch_bounds__(256)
void k_lm_head_logits_q8_0_cached(
    const block_q8_0* __restrict__ w_out,
    const q8_1_group* __restrict__ acts,
    float* __restrict__ out_logits,
    int M,
    int V,
    int n_kb,
    int row_groups
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int wg   = static_cast<int>(blockIdx.x);

    // M_MAX <= 8 -> 2 chunks x 32 blocks x 36 B = 2304 B/token (18.4 KiB max -> 3 WGs/CU!)
    __shared__ int32_t a_q[M_MAX][2][8][32];
    __shared__ float   a_d[M_MAX][2][32];

    // Cooperative one-time staging of full x_q8_group [M, <=2048] into LDS!
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        const int kb  = ch * 32 + lane;
        const int g   = kb >> 2;
        const int sub = kb & 3;
        #pragma unroll
        for (int t = wave; t < M_MAX; t += 8) {
            if (t < M && kb < n_kb) {
                const q8_1_group& grp = acts[size_t(t) * row_groups + g];
                const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                const Int4 q0 = qp[0], q1 = qp[1];
                a_q[t][ch][0][lane] = q0[0]; a_q[t][ch][1][lane] = q0[1];
                a_q[t][ch][2][lane] = q0[2]; a_q[t][ch][3][lane] = q0[3];
                a_q[t][ch][4][lane] = q1[0]; a_q[t][ch][5][lane] = q1[1];
                a_q[t][ch][6][lane] = q1[2]; a_q[t][ch][7][lane] = q1[3];
                a_d[t][ch][lane]    = grp.d[sub];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_q[t][ch][j][lane] = 0;
                a_d[t][ch][lane] = 0.0f;
            }
        }
    }
    __syncthreads();

    const int stride_rows = static_cast<int>(gridDim.x) * 16;
    const bool has_ch1    = (n_kb > 32);

    for (int row_base = wg * 16; row_base < V; row_base += stride_rows) {
        const int row   = row_base + wave * 2;
        const bool has0 = (row < V);
        const bool has1 = (row + 1 < V);

        float sum0[M_MAX];
        float sum1[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

        // Chunk 0 (kb = 0..31)
        {
            const int kb = lane;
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
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                const float sa = a_d[t][0][lane];
                int32_t d0 = 0, d1 = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t aw = a_q[t][0][j][lane];
                    d0 = dot4_i8(w0[j], aw, d0);
                    d1 = dot4_i8(w1[j], aw, d1);
                }
                sum0[t] = __fmaf_rn(s0 * sa, float(d0), sum0[t]);
                sum1[t] = __fmaf_rn(s1 * sa, float(d1), sum1[t]);
            }
        }

        // Chunk 1 (kb = 32..63)
        if (has_ch1) {
            const int kb = 32 + lane;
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
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                const float sa = a_d[t][1][lane];
                int32_t d0 = 0, d1 = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t aw = a_q[t][1][j][lane];
                    d0 = dot4_i8(w0[j], aw, d0);
                    d1 = dot4_i8(w1[j], aw, d1);
                }
                sum0[t] = __fmaf_rn(s0 * sa, float(d0), sum0[t]);
                sum1[t] = __fmaf_rn(s1 * sa, float(d1), sum1[t]);
            }
        }

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v0 = wave32_sum(sum0[t]);
                const float v1 = wave32_sum(sum1[t]);
                if (lane == 0) {
                    if (has0) out_logits[size_t(t) * V + row]     = v0;
                    if (has1) out_logits[size_t(t) * V + row + 1] = v1;
                }
            }
        }
    }
}

// 4B. General Persistent LM-Head Logits Kernel (M = 1..16, arbitrary K % 32 == 0):
//     Exact qwen38_lm_head_argmax_q8 2-rows/wave sudot4 + overlapped weight DRAM loads!
template<int M_MAX>
__global__ __launch_bounds__(256)
void k_lm_head_logits_q8_0_general(
    const block_q8_0* __restrict__ w_out,
    const q8_1_group* __restrict__ acts,
    float* __restrict__ out_logits,
    int M,
    int V,
    int n_kb,
    int row_groups
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int wg   = static_cast<int>(blockIdx.x);

    __shared__ int32_t a_q[M_MAX][8][32];
    __shared__ float   a_d[M_MAX][32];

    const int stride_rows = static_cast<int>(gridDim.x) * 16;
    for (int row_base = wg * 16; row_base < V; row_base += stride_rows) {
        const int row   = row_base + wave * 2;
        const bool has0 = (row < V);
        const bool has1 = (row + 1 < V);

        float sum0[M_MAX];
        float sum1[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

        for (int kb0 = 0; kb0 < n_kb; kb0 += 32) {
            const int kb  = kb0 + lane;
            const int g   = kb >> 2;
            const int sub = kb & 3;

            #pragma unroll
            for (int t = wave; t < M_MAX; t += 8) {
                if (t < M && kb < n_kb) {
                    const q8_1_group& grp = acts[size_t(t) * row_groups + g];
                    const Int4* qp = reinterpret_cast<const Int4*>(&grp.qs[sub * 8]);
                    const Int4 q0 = qp[0], q1 = qp[1];
                    a_q[t][0][lane] = q0[0]; a_q[t][1][lane] = q0[1];
                    a_q[t][2][lane] = q0[2]; a_q[t][3][lane] = q0[3];
                    a_q[t][4][lane] = q1[0]; a_q[t][5][lane] = q1[1];
                    a_q[t][6][lane] = q1[2]; a_q[t][7][lane] = q1[3];
                    a_d[t][lane]    = grp.d[sub];
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) a_q[t][j][lane] = 0;
                    a_d[t][lane] = 0.0f;
                }
            }

            // Overlap global weight DRAM loads with barrier!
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
                    if (has0) out_logits[size_t(t) * V + row]     = v0;
                    if (has1) out_logits[size_t(t) * V + row + 1] = v1;
                }
            }
        }
    }
}

// 4C. Dense Prefill INT8 WMMA Fallback (for k512_decode / lm_head_logits when M > 24)
template<int BM, int BN, int WAVES_M, int WAVES_N, int BK_BLOCKS>
__global__ __launch_bounds__(WAVES_M * WAVES_N * 32, 2)
void k_dense_wmma_q8_0(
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
    constexpr int WM      = (BM / WAVES_M) / 16;
    constexpr int WN      = (BN / WAVES_N) / 16;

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
                const q8_1_group& grp = acts[size_t(gm) * row_groups + (kb >> 2)];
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
                const block_q8_0& wb = w_raw[size_t(gr) * n_kb + kb];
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
                        const size_t off = size_t(gm) * N + gn;
                        if (add_residual) out[off] += acc[tm][tn][j];
                        else              out[off]  = acc[tm][tn][j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// Internal Launch Helpers
// ============================================================================
inline int launch_dense_wmma_q8_0(
    const void* w_q8_0,
    const void* x_q8_group,
    float* out_f32,
    int M,
    int N,
    int K,
    int add_residual,
    hipStream_t st
) {
    const int n_kb       = K / 32;
    const int row_groups = (K + 127) / 128;
    const auto* w = static_cast<const block_q8_0*>(w_q8_0);
    const auto* a = static_cast<const q8_1_group*>(x_q8_group);

    if (N <= 64) {
        dim3 grid((M + 31) / 32, (N + 63) / 64);
        hipLaunchKernelGGL((k_dense_wmma_q8_0<32, 64, 2, 2, 2>), grid, dim3(128), 0, st,
                           w, a, out_f32, M, N, n_kb, row_groups, add_residual);
    } else if (M < 256) {
        dim3 grid((M + 31) / 32, (N + 127) / 128);
        hipLaunchKernelGGL((k_dense_wmma_q8_0<32, 128, 1, 4, 2>), grid, dim3(128), 0, st,
                           w, a, out_f32, M, N, n_kb, row_groups, add_residual);
    } else {
        dim3 grid((M + 127) / 128, (N + 127) / 128);
        hipLaunchKernelGGL((k_dense_wmma_q8_0<128, 128, 4, 2, 2>), grid, dim3(256), 0, st,
                           w, a, out_f32, M, N, n_kb, row_groups, add_residual);
    }
    return static_cast<int>(hipGetLastError());
}

template<typename Fn>
inline int dispatch_hw16_m(int M, Fn fn) {
    if (M <= 4)       return fn(std::integral_constant<int, 4>{});
    else if (M <= 8)  return fn(std::integral_constant<int, 8>{});
    else if (M <= 12) return fn(std::integral_constant<int, 12>{});
    else if (M <= 16) return fn(std::integral_constant<int, 16>{});
    else if (M <= 20) return fn(std::integral_constant<int, 20>{});
    else              return fn(std::integral_constant<int, 24>{});
}

} // namespace

// ============================================================================
// Extern "C" Public API Implementation
// ============================================================================
extern "C" {

size_t qwen4m_q8_1_group_row_bytes(int K) {
    if (K <= 0) return 0;
    return size_t((K + 127) / 128) * sizeof(q8_1_group);
}

size_t qwen4m_moe_h_q8_group_bytes(int M, int N_ff, int top_k) {
    if (M <= 0 || N_ff <= 0 || (N_ff & 31) != 0 || top_k <= 0) return 0;
    return size_t(M) * size_t(top_k) * qwen4m_q8_1_group_row_bytes(N_ff);
}

size_t qwen4m_moe_down_workspace_bytes(int M, int N_out, int top_k) {
    if (M <= 0 || N_out <= 0 || top_k <= 0) return 0;
    return size_t(M) * size_t(top_k) * size_t(N_out) * sizeof(float);
}

int qwen4m_moe_build_schedule(
    const int32_t* topk_ids,
    int32_t* out_unique_experts,
    int32_t* out_offsets,
    int32_t* out_pair_tokens,
    int32_t* out_pair_slots,
    int32_t* out_n_unique,
    int M,
    int n_experts,
    int top_k,
    qwen4m_stream_t stream
) {
    if (!topk_ids || !out_unique_experts || !out_offsets ||
        !out_pair_tokens || !out_pair_slots || !out_n_unique ||
        M <= 0 || n_experts <= 0 || n_experts > 512 || top_k <= 0 || top_k > 16 || top_k > n_experts) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    hipStream_t st = static_cast<hipStream_t>(stream);
    if (M == 1) {
        hipLaunchKernelGGL(k_moe_build_schedule_m1, dim3(1), dim3(32), 0, st,
                           topk_ids, out_unique_experts, out_offsets,
                           out_pair_tokens, out_pair_slots, out_n_unique, top_k);
    } else {
        hipLaunchKernelGGL(k_moe_build_schedule_general, dim3(1), dim3(512), 0, st,
                           topk_ids, out_unique_experts, out_offsets,
                           out_pair_tokens, out_pair_slots, out_n_unique,
                           M, n_experts, top_k);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_moe_gate_up_swiglu_q8_0(
    const void* w_gate_exps,
    const void* w_up_exps,
    const void* x_q8_group,
    const int32_t* unique_experts_opt,
    const int32_t* offsets_opt,
    const int32_t* pair_tokens_opt,
    const int32_t* pair_slots_opt,
    const int32_t* n_unique_opt,
    const int32_t* topk_ids_opt,
    void* h_q8_group_out,
    float* h_f32_out_opt,
    int M,
    int N_ff,
    int K,
    int n_experts,
    int top_k,
    qwen4m_stream_t stream
) {
    if (!w_gate_exps || !w_up_exps || !x_q8_group || !h_q8_group_out ||
        M <= 0 || N_ff <= 0 || K <= 0 || n_experts <= 0 || top_k <= 0 ||
        (N_ff & 31) != 0 || (K & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    const bool has_sched = (unique_experts_opt && offsets_opt && pair_tokens_opt &&
                            pair_slots_opt && n_unique_opt);
    if (!has_sched && !topk_ids_opt) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    if (M > 24 && has_sched) {
        return qwen4m_moe_gate_up_swiglu_q8_0_prefill(
            w_gate_exps, w_up_exps, x_q8_group,
            unique_experts_opt, offsets_opt, pair_tokens_opt, pair_slots_opt, n_unique_opt,
            h_q8_group_out, h_f32_out_opt, M, N_ff, K, n_experts, top_k, stream);
    }

    hipStream_t st         = static_cast<hipStream_t>(stream);
    const auto* wg         = static_cast<const block_q8_0*>(w_gate_exps);
    const auto* wu         = static_cast<const block_q8_0*>(w_up_exps);
    const auto* xq         = static_cast<const q8_1_group*>(x_q8_group);
    auto*       hq         = static_cast<q8_1_group*>(h_q8_group_out);
    const int   n_kb       = K / 32;
    const int   in_groups  = (K + 127) / 128;
    const int   out_groups = (N_ff + 127) / 128;
    const size_t exp_blks  = size_t(N_ff) * size_t(n_kb);
    const int   n_out_blks = N_ff / 32;
    const bool  write_f32  = (h_f32_out_opt != nullptr);

    if (M == 1 || !has_sched) {
        const int y_dim = has_sched ? top_k : (M * top_k);
        dim3 grid(n_out_blks, y_dim);
        if (has_sched) {
            if (write_f32) {
                hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8_0_m1<true, true>), grid, dim3(1024), 0, st,
                                   wg, wu, xq, unique_experts_opt, offsets_opt, pair_tokens_opt,
                                   pair_slots_opt, n_unique_opt, nullptr, hq, h_f32_out_opt,
                                   N_ff, n_kb, in_groups, out_groups, top_k, exp_blks);
            } else {
                hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8_0_m1<true, false>), grid, dim3(1024), 0, st,
                                   wg, wu, xq, unique_experts_opt, offsets_opt, pair_tokens_opt,
                                   pair_slots_opt, n_unique_opt, nullptr, hq, nullptr,
                                   N_ff, n_kb, in_groups, out_groups, top_k, exp_blks);
            }
        } else {
            if (write_f32) {
                hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8_0_m1<false, true>), grid, dim3(1024), 0, st,
                                   wg, wu, xq, nullptr, nullptr, nullptr, nullptr, nullptr,
                                   topk_ids_opt, hq, h_f32_out_opt,
                                   N_ff, n_kb, in_groups, out_groups, top_k, exp_blks);
            } else {
                hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8_0_m1<false, false>), grid, dim3(1024), 0, st,
                                   wg, wu, xq, nullptr, nullptr, nullptr, nullptr, nullptr,
                                   topk_ids_opt, hq, nullptr,
                                   N_ff, n_kb, in_groups, out_groups, top_k, exp_blks);
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    // Grouped-by-expert decode/verify/batched (M = 2..24)
    const int max_u = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    dim3 grid(n_out_blks, max_u);
    constexpr int MAX_CNT_ALL = 0x7FFFFFFF;

    if (M <= 8) {
        if (write_f32) {
            hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8_0_grouped<4, true>), grid, dim3(512), 0, st,
                               wg, wu, xq, unique_experts_opt, offsets_opt, pair_tokens_opt,
                               pair_slots_opt, n_unique_opt, hq, h_f32_out_opt,
                               N_ff, n_kb, in_groups, out_groups, top_k, exp_blks, 1, MAX_CNT_ALL);
        } else {
            hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8_0_grouped<4, false>), grid, dim3(512), 0, st,
                               wg, wu, xq, unique_experts_opt, offsets_opt, pair_tokens_opt,
                               pair_slots_opt, n_unique_opt, hq, nullptr,
                               N_ff, n_kb, in_groups, out_groups, top_k, exp_blks, 1, MAX_CNT_ALL);
        }
    } else {
        if (write_f32) {
            hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8_0_grouped<8, true>), grid, dim3(512), 0, st,
                               wg, wu, xq, unique_experts_opt, offsets_opt, pair_tokens_opt,
                               pair_slots_opt, n_unique_opt, hq, h_f32_out_opt,
                               N_ff, n_kb, in_groups, out_groups, top_k, exp_blks, 1, MAX_CNT_ALL);
        } else {
            hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8_0_grouped<8, false>), grid, dim3(512), 0, st,
                               wg, wu, xq, unique_experts_opt, offsets_opt, pair_tokens_opt,
                               pair_slots_opt, n_unique_opt, hq, nullptr,
                               N_ff, n_kb, in_groups, out_groups, top_k, exp_blks, 1, MAX_CNT_ALL);
        }
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_moe_down_accum_q8_0(
    const void* w_down_exps,
    const void* h_q8_group_in,
    const float* topk_w,
    const int32_t* unique_experts_opt,
    const int32_t* offsets_opt,
    const int32_t* pair_tokens_opt,
    const int32_t* pair_slots_opt,
    const int32_t* n_unique_opt,
    const int32_t* topk_ids_opt,
    const float* x_opt,
    const void* w_shexp_gate_opt,
    int shexp_gate_type,
    const float* shexp_out_opt,
    float* out,
    void* workspace_opt,
    int accum,
    int M,
    int N_out,
    int N_ff,
    int n_experts,
    int top_k,
    qwen4m_stream_t stream
) {
    if (!w_down_exps || !h_q8_group_in || !topk_w || !out ||
        M <= 0 || N_out <= 0 || N_ff <= 0 || n_experts <= 0 || top_k <= 0 ||
        (N_ff & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    const bool has_sched = (unique_experts_opt && offsets_opt && pair_tokens_opt &&
                            pair_slots_opt && n_unique_opt);
    if (!has_sched && !(M == 1 && topk_ids_opt)) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    if (M > 24) {
        return qwen4m_moe_down_accum_q8_0_prefill(
            w_down_exps, h_q8_group_in, topk_w,
            unique_experts_opt, offsets_opt, pair_tokens_opt, pair_slots_opt, n_unique_opt,
            x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt,
            out, workspace_opt, accum, M, N_out, N_ff, n_experts, top_k, stream);
    }

    hipStream_t st        = static_cast<hipStream_t>(stream);
    const auto* wd        = static_cast<const block_q8_0*>(w_down_exps);
    const auto* hq        = static_cast<const q8_1_group*>(h_q8_group_in);
    const int   n_kb      = N_ff / 32;
    const int   in_groups = (N_ff + 127) / 128;
    const size_t exp_blks = size_t(N_out) * size_t(n_kb);

    // M == 1 single-launch fused deterministic path (0 scratch, 0 atomics, 0 reduce launch!)
    // block(256) = 16 rows/WG -> 128 WGs for N_out=2048; 100% bit-exact with M>=2!
    if (M == 1) {
        dim3 grid((N_out + 15) / 16);
        if (topk_ids_opt != nullptr) {
            hipLaunchKernelGGL((k_moe_down_m1_fused_q8_0<false, false>), grid, dim3(256), 0, st,
                               wd, hq, topk_w, nullptr, nullptr, nullptr, nullptr, topk_ids_opt,
                               x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt,
                               nullptr, nullptr,
                               out, accum, N_out, n_kb, in_groups, top_k, exp_blks);
        } else {
            hipLaunchKernelGGL((k_moe_down_m1_fused_q8_0<true, false>), grid, dim3(256), 0, st,
                               wd, hq, topk_w, unique_experts_opt, offsets_opt, pair_slots_opt,
                               n_unique_opt, nullptr,
                               x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt,
                               nullptr, nullptr,
                               out, accum, N_out, n_kb, in_groups, top_k, exp_blks);
        }
        return static_cast<int>(hipGetLastError());
    }

    // M = 2..24 grouped 16-lane half-wave sudot4
    const bool use_tmp = (workspace_opt != nullptr);
    float* target      = use_tmp ? static_cast<float*>(workspace_opt) : out;
    if (!use_tmp && !accum) {
        hipError_t zrc = hipMemsetAsync(out, 0, size_t(M) * size_t(N_out) * sizeof(float), st);
        if (zrc != hipSuccess) return static_cast<int>(zrc);
    }

    const int max_u = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    dim3 grid((N_out + 31) / 32, max_u);
    constexpr int MAX_CNT_ALL = 0x7FFFFFFF;

    if (use_tmp) {
        if (M <= 8) {
            hipLaunchKernelGGL((k_moe_down_grouped_hw16_q8_0<4, true>), grid, dim3(256), 0, st,
                               wd, hq, topk_w, unique_experts_opt, offsets_opt, pair_tokens_opt,
                               pair_slots_opt, n_unique_opt, target,
                               N_out, n_kb, in_groups, top_k, exp_blks, 1, MAX_CNT_ALL);
        } else {
            hipLaunchKernelGGL((k_moe_down_grouped_hw16_q8_0<8, true>), grid, dim3(256), 0, st,
                               wd, hq, topk_w, unique_experts_opt, offsets_opt, pair_tokens_opt,
                               pair_slots_opt, n_unique_opt, target,
                               N_out, n_kb, in_groups, top_k, exp_blks, 1, MAX_CNT_ALL);
        }
    } else {
        if (M <= 8) {
            hipLaunchKernelGGL((k_moe_down_grouped_hw16_q8_0<4, false>), grid, dim3(256), 0, st,
                               wd, hq, topk_w, unique_experts_opt, offsets_opt, pair_tokens_opt,
                               pair_slots_opt, n_unique_opt, target,
                               N_out, n_kb, in_groups, top_k, exp_blks, 1, MAX_CNT_ALL);
        } else {
            hipLaunchKernelGGL((k_moe_down_grouped_hw16_q8_0<8, false>), grid, dim3(256), 0, st,
                               wd, hq, topk_w, unique_experts_opt, offsets_opt, pair_tokens_opt,
                               pair_slots_opt, n_unique_opt, target,
                               N_out, n_kb, in_groups, top_k, exp_blks, 1, MAX_CNT_ALL);
        }
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    if (use_tmp || shexp_out_opt != nullptr) {
        hipLaunchKernelGGL(k_moe_reduce_and_shexp_decode, dim3((N_out + 255) / 256, M), dim3(256), 0, st,
                           use_tmp ? static_cast<const float*>(workspace_opt) : nullptr,
                           x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt,
                           out, accum, N_out, top_k);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4m_gemm_q8_k512_decode(
    const void* w_q8_0,
    const void* x_q8_group,
    float* out_f32,
    int M,
    int N,
    int K,
    int add_residual,
    qwen4m_stream_t stream
) {
    if (!w_q8_0 || !x_q8_group || !out_f32 || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    hipStream_t st = static_cast<hipStream_t>(stream);
    if (M > 24) {
        return launch_dense_wmma_q8_0(w_q8_0, x_q8_group, out_f32, M, N, K, add_residual, st);
    }

    const int n_kb       = K / 32;
    const int row_groups = (K + 127) / 128;
    const auto* w        = static_cast<const block_q8_0*>(w_q8_0);
    const auto* a        = static_cast<const q8_1_group*>(x_q8_group);
    const int grid       = (N + 15) / 16; // 8 half-waves x 2 rows/hw = 16 rows/WG

    if (M == 1) {
        hipLaunchKernelGGL(k_gemm_q8_hw16_m1, dim3(grid), dim3(128), 0, st,
                           w, a, out_f32, N, n_kb, add_residual);
        return static_cast<int>(hipGetLastError());
    }

    return dispatch_hw16_m(M, [&](auto m_tag) -> int {
        constexpr int M_MAX = decltype(m_tag)::value;
        hipLaunchKernelGGL((k_gemm_q8_hw16_batched<M_MAX>), dim3(grid), dim3(128), 0, st,
                           w, a, out_f32, M, N, n_kb, row_groups, add_residual);
        return static_cast<int>(hipGetLastError());
    });
}

int qwen4m_moe_gate_up_swiglu_q8_0_prefill(
    const void* w_gate_exps,
    const void* w_up_exps,
    const void* x_q8_group,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    void* h_q8_group_out,
    float* h_f32_out_opt,
    int M,
    int N_ff,
    int K,
    int n_experts,
    int top_k,
    qwen4m_stream_t stream
) {
    if (!w_gate_exps || !w_up_exps || !x_q8_group || !unique_experts || !offsets ||
        !pair_tokens || !pair_slots || !n_unique || !h_q8_group_out ||
        M <= 0 || N_ff <= 0 || K <= 0 || n_experts <= 0 || top_k <= 0 ||
        (N_ff & 31) != 0 || (K & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    if (M < MOE_WMMA_MIN_CNT) {
        return qwen4m_moe_gate_up_swiglu_q8_0(
            w_gate_exps, w_up_exps, x_q8_group,
            unique_experts, offsets, pair_tokens, pair_slots, n_unique, nullptr,
            h_q8_group_out, h_f32_out_opt, M, N_ff, K, n_experts, top_k, stream);
    }

    hipStream_t st         = static_cast<hipStream_t>(stream);
    const auto* wg         = static_cast<const block_q8_0*>(w_gate_exps);
    const auto* wu         = static_cast<const block_q8_0*>(w_up_exps);
    const auto* xq         = static_cast<const q8_1_group*>(x_q8_group);
    auto*       hq         = static_cast<q8_1_group*>(h_q8_group_out);
    const int   n_kb       = K / 32;
    const int   in_groups  = (K + 127) / 128;
    const int   out_groups = (N_ff + 127) / 128;
    const size_t exp_blks  = size_t(N_ff) * size_t(n_kb);
    const int   max_u      = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    const bool  write_f32  = (h_f32_out_opt != nullptr);

    // 1. INT8 WMMA for all experts with cnt >= MOE_WMMA_MIN_CNT (zero FP16 dequant, fused SwiGLU->q8_1!)
    dim3 wgrid((N_ff + 63) / 64, max_u);
    if (M <= 640) {
        if (write_f32) {
            hipLaunchKernelGGL((k_moe_gate_up_wmma_q8_0<32, 2, 4, true>), wgrid, dim3(128), 0, st,
                               wg, wu, xq, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                               hq, h_f32_out_opt, N_ff, n_kb, in_groups, out_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        } else {
            hipLaunchKernelGGL((k_moe_gate_up_wmma_q8_0<32, 2, 4, false>), wgrid, dim3(128), 0, st,
                               wg, wu, xq, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                               hq, nullptr, N_ff, n_kb, in_groups, out_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        }
    } else if (M <= 1280) {
        if (write_f32) {
            hipLaunchKernelGGL((k_moe_gate_up_wmma_q8_0<64, 4, 4, true>), wgrid, dim3(256), 0, st,
                               wg, wu, xq, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                               hq, h_f32_out_opt, N_ff, n_kb, in_groups, out_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        } else {
            hipLaunchKernelGGL((k_moe_gate_up_wmma_q8_0<64, 4, 4, false>), wgrid, dim3(256), 0, st,
                               wg, wu, xq, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                               hq, nullptr, N_ff, n_kb, in_groups, out_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        }
    } else {
        if (write_f32) {
            hipLaunchKernelGGL((k_moe_gate_up_wmma_q8_0<128, 4, 2, true>), wgrid, dim3(256), 0, st,
                               wg, wu, xq, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                               hq, h_f32_out_opt, N_ff, n_kb, in_groups, out_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        } else {
            hipLaunchKernelGGL((k_moe_gate_up_wmma_q8_0<128, 4, 2, false>), wgrid, dim3(256), 0, st,
                               wg, wu, xq, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                               hq, nullptr, N_ff, n_kb, in_groups, out_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        }
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 2. Seamless hardware sudot4 fallback for small-count experts (1 <= cnt < MOE_WMMA_MIN_CNT)!
    dim3 sgrid(N_ff / 32, max_u);
    if (write_f32) {
        hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8_0_grouped<8, true>), sgrid, dim3(512), 0, st,
                           wg, wu, xq, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                           hq, h_f32_out_opt, N_ff, n_kb, in_groups, out_groups, top_k, exp_blks,
                           1, MOE_WMMA_MIN_CNT);
    } else {
        hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8_0_grouped<8, false>), sgrid, dim3(512), 0, st,
                           wg, wu, xq, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                           hq, nullptr, N_ff, n_kb, in_groups, out_groups, top_k, exp_blks,
                           1, MOE_WMMA_MIN_CNT);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_moe_down_accum_q8_0_prefill(
    const void* w_down_exps,
    const void* h_q8_group_in,
    const float* topk_w,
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
    int accum,
    int M,
    int N_out,
    int N_ff,
    int n_experts,
    int top_k,
    qwen4m_stream_t stream
) {
    if (!w_down_exps || !h_q8_group_in || !topk_w || !unique_experts || !offsets ||
        !pair_tokens || !pair_slots || !n_unique || !out ||
        M <= 0 || N_out <= 0 || N_ff <= 0 || n_experts <= 0 || top_k <= 0 ||
        (N_ff & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    if (M < MOE_WMMA_MIN_CNT) {
        return qwen4m_moe_down_accum_q8_0(
            w_down_exps, h_q8_group_in, topk_w,
            unique_experts, offsets, pair_tokens, pair_slots, n_unique, nullptr,
            x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt,
            out, workspace_opt, accum, M, N_out, N_ff, n_experts, top_k, stream);
    }

    hipStream_t st        = static_cast<hipStream_t>(stream);
    const auto* wd        = static_cast<const block_q8_0*>(w_down_exps);
    const auto* hq        = static_cast<const q8_1_group*>(h_q8_group_in);
    const int   n_kb      = N_ff / 32;
    const int   in_groups = (N_ff + 127) / 128;
    const size_t exp_blks = size_t(N_out) * size_t(n_kb);
    const int   max_u     = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    const bool  use_tmp   = (workspace_opt != nullptr);
    float*      target    = use_tmp ? static_cast<float*>(workspace_opt) : out;

    if (!use_tmp && !accum) {
        hipError_t zrc = hipMemsetAsync(out, 0, size_t(M) * size_t(N_out) * sizeof(float), st);
        if (zrc != hipSuccess) return static_cast<int>(zrc);
    }

    // 1. INT8 WMMA for all experts with cnt >= MOE_WMMA_MIN_CNT
    dim3 wgrid((N_out + 127) / 128, max_u);
    if (use_tmp) {
        if (M <= 640) {
            hipLaunchKernelGGL((k_moe_down_wmma_q8_0<32, 2, 2, true>), wgrid, dim3(128), 0, st,
                               wd, hq, topk_w, unique_experts, offsets, pair_tokens, pair_slots,
                               n_unique, target, N_out, n_kb, in_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        } else if (M <= 1280) {
            hipLaunchKernelGGL((k_moe_down_wmma_q8_0<64, 4, 2, true>), wgrid, dim3(256), 0, st,
                               wd, hq, topk_w, unique_experts, offsets, pair_tokens, pair_slots,
                               n_unique, target, N_out, n_kb, in_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        } else {
            hipLaunchKernelGGL((k_moe_down_wmma_q8_0<128, 4, 2, true>), wgrid, dim3(256), 0, st,
                               wd, hq, topk_w, unique_experts, offsets, pair_tokens, pair_slots,
                               n_unique, target, N_out, n_kb, in_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        }
    } else {
        if (M <= 640) {
            hipLaunchKernelGGL((k_moe_down_wmma_q8_0<32, 2, 2, false>), wgrid, dim3(128), 0, st,
                               wd, hq, topk_w, unique_experts, offsets, pair_tokens, pair_slots,
                               n_unique, target, N_out, n_kb, in_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        } else if (M <= 1280) {
            hipLaunchKernelGGL((k_moe_down_wmma_q8_0<64, 4, 2, false>), wgrid, dim3(256), 0, st,
                               wd, hq, topk_w, unique_experts, offsets, pair_tokens, pair_slots,
                               n_unique, target, N_out, n_kb, in_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        } else {
            hipLaunchKernelGGL((k_moe_down_wmma_q8_0<128, 4, 2, false>), wgrid, dim3(256), 0, st,
                               wd, hq, topk_w, unique_experts, offsets, pair_tokens, pair_slots,
                               n_unique, target, N_out, n_kb, in_groups, top_k, exp_blks,
                               MOE_WMMA_MIN_CNT);
        }
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 2. Seamless 16-lane half-wave sudot4 fallback for small-count experts (1 <= cnt < MOE_WMMA_MIN_CNT)!
    dim3 sgrid((N_out + 31) / 32, max_u);
    if (use_tmp) {
        hipLaunchKernelGGL((k_moe_down_grouped_hw16_q8_0<8, true>), sgrid, dim3(256), 0, st,
                           wd, hq, topk_w, unique_experts, offsets, pair_tokens, pair_slots,
                           n_unique, target, N_out, n_kb, in_groups, top_k, exp_blks,
                           1, MOE_WMMA_MIN_CNT);
    } else {
        hipLaunchKernelGGL((k_moe_down_grouped_hw16_q8_0<8, false>), sgrid, dim3(256), 0, st,
                           wd, hq, topk_w, unique_experts, offsets, pair_tokens, pair_slots,
                           n_unique, target, N_out, n_kb, in_groups, top_k, exp_blks,
                           1, MOE_WMMA_MIN_CNT);
    }
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 3. Deterministic reduction and/or gated shared-expert residual add
    if (use_tmp || shexp_out_opt != nullptr) {
        if (M > 24) {
            hipLaunchKernelGGL(k_moe_reduce_and_shexp_prefill, dim3(M), dim3(256), 0, st,
                               use_tmp ? static_cast<const float*>(workspace_opt) : nullptr,
                               x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt,
                               out, accum, N_out, top_k);
        } else {
            hipLaunchKernelGGL(k_moe_reduce_and_shexp_decode, dim3((N_out + 255) / 256, M), dim3(256), 0, st,
                               use_tmp ? static_cast<const float*>(workspace_opt) : nullptr,
                               x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt,
                               out, accum, N_out, top_k);
        }
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4m_lm_head_logits_q8_0(
    const void* w_output_q8_0,
    const void* x_q8_group,
    float* out_logits,
    int M,
    int V,
    int K,
    qwen4m_stream_t stream
) {
    if (!w_output_q8_0 || !x_q8_group || !out_logits || M <= 0 || V <= 0 || K <= 0 || (K & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    hipStream_t st = static_cast<hipStream_t>(stream);
    if (M > 24) {
        return launch_dense_wmma_q8_0(w_output_q8_0, x_q8_group, out_logits, M, V, K, 0, st);
    }

    const int n_kb       = K / 32;
    const int row_groups = (K + 127) / 128;
    const int max_wgs    = (V + 15) / 16;
    const int grid       = (max_wgs < LM_PERSISTENT_WGS) ? max_wgs : LM_PERSISTENT_WGS;
    const auto* w        = static_cast<const block_q8_0*>(w_output_q8_0);
    const auto* a        = static_cast<const q8_1_group*>(x_q8_group);

    // For M = 17..24: chunk cleanly as 16 + remainder (zero extra template bloat!)
    if (M > 16) {
        int rc = qwen4m_lm_head_logits_q8_0(w_output_q8_0, x_q8_group, out_logits, 16, V, K, stream);
        if (rc != 0) return rc;
        return qwen4m_lm_head_logits_q8_0(
            w_output_q8_0,
            static_cast<const q8_1_group*>(x_q8_group) + size_t(16) * row_groups,
            out_logits + size_t(16) * V,
            M - 16, V, K, stream);
    }

    // Fast barrier-free LDS-cached persistent path for K <= 2048 & M <= 4 (Occ=12..16 -> 220+ GB/s)!
    if (n_kb <= 64 && M <= 4) {
        if (M == 1) {
            hipLaunchKernelGGL((k_lm_head_logits_q8_0_cached<1>), dim3(grid), dim3(256), 0, st,
                               w, a, out_logits, M, V, n_kb, row_groups);
        } else if (M <= 2) {
            hipLaunchKernelGGL((k_lm_head_logits_q8_0_cached<2>), dim3(grid), dim3(256), 0, st,
                               w, a, out_logits, M, V, n_kb, row_groups);
        } else {
            hipLaunchKernelGGL((k_lm_head_logits_q8_0_cached<4>), dim3(grid), dim3(256), 0, st,
                               w, a, out_logits, M, V, n_kb, row_groups);
        }
        return static_cast<int>(hipGetLastError());
    }

    // General persistent 2-rows/wave sudot4 path (M = 9..16 or K > 2048)
    if (M == 1) {
        hipLaunchKernelGGL((k_lm_head_logits_q8_0_general<1>), dim3(grid), dim3(256), 0, st,
                           w, a, out_logits, M, V, n_kb, row_groups);
    } else if (M <= 4) {
        hipLaunchKernelGGL((k_lm_head_logits_q8_0_general<4>), dim3(grid), dim3(256), 0, st,
                           w, a, out_logits, M, V, n_kb, row_groups);
    } else if (M <= 8) {
        hipLaunchKernelGGL((k_lm_head_logits_q8_0_general<8>), dim3(grid), dim3(256), 0, st,
                           w, a, out_logits, M, V, n_kb, row_groups);
    } else if (M <= 12) {
        hipLaunchKernelGGL((k_lm_head_logits_q8_0_general<12>), dim3(grid), dim3(256), 0, st,
                           w, a, out_logits, M, V, n_kb, row_groups);
    } else {
        hipLaunchKernelGGL((k_lm_head_logits_q8_0_general<16>), dim3(grid), dim3(256), 0, st,
                           w, a, out_logits, M, V, n_kb, row_groups);
    }
    return static_cast<int>(hipGetLastError());
}

size_t qwen4m_q4_0_matrix_bytes(int N, int K) {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return 0;
    return size_t(N) * size_t(K / 32) * sizeof(block_q4_0);
}

size_t qwen4m_lm_head_argmax_q4_workspace_bytes(int M) {
    if (M <= 0) return 0;
    return size_t(M) * size_t(LM_PERSISTENT_WGS) * sizeof(ArgmaxPairQ4);
}

int qwen4m_shexp_gate_up_swiglu_q8_decode(
    const void* w_gate_q8_0,
    const void* w_up_q8_0,
    const void* x_q8_group,
    float* tmp_gate_f32,
    float* tmp_up_f32,
    void* out_q8_group,
    int M,
    int N_ff,
    int K,
    qwen4m_stream_t stream
) {
    if (!w_gate_q8_0 || !w_up_q8_0 || !x_q8_group || !tmp_gate_f32 || !tmp_up_f32 || !out_q8_group ||
        M <= 0 || M > 8 || N_ff <= 0 || K <= 0 || (N_ff & 31) != 0 || (K & 127) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st         = static_cast<hipStream_t>(stream);
    const auto* wg         = static_cast<const block_q8_0*>(w_gate_q8_0);
    const auto* wu         = static_cast<const block_q8_0*>(w_up_q8_0);
    const auto* xq         = static_cast<const q8_1_group*>(x_q8_group);
    auto*       oq         = static_cast<q8_1_group*>(out_q8_group);
    const int   n_kb       = K / 32;
    const int   in_groups  = (K + 127) / 128;
    const int   out_groups = (N_ff + 127) / 128;

    dim3 g1((N_ff + 7) / 8, 4);
    if (M == 1) {
        hipLaunchKernelGGL((k_shexp_gate_up_splitk4_q8<1>), g1, dim3(128), 0, st,
                           wg, wu, xq, tmp_gate_f32, tmp_up_f32, M, N_ff, n_kb, in_groups);
    } else if (M <= 4) {
        hipLaunchKernelGGL((k_shexp_gate_up_splitk4_q8<4>), g1, dim3(128), 0, st,
                           wg, wu, xq, tmp_gate_f32, tmp_up_f32, M, N_ff, n_kb, in_groups);
    } else {
        hipLaunchKernelGGL((k_shexp_gate_up_splitk4_q8<8>), g1, dim3(128), 0, st,
                           wg, wu, xq, tmp_gate_f32, tmp_up_f32, M, N_ff, n_kb, in_groups);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_shexp_splitk4_swiglu_to_q8, dim3(N_ff / 32, M), dim3(32), 0, st,
                       tmp_gate_f32, tmp_up_f32, oq, N_ff, out_groups);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_moe_down_shexp_m1_fused_q8_0(
    const void* w_down_exps,
    const void* h_q8_group_in,
    const float* topk_w,
    const int32_t* topk_ids,
    const float* x_opt,
    const void* w_shexp_gate_opt,
    int shexp_gate_type,
    const void* w_down_shexp_q8_0_opt,
    const void* shexp_h_q8_group_opt,
    float* out,
    int accum,
    int N_out,
    int N_ff,
    int n_experts,
    int top_k,
    qwen4m_stream_t stream
) {
    if (!w_down_exps || !h_q8_group_in || !topk_w || !topk_ids || !out ||
        N_out <= 0 || N_ff <= 0 || n_experts <= 0 || top_k <= 0 || (N_ff & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st        = static_cast<hipStream_t>(stream);
    const auto* wd        = static_cast<const block_q8_0*>(w_down_exps);
    const auto* hq        = static_cast<const q8_1_group*>(h_q8_group_in);
    const auto* wsh       = static_cast<const block_q8_0*>(w_down_shexp_q8_0_opt);
    const auto* hsh       = static_cast<const q8_1_group*>(shexp_h_q8_group_opt);
    const int   n_kb      = N_ff / 32;
    const int   in_groups = (N_ff + 127) / 128;
    const size_t exp_blks = size_t(N_out) * size_t(n_kb);

    dim3 grid((N_out + 15) / 16);
    hipLaunchKernelGGL((k_moe_down_m1_fused_q8_0<false, true>), grid, dim3(256), 0, st,
                       wd, hq, topk_w, nullptr, nullptr, nullptr, nullptr, topk_ids,
                       x_opt, w_shexp_gate_opt, shexp_gate_type, nullptr,
                       wsh, hsh,
                       out, accum, N_out, n_kb, in_groups, top_k, exp_blks);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_requant_q8_0_to_q4_0(
    const void* w_q8_0,
    void* w_q4_0_out,
    int N,
    int K,
    qwen4m_stream_t stream
) {
    if (!w_q8_0 || !w_q4_0_out || N <= 0 || K <= 0 || (K & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t total_blocks = size_t(N) * size_t(K / 32);
    const unsigned int grid   = static_cast<unsigned int>((total_blocks + 255u) / 256u);
    hipLaunchKernelGGL(k_requant_q8_0_to_q4_0, dim3(grid), dim3(256), 0, static_cast<hipStream_t>(stream),
                       static_cast<const block_q8_0*>(w_q8_0),
                       static_cast<block_q4_0*>(w_q4_0_out),
                       total_blocks);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_lm_head_argmax_q4_0(
    const void* w_output_q4_0,
    const void* x_q8_group,
    uint32_t* out_argmax_ids,
    void* workspace,
    int M,
    int V,
    int K,
    qwen4m_stream_t stream
) {
    if (!w_output_q4_0 || !x_q8_group || !out_argmax_ids || !workspace ||
        M <= 0 || M > 4 || V <= 0 || K <= 0 || (K & 31) != 0 || K > 2048) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st       = static_cast<hipStream_t>(stream);
    const int n_kb       = K / 32;
    const int row_groups = (K + 127) / 128;
    const int max_wgs    = (V + 15) / 16;
    const int grid       = (max_wgs < LM_PERSISTENT_WGS) ? max_wgs : LM_PERSISTENT_WGS;
    const auto* w        = static_cast<const block_q4_0*>(w_output_q4_0);
    const auto* a        = static_cast<const q8_1_group*>(x_q8_group);
    auto* partials       = static_cast<ArgmaxPairQ4*>(workspace);

    if (M == 1) {
        hipLaunchKernelGGL((k_lm_head_argmax_q4_0_stage1<1>), dim3(grid), dim3(256), 0, st,
                           w, a, partials, M, V, n_kb, row_groups);
    } else if (M <= 2) {
        hipLaunchKernelGGL((k_lm_head_argmax_q4_0_stage1<2>), dim3(grid), dim3(256), 0, st,
                           w, a, partials, M, V, n_kb, row_groups);
    } else {
        hipLaunchKernelGGL((k_lm_head_argmax_q4_0_stage1<4>), dim3(grid), dim3(256), 0, st,
                           w, a, partials, M, V, n_kb, row_groups);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_lm_head_argmax_q4_0_stage2, dim3(M), dim3(32), 0, st,
                       partials, out_argmax_ids, grid);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
