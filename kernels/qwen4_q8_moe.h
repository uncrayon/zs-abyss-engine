#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque HIP stream handle (matches hipStream_t / *mut c_void in Rust FFI).
#ifndef QWEN4M_STREAM_T_DEFINED
#define QWEN4M_STREAM_T_DEFINED
typedef void* qwen4m_stream_t;
#endif

// Weight format IDs accepted for optional shared-expert gate vector w_shexp_gate_opt
// (exact match to GgmlType / QWEN4_TYPE_*).
#define QWEN4M_GATE_TYPE_F32   0
#define QWEN4M_GATE_TYPE_F16   1
#define QWEN4M_GATE_TYPE_BF16  30

// ============================================================================
// Unified Q8_1 Activation Group Layout (EXACT match to kernels/qwen38_gemm.h)
// ============================================================================
// Interoperates with ZERO format conversion with qwen38_gemm_q8_* and
// qwen4m_hc_mix_q8_1:
//   - Row-contiguous: row m starts at byte offset m * qwen4m_q8_1_group_row_bytes(K).
//   - Each 128-element group occupies 144 bytes (16-byte aligned):
//       offset   0..127 : int32_t qs[32] (4 x 32-elem sub-blocks; sub-block s at qs[s*8..s*8+7])
//       offset 128..143 : float   d[4]   (FP32 scale for sub-block s = 0..3)
//   - K must be a multiple of 32 (trailing sub-blocks zero-padded when K % 128 != 0).
//
// Weights are raw GGUF Q8_0 (34 bytes per 32-element block: uint16_t d, int8_t qs[32]),
// zero repack!

// ============================================================================
// Host-Side Buffer & Workspace Size Helpers (pure calculations)
// ============================================================================

// Byte stride of one row of K elements in unified q8_1_group format.
size_t qwen4m_q8_1_group_row_bytes(int K);

// Total bytes for MoE intermediate h_q8_group [M * top_k, N_ff] in q8_1_group format.
// For Qwen4-35B-A3B (N_ff=512, top_k=8): 576 B per (m, s) slot = 4,608 B per token!
size_t qwen4m_moe_h_q8_group_bytes(int M, int N_ff, int top_k);

// Deterministic zero-atomic reduction scratch for qwen4m_moe_down_accum_q8_0* ([M, top_k, N_out] FP32).
// Pass NULL as workspace_opt to use zero-scratch atomicAdd (M == 1 fused path needs 0 workspace!).
size_t qwen4m_moe_down_workspace_bytes(int M, int N_out, int top_k);

// ============================================================================
// 0. Fast GPU MoE CSR Schedule Builder (Histogram + Prefix-Sum + Scatter)
// ============================================================================
// Groups M * top_k expert routing slots by unique active expert ID on GPU (zero D2H sync!).
// Produces the exact 5-array CSR schedule compatible with qwen4_moe_router_topk:
//   - out_unique_experts [n_experts]     : sorted active expert IDs (0..U-1)
//   - out_offsets        [n_experts + 1] : CSR offsets into pair arrays (offsets[U] == M * top_k)
//   - out_pair_tokens    [M * top_k]     : token index t in [0, M)
//   - out_pair_slots     [M * top_k]     : top-k slot s in [0, top_k)
//   - out_n_unique       [1]             : scalar U = number of activated unique experts
// Supports n_experts <= 512, top_k in [1, 16], arbitrary M >= 1 (tested up to M=2048).
int qwen4m_moe_build_schedule(
    const int32_t* topk_ids,      // [M, top_k] int32_t
    int32_t* out_unique_experts,  // [n_experts]
    int32_t* out_offsets,         // [n_experts + 1]
    int32_t* out_pair_tokens,     // [M * top_k]
    int32_t* out_pair_slots,      // [M * top_k]
    int32_t* out_n_unique,        // [1]
    int M,
    int n_experts,
    int top_k,
    qwen4m_stream_t stream
);

// ============================================================================
// 1. Decode / Verify / Batched Q8_0 MoE Gate + Up + SwiGLU -> q8_1_group
//    (M = 1..24 peak-BW sudot4; automatically delegates M > 24 to INT8 WMMA)
// ============================================================================
// Computes h[m * top_k + s, r] = silu(w_gate[e, r] . x[m]) * (w_up[e, r] . x[m])
// and quantizes directly in-kernel to unified q8_1_group [M * top_k, N_ff/128]
// (ZERO intermediate FP32 global round-trip and ZERO separate quantize launch!).
//   - w_gate_exps: [n_experts, N_ff, K/32] raw GGUF Q8_0
//   - w_up_exps:   [n_experts, N_ff, K/32] raw GGUF Q8_0
//   - x_q8_group:  [M, K/128] unified q8_1_group (144 B / 128 elems)
//   - CSR schedule (unique_experts_opt, offsets_opt, pair_tokens_opt, pair_slots_opt, n_unique_opt):
//       * Pass all 5 non-NULL (from qwen4_moe_router_topk or qwen4m_moe_build_schedule) for
//         grouped-by-expert dispatch (each unique expert's weights loaded ONCE across M=2..24!).
//       * For M == 1 (or ungrouped fallback), all 5 may be NULL if topk_ids_opt != NULL.
//   - h_q8_group_out: [M * top_k, N_ff/128] unified q8_1_group output (required).
//   - h_f32_out_opt:  optional [M * top_k, N_ff] FP32 output (pass NULL for 0 FP32 DRAM writes!).
//   - N_ff and K must be multiples of 32.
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
);

// ============================================================================
// 2. Decode / Verify / Batched Q8_0 MoE Down + Weighted Accum (16-Lane Half-Wave sudot4)
//    (M = 1..24; automatically delegates M > 24 to INT8 WMMA)
// ============================================================================
// Computes:
//   moe[m, d] = sum_{s=0..top_k-1} topk_w[m, s] * (w_down[e_{m,s}, d] . h[m*top_k + s])
//   sh[m, d]  = (shexp_out_opt != NULL)
//                 ? ((w_shexp_gate_opt && x_opt) ? sigmoid(w_shexp_gate . x[m]) : 1.0f) * shexp_out[m, d]
//                 : 0.0f
//   out[m, d] = (accum ? out[m, d] : 0.0f) + moe[m, d] + sh[m, d]
//
// Features:
//   - 16-lane half-wave hardware sudot4 (1 full 32-elem Q8_0 block per lane -> K=N_ff=512
//     completes in 1 single unrolled step with 100% lane utilization and 2 rows/half-wave!).
//   - M == 1 runs a single-launch fused deterministic kernel (0 scratch, 0 atomics, 0 reduce launch!).
//   - M >= 2: pass workspace_opt (>= qwen4m_moe_down_workspace_bytes(M, N_out, top_k)) for 0-atomic
//     deterministic fixed-order reduction, or pass NULL for zero-scratch atomicAdd.
//   - Supports accum == 0 (overwrite out) and accum == 1 (add onto existing out).
//   - N_ff must be a multiple of 32.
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
);

// ============================================================================
// 2B. 16-Lane Half-Wave Q8_0 Short-K Dense Decode GEMM (K=512 shexp_down, etc.)
//     (M = 1..24 peak-BW 16-lane sudot4; delegates M > 24 to INT8 WMMA)
// ============================================================================
// Eliminates the 50% idle-lane penalty of 32-lane decode kernels when K = 512 (16 blocks)!
// Computes out_f32[m, n] = (add_residual ? out_f32[m, n] : 0) + sum_k x[m, k] * w[n, k].
//   - w_q8_0:     [N, K/32] raw GGUF Q8_0
//   - x_q8_group: [M, K/128] unified q8_1_group
//   - K must be a multiple of 32.
int qwen4m_gemm_q8_k512_decode(
    const void* w_q8_0,
    const void* x_q8_group,
    float* out_f32,
    int M,
    int N,
    int K,
    int add_residual,
    qwen4m_stream_t stream
);

// ============================================================================
// 3. Prefill INT8 WMMA Grouped Q8_0 MoE (M > 24 up to 2048+)
//    Raw Q8_0 x q8_1_group via v_wmma_i32_16x16x16_iu8_w32 (0 FP16 dequant!)
//    + Seamless hardware sudot4 fallback for small-count experts in same dispatch!
// ============================================================================

// Prefill grouped MoE Gate + Up + SwiGLU -> unified q8_1_group [M * top_k, N_ff/128].
// In-register half-wave SwiGLU -> q8_1_group quantization (0 FP32 gate/up traffic!).
// Requires pre-built CSR schedule (from qwen4_moe_router_topk or qwen4m_moe_build_schedule).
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
);

// Prefill grouped MoE Down + Weighted Scatter-Accum (consuming q8_1_group intermediate).
// Supports both deterministic zero-atomic reduction (workspace_opt != NULL) and zero-scratch
// atomicAdd (workspace_opt == NULL), plus accum (0/1) and optional gated shared expert add.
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
);

// Byte size of an [N, K] raw GGUF Q4_0 matrix (18 bytes per 32-element block).
size_t qwen4m_q4_0_matrix_bytes(int N, int K);

// Workspace bytes for qwen4m_lm_head_argmax_q4_0 (M * 160 * 8 bytes).
size_t qwen4m_lm_head_argmax_q4_workspace_bytes(int M);

// High-CU Split-K=4 Q8_0 Shared-Expert Gate+Up+SwiGLU -> q8_1_group (M = 1..8).
// Launches 64 WGs (16 x 4) for N_ff=512 (100% CU saturation on 40-CU gfx1151) and
// uses identical 4-split reduction order across M=1..8 for 100% bit-exactness!
// tmp_gate_f32 and tmp_up_f32 must each hold at least M * 4 * N_ff floats.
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
);

// M == 1 Single-Launch Fused Q8_0 Routed MoE Down + Optional Fused Q8_0 Shared-Expert Down!
// Eliminates all 40 separate shexp_down launches & shexp_out DRAM traffic at M == 1 while
// maintaining 100% IEEE-754 bit-exactness with M >= 2 grouped MoE + shexp_down + reduce!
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
);

// Fast GPU load-time requantization of raw GGUF Q8_0 [N, K] -> raw GGUF Q4_0 [N, K]
// (~4 ms for 248,320 x 2048 LM head on gfx1151; used for lossless MTP draft-only LM head!).
int qwen4m_requant_q8_0_to_q4_0(
    const void* w_q8_0,
    void* w_q4_0_out,
    int N,
    int K,
    qwen4m_stream_t stream
);

// Peak-BW persistent Q4_0 x q8_1_group LM-head fused argmax (M = 1..4, K <= 2048).
// Consumes the exact q8_1_group emitted by output_hc (0 extra quantize, 0 logits write!).
int qwen4m_lm_head_argmax_q4_0(
    const void* w_output_q4_0,
    const void* x_q8_group,
    uint32_t* out_argmax_ids,
    void* workspace,
    int M,
    int V,
    int K,
    qwen4m_stream_t stream
);

// ============================================================================
// 4. Peak-BW Q8_0 LM-Head Full Logits (M = 1..16 sudot4; M > 24 INT8 WMMA)
// ============================================================================
// Writes full FP32 logits [M, V] at 220+ GB/s using persistent 160-WG 2-rows/wave sudot4
// (for K <= 2048 & M <= 4, caches full x_q8_group in LDS ONCE outside the V-loop for
// ZERO barriers during streaming!). Supports arbitrary V and K % 32 == 0.
int qwen4m_lm_head_logits_q8_0(
    const void* w_output_q8_0,
    const void* x_q8_group,
    float* out_logits,
    int M,
    int V,
    int K,
    qwen4m_stream_t stream
);

#ifdef __cplusplus
}
#endif
