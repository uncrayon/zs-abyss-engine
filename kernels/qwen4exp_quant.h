#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque HIP stream handle (matches hipStream_t / *mut c_void in Rust FFI).
#ifndef QWEN4_STREAM_T_DEFINED
#define QWEN4_STREAM_T_DEFINED
typedef void* qwen4_stream_t;
#endif

// ============================================================================
// GGUF / GgmlType Enum IDs (exact match to ggml_type & Rust GgmlType)
// ============================================================================
#define QWEN4_TYPE_F32     0
#define QWEN4_TYPE_F16     1
#define QWEN4_TYPE_Q4_0    2
#define QWEN4_TYPE_Q5_0    6
#define QWEN4_TYPE_Q5_1    7
#define QWEN4_TYPE_Q8_0    8
#define QWEN4_TYPE_Q4_K    12
#define QWEN4_TYPE_Q5_K    13
#define QWEN4_TYPE_Q6_K    14
#define QWEN4_TYPE_IQ4_NL  20
#define QWEN4_TYPE_IQ3_S   21
#define QWEN4_TYPE_IQ4_XS  23
#define QWEN4_TYPE_BF16    30

// ============================================================================
// Host-Side Format & Workspace Size Helpers (pure calculations)
// ============================================================================
int    qwen4_type_is_supported(int weight_type);
int    qwen4_type_block_size(int weight_type);
size_t qwen4_type_block_bytes(int weight_type);
size_t qwen4_row_bytes(int weight_type, int K);

// Scratch workspace bytes for qwen4_lm_head_logits (argmax partial buffer).
size_t qwen4_lm_head_workspace_bytes(int M, int V);

// Scratch workspace bytes for qwen4_moe_router_topk (router logits [M, n_experts]).
size_t qwen4_moe_router_workspace_bytes(int M, int n_experts);

// Optional deterministic reduction scratch for qwen4_moe_down_accum ([M, top_k, N_out] FP32).
// Pass NULL to qwen4_moe_down_accum to use zero-scratch atomic accumulation instead.
size_t qwen4_moe_down_workspace_bytes(int M, int N_out, int top_k);

// ============================================================================
// 1. Multi-Quant General Dense GEMM: out[M, N] = (add_res ? out : 0) + x[M, K] @ W[N, K]^T
// ============================================================================
// Supports all 13 weight formats:
//   F32(0), F16(1), Q4_0(2), Q5_0(6), Q5_1(7), Q8_0(8),
//   Q4_K(12), Q5_K(13), Q6_K(14), IQ4_NL(20), IQ3_S(21), IQ4_XS(23), BF16(30).
//   - M <= 8 (or N <= 16): high-BW Wave32 coalesced fused FP32 dequant-dot decode GEMV.
//   - M > 8:  tiled FP16 WMMA prefill GEMM (exact FP32 tiled GEMM for F32 weights).
//   - K must be a multiple of qwen4_type_block_size(weight_type).
int qwen4_gemm_f32(
    const void* w,
    int weight_type,
    const float* x,       // [M, K] FP32
    float* out,           // [M, N] FP32
    int M,
    int N,
    int K,
    int add_residual,     // 0: overwrite out, 1: accumulate into out
    qwen4_stream_t stream
);

// ============================================================================
// 2. Multi-Quant LM-Head Logits + Optional GPU Greedy Argmax
// ============================================================================
// Computes full [M, V] FP32 logits (when out_logits_opt != NULL) and/or greedy
// argmax token IDs [M] (when out_argmax_ids_opt != NULL, tie-broken by smaller ID).
//   - When out_logits_opt == NULL and M <= 8: runs fused persistent 160-WG
//     LM-head + argmax with ZERO [M, V] logits DRAM write!
//   - workspace: device buffer >= qwen4_lm_head_workspace_bytes(M, V)
//     (required only when out_argmax_ids_opt != NULL).
int qwen4_lm_head_logits(
    const void* w_output,         // [V, K] in weight_type
    int weight_type,              // any supported QWEN4_TYPE_* (Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, ...)
    const float* x,               // [M, K] FP32
    float* out_logits_opt,        // optional [M, V] FP32
    uint32_t* out_argmax_ids_opt, // optional [M] uint32_t
    float* out_argmax_vals_opt,   // optional [M] FP32
    void* workspace,              // required if out_argmax_ids_opt != NULL
    int M,
    int V,
    int K,
    qwen4_stream_t stream
);

// ============================================================================
// 3. 512xTop-10 Grouped MoE Router, Schedule Builder & Coalesced Expert GEMMs
// ============================================================================

// Router GEMM (x[M, K] @ gate_inp[n_experts, K]^T) -> Softmax over n_experts ->
// Top-K (norm_topk_prob=true, exact clamp 2^-14) -> optional GPU-side compact
// unique-expert schedule (zero D2H sync!).
//   - gate_type: F32, F16, BF16 (or any supported QWEN4_TYPE_*).
//   - n_experts: up to 512 (512 for qwen4exp); top_k: 1..16 (10 for qwen4exp).
//   - Schedule outputs (all optional; pass all 5 non-NULL to build grouped schedule):
//       out_unique_experts [n_experts]     : list of active expert IDs (0..U-1)
//       out_offsets        [n_experts + 1] : CSR offsets into pair arrays (offsets[U] == M*top_k)
//       out_pair_tokens    [M * top_k]     : token index t in [0, M)
//       out_pair_slots     [M * top_k]     : top-k slot k in [0, top_k)
//       out_n_unique       [1]             : scalar U = number of activated unique experts
//   - workspace: device buffer >= qwen4_moe_router_workspace_bytes(M, n_experts).
int qwen4_moe_router_topk(
    const float* x,               // [M, K] FP32
    const void* gate_inp,         // [n_experts, K] in gate_type
    int gate_type,
    int32_t* out_expert_ids,      // [M, top_k] int32_t
    float* out_expert_weights,    // [M, top_k] FP32
    int32_t* out_unique_experts,  // optional [n_experts]
    int32_t* out_offsets,         // optional [n_experts + 1]
    int32_t* out_pair_tokens,     // optional [M * top_k]
    int32_t* out_pair_slots,      // optional [M * top_k]
    int32_t* out_n_unique,        // optional [1]
    void* workspace,              // [M * n_experts] FP32 scratch
    int M,
    int K,
    int n_experts,
    int top_k,
    int norm_topk_prob,           // 1 for qwen4exp
    float weights_scale,          // 0.0f or 1.0f for unscaled
    qwen4_stream_t stream
);

// Grouped coalesced MoE Gate + Up + SwiGLU:
//   h_out[t * top_k + k, r] = silu(gate_exp[e, r] . x[t]) * (up_exp[e, r] . x[t])
// Each unique active expert's weights are streamed from LPDDR5X ONLY ONCE per batch!
//   - w_gate_exps: [n_experts, N_ff, K] contiguous in gate_type
//   - w_up_exps:   [n_experts, N_ff, K] contiguous in up_type
//   - h_out:       [M * top_k, N_ff] FP32 (indexed by t * top_k + k)
int qwen4_moe_gate_up_swiglu(
    const void* w_gate_exps,
    int gate_type,
    const void* w_up_exps,
    int up_type,
    const float* x,                 // [M, K] FP32
    const int32_t* unique_experts,  // [n_experts]
    const int32_t* offsets,         // [n_experts + 1]
    const int32_t* pair_tokens,     // [M * top_k]
    const int32_t* pair_slots,      // [M * top_k]
    const int32_t* n_unique,        // [1] device scalar
    float* h_out,                   // [M * top_k, N_ff] FP32
    int M,
    int N_ff,                       // 640
    int K,                          // 2560
    int n_experts,                  // 512
    int top_k,                      // 10
    qwen4_stream_t stream
);

// Grouped coalesced MoE Down projection + Weighted Sum + Optional Shared-Expert Gated Add:
//   out[t, d] = sum_{k=0..top_k-1} expert_weights[t, k] * (down_exp[e, d] . h_in[t*top_k + k])
//             + (shexp_out_opt != NULL ? sigmoid(w_shexp_gate . x[t]) * shexp_out_opt[t, d] : 0)
//   - w_down_exps: [n_experts, N_out, N_ff] contiguous in down_type
//   - h_in:        [M * top_k, N_ff] FP32
//   - workspace_opt: if non-NULL (>= qwen4_moe_down_workspace_bytes(M, N_out, top_k)),
//     uses 100% deterministic fixed-order reduction; if NULL, uses zero-scratch atomicAdd.
//   - Optional shared expert gating:
//       - If shexp_out_opt != NULL and w_shexp_gate_opt != NULL and x_opt != NULL:
//         computes scalar gate = sigmoid(dot(w_shexp_gate_opt, x_opt[t])) per token and adds
//         gate * shexp_out_opt[t, d] directly into out[t, d].
//       - If shexp_out_opt != NULL and w_shexp_gate_opt == NULL: adds shexp_out_opt[t, d] directly.
int qwen4_moe_down_accum(
    const void* w_down_exps,
    int down_type,
    const float* h_in,              // [M * top_k, N_ff] FP32
    const float* expert_weights,    // [M, top_k] FP32
    const int32_t* unique_experts,  // [n_experts]
    const int32_t* offsets,         // [n_experts + 1]
    const int32_t* pair_tokens,     // [M * top_k]
    const int32_t* pair_slots,      // [M * top_k]
    const int32_t* n_unique,        // [1] device scalar
    const float* x_opt,             // optional [M, N_out] FP32 (for shexp gate dot)
    const void* w_shexp_gate_opt,   // optional [N_out] in shexp_gate_type (F32/F16/BF16)
    int shexp_gate_type,
    const float* shexp_out_opt,     // optional [M, N_out] FP32
    float* out,                     // [M, N_out] FP32 (overwritten)
    void* workspace_opt,            // optional deterministic [M, top_k, N_out] scratch
    int M,
    int N_out,                      // 2560
    int N_ff,                       // 640
    int n_experts,                  // 512
    int top_k,                      // 10
    qwen4_stream_t stream
);

// ============================================================================
// 4. Additive Pre-Quantized Q8_1 + sudot4 Fast Decode Path (M = 1..8)
//    Lifts IQ4_XS/IQ4_NL/Q4_0/Q5_0/Q5_1/Q8_0 M=8 verify BW by +35-65%!
// ============================================================================
size_t qwen4_q8_1_row_bytes(int K);

int qwen4_quantize_x_q8_1(
    const float* x_f32, // [M, K] FP32
    void* x_q8_1,       // [M, K/32] 40-byte Q8_1 blocks (float d, float s, int8_t qs[32])
    int M,
    int K,              // multiple of 32
    qwen4_stream_t stream
);

// Supports Q8_0, Q4_0, Q5_0, Q5_1, Q4_K, Q5_K, IQ4_NL, IQ4_XS via hardware v_dot4_i32_i8 (sudot4).
int qwen4_gemm_q8_1(
    const void* w,
    int weight_type,
    const void* x_q8_1, // [M, K/32] pre-quantized Q8_1 blocks
    float* out,         // [M, N] FP32
    int M,              // 1..8 (chunks automatically if M > 8)
    int N,
    int K,
    int add_residual,
    qwen4_stream_t stream
);

// ============================================================================
// 5. Phase 3 Fused GGUF MoE (Gate+Up+SwiGLU -> h_q8_1 + 16-lane sudot4 Down)
//    Boosts UD-Q4_K_XL (Q4_K+Q5_1), UD-IQ4_XS (IQ3_S+IQ4_NL), Abyss-Mix-Q4/Q5!
// ============================================================================
size_t qwen4_moe_h_q8_1_bytes(int M, int N_ff, int top_k);

// Fused Gate+Up+SwiGLU directly outputting h_q8_1 [M * top_k, N_ff/32] (1 WG = 32 rows = 1 Q8_1 blk).
// Supports ALL 13 GGUF weight types (gate_type == up_type).
int qwen4_moe_gate_up_swiglu_to_q8_1(
    const void* w_gate_exps,
    int gate_type,
    const void* w_up_exps,
    int up_type,
    const float* x,                 // [M, K] FP32
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    void* h_q8_1_out,               // [M * top_k, N_ff/32] 40-byte Q8_1 blocks
    int M,
    int N_ff,                       // multiple of 32 (640)
    int K,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
);

// 16-lane half-wave hardware sudot4 MoE Down consuming h_q8_1_in + multi-WG reduce/shexp!
// Supports all block-32 GGUF down types: Q5_1, Q5_0, Q4_0, IQ4_NL, Q8_0.
int qwen4_moe_down_accum_q8_1(
    const void* w_down_exps,
    int down_type,                  // Q5_1, Q5_0, Q4_0, IQ4_NL, Q8_0
    const void* h_q8_1_in,          // [M * top_k, N_ff/32] 40-byte Q8_1 blocks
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
    void* workspace_opt,            // NULL -> direct atomicAdd (fastest); non-NULL -> deterministic reduce
    int M,
    int N_out,
    int N_ff,                       // multiple of 32 (640)
    int n_experts,
    int top_k,
    qwen4_stream_t stream
);

#ifdef __cplusplus
}
#endif
