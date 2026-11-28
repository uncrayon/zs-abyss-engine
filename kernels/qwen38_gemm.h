#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque HIP stream handle (matches hipStream_t / *mut c_void in Rust FFI).
typedef void* qwen38_stream_t;

// ============================================================================
// Buffer & Workspace Size Helpers (host-side, pure calculations)
// ============================================================================
// Internal Q8_1 format is unified across decode and prefill:
//   - Row-contiguous: row `m` starts at byte offset `m * qwen38_q8_1_row_bytes(K)`.
//   - Each 128-element group occupies 144 bytes (128B int8 qs + 16B FP32 scales),
//     16-byte aligned; K must be a multiple of 32 (trailing blocks zero-padded
//     when K % 128 != 0).
size_t qwen38_q8_1_row_bytes(int K);
size_t qwen38_q8_1_decode_bytes(int M, int K);
size_t qwen38_q8_1_prefill_bytes(int M, int K);

// Scratch workspace sizes for fused LM-head reductions.
size_t qwen38_lm_head_argmax_workspace_bytes(int M, int V);
size_t qwen38_draft_lm_head_top16_workspace_bytes(int M, int V);

// ============================================================================
// 1. RMSNorm, Q8_1 Quantization & Fused Norm / SwiGLU -> Q8_1
// ============================================================================
// Standard RMSNorm: out[m, k] = x[m, k] * rsqrt(mean(x[m]^2) + eps) * w[k]
// (uses w[k] directly, NOT 1 + w[k]; supports in-place out == x).
int qwen38_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int M,
    int K,
    float eps,
    qwen38_stream_t stream
);

// Quantize FP32 [M, K] -> unified Q8_1 buffer.
int qwen38_quantize_q8_1(
    const float* x,
    void* out_q8_1,
    int M,
    int K,
    qwen38_stream_t stream
);

// Fused RMSNorm + Q8_1 quantization (no intermediate FP32 write).
int qwen38_rmsnorm_to_q8_1(
    const float* x,
    const float* w,
    void* out_q8_1,
    int M,
    int K,
    float eps,
    qwen38_stream_t stream
);

// Fused residual add (hidden += residual_add, written in-place to hidden) +
// RMSNorm(hidden, w) -> out_q8_1. If residual_add == NULL, skips the add.
int qwen38_residual_rmsnorm_to_q8_1(
    float* hidden,
    const float* residual_add,
    const float* w,
    void* out_q8_1,
    int M,
    int K,
    float eps,
    qwen38_stream_t stream
);

// Fused SwiGLU(gate, up) = SiLU(gate) * up -> unified Q8_1 [M, N] for prefill FFN.
int qwen38_swiglu_to_q8_1_prefill(
    const float* gate_f32,
    const float* up_f32,
    void* out_q8_1,
    int M,
    int N,
    qwen38_stream_t stream
);

// ============================================================================
// 2. Prefill INT8 WMMA GEMM (raw GGUF Q8_0 weights, unified Q8_1 activations)
// ============================================================================
// Computes out_f32[m, n] = (add_residual ? out_f32[m, n] : 0) + sum_k x[m, k] * w[n, k].
//   - w_q8_0: raw GGUF Q8_0 [N, K/32] (34 bytes per 32-element block), zero repack.
//   - x_q8_1: unified Q8_1 [M, K].
//   - Supports arbitrary M >= 1, arbitrary N >= 1, K % 32 == 0.
//   - Automatically delegates M <= 24 to the high-BW sudot4 decode kernel.
int qwen38_gemm_q8_prefill(
    const void* w_q8_0,
    const void* x_q8_1,
    float* out_f32,
    int M,
    int N,
    int K,
    int add_residual,
    qwen38_stream_t stream
);

// ============================================================================
// 3. Decode Verify High-BW sudot4 GEMM (M = 1..24; falls back to WMMA for M > 24)
// ============================================================================
int qwen38_gemm_q8_decode(
    const void* w_q8_0,
    const void* x_q8_1,
    float* out_f32,
    int M,
    int N,
    int K,
    int add_residual,
    qwen38_stream_t stream
);

// Multi-matrix fused decode projection (up to 4 weight matrices sharing x_q8_1).
// w_ptrs, out_ptrs, and n_rows are host arrays of length n_mats (1 <= n_mats <= 4).
// Each w_ptrs[i] is raw GGUF Q8_0 [n_rows[i], K/32]; out_ptrs[i] is FP32 [M, n_rows[i]].
// For M > 24, falls back cleanly to prefill WMMA per matrix.
int qwen38_gemm_q8_multi_decode(
    int n_mats,
    const void* const* w_ptrs,
    float* const* out_ptrs,
    const int* n_rows,
    const void* x_q8_1,
    int M,
    int K,
    qwen38_stream_t stream
);

// Fused FFN Gate + Up + SwiGLU -> Q8_1 decode kernel (M = 1..24, N_ff % 32 == 0, K % 32 == 0).
// Reads x_q8_1 once, computes SiLU(gate) * up in registers, writes quantized out_q8_1 [M, N_ff]
// directly with zero intermediate FP32 Gate/Up global memory traffic.
int qwen38_ffn_gate_up_swiglu_q8_decode(
    const void* w_gate_q8_0,
    const void* w_up_q8_0,
    const void* x_q8_1,
    void* out_q8_1,
    int M,
    int N_ff,
    int K,
    qwen38_stream_t stream
);

// Fused Target LM-Head + GPU Greedy Argmax (raw GGUF Q8_0 output.weight [V, K/32]).
//   - If out_logits_opt == NULL: does NOT write full [M, V] logits to DRAM; performs
//     in-kernel block argmax + tiny reduce into out_argmax_ids[M] (requires workspace of
//     qwen38_lm_head_argmax_workspace_bytes(M, V)).
//   - If out_logits_opt != NULL: writes FP32 [M, V] logits to out_logits_opt, and also
//     computes out_argmax_ids[M] if out_argmax_ids != NULL.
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
);

// Fused DFlash2 Draft LM-Head + GPU Exact Top-16 (raw GGUF Q8_0 output.weight [V, K/32]).
//   - x_q8_1 points to M quantized rows (typically M=7 for draft positions 1..7, i.e.,
//     base + 1 * qwen38_q8_1_row_bytes(K)); supports 1 <= M <= 16.
//   - Writes exact top-16 token IDs [M, 16] (sorted descending by logit, tie-broken by
//     smaller ID) and values [M, 16] with zero full-vocab logits write.
//   - Requires workspace of qwen38_draft_lm_head_top16_workspace_bytes(M, V).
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
);

#ifdef __cplusplus
}
#endif
