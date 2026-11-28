#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque HIP stream handle (matches hipStream_t / *mut c_void in Rust FFI).
#ifndef INKLING_STREAM_T_DEFINED
#define INKLING_STREAM_T_DEFINED
typedef void* inkling_stream_t;
#endif

// ============================================================================
// Supported Quantization Format IDs (exact match to ggml_type & Rust GgmlType)
// ============================================================================
#define INKLING_TYPE_F32           0
#define INKLING_TYPE_F16           1
#define INKLING_TYPE_Q4_0          2
#define INKLING_TYPE_Q5_0          6
#define INKLING_TYPE_Q5_1          7
#define INKLING_TYPE_Q8_0          8
#define INKLING_TYPE_Q4_K          12
#define INKLING_TYPE_Q5_K          13
#define INKLING_TYPE_Q6_K          14
#define INKLING_TYPE_IQ4_NL        20
#define INKLING_TYPE_IQ3_S         21
#define INKLING_TYPE_IQ4_XS        23
#define INKLING_TYPE_BF16          30
#define INKLING_TYPE_GGML_NVFP4    40
#define INKLING_TYPE_ABYSS_Q4_G32  102
#define INKLING_TYPE_ABYSS_Q5_G32  103
#define INKLING_TYPE_ABYSS_Q4_128Z6 104
#define INKLING_TYPE_ABYSS_Q5_128Z6 105
#define INKLING_TYPE_NVFP4         106
#define INKLING_TYPE_MXFP8         107

// ============================================================================
// Binary Block Structs for Abyss-Native (102..105) & Inkling-Native (106..107)
// ============================================================================

// ABYSS_Q4_G32 (102): 20 B / 32 elems (5.0 bpw, 4B aligned)
typedef struct {
    uint16_t d;
    uint16_t m;
    uint32_t qs[4];
} inkling_block_abyss_q4_g32_t;

// ABYSS_Q5_G32 (103): 24 B / 32 elems (6.0 bpw, 4B aligned)
typedef struct {
    uint16_t d;
    uint16_t m;
    uint32_t qh;
    uint32_t qs[4];
} inkling_block_abyss_q5_g32_t;

// ABYSS_Q4_128Z6 (104): 72 B / 128 elems (4.50 bpw, 8B aligned)
typedef struct {
    uint32_t meta0;
    uint32_t meta1;
    uint32_t qs[16];
} inkling_block_abyss_q4_128z6_t;

// ABYSS_Q5_128Z6 (105): 88 B / 128 elems (5.50 bpw, 8B aligned)
typedef struct {
    uint32_t meta0;
    uint32_t meta1;
    uint32_t qh[4];
    uint32_t qs[16];
} inkling_block_abyss_q5_128z6_t;

// NVFP4 (106): 72 B / 128 elems (4.50 bpw, 8B aligned)
// Verbatim zero-re-quantization copy of official Inkling-2-Mini L0..19 NVFP4:
//   - e4m3_scales[2]: 8 x uint8_t OCP FP8 E4M3FN scales (bias=7, max=448.0),
//                     byte g scales group g (elems g*16 .. g*16+15).
//   - qs[16]:         64 bytes = 128 x 4-bit E2M1 nibbles in verbatim HF order:
//                     byte b holds lo = (b & 0xF) -> elem 2*b, hi = (b >> 4) -> elem 2*b+1.
//                     E2M1 LUT: {0, .5, 1, 1.5, 2, 3, 4, 6, -0, -.5, -1, -1.5, -2, -3, -4, -6}.
//   - Per-expert outer scale (amax[e] / outer_scale_denominator) is passed via
//     `expert_scales_opt` (F32[n_experts], NULL => 1.0f).
//   - Exact value: w[i] = E2M1[nibble(i)] * E4M3FN[scale[i/16]] * outer_scale[e].
typedef struct {
    uint32_t e4m3_scales[2];
    uint32_t qs[16];
} inkling_block_nvfp4_t;

// MXFP8 (107): 132 B / 128 elems (8.25 bpw, 4B aligned)
// Verbatim zero-re-quantization copy of official Inkling-2-Mini L20..23 MXFP8:
//   - ue8m0_4: 4 x uint8_t UE8M0 exponent scales, byte g scales group g (elems g*32 .. g*32+31):
//              scale = ldexp(1.0f, int(byte_g) - 127) (byte==0 -> 2^-127 = 0x00400000; 255 invalid).
//   - fp8[32]: 128 x uint8_t OCP FP8 E4M3FN weights in contiguous linear order 0..127.
//   - Exact value: w[i] = E4M3FN[fp8[i]] * ldexp(1.0f, int(ue8m0[i/32]) - 127).
typedef struct {
    uint32_t ue8m0_4;
    uint32_t fp8[32];
} inkling_block_mxfp8_t;

// Activation Q8_1 block (40 B / 32 elems, 4B aligned) for hardware sudot4 on 102..105 & GGUF.
typedef struct {
    float  d;
    float  s;
    int8_t qs[32];
} inkling_block_q8_1_t;

// ============================================================================
// Host-Side Format & Workspace Size Helpers (pure calculations)
// ============================================================================
int    inkling_type_is_supported(int weight_type);
int    inkling_type_block_size(int weight_type);
size_t inkling_type_block_bytes(int weight_type);
size_t inkling_row_bytes(int weight_type, int K);
size_t inkling_q8_1_row_bytes(int K);

// Scratch workspace for inkling_lm_head_logits (argmax partial buffer).
size_t inkling_lm_head_workspace_bytes(int M, int V);

// Scratch workspace for inkling_moe_router_topk (router logits [M, n_experts]).
size_t inkling_moe_router_workspace_bytes(int M, int n_experts);

// Deterministic reduction scratch for inkling_moe_w2_accum ([M, top_k, N_out] FP32).
size_t inkling_moe_down_workspace_bytes(int M, int N_out, int top_k);

// ============================================================================
// 1. Utility: Activation Q8_1 Quantizer & Weight Dequantizer
// ============================================================================
int inkling_quantize_x_q8_1(
    const float* x_f32, // [M, K] FP32
    void* x_q8_1,       // [M, K/32] inkling_block_q8_1_t
    int M,
    int K,              // multiple of 32
    inkling_stream_t stream
);

int inkling_dequantize_weights_f32(
    const void* src,
    int weight_type,
    float tensor_scale, // 1.0f unless scaling NVFP4
    float* dst_f32,     // [N, K] FP32
    int N,
    int K,
    inkling_stream_t stream
);

// ============================================================================
// 2. Multi-Quant General Dense GEMM:
//    out[M, N] = (add_residual ? out : 0) + x[M, K] @ W[N, K]^T
// ============================================================================
// Supports ALL 19 formats: F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0,
// Q4_K, Q5_K, Q6_K, IQ4_NL, IQ3_S, IQ4_XS, ABYSS_102..105, NVFP4(106), MXFP8(107).
//   - M <= 8: high-BW coalesced decode GEMV (fdot2 for NVFP4/MXFP8, sudot4 for 102..105, Wave32 for GGUF).
//   - M > 8:  single-buffered LDS (<=24 KiB) 64x64 / 128x128 FP16 WMMA prefill GEMM (FP32 tiled for F32).
int inkling_gemm_f32(
    const void* w,
    int weight_type,
    const float* x,       // [M, K] FP32
    float* out,           // [M, N] FP32
    int M,
    int N,
    int K,
    int add_residual,     // 0: overwrite, 1: accumulate
    inkling_stream_t stream
);

// Same GEMM with optional outer scalar multiplier (e.g. NVFP4 single-matrix tensor_scale).
int inkling_gemm_f32_scaled(
    const void* w,
    int weight_type,
    float tensor_scale,
    const float* x,
    float* out,
    int M,
    int N,
    int K,
    int add_residual,
    inkling_stream_t stream
);

// Pre-quantized Q8_1 activation GEMM (M <= 8 fast path for 102..105, Q8_0, Q4_0, Q5_0, Q5_1, Q4_K, Q5_K, IQ4_NL, IQ4_XS).
int inkling_gemm_q8_1(
    const void* w,
    int weight_type,
    const void* x_q8_1,   // [M, K/32] inkling_block_q8_1_t
    float* out,           // [M, N] FP32
    int M,
    int N,
    int K,
    int add_residual,
    inkling_stream_t stream
);

// ============================================================================
// 3. LM-Head Logits + 30.0 * tanh(x / 30.0) Softcapping + Zero-Write Argmax
// ============================================================================
// Computes logits over [0..V) (pass V = unpadded_vocab_size = 200058 to drop padded rows).
//   - If logit_softcap > 0.0f: applies logit = logit_softcap * tanhf(logit / logit_softcap).
//   - When out_logits_opt == NULL and M <= 8: persistent 160-WG zero-DRAM-write argmax.
//   - workspace required iff out_argmax_ids_opt != NULL (>= inkling_lm_head_workspace_bytes(M, V)).
int inkling_lm_head_logits(
    const void* w_output,         // [>= V, K] in weight_type
    int weight_type,
    const float* x,               // [M, K] FP32
    float logit_softcap,          // 30.0f for Inkling-2-Mini (<= 0.0f disables)
    float* out_logits_opt,        // optional [M, V] FP32
    uint32_t* out_argmax_ids_opt, // optional [M] uint32_t
    float* out_argmax_vals_opt,   // optional [M] FP32
    void* workspace,              // required if out_argmax_ids_opt != NULL
    int M,
    int V,
    int K,
    inkling_stream_t stream
);

// ============================================================================
// 4. 128xTop-8 Sigmoid MoE Router, CSR Schedule & Fused SITU MoE GEMMs
// ============================================================================

// Exact Inkling-2-Mini Sigmoid Router (F32 logits, bias-aided selection, unbiased norm + route_scale):
//   1. logits[t, e] = dot_f32(gate_inp[e], x[t])
//   2. probs[t, e]  = sigmoid(logits[t, e])
//   3. score[t, e]  = probs[t, e] + (exp_probs_b_opt ? exp_probs_b_opt[e] : 0.0f)
//   4. Select top_k experts by score (tie-break: smaller expert ID).
//   5. weights[t, k] = probs[t, id] (unbiased!)
//   6. If norm_topk_prob: weights[t, k] /= (sum_j weights[t, j] + 1e-20f)
//   7. If route_scale != 0 && route_scale != 1: weights[t, k] *= route_scale (8.0f)
//   8. Builds compact CSR unique-expert schedule on GPU (zero D2H sync!).
//   - For M == 1: fused 1-launch kernel computes logits + top-k + CSR schedule directly!
int inkling_moe_router_topk(
    const float* x,                // [M, K] FP32
    const void* gate_inp,          // [n_experts, K] in gate_type (F32/F16/BF16/quant)
    int gate_type,
    const float* exp_probs_b_opt,  // optional [n_experts] F32 selection bias
    int32_t* out_expert_ids,       // [M, top_k] int32_t
    float* out_expert_weights,     // [M, top_k] FP32
    int32_t* out_unique_experts,   // [n_experts] int32_t
    int32_t* out_offsets,          // [n_experts + 1] int32_t
    int32_t* out_pair_tokens,      // [M * top_k] int32_t
    int32_t* out_pair_slots,       // [M * top_k] int32_t
    int32_t* out_n_unique,         // [1] int32_t device scalar
    void* workspace,               // >= inkling_moe_router_workspace_bytes(M, n_experts)
    int M,
    int K,
    int n_experts,                 // 128
    int top_k,                     // 8
    int norm_topk_prob,            // 1
    float route_scale,             // 8.0f
    inkling_stream_t stream
);

// Fused Merged w13 ([n_experts, 2 * N_ff, K] split-half: rows [0..N_ff) = gate, [N_ff..2*N_ff) = up)
// + SITU activation:
//   g = (w13[e, r] . x[t]) * scale_e
//   u = (w13[e, N_ff + r] . x[t]) * scale_e
//   h_out[t * top_k + slot, r] = (situ_beta * tanh(g / situ_beta) * sigmoid(g))
//                              * (situ_linear_beta > 0 ? situ_linear_beta * tanh(u / situ_linear_beta) : u)
// Supports ALL 19 weight formats (NVFP4 106, MXFP8 107, ABYSS 102..105, GGUF 0..30)!
//   - expert_scales_opt: optional F32[n_experts] per-expert outer scale for NVFP4 (NULL => 1.0f).
//   - M <= 8: ultra-fast coalesced decode kernel (quarter-wave fdot2 for NVFP4/MXFP8, sudot4 for 102..105).
//   - M > 8:  64x64 8-wave FP16 WMMA prefill kernel.
int inkling_moe_w13_situ(
    const void* w13_exps,           // [n_experts, 2 * N_ff, K] in w13_type (split-half gate then up)
    int w13_type,
    const float* expert_scales_opt, // optional [n_experts] F32 (for NVFP4 amax/denom; NULL => 1.0f)
    const float* x,                 // [M, K] FP32
    const int32_t* unique_experts,  // [n_experts]
    const int32_t* offsets,         // [n_experts + 1]
    const int32_t* pair_tokens,     // [M * top_k]
    const int32_t* pair_slots,      // [M * top_k]
    const int32_t* n_unique,        // [1] device scalar
    float* h_out,                   // [M * top_k, N_ff] FP32
    int M,
    int N_ff,                       // 1152
    int K,                          // 2304
    int n_experts,                  // 128
    int top_k,                      // 8
    float situ_beta,                // 4.0f
    float situ_linear_beta,         // 25.0f
    inkling_stream_t stream
);

// Deterministic (ZERO atomicAdd!) Grouped Coalesced MoE Down Projection + Weighted Sum:
//   out[t, d] = sum_{slot=0..top_k-1} expert_weights[t, slot] * ((w2[e, d] . h_in[t*top_k + slot]) * scale_e)
//   - workspace: REQUIRED device scratch >= inkling_moe_down_workspace_bytes(M, N_out, top_k)
//     for 100% bit-exact deterministic fixed-order reduction (zero FP32 atomicAdd!).
//   - expert_scales_opt: optional F32[n_experts] per-expert outer scale for NVFP4 (NULL => 1.0f).
//   - Supports ALL 19 weight formats (NVFP4 106, MXFP8 107, ABYSS 102..105, GGUF 0..30)!
int inkling_moe_w2_accum(
    const void* w2_exps,            // [n_experts, N_out, N_ff] in w2_type
    int w2_type,
    const float* expert_scales_opt, // optional [n_experts] F32 (for NVFP4 amax/denom; NULL => 1.0f)
    const float* h_in,              // [M * top_k, N_ff] FP32
    const float* expert_weights,    // [M, top_k] FP32
    const int32_t* unique_experts,  // [n_experts]
    const int32_t* offsets,         // [n_experts + 1]
    const int32_t* pair_tokens,     // [M * top_k]
    const int32_t* pair_slots,      // [M * top_k]
    const int32_t* n_unique,        // [1] device scalar
    float* out,                     // [M, N_out] FP32 (overwritten)
    void* workspace,                // REQUIRED [M, top_k, N_out] FP32 deterministic scratch
    int M,
    int N_out,                      // 2304
    int N_ff,                       // 1152
    int n_experts,                  // 128
    int top_k,                      // 8
    inkling_stream_t stream
);

#ifdef __cplusplus
}
#endif
