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
// Abyss-Native gfx1151 Hardware-Packed Quant Format IDs & Binary Layouts
// ============================================================================
// Designed specifically for RDNA 3.5 (gfx1151) Wave32 v_dot4_i32_iu8 (sudot4)
// + aligned coalesced loads with ZERO cross-byte bitfield unpacking:
//
//   1. ABYSS_Q4_G32 (ID 102): 32-element asymmetric group, 20 bytes/block (5.0 bpw)
//      (Retained for K % 128 != 0 tensors such as K=320 hc_*_up / output_hc_up.)
//        w[i] = fp16(d) * q[i] + fp16(m), q[i] in [0..15]
//        qs[j] byte b (j=0..3, b=0..3):
//          lo nibble = q[4*j + b]       (elems 0..15,  sudot4 via & 0x0F0F0F0F)
//          hi nibble = q[16 + 4*j + b]  (elems 16..31, sudot4 via (>>4) & 0x0F0F0F0F)
//
//   2. ABYSS_Q5_G32 (ID 103): 32-element asymmetric group, 24 bytes/block (6.0 bpw)
//        w[i] = fp16(d) * q[i] + fp16(m), q[i] in [0..31]
//        qs[j]: identical 4-bit low-nibble layout to ABYSS_Q4_G32
//        qh:    32 pre-swizzled 5th bits such that for lane j = 0..3, byte b = 0..3:
//                 bit (8*b + j)     = (q[4*j + b] >> 4) & 1       ((qh << (4-j)) & 0x10101010)
//                 bit (8*b + 4 + j) = (q[16 + 4*j + b] >> 4) & 1  ((qh >> j)     & 0x10101010)
//
//   3. ABYSS_Q4_128Z6 (ID 104): 128-element superblock (4 x 32-elem affine sub-blocks),
//      72 bytes/block = EXACT 4.50 bpw, 8-BYTE ALIGNED! Divides K=640, 2560, 6144, 10240.
//        meta0 (uint32): bits[23:0]  = 4 x 6-bit unsigned dq[0..3] (sb s at bits [6*s+5 : 6*s], 0..63)
//                        bits[31:24] = d_sup_fp16[7:0]   (low byte of IEEE-754 FP16 super-scale)
//        meta1 (uint32): bits[23:0]  = 4 x 6-bit unsigned zq[0..3] (sb s at bits [6*s+5 : 6*s], 0..63)
//                        bits[31:24] = d_sup_fp16[15:8]  (high byte of IEEE-754 FP16 super-scale)
//        qs[16] (uint32): 4 sub-blocks x 4 uint32; sub-block sb uses qs[sb*4 + 0..3]
//                         with IDENTICAL lane-paired nibble layout to ABYSS_Q4_G32!
//        Dequant for sub-block sb in {0..3} (elems 32*sb .. 32*sb+31):
//          d_sup = fp16_to_f32((meta0 >> 24) | ((meta1 >> 16) & 0xFF00))
//          d     = d_sup * float((meta0 >> (6*sb)) & 0x3F)
//          m     = -d * (float((meta1 >> (6*sb)) & 0x3F) * 0.25f)   // -m/d in [0.00..15.75]
//          w[i]  = d * float(q[i]) + m,  q[i] in [0..15]
//
//   4. ABYSS_Q5_128Z6 (ID 105): 128-element superblock (4 x 32-elem affine sub-blocks),
//      88 bytes/block = EXACT 5.50 bpw, 8-BYTE ALIGNED! Divides K=640, 2560, 6144, 10240.
//        meta0, meta1: identical packing to ABYSS_Q4_128Z6, with zq step = 0.5f:
//          d     = d_sup * float((meta0 >> (6*sb)) & 0x3F)
//          m     = -d * (float((meta1 >> (6*sb)) & 0x3F) * 0.5f)    // -m/d in [0.0..31.5]
//        qh[4] (uint32): 4 sub-blocks x 32 pre-swizzled 5th bits (IDENTICAL bit-swizzle to ABYSS_Q5_G32!)
//        qs[16] (uint32): 4 sub-blocks x 4 uint32 (IDENTICAL nibble layout to ABYSS_Q4_G32!)
//        w[i]  = d * float(q[i]) + m,  q[i] in [0..31]
//
//   Exact MSE + Closed-Form LS Scale-Refitting Quantization Spec (for 104/105 CPU/GPU parity):
//     For each 128-elem block (4 sub-blocks sb = 0..3 of 32 weights x[0..31]):
//       nlev = (Q4 ? 15.0f : 31.0f), zdiv = (Q4 ? 4.0f : 2.0f)
//       Step 1 (per sub-block sb):
//         xmin = min(x), xmax = max(x), mid = 0.5*(xmin+xmax), half = 0.5*(xmax-xmin)
//         For shrink in {1.00f, 0.92f, 0.84f, 0.76f}:
//           lo = mid - half*shrink, hi = mid + half*shrink, d0 = (hi - lo)/nlev
//           q  = clamp(rint((x - lo) * (d0 > 0 ? 1/d0 : 0)), 0, nlev)
//           qm = mean(q), xm = mean(x), dq = q - qm, den = sum(dq*dq)
//           d_ls = (den > 1e-12f) ? max(sum(dq*(x - xm))/den, 0.0f) : 0.0f
//           m_ls = min(xm - d_ls*qm, 0.0f)
//           err  = sum((q*d_ls + m_ls - x)^2); keep (d_sub[sb], m_sub[sb]) minimizing err
//       Step 2 (across sb = 0..3):
//         d_sup_h = f32_to_fp16_rne(max(d_sub[0..3]) / 63.0f), d_sup = fp16_to_f32(d_sup_h)
//         dq[sb]  = clamp(rint(d_sup > 0 ? d_sub[sb] / d_sup : 0), 0, 63)
//         d_q     = d_sup * float(dq[sb])
//         zq[sb]  = clamp(rint(d_q > 0 ? (-m_sub[sb] / d_q) * zdiv : 0), 0, 63)
//         m_q     = -d_q * (float(zq[sb]) / zdiv)
//         q_final = clamp(rint((x - m_q) * (d_q > 0 ? 1/d_q : 0)), 0, nlev)
//       Pack meta0, meta1, (qh[sb] for Q5), qs[sb*4 + 0..3].
//
#define QWEN4_TYPE_ABYSS_Q4_G32    102
#define QWEN4_TYPE_ABYSS_Q5_G32    103
#define QWEN4_TYPE_ABYSS_Q4_128Z6  104
#define QWEN4_TYPE_ABYSS_Q5_128Z6  105

typedef struct {
    uint16_t d;
    uint16_t m;
    uint32_t qs[4];
} qwen4_block_abyss_q4_g32_t; // 20 bytes / 32 elems (5.0 bpw, 4-byte aligned)

typedef struct {
    uint16_t d;
    uint16_t m;
    uint32_t qh;
    uint32_t qs[4];
} qwen4_block_abyss_q5_g32_t; // 24 bytes / 32 elems (6.0 bpw, 4-byte aligned)

typedef struct {
    uint32_t meta0;
    uint32_t meta1;
    uint32_t qs[16];
} qwen4_block_abyss_q4_128z6_t; // 72 bytes / 128 elems (4.50 bpw, 8-byte aligned)

typedef struct {
    uint32_t meta0;
    uint32_t meta1;
    uint32_t qh[4];
    uint32_t qs[16];
} qwen4_block_abyss_q5_128z6_t; // 88 bytes / 128 elems (5.50 bpw, 8-byte aligned)

typedef struct {
    float  d;      // max(|x|) / 127.0f
    float  s;      // exact matched d * sum(qs[0..31]) for zero-bias m*s offset
    int8_t qs[32]; // round(x[i] / d) in [-127..127]
} qwen4_block_q8_1_t; // 40 bytes / 32 elems (4-byte aligned)

// ============================================================================
// Host-Side Format & Workspace Size Helpers
// ============================================================================
int    qwen4_native_type_is_supported(int weight_type);
int    qwen4_native_type_block_size(int weight_type);
size_t qwen4_native_type_block_bytes(int weight_type);
size_t qwen4_native_row_bytes(int weight_type, int K);
size_t qwen4_native_q8_1_row_bytes(int K);
size_t qwen4_native_lm_head_workspace_bytes(int M, int V);
size_t qwen4_native_moe_down_workspace_bytes(int M, int N_out, int top_k);
size_t qwen4_native_moe_h_q8_1_bytes(int M, int N_ff, int top_k);

// ============================================================================
// 1. GPU Weight Quantize / Dequantize & Q8_1 Activation Quantizer
// ============================================================================
int qwen4_native_quantize_weights_f32(
    const float* src_f32, // [N, K] FP32
    void* dst_native,     // [N, K/bs] ABYSS_Q4_G32(102)/Q5_G32(103)/Q4_128Z6(104)/Q5_128Z6(105)
    int weight_type,      // 102, 103, 104, 105
    int N,
    int K,                // multiple of block_size (32 for 102/103, 128 for 104/105)
    qwen4_stream_t stream
);

int qwen4_native_dequantize_weights_f32(
    const void* src_native,
    int weight_type,      // 102, 103, 104, 105
    float* dst_f32,       // [N, K] FP32
    int N,
    int K,
    qwen4_stream_t stream
);

int qwen4_native_quantize_x_q8_1(
    const float* x_f32, // [M, K] FP32
    void* x_q8_1,       // [M, K/32] qwen4_block_q8_1_t
    int M,
    int K,              // multiple of 32
    qwen4_stream_t stream
);

// ============================================================================
// 2. High-BW Dense GEMM: out[M, N] = (add_res ? out : 0) + x[M, K] @ W[N, K]^T
// ============================================================================
//   - Supports 102, 103, 104, 105!
//   - M <= 8: zero-LDS M=1 / cooperative-LDS sudot4 M=2..8 (0 workspace!)
//   - M > 8:  tiled FP16 WMMA prefill GEMM (64x64)
int qwen4_native_gemm_f32(
    const void* w,
    int weight_type,      // 102, 103, 104, 105
    const float* x,       // [M, K] FP32
    float* out,           // [M, N] FP32
    int M,
    int N,
    int K,                // multiple of block_size
    int add_residual,     // 0: overwrite, 1: accumulate
    qwen4_stream_t stream
);

// Same GEMM taking pre-quantized Q8_1 activations (for M <= 8 multi-matrix reuse!).
int qwen4_native_gemm_q8_1(
    const void* w,
    int weight_type,      // 102, 103, 104, 105
    const void* x_q8_1,   // [M, K/32] qwen4_block_q8_1_t
    float* out,           // [M, N] FP32
    int M,                // 1..8 (chunks automatically if M > 8)
    int N,
    int K,                // multiple of block_size
    int add_residual,
    qwen4_stream_t stream
);

// Top Fusion #2b: Fused Shared-Expert Gate+Up+SwiGLU -> h_q8_1 (and optional FP32 h_out)!
// Computes silu(w_gate @ x_q8_1) * (w_up @ x_q8_1) in ONE kernel launch across 102/103/104/105!
int qwen4_native_shexp_gate_up_swiglu_q8_1(
    const void* w_gate,
    int gate_type,        // 102, 103, 104, 105 (must match up_type)
    const void* w_up,
    int up_type,
    const void* x_q8_1,   // [M, K/32] qwen4_block_q8_1_t
    void* h_q8_1_out,     // optional [M, N_ff/32] qwen4_block_q8_1_t
    float* h_f32_out_opt, // optional [M, N_ff] FP32 (at least one of h_q8_1_out / h_f32_out_opt non-NULL)
    int M,                // 1..8 (chunks automatically if M > 8)
    int N_ff,             // multiple of 32 (e.g. 640 or 2560)
    int K,                // multiple of block_size (e.g. 2560)
    qwen4_stream_t stream
);

// ============================================================================
// 3. LM-Head Logits + Fused Zero-Write Persistent sudot4 Argmax
// ============================================================================
int qwen4_native_lm_head_logits(
    const void* w_output,
    int weight_type,              // 102, 103, 104, 105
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
// 4. 512xTop-10 Grouped Coalesced MoE (sudot4, consumes qwen4_moe_router_topk CSR)
// ============================================================================
int qwen4_native_moe_gate_up_swiglu(
    const void* w_gate_exps,
    int gate_type,                  // 102, 103, 104, 105
    const void* w_up_exps,
    int up_type,                    // 102, 103, 104, 105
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

int qwen4_native_moe_down_accum(
    const void* w_down_exps,
    int down_type,                  // 102, 103, 104, 105
    const float* h_in,              // [M * top_k, N_ff] FP32
    const float* expert_weights,    // [M, top_k] FP32
    const int32_t* unique_experts,  // [n_experts]
    const int32_t* offsets,         // [n_experts + 1]
    const int32_t* pair_tokens,     // [M * top_k]
    const int32_t* pair_slots,      // [M * top_k]
    const int32_t* n_unique,        // [1] device scalar
    const float* x_opt,             // optional [M, N_out] FP32
    const void* w_shexp_gate_opt,   // optional [N_out] in F32(0)/F16(1)/BF16(30)
    int shexp_gate_type,
    const float* shexp_out_opt,     // optional [M, N_out] FP32
    float* out,                     // [M, N_out] FP32
    void* workspace_opt,            // optional deterministic [M, top_k, N_out] scratch
    int M,
    int N_out,                      // 2560
    int N_ff,                       // 640
    int n_experts,                  // 512
    int top_k,                      // 10
    qwen4_stream_t stream
);

// Pre-quantized Q8_1 MoE Gate+Up+SwiGLU -> FP32 h_out (102/103/104/105)
int qwen4_native_moe_gate_up_swiglu_q8_1(
    const void* w_gate_exps,
    int gate_type,
    const void* w_up_exps,
    int up_type,
    const void* x_q8_1,             // [M, K/32] qwen4_block_q8_1_t
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    float* h_out,                   // [M * top_k, N_ff] FP32
    int M,
    int N_ff,
    int K,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
);

// Top Fusion #1A: Fused MoE Gate+Up+SwiGLU -> direct h_q8_1 output (226-230 GB/s M=1, 173-182 GB/s M=8!)
// 1 WG = 32 contiguous N_ff rows = exact 1 Q8_1 block quantized in-kernel (0 FP32 h traffic!).
// Supports x_is_q8_1 != 0 (x_any = qwen4_block_q8_1_t*) or x_is_q8_1 == 0 (x_any = float*).
int qwen4_native_moe_gate_up_swiglu_to_q8_1(
    const void* w_gate_exps,
    int gate_type,                  // 102, 103, 104, 105 (must match up_type)
    const void* w_up_exps,
    int up_type,
    const void* x_any,              // [M, K/32] qwen4_block_q8_1_t (x_is_q8_1!=0) or [M, K] FP32
    int x_is_q8_1,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    void* h_q8_1_out,               // [M * top_k, N_ff/32] qwen4_block_q8_1_t
    int M,
    int N_ff,                       // multiple of 32 (640)
    int K,                          // multiple of block_size (2560)
    int n_experts,                  // 512
    int top_k,                      // 10
    qwen4_stream_t stream
);

// Top Fusion #1B: 16-Lane Half-Wave sudot4 MoE Down Projection consuming h_q8_1!
// 16 lanes = 128 weights/step (N_ff=640 -> exact 5 full steps, 100% lane utilization!).
// Direct atomicAdd when workspace_opt == NULL (fastest!), deterministic multi-WG reduce when != NULL.
int qwen4_native_moe_down_accum_q8_1(
    const void* w_down_exps,
    int down_type,                  // 102, 103, 104, 105
    const void* h_q8_1_in,          // [M * top_k, N_ff/32] qwen4_block_q8_1_t
    const float* expert_weights,    // [M, top_k] FP32
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    const float* x_opt,             // optional [M, N_out] FP32
    const void* w_shexp_gate_opt,   // optional [N_out] in F32(0)/F16(1)/BF16(30)
    int shexp_gate_type,
    const float* shexp_out_opt,     // optional [M, N_out] FP32
    float* out,                     // [M, N_out] FP32
    void* workspace_opt,            // optional deterministic [M, top_k, N_out] scratch (NULL -> direct atomicAdd)
    int M,
    int N_out,                      // 2560
    int N_ff,                       // 640 (multiple of block_size)
    int n_experts,                  // 512
    int top_k,                      // 10
    qwen4_stream_t stream
);

#ifdef __cplusplus
}
#endif
