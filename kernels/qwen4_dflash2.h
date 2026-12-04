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

// ============================================================================
// RadixArk/Qwen4-35B-A3B-Dflash2 Architectural Constants (Empirically Verified)
// ============================================================================
#define QWEN4M_DFLASH_LAYERS           5
#define QWEN4M_DFLASH_HIDDEN           2048
#define QWEN4M_DFLASH_INTER            6144
#define QWEN4M_DFLASH_Q_HEADS          16
#define QWEN4M_DFLASH_KV_HEADS         2
#define QWEN4M_DFLASH_GQA_RATIO        8      // 16Q / 2KV
#define QWEN4M_DFLASH_HEAD_DIM         128
#define QWEN4M_DFLASH_Q_DIM            2048   // 16 * 128
#define QWEN4M_DFLASH_KV_DIM           256    // 2 * 128
#define QWEN4M_DFLASH_BLOCK_SIZE       8
#define QWEN4M_DFLASH_DRAFT_POS        7      // block_size - 1
#define QWEN4M_DFLASH_SWA_WINDOW       2048
#define QWEN4M_DFLASH_CONV_KERNEL      2
#define QWEN4M_DFLASH_CONV_GROUP       16
#define QWEN4M_DFLASH_CONV_GROUPS      128    // 2048 / 16
#define QWEN4M_DFLASH_CONV_PROJ_DIM    512    // 2 sides x 2 taps x 128 groups
#define QWEN4M_DFLASH_SEL_RANK         256
#define QWEN4M_DFLASH_SEL_TOPK         16
#define QWEN4M_DFLASH_TARGET_TAPS      5      // POST target layers [19, 23, 27, 31, 35]
#define QWEN4M_DFLASH_FC_IN_DIM        10240  // 5 * 2048
#define QWEN4M_DFLASH_VOCAB_SIZE       248320
#define QWEN4M_DFLASH_MASK_TOKEN_ID    248077
#define QWEN4M_DFLASH_ROPE_THETA       10000000.0f // 1e7 full-128 NeoX RoPE (CRITICAL!)
#define QWEN4M_DFLASH_RMS_EPS          1e-6f
#define QWEN4M_DFLASH_MAX_SPLITS       32

// ============================================================================
// Device Metadata Header for Single-Replay HIP Graph Noise Block Execution
// ============================================================================
// 16-byte device-side header updated via 1 tiny 16 B H2D async memcpy per round:
//   [base_pos, swa_len, ring_write_pos, anchor_token]
// Allows capturing the entire 5-layer M=8 noise block + borrowed LM head top-16 +
// rank-256 selector transitions into ONE replayable HIP Graph per (slot, n_splits)!
typedef struct {
    int32_t  base_pos;       // RoPE position for noise token 0
    int32_t  swa_len;        // Number of valid context tokens currently in SWA ring (0..2048)
    int32_t  ring_write_pos; // Total tokens written to circular ring (oldest slot = (ring_write_pos - swa_len) & (ring_cap - 1))
    uint32_t anchor_token;   // Anchor token ID for noise row 0 and selector d=0 predecessor
} qwen4m_dflash_graph_meta_t;

// ============================================================================
// Host-Side Buffer & Workspace Size Helpers (pure calculations)
// ============================================================================

// Byte stride of one row of K elements in unified q8_1_group format
// (144 B / 128 elems, alignas(16), exact match to qwen38_gemm.h & qwen4_q8_moe.h).
size_t qwen4m_dflash_q8_1_group_row_bytes(int K);

// Split-K scratch workspace bytes for qwen4m_dflash_swa_attn[_graph].
size_t qwen4m_dflash_swa_workspace_bytes(int max_m, int n_head, int head_dim);

// Scratch workspace bytes for qwen4m_dflash_lm_head_top16 (partials + optional Q8_1 scratch).
size_t qwen4m_dflash_lm_head_top16_workspace_bytes(int M, int V, int K);

// ============================================================================
// 1. Target Feature Capture (4-Stream HC Mean) & GPU Compaction
// ============================================================================

// Reduces 4-stream HC [M, hc, hidden_dim] via mean(dim=-2) (float4 coalesced)
// directly into features [M, n_capture_layers * hidden_dim] at slot feat_slot (0..4):
//   features[(m * n_capture_layers + feat_slot) * hidden_dim + d]
//     = (1 / hc) * sum_{c=0..hc-1} res_hc[(m * hc + c) * hidden_dim + d]
// 100% HIP-graph safe!
int qwen4m_dflash_capture_hc_mean(
    const float* res_hc,  // [M, hc, hidden_dim] FP32 (e.g. [M, 4, 2048])
    float* features,      // [M, n_capture_layers * hidden_dim] FP32 (e.g. [M, 10240])
    int M,
    int hc,               // 4
    int hidden_dim,       // 2048
    int n_capture_layers, // 5
    int feat_slot,        // 0..4
    qwen4m_stream_t stream
);

// Compacts accepted rows features[accepted_nodes[k], :] -> inject_features[k, :] on GPU.
int qwen4m_dflash_compact_features(
    const float* features,         // [M, feat_dim] FP32
    const int32_t* accepted_nodes, // [L] device array
    float* inject_features,        // [L, feat_dim] FP32
    int L,                         // 1..32
    int feat_dim,                  // 10240
    qwen4m_stream_t stream
);

// ============================================================================
// 2. Context Injection (M = 1..2048 Prefill Chunks & 1..8 Accepted Commits)
// ============================================================================

// Projects captured target features [M, fc_in_dim] @ w_fc^T [hidden_size, fc_in_dim]
// -> raw-w RMSNorm(hidden_norm_w, eps) -> h_ctx_out [M, hidden_size] FP32
// (and optional unified q8_1_group h_ctx_q8_1_out_opt for fast per-layer K/V proj!).
//   - Supports Q8_0 (8), ABYSS_Q5_128Z6 (105), ABYSS_Q4_128Z6 (104), ABYSS_Q5_G32 (103),
//     ABYSS_Q4_G32 (102), BF16 (30), F16 (1), F32 (0).
//   - tmp_x_q8_1_opt: scratch buffer of size M * qwen4m_dflash_q8_1_group_row_bytes(fc_in_dim),
//     required when fc_type is Q8_0 or 102..105 (uses INT8 WMMA for M > 16, sudot4 for M <= 16).
int qwen4m_dflash_fc_norm(
    const void* w_fc,           // [hidden_size, fc_in_dim] in fc_type
    int fc_type,                // QWEN4_TYPE_*
    const float* hidden_norm_w, // [hidden_size] FP32 (raw w, NO 1+w!)
    const float* features,      // [M, fc_in_dim] FP32
    void* tmp_x_q8_1_opt,       // optional [M, fc_in_dim/128] q8_1_group scratch
    float* h_ctx_out,           // [M, hidden_size] FP32
    void* h_ctx_q8_1_out_opt,   // optional [M, hidden_size/128] q8_1_group
    int M,                      // 1..2048
    int hidden_size,            // 2048
    int fc_in_dim,              // 10240
    float eps,                  // 1e-6f
    qwen4m_stream_t stream
);

// Per-head k_norm [128] (raw w) + full-128 NeoX RoPE (theta=1e7 FP64 inv_freq, pos=inject_pos+t)
// + circular SWA ring write (2048 slots, 2 x 128 F16 or F32).
// If M > ring_cap, automatically keeps only the trailing ring_cap tokens.
int qwen4m_dflash_k_norm_rope_and_store_swa(
    const float* k_in,      // [M, 2, 128] FP32
    const float* v_in,      // [M, 2, 128] FP32
    const float* k_norm_w,  // [128] FP32 (raw w, NO 1+w!)
    const int32_t* pos_opt, // optional [M] device positions; NULL -> inject_pos + t
    void* k_ring,           // [ring_cap, 2, 128] F16 (kv_is_f16=1) or F32 (kv_is_f16=0)
    void* v_ring,           // [ring_cap, 2, 128] F16 (kv_is_f16=1) or F32 (kv_is_f16=0)
    int kv_is_f16,          // 1 = F16 ring (10 MiB/slot across 5L), 0 = F32 ring
    int M,                  // 1..2048
    int inject_pos,         // RoPE start position
    int ring_write_pos,     // total tokens previously written into circular ring
    int ring_cap,           // 2048
    float rope_theta,       // 10000000.0f (1e7)
    float eps,              // 1e-6f
    qwen4m_stream_t stream
);

// ============================================================================
// 3. Noise Block Embedding, Quantizer, RMSNorm, Dynamic Conv2 & Elementwise
// ============================================================================

// Gathers [anchor_token, mask_token_id x (block_size-1)] directly from borrowed GPU-resident
// target token_embd.weight [vocab_size, hidden_size] -> out [block_size, hidden_size] FP32.
// Raw embedding lookup (NO token_embd_norm).
// Supports Q8_0 (8), BF16 (30), F16 (1), F32 (0), ABYSS_Q5_128Z6 (105), ABYSS_Q4_128Z6 (104),
// ABYSS_Q5_G32 (103), ABYSS_Q4_G32 (102), Q4_0 (2), IQ4_NL (20), Q4_K (12), Q5_K (13), Q6_K (14).
int qwen4m_dflash_embed_noise_block(
    const void* tok_embd,
    int embd_type,
    uint32_t anchor_token,
    uint32_t mask_token_id, // 248077
    float* out,             // [block_size, hidden_size] FP32
    int block_size,         // 8
    int hidden_size,        // 2048
    int vocab_size,         // 248320
    qwen4m_stream_t stream
);

// HIP-Graph-safe variant reading anchor_token from d_meta->anchor_token on GPU.
int qwen4m_dflash_embed_noise_block_graph(
    const void* tok_embd,
    int embd_type,
    const qwen4m_dflash_graph_meta_t* d_meta,
    uint32_t mask_token_id, // 248077
    float* out,             // [block_size, hidden_size] FP32
    int block_size,         // 8
    int hidden_size,        // 2048
    int vocab_size,         // 248320
    qwen4m_stream_t stream
);

// Quantizes FP32 [M, K] -> unified q8_1_group [M, (K+127)/128] (K multiple of 32).
int qwen4m_dflash_quantize_q8_1(
    const float* x,
    void* out_q8_1,
    int M,
    int K,
    qwen4m_stream_t stream
);

// Row-wise raw-w RMSNorm (NO 1+w): out[m, d] = x[m, d] * rsqrt(mean(x[m]^2) + eps) * w[d].
// Emits out_f32_opt (may alias x) AND/OR fused unified q8_1_group out_q8_1_opt in 1 pass!
// At least one of out_f32_opt or out_q8_1_opt must be non-NULL.
int qwen4m_dflash_rmsnorm(
    const float* x,       // [M, hidden_size] FP32
    const float* w,       // [hidden_size] FP32 (raw w)
    float* out_f32_opt,   // optional [M, hidden_size] FP32 (may alias x)
    void* out_q8_1_opt,   // optional [M, (hidden_size+127)/128] q8_1_group
    int M,
    int hidden_size,      // 2048
    float eps,            // 1e-6f
    qwen4m_stream_t stream
);

// DFlash2 Dynamic Grouped Causal Conv2 (k=2, group_size=16, n_groups=128, D=2048, block=8):
//   w_0 = base[side, 0, c] + dynamic[t, side, 0, c / group_size]
//   w_1 = base[side, 1, c] + dynamic[t, side, 1, c / group_size]
//   y[t, c] = w_0 * x[t, c] + ((t % block_size) > 0 ? w_1 * x[t - 1, c] : 0)
//           + (residual_opt != NULL ? residual_opt[t, c] : 0)
//   - side == 0 (pre): pass residual_opt=NULL and emit out_f32_opt and/or fused out_q8_1_opt!
//   - side == 1 (post): pass residual_opt=res, out_f32_opt=res (in-place residual add!).
//   - out_f32_opt must NOT alias x. At least one of out_f32_opt or out_q8_1_opt must be non-NULL.
int qwen4m_dflash_conv2(
    const float* x,            // [n_tokens, hidden_size] FP32
    const float* dynamic,      // [n_tokens, 2, 2, hidden_size / group_size] FP32 ([8, 512])
    const float* base,         // [2, 2, hidden_size] FP32 ([2, 2, 2048])
    const float* residual_opt, // optional [n_tokens, hidden_size] FP32 (may alias out_f32_opt)
    float* out_f32_opt,        // optional [n_tokens, hidden_size] FP32 (must NOT alias x)
    void* out_q8_1_opt,        // optional [n_tokens, (hidden_size+127)/128] q8_1_group
    int hidden_size,           // 2048
    int group_size,            // 16
    int block_size,            // 8
    int n_tokens,              // 8
    int side,                  // 0 (pre) or 1 (post)
    qwen4m_stream_t stream
);

// In-place residual add: dst[i] += src[i].
int qwen4m_dflash_add_inplace(
    float* dst,
    const float* src,
    int n_elems,
    qwen4m_stream_t stream
);

// ============================================================================
// 4. Peak-BW M<=8 & Prefill GEMMs (Q8_0, ABYSS_Q5_128Z6, ABYSS_Q4_128Z6, BF16)
// ============================================================================

// General dense GEMM: out[M, N] = (add_residual ? out : 0) + x[M, K] @ w[N, K]^T.
//   - Q8_0 (8): high-BW sudot4 (M <= 16, unified q8_1_group) + INT8 WMMA prefill (M > 16).
//   - ABYSS_Q5_128Z6 (105), ABYSS_Q4_128Z6 (104), ABYSS_Q5_G32 (103), ABYSS_Q4_G32 (102):
//     high-BW sudot4 consuming unified q8_1_group (x_q8_1_opt) directly!
//   - BF16 (30), F16 (1), F32 (0): high-BW vectorized decode (M <= 16) + WMMA/tiled prefill (M > 16)
//     consuming x_f32_opt.
int qwen4m_dflash_gemm(
    const void* w,          // [N, K] in weight_type
    int weight_type,        // QWEN4_TYPE_*
    const void* x_q8_1_opt, // [M, K/128] q8_1_group (required for Q8_0 & 102..105)
    const float* x_f32_opt, // [M, K] FP32 (required for BF16/F16/F32)
    float* out,             // [M, N] FP32
    int M,
    int N,
    int K,                  // multiple of 32 (128 for 104/105)
    int add_residual,       // 0: overwrite, 1: accumulate
    qwen4m_stream_t stream
);

// Single-launch multi-matrix projection sharing the same input activation (1 <= n_mats <= 4).
// Ideal for Q+K+V (2048 -> 2048+256+256) in 1 launch and context K+V (2048 -> 256+256) in 1 launch!
//   - weight_types: host array[n_mats] of QWEN4_TYPE_*; when all entries share the same sudot4
//     type (e.g. q8 preset Q=K=V=Q8_0), executes in 1 fused kernel launch; when mixed (e.g. q5
//     preset Q=ABYSS_Q5_128Z6, K=V=Q8_0), automatically fuses matching runs!
int qwen4m_dflash_gemm_multi(
    int n_mats,                // 1..4
    const void* const* w_ptrs, // host array[n_mats] of weight ptrs
    const int* weight_types,   // host array[n_mats] of QWEN4_TYPE_*
    float* const* out_ptrs,    // host array[n_mats] of [M, n_rows[i]] FP32 outputs
    const int* n_rows,         // host array[n_mats] of row counts
    const void* x_q8_1_opt,    // [M, K/128] q8_1_group (for Q8_0 & 102..105)
    const float* x_f32_opt,    // [M, K] FP32 (for BF16/F16/F32)
    int M,
    int K,
    qwen4m_stream_t stream
);

// Fused FFN Gate + Up + SwiGLU (2048 -> 6144), directly emitting unified q8_1_group
// out_q8_1_opt (for Q8_0 / 102..105 down_proj) and/or FP32 out_f32_opt (for BF16/F16/F32)!
// Zero intermediate [M, 6144] FP32 Gate/Up global memory traffic!
int qwen4m_dflash_ffn_gate_up_swiglu(
    const void* w_gate,     // [N_ff, K] in weight_type
    const void* w_up,       // [N_ff, K] in weight_type
    int weight_type,        // Q8_0 / 102..105 / BF16 / F16 / F32
    const void* x_q8_1_opt, // [M, K/128] q8_1_group (for Q8_0 & 102..105)
    const float* x_f32_opt, // [M, K] FP32 (for BF16/F16/F32)
    void* out_q8_1_opt,     // optional [M, N_ff/128] q8_1_group output
    float* out_f32_opt,     // optional [M, N_ff] FP32 output
    int M,                  // 1..8 (chunks >8 automatically)
    int N_ff,               // 6144 (multiple of 32)
    int K,                  // 2048 (multiple of 32)
    qwen4m_stream_t stream
);

// ============================================================================
// 5. Noise QK-Norm + Full-128 NeoX RoPE (theta=1e7) & GQA=8 SWA Attention
// ============================================================================

// Per-head raw-w QK-RMSNorm (D=128) + full-128 NeoX RoPE (theta=1e7, pos=base_pos+t)
// on noise Q [M, 16, 128] and K [M, 2, 128]. In-place safe (q_out==q_in, k_out==k_in).
int qwen4m_dflash_qk_norm_rope_noise(
    const float* q_in,     // [M, 16, 128] FP32
    const float* k_in,     // [M, 2, 128] FP32
    const float* q_norm_w, // [128] FP32 (raw w)
    const float* k_norm_w, // [128] FP32 (raw w)
    float* q_out,          // [M, 16, 128] FP32 (may alias q_in)
    float* k_out,          // [M, 2, 128] FP32 (may alias k_in)
    int M,                 // 1..8 (8)
    int base_pos,          // RoPE start position
    float rope_theta,      // 10000000.0f (1e7)
    float eps,             // 1e-6f
    qwen4m_stream_t stream
);

// HIP-Graph-safe variant reading base_pos from d_meta->base_pos on GPU.
int qwen4m_dflash_qk_norm_rope_noise_graph(
    const float* q_in,
    const float* k_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* k_out,
    const qwen4m_dflash_graph_meta_t* d_meta,
    int M,
    float rope_theta,
    float eps,
    qwen4m_stream_t stream
);

// GQA=8 (16Q / 2KV / D=128) WMMA FP16 Split-K SWA Attention with circular ring wrap-around
// and runtime is_causal flag (1 = causal within noise block, 0 = non-causal, 0 overhead!).
//   - Attends over circular SWA ring (oldest slot = (ring_write_pos - swa_len) & (ring_cap - 1),
//     length swa_len <= 2048) followed by M noise K_n/V_n rows, scale = 1/sqrt(128).
//   - Optional attn_out_q8_opt: if non-NULL, also emits unified q8_1_group [M, 2048/128]
//     for direct o_proj input (zero extra launch in Split-K path!).
int qwen4m_dflash_swa_attn(
    const float* q_rot,    // [M, 16, 128] FP32
    const void* k_ring,    // [ring_cap, 2, 128] F16 or F32 (nullable if swa_len == 0)
    const void* v_ring,    // [ring_cap, 2, 128] F16 or F32 (nullable if swa_len == 0)
    const float* k_noise,  // [M, 2, 128] FP32
    const float* v_noise,  // [M, 2, 128] FP32
    float* attn_out,       // [M, 16, 128] FP32
    void* attn_out_q8_opt, // optional [M, 16] q8_1_group output for o_proj
    void* workspace,       // nullable Split-K scratch (>= qwen4m_dflash_swa_workspace_bytes)
    size_t workspace_bytes,
    int kv_is_f16,         // 1 = F16 ring, 0 = F32 ring
    int swa_len,           // 0..2048
    int ring_write_pos,    // total tokens previously written to ring
    int ring_cap,          // 2048
    int M,                 // 1..8
    int is_causal,         // 1 = causal (kv_idx <= swa_len + q_tok), 0 = non-causal
    qwen4m_stream_t stream
);

// HIP-Graph-safe variant reading swa_len & ring_write_pos from d_meta on GPU with fixed_n_splits!
int qwen4m_dflash_swa_attn_graph(
    const float* q_rot,
    const void* k_ring,
    const void* v_ring,
    const float* k_noise,
    const float* v_noise,
    float* attn_out,
    void* attn_out_q8_opt, // optional [M, 16] q8_1_group output for o_proj
    void* workspace,
    size_t workspace_bytes,
    int kv_is_f16,
    const qwen4m_dflash_graph_meta_t* d_meta,
    int ring_cap,          // 2048
    int M,                 // 1..8 (8)
    int fixed_n_splits,    // 1..32 (e.g. 1 for short SWA, 16 or 20 for long SWA)
    int is_causal,         // 1 = causal, 0 = non-causal
    qwen4m_stream_t stream
);

// ============================================================================
// 6. Borrowed Target LM-Head Exact Top-16 (Zero Full-Vocab DRAM Write!)
// ============================================================================
// Computes exact top-16 token IDs [M, 16] (sorted descending, tie-broken by smaller ID)
// and raw logits [M, 16] (output_multiplier=1.0, NO softcapping) against borrowed target
// output.weight [V, K] (V=248320, K=2048, M=7 for noise rows 1..7).
//   - Fast LDS-cached 0-barrier persistent sudot4 path for Q8_0 (8), Q4_0 (2),
//     ABYSS_Q5_128Z6 (105), ABYSS_Q4_128Z6 (104), ABYSS_Q5_G32 (103), ABYSS_Q4_G32 (102)!
//   - Fast vectorized BF16 (30) path + general fallback for F16 (1), F32 (0), Q4_K (12),
//     Q5_K (13), Q6_K (14), Q5_0 (6), Q5_1 (7), IQ4_NL (20).
//   - Pass x_q8_1_opt (from fused qwen4m_dflash_rmsnorm) to skip re-quantization; if NULL
//     with a sudot4 weight type, auto-quantizes x_f32_opt into workspace tail!
int qwen4m_dflash_lm_head_top16(
    const void* w_output,    // [V, K] in weight_type
    int weight_type,         // QWEN4_TYPE_*
    const void* x_q8_1_opt,  // optional [M, K/128] q8_1_group (zero extra quant launch!)
    const float* x_f32_opt,  // optional [M, K] FP32 (required for BF16/F16/F32/K-quants or if x_q8_1_opt==NULL)
    uint32_t* out_top16_ids, // [M, 16] uint32_t
    float* out_top16_vals,   // [M, 16] FP32
    void* workspace,         // >= qwen4m_dflash_lm_head_top16_workspace_bytes(M, V, K)
    int M,                   // typically 7 (rows 1..7)
    int V,                   // 248320
    int K,                   // 2048
    qwen4m_stream_t stream
);

// ============================================================================
// 7. Rank-256 Candidate Selector Transitions (Top-16 x Top-16, No Softcapping)
// ============================================================================
// Computes transitions_out [n_draft, 16, 16] FP32:
//   d == 0: T[0, u, v] = top16_vals[0, v] + dot256(pred[anchor_token] * g[0], succ[top16_ids[0, v]])
//   d >= 1: T[d, u, v] = top16_vals[d, v] + dot256(pred[top16_ids[d-1, u]] * g[d], succ[top16_ids[d, v]])
// Supports Q8_0 (8), BF16 (30), F16 (1), F32 (0), Q4_0 (2), ABYSS 102..105, Q4_K/Q5_K/Q6_K,
// Q5_0/Q5_1, IQ4_NL for both selector_pred and selector_succ.
int qwen4m_dflash_selector_transitions(
    const float* gate,         // [n_draft (+1 if gate_has_row0), 256] FP32
    const uint32_t* top16_ids, // [n_draft, 16] uint32_t
    const float* top16_vals,   // [n_draft, 16] FP32
    const void* selector_pred, // [vocab_size, 256] in pred_type
    int pred_type,             // QWEN4_TYPE_*
    const void* selector_succ, // [vocab_size, 256] in succ_type
    int succ_type,             // QWEN4_TYPE_*
    uint32_t anchor_token,     // anchor token ID for d=0
    float* transitions_out,    // [n_draft, 16, 16] FP32
    int n_draft,               // 7
    int vocab_size,            // 248320
    int gate_has_row0,         // 0 if gate is [7, 256], 1 if gate is [8, 256]
    qwen4m_stream_t stream
);

// HIP-Graph-safe variant reading anchor_token from d_meta->anchor_token on GPU.
int qwen4m_dflash_selector_transitions_graph(
    const float* gate,
    const uint32_t* top16_ids,
    const float* top16_vals,
    const void* selector_pred,
    int pred_type,
    const void* selector_succ,
    int succ_type,
    const qwen4m_dflash_graph_meta_t* d_meta,
    float* transitions_out,
    int n_draft,
    int vocab_size,
    int gate_has_row0,
    qwen4m_stream_t stream
);

// Convenience HIP-Graph-safe full selector:
//   1. g = h @ w_sel_hidden^T [n_draft, 256] -> gate_scratch
//   2. transitions_out[d, u, v] = top16_vals[d, v] + dot256(pred[prev] * g[d], succ[top16_ids[d, v]])
int qwen4m_dflash_selector_full_graph(
    const void* h_q8_1_opt,    // optional [n_draft, hidden_size/128] q8_1_group
    const float* h_f32_opt,    // optional [n_draft, hidden_size] FP32
    const void* w_sel_hidden,  // [256, hidden_size] in sel_hidden_type
    int sel_hidden_type,       // QWEN4_TYPE_*
    float* gate_scratch,       // [n_draft, 256] FP32 scratch
    const uint32_t* top16_ids, // [n_draft, 16] uint32_t
    const float* top16_vals,   // [n_draft, 16] FP32
    const void* selector_pred, // [vocab_size, 256] in pred_type
    int pred_type,             // QWEN4_TYPE_*
    const void* selector_succ, // [vocab_size, 256] in succ_type
    int succ_type,             // QWEN4_TYPE_*
    const qwen4m_dflash_graph_meta_t* d_meta,
    float* transitions_out,    // [n_draft, 16, 16] FP32
    int n_draft,               // 7
    int hidden_size,           // 2048
    int vocab_size,            // 248320
    qwen4m_stream_t stream
);

#ifdef __cplusplus
}
#endif
