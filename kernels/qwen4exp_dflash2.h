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
// Flash-Next DFlash2 Architectural Constants (config.json & GGUF verified)
// ============================================================================
#define QWEN4_DFLASH_LAYERS         5
#define QWEN4_DFLASH_HIDDEN         2560
#define QWEN4_DFLASH_INTER          7680
#define QWEN4_DFLASH_Q_HEADS        32
#define QWEN4_DFLASH_KV_HEADS       8
#define QWEN4_DFLASH_HEAD_DIM       128
#define QWEN4_DFLASH_BLOCK_SIZE     8
#define QWEN4_DFLASH_SWA_WINDOW     2048
#define QWEN4_DFLASH_CONV_KERNEL    2
#define QWEN4_DFLASH_CONV_GROUP     16
#define QWEN4_DFLASH_SEL_RANK       256
#define QWEN4_DFLASH_SEL_TOPK       16
#define QWEN4_DFLASH_MASK_TOKEN_ID  248077
#define QWEN4_DFLASH_ROPE_THETA     10000.0f

// ============================================================================
// Workspace Size Helpers (host-side pure calculations)
// ============================================================================
size_t qwen4_dflash_swa_workspace_bytes(int max_m, int n_head, int head_dim);
size_t qwen4_dflash_lm_head_top16_workspace_bytes(int M, int V);

// ============================================================================
// 1. Target Feature Capture (4-Stream HC Mean) & GPU Compaction (0 D2H!)
// ============================================================================

// Fuses 4-stream HC mean directly into target capture buffer:
//   features[m, feat_slot, d] = (1 / hc) * sum_{c=0..hc-1} res_hc[m, c, d]
// Capture before target layers [6, 16, 26, 36, 46] -> features [M, 5 * 2560 = 12800].
int qwen4_dflash_capture_hc_mean(
    const float* res_hc,  // [M, hc, hidden_dim] FP32
    float* features,      // [M, n_capture_layers * hidden_dim] FP32
    int M,
    int hc,               // 4
    int hidden_dim,       // 2560
    int n_capture_layers, // 5
    int feat_slot,        // 0..4
    qwen4_stream_t stream
);

// Compacts accepted rows features[accepted_nodes[k], :] -> inject_features[k, :] on GPU.
int qwen4_dflash_compact_features(
    const float* features,         // [M, feat_dim] FP32
    const int32_t* accepted_nodes, // [L] device array
    float* inject_features,        // [L, feat_dim] FP32
    int L,                         // 1..32
    int feat_dim,                  // 12800
    qwen4_stream_t stream
);

// ============================================================================
// 2. Small Drafter Elementwise Helpers (RMSNorm, SwiGLU, Residual Add)
// ============================================================================

// Row-wise RMSNorm: out[m, d] = x[m, d] * rsqrt(mean(x[m]^2) + eps) * w[d].
// out may alias x.
int qwen4_dflash_rmsnorm(
    const float* x, // [M, hidden_size] FP32
    const float* w, // [hidden_size] FP32
    float* out,     // [M, hidden_size] FP32
    int M,
    int hidden_size,
    float eps,
    qwen4_stream_t stream
);

// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i] (out may alias gate or up).
int qwen4_dflash_swiglu(
    const float* gate,
    const float* up,
    float* out,
    int n_elems,
    qwen4_stream_t stream
);

// In-place residual add: dst[i] += src[i].
int qwen4_dflash_add_inplace(
    float* dst,
    const float* src,
    int n_elems,
    qwen4_stream_t stream
);

// ============================================================================
// 3. DFlash2 Dynamic Grouped Conv2 (hidden=2560, group_size=16, n_groups=160, k=2)
// ============================================================================
// Computes side s in {0, 1} of the dynamic block-local causal depthwise conv2:
//   out[tok, d] = (dynamic[tok, s, 0, grp] + base[s, 0, d]) * x[tok, d]
//               + (tok % block_size > 0 ? (dynamic[tok, s, 1, grp] + base[s, 1, d]) * x[tok-1, d] : 0)
//               + (residual_opt != NULL ? residual_opt[tok, d] : 0)
// where grp = d / group_size. residual_opt may alias out; out must NOT alias x.
int qwen4_dflash_conv2(
    const float* x,            // [n_tokens, hidden_size] FP32
    const float* dynamic,      // [n_tokens, 2, 2, hidden_size / group_size] FP32 (proj output [n_tokens, 640])
    const float* base,         // [2, 2, hidden_size] FP32 (GGUF conv_base [2560, 2, 2])
    const float* residual_opt, // optional [n_tokens, hidden_size] FP32 (may alias out)
    float* out,                // [n_tokens, hidden_size] FP32
    int hidden_size,           // 2560
    int group_size,            // 16
    int block_size,            // 8
    int n_tokens,              // 8
    int side,                  // 0 or 1
    qwen4_stream_t stream
);

// ============================================================================
// 4. DFlash2 QK-Norm (d=128) + NeoX RoPE (rope_theta=10000) + 2048 SWA Ring Append
// ============================================================================
//   - Feature injection: q_in=NULL, q_out=NULL, k_out=NULL, k_ring!=NULL, v_ring!=NULL.
//     Writes K_rot & V at ring slot (ring_write_pos + t) % ring_cap.
//   - Noise block forward: q_in!=NULL, q_out!=NULL, k_out!=NULL, k_ring=NULL, v_ring=NULL.
//     q_out may alias q_in; k_out may alias k_in.
int qwen4_dflash_qk_rope_and_cache(
    const float* q_in,     // optional [n_tokens, 32, 128] FP32
    const float* k_in,     // [n_tokens, 8, 128] FP32
    const float* v_in,     // optional [n_tokens, 8, 128] FP32 (required when k_ring != NULL)
    const float* q_norm_w, // optional [128] FP32 (required when q_in != NULL)
    const float* k_norm_w, // [128] FP32
    const int32_t* pos_4d, // optional [n_tokens, 4] device array; NULL -> base_pos + t
    float* q_out,          // optional [n_tokens, 32, 128] FP32
    float* k_out,          // optional [n_tokens, 8, 128] FP32
    void* k_ring,          // optional [ring_cap, 8, 128] F16 or F32 ring buffer
    void* v_ring,          // optional [ring_cap, 8, 128] F16 or F32 ring buffer
    int kv_is_f16,         // 1 = F16 ring buffer, 0 = F32 ring buffer
    int n_tokens,          // >= 1
    int base_pos,          // RoPE start position
    int ring_write_pos,    // total tokens previously injected into ring buffer
    int ring_cap,          // 2048
    float rope_theta,      // 10000.0f for Flash-Next DFlash2
    float eps,             // 1e-6f
    qwen4_stream_t stream
);

// ============================================================================
// 5. DFlash2 Non-Causal SWA Attention (32Q / 8KV / D=128, WMMA Split-K)
// ============================================================================
// M <= 8 noise queries attending non-causally to swa_len (0..2048) ring-buffer
// KV slots + M noise KV rows.
int qwen4_dflash_swa_attn(
    const float* q_rot,    // [M, 32, 128] FP32
    const void* k_ring,    // [ring_cap, 8, 128] F16 or F32 (nullable if swa_len == 0)
    const void* v_ring,    // [ring_cap, 8, 128] F16 or F32 (nullable if swa_len == 0)
    const float* k_noise,  // [M, 8, 128] FP32
    const float* v_noise,  // [M, 8, 128] FP32
    float* attn_out,       // [M, 32, 128] FP32
    void* workspace,       // nullable Split-K scratch (>= qwen4_dflash_swa_workspace_bytes)
    size_t workspace_bytes,
    int kv_is_f16,         // 1 = F16 ring buffer, 0 = F32 ring buffer
    int swa_len,           // 0..2048
    int M,                 // 1..8
    qwen4_stream_t stream
);

// ============================================================================
// 6. Multi-Quant Borrowed Target LM-Head + Exact Top-16 (Zero Full-Vocab Write!)
// ============================================================================
// Computes exact top-16 token IDs [M, 16] (sorted descending by logit, tie-broken
// by smaller ID) and logits [M, 16] directly from target `output.weight` [V, K]
// in ANY supported format: Q4_0(2), Q4_K(12), Q5_K(13), Q6_K(14), Q8_0(8),
// Q5_0(6), Q5_1(7), BF16(30), F16(1), F32(0), AND Abyss-Native
// ABYSS_Q4_G32(102), ABYSS_Q5_G32(103), ABYSS_Q4_128Z6(104), ABYSS_Q5_128Z6(105).
//   - Typically called with M = 7 (draft positions 1..7) and K = 2560, V = 248320.
//   - workspace: >= qwen4_dflash_lm_head_top16_workspace_bytes(M, V).
int qwen4_dflash_lm_head_top16(
    const void* w_output,    // [V, K] in weight_type
    int weight_type,         // QWEN4_TYPE_* (from qwen4exp_quant.h)
    const float* x,          // [M, K] FP32
    uint32_t* out_top16_ids, // [M, 16] uint32_t
    float* out_top16_vals,   // [M, 16] FP32
    void* workspace,         // >= qwen4_dflash_lm_head_top16_workspace_bytes(M, V)
    int M,                   // >= 1 (fast path M <= 8)
    int V,                   // 248320
    int K,                   // 2560
    qwen4_stream_t stream
);

// ============================================================================
// 7. Multi-Quant Rank-256 Candidate Selector Transitions (Top-16 x Top-16)
// ============================================================================
// Supports ALL drafter weight types for selector_pred & selector_succ:
//   Q4_0(2), Q5_K(13), Q6_K(14), Q8_0(8), Q4_K(12), Q5_0(6), Q5_1(7), BF16(30), F16(1), F32(0),
//   AND Abyss-Native ABYSS_Q4_G32(102), ABYSS_Q5_G32(103), ABYSS_Q4_128Z6(104), ABYSS_Q5_128Z6(105).
// For each draft position pos_idx in [0, n_draft):
//   - pos_idx == 0: row u=0..15 all equal dot(succ[top16[0, v]], pred[anchor] * gate[g_row]) + unary[0, v]
//   - pos_idx >  0: transitions[pos_idx, u, v] = dot(succ[top16[pos, v]], pred[top16[pos-1, u]] * gate[g_row]) + unary[pos, v]
// where g_row = gate_has_row0 ? (pos_idx + 1) : pos_idx.
int qwen4_dflash_selector_transitions(
    const float* gate,         // [n_draft (+1 if gate_has_row0), 256] FP32
    const uint32_t* top16_ids, // [n_draft, 16] uint32_t
    const float* top16_vals,   // [n_draft, 16] FP32
    const void* selector_pred, // [vocab_size, 256] in pred_type
    int pred_type,             // QWEN4_TYPE_*
    const void* selector_succ, // [vocab_size, 256] in succ_type
    int succ_type,             // QWEN4_TYPE_*
    uint32_t anchor_token,     // anchor token ID at position 0
    float* transitions_out,    // [n_draft, 16, 16] FP32
    int n_draft,               // typically 7 (block_size - 1)
    int vocab_size,            // 248320
    int gate_has_row0,         // 1 if gate has row 0 for anchor position
    qwen4_stream_t stream
);

// HIP-Graph-safe variants reading base_pos / swa_len / anchor_token from device pointers
// so the entire 5-layer M=8 drafter + LM-head top-16 + selector transitions replays in 1 launch!
int qwen4_dflash_qk_rope_and_cache_graph(
    const float* q_in,
    const float* k_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* k_out,
    int kv_is_f16,
    int n_tokens,
    const int32_t* d_base_pos,
    float rope_theta,
    float eps,
    qwen4_stream_t stream
);

int qwen4_dflash_swa_attn_graph(
    const float* q_rot,
    const void* k_ring,
    const void* v_ring,
    const float* k_noise,
    const float* v_noise,
    float* attn_out,
    void* workspace,
    size_t workspace_bytes,
    int kv_is_f16,
    const int32_t* d_swa_len,
    int M,
    int fixed_n_splits,
    qwen4_stream_t stream
);

int qwen4_dflash_selector_transitions_graph(
    const float* gate,
    const uint32_t* top16_ids,
    const float* top16_vals,
    const void* selector_pred,
    int pred_type,
    const void* selector_succ,
    int succ_type,
    const uint32_t* d_anchor_token,
    float* transitions_out,
    int n_draft,
    int vocab_size,
    int gate_has_row0,
    qwen4_stream_t stream
);

#ifdef __cplusplus
}
#endif
