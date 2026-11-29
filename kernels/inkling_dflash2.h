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
// Inkling-2-Mini DFlash2 Architectural Constants (config.json & SGLang verified)
// ============================================================================
#define INKLING_DFLASH_LAYERS           5
#define INKLING_DFLASH_HIDDEN           2304
#define INKLING_DFLASH_INTER            6912
#define INKLING_DFLASH_Q_HEADS          32
#define INKLING_DFLASH_KV_HEADS         8
#define INKLING_DFLASH_HEAD_DIM         128
#define INKLING_DFLASH_BLOCK_SIZE       8
#define INKLING_DFLASH_SWA_WINDOW       2048
#define INKLING_DFLASH_CONV_KERNEL      2
#define INKLING_DFLASH_CONV_GROUP       16
#define INKLING_DFLASH_CONV_GROUPS      144   // 2304 / 16
#define INKLING_DFLASH_CONV_PROJ_DIM    576   // 2 sides x 2 taps x 144 groups
#define INKLING_DFLASH_SEL_RANK         256
#define INKLING_DFLASH_SEL_TOPK         16
#define INKLING_DFLASH_TARGET_TAPS      4     // target_layer_ids = [5, 23, 41, 48]
#define INKLING_DFLASH_FC_IN_DIM        9216  // 4 * 2304
#define INKLING_DFLASH_VOCAB_PADDED     201024
#define INKLING_DFLASH_VALID_VOCAB      200058
#define INKLING_DFLASH_MASK_TOKEN_ID    200056
#define INKLING_DFLASH_ROPE_THETA       10000.0f
#define INKLING_DFLASH_RMS_EPS          1e-6f
#define INKLING_DFLASH_LOGIT_SOFTCAP    30.0f

// ============================================================================
// Workspace Size Helpers (host-side pure calculations)
// ============================================================================
size_t inkling_dflash_swa_workspace_bytes(int max_m, int n_head, int head_dim);
size_t inkling_dflash_lm_head_top16_workspace_bytes(int M, int V);

// ============================================================================
// 1. Target Feature Capture (Single-Stream Visits [5, 23, 41, 48]) & Compaction
// ============================================================================

// Copies target hidden state [M, hidden_dim] into feature slot `feat_slot` (0..3)
// of features [M, n_capture_layers * hidden_dim] (4 * 2304 = 9216).
int inkling_dflash_capture_hidden(
    const float* hidden,     // [M, hidden_dim] FP32
    float* features,         // [M, n_capture_layers * hidden_dim] FP32
    int M,
    int hidden_dim,          // 2304
    int n_capture_layers,    // 4
    int feat_slot,           // 0..3
    inkling_stream_t stream
);

// Compacts accepted rows features[accepted_nodes[k], :] -> inject_features[k, :] on GPU (0 D2H!).
int inkling_dflash_compact_features(
    const float* features,         // [M, feat_dim] FP32
    const int32_t* accepted_nodes, // [L] device array
    float* inject_features,        // [L, feat_dim] FP32
    int L,                         // 1..32
    int feat_dim,                  // 9216
    inkling_stream_t stream
);

// ============================================================================
// 2. Small Drafter Elementwise Helpers & Ultra-Fast M<=8 LDS-Shared Q8_1 GEMMs
// ============================================================================

// Fast Q8_1 activation quantizer (self-contained in inkling_dflash2, [M, K/32] x 40 B).
int inkling_dflash_quantize_x_q8_1(
    const float* x_f32, // [M, K] FP32
    void* x_q8_1,       // [M, K/32] inkling_block_q8_1_t
    int M,
    int K,              // multiple of 32
    inkling_stream_t stream
);

// Ultra-fast M<=8 LDS-shared quarter-wave hardware sudot4 GEMM for DFlash2 drafter!
// Shares x_q8_1[0..M-1] across 32 output rows per WG in LDS (~215+ GB/s on gfx1151!).
// Supports Q8_0(8), ABYSS_Q4_G32(102), ABYSS_Q5_G32(103), ABYSS_Q4_128Z6(104), ABYSS_Q5_128Z6(105).
int inkling_dflash_gemm_q8_1(
    const void* w,        // [N, K] in weight_type
    int weight_type,
    const void* x_q8_1,   // [M, K/32] inkling_block_q8_1_t
    float* out,           // [M, N] FP32
    int M,                // 1..8 (chunks >8 automatically)
    int N,
    int K,                // multiple of 32 (128 for 104/105)
    int add_residual,     // 0: overwrite, 1: accumulate
    inkling_stream_t stream
);

// Fused FFN Gate + Up + SwiGLU M<=8 LDS-shared quarter-wave sudot4 GEMM!
// Computes out[m, n] = silu(dot(w_gate[n], x[m])) * dot(w_up[n], x[m]) reading x_q8_1 ONCE!
int inkling_dflash_gate_up_swiglu_q8_1(
    const void* w_gate,   // [N_ff, K] in weight_type
    const void* w_up,     // [N_ff, K] in weight_type
    int weight_type,
    const void* x_q8_1,   // [M, K/32] inkling_block_q8_1_t
    float* out,           // [M, N_ff] FP32
    int M,                // 1..8
    int N_ff,             // 6912
    int K,                // 2304
    inkling_stream_t stream
);

// Row-wise RMSNorm: out[m, d] = x[m, d] * rsqrt(mean(x[m]^2) + eps) * w[d].
// out may alias x.
int inkling_dflash_rmsnorm(
    const float* x, // [M, hidden_size] FP32
    const float* w, // [hidden_size] FP32
    float* out,     // [M, hidden_size] FP32
    int M,
    int hidden_size,
    float eps,
    inkling_stream_t stream
);

// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i] (out may alias gate or up).
int inkling_dflash_swiglu(
    const float* gate,
    const float* up,
    float* out,
    int n_elems,
    inkling_stream_t stream
);

// In-place residual add: dst[i] += src[i].
int inkling_dflash_add_inplace(
    float* dst,
    const float* src,
    int n_elems,
    inkling_stream_t stream
);

// ============================================================================
// 3. DFlash2 Dynamic Grouped Conv2 (hidden=2304, group_size=16, n_groups=144, k=2)
// ============================================================================
// Computes side s in {0, 1} of the dynamic block-local causal depthwise conv2:
//   out[tok, d] = (dynamic[tok, s, 0, grp] + base[s, 0, d]) * x[tok, d]
//               + (tok % block_size > 0 ? (dynamic[tok, s, 1, grp] + base[s, 1, d]) * x[tok-1, d] : 0)
//               + (residual_opt != NULL ? residual_opt[tok, d] : 0)
// where grp = d / group_size. residual_opt may alias out; out must NOT alias x.
int inkling_dflash_conv2(
    const float* x,            // [n_tokens, hidden_size] FP32
    const float* dynamic,      // [n_tokens, 2, 2, hidden_size / group_size] FP32 ([n_tokens, 576])
    const float* base,         // [2, 2, hidden_size] FP32 (GGUF conv_base [2304, 2, 2])
    const float* residual_opt, // optional [n_tokens, hidden_size] FP32 (may alias out)
    float* out,                // [n_tokens, hidden_size] FP32
    int hidden_size,           // 2304
    int group_size,            // 16
    int block_size,            // 8
    int n_tokens,              // 8
    int side,                  // 0 or 1
    inkling_stream_t stream
);

// ============================================================================
// 4. DFlash2 QK-Norm (d=128) + Full NeoX RoPE (rope_theta=10000) + 2048 SWA Ring
// ============================================================================
//   - Feature injection: q_in=NULL, q_out=NULL, k_out=NULL, k_ring!=NULL, v_ring!=NULL.
//     Writes K_rot & V at ring slot (ring_write_pos + t) % ring_cap.
//   - Noise block forward: q_in!=NULL, q_out!=NULL, k_out!=NULL, k_ring=NULL, v_ring=NULL.
//     q_out may alias q_in; k_out may alias k_in.
int inkling_dflash_qk_rope_and_cache(
    const float* q_in,      // optional [n_tokens, 32, 128] FP32
    const float* k_in,      // [n_tokens, 8, 128] FP32
    const float* v_in,      // optional [n_tokens, 8, 128] FP32 (required when k_ring != NULL)
    const float* q_norm_w,  // optional [128] FP32 (required when q_in != NULL)
    const float* k_norm_w,  // [128] FP32
    const int32_t* pos_opt, // optional [n_tokens] device array; NULL -> base_pos + t
    float* q_out,           // optional [n_tokens, 32, 128] FP32
    float* k_out,           // optional [n_tokens, 8, 128] FP32
    void* k_ring,           // optional [ring_cap, 8, 128] F16 or F32 ring buffer
    void* v_ring,           // optional [ring_cap, 8, 128] F16 or F32 ring buffer
    int kv_is_f16,          // 1 = F16 ring buffer, 0 = F32 ring buffer
    int n_tokens,           // >= 1
    int base_pos,           // RoPE start position
    int ring_write_pos,     // total tokens previously injected into ring buffer
    int ring_cap,           // 2048
    float rope_theta,       // 10000.0f for Inkling-2-Mini-DFlash2
    float eps,              // 1e-6f
    inkling_stream_t stream
);

// ============================================================================
// 5. DFlash2 Non-Causal SWA Attention (32Q / 8KV / D=128, WMMA Split-K)
// ============================================================================
// M <= 8 noise queries attending non-causally to swa_len (0..2048) ring-buffer
// KV slots + M noise KV rows.
int inkling_dflash_swa_attn(
    const float* q_rot,    // [M, 32, 128] FP32
    const void* k_ring,    // [ring_cap, 8, 128] F16 or F32 (nullable if swa_len == 0)
    const void* v_ring,    // [ring_cap, 8, 128] F16 or F32 (nullable if swa_len == 0)
    const float* k_noise,  // [M, 8, 128] FP32
    const float* v_noise,  // [M, 8, 128] FP32
    float* attn_out,       // [M, 32, 128] FP32
    void* workspace,       // nullable Split-K scratch (>= inkling_dflash_swa_workspace_bytes)
    size_t workspace_bytes,
    int kv_is_f16,         // 1 = F16 ring buffer, 0 = F32 ring buffer
    int swa_len,           // 0..2048
    int M,                 // 1..8
    inkling_stream_t stream
);

// ============================================================================
// 6. Multi-Quant Borrowed Target LM-Head + Exact Top-16 (Zero Full-Vocab Write!)
// ============================================================================
// Computes exact top-16 token IDs [M, 16] (sorted descending by logit, tie-broken
// by smaller ID) and logits [M, 16] directly from target `output.weight` [>= V, K].
//   - Pass V = INKLING_DFLASH_VALID_VOCAB (200058) to exclude padded rows [200058..201023]!
//   - Fast hardware sudot4 Sub32 path for Q8_0(8), ABYSS_Q4_G32(102), ABYSS_Q5_G32(103),
//     ABYSS_Q4_128Z6(104), ABYSS_Q5_128Z6(105); full support for Q4_0, Q5_0, Q5_1,
//     Q4_K, Q5_K, Q6_K, IQ4_NL, BF16, F16, F32, NVFP4(106), MXFP8(107), GGML_NVFP4(40).
//   - unary_softcap:
//       * <= 0.0f: raw unary logits (EXACT for Inkling selector_softcap_mode="after_correction"!)
//       * >  0.0f: applies cap * tanh(v / cap) to top-16 vals ("before_correction" mode).
//   - workspace: >= inkling_dflash_lm_head_top16_workspace_bytes(M, V).
int inkling_dflash_lm_head_top16(
    const void* w_output,    // [>= V, K] in weight_type
    int weight_type,         // INKLING_TYPE_* (from inkling_quant.h)
    const float* x,          // [M, K] FP32
    float unary_softcap,     // 0.0f for "after_correction"; 30.0f for "before_correction"
    uint32_t* out_top16_ids, // [M, 16] uint32_t
    float* out_top16_vals,   // [M, 16] FP32
    void* workspace,         // >= inkling_dflash_lm_head_top16_workspace_bytes(M, V)
    int M,                   // >= 1 (fast path M <= 8, typically 7)
    int V,                   // 200058 (valid_vocab_size)
    int K,                   // 2304
    inkling_stream_t stream
);

// ============================================================================
// 7. Multi-Quant Rank-256 Candidate Selector Transitions (Top-16 x Top-16)
//    Exact sglang_inkling_dflash2.py `selector_softcap_mode="after_correction"`!
// ============================================================================
// For each draft position pos_idx in [0, n_draft):
//   raw(pos, u, v) = dot256(succ[top16[pos, v]], pred[prev] * gate[g_row]) + unary[pos, v]
//     where prev = (pos_idx == 0) ? anchor_token : top16[pos_idx - 1, u],
//           g_row = gate_has_row0 ? (pos_idx + 1) : pos_idx.
//   transitions_out[pos, u, v] = (post_softcap > 0.0f)
//                              ? post_softcap * tanh(raw / post_softcap)
//                              : raw;
// Pass post_softcap = 30.0f (with unary_softcap = 0.0f in lm_head_top16) for exact
// Inkling-2-Mini-DFlash2 `selector_softcap_mode = "after_correction"`!
int inkling_dflash_selector_transitions(
    const float* gate,         // [n_draft (+1 if gate_has_row0), 256] FP32
    const uint32_t* top16_ids, // [n_draft, 16] uint32_t
    const float* top16_vals,   // [n_draft, 16] FP32
    const void* selector_pred, // [vocab_size, 256] in pred_type
    int pred_type,             // INKLING_TYPE_*
    const void* selector_succ, // [vocab_size, 256] in succ_type
    int succ_type,             // INKLING_TYPE_*
    uint32_t anchor_token,     // anchor token ID at position 0
    float post_softcap,        // 30.0f for Inkling ("after_correction"); <= 0.0f disables
    float* transitions_out,    // [n_draft, 16, 16] FP32
    int n_draft,               // typically 7 (block_size - 1)
    int vocab_size,            // 201024 (row count of selector tables)
    int gate_has_row0,         // 1 if gate has row 0 for anchor position
    inkling_stream_t stream
);

// HIP-Graph-safe variants reading base_pos / swa_len / anchor_token from device pointers
// so the entire 5-layer M=8 drafter + LM-head top-16 + selector transitions replays in 1 launch!
int inkling_dflash_qk_rope_and_cache_graph(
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
    inkling_stream_t stream
);

int inkling_dflash_swa_attn_graph(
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
    inkling_stream_t stream
);

int inkling_dflash_selector_transitions_graph(
    const float* gate,
    const uint32_t* top16_ids,
    const float* top16_vals,
    const void* selector_pred,
    int pred_type,
    const void* selector_succ,
    int succ_type,
    const uint32_t* d_anchor_token,
    float post_softcap,
    float* transitions_out,
    int n_draft,
    int vocab_size,
    int gate_has_row0,
    inkling_stream_t stream
);

#ifdef __cplusplus
}
#endif
