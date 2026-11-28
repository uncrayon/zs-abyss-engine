#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque HIP stream handle (matches hipStream_t / *mut c_void in Rust FFI and qwen38_gemm.h).
#ifndef QWEN38_STREAM_T_DEFINED
#define QWEN38_STREAM_T_DEFINED
typedef void* qwen38_stream_t;
#endif

// ============================================================================
// Constants & Layout / Workspace Helpers (host-side pure calculations)
// ============================================================================
#define QWEN38_KV_F16            0
#define QWEN38_KV_Q8_0           1
#define QWEN38_MAX_TREE_NODES    32
#define QWEN38_DFLASH_SWA_WINDOW 2048

// Bytes per single token slot in K (or V) cache for one full-attention layer.
//   - QWEN38_KV_F16:  n_head_kv * head_dim * 2
//   - QWEN38_KV_Q8_0: n_head_kv * (head_dim / 32) * 34
size_t qwen38_kv_slot_bytes(int kv_type, int n_head_kv, int head_dim);

// Device scratch workspace size for Split-K Flash-Decoding tree attention.
size_t qwen38_flash_tree_attn_workspace_bytes(int max_m, int n_head, int head_dim);

// Device scratch workspace size for Split-K DFlash2 non-causal SWA attention.
size_t qwen38_dflash_swa_workspace_bytes(int max_m, int n_head, int head_dim);

// ============================================================================
// 1. Target Gated DeltaNet Conv1D + SiLU (kernels/qwen38_ops.hip)
//    All pointer arguments are GPU device pointers.
// ============================================================================

// Causal depthwise Conv1D (d_conv=4, hist_steps=3) + SiLU for prefill (T >= 1).
// Updates conv_hist [3, conv_dim] in-place with the last 3 raw qkv_mixed rows.
int qwen38_deltanet_conv1d_prefill(
    const float* qkv_mixed, // [T, conv_dim] FP32
    const float* conv_w,    // [conv_dim, 4] FP32 (taps 0..3 contiguous per channel)
    float* conv_hist,       // [3, conv_dim] FP32 (in-place updated)
    float* conv_out,        // [T, conv_dim] FP32
    int conv_dim,           // 10240
    int T,                  // >= 1
    qwen38_stream_t stream
);

// Causal depthwise Conv1D + SiLU for speculative tree verify (1 <= M <= 32).
// Reads committed conv_hist [3, conv_dim] WITHOUT mutating it.
// parent[M]: device array with parent[0] = -1 (root) and 0 <= parent[i] < i for i > 0.
int qwen38_deltanet_conv1d_tree(
    const float* qkv_mixed, // [M, conv_dim] FP32
    const float* conv_w,    // [conv_dim, 4] FP32
    const float* conv_hist, // [3, conv_dim] FP32 (READ-ONLY)
    const int32_t* parent,  // [M] device array
    float* conv_out,        // [M, conv_dim] FP32
    int conv_dim,           // 10240
    int M,                  // 1 <= M <= 32
    qwen38_stream_t stream
);

// Commits accepted tree chain accepted_nodes[0..L-1] into conv_hist [3, conv_dim] (single layer).
int qwen38_deltanet_conv1d_commit(
    float* conv_hist,              // [3, conv_dim] FP32 (in-place updated)
    const float* qkv_mixed,        // [M, conv_dim] FP32 (raw pre-conv values from verify)
    const int32_t* accepted_nodes, // [L] device array
    int conv_dim,                  // 10240
    int L,                         // 1 <= L <= 32
    qwen38_stream_t stream
);

// Batched Conv1D commit across all n_layers (48) DeltaNet layers in ONE kernel launch.
int qwen38_deltanet_conv1d_commit_batched(
    float* conv_hist_all,          // [n_layers, hist_layer_stride] FP32 (in-place updated)
    const float* qkv_mixed_all,    // [n_layers, qkv_layer_stride] FP32
    const int32_t* accepted_nodes, // [L] device array
    int n_layers,                  // 48
    int conv_dim,                  // 10240
    size_t hist_layer_stride,      // float elements between layers (e.g. 3 * 10240)
    size_t qkv_layer_stride,       // float elements between layers (e.g. M_cap * 10240)
    int L,                         // 1 <= L <= 32
    qwen38_stream_t stream
);

// ============================================================================
// 2. Target Gated DeltaNet Recurrence (kernels/qwen38_ops.hip)
//    Qwen3.8-27B invariants:
//      - 48 V-heads, 16 K/Q-heads, D = 128, head mapping kh = vh % 16
//      - Q/K L2 norm: rsqrt(max(sum_sq, eps^2)), Q also scaled by 1/sqrt(128)
//      - state layout: [48, 128, 128] FP32 indexed as ((vh * 128 + k_row) * 128 + v_col)
//      - Fused ssm_norm (direct * ssm_norm_w[c]) * SiLU(z_gate) epilogue
// ============================================================================

// Column-parallel register-held Gated DeltaNet prefill (also supports T = 1 serial decode).
// Loads state ONCE, steps t = 0..T-1 in registers, writes state ONCE at chunk end.
int qwen38_deltanet_prefill(
    const float* conv_out,    // [T, 10240] FP32 (Q[2048], K[2048], V[6144])
    const float* z_gate,      // [T, 6144] FP32
    const float* alpha_raw,   // [T, 48] FP32
    const float* beta_raw,    // [T, 48] FP32
    const float* ssm_dt_bias, // [48] FP32
    const float* ssm_a,       // [48] FP32
    const float* ssm_norm_w,  // [128] FP32
    float* state,             // [48, 128, 128] FP32 (in-place updated)
    float* core_out,          // [T, 6144] FP32
    int T,                    // >= 1
    float eps,                // 1e-6f
    qwen38_stream_t stream
);

// Zero-copy register-held Gated DeltaNet tree verify (1 <= M <= 32).
// Loads committed state S_0 ONCE, traverses tree using heavy-light LDS checkpoint stack
// (max depth <= 4 for M <= 32), writes core_out [M, 6144], and writes ZERO states to DRAM.
int qwen38_deltanet_tree_verify(
    const float* conv_out,    // [M, 10240] FP32
    const float* z_gate,      // [M, 6144] FP32
    const float* alpha_raw,   // [M, 48] FP32
    const float* beta_raw,    // [M, 48] FP32
    const float* ssm_dt_bias, // [48] FP32
    const float* ssm_a,       // [48] FP32
    const float* ssm_norm_w,  // [128] FP32
    const float* state,       // [48, 128, 128] FP32 (READ-ONLY committed S_0)
    const int32_t* parent,    // [M] device array (parent[0] = -1, 0 <= parent[i] < i)
    float* core_out,          // [M, 6144] FP32
    int M,                    // 1 <= M <= 32
    float eps,                // 1e-6f
    qwen38_stream_t stream
);

// Single-layer replay commit of accepted chain accepted_nodes[0..L-1] onto state S_0 in-place.
int qwen38_deltanet_tree_commit(
    const float* conv_out,         // [M, 10240] FP32
    const float* alpha_raw,        // [M, 48] FP32
    const float* beta_raw,         // [M, 48] FP32
    const float* ssm_dt_bias,      // [48] FP32
    const float* ssm_a,            // [48] FP32
    float* state,                  // [48, 128, 128] FP32 (in-place updated)
    const int32_t* accepted_nodes, // [L] device array
    int L,                         // 1 <= L <= 32
    float eps,                     // 1e-6f
    qwen38_stream_t stream
);

// Batched replay commit across ALL n_layers (48) DeltaNet layers in ONE kernel launch.
int qwen38_deltanet_tree_commit_batched(
    const float* conv_out_all,       // [n_layers, conv_out_layer_stride] FP32
    const float* alpha_raw_all,      // [n_layers, ab_layer_stride] FP32
    const float* beta_raw_all,       // [n_layers, ab_layer_stride] FP32
    const float* const* ssm_dt_ptrs, // [n_layers] device array of device ptrs to [48] FP32
    const float* const* ssm_a_ptrs,  // [n_layers] device array of device ptrs to [48] FP32
    float* states_all,               // [n_layers, state_layer_stride] FP32 (in-place updated)
    const int32_t* accepted_nodes,   // [L] device array
    int n_layers,                    // 48
    size_t conv_out_layer_stride,    // float elements per layer (e.g. M_cap * 10240)
    size_t ab_layer_stride,          // float elements per layer (e.g. M_cap * 48)
    size_t state_layer_stride,       // float elements per layer (e.g. 48 * 128 * 128)
    int L,                           // 1 <= L <= 32
    float eps,                       // 1e-6f
    qwen38_stream_t stream
);

// ============================================================================
// 3. Target Full GQA Attention (24 Q / 4 KV, D=256, scale=1/16) (kernels/qwen38_ops.hip)
//    - q_full [T, 12288] is interleaved per head: head h has Q[256] then Gate[256]
//    - Partial IMROPE: NeoX half-split dims 0..64 (half_rot=32), freq_base=1e7,
//      sections=[11, 11, 10, 0], is_imrope=true
//    - KV cache layout: [max_ctx, 4, 256] in F16 or Q8_0 (8 blocks/head)
// ============================================================================

// Prefill prep: deinterleave Q+Gate, QK-norm, partial IMROPE, append K/V at base_pos..base_pos+T-1.
// If pos_4d == NULL, uses text position [base_pos+t, base_pos+t, base_pos+t, 0].
int qwen38_attn_prep_prefill(
    const float* q_full,   // [T, 12288] FP32
    const float* k_in,     // [T, 1024] FP32
    const float* v_in,     // [T, 1024] FP32
    const float* q_norm_w, // [256] FP32
    const float* k_norm_w, // [256] FP32
    const int32_t* pos_4d, // optional [T, 4] device array; NULL -> sequential base_pos + t
    float* q_rot_out,      // [T, 24, 256] FP32
    float* gate_out,       // [T, 24, 256] FP32
    void* k_cache,         // [max_ctx, 4, 256] F16 or Q8_0
    void* v_cache,         // [max_ctx, 4, 256] F16 or Q8_0
    int kv_type,           // QWEN38_KV_F16 or QWEN38_KV_Q8_0
    int T,                 // >= 1
    int base_pos,          // >= 0
    float eps,             // 1e-6f
    qwen38_stream_t stream
);

// Tree verify prep: writes temporary tree K/V at slots base_pos..base_pos+M-1 using
// RoPE coordinates pos_4d [M, 4] (typically [base_pos + depth[m]] x 3 + [0]).
int qwen38_attn_prep_tree(
    const float* q_full,   // [M, 12288] FP32
    const float* k_in,     // [M, 1024] FP32
    const float* v_in,     // [M, 1024] FP32
    const float* q_norm_w, // [256] FP32
    const float* k_norm_w, // [256] FP32
    const int32_t* pos_4d, // [M, 4] device array (NULL -> base_pos + m)
    float* q_rot_out,      // [M, 24, 256] FP32
    float* gate_out,       // [M, 24, 256] FP32
    void* k_cache,         // [max_ctx, 4, 256] F16 or Q8_0
    void* v_cache,         // [max_ctx, 4, 256] F16 or Q8_0
    int kv_type,           // QWEN38_KV_F16 or QWEN38_KV_Q8_0
    int M,                 // 1 <= M <= 32
    int base_pos,          // >= 0
    float eps,             // 1e-6f
    qwen38_stream_t stream
);

// Compacts accepted KV chain slots (base_pos + accepted_nodes[k] -> base_pos + k) for 1 layer.
int qwen38_kv_tree_commit(
    void* k_cache,
    void* v_cache,
    const int32_t* accepted_nodes, // [L] device array
    int kv_type,                   // QWEN38_KV_F16 or QWEN38_KV_Q8_0
    int base_pos,
    int L,                         // 1 <= L <= 32
    qwen38_stream_t stream
);

// Batched KV tree compaction across all n_layers (16) full-attention layers in ONE launch.
int qwen38_kv_tree_commit_batched(
    void* k_cache_all,             // [n_layers, kv_layer_stride_bytes]
    void* v_cache_all,             // [n_layers, kv_layer_stride_bytes]
    const int32_t* accepted_nodes, // [L] device array
    int n_layers,                  // 16
    int kv_type,                   // QWEN38_KV_F16 or QWEN38_KV_Q8_0
    size_t kv_layer_stride_bytes,  // bytes between layers
    int base_pos,
    int L,                         // 1 <= L <= 32
    qwen38_stream_t stream
);

// Causal tiled WMMA Flash Attention Prefill (24 Q / 4 KV, D=256, scale=1/16).
// Query token t (0..T-1) has causal position base_pos + t. Fuses * sigmoid(gate) if gate != NULL.
int qwen38_flash_attn_prefill(
    const float* q_rot,    // [T, 24, 256] FP32
    const float* gate,     // [T, 24, 256] FP32 (nullable)
    const void* k_cache,   // [max_ctx, 4, 256] F16 or Q8_0
    const void* v_cache,   // [max_ctx, 4, 256] F16 or Q8_0
    float* attn_out,       // [T, 24, 256] FP32
    int kv_type,           // QWEN38_KV_F16 or QWEN38_KV_Q8_0
    int T,                 // >= 1
    int base_pos,          // >= 0
    qwen38_stream_t stream
);

// Flash-Decoding Tree Attention Decode (24 Q / 4 KV, D=256, scale=1/16, 1 <= M <= 32).
// Node i attends to prefix [0..base_pos-1] + tree slots base_pos + j where (tree_mask[i] >> j) & 1.
// If tree_mask == NULL, uses standard causal mask (0..base_pos+i).
// Fuses * sigmoid(gate) if gate != NULL.
// workspace: device scratch >= qwen38_flash_tree_attn_workspace_bytes(M, 24, 256) (NULL -> 1 split).
int qwen38_flash_tree_attn_decode(
    const float* q_rot,        // [M, 24, 256] FP32
    const float* gate,         // [M, 24, 256] FP32 (nullable)
    const void* k_cache,       // [max_ctx, 4, 256] F16 or Q8_0
    const void* v_cache,       // [max_ctx, 4, 256] F16 or Q8_0
    const uint32_t* tree_mask, // [M] device array (nullable -> causal)
    float* attn_out,           // [M, 24, 256] FP32
    void* workspace,           // nullable Split-K scratch
    size_t workspace_bytes,
    int kv_type,               // QWEN38_KV_F16 or QWEN38_KV_Q8_0
    int M,                     // 1 <= M <= 32
    int base_pos,              // >= 0
    qwen38_stream_t stream
);

// ============================================================================
// 4. GPU-Resident DFlash2 Operators (kernels/qwen38_dflash2.hip)
//    - 32 Q / 8 KV, head_dim = 128, scale = 1/sqrt(128)
//    - RoPE: NeoX half-split dims 0..128 (half_rot=64), freq_base=1e7,
//      sections=[64, 0, 0, 0], is_imrope=false
// ============================================================================

// Copies hidden [M, hidden_dim] into features[m, feat_slot, :] ([M, n_capture_layers, hidden_dim]).
int qwen38_capture_feature(
    const float* hidden,  // [M, hidden_dim] FP32
    float* features,      // [M, n_capture_layers * hidden_dim] FP32
    int M,
    int hidden_dim,       // 5120
    int n_capture_layers, // 5
    int feat_slot,        // 0..4 (for target layers [6, 20, 34, 48, 62])
    qwen38_stream_t stream
);

// Compacts accepted rows features[accepted_nodes[k], :] -> inject_features[k, :] on GPU (0 D2H).
int qwen38_compact_features(
    const float* features,         // [M, feat_dim] FP32
    const int32_t* accepted_nodes, // [L] device array
    float* inject_features,        // [L, feat_dim] FP32
    int L,                         // 1 <= L <= 32
    int feat_dim,                  // 25600
    qwen38_stream_t stream
);

// Exact DFlash2 dynamic conv2 (group_size=16, k=2) for side 0 or side 1.
// If residual != NULL, outputs conv2(x) + residual (residual may alias out; out must NOT alias x).
int qwen38_dflash_conv2(
    const float* x,        // [n_tokens, hidden_size] FP32
    const float* dynamic,  // [n_tokens, 2, 2, hidden_size/group_size] FP32
    const float* base,     // [2, 2, hidden_size] FP32
    const float* residual, // optional [n_tokens, hidden_size] FP32 (may alias out)
    float* out,            // [n_tokens, hidden_size] FP32
    int hidden_size,       // 5120
    int group_size,        // 16
    int block_size,        // 8
    int n_tokens,          // 8
    int side,              // 0 or 1
    qwen38_stream_t stream
);

// DFlash2 QK-norm (d=128) + NeoX mRoPE (n_rot=128, sections=[64,0,0,0], 1e7) + optional
// append to 2048-token GPU SWA ring buffer.
//   - Feature injection: q_in=NULL, q_out=NULL, k_out=NULL, k_ring!=NULL, v_ring!=NULL.
//     Writes K_rot & V at ring slot (ring_write_pos + t) % ring_cap.
//   - Noise block forward: q_in!=NULL, q_out!=NULL, k_out!=NULL, k_ring=NULL, v_ring=NULL.
//     q_out may alias q_in; k_out may alias k_in.
int qwen38_dflash_qk_rope_and_cache(
    const float* q_in,     // optional [n_tokens, 32, 128] FP32
    const float* k_in,     // [n_tokens, 8, 128] FP32
    const float* v_in,     // optional [n_tokens, 8, 128] FP32 (required when k_ring != NULL)
    const float* q_norm_w, // optional [128] FP32 (required when q_in != NULL)
    const float* k_norm_w, // [128] FP32
    const int32_t* pos_4d, // optional [n_tokens, 4] device array; NULL -> base_pos + t
    float* q_out,          // optional [n_tokens, 32, 128] FP32 (may alias q_in)
    float* k_out,          // optional [n_tokens, 8, 128] FP32 (may alias k_in)
    void* k_ring,          // optional [ring_cap, 8, 128] F16 or F32 ring buffer
    void* v_ring,          // optional [ring_cap, 8, 128] F16 or F32 ring buffer
    int kv_is_f16,         // 1 = F16 ring buffer, 0 = F32 ring buffer
    int n_tokens,          // >= 1
    int base_pos,          // RoPE start position
    int ring_write_pos,    // total tokens previously injected into ring buffer
    int ring_cap,          // 2048
    float eps,             // 1e-6f
    qwen38_stream_t stream
);

// Non-causal DFlash2 SWA attention (32 Q / 8 KV, d=128, scale=1/sqrt(128)) for M <= 8
// noise queries attending to swa_len (0..2048) ring-buffer KV slots + M noise KV rows.
int qwen38_dflash_swa_attn(
    const float* q_rot,    // [M, 32, 128] FP32
    const void* k_ring,    // [ring_cap, 8, 128] F16 or F32 (nullable if swa_len == 0)
    const void* v_ring,    // [ring_cap, 8, 128] F16 or F32 (nullable if swa_len == 0)
    const float* k_noise,  // [M, 8, 128] FP32
    const float* v_noise,  // [M, 8, 128] FP32
    float* attn_out,       // [M, 32, 128] FP32
    void* workspace,       // nullable Split-K scratch (>= qwen38_dflash_swa_workspace_bytes)
    size_t workspace_bytes,
    int kv_is_f16,         // 1 = F16 ring buffer, 0 = F32 ring buffer
    int swa_len,           // min(total_injected, ring_cap), 0..2048
    int M,                 // 1 <= M <= 8
    qwen38_stream_t stream
);

// GPU DFlash2 rank-256 selector transition scoring -> transitions_out [n_draft, 16, 16] FP32.
//   - gate: [n_draft + gate_has_row0, 256] FP32
//     (pass gate_has_row0=1 for gate[8, 256], or gate_has_row0=0 for gate[7, 256] rows 1..7)
//   - top16_ids:  [n_draft, 16] uint32_t (draft positions 1..n_draft)
//   - top16_vals: [n_draft, 16] FP32     (unary logits for draft positions 1..n_draft)
//   - selector_pred_q8_0, selector_succ_q8_0: raw GGUF Q8_0 [vocab_size, 256/32]
//   - For pos_idx=0 (pos=1), anchor_token is predecessor and row u=0 is replicated to u=0..15.
int qwen38_dflash_selector_transitions(
    const float* gate,              // [n_draft + gate_has_row0, 256] FP32
    const uint32_t* top16_ids,      // [n_draft, 16] uint32_t
    const float* top16_vals,        // [n_draft, 16] FP32
    const void* selector_pred_q8_0, // raw Q8_0 [vocab_size, 8 blocks]
    const void* selector_succ_q8_0, // raw Q8_0 [vocab_size, 8 blocks]
    uint32_t anchor_token,          // scalar anchor token ID
    float* transitions_out,         // [n_draft, 16, 16] FP32
    int n_draft,                    // 7 (block_size - 1)
    int vocab_size,                 // 248320
    int gate_has_row0,              // 1 if gate is [8, 256], 0 if gate is [7, 256]
    qwen38_stream_t stream
);

#ifdef __cplusplus
}
#endif
