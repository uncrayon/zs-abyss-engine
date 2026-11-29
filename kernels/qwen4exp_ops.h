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
// Constants & Workspace / Layout Size Helpers
// ============================================================================
#define QWEN4_KV_F16             0
#define QWEN4_KV_Q8_0            1

#define QWEN4_DN_STATE_F32       0
#define QWEN4_DN_STATE_F16       1

#define QWEN4_QSA_Q_HEADS        24
#define QWEN4_QSA_KV_HEADS       2
#define QWEN4_QSA_HEAD_DIM       256
#define QWEN4_QSA_IDX_HEADS      4
#define QWEN4_QSA_IDX_DIM        128
#define QWEN4_QSA_COMPRESS       4
#define QWEN4_QSA_TOP_K_BLOCKS   512

size_t qwen4_hc_mix_workspace_bytes(int M, int hc, int n_embd, int hc_lr);
size_t qwen4_ple_workspace_bytes(int M, int hc, int n_embd);
size_t qwen4_deltanet_state_bytes(int state_is_f16);
size_t qwen4_qsa_kv_slot_bytes(int kv_type);
size_t qwen4_qsa_idx_block_bytes(int idx_kv_type);
size_t qwen4_qsa_indexer_workspace_bytes(int M, int max_blocks);
size_t qwen4_qsa_attn_workspace_bytes(int max_m);

// ============================================================================
// 1. 4-Stream Hyper-Connections (exact match to qwen4exp.cpp:218-286, 373-375)
// ============================================================================

// Replicates token embedding [M, n_embd] across hc parallel streams -> res_hc [M, hc, n_embd].
int qwen4_hc_init_from_embd(
    const float* embd, // [M, n_embd] FP32
    float* res_hc,     // [M, hc, n_embd] FP32
    int M,
    int hc,            // 4
    int n_embd,        // 2560
    qwen4_stream_t stream
);

// Mean across hc parallel streams: res_hc [M, hc, n_embd] -> out_mean [M, n_embd].
// (Used for DFlash2 target feature capture at layers [5, 15, 25, 35, 45].)
int qwen4_hc_mean_streams(
    const float* res_hc, // [M, hc, n_embd] FP32
    float* out_mean,     // [M, n_embd] FP32
    int M,
    int hc,              // 4
    int n_embd,          // 2560
    qwen4_stream_t stream
);

// Hyper-Connection pre-block mix:
//   1. Per-stream RMSNorm over n_embd -> multiply by folded gamma w_norm[hc * n_embd] -> xn
//   2. lo = silu((w_down @ xn) / hc)
//   3. gate = sigmoid(w_up @ lo)
//   4. mixed_out[m, d] = (1/hc) * sum_{c=0..hc-1} xn[m, c, d] * gate[m, c, d]
//   5. If w_inject_opt != NULL && inject_w_out_opt != NULL:
//      inject_w_out_opt[m, c] = 2 * sigmoid((w_inject_opt @ xn)[m, c] / hc)
//   - workspace: >= qwen4_hc_mix_workspace_bytes(M, hc, n_embd, hc_lr).
int qwen4_hc_mix(
    const float* res_hc,       // [M, hc, n_embd] FP32
    const float* w_norm,       // [hc * n_embd] FP32 (folded 1+w gamma)
    const void* w_down,        // [hc_lr, hc * n_embd] in down_type (GGUF or ABYSS_102..105)
    int down_type,             // QWEN4_TYPE_*
    const void* w_up,          // [hc * n_embd, hc_lr] in up_type (GGUF or ABYSS_102..105)
    int up_type,               // QWEN4_TYPE_*
    const void* w_inject_opt,  // optional [hc, hc * n_embd] in inject_type
    int inject_type,           // QWEN4_TYPE_* (ignored if w_inject_opt == NULL)
    float* mixed_out,          // [M, n_embd] FP32
    float* inject_w_out_opt,   // optional [M, hc] FP32 (2 * sigmoid(inj / hc))
    void* workspace,           // device scratch
    int M,
    int hc,                    // 4
    int n_embd,                // 2560
    int hc_lr,                 // 320
    float eps,                 // 1e-6f
    qwen4_stream_t stream
);

// Top Fusion #2a: Fused HC pre-block mix emitting BOTH FP32 mixed_out AND Q8_1 mixed_q8_1_out!
// Eliminates 96 separate quantize_x_q8_1 launches + DRAM passes per token (48L x 2 blocks).
// mixed_q8_1_out format matches both qwen4_gemm_q8_1 and qwen4_native_gemm_q8_1 (40B / 32 elems).
// If mixed_q8_1_out == NULL, behaves identically to qwen4_hc_mix.
int qwen4_hc_mix_q8_1(
    const float* res_hc,       // [M, hc, n_embd] FP32
    const float* w_norm,       // [hc * n_embd] FP32
    const void* w_down,        // [hc_lr, hc * n_embd] in down_type (GGUF or ABYSS_102..105)
    int down_type,
    const void* w_up,          // [hc * n_embd, hc_lr] in up_type (GGUF or ABYSS_102..105)
    int up_type,
    const void* w_inject_opt,  // optional [hc, hc * n_embd]
    int inject_type,
    float* mixed_out,          // [M, n_embd] FP32
    void* mixed_q8_1_out,      // optional [M, n_embd/32] qwen4_block_q8_1_t (requires n_embd % 32 == 0)
    float* inject_w_out_opt,   // optional [M, hc] FP32
    void* workspace,           // >= qwen4_hc_mix_workspace_bytes(M, hc, n_embd, hc_lr)
    int M,
    int hc,                    // 4
    int n_embd,                // 2560
    int hc_lr,                 // 320
    float eps,                 // 1e-6f
    qwen4_stream_t stream
);

// Hyper-Connection post-block combine (in-place on res_hc):
//   res_hc[m, c, d] += block_out[m, d] * inject_w[m, c]
// where inject_w[m, c] is the pre-scaled 2 * sigmoid(inj / hc) output of qwen4_hc_mix.
int qwen4_hc_combine(
    float* res_hc,         // [M, hc, n_embd] FP32 (in-place updated)
    const float* block_out,// [M, n_embd] FP32
    const float* inject_w, // [M, hc] FP32
    int M,
    int hc,                // 4
    int n_embd,            // 2560
    qwen4_stream_t stream
);

// Final output Hyper-Connection collapse before LM head (no inject weights).
int qwen4_output_hc_mix(
    const float* res_hc, // [M, hc, n_embd] FP32
    const float* w_norm, // [hc * n_embd] FP32
    const void* w_down,  // [hc_lr, hc * n_embd] in down_type
    int down_type,
    const void* w_up,    // [hc * n_embd, hc_lr] in up_type
    int up_type,
    float* out_embd,     // [M, n_embd] FP32
    void* workspace,     // >= qwen4_hc_mix_workspace_bytes(M, hc, n_embd, hc_lr)
    int M,
    int hc,              // 4
    int n_embd,          // 2560
    int hc_lr,           // 320
    float eps,           // 1e-6f
    qwen4_stream_t stream
);

// ============================================================================
// 2. Layer-1 PLE Gated Injection + Dilated Conv1D (qwen4exp.cpp:1093-1199)
// ============================================================================

// Exact PLE gated injection + causal dilated depthwise conv1d (kern=4, dilation=3, hist=9):
//   - key = w_ple_key @ ple_emb; value = w_ple_value @ ple_emb
//   - key_n = grouped_rmsnorm(key, w_norm_key); query_n = grouped_rmsnorm(hidden, w_norm_query)
//   - s = sum_d(key_n * query_n) / sqrt(n_embd)
//   - gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
//   - gated = value * gate (broadcast across hc streams)
//   - normalized = grouped_rmsnorm(gated, w_norm_conv)
//   - conv_out = silu(sum_{k=0..kern-1} w_conv1d[ch, k] * padded[t + hist - (kern-1-k)*dil, ch])
//   - out_hc = hidden + gated + conv_out (out_hc may alias hidden)
//   - conv_hist [hist, hc*n_embd] is updated in-place iff update_hist != 0.
//   - If norm_out_save_opt != NULL, writes `normalized` [M, hc*n_embd] for later commit.
//   - workspace: >= qwen4_ple_workspace_bytes(M, hc, n_embd).
int qwen4_ple_forward(
    const float* hidden,        // [M, hc, n_embd] FP32
    const float* ple_emb,       // [M, n_embd] FP32 (host-gathered 16x160)
    const void* w_ple_key,      // [hc * n_embd, n_embd] in key_type
    int key_type,               // QWEN4_TYPE_*
    const void* w_ple_value,    // [n_embd, n_embd] in val_type
    int val_type,               // QWEN4_TYPE_*
    const float* w_norm_key,    // [hc * n_embd] FP32
    const float* w_norm_query,  // [hc * n_embd] FP32
    const float* w_norm_conv,   // [hc * n_embd] FP32
    const void* w_conv1d,       // [hc * n_embd, kern] in conv_w_type (F32/F16/BF16)
    int conv_w_type,            // QWEN4_TYPE_F32 / F16 / BF16
    float* conv_hist,           // [(kern-1)*dilation, hc * n_embd] FP32
    float* out_hc,              // [M, hc, n_embd] FP32 (may alias hidden)
    float* norm_out_save_opt,   // optional [M, hc * n_embd] FP32 (for rollback-safe verify commit)
    void* workspace,            // >= qwen4_ple_workspace_bytes(M, hc, n_embd)
    int M,
    int hc,                     // 4
    int n_embd,                 // 2560
    int kern,                   // 4
    int dilation,               // 3
    float eps,                  // 1e-6f
    int update_hist,            // 1: update conv_hist in-place, 0: read-only conv_hist
    qwen4_stream_t stream
);

// Commits L accepted tokens from saved `norm_out` [M, hc_dim] into `conv_hist` [hist_len, hc_dim].
int qwen4_ple_conv_commit(
    float* conv_hist,      // [hist_len, hc_dim] FP32 (in-place updated)
    const float* norm_out, // [>= L, hc_dim] FP32
    int hc_dim,            // 10240
    int hist_len,          // 9
    int L,                 // >= 1
    qwen4_stream_t stream
);

// ============================================================================
// 3. 36L Gated DeltaNet (16K/48V/D=128, conv=4, SIGMOID output gate!)
//    Supports BOTH FP32 (exact parity) and optional FP16 S-state storage.
// ============================================================================

// Causal depthwise Conv1D (kern=4, hist=3) + SiLU for prefill (mutates conv_hist in-place).
int qwen4_deltanet_conv1d_prefill(
    const float* qkv_mixed, // [T, conv_dim] FP32
    const float* conv_w,    // [conv_dim, 4] FP32
    float* conv_hist,       // [3, conv_dim] FP32 (in-place updated)
    float* conv_out,        // [T, conv_dim] FP32
    int conv_dim,           // 10240
    int T,                  // >= 1
    qwen4_stream_t stream
);

// Causal depthwise Conv1D + SiLU for linear-chain decode / speculative verify (1 <= M <= 32).
// Updates conv_hist in-place iff update_hist != 0 (0 = rollback-safe verify).
int qwen4_deltanet_conv1d_decode(
    const float* qkv_mixed, // [M, conv_dim] FP32
    const float* conv_w,    // [conv_dim, 4] FP32
    float* conv_hist,       // [3, conv_dim] FP32
    float* conv_out,        // [M, conv_dim] FP32
    int conv_dim,           // 10240
    int M,                  // 1..32
    int update_hist,        // 1: mutate conv_hist, 0: read-only
    qwen4_stream_t stream
);

// Batched linear-chain Conv1D history commit across all n_layers (36) in ONE kernel launch.
int qwen4_deltanet_conv1d_commit_batched(
    float* conv_hist_all,          // [n_layers, hist_layer_stride] FP32
    const float* qkv_mixed_all,    // [n_layers, qkv_layer_stride] FP32
    int n_layers,                  // 36
    int conv_dim,                  // 10240
    size_t hist_layer_stride,      // floats between layers (e.g. 3 * 10240)
    size_t qkv_layer_stride,       // floats between layers (e.g. M_cap * 10240)
    int L,                         // 1..32 accepted prefix length
    qwen4_stream_t stream
);

// Gated DeltaNet prefill (Chunk-16 WY/UT WMMA for T >= 8, register-held for T < 8).
// Fuses RMSNorm(o, eps) * ssm_norm_w * SIGMOID(z_gate) (qwen4exp.cpp:408!).
//   - ssm_a: raw GGUF tensor (-exp(A_log), negative values).
//   - state: [48, 128, 128] FP32 (state_is_f16 == 0) or FP16 (state_is_f16 == 1).
int qwen4_deltanet_prefill(
    const float* conv_out,    // [T, 10240] FP32
    const float* z_gate,      // [T, 6144] FP32 (nullable -> skips norm+gate)
    const float* alpha_raw,   // [T, 48] FP32
    const float* beta_raw,    // [T, 48] FP32
    const float* ssm_dt_bias, // [48] FP32
    const float* ssm_a,       // [48] FP32 (-exp(A_log))
    const float* ssm_norm_w,  // [128] FP32
    void* state,              // [48, 128, 128] FP32 or FP16 (in-place updated)
    int state_is_f16,         // QWEN4_DN_STATE_F32 (0) or QWEN4_DN_STATE_F16 (1)
    float* core_out,          // [T, 6144] FP32
    int T,                    // >= 1
    float eps,                // 1e-6f
    qwen4_stream_t stream
);

// Gated DeltaNet linear-chain decode / rollback-safe verify (1 <= M <= 32).
// Loads state ONCE, steps 0..M-1 in FP32 registers, writes state back ONLY if update_state != 0.
// Fuses RMSNorm(o, eps) * ssm_norm_w * SIGMOID(z_gate).
int qwen4_deltanet_decode(
    const float* conv_out,    // [M, 10240] FP32
    const float* z_gate,      // [M, 6144] FP32 (nullable)
    const float* alpha_raw,   // [M, 48] FP32
    const float* beta_raw,    // [M, 48] FP32
    const float* ssm_dt_bias, // [48] FP32
    const float* ssm_a,       // [48] FP32
    const float* ssm_norm_w,  // [128] FP32
    void* state,              // [48, 128, 128] FP32 or FP16
    int state_is_f16,         // 0 = FP32, 1 = FP16
    float* core_out,          // [M, 6144] FP32
    int M,                    // 1..32
    float eps,                // 1e-6f
    int update_state,         // 1: write final S back, 0: read-only S (rollback-safe verify)
    qwen4_stream_t stream
);

// Batched linear-chain S-state replay commit of L accepted tokens (0..L-1) across all 36 layers.
int qwen4_deltanet_state_commit_batched(
    const float* conv_out_all,       // [n_layers, conv_out_layer_stride] FP32
    const float* alpha_raw_all,      // [n_layers, ab_layer_stride] FP32
    const float* beta_raw_all,       // [n_layers, ab_layer_stride] FP32
    const float* const* ssm_dt_ptrs, // [n_layers] device array of device ptrs to [48] FP32
    const float* const* ssm_a_ptrs,  // [n_layers] device array of device ptrs to [48] FP32
    void* states_all,                // [n_layers, state_layer_stride_elems] FP32 or FP16
    int state_is_f16,                // 0 = FP32, 1 = FP16
    int n_layers,                    // 36
    size_t conv_out_layer_stride,    // floats between layers
    size_t ab_layer_stride,          // floats between layers
    size_t state_layer_stride_elems, // elements (floats or halfs) between layers (>= 48*128*128)
    int L,                           // 1..32 accepted prefix length
    float eps,                       // 1e-6f
    qwen4_stream_t stream
);

// Async GPU snapshot copy for rollback-safe checkpointing of all n_layers DeltaNet S states.
int qwen4_deltanet_state_copy(
    void* dst_states,
    const void* src_states,
    int n_layers,
    int state_is_f16,
    qwen4_stream_t stream
);

// ============================================================================
// 4. 12L QSA Lightning Indexer (4x Pooled-Block Cache) + Sparse Top-2051 GQA
//    (24Q / 2KV / D=256, scale=1/16, IMRoPE n_rot=64 [11,11,10,0], base=1e7)
// ============================================================================

// QSA prep & cache store:
//   - Main GQA: deinterleaves q_full [M, 24*512] -> Q [M, 24, 256] + Gate [M, 24, 256],
//     applies per-head Q/K RMSNorm + partial IMRoPE (n_rot=64, [11,11,10,0], 1e7),
//     writes K, V into [max_ctx, 2, 256] cache at slots base_pos..base_pos+M-1 (F16 or Q8_0).
//   - Indexer (executed when q_idx_in != NULL):
//     - Applies per-head RMSNorm + IMRoPE (n_rot=64, [11,11,10,0], 1e7) to q_idx_in [M, 4, 128] -> q_idx_rot_out.
//     - Pools every newly completed 4-token block b (covering [4b..4b+3] across k_idx_tail + k_idx_raw_in):
//       mean(4 raw keys) -> RMSNorm(idx_k_norm_w) -> IMRoPE at position 4*b -> writes k_idx_pooled_cache[b].
//     - Updates k_idx_tail [3, 128] FP32 with trailing (base_pos + M) % 4 raw keys iff update_tail != 0.
int qwen4_qsa_prep_and_store(
    const float* q_full,         // [M, 12288] FP32 (interleaved [Q|gate] per head)
    const float* k_in,           // [M, 512] FP32 (2 KV heads x 256)
    const float* v_in,           // [M, 512] FP32 (2 KV heads x 256)
    const float* q_norm_w,       // [256] FP32
    const float* k_norm_w,       // [256] FP32
    const int32_t* pos_4d,       // optional [M, 4] device array; NULL -> sequential base_pos + t
    float* q_rot_out,            // [M, 24, 256] FP32
    float* gate_out,             // [M, 24, 256] FP32
    void* k_cache,               // [max_ctx, 2, 256] F16 or Q8_0
    void* v_cache,               // [max_ctx, 2, 256] F16 or Q8_0
    // Optional Indexer inputs/outputs (pass q_idx_in == NULL to skip):
    const float* q_idx_in,       // optional [M, 4, 128] FP32
    const float* k_idx_raw_in,   // optional [M, 128] FP32
    const float* idx_q_norm_w,   // optional [128] FP32
    const float* idx_k_norm_w,   // optional [128] FP32
    float* q_idx_rot_out,        // optional [M, 4, 128] FP32
    void* k_idx_pooled_cache,    // optional [max_blocks, 128] F16 or Q8_0
    float* k_idx_tail,           // optional [3, 128] FP32 (partial block raw history)
    int kv_type,                 // QWEN4_KV_F16 or QWEN4_KV_Q8_0
    int idx_kv_type,             // QWEN4_KV_F16 or QWEN4_KV_Q8_0
    int M,                       // >= 1
    int base_pos,                // >= 0
    float eps,                   // 1e-6f
    int update_tail,             // 1: update k_idx_tail in-place, 0: read-only tail
    qwen4_stream_t stream
);

// Commits accepted_len (1..M) raw indexer keys into k_idx_tail after rollback-safe verify.
int qwen4_qsa_idx_tail_commit(
    float* k_idx_tail,         // [3, 128] FP32 (in-place updated)
    const float* k_idx_raw_in, // [>= accepted_len, 128] FP32
    int base_pos,
    int accepted_len,          // >= 1
    qwen4_stream_t stream
);

// QSA Lightning Indexer exact Top-K pooled-block selector:
//   - For query token t (q_pos = base_pos + t):
//     n_complete = (q_pos + 1) / 4 complete pooled blocks [0..n_complete-1] are causal.
//   - Scores each causal block b via sum_{h=0..3} ReLU(q_idx_rot[t, h] . k_idx_pooled[b]).
//   - Selects exact top min(n_complete, top_k_blocks) block IDs (ties broken by smaller block ID)
//     in deterministic ascending block-ID order via 4-pass MSB radix-histogram selection.
//   - workspace: >= qwen4_qsa_indexer_workspace_bytes(M, (base_pos + M) / 4).
int qwen4_qsa_indexer_topk(
    const float* q_idx_rot,         // [M, 4, 128] FP32
    const void* k_idx_pooled_cache, // [max_blocks, 128] F16 or Q8_0
    int32_t* out_selected_blocks,   // [M, top_k_blocks] int32_t
    int32_t* out_n_selected,        // [M] int32_t
    void* workspace,                // [M * max_blocks] FP32 scratch
    int idx_kv_type,                // QWEN4_KV_F16 or QWEN4_KV_Q8_0
    int M,                          // >= 1
    int base_pos,                   // >= 0
    int top_k_blocks,               // 512 (2048 tokens)
    qwen4_stream_t stream
);

// QSA Sparse / Dense Causal GQA Attention (24Q / 2KV / D=256, scale=1/16, fused * sigmoid(gate)):
//   - If selected_blocks_opt == NULL (or base_pos + M <= top_k_blocks * 4 + 3):
//     runs exact dense causal attention (WMMA prefill for M >= 16, 12-head-shared Split-K for M < 16).
//   - Otherwise: attends strictly to the causal selected 4-token blocks
//     selected_blocks_opt[t, 0..n_selected_opt[t]-1] PLUS the current partial tail
//     [4 * ((q_pos + 1) / 4) .. q_pos] (0..3 tokens -> up to 2051 total tokens!).
//   - workspace_opt: >= qwen4_qsa_attn_workspace_bytes(M) (NULL -> single-split fallback).
int qwen4_qsa_sparse_attn(
    const float* q_rot,                 // [M, 24, 256] FP32
    const float* gate_opt,              // optional [M, 24, 256] FP32 (fuses * sigmoid(gate))
    const void* k_cache,                // [max_ctx, 2, 256] F16 or Q8_0
    const void* v_cache,                // [max_ctx, 2, 256] F16 or Q8_0
    const int32_t* selected_blocks_opt, // optional [M, top_k_blocks] int32_t
    const int32_t* n_selected_opt,      // optional [M] int32_t
    float* attn_out,                    // [M, 24, 256] FP32
    void* workspace_opt,                // optional Split-K scratch
    size_t workspace_bytes,
    int kv_type,                        // QWEN4_KV_F16 or QWEN4_KV_Q8_0
    int M,                              // >= 1
    int base_pos,                       // >= 0
    int top_k_blocks,                   // 512
    qwen4_stream_t stream
);

// ============================================================================
// 5. HIP-Graph-Safe M=1 Device-Pos QSA Variants (fixed launch topology across pos!)
//    Bit-identical math to non-graph QSA functions above, reading `base_pos = *d_pos`
//    from device memory so a single captured hipGraphExec_t replays across pos.
// ============================================================================
int qwen4_qsa_prep_and_store_graph(
    const float* q_full,         // optional [1, 12288] FP32 (NULL -> indexer-only for Turbo4)
    const float* k_in,           // [1, 512] FP32
    const float* v_in,           // [1, 512] FP32
    const float* q_norm_w,       // [256] FP32
    const float* k_norm_w,       // [256] FP32
    const int32_t* pos_4d,       // optional [1, 4] device array; NULL -> sequential *d_pos
    float* q_rot_out,            // [1, 24, 256] FP32
    float* gate_out,             // [1, 24, 256] FP32
    void* k_cache,               // [max_ctx, 2, 256] F16 or Q8_0
    void* v_cache,               // [max_ctx, 2, 256] F16 or Q8_0
    const float* q_idx_in,       // optional [1, 4, 128] FP32 (NULL -> skip indexer)
    const float* k_idx_raw_in,   // optional [1, 128] FP32
    const float* idx_q_norm_w,   // optional [128] FP32
    const float* idx_k_norm_w,   // optional [128] FP32
    float* q_idx_rot_out,        // optional [1, 4, 128] FP32
    void* k_idx_pooled_cache,    // optional [max_blocks, 128] F16 or Q8_0
    float* k_idx_tail,           // optional [3, 128] FP32
    int kv_type,                 // QWEN4_KV_F16 or QWEN4_KV_Q8_0
    int idx_kv_type,             // QWEN4_KV_F16 or QWEN4_KV_Q8_0
    const int32_t* d_pos,        // device pointer to single int32_t base_pos (>= 0), M=1 fixed
    float eps,                   // 1e-6f
    int update_tail,             // 1: update k_idx_tail in-place, 0: read-only tail
    qwen4_stream_t stream
);

int qwen4_qsa_indexer_topk_graph(
    const float* q_idx_rot,         // [1, 4, 128] FP32
    const void* k_idx_pooled_cache, // [max_blocks, 128] F16 or Q8_0
    int32_t* out_selected_blocks,   // [1, top_k_blocks] int32_t
    int32_t* out_n_selected,        // [1] int32_t
    void* workspace,                // >= qwen4_qsa_indexer_workspace_bytes(1, max_blocks)
    int idx_kv_type,                // QWEN4_KV_F16 or QWEN4_KV_Q8_0
    const int32_t* d_pos,           // device pointer to single int32_t base_pos (>= 0), M=1 fixed
    int top_k_blocks,               // 512 (2048 tokens)
    qwen4_stream_t stream
);

int qwen4_qsa_sparse_attn_graph(
    const float* q_rot,                 // [1, 24, 256] FP32
    const float* gate_opt,              // optional [1, 24, 256] FP32 (fuses * sigmoid(gate))
    const void* k_cache,                // [max_ctx, 2, 256] F16 or Q8_0
    const void* v_cache,                // [max_ctx, 2, 256] F16 or Q8_0
    const int32_t* selected_blocks_opt, // optional [1, top_k_blocks] int32_t (required if use_sparse != 0)
    const int32_t* n_selected_opt,      // optional [1] int32_t (required if use_sparse != 0)
    float* attn_out,                    // [1, 24, 256] FP32
    void* workspace_opt,                // Split-K scratch (required if fixed_n_splits > 1)
    size_t workspace_bytes,
    int kv_type,                        // QWEN4_KV_F16 or QWEN4_KV_Q8_0
    const int32_t* d_pos,               // device pointer to single int32_t base_pos (>= 0), M=1 fixed
    int top_k_blocks,                   // 512
    int use_sparse,                     // 0: dense causal [0..*d_pos], 1: sparse selected_blocks + tail
    int fixed_n_splits,                 // 1..QSA_MAX_SPLITS (e.g. 1 for <256, 20 for >=256)
    qwen4_stream_t stream
);

// ============================================================================
// 6. Paged KV (page_size=64 -> 16 pooled indexer blocks/page) & Batched B<=8 APIs
//    Unified across BOTH replayable B=1 HIP Graph (`graph_rest`) AND B=2..8 decode!
// ============================================================================

// Batched Layer-1 PLE gated injection + fused dilated Conv1D & hist shift for B=1..8 seqs.
int qwen4_ple_forward_batched(
    const float* hidden,           // [B, hc, n_embd] FP32
    const float* ple_emb,          // [B, n_embd] FP32
    const void* w_ple_key,         // [hc * n_embd, n_embd]
    int key_type,
    const void* w_ple_value,       // [n_embd, n_embd]
    int val_type,
    const float* w_norm_key,       // [hc * n_embd] FP32
    const float* w_norm_query,     // [hc * n_embd] FP32
    const float* w_norm_conv,      // [hc * n_embd] FP32
    const void* w_conv1d,          // [hc * n_embd, kern]
    int conv_w_type,
    float* conv_hist_pool,         // [max_slots, hist, hc * n_embd] FP32
    size_t hist_slot_stride_floats,
    const int32_t* d_slot_ids,     // [B] active recurrent slot per seq
    float* out_hc,                 // [B, hc, n_embd] FP32 (may alias hidden)
    void* workspace,               // >= qwen4_ple_workspace_bytes(B, hc, n_embd)
    int B,                         // 1..8
    int hc,                        // 4
    int n_embd,                    // 2560
    int kern,                      // 4
    int dilation,                  // 3
    float eps,                     // 1e-6f
    int update_hist,               // 1: mutate per-slot hist, 0: read-only
    qwen4_stream_t stream
);

// Batched 36L Gated DeltaNet Conv1D + SiLU (1 independent token per seq, B=1..8).
int qwen4_deltanet_conv1d_batched(
    const float* qkv_mixed,        // [B, conv_dim] FP32
    const float* conv_w,           // [conv_dim, 4] FP32
    float* conv_hist_pool,         // [max_slots, 36, 3, conv_dim] FP32
    size_t hist_slot_stride_floats,
    size_t hist_layer_off_floats,
    const int32_t* d_slot_ids,     // [B]
    float* conv_out,               // [B, conv_dim] FP32
    int conv_dim,                  // 10240
    int B,                         // 1..8
    int update_hist,
    qwen4_stream_t stream
);

// Batched 36L Gated DeltaNet S-matrix recurrence + fused RMSNorm * sigmoid(z) (B=1..8).
int qwen4_deltanet_decode_batched(
    const float* conv_out,         // [B, 10240] FP32
    const float* z_gate,           // [B, 6144] FP32 (nullable)
    const float* alpha_raw,        // [B, 48] FP32
    const float* beta_raw,         // [B, 48] FP32
    const float* ssm_dt_bias,      // [48] FP32
    const float* ssm_a,            // [48] FP32
    const float* ssm_norm_w,       // [128] FP32
    void* state_pool,              // [max_slots, 36, 48, 128, 128] FP32 or FP16
    size_t state_slot_stride_bytes,
    size_t state_layer_off_bytes,
    const int32_t* d_slot_ids,     // [B]
    int state_is_f16,              // 0 = FP32, 1 = FP16
    float* core_out,               // [B, 6144] FP32
    int B,                         // 1..8
    float eps,                     // 1e-6f
    int update_state,
    qwen4_stream_t stream
);

// Single-sequence Paged QSA prep & store (prefill & speculative verify M >= 1).
int qwen4_qsa_prep_and_store_paged(
    const float* q_full,             // optional [M, 12288] FP32 (NULL -> indexer-only for Turbo4)
    const float* k_in,               // [M, 512] FP32
    const float* v_in,               // [M, 512] FP32
    const float* q_norm_w,           // [256] FP32
    const float* k_norm_w,           // [256] FP32
    const int32_t* pos_4d,           // optional [M, 4]
    float* q_rot_out,                // [M, 24, 256] FP32
    float* gate_out,                 // [M, 24, 256] FP32
    void* k_cache,                   // [num_pages * 64, 2, 256] F16 or Q8_0
    void* v_cache,                   // [num_pages * 64, 2, 256] F16 or Q8_0
    const int32_t* d_block_table,    // [num_seq_pages] physical page IDs
    const float* q_idx_in,           // optional [M, 4, 128] FP32
    const float* k_idx_raw_in,       // optional [M, 128] FP32
    const float* idx_q_norm_w,       // optional [128] FP32
    const float* idx_k_norm_w,       // optional [128] FP32
    float* q_idx_rot_out,            // optional [M, 4, 128] FP32
    void* k_idx_pooled_cache,        // optional [num_pages * 16, 128] F16 or Q8_0
    float* k_idx_tail,               // optional [3, 128] FP32 (slot-specific tail)
    int kv_type,
    int idx_kv_type,
    int M,
    int base_pos,
    float eps,
    int update_tail,
    qwen4_stream_t stream
);

// Batched B=1..8 Paged QSA prep & store (also serves replayable B=1 HIP Graph!).
int qwen4_qsa_prep_and_store_batched(
    const float* q_full,             // optional [B, 12288] FP32 (NULL -> indexer-only for Turbo4)
    const float* k_in,               // [B, 512] FP32
    const float* v_in,               // [B, 512] FP32
    const float* q_norm_w,           // [256] FP32
    const float* k_norm_w,           // [256] FP32
    float* q_rot_out,                // [B, 24, 256] FP32
    float* gate_out,                 // [B, 24, 256] FP32
    void* k_cache,                   // [num_pages * 64, 2, 256] F16 or Q8_0
    void* v_cache,                   // [num_pages * 64, 2, 256] F16 or Q8_0
    const int32_t* d_block_tables,   // [B, max_pages_per_seq]
    int max_pages_per_seq,
    const int32_t* d_pos,            // [B] per-seq logical pos
    const int32_t* d_slot_ids,       // [B] per-seq recurrent slot ID
    const float* q_idx_in,           // optional [B, 4, 128] FP32
    const float* k_idx_raw_in,       // optional [B, 128] FP32
    const float* idx_q_norm_w,       // optional [128] FP32
    const float* idx_k_norm_w,       // optional [128] FP32
    float* q_idx_rot_out,            // optional [B, 4, 128] FP32
    void* k_idx_pooled_cache,        // optional [num_pages * 16, 128] F16 or Q8_0
    float* k_idx_tail_pool,          // optional [max_slots, 12, 3, 128] FP32
    size_t tail_slot_stride_floats,
    size_t tail_layer_off_floats,
    int kv_type,
    int idx_kv_type,
    int B,                           // 1..8
    float eps,
    int update_tail,
    qwen4_stream_t stream
);

// Single-sequence Paged Lightning Indexer Top-K (prefill & verify M >= 1).
int qwen4_qsa_indexer_topk_paged(
    const float* q_idx_rot,
    const void* k_idx_pooled_cache,
    const int32_t* d_block_table,
    int32_t* out_selected_blocks,
    int32_t* out_n_selected,
    void* workspace,
    int idx_kv_type,
    int M,
    int base_pos,
    int top_k_blocks,
    qwen4_stream_t stream
);

// Batched B=1..8 Paged Lightning Indexer Top-K (handles mixed short+long seqs & B=1 HIP Graph!).
int qwen4_qsa_indexer_topk_batched(
    const float* q_idx_rot,          // [B, 4, 128] FP32
    const void* k_idx_pooled_cache,  // [num_pages * 16, 128]
    const int32_t* d_block_tables,   // [B, max_pages_per_seq]
    int max_pages_per_seq,
    const int32_t* d_pos,            // [B]
    int32_t* out_selected_blocks,    // [B, top_k_blocks]
    int32_t* out_n_selected,         // [B]
    void* workspace,                 // >= B * score_row_stride * sizeof(float)
    int score_row_stride,            // fixed stride >= max_ctx / 4 (e.g. max_idx_blocks)
    int idx_kv_type,
    int B,                           // 1..8
    int top_k_blocks,                // 512
    qwen4_stream_t stream
);

// Single-sequence Paged QSA Sparse/Dense GQA Attention (F16 / Q8_0, prefill & verify M >= 1).
int qwen4_qsa_sparse_attn_paged(
    const float* q_rot,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* d_block_table,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    int M,
    int base_pos,
    int top_k_blocks,
    qwen4_stream_t stream
);

// Batched B=1..8 Paged QSA Sparse/Dense GQA Attention (F16 / Q8_0, also serves B=1 HIP Graph!).
int qwen4_qsa_sparse_attn_batched(
    const float* q_rot,              // [B, 24, 256]
    const float* gate_opt,           // optional [B, 24, 256]
    const void* k_cache,             // [num_pages * 64, 2, 256]
    const void* v_cache,             // [num_pages * 64, 2, 256]
    const int32_t* d_block_tables,   // [B, max_pages_per_seq]
    int max_pages_per_seq,
    const int32_t* d_pos,            // [B]
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    float* attn_out,                 // [B, 24, 256]
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    int B,                           // 1..8
    int top_k_blocks,                // 512
    int use_sparse,                  // 0: dense causal, 1: sparse selected_blocks + tail
    int fixed_n_splits,              // 1..QSA_MAX_SPLITS
    qwen4_stream_t stream
);

// HIP-Graph-safe exact GPU Top-256 candidate extractor for stochastic sampling (B = 1..8).
// d_sample_params: [B * 2] FP32 interleaved (temp, thresh_delta <= 0).
// d_out_packed: [B * 516] uint32_t per row:
//   [0]=max_logit bits, [1]=argmax_id, [2]=sum_exp bits, [3]=cand_count (>256 => overflow),
//   [4..260]=cand_ids, [260..516]=cand_vals bits.
#define QWEN4_SAMPLE_TOP256_CAP       256
#define QWEN4_SAMPLE_TOP256_SPLITS    32
#define QWEN4_SAMPLE_TOP256_ROW_WORDS 516

int qwen4_logits_sample_top256_batched(
    const float* d_logits,          // [B, V] FP32
    const float* d_sample_params,   // [B * 2] FP32 (temp, thresh_delta)
    float* d_part_max,              // [B * 32] FP32 scratch
    uint32_t* d_part_argmax,        // [B * 32] uint32_t scratch
    uint32_t* d_out_packed,         // [B * 516] uint32_t packed output
    int B,                          // 1..8
    int V,                          // vocab
    qwen4_stream_t stream
);

#ifdef __cplusplus
}
#endif
