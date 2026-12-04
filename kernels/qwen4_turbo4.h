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
// Qwen4-35B-A3B QSA TurboQuant4 Constants (16Q / 2KV / GQA=8 / D=256, 136 B/head)
// ============================================================================
// 262,144 ctx x 10 QSA layers x 2 KV heads x (136 K + 136 V) = 1.33 GiB KV
// (+ 0.16 GiB pooled indexer K + 0.06 GiB 30L F32 DeltaNet = ~1.55 GiB total!)
#define QWEN4M_KV_TURBO4               2
#define QWEN4M_TURBO4_Q_HEADS          16
#define QWEN4M_TURBO4_KV_HEADS         2
#define QWEN4M_TURBO4_HEAD_DIM         256
#define QWEN4M_TURBO4_HEAD_BYTES       136
#define QWEN4M_TURBO4_PARAM_COUNT      66094
#define QWEN4M_TURBO4_MAX_SPLITS       32
#define QWEN4M_TURBO4_MAX_TREE_NODES   32

// Bytes per single token slot in K (or V) cache for one QSA layer: 2 * 136 = 272 B.
size_t qwen4m_turbo4_kv_slot_bytes(void);

// Device scratch workspace size for Split-K Sparse/Dense TurboQuant4 QSA attention.
size_t qwen4m_turbo4_attn_workspace_bytes(int max_m);

// ============================================================================
// 1. QSA Prep, Q Rotation/Projection & TurboQuant4 KV Encoding (16Q / 2KV / D=256)
//    - q_full [M, 8192] is interleaved per head: head h has Q[256] then Gate[256]
//    - Partial IMROPE: NeoX half-split dims 0..64 (half_rot=32), freq_base=1e7,
//      sections=[11, 11, 10, 0], is_imrope=true (standard partial RoPE64 for text)
//    - WHT rotation R(x) = H * diag(D2) * H * diag(D1) * x (scale 1/16 per H)
//    - K packet (136 B): [0..4] f32 key_norm, [4..8] f32 residual_norm,
//                        [8..104] 256 x 3-bit LSB-packed codes,
//                        [104..136] 256 x 1-bit QJL signs sign(S @ residual >= 0)
//    - V packet (136 B): [0..4] f32 value_norm, [4..8] 0.0f,
//                        [8..136] 256 x 4-bit codes (lo | hi << 4)
//    - tq_params [66094] FP32: exact table from crate::turboquant::parameters()
// ============================================================================

int qwen4m_turbo4_qsa_prep_and_store(
    const float* q_full,    // [M, 8192] FP32 (interleaved [Q|gate] per head)
    const float* k_in,      // [M, 512] FP32 (2 KV heads x 256)
    const float* v_in,      // [M, 512] FP32 (2 KV heads x 256)
    const float* q_norm_w,  // [256] FP32 (pre-folded 1+w)
    const float* k_norm_w,  // [256] FP32 (pre-folded 1+w)
    const int32_t* pos_4d,  // optional [M, 4] device array; NULL -> sequential base_pos + t
    const float* tq_params, // [66094] FP32 TurboQuant4 parameter table on GPU
    float* q_rot_out,       // [M, 16, 256] FP32 (R(Q_rope))
    float* q_proj_out,      // [M, 16, 256] FP32 (S @ R(Q_rope))
    float* gate_out,        // [M, 16, 256] FP32
    void* k_cache,          // [max_ctx, 2, 136] uint8_t K packets
    void* v_cache,          // [max_ctx, 2, 136] uint8_t V packets
    int M,                  // >= 1
    int base_pos,           // >= 0
    float eps,              // 1e-6f
    qwen4m_stream_t stream
);

// Standalone query WHT rotation + QJL projection:
//   q_rot_out  = R(q_in)       (may alias q_in)
//   q_proj_out = S @ q_rot_out (must not alias q_in / q_rot_out)
int qwen4m_turbo4_rotate_q(
    const float* q_in,      // [n_tokens, n_head, 256] FP32
    const float* tq_params, // [66094] FP32
    float* q_rot_out,       // [n_tokens, n_head, 256] FP32
    float* q_proj_out,      // [n_tokens, n_head, 256] FP32
    int n_tokens,
    int n_head,             // 16
    qwen4m_stream_t stream
);

// ============================================================================
// 2. Race-Free Batched TurboQuant4 KV Compaction Commit (10 QSA layers, 2 KV heads)
// ============================================================================
int qwen4m_turbo4_kv_commit_batched(
    void* k_cache_all,             // [n_layers, kv_layer_stride_bytes]
    void* v_cache_all,             // [n_layers, kv_layer_stride_bytes]
    const int32_t* accepted_nodes, // [L] device array
    int n_layers,                  // 10 (or 11 with MTP)
    size_t kv_layer_stride_bytes,  // bytes between layers
    int base_pos,
    int L,                         // 1..32
    qwen4m_stream_t stream
);

// ============================================================================
// 3. Sparse Block-Indexed & Dense Causal TurboQuant4 QSA Attention
//    (16Q / 2KV / GQA=8 / D=256, scale=1/16, 8-head-shared Split-K, fused * sigmoid(gate))
// ============================================================================
//   - If selected_blocks_opt == NULL (or base_pos + M <= top_k_blocks * 4 + 3):
//     runs exact dense causal TurboQuant4 attention over [0..q_pos]
//     (2-token x 8-head = 16-row FP16 WMMA prefill for M > 8, 8-wave Split-K for M <= 8).
//   - Otherwise: attends strictly to the causal selected 4-token blocks
//     selected_blocks_opt[m, 0..n_selected_opt[m]-1] (from qwen4m_qsa_indexer_topk)
//     PLUS the current partial tail [4 * ((q_pos + 1) / 4) .. q_pos] (0..3 tokens -> <= 2051 tok).
//   - Accumulates in pure FP32 rotated space across all 8 GQA heads sharing every
//     4-token block's K+V packets in LDS, applies inverse WHT R^{-1} ONCE in epilogue,
//     and fuses * sigmoid(gate_opt) when gate_opt != NULL.
int qwen4m_turbo4_qsa_sparse_attn(
    const float* q_rot,                 // [M, 16, 256] FP32 (R(Q_rope))
    const float* q_proj,                // [M, 16, 256] FP32 (S @ R(Q_rope))
    const float* gate_opt,              // optional [M, 16, 256] FP32
    const void* k_cache,                // [max_ctx, 2, 136] uint8_t K packets
    const void* v_cache,                // [max_ctx, 2, 136] uint8_t V packets
    const int32_t* selected_blocks_opt, // optional [M, top_k_blocks] int32_t
    const int32_t* n_selected_opt,      // optional [M] int32_t
    const float* tq_params,             // [66094] FP32
    float* attn_out,                    // [M, 16, 256] FP32
    void* workspace_opt,                // optional Split-K scratch (>= workspace_bytes)
    size_t workspace_bytes,
    int M,                              // >= 1
    int base_pos,                       // >= 0
    int top_k_blocks,                   // 512
    qwen4m_stream_t stream
);

// ============================================================================
// 4. HIP-Graph-Safe M=1 Device-Pos Variants (fixed launch topology across pos!)
//    Identical math to non-graph functions above, reading `base_pos = *d_pos`
//    from device memory so a single captured hipGraphExec_t replays across pos.
// ============================================================================
int qwen4m_turbo4_qsa_prep_and_store_graph(
    const float* q_full,    // [1, 8192] FP32 (interleaved [Q|gate] per head)
    const float* k_in,      // [1, 512] FP32 (2 KV heads x 256)
    const float* v_in,      // [1, 512] FP32 (2 KV heads x 256)
    const float* q_norm_w,  // [256] FP32
    const float* k_norm_w,  // [256] FP32
    const int32_t* pos_4d,  // optional [1, 4] device array; NULL -> sequential *d_pos
    const float* tq_params, // [66094] FP32 TurboQuant4 parameter table on GPU
    float* q_rot_out,       // [1, 16, 256] FP32 (R(Q_rope))
    float* q_proj_out,      // [1, 16, 256] FP32 (S @ R(Q_rope))
    float* gate_out,        // [1, 16, 256] FP32
    void* k_cache,          // [max_ctx, 2, 136] uint8_t K packets
    void* v_cache,          // [max_ctx, 2, 136] uint8_t V packets
    const int32_t* d_pos,   // device pointer to single int32_t base_pos (>= 0), M=1 fixed
    float eps,              // 1e-6f
    qwen4m_stream_t stream
);

int qwen4m_turbo4_qsa_sparse_attn_graph(
    const float* q_rot,                 // [1, 16, 256] FP32 (R(Q_rope))
    const float* q_proj,                // [1, 16, 256] FP32 (S @ R(Q_rope))
    const float* gate_opt,              // optional [1, 16, 256] FP32
    const void* k_cache,                // [max_ctx, 2, 136] uint8_t K packets
    const void* v_cache,                // [max_ctx, 2, 136] uint8_t V packets
    const int32_t* selected_blocks_opt, // optional [1, top_k_blocks] int32_t (required if use_sparse != 0)
    const int32_t* n_selected_opt,      // optional [1] int32_t (required if use_sparse != 0)
    const float* tq_params,             // [66094] FP32
    float* attn_out,                    // [1, 16, 256] FP32
    void* workspace_opt,                // Split-K scratch (required if fixed_n_splits > 1)
    size_t workspace_bytes,
    const int32_t* d_pos,               // device pointer to single int32_t base_pos (>= 0), M=1 fixed
    int top_k_blocks,                   // 512
    int use_sparse,                     // 0: dense causal [0..*d_pos], 1: sparse selected_blocks + tail
    int fixed_n_splits,                 // 1..QWEN4M_TURBO4_MAX_SPLITS (e.g. 1 for <256, 16 for >=256)
    qwen4m_stream_t stream
);

// HIP-Graph-Safe M=2..8 Linear-Verify Device-Pos Variants (reads base_pos = *d_pos on GPU!)
int qwen4m_turbo4_qsa_prep_and_store_verify_graph(
    const float* q_full,    // [M, 8192] FP32
    const float* k_in,      // [M, 512] FP32
    const float* v_in,      // [M, 512] FP32
    const float* q_norm_w,  // [256] FP32
    const float* k_norm_w,  // [256] FP32
    const int32_t* pos_4d,  // optional [M, 4]; NULL -> sequential *d_pos + m
    const float* tq_params, // [66094] FP32
    float* q_rot_out,       // [M, 16, 256] FP32
    float* q_proj_out,      // [M, 16, 256] FP32
    float* gate_out,        // [M, 16, 256] FP32
    void* k_cache,          // [max_ctx, 2, 136] uint8_t
    void* v_cache,          // [max_ctx, 2, 136] uint8_t
    const int32_t* d_pos,   // device pointer to single int32_t base_pos (>= 0)
    int M,                  // 1..8
    float eps,              // 1e-6f
    qwen4m_stream_t stream
);

int qwen4m_turbo4_qsa_sparse_attn_verify_graph(
    const float* q_rot,                 // [M, 16, 256] FP32
    const float* q_proj,                // [M, 16, 256] FP32
    const float* gate_opt,              // optional [M, 16, 256] FP32
    const void* k_cache,                // [max_ctx, 2, 136] uint8_t
    const void* v_cache,                // [max_ctx, 2, 136] uint8_t
    const int32_t* selected_blocks_opt, // optional [M, top_k_blocks]
    const int32_t* n_selected_opt,      // optional [M]
    const float* tq_params,             // [66094] FP32
    float* attn_out,                    // [M, 16, 256] FP32
    void* workspace_opt,                // Split-K scratch (required if fixed_n_splits > 1)
    size_t workspace_bytes,
    const int32_t* d_pos,               // device pointer to single int32_t base_pos (>= 0)
    int M,                              // 1..8
    int top_k_blocks,                   // 512
    int use_sparse,                     // 0 or 1
    int fixed_n_splits,                 // 1..QWEN4M_TURBO4_MAX_SPLITS (M-independent!)
    qwen4m_stream_t stream
);

// ============================================================================
// 5. Paged KV (page_size=64) & Batched B=1..8 TurboQuant4 QSA Variants
// ============================================================================
int qwen4m_turbo4_qsa_prep_and_store_paged(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* pos_4d,
    const float* tq_params,
    float* q_rot_out,
    float* q_proj_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const int32_t* d_block_table,
    int M,
    int base_pos,
    float eps,
    qwen4m_stream_t stream
);

int qwen4m_turbo4_qsa_prep_and_store_batched(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const float* tq_params,
    float* q_rot_out,
    float* q_proj_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const int32_t* d_block_tables,
    int max_pages_per_seq,
    const int32_t* d_pos,
    int B,
    float eps,
    qwen4m_stream_t stream
);

int qwen4m_turbo4_qsa_sparse_attn_paged(
    const float* q_rot,
    const float* q_proj,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* d_block_table,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int M,
    int base_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
);

int qwen4m_turbo4_qsa_sparse_attn_batched(
    const float* q_rot,
    const float* q_proj,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* d_block_tables,
    int max_pages_per_seq,
    const int32_t* d_pos,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int B,
    int top_k_blocks,
    int use_sparse,
    int fixed_n_splits,
    qwen4m_stream_t stream
);

#ifdef __cplusplus
}
#endif
