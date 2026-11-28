#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque HIP stream handle (matches hipStream_t / *mut c_void in Rust FFI and qwen38_ops.h).
#ifndef QWEN38_STREAM_T_DEFINED
#define QWEN38_STREAM_T_DEFINED
typedef void* qwen38_stream_t;
#endif

// ============================================================================
// Constants & Layout / Workspace Helpers (host-side pure calculations)
// ============================================================================
#ifndef QWEN38_KV_TURBO4
#define QWEN38_KV_TURBO4               2
#endif

#define QWEN38_TURBO4_HEAD_DIM         256
#define QWEN38_TURBO4_HEAD_BYTES       136
#define QWEN38_TURBO4_PARAM_COUNT      66094
#define QWEN38_TURBO4_MAX_SPLITS       64
#define QWEN38_TURBO4_MAX_TREE_NODES   32

// Bytes per single token slot in K (or V) cache for one full-attention layer.
// Returns n_head_kv * 136 (544 bytes for 4 KV heads).
size_t qwen38_turbo4_kv_slot_bytes(int n_head_kv);

// Device scratch workspace size for Split-K Flash-Decoding tree attention
// (supports up to QWEN38_TURBO4_MAX_SPLITS = 64 splits for high CU occupancy at 250K ctx).
size_t qwen38_turbo4_tree_attn_workspace_bytes(int max_m, int n_head, int head_dim);

// ============================================================================
// 1. Prep, Q Rotation/Projection & KV Packet Encoding (24 Q / 4 KV, D=256)
//    - q_full [T, 12288] is interleaved per head: head h has Q[256] then Gate[256]
//    - Partial IMROPE: NeoX half-split dims 0..64 (half_rot=32), freq_base=1e7,
//      sections=[11, 11, 10, 0], is_imrope=true
//    - WHT rotation R(x) = H * diag(D2) * H * diag(D1) * x (scale 1/16 per H)
//    - K packet (136 B): [0..4] f32 key_norm, [4..8] f32 residual_norm,
//                        [8..104] 256 x 3-bit LSB-packed codes,
//                        [104..136] 256 x 1-bit QJL signs sign(S @ residual >= 0)
//    - V packet (136 B): [0..4] f32 value_norm, [4..8] 0.0f,
//                        [8..136] 256 x 4-bit codes (lo | hi << 4)
//    - tq_params [66094] FP32: exact table from crate::turboquant::parameters()
// ============================================================================

// Prefill prep for TurboQuant4:
//   - Deinterleaves q_full -> Q + gate_out [T, 24, 256]
//   - Applies QK-norm (eps=1e-6) + partial IMROPE (pos_4d == NULL -> sequential base_pos + t)
//   - Outputs WHT-rotated q_rot_out = R(Q_rope) [T, 24, 256]
//     and QJL-projected q_proj_out = S @ R(Q_rope) [T, 24, 256]
//   - Encodes R(K_rope) and R(V) packets (136 B/head) into k_cache and v_cache at base_pos..base_pos+T-1
int qwen38_attn_prep_prefill_turbo4(
    const float* q_full,    // [T, 12288] FP32
    const float* k_in,      // [T, 1024] FP32
    const float* v_in,      // [T, 1024] FP32
    const float* q_norm_w,  // [256] FP32
    const float* k_norm_w,  // [256] FP32
    const int32_t* pos_4d,  // optional [T, 4] device array; NULL -> sequential base_pos + t
    const float* tq_params, // [66094] FP32 TurboQuant parameter table on GPU
    float* q_rot_out,       // [T, 24, 256] FP32 (R(Q_rope))
    float* q_proj_out,      // [T, 24, 256] FP32 (S @ R(Q_rope))
    float* gate_out,        // [T, 24, 256] FP32
    void* k_cache,          // [max_ctx, 4, 136] uint8_t K packets
    void* v_cache,          // [max_ctx, 4, 136] uint8_t V packets
    int T,                  // >= 1
    int base_pos,           // >= 0
    float eps,              // 1e-6f
    qwen38_stream_t stream
);

// Tree verify prep for TurboQuant4 (1 <= M <= 32).
// Writes temporary tree K/V packets at slots base_pos..base_pos+M-1 using pos_4d [M, 4],
// and outputs q_rot_out = R(Q_rope), q_proj_out = S @ R(Q_rope), and gate_out.
int qwen38_attn_prep_tree_turbo4(
    const float* q_full,    // [M, 12288] FP32
    const float* k_in,      // [M, 1024] FP32
    const float* v_in,      // [M, 1024] FP32
    const float* q_norm_w,  // [256] FP32
    const float* k_norm_w,  // [256] FP32
    const int32_t* pos_4d,  // [M, 4] device array (NULL -> base_pos + m)
    const float* tq_params, // [66094] FP32 TurboQuant parameter table on GPU
    float* q_rot_out,       // [M, 24, 256] FP32 (R(Q_rope))
    float* q_proj_out,      // [M, 24, 256] FP32 (S @ R(Q_rope))
    float* gate_out,        // [M, 24, 256] FP32
    void* k_cache,          // [max_ctx, 4, 136] uint8_t K packets
    void* v_cache,          // [max_ctx, 4, 136] uint8_t V packets
    int M,                  // 1 <= M <= 32
    int base_pos,           // >= 0
    float eps,              // 1e-6f
    qwen38_stream_t stream
);

// Standalone query WHT rotation + QJL projection:
// Given already-RoPE'd Q [n_tokens, n_head, 256], computes:
//   q_rot_out  = R(q_in)       [n_tokens, n_head, 256] (may alias q_in)
//   q_proj_out = S @ q_rot_out [n_tokens, n_head, 256] (must not alias q_in / q_rot_out)
int qwen38_turbo4_rotate_q(
    const float* q_in,      // [n_tokens, n_head, 256] FP32
    const float* tq_params, // [66094] FP32
    float* q_rot_out,       // [n_tokens, n_head, 256] FP32
    float* q_proj_out,      // [n_tokens, n_head, 256] FP32
    int n_tokens,           // >= 1
    int n_head,             // 24
    qwen38_stream_t stream
);

// ============================================================================
// 2. Race-Free KV Tree Commit (136 B/head = 34 x uint32_t register-buffered)
// ============================================================================

// Compacts accepted TurboQuant4 KV chain slots (base_pos + accepted_nodes[k] -> base_pos + k)
// for a single full-attention layer.
int qwen38_kv_tree_commit_turbo4(
    void* k_cache,
    void* v_cache,
    const int32_t* accepted_nodes, // [L] device array
    int base_pos,
    int L,                         // 1 <= L <= 32
    qwen38_stream_t stream
);

// Batched race-free TurboQuant4 KV compaction across all n_layers (16) layers in ONE launch.
int qwen38_kv_tree_commit_batched_turbo4(
    void* k_cache_all,             // [n_layers, kv_layer_stride_bytes]
    void* v_cache_all,             // [n_layers, kv_layer_stride_bytes]
    const int32_t* accepted_nodes, // [L] device array
    int n_layers,                  // 16
    size_t kv_layer_stride_bytes,  // bytes between layers
    int base_pos,
    int L,                         // 1 <= L <= 32
    qwen38_stream_t stream
);

// ============================================================================
// 3. Causal GQA-Tiled WMMA Flash Attention Prefill (24 Q / 4 KV, D=256)
//    - Tiles KV packets into LDS shared across all 6 GQA heads x Br queries
//    - Uses WMMA for Q_rot @ K_3bit^T and P @ V_4bit + exact QJL 1-bit term
//    - Applies inverse WHT R^{-1} ONCE in epilogue after / l_i, before * sigmoid(gate)
// ============================================================================

int qwen38_flash_attn_prefill_turbo4(
    const float* q_rot,     // [T, 24, 256] FP32 (R(Q_rope))
    const float* q_proj,    // [T, 24, 256] FP32 (S @ R(Q_rope))
    const float* gate,      // [T, 24, 256] FP32 (nullable)
    const void* k_cache,    // [max_ctx, 4, 136] uint8_t K packets
    const void* v_cache,    // [max_ctx, 4, 136] uint8_t V packets
    const float* tq_params, // [66094] FP32
    float* attn_out,        // [T, 24, 256] FP32
    int T,                  // >= 1
    int base_pos,           // >= 0
    qwen38_stream_t stream
);

// ============================================================================
// 4. Bit-Exact M=1..32 Split-K Flash-Decoding Tree Attention (24 Q / 4 KV, D=256)
//    - Pure-FP32 rotated-space accumulation + M-independent power-of-2 logical splits (<= 64)
//    - Guarantees 0.000e+00 ULP bit-exact parity between M=1 and M=16/24 across all depths
//    - Shares 136 B K/V packets in LDS across all 6 GQA heads x M
//    - Applies inverse WHT R^{-1} ONCE in epilogue/reduce before * sigmoid(gate)
// ============================================================================

int qwen38_flash_tree_attn_decode_turbo4(
    const float* q_rot,        // [M, 24, 256] FP32 (R(Q_rope))
    const float* q_proj,       // [M, 24, 256] FP32 (S @ R(Q_rope))
    const float* gate,         // [M, 24, 256] FP32 (nullable)
    const void* k_cache,       // [max_ctx, 4, 136] uint8_t K packets
    const void* v_cache,       // [max_ctx, 4, 136] uint8_t V packets
    const uint32_t* tree_mask, // [M] device array (nullable -> causal)
    const float* tq_params,    // [66094] FP32
    float* attn_out,           // [M, 24, 256] FP32
    void* workspace,           // nullable Split-K scratch (>= workspace_bytes)
    size_t workspace_bytes,
    int M,                     // 1 <= M <= 32
    int base_pos,              // >= 0
    qwen38_stream_t stream
);

#ifdef __cplusplus
}
#endif
