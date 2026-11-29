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
// Inkling-2-Mini No-RoPE TurboQuant4 Constants (24Q / 8KV / D=128, 72 B/head)
// ============================================================================
// 1,048,576 ctx x 8 Full layers x 8 KV heads x (72 K + 72 V) = 9.00 GiB KV!
//   262,144 ctx x 8 Full layers x 8 KV heads x (72 K + 72 V) = 2.25 GiB KV!
// (40 SWA layers use fixed 1024-slot ring buffers -> < 150 MiB total!)
#ifndef INKLING_KV_TURBO4
#define INKLING_KV_TURBO4               2
#endif

#define INKLING_TURBO4_Q_HEADS          24
#define INKLING_TURBO4_KV_HEADS         8
#define INKLING_TURBO4_HEAD_DIM         128
#define INKLING_TURBO4_D_REL            16
#define INKLING_TURBO4_HEAD_BYTES       72     // 8B header + 48B 3b codes + 16B QJL signs (K); 8B + 64B 4b codes (V)
#define INKLING_TURBO4_PARAM_COUNT      16686  // 8+7+16+15 + 128(D1) + 128(D2) + 128*128(S) = 66.7 KB
#define INKLING_TURBO4_MAX_SPLITS       64
#define INKLING_TURBO4_MAX_TREE_NODES   32

// Bytes per single token slot in K (or V) cache: 8 KV heads x 72 B = 576 bytes.
size_t inkling_turbo4_kv_slot_bytes(void);

// Device scratch workspace size for Split-K TurboQuant4 FlashAttention (up to 64 splits).
size_t inkling_turbo4_attn_workspace_bytes(int max_m);

// Deterministic host builder filling out_params[INKLING_TURBO4_PARAM_COUNT] (16,686 floats)
// with exact D=128 spherical Lloyd-Max codebooks, SplitMix64 D1/D2 signs, and Gaussian S[128,128].
// Copy this 66.7 KB table to GPU once at startup and pass as `tq_params` to all kernels below.
void inkling_turbo4_build_params(float* out_params);

// ============================================================================
// 1. No-RoPE Attention Prep, Q Rotation/Projection & TurboQuant4 KV Encoding
//    Exact match to inkling_ops.h:inkling_attn_prep_and_store, storing 72 B/head
//    TurboQuant4 packets instead of F16/Q8_0!
// ============================================================================
// Performs:
//   1. Qcur = clip(q_in, q_clip_scale, qk_clip) * (is_swa ? 1 : tau(pos))
//      -> q_rot_out  = R(Qcur)          [M, 24, 128] FP32 (7-stage WHT, NO RoPE!)
//      -> q_proj_out = S @ R(Qcur)      [M, 24, 128] FP32
//   2. Rcur = clip(r_in, r_clip_scale, rel_clip) * (is_swa ? 1 : tau(pos))
//      -> r_out      = Rcur             [M, 24, 16]  FP32 (unrotated for inline rel_bias)
//   3. Kcur = clip(sconv(k_raw_in, k_conv_w, k_dyn_taps_opt, k_conv_hist), NULL, qk_clip)
//      -> TurboQuant4 K packet (72 B/head: norm, res_norm, 128x3b codes, 128x1b QJL signs)
//         written to k_cache[slot] where slot = (kv_cap > 0) ? (pos % kv_cap) : pos.
//   4. Vcur = rmsnorm(sconv(v_raw_in, v_conv_w, v_dyn_taps_opt, v_conv_hist), rms_eps)
//      -> TurboQuant4 V packet (72 B/head: norm, 0, 128x4b codes)
//         written to v_cache[slot].
//   5. Updates k_conv_hist / v_conv_hist in-place iff update_conv_hist != 0 (0 = rollback-safe verify!).
int inkling_attn_prep_and_store_turbo4(
    const float* q_in,            // [M, 24 * 128] FP32
    const float* k_raw_in,        // [M, 8 * 128] FP32 (pre-sconv!)
    const float* v_raw_in,        // [M, 8 * 128] FP32 (pre-sconv!)
    const float* r_in,            // [M, 24 * 16] FP32
    const float* q_clip_scale,    // [24, 128] FP32
    const float* r_clip_scale,    // [24, 16] FP32
    const void* k_conv_w,         // [1024, 4] in conv_w_type (F32/F16/BF16)
    const void* v_conv_w,         // [1024, 4] in conv_w_type
    int conv_w_type,              // INKLING_TYPE_F32 / F16 / BF16
    const float* k_dyn_taps_opt,  // optional [M, 8 * 4] FP32 (Full layers only, NULL for SWA)
    const float* v_dyn_taps_opt,  // optional [M, 8 * 4] FP32 (Full layers only, NULL for SWA)
    const float* tq_params,       // [16686] FP32 TurboQuant4-128 parameter table on GPU
    float* k_conv_hist,           // [3, 1024] FP32
    float* v_conv_hist,           // [3, 1024] FP32
    float* q_rot_out,             // [M, 24, 128] FP32 (R(Qcur))
    float* q_proj_out,            // [M, 24, 128] FP32 (S @ R(Qcur))
    float* r_out,                 // [M, 24, 16] FP32
    void* k_cache,                // [kv_cap_or_max, 8, 72] uint8_t K packets
    void* v_cache,                // [kv_cap_or_max, 8, 72] uint8_t V packets
    int kv_cap,                   // <= 0: linear pos indexing; > 0: ring buffer slot = pos % kv_cap
    int is_swa,                   // 1: SWA (no tau), 0: Full (apply tau to Q & R)
    int M,                        // >= 1
    int base_pos,                 // >= 0
    float qk_clip,                // 22.627416997969522f
    float rel_clip,               // 8.0f
    int log_scale_floor,          // 8192
    float log_scale_alpha,        // 0.1f
    float rms_eps,                // 1e-6f
    int update_conv_hist,         // 1: update k/v_conv_hist in-place, 0: rollback-safe verify
    inkling_stream_t stream
);

// HIP-Graph-safe variant reading base_pos = *d_pos from device memory (M = 1..8 fixed at capture!).
int inkling_attn_prep_and_store_turbo4_graph(
    const float* q_in,
    const float* k_raw_in,
    const float* v_raw_in,
    const float* r_in,
    const float* q_clip_scale,
    const float* r_clip_scale,
    const void* k_conv_w,
    const void* v_conv_w,
    int conv_w_type,
    const float* k_dyn_taps_opt,
    const float* v_dyn_taps_opt,
    const float* tq_params,
    float* k_conv_hist,
    float* v_conv_hist,
    float* q_rot_out,
    float* q_proj_out,
    float* r_out,
    void* k_cache,
    void* v_cache,
    int kv_cap,
    int is_swa,
    int M,                        // 1..8 (fixed at graph capture time)
    const int32_t* d_pos,         // device pointer to single int32_t base_pos (>= 0)
    float qk_clip,
    float rel_clip,
    int log_scale_floor,
    float log_scale_alpha,
    float rms_eps,
    int update_conv_hist,
    inkling_stream_t stream
);

// Standalone D=128 query WHT rotation + QJL projection:
//   q_rot_out  = R(q_in)       (may alias q_in)
//   q_proj_out = S @ q_rot_out (must not alias q_in / q_rot_out)
int inkling_turbo4_rotate_q(
    const float* q_in,      // [n_tokens, n_head, 128] FP32
    const float* tq_params, // [16686] FP32
    float* q_rot_out,       // [n_tokens, n_head, 128] FP32
    float* q_proj_out,      // [n_tokens, n_head, 128] FP32
    int n_tokens,
    int n_head,             // 24
    inkling_stream_t stream
);

// ============================================================================
// 2. Race-Free Batched TurboQuant4 KV Compaction Commit (72 B/head, 8 KV heads)
// ============================================================================
int inkling_turbo4_kv_commit_batched(
    void* k_cache_all,             // [n_layers, kv_layer_stride_bytes]
    void* v_cache_all,             // [n_layers, kv_layer_stride_bytes]
    const int32_t* accepted_nodes, // [L] device array
    int n_layers,                  // e.g. 8 (Full layers) or 48
    size_t kv_layer_stride_bytes,  // bytes between layers
    int kv_cap,                    // <= 0: linear; > 0: ring buffer
    int base_pos,
    int L,                         // 1..32
    inkling_stream_t stream
);

// ============================================================================
// 3. Zero-kq_b Fused Relative-Bias TurboQuant4 FlashAttention (24Q / 8KV / D=128)
//    NO RoPE! Exact per-query sinks, SWA window=1024 & Full, fused * sigmoid(gate)!
// ============================================================================
//   - M <= 8: 3-Q-head-shared 4-token-tiled Split-K decode (up to 64 splits for 128K-1M ctx!),
//             pure-FP32 rotated-space accumulation, single register-only R^{-1} + * sigmoid(gate).
//   - M > 8:  32x32 FP16 WMMA prefill with inline Q_rot@K_3b^T + Q_proj@K_sign^T + R@rel_bias^T
//             + P@V_4b + single register-only R^{-1} + * sigmoid(gate).
int inkling_flash_attn_turbo4(
    const float* q_rot,           // [M, 24, 128] FP32 (R(Qcur))
    const float* q_proj,          // [M, 24, 128] FP32 (S @ R(Qcur))
    const float* r,               // [M, 24, 16] FP32 (unrotated Rcur)
    const float* rel_bias,        // [n_extent, 16] FP32 (n_extent = 1024)
    const float* sinks,           // [M, 24] FP32 (per-query sink logits)
    const float* gate_opt,        // optional [M, 24, 128] FP32 (fuses * sigmoid(gate))
    const void* k_cache,          // [kv_cap_or_max, 8, 72] uint8_t K packets
    const void* v_cache,          // [kv_cap_or_max, 8, 72] uint8_t V packets
    const float* tq_params,       // [16686] FP32
    float* attn_out,              // [M, 24, 128] FP32
    void* workspace_opt,          // optional Split-K scratch (>= inkling_turbo4_attn_workspace_bytes(M))
    size_t workspace_bytes,
    int kv_cap,                   // <= 0: linear pos; > 0: ring buffer slot = pos % kv_cap
    int is_swa,                   // 1: SWA (dist < swa_window), 0: Full causal
    int swa_window,               // 1024
    int n_extent,                 // 1024
    int M,                        // >= 1
    int base_pos,                 // >= 0
    inkling_stream_t stream
);

// HIP-Graph-safe variant reading base_pos = *d_pos from device memory (fixed_n_splits topology!).
// Supports M = 1..8 (both M=1 AR decode and M=4..8 DFlash2 speculative verify graphs!).
int inkling_flash_attn_turbo4_graph(
    const float* q_rot,           // [M, 24, 128] FP32
    const float* q_proj,          // [M, 24, 128] FP32
    const float* r,               // [M, 24, 16] FP32
    const float* rel_bias,        // [n_extent, 16] FP32
    const float* sinks,           // [M, 24] FP32
    const float* gate_opt,        // optional [M, 24, 128] FP32
    const void* k_cache,          // [kv_cap_or_max, 8, 72] uint8_t
    const void* v_cache,          // [kv_cap_or_max, 8, 72] uint8_t
    const float* tq_params,       // [16686] FP32
    float* attn_out,              // [M, 24, 128] FP32
    void* workspace_opt,          // required if fixed_n_splits > 1
    size_t workspace_bytes,
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,                        // 1..8 (fixed at graph capture time)
    const int32_t* d_pos,         // device pointer to single int32_t base_pos (>= 0)
    int fixed_n_splits,           // 1..INKLING_TURBO4_MAX_SPLITS (e.g. 1 for SWA, 16..32 for long Full)
    inkling_stream_t stream
);

// ============================================================================
// 4. Continuous Batching: Paged Full KV (page_size = 64) & Batched B <= 8
//    TurboQuant4 Prep/Store & FlashAttention (also serves B = 1 HIP Graph!)
// ============================================================================
int inkling_attn_prep_and_store_turbo4_paged(
    const float* q_in,
    const float* k_raw_in,
    const float* v_raw_in,
    const float* r_in,
    const float* q_clip_scale,
    const float* r_clip_scale,
    const void* k_conv_w,
    const void* v_conv_w,
    int conv_w_type,
    const float* k_dyn_taps_opt,
    const float* v_dyn_taps_opt,
    const float* tq_params,
    float* k_conv_hist,
    float* v_conv_hist,
    float* q_rot_out,
    float* q_proj_out,
    float* r_out,
    void* k_cache,
    void* v_cache,
    const int32_t* d_block_table_opt,
    int kv_cap,
    int is_swa,
    int M,
    int base_pos,
    float qk_clip,
    float rel_clip,
    int log_scale_floor,
    float log_scale_alpha,
    float rms_eps,
    int update_conv_hist,
    inkling_stream_t stream
);

int inkling_attn_prep_and_store_turbo4_batched(
    const float* q_in,
    const float* k_raw_in,
    const float* v_raw_in,
    const float* r_in,
    const float* q_clip_scale,
    const float* r_clip_scale,
    const void* k_conv_w,
    const void* v_conv_w,
    int conv_w_type,
    const float* k_dyn_taps_opt,
    const float* v_dyn_taps_opt,
    const float* tq_params,
    float* kv_conv_hist_pool,
    size_t kv_hist_slot_stride_floats,
    size_t k_hist_layer_off_floats,
    size_t v_hist_layer_off_floats,
    float* q_rot_out,
    float* q_proj_out,
    float* r_out,
    void* k_cache_base,
    void* v_cache_base,
    size_t cache_slot_stride_bytes,
    const int32_t* d_block_tables_opt,
    int max_pages_per_seq,
    const int32_t* d_pos,
    const int32_t* d_slot_ids,
    int kv_cap,
    int is_swa,
    int B,
    float qk_clip,
    float rel_clip,
    int log_scale_floor,
    float log_scale_alpha,
    float rms_eps,
    int update_conv_hist,
    inkling_stream_t stream
);

int inkling_flash_attn_turbo4_paged(
    const float* q_rot,
    const float* q_proj,
    const float* r,
    const float* rel_bias,
    const float* sinks,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* d_block_table_opt,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,
    int base_pos,
    inkling_stream_t stream
);

int inkling_flash_attn_turbo4_batched(
    const float* q_rot,
    const float* q_proj,
    const float* r,
    const float* rel_bias,
    const float* sinks,
    const float* gate_opt,
    const void* k_cache_base,
    const void* v_cache_base,
    size_t cache_slot_stride_bytes,
    const int32_t* d_block_tables_opt,
    int max_pages_per_seq,
    const int32_t* d_pos,
    const int32_t* d_slot_ids,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int B,
    int fixed_n_splits,
    inkling_stream_t stream
);

#ifdef __cplusplus
}
#endif
