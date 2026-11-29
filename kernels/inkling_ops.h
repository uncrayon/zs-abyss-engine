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
// Constants & Workspace / Layout Size Helpers
// ============================================================================
#define INKLING_KV_F16             0
#define INKLING_KV_Q8_0            1
#define INKLING_KV_TURBO4          2  // Reserved hook for Phase 2 No-RoPE TurboQuant4

#define INKLING_Q_HEADS            24
#define INKLING_KV_HEADS           8
#define INKLING_HEAD_DIM           128
#define INKLING_D_REL              16
#define INKLING_REL_EXTENT         1024
#define INKLING_SWA_WINDOW         1024
#define INKLING_SCONV_K            4
#define INKLING_SCONV_HIST         3
#define INKLING_ATTN_MAX_SPLITS    32

// Bytes per single token slot in K or V cache (across all 8 KV heads x 128 dims).
size_t inkling_kv_slot_bytes(int kv_type);

// Split-K scratch bytes for inkling_flash_attn / inkling_flash_attn_graph.
size_t inkling_flash_attn_workspace_bytes(int max_m);

// Optional scratch bytes for inkling_loop_ctrl_apply_norm when M > 8 (2 * M * H * 4 bytes).
size_t inkling_loop_ctrl_workspace_bytes(int M, int H);

// ============================================================================
// 1. Embedding Lookup + Optional RMSNorm & Basic Utilities
// ============================================================================

// Gathers embeddings for token_ids[0..M-1] from tok_embd [V, H] (any quant/float type
// supported by inkling_quant) and optionally applies RMSNorm(x, tok_norm_w, eps).
int inkling_embed_rmsnorm(
    const void* tok_embd,      // [V, H] in embd_type
    int embd_type,
    const int32_t* token_ids,  // [M] device int32_t token IDs
    const void* tok_norm_w_opt,// optional [H] in norm_w_type (F32/F16/BF16); NULL -> skip norm
    int norm_w_type,
    float* out,                // [M, H] FP32
    int M,
    int H,                     // 2304
    float eps,                 // 1e-6f
    inkling_stream_t stream
);

// Standalone RMSNorm: out[m, d] = x[m, d] * rsqrt(mean_d(x^2) + eps) * (w_opt ? w[d] : 1).
int inkling_rmsnorm_f32(
    const float* x,            // [M, H] FP32
    const void* w_opt,         // optional [H] in w_type (F32/F16/BF16); NULL -> parameterless
    int w_type,
    float* out,                // [M, H] FP32 (may alias x)
    int M,
    int H,
    float eps,
    inkling_stream_t stream
);

// Copies cur [M, H] into blocks_buf[block_idx * block_stride_floats ..] (HIP-Graph-safe!).
int inkling_push_block_f32(
    const float* cur,          // [M, H] FP32
    float* blocks_buf,         // [max_blocks, block_stride_floats] FP32
    int block_idx,
    size_t block_stride_floats,
    int M,
    int H,
    inkling_stream_t stream
);

// Elementwise residual add: out[i] = a[i] + b[i].
int inkling_add_f32(
    const float* a,
    const float* b,
    float* out,
    size_t n,
    inkling_stream_t stream
);

// ============================================================================
// 2. Fused Block Attention Residuals (block_size=6) + Optional Final RMSNorm
//    Exact match to inkling2.cpp:179-192 (attn_res_normalize_values = true!)
// ============================================================================
// Attends over states = [blocks[0], ..., blocks[n_blocks - 1], cur] (total n_blocks + 1 states):
//   - norm_s = RMSNorm(state_s, 1e-6f) (parameterless RMSNorm on BOTH K and V!)
//   - For each query q in [0..n_queries-1]:
//       scores[q, s] = dot(norm_s, queries[q]) / sqrt(H)
//       probs[q, s]  = softmax_s(scores[q, s])
//       mixed[q, d]  = sum_s probs[q, s] * norm_s[d]
//       If w_norm_q_opt != NULL: out[q, m, d] = RMSNorm(mixed[q, m], eps) * w_norm_q[d]
//       Else:                    out[q, m, d] = mixed[q, m, d]
//   - Output layout: [n_queries, M, H] contiguous (so query q is at out + q * M * H!).
//   - Covers ALL Inkling-2-Mini sites in 1 launch:
//       * SWA attn / FFN / output: n_queries=1, w_norm_0_opt=layer_norm (pass 0/prelude/coda) or NULL (pass 1/2)
//       * Full attn (Q/K/V):       n_queries=3, w_norm_{0,1,2}_opt={q,k,v}_inp_norm (pass 0/prelude/coda) or NULL
//       * Loop cross-pass msg:     n_queries=4, blocks_buf=bank, cur=bank_out, queries=loop.msg_query, norms=NULL
int inkling_attn_res_mix(
    const float* blocks_buf_opt,  // [>= n_blocks, block_stride_floats] FP32 (NULL if n_blocks == 0)
    size_t block_stride_floats,   // >= M * H
    int n_blocks,                 // 0..15 (number of prior blocks; total states = n_blocks + 1)
    const float* cur,             // [M, H] FP32 (current stream or bank_out)
    const float* queries,         // [n_queries, H] FP32
    int n_queries,                // 1, 3, or 4 (up to 8)
    const void* w_norm_0_opt,     // optional [H] in norm_w_type for query 0 (NULL -> skip norm)
    const void* w_norm_1_opt,     // optional [H] for query 1 (if NULL when w_norm_0_opt != NULL, reuses w_norm_0_opt)
    const void* w_norm_2_opt,     // optional [H] for query 2 (if NULL when w_norm_0_opt != NULL, reuses w_norm_0_opt)
    int norm_w_type,              // INKLING_TYPE_F32 / F16 / BF16
    float* out,                   // [n_queries, M, H] FP32
    int M,
    int H,                        // 2304
    float eps,                    // 1e-6f
    inkling_stream_t stream
);

// ============================================================================
// 3. Fused Cross-Pass Rank-64 Gated Loop Controller + RMSNorm
//    Exact match to inkling2.cpp:241-249 & 306-324 & 392-395
// ============================================================================
// Exact math:
//   concat_norm[m] = [RMSNorm(cur[m], 1e-6f), RMSNorm(msg[m], 1e-6f)]  (length 2*H)
//   gate[m]        = W_down @ concat_norm[m]                           (length rank=64)
//   gain[m]        = tanh(W_gain @ gate[m])                            (length H)
//   forget[m]      = tanh(W_forget @ gate[m])                          (length H)
//   blended[m]     = (1 - forget[m]) * cur[m] + gain[m] * msg[m]       (length H)
//   out[m]         = (w_norm_opt ? RMSNorm(blended[m], eps) * w_norm : blended[m])

// Step 1: Fused parameterless RMSNorm(cur) || RMSNorm(msg) -> concat_norm [M, 2*H] FP32.
// (Follow with inkling_gemm_f32(w_down, down_type, concat_norm, gate, M, rank, 2*H, 0, stream)!)
int inkling_loop_ctrl_norm_concat(
    const float* cur,          // [M, H] FP32
    const float* msg,          // [M, H] FP32
    float* concat_norm_out,    // [M, 2*H] FP32
    int M,
    int H,                     // 2304
    float eps,                 // 1e-6f
    inkling_stream_t stream
);

// Step 1 (Fused Prefill): Parameterless RMSNorm(cur) || RMSNorm(msg) fused with W_down GEMM.
// Eliminates the [M, 2*H] concat_norm DRAM round-trip for M > 8 (rank <= 64, F32/F16/BF16).
int inkling_loop_ctrl_norm_down(
    const float* cur,          // [M, H] FP32
    const float* msg,          // [M, H] FP32
    const void* w_down,        // [rank, 2*H] in down_type (F32/F16/BF16)
    int down_type,             // INKLING_TYPE_F32 / F16 / BF16
    float* gate_out,           // [M, rank] FP32
    int M,
    int H,                     // 2304
    int rank,                  // <= 64
    float eps,                 // 1e-6f
    inkling_stream_t stream
);

// Single-Launch Super-Fused Prefill Loop Controller (M > 8, rank <= 64, F32/F16/BF16):
// Fuses norm_concat + W_down + W_gain/W_forget + tanh blend + optional final RMSNorm into ONE
// MALL-resident persistent kernel (zero concat_norm/gate DRAM traffic; cur/msg/out stay in MALL).
int inkling_loop_ctrl_fused(
    const float* cur,          // [M, H] FP32
    const float* msg,          // [M, H] FP32
    const void* w_down,        // [rank, 2*H] in w_type (F32/F16/BF16)
    const void* w_gain,        // [H, rank]   in w_type (F32/F16/BF16)
    const void* w_forget,      // [H, rank]   in w_type (F32/F16/BF16)
    int w_type,                // INKLING_TYPE_F32 / F16 / BF16
    const void* w_norm_opt,    // optional [H] in norm_w_type (NULL -> skip final RMSNorm)
    int norm_w_type,           // INKLING_TYPE_F32 / F16 / BF16
    float* out,                // [M, H] FP32
    int M,
    int H,                     // 2304
    int rank,                  // <= 64
    float eps,                 // 1e-6f
    inkling_stream_t stream
);

// Step 2: Fused (W_gain @ gate, W_forget @ gate) + tanh + blend + optional RMSNorm!
//   - M <= 8: ZERO-workspace single-launch kernel keeping gate [M, rank] in LDS!
//   - M > 8:  if workspace_opt != NULL (>= inkling_loop_ctrl_workspace_bytes(M, H)),
//             uses fast WMMA GEMM for W_gain & W_forget + fused blend+RMSNorm;
//             if workspace_opt == NULL, uses L2-cached fused fallback (zero workspace!).
int inkling_loop_ctrl_apply_norm(
    const float* cur,          // [M, H] FP32
    const float* msg,          // [M, H] FP32
    const float* gate,         // [M, rank] FP32
    const void* w_gain,        // [H, rank] in gf_type (F32/F16/BF16)
    const void* w_forget,      // [H, rank] in gf_type (F32/F16/BF16)
    int gf_type,               // INKLING_TYPE_F32 / F16 / BF16
    const void* w_norm_opt,    // optional [H] in norm_w_type (NULL -> skip final RMSNorm)
    int norm_w_type,
    float* out,                // [M, H] FP32
    void* workspace_opt,       // optional >= 2*M*H*4 bytes for M > 8 WMMA path
    int M,
    int H,                     // 2304
    int rank,                  // 64
    float eps,                 // 1e-6f
    inkling_stream_t stream
);

// ============================================================================
// 4. Fused Short Causal Convolution (k=4, hist=3) + Dynamic Taps + Residual
//    Exact match to inkling2.cpp:196-238 (and ggml_ssm_conv!)
// ============================================================================
// For channel c (head h = c / (channels / n_heads_dyn) when dyn_taps_opt != NULL):
//   x_pad = [conv_hist[0..2, c], cur_in[0..M-1, c]]
//   sum_conv = sum_{k=0..3} x_pad[t + k, c] * (w_static[c, k] + (dyn ? dyn[t, h*4 + (3-k)] : 0))
//   y[t, c]  = (cur_in[t, c] + sum_conv) * (1 / sqrt((dyn ? 2 : 1) * 4 + 1))
//   out[t,c] = y[t, c] + (add_res_opt ? add_res_opt[t, c] : 0)
//   Updates conv_hist [3, channels] in-place iff update_hist != 0 (0 = rollback-safe verify!).
int inkling_sconv_residual(
    const float* cur_in,        // [M, channels] FP32 (read-only; must not alias out if M > 1)
    const void* w_static,       // [channels, 4] in w_type (F32/F16/BF16; k=0 oldest .. k=3 current)
    int w_type,
    const float* dyn_taps_opt,  // optional [M, n_heads_dyn * 4] FP32 (lag=0 current .. lag=3 oldest)
    const float* add_res_opt,   // optional [M, channels] FP32 added after scaled conv residual
    float* conv_hist,           // [3, channels] FP32
    float* out,                 // [M, channels] FP32
    int M,
    int channels,               // 1024 (k/v) or 2304 (attn_post/ffn_post)
    int n_heads_dyn,            // 8 if dyn_taps_opt != NULL, ignored otherwise
    int update_hist,            // 1: mutate conv_hist in-place, 0: read-only
    inkling_stream_t stream
);

// Batched rollback-safe commit of L accepted tokens across n_streams conv histories in 1 launch!
// Commits raw_in_all[s, 0..L-1] into hist_all[s, 0..2] for each stream s in [0..n_streams-1].
int inkling_sconv_commit_batched(
    float* hist_all,            // [n_streams, hist_stride_floats] FP32
    const float* raw_in_all,    // [n_streams, raw_stride_floats] FP32
    int n_streams,              // e.g. 48 (for one conv group) or 48*2
    int channels,               // 1024 or 2304
    size_t hist_stride_floats,  // >= 3 * channels
    size_t raw_stride_floats,   // >= M_cap * channels
    int L,                      // 1..32 accepted prefix length
    inkling_stream_t stream
);

// ============================================================================
// 5. Fused Attention Prep: k_sconv + v_sconv + Q/K/R L2 Clip + V RMSNorm
//    + Full Log-Pos Tau + KV Cache Store (F16 / Q8_0, Ring-Buffer & Linear)
//    Exact match to inkling2.cpp:328-343 (plus HIP-Graph _graph variant!)
// ============================================================================
// Performs in ONE launch (for M==1) or race-free 2-step (for M>1 with update_hist!=0):
//   1. Qcur = clip(q_in, q_clip_scale, qk_clip) * (is_swa ? 1 : tau(pos)) -> q_out [M, 24, 128]
//   2. Rcur = clip(r_in, r_clip_scale, rel_clip) * (is_swa ? 1 : tau(pos)) -> r_out [M, 24, 16]
//   3. Kcur = clip(sconv(k_raw_in, k_conv_w, k_dyn_taps_opt, k_conv_hist), NULL, qk_clip) -> k_cache[slot]
//   4. Vcur = rmsnorm(sconv(v_raw_in, v_conv_w, v_dyn_taps_opt, v_conv_hist), eps)        -> v_cache[slot]
//   where tau(pos) = 1.0f + log_scale_alpha * logf(fmaxf(1.0f, float(pos + 1) / float(log_scale_floor))),
//   and slot = (kv_cap > 0) ? (pos % kv_cap) : pos.
int inkling_attn_prep_and_store(
    const float* q_in,            // [M, 24 * 128] FP32
    const float* k_raw_in,        // [M, 8 * 128] FP32 (pre-sconv!)
    const float* v_raw_in,        // [M, 8 * 128] FP32 (pre-sconv!)
    const float* r_in,            // [M, 24 * 16] FP32
    const float* q_clip_scale,    // [24, 128] FP32
    const float* r_clip_scale,    // [24, 16] FP32
    const void* k_conv_w,         // [1024, 4] in conv_w_type (F32/F16/BF16)
    const void* v_conv_w,         // [1024, 4] in conv_w_type
    int conv_w_type,
    const float* k_dyn_taps_opt,  // optional [M, 8 * 4] FP32 (Full layers only, NULL for SWA)
    const float* v_dyn_taps_opt,  // optional [M, 8 * 4] FP32 (Full layers only, NULL for SWA)
    float* k_conv_hist,           // [3, 1024] FP32
    float* v_conv_hist,           // [3, 1024] FP32
    float* q_out,                 // [M, 24, 128] FP32
    float* r_out,                 // [M, 24, 16] FP32
    void* k_cache,                // [kv_cap_or_max, 8, 128] in kv_type (F16 or Q8_0)
    void* v_cache,                // [kv_cap_or_max, 8, 128] in kv_type
    int kv_type,                  // INKLING_KV_F16 or INKLING_KV_Q8_0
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

// HIP-Graph-safe variant reading base_pos = *d_pos from device memory (supports M = 1..8!).
int inkling_attn_prep_and_store_graph(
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
    float* k_conv_hist,
    float* v_conv_hist,
    float* q_out,
    float* r_out,
    void* k_cache,
    void* v_cache,
    int kv_type,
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

// ============================================================================
// 6. Zero-kq_b Fused Relative-Bias FlashAttention (24Q / 8KV / D=128, NO RoPE!)
//    Exact match to inkling2.cpp:350-375 (SWA=1024 & Full, Per-Query Sinks, Gate!)
// ============================================================================
// Computes exact causal (or SWA window=1024) GQA attention WITHOUT materializing kq_b:
//   - score(t, h, kp) = dot(Q[t, h], K[slot(kp), h/3]) / sqrt(128)
//                     + (dist < n_extent ? dot16(R[t, h], rel_bias[dist]) : 0.0f)
//     where q_pos = base_pos + t, dist = q_pos - kp, valid iff 0 <= dist && (!is_swa || dist < swa_window).
//   - Per-query attention sink via online softmax init (m = sinks[t, h], l = 1.0f, O = 0):
//       probs(kp) = exp(score(kp)) / (exp(sinks[t, h]) + sum_j exp(score(j)))
//     (exact algebraic identity to inkling2.cpp:360!)
//   - Fuses output sigmoid gate when gate_opt != NULL: attn_out *= sigmoid(gate_opt).
//   - M <= 8: 3-Q-head-shared Split-K decode (F16 & Q8_0 KV, 1 VGPR for R!).
//   - M > 8:  32x32 FP16 WMMA FlashAttention prefill with inline WMMA R @ rel_bias^T!
int inkling_flash_attn(
    const float* q,               // [M, 24, 128] FP32
    const float* r,               // [M, 24, 16] FP32
    const float* rel_bias,        // [n_extent, 16] FP32 (n_extent = 1024)
    const float* sinks,           // [M, 24] FP32 (per-query sink logits)
    const float* gate_opt,        // optional [M, 24, 128] FP32 (fuses * sigmoid(gate))
    const void* k_cache,          // [kv_cap_or_max, 8, 128] in kv_type (F16 or Q8_0)
    const void* v_cache,          // [kv_cap_or_max, 8, 128] in kv_type
    float* attn_out,              // [M, 24, 128] FP32
    void* workspace_opt,          // optional Split-K scratch (>= inkling_flash_attn_workspace_bytes(M))
    size_t workspace_bytes,
    int kv_type,                  // INKLING_KV_F16 or INKLING_KV_Q8_0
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
int inkling_flash_attn_graph(
    const float* q,               // [M, 24, 128] FP32
    const float* r,               // [M, 24, 16] FP32
    const float* rel_bias,        // [n_extent, 16] FP32
    const float* sinks,           // [M, 24] FP32
    const float* gate_opt,        // optional [M, 24, 128] FP32
    const void* k_cache,
    const void* v_cache,
    float* attn_out,              // [M, 24, 128] FP32
    void* workspace_opt,          // required if fixed_n_splits > 1
    size_t workspace_bytes,
    int kv_type,
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,                        // 1..8 (fixed at graph capture time)
    const int32_t* d_pos,         // device pointer to single int32_t base_pos (>= 0)
    int fixed_n_splits,           // 1..INKLING_ATTN_MAX_SPLITS (e.g. 1 for short/SWA, 8..16 for long Full)
    inkling_stream_t stream
);

// ============================================================================
// 7. Continuous Batching: Paged KV (page_size = 64) & Batched B <= 8 Kernels
//    (Also serves zero-recapture B = 1 HIP Graph via fixed d_pos/d_slot/d_bt!)
// ============================================================================

// Batched M=1-per-sequence SConv + Residual across B <= 8 independent sequences.
// Each sequence b indexes conv_hist_pool[d_slot_ids[b]] and shifts its history in-place iff update_hist != 0.
int inkling_sconv_residual_batched(
    const float* cur_in,            // [B, channels] FP32
    const void* w_static,           // [channels, 4] in w_type
    int w_type,
    const float* dyn_taps_opt,      // optional [B, n_heads_dyn * 4] FP32
    const float* add_res_opt,       // optional [B, channels] FP32
    float* conv_hist_pool,          // [max_slots, hist_slot_stride_floats] FP32
    size_t hist_slot_stride_floats, // floats between active slots in conv_hist_pool
    size_t hist_layer_offset_floats,// offset of this layer's [3, channels] within a slot
    const int32_t* d_slot_ids,      // [B] device slot indices in [0..max_slots-1]
    float* out,                     // [B, channels] FP32
    int B,
    int channels,
    int n_heads_dyn,
    int update_hist,
    inkling_stream_t stream
);

// Single-sequence Paged Full KV (page_size = 64) Attention Prep + KV Store (prefill M > 8 & verify M <= 8).
// When d_block_table_opt != NULL && !is_swa, writes to slot = (d_block_table_opt[pos >> 6] << 6) | (pos & 63).
int inkling_attn_prep_and_store_paged(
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
    float* k_conv_hist,
    float* v_conv_hist,
    float* q_out,
    float* r_out,
    void* k_cache,
    void* v_cache,
    const int32_t* d_block_table_opt, // [max_pages] device physical page IDs (Full layers only)
    int kv_type,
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

// Batched B <= 8 (and B = 1 HIP Graph!) Attention Prep + Paged Full / Pooled SWA KV Store.
int inkling_attn_prep_and_store_batched(
    const float* q_in,                 // [B, 24 * 128] FP32
    const float* k_raw_in,             // [B, 8 * 128] FP32
    const float* v_raw_in,             // [B, 8 * 128] FP32
    const float* r_in,                 // [B, 24 * 16] FP32
    const float* q_clip_scale,         // [24, 128] FP32
    const float* r_clip_scale,         // [24, 16] FP32
    const void* k_conv_w,              // [1024, 4]
    const void* v_conv_w,              // [1024, 4]
    int conv_w_type,
    const float* k_dyn_taps_opt,       // optional [B, 8 * 4]
    const float* v_dyn_taps_opt,       // optional [B, 8 * 4]
    float* kv_conv_hist_pool,          // [max_slots, kv_hist_slot_stride_floats] FP32
    size_t kv_hist_slot_stride_floats, // floats per slot
    size_t k_hist_layer_off_floats,    // offset of K [3, 1024] within slot
    size_t v_hist_layer_off_floats,    // offset of V [3, 1024] within slot
    float* q_out,                      // [B, 24, 128] FP32
    float* r_out,                      // [B, 24, 16] FP32
    void* k_cache_base,                // Full: layer base of paged pool; SWA: slot 0 layer base
    void* v_cache_base,
    size_t cache_slot_stride_bytes,    // 0 for Full (shared paged pool); bytes per slot for SWA
    const int32_t* d_block_tables_opt, // [B, max_pages_per_seq] (Full layers only, NULL for SWA)
    int max_pages_per_seq,
    const int32_t* d_pos,              // [B] device positions
    const int32_t* d_slot_ids,         // [B] device slot IDs
    int kv_type,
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

// Single-sequence Paged Full KV FlashAttention (prefill M > 8 & DFlash2 verify M <= 8).
int inkling_flash_attn_paged(
    const float* q,
    const float* r,
    const float* rel_bias,
    const float* sinks,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* d_block_table_opt, // [max_pages] device physical page IDs (Full layers only)
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,
    int base_pos,
    inkling_stream_t stream
);

// Batched B <= 8 (and B = 1 HIP Graph!) Paged Full / Pooled SWA FlashAttention Decode.
int inkling_flash_attn_batched(
    const float* q,                    // [B, 24, 128] FP32
    const float* r,                    // [B, 24, 16] FP32
    const float* rel_bias,             // [n_extent, 16] FP32
    const float* sinks,                // [B, 24] FP32
    const float* gate_opt,             // optional [B, 24, 128] FP32
    const void* k_cache_base,          // Full: layer base of paged pool; SWA: slot 0 layer base
    const void* v_cache_base,
    size_t cache_slot_stride_bytes,    // 0 for Full; bytes per slot for SWA
    const int32_t* d_block_tables_opt, // [B, max_pages_per_seq] (Full only, NULL for SWA)
    int max_pages_per_seq,
    const int32_t* d_pos,              // [B] device positions
    const int32_t* d_slot_ids,         // [B] device slot IDs
    float* attn_out,                   // [B, 24, 128] FP32
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int B,
    int fixed_n_splits,                // 1..INKLING_ATTN_MAX_SPLITS (explicit for graph & batch)
    inkling_stream_t stream
);

// HIP-Graph-safe exact GPU Top-256 candidate extractor for stochastic sampling (B = 1..8).
// d_sample_params: [B * 2] FP32 interleaved (temp, thresh_delta <= 0).
// d_out_packed: [B * 516] uint32_t per row:
//   [0]=max_logit bits, [1]=argmax_id, [2]=sum_exp bits, [3]=cand_count (>256 => overflow),
//   [4..260]=cand_ids, [260..516]=cand_vals bits.
#define INKLING_SAMPLE_TOP256_CAP       256
#define INKLING_SAMPLE_TOP256_SPLITS    32
#define INKLING_SAMPLE_TOP256_ROW_WORDS 516

int inkling_logits_sample_top256_batched(
    const float* d_logits,          // [B, V] FP32
    const float* d_sample_params,   // [B * 2] FP32 (temp, thresh_delta)
    float* d_part_max,              // [B * 32] FP32 scratch
    uint32_t* d_part_argmax,        // [B * 32] uint32_t scratch
    uint32_t* d_out_packed,         // [B * 516] uint32_t packed output
    int B,                          // 1..8
    int V,                          // vocab_unpadded
    inkling_stream_t stream
);

#ifdef __cplusplus
}
#endif
