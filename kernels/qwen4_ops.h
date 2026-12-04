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
// Qwen4-35B-A3B (`qwen4moe`) Geometry Constants & Workspace Size Helpers
// ============================================================================
#define QWEN4M_KV_F16             0
#define QWEN4M_KV_Q8_0            1

#define QWEN4M_DN_STATE_F32       0
#define QWEN4M_DN_STATE_F16       1

// Output Q8_1 quantization format selector for fused HC / MTP norm kernels:
//   - QWEN4M_Q8_FMT_GROUP128 (0): 144 B / 128 elems (`q8_1_group`, exact match to
//     `kernels/qwen38_gemm.h` and `kernels/qwen4_q8_moe.h` — primary Q8_0 fast path!)
//   - QWEN4M_Q8_FMT_FAST32   (1):  40 B /  32 elems (`qwen4_block_q8_1_t`, for
//     `kernels/qwen4exp_quant.h` and `kernels/qwen4exp_native_quant.h` 128Z6/G32!)
#define QWEN4M_Q8_FMT_GROUP128    0
#define QWEN4M_Q8_FMT_FAST32      1

#define QWEN4M_HIDDEN_SIZE        2048
#define QWEN4M_HC_COUNT           4
#define QWEN4M_HC_LOWRANK         256

#define QWEN4M_DN_K_HEADS         16
#define QWEN4M_DN_V_HEADS         32
#define QWEN4M_DN_HEAD_DIM        128
#define QWEN4M_DN_QKV_DIM         8192
#define QWEN4M_DN_VAL_DIM         4096

#define QWEN4M_QSA_Q_HEADS        16
#define QWEN4M_QSA_KV_HEADS       2
#define QWEN4M_QSA_HEAD_DIM       256
#define QWEN4M_QSA_IDX_HEADS      4
#define QWEN4M_QSA_IDX_DIM        128
#define QWEN4M_QSA_COMPRESS       4
#define QWEN4M_QSA_TOP_K_BLOCKS   512

#define QWEN4M_PLE_NGRAM_SIZE     3
#define QWEN4M_PLE_NGRAM_HEADS    16
#define QWEN4M_PLE_HEAD_DIM       128
#define QWEN4M_PLE_EMBED_DIM      2048
#define QWEN4M_PLE_CONV_KERN      4
#define QWEN4M_PLE_CONV_DIL       3
#define QWEN4M_PLE_CONV_HIST      9

size_t qwen4m_q8_group_row_bytes(int K);
size_t qwen4m_hc_mix_workspace_bytes(int M, int hc, int n_embd, int hc_lr);
size_t qwen4m_ple_workspace_bytes(int M, int hc, int n_embd);
size_t qwen4m_deltanet_state_bytes(int state_is_f16);
size_t qwen4m_qsa_kv_slot_bytes(int kv_type);
size_t qwen4m_qsa_idx_block_bytes(int idx_kv_type);
size_t qwen4m_qsa_indexer_workspace_bytes(int M, int max_blocks);
size_t qwen4m_qsa_attn_workspace_bytes(int max_m);

// ============================================================================
// 1. 4-Stream Hyper-Connections (`hc=4, n_embd=2048, hc_lr=256`)
// ============================================================================

// Replicates token embedding [M, n_embd] across hc parallel streams -> res_hc [M, hc, n_embd].
int qwen4m_hc_init_from_embd(
    const float* embd, // [M, n_embd] FP32
    float* res_hc,     // [M, hc, n_embd] FP32
    int M,
    int hc,            // 4
    int n_embd,        // 2048
    qwen4m_stream_t stream
);

// Mean across hc parallel streams: res_hc [M, hc, n_embd] -> out_mean [M, n_embd].
int qwen4m_hc_mean_streams(
    const float* res_hc, // [M, hc, n_embd] FP32
    float* out_mean,     // [M, n_embd] FP32
    int M,
    int hc,              // 4
    int n_embd,          // 2048
    qwen4m_stream_t stream
);

// Hyper-Connection pre-block mix emitting BOTH FP32 mixed_out AND optional Q8_1 mixed_q8_out!
//   1. Per-stream RMSNorm over n_embd (single-pass register-cached for n_embd=2048!) -> xn
//   2. lo = silu((w_down @ xn) / hc)
//   3. gate = sigmoid(w_up @ lo)
//   4. mixed_out[m, d] = (1/hc) * sum_{c=0..hc-1} xn[m, c, d] * gate[m, c, d]
//   5. If w_inject_opt != NULL && inject_w_out_opt != NULL:
//      inject_w_out_opt[m, c] = 2 * sigmoid((w_inject_opt @ xn)[m, c] / hc)
//   - Flagship Q8_0 3-launch ultra decode path (M <= 8, incl. batched B <= 8):
//     uses hardware sudot4 on Q8_0 x q8_1_group for w_down, w_inject, and w_up
//     (quantizing silu(lo/4) [256] into 2 q8_1_groups = 288 B in LDS!), emitting
//     BOTH mixed_out [M, 2048] AND mixed_q8_out in QWEN4M_Q8_FMT_GROUP128 (144 B/128 elems,
//     16 groups = 2304 B/tok) directly for qwen38_gemm_q8_* / qwen4m_moe_* with ZERO extra
//     quantize launches!
//   - Also supports ABYSS_Q4_128Z6 (104), ABYSS_Q5_128Z6 (105), ABYSS_Q4_G32 (102),
//     ABYSS_Q5_G32 (103), and BF16 (30) in the 3-launch ultra path!
//   - Prefill (M > 8) uses 3-launch fused FP16-xn WMMA path and ALSO fuses optional
//     mixed_q8_out emission (GROUP128 or FAST32) into the collapse epilogue with 0 extra launches!
int qwen4m_hc_mix_q8_1(
    const float* res_hc,       // [M, hc, n_embd] FP32
    const float* w_norm,       // [hc * n_embd] FP32 (pre-folded 1+w gamma)
    const void* w_down,        // [hc_lr, hc * n_embd] in down_type (Q8_0, BF16, GGUF, or 102..105)
    int down_type,             // QWEN4_TYPE_*
    const void* w_up,          // [hc * n_embd, hc_lr] in up_type (Q8_0, BF16, GGUF, or 102..105)
    int up_type,               // QWEN4_TYPE_*
    const void* w_inject_opt,  // optional [hc, hc * n_embd] in inject_type
    int inject_type,           // QWEN4_TYPE_* (ignored if w_inject_opt == NULL)
    float* mixed_out,          // [M, n_embd] FP32
    void* mixed_q8_out,        // optional Q8_1 buffer (NULL -> FP32 only)
    int q8_out_fmt,            // QWEN4M_Q8_FMT_GROUP128 (0) or QWEN4M_Q8_FMT_FAST32 (1)
    float* inject_w_out_opt,   // optional [M, hc] FP32 (2 * sigmoid(inj / hc))
    void* workspace,           // >= qwen4m_hc_mix_workspace_bytes(M, hc, n_embd, hc_lr)
    int M,
    int hc,                    // 4
    int n_embd,                // 2048
    int hc_lr,                 // 256
    float eps,                 // 1e-6f
    qwen4m_stream_t stream
);

// FP32-only Hyper-Connection pre-block mix (wrapper around qwen4m_hc_mix_q8_1 with mixed_q8_1_out=NULL).
int qwen4m_hc_mix_f32(
    const float* res_hc,       // [M, hc, n_embd] FP32
    const float* w_norm,       // [hc * n_embd] FP32
    const void* w_down,        // [hc_lr, hc * n_embd]
    int down_type,
    const void* w_up,          // [hc * n_embd, hc_lr]
    int up_type,
    const void* w_inject_opt,  // optional [hc, hc * n_embd]
    int inject_type,
    float* mixed_out,          // [M, n_embd] FP32
    float* inject_w_out_opt,   // optional [M, hc] FP32
    void* workspace,           // >= qwen4m_hc_mix_workspace_bytes(M, hc, n_embd, hc_lr)
    int M,
    int hc,                    // 4
    int n_embd,                // 2048
    int hc_lr,                 // 256
    float eps,                 // 1e-6f
    qwen4m_stream_t stream
);

// Hyper-Connection post-block combine (in-place on res_hc):
//   res_hc[m, c, d] += block_out[m, d] * inject_w[m, c]
int qwen4m_hc_combine(
    float* res_hc,         // [M, hc, n_embd] FP32 (in-place updated)
    const float* block_out,// [M, n_embd] FP32
    const float* inject_w, // [M, hc] FP32
    int M,
    int hc,                // 4
    int n_embd,            // 2048
    qwen4m_stream_t stream
);

// Final output Hyper-Connection collapse before LM head (no inject weights).
// Pass out_q8_opt != NULL with q8_out_fmt = QWEN4M_Q8_FMT_GROUP128 to feed
// qwen38_lm_head_argmax_q8 / qwen4m_lm_head_logits_q8_0 with ZERO extra quantize launch!
int qwen4m_output_hc_mix(
    const float* res_hc, // [M, hc, n_embd] FP32
    const float* w_norm, // [hc * n_embd] FP32
    const void* w_down,  // [hc_lr, hc * n_embd] in down_type
    int down_type,
    const void* w_up,    // [hc * n_embd, hc_lr] in up_type
    int up_type,
    float* out_embd,     // [M, n_embd] FP32
    void* out_q8_opt,    // optional Q8_1 buffer (NULL -> FP32 only)
    int q8_out_fmt,      // QWEN4M_Q8_FMT_GROUP128 (0) or QWEN4M_Q8_FMT_FAST32 (1)
    void* workspace,     // >= qwen4m_hc_mix_workspace_bytes(M, hc, n_embd, hc_lr)
    int M,
    int hc,              // 4
    int n_embd,          // 2048
    int hc_lr,           // 256
    float eps,           // 1e-6f
    qwen4m_stream_t stream
);

// Fused HC post-block combine (in-place on res_hc) + next HC pre-block mix!
// When prev_block_out_opt != NULL && prev_inject_w_opt != NULL, updates
//   res_hc[m, c, d] = fmaf(prev_block_out[m, d], prev_inject_w[m, c], res_hc[m, c, d])
// in registers inside the RMSNorm kernel (eliminating standalone hc_combine launch + DRAM round-trip
// on both decode M<=8 AND prefill M>8!). When NULL, behaves identically to qwen4m_hc_mix_q8_1.
int qwen4m_hc_combine_and_mix_q8_1(
    float* res_hc,                  // [M, hc, n_embd] FP32 (updated in-place when prev_* != NULL)
    const float* prev_block_out_opt,// optional [M, n_embd] FP32
    const float* prev_inject_w_opt, // optional [M, hc] FP32
    const float* w_norm,            // [hc * n_embd] FP32 (pre-folded 1+w gamma)
    const void* w_down,             // [hc_lr, hc * n_embd] in down_type
    int down_type,
    const void* w_up,               // [hc * n_embd, hc_lr] in up_type
    int up_type,
    const void* w_inject_opt,       // optional [hc, hc * n_embd] in inject_type
    int inject_type,
    float* mixed_out,               // [M, n_embd] FP32
    void* mixed_q8_out,             // optional Q8_1 buffer
    int q8_out_fmt,                 // QWEN4M_Q8_FMT_GROUP128 or QWEN4M_Q8_FMT_FAST32
    float* inject_w_out_opt,        // optional [M, hc] FP32
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int hc_lr,
    float eps,
    qwen4m_stream_t stream
);

// Fused final L39 HC combine (in-place on res_hc -> exact post-L39 residual for MTP!) + output_hc mix!
int qwen4m_hc_combine_and_output_mix(
    float* res_hc,                  // [M, hc, n_embd] FP32 (updated in-place when prev_* != NULL)
    const float* prev_block_out_opt,// optional [M, n_embd] FP32
    const float* prev_inject_w_opt, // optional [M, hc] FP32
    const float* w_norm,            // [hc * n_embd] FP32
    const void* w_down,             // [hc_lr, hc * n_embd]
    int down_type,
    const void* w_up,               // [hc * n_embd, hc_lr]
    int up_type,
    float* out_embd,                // [M, n_embd] FP32
    void* out_q8_opt,               // optional Q8_1 buffer
    int q8_out_fmt,
    void* workspace,
    int M,
    int hc,
    int n_embd,
    int hc_lr,
    float eps,
    qwen4m_stream_t stream
);

// ============================================================================
// 2. GPU-Resident Token Embedding Gather + GPU PLE Hash/Gather + Layer-1 PLE Forward
//    (Enables ONE single replayable full-40L HIP Graph with zero mid-pass host sync!)
// ============================================================================

// Gathers M (or B) token rows from GPU-resident token_embd.weight directly into
// 4-stream HC buffer [M, hc, n_embd] and/or flat buffer [M, n_embd] (for MTP).
// Supports BF16 (30), Q8_0 (8), ABYSS_Q5_128Z6 (105), ABYSS_Q4_128Z6 (104),
// ABYSS_Q5_G32 (103), ABYSS_Q4_G32 (102), F32 (0), F16 (1), Q4_0 (2), IQ4_NL (20),
// Q4_K (12), Q5_K (13), Q6_K (14).
int qwen4m_token_embd_gather(
    const void* tok_embd,      // [vocab_size, n_embd] in embd_type
    int embd_type,             // QWEN4_TYPE_*
    const uint32_t* token_ids, // [M] device uint32_t token IDs
    float* out_hc_opt,         // optional [M, hc, n_embd] FP32 (replicated across hc streams)
    float* out_flat_opt,       // optional [M, n_embd] FP32 (single stream; at least one non-NULL)
    int M,                     // >= 1
    int hc,                    // 4
    int n_embd,                // 2048
    int vocab_size,            // 248320
    qwen4m_stream_t stream
);

// GPU-resident PLE N-gram XOR hash + gather for single-sequence decode (M=1),
// speculative verify (M<=8), OR prefill (arbitrary T >= 1)!
//   - Matches exact HF Qwen4MoeTextNGramEmbedding (ngram_size=3, heads_per_ngram=8, 16x128=2048):
//       Bigram  (h=0..7):  ((t0*m0) ^ (t1*m1)) % vocab_size[h] + offset[h]
//       Trigram (h=8..15): ((t0*m0) ^ (t1*m1) ^ (t2*m2)) % vocab_size[h] + offset[h]
//   - EOS boundary reset: if p1 == eos_token_id -> t1=eos, t2=eos; else if p2 == eos -> t2=eos
//     (t0 == eos does NOT cut its own predecessor window, exact match to modeling_qwen4_moe.py:839!).
//   - d_hist: [2] uint32_t rolling history [t_{-2}, t_{-1}] oldest-first (init to [eos, eos]).
//   - Updates d_hist in-place iff update_hist != 0 (0 = rollback-safe speculative verify!).
//   - ple_table_type: IQ4_NL (20), Q8_0 (8), BF16 (30), F16 (1), F32 (0), Q4_0 (2).
int qwen4m_ple_ngram_gather(
    const void* ple_table,          // [total_rows, 128] GPU-resident per_layer_token_embd.weight
    int ple_table_type,             // QWEN4_TYPE_IQ4_NL / Q8_0 / BF16 / F16 / F32 / Q4_0
    const int64_t* d_multipliers,   // [3] device int64_t layer_multipliers
    const int64_t* d_vocab_sizes,   // [16] device int64_t ngram_heads_vocab_sizes
    const int64_t* d_offsets,       // [16] device int64_t ngram_heads_offsets
    const uint32_t* d_tokens,       // [M] device uint32_t current token IDs
    uint32_t* d_hist,               // [2] device uint32_t rolling history [t_{-2}, t_{-1}]
    float* out_ple,                 // [M, 2048] FP32 output PLE embeddings
    int M,                          // >= 1 (M=1 single-launch graph, M<=8 verify, or prefill T!)
    uint32_t eos_token_id,          // 248044
    int update_hist,                // 1: advance d_hist in-place, 0: read-only d_hist
    qwen4m_stream_t stream
);

// Batched GPU-resident PLE N-gram XOR hash + gather for continuous batching (B = 1..8,
// also serves unified B=1 HIP Graph!) in ONE race-free kernel launch!
//   - d_hist_pool: [max_slots, 2] uint32_t per-slot rolling history [t_{-2}, t_{-1}].
int qwen4m_ple_ngram_gather_batched(
    const void* ple_table,          // [total_rows, 128] GPU-resident per_layer_token_embd.weight
    int ple_table_type,             // QWEN4_TYPE_IQ4_NL / Q8_0 / BF16 / F16 / F32 / Q4_0
    const int64_t* d_multipliers,   // [3] device int64_t
    const int64_t* d_vocab_sizes,   // [16] device int64_t
    const int64_t* d_offsets,       // [16] device int64_t
    const uint32_t* d_tokens,       // [B] device uint32_t
    uint32_t* d_hist_pool,          // [max_slots, 2] device uint32_t
    const int32_t* d_slot_ids,      // [B] device int32_t active slot IDs
    float* out_ple,                 // [B, 2048] FP32
    int B,                          // 1..8
    uint32_t eos_token_id,          // 248044
    int update_hist,                // 1: advance per-slot history, 0: read-only
    qwen4m_stream_t stream
);

// Commits L accepted tokens from d_tokens[0..L-1] into rolling PLE history d_hist[2].
int qwen4m_ple_hist_commit(
    uint32_t* d_hist,         // [2] device uint32_t [t_{-2}, t_{-1}]
    const uint32_t* d_tokens, // [>= L] device uint32_t
    int L,                    // >= 1
    qwen4m_stream_t stream
);

// Layer-1 PLE gated injection + dilated causal depthwise Conv1D (kern=4, dilation=3, hist=9)
// + residual add into 4-stream HC. Works with both GPU-gathered and CPU-uploaded ple_emb!
int qwen4m_ple_forward(
    const float* hidden,        // [M, hc, n_embd] FP32
    const float* ple_emb,       // [M, n_embd] FP32 (GPU-gathered or H2D-uploaded)
    const void* w_ple_key,      // [hc * n_embd, n_embd] in key_type
    int key_type,               // QWEN4_TYPE_*
    const void* w_ple_value,    // [n_embd, n_embd] in val_type
    int val_type,               // QWEN4_TYPE_*
    const float* w_norm_key,    // [hc * n_embd] FP32 (pre-folded 1+w)
    const float* w_norm_query,  // [hc * n_embd] FP32 (pre-folded 1+w)
    const float* w_norm_conv,   // [hc * n_embd] FP32 (pre-folded 1+w)
    const void* w_conv1d,       // [hc * n_embd, kern] in conv_w_type (F32/F16/BF16)
    int conv_w_type,            // QWEN4_TYPE_F32 / F16 / BF16
    float* conv_hist,           // [(kern-1)*dilation, hc * n_embd] FP32
    float* out_hc,              // [M, hc, n_embd] FP32 (may alias hidden)
    float* norm_out_save_opt,   // optional [M, hc * n_embd] FP32 (for rollback-safe verify commit)
    void* workspace,            // >= qwen4m_ple_workspace_bytes(M, hc, n_embd)
    int M,
    int hc,                     // 4
    int n_embd,                 // 2048
    int kern,                   // 4
    int dilation,               // 3
    float eps,                  // 1e-6f
    int update_hist,            // 1: update conv_hist in-place, 0: read-only conv_hist
    qwen4m_stream_t stream
);

// Commits L accepted tokens from saved norm_out [M, hc_dim] into conv_hist [hist_len, hc_dim].
int qwen4m_ple_conv_commit(
    float* conv_hist,      // [hist_len, hc_dim] FP32 (in-place updated)
    const float* norm_out, // [>= L, hc_dim] FP32
    int hc_dim,            // 8192
    int hist_len,          // 9
    int L,                 // >= 1
    qwen4m_stream_t stream
);

// Batched Layer-1 PLE forward for B=1..8 independent sequences with per-slot conv_hist_pool.
int qwen4m_ple_forward_batched(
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
    void* workspace,               // >= qwen4m_ple_workspace_bytes(B, hc, n_embd)
    int B,                         // 1..8
    int hc,                        // 4
    int n_embd,                    // 2048
    int kern,                      // 4
    int dilation,                  // 3
    float eps,                     // 1e-6f
    int update_hist,               // 1: mutate per-slot hist, 0: read-only
    qwen4m_stream_t stream
);

// ============================================================================
// 3. 30L Gated DeltaNet (16K / 32V / D=128, QKV=8192, VAL=4096, conv=4, sigmoid(z))
//    CRITICAL P0: Direct HF `repeat_interleave(2)` mapping `kh = vh >> 1`
//    (V-heads 0,1 -> K0, 2,3 -> K1, ... — NOT vh % 16!).
//    `RMSNormGated` uses raw 1-centered ssm_norm_w (NOT 1+w) and sigmoid(z).
// ============================================================================

int qwen4m_deltanet_conv1d_prefill(
    const float* qkv_mixed, // [T, conv_dim] FP32 (conv_dim = 8192)
    const float* conv_w,    // [conv_dim, 4] FP32
    float* conv_hist,       // [3, conv_dim] FP32 (in-place updated)
    float* conv_out,        // [T, conv_dim] FP32
    int conv_dim,           // 8192
    int T,                  // >= 1
    qwen4m_stream_t stream
);

int qwen4m_deltanet_conv1d_decode(
    const float* qkv_mixed, // [M, conv_dim] FP32
    const float* conv_w,    // [conv_dim, 4] FP32
    float* conv_hist,       // [3, conv_dim] FP32
    float* conv_out,        // [M, conv_dim] FP32
    int conv_dim,           // 8192
    int M,                  // 1..32
    int update_hist,        // 1: mutate conv_hist, 0: read-only
    qwen4m_stream_t stream
);

int qwen4m_deltanet_conv1d_commit_batched(
    float* conv_hist_all,          // [n_layers, hist_layer_stride] FP32
    const float* qkv_mixed_all,    // [n_layers, qkv_layer_stride] FP32
    int n_layers,                  // 30
    int conv_dim,                  // 8192
    size_t hist_layer_stride,      // floats between layers (e.g. 3 * 8192)
    size_t qkv_layer_stride,       // floats between layers (e.g. M_cap * 8192)
    int L,                         // 1..32 accepted prefix length
    qwen4m_stream_t stream
);

int qwen4m_deltanet_conv1d_batched(
    const float* qkv_mixed,        // [B, conv_dim] FP32
    const float* conv_w,           // [conv_dim, 4] FP32
    float* conv_hist_pool,         // [max_slots, 30, 3, conv_dim] FP32
    size_t hist_slot_stride_floats,
    size_t hist_layer_off_floats,
    const int32_t* d_slot_ids,     // [B]
    float* conv_out,               // [B, conv_dim] FP32
    int conv_dim,                  // 8192
    int B,                         // 1..8
    int update_hist,
    qwen4m_stream_t stream
);

int qwen4m_deltanet_prefill(
    const float* conv_out,    // [T, 8192] FP32
    const float* z_gate,      // [T, 4096] FP32 (nullable -> skips norm+gate)
    const float* alpha_raw,   // [T, 32] FP32
    const float* beta_raw,    // [T, 32] FP32
    const float* ssm_dt_bias, // [32] FP32
    const float* ssm_a,       // [32] FP32 (-exp(A_log))
    const float* ssm_norm_w,  // [128] FP32 (raw 1-centered!)
    void* state,              // [32, 128, 128] FP32 or FP16 (in-place updated)
    int state_is_f16,         // QWEN4M_DN_STATE_F32 (0) or QWEN4M_DN_STATE_F16 (1)
    float* core_out,          // [T, 4096] FP32
    int T,                    // >= 1
    float eps,                // 1e-6f
    qwen4m_stream_t stream
);

int qwen4m_deltanet_decode(
    const float* conv_out,    // [M, 8192] FP32
    const float* z_gate,      // [M, 4096] FP32 (nullable)
    const float* alpha_raw,   // [M, 32] FP32
    const float* beta_raw,    // [M, 32] FP32
    const float* ssm_dt_bias, // [32] FP32
    const float* ssm_a,       // [32] FP32
    const float* ssm_norm_w,  // [128] FP32 (raw 1-centered!)
    void* state,              // [32, 128, 128] FP32 or FP16
    int state_is_f16,         // 0 = FP32, 1 = FP16
    float* core_out,          // [M, 4096] FP32
    int M,                    // 1..32
    float eps,                // 1e-6f
    int update_state,         // 1: write final S back, 0: read-only S (rollback-safe verify)
    qwen4m_stream_t stream
);

// Ping-pong zero-copy verify DeltaNet decode: reads state_in (untouched!) and writes
// final post-M state directly to state_out (0.00 ms host pointer flip on full-accept L==M!).
int qwen4m_deltanet_decode_pingpong(
    const float* conv_out,    // [M, 8192] FP32
    const float* z_gate,      // [M, 4096] FP32 (nullable)
    const float* alpha_raw,   // [M, 32] FP32
    const float* beta_raw,    // [M, 32] FP32
    const float* ssm_dt_bias, // [32] FP32
    const float* ssm_a,       // [32] FP32
    const float* ssm_norm_w,  // [128] FP32 (raw 1-centered!)
    const void* state_in,     // [32, 128, 128] FP32 or FP16 (read-only!)
    void* state_out,          // [32, 128, 128] FP32 or FP16 (written with post-M state!)
    int state_is_f16,         // 0 = FP32, 1 = FP16
    float* core_out,          // [M, 4096] FP32
    int M,                    // 1..32
    float eps,                // 1e-6f
    qwen4m_stream_t stream
);

int qwen4m_deltanet_decode_batched(
    const float* conv_out,         // [B, 8192] FP32
    const float* z_gate,           // [B, 4096] FP32 (nullable)
    const float* alpha_raw,        // [B, 32] FP32
    const float* beta_raw,         // [B, 32] FP32
    const float* ssm_dt_bias,      // [32] FP32
    const float* ssm_a,            // [32] FP32
    const float* ssm_norm_w,       // [128] FP32 (raw 1-centered!)
    void* state_pool,              // [max_slots, 30, 32, 128, 128] FP32 or FP16
    size_t state_slot_stride_bytes,
    size_t state_layer_off_bytes,
    const int32_t* d_slot_ids,     // [B]
    int state_is_f16,              // 0 = FP32, 1 = FP16
    float* core_out,               // [B, 4096] FP32
    int B,                         // 1..8
    float eps,                     // 1e-6f
    int update_state,
    qwen4m_stream_t stream
);

int qwen4m_deltanet_state_commit_batched(
    const float* conv_out_all,       // [n_layers, conv_out_layer_stride] FP32
    const float* alpha_raw_all,      // [n_layers, ab_layer_stride] FP32
    const float* beta_raw_all,       // [n_layers, ab_layer_stride] FP32
    const float* const* ssm_dt_ptrs, // [n_layers] device array of device ptrs to [32] FP32
    const float* const* ssm_a_ptrs,  // [n_layers] device array of device ptrs to [32] FP32
    void* states_all,                // [n_layers, state_layer_stride_elems] FP32 or FP16
    int state_is_f16,                // 0 = FP32, 1 = FP16
    int n_layers,                    // 30
    size_t conv_out_layer_stride,    // floats between layers
    size_t ab_layer_stride,          // floats between layers
    size_t state_layer_stride_elems, // elements (floats or halfs) between layers (>= 32*128*128)
    int L,                           // 1..32 accepted prefix length
    float eps,                       // 1e-6f
    qwen4m_stream_t stream
);

int qwen4m_deltanet_state_copy(
    void* dst_states,
    const void* src_states,
    int n_layers,
    int state_is_f16,
    qwen4m_stream_t stream
);

// ============================================================================
// 4. 10L QSA Lightning Indexer (4x Pooled-Block Cache) + Sparse Top-2051 GQA
//    (16Q / 2KV / GQA=8 / D=256, scale=1/16, partial RoPE64 [11,11,10,0], base=1e7)
//    Indexer: 4Q / 1KV D=128, FP32 mean -> BF16 cast -> k_layernorm -> RoPE64 at 4*b,
//             score = sum_{h=0..3} relu(q_h . k_blk) / sqrt(128).
// ============================================================================

int qwen4m_qsa_prep_and_store(
    const float* q_full,         // optional [M, 8192] FP32 (NULL -> indexer-only for Turbo4)
    const float* k_in,           // [M, 512] FP32 (2 KV heads x 256)
    const float* v_in,           // [M, 512] FP32 (2 KV heads x 256)
    const float* q_norm_w,       // [256] FP32 (pre-folded 1+w)
    const float* k_norm_w,       // [256] FP32 (pre-folded 1+w)
    const int32_t* pos_4d,       // optional [M, 4] device array; NULL -> sequential base_pos + t
    float* q_rot_out,            // [M, 16, 256] FP32
    float* gate_out,             // [M, 16, 256] FP32
    void* k_cache,               // [max_ctx, 2, 256] F16 or Q8_0
    void* v_cache,               // [max_ctx, 2, 256] F16 or Q8_0
    const float* q_idx_in,       // optional [M, 4, 128] FP32 (NULL -> skip indexer)
    const float* k_idx_raw_in,   // optional [M, 128] FP32
    const float* idx_q_norm_w,   // optional [128] FP32 (pre-folded 1+w)
    const float* idx_k_norm_w,   // optional [128] FP32 (pre-folded 1+w)
    float* q_idx_rot_out,        // optional [M, 4, 128] FP32
    void* k_idx_pooled_cache,    // optional [max_blocks, 128] F16 or Q8_0
    float* k_idx_tail,           // optional [3, 128] FP32
    int kv_type,                 // QWEN4M_KV_F16 or QWEN4M_KV_Q8_0
    int idx_kv_type,             // QWEN4M_KV_F16 or QWEN4M_KV_Q8_0
    int M,                       // >= 1
    int base_pos,                // >= 0
    float eps,                   // 1e-6f
    int update_tail,             // 1: update k_idx_tail in-place, 0: read-only tail
    qwen4m_stream_t stream
);

int qwen4m_qsa_idx_tail_commit(
    float* k_idx_tail,         // [3, 128] FP32 (in-place updated)
    const float* k_idx_raw_in, // [>= accepted_len, 128] FP32
    int base_pos,
    int accepted_len,          // >= 1
    qwen4m_stream_t stream
);

// HIP-Graph-safe QSA indexer tail commit reading base_pos from GPU device memory.
int qwen4m_qsa_idx_tail_commit_graph(
    float* k_idx_tail,         // [3, 128] FP32 (in-place updated)
    const float* k_idx_raw_in, // [>= accepted_len, 128] FP32
    const int32_t* d_pos,      // device pointer to single int32_t base_pos
    int accepted_len,          // >= 1
    qwen4m_stream_t stream
);

int qwen4m_qsa_indexer_topk(
    const float* q_idx_rot,         // [M, 4, 128] FP32
    const void* k_idx_pooled_cache, // [max_blocks, 128] F16 or Q8_0
    int32_t* out_selected_blocks,   // [M, top_k_blocks] int32_t
    int32_t* out_n_selected,        // [M] int32_t
    void* workspace,                // [M * max_blocks] FP32 scratch
    int idx_kv_type,                // QWEN4M_KV_F16 or QWEN4M_KV_Q8_0
    int M,                          // >= 1
    int base_pos,                   // >= 0
    int top_k_blocks,               // 512 (2048 tokens)
    qwen4m_stream_t stream
);

int qwen4m_qsa_sparse_attn(
    const float* q_rot,                 // [M, 16, 256] FP32
    const float* gate_opt,              // optional [M, 16, 256] FP32 (fuses * sigmoid(gate))
    const void* k_cache,                // [max_ctx, 2, 256] F16 or Q8_0
    const void* v_cache,                // [max_ctx, 2, 256] F16 or Q8_0
    const int32_t* selected_blocks_opt, // optional [M, top_k_blocks] int32_t
    const int32_t* n_selected_opt,      // optional [M] int32_t
    float* attn_out,                    // [M, 16, 256] FP32
    void* workspace_opt,                // optional Split-K scratch
    size_t workspace_bytes,
    int kv_type,                        // QWEN4M_KV_F16 or QWEN4M_KV_Q8_0
    int M,                              // >= 1
    int base_pos,                       // >= 0
    int top_k_blocks,                   // 512
    qwen4m_stream_t stream
);

// HIP-Graph-Safe M=1 Device-Pos Contiguous QSA Variants
int qwen4m_qsa_prep_and_store_graph(
    const float* q_full,         // optional [1, 8192] FP32 (NULL -> indexer-only for Turbo4)
    const float* k_in,           // [1, 512] FP32
    const float* v_in,           // [1, 512] FP32
    const float* q_norm_w,       // [256] FP32
    const float* k_norm_w,       // [256] FP32
    const int32_t* pos_4d,       // optional [1, 4]
    float* q_rot_out,            // [1, 16, 256] FP32
    float* gate_out,             // [1, 16, 256] FP32
    void* k_cache,               // [max_ctx, 2, 256] F16 or Q8_0
    void* v_cache,               // [max_ctx, 2, 256] F16 or Q8_0
    const float* q_idx_in,       // optional [1, 4, 128] FP32
    const float* k_idx_raw_in,   // optional [1, 128] FP32
    const float* idx_q_norm_w,   // optional [128] FP32
    const float* idx_k_norm_w,   // optional [128] FP32
    float* q_idx_rot_out,        // optional [1, 4, 128] FP32
    void* k_idx_pooled_cache,    // optional [max_blocks, 128] F16 or Q8_0
    float* k_idx_tail,           // optional [3, 128] FP32
    int kv_type,
    int idx_kv_type,
    const int32_t* d_pos,        // device pointer to single int32_t base_pos (>= 0), M=1 fixed
    float eps,
    int update_tail,
    qwen4m_stream_t stream
);

int qwen4m_qsa_indexer_topk_graph(
    const float* q_idx_rot,         // [1, 4, 128] FP32
    const void* k_idx_pooled_cache, // [max_blocks, 128] F16 or Q8_0
    int32_t* out_selected_blocks,   // [1, top_k_blocks] int32_t
    int32_t* out_n_selected,        // [1] int32_t
    void* workspace,                // >= qwen4m_qsa_indexer_workspace_bytes(1, max_blocks)
    int idx_kv_type,
    const int32_t* d_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
);

int qwen4m_qsa_sparse_attn_graph(
    const float* q_rot,                 // [1, 16, 256] FP32
    const float* gate_opt,              // optional [1, 16, 256] FP32
    const void* k_cache,                // [max_ctx, 2, 256] F16 or Q8_0
    const void* v_cache,                // [max_ctx, 2, 256] F16 or Q8_0
    const int32_t* selected_blocks_opt, // optional [1, top_k_blocks]
    const int32_t* n_selected_opt,      // optional [1]
    float* attn_out,                    // [1, 16, 256] FP32
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    const int32_t* d_pos,
    int top_k_blocks,
    int use_sparse,
    int fixed_n_splits,
    qwen4m_stream_t stream
);

// HIP-Graph-Safe M=1..8 Linear-Verify Device-Pos Contiguous QSA Variants (positions *d_pos + 0..M-1)
int qwen4m_qsa_prep_and_store_verify_graph(
    const float* q_full,         // optional [M, 8192] FP32 (NULL -> indexer-only for Turbo4)
    const float* k_in,           // [M, 512] FP32
    const float* v_in,           // [M, 512] FP32
    const float* q_norm_w,       // [256] FP32
    const float* k_norm_w,       // [256] FP32
    const int32_t* pos_4d,       // optional [M, 4]
    float* q_rot_out,            // [M, 16, 256] FP32
    float* gate_out,             // [M, 16, 256] FP32
    void* k_cache,               // [max_ctx, 2, 256] F16 or Q8_0
    void* v_cache,               // [max_ctx, 2, 256] F16 or Q8_0
    const float* q_idx_in,       // optional [M, 4, 128] FP32
    const float* k_idx_raw_in,   // optional [M, 128] FP32
    const float* idx_q_norm_w,   // optional [128] FP32
    const float* idx_k_norm_w,   // optional [128] FP32
    float* q_idx_rot_out,        // optional [M, 4, 128] FP32
    void* k_idx_pooled_cache,    // optional [max_blocks, 128] F16 or Q8_0
    float* k_idx_tail,           // optional [3, 128] FP32
    int kv_type,
    int idx_kv_type,
    int M,                       // 1..8
    const int32_t* d_pos,        // device pointer to single int32_t base_pos
    float eps,
    int update_tail,
    qwen4m_stream_t stream
);

int qwen4m_qsa_indexer_topk_verify_graph(
    const float* q_idx_rot,         // [M, 4, 128] FP32
    const void* k_idx_pooled_cache, // [max_blocks, 128] F16 or Q8_0
    int32_t* out_selected_blocks,   // [M, top_k_blocks] int32_t
    int32_t* out_n_selected,        // [M] int32_t
    void* workspace,                // >= qwen4m_qsa_indexer_workspace_bytes(M, max_blocks)
    int idx_kv_type,
    int M,                          // 1..8
    const int32_t* d_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
);

int qwen4m_qsa_sparse_attn_verify_graph(
    const float* q_rot,                 // [M, 16, 256] FP32
    const float* gate_opt,              // optional [M, 16, 256] FP32
    const void* k_cache,                // [max_ctx, 2, 256] F16 or Q8_0
    const void* v_cache,                // [max_ctx, 2, 256] F16 or Q8_0
    const int32_t* selected_blocks_opt, // optional [M, top_k_blocks]
    const int32_t* n_selected_opt,      // optional [M]
    float* attn_out,                    // [M, 16, 256] FP32
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    int M,                              // 1..8
    const int32_t* d_pos,
    int top_k_blocks,
    int use_sparse,
    int fixed_n_splits,
    qwen4m_stream_t stream
);

// Paged KV (KV_PAGE_SIZE = 64 -> 16 pooled indexer blocks/page) & Batched B=1..8 QSA Variants
int qwen4m_qsa_prep_and_store_paged(
    const float* q_full,             // optional [M, 8192] FP32 (NULL -> indexer-only for Turbo4)
    const float* k_in,               // [M, 512] FP32
    const float* v_in,               // [M, 512] FP32
    const float* q_norm_w,           // [256] FP32
    const float* k_norm_w,           // [256] FP32
    const int32_t* pos_4d,           // optional [M, 4]
    float* q_rot_out,                // [M, 16, 256] FP32
    float* gate_out,                 // [M, 16, 256] FP32
    void* k_cache,                   // [num_pages * 64, 2, 256] F16 or Q8_0
    void* v_cache,                   // [num_pages * 64, 2, 256] F16 or Q8_0
    const int32_t* d_block_table,    // [num_seq_pages] physical page IDs
    const float* q_idx_in,           // optional [M, 4, 128] FP32
    const float* k_idx_raw_in,       // optional [M, 128] FP32
    const float* idx_q_norm_w,       // optional [128] FP32
    const float* idx_k_norm_w,       // optional [128] FP32
    float* q_idx_rot_out,            // optional [M, 4, 128] FP32
    void* k_idx_pooled_cache,        // optional [num_pages * 16, 128] F16 or Q8_0
    float* k_idx_tail,               // optional [3, 128] FP32
    int kv_type,
    int idx_kv_type,
    int M,
    int base_pos,
    float eps,
    int update_tail,
    qwen4m_stream_t stream
);

int qwen4m_qsa_prep_and_store_batched(
    const float* q_full,             // optional [B, 8192] FP32 (NULL -> indexer-only for Turbo4)
    const float* k_in,               // [B, 512] FP32
    const float* v_in,               // [B, 512] FP32
    const float* q_norm_w,           // [256] FP32
    const float* k_norm_w,           // [256] FP32
    float* q_rot_out,                // [B, 16, 256] FP32
    float* gate_out,                 // [B, 16, 256] FP32
    void* k_cache,                   // [num_pages * 64, 2, 256] F16 or Q8_0
    void* v_cache,                   // [num_pages * 64, 2, 256] F16 or Q8_0
    const int32_t* d_block_tables,   // [B, max_pages_per_seq]
    int max_pages_per_seq,
    const int32_t* d_pos,            // [B]
    const int32_t* d_slot_ids,       // [B]
    const float* q_idx_in,           // optional [B, 4, 128] FP32
    const float* k_idx_raw_in,       // optional [B, 128] FP32
    const float* idx_q_norm_w,       // optional [128] FP32
    const float* idx_k_norm_w,       // optional [128] FP32
    float* q_idx_rot_out,            // optional [B, 4, 128] FP32
    void* k_idx_pooled_cache,        // optional [num_pages * 16, 128] F16 or Q8_0
    float* k_idx_tail_pool,          // optional [max_slots, 10, 3, 128] FP32
    size_t tail_slot_stride_floats,
    size_t tail_layer_off_floats,
    int kv_type,
    int idx_kv_type,
    int B,                           // 1..8
    float eps,
    int update_tail,
    qwen4m_stream_t stream
);

int qwen4m_qsa_indexer_topk_paged(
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
    qwen4m_stream_t stream
);

int qwen4m_qsa_indexer_topk_batched(
    const float* q_idx_rot,          // [B, 4, 128] FP32
    const void* k_idx_pooled_cache,  // [num_pages * 16, 128]
    const int32_t* d_block_tables,   // [B, max_pages_per_seq]
    int max_pages_per_seq,
    const int32_t* d_pos,            // [B]
    int32_t* out_selected_blocks,    // [B, top_k_blocks]
    int32_t* out_n_selected,         // [B]
    void* workspace,                 // >= B * score_row_stride * sizeof(float)
    int score_row_stride,            // fixed stride >= max_ctx / 4
    int idx_kv_type,
    int B,                           // 1..8
    int top_k_blocks,                // 512
    qwen4m_stream_t stream
);

int qwen4m_qsa_sparse_attn_paged(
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
    qwen4m_stream_t stream
);

int qwen4m_qsa_sparse_attn_batched(
    const float* q_rot,              // [B, 16, 256]
    const float* gate_opt,           // optional [B, 16, 256]
    const void* k_cache,             // [num_pages * 64, 2, 256]
    const void* v_cache,             // [num_pages * 64, 2, 256]
    const int32_t* d_block_tables,   // [B, max_pages_per_seq]
    int max_pages_per_seq,
    const int32_t* d_pos,            // [B]
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    float* attn_out,                 // [B, 16, 256]
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_type,
    int B,                           // 1..8
    int top_k_blocks,                // 512
    int use_sparse,                  // 0: dense causal, 1: sparse selected_blocks + tail
    int fixed_n_splits,              // 1..20
    qwen4m_stream_t stream
);

// ============================================================================
// 5. Native 1-Layer MTP Helpers (Exact match to Qwen4 `mtp.*` equations!)
//    - mtp.pre_fc_norm_embedding: ungrouped (1+w) RMSNorm over 2048
//    - mtp.pre_fc_norm_hidden:    UNGROUPED (1+w) RMSNorm over ALL 8192 elems!
//    - mtp.fc_embedding: [2048, 2048] applied to e_n [M, 2048] -> e_p [M, 2048]
//    - mtp.fc_hidden:    [2048, 2048] applied per-stream to h_n.view(M*4, 2048) -> h_p [M, 4, 2048]
//    - Broadcast add:    x_in[m, c, d] = h_p[m, c, d] + e_p[m, d] -> [M, 8192]
// ============================================================================

// General ungrouped RMSNorm over full `dim` (single-pass register-cached for dim=2048 & dim=8192!):
//   out[m, d] = x[m, d] * rsqrtf(mean_d(x[m, d]^2) + eps) * (w_opt ? w[d] : 1.0f).
int qwen4m_rmsnorm_f32(
    const float* x,       // [M, dim] FP32
    const float* w_opt,   // optional [dim] FP32 (pre-folded 1+w; NULL -> unit weight)
    float* out,           // [M, dim] FP32 (may alias x)
    int M,                // >= 1
    int dim,              // 2048 or 8192 (or arbitrary > 0)
    float eps,            // 1e-6f
    qwen4m_stream_t stream
);

// Fused 1-launch MTP pre-FC normalization for BOTH embedding [M, 2048] (ungrouped 2048)
// AND hidden [M, 8192] (UNGROUPED full 8192!) with optional direct Q8_1 quantization
// (GROUP128 for qwen38_gemm_q8_* OR FAST32 for qwen4_gemm_q8_1)!
int qwen4m_mtp_pre_fc_norm(
    const float* embd,        // [M, n_embd] FP32
    const float* w_norm_embd, // [n_embd] FP32 (pre-folded 1+w)
    const float* hidden_hc,   // [M, hc * n_embd] FP32
    const float* w_norm_hid,  // [hc * n_embd] FP32 (pre-folded 1+w, UNGROUPED over hc*n_embd!)
    float* embd_norm_out,     // [M, n_embd] FP32
    void* embd_q8_opt,        // optional Q8_1 buffer for embd ([M, n_embd])
    float* hid_norm_out,      // [M, hc * n_embd] FP32
    void* hid_q8_opt,         // optional Q8_1 buffer for hidden ([M * hc, n_embd])
    int q8_out_fmt,           // QWEN4M_Q8_FMT_GROUP128 (0) or QWEN4M_Q8_FMT_FAST32 (1)
    int M,                    // >= 1
    int hc,                   // 4
    int n_embd,               // 2048
    float eps,                // 1e-6f
    qwen4m_stream_t stream
);

// MTP residual broadcast-add:
//   out_hc[m, c, d] = h_proj[m, c, d] + e_proj[m, d]   (out_hc may alias h_proj!)
int qwen4m_hc_broadcast_add(
    const float* h_proj,  // [M, hc, n_embd] FP32
    const float* e_proj,  // [M, n_embd] FP32
    float* out_hc,        // [M, hc, n_embd] FP32 (may alias h_proj)
    int M,                // >= 1
    int hc,               // 4
    int n_embd,           // 2048
    qwen4m_stream_t stream
);

// ============================================================================
// 6. Batched / Speculative & Single-Graph Glue Helpers
// ============================================================================

// HIP-Graph-safe greedy argmax over logits [B, V] (deterministic tie-break: smaller token ID).
int qwen4m_argmax_token(
    const float* d_logits,    // [B, V] FP32
    uint32_t* d_out_tokens,   // [B] uint32_t
    float* d_out_vals_opt,    // optional [B] FP32
    int B,                    // 1..32
    int V,                    // 248320
    qwen4m_stream_t stream
);

// HIP-Graph-safe device copy of sampled token IDs into next-step input token buffer,
// with optional in-place position increment `d_pos_opt[b] += pos_delta`.
int qwen4m_copy_sampled_to_next_token(
    const uint32_t* d_sampled_tokens, // [B] uint32_t
    uint32_t* d_next_tokens,          // [B] uint32_t
    int32_t* d_pos_opt,               // optional [B] int32_t (incremented by pos_delta if != NULL)
    int B,                            // 1..32
    int pos_delta,                    // e.g. 1 to advance position in-graph, 0 to skip
    qwen4m_stream_t stream
);

// HIP-Graph-safe extraction of argmax token ID from qwen4_logits_sample_top256_batched
// packed output (`d_top256_packed[b * 516 + 1]`) into `d_next_tokens[b]`,
// with optional `d_pos_opt[b] += pos_delta`.
int qwen4m_copy_top256_argmax_to_next_token(
    const uint32_t* d_top256_packed,  // [B * 516] uint32_t output of qwen4_logits_sample_top256_batched
    uint32_t* d_next_tokens,          // [B] uint32_t
    int32_t* d_pos_opt,               // optional [B] int32_t
    int B,                            // 1..8
    int pos_delta,                    // e.g. 1 or 0
    qwen4m_stream_t stream
);

// ============================================================================
// 7. High-BW BF16 GEMV/WMMA (Indexer + Router) & Fused Wave32 BF16 MoE Router
// ============================================================================

// Coalesced uint4 BF16 GEMV (M <= 8, bit-exact across M=1..8, ~200+ GB/s) and
// native BF16 WMMA (M > 8, BM=64, BN=64, BK=64) for QSA indexer.{q,k}_proj and MoE routers.
// Requires (K & 7) == 0 for M <= 8 and (K & 15) == 0 for M > 8.
int qwen4m_gemm_bf16(
    const void* w_bf16,      // [N, K] BF16 (row-major uint16_t)
    const float* x_f32,      // [M, K] FP32
    float* out_f32,          // [M, N] FP32
    int M,
    int N,
    int K,
    int add_residual,
    qwen4m_stream_t stream
);

// High-BW BF16 MoE Router + Zero-LDS Wave32 Softmax/TopK + CSR Schedule Builder.
// Drop-in fast replacement for qwen4_moe_router_topk when gate_inp is BF16 and n_experts <= 256!
int qwen4m_moe_router_topk_bf16(
    const float* x,                  // [M, K] FP32
    const void* gate_inp_bf16,       // [n_experts, K] BF16
    int32_t* out_expert_ids,         // [M, top_k] int32_t
    float* out_expert_weights,       // [M, top_k] FP32
    int32_t* out_unique_experts,     // optional [n_experts] int32_t
    int32_t* out_offsets,            // optional [n_experts + 1] int32_t
    int32_t* out_pair_tokens,        // optional [M * top_k] int32_t
    int32_t* out_pair_slots,         // optional [M * top_k] int32_t
    int32_t* out_n_unique,           // optional [1] int32_t
    void* workspace,                 // >= M * n_experts * sizeof(float)
    int M,
    int K,
    int n_experts,                   // <= 256
    int top_k,                       // <= 16
    int norm_topk_prob,
    float weights_scale,
    qwen4m_stream_t stream
);

#ifdef __cplusplus
}
#endif
