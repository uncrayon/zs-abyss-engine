//! Native 1-Layer Multi-Token Prediction (`mtp.*`) speculative drafting engine for
//! `Qwen4-35B-A3B` (`qwen4moe`).
//!
//! Implements the exact native Qwen4 MTP architecture:
//!   1. `emb = embed_tokens(t)` (`[M, 2048]`)
//!   2. `qwen4m_mtp_pre_fc_norm`: `RMSNorm_2048(emb)` + **UNGROUPED** `RMSNorm_8192(h_hc)`,
//!      emitting `GROUP128` (or `FAST32`) Q8_1 directly for `fc_embedding` & `fc_hidden`.
//!   3. `e_proj = fc_embedding(e_norm)` (`M` rows) and `h_proj = fc_hidden(h_norm)` (`4*M` rows).
//!   4. `qwen4m_hc_broadcast_add`: `x_in[m, c, d] = h_proj[m, c, d] + e_proj[m, d]`.
//!   5. `mtp.blk.0`: 1 QSA layer (16Q/2KV/D=256 + 4Q/1KV Lightning Indexer, supporting
//!      `F16`, `Q8_0`, AND `TurboQuant4` KV caches!) + MoE (256E/top-8 + shared expert) + HC.
//!   6. `mtp.output_hc` -> shared `output.weight` LM head.
//!
//! State-machine invariant before every draft round (at target `n_past == L`, next token `t_L`):
//!   - `mtp.n_past == L - 1`
//!   - `mtp.d_pending_h == target_h_{L-1}` (pre-`output_hc` 4-stream `[1, 8192]` from layer 39)
//!   - Step `j = 0`: pairs `(d_pending_h, t_L)` at `pos = L - 1` (100% ground-truth!),
//!     immediately saves `d_k_idx_tail -> d_k_idx_tail_post0` (`pos = L`), emits `d_1` & `mtp_h_0`.
//!   - Steps `j = 1..K-1`: chains `(mtp_h_{j-1}, d_j)` at `pos = L - 1 + j` -> emits `d_{j+1}`.
//!   - After target verifies `[t_L, d_1..d_K]` and accepts `a` drafts (`0 <= a <= K`):
//!     - Restore `d_k_idx_tail` from `d_k_idx_tail_post0` (`pos = L`), advance `mtp.n_past += 1`.
//!     - If `a >= 1`: overwrite speculative KV slots `L..L+a-1` with exact
//!       `(target_d_res_hc[0..a], accepted_drafts[0..a])` (no LM head) and advance `mtp.n_past += a`.
//!     - Save `target_d_res_hc[a]` (`h_{L+a}`) -> `d_pending_h`.
//!     - Invariant holds identically (`mtp.n_past == L + a == target.n_past - 1`)!

#![allow(dead_code)]

#[cfg(abyss_rocm)]
use crate::quant::KvCacheType;
#[cfg(abyss_rocm)]
use crate::qwen4_engine::ffi::*;
#[cfg(abyss_rocm)]
use crate::qwen4_engine::residency::Qwen4Weights;
#[cfg(abyss_rocm)]
use crate::qwen4_engine::target::{
    align_up_256, copy_h2d_sync, dispatch_gemm, dispatch_lm_head, dispatch_moe_block,
    dispatch_qsa_qkv, kv_codes_for, kv_slot_bytes_for, launch_hc_combine_and_mix,
    launch_hc_combine_and_output_mix, launch_hc_mix, select_hc_q8_target_for_dense,
    wants_fast32_q8_1, HcQ8Target, MoeScratch,
};
#[cfg(abyss_rocm)]
use crate::quant::GgmlType;
use crate::sampler::TopPDistribution;
#[cfg(abyss_rocm)]
use std::collections::HashMap;
#[cfg(abyss_rocm)]
use std::ffi::c_void;

pub const DEFAULT_MTP_STEPS: usize = 3;
pub const MAX_MTP_STEPS: usize = 4;

/// Host-RAM checkpoint of MTP state (only ~33.5 KiB!) for multi-turn / prefix cache restore.
#[derive(Clone)]
pub struct Qwen4MtpCheckpoint {
    pub n_past: usize,
    pub pending_h: Vec<f32>,
    pub k_idx_tail: Vec<f32>,
}

/// Output of one chained MTP drafting round (`K = 1..=4`).
pub struct MtpDraftOutput {
    pub draft_tokens: Vec<u32>,
    /// Populated when stochastic sampling (`temp > 0`) for exact lossless rejection sampling.
    pub draft_dists: Vec<TopPDistribution>,
}

#[cfg(abyss_rocm)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MtpDecodeGraphKey {
    need_logits: bool,
    use_sparse: bool,
    fixed_n_splits: i32,
}

#[cfg(abyss_rocm)]
pub struct Qwen4MtpExecutor {
    // CRITICAL DROP ORDER: destroy captured HIP Graph execs BEFORE freeing any DeviceBuf!
    decode_graphs: HashMap<MtpDecodeGraphKey, HipGraphExec>,

    pub ctx_size: usize,
    pub max_idx_blocks: usize,
    pub kv_type: KvCacheType,
    pub kv_code: i32,
    pub idx_kv_code: i32,
    pub kv_slot_bytes: usize,
    pub idx_block_bytes: usize,
    pub n_past: usize,
    pub prefill_cap: usize,
    pub graphs_enabled: bool,

    // Cached geometry
    embd: usize,
    hc_count: usize,
    hc_dim: usize,
    hc_low_rank: usize,
    qsa_q_dim: usize,
    qsa_q_full_dim: usize,
    qsa_kv_dim: usize,
    idx_q_dim: usize,
    idx_head_dim: usize,
    idx_top_k_blocks: usize,
    n_experts: usize,
    n_experts_used: usize,
    moe_ff: usize,
    shexp_ff: usize,
    vocab: usize,
    eps: f32,
    gpu_token_embd: bool,

    // Persistent 1-layer MTP QSA KV + pooled indexer cache + partial tails
    d_k_cache: DeviceBuf<u8>,
    d_v_cache: DeviceBuf<u8>,
    d_idx_k_cache: DeviceBuf<u8>,
    d_k_idx_tail: DeviceBuf<f32>,       // [3, 128] live partial block
    d_k_idx_tail_post0: DeviceBuf<f32>, // [3, 128] snapshot after ground-truth j=0
    d_pending_h: DeviceBuf<f32>,        // [1, 8192] target_h_{L-1} waiting for t_L
    d_chain_h: DeviceBuf<f32>,          // [1, 8192] chained MTP hidden for j=1..K-1
    d_m1_h_in: DeviceBuf<f32>,          // [1, 8192] fixed input buffer for M=1 HIP Graph!

    // TurboQuant4 table (uploaded once when TurboQuant4 active)
    d_tq_params: DeviceBuf<f32>,

    // Pinned staging for M=1 decode graph & prefill chunks
    pinned_tokens: PinnedBuf<u32>,
    pinned_embd: PinnedBuf<f32>,
    pinned_pos: PinnedBuf<i32>,
    pinned_argmax: PinnedBuf<u32>,
    pinned_logits: PinnedBuf<f32>,
    d_step_tokens: DeviceBuf<u32>,
    d_step_pos: DeviceBuf<i32>,

    // MTP fusion & layer-0 scratch buffers (sized for `prefill_cap`)
    d_embd_in: DeviceBuf<f32>,
    d_embd_norm: DeviceBuf<f32>,
    d_hid_norm: DeviceBuf<f32>,
    d_embd_q8: DeviceBuf<u8>,
    d_hid_q8: DeviceBuf<u8>,
    d_e_proj: DeviceBuf<f32>,
    d_h_proj: DeviceBuf<f32>,
    d_res_hc: DeviceBuf<f32>,
    d_mixed: DeviceBuf<f32>,
    d_inject_w: [DeviceBuf<f32>; 2],
    d_block_out: DeviceBuf<f32>,
    d_x_q8_group: DeviceBuf<u8>,
    d_x_q8_fast32: DeviceBuf<u8>,
    d_hc_ws: DeviceBuf<u8>,

    // QSA scratch
    d_qsa_q_full: DeviceBuf<f32>,
    d_qsa_k: DeviceBuf<f32>,
    d_qsa_v: DeviceBuf<f32>,
    d_qsa_q_rot: DeviceBuf<f32>,
    d_qsa_q_proj: DeviceBuf<f32>,
    d_qsa_gate: DeviceBuf<f32>,
    d_qsa_attn_out: DeviceBuf<f32>,
    d_idx_q: DeviceBuf<f32>,
    d_idx_k: DeviceBuf<f32>,
    d_idx_q_rot: DeviceBuf<f32>,
    d_qsa_sel_blocks: DeviceBuf<i32>,
    d_qsa_n_selected: DeviceBuf<i32>,
    d_qsa_idx_ws: DeviceBuf<u8>,
    d_qsa_attn_ws: DeviceBuf<u8>,

    // MoE + Shared Expert scratch
    d_moe_expert_ids: DeviceBuf<i32>,
    d_moe_expert_weights: DeviceBuf<f32>,
    d_moe_unique: DeviceBuf<i32>,
    d_moe_offsets: DeviceBuf<i32>,
    d_moe_pair_tokens: DeviceBuf<i32>,
    d_moe_pair_slots: DeviceBuf<i32>,
    d_moe_n_unique: DeviceBuf<i32>,
    d_moe_router_ws: DeviceBuf<u8>,
    d_moe_h_q8_group: DeviceBuf<u8>,
    d_moe_h_f32: DeviceBuf<f32>,
    d_moe_h_q8_fast32: DeviceBuf<u8>,
    d_moe_down_ws: DeviceBuf<u8>,
    moe_down_ws_max_m: usize,
    d_shexp_h_q8_group: DeviceBuf<u8>,
    d_shexp_gate_f32: DeviceBuf<f32>,
    d_shexp_up_f32: DeviceBuf<f32>,
    d_shexp_h_f32: DeviceBuf<f32>,
    d_shexp_h_q8_fast32: DeviceBuf<u8>,
    d_shexp_out: DeviceBuf<f32>,
    d_shexp_unique: DeviceBuf<i32>,
    d_shexp_offsets_table: DeviceBuf<i32>,
    d_shexp_pair_tokens: DeviceBuf<i32>,
    d_shexp_pair_slots: DeviceBuf<i32>,
    d_shexp_n_unique: DeviceBuf<i32>,

    // LM Head scratch (M = 1) + optional draft-only Q4_0 LM head (~273 MiB, lossless!)
    d_draft_lm_q4: Option<DeviceBuf<u8>>,
    d_logits: DeviceBuf<f32>,
    d_argmax_id: DeviceBuf<u32>,
    d_argmax_val: DeviceBuf<f32>,
    d_lm_ws: DeviceBuf<u8>,
}

#[cfg(abyss_rocm)]
impl Qwen4MtpExecutor {
    pub fn new(
        weights: &Qwen4Weights,
        ctx_size: usize,
        kv_type: KvCacheType,
        stream: &HipStream,
    ) -> Result<Self, String> {
        if weights.mtp.is_none() {
            return Err("Model does not contain native MTP weights".to_string());
        }
        let spec = &weights.spec;
        let (kv_code, idx_kv_code) = kv_codes_for(kv_type)?;
        let kv_slot_bytes = kv_slot_bytes_for(kv_type);
        let idx_block_bytes = unsafe { qwen4m_qsa_idx_block_bytes(idx_kv_code) };
        let max_slots = ctx_size.max(64);
        let max_idx_blocks = max_slots.div_ceil(4).max(1);

        let default_prefill_chunk = if ctx_size <= 32768 { 2048 } else { 1024 };
        let prefill_cap = std::env::var("ABYSS_QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_prefill_chunk)
            .clamp(32, 2048);

        let graphs_enabled = std::env::var("ABYSS_QWEN4_NO_GRAPH")
            .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);

        let embd = spec.embd;
        let hc_count = spec.hc_count;
        let hc_dim = spec.hc_dim();
        let hc_low_rank = spec.hc_low_rank;
        let qsa_q_dim = spec.qsa_q_dim();
        let qsa_q_full_dim = spec.qsa_q_full_dim();
        let qsa_kv_dim = spec.qsa_kv_dim();
        let idx_q_dim = spec.idx_q_dim();
        let idx_head_dim = spec.idx_head_dim;
        let idx_top_k_blocks = spec.idx_top_k_blocks();
        let n_experts = spec.n_experts;
        let n_experts_used = spec.n_experts_used;
        let moe_ff = spec.moe_ff;
        let shexp_ff = spec.shexp_ff;
        let vocab = spec.vocab;
        let gpu_token_embd = weights.token_embd_gpu.is_some();

        let d_tq_params = if kv_type == KvCacheType::TurboQuant4 {
            let params = crate::turboquant::parameters();
            let mut buf = DeviceBuf::<f32>::alloc(params.len())?;
            copy_h2d_sync(&mut buf, params, stream)?;
            buf
        } else {
            DeviceBuf::<f32>::alloc(1)?
        };

        let d_k_cache = DeviceBuf::<u8>::alloc(align_up_256(max_slots * kv_slot_bytes).max(256))?;
        let d_v_cache = DeviceBuf::<u8>::alloc(align_up_256(max_slots * kv_slot_bytes).max(256))?;
        let d_idx_k_cache =
            DeviceBuf::<u8>::alloc(align_up_256(max_idx_blocks * idx_block_bytes).max(256))?;
        let d_k_idx_tail = DeviceBuf::<f32>::alloc(3 * idx_head_dim)?;
        d_k_idx_tail.zero_async(stream)?;
        let d_k_idx_tail_post0 = DeviceBuf::<f32>::alloc(3 * idx_head_dim)?;
        d_k_idx_tail_post0.zero_async(stream)?;
        let d_pending_h = DeviceBuf::<f32>::alloc(hc_dim)?;
        d_pending_h.zero_async(stream)?;
        let d_chain_h = DeviceBuf::<f32>::alloc(hc_dim)?;
        d_chain_h.zero_async(stream)?;
        let d_m1_h_in = DeviceBuf::<f32>::alloc(hc_dim)?;
        d_m1_h_in.zero_async(stream)?;

        let pinned_tokens = PinnedBuf::<u32>::alloc(prefill_cap)?;
        let pinned_embd = PinnedBuf::<f32>::alloc(prefill_cap * embd)?;
        let pinned_pos = PinnedBuf::<i32>::alloc(1)?;
        let pinned_argmax = PinnedBuf::<u32>::alloc(1)?;
        let pinned_logits = PinnedBuf::<f32>::alloc(vocab)?;
        let d_step_tokens = DeviceBuf::<u32>::alloc(prefill_cap)?;
        let d_step_pos = DeviceBuf::<i32>::alloc(1)?;

        let max_k = embd.max(qsa_q_dim);
        let q8_grp_row = unsafe { qwen4m_q8_group_row_bytes(max_k as i32) };
        let q8_f32_row = unsafe { qwen4_q8_1_row_bytes(max_k as i32) };
        let q8_embd_row = unsafe {
            qwen4m_q8_group_row_bytes(embd as i32).max(qwen4_q8_1_row_bytes(embd as i32))
        };
        let hc_ws_bytes = unsafe {
            qwen4m_hc_mix_workspace_bytes(
                prefill_cap as i32,
                hc_count as i32,
                embd as i32,
                hc_low_rank as i32,
            )
        };
        let qsa_idx_ws_bytes = unsafe {
            qwen4m_qsa_indexer_workspace_bytes(prefill_cap as i32, max_idx_blocks as i32)
        };
        let qsa_attn_ws_bytes = unsafe {
            qwen4m_qsa_attn_workspace_bytes(prefill_cap as i32)
                .max(qwen4m_turbo4_attn_workspace_bytes(prefill_cap as i32))
        };

        let d_embd_in = DeviceBuf::<f32>::alloc(prefill_cap * embd)?;
        let d_embd_norm = DeviceBuf::<f32>::alloc(prefill_cap * embd)?;
        let d_hid_norm = DeviceBuf::<f32>::alloc(prefill_cap * hc_dim)?;
        let d_embd_q8 = DeviceBuf::<u8>::alloc((prefill_cap * q8_embd_row).max(256))?;
        let d_hid_q8 = DeviceBuf::<u8>::alloc((prefill_cap * hc_count * q8_embd_row).max(256))?;
        let d_e_proj = DeviceBuf::<f32>::alloc(prefill_cap * embd)?;
        let d_h_proj = DeviceBuf::<f32>::alloc(prefill_cap * hc_dim)?;
        let d_res_hc = DeviceBuf::<f32>::alloc(prefill_cap * hc_dim)?;
        let d_mixed = DeviceBuf::<f32>::alloc(prefill_cap * embd)?;
        let d_inject_w = [
            DeviceBuf::<f32>::alloc(prefill_cap * hc_count)?,
            DeviceBuf::<f32>::alloc(prefill_cap * hc_count)?,
        ];
        let d_block_out = DeviceBuf::<f32>::alloc(prefill_cap * embd)?;
        let d_x_q8_group = DeviceBuf::<u8>::alloc((prefill_cap * q8_grp_row).max(256))?;
        let d_x_q8_fast32 = DeviceBuf::<u8>::alloc((prefill_cap * q8_f32_row).max(256))?;
        let d_hc_ws = DeviceBuf::<u8>::alloc(hc_ws_bytes.max(256))?;

        let d_qsa_q_full = DeviceBuf::<f32>::alloc(prefill_cap * qsa_q_full_dim)?;
        let d_qsa_k = DeviceBuf::<f32>::alloc(prefill_cap * qsa_kv_dim)?;
        let d_qsa_v = DeviceBuf::<f32>::alloc(prefill_cap * qsa_kv_dim)?;
        let d_qsa_q_rot = DeviceBuf::<f32>::alloc(prefill_cap * qsa_q_dim)?;
        let d_qsa_q_proj = DeviceBuf::<f32>::alloc(if kv_type == KvCacheType::TurboQuant4 {
            prefill_cap * qsa_q_dim
        } else {
            1
        })?;
        let d_qsa_gate = DeviceBuf::<f32>::alloc(prefill_cap * qsa_q_dim)?;
        let d_qsa_attn_out = DeviceBuf::<f32>::alloc(prefill_cap * qsa_q_dim)?;
        let d_idx_q = DeviceBuf::<f32>::alloc(prefill_cap * idx_q_dim)?;
        let d_idx_k = DeviceBuf::<f32>::alloc(prefill_cap * idx_head_dim)?;
        let d_idx_q_rot = DeviceBuf::<f32>::alloc(prefill_cap * idx_q_dim)?;
        let d_qsa_sel_blocks = DeviceBuf::<i32>::alloc(prefill_cap * idx_top_k_blocks)?;
        let d_qsa_n_selected = DeviceBuf::<i32>::alloc(prefill_cap)?;
        let d_qsa_idx_ws = DeviceBuf::<u8>::alloc(qsa_idx_ws_bytes.max(256))?;
        let d_qsa_attn_ws = DeviceBuf::<u8>::alloc(qsa_attn_ws_bytes.max(256))?;

        let router_ws_bytes =
            unsafe { qwen4_moe_router_workspace_bytes(prefill_cap as i32, n_experts as i32) };
        let moe_h_grp_bytes = unsafe {
            qwen4m_moe_h_q8_group_bytes(
                prefill_cap as i32,
                moe_ff as i32,
                n_experts_used as i32,
            )
        };
        let moe_h_f32_q8_bytes = unsafe {
            qwen4_moe_h_q8_1_bytes(prefill_cap as i32, moe_ff as i32, n_experts_used as i32)
                .max(qwen4_native_moe_h_q8_1_bytes(
                    prefill_cap as i32,
                    moe_ff as i32,
                    n_experts_used as i32,
                ))
        };
        let moe_down_ws_max_m = prefill_cap;
        let moe_down_ws_bytes = unsafe {
            qwen4m_moe_down_workspace_bytes(
                moe_down_ws_max_m as i32,
                embd as i32,
                n_experts_used as i32,
            )
            .max(qwen4_moe_down_workspace_bytes(
                moe_down_ws_max_m as i32,
                embd as i32,
                n_experts_used as i32,
            ))
            .max(qwen4_native_moe_down_workspace_bytes(
                moe_down_ws_max_m as i32,
                embd as i32,
                n_experts_used as i32,
            ))
        };
        let shexp_grp_bytes = prefill_cap * unsafe { qwen4m_q8_group_row_bytes(shexp_ff as i32) };
        let shexp_f32_q8_bytes = prefill_cap * unsafe { qwen4_q8_1_row_bytes(shexp_ff as i32) };

        let d_moe_expert_ids = DeviceBuf::<i32>::alloc(prefill_cap * n_experts_used)?;
        let d_moe_expert_weights = DeviceBuf::<f32>::alloc(prefill_cap * n_experts_used)?;
        let d_moe_unique = DeviceBuf::<i32>::alloc(n_experts)?;
        let d_moe_offsets = DeviceBuf::<i32>::alloc(n_experts + 1)?;
        let d_moe_pair_tokens = DeviceBuf::<i32>::alloc(prefill_cap * n_experts_used)?;
        let d_moe_pair_slots = DeviceBuf::<i32>::alloc(prefill_cap * n_experts_used)?;
        let d_moe_n_unique = DeviceBuf::<i32>::alloc(1)?;
        let d_moe_router_ws = DeviceBuf::<u8>::alloc(router_ws_bytes.max(256))?;
        let d_moe_h_q8_group = DeviceBuf::<u8>::alloc(moe_h_grp_bytes.max(256))?;
        let d_moe_h_f32 = DeviceBuf::<f32>::alloc(prefill_cap * n_experts_used * moe_ff)?;
        let d_moe_h_q8_fast32 = DeviceBuf::<u8>::alloc(moe_h_f32_q8_bytes.max(256))?;
        let d_moe_down_ws = DeviceBuf::<u8>::alloc(moe_down_ws_bytes.max(256))?;
        let d_shexp_h_q8_group = DeviceBuf::<u8>::alloc(shexp_grp_bytes.max(256))?;
        // Split-K=4 shared-expert decode requires at least 4 * MAX_VERIFY_M (32) rows.
        let d_shexp_gate_f32 = DeviceBuf::<f32>::alloc(prefill_cap.max(32) * shexp_ff)?;
        let d_shexp_up_f32 = DeviceBuf::<f32>::alloc(prefill_cap.max(32) * shexp_ff)?;
        let d_shexp_h_f32 = DeviceBuf::<f32>::alloc(prefill_cap * shexp_ff)?;
        let d_shexp_h_q8_fast32 = DeviceBuf::<u8>::alloc(shexp_f32_q8_bytes.max(256))?;
        let d_shexp_out = DeviceBuf::<f32>::alloc(prefill_cap * embd)?;

        let mut d_shexp_unique = DeviceBuf::<i32>::alloc(1)?;
        copy_h2d_sync(&mut d_shexp_unique, &[0i32], stream)?;
        let mut d_shexp_n_unique = DeviceBuf::<i32>::alloc(1)?;
        copy_h2d_sync(&mut d_shexp_n_unique, &[1i32], stream)?;
        let mut offsets_host = Vec::with_capacity((prefill_cap + 1) * 2);
        for m_row in 0..=prefill_cap {
            offsets_host.push(0i32);
            offsets_host.push(m_row as i32);
        }
        let mut d_shexp_offsets_table = DeviceBuf::<i32>::alloc(offsets_host.len())?;
        copy_h2d_sync(&mut d_shexp_offsets_table, &offsets_host, stream)?;
        let pt_host: Vec<i32> = (0..prefill_cap as i32).collect();
        let mut d_shexp_pair_tokens = DeviceBuf::<i32>::alloc(prefill_cap)?;
        copy_h2d_sync(&mut d_shexp_pair_tokens, &pt_host, stream)?;
        let ps_host = vec![0i32; prefill_cap];
        let mut d_shexp_pair_slots = DeviceBuf::<i32>::alloc(prefill_cap)?;
        copy_h2d_sync(&mut d_shexp_pair_slots, &ps_host, stream)?;

        // Draft-only Q4_0 LM head (~273 MiB, GPU-requantized in ~4ms from Q8_0 output.weight).
        // Used ONLY for greedy MTP drafting (!need_logits); target verification stays 100% Q8_0.
        let draft_lm_q4_enabled = std::env::var("ABYSS_QWEN4_MTP_DRAFT_LM_Q4")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let d_draft_lm_q4 = if draft_lm_q4_enabled
            && weights.output_weight.dtype == GgmlType::Q8_0
            && (embd & 127) == 0
            && embd <= 2048
        {
            let bytes = unsafe { qwen4m_q4_0_matrix_bytes(vocab as i32, embd as i32) };
            let buf = DeviceBuf::<u8>::alloc(bytes.max(256))?;
            hip_check(
                unsafe {
                    qwen4m_requant_q8_0_to_q4_0(
                        weights.output_weight.dev_ptr,
                        buf.as_ptr() as *mut c_void,
                        vocab as i32,
                        embd as i32,
                        stream.raw(),
                    )
                },
                "qwen4m_requant_q8_0_to_q4_0(mtp draft lm_head)",
            )?;
            Some(buf)
        } else {
            None
        };

        let lm_ws_bytes = unsafe {
            qwen38_lm_head_argmax_workspace_bytes(1, vocab as i32)
                .max(qwen4m_lm_head_argmax_q4_workspace_bytes(1))
                .max(qwen4_lm_head_workspace_bytes(1, vocab as i32))
                .max(qwen4_native_lm_head_workspace_bytes(1, vocab as i32))
        };
        let d_logits = DeviceBuf::<f32>::alloc(vocab)?;
        let d_argmax_id = DeviceBuf::<u32>::alloc(1)?;
        let d_argmax_val = DeviceBuf::<f32>::alloc(1)?;
        let d_lm_ws = DeviceBuf::<u8>::alloc(lm_ws_bytes.max(256))?;

        stream.sync()?;

        Ok(Self {
            decode_graphs: HashMap::new(),
            ctx_size,
            max_idx_blocks,
            kv_type,
            kv_code,
            idx_kv_code,
            kv_slot_bytes,
            idx_block_bytes,
            n_past: 0,
            prefill_cap,
            graphs_enabled,
            embd,
            hc_count,
            hc_dim,
            hc_low_rank,
            qsa_q_dim,
            qsa_q_full_dim,
            qsa_kv_dim,
            idx_q_dim,
            idx_head_dim,
            idx_top_k_blocks,
            n_experts,
            n_experts_used,
            moe_ff,
            shexp_ff,
            vocab,
            eps: spec.rms_norm_eps,
            gpu_token_embd,
            d_k_cache,
            d_v_cache,
            d_idx_k_cache,
            d_k_idx_tail,
            d_k_idx_tail_post0,
            d_pending_h,
            d_chain_h,
            d_m1_h_in,
            d_tq_params,
            pinned_tokens,
            pinned_embd,
            pinned_pos,
            pinned_argmax,
            pinned_logits,
            d_step_tokens,
            d_step_pos,
            d_embd_in,
            d_embd_norm,
            d_hid_norm,
            d_embd_q8,
            d_hid_q8,
            d_e_proj,
            d_h_proj,
            d_res_hc,
            d_mixed,
            d_inject_w,
            d_block_out,
            d_x_q8_group,
            d_x_q8_fast32,
            d_hc_ws,
            d_qsa_q_full,
            d_qsa_k,
            d_qsa_v,
            d_qsa_q_rot,
            d_qsa_q_proj,
            d_qsa_gate,
            d_qsa_attn_out,
            d_idx_q,
            d_idx_k,
            d_idx_q_rot,
            d_qsa_sel_blocks,
            d_qsa_n_selected,
            d_qsa_idx_ws,
            d_qsa_attn_ws,
            d_moe_expert_ids,
            d_moe_expert_weights,
            d_moe_unique,
            d_moe_offsets,
            d_moe_pair_tokens,
            d_moe_pair_slots,
            d_moe_n_unique,
            d_moe_router_ws,
            d_moe_h_q8_group,
            d_moe_h_f32,
            d_moe_h_q8_fast32,
            d_moe_down_ws,
            moe_down_ws_max_m,
            d_shexp_h_q8_group,
            d_shexp_gate_f32,
            d_shexp_up_f32,
            d_shexp_h_f32,
            d_shexp_h_q8_fast32,
            d_shexp_out,
            d_shexp_unique,
            d_shexp_offsets_table,
            d_shexp_pair_tokens,
            d_shexp_pair_slots,
            d_shexp_n_unique,
            d_draft_lm_q4,
            d_logits,
            d_argmax_id,
            d_argmax_val,
            d_lm_ws,
        })
    }

    pub fn draft_lm_is_q4(&self) -> bool {
        self.d_draft_lm_q4.is_some()
    }

    pub fn invalidate_graphs(&mut self) {
        self.decode_graphs.clear();
    }

    pub fn set_kv_type(&mut self, new_kv: KvCacheType, stream: &HipStream) -> Result<(), String> {
        if new_kv == self.kv_type {
            return Ok(());
        }
        stream.sync()?;
        self.invalidate_graphs();

        let (kv_code, idx_kv_code) = kv_codes_for(new_kv)?;
        let kv_slot_bytes = kv_slot_bytes_for(new_kv);
        let idx_block_bytes = unsafe { qwen4m_qsa_idx_block_bytes(idx_kv_code) };
        let max_slots = self.ctx_size.max(64);
        let max_idx_blocks = max_slots.div_ceil(4).max(1);

        // Drop old buffers BEFORE allocating new ones
        self.d_k_cache = DeviceBuf::<u8>::alloc(1)?;
        self.d_v_cache = DeviceBuf::<u8>::alloc(1)?;
        self.d_idx_k_cache = DeviceBuf::<u8>::alloc(1)?;
        self.d_qsa_q_proj = DeviceBuf::<f32>::alloc(1)?;
        self.d_tq_params = DeviceBuf::<f32>::alloc(1)?;

        self.d_k_cache = DeviceBuf::<u8>::alloc(align_up_256(max_slots * kv_slot_bytes).max(256))?;
        self.d_v_cache = DeviceBuf::<u8>::alloc(align_up_256(max_slots * kv_slot_bytes).max(256))?;
        self.d_idx_k_cache =
            DeviceBuf::<u8>::alloc(align_up_256(max_idx_blocks * idx_block_bytes).max(256))?;
        if new_kv == KvCacheType::TurboQuant4 {
            let params = crate::turboquant::parameters();
            let mut tq = DeviceBuf::<f32>::alloc(params.len())?;
            copy_h2d_sync(&mut tq, params, stream)?;
            self.d_tq_params = tq;
            self.d_qsa_q_proj = DeviceBuf::<f32>::alloc(self.prefill_cap * self.qsa_q_dim)?;
        }

        self.kv_type = new_kv;
        self.kv_code = kv_code;
        self.idx_kv_code = idx_kv_code;
        self.kv_slot_bytes = kv_slot_bytes;
        self.idx_block_bytes = idx_block_bytes;
        self.max_idx_blocks = max_idx_blocks;
        self.reset(stream)
    }

    pub fn reset(&mut self, stream: &HipStream) -> Result<(), String> {
        self.n_past = 0;
        self.d_k_idx_tail.zero_async(stream)?;
        self.d_k_idx_tail_post0.zero_async(stream)?;
        self.d_pending_h.zero_async(stream)?;
        self.d_chain_h.zero_async(stream)?;
        stream.sync()
    }

    pub fn snapshot(&self, stream: &HipStream) -> Result<Qwen4MtpCheckpoint, String> {
        stream.sync()?;
        let mut pending_h = vec![0.0f32; self.hc_dim];
        let mut k_idx_tail = vec![0.0f32; 3 * self.idx_head_dim];
        let st = stream.raw();
        unsafe {
            hip_check(
                hipMemcpyAsync(
                    pending_h.as_mut_ptr() as *mut c_void,
                    self.d_pending_h.as_ptr() as *const c_void,
                    pending_h.len() * 4,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    st,
                ),
                "mtp snapshot(pending_h)",
            )?;
            hip_check(
                hipMemcpyAsync(
                    k_idx_tail.as_mut_ptr() as *mut c_void,
                    self.d_k_idx_tail.as_ptr() as *const c_void,
                    k_idx_tail.len() * 4,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    st,
                ),
                "mtp snapshot(k_idx_tail)",
            )?;
        }
        stream.sync()?;
        Ok(Qwen4MtpCheckpoint {
            n_past: self.n_past,
            pending_h,
            k_idx_tail,
        })
    }

    pub fn restore(
        &mut self,
        ckpt: &Qwen4MtpCheckpoint,
        stream: &HipStream,
    ) -> Result<(), String> {
        self.n_past = ckpt.n_past;
        let st = stream.raw();
        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.d_pending_h.as_mut_ptr() as *mut c_void,
                    ckpt.pending_h.as_ptr() as *const c_void,
                    ckpt.pending_h.len() * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "mtp restore(pending_h)",
            )?;
            hip_check(
                hipMemcpyAsync(
                    self.d_k_idx_tail.as_mut_ptr() as *mut c_void,
                    ckpt.k_idx_tail.as_ptr() as *const c_void,
                    ckpt.k_idx_tail.len() * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "mtp restore(k_idx_tail)",
            )?;
        }
        stream.sync()
    }

    /// Saves `src_d_res_hc[row_idx]` (`32 KiB`) asynchronously into `self.d_pending_h`.
    pub fn save_pending_h_from(
        &mut self,
        src_d_res_hc: *const f32,
        row_idx: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.d_pending_h.as_mut_ptr() as *mut c_void,
                    src_d_res_hc.add(row_idx * self.hc_dim) as *const c_void,
                    self.hc_dim * 4,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.raw(),
                ),
                "mtp save_pending_h_from",
            )
        }
    }

    #[inline]
    fn moe_scratch(&self, m: usize) -> MoeScratch<'_> {
        MoeScratch {
            expert_ids: self.d_moe_expert_ids.as_ptr() as *mut i32,
            expert_weights: self.d_moe_expert_weights.as_ptr() as *mut f32,
            unique_experts: self.d_moe_unique.as_ptr() as *mut i32,
            offsets: self.d_moe_offsets.as_ptr() as *mut i32,
            pair_tokens: self.d_moe_pair_tokens.as_ptr() as *mut i32,
            pair_slots: self.d_moe_pair_slots.as_ptr() as *mut i32,
            n_unique: self.d_moe_n_unique.as_ptr() as *mut i32,
            router_ws: self.d_moe_router_ws.as_ptr() as *mut c_void,
            moe_h_q8_group: self.d_moe_h_q8_group.as_ptr() as *mut c_void,
            moe_h_f32: self.d_moe_h_f32.as_ptr() as *mut f32,
            moe_h_q8_fast32: self.d_moe_h_q8_fast32.as_ptr() as *mut c_void,
            moe_down_ws: self.d_moe_down_ws.as_ptr() as *mut c_void,
            moe_down_ws_max_m: self.moe_down_ws_max_m,
            shexp_h_q8_group: self.d_shexp_h_q8_group.as_ptr() as *mut c_void,
            shexp_gate_f32: self.d_shexp_gate_f32.as_ptr() as *mut f32,
            shexp_up_f32: self.d_shexp_up_f32.as_ptr() as *mut f32,
            shexp_h_f32: self.d_shexp_h_f32.as_ptr() as *mut f32,
            shexp_h_q8_fast32: self.d_shexp_h_q8_fast32.as_ptr() as *mut c_void,
            shexp_out: self.d_shexp_out.as_ptr() as *mut f32,
            shexp_unique: self.d_shexp_unique.as_ptr(),
            shexp_offsets_m: unsafe { self.d_shexp_offsets_table.as_ptr().add(m * 2) },
            shexp_pair_tokens: self.d_shexp_pair_tokens.as_ptr(),
            shexp_pair_slots: self.d_shexp_pair_slots.as_ptr(),
            shexp_n_unique: self.d_shexp_n_unique.as_ptr(),
            scratch_q8_group: self.d_x_q8_group.as_ptr() as *mut c_void,
            _marker: std::marker::PhantomData,
        }
    }

    /// Launches the exact MTP fusion + `mtp.blk.0` (+ optional `mtp.output_hc` + LM head).
    /// When `graph_key_opt == Some(key)`, `m == 1` and reads `d_step_pos` / `d_m1_h_in` on GPU.
    #[allow(clippy::too_many_arguments)]
    fn launch_mtp_forward_body(
        &self,
        weights: &Qwen4Weights,
        h_in_ptr: *const f32,
        m: usize,
        base_pos: usize,
        need_lm_head: bool,
        need_logits: bool,
        graph_key_opt: Option<MtpDecodeGraphKey>,
        stream: &HipStream,
    ) -> Result<(), String> {
        let mtp = weights
            .mtp
            .as_ref()
            .ok_or_else(|| "Missing MTP weights".to_string())?;
        let st = stream.raw();
        let m_i32 = m as i32;
        let base_pos_i32 = base_pos as i32;
        let embd_i32 = self.embd as i32;
        let hc_i32 = self.hc_count as i32;
        let hc_lr_i32 = self.hc_low_rank as i32;
        let moe_sc = self.moe_scratch(m);

        // 1. Gather flat token embedding [M, embd]
        if let Some(tok_w) = weights.token_embd_gpu {
            hip_check(
                unsafe {
                    qwen4m_token_embd_gather(
                        tok_w.dev_ptr,
                        tok_w.dtype_id(),
                        self.d_step_tokens.as_ptr(),
                        std::ptr::null_mut(),
                        self.d_embd_in.as_ptr() as *mut f32,
                        m_i32,
                        hc_i32,
                        embd_i32,
                        self.vocab as i32,
                        st,
                    )
                },
                "qwen4m_token_embd_gather(mtp)",
            )?;
        }

        // 2. Pre-FC RMSNorm (2048 embd + UNGROUPED 8192 hidden) + fused Q8_1 emission
        let fc_q8_target = select_hc_q8_target_for_dense(mtp.fc_embedding.dtype);
        let (embd_q8_ptr, hid_q8_ptr, q8_fmt, e_grp, e_f32, h_grp, h_f32) = match fc_q8_target {
            HcQ8Target::Group128 => (
                self.d_embd_q8.as_ptr() as *mut c_void,
                self.d_hid_q8.as_ptr() as *mut c_void,
                QWEN4M_Q8_FMT_GROUP128,
                Some(self.d_embd_q8.as_ptr() as *const c_void),
                None,
                Some(self.d_hid_q8.as_ptr() as *const c_void),
                None,
            ),
            HcQ8Target::Fast32 => (
                self.d_embd_q8.as_ptr() as *mut c_void,
                self.d_hid_q8.as_ptr() as *mut c_void,
                QWEN4M_Q8_FMT_FAST32,
                None,
                Some(self.d_embd_q8.as_ptr() as *const c_void),
                None,
                Some(self.d_hid_q8.as_ptr() as *const c_void),
            ),
            HcQ8Target::None => (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                QWEN4M_Q8_FMT_GROUP128,
                None,
                None,
                None,
                None,
            ),
        };
        hip_check(
            unsafe {
                qwen4m_mtp_pre_fc_norm(
                    self.d_embd_in.as_ptr(),
                    mtp.pre_fc_norm_embedding.as_f32_ptr(),
                    h_in_ptr,
                    mtp.pre_fc_norm_hidden.as_f32_ptr(),
                    self.d_embd_norm.as_ptr() as *mut f32,
                    embd_q8_ptr,
                    self.d_hid_norm.as_ptr() as *mut f32,
                    hid_q8_ptr,
                    q8_fmt,
                    m_i32,
                    hc_i32,
                    embd_i32,
                    self.eps,
                    st,
                )
            },
            "qwen4m_mtp_pre_fc_norm",
        )?;

        // 3. fc_embedding (M rows) & fc_hidden (4*M rows)
        dispatch_gemm(
            &mtp.fc_embedding,
            self.d_embd_norm.as_ptr(),
            e_grp,
            e_f32,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_e_proj.as_ptr() as *mut f32,
            m_i32,
            embd_i32,
            embd_i32,
            0,
            st,
            "gemm(mtp.fc_embedding)",
        )?;
        dispatch_gemm(
            &mtp.fc_hidden,
            self.d_hid_norm.as_ptr(),
            h_grp,
            h_f32,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_h_proj.as_ptr() as *mut f32,
            m_i32 * hc_i32,
            embd_i32,
            embd_i32,
            0,
            st,
            "gemm(mtp.fc_hidden)",
        )?;

        // 4. Broadcast-add -> d_res_hc [M, 4, 2048]
        hip_check(
            unsafe {
                qwen4m_hc_broadcast_add(
                    self.d_h_proj.as_ptr(),
                    self.d_e_proj.as_ptr(),
                    self.d_res_hc.as_ptr() as *mut f32,
                    m_i32,
                    hc_i32,
                    embd_i32,
                    st,
                )
            },
            "qwen4m_hc_broadcast_add",
        )?;

        // 5. mtp.blk.0 — Attention HC Mix + QSA + Indexer
        let attn_q8_target = select_hc_q8_target_for_dense(mtp.qsa.attn_q.dtype);
        let (attn_grp, attn_f32) = launch_hc_mix(
            &mtp.hc_attn,
            self.d_res_hc.as_ptr(),
            self.d_mixed.as_ptr() as *mut f32,
            attn_q8_target,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_x_q8_fast32.as_ptr() as *mut c_void,
            self.d_inject_w[0].as_ptr() as *mut f32,
            self.d_hc_ws.as_ptr() as *mut c_void,
            m_i32,
            hc_i32,
            embd_i32,
            hc_lr_i32,
            self.eps,
            st,
        )?;

        dispatch_qsa_qkv(
            &mtp.qsa,
            self.d_mixed.as_ptr(),
            attn_grp,
            attn_f32,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_qsa_q_full.as_ptr() as *mut f32,
            self.d_qsa_k.as_ptr() as *mut f32,
            self.d_qsa_v.as_ptr() as *mut f32,
            m_i32,
            embd_i32,
            self.qsa_q_full_dim as i32,
            self.qsa_kv_dim as i32,
            st,
        )?;
        dispatch_gemm(
            &mtp.qsa.indexer_q_proj,
            self.d_mixed.as_ptr(),
            None,
            None,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_idx_q.as_ptr() as *mut f32,
            m_i32,
            self.idx_q_dim as i32,
            embd_i32,
            0,
            st,
            "gemm(mtp.indexer.q_proj)",
        )?;
        dispatch_gemm(
            &mtp.qsa.indexer_k_proj,
            self.d_mixed.as_ptr(),
            None,
            None,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_idx_k.as_ptr() as *mut f32,
            m_i32,
            self.idx_head_dim as i32,
            embd_i32,
            0,
            st,
            "gemm(mtp.indexer.k_proj)",
        )?;

        let k_cache = self.d_k_cache.as_ptr() as *mut c_void;
        let v_cache = self.d_v_cache.as_ptr() as *mut c_void;
        let idx_cache = self.d_idx_k_cache.as_ptr() as *mut c_void;
        let idx_tail = self.d_k_idx_tail.as_ptr() as *mut f32;

        if let Some(gkey) = graph_key_opt {
            // Graphable M=1 device-pos QSA path (F16 / Q8_0 / TurboQuant4)
            let use_sparse_i32 = if gkey.use_sparse { 1 } else { 0 };
            if self.kv_type == KvCacheType::TurboQuant4 {
                hip_check(
                    unsafe {
                        qwen4m_turbo4_qsa_prep_and_store_graph(
                            self.d_qsa_q_full.as_ptr(),
                            self.d_qsa_k.as_ptr(),
                            self.d_qsa_v.as_ptr(),
                            mtp.qsa.attn_q_norm.as_f32_ptr(),
                            mtp.qsa.attn_k_norm.as_f32_ptr(),
                            std::ptr::null(),
                            self.d_tq_params.as_ptr(),
                            self.d_qsa_q_rot.as_ptr() as *mut f32,
                            self.d_qsa_q_proj.as_ptr() as *mut f32,
                            self.d_qsa_gate.as_ptr() as *mut f32,
                            k_cache,
                            v_cache,
                            self.d_step_pos.as_ptr(),
                            self.eps,
                            st,
                        )
                    },
                    "qwen4m_turbo4_qsa_prep_and_store_graph(mtp)",
                )?;
                hip_check(
                    unsafe {
                        qwen4m_qsa_prep_and_store_graph(
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            self.d_idx_q.as_ptr(),
                            self.d_idx_k.as_ptr(),
                            mtp.qsa.indexer_q_norm.as_f32_ptr(),
                            mtp.qsa.indexer_k_norm.as_f32_ptr(),
                            self.d_idx_q_rot.as_ptr() as *mut f32,
                            idx_cache,
                            idx_tail,
                            QWEN4M_KV_F16,
                            self.idx_kv_code,
                            self.d_step_pos.as_ptr(),
                            self.eps,
                            1,
                            st,
                        )
                    },
                    "qwen4m_qsa_prep_and_store_graph(mtp idx_only)",
                )?;
            } else {
                hip_check(
                    unsafe {
                        qwen4m_qsa_prep_and_store_graph(
                            self.d_qsa_q_full.as_ptr(),
                            self.d_qsa_k.as_ptr(),
                            self.d_qsa_v.as_ptr(),
                            mtp.qsa.attn_q_norm.as_f32_ptr(),
                            mtp.qsa.attn_k_norm.as_f32_ptr(),
                            std::ptr::null(),
                            self.d_qsa_q_rot.as_ptr() as *mut f32,
                            self.d_qsa_gate.as_ptr() as *mut f32,
                            k_cache,
                            v_cache,
                            self.d_idx_q.as_ptr(),
                            self.d_idx_k.as_ptr(),
                            mtp.qsa.indexer_q_norm.as_f32_ptr(),
                            mtp.qsa.indexer_k_norm.as_f32_ptr(),
                            self.d_idx_q_rot.as_ptr() as *mut f32,
                            idx_cache,
                            idx_tail,
                            self.kv_code,
                            self.idx_kv_code,
                            self.d_step_pos.as_ptr(),
                            self.eps,
                            1,
                            st,
                        )
                    },
                    "qwen4m_qsa_prep_and_store_graph(mtp)",
                )?;
            }

            let (sel_ptr, nsel_ptr) = if gkey.use_sparse {
                hip_check(
                    unsafe {
                        qwen4m_qsa_indexer_topk_graph(
                            self.d_idx_q_rot.as_ptr(),
                            idx_cache as *const c_void,
                            self.d_qsa_sel_blocks.as_ptr() as *mut i32,
                            self.d_qsa_n_selected.as_ptr() as *mut i32,
                            self.d_qsa_idx_ws.as_ptr() as *mut c_void,
                            self.idx_kv_code,
                            self.d_step_pos.as_ptr(),
                            self.idx_top_k_blocks as i32,
                            st,
                        )
                    },
                    "qwen4m_qsa_indexer_topk_graph(mtp)",
                )?;
                (
                    self.d_qsa_sel_blocks.as_ptr(),
                    self.d_qsa_n_selected.as_ptr(),
                )
            } else {
                (std::ptr::null(), std::ptr::null())
            };

            if self.kv_type == KvCacheType::TurboQuant4 {
                hip_check(
                    unsafe {
                        qwen4m_turbo4_qsa_sparse_attn_graph(
                            self.d_qsa_q_rot.as_ptr(),
                            self.d_qsa_q_proj.as_ptr(),
                            self.d_qsa_gate.as_ptr(),
                            k_cache as *const c_void,
                            v_cache as *const c_void,
                            sel_ptr,
                            nsel_ptr,
                            self.d_tq_params.as_ptr(),
                            self.d_qsa_attn_out.as_ptr() as *mut f32,
                            self.d_qsa_attn_ws.as_ptr() as *mut c_void,
                            self.d_qsa_attn_ws.len(),
                            self.d_step_pos.as_ptr(),
                            self.idx_top_k_blocks as i32,
                            use_sparse_i32,
                            gkey.fixed_n_splits,
                            st,
                        )
                    },
                    "qwen4m_turbo4_qsa_sparse_attn_graph(mtp)",
                )?;
            } else {
                hip_check(
                    unsafe {
                        qwen4m_qsa_sparse_attn_graph(
                            self.d_qsa_q_rot.as_ptr(),
                            self.d_qsa_gate.as_ptr(),
                            k_cache as *const c_void,
                            v_cache as *const c_void,
                            sel_ptr,
                            nsel_ptr,
                            self.d_qsa_attn_out.as_ptr() as *mut f32,
                            self.d_qsa_attn_ws.as_ptr() as *mut c_void,
                            self.d_qsa_attn_ws.len(),
                            self.kv_code,
                            self.d_step_pos.as_ptr(),
                            self.idx_top_k_blocks as i32,
                            use_sparse_i32,
                            gkey.fixed_n_splits,
                            st,
                        )
                    },
                    "qwen4m_qsa_sparse_attn_graph(mtp)",
                )?;
            }
        } else {
            // Non-graph M >= 1 prefill / sync path
            let sparse_needed = (base_pos + m) > (self.idx_top_k_blocks * 4 + 3);
            if self.kv_type == KvCacheType::TurboQuant4 {
                hip_check(
                    unsafe {
                        qwen4m_turbo4_qsa_prep_and_store(
                            self.d_qsa_q_full.as_ptr(),
                            self.d_qsa_k.as_ptr(),
                            self.d_qsa_v.as_ptr(),
                            mtp.qsa.attn_q_norm.as_f32_ptr(),
                            mtp.qsa.attn_k_norm.as_f32_ptr(),
                            std::ptr::null(),
                            self.d_tq_params.as_ptr(),
                            self.d_qsa_q_rot.as_ptr() as *mut f32,
                            self.d_qsa_q_proj.as_ptr() as *mut f32,
                            self.d_qsa_gate.as_ptr() as *mut f32,
                            k_cache,
                            v_cache,
                            m_i32,
                            base_pos_i32,
                            self.eps,
                            st,
                        )
                    },
                    "qwen4m_turbo4_qsa_prep_and_store(mtp)",
                )?;
                hip_check(
                    unsafe {
                        qwen4m_qsa_prep_and_store(
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            self.d_idx_q.as_ptr(),
                            self.d_idx_k.as_ptr(),
                            mtp.qsa.indexer_q_norm.as_f32_ptr(),
                            mtp.qsa.indexer_k_norm.as_f32_ptr(),
                            self.d_idx_q_rot.as_ptr() as *mut f32,
                            idx_cache,
                            idx_tail,
                            QWEN4M_KV_F16,
                            self.idx_kv_code,
                            m_i32,
                            base_pos_i32,
                            self.eps,
                            1,
                            st,
                        )
                    },
                    "qwen4m_qsa_prep_and_store(mtp idx_only)",
                )?;
            } else {
                hip_check(
                    unsafe {
                        qwen4m_qsa_prep_and_store(
                            self.d_qsa_q_full.as_ptr(),
                            self.d_qsa_k.as_ptr(),
                            self.d_qsa_v.as_ptr(),
                            mtp.qsa.attn_q_norm.as_f32_ptr(),
                            mtp.qsa.attn_k_norm.as_f32_ptr(),
                            std::ptr::null(),
                            self.d_qsa_q_rot.as_ptr() as *mut f32,
                            self.d_qsa_gate.as_ptr() as *mut f32,
                            k_cache,
                            v_cache,
                            self.d_idx_q.as_ptr(),
                            self.d_idx_k.as_ptr(),
                            mtp.qsa.indexer_q_norm.as_f32_ptr(),
                            mtp.qsa.indexer_k_norm.as_f32_ptr(),
                            self.d_idx_q_rot.as_ptr() as *mut f32,
                            idx_cache,
                            idx_tail,
                            self.kv_code,
                            self.idx_kv_code,
                            m_i32,
                            base_pos_i32,
                            self.eps,
                            1,
                            st,
                        )
                    },
                    "qwen4m_qsa_prep_and_store(mtp)",
                )?;
            }

            let (sel_ptr, nsel_ptr) = if sparse_needed {
                hip_check(
                    unsafe {
                        qwen4m_qsa_indexer_topk(
                            self.d_idx_q_rot.as_ptr(),
                            idx_cache as *const c_void,
                            self.d_qsa_sel_blocks.as_ptr() as *mut i32,
                            self.d_qsa_n_selected.as_ptr() as *mut i32,
                            self.d_qsa_idx_ws.as_ptr() as *mut c_void,
                            self.idx_kv_code,
                            m_i32,
                            base_pos_i32,
                            self.idx_top_k_blocks as i32,
                            st,
                        )
                    },
                    "qwen4m_qsa_indexer_topk(mtp)",
                )?;
                (
                    self.d_qsa_sel_blocks.as_ptr(),
                    self.d_qsa_n_selected.as_ptr(),
                )
            } else {
                (std::ptr::null(), std::ptr::null())
            };

            if self.kv_type == KvCacheType::TurboQuant4 {
                hip_check(
                    unsafe {
                        qwen4m_turbo4_qsa_sparse_attn(
                            self.d_qsa_q_rot.as_ptr(),
                            self.d_qsa_q_proj.as_ptr(),
                            self.d_qsa_gate.as_ptr(),
                            k_cache as *const c_void,
                            v_cache as *const c_void,
                            sel_ptr,
                            nsel_ptr,
                            self.d_tq_params.as_ptr(),
                            self.d_qsa_attn_out.as_ptr() as *mut f32,
                            self.d_qsa_attn_ws.as_ptr() as *mut c_void,
                            self.d_qsa_attn_ws.len(),
                            m_i32,
                            base_pos_i32,
                            self.idx_top_k_blocks as i32,
                            st,
                        )
                    },
                    "qwen4m_turbo4_qsa_sparse_attn(mtp)",
                )?;
            } else {
                hip_check(
                    unsafe {
                        qwen4m_qsa_sparse_attn(
                            self.d_qsa_q_rot.as_ptr(),
                            self.d_qsa_gate.as_ptr(),
                            k_cache as *const c_void,
                            v_cache as *const c_void,
                            sel_ptr,
                            nsel_ptr,
                            self.d_qsa_attn_out.as_ptr() as *mut f32,
                            self.d_qsa_attn_ws.as_ptr() as *mut c_void,
                            self.d_qsa_attn_ws.len(),
                            self.kv_code,
                            m_i32,
                            base_pos_i32,
                            self.idx_top_k_blocks as i32,
                            st,
                        )
                    },
                    "qwen4m_qsa_sparse_attn(mtp)",
                )?;
            }
        }

        // QSA Output Projection + HC Combine
        let out_f32_q8 = if m <= 8 && wants_fast32_q8_1(mtp.qsa.attn_output.dtype) {
            hip_check(
                unsafe {
                    qwen4_quantize_x_q8_1(
                        self.d_qsa_attn_out.as_ptr(),
                        self.d_x_q8_fast32.as_ptr() as *mut c_void,
                        m_i32,
                        self.qsa_q_dim as i32,
                        st,
                    )
                },
                "qwen4_quantize_x_q8_1(mtp attn_output)",
            )?;
            Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
        } else {
            None
        };
        dispatch_gemm(
            &mtp.qsa.attn_output,
            self.d_qsa_attn_out.as_ptr(),
            None,
            out_f32_q8,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_block_out.as_ptr() as *mut f32,
            m_i32,
            embd_i32,
            self.qsa_q_dim as i32,
            0,
            st,
            "gemm(mtp.attn_output)",
        )?;

        // 6. mtp.blk.0 — Fused Attn HC Combine + FFN HC Mix + MoE
        let ffn_q8_target = if mtp.moe.ffn_gate_exps.dtype == GgmlType::Q8_0
            || mtp.moe.ffn_gate_shexp.dtype == GgmlType::Q8_0
        {
            HcQ8Target::Group128
        } else if wants_fast32_q8_1(mtp.moe.ffn_gate_exps.dtype) {
            HcQ8Target::Fast32
        } else {
            HcQ8Target::None
        };
        let (ffn_grp, ffn_f32) = launch_hc_combine_and_mix(
            &mtp.hc_ffn,
            self.d_res_hc.as_ptr() as *mut f32,
            Some((self.d_block_out.as_ptr(), self.d_inject_w[0].as_ptr())),
            self.d_mixed.as_ptr() as *mut f32,
            ffn_q8_target,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_x_q8_fast32.as_ptr() as *mut c_void,
            self.d_inject_w[1].as_ptr() as *mut f32,
            self.d_hc_ws.as_ptr() as *mut c_void,
            m_i32,
            hc_i32,
            embd_i32,
            hc_lr_i32,
            self.eps,
            st,
        )?;
        dispatch_moe_block(
            &mtp.moe,
            self.d_mixed.as_ptr(),
            ffn_grp,
            ffn_f32,
            self.d_block_out.as_ptr() as *mut f32,
            &moe_sc,
            m_i32,
            embd_i32,
            self.n_experts as i32,
            self.n_experts_used as i32,
            self.moe_ff as i32,
            self.shexp_ff as i32,
            st,
        )?;

        // 7. Optional fused FFN HC Combine + mtp.output_hc + shared/Q4_0 LM Head (M = 1 during drafting)
        if need_lm_head {
            let emit_q8 = weights.output_weight.dtype == GgmlType::Q8_0;
            let out_q8 = launch_hc_combine_and_output_mix(
                &mtp.output_hc,
                self.d_res_hc.as_ptr() as *mut f32,
                Some((self.d_block_out.as_ptr(), self.d_inject_w[1].as_ptr())),
                self.d_mixed.as_ptr() as *mut f32,
                emit_q8,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_hc_ws.as_ptr() as *mut c_void,
                m_i32,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            if !need_logits {
                if let (Some(ref q4_w), Some(x_q8)) = (&self.d_draft_lm_q4, out_q8) {
                    hip_check(
                        unsafe {
                            qwen4m_lm_head_argmax_q4_0(
                                q4_w.as_ptr() as *const c_void,
                                x_q8,
                                self.d_argmax_id.as_ptr() as *mut u32,
                                self.d_lm_ws.as_ptr() as *mut c_void,
                                m_i32,
                                self.vocab as i32,
                                embd_i32,
                                st,
                            )
                        },
                        "qwen4m_lm_head_argmax_q4_0(mtp draft)",
                    )?;
                } else {
                    dispatch_lm_head(
                        &weights.output_weight,
                        self.d_mixed.as_ptr(),
                        out_q8,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        std::ptr::null_mut(),
                        self.d_argmax_id.as_ptr() as *mut u32,
                        self.d_argmax_val.as_ptr() as *mut f32,
                        self.d_lm_ws.as_ptr() as *mut c_void,
                        m_i32,
                        self.vocab as i32,
                        embd_i32,
                        st,
                    )?;
                }
            } else {
                dispatch_lm_head(
                    &weights.output_weight,
                    self.d_mixed.as_ptr(),
                    out_q8,
                    self.d_x_q8_group.as_ptr() as *mut c_void,
                    self.d_logits.as_ptr() as *mut f32,
                    self.d_argmax_id.as_ptr() as *mut u32,
                    self.d_argmax_val.as_ptr() as *mut f32,
                    self.d_lm_ws.as_ptr() as *mut c_void,
                    m_i32,
                    self.vocab as i32,
                    embd_i32,
                    st,
                )?;
            }
        } else {
            hip_check(
                unsafe {
                    qwen4m_hc_combine(
                        self.d_res_hc.as_ptr() as *mut f32,
                        self.d_block_out.as_ptr(),
                        self.d_inject_w[1].as_ptr(),
                        m_i32,
                        hc_i32,
                        embd_i32,
                        st,
                    )
                },
                "qwen4m_hc_combine(mtp ffn)",
            )?;
        }
        Ok(())
    }

    /// Feeds `self.d_pending_h` paired with a single `token` at `self.n_past` (used across
    /// paged prefill chunk boundaries with zero host round-trip or extra allocation!).
    pub fn feed_pending_single_token(
        &mut self,
        weights: &Qwen4Weights,
        token: u32,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        if self.gpu_token_embd {
            self.pinned_tokens.as_mut_slice()[0] = token;
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_step_tokens.as_mut_ptr() as *mut c_void,
                        self.pinned_tokens.as_slice().as_ptr() as *const c_void,
                        4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "mtp h2d(pending single tok)",
                )?;
            }
        } else {
            weights
                .token_embd_host
                .embed_tokens_into(&[token], &mut self.pinned_embd.as_mut_slice()[..self.embd]);
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_embd_in.as_mut_ptr() as *mut c_void,
                        self.pinned_embd.as_slice().as_ptr() as *const c_void,
                        self.embd * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "mtp h2d(pending single embd)",
                )?;
            }
        }
        self.launch_mtp_forward_body(
            weights,
            self.d_pending_h.as_ptr(),
            1,
            self.n_past,
            false,
            false,
            None,
            stream,
        )?;
        self.n_past += 1;
        Ok(())
    }

    /// Feeds `m` shifted `(target_h[0..m], tokens[0..m])` pairs into MTP (prefill or post-verify
    /// commit sync, `need_lm_head = false`) and advances `self.n_past += m`.
    pub fn feed_prefill_chunk(
        &mut self,
        weights: &Qwen4Weights,
        target_h_ptr: *const f32,
        shifted_tokens: &[u32],
        stream: &HipStream,
    ) -> Result<(), String> {
        let total = shifted_tokens.len();
        if total == 0 {
            return Ok(());
        }
        if self.n_past + total > self.ctx_size {
            return Err(format!(
                "MTP context overflow: {} + {} > {}",
                self.n_past, total, self.ctx_size
            ));
        }

        let st = stream.raw();
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(self.prefill_cap);
            let toks = &shifted_tokens[off..off + chunk];
            if self.gpu_token_embd {
                self.pinned_tokens.as_mut_slice()[..chunk].copy_from_slice(toks);
                unsafe {
                    hip_check(
                        hipMemcpyAsync(
                            self.d_step_tokens.as_mut_ptr() as *mut c_void,
                            self.pinned_tokens.as_slice().as_ptr() as *const c_void,
                            chunk * 4,
                            HIP_MEMCPY_HOST_TO_DEVICE,
                            st,
                        ),
                        "mtp h2d(tokens)",
                    )?;
                }
            } else {
                weights.token_embd_host.embed_tokens_into(
                    toks,
                    &mut self.pinned_embd.as_mut_slice()[..chunk * self.embd],
                );
                unsafe {
                    hip_check(
                        hipMemcpyAsync(
                            self.d_embd_in.as_mut_ptr() as *mut c_void,
                            self.pinned_embd.as_slice().as_ptr() as *const c_void,
                            chunk * self.embd * 4,
                            HIP_MEMCPY_HOST_TO_DEVICE,
                            st,
                        ),
                        "mtp h2d(embd)",
                    )?;
                }
            }
            let h_chunk_ptr = unsafe { target_h_ptr.add(off * self.hc_dim) };
            self.launch_mtp_forward_body(
                weights,
                h_chunk_ptr,
                chunk,
                self.n_past,
                false,
                false,
                None,
                stream,
            )?;
            self.n_past += chunk;
            off += chunk;
            if off < total {
                stream.sync()?;
            }
        }
        Ok(())
    }

    /// Runs ONE `M = 1` MTP decode step at `pos`, reading `d_m1_h_in` and `token`,
    /// using a replayable HIP Graph when enabled!
    fn step_m1_graph(
        &mut self,
        weights: &Qwen4Weights,
        src_h_ptr: *const f32,
        token: u32,
        pos: usize,
        need_logits: bool,
        stream: &HipStream,
    ) -> Result<(u32, Option<Vec<f32>>), String> {
        let st = stream.raw();
        self.pinned_pos.as_mut_slice()[0] = pos as i32;
        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.d_m1_h_in.as_mut_ptr() as *mut c_void,
                    src_h_ptr as *const c_void,
                    self.hc_dim * 4,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    st,
                ),
                "mtp d2d(d_m1_h_in)",
            )?;
            hip_check(
                hipMemcpyAsync(
                    self.d_step_pos.as_mut_ptr() as *mut c_void,
                    self.pinned_pos.as_slice().as_ptr() as *const c_void,
                    4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "mtp h2d(d_step_pos)",
            )?;
        }
        if self.gpu_token_embd {
            self.pinned_tokens.as_mut_slice()[0] = token;
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_step_tokens.as_mut_ptr() as *mut c_void,
                        self.pinned_tokens.as_slice().as_ptr() as *const c_void,
                        4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "mtp h2d(d_step_tokens m1)",
                )?;
            }
        } else {
            weights
                .token_embd_host
                .embed_tokens_into(&[token], &mut self.pinned_embd.as_mut_slice()[..self.embd]);
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_embd_in.as_mut_ptr() as *mut c_void,
                        self.pinned_embd.as_slice().as_ptr() as *const c_void,
                        self.embd * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "mtp h2d(d_embd_in m1)",
                )?;
            }
        }

        let use_sparse = (pos + 1) > (self.idx_top_k_blocks * 4 + 3);
        let fixed_n_splits = 16;
        let gkey = MtpDecodeGraphKey {
            need_logits,
            use_sparse,
            fixed_n_splits,
        };

        if self.graphs_enabled {
            if !self.decode_graphs.contains_key(&gkey) {
                stream.sync()?;
                let exec = HipGraphExec::capture(stream, || {
                    self.launch_mtp_forward_body(
                        weights,
                        self.d_m1_h_in.as_ptr(),
                        1,
                        0,
                        true,
                        need_logits,
                        Some(gkey),
                        stream,
                    )
                })?;
                self.decode_graphs.insert(gkey, exec);
            }
            self.decode_graphs.get(&gkey).unwrap().launch(stream)?;
        } else {
            self.launch_mtp_forward_body(
                weights,
                self.d_m1_h_in.as_ptr(),
                1,
                0,
                true,
                need_logits,
                Some(gkey),
                stream,
            )?;
        }

        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.pinned_argmax.as_mut_slice().as_mut_ptr() as *mut c_void,
                    self.d_argmax_id.as_ptr() as *const c_void,
                    4,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    st,
                ),
                "mtp d2h(argmax)",
            )?;
            if need_logits {
                hip_check(
                    hipMemcpyAsync(
                        self.pinned_logits.as_mut_slice().as_mut_ptr() as *mut c_void,
                        self.d_logits.as_ptr() as *const c_void,
                        self.vocab * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "mtp d2h(logits)",
                )?;
            }
        }
        stream.sync()?;

        let argmax = self.pinned_argmax.as_slice()[0];
        let logits_opt = if need_logits {
            Some(self.pinned_logits.as_slice()[..self.vocab].to_vec())
        } else {
            None
        };
        Ok((argmax, logits_opt))
    }

    /// Drafts `k_steps` (`1..=MAX_MTP_STEPS`) tokens starting from `(d_pending_h, cur_token)`.
    /// Saves `d_k_idx_tail_post0` right after ground-truth step `j = 0`.
    /// When `stochastic_sample` is `Some((temp, top_p, top_k, min_p, rng))`, samples each draft
    /// from its `TopPDistribution` and returns the distributions for lossless rejection sampling!
    pub fn draft_chain<F>(
        &mut self,
        weights: &Qwen4Weights,
        cur_token: u32,
        k_steps: usize,
        need_logits: bool,
        mut pick_token: F,
        stream: &HipStream,
    ) -> Result<MtpDraftOutput, String>
    where
        F: FnMut(u32, Option<&[f32]>) -> (u32, Option<TopPDistribution>),
    {
        let k = k_steps.clamp(1, MAX_MTP_STEPS);
        if self.n_past + k > self.ctx_size {
            return Err(format!(
                "MTP draft overflow: {} + {} > {}",
                self.n_past, k, self.ctx_size
            ));
        }

        let mut draft_tokens = Vec::with_capacity(k);
        let mut draft_dists = Vec::with_capacity(if need_logits { k } else { 0 });
        let st = stream.raw();

        let mut prev_tok = cur_token;
        for j in 0..k {
            let pos = self.n_past + j;
            let src_h = if j == 0 {
                self.d_pending_h.as_ptr()
            } else {
                self.d_chain_h.as_ptr()
            };
            let (argmax, logits_opt) =
                self.step_m1_graph(weights, src_h, prev_tok, pos, need_logits, stream)?;

            // Immediately snapshot ground-truth post-j=0 indexer tail!
            if j == 0 {
                unsafe {
                    hip_check(
                        hipMemcpyAsync(
                            self.d_k_idx_tail_post0.as_mut_ptr() as *mut c_void,
                            self.d_k_idx_tail.as_ptr() as *const c_void,
                            3 * self.idx_head_dim * 4,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            st,
                        ),
                        "mtp save d_k_idx_tail_post0",
                    )?;
                }
            }
            if j + 1 < k {
                unsafe {
                    hip_check(
                        hipMemcpyAsync(
                            self.d_chain_h.as_mut_ptr() as *mut c_void,
                            self.d_res_hc.as_ptr() as *const c_void,
                            self.hc_dim * 4,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            st,
                        ),
                        "mtp save d_chain_h",
                    )?;
                }
            }

            let (tok, dist_opt) = pick_token(argmax, logits_opt.as_deref());
            draft_tokens.push(tok);
            if let Some(d) = dist_opt {
                draft_dists.push(d);
            }
            prev_tok = tok;
        }

        Ok(MtpDraftOutput {
            draft_tokens,
            draft_dists,
        })
    }

    /// Commits the verified prefix (`a = accepted_drafts.len()` drafts accepted out of `K`)
    /// and updates `d_pending_h = target_d_res_hc[a]` so `mtp.n_past == target.n_past - 1` holds!
    pub fn commit_after_verify(
        &mut self,
        weights: &Qwen4Weights,
        target_d_res_hc: *const f32,
        accepted_drafts: &[u32],
        stream: &HipStream,
    ) -> Result<(), String> {
        let a = accepted_drafts.len();
        let st = stream.raw();

        // 1. Restore k_idx_tail to exact post-j=0 state (`pos = old_n_past + 1`)
        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.d_k_idx_tail.as_mut_ptr() as *mut c_void,
                    self.d_k_idx_tail_post0.as_ptr() as *const c_void,
                    3 * self.idx_head_dim * 4,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    st,
                ),
                "mtp restore d_k_idx_tail_post0",
            )?;
        }
        self.n_past += 1;

        // 2. If a >= 1 drafts were accepted, overwrite speculative KV slots with exact target_h!
        if a > 0 {
            self.feed_prefill_chunk(weights, target_d_res_hc, accepted_drafts, stream)?;
        }

        // 3. Save target_d_res_hc[a] (`h_{L+a}`) as pending_h for the next round!
        self.save_pending_h_from(target_d_res_hc, a, stream)
    }

    /// Cleanly probes `k` greedy MTP draft tokens right after prefill (for `ABYSS_QWEN4_DUMP_PARITY`),
    /// leaving MTP state cleanly restored if `restore_after == true`.
    pub fn probe_parity_drafts(
        &mut self,
        weights: &Qwen4Weights,
        first_token: u32,
        k_steps: usize,
        stream: &HipStream,
    ) -> Result<Vec<u32>, String> {
        let snap = self.snapshot(stream)?;
        let out = self.draft_chain(
            weights,
            first_token,
            k_steps,
            false,
            |argmax, _| (argmax, None),
            stream,
        )?;
        self.restore(&snap, stream)?;
        Ok(out.draft_tokens)
    }
}
