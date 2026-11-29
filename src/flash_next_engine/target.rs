//! 48-layer ROCm/gfx1151 target executor for `Qwen3.8-Flash-Next` (`qwen4exp`).
//!
//! Executes the exact `qwen4exp.cpp` forward graph across arbitrary mixed quantizations:
//! - Double-buffered pinned H2D (`pinned_embd[2]`, `pinned_ple[2]`, `ev_h2d[2]`)
//! - 4-stream Hyper-Connections (`qwen4_hc_{init_from_embd,mix,combine,mean_streams,output_hc_mix}`)
//! - Layer-1 NVMe-backed lazy PLE hash/gather + dilated conv (`qwen4_ple_forward`)
//! - 36L Gated DeltaNet (`16K/48V/D=128`, `conv=4`, `sigmoid(z)` output gate, F32 or FP16 `S`)
//! - 12L QSA Lightning Indexer (4x pooled-block K cache + partial tail) + sparse top-2051 GQA
//! - 48L 512x top-10 MoE grouped GEMM + fused shared expert (`sigmoid` gate)
//! - Multi-quant LM head with zero-DRAM-write fused GPU greedy argmax (`M <= 8`)

#![allow(dead_code)]

use crate::flash_next_engine::ffi::{
    DeviceBuf, HipEvent, HipGraphExec, HipStream, PinnedBuf, QWEN4_KV_F16, QWEN4_KV_Q8_0,
    QWEN4_KV_TURBO4,
};
use crate::flash_next_engine::residency::FlashNextWeights;
use crate::paged_kv::KV_PAGE_SIZE;
use crate::quant::KvCacheType;
use crate::sampler::{ExtendedSamplingParams, PhiloxRng};
#[cfg(abyss_rocm)]
use crate::sampler::{GPU_TOP256_ROW_WORDS, GPU_TOP256_SPLITS};
use crate::scheduler::{BatchedDecodeItem, PackedPrefillItem, PrefillOutput};
use std::collections::HashMap;

#[cfg(abyss_rocm)]
use crate::flash_next_engine::ffi::{
    hip_check, qwen4_deltanet_conv1d_batched, qwen4_deltanet_conv1d_commit_batched,
    qwen4_deltanet_conv1d_decode, qwen4_deltanet_conv1d_prefill, qwen4_deltanet_decode,
    qwen4_deltanet_decode_batched, qwen4_deltanet_prefill, qwen4_deltanet_state_bytes,
    qwen4_deltanet_state_commit_batched, qwen4_dflash_capture_hc_mean, qwen4_gemm_f32,
    qwen4_gemm_q8_1, qwen4_hc_combine, qwen4_hc_init_from_embd, qwen4_hc_mix_q8_1,
    qwen4_hc_mix_workspace_bytes, qwen4_lm_head_logits, qwen4_lm_head_workspace_bytes,
    qwen4_logits_sample_top256_batched, qwen4_moe_down_accum, qwen4_moe_down_accum_q8_1,
    qwen4_moe_down_workspace_bytes, qwen4_moe_gate_up_swiglu, qwen4_moe_gate_up_swiglu_to_q8_1,
    qwen4_moe_h_q8_1_bytes, qwen4_moe_router_topk, qwen4_moe_router_workspace_bytes,
    qwen4_native_gemm_f32, qwen4_native_gemm_q8_1, qwen4_native_lm_head_logits,
    qwen4_native_lm_head_workspace_bytes, qwen4_native_moe_down_accum,
    qwen4_native_moe_down_accum_q8_1, qwen4_native_moe_down_workspace_bytes,
    qwen4_native_moe_gate_up_swiglu, qwen4_native_moe_gate_up_swiglu_q8_1,
    qwen4_native_moe_gate_up_swiglu_to_q8_1, qwen4_native_moe_h_q8_1_bytes,
    qwen4_native_shexp_gate_up_swiglu_q8_1, qwen4_output_hc_mix, qwen4_ple_conv_commit,
    qwen4_ple_forward, qwen4_ple_forward_batched, qwen4_ple_workspace_bytes, qwen4_q8_1_row_bytes,
    qwen4_qsa_attn_workspace_bytes, qwen4_qsa_idx_block_bytes, qwen4_qsa_idx_tail_commit,
    qwen4_qsa_indexer_topk, qwen4_qsa_indexer_topk_batched, qwen4_qsa_indexer_topk_graph,
    qwen4_qsa_indexer_topk_paged, qwen4_qsa_indexer_workspace_bytes, qwen4_qsa_kv_slot_bytes,
    qwen4_qsa_prep_and_store, qwen4_qsa_prep_and_store_batched, qwen4_qsa_prep_and_store_graph,
    qwen4_qsa_prep_and_store_paged, qwen4_qsa_prep_and_store_turbo4,
    qwen4_qsa_prep_and_store_turbo4_batched, qwen4_qsa_prep_and_store_turbo4_graph,
    qwen4_qsa_prep_and_store_turbo4_paged, qwen4_qsa_sparse_attn, qwen4_qsa_sparse_attn_batched,
    qwen4_qsa_sparse_attn_graph, qwen4_qsa_sparse_attn_paged, qwen4_qsa_sparse_attn_turbo4,
    qwen4_qsa_sparse_attn_turbo4_batched, qwen4_qsa_sparse_attn_turbo4_graph,
    qwen4_qsa_sparse_attn_turbo4_paged, qwen4_quantize_x_q8_1, qwen4_turbo4_attn_workspace_bytes,
    qwen4_turbo4_kv_slot_bytes, Qwen4Stream, QWEN4_DN_STATE_F16, QWEN4_DN_STATE_F32,
    QWEN4_QSA_TOP_K_BLOCKS,
};
#[cfg(abyss_rocm)]
use crate::flash_next_engine::residency::{FlashNextAttnKind, GpuTensor};
#[cfg(abyss_rocm)]
use crate::quant::GgmlType;
#[cfg(abyss_rocm)]
use crate::sampler::{
    gpu_top256_row_params, sample_from_gpu_top256_row, sample_token_from_logits, TopPDistribution,
};
#[cfg(abyss_rocm)]
use std::ffi::c_void;
use std::time::Instant;

const FLASH_NEXT_SLOT_CKPT_MAGIC: &[u8; 8] = b"FNXKPT01";

pub const MAX_PREFILL_CHUNK: usize = 2048;
pub const DEFAULT_PREFILL_CHUNK: usize = 1024;
pub const QSA_IDX_SLICE_M: usize = 512;
pub const MAX_VERIFY_M: usize = 8;
pub const MAX_EXTRACT_SLOTS: usize = 5;

/// Fine-grained stage IDs for `ABYSS_FLASH_PROFILE=1` hardware-event breakdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum ProfileStage {
    EmbedH2d = 0,
    PleGpuLayer1 = 1,
    HcMixCombine = 2,
    GdnProj = 3,
    GdnConvAndCore = 4,
    QsaProj = 5,
    QsaIndexerAndAttn = 6,
    MoeRouter = 7,
    MoeGateUp = 8,
    ShexpProj = 9,
    MoeDownShexp = 10,
    LmHead = 11,
}

pub const N_GPU_PROFILE_STAGES: usize = 12;

/// Zero-overhead-when-disabled GPU `HipEvent` + CPU stage profiler (`ABYSS_FLASH_PROFILE=1`).
pub struct FlashNextStageProfiler {
    pub enabled: bool,
    pub rounds: usize,
    pub total_round_wall_ms: f64,
    pub dflash_draft_ms: f64,
    pub dflash_finish_ms: f64,
    pub ple_host_ms: f64,
    pub gpu_ms: [f64; N_GPU_PROFILE_STAGES],
    events: Vec<HipEvent>,
    spans: Vec<(ProfileStage, usize, usize)>,
    ev_cursor: usize,
    active_round: bool,
}

impl FlashNextStageProfiler {
    pub fn new(enabled: bool) -> Result<Self, String> {
        let mut events = Vec::new();
        if enabled {
            // ~48 layers x ~12 spans x 2 events + lm_head + embed = ~1280 events (pre-allocated once).
            events.reserve(1400);
            for _ in 0..1400 {
                events.push(HipEvent::new()?);
            }
        }
        Ok(Self {
            enabled,
            rounds: 0,
            total_round_wall_ms: 0.0,
            dflash_draft_ms: 0.0,
            dflash_finish_ms: 0.0,
            ple_host_ms: 0.0,
            gpu_ms: [0.0; N_GPU_PROFILE_STAGES],
            events,
            spans: Vec::with_capacity(700),
            ev_cursor: 0,
            active_round: false,
        })
    }

    pub fn reset_totals(&mut self) {
        self.rounds = 0;
        self.total_round_wall_ms = 0.0;
        self.dflash_draft_ms = 0.0;
        self.dflash_finish_ms = 0.0;
        self.ple_host_ms = 0.0;
        self.gpu_ms = [0.0; N_GPU_PROFILE_STAGES];
        self.spans.clear();
        self.ev_cursor = 0;
        self.active_round = false;
    }

    #[inline]
    pub fn begin_round(&mut self) {
        if !self.enabled {
            return;
        }
        self.spans.clear();
        self.ev_cursor = 0;
        self.active_round = true;
    }

    #[inline]
    pub fn mark_start(&mut self, stream: &HipStream) -> Option<usize> {
        if !self.enabled || !self.active_round {
            return None;
        }
        if self.ev_cursor + 2 > self.events.len() {
            return None;
        }
        let idx = self.ev_cursor;
        self.ev_cursor += 1;
        let _ = self.events[idx].record(stream);
        Some(idx)
    }

    #[inline]
    pub fn mark_end(&mut self, stage: ProfileStage, start_idx: Option<usize>, stream: &HipStream) {
        let Some(s_idx) = start_idx else {
            return;
        };
        if self.ev_cursor >= self.events.len() {
            return;
        }
        let e_idx = self.ev_cursor;
        self.ev_cursor += 1;
        let _ = self.events[e_idx].record(stream);
        self.spans.push((stage, s_idx, e_idx));
    }

    /// Accumulates all recorded hardware GPU spans after the round's `stream.sync()`.
    pub fn finish_round(&mut self) {
        if !self.enabled || !self.active_round {
            return;
        }
        for &(stage, s_idx, e_idx) in &self.spans {
            if let Ok(ms) = HipEvent::elapsed_ms(&self.events[s_idx], &self.events[e_idx]) {
                if ms.is_finite() && ms > 0.0 {
                    self.gpu_ms[stage as usize] += ms as f64;
                }
            }
        }
        self.rounds += 1;
        self.spans.clear();
        self.ev_cursor = 0;
        self.active_round = false;
    }

    pub fn print_report(&self, label: &str) {
        if !self.enabled || self.rounds == 0 {
            return;
        }
        let r = self.rounds as f64;
        let total = self.total_round_wall_ms.max(1e-6);
        let sum_gpu: f64 = self.gpu_ms.iter().sum();
        let accounted = sum_gpu + self.dflash_draft_ms + self.dflash_finish_ms;
        let host_unacc = (self.total_round_wall_ms - accounted).max(0.0);

        let rows: [(&str, f64); 15] = [
            ("embed_h2d (GPU)", self.gpu_ms[ProfileStage::EmbedH2d as usize]),
            ("ple_host_hash_gather (CPU, overlapped w/ L0)", self.ple_host_ms),
            ("ple_gpu_layer1", self.gpu_ms[ProfileStage::PleGpuLayer1 as usize]),
            ("hc_mix_combine", self.gpu_ms[ProfileStage::HcMixCombine as usize]),
            ("gdn_proj (36L)", self.gpu_ms[ProfileStage::GdnProj as usize]),
            ("gdn_conv_and_core (36L)", self.gpu_ms[ProfileStage::GdnConvAndCore as usize]),
            ("qsa_proj (12L)", self.gpu_ms[ProfileStage::QsaProj as usize]),
            ("qsa_indexer_and_attn (12L)", self.gpu_ms[ProfileStage::QsaIndexerAndAttn as usize]),
            ("moe_router (48L)", self.gpu_ms[ProfileStage::MoeRouter as usize]),
            ("moe_gate_up (48L routed)", self.gpu_ms[ProfileStage::MoeGateUp as usize]),
            ("shexp_proj (48L)", self.gpu_ms[ProfileStage::ShexpProj as usize]),
            ("moe_down_shexp (48L)", self.gpu_ms[ProfileStage::MoeDownShexp as usize]),
            ("lm_head", self.gpu_ms[ProfileStage::LmHead as usize]),
            ("dflash_draft (+finish)", self.dflash_draft_ms + self.dflash_finish_ms),
            ("host_overhead / unaccounted", host_unacc),
        ];

        eprintln!(
            "[flash-profile] {} | rounds={} | total={:.2} ms/round (target_gpu={:.2} ms/round)",
            label,
            self.rounds,
            total / r,
            sum_gpu / r,
        );
        for (name, ms) in rows {
            eprintln!(
                "  {:<44} {:7.3} ms/rnd ({:5.1}%)",
                name,
                ms / r,
                (ms / total) * 100.0
            );
        }
    }
}

/// Computes exact FP64 `-log_softmax(logits)[target_id]` for WikiText-2 PPL evaluation.
pub fn compute_log_softmax_nll(logits: &[f32], target_id: u32) -> f64 {
    let tid = target_id as usize;
    debug_assert!(tid < logits.len());
    let mut max_l = f64::NEG_INFINITY;
    for &v in logits {
        let vf = v as f64;
        if vf > max_l {
            max_l = vf;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v as f64) - max_l).exp();
    }
    let log_z = max_l + sum_exp.ln();
    log_z - (logits[tid] as f64)
}

#[cfg(abyss_rocm)]
#[inline]
fn dtype_supports_q8_1_sudot4(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::IQ4_NL
            | GgmlType::IQ4_XS
            | GgmlType::AbyssQ4G32
            | GgmlType::AbyssQ5G32
            | GgmlType::AbyssQ4_128Z6
            | GgmlType::AbyssQ5_128Z6
    )
}

#[cfg(abyss_rocm)]
#[inline]
fn gguf_moe_down_supports_q8_1(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::Q5_1 | GgmlType::Q5_0 | GgmlType::Q4_0 | GgmlType::IQ4_NL | GgmlType::Q8_0
    )
}

#[cfg(abyss_rocm)]
#[inline]
fn dispatch_gemm_f32(
    w: &GpuTensor,
    x: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    add_residual: i32,
    st: Qwen4Stream,
    label: &str,
) -> Result<(), String> {
    let rc = unsafe {
        if w.dtype.is_abyss_native() {
            qwen4_native_gemm_f32(w.dev_ptr, w.dtype_id(), x, out, m, n, k, add_residual, st)
        } else {
            qwen4_gemm_f32(w.dev_ptr, w.dtype_id(), x, out, m, n, k, add_residual, st)
        }
    };
    hip_check(rc, label)
}

#[cfg(abyss_rocm)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_gemm_maybe_q8_1(
    w: &GpuTensor,
    x_f32: *const f32,
    x_q8_1_opt: Option<*const c_void>,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    add_residual: i32,
    st: Qwen4Stream,
    label: &str,
) -> Result<(), String> {
    if let Some(x_q8) = x_q8_1_opt {
        // For standard GGUFs, require N >= 2560 (base_wgs >= 80 -> split_k == 1: zero atomicAdd,
        // 100% deterministic, while capturing >98% of dense GEMM bandwidth).
        let n_ok = w.dtype.is_abyss_native() || n >= 2560;
        if n_ok && m <= MAX_VERIFY_M as i32 && (k & 31) == 0 && dtype_supports_q8_1_sudot4(w.dtype) {
            let rc = unsafe {
                if w.dtype.is_abyss_native() {
                    qwen4_native_gemm_q8_1(w.dev_ptr, w.dtype_id(), x_q8, out, m, n, k, add_residual, st)
                } else {
                    qwen4_gemm_q8_1(w.dev_ptr, w.dtype_id(), x_q8, out, m, n, k, add_residual, st)
                }
            };
            return hip_check(rc, label);
        }
    }
    dispatch_gemm_f32(w, x_f32, out, m, n, k, add_residual, st, label)
}

#[cfg(abyss_rocm)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_lm_head_logits(
    w: &GpuTensor,
    x: *const f32,
    out_logits_opt: *mut f32,
    out_argmax_ids_opt: *mut u32,
    out_argmax_vals_opt: *mut f32,
    workspace: *mut c_void,
    m: i32,
    v: i32,
    k: i32,
    st: Qwen4Stream,
    label: &str,
) -> Result<(), String> {
    let rc = unsafe {
        if w.dtype.is_abyss_native() {
            qwen4_native_lm_head_logits(
                w.dev_ptr,
                w.dtype_id(),
                x,
                out_logits_opt,
                out_argmax_ids_opt,
                out_argmax_vals_opt,
                workspace,
                m,
                v,
                k,
                st,
            )
        } else {
            qwen4_lm_head_logits(
                w.dev_ptr,
                w.dtype_id(),
                x,
                out_logits_opt,
                out_argmax_ids_opt,
                out_argmax_vals_opt,
                workspace,
                m,
                v,
                k,
                st,
            )
        }
    };
    hip_check(rc, label)
}

#[cfg(abyss_rocm)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_moe_gate_up_swiglu(
    w_gate: &GpuTensor,
    w_up: &GpuTensor,
    x: *const f32,
    x_q8_1_opt: Option<*const c_void>,
    unique_experts: *const i32,
    offsets: *const i32,
    pair_tokens: *const i32,
    pair_slots: *const i32,
    n_unique: *const i32,
    h_out: *mut f32,
    m: i32,
    n_ff: i32,
    k: i32,
    n_experts: i32,
    top_k: i32,
    st: Qwen4Stream,
    label: &str,
) -> Result<(), String> {
    let g_nat = w_gate.dtype.is_abyss_native();
    let u_nat = w_up.dtype.is_abyss_native();
    if g_nat != u_nat {
        return Err(format!(
            "{}: mismatched native/standard dtypes ({} vs {})",
            label,
            w_gate.dtype.name(),
            w_up.dtype.name()
        ));
    }
    let rc = unsafe {
        if g_nat {
            if let Some(xq8) = x_q8_1_opt {
                if m <= MAX_VERIFY_M as i32 && (k & 31) == 0 {
                    qwen4_native_moe_gate_up_swiglu_q8_1(
                        w_gate.dev_ptr,
                        w_gate.dtype_id(),
                        w_up.dev_ptr,
                        w_up.dtype_id(),
                        xq8,
                        unique_experts,
                        offsets,
                        pair_tokens,
                        pair_slots,
                        n_unique,
                        h_out,
                        m,
                        n_ff,
                        k,
                        n_experts,
                        top_k,
                        st,
                    )
                } else {
                    qwen4_native_moe_gate_up_swiglu(
                        w_gate.dev_ptr,
                        w_gate.dtype_id(),
                        w_up.dev_ptr,
                        w_up.dtype_id(),
                        x,
                        unique_experts,
                        offsets,
                        pair_tokens,
                        pair_slots,
                        n_unique,
                        h_out,
                        m,
                        n_ff,
                        k,
                        n_experts,
                        top_k,
                        st,
                    )
                }
            } else {
                qwen4_native_moe_gate_up_swiglu(
                    w_gate.dev_ptr,
                    w_gate.dtype_id(),
                    w_up.dev_ptr,
                    w_up.dtype_id(),
                    x,
                    unique_experts,
                    offsets,
                    pair_tokens,
                    pair_slots,
                    n_unique,
                    h_out,
                    m,
                    n_ff,
                    k,
                    n_experts,
                    top_k,
                    st,
                )
            }
        } else {
            qwen4_moe_gate_up_swiglu(
                w_gate.dev_ptr,
                w_gate.dtype_id(),
                w_up.dev_ptr,
                w_up.dtype_id(),
                x,
                unique_experts,
                offsets,
                pair_tokens,
                pair_slots,
                n_unique,
                h_out,
                m,
                n_ff,
                k,
                n_experts,
                top_k,
                st,
            )
        }
    };
    hip_check(rc, label)
}

#[cfg(abyss_rocm)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_moe_down_accum(
    w_down: &GpuTensor,
    h_in: *const f32,
    expert_weights: *const f32,
    unique_experts: *const i32,
    offsets: *const i32,
    pair_tokens: *const i32,
    pair_slots: *const i32,
    n_unique: *const i32,
    x_opt: *const f32,
    w_shexp_gate_opt: &GpuTensor,
    shexp_out_opt: *const f32,
    out: *mut f32,
    workspace_opt: *mut c_void,
    m: i32,
    n_out: i32,
    n_ff: i32,
    n_experts: i32,
    top_k: i32,
    st: Qwen4Stream,
    label: &str,
) -> Result<(), String> {
    let rc = unsafe {
        if w_down.dtype.is_abyss_native() {
            qwen4_native_moe_down_accum(
                w_down.dev_ptr,
                w_down.dtype_id(),
                h_in,
                expert_weights,
                unique_experts,
                offsets,
                pair_tokens,
                pair_slots,
                n_unique,
                x_opt,
                w_shexp_gate_opt.dev_ptr,
                w_shexp_gate_opt.dtype_id(),
                shexp_out_opt,
                out,
                workspace_opt,
                m,
                n_out,
                n_ff,
                n_experts,
                top_k,
                st,
            )
        } else {
            qwen4_moe_down_accum(
                w_down.dev_ptr,
                w_down.dtype_id(),
                h_in,
                expert_weights,
                unique_experts,
                offsets,
                pair_tokens,
                pair_slots,
                n_unique,
                x_opt,
                w_shexp_gate_opt.dev_ptr,
                w_shexp_gate_opt.dtype_id(),
                shexp_out_opt,
                out,
                workspace_opt,
                m,
                n_out,
                n_ff,
                n_experts,
                top_k,
                st,
            )
        }
    };
    hip_check(rc, label)
}

pub fn resolve_prefill_chunk_size() -> usize {
    if let Ok(raw) = std::env::var("ABYSS_PREFILL_CHUNK") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            return v.clamp(1, MAX_PREFILL_CHUNK);
        }
    }
    DEFAULT_PREFILL_CHUNK
}

#[inline]
pub fn kv_type_to_qwen4_code(kv_type: KvCacheType) -> Result<i32, String> {
    match kv_type {
        KvCacheType::F16 => Ok(QWEN4_KV_F16),
        KvCacheType::Q8_0 => Ok(QWEN4_KV_Q8_0),
        KvCacheType::TurboQuant4 => Ok(QWEN4_KV_TURBO4),
    }
}

#[inline]
fn idx_kv_code_for(kv_type: KvCacheType) -> i32 {
    match kv_type {
        // Keep 4x pooled Lightning Indexer keys in F16 for TurboQuant4 (only 0.19 GiB at 262K ctx).
        KvCacheType::F16 | KvCacheType::TurboQuant4 => QWEN4_KV_F16,
        KvCacheType::Q8_0 => QWEN4_KV_Q8_0,
    }
}

/// Exact overflow-checked 64-bit GPU & host-checkpoint memory budget for `FlashNextTargetExecutor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashNextMemoryPlan {
    pub ctx_size: usize,
    pub max_kv_slots: usize,
    pub max_idx_blocks: usize,
    pub kv_slot_bytes: usize,
    pub idx_block_bytes: usize,
    pub kv_layer_bytes: usize,
    pub idx_layer_bytes: usize,
    pub qsa_k_cache_bytes: usize,
    pub qsa_v_cache_bytes: usize,
    pub qsa_idx_k_cache_bytes: usize,
    pub qsa_idx_tail_bytes: usize,
    pub dn_states_bytes: usize,
    pub dn_conv_hist_bytes: usize,
    pub ple_conv_hist_bytes: usize,
    pub peak_idx_ws_bytes: usize,
    pub recurrent_snapshot_bytes: usize,
    pub total_persistent_gpu_bytes: usize,
}

impl FlashNextMemoryPlan {
    /// Computes overflow-checked 64-bit byte sizes & per-layer offsets for any `ctx_size`
    /// (verified up to and beyond `ctx = 262_144` where `qsa_k_cache_bytes` exceeds `i32::MAX`).
    pub fn compute(
        spec: &crate::flash_next_engine::FlashNextSpec,
        ctx_size: usize,
        kv_type: KvCacheType,
        dn_state_is_f16: bool,
    ) -> Result<Self, String> {
        let max_kv_slots = ctx_size
            .checked_add(MAX_VERIFY_M + 16)
            .ok_or_else(|| "max_kv_slots overflow".to_string())?;
        let max_idx_blocks = max_kv_slots
            .checked_add(3)
            .map(|v| v / 4)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| "max_idx_blocks overflow".to_string())?;
        let kv_slot_bytes = match kv_type {
            KvCacheType::F16 => spec.qsa_kv_heads * spec.qsa_head_dim * 2,
            KvCacheType::Q8_0 => spec.qsa_kv_heads * (spec.qsa_head_dim / 32) * 34,
            KvCacheType::TurboQuant4 => spec.qsa_kv_heads * 136,
        };
        let idx_block_bytes = match kv_type {
            KvCacheType::F16 | KvCacheType::TurboQuant4 => spec.idx_head_dim * 2,
            KvCacheType::Q8_0 => (spec.idx_head_dim / 32) * 34,
        };
        let n_qsa = spec.n_qsa_layers();
        let n_dn = spec.n_recurrent_layers();

        let kv_layer_bytes = max_kv_slots
            .checked_mul(kv_slot_bytes)
            .ok_or_else(|| "kv_layer_bytes overflow".to_string())?;
        let idx_layer_bytes = max_idx_blocks
            .checked_mul(idx_block_bytes)
            .ok_or_else(|| "idx_layer_bytes overflow".to_string())?;
        let qsa_k_cache_bytes = n_qsa
            .checked_mul(kv_layer_bytes)
            .ok_or_else(|| "qsa_k_cache_bytes overflow".to_string())?;
        let qsa_v_cache_bytes = qsa_k_cache_bytes;
        let qsa_idx_k_cache_bytes = n_qsa
            .checked_mul(idx_layer_bytes)
            .ok_or_else(|| "qsa_idx_k_cache_bytes overflow".to_string())?;
        let qsa_idx_tail_bytes = n_qsa * 3 * spec.idx_head_dim * 4;

        let dn_state_layer_bytes = spec.dn_v_heads
            * spec.dn_head_dim
            * spec.dn_head_dim
            * if dn_state_is_f16 { 2 } else { 4 };
        let dn_states_bytes = n_dn
            .checked_mul(dn_state_layer_bytes)
            .ok_or_else(|| "dn_states_bytes overflow".to_string())?;
        let dn_conv_hist_bytes = n_dn * 3 * spec.dn_conv_dim() * 4;
        let ple_conv_hist_bytes = spec.ple_conv_hist().max(1) * spec.hc_dim() * 4;
        let peak_idx_ws_bytes = MAX_PREFILL_CHUNK
            .min(QSA_IDX_SLICE_M)
            .checked_mul(max_idx_blocks)
            .and_then(|v| v.checked_mul(4))
            .map(|b| (b + 255) & !255)
            .ok_or_else(|| "peak_idx_ws_bytes overflow".to_string())?;

        let recurrent_snapshot_bytes = dn_states_bytes
            + dn_conv_hist_bytes
            + ple_conv_hist_bytes
            + qsa_idx_tail_bytes
            + 16;
        let total_persistent_gpu_bytes = qsa_k_cache_bytes
            .checked_add(qsa_v_cache_bytes)
            .and_then(|v| v.checked_add(qsa_idx_k_cache_bytes))
            .and_then(|v| v.checked_add(qsa_idx_tail_bytes))
            .and_then(|v| v.checked_add(dn_states_bytes))
            .and_then(|v| v.checked_add(dn_conv_hist_bytes))
            .and_then(|v| v.checked_add(ple_conv_hist_bytes))
            .ok_or_else(|| "total_persistent_gpu_bytes overflow".to_string())?;

        Ok(Self {
            ctx_size,
            max_kv_slots,
            max_idx_blocks,
            kv_slot_bytes,
            idx_block_bytes,
            kv_layer_bytes,
            idx_layer_bytes,
            qsa_k_cache_bytes,
            qsa_v_cache_bytes,
            qsa_idx_k_cache_bytes,
            qsa_idx_tail_bytes,
            dn_states_bytes,
            dn_conv_hist_bytes,
            ple_conv_hist_bytes,
            peak_idx_ws_bytes,
            recurrent_snapshot_bytes,
            total_persistent_gpu_bytes,
        })
    }
}

/// Host-RAM snapshot of all recurrent / partial-block state needed for exact 250K multi-turn
/// prefix rollback (~112.6 MiB with F32 DeltaNet S, ~58.6 MiB with FP16 DeltaNet S).
/// Main QSA KV cache and pooled indexer K blocks remain append-only on GPU with zero host copy.
#[derive(Clone)]
pub struct FlashNextRecurrentSnapshot {
    pub n_past: usize,
    pub dn_state_is_f16: bool,
    pub dn_states: Vec<u8>,
    pub dn_conv_hist: Vec<f32>,
    pub ple_conv_hist: Vec<f32>,
    pub ple_prev_tokens: Vec<u32>,
    pub qsa_idx_tail: Vec<f32>,
}

impl FlashNextRecurrentSnapshot {
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.dn_states.len()
            + self.dn_conv_hist.len() * 4
            + self.ple_conv_hist.len() * 4
            + self.ple_prev_tokens.len() * 4
            + self.qsa_idx_tail.len() * 4
    }
}

/// Output from a rollback-safe linear-chain verify pass (`M = 1..=8`).
pub enum FlashNextVerifyOutput {
    /// Fast GPU-side greedy argmax IDs for positions `0..M`.
    GreedyIds(Vec<u32>),
    /// Full `[M, vocab]` FP32 logits copied to host for sampling / rejection verification.
    FullLogits { m: usize, logits: Vec<f32> },
}

/// Context-length regime for `M = 1` replayable HIP Graph capture.
/// Each regime uses fixed kernel grids across all positions in the range, reading `base_pos`
/// dynamically from device memory `*d_step_pos`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeGraphBucket {
    /// `base_pos < 256`: dense causal QSA attention, single split (`n_splits = 1`), zero indexer.
    DenseShort,
    /// `256 <= base_pos <= top_k_blocks * 4 + 2`: dense causal QSA attention with Split-K, zero indexer.
    DenseMid,
    /// `base_pos > top_k_blocks * 4 + 2`: full Lightning Indexer + sparse top-2051 QSA attention (up to 262K).
    SparseLong,
}

impl DecodeGraphBucket {
    #[inline]
    pub fn for_pos(base_pos: usize, idx_top_k_blocks: usize) -> Self {
        let total_len = base_pos + 1;
        if total_len > idx_top_k_blocks * 4 + 3 {
            Self::SparseLong
        } else if base_pos >= 256 {
            Self::DenseMid
        } else {
            Self::DenseShort
        }
    }

    #[inline]
    pub fn use_sparse(self) -> bool {
        matches!(self, Self::SparseLong)
    }

    #[inline]
    pub fn fixed_n_splits(self, kv_type: KvCacheType) -> i32 {
        match (self, kv_type) {
            (Self::DenseShort, _) => 1,
            (Self::DenseMid, KvCacheType::TurboQuant4) => 16,
            (Self::SparseLong, KvCacheType::TurboQuant4) => 32,
            (Self::DenseMid | Self::SparseLong, _) => 20,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodeGraphKey {
    bucket: DecodeGraphBucket,
    greedy: bool,
    capture_features: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FlashBatchedGraphKey {
    batch_size: usize,
    use_sparse: bool,
    fixed_n_splits: i32,
    greedy: bool,
    capture_features: bool,
}

const MAX_CACHED_BATCHED_GRAPHS: usize = 24;

#[cfg(abyss_rocm)]
#[derive(Clone, Copy)]
struct FlashPackedSegment {
    slot_id: usize,
    offset: usize,
    len: usize,
    base_pos: usize,
    bt_row: usize,
}

#[cfg(abyss_rocm)]
#[derive(Clone, Copy)]
enum FlashNextDispatchMode {
    Linear {
        base_pos: usize,
        graph_ctx: Option<(*const i32, DecodeGraphBucket)>,
    },
    SingleSeqPaged {
        slot_id: usize,
        base_pos: usize,
    },
    BatchedPaged {
        use_sparse: bool,
        fixed_n_splits: i32,
        is_graph: bool,
    },
    PackedPaged {
        segments: *const FlashPackedSegment,
        n_segments: usize,
    },
}

pub struct FlashNextTargetExecutor {
    // Drop order is load-bearing: destroy captured HIP Graph execs BEFORE freeing any DeviceBuf!
    graph_l0: Option<(bool, HipGraphExec)>,
    graph_rest: Option<(DecodeGraphKey, HipGraphExec)>,
    batched_graphs_l0: HashMap<(usize, bool), HipGraphExec>,
    batched_graphs_rest: HashMap<FlashBatchedGraphKey, HipGraphExec>,

    pub ctx_size: usize,
    pub max_kv_slots: usize,
    pub max_idx_blocks: usize,
    /// Maximum logical pooled indexer blocks per single sequence (`~ctx_size / 4`).
    pub max_seq_idx_blocks: usize,
    pub is_paged_pool: bool,
    pub max_slots: usize,
    pub num_kv_pages: usize,
    pub max_pages_per_seq: usize,
    pub kv_type: KvCacheType,
    pub kv_code: i32,
    pub idx_kv_code: i32,
    pub kv_slot_bytes: usize,
    pub idx_block_bytes: usize,
    pub dn_state_is_f16: bool,
    pub dn_state_layer_bytes: usize,
    pub n_past: usize,
    prefill_cap: usize,

    // Per-slot strides in multi-slot recurrent pool (`max_slots` = 1 in linear, <= 8 in paged)
    dn_state_slot_stride_bytes: usize,
    dn_conv_slot_stride_floats: usize,
    ple_conv_slot_stride_floats: usize,
    qsa_idx_tail_slot_stride_floats: usize,

    // Architecture dims cached from FlashNextSpec
    embd: usize,
    hc_count: usize,
    hc_dim: usize,
    hc_low_rank: usize,
    n_dn_layers: usize,
    n_qsa_layers: usize,
    dn_conv_dim: usize,
    dn_val_dim: usize,
    dn_v_heads: usize,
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
    ple_total_dim: usize,
    ple_conv_hist_len: usize,
    ple_ngram_size: usize,
    ple_conv_kernel: usize,

    // Double-buffered pinned H2D staging (zero overwrite race!)
    pinned_embd: [PinnedBuf<f32>; 2],
    pinned_ple: [PinnedBuf<f32>; 2],
    pinned_step_pos: [PinnedBuf<i32>; 2],
    d_step_pos: DeviceBuf<i32>,
    ev_h2d: [HipEvent; 2],
    h2d_recorded: [bool; 2],
    h2d_slot: usize,

    // Pinned D2H buffers for argmax / logits
    pinned_argmax_id: PinnedBuf<u32>,
    pinned_argmax_val: PinnedBuf<f32>,
    pinned_logits: PinnedBuf<f32>,

    // Persistent QSA KV & Pooled Indexer Caches (12 layers)
    qsa_k_cache: DeviceBuf<u8>,
    qsa_v_cache: DeviceBuf<u8>,
    qsa_idx_k_cache: DeviceBuf<u8>,
    qsa_idx_tail: DeviceBuf<f32>,

    // Persistent Recurrent State (36L DeltaNet + Layer-1 PLE)
    dn_states: DeviceBuf<u8>,
    dn_conv_hist: DeviceBuf<f32>,
    ple_conv_hist: DeviceBuf<f32>,
    ple_prev_tokens: Vec<u32>,
    ple_prev_tokens_pool: Vec<Vec<u32>>,

    // Paged & Batched B<=8 metadata buffers (0-sized in single-seq linear mode)
    pinned_batch_pos: PinnedBuf<i32>,
    pinned_batch_slot_ids: PinnedBuf<i32>,
    pinned_batch_block_tables: PinnedBuf<i32>,
    d_batch_pos: DeviceBuf<i32>,
    d_batch_slot_ids: DeviceBuf<i32>,
    d_batch_block_tables: DeviceBuf<i32>,
    batch_bt_shadow: Vec<Vec<u32>>,
    // HIP-Graph-safe GPU Top-256 sampler buffers (B = 1..8)
    pinned_sample_params: PinnedBuf<f32>,
    pinned_sample_out: PinnedBuf<u32>,
    d_sample_params: DeviceBuf<f32>,
    d_sample_part_max: DeviceBuf<f32>,
    d_sample_part_argmax: DeviceBuf<u32>,
    d_sample_out: DeviceBuf<u32>,
    // Pre-allocated pinned DMA buffer for compact slot checkpoints (0-sized in CLI mode)
    pinned_ckpt_buf: PinnedBuf<u8>,

    // Rollback-safe verify staging buffers (for M = 1..=8 linear-chain commit)
    dn_qkv_verify: DeviceBuf<f32>,
    dn_conv_out_verify: DeviceBuf<f32>,
    dn_alpha_verify: DeviceBuf<f32>,
    dn_beta_verify: DeviceBuf<f32>,
    ple_norm_verify: DeviceBuf<f32>,
    qsa_idx_raw_verify: DeviceBuf<f32>,
    dn_ssm_dt_ptrs: DeviceBuf<usize>,
    dn_ssm_a_ptrs: DeviceBuf<usize>,

    // Shared layer activations & workspaces (sized for MAX_PREFILL_CHUNK)
    d_embd: DeviceBuf<f32>,
    d_ple_emb: DeviceBuf<f32>,
    d_res_hc: DeviceBuf<f32>,
    d_mixed: DeviceBuf<f32>,
    d_inject_w: DeviceBuf<f32>,
    d_block_out: DeviceBuf<f32>,
    d_hc_ws: DeviceBuf<u8>,
    d_ple_ws: DeviceBuf<u8>,

    // DeltaNet scratch
    d_dn_qkv: DeviceBuf<f32>,
    d_dn_conv_out: DeviceBuf<f32>,
    d_dn_z: DeviceBuf<f32>,
    d_dn_alpha: DeviceBuf<f32>,
    d_dn_beta: DeviceBuf<f32>,
    d_dn_core_out: DeviceBuf<f32>,

    // QSA scratch
    d_qsa_q_full: DeviceBuf<f32>,
    d_qsa_k: DeviceBuf<f32>,
    d_qsa_v: DeviceBuf<f32>,
    d_qsa_q_rot: DeviceBuf<f32>,
    d_qsa_q_proj: DeviceBuf<f32>, // TurboQuant4 QJL S@R(Q) projection (empty when not turbo4)
    d_tq_params: DeviceBuf<f32>,  // TurboQuant4 66,094-float table (empty when not turbo4)
    d_qsa_gate: DeviceBuf<f32>,
    d_qsa_attn_out: DeviceBuf<f32>,
    d_qsa_idx_q: DeviceBuf<f32>,
    d_qsa_idx_k_raw: DeviceBuf<f32>,
    d_qsa_idx_q_rot: DeviceBuf<f32>,
    d_qsa_sel_blocks: DeviceBuf<i32>,
    d_qsa_n_sel: DeviceBuf<i32>,
    d_qsa_idx_ws: DeviceBuf<u8>,
    d_qsa_attn_ws: DeviceBuf<u8>,

    // MoE + static shared-expert schedule scratch
    d_moe_expert_ids: DeviceBuf<i32>,
    d_moe_expert_weights: DeviceBuf<f32>,
    d_moe_unique_experts: DeviceBuf<i32>,
    d_moe_offsets: DeviceBuf<i32>,
    d_moe_pair_tokens: DeviceBuf<i32>,
    d_moe_pair_slots: DeviceBuf<i32>,
    d_moe_n_unique: DeviceBuf<i32>,
    d_moe_router_ws: DeviceBuf<u8>,
    d_moe_h: DeviceBuf<f32>,
    d_moe_down_ws: DeviceBuf<u8>,

    d_shexp_unique: DeviceBuf<i32>,
    d_shexp_offsets_table: DeviceBuf<i32>,
    d_shexp_pair_tokens: DeviceBuf<i32>,
    d_shexp_pair_slots: DeviceBuf<i32>,
    d_shexp_n_unique: DeviceBuf<i32>,
    d_shexp_h: DeviceBuf<f32>,
    d_shexp_out: DeviceBuf<f32>,

    // DFlash2 target feature capture (`[slot, M, embd]`)
    d_captured_features: DeviceBuf<f32>,

    // LM head & argmax
    d_final_embd: DeviceBuf<f32>,
    d_logits: DeviceBuf<f32>,
    d_argmax_id: DeviceBuf<u32>,
    d_argmax_val: DeviceBuf<f32>,
    d_lm_ws: DeviceBuf<u8>,

    // Shared Q8_1 activation buffers for M = 1..=8 sudot4 reuse & Phase 3 fused MoE/shexp pipelines
    d_x_q8_1: DeviceBuf<u8>,
    d_moe_h_q8_1: DeviceBuf<u8>,
    d_shexp_h_q8_1: DeviceBuf<u8>,
    use_q8_1_decode: bool,
    use_std_q8_1_m1: bool,
    use_gguf_moe_h_q8: bool,
    use_moe_atomic_down: bool,
    use_hip_graph: bool,

    // Optional hardware-event stage profiler (`ABYSS_FLASH_PROFILE=1`)
    pub profiler: FlashNextStageProfiler,

    // Host scratch for PLE row IDs (avoids allocation in decode hot loop)
    host_ple_row_ids: Vec<u32>,
}

impl FlashNextTargetExecutor {
    pub fn new(
        weights: &FlashNextWeights,
        ctx_size: usize,
        kv_type: KvCacheType,
        dn_state_is_f16: bool,
        stream: &HipStream,
    ) -> Result<Self, String> {
        Self::new_internal(weights, ctx_size, kv_type, dn_state_is_f16, 1, None, stream)
    }

    /// Allocates `FlashNextTargetExecutor` with an `max_slots`-slot active GPU recurrent pool
    /// (`36L DeltaNet + Layer-1 PLE + 12L QSA tail`) and a unified `num_kv_pages × 64`-token
    /// Paged QSA KV + 16-block/page Pooled Lightning Indexer pool.
    pub fn new_paged_pool(
        weights: &FlashNextWeights,
        ctx_size: usize,
        kv_type: KvCacheType,
        dn_state_is_f16: bool,
        max_slots: usize,
        num_kv_pages: usize,
        stream: &HipStream,
    ) -> Result<Self, String> {
        let slots = max_slots.clamp(1, MAX_VERIFY_M);
        let pages = num_kv_pages.max(ctx_size.div_ceil(KV_PAGE_SIZE));
        Self::new_internal(
            weights,
            ctx_size,
            kv_type,
            dn_state_is_f16,
            slots,
            Some(pages),
            stream,
        )
    }

    /// Computes how many `64`-token physical QSA KV + 16-block Pooled Indexer pages fit inside
    /// `kv_pool_gb` GiB (guaranteed `>= ceil(ctx_size / 64)` pages).
    pub fn pages_for_kv_pool_gb(
        spec: &crate::flash_next_engine::FlashNextSpec,
        kv_type: KvCacheType,
        kv_pool_gb: f64,
        ctx_size: usize,
    ) -> Result<usize, String> {
        let plan = FlashNextMemoryPlan::compute(spec, ctx_size.min(4096), kv_type, true)?;
        let n_qsa = spec.n_qsa_layers();
        let blocks_per_page = KV_PAGE_SIZE / 4;
        let bytes_per_page =
            n_qsa * (2 * KV_PAGE_SIZE * plan.kv_slot_bytes + blocks_per_page * plan.idx_block_bytes);
        if bytes_per_page == 0 {
            return Err("Invalid FlashNext page byte size (0)".to_string());
        }
        let target_bytes = (kv_pool_gb.max(1.0) * (1024.0 * 1024.0 * 1024.0)) as usize;
        let min_pages = ctx_size.div_ceil(KV_PAGE_SIZE);
        Ok((target_bytes / bytes_per_page).max(min_pages))
    }

    fn new_internal(
        weights: &FlashNextWeights,
        ctx_size: usize,
        kv_type: KvCacheType,
        dn_state_is_f16: bool,
        max_slots: usize,
        paged_kv_pages: Option<usize>,
        stream: &HipStream,
    ) -> Result<Self, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (
                weights,
                ctx_size,
                kv_type,
                dn_state_is_f16,
                max_slots,
                paged_kv_pages,
                stream,
            );
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let spec = &weights.spec;
            let kv_code = kv_type_to_qwen4_code(kv_type)?;
            let idx_kv_code = idx_kv_code_for(kv_type);
            let kv_slot_bytes = if kv_type == KvCacheType::TurboQuant4 {
                unsafe { qwen4_turbo4_kv_slot_bytes() }
            } else {
                unsafe { qwen4_qsa_kv_slot_bytes(kv_code) }
            };
            let idx_block_bytes = unsafe { qwen4_qsa_idx_block_bytes(idx_kv_code) };
            if kv_slot_bytes == 0 || idx_block_bytes == 0 {
                return Err(format!("Unsupported QSA KV cache type {:?}", kv_type));
            }

            let state_f16_flag = if dn_state_is_f16 {
                QWEN4_DN_STATE_F16
            } else {
                QWEN4_DN_STATE_F32
            };
            let dn_state_layer_bytes = unsafe { qwen4_deltanet_state_bytes(state_f16_flag) };

            let is_paged_pool = paged_kv_pages.is_some();
            let num_kv_pages = paged_kv_pages.unwrap_or(0);
            let max_slots = max_slots.clamp(1, MAX_VERIFY_M);
            let max_pages_per_seq = if is_paged_pool {
                (ctx_size + MAX_VERIFY_M + 16).div_ceil(KV_PAGE_SIZE)
            } else {
                0
            };
            let max_kv_slots = if is_paged_pool {
                num_kv_pages
                    .checked_mul(KV_PAGE_SIZE)
                    .ok_or_else(|| "paged max_kv_slots overflow".to_string())?
            } else {
                ctx_size + MAX_VERIFY_M + 16
            };
            let max_seq_idx_blocks = (ctx_size + MAX_VERIFY_M + 16 + 3) / 4 + 2;
            let max_idx_blocks = if is_paged_pool {
                num_kv_pages
                    .checked_mul(KV_PAGE_SIZE / 4)
                    .ok_or_else(|| "paged max_idx_blocks overflow".to_string())?
            } else {
                max_seq_idx_blocks
            };
            let n_dn_layers = spec.n_recurrent_layers();
            let n_qsa_layers = spec.n_qsa_layers();
            let embd = spec.embd;
            let hc_count = spec.hc_count;
            let hc_dim = spec.hc_dim();
            let hc_low_rank = spec.hc_low_rank;
            let dn_conv_dim = spec.dn_conv_dim();
            let dn_val_dim = spec.dn_val_dim();
            let dn_v_heads = spec.dn_v_heads;
            let qsa_q_dim = spec.qsa_q_dim();
            let qsa_q_full_dim = spec.qsa_q_full_dim();
            let qsa_kv_dim = spec.qsa_kv_dim();
            let idx_q_dim = spec.idx_q_dim();
            let idx_head_dim = spec.idx_head_dim;
            let idx_top_k_blocks = (spec.idx_top_k / 4).max(1).min(QWEN4_QSA_TOP_K_BLOCKS);
            let n_experts = spec.n_experts;
            let n_experts_used = spec.n_experts_used;
            let moe_ff = spec.moe_ff;
            let shexp_ff = spec.shexp_ff;
            let vocab = spec.vocab;
            let ple_total_dim = if spec.has_ple() {
                spec.ple_total_dim()
            } else {
                embd
            };
            let ple_conv_hist_len = spec.ple_conv_hist().max(1);

            let dn_state_slot_stride_bytes = n_dn_layers * dn_state_layer_bytes;
            let dn_conv_slot_stride_floats = n_dn_layers * 3 * dn_conv_dim;
            let ple_conv_slot_stride_floats = ple_conv_hist_len * hc_dim;
            let qsa_idx_tail_slot_stride_floats = n_qsa_layers * 3 * idx_head_dim;

            // Collect per-DeltaNet-layer device pointers for batched commit kernel.
            let mut dt_ptrs_host = Vec::with_capacity(n_dn_layers);
            let mut a_ptrs_host = Vec::with_capacity(n_dn_layers);
            for layer in &weights.layers {
                if let FlashNextAttnKind::DeltaNet(dn) = layer.attn {
                    dt_ptrs_host.push(dn.ssm_dt_bias.dev_ptr as usize);
                    a_ptrs_host.push(dn.ssm_a.dev_ptr as usize);
                }
            }
            let mut dn_ssm_dt_ptrs = DeviceBuf::<usize>::alloc(n_dn_layers)?;
            let mut dn_ssm_a_ptrs = DeviceBuf::<usize>::alloc(n_dn_layers)?;
            dn_ssm_dt_ptrs.copy_from_host_async(&dt_ptrs_host, stream)?;
            dn_ssm_a_ptrs.copy_from_host_async(&a_ptrs_host, stream)?;

            // Size prefill scratch arenas to the active prefill chunk size (>= MAX_VERIFY_M)
            // so default 1024 keeps 250K turbo4 GTT ~3.0 GiB (< 3.5 GiB) while allowing
            // ABYSS_PREFILL_CHUNK=512..2048 tuning without wasting unused scratch!
            let prefill_cap = resolve_prefill_chunk_size().max(MAX_VERIFY_M);

            // Static shared-expert CSR schedule tables (0 H2D per step!).
            let mut d_shexp_unique = DeviceBuf::<i32>::alloc(1)?;
            d_shexp_unique.copy_from_host_async(&[0i32], stream)?;

            let mut offsets_host = Vec::with_capacity((prefill_cap + 1) * 2);
            for m in 0..=prefill_cap {
                offsets_host.push(0i32);
                offsets_host.push(m as i32);
            }
            let mut d_shexp_offsets_table = DeviceBuf::<i32>::alloc(offsets_host.len())?;
            d_shexp_offsets_table.copy_from_host_async(&offsets_host, stream)?;

            let pair_tokens_host: Vec<i32> = (0..prefill_cap as i32).collect();
            let pair_slots_host = vec![0i32; prefill_cap];
            let mut d_shexp_pair_tokens = DeviceBuf::<i32>::alloc(prefill_cap)?;
            let mut d_shexp_pair_slots = DeviceBuf::<i32>::alloc(prefill_cap)?;
            let mut d_shexp_n_unique = DeviceBuf::<i32>::alloc(1)?;
            d_shexp_pair_tokens.copy_from_host_async(&pair_tokens_host, stream)?;
            d_shexp_pair_slots.copy_from_host_async(&pair_slots_host, stream)?;
            d_shexp_n_unique.copy_from_host_async(&[1i32], stream)?;

            // Workspace sizes queried directly from C ABI helpers.
            let hc_ws_bytes = unsafe {
                qwen4_hc_mix_workspace_bytes(
                    prefill_cap as i32,
                    hc_count as i32,
                    embd as i32,
                    hc_low_rank as i32,
                )
            };
            let ple_ws_bytes = unsafe {
                qwen4_ple_workspace_bytes(
                    prefill_cap as i32,
                    hc_count as i32,
                    embd as i32,
                )
            };
            let moe_router_ws_bytes = unsafe {
                qwen4_moe_router_workspace_bytes(prefill_cap as i32, n_experts as i32)
            };
            let moe_down_ws_bytes = unsafe {
                qwen4_moe_down_workspace_bytes(
                    prefill_cap as i32,
                    embd as i32,
                    n_experts_used as i32,
                )
                .max(qwen4_native_moe_down_workspace_bytes(
                    prefill_cap as i32,
                    embd as i32,
                    n_experts_used as i32,
                ))
            };
            let lm_ws_bytes = unsafe {
                qwen4_lm_head_workspace_bytes(MAX_VERIFY_M as i32, vocab as i32)
                    .max(qwen4_native_lm_head_workspace_bytes(
                        MAX_VERIFY_M as i32,
                        vocab as i32,
                    ))
            };
            // Split-K is only used for M <= 8 (for M > 8, n_splits == 1 needs 0 workspace!).
            let qsa_attn_ws_bytes = if kv_type == KvCacheType::TurboQuant4 {
                unsafe { qwen4_turbo4_attn_workspace_bytes(MAX_VERIFY_M as i32) }
            } else {
                unsafe { qwen4_qsa_attn_workspace_bytes(MAX_VERIFY_M as i32) }
            };
            let (d_qsa_q_proj, d_tq_params) = if kv_type == KvCacheType::TurboQuant4 {
                let params = crate::turboquant::parameters();
                let mut tq_buf = DeviceBuf::<f32>::alloc(params.len())?;
                tq_buf.copy_from_host_async(params, stream)?;
                (
                    DeviceBuf::<f32>::alloc(prefill_cap * qsa_q_dim)?,
                    tq_buf,
                )
            } else {
                (DeviceBuf::<f32>::alloc(0)?, DeviceBuf::<f32>::alloc(0)?)
            };
            let init_idx_ws_bytes = if is_paged_pool {
                // Pre-size for full B=MAX_VERIFY_M x max_seq_idx_blocks (~2.0 MiB at 262K ctx!)
                // so B=1..8 batched decode & B=1 HIP Graph NEVER reallocate d_qsa_idx_ws.
                unsafe {
                    qwen4_qsa_indexer_workspace_bytes(
                        MAX_VERIFY_M as i32,
                        max_seq_idx_blocks as i32,
                    )
                }
            } else {
                unsafe {
                    qwen4_qsa_indexer_workspace_bytes(
                        MAX_VERIFY_M as i32,
                        max_seq_idx_blocks.min(2048) as i32,
                    )
                    // Always pre-size M=1 indexer workspace for full ctx_size (<= 256 KiB at 262K!)
                    // so M=1 HIP Graph replay NEVER reallocates or invalidates across 0..262K.
                    .max(qwen4_qsa_indexer_workspace_bytes(
                        1,
                        max_seq_idx_blocks as i32,
                    ))
                }
            };
            let max_q8_1_k = embd.max(dn_val_dim).max(qsa_q_dim).max(shexp_ff);
            let q8_1_buf_bytes = MAX_VERIFY_M * unsafe { qwen4_q8_1_row_bytes(max_q8_1_k as i32) };
            let moe_h_q8_1_bytes = unsafe {
                qwen4_moe_h_q8_1_bytes(
                    MAX_VERIFY_M as i32,
                    moe_ff as i32,
                    n_experts_used as i32,
                )
                .max(qwen4_native_moe_h_q8_1_bytes(
                    MAX_VERIFY_M as i32,
                    moe_ff as i32,
                    n_experts_used as i32,
                ))
            };
            let shexp_h_q8_1_bytes =
                MAX_VERIFY_M * unsafe { qwen4_q8_1_row_bytes(shexp_ff as i32) };
            let use_q8_1_decode = std::env::var("ABYSS_DISABLE_Q8_1")
                .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
                .unwrap_or(true);
            let use_std_q8_1_m1 = std::env::var("ABYSS_STD_Q8_1_M1")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            // For standard K-quant GGUFs (Q4_K/Q5_K gate+up), Phase 3's FP32 half-wave MoE down
            // beats GGUF h_q8_1 by ~4.2 ms/rnd at M=8 and ~1.0 ms/rnd at M=1 with exact FP32 parity.
            // Opt-in via ABYSS_GGUF_MOE_Q8_1=1 for benchmarking block-32 GGUFs.
            let use_gguf_moe_h_q8 = std::env::var("ABYSS_GGUF_MOE_Q8_1")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let use_moe_atomic_down = std::env::var("ABYSS_MOE_ATOMIC")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let use_hip_graph = std::env::var("ABYSS_FLASH_HIP_GRAPH")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true);
            let profile_enabled = std::env::var("ABYSS_FLASH_PROFILE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let profiler = FlashNextStageProfiler::new(profile_enabled)?;

            let qsa_k_bytes = n_qsa_layers
                .checked_mul(max_kv_slots)
                .and_then(|v| v.checked_mul(kv_slot_bytes))
                .ok_or_else(|| "QSA KV cache byte size overflow".to_string())?;
            let qsa_idx_bytes = n_qsa_layers
                .checked_mul(max_idx_blocks)
                .and_then(|v| v.checked_mul(idx_block_bytes))
                .ok_or_else(|| "QSA indexer K cache byte size overflow".to_string())?;
            let qsa_k_cache = DeviceBuf::<u8>::alloc(qsa_k_bytes)?;
            let qsa_v_cache = DeviceBuf::<u8>::alloc(qsa_k_bytes)?;
            let qsa_idx_k_cache = DeviceBuf::<u8>::alloc(qsa_idx_bytes)?;
            let qsa_idx_tail = DeviceBuf::<f32>::alloc_zeroed(
                max_slots * qsa_idx_tail_slot_stride_floats,
                stream,
            )?;

            let dn_states = DeviceBuf::<u8>::alloc_zeroed(
                max_slots * dn_state_slot_stride_bytes,
                stream,
            )?;
            let dn_conv_hist = DeviceBuf::<f32>::alloc_zeroed(
                max_slots * dn_conv_slot_stride_floats,
                stream,
            )?;
            let ple_conv_hist = DeviceBuf::<f32>::alloc_zeroed(
                max_slots * ple_conv_slot_stride_floats,
                stream,
            )?;
            let ple_prev_tokens_pool = (0..max_slots).map(|_| Vec::with_capacity(4)).collect();

            let bt_total = if is_paged_pool {
                MAX_VERIFY_M * max_pages_per_seq
            } else {
                0
            };
            let meta_len = if is_paged_pool { MAX_VERIFY_M } else { 0 };
            let pinned_ckpt_bytes = if is_paged_pool {
                dn_state_slot_stride_bytes
                    + (dn_conv_slot_stride_floats
                        + ple_conv_slot_stride_floats
                        + qsa_idx_tail_slot_stride_floats)
                        * 4
            } else {
                0
            };

            let exec = Self {
                graph_l0: None,
                graph_rest: None,
                batched_graphs_l0: HashMap::new(),
                batched_graphs_rest: HashMap::new(),
                ctx_size,
                max_kv_slots,
                max_idx_blocks,
                max_seq_idx_blocks,
                is_paged_pool,
                max_slots,
                num_kv_pages,
                max_pages_per_seq,
                kv_type,
                kv_code,
                idx_kv_code,
                kv_slot_bytes,
                idx_block_bytes,
                dn_state_is_f16,
                dn_state_layer_bytes,
                n_past: 0,
                prefill_cap,
                dn_state_slot_stride_bytes,
                dn_conv_slot_stride_floats,
                ple_conv_slot_stride_floats,
                qsa_idx_tail_slot_stride_floats,
                embd,
                hc_count,
                hc_dim,
                hc_low_rank,
                n_dn_layers,
                n_qsa_layers,
                dn_conv_dim,
                dn_val_dim,
                dn_v_heads,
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
                ple_total_dim,
                ple_conv_hist_len,
                ple_ngram_size: spec.ple_ngram_size,
                ple_conv_kernel: spec.ple_conv_kernel,
                pinned_embd: [
                    PinnedBuf::alloc(prefill_cap * embd)?,
                    PinnedBuf::alloc(prefill_cap * embd)?,
                ],
                pinned_ple: [
                    PinnedBuf::alloc(prefill_cap * ple_total_dim)?,
                    PinnedBuf::alloc(prefill_cap * ple_total_dim)?,
                ],
                pinned_step_pos: [PinnedBuf::alloc(1)?, PinnedBuf::alloc(1)?],
                d_step_pos: DeviceBuf::alloc_zeroed(1, stream)?,
                ev_h2d: [HipEvent::new()?, HipEvent::new()?],
                h2d_recorded: [false, false],
                h2d_slot: 0,
                pinned_argmax_id: PinnedBuf::alloc(MAX_VERIFY_M)?,
                pinned_argmax_val: PinnedBuf::alloc(MAX_VERIFY_M)?,
                pinned_logits: PinnedBuf::alloc(MAX_VERIFY_M * vocab)?,
                qsa_k_cache,
                qsa_v_cache,
                qsa_idx_k_cache,
                qsa_idx_tail,
                dn_states,
                dn_conv_hist,
                ple_conv_hist,
                ple_prev_tokens: Vec::with_capacity(4),
                ple_prev_tokens_pool,
                pinned_batch_pos: PinnedBuf::alloc(meta_len)?,
                pinned_batch_slot_ids: PinnedBuf::alloc(meta_len)?,
                pinned_batch_block_tables: PinnedBuf::alloc(bt_total)?,
                d_batch_pos: DeviceBuf::alloc_zeroed(meta_len, stream)?,
                d_batch_slot_ids: DeviceBuf::alloc_zeroed(meta_len, stream)?,
                d_batch_block_tables: DeviceBuf::alloc_zeroed(bt_total, stream)?,
                batch_bt_shadow: (0..MAX_VERIFY_M).map(|_| Vec::new()).collect(),
                pinned_sample_params: PinnedBuf::alloc(MAX_VERIFY_M * 2)?,
                pinned_sample_out: PinnedBuf::alloc(MAX_VERIFY_M * GPU_TOP256_ROW_WORDS)?,
                d_sample_params: DeviceBuf::alloc_zeroed(MAX_VERIFY_M * 2, stream)?,
                d_sample_part_max: DeviceBuf::alloc_zeroed(
                    MAX_VERIFY_M * GPU_TOP256_SPLITS,
                    stream,
                )?,
                d_sample_part_argmax: DeviceBuf::alloc_zeroed(
                    MAX_VERIFY_M * GPU_TOP256_SPLITS,
                    stream,
                )?,
                d_sample_out: DeviceBuf::alloc_zeroed(
                    MAX_VERIFY_M * GPU_TOP256_ROW_WORDS,
                    stream,
                )?,
                pinned_ckpt_buf: PinnedBuf::alloc(pinned_ckpt_bytes)?,
                dn_qkv_verify: DeviceBuf::alloc(n_dn_layers * MAX_VERIFY_M * dn_conv_dim)?,
                dn_conv_out_verify: DeviceBuf::alloc(n_dn_layers * MAX_VERIFY_M * dn_conv_dim)?,
                dn_alpha_verify: DeviceBuf::alloc(n_dn_layers * MAX_VERIFY_M * dn_v_heads)?,
                dn_beta_verify: DeviceBuf::alloc(n_dn_layers * MAX_VERIFY_M * dn_v_heads)?,
                ple_norm_verify: DeviceBuf::alloc(MAX_VERIFY_M * hc_dim)?,
                qsa_idx_raw_verify: DeviceBuf::alloc(n_qsa_layers * MAX_VERIFY_M * idx_head_dim)?,
                dn_ssm_dt_ptrs,
                dn_ssm_a_ptrs,
                d_embd: DeviceBuf::alloc(prefill_cap * embd)?,
                d_ple_emb: DeviceBuf::alloc(prefill_cap * ple_total_dim)?,
                d_res_hc: DeviceBuf::alloc(prefill_cap * hc_dim)?,
                d_mixed: DeviceBuf::alloc(prefill_cap * embd)?,
                d_inject_w: DeviceBuf::alloc(prefill_cap * hc_count)?,
                d_block_out: DeviceBuf::alloc(prefill_cap * embd)?,
                d_hc_ws: DeviceBuf::alloc(hc_ws_bytes)?,
                d_ple_ws: DeviceBuf::alloc(ple_ws_bytes)?,
                d_dn_qkv: DeviceBuf::alloc(prefill_cap * dn_conv_dim)?,
                d_dn_conv_out: DeviceBuf::alloc(prefill_cap * dn_conv_dim)?,
                d_dn_z: DeviceBuf::alloc(prefill_cap * dn_val_dim)?,
                d_dn_alpha: DeviceBuf::alloc(prefill_cap * dn_v_heads)?,
                d_dn_beta: DeviceBuf::alloc(prefill_cap * dn_v_heads)?,
                d_dn_core_out: DeviceBuf::alloc(prefill_cap * dn_val_dim)?,
                d_qsa_q_full: DeviceBuf::alloc(prefill_cap * qsa_q_full_dim)?,
                d_qsa_k: DeviceBuf::alloc(prefill_cap * qsa_kv_dim)?,
                d_qsa_v: DeviceBuf::alloc(prefill_cap * qsa_kv_dim)?,
                d_qsa_q_rot: DeviceBuf::alloc(prefill_cap * qsa_q_dim)?,
                d_qsa_q_proj,
                d_tq_params,
                d_qsa_gate: DeviceBuf::alloc(prefill_cap * qsa_q_dim)?,
                d_qsa_attn_out: DeviceBuf::alloc(prefill_cap * qsa_q_dim)?,
                d_qsa_idx_q: DeviceBuf::alloc(prefill_cap * idx_q_dim)?,
                d_qsa_idx_k_raw: DeviceBuf::alloc(prefill_cap * idx_head_dim)?,
                d_qsa_idx_q_rot: DeviceBuf::alloc(prefill_cap * idx_q_dim)?,
                d_qsa_sel_blocks: DeviceBuf::alloc(prefill_cap * idx_top_k_blocks)?,
                d_qsa_n_sel: DeviceBuf::alloc(prefill_cap)?,
                d_qsa_idx_ws: DeviceBuf::alloc(init_idx_ws_bytes)?,
                d_qsa_attn_ws: DeviceBuf::alloc(qsa_attn_ws_bytes)?,
                d_moe_expert_ids: DeviceBuf::alloc(prefill_cap * n_experts_used)?,
                d_moe_expert_weights: DeviceBuf::alloc(prefill_cap * n_experts_used)?,
                d_moe_unique_experts: DeviceBuf::alloc(n_experts)?,
                d_moe_offsets: DeviceBuf::alloc(n_experts + 1)?,
                d_moe_pair_tokens: DeviceBuf::alloc(prefill_cap * n_experts_used)?,
                d_moe_pair_slots: DeviceBuf::alloc(prefill_cap * n_experts_used)?,
                d_moe_n_unique: DeviceBuf::alloc(1)?,
                d_moe_router_ws: DeviceBuf::alloc(moe_router_ws_bytes)?,
                d_moe_h: DeviceBuf::alloc(prefill_cap * n_experts_used * moe_ff)?,
                d_moe_down_ws: DeviceBuf::alloc(moe_down_ws_bytes)?,
                d_shexp_unique,
                d_shexp_offsets_table,
                d_shexp_pair_tokens,
                d_shexp_pair_slots,
                d_shexp_n_unique,
                d_shexp_h: DeviceBuf::alloc(prefill_cap * shexp_ff)?,
                d_shexp_out: DeviceBuf::alloc(prefill_cap * embd)?,
                d_captured_features: DeviceBuf::alloc(
                    prefill_cap * MAX_EXTRACT_SLOTS * embd,
                )?,
                d_final_embd: DeviceBuf::alloc(MAX_VERIFY_M * embd)?,
                d_logits: DeviceBuf::alloc(MAX_VERIFY_M * vocab)?,
                d_argmax_id: DeviceBuf::alloc(MAX_VERIFY_M)?,
                d_argmax_val: DeviceBuf::alloc(MAX_VERIFY_M)?,
                d_lm_ws: DeviceBuf::alloc(lm_ws_bytes)?,
                d_x_q8_1: DeviceBuf::alloc(q8_1_buf_bytes)?,
                d_moe_h_q8_1: DeviceBuf::alloc(moe_h_q8_1_bytes)?,
                d_shexp_h_q8_1: DeviceBuf::alloc(shexp_h_q8_1_bytes)?,
                use_q8_1_decode,
                use_std_q8_1_m1,
                use_gguf_moe_h_q8,
                use_moe_atomic_down,
                use_hip_graph,
                profiler,
                host_ple_row_ids: vec![0u32; prefill_cap * spec.ple_n_heads().max(1)],
            };
            stream.sync()?;
            Ok(exec)
        }
    }

    #[inline]
    pub fn hip_graph_enabled(&self) -> bool {
        self.use_hip_graph
    }

    #[inline]
    pub fn max_paged_prefill_chunk(&self) -> usize {
        self.prefill_cap
    }

    pub fn gpu_alloc_bytes(&self) -> usize {
        self.qsa_k_cache.byte_len()
            + self.qsa_v_cache.byte_len()
            + self.qsa_idx_k_cache.byte_len()
            + self.qsa_idx_tail.byte_len()
            + self.dn_states.byte_len()
            + self.dn_conv_hist.byte_len()
            + self.ple_conv_hist.byte_len()
            + self.d_batch_pos.byte_len()
            + self.d_batch_slot_ids.byte_len()
            + self.d_batch_block_tables.byte_len()
            + self.d_res_hc.byte_len()
            + self.d_hc_ws.byte_len()
            + self.d_ple_ws.byte_len()
            + self.d_moe_h.byte_len()
            + self.d_moe_down_ws.byte_len()
            + self.d_qsa_idx_ws.byte_len()
            + self.d_qsa_attn_ws.byte_len()
            + self.d_qsa_q_proj.byte_len()
            + self.d_tq_params.byte_len()
            + self.d_captured_features.byte_len()
            + self.d_logits.byte_len()
    }

    /// Destroys any captured HIP Graph executables (e.g. before KV reallocation or reset).
    pub fn invalidate_decode_graphs(&mut self) {
        self.graph_l0 = None;
        self.graph_rest = None;
        self.batched_graphs_l0.clear();
        self.batched_graphs_rest.clear();
    }

    /// OOM-safe KV cache type switch: frees old KV buffers BEFORE allocating new ones.
    pub fn set_kv_type(&mut self, kv_type: KvCacheType, stream: &HipStream) -> Result<(), String> {
        if self.is_paged_pool {
            return Err("Cannot switch KV cache type dynamically while paged pool is active".to_string());
        }
        let kv_code = kv_type_to_qwen4_code(kv_type)?;
        let idx_kv_code = idx_kv_code_for(kv_type);
        if kv_type == self.kv_type {
            return self.reset(stream);
        }
        stream.sync()?;
        self.invalidate_decode_graphs();
        #[cfg(abyss_rocm)]
        {
            let kv_slot_bytes = if kv_type == KvCacheType::TurboQuant4 {
                unsafe { qwen4_turbo4_kv_slot_bytes() }
            } else {
                unsafe { qwen4_qsa_kv_slot_bytes(kv_code) }
            };
            let idx_block_bytes = unsafe { qwen4_qsa_idx_block_bytes(idx_kv_code) };
            let qsa_attn_ws_bytes = if kv_type == KvCacheType::TurboQuant4 {
                unsafe { qwen4_turbo4_attn_workspace_bytes(MAX_VERIFY_M as i32) }
            } else {
                unsafe { qwen4_qsa_attn_workspace_bytes(MAX_VERIFY_M as i32) }
            };
            // Drop old buffers first to avoid transient 2x KV peak on unified memory.
            self.qsa_k_cache = DeviceBuf::alloc(0)?;
            self.qsa_v_cache = DeviceBuf::alloc(0)?;
            self.qsa_idx_k_cache = DeviceBuf::alloc(0)?;
            self.d_qsa_q_proj = DeviceBuf::alloc(0)?;
            self.d_qsa_attn_ws = DeviceBuf::alloc(0)?;

            self.qsa_k_cache =
                DeviceBuf::alloc(self.n_qsa_layers * self.max_kv_slots * kv_slot_bytes)?;
            self.qsa_v_cache =
                DeviceBuf::alloc(self.n_qsa_layers * self.max_kv_slots * kv_slot_bytes)?;
            self.qsa_idx_k_cache =
                DeviceBuf::alloc(self.n_qsa_layers * self.max_idx_blocks * idx_block_bytes)?;
            self.d_qsa_attn_ws = DeviceBuf::alloc(qsa_attn_ws_bytes)?;
            if kv_type == KvCacheType::TurboQuant4 {
                if self.d_tq_params.len() == 0 {
                    let params = crate::turboquant::parameters();
                    let mut tq_buf = DeviceBuf::<f32>::alloc(params.len())?;
                    tq_buf.copy_from_host_async(params, stream)?;
                    self.d_tq_params = tq_buf;
                }
                self.d_qsa_q_proj = DeviceBuf::alloc(self.prefill_cap * self.qsa_q_dim)?;
            } else {
                self.d_tq_params = DeviceBuf::alloc(0)?;
            }
            self.kv_type = kv_type;
            self.kv_code = kv_code;
            self.idx_kv_code = idx_kv_code;
            self.kv_slot_bytes = kv_slot_bytes;
            self.idx_block_bytes = idx_block_bytes;
            self.reset(stream)
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (kv_code, idx_kv_code);
            Err("ROCm support not compiled in".to_string())
        }
    }

    /// Resets all recurrent state (DeltaNet S + conv_hist, PLE conv_hist + prev tokens, QSA tail).
    pub fn reset(&mut self, stream: &HipStream) -> Result<(), String> {
        self.invalidate_decode_graphs();
        self.dn_states.zero_async(stream)?;
        self.dn_conv_hist.zero_async(stream)?;
        self.ple_conv_hist.zero_async(stream)?;
        self.qsa_idx_tail.zero_async(stream)?;
        self.ple_prev_tokens.clear();
        for v in &mut self.ple_prev_tokens_pool {
            v.clear();
        }
        for row in &mut self.batch_bt_shadow {
            row.clear();
        }
        self.n_past = 0;
        Ok(())
    }

    /// Resets recurrent state for a single active pool slot (`0..max_slots`) without touching
    /// any other concurrent sequence or invalidating replayable HIP Graphs.
    pub fn reset_slot(&mut self, slot_id: usize, stream: &HipStream) -> Result<(), String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "FlashNext reset_slot: slot_id {} >= max_slots {}",
                slot_id, self.max_slots
            ));
        }
        self.dn_states.zero_range_async(
            slot_id * self.dn_state_slot_stride_bytes,
            self.dn_state_slot_stride_bytes,
            stream,
        )?;
        self.dn_conv_hist.zero_range_async(
            slot_id * self.dn_conv_slot_stride_floats,
            self.dn_conv_slot_stride_floats,
            stream,
        )?;
        self.ple_conv_hist.zero_range_async(
            slot_id * self.ple_conv_slot_stride_floats,
            self.ple_conv_slot_stride_floats,
            stream,
        )?;
        self.qsa_idx_tail.zero_range_async(
            slot_id * self.qsa_idx_tail_slot_stride_floats,
            self.qsa_idx_tail_slot_stride_floats,
            stream,
        )?;
        self.ple_prev_tokens_pool[slot_id].clear();
        Ok(())
    }

    #[inline]
    pub fn recurrent_snapshot_bytes(&self) -> usize {
        self.dn_state_slot_stride_bytes
            + self.dn_conv_slot_stride_floats * 4
            + self.ple_conv_slot_stride_floats * 4
            + self.qsa_idx_tail_slot_stride_floats * 4
            + 32
    }

    /// Serializes a single active slot's recurrent state (`36L DeltaNet S + conv + Layer-1 PLE +
    /// 12L QSA tail + PLE prev tokens`, ~58.6 MiB w/ FP16 S, ~112.6 MiB w/ FP32 S) via pre-allocated
    /// `pinned_ckpt_buf` DMA for zero bounce-buffer stalls!
    pub fn snapshot_slot_compact(
        &mut self,
        slot_id: usize,
        pos_tokens: usize,
        stream: &HipStream,
    ) -> Result<Vec<u8>, String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "FlashNext snapshot_slot_compact: slot_id {} >= max_slots {}",
                slot_id, self.max_slots
            ));
        }
        let ple_prev_len = self.ple_prev_tokens_pool[slot_id].len();
        let dn_bytes = self.dn_state_slot_stride_bytes;
        let dn_conv_n = self.dn_conv_slot_stride_floats;
        let ple_conv_n = self.ple_conv_slot_stride_floats;
        let idx_tail_n = self.qsa_idx_tail_slot_stride_floats;
        let dn_conv_bytes = dn_conv_n * 4;
        let ple_conv_bytes = ple_conv_n * 4;
        let idx_tail_bytes = idx_tail_n * 4;
        let payload_bytes = dn_bytes + dn_conv_bytes + ple_conv_bytes + idx_tail_bytes;

        let total_bytes = 24 + ple_prev_len * 4 + payload_bytes;
        let mut out = Vec::<u8>::with_capacity(total_bytes);
        out.extend_from_slice(FLASH_NEXT_SLOT_CKPT_MAGIC);
        out.extend_from_slice(&(pos_tokens as u64).to_le_bytes());
        out.extend_from_slice(&(if self.dn_state_is_f16 { 1u32 } else { 0u32 }).to_le_bytes());
        out.extend_from_slice(&(ple_prev_len as u32).to_le_bytes());
        for &tok in &self.ple_prev_tokens_pool[slot_id] {
            out.extend_from_slice(&tok.to_le_bytes());
        }

        #[cfg(abyss_rocm)]
        {
            if self.pinned_ckpt_buf.as_slice().len() < payload_bytes {
                self.pinned_ckpt_buf = PinnedBuf::alloc(payload_bytes)?;
            }
            let pinned_all = &mut self.pinned_ckpt_buf.as_mut_slice()[..payload_bytes];
            let (dn_buf, rest) = pinned_all.split_at_mut(dn_bytes);
            let (dn_conv_b, rest) = rest.split_at_mut(dn_conv_bytes);
            let (ple_conv_b, idx_tail_b) = rest.split_at_mut(ple_conv_bytes);
            let dn_conv = unsafe {
                std::slice::from_raw_parts_mut(dn_conv_b.as_mut_ptr() as *mut f32, dn_conv_n)
            };
            let ple_conv = unsafe {
                std::slice::from_raw_parts_mut(ple_conv_b.as_mut_ptr() as *mut f32, ple_conv_n)
            };
            let idx_tail = unsafe {
                std::slice::from_raw_parts_mut(idx_tail_b.as_mut_ptr() as *mut f32, idx_tail_n)
            };

            self.dn_states
                .copy_to_host_async_at(slot_id * dn_bytes, dn_buf, stream)?;
            self.dn_conv_hist
                .copy_to_host_async_at(slot_id * dn_conv_n, dn_conv, stream)?;
            self.ple_conv_hist
                .copy_to_host_async_at(slot_id * ple_conv_n, ple_conv, stream)?;
            self.qsa_idx_tail
                .copy_to_host_async_at(slot_id * idx_tail_n, idx_tail, stream)?;
            stream.sync()?;

            out.extend_from_slice(&self.pinned_ckpt_buf.as_slice()[..payload_bytes]);
            Ok(out)
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = stream;
            out.resize(total_bytes, 0);
            Ok(out)
        }
    }

    /// Restores a compact slot recurrent checkpoint created by `snapshot_slot_compact` via pinned DMA.
    pub fn restore_slot_compact(
        &mut self,
        slot_id: usize,
        data: &[u8],
        stream: &HipStream,
    ) -> Result<usize, String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "FlashNext restore_slot_compact: slot_id {} >= max_slots {}",
                slot_id, self.max_slots
            ));
        }
        if data.len() < 24 || &data[0..8] != FLASH_NEXT_SLOT_CKPT_MAGIC {
            return Err("FlashNext restore_slot_compact: invalid checkpoint magic".to_string());
        }
        let pos_tokens = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let f16_flag = u32::from_le_bytes(data[16..20].try_into().unwrap()) != 0;
        if f16_flag != self.dn_state_is_f16 {
            return Err("FlashNext restore_slot_compact: DeltaNet S precision mismatch".to_string());
        }
        let ple_prev_len = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
        let dn_bytes = self.dn_state_slot_stride_bytes;
        let dn_conv_n = self.dn_conv_slot_stride_floats;
        let ple_conv_n = self.ple_conv_slot_stride_floats;
        let idx_tail_n = self.qsa_idx_tail_slot_stride_floats;
        let dn_conv_bytes = dn_conv_n * 4;
        let ple_conv_bytes = ple_conv_n * 4;
        let idx_tail_bytes = idx_tail_n * 4;
        let payload_bytes = dn_bytes + dn_conv_bytes + ple_conv_bytes + idx_tail_bytes;
        let expected = 24 + ple_prev_len * 4 + payload_bytes;
        if data.len() != expected {
            return Err(format!(
                "FlashNext restore_slot_compact: size mismatch (got {}, expected {})",
                data.len(),
                expected
            ));
        }

        let mut cursor = 24usize;
        let mut ple_prev = Vec::with_capacity(ple_prev_len);
        for _ in 0..ple_prev_len {
            ple_prev.push(u32::from_le_bytes(
                data[cursor..cursor + 4].try_into().unwrap(),
            ));
            cursor += 4;
        }

        #[cfg(abyss_rocm)]
        {
            if self.pinned_ckpt_buf.as_slice().len() < payload_bytes {
                self.pinned_ckpt_buf = PinnedBuf::alloc(payload_bytes)?;
            }
            self.pinned_ckpt_buf.as_mut_slice()[..payload_bytes]
                .copy_from_slice(&data[cursor..cursor + payload_bytes]);
            let pinned_all = &self.pinned_ckpt_buf.as_slice()[..payload_bytes];
            let (dn_slice, rest) = pinned_all.split_at(dn_bytes);
            let (dn_conv_b, rest) = rest.split_at(dn_conv_bytes);
            let (ple_conv_b, idx_tail_b) = rest.split_at(ple_conv_bytes);
            let dn_conv = unsafe {
                std::slice::from_raw_parts(dn_conv_b.as_ptr() as *const f32, dn_conv_n)
            };
            let ple_conv = unsafe {
                std::slice::from_raw_parts(ple_conv_b.as_ptr() as *const f32, ple_conv_n)
            };
            let idx_tail = unsafe {
                std::slice::from_raw_parts(idx_tail_b.as_ptr() as *const f32, idx_tail_n)
            };

            self.dn_states
                .copy_from_host_async_at(slot_id * dn_bytes, dn_slice, stream)?;
            self.dn_conv_hist
                .copy_from_host_async_at(slot_id * dn_conv_n, dn_conv, stream)?;
            self.ple_conv_hist
                .copy_from_host_async_at(slot_id * ple_conv_n, ple_conv, stream)?;
            self.qsa_idx_tail
                .copy_from_host_async_at(slot_id * idx_tail_n, idx_tail, stream)?;
            self.ple_prev_tokens_pool[slot_id] = ple_prev;
            stream.sync()?;
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = stream;
            self.ple_prev_tokens_pool[slot_id] = ple_prev;
        }
        Ok(pos_tokens)
    }

    /// Snapshots all recurrent + partial-block state into host RAM for multi-turn prefix cache.
    pub fn snapshot_recurrent(
        &self,
        stream: &HipStream,
    ) -> Result<FlashNextRecurrentSnapshot, String> {
        let mut dn_states = vec![0u8; self.dn_states.len()];
        let mut dn_conv_hist = vec![0.0f32; self.dn_conv_hist.len()];
        let mut ple_conv_hist = vec![0.0f32; self.ple_conv_hist.len()];
        let mut qsa_idx_tail = vec![0.0f32; self.qsa_idx_tail.len()];
        self.dn_states.copy_to_host_async(&mut dn_states, stream)?;
        self.dn_conv_hist
            .copy_to_host_async(&mut dn_conv_hist, stream)?;
        self.ple_conv_hist
            .copy_to_host_async(&mut ple_conv_hist, stream)?;
        self.qsa_idx_tail
            .copy_to_host_async(&mut qsa_idx_tail, stream)?;
        stream.sync()?;
        Ok(FlashNextRecurrentSnapshot {
            n_past: self.n_past,
            dn_state_is_f16: self.dn_state_is_f16,
            dn_states,
            dn_conv_hist,
            ple_conv_hist,
            ple_prev_tokens: self.ple_prev_tokens.clone(),
            qsa_idx_tail,
        })
    }

    /// Restores recurrent + partial-block state from a checkpoint (`n_past` rolls back cleanly).
    pub fn restore_recurrent(
        &mut self,
        snap: &FlashNextRecurrentSnapshot,
        stream: &HipStream,
    ) -> Result<(), String> {
        if snap.dn_state_is_f16 != self.dn_state_is_f16 {
            return Err("DeltaNet snapshot precision mismatch".to_string());
        }
        self.dn_states.copy_from_host_async(&snap.dn_states, stream)?;
        self.dn_conv_hist
            .copy_from_host_async(&snap.dn_conv_hist, stream)?;
        self.ple_conv_hist
            .copy_from_host_async(&snap.ple_conv_hist, stream)?;
        self.qsa_idx_tail
            .copy_from_host_async(&snap.qsa_idx_tail, stream)?;
        self.ple_prev_tokens = snap.ple_prev_tokens.clone();
        self.n_past = snap.n_past;
        stream.sync()?;
        Ok(())
    }

    #[inline]
    pub fn captured_features_ptr(&self) -> *const f32 {
        self.d_captured_features.as_ptr()
    }

    /// Returns device pointer to token row `tok_offset` of captured `[M, 5 * embd]` DFlash2 features.
    #[inline]
    pub fn captured_features_offset_ptr(&self, tok_offset: usize) -> *const f32 {
        unsafe {
            self.d_captured_features
                .as_ptr()
                .add(tok_offset * MAX_EXTRACT_SLOTS * self.embd)
        }
    }

    fn update_ple_prev_vec(keep: usize, dst: &mut Vec<u32>, committed_tokens: &[u32]) {
        if keep == 0 || committed_tokens.is_empty() {
            return;
        }
        if committed_tokens.len() >= keep {
            dst.clear();
            dst.extend_from_slice(&committed_tokens[committed_tokens.len() - keep..]);
        } else {
            dst.extend_from_slice(committed_tokens);
            if dst.len() > keep {
                let drop_n = dst.len() - keep;
                dst.drain(..drop_n);
            }
        }
    }

    fn update_ple_prev_tokens(&mut self, committed_tokens: &[u32]) {
        let keep = self.ple_ngram_size.saturating_sub(1);
        Self::update_ple_prev_vec(keep, &mut self.ple_prev_tokens, committed_tokens);
    }

    fn update_ple_prev_tokens_slot(&mut self, slot_id: usize, committed_tokens: &[u32]) {
        let keep = self.ple_ngram_size.saturating_sub(1);
        Self::update_ple_prev_vec(keep, &mut self.ple_prev_tokens_pool[slot_id], committed_tokens);
    }

    /// Uploads one sequence's block table into row `row` of `d_batch_block_tables`.
    /// Uses `batch_bt_shadow[row]` for 0-byte H2D on 63/64 steady-state decode steps and 4-byte
    /// H2D append on page boundaries across ALL `B = 1..=8` rows!
    #[cfg(abyss_rocm)]
    fn upload_block_table_row(
        &mut self,
        row: usize,
        block_table: &[u32],
        synced_already: &mut bool,
        stream: &HipStream,
    ) -> Result<(), String> {
        let len = block_table.len();
        let stride = self.max_pages_per_seq;
        if len > stride {
            return Err(format!(
                "Row {} block table len {} exceeds max_pages_per_seq {}",
                row, len, stride
            ));
        }
        if len == 0 {
            return Ok(());
        }
        if block_table == self.batch_bt_shadow[row].as_slice() {
            return Ok(());
        }
        let base = row * stride;
        let prev_len = self.batch_bt_shadow[row].len();
        if len > prev_len && &block_table[..prev_len] == self.batch_bt_shadow[row].as_slice() {
            let dst =
                &mut self.pinned_batch_block_tables.as_mut_slice()[base + prev_len..base + len];
            for (d, &p) in dst.iter_mut().zip(&block_table[prev_len..len]) {
                *d = p as i32;
            }
            self.d_batch_block_tables.copy_from_host_async_at(
                base + prev_len,
                &self.pinned_batch_block_tables.as_slice()[base + prev_len..base + len],
                stream,
            )?;
            self.batch_bt_shadow[row].extend_from_slice(&block_table[prev_len..len]);
            return Ok(());
        }
        if prev_len > 0 && !*synced_already {
            stream.sync()?;
            *synced_already = true;
        }
        let dst = &mut self.pinned_batch_block_tables.as_mut_slice()[base..base + len];
        for (d, &p) in dst.iter_mut().zip(block_table.iter()) {
            *d = p as i32;
        }
        self.d_batch_block_tables.copy_from_host_async_at(
            base,
            &self.pinned_batch_block_tables.as_slice()[base..base + len],
            stream,
        )?;
        self.batch_bt_shadow[row].clear();
        self.batch_bt_shadow[row].extend_from_slice(block_table);
        Ok(())
    }

    #[cfg(abyss_rocm)]
    fn upload_single_block_table(
        &mut self,
        block_table: &[u32],
        stream: &HipStream,
    ) -> Result<(), String> {
        let mut synced = false;
        self.upload_block_table_row(0, block_table, &mut synced, stream)
    }

    /// Uploads `B <= 8` per-sequence block tables into `[B, max_pages_per_seq]` on GPU using
    /// the 8-row `batch_bt_shadow` (0 B H2D on 63/64 steps, 4 B H2D on page append!).
    #[cfg(abyss_rocm)]
    fn upload_batch_block_tables(
        &mut self,
        items: &[BatchedDecodeItem<'_>],
        stream: &HipStream,
    ) -> Result<(), String> {
        let mut synced = false;
        for (b, item) in items.iter().enumerate() {
            self.upload_block_table_row(b, item.block_table, &mut synced, stream)?;
        }
        Ok(())
    }

    /// Double-buffered pinned CPU token embedding -> async H2D upload (Stage 1: starts Layer 0
    /// immediately!). PLE hash + NVMe gather is deferred until right before Layer 1 so it overlaps
    /// completely with Layer 0 GPU compute!
    fn stage_embed_h2d(
        &mut self,
        weights: &FlashNextWeights,
        tokens: &[u32],
        stream: &HipStream,
    ) -> Result<usize, String> {
        let m = tokens.len();
        let slot = self.h2d_slot;
        if self.h2d_recorded[slot] {
            self.ev_h2d[slot].sync()?;
        }

        let sp = self.profiler.mark_start(stream);
        let embd_elems = m * self.embd;
        weights
            .token_embd
            .embed_tokens_into(tokens, &mut self.pinned_embd[slot].as_mut_slice()[..embd_elems]);
        self.d_embd
            .copy_from_host_async(&self.pinned_embd[slot].as_slice()[..embd_elems], stream)?;
        self.profiler
            .mark_end(ProfileStage::EmbedH2d, sp, stream);

        if weights.ple_table.is_none() {
            self.ev_h2d[slot].record(stream)?;
            self.h2d_recorded[slot] = true;
            self.h2d_slot ^= 1;
        }
        Ok(slot)
    }

    /// Stage 1 for `BatchedPaged` (`B = 1..=8`): uploads token embeddings + `[B]` positions +
    /// `[B]` slot IDs so Layer 0 starts immediately while CPU gathers Layer-1 PLE!
    #[cfg(abyss_rocm)]
    fn stage_batch_embd_and_meta_h2d(
        &mut self,
        weights: &FlashNextWeights,
        tokens: &[u32],
        positions: &[i32],
        slot_ids: &[i32],
        stream: &HipStream,
    ) -> Result<usize, String> {
        let b = tokens.len();
        let h2d_slot = self.stage_embed_h2d(weights, tokens, stream)?;
        self.pinned_batch_pos.as_mut_slice()[..b].copy_from_slice(positions);
        self.pinned_batch_slot_ids.as_mut_slice()[..b].copy_from_slice(slot_ids);
        self.d_batch_pos
            .copy_from_host_async(&self.pinned_batch_pos.as_slice()[..b], stream)?;
        self.d_batch_slot_ids
            .copy_from_host_async(&self.pinned_batch_slot_ids.as_slice()[..b], stream)?;
        Ok(h2d_slot)
    }

    /// Stage 2 (overlapped with Layer 0 GPU work!): NVMe-backed lazy PLE trigram hash + CPU
    /// IQ4_NL row gather (1.44 KiB/tok -> 10 KiB pinned) -> async H2D upload right before Layer 1.
    fn stage_ple_h2d(
        &mut self,
        weights: &FlashNextWeights,
        tokens: &[u32],
        slot: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        self.stage_ple_h2d_for_slot(weights, None, tokens, slot, stream)
    }

    fn stage_ple_h2d_for_slot(
        &mut self,
        weights: &FlashNextWeights,
        pool_slot_id: Option<usize>,
        tokens: &[u32],
        h2d_slot: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if let Some(ref ple_table) = weights.ple_table {
            let m = tokens.len();
            let t_ple = if self.profiler.enabled && self.profiler.active_round {
                Some(Instant::now())
            } else {
                None
            };
            let n_rows = m * ple_table.n_heads;
            if self.host_ple_row_ids.len() < n_rows {
                self.host_ple_row_ids.resize(n_rows, 0);
            }
            let prev_slice: &[u32] = match pool_slot_id {
                Some(sid) => &self.ple_prev_tokens_pool[sid],
                None => &self.ple_prev_tokens,
            };
            ple_table.hash_sequence_rows(prev_slice, tokens, &mut self.host_ple_row_ids[..n_rows]);
            let ple_elems = m * self.ple_total_dim;
            ple_table.gather_rows_into(
                &self.host_ple_row_ids[..n_rows],
                &mut self.pinned_ple[h2d_slot].as_mut_slice()[..ple_elems],
            );
            if let Some(t0) = t_ple {
                self.profiler.ple_host_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let sp = self.profiler.mark_start(stream);
            self.d_ple_emb.copy_from_host_async(
                &self.pinned_ple[h2d_slot].as_slice()[..ple_elems],
                stream,
            )?;
            self.profiler
                .mark_end(ProfileStage::EmbedH2d, sp, stream);
            self.ev_h2d[h2d_slot].record(stream)?;
            self.h2d_recorded[h2d_slot] = true;
            self.h2d_slot ^= 1;
        }
        Ok(())
    }

    /// Stage 2 for `BatchedPaged` (`B = 1..=8`): hashes each sequence against its own slot's
    /// `ple_prev_tokens_pool[slot_id]`, gathers all `B * 16` rows in parallel across NVMe threads
    /// behind Layer 0 GPU compute, and async-uploads `d_ple_emb` before Layer 1!
    #[cfg(abyss_rocm)]
    fn stage_batch_ple_h2d(
        &mut self,
        weights: &FlashNextWeights,
        slot_ids: &[usize],
        tokens: &[u32],
        h2d_slot: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if let Some(ref ple_table) = weights.ple_table {
            let b = tokens.len();
            let n_heads = ple_table.n_heads;
            let n_rows = b * n_heads;
            if self.host_ple_row_ids.len() < n_rows {
                self.host_ple_row_ids.resize(n_rows, 0);
            }
            for i in 0..b {
                let prev_slice = &self.ple_prev_tokens_pool[slot_ids[i]];
                ple_table.hash_sequence_rows(
                    prev_slice,
                    &tokens[i..i + 1],
                    &mut self.host_ple_row_ids[i * n_heads..(i + 1) * n_heads],
                );
            }
            let ple_elems = b * self.ple_total_dim;
            ple_table.gather_rows_into(
                &self.host_ple_row_ids[..n_rows],
                &mut self.pinned_ple[h2d_slot].as_mut_slice()[..ple_elems],
            );
            self.d_ple_emb.copy_from_host_async(
                &self.pinned_ple[h2d_slot].as_slice()[..ple_elems],
                stream,
            )?;
            self.ev_h2d[h2d_slot].record(stream)?;
            self.h2d_recorded[h2d_slot] = true;
            self.h2d_slot ^= 1;
        }
        Ok(())
    }

    /// Stage 2 for `PackedPaged` (`K = 2..=8` packed prefill OR `B = 2` batched verify):
    /// hashes each segment against its own `ple_prev_tokens_pool[seg.slot_id]`, gathers ALL
    /// `m_total * 16` rows in ONE parallel NVMe call behind Layer 0 GPU compute, and async-uploads!
    #[cfg(abyss_rocm)]
    fn stage_packed_ple_h2d(
        &mut self,
        weights: &FlashNextWeights,
        segments: &[FlashPackedSegment],
        tokens: &[u32],
        h2d_slot: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if let Some(ref ple_table) = weights.ple_table {
            let m_total = tokens.len();
            let n_heads = ple_table.n_heads;
            let n_rows = m_total * n_heads;
            if self.host_ple_row_ids.len() < n_rows {
                self.host_ple_row_ids.resize(n_rows, 0);
            }
            for seg in segments {
                let prev_slice = &self.ple_prev_tokens_pool[seg.slot_id];
                let tok_slice = &tokens[seg.offset..seg.offset + seg.len];
                ple_table.hash_sequence_rows(
                    prev_slice,
                    tok_slice,
                    &mut self.host_ple_row_ids
                        [seg.offset * n_heads..(seg.offset + seg.len) * n_heads],
                );
            }
            let ple_elems = m_total * self.ple_total_dim;
            ple_table.gather_rows_into(
                &self.host_ple_row_ids[..n_rows],
                &mut self.pinned_ple[h2d_slot].as_mut_slice()[..ple_elems],
            );
            self.d_ple_emb.copy_from_host_async(
                &self.pinned_ple[h2d_slot].as_slice()[..ple_elems],
                stream,
            )?;
            self.ev_h2d[h2d_slot].record(stream)?;
            self.h2d_recorded[h2d_slot] = true;
            self.h2d_slot ^= 1;
        }
        Ok(())
    }

    /// Ensures `d_qsa_idx_ws` has enough capacity for `(m, max_blocks)` without pre-allocating
    /// 128 MiB when running short contexts (`ctx = 4096`). Syncs stream and drops the old buffer
    /// first to guarantee zero async use-after-free and avoid transient 2x peak memory.
    #[cfg(abyss_rocm)]
    fn ensure_idx_workspace(
        &mut self,
        m: usize,
        max_blocks: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        let need = unsafe { qwen4_qsa_indexer_workspace_bytes(m as i32, max_blocks as i32) };
        if need > self.d_qsa_idx_ws.byte_len() {
            stream.sync()?;
            self.graph_rest = None;
            self.batched_graphs_rest.clear();
            self.d_qsa_idx_ws = DeviceBuf::alloc(0)?;
            self.d_qsa_idx_ws = DeviceBuf::alloc(need)?;
        }
        Ok(())
    }

    /// Runs the full 48-layer `qwen4exp` transformer body for `m` tokens starting at `base_pos`.
    /// - `is_prefill`: uses Chunk-16 WY/UT WMMA DeltaNet prefill (`T >= 8`) & updates state in-place.
    /// - `update_state`: when `false` (rollback-safe verify `M <= MAX_VERIFY_M`), DeltaNet `S`/conv,
    ///   PLE conv_hist, and QSA `k_idx_tail` are kept read-only and inputs are saved in verify buffers.
    #[cfg(abyss_rocm)]
    fn run_layers(
        &mut self,
        weights: &FlashNextWeights,
        tokens: &[u32],
        h2d_slot: usize,
        base_pos: usize,
        is_prefill: bool,
        update_state: bool,
        capture_features: bool,
        stream: &HipStream,
    ) -> Result<(), String> {
        let m = tokens.len();
        let total_len = base_pos + m;
        let max_blocks = total_len / 4;
        if total_len > self.idx_top_k_blocks * 4 + 3 {
            self.ensure_idx_workspace(m, max_blocks, stream)?;
        }
        self.run_hc_init(m, stream)?;
        self.run_layers_range(
            weights,
            0..weights.layers.len(),
            tokens,
            h2d_slot,
            base_pos,
            is_prefill,
            update_state,
            capture_features,
            weights.ple_table.is_none(),
            None,
            stream,
        )
    }

    #[cfg(abyss_rocm)]
    fn run_hc_init(&mut self, m: usize, stream: &HipStream) -> Result<(), String> {
        let sp = self.profiler.mark_start(stream);
        hip_check(
            unsafe {
                qwen4_hc_init_from_embd(
                    self.d_embd.as_ptr(),
                    self.d_res_hc.as_mut_ptr(),
                    m as i32,
                    self.hc_count as i32,
                    self.embd as i32,
                    stream.raw(),
                )
            },
            "qwen4_hc_init_from_embd",
        )?;
        self.profiler
            .mark_end(ProfileStage::HcMixCombine, sp, stream);
        Ok(())
    }

    #[cfg(abyss_rocm)]
    #[allow(clippy::too_many_arguments)]
    fn run_layers_range(
        &mut self,
        weights: &FlashNextWeights,
        layer_range: std::ops::Range<usize>,
        tokens: &[u32],
        h2d_slot: usize,
        base_pos: usize,
        is_prefill: bool,
        update_state: bool,
        capture_features: bool,
        ple_already_staged: bool,
        graph_ctx: Option<(*const i32, DecodeGraphBucket)>,
        stream: &HipStream,
    ) -> Result<(), String> {
        self.run_layers_range_with_mode(
            weights,
            layer_range,
            tokens,
            h2d_slot,
            FlashNextDispatchMode::Linear {
                base_pos,
                graph_ctx,
            },
            is_prefill,
            update_state,
            capture_features,
            ple_already_staged,
            stream,
        )
    }

    #[cfg(abyss_rocm)]
    #[allow(clippy::too_many_arguments)]
    fn run_layers_range_with_mode(
        &mut self,
        weights: &FlashNextWeights,
        layer_range: std::ops::Range<usize>,
        tokens: &[u32],
        h2d_slot: usize,
        dispatch_mode: FlashNextDispatchMode,
        is_prefill: bool,
        update_state: bool,
        capture_features: bool,
        ple_already_staged: bool,
        stream: &HipStream,
    ) -> Result<(), String> {
        let m = tokens.len();
        let st = stream.raw();
        let m_i32 = m as i32;
        let embd_i32 = self.embd as i32;
        let hc_i32 = self.hc_count as i32;
        let hc_lr_i32 = self.hc_low_rank as i32;
        let eps = weights.spec.rms_norm_eps;
        // Standard GGUF Q8_1 sudot4 wins at M=2..8 (+4-12%); ABYSS_STD_Q8_1_M1=1 opts M=1 in too.
        // Abyss-Native weights (102..105) always benefit from Q8_1 sudot4 for all M=1..8.
        let use_q8_1_std = self.use_q8_1_decode
            && !is_prefill
            && m <= MAX_VERIFY_M
            && (m >= 2 || self.use_std_q8_1_m1);
        let use_q8_1_native = self.use_q8_1_decode && !is_prefill && m <= MAX_VERIFY_M;
        let wants_q8_1 = |dt: GgmlType| -> bool {
            if dt.is_abyss_native() {
                use_q8_1_native
            } else {
                use_q8_1_std && dtype_supports_q8_1_sudot4(dt)
            }
        };
        let state_f16 = if self.dn_state_is_f16 {
            QWEN4_DN_STATE_F16
        } else {
            QWEN4_DN_STATE_F32
        };

        let need_sparse = match dispatch_mode {
            FlashNextDispatchMode::Linear {
                graph_ctx: Some((_, bucket)),
                ..
            } => bucket.use_sparse(),
            FlashNextDispatchMode::Linear {
                base_pos,
                graph_ctx: None,
            }
            | FlashNextDispatchMode::SingleSeqPaged { base_pos, .. } => {
                (base_pos + m) > self.idx_top_k_blocks * 4 + 3
            }
            FlashNextDispatchMode::BatchedPaged { use_sparse, .. } => use_sparse,
            FlashNextDispatchMode::PackedPaged { .. } => false, // evaluated per-segment
        };

        let shexp_offsets_ptr = unsafe { self.d_shexp_offsets_table.as_ptr().add(m * 2) };
        let mut ple_staged = ple_already_staged;

        for layer in &weights.layers[layer_range] {
            // (a) Optional DFlash2 target feature capture into contiguous [M, 5 * 2560 = 12800]
            if capture_features {
                if let Some(slot) = layer.extract_slot {
                    if slot < MAX_EXTRACT_SLOTS {
                        hip_check(
                            unsafe {
                                qwen4_dflash_capture_hc_mean(
                                    self.d_res_hc.as_ptr(),
                                    self.d_captured_features.as_mut_ptr(),
                                    m_i32,
                                    hc_i32,
                                    embd_i32,
                                    MAX_EXTRACT_SLOTS as i32,
                                    slot as i32,
                                    st,
                                )
                            },
                            "qwen4_dflash_capture_hc_mean",
                        )?;
                    }
                }
            }

            // (b) Layer-1 PLE gated injection + dilated causal conv1d
            //     Overlapped host PLE hash/NVMe gather executes right here while Layer 0 runs on GPU!
            if let Some(ple) = layer.ple {
                if !ple_staged {
                    match dispatch_mode {
                        FlashNextDispatchMode::PackedPaged {
                            segments,
                            n_segments,
                        } => {
                            let segs = unsafe { std::slice::from_raw_parts(segments, n_segments) };
                            self.stage_packed_ple_h2d(weights, segs, tokens, h2d_slot, stream)?;
                        }
                        FlashNextDispatchMode::SingleSeqPaged { slot_id, .. } => {
                            self.stage_ple_h2d_for_slot(
                                weights,
                                Some(slot_id),
                                tokens,
                                h2d_slot,
                                stream,
                            )?;
                        }
                        _ => {
                            self.stage_ple_h2d_for_slot(weights, None, tokens, h2d_slot, stream)?;
                        }
                    }
                    ple_staged = true;
                }
                let sp = self.profiler.mark_start(stream);
                match dispatch_mode {
                    FlashNextDispatchMode::BatchedPaged { .. } => {
                        hip_check(
                            unsafe {
                                qwen4_ple_forward_batched(
                                    self.d_res_hc.as_ptr(),
                                    self.d_ple_emb.as_ptr(),
                                    ple.ple_key.dev_ptr,
                                    ple.ple_key.dtype_id(),
                                    ple.ple_value.dev_ptr,
                                    ple.ple_value.dtype_id(),
                                    ple.ple_norm_key.as_f32_ptr(),
                                    ple.ple_norm_query.as_f32_ptr(),
                                    ple.ple_norm_conv.as_f32_ptr(),
                                    ple.ple_conv1d.dev_ptr,
                                    ple.ple_conv1d.dtype_id(),
                                    self.ple_conv_hist.as_mut_ptr(),
                                    self.ple_conv_slot_stride_floats,
                                    self.d_batch_slot_ids.as_ptr(),
                                    self.d_res_hc.as_mut_ptr(),
                                    self.d_ple_ws.as_mut_void_ptr(),
                                    m_i32,
                                    hc_i32,
                                    embd_i32,
                                    self.ple_conv_kernel as i32,
                                    self.ple_ngram_size as i32,
                                    eps,
                                    if update_state { 1 } else { 0 },
                                    st,
                                )
                            },
                            "qwen4_ple_forward_batched",
                        )?;
                    }
                    FlashNextDispatchMode::PackedPaged {
                        segments,
                        n_segments,
                    } => {
                        let segs = unsafe { std::slice::from_raw_parts(segments, n_segments) };
                        for seg in segs {
                            let ple_hist_ptr = unsafe {
                                self.ple_conv_hist
                                    .as_mut_ptr()
                                    .add(seg.slot_id * self.ple_conv_slot_stride_floats)
                            };
                            let norm_save = if update_state {
                                std::ptr::null_mut()
                            } else {
                                unsafe {
                                    self.ple_norm_verify
                                        .as_mut_ptr()
                                        .add(seg.offset * self.hc_dim)
                                }
                            };
                            let seg_hc_in =
                                unsafe { self.d_res_hc.as_ptr().add(seg.offset * self.hc_dim) };
                            let seg_hc_out =
                                unsafe { self.d_res_hc.as_mut_ptr().add(seg.offset * self.hc_dim) };
                            let seg_ple_emb = unsafe {
                                self.d_ple_emb.as_ptr().add(seg.offset * self.ple_total_dim)
                            };
                            hip_check(
                                unsafe {
                                    qwen4_ple_forward(
                                        seg_hc_in,
                                        seg_ple_emb,
                                        ple.ple_key.dev_ptr,
                                        ple.ple_key.dtype_id(),
                                        ple.ple_value.dev_ptr,
                                        ple.ple_value.dtype_id(),
                                        ple.ple_norm_key.as_f32_ptr(),
                                        ple.ple_norm_query.as_f32_ptr(),
                                        ple.ple_norm_conv.as_f32_ptr(),
                                        ple.ple_conv1d.dev_ptr,
                                        ple.ple_conv1d.dtype_id(),
                                        ple_hist_ptr,
                                        seg_hc_out,
                                        norm_save,
                                        self.d_ple_ws.as_mut_void_ptr(),
                                        seg.len as i32,
                                        hc_i32,
                                        embd_i32,
                                        self.ple_conv_kernel as i32,
                                        self.ple_ngram_size as i32,
                                        eps,
                                        if update_state { 1 } else { 0 },
                                        st,
                                    )
                                },
                                "qwen4_ple_forward (packed)",
                            )?;
                        }
                    }
                    FlashNextDispatchMode::Linear { .. }
                    | FlashNextDispatchMode::SingleSeqPaged { .. } => {
                        let slot_id = match dispatch_mode {
                            FlashNextDispatchMode::SingleSeqPaged { slot_id, .. } => slot_id,
                            _ => 0,
                        };
                        let ple_hist_ptr = unsafe {
                            self.ple_conv_hist
                                .as_mut_ptr()
                                .add(slot_id * self.ple_conv_slot_stride_floats)
                        };
                        let norm_save = if update_state {
                            std::ptr::null_mut()
                        } else {
                            self.ple_norm_verify.as_mut_ptr()
                        };
                        hip_check(
                            unsafe {
                                qwen4_ple_forward(
                                    self.d_res_hc.as_ptr(),
                                    self.d_ple_emb.as_ptr(),
                                    ple.ple_key.dev_ptr,
                                    ple.ple_key.dtype_id(),
                                    ple.ple_value.dev_ptr,
                                    ple.ple_value.dtype_id(),
                                    ple.ple_norm_key.as_f32_ptr(),
                                    ple.ple_norm_query.as_f32_ptr(),
                                    ple.ple_norm_conv.as_f32_ptr(),
                                    ple.ple_conv1d.dev_ptr,
                                    ple.ple_conv1d.dtype_id(),
                                    ple_hist_ptr,
                                    self.d_res_hc.as_mut_ptr(),
                                    norm_save,
                                    self.d_ple_ws.as_mut_void_ptr(),
                                    m_i32,
                                    hc_i32,
                                    embd_i32,
                                    self.ple_conv_kernel as i32,
                                    self.ple_ngram_size as i32,
                                    eps,
                                    if update_state { 1 } else { 0 },
                                    st,
                                )
                            },
                            "qwen4_ple_forward",
                        )?;
                    }
                }
                self.profiler
                    .mark_end(ProfileStage::PleGpuLayer1, sp, stream);
            }

            // (c) Pre-attention Hyper-Connection mix (fuses mixed_q8_1 emission for FREE when needed!)
            let attn_inj = layer
                .hc_attn
                .inject
                .as_ref()
                .ok_or_else(|| format!("Layer {} missing hc_attn_inject", layer.layer_idx))?;
            let attn_wants_q8_1 = !is_prefill
                && m <= MAX_VERIFY_M
                && (self.embd & 31) == 0
                && match layer.attn {
                    FlashNextAttnKind::DeltaNet(dn) => {
                        wants_q8_1(dn.attn_qkv.dtype)
                            || wants_q8_1(dn.attn_gate.dtype)
                            || wants_q8_1(dn.ssm_alpha.dtype)
                            || wants_q8_1(dn.ssm_beta.dtype)
                    }
                    FlashNextAttnKind::Qsa(qsa) => {
                        wants_q8_1(qsa.attn_q.dtype)
                            || wants_q8_1(qsa.attn_k.dtype)
                            || wants_q8_1(qsa.attn_v.dtype)
                            || wants_q8_1(qsa.indexer_q_proj.dtype)
                            || wants_q8_1(qsa.indexer_k_proj.dtype)
                    }
                };
            let attn_mixed_q8_out = if attn_wants_q8_1 {
                self.d_x_q8_1.as_mut_void_ptr()
            } else {
                std::ptr::null_mut()
            };
            let sp = self.profiler.mark_start(stream);
            hip_check(
                unsafe {
                    qwen4_hc_mix_q8_1(
                        self.d_res_hc.as_ptr(),
                        layer.hc_attn.norm.as_f32_ptr(),
                        layer.hc_attn.down.dev_ptr,
                        layer.hc_attn.down.dtype_id(),
                        layer.hc_attn.up.dev_ptr,
                        layer.hc_attn.up.dtype_id(),
                        attn_inj.dev_ptr,
                        attn_inj.dtype_id(),
                        self.d_mixed.as_mut_ptr(),
                        attn_mixed_q8_out,
                        self.d_inject_w.as_mut_ptr(),
                        self.d_hc_ws.as_mut_void_ptr(),
                        m_i32,
                        hc_i32,
                        embd_i32,
                        hc_lr_i32,
                        eps,
                        st,
                    )
                },
                "qwen4_hc_mix_q8_1(attn)",
            )?;
            self.profiler
                .mark_end(ProfileStage::HcMixCombine, sp, stream);

            // (d) Token mixer: Gated DeltaNet (36L) OR QSA Sparse GQA (12L)
            match layer.attn {
                FlashNextAttnKind::DeltaNet(dn) => {
                    let dn_idx = dn.deltanet_idx;
                    let qkv_dst = if update_state {
                        self.d_dn_qkv.as_mut_ptr()
                    } else {
                        unsafe {
                            self.dn_qkv_verify
                                .as_mut_ptr()
                                .add(dn_idx * MAX_VERIFY_M * self.dn_conv_dim)
                        }
                    };
                    let conv_out_dst = if update_state {
                        self.d_dn_conv_out.as_mut_ptr()
                    } else {
                        unsafe {
                            self.dn_conv_out_verify
                                .as_mut_ptr()
                                .add(dn_idx * MAX_VERIFY_M * self.dn_conv_dim)
                        }
                    };
                    let alpha_dst = if update_state {
                        self.d_dn_alpha.as_mut_ptr()
                    } else {
                        unsafe {
                            self.dn_alpha_verify
                                .as_mut_ptr()
                                .add(dn_idx * MAX_VERIFY_M * self.dn_v_heads)
                        }
                    };
                    let beta_dst = if update_state {
                        self.d_dn_beta.as_mut_ptr()
                    } else {
                        unsafe {
                            self.dn_beta_verify
                                .as_mut_ptr()
                                .add(dn_idx * MAX_VERIFY_M * self.dn_v_heads)
                        }
                    };

                    // Projections: reuse fused Q8_1 emitted directly by qwen4_hc_mix_q8_1 (0 extra launch!)
                    let sp_proj = self.profiler.mark_start(stream);
                    let x_q8_opt = if attn_wants_q8_1 {
                        Some(self.d_x_q8_1.as_void_ptr())
                    } else {
                        None
                    };
                    dispatch_gemm_maybe_q8_1(
                        &dn.attn_qkv,
                        self.d_mixed.as_ptr(),
                        x_q8_opt,
                        qkv_dst,
                        m_i32,
                        self.dn_conv_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(attn_qkv)",
                    )?;
                    dispatch_gemm_maybe_q8_1(
                        &dn.attn_gate,
                        self.d_mixed.as_ptr(),
                        x_q8_opt,
                        self.d_dn_z.as_mut_ptr(),
                        m_i32,
                        self.dn_val_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(attn_gate)",
                    )?;
                    dispatch_gemm_maybe_q8_1(
                        &dn.ssm_alpha,
                        self.d_mixed.as_ptr(),
                        x_q8_opt,
                        alpha_dst,
                        m_i32,
                        self.dn_v_heads as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(ssm_alpha)",
                    )?;
                    dispatch_gemm_maybe_q8_1(
                        &dn.ssm_beta,
                        self.d_mixed.as_ptr(),
                        x_q8_opt,
                        beta_dst,
                        m_i32,
                        self.dn_v_heads as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(ssm_beta)",
                    )?;
                    self.profiler
                        .mark_end(ProfileStage::GdnProj, sp_proj, stream);

                    let sp_core = self.profiler.mark_start(stream);
                    match dispatch_mode {
                        FlashNextDispatchMode::BatchedPaged { .. } => {
                            hip_check(
                                unsafe {
                                    qwen4_deltanet_conv1d_batched(
                                        qkv_dst,
                                        dn.ssm_conv1d.as_f32_ptr(),
                                        self.dn_conv_hist.as_mut_ptr(),
                                        self.dn_conv_slot_stride_floats,
                                        dn_idx * 3 * self.dn_conv_dim,
                                        self.d_batch_slot_ids.as_ptr(),
                                        conv_out_dst,
                                        self.dn_conv_dim as i32,
                                        m_i32,
                                        if update_state { 1 } else { 0 },
                                        st,
                                    )
                                },
                                "qwen4_deltanet_conv1d_batched",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen4_deltanet_decode_batched(
                                        conv_out_dst,
                                        self.d_dn_z.as_ptr(),
                                        alpha_dst,
                                        beta_dst,
                                        dn.ssm_dt_bias.as_f32_ptr(),
                                        dn.ssm_a.as_f32_ptr(),
                                        dn.ssm_norm.as_f32_ptr(),
                                        self.dn_states.as_mut_void_ptr(),
                                        self.dn_state_slot_stride_bytes,
                                        dn_idx * self.dn_state_layer_bytes,
                                        self.d_batch_slot_ids.as_ptr(),
                                        state_f16,
                                        self.d_dn_core_out.as_mut_ptr(),
                                        m_i32,
                                        eps,
                                        if update_state { 1 } else { 0 },
                                        st,
                                    )
                                },
                                "qwen4_deltanet_decode_batched",
                            )?;
                        }
                        FlashNextDispatchMode::Linear { .. }
                        | FlashNextDispatchMode::SingleSeqPaged { .. } => {
                            let slot_id = match dispatch_mode {
                                FlashNextDispatchMode::SingleSeqPaged { slot_id, .. } => slot_id,
                                _ => 0,
                            };
                            let conv_hist_ptr = unsafe {
                                self.dn_conv_hist.as_mut_ptr().add(
                                    slot_id * self.dn_conv_slot_stride_floats
                                        + dn_idx * 3 * self.dn_conv_dim,
                                )
                            };
                            let state_ptr = unsafe {
                                self.dn_states.as_mut_ptr().add(
                                    slot_id * self.dn_state_slot_stride_bytes
                                        + dn_idx * self.dn_state_layer_bytes,
                                ) as *mut c_void
                            };
                            if is_prefill {
                                hip_check(
                                    unsafe {
                                        qwen4_deltanet_conv1d_prefill(
                                            qkv_dst,
                                            dn.ssm_conv1d.as_f32_ptr(),
                                            conv_hist_ptr,
                                            conv_out_dst,
                                            self.dn_conv_dim as i32,
                                            m_i32,
                                            st,
                                        )
                                    },
                                    "qwen4_deltanet_conv1d_prefill",
                                )?;
                                hip_check(
                                    unsafe {
                                        qwen4_deltanet_prefill(
                                            conv_out_dst,
                                            self.d_dn_z.as_ptr(),
                                            alpha_dst,
                                            beta_dst,
                                            dn.ssm_dt_bias.as_f32_ptr(),
                                            dn.ssm_a.as_f32_ptr(),
                                            dn.ssm_norm.as_f32_ptr(),
                                            state_ptr,
                                            state_f16,
                                            self.d_dn_core_out.as_mut_ptr(),
                                            m_i32,
                                            eps,
                                            st,
                                        )
                                    },
                                    "qwen4_deltanet_prefill",
                                )?;
                            } else {
                                hip_check(
                                    unsafe {
                                        qwen4_deltanet_conv1d_decode(
                                            qkv_dst,
                                            dn.ssm_conv1d.as_f32_ptr(),
                                            conv_hist_ptr,
                                            conv_out_dst,
                                            self.dn_conv_dim as i32,
                                            m_i32,
                                            if update_state { 1 } else { 0 },
                                            st,
                                        )
                                    },
                                    "qwen4_deltanet_conv1d_decode",
                                )?;
                                hip_check(
                                    unsafe {
                                        qwen4_deltanet_decode(
                                            conv_out_dst,
                                            self.d_dn_z.as_ptr(),
                                            alpha_dst,
                                            beta_dst,
                                            dn.ssm_dt_bias.as_f32_ptr(),
                                            dn.ssm_a.as_f32_ptr(),
                                            dn.ssm_norm.as_f32_ptr(),
                                            state_ptr,
                                            state_f16,
                                            self.d_dn_core_out.as_mut_ptr(),
                                            m_i32,
                                            eps,
                                            if update_state { 1 } else { 0 },
                                            st,
                                        )
                                    },
                                    "qwen4_deltanet_decode",
                                )?;
                            }
                        }
                        FlashNextDispatchMode::PackedPaged {
                            segments,
                            n_segments,
                        } => {
                            let segs = unsafe { std::slice::from_raw_parts(segments, n_segments) };
                            for seg in segs {
                                let seg_m = seg.len as i32;
                                let conv_hist_ptr = unsafe {
                                    self.dn_conv_hist.as_mut_ptr().add(
                                        seg.slot_id * self.dn_conv_slot_stride_floats
                                            + dn_idx * 3 * self.dn_conv_dim,
                                    )
                                };
                                let state_ptr = unsafe {
                                    self.dn_states.as_mut_ptr().add(
                                        seg.slot_id * self.dn_state_slot_stride_bytes
                                            + dn_idx * self.dn_state_layer_bytes,
                                    ) as *mut c_void
                                };
                                let seg_qkv =
                                    unsafe { qkv_dst.add(seg.offset * self.dn_conv_dim) };
                                let seg_conv_out =
                                    unsafe { conv_out_dst.add(seg.offset * self.dn_conv_dim) };
                                let seg_z = unsafe {
                                    self.d_dn_z.as_ptr().add(seg.offset * self.dn_val_dim)
                                };
                                let seg_alpha =
                                    unsafe { alpha_dst.add(seg.offset * self.dn_v_heads) };
                                let seg_beta =
                                    unsafe { beta_dst.add(seg.offset * self.dn_v_heads) };
                                let seg_core_out = unsafe {
                                    self.d_dn_core_out
                                        .as_mut_ptr()
                                        .add(seg.offset * self.dn_val_dim)
                                };
                                if is_prefill {
                                    hip_check(
                                        unsafe {
                                            qwen4_deltanet_conv1d_prefill(
                                                seg_qkv,
                                                dn.ssm_conv1d.as_f32_ptr(),
                                                conv_hist_ptr,
                                                seg_conv_out,
                                                self.dn_conv_dim as i32,
                                                seg_m,
                                                st,
                                            )
                                        },
                                        "qwen4_deltanet_conv1d_prefill (packed)",
                                    )?;
                                    hip_check(
                                        unsafe {
                                            qwen4_deltanet_prefill(
                                                seg_conv_out,
                                                seg_z,
                                                seg_alpha,
                                                seg_beta,
                                                dn.ssm_dt_bias.as_f32_ptr(),
                                                dn.ssm_a.as_f32_ptr(),
                                                dn.ssm_norm.as_f32_ptr(),
                                                state_ptr,
                                                state_f16,
                                                seg_core_out,
                                                seg_m,
                                                eps,
                                                st,
                                            )
                                        },
                                        "qwen4_deltanet_prefill (packed)",
                                    )?;
                                } else {
                                    hip_check(
                                        unsafe {
                                            qwen4_deltanet_conv1d_decode(
                                                seg_qkv,
                                                dn.ssm_conv1d.as_f32_ptr(),
                                                conv_hist_ptr,
                                                seg_conv_out,
                                                self.dn_conv_dim as i32,
                                                seg_m,
                                                if update_state { 1 } else { 0 },
                                                st,
                                            )
                                        },
                                        "qwen4_deltanet_conv1d_decode (packed)",
                                    )?;
                                    hip_check(
                                        unsafe {
                                            qwen4_deltanet_decode(
                                                seg_conv_out,
                                                seg_z,
                                                seg_alpha,
                                                seg_beta,
                                                dn.ssm_dt_bias.as_f32_ptr(),
                                                dn.ssm_a.as_f32_ptr(),
                                                dn.ssm_norm.as_f32_ptr(),
                                                state_ptr,
                                                state_f16,
                                                seg_core_out,
                                                seg_m,
                                                eps,
                                                if update_state { 1 } else { 0 },
                                                st,
                                            )
                                        },
                                        "qwen4_deltanet_decode (packed)",
                                    )?;
                                }
                            }
                        }
                    }
                    self.profiler
                        .mark_end(ProfileStage::GdnConvAndCore, sp_core, stream);

                    // Output projection: ssm_out [dn_val_dim -> embd]
                    let sp_out = self.profiler.mark_start(stream);
                    let out_q8_opt = if wants_q8_1(dn.ssm_out.dtype) {
                        hip_check(
                            unsafe {
                                qwen4_quantize_x_q8_1(
                                    self.d_dn_core_out.as_ptr(),
                                    self.d_x_q8_1.as_mut_void_ptr(),
                                    m_i32,
                                    self.dn_val_dim as i32,
                                    st,
                                )
                            },
                            "qwen4_quantize_x_q8_1(ssm_out)",
                        )?;
                        Some(self.d_x_q8_1.as_void_ptr())
                    } else {
                        None
                    };
                    dispatch_gemm_maybe_q8_1(
                        &dn.ssm_out,
                        self.d_dn_core_out.as_ptr(),
                        out_q8_opt,
                        self.d_block_out.as_mut_ptr(),
                        m_i32,
                        embd_i32,
                        self.dn_val_dim as i32,
                        0,
                        st,
                        "gemm(ssm_out)",
                    )?;
                    self.profiler
                        .mark_end(ProfileStage::GdnProj, sp_out, stream);
                }
                FlashNextAttnKind::Qsa(qsa) => {
                    let qsa_idx = qsa.qsa_idx;
                    let idx_k_raw_dst = if update_state {
                        self.d_qsa_idx_k_raw.as_mut_ptr()
                    } else {
                        unsafe {
                            self.qsa_idx_raw_verify
                                .as_mut_ptr()
                                .add(qsa_idx * MAX_VERIFY_M * self.idx_head_dim)
                        }
                    };

                    // Q[Q|gate], K, V, and Lightning Indexer Q/K projections (reuses fused Q8_1 from hc_mix!)
                    let sp_proj = self.profiler.mark_start(stream);
                    let x_q8_opt = if attn_wants_q8_1 {
                        Some(self.d_x_q8_1.as_void_ptr())
                    } else {
                        None
                    };
                    dispatch_gemm_maybe_q8_1(
                        &qsa.attn_q,
                        self.d_mixed.as_ptr(),
                        x_q8_opt,
                        self.d_qsa_q_full.as_mut_ptr(),
                        m_i32,
                        self.qsa_q_full_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(attn_q)",
                    )?;
                    dispatch_gemm_maybe_q8_1(
                        &qsa.attn_k,
                        self.d_mixed.as_ptr(),
                        x_q8_opt,
                        self.d_qsa_k.as_mut_ptr(),
                        m_i32,
                        self.qsa_kv_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(attn_k)",
                    )?;
                    dispatch_gemm_maybe_q8_1(
                        &qsa.attn_v,
                        self.d_mixed.as_ptr(),
                        x_q8_opt,
                        self.d_qsa_v.as_mut_ptr(),
                        m_i32,
                        self.qsa_kv_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(attn_v)",
                    )?;
                    dispatch_gemm_maybe_q8_1(
                        &qsa.indexer_q_proj,
                        self.d_mixed.as_ptr(),
                        x_q8_opt,
                        self.d_qsa_idx_q.as_mut_ptr(),
                        m_i32,
                        self.idx_q_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(indexer_q_proj)",
                    )?;
                    dispatch_gemm_maybe_q8_1(
                        &qsa.indexer_k_proj,
                        self.d_mixed.as_ptr(),
                        x_q8_opt,
                        idx_k_raw_dst,
                        m_i32,
                        self.idx_head_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(indexer_k_proj)",
                    )?;
                    self.profiler
                        .mark_end(ProfileStage::QsaProj, sp_proj, stream);

                    let kv_layer_bytes = self.max_kv_slots * self.kv_slot_bytes;
                    let idx_layer_bytes = self.max_idx_blocks * self.idx_block_bytes;
                    let k_cache_ptr = unsafe {
                        self.qsa_k_cache.as_mut_ptr().add(qsa_idx * kv_layer_bytes) as *mut c_void
                    };
                    let v_cache_ptr = unsafe {
                        self.qsa_v_cache.as_mut_ptr().add(qsa_idx * kv_layer_bytes) as *mut c_void
                    };
                    let idx_cache_ptr = unsafe {
                        self.qsa_idx_k_cache
                            .as_mut_ptr()
                            .add(qsa_idx * idx_layer_bytes)
                            as *mut c_void
                    };

                    let sp_attn = self.profiler.mark_start(stream);
                    match dispatch_mode {
                        FlashNextDispatchMode::BatchedPaged {
                            use_sparse,
                            fixed_n_splits,
                            ..
                        } => {
                            let d_bt = self.d_batch_block_tables.as_ptr();
                            let bt_stride = self.max_pages_per_seq as i32;
                            let d_pos = self.d_batch_pos.as_ptr();
                            let d_slots = self.d_batch_slot_ids.as_ptr();
                            let tail_layer_off = qsa_idx * 3 * self.idx_head_dim;
                            let use_sp_i32 = if use_sparse && qsa.compress_ratio > 0 { 1 } else { 0 };

                            if self.kv_type == KvCacheType::TurboQuant4 {
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_prep_and_store_turbo4_batched(
                                            self.d_qsa_q_full.as_ptr(),
                                            self.d_qsa_k.as_ptr(),
                                            self.d_qsa_v.as_ptr(),
                                            qsa.attn_q_norm.as_f32_ptr(),
                                            qsa.attn_k_norm.as_f32_ptr(),
                                            self.d_tq_params.as_ptr(),
                                            self.d_qsa_q_rot.as_mut_ptr(),
                                            self.d_qsa_q_proj.as_mut_ptr(),
                                            self.d_qsa_gate.as_mut_ptr(),
                                            k_cache_ptr,
                                            v_cache_ptr,
                                            d_bt,
                                            bt_stride,
                                            d_pos,
                                            m_i32,
                                            eps,
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_prep_and_store_turbo4_batched",
                                )?;
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_prep_and_store_batched(
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            std::ptr::null_mut(),
                                            std::ptr::null_mut(),
                                            std::ptr::null_mut(),
                                            std::ptr::null_mut(),
                                            d_bt,
                                            bt_stride,
                                            d_pos,
                                            d_slots,
                                            self.d_qsa_idx_q.as_ptr(),
                                            idx_k_raw_dst,
                                            qsa.indexer_q_norm.as_f32_ptr(),
                                            qsa.indexer_k_norm.as_f32_ptr(),
                                            self.d_qsa_idx_q_rot.as_mut_ptr(),
                                            idx_cache_ptr,
                                            self.qsa_idx_tail.as_mut_ptr(),
                                            self.qsa_idx_tail_slot_stride_floats,
                                            tail_layer_off,
                                            self.idx_kv_code,
                                            self.idx_kv_code,
                                            m_i32,
                                            eps,
                                            if update_state { 1 } else { 0 },
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_prep_and_store_batched(idx_only)",
                                )?;
                            } else {
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_prep_and_store_batched(
                                            self.d_qsa_q_full.as_ptr(),
                                            self.d_qsa_k.as_ptr(),
                                            self.d_qsa_v.as_ptr(),
                                            qsa.attn_q_norm.as_f32_ptr(),
                                            qsa.attn_k_norm.as_f32_ptr(),
                                            self.d_qsa_q_rot.as_mut_ptr(),
                                            self.d_qsa_gate.as_mut_ptr(),
                                            k_cache_ptr,
                                            v_cache_ptr,
                                            d_bt,
                                            bt_stride,
                                            d_pos,
                                            d_slots,
                                            self.d_qsa_idx_q.as_ptr(),
                                            idx_k_raw_dst,
                                            qsa.indexer_q_norm.as_f32_ptr(),
                                            qsa.indexer_k_norm.as_f32_ptr(),
                                            self.d_qsa_idx_q_rot.as_mut_ptr(),
                                            idx_cache_ptr,
                                            self.qsa_idx_tail.as_mut_ptr(),
                                            self.qsa_idx_tail_slot_stride_floats,
                                            tail_layer_off,
                                            self.kv_code,
                                            self.idx_kv_code,
                                            m_i32,
                                            eps,
                                            if update_state { 1 } else { 0 },
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_prep_and_store_batched",
                                )?;
                            }

                            let (sel_ptr, n_sel_ptr) = if use_sp_i32 != 0 {
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_indexer_topk_batched(
                                            self.d_qsa_idx_q_rot.as_ptr(),
                                            idx_cache_ptr as *const c_void,
                                            d_bt,
                                            bt_stride,
                                            d_pos,
                                            self.d_qsa_sel_blocks.as_mut_ptr(),
                                            self.d_qsa_n_sel.as_mut_ptr(),
                                            self.d_qsa_idx_ws.as_mut_void_ptr(),
                                            self.max_seq_idx_blocks as i32,
                                            self.idx_kv_code,
                                            m_i32,
                                            self.idx_top_k_blocks as i32,
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_indexer_topk_batched",
                                )?;
                                (
                                    self.d_qsa_sel_blocks.as_ptr(),
                                    self.d_qsa_n_sel.as_ptr(),
                                )
                            } else {
                                (std::ptr::null(), std::ptr::null())
                            };

                            if self.kv_type == KvCacheType::TurboQuant4 {
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_sparse_attn_turbo4_batched(
                                            self.d_qsa_q_rot.as_ptr(),
                                            self.d_qsa_q_proj.as_ptr(),
                                            self.d_qsa_gate.as_ptr(),
                                            k_cache_ptr as *const c_void,
                                            v_cache_ptr as *const c_void,
                                            d_bt,
                                            bt_stride,
                                            d_pos,
                                            sel_ptr,
                                            n_sel_ptr,
                                            self.d_tq_params.as_ptr(),
                                            self.d_qsa_attn_out.as_mut_ptr(),
                                            self.d_qsa_attn_ws.as_mut_void_ptr(),
                                            self.d_qsa_attn_ws.byte_len(),
                                            m_i32,
                                            self.idx_top_k_blocks as i32,
                                            use_sp_i32,
                                            fixed_n_splits,
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_sparse_attn_turbo4_batched",
                                )?;
                            } else {
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_sparse_attn_batched(
                                            self.d_qsa_q_rot.as_ptr(),
                                            self.d_qsa_gate.as_ptr(),
                                            k_cache_ptr as *const c_void,
                                            v_cache_ptr as *const c_void,
                                            d_bt,
                                            bt_stride,
                                            d_pos,
                                            sel_ptr,
                                            n_sel_ptr,
                                            self.d_qsa_attn_out.as_mut_ptr(),
                                            self.d_qsa_attn_ws.as_mut_void_ptr(),
                                            self.d_qsa_attn_ws.byte_len(),
                                            self.kv_code,
                                            m_i32,
                                            self.idx_top_k_blocks as i32,
                                            use_sp_i32,
                                            fixed_n_splits,
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_sparse_attn_batched",
                                )?;
                            }
                        }
                        FlashNextDispatchMode::SingleSeqPaged { slot_id, base_pos } => {
                            let d_bt = self.d_batch_block_tables.as_ptr();
                            let idx_tail_ptr = unsafe {
                                self.qsa_idx_tail.as_mut_ptr().add(
                                    slot_id * self.qsa_idx_tail_slot_stride_floats
                                        + qsa_idx * 3 * self.idx_head_dim,
                                )
                            };
                            if self.kv_type == KvCacheType::TurboQuant4 {
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_prep_and_store_turbo4_paged(
                                            self.d_qsa_q_full.as_ptr(),
                                            self.d_qsa_k.as_ptr(),
                                            self.d_qsa_v.as_ptr(),
                                            qsa.attn_q_norm.as_f32_ptr(),
                                            qsa.attn_k_norm.as_f32_ptr(),
                                            std::ptr::null(),
                                            self.d_tq_params.as_ptr(),
                                            self.d_qsa_q_rot.as_mut_ptr(),
                                            self.d_qsa_q_proj.as_mut_ptr(),
                                            self.d_qsa_gate.as_mut_ptr(),
                                            k_cache_ptr,
                                            v_cache_ptr,
                                            d_bt,
                                            m_i32,
                                            base_pos as i32,
                                            eps,
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_prep_and_store_turbo4_paged",
                                )?;
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_prep_and_store_paged(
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
                                            d_bt,
                                            self.d_qsa_idx_q.as_ptr(),
                                            idx_k_raw_dst,
                                            qsa.indexer_q_norm.as_f32_ptr(),
                                            qsa.indexer_k_norm.as_f32_ptr(),
                                            self.d_qsa_idx_q_rot.as_mut_ptr(),
                                            idx_cache_ptr,
                                            idx_tail_ptr,
                                            self.idx_kv_code,
                                            self.idx_kv_code,
                                            m_i32,
                                            base_pos as i32,
                                            eps,
                                            if update_state { 1 } else { 0 },
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_prep_and_store_paged(idx_only)",
                                )?;
                            } else {
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_prep_and_store_paged(
                                            self.d_qsa_q_full.as_ptr(),
                                            self.d_qsa_k.as_ptr(),
                                            self.d_qsa_v.as_ptr(),
                                            qsa.attn_q_norm.as_f32_ptr(),
                                            qsa.attn_k_norm.as_f32_ptr(),
                                            std::ptr::null(),
                                            self.d_qsa_q_rot.as_mut_ptr(),
                                            self.d_qsa_gate.as_mut_ptr(),
                                            k_cache_ptr,
                                            v_cache_ptr,
                                            d_bt,
                                            self.d_qsa_idx_q.as_ptr(),
                                            idx_k_raw_dst,
                                            qsa.indexer_q_norm.as_f32_ptr(),
                                            qsa.indexer_k_norm.as_f32_ptr(),
                                            self.d_qsa_idx_q_rot.as_mut_ptr(),
                                            idx_cache_ptr,
                                            idx_tail_ptr,
                                            self.kv_code,
                                            self.idx_kv_code,
                                            m_i32,
                                            base_pos as i32,
                                            eps,
                                            if update_state { 1 } else { 0 },
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_prep_and_store_paged",
                                )?;
                            }

                            let (sel_ptr, n_sel_ptr) = if need_sparse && qsa.compress_ratio > 0 {
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_indexer_topk_paged(
                                            self.d_qsa_idx_q_rot.as_ptr(),
                                            idx_cache_ptr as *const c_void,
                                            d_bt,
                                            self.d_qsa_sel_blocks.as_mut_ptr(),
                                            self.d_qsa_n_sel.as_mut_ptr(),
                                            self.d_qsa_idx_ws.as_mut_void_ptr(),
                                            self.idx_kv_code,
                                            m_i32,
                                            base_pos as i32,
                                            self.idx_top_k_blocks as i32,
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_indexer_topk_paged",
                                )?;
                                (
                                    self.d_qsa_sel_blocks.as_ptr(),
                                    self.d_qsa_n_sel.as_ptr(),
                                )
                            } else {
                                (std::ptr::null(), std::ptr::null())
                            };

                            if self.kv_type == KvCacheType::TurboQuant4 {
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_sparse_attn_turbo4_paged(
                                            self.d_qsa_q_rot.as_ptr(),
                                            self.d_qsa_q_proj.as_ptr(),
                                            self.d_qsa_gate.as_ptr(),
                                            k_cache_ptr as *const c_void,
                                            v_cache_ptr as *const c_void,
                                            d_bt,
                                            sel_ptr,
                                            n_sel_ptr,
                                            self.d_tq_params.as_ptr(),
                                            self.d_qsa_attn_out.as_mut_ptr(),
                                            self.d_qsa_attn_ws.as_mut_void_ptr(),
                                            self.d_qsa_attn_ws.byte_len(),
                                            m_i32,
                                            base_pos as i32,
                                            self.idx_top_k_blocks as i32,
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_sparse_attn_turbo4_paged",
                                )?;
                            } else {
                                hip_check(
                                    unsafe {
                                        qwen4_qsa_sparse_attn_paged(
                                            self.d_qsa_q_rot.as_ptr(),
                                            self.d_qsa_gate.as_ptr(),
                                            k_cache_ptr as *const c_void,
                                            v_cache_ptr as *const c_void,
                                            d_bt,
                                            sel_ptr,
                                            n_sel_ptr,
                                            self.d_qsa_attn_out.as_mut_ptr(),
                                            self.d_qsa_attn_ws.as_mut_void_ptr(),
                                            self.d_qsa_attn_ws.byte_len(),
                                            self.kv_code,
                                            m_i32,
                                            base_pos as i32,
                                            self.idx_top_k_blocks as i32,
                                            st,
                                        )
                                    },
                                    "qwen4_qsa_sparse_attn_paged",
                                )?;
                            }
                        }
                        FlashNextDispatchMode::PackedPaged {
                            segments,
                            n_segments,
                        } => {
                            let segs = unsafe { std::slice::from_raw_parts(segments, n_segments) };
                            for seg in segs {
                                let seg_m = seg.len as i32;
                                let d_bt = unsafe {
                                    self.d_batch_block_tables
                                        .as_ptr()
                                        .add(seg.bt_row * self.max_pages_per_seq)
                                };
                                let idx_tail_ptr = unsafe {
                                    self.qsa_idx_tail.as_mut_ptr().add(
                                        seg.slot_id * self.qsa_idx_tail_slot_stride_floats
                                            + qsa_idx * 3 * self.idx_head_dim,
                                    )
                                };
                                let seg_q_full = unsafe {
                                    self.d_qsa_q_full
                                        .as_ptr()
                                        .add(seg.offset * self.qsa_q_full_dim)
                                };
                                let seg_k =
                                    unsafe { self.d_qsa_k.as_ptr().add(seg.offset * self.qsa_kv_dim) };
                                let seg_v =
                                    unsafe { self.d_qsa_v.as_ptr().add(seg.offset * self.qsa_kv_dim) };
                                let seg_q_rot = unsafe {
                                    self.d_qsa_q_rot
                                        .as_mut_ptr()
                                        .add(seg.offset * self.qsa_q_dim)
                                };
                                let seg_q_proj = unsafe {
                                    self.d_qsa_q_proj
                                        .as_mut_ptr()
                                        .add(seg.offset * self.qsa_q_dim)
                                };
                                let seg_gate = unsafe {
                                    self.d_qsa_gate
                                        .as_mut_ptr()
                                        .add(seg.offset * self.qsa_q_dim)
                                };
                                let seg_idx_q = unsafe {
                                    self.d_qsa_idx_q
                                        .as_ptr()
                                        .add(seg.offset * self.idx_q_dim)
                                };
                                let seg_idx_k_raw = unsafe {
                                    idx_k_raw_dst.add(seg.offset * self.idx_head_dim)
                                };
                                let seg_idx_q_rot = unsafe {
                                    self.d_qsa_idx_q_rot
                                        .as_mut_ptr()
                                        .add(seg.offset * self.idx_q_dim)
                                };
                                let seg_attn_out = unsafe {
                                    self.d_qsa_attn_out
                                        .as_mut_ptr()
                                        .add(seg.offset * self.qsa_q_dim)
                                };

                                if self.kv_type == KvCacheType::TurboQuant4 {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_prep_and_store_turbo4_paged(
                                                seg_q_full,
                                                seg_k,
                                                seg_v,
                                                qsa.attn_q_norm.as_f32_ptr(),
                                                qsa.attn_k_norm.as_f32_ptr(),
                                                std::ptr::null(),
                                                self.d_tq_params.as_ptr(),
                                                seg_q_rot,
                                                seg_q_proj,
                                                seg_gate,
                                                k_cache_ptr,
                                                v_cache_ptr,
                                                d_bt,
                                                seg_m,
                                                seg.base_pos as i32,
                                                eps,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_prep_and_store_turbo4_paged (packed)",
                                    )?;
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_prep_and_store_paged(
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
                                                d_bt,
                                                seg_idx_q,
                                                seg_idx_k_raw,
                                                qsa.indexer_q_norm.as_f32_ptr(),
                                                qsa.indexer_k_norm.as_f32_ptr(),
                                                seg_idx_q_rot,
                                                idx_cache_ptr,
                                                idx_tail_ptr,
                                                self.idx_kv_code,
                                                self.idx_kv_code,
                                                seg_m,
                                                seg.base_pos as i32,
                                                eps,
                                                if update_state { 1 } else { 0 },
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_prep_and_store_paged(idx_only, packed)",
                                    )?;
                                } else {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_prep_and_store_paged(
                                                seg_q_full,
                                                seg_k,
                                                seg_v,
                                                qsa.attn_q_norm.as_f32_ptr(),
                                                qsa.attn_k_norm.as_f32_ptr(),
                                                std::ptr::null(),
                                                seg_q_rot,
                                                seg_gate,
                                                k_cache_ptr,
                                                v_cache_ptr,
                                                d_bt,
                                                seg_idx_q,
                                                seg_idx_k_raw,
                                                qsa.indexer_q_norm.as_f32_ptr(),
                                                qsa.indexer_k_norm.as_f32_ptr(),
                                                seg_idx_q_rot,
                                                idx_cache_ptr,
                                                idx_tail_ptr,
                                                self.kv_code,
                                                self.idx_kv_code,
                                                seg_m,
                                                seg.base_pos as i32,
                                                eps,
                                                if update_state { 1 } else { 0 },
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_prep_and_store_paged (packed)",
                                    )?;
                                }

                                let seg_need_sparse =
                                    (seg.base_pos + seg.len) > self.idx_top_k_blocks * 4 + 3;
                                let (sel_ptr, n_sel_ptr) =
                                    if seg_need_sparse && qsa.compress_ratio > 0 {
                                        hip_check(
                                            unsafe {
                                                qwen4_qsa_indexer_topk_paged(
                                                    seg_idx_q_rot as *const f32,
                                                    idx_cache_ptr as *const c_void,
                                                    d_bt,
                                                    self.d_qsa_sel_blocks.as_mut_ptr(),
                                                    self.d_qsa_n_sel.as_mut_ptr(),
                                                    self.d_qsa_idx_ws.as_mut_void_ptr(),
                                                    self.idx_kv_code,
                                                    seg_m,
                                                    seg.base_pos as i32,
                                                    self.idx_top_k_blocks as i32,
                                                    st,
                                                )
                                            },
                                            "qwen4_qsa_indexer_topk_paged (packed)",
                                        )?;
                                        (
                                            self.d_qsa_sel_blocks.as_ptr(),
                                            self.d_qsa_n_sel.as_ptr(),
                                        )
                                    } else {
                                        (std::ptr::null(), std::ptr::null())
                                    };

                                if self.kv_type == KvCacheType::TurboQuant4 {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_sparse_attn_turbo4_paged(
                                                seg_q_rot as *const f32,
                                                seg_q_proj as *const f32,
                                                seg_gate as *const f32,
                                                k_cache_ptr as *const c_void,
                                                v_cache_ptr as *const c_void,
                                                d_bt,
                                                sel_ptr,
                                                n_sel_ptr,
                                                self.d_tq_params.as_ptr(),
                                                seg_attn_out,
                                                self.d_qsa_attn_ws.as_mut_void_ptr(),
                                                self.d_qsa_attn_ws.byte_len(),
                                                seg_m,
                                                seg.base_pos as i32,
                                                self.idx_top_k_blocks as i32,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_sparse_attn_turbo4_paged (packed)",
                                    )?;
                                } else {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_sparse_attn_paged(
                                                seg_q_rot as *const f32,
                                                seg_gate as *const f32,
                                                k_cache_ptr as *const c_void,
                                                v_cache_ptr as *const c_void,
                                                d_bt,
                                                sel_ptr,
                                                n_sel_ptr,
                                                seg_attn_out,
                                                self.d_qsa_attn_ws.as_mut_void_ptr(),
                                                self.d_qsa_attn_ws.byte_len(),
                                                self.kv_code,
                                                seg_m,
                                                seg.base_pos as i32,
                                                self.idx_top_k_blocks as i32,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_sparse_attn_paged (packed)",
                                    )?;
                                }
                            }
                        }
                        FlashNextDispatchMode::Linear {
                            base_pos,
                            graph_ctx,
                        } => {
                            let idx_tail_ptr = unsafe {
                                self.qsa_idx_tail
                                    .as_mut_ptr()
                                    .add(qsa_idx * 3 * self.idx_head_dim)
                            };
                            if let Some((d_pos, bucket)) = graph_ctx {
                                // HIP-Graph-safe M=1 device-pos QSA path (reads base_pos from *d_pos on GPU).
                                let use_sp_i32 =
                                    if bucket.use_sparse() && qsa.compress_ratio > 0 { 1 } else { 0 };
                                let n_splits = bucket.fixed_n_splits(self.kv_type);
                                if self.kv_type == KvCacheType::TurboQuant4 {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_prep_and_store_turbo4_graph(
                                                self.d_qsa_q_full.as_ptr(),
                                                self.d_qsa_k.as_ptr(),
                                                self.d_qsa_v.as_ptr(),
                                                qsa.attn_q_norm.as_f32_ptr(),
                                                qsa.attn_k_norm.as_f32_ptr(),
                                                std::ptr::null(),
                                                self.d_tq_params.as_ptr(),
                                                self.d_qsa_q_rot.as_mut_ptr(),
                                                self.d_qsa_q_proj.as_mut_ptr(),
                                                self.d_qsa_gate.as_mut_ptr(),
                                                k_cache_ptr,
                                                v_cache_ptr,
                                                d_pos,
                                                eps,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_prep_and_store_turbo4_graph",
                                    )?;
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_prep_and_store_graph(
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
                                                self.d_qsa_idx_q.as_ptr(),
                                                idx_k_raw_dst,
                                                qsa.indexer_q_norm.as_f32_ptr(),
                                                qsa.indexer_k_norm.as_f32_ptr(),
                                                self.d_qsa_idx_q_rot.as_mut_ptr(),
                                                idx_cache_ptr,
                                                idx_tail_ptr,
                                                self.idx_kv_code,
                                                self.idx_kv_code,
                                                d_pos,
                                                eps,
                                                if update_state { 1 } else { 0 },
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_prep_and_store_graph(idx_only)",
                                    )?;
                                } else {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_prep_and_store_graph(
                                                self.d_qsa_q_full.as_ptr(),
                                                self.d_qsa_k.as_ptr(),
                                                self.d_qsa_v.as_ptr(),
                                                qsa.attn_q_norm.as_f32_ptr(),
                                                qsa.attn_k_norm.as_f32_ptr(),
                                                std::ptr::null(),
                                                self.d_qsa_q_rot.as_mut_ptr(),
                                                self.d_qsa_gate.as_mut_ptr(),
                                                k_cache_ptr,
                                                v_cache_ptr,
                                                self.d_qsa_idx_q.as_ptr(),
                                                idx_k_raw_dst,
                                                qsa.indexer_q_norm.as_f32_ptr(),
                                                qsa.indexer_k_norm.as_f32_ptr(),
                                                self.d_qsa_idx_q_rot.as_mut_ptr(),
                                                idx_cache_ptr,
                                                idx_tail_ptr,
                                                self.kv_code,
                                                self.idx_kv_code,
                                                d_pos,
                                                eps,
                                                if update_state { 1 } else { 0 },
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_prep_and_store_graph",
                                    )?;
                                }

                                let (sel_ptr, n_sel_ptr) = if use_sp_i32 != 0 {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_indexer_topk_graph(
                                                self.d_qsa_idx_q_rot.as_ptr(),
                                                idx_cache_ptr as *const c_void,
                                                self.d_qsa_sel_blocks.as_mut_ptr(),
                                                self.d_qsa_n_sel.as_mut_ptr(),
                                                self.d_qsa_idx_ws.as_mut_void_ptr(),
                                                self.idx_kv_code,
                                                d_pos,
                                                self.idx_top_k_blocks as i32,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_indexer_topk_graph",
                                    )?;
                                    (
                                        self.d_qsa_sel_blocks.as_ptr(),
                                        self.d_qsa_n_sel.as_ptr(),
                                    )
                                } else {
                                    (std::ptr::null(), std::ptr::null())
                                };

                                if self.kv_type == KvCacheType::TurboQuant4 {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_sparse_attn_turbo4_graph(
                                                self.d_qsa_q_rot.as_ptr(),
                                                self.d_qsa_q_proj.as_ptr(),
                                                self.d_qsa_gate.as_ptr(),
                                                k_cache_ptr as *const c_void,
                                                v_cache_ptr as *const c_void,
                                                sel_ptr,
                                                n_sel_ptr,
                                                self.d_tq_params.as_ptr(),
                                                self.d_qsa_attn_out.as_mut_ptr(),
                                                self.d_qsa_attn_ws.as_mut_void_ptr(),
                                                self.d_qsa_attn_ws.byte_len(),
                                                d_pos,
                                                self.idx_top_k_blocks as i32,
                                                use_sp_i32,
                                                n_splits,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_sparse_attn_turbo4_graph",
                                    )?;
                                } else {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_sparse_attn_graph(
                                                self.d_qsa_q_rot.as_ptr(),
                                                self.d_qsa_gate.as_ptr(),
                                                k_cache_ptr as *const c_void,
                                                v_cache_ptr as *const c_void,
                                                sel_ptr,
                                                n_sel_ptr,
                                                self.d_qsa_attn_out.as_mut_ptr(),
                                                self.d_qsa_attn_ws.as_mut_void_ptr(),
                                                self.d_qsa_attn_ws.byte_len(),
                                                self.kv_code,
                                                d_pos,
                                                self.idx_top_k_blocks as i32,
                                                use_sp_i32,
                                                n_splits,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_sparse_attn_graph",
                                    )?;
                                }
                            } else {
                                if self.kv_type == KvCacheType::TurboQuant4 {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_prep_and_store_turbo4(
                                                self.d_qsa_q_full.as_ptr(),
                                                self.d_qsa_k.as_ptr(),
                                                self.d_qsa_v.as_ptr(),
                                                qsa.attn_q_norm.as_f32_ptr(),
                                                qsa.attn_k_norm.as_f32_ptr(),
                                                std::ptr::null(),
                                                self.d_tq_params.as_ptr(),
                                                self.d_qsa_q_rot.as_mut_ptr(),
                                                self.d_qsa_q_proj.as_mut_ptr(),
                                                self.d_qsa_gate.as_mut_ptr(),
                                                k_cache_ptr,
                                                v_cache_ptr,
                                                m_i32,
                                                base_pos as i32,
                                                eps,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_prep_and_store_turbo4",
                                    )?;
                                    // Indexer-only prep + 4-token pooling + partial tail (q_full == NULL).
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_prep_and_store(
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
                                                self.d_qsa_idx_q.as_ptr(),
                                                idx_k_raw_dst,
                                                qsa.indexer_q_norm.as_f32_ptr(),
                                                qsa.indexer_k_norm.as_f32_ptr(),
                                                self.d_qsa_idx_q_rot.as_mut_ptr(),
                                                idx_cache_ptr,
                                                idx_tail_ptr,
                                                self.idx_kv_code,
                                                self.idx_kv_code,
                                                m_i32,
                                                base_pos as i32,
                                                eps,
                                                if update_state { 1 } else { 0 },
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_prep_and_store(idx_only)",
                                    )?;
                                } else {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_prep_and_store(
                                                self.d_qsa_q_full.as_ptr(),
                                                self.d_qsa_k.as_ptr(),
                                                self.d_qsa_v.as_ptr(),
                                                qsa.attn_q_norm.as_f32_ptr(),
                                                qsa.attn_k_norm.as_f32_ptr(),
                                                std::ptr::null(),
                                                self.d_qsa_q_rot.as_mut_ptr(),
                                                self.d_qsa_gate.as_mut_ptr(),
                                                k_cache_ptr,
                                                v_cache_ptr,
                                                self.d_qsa_idx_q.as_ptr(),
                                                idx_k_raw_dst,
                                                qsa.indexer_q_norm.as_f32_ptr(),
                                                qsa.indexer_k_norm.as_f32_ptr(),
                                                self.d_qsa_idx_q_rot.as_mut_ptr(),
                                                idx_cache_ptr,
                                                idx_tail_ptr,
                                                self.kv_code,
                                                self.idx_kv_code,
                                                m_i32,
                                                base_pos as i32,
                                                eps,
                                                if update_state { 1 } else { 0 },
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_prep_and_store",
                                    )?;
                                }

                                let (sel_ptr, n_sel_ptr) = if need_sparse && qsa.compress_ratio > 0 {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_indexer_topk(
                                                self.d_qsa_idx_q_rot.as_ptr(),
                                                idx_cache_ptr as *const c_void,
                                                self.d_qsa_sel_blocks.as_mut_ptr(),
                                                self.d_qsa_n_sel.as_mut_ptr(),
                                                self.d_qsa_idx_ws.as_mut_void_ptr(),
                                                self.idx_kv_code,
                                                m_i32,
                                                base_pos as i32,
                                                self.idx_top_k_blocks as i32,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_indexer_topk",
                                    )?;
                                    (
                                        self.d_qsa_sel_blocks.as_ptr(),
                                        self.d_qsa_n_sel.as_ptr(),
                                    )
                                } else {
                                    (std::ptr::null(), std::ptr::null())
                                };

                                if self.kv_type == KvCacheType::TurboQuant4 {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_sparse_attn_turbo4(
                                                self.d_qsa_q_rot.as_ptr(),
                                                self.d_qsa_q_proj.as_ptr(),
                                                self.d_qsa_gate.as_ptr(),
                                                k_cache_ptr as *const c_void,
                                                v_cache_ptr as *const c_void,
                                                sel_ptr,
                                                n_sel_ptr,
                                                self.d_tq_params.as_ptr(),
                                                self.d_qsa_attn_out.as_mut_ptr(),
                                                self.d_qsa_attn_ws.as_mut_void_ptr(),
                                                self.d_qsa_attn_ws.byte_len(),
                                                m_i32,
                                                base_pos as i32,
                                                self.idx_top_k_blocks as i32,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_sparse_attn_turbo4",
                                    )?;
                                } else {
                                    hip_check(
                                        unsafe {
                                            qwen4_qsa_sparse_attn(
                                                self.d_qsa_q_rot.as_ptr(),
                                                self.d_qsa_gate.as_ptr(),
                                                k_cache_ptr as *const c_void,
                                                v_cache_ptr as *const c_void,
                                                sel_ptr,
                                                n_sel_ptr,
                                                self.d_qsa_attn_out.as_mut_ptr(),
                                                self.d_qsa_attn_ws.as_mut_void_ptr(),
                                                self.d_qsa_attn_ws.byte_len(),
                                                self.kv_code,
                                                m_i32,
                                                base_pos as i32,
                                                self.idx_top_k_blocks as i32,
                                                st,
                                            )
                                        },
                                        "qwen4_qsa_sparse_attn",
                                    )?;
                                }
                            }
                        }
                    }
                    self.profiler
                        .mark_end(ProfileStage::QsaIndexerAndAttn, sp_attn, stream);

                    let sp_out = self.profiler.mark_start(stream);
                    let out_q8_opt = if wants_q8_1(qsa.attn_output.dtype) {
                        hip_check(
                            unsafe {
                                qwen4_quantize_x_q8_1(
                                    self.d_qsa_attn_out.as_ptr(),
                                    self.d_x_q8_1.as_mut_void_ptr(),
                                    m_i32,
                                    self.qsa_q_dim as i32,
                                    st,
                                )
                            },
                            "qwen4_quantize_x_q8_1(attn_output)",
                        )?;
                        Some(self.d_x_q8_1.as_void_ptr())
                    } else {
                        None
                    };
                    dispatch_gemm_maybe_q8_1(
                        &qsa.attn_output,
                        self.d_qsa_attn_out.as_ptr(),
                        out_q8_opt,
                        self.d_block_out.as_mut_ptr(),
                        m_i32,
                        embd_i32,
                        self.qsa_q_dim as i32,
                        0,
                        st,
                        "gemm(attn_output)",
                    )?;
                    self.profiler
                        .mark_end(ProfileStage::QsaProj, sp_out, stream);
                }
            }

            // (e) Post-attention Hyper-Connection combine
            let sp = self.profiler.mark_start(stream);
            hip_check(
                unsafe {
                    qwen4_hc_combine(
                        self.d_res_hc.as_mut_ptr(),
                        self.d_block_out.as_ptr(),
                        self.d_inject_w.as_ptr(),
                        m_i32,
                        hc_i32,
                        embd_i32,
                        st,
                    )
                },
                "qwen4_hc_combine(attn)",
            )?;

            // (f) Pre-FFN Hyper-Connection mix (fuses mixed_q8_1 emission for native MoE / shexp!)
            let moe = &layer.moe;
            let ffn_inj = layer
                .hc_ffn
                .inject
                .as_ref()
                .ok_or_else(|| format!("Layer {} missing hc_ffn_inject", layer.layer_idx))?;
            let ffn_wants_q8_1 = use_q8_1_native
                && (self.embd & 31) == 0
                && (moe.ffn_gate_exps.dtype.is_abyss_native()
                    || moe.ffn_gate_shexp.dtype.is_abyss_native());
            let ffn_mixed_q8_out = if ffn_wants_q8_1 {
                self.d_x_q8_1.as_mut_void_ptr()
            } else {
                std::ptr::null_mut()
            };
            hip_check(
                unsafe {
                    qwen4_hc_mix_q8_1(
                        self.d_res_hc.as_ptr(),
                        layer.hc_ffn.norm.as_f32_ptr(),
                        layer.hc_ffn.down.dev_ptr,
                        layer.hc_ffn.down.dtype_id(),
                        layer.hc_ffn.up.dev_ptr,
                        layer.hc_ffn.up.dtype_id(),
                        ffn_inj.dev_ptr,
                        ffn_inj.dtype_id(),
                        self.d_mixed.as_mut_ptr(),
                        ffn_mixed_q8_out,
                        self.d_inject_w.as_mut_ptr(),
                        self.d_hc_ws.as_mut_void_ptr(),
                        m_i32,
                        hc_i32,
                        embd_i32,
                        hc_lr_i32,
                        eps,
                        st,
                    )
                },
                "qwen4_hc_mix_q8_1(ffn)",
            )?;
            self.profiler
                .mark_end(ProfileStage::HcMixCombine, sp, stream);

            // (g) 512x top-10 MoE router + grouped gate/up SwiGLU + shared expert + down accum
            let sp_r = self.profiler.mark_start(stream);
            hip_check(
                unsafe {
                    qwen4_moe_router_topk(
                        self.d_mixed.as_ptr(),
                        moe.ffn_gate_inp.dev_ptr,
                        moe.ffn_gate_inp.dtype_id(),
                        self.d_moe_expert_ids.as_mut_ptr(),
                        self.d_moe_expert_weights.as_mut_ptr(),
                        self.d_moe_unique_experts.as_mut_ptr(),
                        self.d_moe_offsets.as_mut_ptr(),
                        self.d_moe_pair_tokens.as_mut_ptr(),
                        self.d_moe_pair_slots.as_mut_ptr(),
                        self.d_moe_n_unique.as_mut_ptr(),
                        self.d_moe_router_ws.as_mut_void_ptr(),
                        m_i32,
                        embd_i32,
                        self.n_experts as i32,
                        self.n_experts_used as i32,
                        1,   // norm_topk_prob = true
                        0.0, // unscaled
                        st,
                    )
                },
                "qwen4_moe_router_topk",
            )?;
            self.profiler
                .mark_end(ProfileStage::MoeRouter, sp_r, stream);

            // Reuse fused Q8_1 emitted by pre-FFN qwen4_hc_mix_q8_1 (0 extra quantize launch!)
            let ffn_q8_opt = if ffn_wants_q8_1 {
                Some(self.d_x_q8_1.as_void_ptr())
            } else {
                None
            };
            let use_native_moe_h_q8 = self.use_q8_1_decode
                && !is_prefill
                && m <= MAX_VERIFY_M
                && (self.moe_ff & 31) == 0
                && moe.ffn_gate_exps.dtype.is_abyss_native()
                && moe.ffn_gate_exps.dtype == moe.ffn_up_exps.dtype
                && moe.ffn_down_exps.dtype.is_abyss_native();
            let use_gguf_moe_h_q8 = self.use_q8_1_decode
                && self.use_gguf_moe_h_q8
                && !is_prefill
                && m <= MAX_VERIFY_M
                && (self.moe_ff & 31) == 0
                && !moe.ffn_gate_exps.dtype.is_abyss_native()
                && moe.ffn_gate_exps.dtype == moe.ffn_up_exps.dtype
                && gguf_moe_down_supports_q8_1(moe.ffn_down_exps.dtype);

            let sp_gu = self.profiler.mark_start(stream);
            if use_native_moe_h_q8 {
                let (x_any, x_is_q8) = if let Some(xq8) = ffn_q8_opt {
                    (xq8, 1i32)
                } else {
                    (self.d_mixed.as_void_ptr(), 0i32)
                };
                hip_check(
                    unsafe {
                        qwen4_native_moe_gate_up_swiglu_to_q8_1(
                            moe.ffn_gate_exps.dev_ptr,
                            moe.ffn_gate_exps.dtype_id(),
                            moe.ffn_up_exps.dev_ptr,
                            moe.ffn_up_exps.dtype_id(),
                            x_any,
                            x_is_q8,
                            self.d_moe_unique_experts.as_ptr(),
                            self.d_moe_offsets.as_ptr(),
                            self.d_moe_pair_tokens.as_ptr(),
                            self.d_moe_pair_slots.as_ptr(),
                            self.d_moe_n_unique.as_ptr(),
                            self.d_moe_h_q8_1.as_mut_void_ptr(),
                            m_i32,
                            self.moe_ff as i32,
                            embd_i32,
                            self.n_experts as i32,
                            self.n_experts_used as i32,
                            st,
                        )
                    },
                    "qwen4_native_moe_gate_up_swiglu_to_q8_1",
                )?;
            } else if use_gguf_moe_h_q8 {
                hip_check(
                    unsafe {
                        qwen4_moe_gate_up_swiglu_to_q8_1(
                            moe.ffn_gate_exps.dev_ptr,
                            moe.ffn_gate_exps.dtype_id(),
                            moe.ffn_up_exps.dev_ptr,
                            moe.ffn_up_exps.dtype_id(),
                            self.d_mixed.as_ptr(),
                            self.d_moe_unique_experts.as_ptr(),
                            self.d_moe_offsets.as_ptr(),
                            self.d_moe_pair_tokens.as_ptr(),
                            self.d_moe_pair_slots.as_ptr(),
                            self.d_moe_n_unique.as_ptr(),
                            self.d_moe_h_q8_1.as_mut_void_ptr(),
                            m_i32,
                            self.moe_ff as i32,
                            embd_i32,
                            self.n_experts as i32,
                            self.n_experts_used as i32,
                            st,
                        )
                    },
                    "qwen4_moe_gate_up_swiglu_to_q8_1",
                )?;
            } else {
                dispatch_moe_gate_up_swiglu(
                    &moe.ffn_gate_exps,
                    &moe.ffn_up_exps,
                    self.d_mixed.as_ptr(),
                    ffn_q8_opt,
                    self.d_moe_unique_experts.as_ptr(),
                    self.d_moe_offsets.as_ptr(),
                    self.d_moe_pair_tokens.as_ptr(),
                    self.d_moe_pair_slots.as_ptr(),
                    self.d_moe_n_unique.as_ptr(),
                    self.d_moe_h.as_mut_ptr(),
                    m_i32,
                    self.moe_ff as i32,
                    embd_i32,
                    self.n_experts as i32,
                    self.n_experts_used as i32,
                    st,
                    "moe_gate_up_swiglu",
                )?;
            }
            self.profiler
                .mark_end(ProfileStage::MoeGateUp, sp_gu, stream);

            // Shared expert: dedicated fused native Q8_1 kernel when Abyss-Native (0 CSR & 0 quantize launch!),
            // or static 1-expert schedule for standard GGUFs / prefill.
            let sp_sh = self.profiler.mark_start(stream);
            let use_native_shexp_fused = self.use_q8_1_decode
                && !is_prefill
                && m <= MAX_VERIFY_M
                && (self.shexp_ff & 31) == 0
                && ffn_q8_opt.is_some()
                && moe.ffn_gate_shexp.dtype.is_abyss_native()
                && moe.ffn_gate_shexp.dtype == moe.ffn_up_shexp.dtype;
            if use_native_shexp_fused {
                let x_q8 = ffn_q8_opt.unwrap();
                if wants_q8_1(moe.ffn_down_shexp.dtype) {
                    hip_check(
                        unsafe {
                            qwen4_native_shexp_gate_up_swiglu_q8_1(
                                moe.ffn_gate_shexp.dev_ptr,
                                moe.ffn_gate_shexp.dtype_id(),
                                moe.ffn_up_shexp.dev_ptr,
                                moe.ffn_up_shexp.dtype_id(),
                                x_q8,
                                self.d_shexp_h_q8_1.as_mut_void_ptr(),
                                std::ptr::null_mut(),
                                m_i32,
                                self.shexp_ff as i32,
                                embd_i32,
                                st,
                            )
                        },
                        "qwen4_native_shexp_gate_up_swiglu_q8_1",
                    )?;
                    dispatch_gemm_maybe_q8_1(
                        &moe.ffn_down_shexp,
                        std::ptr::null(),
                        Some(self.d_shexp_h_q8_1.as_void_ptr()),
                        self.d_shexp_out.as_mut_ptr(),
                        m_i32,
                        embd_i32,
                        self.shexp_ff as i32,
                        0,
                        st,
                        "gemm(ffn_down_shexp_q8_1)",
                    )?;
                } else {
                    hip_check(
                        unsafe {
                            qwen4_native_shexp_gate_up_swiglu_q8_1(
                                moe.ffn_gate_shexp.dev_ptr,
                                moe.ffn_gate_shexp.dtype_id(),
                                moe.ffn_up_shexp.dev_ptr,
                                moe.ffn_up_shexp.dtype_id(),
                                x_q8,
                                std::ptr::null_mut(),
                                self.d_shexp_h.as_mut_ptr(),
                                m_i32,
                                self.shexp_ff as i32,
                                embd_i32,
                                st,
                            )
                        },
                        "qwen4_native_shexp_gate_up_swiglu_q8_1(f32)",
                    )?;
                    dispatch_gemm_f32(
                        &moe.ffn_down_shexp,
                        self.d_shexp_h.as_ptr(),
                        self.d_shexp_out.as_mut_ptr(),
                        m_i32,
                        embd_i32,
                        self.shexp_ff as i32,
                        0,
                        st,
                        "gemm(ffn_down_shexp)",
                    )?;
                }
            } else {
                dispatch_moe_gate_up_swiglu(
                    &moe.ffn_gate_shexp,
                    &moe.ffn_up_shexp,
                    self.d_mixed.as_ptr(),
                    ffn_q8_opt,
                    self.d_shexp_unique.as_ptr(),
                    shexp_offsets_ptr,
                    self.d_shexp_pair_tokens.as_ptr(),
                    self.d_shexp_pair_slots.as_ptr(),
                    self.d_shexp_n_unique.as_ptr(),
                    self.d_shexp_h.as_mut_ptr(),
                    m_i32,
                    self.shexp_ff as i32,
                    embd_i32,
                    1,
                    1,
                    st,
                    "moe_gate_up_swiglu(shexp)",
                )?;
                let sh_down_q8_opt = if wants_q8_1(moe.ffn_down_shexp.dtype) {
                    hip_check(
                        unsafe {
                            qwen4_quantize_x_q8_1(
                                self.d_shexp_h.as_ptr(),
                                self.d_x_q8_1.as_mut_void_ptr(),
                                m_i32,
                                self.shexp_ff as i32,
                                st,
                            )
                        },
                        "qwen4_quantize_x_q8_1(ffn_down_shexp)",
                    )?;
                    Some(self.d_x_q8_1.as_void_ptr())
                } else {
                    None
                };
                dispatch_gemm_maybe_q8_1(
                    &moe.ffn_down_shexp,
                    self.d_shexp_h.as_ptr(),
                    sh_down_q8_opt,
                    self.d_shexp_out.as_mut_ptr(),
                    m_i32,
                    embd_i32,
                    self.shexp_ff as i32,
                    0,
                    st,
                    "gemm(ffn_down_shexp)",
                )?;
            }
            self.profiler
                .mark_end(ProfileStage::ShexpProj, sp_sh, stream);

            // Routed MoE down projection + weighted reduce + fused sigmoid(shexp_gate) * shexp_out
            let sp_dn = self.profiler.mark_start(stream);
            let moe_down_ws_ptr = if self.use_moe_atomic_down {
                std::ptr::null_mut()
            } else {
                self.d_moe_down_ws.as_mut_void_ptr()
            };
            if use_native_moe_h_q8 {
                hip_check(
                    unsafe {
                        qwen4_native_moe_down_accum_q8_1(
                            moe.ffn_down_exps.dev_ptr,
                            moe.ffn_down_exps.dtype_id(),
                            self.d_moe_h_q8_1.as_void_ptr(),
                            self.d_moe_expert_weights.as_ptr(),
                            self.d_moe_unique_experts.as_ptr(),
                            self.d_moe_offsets.as_ptr(),
                            self.d_moe_pair_tokens.as_ptr(),
                            self.d_moe_pair_slots.as_ptr(),
                            self.d_moe_n_unique.as_ptr(),
                            self.d_mixed.as_ptr(),
                            moe.ffn_gate_inp_shexp.dev_ptr,
                            moe.ffn_gate_inp_shexp.dtype_id(),
                            self.d_shexp_out.as_ptr(),
                            self.d_block_out.as_mut_ptr(),
                            moe_down_ws_ptr,
                            m_i32,
                            embd_i32,
                            self.moe_ff as i32,
                            self.n_experts as i32,
                            self.n_experts_used as i32,
                            st,
                        )
                    },
                    "qwen4_native_moe_down_accum_q8_1",
                )?;
            } else if use_gguf_moe_h_q8 {
                hip_check(
                    unsafe {
                        qwen4_moe_down_accum_q8_1(
                            moe.ffn_down_exps.dev_ptr,
                            moe.ffn_down_exps.dtype_id(),
                            self.d_moe_h_q8_1.as_void_ptr(),
                            self.d_moe_expert_weights.as_ptr(),
                            self.d_moe_unique_experts.as_ptr(),
                            self.d_moe_offsets.as_ptr(),
                            self.d_moe_pair_tokens.as_ptr(),
                            self.d_moe_pair_slots.as_ptr(),
                            self.d_moe_n_unique.as_ptr(),
                            self.d_mixed.as_ptr(),
                            moe.ffn_gate_inp_shexp.dev_ptr,
                            moe.ffn_gate_inp_shexp.dtype_id(),
                            self.d_shexp_out.as_ptr(),
                            self.d_block_out.as_mut_ptr(),
                            moe_down_ws_ptr,
                            m_i32,
                            embd_i32,
                            self.moe_ff as i32,
                            self.n_experts as i32,
                            self.n_experts_used as i32,
                            st,
                        )
                    },
                    "qwen4_moe_down_accum_q8_1",
                )?;
            } else {
                dispatch_moe_down_accum(
                    &moe.ffn_down_exps,
                    self.d_moe_h.as_ptr(),
                    self.d_moe_expert_weights.as_ptr(),
                    self.d_moe_unique_experts.as_ptr(),
                    self.d_moe_offsets.as_ptr(),
                    self.d_moe_pair_tokens.as_ptr(),
                    self.d_moe_pair_slots.as_ptr(),
                    self.d_moe_n_unique.as_ptr(),
                    self.d_mixed.as_ptr(),
                    &moe.ffn_gate_inp_shexp,
                    self.d_shexp_out.as_ptr(),
                    self.d_block_out.as_mut_ptr(),
                    self.d_moe_down_ws.as_mut_void_ptr(),
                    m_i32,
                    embd_i32,
                    self.moe_ff as i32,
                    self.n_experts as i32,
                    self.n_experts_used as i32,
                    st,
                    "moe_down_accum",
                )?;
            }
            self.profiler
                .mark_end(ProfileStage::MoeDownShexp, sp_dn, stream);

            // (h) Post-FFN Hyper-Connection combine
            let sp_hc = self.profiler.mark_start(stream);
            hip_check(
                unsafe {
                    qwen4_hc_combine(
                        self.d_res_hc.as_mut_ptr(),
                        self.d_block_out.as_ptr(),
                        self.d_inject_w.as_ptr(),
                        m_i32,
                        hc_i32,
                        embd_i32,
                        st,
                    )
                },
                "qwen4_hc_combine(ffn)",
            )?;
            self.profiler
                .mark_end(ProfileStage::HcMixCombine, sp_hc, stream);
        }

        if !ple_staged {
            // Defensive: if a model has ple_table but no layer had ple=Some, still release h2d_slot.
            self.ev_h2d[h2d_slot].record(stream)?;
            self.h2d_recorded[h2d_slot] = true;
            self.h2d_slot ^= 1;
        }

        Ok(())
    }

    /// Runs a prefill chunk (`1..=MAX_PREFILL_CHUNK` tokens), advancing `self.n_past` and
    /// updating all KV / DeltaNet / PLE states in-place.
    /// When `sample_last` is `Some(...)`, computes final output HC mix + LM head on ONLY the
    /// last token of the chunk and returns the sampled first token.
    pub fn forward_prefill_chunk(
        &mut self,
        weights: &FlashNextWeights,
        tokens: &[u32],
        capture_features: bool,
        sample_last: Option<(&ExtendedSamplingParams, &[u32], &mut PhiloxRng)>,
        stream: &HipStream,
    ) -> Result<Option<u32>, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, tokens, capture_features, sample_last, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let m = tokens.len();
            if m == 0 {
                return Ok(None);
            }
            if m > self.prefill_cap {
                return Err(format!(
                    "Prefill chunk {} exceeds prefill_cap {}",
                    m, self.prefill_cap
                ));
            }
            if self.n_past + m > self.max_kv_slots {
                return Err(format!(
                    "KV cache overflow during prefill: n_past={} + m={} > max_kv_slots={}",
                    self.n_past, m, self.max_kv_slots
                ));
            }

            let base_pos = self.n_past;
            self.profiler.begin_round();
            let slot = self.stage_embed_h2d(weights, tokens, stream)?;
            self.run_layers(
                weights,
                tokens,
                slot,
                base_pos,
                true,
                true,
                capture_features,
                stream,
            )?;
            self.n_past += m;
            self.update_ple_prev_tokens(tokens);

            let Some((sampling, recent_tokens, rng)) = sample_last else {
                if self.profiler.enabled {
                    stream.sync()?;
                    self.profiler.finish_round();
                }
                return Ok(None);
            };

            let st = stream.raw();
            let last_hc_ptr = unsafe { self.d_res_hc.as_ptr().add((m - 1) * self.hc_dim) };
            let sp_hc = self.profiler.mark_start(stream);
            hip_check(
                unsafe {
                    qwen4_output_hc_mix(
                        last_hc_ptr,
                        weights.output_hc.norm.as_f32_ptr(),
                        weights.output_hc.down.dev_ptr,
                        weights.output_hc.down.dtype_id(),
                        weights.output_hc.up.dev_ptr,
                        weights.output_hc.up.dtype_id(),
                        self.d_final_embd.as_mut_ptr(),
                        self.d_hc_ws.as_mut_void_ptr(),
                        1,
                        self.hc_count as i32,
                        self.embd as i32,
                        self.hc_low_rank as i32,
                        weights.spec.rms_norm_eps,
                        st,
                    )
                },
                "qwen4_output_hc_mix(prefill)",
            )?;
            self.profiler
                .mark_end(ProfileStage::HcMixCombine, sp_hc, stream);

            let sp_lm = self.profiler.mark_start(stream);
            if sampling.is_fast_gpu_greedy() {
                dispatch_lm_head_logits(
                    &weights.output_weight,
                    self.d_final_embd.as_ptr(),
                    std::ptr::null_mut(),
                    self.d_argmax_id.as_mut_ptr(),
                    self.d_argmax_val.as_mut_ptr(),
                    self.d_lm_ws.as_mut_void_ptr(),
                    1,
                    self.vocab as i32,
                    self.embd as i32,
                    st,
                    "lm_head(prefill_argmax)",
                )?;
                self.profiler
                    .mark_end(ProfileStage::LmHead, sp_lm, stream);
                self.d_argmax_id
                    .copy_to_host_async(&mut self.pinned_argmax_id.as_mut_slice()[..1], stream)?;
                stream.sync()?;
                self.profiler.finish_round();
                Ok(Some(self.pinned_argmax_id.as_slice()[0]))
            } else {
                dispatch_lm_head_logits(
                    &weights.output_weight,
                    self.d_final_embd.as_ptr(),
                    self.d_logits.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    1,
                    self.vocab as i32,
                    self.embd as i32,
                    st,
                    "lm_head(prefill_full)",
                )?;
                self.profiler
                    .mark_end(ProfileStage::LmHead, sp_lm, stream);
                self.d_logits.copy_to_host_async(
                    &mut self.pinned_logits.as_mut_slice()[..self.vocab],
                    stream,
                )?;
                stream.sync()?;
                self.profiler.finish_round();
                let logits = &mut self.pinned_logits.as_mut_slice()[..self.vocab];
                let dist = TopPDistribution::from_logits_ext_mut(logits, sampling, recent_tokens);
                Ok(Some(dist.sample(rng)))
            }
        }
    }

    #[cfg(abyss_rocm)]
    fn run_output_and_lm_head_m1(
        &mut self,
        weights: &FlashNextWeights,
        fast_gpu_greedy: bool,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let sp_hc = self.profiler.mark_start(stream);
        hip_check(
            unsafe {
                qwen4_output_hc_mix(
                    self.d_res_hc.as_ptr(),
                    weights.output_hc.norm.as_f32_ptr(),
                    weights.output_hc.down.dev_ptr,
                    weights.output_hc.down.dtype_id(),
                    weights.output_hc.up.dev_ptr,
                    weights.output_hc.up.dtype_id(),
                    self.d_final_embd.as_mut_ptr(),
                    self.d_hc_ws.as_mut_void_ptr(),
                    1,
                    self.hc_count as i32,
                    self.embd as i32,
                    self.hc_low_rank as i32,
                    weights.spec.rms_norm_eps,
                    st,
                )
            },
            "qwen4_output_hc_mix(decode)",
        )?;
        self.profiler
            .mark_end(ProfileStage::HcMixCombine, sp_hc, stream);

        let sp_lm = self.profiler.mark_start(stream);
        if fast_gpu_greedy {
            dispatch_lm_head_logits(
                &weights.output_weight,
                self.d_final_embd.as_ptr(),
                std::ptr::null_mut(),
                self.d_argmax_id.as_mut_ptr(),
                self.d_argmax_val.as_mut_ptr(),
                self.d_lm_ws.as_mut_void_ptr(),
                1,
                self.vocab as i32,
                self.embd as i32,
                st,
                "lm_head(decode_argmax)",
            )?;
        } else {
            dispatch_lm_head_logits(
                &weights.output_weight,
                self.d_final_embd.as_ptr(),
                self.d_logits.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                1,
                self.vocab as i32,
                self.embd as i32,
                st,
                "lm_head(decode_full)",
            )?;
        }
        self.profiler
            .mark_end(ProfileStage::LmHead, sp_lm, stream);
        Ok(())
    }

    /// Fast serial `M = 1` decode step (in-place state update, zero extra commit launch!).
    /// Uses 2-part replayable HIP Graph capture (`L0` + `L1..47 + LM`, keeping CPU Layer-1 PLE
    /// gather 100% overlapped behind `L0`!) when `ABYSS_FLASH_HIP_GRAPH != 0` and profiling is off.
    /// Uses zero-DRAM-write fused GPU argmax when `sampling.is_fast_gpu_greedy()`.
    pub fn forward_decode_one(
        &mut self,
        weights: &FlashNextWeights,
        token: u32,
        sampling: &ExtendedSamplingParams,
        recent_tokens: &[u32],
        rng: &mut PhiloxRng,
        capture_features: bool,
        stream: &HipStream,
    ) -> Result<u32, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, token, sampling, recent_tokens, rng, capture_features, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            if self.n_past + 1 > self.max_kv_slots {
                return Err(format!(
                    "KV cache overflow during decode: n_past={} >= max_kv_slots={}",
                    self.n_past, self.max_kv_slots
                ));
            }
            let base_pos = self.n_past;
            let fast_gpu_greedy = sampling.is_fast_gpu_greedy();

            // 2-Graph replayable M=1 fast path:
            //   1. Async H2D embed + 4B step_pos -> Launch graph_l0 (hc_init + Layer 0)
            //   2. Overlapped CPU Layer-1 PLE trigram hash/NVMe gather + 10 KiB async H2D
            //   3. Launch graph_rest (Layers 1..47 + output_hc_mix + LM head argmax/logits)
            let can_graph = self.use_hip_graph
                && !self.profiler.enabled
                && weights.layers.len() >= 2
                && weights.layers[0].ple.is_none();

            if can_graph {
                let bucket = DecodeGraphBucket::for_pos(base_pos, self.idx_top_k_blocks);
                if bucket.use_sparse() {
                    self.ensure_idx_workspace(1, self.max_idx_blocks, stream)?;
                }
                let slot = self.stage_embed_h2d(weights, &[token], stream)?;
                self.pinned_step_pos[slot].as_mut_slice()[0] = base_pos as i32;
                self.d_step_pos
                    .copy_from_host_async(&self.pinned_step_pos[slot].as_slice()[..1], stream)?;

                let d_pos_ptr = self.d_step_pos.as_ptr();
                let mut l0_done = false;

                // Part A: hc_init + Layer 0
                let need_l0 = match self.graph_l0 {
                    Some((cf, _)) => cf != capture_features,
                    None => true,
                };
                if need_l0 {
                    stream.sync()?;
                    match HipGraphExec::capture(stream, || {
                        self.run_hc_init(1, stream)?;
                        self.run_layers_range(
                            weights,
                            0..1,
                            &[token],
                            slot,
                            base_pos,
                            false,
                            true,
                            capture_features,
                            true,
                            Some((d_pos_ptr, bucket)),
                            stream,
                        )
                    }) {
                        Ok(exec) => {
                            self.graph_l0 = Some((capture_features, exec));
                        }
                        Err(e) => {
                            eprintln!(
                                "[flash-next] HIP Graph L0 capture failed ({}); falling back to eager M=1",
                                e
                            );
                            self.use_hip_graph = false;
                            self.invalidate_decode_graphs();
                        }
                    }
                }
                if let Some((_, ref g0)) = self.graph_l0 {
                    g0.launch(stream)?;
                    l0_done = true;
                }

                // Stage Layer-1 PLE right here so CPU hash+NVMe gather overlaps 100% with GPU L0!
                if l0_done {
                    self.stage_ple_h2d(weights, &[token], slot, stream)?;

                    // Part B: Layers 1..47 + output_hc_mix + LM head
                    let key = DecodeGraphKey {
                        bucket,
                        greedy: fast_gpu_greedy,
                        capture_features,
                    };
                    let need_rest = match self.graph_rest {
                        Some((k, _)) => k != key,
                        None => true,
                    };
                    if need_rest {
                        stream.sync()?;
                        match HipGraphExec::capture(stream, || {
                            self.run_layers_range(
                                weights,
                                1..weights.layers.len(),
                                &[token],
                                slot,
                                base_pos,
                                false,
                                true,
                                capture_features,
                                true,
                                Some((d_pos_ptr, bucket)),
                                stream,
                            )?;
                            self.run_output_and_lm_head_m1(weights, fast_gpu_greedy, stream)
                        }) {
                            Ok(exec) => {
                                self.graph_rest = Some((key, exec));
                            }
                            Err(e) => {
                                eprintln!(
                                    "[flash-next] HIP Graph L1..47 capture failed ({}); falling back to eager M=1",
                                    e
                                );
                                self.use_hip_graph = false;
                                self.invalidate_decode_graphs();
                            }
                        }
                    }
                    if let Some((_, ref gr)) = self.graph_rest {
                        gr.launch(stream)?;
                    } else {
                        // Layer 0 already executed; complete Layers 1..47 + LM head eagerly so state stays exact.
                        self.run_layers_range(
                            weights,
                            1..weights.layers.len(),
                            &[token],
                            slot,
                            base_pos,
                            false,
                            true,
                            capture_features,
                            true,
                            None,
                            stream,
                        )?;
                        self.run_output_and_lm_head_m1(weights, fast_gpu_greedy, stream)?;
                    }
                } else {
                    // L0 capture failed before launching; run full eager pass on already-staged embed.
                    self.run_layers(
                        weights,
                        &[token],
                        slot,
                        base_pos,
                        false,
                        true,
                        capture_features,
                        stream,
                    )?;
                    self.run_output_and_lm_head_m1(weights, fast_gpu_greedy, stream)?;
                }

                self.n_past += 1;
                self.update_ple_prev_tokens(&[token]);
                if fast_gpu_greedy {
                    self.d_argmax_id
                        .copy_to_host_async(&mut self.pinned_argmax_id.as_mut_slice()[..1], stream)?;
                    stream.sync()?;
                    return Ok(self.pinned_argmax_id.as_slice()[0]);
                } else {
                    self.d_logits.copy_to_host_async(
                        &mut self.pinned_logits.as_mut_slice()[..self.vocab],
                        stream,
                    )?;
                    stream.sync()?;
                    let logits = &mut self.pinned_logits.as_mut_slice()[..self.vocab];
                    let dist =
                        TopPDistribution::from_logits_ext_mut(logits, sampling, recent_tokens);
                    return Ok(dist.sample(rng));
                }
            }

            self.profiler.begin_round();
            let slot = self.stage_embed_h2d(weights, &[token], stream)?;
            self.run_layers(
                weights,
                &[token],
                slot,
                base_pos,
                false,
                true,
                capture_features,
                stream,
            )?;
            self.n_past += 1;
            self.update_ple_prev_tokens(&[token]);
            self.run_output_and_lm_head_m1(weights, fast_gpu_greedy, stream)?;

            if fast_gpu_greedy {
                self.d_argmax_id
                    .copy_to_host_async(&mut self.pinned_argmax_id.as_mut_slice()[..1], stream)?;
                stream.sync()?;
                self.profiler.finish_round();
                Ok(self.pinned_argmax_id.as_slice()[0])
            } else {
                self.d_logits.copy_to_host_async(
                    &mut self.pinned_logits.as_mut_slice()[..self.vocab],
                    stream,
                )?;
                stream.sync()?;
                self.profiler.finish_round();
                let logits = &mut self.pinned_logits.as_mut_slice()[..self.vocab];
                let dist = TopPDistribution::from_logits_ext_mut(logits, sampling, recent_tokens);
                Ok(dist.sample(rng))
            }
        }
    }

    /// Rollback-safe linear-chain speculative verify (`1 <= M <= MAX_VERIFY_M`), ready for
    /// Phase 2 DFlash2! Does NOT advance `n_past` or mutate DeltaNet/PLE/QSA-tail state until
    /// `commit_verify_linear(accepted_tokens)` is called.
    pub fn forward_verify_linear(
        &mut self,
        weights: &FlashNextWeights,
        tokens: &[u32],
        capture_features: bool,
        fast_gpu_greedy: bool,
        stream: &HipStream,
    ) -> Result<FlashNextVerifyOutput, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, tokens, capture_features, fast_gpu_greedy, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let m = tokens.len();
            if m == 0 || m > MAX_VERIFY_M {
                return Err(format!(
                    "Verify batch M={} must be in 1..={}",
                    m, MAX_VERIFY_M
                ));
            }
            if self.n_past + m > self.max_kv_slots {
                return Err(format!(
                    "KV cache overflow during verify: n_past={} + m={} > max_kv_slots={}",
                    self.n_past, m, self.max_kv_slots
                ));
            }

            let base_pos = self.n_past;
            self.profiler.begin_round();
            let slot = self.stage_embed_h2d(weights, tokens, stream)?;
            self.run_layers(
                weights,
                tokens,
                slot,
                base_pos,
                false,
                false,
                capture_features,
                stream,
            )?;

            let st = stream.raw();
            let sp_hc = self.profiler.mark_start(stream);
            hip_check(
                unsafe {
                    qwen4_output_hc_mix(
                        self.d_res_hc.as_ptr(),
                        weights.output_hc.norm.as_f32_ptr(),
                        weights.output_hc.down.dev_ptr,
                        weights.output_hc.down.dtype_id(),
                        weights.output_hc.up.dev_ptr,
                        weights.output_hc.up.dtype_id(),
                        self.d_final_embd.as_mut_ptr(),
                        self.d_hc_ws.as_mut_void_ptr(),
                        m as i32,
                        self.hc_count as i32,
                        self.embd as i32,
                        self.hc_low_rank as i32,
                        weights.spec.rms_norm_eps,
                        st,
                    )
                },
                "qwen4_output_hc_mix(verify)",
            )?;
            self.profiler
                .mark_end(ProfileStage::HcMixCombine, sp_hc, stream);

            if fast_gpu_greedy {
                let sp_lm = self.profiler.mark_start(stream);
                dispatch_lm_head_logits(
                    &weights.output_weight,
                    self.d_final_embd.as_ptr(),
                    std::ptr::null_mut(),
                    self.d_argmax_id.as_mut_ptr(),
                    self.d_argmax_val.as_mut_ptr(),
                    self.d_lm_ws.as_mut_void_ptr(),
                    m as i32,
                    self.vocab as i32,
                    self.embd as i32,
                    st,
                    "lm_head(verify_argmax)",
                )?;
                self.profiler
                    .mark_end(ProfileStage::LmHead, sp_lm, stream);
                self.d_argmax_id
                    .copy_to_host_async(&mut self.pinned_argmax_id.as_mut_slice()[..m], stream)?;
                stream.sync()?;
                self.profiler.finish_round();
                Ok(FlashNextVerifyOutput::GreedyIds(
                    self.pinned_argmax_id.as_slice()[..m].to_vec(),
                ))
            } else {
                let elems = m * self.vocab;
                let sp_lm = self.profiler.mark_start(stream);
                dispatch_lm_head_logits(
                    &weights.output_weight,
                    self.d_final_embd.as_ptr(),
                    self.d_logits.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    m as i32,
                    self.vocab as i32,
                    self.embd as i32,
                    st,
                    "lm_head(verify_full)",
                )?;
                self.profiler
                    .mark_end(ProfileStage::LmHead, sp_lm, stream);
                self.d_logits
                    .copy_to_host_async(&mut self.pinned_logits.as_mut_slice()[..elems], stream)?;
                stream.sync()?;
                self.profiler.finish_round();
                Ok(FlashNextVerifyOutput::FullLogits {
                    m,
                    logits: self.pinned_logits.as_slice()[..elems].to_vec(),
                })
            }
        }
    }

    /// Commits `accepted_tokens` (`1..=M`) after `forward_verify_linear` in minimal GPU launches
    /// (batched 36L DeltaNet conv1d + 36L DeltaNet state + Layer-1 PLE conv + 12L QSA tail).
    pub fn commit_verify_linear(
        &mut self,
        weights: &FlashNextWeights,
        accepted_tokens: &[u32],
        stream: &HipStream,
    ) -> Result<(), String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, accepted_tokens, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let l = accepted_tokens.len();
            if l == 0 || l > MAX_VERIFY_M {
                return Err(format!("Commit length L={} must be in 1..={}", l, MAX_VERIFY_M));
            }
            let st = stream.raw();
            let base_pos = self.n_past;
            let state_f16 = if self.dn_state_is_f16 {
                QWEN4_DN_STATE_F16
            } else {
                QWEN4_DN_STATE_F32
            };
            let state_layer_stride_elems =
                self.dn_state_layer_bytes / if self.dn_state_is_f16 { 2 } else { 4 };

            // 1. All 36 DeltaNet conv1d histories in 1 launch
            hip_check(
                unsafe {
                    qwen4_deltanet_conv1d_commit_batched(
                        self.dn_conv_hist.as_mut_ptr(),
                        self.dn_qkv_verify.as_ptr(),
                        self.n_dn_layers as i32,
                        self.dn_conv_dim as i32,
                        3 * self.dn_conv_dim,
                        MAX_VERIFY_M * self.dn_conv_dim,
                        l as i32,
                        st,
                    )
                },
                "qwen4_deltanet_conv1d_commit_batched",
            )?;

            // 2. All 36 DeltaNet S states in 1 launch
            hip_check(
                unsafe {
                    qwen4_deltanet_state_commit_batched(
                        self.dn_conv_out_verify.as_ptr(),
                        self.dn_alpha_verify.as_ptr(),
                        self.dn_beta_verify.as_ptr(),
                        self.dn_ssm_dt_ptrs.as_ptr() as *const *const f32,
                        self.dn_ssm_a_ptrs.as_ptr() as *const *const f32,
                        self.dn_states.as_mut_void_ptr(),
                        state_f16,
                        self.n_dn_layers as i32,
                        MAX_VERIFY_M * self.dn_conv_dim,
                        MAX_VERIFY_M * self.dn_v_heads,
                        state_layer_stride_elems,
                        l as i32,
                        weights.spec.rms_norm_eps,
                        st,
                    )
                },
                "qwen4_deltanet_state_commit_batched",
            )?;

            // 3. Layer-1 PLE dilated conv history commit
            if weights.spec.has_ple() {
                hip_check(
                    unsafe {
                        qwen4_ple_conv_commit(
                            self.ple_conv_hist.as_mut_ptr(),
                            self.ple_norm_verify.as_ptr(),
                            self.hc_dim as i32,
                            self.ple_conv_hist_len as i32,
                            l as i32,
                            st,
                        )
                    },
                    "qwen4_ple_conv_commit",
                )?;
            }

            // 4. 12L QSA indexer partial tail commit
            for qsa_idx in 0..self.n_qsa_layers {
                let tail_ptr = unsafe {
                    self.qsa_idx_tail
                        .as_mut_ptr()
                        .add(qsa_idx * 3 * self.idx_head_dim)
                };
                let raw_ptr = unsafe {
                    self.qsa_idx_raw_verify
                        .as_ptr()
                        .add(qsa_idx * MAX_VERIFY_M * self.idx_head_dim)
                };
                hip_check(
                    unsafe {
                        qwen4_qsa_idx_tail_commit(
                            tail_ptr,
                            raw_ptr,
                            base_pos as i32,
                            l as i32,
                            st,
                        )
                    },
                    "qwen4_qsa_idx_tail_commit",
                )?;
            }

            self.n_past += l;
            self.update_ple_prev_tokens(accepted_tokens);
            Ok(())
        }
    }

    /// Evaluates exact FP64 negative log-likelihood (`llama-perplexity` compatible) over a single
    /// independent context chunk `tokens[0..n_ctx]`, scoring logits at positions
    /// `p in [score_from_pos .. tokens.len() - 1]` against target token `tokens[p + 1]`.
    /// Uses zero extra GPU VRAM by reusing `d_final_embd` + `d_logits` in batches of `MAX_VERIFY_M`.
    pub fn forward_prefill_eval_nll(
        &mut self,
        weights: &FlashNextWeights,
        tokens: &[u32],
        score_from_pos: usize,
        stream: &HipStream,
    ) -> Result<(f64, f64, usize), String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, tokens, score_from_pos, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let total_len = tokens.len();
            if total_len < 2 || score_from_pos + 1 >= total_len {
                return Ok((0.0, 0.0, 0));
            }
            if total_len > self.max_kv_slots {
                return Err(format!(
                    "PPL chunk len {} exceeds max_kv_slots {}",
                    total_len, self.max_kv_slots
                ));
            }

            self.reset(stream)?;
            let st = stream.raw();
            let chunk_size = resolve_prefill_chunk_size();
            let mut nll_sum = 0.0f64;
            let mut nll_sq_sum = 0.0f64;
            let mut count = 0usize;

            let mut cur = 0usize;
            while cur < total_len {
                let end = (cur + chunk_size).min(total_len);
                let chunk_toks = &tokens[cur..end];
                let m = chunk_toks.len();
                let slot = self.stage_embed_h2d(weights, chunk_toks, stream)?;
                self.run_layers(weights, chunk_toks, slot, cur, true, true, false, stream)?;
                self.n_past += m;
                self.update_ple_prev_tokens(chunk_toks);

                // Score overlapping positions p in [cur..end) where score_from_pos <= p <= total_len - 2
                let score_lo = score_from_pos.max(cur);
                let score_hi = end.min(total_len - 1);
                if score_lo < score_hi {
                    let mut p = score_lo;
                    while p < score_hi {
                        let b = (score_hi - p).min(MAX_VERIFY_M);
                        let local_off = p - cur;
                        let hc_ptr = unsafe { self.d_res_hc.as_ptr().add(local_off * self.hc_dim) };
                        hip_check(
                            unsafe {
                                qwen4_output_hc_mix(
                                    hc_ptr,
                                    weights.output_hc.norm.as_f32_ptr(),
                                    weights.output_hc.down.dev_ptr,
                                    weights.output_hc.down.dtype_id(),
                                    weights.output_hc.up.dev_ptr,
                                    weights.output_hc.up.dtype_id(),
                                    self.d_final_embd.as_mut_ptr(),
                                    self.d_hc_ws.as_mut_void_ptr(),
                                    b as i32,
                                    self.hc_count as i32,
                                    self.embd as i32,
                                    self.hc_low_rank as i32,
                                    weights.spec.rms_norm_eps,
                                    st,
                                )
                            },
                            "qwen4_output_hc_mix(ppl)",
                        )?;
                        dispatch_lm_head_logits(
                            &weights.output_weight,
                            self.d_final_embd.as_ptr(),
                            self.d_logits.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            b as i32,
                            self.vocab as i32,
                            self.embd as i32,
                            st,
                            "lm_head(ppl)",
                        )?;
                        let elems = b * self.vocab;
                        self.d_logits.copy_to_host_async(
                            &mut self.pinned_logits.as_mut_slice()[..elems],
                            stream,
                        )?;
                        stream.sync()?;
                        let logits_slice = &self.pinned_logits.as_slice()[..elems];
                        for r in 0..b {
                            let target_tok = tokens[p + r + 1];
                            let row = &logits_slice[r * self.vocab..(r + 1) * self.vocab];
                            let nll = compute_log_softmax_nll(row, target_tok);
                            nll_sum += nll;
                            nll_sq_sum += nll * nll;
                            count += 1;
                        }
                        p += b;
                    }
                }
                cur = end;
            }

            Ok((nll_sum, nll_sq_sum, count))
        }
    }

    // ========================================================================
    // Paged KV (page_size=64) & Continuous Batched (B <= 8) Execution APIs
    // ========================================================================

    #[cfg(abyss_rocm)]
    fn run_output_and_lm_head_batch(
        &mut self,
        weights: &FlashNextWeights,
        b: usize,
        fast_gpu_greedy: bool,
        run_gpu_top256: bool,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let sp_hc = self.profiler.mark_start(stream);
        hip_check(
            unsafe {
                qwen4_output_hc_mix(
                    self.d_res_hc.as_ptr(),
                    weights.output_hc.norm.as_f32_ptr(),
                    weights.output_hc.down.dev_ptr,
                    weights.output_hc.down.dtype_id(),
                    weights.output_hc.up.dev_ptr,
                    weights.output_hc.up.dtype_id(),
                    self.d_final_embd.as_mut_ptr(),
                    self.d_hc_ws.as_mut_void_ptr(),
                    b as i32,
                    self.hc_count as i32,
                    self.embd as i32,
                    self.hc_low_rank as i32,
                    weights.spec.rms_norm_eps,
                    st,
                )
            },
            "qwen4_output_hc_mix(batch)",
        )?;
        self.profiler
            .mark_end(ProfileStage::HcMixCombine, sp_hc, stream);

        let sp_lm = self.profiler.mark_start(stream);
        if fast_gpu_greedy {
            dispatch_lm_head_logits(
                &weights.output_weight,
                self.d_final_embd.as_ptr(),
                std::ptr::null_mut(),
                self.d_argmax_id.as_mut_ptr(),
                self.d_argmax_val.as_mut_ptr(),
                self.d_lm_ws.as_mut_void_ptr(),
                b as i32,
                self.vocab as i32,
                self.embd as i32,
                st,
                "lm_head(batch_argmax)",
            )?;
        } else {
            dispatch_lm_head_logits(
                &weights.output_weight,
                self.d_final_embd.as_ptr(),
                self.d_logits.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                b as i32,
                self.vocab as i32,
                self.embd as i32,
                st,
                "lm_head(batch_full)",
            )?;
            if run_gpu_top256 {
                hip_check(
                    unsafe {
                        qwen4_logits_sample_top256_batched(
                            self.d_logits.as_ptr(),
                            self.d_sample_params.as_ptr(),
                            self.d_sample_part_max.as_mut_ptr(),
                            self.d_sample_part_argmax.as_mut_ptr(),
                            self.d_sample_out.as_mut_ptr(),
                            b as i32,
                            self.vocab as i32,
                            st,
                        )
                    },
                    "qwen4_logits_sample_top256_batched",
                )?;
            }
        }
        self.profiler
            .mark_end(ProfileStage::LmHead, sp_lm, stream);
        Ok(())
    }

    /// Runs a paged prefill chunk (`1..=prefill_cap` tokens) for `slot_id` starting at `start_pos`.
    /// When `want_logits` is `true`, returns either `PrefillOutput::GreedyToken` (zero-logits fused
    /// GPU argmax when `fast_gpu_greedy == true`) or `PrefillOutput::FullLogits` for the last token.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_chunk_paged(
        &mut self,
        weights: &FlashNextWeights,
        slot_id: usize,
        tokens: &[u32],
        start_pos: usize,
        block_table: &[u32],
        want_logits: bool,
        fast_gpu_greedy: bool,
        capture_features: bool,
        stream: &HipStream,
    ) -> Result<Option<PrefillOutput>, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (
                weights,
                slot_id,
                tokens,
                start_pos,
                block_table,
                want_logits,
                fast_gpu_greedy,
                capture_features,
                stream,
            );
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let m = tokens.len();
            if m == 0 {
                return Ok(None);
            }
            if !self.is_paged_pool {
                return Err("forward_prefill_chunk_paged requires paged pool mode".to_string());
            }
            if slot_id >= self.max_slots {
                return Err(format!(
                    "forward_prefill_chunk_paged: slot_id {} >= max_slots {}",
                    slot_id, self.max_slots
                ));
            }
            if m > self.prefill_cap {
                return Err(format!(
                    "Paged prefill chunk {} exceeds prefill_cap {}",
                    m, self.prefill_cap
                ));
            }
            let total_len = start_pos + m;
            if total_len > block_table.len() * KV_PAGE_SIZE {
                return Err(format!(
                    "Paged prefill end {} exceeds block table capacity {} ({} pages)",
                    total_len,
                    block_table.len() * KV_PAGE_SIZE,
                    block_table.len()
                ));
            }
            if total_len > self.idx_top_k_blocks * 4 + 3 {
                self.ensure_idx_workspace(m.min(QSA_IDX_SLICE_M), total_len / 4, stream)?;
            }

            self.upload_single_block_table(block_table, stream)?;
            let h2d_slot = self.stage_embed_h2d(weights, tokens, stream)?;
            self.run_hc_init(m, stream)?;
            self.run_layers_range_with_mode(
                weights,
                0..weights.layers.len(),
                tokens,
                h2d_slot,
                FlashNextDispatchMode::SingleSeqPaged {
                    slot_id,
                    base_pos: start_pos,
                },
                true,
                true,
                capture_features,
                weights.ple_table.is_none(),
                stream,
            )?;
            self.update_ple_prev_tokens_slot(slot_id, tokens);

            if !want_logits {
                return Ok(None);
            }

            let st = stream.raw();
            let last_hc_ptr = unsafe { self.d_res_hc.as_ptr().add((m - 1) * self.hc_dim) };
            hip_check(
                unsafe {
                    qwen4_output_hc_mix(
                        last_hc_ptr,
                        weights.output_hc.norm.as_f32_ptr(),
                        weights.output_hc.down.dev_ptr,
                        weights.output_hc.down.dtype_id(),
                        weights.output_hc.up.dev_ptr,
                        weights.output_hc.up.dtype_id(),
                        self.d_final_embd.as_mut_ptr(),
                        self.d_hc_ws.as_mut_void_ptr(),
                        1,
                        self.hc_count as i32,
                        self.embd as i32,
                        self.hc_low_rank as i32,
                        weights.spec.rms_norm_eps,
                        st,
                    )
                },
                "qwen4_output_hc_mix(paged_prefill)",
            )?;
            if fast_gpu_greedy {
                dispatch_lm_head_logits(
                    &weights.output_weight,
                    self.d_final_embd.as_ptr(),
                    std::ptr::null_mut(),
                    self.d_argmax_id.as_mut_ptr(),
                    self.d_argmax_val.as_mut_ptr(),
                    self.d_lm_ws.as_mut_void_ptr(),
                    1,
                    self.vocab as i32,
                    self.embd as i32,
                    st,
                    "lm_head(paged_prefill_argmax)",
                )?;
                self.d_argmax_id
                    .copy_to_host_async(&mut self.pinned_argmax_id.as_mut_slice()[..1], stream)?;
                stream.sync()?;
                Ok(Some(PrefillOutput::GreedyToken(
                    self.pinned_argmax_id.as_slice()[0],
                )))
            } else {
                dispatch_lm_head_logits(
                    &weights.output_weight,
                    self.d_final_embd.as_ptr(),
                    self.d_logits.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    1,
                    self.vocab as i32,
                    self.embd as i32,
                    st,
                    "lm_head(paged_prefill)",
                )?;
                self.d_logits.copy_to_host_async(
                    &mut self.pinned_logits.as_mut_slice()[..self.vocab],
                    stream,
                )?;
                stream.sync()?;
                Ok(Some(PrefillOutput::FullLogits(
                    self.pinned_logits.as_slice()[..self.vocab].to_vec(),
                )))
            }
        }
    }

    /// Unified 2-Graph (`batched_graphs_l0` + overlapped parallel NVMe PLE gather +
    /// `batched_graphs_rest`) `B = 1..=8` paged decode core with HIP-Graph-safe exact GPU Top-256
    /// stochastic sampling!
    #[cfg(abyss_rocm)]
    #[allow(clippy::too_many_arguments)]
    fn run_batched_paged_decode_core(
        &mut self,
        weights: &FlashNextWeights,
        tokens: &[u32],
        slot_ids_usize: &[usize],
        h2d_slot: usize,
        use_sparse: bool,
        fixed_n_splits: i32,
        all_fast_greedy: bool,
        capture_features: bool,
        samplings: &[ExtendedSamplingParams],
        recent_tokens: &[&[u32]],
        rngs: &mut [&mut PhiloxRng],
        stream: &HipStream,
    ) -> Result<Vec<u32>, String> {
        let b = tokens.len();
        if !all_fast_greedy {
            let sp = self.pinned_sample_params.as_mut_slice();
            for i in 0..b {
                let (t, delta) = gpu_top256_row_params(&samplings[i]);
                sp[i * 2] = t;
                sp[i * 2 + 1] = delta;
            }
            self.d_sample_params.copy_from_host_async(
                &self.pinned_sample_params.as_slice()[..b * 2],
                stream,
            )?;
        }

        let can_graph = self.use_hip_graph
            && !self.profiler.enabled
            && weights.layers.len() >= 2
            && weights.layers[0].ple.is_none()
            && matches!(weights.layers[0].attn, FlashNextAttnKind::DeltaNet(_));

        let mode_graph = FlashNextDispatchMode::BatchedPaged {
            use_sparse,
            fixed_n_splits,
            is_graph: true,
        };
        let mode_eager = FlashNextDispatchMode::BatchedPaged {
            use_sparse,
            fixed_n_splits,
            is_graph: false,
        };

        if can_graph {
            let l0_key = (b, capture_features);
            if !self.batched_graphs_l0.contains_key(&l0_key) {
                stream.sync()?;
                if self.batched_graphs_l0.len() >= MAX_CACHED_BATCHED_GRAPHS {
                    self.batched_graphs_l0.clear();
                }
                match HipGraphExec::capture(stream, || {
                    self.run_hc_init(b, stream)?;
                    self.run_layers_range_with_mode(
                        weights,
                        0..1,
                        tokens,
                        h2d_slot,
                        mode_graph,
                        false,
                        true,
                        capture_features,
                        true,
                        stream,
                    )
                }) {
                    Ok(exec) => {
                        self.batched_graphs_l0.insert(l0_key, exec);
                    }
                    Err(e) => {
                        eprintln!(
                            "[flash-next] Paged B={} HIP Graph L0 capture failed ({}); falling back to eager",
                            b, e
                        );
                        self.use_hip_graph = false;
                        self.invalidate_decode_graphs();
                    }
                }
            }

            if let Some(g0) = self.batched_graphs_l0.get(&l0_key) {
                g0.launch(stream)?;
                // Overlap Layer-1 parallel NVMe PLE gather 100% behind GPU Layer 0!
                self.stage_batch_ple_h2d(weights, slot_ids_usize, tokens, h2d_slot, stream)?;

                let rest_key = FlashBatchedGraphKey {
                    batch_size: b,
                    use_sparse,
                    fixed_n_splits,
                    greedy: all_fast_greedy,
                    capture_features,
                };
                if !self.batched_graphs_rest.contains_key(&rest_key) {
                    stream.sync()?;
                    if self.batched_graphs_rest.len() >= MAX_CACHED_BATCHED_GRAPHS {
                        self.batched_graphs_rest.clear();
                    }
                    match HipGraphExec::capture(stream, || {
                        self.run_layers_range_with_mode(
                            weights,
                            1..weights.layers.len(),
                            tokens,
                            h2d_slot,
                            mode_graph,
                            false,
                            true,
                            capture_features,
                            true,
                            stream,
                        )?;
                        self.run_output_and_lm_head_batch(
                            weights,
                            b,
                            all_fast_greedy,
                            true,
                            stream,
                        )
                    }) {
                        Ok(exec) => {
                            self.batched_graphs_rest.insert(rest_key, exec);
                        }
                        Err(e) => {
                            eprintln!(
                                "[flash-next] Paged B={} HIP Graph L1..47 capture failed ({}); falling back to eager",
                                b, e
                            );
                            self.use_hip_graph = false;
                            self.invalidate_decode_graphs();
                        }
                    }
                }
                if let Some(gr) = self.batched_graphs_rest.get(&rest_key) {
                    gr.launch(stream)?;
                } else {
                    self.run_layers_range_with_mode(
                        weights,
                        1..weights.layers.len(),
                        tokens,
                        h2d_slot,
                        mode_eager,
                        false,
                        true,
                        capture_features,
                        true,
                        stream,
                    )?;
                    self.run_output_and_lm_head_batch(weights, b, all_fast_greedy, true, stream)?;
                }
            } else {
                self.run_hc_init(b, stream)?;
                self.run_layers_range_with_mode(
                    weights,
                    0..1,
                    tokens,
                    h2d_slot,
                    mode_eager,
                    false,
                    true,
                    capture_features,
                    true,
                    stream,
                )?;
                self.stage_batch_ple_h2d(weights, slot_ids_usize, tokens, h2d_slot, stream)?;
                self.run_layers_range_with_mode(
                    weights,
                    1..weights.layers.len(),
                    tokens,
                    h2d_slot,
                    mode_eager,
                    false,
                    true,
                    capture_features,
                    true,
                    stream,
                )?;
                self.run_output_and_lm_head_batch(weights, b, all_fast_greedy, true, stream)?;
            }
        } else {
            self.run_hc_init(b, stream)?;
            self.run_layers_range_with_mode(
                weights,
                0..1,
                tokens,
                h2d_slot,
                mode_eager,
                false,
                true,
                capture_features,
                true,
                stream,
            )?;
            self.stage_batch_ple_h2d(weights, slot_ids_usize, tokens, h2d_slot, stream)?;
            self.run_layers_range_with_mode(
                weights,
                1..weights.layers.len(),
                tokens,
                h2d_slot,
                mode_eager,
                false,
                true,
                capture_features,
                true,
                stream,
            )?;
            self.run_output_and_lm_head_batch(weights, b, all_fast_greedy, true, stream)?;
        }

        for i in 0..b {
            self.update_ple_prev_tokens_slot(slot_ids_usize[i], &tokens[i..i + 1]);
        }

        if all_fast_greedy {
            self.d_argmax_id
                .copy_to_host_async(&mut self.pinned_argmax_id.as_mut_slice()[..b], stream)?;
            stream.sync()?;
            Ok(self.pinned_argmax_id.as_slice()[..b].to_vec())
        } else {
            let n_words = b * GPU_TOP256_ROW_WORDS;
            self.d_sample_out
                .copy_to_host_async(&mut self.pinned_sample_out.as_mut_slice()[..n_words], stream)?;
            stream.sync()?;
            let mut out = Vec::with_capacity(b);
            for i in 0..b {
                let fast_tok = {
                    let row_words = &self.pinned_sample_out.as_slice()
                        [i * GPU_TOP256_ROW_WORDS..(i + 1) * GPU_TOP256_ROW_WORDS];
                    sample_from_gpu_top256_row(row_words, &samplings[i], rngs[i])
                };
                let tok = if let Some(t) = fast_tok {
                    t
                } else {
                    self.d_logits.copy_to_host_async_at(
                        i * self.vocab,
                        &mut self.pinned_logits.as_mut_slice()[..self.vocab],
                        stream,
                    )?;
                    stream.sync()?;
                    let row_mut = &mut self.pinned_logits.as_mut_slice()[..self.vocab];
                    sample_token_from_logits(row_mut, &samplings[i], recent_tokens[i], rngs[i])
                };
                out.push(tok);
            }
            Ok(out)
        }
    }

    /// Replayable 2-Graph `B = 1` paged decode fast path!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decode_b1_paged(
        &mut self,
        weights: &FlashNextWeights,
        slot_id: usize,
        token: u32,
        pos: usize,
        block_table: &[u32],
        sampling: &ExtendedSamplingParams,
        recent_tokens: &[u32],
        rng: &mut PhiloxRng,
        capture_features: bool,
        stream: &HipStream,
    ) -> Result<u32, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (
                weights,
                slot_id,
                token,
                pos,
                block_table,
                sampling,
                recent_tokens,
                rng,
                capture_features,
                stream,
            );
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            if !self.is_paged_pool {
                return Err("forward_decode_b1_paged requires paged pool mode".to_string());
            }
            if slot_id >= self.max_slots {
                return Err(format!(
                    "forward_decode_b1_paged: slot_id {} >= max_slots {}",
                    slot_id, self.max_slots
                ));
            }
            if pos + 1 > block_table.len() * KV_PAGE_SIZE {
                return Err(format!(
                    "Paged B=1 decode pos {} exceeds block table capacity {}",
                    pos,
                    block_table.len() * KV_PAGE_SIZE
                ));
            }

            let fast_gpu_greedy = sampling.is_fast_gpu_greedy();
            let bucket = DecodeGraphBucket::for_pos(pos, self.idx_top_k_blocks);
            let use_sparse = bucket.use_sparse();
            let fixed_n_splits = bucket.fixed_n_splits(self.kv_type);
            if use_sparse {
                self.ensure_idx_workspace(MAX_VERIFY_M, self.max_seq_idx_blocks, stream)?;
            }

            self.upload_single_block_table(block_table, stream)?;
            let h2d_slot = self.stage_batch_embd_and_meta_h2d(
                weights,
                &[token],
                &[pos as i32],
                &[slot_id as i32],
                stream,
            )?;
            let samplings = [*sampling];
            let recent = [recent_tokens];
            let mut rngs = [rng];
            let toks = self.run_batched_paged_decode_core(
                weights,
                &[token],
                &[slot_id],
                h2d_slot,
                use_sparse,
                fixed_n_splits,
                fast_gpu_greedy,
                capture_features,
                &samplings,
                &recent,
                &mut rngs,
                stream,
            )?;
            Ok(toks[0])
        }
    }

    /// Rollback-safe `B = 1` paged linear-chain DFlash2 speculative verify (`1 <= M <= 8`).
    /// Does NOT mutate recurrent state for `slot_id` until `commit_verify_linear_slot` is called.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_verify_linear_paged(
        &mut self,
        weights: &FlashNextWeights,
        slot_id: usize,
        tokens: &[u32],
        base_pos: usize,
        block_table: &[u32],
        capture_features: bool,
        fast_gpu_greedy: bool,
        stream: &HipStream,
    ) -> Result<FlashNextVerifyOutput, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (
                weights,
                slot_id,
                tokens,
                base_pos,
                block_table,
                capture_features,
                fast_gpu_greedy,
                stream,
            );
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let m = tokens.len();
            if !self.is_paged_pool {
                return Err("forward_verify_linear_paged requires paged pool mode".to_string());
            }
            if slot_id >= self.max_slots {
                return Err(format!(
                    "forward_verify_linear_paged: slot_id {} >= max_slots {}",
                    slot_id, self.max_slots
                ));
            }
            if m == 0 || m > MAX_VERIFY_M {
                return Err(format!(
                    "Paged verify batch M={} must be in 1..={}",
                    m, MAX_VERIFY_M
                ));
            }
            let total_len = base_pos + m;
            if total_len > block_table.len() * KV_PAGE_SIZE {
                return Err(format!(
                    "Paged verify end {} exceeds block table capacity {}",
                    total_len,
                    block_table.len() * KV_PAGE_SIZE
                ));
            }
            if total_len > self.idx_top_k_blocks * 4 + 3 {
                self.ensure_idx_workspace(m, total_len / 4, stream)?;
            }

            self.upload_single_block_table(block_table, stream)?;
            let h2d_slot = self.stage_embed_h2d(weights, tokens, stream)?;
            self.run_hc_init(m, stream)?;
            self.run_layers_range_with_mode(
                weights,
                0..weights.layers.len(),
                tokens,
                h2d_slot,
                FlashNextDispatchMode::SingleSeqPaged { slot_id, base_pos },
                false,
                false,
                capture_features,
                weights.ple_table.is_none(),
                stream,
            )?;
            self.run_output_and_lm_head_batch(weights, m, fast_gpu_greedy, false, stream)?;

            if fast_gpu_greedy {
                self.d_argmax_id
                    .copy_to_host_async(&mut self.pinned_argmax_id.as_mut_slice()[..m], stream)?;
                stream.sync()?;
                Ok(FlashNextVerifyOutput::GreedyIds(
                    self.pinned_argmax_id.as_slice()[..m].to_vec(),
                ))
            } else {
                let elems = m * self.vocab;
                self.d_logits
                    .copy_to_host_async(&mut self.pinned_logits.as_mut_slice()[..elems], stream)?;
                stream.sync()?;
                Ok(FlashNextVerifyOutput::FullLogits {
                    m,
                    logits: self.pinned_logits.as_slice()[..elems].to_vec(),
                })
            }
        }
    }

    /// Commits `accepted_tokens` (`1..=M`) into active pool slot `slot_id` after
    /// `forward_verify_linear_paged`!
    pub fn commit_verify_linear_slot(
        &mut self,
        weights: &FlashNextWeights,
        slot_id: usize,
        base_pos: usize,
        accepted_tokens: &[u32],
        stream: &HipStream,
    ) -> Result<(), String> {
        self.commit_verify_linear_slot_at(weights, slot_id, base_pos, 0, accepted_tokens, stream)
    }

    /// Commits `accepted_tokens` starting at row `raw_row_offset` of the verify staging buffers
    /// (`raw_row_offset + accepted_tokens.len() <= MAX_VERIFY_M`) into `slot_id` — enables
    /// zero-new-kernel `B = 2` batched `DFlash2` commit!
    pub fn commit_verify_linear_slot_at(
        &mut self,
        weights: &FlashNextWeights,
        slot_id: usize,
        base_pos: usize,
        raw_row_offset: usize,
        accepted_tokens: &[u32],
        stream: &HipStream,
    ) -> Result<(), String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, slot_id, base_pos, raw_row_offset, accepted_tokens, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let l = accepted_tokens.len();
            if slot_id >= self.max_slots {
                return Err(format!(
                    "commit_verify_linear_slot_at: slot_id {} >= max_slots {}",
                    slot_id, self.max_slots
                ));
            }
            if l == 0 || raw_row_offset + l > MAX_VERIFY_M {
                return Err(format!(
                    "Commit offset {} + len {} must be <= {}",
                    raw_row_offset, l, MAX_VERIFY_M
                ));
            }
            let st = stream.raw();
            let state_f16 = if self.dn_state_is_f16 {
                QWEN4_DN_STATE_F16
            } else {
                QWEN4_DN_STATE_F32
            };
            let state_layer_stride_elems =
                self.dn_state_layer_bytes / if self.dn_state_is_f16 { 2 } else { 4 };

            let dn_conv_slot_ptr = unsafe {
                self.dn_conv_hist
                    .as_mut_ptr()
                    .add(slot_id * self.dn_conv_slot_stride_floats)
            };
            let dn_state_slot_ptr = unsafe {
                self.dn_states
                    .as_mut_ptr()
                    .add(slot_id * self.dn_state_slot_stride_bytes) as *mut c_void
            };
            let ple_conv_slot_ptr = unsafe {
                self.ple_conv_hist
                    .as_mut_ptr()
                    .add(slot_id * self.ple_conv_slot_stride_floats)
            };

            let dn_qkv_src = unsafe {
                self.dn_qkv_verify
                    .as_ptr()
                    .add(raw_row_offset * self.dn_conv_dim)
            };
            let dn_conv_out_src = unsafe {
                self.dn_conv_out_verify
                    .as_ptr()
                    .add(raw_row_offset * self.dn_conv_dim)
            };
            let dn_alpha_src = unsafe {
                self.dn_alpha_verify
                    .as_ptr()
                    .add(raw_row_offset * self.dn_v_heads)
            };
            let dn_beta_src = unsafe {
                self.dn_beta_verify
                    .as_ptr()
                    .add(raw_row_offset * self.dn_v_heads)
            };
            let ple_norm_src = unsafe {
                self.ple_norm_verify
                    .as_ptr()
                    .add(raw_row_offset * self.hc_dim)
            };

            // 1. All 36 DeltaNet conv1d histories for slot_id
            hip_check(
                unsafe {
                    qwen4_deltanet_conv1d_commit_batched(
                        dn_conv_slot_ptr,
                        dn_qkv_src,
                        self.n_dn_layers as i32,
                        self.dn_conv_dim as i32,
                        3 * self.dn_conv_dim,
                        MAX_VERIFY_M * self.dn_conv_dim,
                        l as i32,
                        st,
                    )
                },
                "qwen4_deltanet_conv1d_commit_batched(slot)",
            )?;

            // 2. All 36 DeltaNet S states for slot_id
            hip_check(
                unsafe {
                    qwen4_deltanet_state_commit_batched(
                        dn_conv_out_src,
                        dn_alpha_src,
                        dn_beta_src,
                        self.dn_ssm_dt_ptrs.as_ptr() as *const *const f32,
                        self.dn_ssm_a_ptrs.as_ptr() as *const *const f32,
                        dn_state_slot_ptr,
                        state_f16,
                        self.n_dn_layers as i32,
                        MAX_VERIFY_M * self.dn_conv_dim,
                        MAX_VERIFY_M * self.dn_v_heads,
                        state_layer_stride_elems,
                        l as i32,
                        weights.spec.rms_norm_eps,
                        st,
                    )
                },
                "qwen4_deltanet_state_commit_batched(slot)",
            )?;

            // 3. Layer-1 PLE dilated conv history for slot_id
            if weights.spec.has_ple() {
                hip_check(
                    unsafe {
                        qwen4_ple_conv_commit(
                            ple_conv_slot_ptr,
                            ple_norm_src,
                            self.hc_dim as i32,
                            self.ple_conv_hist_len as i32,
                            l as i32,
                            st,
                        )
                    },
                    "qwen4_ple_conv_commit(slot)",
                )?;
            }

            // 4. 12L QSA indexer partial tail for slot_id
            let tail_slot_base = slot_id * self.qsa_idx_tail_slot_stride_floats;
            for qsa_idx in 0..self.n_qsa_layers {
                let tail_ptr = unsafe {
                    self.qsa_idx_tail
                        .as_mut_ptr()
                        .add(tail_slot_base + qsa_idx * 3 * self.idx_head_dim)
                };
                let raw_ptr = unsafe {
                    self.qsa_idx_raw_verify
                        .as_ptr()
                        .add((qsa_idx * MAX_VERIFY_M + raw_row_offset) * self.idx_head_dim)
                };
                hip_check(
                    unsafe {
                        qwen4_qsa_idx_tail_commit(
                            tail_ptr,
                            raw_ptr,
                            base_pos as i32,
                            l as i32,
                            st,
                        )
                    },
                    "qwen4_qsa_idx_tail_commit(slot)",
                )?;
            }

            self.update_ple_prev_tokens_slot(slot_id, accepted_tokens);
            Ok(())
        }
    }

    /// Rollback-safe `B = 2` batched `DFlash2` linear-chain verification (`L0 + L1 <= 8` tokens
    /// across 2 independent sequences verified in ONE shared 48-layer MoE/GEMM/HC pass!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_verify_b2_paged(
        &mut self,
        weights: &FlashNextWeights,
        slot_ids: [usize; 2],
        tokens: [&[u32]; 2],
        base_pos: [usize; 2],
        block_tables: [&[u32]; 2],
        capture_features: bool,
        all_fast_greedy: bool,
        stream: &HipStream,
    ) -> Result<FlashNextVerifyOutput, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (
                weights,
                slot_ids,
                tokens,
                base_pos,
                block_tables,
                capture_features,
                all_fast_greedy,
                stream,
            );
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let l0 = tokens[0].len();
            let l1 = tokens[1].len();
            let m = l0 + l1;
            if !self.is_paged_pool {
                return Err("forward_verify_b2_paged requires paged pool mode".to_string());
            }
            if l0 == 0 || l1 == 0 || m > MAX_VERIFY_M {
                return Err(format!(
                    "forward_verify_b2_paged: invalid lengths ({}, {}) sum={} (max {})",
                    l0, l1, m, MAX_VERIFY_M
                ));
            }
            let mut max_idx_blocks = 0usize;
            for k in 0..2 {
                if slot_ids[k] >= self.max_slots {
                    return Err(format!(
                        "forward_verify_b2_paged: slot_id {} >= max_slots {}",
                        slot_ids[k], self.max_slots
                    ));
                }
                let total_len = base_pos[k] + tokens[k].len();
                if total_len > block_tables[k].len() * KV_PAGE_SIZE {
                    return Err(format!(
                        "forward_verify_b2_paged: seq {} end {} exceeds block table capacity {}",
                        k,
                        total_len,
                        block_tables[k].len() * KV_PAGE_SIZE
                    ));
                }
                if total_len > self.idx_top_k_blocks * 4 + 3 {
                    max_idx_blocks = max_idx_blocks.max(total_len / 4);
                }
            }
            if max_idx_blocks > 0 {
                self.ensure_idx_workspace(MAX_VERIFY_M, max_idx_blocks, stream)?;
            }

            let mut synced = false;
            self.upload_block_table_row(0, block_tables[0], &mut synced, stream)?;
            self.upload_block_table_row(1, block_tables[1], &mut synced, stream)?;

            let mut packed_toks = [0u32; MAX_VERIFY_M];
            packed_toks[..l0].copy_from_slice(tokens[0]);
            packed_toks[l0..m].copy_from_slice(tokens[1]);
            let segs = [
                FlashPackedSegment {
                    slot_id: slot_ids[0],
                    offset: 0,
                    len: l0,
                    base_pos: base_pos[0],
                    bt_row: 0,
                },
                FlashPackedSegment {
                    slot_id: slot_ids[1],
                    offset: l0,
                    len: l1,
                    base_pos: base_pos[1],
                    bt_row: 1,
                },
            ];

            let h2d_slot = self.stage_embed_h2d(weights, &packed_toks[..m], stream)?;
            self.run_hc_init(m, stream)?;
            self.run_layers_range_with_mode(
                weights,
                0..weights.layers.len(),
                &packed_toks[..m],
                h2d_slot,
                FlashNextDispatchMode::PackedPaged {
                    segments: segs.as_ptr(),
                    n_segments: 2,
                },
                false,
                false,
                capture_features,
                weights.ple_table.is_none(),
                stream,
            )?;
            self.run_output_and_lm_head_batch(weights, m, all_fast_greedy, false, stream)?;

            if all_fast_greedy {
                self.d_argmax_id
                    .copy_to_host_async(&mut self.pinned_argmax_id.as_mut_slice()[..m], stream)?;
                stream.sync()?;
                Ok(FlashNextVerifyOutput::GreedyIds(
                    self.pinned_argmax_id.as_slice()[..m].to_vec(),
                ))
            } else {
                let elems = m * self.vocab;
                self.d_logits
                    .copy_to_host_async(&mut self.pinned_logits.as_mut_slice()[..elems], stream)?;
                stream.sync()?;
                Ok(FlashNextVerifyOutput::FullLogits {
                    m,
                    logits: self.pinned_logits.as_slice()[..elems].to_vec(),
                })
            }
        }
    }

    /// Packs `K = 2..=8` prefilling sequences (`sum(len) <= prefill_cap`) into ONE shared
    /// 48-layer MoE/GEMM/HC pass + ONE parallel NVMe PLE gather + ONE batched LM-head pass!
    pub fn forward_prefill_packed_paged(
        &mut self,
        weights: &FlashNextWeights,
        items: &[PackedPrefillItem<'_>],
        stream: &HipStream,
    ) -> Result<Vec<Option<PrefillOutput>>, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, items, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let k = items.len();
            if k == 0 {
                return Ok(Vec::new());
            }
            if !self.is_paged_pool {
                return Err("forward_prefill_packed_paged requires paged pool mode".to_string());
            }
            if k > MAX_VERIFY_M {
                return Err(format!(
                    "forward_prefill_packed_paged: k={} exceeds max {}",
                    k, MAX_VERIFY_M
                ));
            }
            let mut m_total = 0usize;
            let mut max_idx_m = 0usize;
            let mut max_idx_blocks = 0usize;
            for (i, item) in items.iter().enumerate() {
                if item.tokens.is_empty() {
                    return Err(format!("forward_prefill_packed_paged: seg {} empty", i));
                }
                if item.slot_id >= self.max_slots {
                    return Err(format!(
                        "forward_prefill_packed_paged: seg {} slot_id {} >= max_slots {}",
                        i, item.slot_id, self.max_slots
                    ));
                }
                let total_len = item.start_pos + item.tokens.len();
                if total_len > item.block_table.len() * KV_PAGE_SIZE {
                    return Err(format!(
                        "forward_prefill_packed_paged: seg {} end {} exceeds block table capacity {}",
                        i,
                        total_len,
                        item.block_table.len() * KV_PAGE_SIZE
                    ));
                }
                if total_len > self.idx_top_k_blocks * 4 + 3 {
                    max_idx_m = max_idx_m.max(item.tokens.len().min(QSA_IDX_SLICE_M));
                    max_idx_blocks = max_idx_blocks.max(total_len / 4);
                }
                m_total += item.tokens.len();
            }
            if m_total > self.prefill_cap {
                return Err(format!(
                    "forward_prefill_packed_paged: m_total {} exceeds prefill_cap {}",
                    m_total, self.prefill_cap
                ));
            }
            if max_idx_m > 0 {
                self.ensure_idx_workspace(max_idx_m, max_idx_blocks, stream)?;
            }

            let mut synced = false;
            let mut packed_toks = Vec::with_capacity(m_total);
            let mut segs = [FlashPackedSegment {
                slot_id: 0,
                offset: 0,
                len: 0,
                base_pos: 0,
                bt_row: 0,
            }; MAX_VERIFY_M];
            let mut lm_seg_indices = Vec::with_capacity(k);
            let mut any_capture = false;
            let mut off = 0usize;

            for (i, item) in items.iter().enumerate() {
                self.upload_block_table_row(i, item.block_table, &mut synced, stream)?;
                packed_toks.extend_from_slice(item.tokens);
                segs[i] = FlashPackedSegment {
                    slot_id: item.slot_id,
                    offset: off,
                    len: item.tokens.len(),
                    base_pos: item.start_pos,
                    bt_row: i,
                };
                if item.want_logits {
                    lm_seg_indices.push(i);
                }
                if item.draft_slot.is_some() {
                    any_capture = true;
                }
                off += item.tokens.len();
            }

            let h2d_slot = self.stage_embed_h2d(weights, &packed_toks, stream)?;
            self.run_hc_init(m_total, stream)?;
            self.run_layers_range_with_mode(
                weights,
                0..weights.layers.len(),
                &packed_toks,
                h2d_slot,
                FlashNextDispatchMode::PackedPaged {
                    segments: segs.as_ptr(),
                    n_segments: k,
                },
                true,
                true,
                any_capture,
                weights.ple_table.is_none(),
                stream,
            )?;
            for item in items {
                self.update_ple_prev_tokens_slot(item.slot_id, item.tokens);
            }

            let mut results: Vec<Option<PrefillOutput>> = (0..k).map(|_| None).collect();
            if !lm_seg_indices.is_empty() {
                let st = stream.raw();
                let k_lm = lm_seg_indices.len();
                // Compute output_hc_mix for each finishing segment directly into `d_final_embd[lm_idx]`
                // so ONE single LM-head weight read serves ALL finishing subagents!
                for (lm_idx, &seg_idx) in lm_seg_indices.iter().enumerate() {
                    let last_row = segs[seg_idx].offset + segs[seg_idx].len - 1;
                    let last_hc_ptr = unsafe { self.d_res_hc.as_ptr().add(last_row * self.hc_dim) };
                    let dst_embd_ptr =
                        unsafe { self.d_final_embd.as_mut_ptr().add(lm_idx * self.embd) };
                    hip_check(
                        unsafe {
                            qwen4_output_hc_mix(
                                last_hc_ptr,
                                weights.output_hc.norm.as_f32_ptr(),
                                weights.output_hc.down.dev_ptr,
                                weights.output_hc.down.dtype_id(),
                                weights.output_hc.up.dev_ptr,
                                weights.output_hc.up.dtype_id(),
                                dst_embd_ptr,
                                self.d_hc_ws.as_mut_void_ptr(),
                                1,
                                self.hc_count as i32,
                                self.embd as i32,
                                self.hc_low_rank as i32,
                                weights.spec.rms_norm_eps,
                                st,
                            )
                        },
                        "qwen4_output_hc_mix(packed_prefill)",
                    )?;
                }

                let all_fast_greedy = lm_seg_indices.iter().all(|&i| items[i].fast_gpu_greedy);
                if all_fast_greedy {
                    dispatch_lm_head_logits(
                        &weights.output_weight,
                        self.d_final_embd.as_ptr(),
                        std::ptr::null_mut(),
                        self.d_argmax_id.as_mut_ptr(),
                        self.d_argmax_val.as_mut_ptr(),
                        self.d_lm_ws.as_mut_void_ptr(),
                        k_lm as i32,
                        self.vocab as i32,
                        self.embd as i32,
                        st,
                        "lm_head(packed_prefill_argmax)",
                    )?;
                    self.d_argmax_id.copy_to_host_async(
                        &mut self.pinned_argmax_id.as_mut_slice()[..k_lm],
                        stream,
                    )?;
                    stream.sync()?;
                    for (lm_idx, &seg_idx) in lm_seg_indices.iter().enumerate() {
                        results[seg_idx] = Some(PrefillOutput::GreedyToken(
                            self.pinned_argmax_id.as_slice()[lm_idx],
                        ));
                    }
                } else {
                    dispatch_lm_head_logits(
                        &weights.output_weight,
                        self.d_final_embd.as_ptr(),
                        self.d_logits.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        k_lm as i32,
                        self.vocab as i32,
                        self.embd as i32,
                        st,
                        "lm_head(packed_prefill)",
                    )?;
                    let elems = k_lm * self.vocab;
                    self.d_logits.copy_to_host_async(
                        &mut self.pinned_logits.as_mut_slice()[..elems],
                        stream,
                    )?;
                    stream.sync()?;
                    let slice = self.pinned_logits.as_slice();
                    for (lm_idx, &seg_idx) in lm_seg_indices.iter().enumerate() {
                        let row = &slice[lm_idx * self.vocab..(lm_idx + 1) * self.vocab];
                        results[seg_idx] = Some(PrefillOutput::FullLogits(row.to_vec()));
                    }
                }
            }
            Ok(results)
        }
    }

    /// Continuous batched decode (`1 <= B <= 8`) across independent concurrent sequences!
    /// - For `B == 1`: dispatches directly to the 2-Graph `forward_decode_b1_paged` fast path.
    /// - For `B = 2..=8`: overlaps parallel multi-threaded NVMe PLE gather behind GPU Layer 0,
    ///   executes unified batched 36L DeltaNet + 12L QSA (supporting arbitrary mixed short + 250K
    ///   sequences in the same batch!), and uses fused GPU greedy argmax when all items are greedy.
    pub fn forward_decode_batched_paged(
        &mut self,
        weights: &FlashNextWeights,
        items: &[BatchedDecodeItem<'_>],
        recent_tokens: &[&[u32]],
        rngs: &mut [&mut PhiloxRng],
        stream: &HipStream,
    ) -> Result<Vec<u32>, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, items, recent_tokens, rngs, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let b = items.len();
            if b == 0 || b > MAX_VERIFY_M {
                return Err(format!(
                    "Batched decode B={} must be in 1..={}",
                    b, MAX_VERIFY_M
                ));
            }
            if recent_tokens.len() != b || rngs.len() != b {
                return Err("Batched decode slice length mismatch".to_string());
            }
            if !self.is_paged_pool {
                return Err("forward_decode_batched_paged requires paged pool mode".to_string());
            }
            if b == 1 {
                let it = &items[0];
                let tok = self.forward_decode_b1_paged(
                    weights,
                    it.slot_id,
                    it.token,
                    it.pos,
                    it.block_table,
                    &it.sampling,
                    recent_tokens[0],
                    rngs[0],
                    false,
                    stream,
                )?;
                return Ok(vec![tok]);
            }

            let mut tokens = [0u32; MAX_VERIFY_M];
            let mut positions = [0i32; MAX_VERIFY_M];
            let mut slot_ids_i32 = [0i32; MAX_VERIFY_M];
            let mut slot_ids_usize = [0usize; MAX_VERIFY_M];
            let mut samplings = [ExtendedSamplingParams::default(); MAX_VERIFY_M];
            let mut max_pos = 0usize;
            let mut all_fast_greedy = true;

            for (i, it) in items.iter().enumerate() {
                if it.slot_id >= self.max_slots {
                    return Err(format!(
                        "Batched decode item {} slot_id {} >= max_slots {}",
                        i, it.slot_id, self.max_slots
                    ));
                }
                if it.pos + 1 > it.block_table.len() * KV_PAGE_SIZE {
                    return Err(format!(
                        "Batched decode item {} pos {} exceeds block table capacity {}",
                        i,
                        it.pos,
                        it.block_table.len() * KV_PAGE_SIZE
                    ));
                }
                tokens[i] = it.token;
                positions[i] = it.pos as i32;
                slot_ids_i32[i] = it.slot_id as i32;
                slot_ids_usize[i] = it.slot_id;
                samplings[i] = it.sampling;
                max_pos = max_pos.max(it.pos);
                all_fast_greedy &= it.sampling.is_fast_gpu_greedy();
            }

            // Use 3 stable Split-K buckets (matching DecodeGraphBucket) so B = 2..=8 HIP Graphs
            // NEVER recapture as context length grows across dense & sparse regimes!
            let bucket = DecodeGraphBucket::for_pos(max_pos, self.idx_top_k_blocks);
            let use_sparse = bucket.use_sparse();
            let fixed_n_splits: i32 = match (bucket, self.kv_type) {
                (DecodeGraphBucket::DenseShort, _) => 1,
                (DecodeGraphBucket::DenseMid, KvCacheType::TurboQuant4) => {
                    ((64 + 2 * b - 1) / (2 * b)).clamp(2, 16) as i32
                }
                (DecodeGraphBucket::SparseLong, KvCacheType::TurboQuant4) => {
                    ((64 + 2 * b - 1) / (2 * b)).clamp(4, 32) as i32
                }
                (DecodeGraphBucket::DenseMid | DecodeGraphBucket::SparseLong, _) => {
                    if b <= 4 {
                        8
                    } else {
                        4
                    }
                }
            };

            if use_sparse {
                // Always size for MAX_VERIFY_M so d_qsa_idx_ws never reallocates across batch sizes!
                self.ensure_idx_workspace(MAX_VERIFY_M, self.max_seq_idx_blocks, stream)?;
            }

            self.upload_batch_block_tables(items, stream)?;
            let h2d_slot = self.stage_batch_embd_and_meta_h2d(
                weights,
                &tokens[..b],
                &positions[..b],
                &slot_ids_i32[..b],
                stream,
            )?;

            self.run_batched_paged_decode_core(
                weights,
                &tokens[..b],
                &slot_ids_usize[..b],
                h2d_slot,
                use_sparse,
                fixed_n_splits,
                all_fast_greedy,
                false,
                &samplings[..b],
                recent_tokens,
                rngs,
                stream,
            )
        }
    }
}
