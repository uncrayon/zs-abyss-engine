//! 48-logical-visit ROCm/gfx1151 target executor for `thinkingmachines/Inkling-2-Mini`
//! (`inkling2_loop` / `inkling2`).
//!
//! Executes the exact `llama.cpp/src/models/inkling2.cpp` + `inkling2-loop.cpp` forward graph:
//! - Prelude `L0..5` (cache slots `0..5`)
//! - Looped Core `L6..17` × 3 passes (cache slots `6..17`, `24..35`, `36..47`), resetting
//!   `cur = prelude` & `blocks = prelude_blocks` on passes 1 & 2 and mixing cross-pass bank
//!   `[mid_core_block(p-1), end_core_out(p-1)]` via `loop_msg_query` + rank-64 gated controllers
//! - Coda `L18..23` (cache slots `18..23`)
//! - Final Block-AttnRes (`output_res_query`) + `output_norm` + untied LM head with
//!   `30.0 * tanh(x / 30.0)` softcapping over `vocab_unpadded` (`200,058`)
//! - Hybrid 40×SWA (`window=1024`, prefill+verify rollback-safe `kv_cap=3072`) + 8×Full linear KV caches
//!   (`f16` & `q8_0`; hook reserved for Phase 2 No-RoPE `turbo4`)
//! - Full 48-visit replayable `M=1` HIP Graph (`ABYSS_INKLING_HIP_GRAPH=1/0`)
//! - Double-buffered pinned embedding H2D (`DEFAULT_PREFILL_CHUNK = 1024`, up to `2048`)
//! - Rollback-safe `M = 1..=8` linear-chain verification (`forward_verify_linear` /
//!   `commit_verify_linear` in 2 batched sconv commit launches) + DFlash2 target feature
//!   capture at logical visits `[5, 23, 41, 48]`
//! - Host-RAM `InklingRecurrentSnapshot` (`3.83 MB` sconv state + SWA KV ring snapshot) for
//!   exact multi-turn prefix rollback + zero-overhead `ABYSS_INKLING_PROFILE=1` stage profiler.

#![allow(dead_code)]

use crate::inkling_engine::ffi::{
    DeviceBuf, HipEvent, HipGraphExec, HipStream, PinnedBuf, INKLING_KV_F16, INKLING_KV_Q8_0,
    INKLING_KV_TURBO4, INKLING_TURBO4_HEAD_BYTES, INKLING_TURBO4_PARAM_COUNT,
};
use crate::inkling_engine::residency::InklingWeights;
use crate::inkling_engine::{InklingLogicalVisit, InklingSpec, LOOP_CTRL_COUNT};
use crate::paged_kv::KV_PAGE_SIZE;
use crate::quant::KvCacheType;
use crate::sampler::{
    ExtendedSamplingParams, PhiloxRng, GPU_TOP256_ROW_WORDS, GPU_TOP256_SPLITS,
};
use crate::scheduler::{BatchedDecodeItem, PackedPrefillItem, PrefillOutput};
use std::collections::HashMap;

#[cfg(abyss_rocm)]
use crate::inkling_engine::ffi::{
    hip_check, inkling_attn_prep_and_store, inkling_attn_prep_and_store_batched,
    inkling_attn_prep_and_store_graph, inkling_attn_prep_and_store_paged,
    inkling_attn_prep_and_store_turbo4, inkling_attn_prep_and_store_turbo4_batched,
    inkling_attn_prep_and_store_turbo4_graph, inkling_attn_prep_and_store_turbo4_paged,
    inkling_attn_res_mix, inkling_dflash_capture_hidden, inkling_flash_attn,
    inkling_flash_attn_batched, inkling_flash_attn_graph, inkling_flash_attn_paged,
    inkling_flash_attn_turbo4, inkling_flash_attn_turbo4_batched, inkling_flash_attn_turbo4_graph,
    inkling_flash_attn_turbo4_paged, inkling_flash_attn_workspace_bytes, inkling_gemm_f32,
    inkling_gemm_q8_1, inkling_kv_slot_bytes, inkling_lm_head_logits,
    inkling_lm_head_workspace_bytes, inkling_logits_sample_top256_batched,
    inkling_loop_ctrl_apply_norm, inkling_loop_ctrl_fused, inkling_loop_ctrl_norm_concat,
    inkling_loop_ctrl_norm_down, inkling_loop_ctrl_workspace_bytes,
    inkling_moe_down_workspace_bytes, inkling_moe_router_topk, inkling_moe_router_workspace_bytes,
    inkling_moe_w13_situ, inkling_moe_w2_accum, inkling_push_block_f32, inkling_q8_1_row_bytes,
    inkling_quantize_x_q8_1, inkling_rmsnorm_f32, inkling_sconv_commit_batched,
    inkling_sconv_residual, inkling_sconv_residual_batched, inkling_turbo4_attn_workspace_bytes,
    inkling_turbo4_build_params, inkling_turbo4_kv_slot_bytes, InklingStream,
};
#[cfg(abyss_rocm)]
use crate::inkling_engine::residency::{GpuTensor, InklingAttnNorm};
#[cfg(abyss_rocm)]
use crate::quant::GgmlType;
#[cfg(abyss_rocm)]
use crate::sampler::{
    gpu_top256_row_params, sample_from_gpu_top256_row, sample_token_from_logits, TopPDistribution,
};
#[cfg(abyss_rocm)]
use std::ffi::c_void;

pub const DEFAULT_PREFILL_CHUNK: usize = 1024;
pub const MAX_PREFILL_CHUNK: usize = 2048;
pub const MAX_VERIFY_M: usize = 8;
pub const PPL_LM_BATCH: usize = 64;
/// Canonical `incoai/Inkling-2-Mini-DFlash2` target feature capture indices:
/// visits `5` (Full L5), `23` (Full L11 pass 1), `41` (Full L17 pass 2), and `48` (post-final-norm).
pub const DEFAULT_INKLING_EXTRACT_LAYERS: [usize; 4] = [5, 23, 41, 48];

/// Resolves the active prefill chunk size (`ABYSS_INKLING_PREFILL_CHUNK`, default `1024`,
/// clamped to `64..=2048`).
pub fn resolve_prefill_chunk_size() -> usize {
    std::env::var("ABYSS_INKLING_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|v| v.clamp(64, MAX_PREFILL_CHUNK))
        .unwrap_or(DEFAULT_PREFILL_CHUNK)
}

pub fn resolve_hip_graph_enabled() -> bool {
    std::env::var("ABYSS_INKLING_HIP_GRAPH")
        .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
        .unwrap_or(true)
}

pub fn resolve_profile_enabled() -> bool {
    std::env::var("ABYSS_INKLING_PROFILE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

pub fn resolve_q8_1_enabled() -> bool {
    std::env::var("ABYSS_INKLING_Q8_1")
        .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
        .unwrap_or(true)
}

/// Maps `KvCacheType` to `kernels/inkling_ops.h` / `inkling_turbo4.h` KV type code
/// (`F16 = 0`, `Q8_0 = 1`, `TurboQuant4 = 2`).
#[inline]
pub fn kv_type_to_inkling_code(kv_type: KvCacheType) -> Result<i32, String> {
    match kv_type {
        KvCacheType::F16 => Ok(INKLING_KV_F16),
        KvCacheType::Q8_0 => Ok(INKLING_KV_Q8_0),
        KvCacheType::TurboQuant4 => Ok(INKLING_KV_TURBO4),
    }
}

/// Fine-grained GPU stage IDs for `ABYSS_INKLING_PROFILE=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum InklingProfileStage {
    EmbedAndNorm = 0,
    AttnResMix = 1,
    LoopCtrl = 2,
    AttnProj = 3,
    AttnPrepAndStore = 4,
    FlashAttn = 5,
    AttnWo = 6,
    AttnPostSconv = 7,
    MoeRouter = 8,
    MoeW13Situ = 9,
    MoeW2Accum = 10,
    FfnPostSconv = 11,
    LmHead = 12,
}

pub const N_INKLING_PROFILE_STAGES: usize = 13;

/// Zero-overhead-when-disabled GPU `HipEvent` stage profiler (`ABYSS_INKLING_PROFILE=1`).
pub struct InklingStageProfiler {
    pub enabled: bool,
    pub rounds: usize,
    pub total_round_wall_ms: f64,
    pub dflash_draft_ms: f64,
    pub dflash_finish_ms: f64,
    pub gpu_ms: [f64; N_INKLING_PROFILE_STAGES],
    events: Vec<HipEvent>,
    spans: Vec<(InklingProfileStage, usize, usize)>,
    ev_cursor: usize,
    active_round: bool,
}

impl InklingStageProfiler {
    pub fn new(enabled: bool) -> Result<Self, String> {
        let mut events = Vec::new();
        if enabled {
            // 48 visits x ~14 spans x 2 events + embed + final + lm_head ~= 1410 events
            events.reserve(2048);
            for _ in 0..2048 {
                events.push(HipEvent::new()?);
            }
        }
        Ok(Self {
            enabled,
            rounds: 0,
            total_round_wall_ms: 0.0,
            dflash_draft_ms: 0.0,
            dflash_finish_ms: 0.0,
            gpu_ms: [0.0; N_INKLING_PROFILE_STAGES],
            events,
            spans: Vec::with_capacity(1024),
            ev_cursor: 0,
            active_round: false,
        })
    }

    pub fn reset_totals(&mut self) {
        self.rounds = 0;
        self.total_round_wall_ms = 0.0;
        self.dflash_draft_ms = 0.0;
        self.dflash_finish_ms = 0.0;
        self.gpu_ms = [0.0; N_INKLING_PROFILE_STAGES];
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
        if !self.enabled || !self.active_round || self.ev_cursor + 2 > self.events.len() {
            return None;
        }
        let idx = self.ev_cursor;
        self.ev_cursor += 1;
        let _ = self.events[idx].record(stream);
        Some(idx)
    }

    #[inline]
    pub fn mark_end(
        &mut self,
        stage: InklingProfileStage,
        start_idx: Option<usize>,
        stream: &HipStream,
    ) {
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
        let host_unacc =
            (self.total_round_wall_ms - sum_gpu - self.dflash_draft_ms - self.dflash_finish_ms)
                .max(0.0);

        let mut rows: Vec<(&str, f64)> = vec![
            (
                "embed_h2d_and_norm",
                self.gpu_ms[InklingProfileStage::EmbedAndNorm as usize],
            ),
            (
                "attn_res_mix (48 attn + 48 ffn + out)",
                self.gpu_ms[InklingProfileStage::AttnResMix as usize],
            ),
            (
                "loop_ctrl (24L x 4 rank-64 + bank)",
                self.gpu_ms[InklingProfileStage::LoopCtrl as usize],
            ),
            (
                "attn_qkv_rel_sink_gate_proj (48L)",
                self.gpu_ms[InklingProfileStage::AttnProj as usize],
            ),
            (
                "attn_prep_sconv_clip_store (48L)",
                self.gpu_ms[InklingProfileStage::AttnPrepAndStore as usize],
            ),
            (
                "zero_kqb_flash_attn (40 SWA + 8 Full)",
                self.gpu_ms[InklingProfileStage::FlashAttn as usize],
            ),
            (
                "attn_wo (48L)",
                self.gpu_ms[InklingProfileStage::AttnWo as usize],
            ),
            (
                "attn_post_sconv_residual (48L)",
                self.gpu_ms[InklingProfileStage::AttnPostSconv as usize],
            ),
            (
                "moe_router_topk (48L)",
                self.gpu_ms[InklingProfileStage::MoeRouter as usize],
            ),
            (
                "moe_w13_situ (48L x 128xTop-8)",
                self.gpu_ms[InklingProfileStage::MoeW13Situ as usize],
            ),
            (
                "moe_w2_accum (48L x 128xTop-8)",
                self.gpu_ms[InklingProfileStage::MoeW2Accum as usize],
            ),
            (
                "ffn_post_sconv_residual (48L)",
                self.gpu_ms[InklingProfileStage::FfnPostSconv as usize],
            ),
            (
                "lm_head_softcap30",
                self.gpu_ms[InklingProfileStage::LmHead as usize],
            ),
        ];
        if self.dflash_draft_ms > 0.0 {
            rows.push(("dflash2_drafter (5L + top16 + sel)", self.dflash_draft_ms));
        }
        if self.dflash_finish_ms > 0.0 {
            rows.push(("dflash2_commit_and_inject", self.dflash_finish_ms));
        }
        rows.push(("host_overhead / unaccounted", host_unacc));

        eprintln!(
            "[inkling-profile] {} | rounds={} | total={:.2} ms/round (target_gpu={:.2} ms/round)",
            label,
            self.rounds,
            total / r,
            sum_gpu / r,
        );
        for (name, ms) in rows {
            eprintln!(
                "  {:<42} {:7.3} ms/rnd ({:5.1}%)",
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

/// Overflow-checked 64-bit persistent KV & shortconv memory budget for `InklingTargetExecutor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingMemoryPlan {
    pub ctx_size: usize,
    pub swa_kv_cap: usize,
    pub full_max_kv_slots: usize,
    pub n_logical: usize,
    pub n_swa_logical: usize,
    pub n_full_logical: usize,
    pub kv_slot_bytes: usize,
    pub swa_kv_layer_bytes: usize,
    pub full_kv_layer_bytes: usize,
    pub swa_k_cache_bytes: usize,
    pub swa_v_cache_bytes: usize,
    pub full_k_cache_bytes: usize,
    pub full_v_cache_bytes: usize,
    pub kv_conv_hist_bytes: usize,
    pub post_conv_hist_bytes: usize,
    pub sconv_snapshot_bytes: usize,
    pub swa_kv_snapshot_bytes: usize,
    pub total_persistent_gpu_bytes: usize,
}

impl InklingMemoryPlan {
    pub fn compute(
        spec: &InklingSpec,
        ctx_size: usize,
        kv_type: KvCacheType,
    ) -> Result<Self, String> {
        let _ = kv_type_to_inkling_code(kv_type)?;
        let n_logical = spec.n_logical_layers();
        let n_swa_logical = spec.n_swa_logical();
        let n_full_logical = spec.n_full_logical();
        let kv_dim = spec.kv_dim_layer(0);
        let head_dim = spec.head_dim;
        let n_head_kv = spec.n_head_kv_layer(0);

        // `swa_kv_cap = swa_window + max(MAX_PREFILL_CHUNK, MAX_VERIFY_M)` guarantees that
        // storing an entire prefill chunk (`M <= MAX_PREFILL_CHUNK = 2048`) or verify batch
        // (`M <= MAX_VERIFY_M = 8`) before running `inkling_flash_attn` NEVER overwrites any
        // live prior key inside `[base_pos - swa_window + 1, base_pos + M - 1]`!
        let swa_kv_cap = spec
            .swa_window
            .checked_add(MAX_PREFILL_CHUNK.max(MAX_VERIFY_M))
            .ok_or_else(|| "swa_kv_cap overflow".to_string())?;
        let full_max_kv_slots = ctx_size
            .checked_add(MAX_VERIFY_M + 16)
            .ok_or_else(|| "full_max_kv_slots overflow".to_string())?;

        let kv_slot_bytes = match kv_type {
            KvCacheType::F16 => n_head_kv * head_dim * 2,
            KvCacheType::Q8_0 => n_head_kv * (head_dim / 32) * 34,
            KvCacheType::TurboQuant4 => n_head_kv * INKLING_TURBO4_HEAD_BYTES,
        };

        let swa_kv_layer_bytes = swa_kv_cap
            .checked_mul(kv_slot_bytes)
            .ok_or_else(|| "swa_kv_layer_bytes overflow".to_string())?;
        let full_kv_layer_bytes = full_max_kv_slots
            .checked_mul(kv_slot_bytes)
            .ok_or_else(|| "full_kv_layer_bytes overflow".to_string())?;

        let swa_k_cache_bytes = n_swa_logical
            .checked_mul(swa_kv_layer_bytes)
            .ok_or_else(|| "swa_k_cache_bytes overflow".to_string())?;
        let swa_v_cache_bytes = swa_k_cache_bytes;
        let full_k_cache_bytes = n_full_logical
            .checked_mul(full_kv_layer_bytes)
            .ok_or_else(|| "full_k_cache_bytes overflow".to_string())?;
        let full_v_cache_bytes = full_k_cache_bytes;

        let hist_len = spec.sconv_kernel.saturating_sub(1);
        let kv_conv_hist_bytes = n_logical * 2 * hist_len * kv_dim * 4;
        let post_conv_hist_bytes = n_logical * 2 * hist_len * spec.hidden_size * 4;
        let sconv_snapshot_bytes = kv_conv_hist_bytes + post_conv_hist_bytes;
        let swa_kv_snapshot_bytes = swa_k_cache_bytes + swa_v_cache_bytes;

        let total_persistent_gpu_bytes = swa_k_cache_bytes
            .checked_add(swa_v_cache_bytes)
            .and_then(|v| v.checked_add(full_k_cache_bytes))
            .and_then(|v| v.checked_add(full_v_cache_bytes))
            .and_then(|v| v.checked_add(sconv_snapshot_bytes))
            .ok_or_else(|| "total_persistent_gpu_bytes overflow".to_string())?;

        Ok(Self {
            ctx_size,
            swa_kv_cap,
            full_max_kv_slots,
            n_logical,
            n_swa_logical,
            n_full_logical,
            kv_slot_bytes,
            swa_kv_layer_bytes,
            full_kv_layer_bytes,
            swa_k_cache_bytes,
            swa_v_cache_bytes,
            full_k_cache_bytes,
            full_v_cache_bytes,
            kv_conv_hist_bytes,
            post_conv_hist_bytes,
            sconv_snapshot_bytes,
            swa_kv_snapshot_bytes,
            total_persistent_gpu_bytes,
        })
    }
}

/// Host-RAM recurrent snapshot for `Inkling-2-Mini`:
/// - Exact `3.83 MB` short-conv history across all 48 logical slots (`48 × 3 × 6656 × 4 B`)
/// - Optional SWA KV ring snapshot (`40 × 1032 × 2 × kv_slot_bytes`, `161.2 MiB` F16 / `85.7 MiB`
///   Q8_0) guaranteeing bit-exact multi-turn prefix rollback across arbitrary context jumps,
///   while the 8 Full-attention KV caches remain append-only on GPU with zero host copy.
#[derive(Clone)]
pub struct InklingRecurrentSnapshot {
    pub n_past: usize,
    pub kv_conv_hist: Vec<f32>,
    pub post_conv_hist: Vec<f32>,
    pub swa_k_cache: Vec<u8>,
    pub swa_v_cache: Vec<u8>,
}

impl InklingRecurrentSnapshot {
    #[inline]
    pub fn sconv_bytes(&self) -> usize {
        self.kv_conv_hist.len() * 4 + self.post_conv_hist.len() * 4
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.sconv_bytes() + self.swa_k_cache.len() + self.swa_v_cache.len()
    }
}

/// Output from a rollback-safe linear-chain verify pass (`M = 1..=8`).
pub enum InklingVerifyOutput {
    GreedyIds(Vec<u32>),
    FullLogits { m: usize, logits: Vec<f32> },
}

/// Split-K bucket for replayable 48-visit `M = 1` HIP Graph capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingDecodeGraphBucket {
    /// `base_pos < 512`: `swa_splits = 1`, `full_splits = 1`
    Short,
    /// `512 <= base_pos < 2048`: `swa_splits = 4`, `full_splits = 8`
    Mid,
    /// `2048 <= base_pos < 8192`: `swa_splits = 4`, `full_splits = 20`
    Long,
    /// `8192 <= base_pos < 65536`: `swa_splits = 4`, `full_splits = 32`
    VeryLong,
    /// `base_pos >= 65536`: `swa_splits = 4`, `full_splits = 64` (Turbo4) / `32` (F16/Q8_0)
    UltraLong,
}

impl InklingDecodeGraphBucket {
    #[inline]
    pub fn for_pos(base_pos: usize) -> Self {
        if base_pos < 512 {
            Self::Short
        } else if base_pos < 2048 {
            Self::Mid
        } else if base_pos < 8192 {
            Self::Long
        } else if base_pos < 65_536 {
            Self::VeryLong
        } else {
            Self::UltraLong
        }
    }

    #[inline]
    pub fn swa_splits(self) -> i32 {
        match self {
            Self::Short => 1,
            Self::Mid | Self::Long | Self::VeryLong | Self::UltraLong => 4,
        }
    }

    #[inline]
    pub fn full_splits(self, kv_code: i32) -> i32 {
        match self {
            Self::Short => 1,
            Self::Mid => 8,
            Self::Long => 20,
            Self::VeryLong => 32,
            Self::UltraLong => {
                if kv_code == INKLING_KV_TURBO4 {
                    64
                } else {
                    32
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InklingDecodeGraphKey {
    bucket: InklingDecodeGraphBucket,
    greedy: bool,
    capture_features: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct InklingBatchedGraphKey {
    batch_size: usize,
    fixed_swa_splits: i32,
    fixed_full_splits: i32,
    greedy: bool,
    capture_features: bool,
}

const MAX_CACHED_BATCHED_GRAPHS: usize = 24;

#[cfg(abyss_rocm)]
#[inline]
fn dtype_supports_inkling_q8_1(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::Q8_0
            | GgmlType::AbyssQ4G32
            | GgmlType::AbyssQ5G32
            | GgmlType::AbyssQ4_128Z6
            | GgmlType::AbyssQ5_128Z6
    )
}

#[cfg(abyss_rocm)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_inkling_gemm(
    w: &GpuTensor,
    x_f32: *const f32,
    x_q8_1_opt: Option<*const c_void>,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    add_residual: i32,
    st: InklingStream,
    label: &str,
) -> Result<(), String> {
    let rc = unsafe {
        if let Some(x_q8) = x_q8_1_opt {
            if m <= MAX_VERIFY_M as i32 && (k & 31) == 0 && dtype_supports_inkling_q8_1(w.dtype) {
                inkling_gemm_q8_1(w.dev_ptr, w.dtype_id(), x_q8, out, m, n, k, add_residual, st)
            } else {
                inkling_gemm_f32(w.dev_ptr, w.dtype_id(), x_f32, out, m, n, k, add_residual, st)
            }
        } else {
            inkling_gemm_f32(w.dev_ptr, w.dtype_id(), x_f32, out, m, n, k, add_residual, st)
        }
    };
    hip_check(rc, label)
}

#[cfg(abyss_rocm)]
#[derive(Clone, Copy)]
struct InklingPackedSegment {
    slot_id: usize,
    offset: usize,
    len: usize,
    base_pos: usize,
    bt_row: usize,
}

#[cfg(abyss_rocm)]
#[derive(Clone, Copy)]
enum InklingDispatchMode {
    Linear {
        base_pos: usize,
        graph_bucket: Option<InklingDecodeGraphBucket>,
    },
    SingleSeqPaged {
        slot_id: usize,
        base_pos: usize,
        d_block_table: *const i32,
    },
    BatchedPaged {
        fixed_swa_splits: i32,
        fixed_full_splits: i32,
        is_graph: bool,
    },
    PackedPaged {
        segments: *const InklingPackedSegment,
        n_segments: usize,
    },
}

/// Magic header for compact `1024`-token live SWA + `sconv` Host-RAM checkpoints.
const INKLING_COMPACT_CKPT_MAGIC: u64 = 0x494E_4B53_5741_0001;

pub struct InklingTargetExecutor {
    // Drop order is load-bearing: destroy captured HIP Graph execs BEFORE freeing any DeviceBuf!
    decode_graph: Option<(InklingDecodeGraphKey, HipGraphExec)>,
    batched_graphs: HashMap<InklingBatchedGraphKey, HipGraphExec>,

    pub ctx_size: usize,
    pub swa_kv_cap: usize,
    pub full_max_kv_slots: usize,
    pub max_slots: usize,
    pub num_kv_pages: usize,
    pub max_pages_per_seq: usize,
    pub is_paged_pool: bool,
    pub kv_type: KvCacheType,
    pub kv_code: i32,
    pub kv_slot_bytes: usize,
    pub swa_kv_layer_bytes: usize,
    pub swa_slot_stride_bytes: usize,
    pub full_kv_layer_bytes: usize,
    pub kv_hist_slot_stride_floats: usize,
    pub post_hist_slot_stride_floats: usize,
    pub n_past: usize,
    prefill_cap: usize,
    hip_graph_enabled: bool,
    use_q8_1: bool,

    // Cached spec & precomputed logical visit schedule (`48` visits for Inkling-2-Mini)
    spec: InklingSpec,
    schedule: Vec<InklingLogicalVisit>,
    /// Per logical `cache_slot` (`0..48`): `(is_swa, sub_idx)` into SWA (`0..40`) or Full (`0..8`).
    slot_kv_index: Vec<(bool, usize)>,
    /// Logical visit indices for DFlash2 target feature capture (`[5, 23, 41, 48]`).
    extract_steps: Vec<usize>,

    // Dimensions cached for hot loop
    embd: usize,
    q_dim: usize,
    kv_dim: usize,
    rel_dim: usize,
    n_head: usize,
    n_head_kv: usize,
    n_conv: usize,
    dyn_dim: usize,
    moe_ff: usize,
    n_experts: usize,
    n_experts_used: usize,
    vocab_unpadded: usize,
    n_logical: usize,
    max_blocks: usize,
    max_bank_blocks: usize,
    block_stride_floats: usize,

    // Double-buffered pinned H2D staging (zero overwrite race!)
    pinned_embd: [PinnedBuf<f32>; 2],
    pinned_step_pos: [PinnedBuf<i32>; 2],
    d_step_pos: DeviceBuf<i32>,
    // Batched B <= 8 & B = 1 Paged HIP Graph metadata buffers
    pinned_batch_pos: [PinnedBuf<i32>; 2],
    pinned_batch_slot_ids: [PinnedBuf<i32>; 2],
    pinned_batch_block_tables: PinnedBuf<i32>,
    d_batch_pos: DeviceBuf<i32>,
    d_batch_slot_ids: DeviceBuf<i32>,
    d_batch_block_tables: DeviceBuf<i32>,
    batch_bt_shadow: Vec<Vec<u32>>,
    ev_h2d: [HipEvent; 2],
    h2d_recorded: [bool; 2],
    h2d_slot: usize,

    // Pinned D2H buffers & HIP-Graph-safe GPU Top-256 sampler buffers (B = 1..8)
    pinned_argmax_ids: PinnedBuf<u32>,
    pinned_argmax_vals: PinnedBuf<f32>,
    pinned_logits: PinnedBuf<f32>,
    pinned_sample_params: PinnedBuf<f32>,
    pinned_sample_out: PinnedBuf<u32>,
    d_sample_params: DeviceBuf<f32>,
    d_sample_part_max: DeviceBuf<f32>,
    d_sample_part_argmax: DeviceBuf<u32>,
    d_sample_out: DeviceBuf<u32>,
    // Pre-allocated pinned DMA staging buffer for compact slot checkpoints (0-sized in CLI mode)
    pinned_ckpt_buf: PinnedBuf<u8>,

    // Persistent KV Caches (40 SWA ring buffers + 8 Full linear caches)
    swa_k_cache: DeviceBuf<u8>,
    swa_v_cache: DeviceBuf<u8>,
    full_k_cache: DeviceBuf<u8>,
    full_v_cache: DeviceBuf<u8>,

    // Persistent Short-Conv Histories (`3.83 MB` across 48 logical visits)
    kv_conv_hist_all: DeviceBuf<f32>,
    post_conv_hist_all: DeviceBuf<f32>,

    // Rollback-safe verify staging (`M = 1..=8`)
    kv_conv_raw_verify: DeviceBuf<f32>,
    post_conv_raw_verify: DeviceBuf<f32>,

    // Shared layer activation & scratch buffers (sized for `prefill_cap`)
    d_embd: DeviceBuf<f32>,
    d_cur: DeviceBuf<f32>,
    d_prelude: DeviceBuf<f32>,
    d_ffn_inp: DeviceBuf<f32>,
    d_blocks: DeviceBuf<f32>,
    d_bank_blocks: DeviceBuf<f32>,
    d_bank_out: DeviceBuf<f32>,
    d_messages: DeviceBuf<f32>,
    d_mixed: DeviceBuf<f32>,
    d_in_qkv: DeviceBuf<f32>,
    d_ctrl_concat: DeviceBuf<f32>,
    d_ctrl_gate: DeviceBuf<f32>,
    d_ctrl_ws: DeviceBuf<u8>,
    d_q_raw: DeviceBuf<f32>,
    d_q_out: DeviceBuf<f32>,
    d_q_proj: DeviceBuf<f32>,
    d_k_raw: DeviceBuf<f32>,
    d_v_raw: DeviceBuf<f32>,
    d_r_raw: DeviceBuf<f32>,
    d_r_out: DeviceBuf<f32>,
    d_sinks: DeviceBuf<f32>,
    d_gate: DeviceBuf<f32>,
    d_k_dyn: DeviceBuf<f32>,
    d_v_dyn: DeviceBuf<f32>,
    d_attn_ctx: DeviceBuf<f32>,
    d_wo_out: DeviceBuf<f32>,
    d_x_q8_1: DeviceBuf<u8>,
    d_attn_ws: DeviceBuf<u8>,
    d_tq_params: DeviceBuf<f32>,

    // 128×Top-8 MoE scratch buffers
    d_moe_expert_ids: DeviceBuf<i32>,
    d_moe_expert_weights: DeviceBuf<f32>,
    d_moe_unique: DeviceBuf<i32>,
    d_moe_offsets: DeviceBuf<i32>,
    d_moe_pair_tokens: DeviceBuf<i32>,
    d_moe_pair_slots: DeviceBuf<i32>,
    d_moe_n_unique: DeviceBuf<i32>,
    d_moe_router_ws: DeviceBuf<u8>,
    d_moe_h: DeviceBuf<f32>,
    d_moe_down_ws: DeviceBuf<u8>,
    d_moe_out: DeviceBuf<f32>,

    // Output / LM-head buffers
    d_final_norm: DeviceBuf<f32>,
    d_logits: DeviceBuf<f32>,
    d_argmax_ids: DeviceBuf<u32>,
    d_argmax_vals: DeviceBuf<f32>,
    d_lm_ws: DeviceBuf<u8>,

    // Optional DFlash2 captured features (`[prefill_cap, extract_steps.len() * embd]`)
    d_captured_features: DeviceBuf<f32>,

    pub profiler: InklingStageProfiler,
}

impl InklingTargetExecutor {
    pub fn new(
        weights: &InklingWeights,
        ctx_size: usize,
        kv_type: KvCacheType,
        extract_steps: Vec<usize>,
        stream: &HipStream,
    ) -> Result<Self, String> {
        Self::new_internal(weights, ctx_size, kv_type, 1, None, extract_steps, stream)
    }

    /// Allocates `InklingTargetExecutor` with an `max_slots`-slot active GPU recurrent pool
    /// (`sconv` + `2080`-slot SWA ring) and a unified `num_kv_pages × 64`-token Paged Full KV pool.
    pub fn new_paged_pool(
        weights: &InklingWeights,
        ctx_size: usize,
        kv_type: KvCacheType,
        max_slots: usize,
        num_kv_pages: usize,
        extract_steps: Vec<usize>,
        stream: &HipStream,
    ) -> Result<Self, String> {
        let slots = max_slots.clamp(1, MAX_VERIFY_M);
        let pages = num_kv_pages.max(ctx_size.div_ceil(KV_PAGE_SIZE));
        Self::new_internal(
            weights,
            ctx_size,
            kv_type,
            slots,
            Some(pages),
            extract_steps,
            stream,
        )
    }

    /// Computes how many `64`-token physical Full KV pages fit inside `kv_pool_gb` GiB.
    pub fn pages_for_kv_pool_gb(
        spec: &InklingSpec,
        kv_type: KvCacheType,
        kv_pool_gb: f64,
        ctx_size: usize,
    ) -> Result<usize, String> {
        let plan = InklingMemoryPlan::compute(spec, ctx_size.min(4096), kv_type)?;
        let bytes_per_page = plan.n_full_logical * 2 * KV_PAGE_SIZE * plan.kv_slot_bytes;
        let target_bytes = (kv_pool_gb.max(1.0) * (1024.0 * 1024.0 * 1024.0)) as usize;
        let min_pages = ctx_size.div_ceil(KV_PAGE_SIZE);
        Ok((target_bytes / bytes_per_page).max(min_pages))
    }

    fn new_internal(
        weights: &InklingWeights,
        ctx_size: usize,
        kv_type: KvCacheType,
        max_slots: usize,
        paged_kv_pages: Option<usize>,
        extract_steps: Vec<usize>,
        stream: &HipStream,
    ) -> Result<Self, String> {
        let spec = weights.spec.clone();
        if spec.sconv_kernel != 4
            || spec.head_dim != 128
            || spec.head_dim_swa != 128
            || spec.n_head_layer(0) != 24
            || spec.n_head_kv_layer(0) != 8
            || spec.d_rel != 16
        {
            return Err(format!(
                "InklingTargetExecutor expects 24Q/8KV/D=128/d_rel=16/sconv=4 (got Q={} KV={} D={} d_rel={} k={})",
                spec.n_head_layer(0),
                spec.n_head_kv_layer(0),
                spec.head_dim,
                spec.d_rel,
                spec.sconv_kernel
            ));
        }

        // Validate uniform head & norm/conv dtypes expected by fused kernels
        for (il, l) in weights.layers.iter().enumerate() {
            if l.attn_k_conv.dtype != l.attn_v_conv.dtype {
                return Err(format!(
                    "Layer {} attn_k_conv ({:?}) != attn_v_conv ({:?})",
                    il, l.attn_k_conv.dtype, l.attn_v_conv.dtype
                ));
            }
            if let Some(ref lc) = l.loop_ctrl {
                for c in 0..LOOP_CTRL_COUNT {
                    if lc.ctrl_gain[c].dtype != lc.ctrl_forget[c].dtype {
                        return Err(format!(
                            "Layer {} loop ctrl {} gain ({:?}) != forget ({:?})",
                            il, c, lc.ctrl_gain[c].dtype, lc.ctrl_forget[c].dtype
                        ));
                    }
                }
            }
        }

        let kv_code = kv_type_to_inkling_code(kv_type)?;
        let plan = InklingMemoryPlan::compute(&spec, ctx_size, kv_type)?;
        let schedule = spec.logical_schedule();
        let n_logical = plan.n_logical;

        let mut slot_kv_index = vec![(false, 0usize); n_logical];
        let mut swa_cursor = 0usize;
        let mut full_cursor = 0usize;
        for slot in 0..n_logical {
            let phys = spec.layer_phys(slot);
            if spec.is_swa_layer(phys) {
                slot_kv_index[slot] = (true, swa_cursor);
                swa_cursor += 1;
            } else {
                slot_kv_index[slot] = (false, full_cursor);
                full_cursor += 1;
            }
        }
        debug_assert_eq!(swa_cursor, plan.n_swa_logical);
        debug_assert_eq!(full_cursor, plan.n_full_logical);

        let prefill_cap = MAX_PREFILL_CHUNK;
        let embd = spec.hidden_size;
        let n_head = spec.n_head_layer(0);
        let n_head_kv = spec.n_head_kv_layer(0);
        let q_dim = spec.q_dim_layer(0);
        let kv_dim = spec.kv_dim_layer(0);
        let rel_dim = n_head * spec.d_rel;
        let n_conv = spec.sconv_kernel;
        let dyn_dim = n_head_kv * n_conv;
        let moe_ff = spec.moe_ff_layer(0);
        let n_experts = spec.n_experts;
        let n_experts_used = spec.n_experts_used;
        let vocab_unpadded = spec.vocab_unpadded;
        let rank = spec.loop_gate_rank.max(1);
        let max_blocks = (spec.n_layers / spec.attn_res_block_size + 2).max(6);
        let max_bank_blocks = if spec.is_looped {
            ((spec.n_core_layers() / spec.attn_res_block_size).saturating_sub(1)).max(1)
        } else {
            1
        };
        let block_stride_floats = prefill_cap * embd;
        let n_extract = extract_steps.len().max(1);

        let profile_enabled = resolve_profile_enabled();
        let hip_graph_enabled = resolve_hip_graph_enabled() && !profile_enabled;
        let use_q8_1 = resolve_q8_1_enabled();

        #[cfg(abyss_rocm)]
        let (attn_ws_bytes, ctrl_ws_bytes, router_ws_bytes, down_ws_bytes, lm_ws_bytes, q8_1_bytes) = unsafe {
            if kv_code == INKLING_KV_TURBO4 {
                debug_assert_eq!(inkling_turbo4_kv_slot_bytes(), plan.kv_slot_bytes);
            } else {
                debug_assert_eq!(inkling_kv_slot_bytes(kv_code), plan.kv_slot_bytes);
            }
            let fa_ws = inkling_flash_attn_workspace_bytes(MAX_VERIFY_M as i32);
            let tq_ws = inkling_turbo4_attn_workspace_bytes(MAX_VERIFY_M as i32);
            (
                fa_ws.max(tq_ws).max(256),
                inkling_loop_ctrl_workspace_bytes(prefill_cap as i32, embd as i32).max(256),
                inkling_moe_router_workspace_bytes(prefill_cap as i32, n_experts as i32).max(256),
                inkling_moe_down_workspace_bytes(
                    prefill_cap as i32,
                    embd as i32,
                    n_experts_used as i32,
                )
                .max(256),
                inkling_lm_head_workspace_bytes(MAX_VERIFY_M as i32, vocab_unpadded as i32)
                    .max(256),
                (MAX_VERIFY_M * inkling_q8_1_row_bytes(q_dim.max(embd) as i32)).max(256),
            )
        };
        #[cfg(not(abyss_rocm))]
        let (attn_ws_bytes, ctrl_ws_bytes, router_ws_bytes, down_ws_bytes, lm_ws_bytes, q8_1_bytes) =
            (256usize, 256, 256, 256, 256, 256);

        let d_tq_params = {
            #[cfg_attr(not(abyss_rocm), allow(unused_mut))]
            let mut buf = DeviceBuf::<f32>::alloc(INKLING_TURBO4_PARAM_COUNT)?;
            #[cfg(abyss_rocm)]
            {
                let mut h_tq_params = vec![0.0f32; INKLING_TURBO4_PARAM_COUNT];
                unsafe {
                    inkling_turbo4_build_params(h_tq_params.as_mut_ptr());
                }
                buf.copy_from_host_async(&h_tq_params, stream)?;
            }
            buf
        };

        let is_paged_pool = paged_kv_pages.is_some();
        let swa_kv_cap = if is_paged_pool {
            // 1024 window + prefill chunk (1024 default, up to 2048 via env) + 32 alignment margin.
            let pref = resolve_prefill_chunk_size().clamp(DEFAULT_PREFILL_CHUNK, MAX_PREFILL_CHUNK);
            spec.swa_window + pref + 32
        } else {
            plan.swa_kv_cap
        };
        let swa_kv_layer_bytes = swa_kv_cap * plan.kv_slot_bytes;
        let swa_slot_stride_bytes = plan.n_swa_logical * swa_kv_layer_bytes;
        let total_swa_bytes = max_slots * swa_slot_stride_bytes;

        let max_pages_per_seq = ctx_size.div_ceil(KV_PAGE_SIZE) + 2;
        let (num_kv_pages, full_max_kv_slots, full_kv_layer_bytes, total_full_bytes) =
            if let Some(pages) = paged_kv_pages {
                let slots = pages * KV_PAGE_SIZE;
                let layer_b = slots * plan.kv_slot_bytes;
                (pages, slots, layer_b, plan.n_full_logical * layer_b)
            } else {
                (
                    plan.full_max_kv_slots.div_ceil(KV_PAGE_SIZE),
                    plan.full_max_kv_slots,
                    plan.full_kv_layer_bytes,
                    plan.full_k_cache_bytes,
                )
            };

        let kv_hist_slot_stride_floats = plan.kv_conv_hist_bytes / 4;
        let post_hist_slot_stride_floats = plan.post_conv_hist_bytes / 4;
        let pinned_ckpt_bytes = if is_paged_pool {
            plan.kv_conv_hist_bytes
                + plan.post_conv_hist_bytes
                + plan.n_swa_logical * 2 * spec.swa_window * plan.kv_slot_bytes
        } else {
            0
        };

        let exec = Self {
            decode_graph: None,
            batched_graphs: HashMap::new(),
            ctx_size,
            swa_kv_cap,
            full_max_kv_slots,
            max_slots,
            num_kv_pages,
            max_pages_per_seq,
            is_paged_pool,
            kv_type,
            kv_code,
            kv_slot_bytes: plan.kv_slot_bytes,
            swa_kv_layer_bytes,
            swa_slot_stride_bytes,
            full_kv_layer_bytes,
            kv_hist_slot_stride_floats,
            post_hist_slot_stride_floats,
            n_past: 0,
            prefill_cap,
            hip_graph_enabled,
            use_q8_1,
            spec,
            schedule,
            slot_kv_index,
            extract_steps,
            embd,
            q_dim,
            kv_dim,
            rel_dim,
            n_head,
            n_head_kv,
            n_conv,
            dyn_dim,
            moe_ff,
            n_experts,
            n_experts_used,
            vocab_unpadded,
            n_logical,
            max_blocks,
            max_bank_blocks,
            block_stride_floats,
            pinned_embd: [
                PinnedBuf::alloc(prefill_cap * embd)?,
                PinnedBuf::alloc(prefill_cap * embd)?,
            ],
            pinned_step_pos: [PinnedBuf::alloc(1)?, PinnedBuf::alloc(1)?],
            d_step_pos: DeviceBuf::alloc_zeroed(1, stream)?,
            pinned_batch_pos: [
                PinnedBuf::alloc(MAX_VERIFY_M)?,
                PinnedBuf::alloc(MAX_VERIFY_M)?,
            ],
            pinned_batch_slot_ids: [
                PinnedBuf::alloc(MAX_VERIFY_M)?,
                PinnedBuf::alloc(MAX_VERIFY_M)?,
            ],
            pinned_batch_block_tables: PinnedBuf::alloc(MAX_VERIFY_M * max_pages_per_seq)?,
            d_batch_pos: DeviceBuf::alloc_zeroed(MAX_VERIFY_M, stream)?,
            d_batch_slot_ids: DeviceBuf::alloc_zeroed(MAX_VERIFY_M, stream)?,
            d_batch_block_tables: DeviceBuf::alloc_zeroed(MAX_VERIFY_M * max_pages_per_seq, stream)?,
            batch_bt_shadow: (0..MAX_VERIFY_M)
                .map(|_| Vec::with_capacity(max_pages_per_seq))
                .collect(),
            ev_h2d: [HipEvent::new()?, HipEvent::new()?],
            h2d_recorded: [false, false],
            h2d_slot: 0,
            pinned_argmax_ids: PinnedBuf::alloc(MAX_VERIFY_M)?,
            pinned_argmax_vals: PinnedBuf::alloc(MAX_VERIFY_M)?,
            pinned_logits: PinnedBuf::alloc(MAX_VERIFY_M * vocab_unpadded)?,
            pinned_sample_params: PinnedBuf::alloc(MAX_VERIFY_M * 2)?,
            pinned_sample_out: PinnedBuf::alloc(MAX_VERIFY_M * GPU_TOP256_ROW_WORDS)?,
            d_sample_params: DeviceBuf::alloc_zeroed(MAX_VERIFY_M * 2, stream)?,
            d_sample_part_max: DeviceBuf::alloc_zeroed(MAX_VERIFY_M * GPU_TOP256_SPLITS, stream)?,
            d_sample_part_argmax: DeviceBuf::alloc_zeroed(MAX_VERIFY_M * GPU_TOP256_SPLITS, stream)?,
            d_sample_out: DeviceBuf::alloc_zeroed(MAX_VERIFY_M * GPU_TOP256_ROW_WORDS, stream)?,
            pinned_ckpt_buf: PinnedBuf::alloc(pinned_ckpt_bytes)?,
            swa_k_cache: DeviceBuf::alloc_zeroed(total_swa_bytes, stream)?,
            swa_v_cache: DeviceBuf::alloc_zeroed(total_swa_bytes, stream)?,
            full_k_cache: DeviceBuf::alloc_zeroed(total_full_bytes, stream)?,
            full_v_cache: DeviceBuf::alloc_zeroed(total_full_bytes, stream)?,
            kv_conv_hist_all: DeviceBuf::alloc_zeroed(
                max_slots * kv_hist_slot_stride_floats,
                stream,
            )?,
            post_conv_hist_all: DeviceBuf::alloc_zeroed(
                max_slots * post_hist_slot_stride_floats,
                stream,
            )?,
            kv_conv_raw_verify: DeviceBuf::alloc_zeroed(
                n_logical * 2 * MAX_VERIFY_M * kv_dim,
                stream,
            )?,
            post_conv_raw_verify: DeviceBuf::alloc_zeroed(
                n_logical * 2 * MAX_VERIFY_M * embd,
                stream,
            )?,
            d_embd: DeviceBuf::alloc(prefill_cap * embd)?,
            d_cur: DeviceBuf::alloc(prefill_cap * embd)?,
            d_prelude: DeviceBuf::alloc(prefill_cap * embd)?,
            d_ffn_inp: DeviceBuf::alloc(prefill_cap * embd)?,
            d_blocks: DeviceBuf::alloc(max_blocks * block_stride_floats)?,
            d_bank_blocks: DeviceBuf::alloc(max_bank_blocks * block_stride_floats)?,
            d_bank_out: DeviceBuf::alloc(prefill_cap * embd)?,
            d_messages: DeviceBuf::alloc(LOOP_CTRL_COUNT * prefill_cap * embd)?,
            d_mixed: DeviceBuf::alloc(3 * prefill_cap * embd)?,
            d_in_qkv: DeviceBuf::alloc(3 * prefill_cap * embd)?,
            d_ctrl_concat: DeviceBuf::alloc(prefill_cap * 2 * embd)?,
            d_ctrl_gate: DeviceBuf::alloc(prefill_cap * rank)?,
            d_ctrl_ws: DeviceBuf::alloc(ctrl_ws_bytes)?,
            d_q_raw: DeviceBuf::alloc(prefill_cap * q_dim)?,
            d_q_out: DeviceBuf::alloc(prefill_cap * q_dim)?,
            d_q_proj: DeviceBuf::alloc(prefill_cap * q_dim)?,
            d_k_raw: DeviceBuf::alloc(prefill_cap * kv_dim)?,
            d_v_raw: DeviceBuf::alloc(prefill_cap * kv_dim)?,
            d_r_raw: DeviceBuf::alloc(prefill_cap * rel_dim)?,
            d_r_out: DeviceBuf::alloc(prefill_cap * rel_dim)?,
            d_sinks: DeviceBuf::alloc(prefill_cap * n_head)?,
            d_gate: DeviceBuf::alloc(prefill_cap * q_dim)?,
            d_k_dyn: DeviceBuf::alloc(prefill_cap * dyn_dim)?,
            d_v_dyn: DeviceBuf::alloc(prefill_cap * dyn_dim)?,
            d_attn_ctx: DeviceBuf::alloc(prefill_cap * q_dim)?,
            d_wo_out: DeviceBuf::alloc(prefill_cap * embd)?,
            d_x_q8_1: DeviceBuf::alloc(q8_1_bytes)?,
            d_attn_ws: DeviceBuf::alloc(attn_ws_bytes)?,
            d_tq_params,
            d_moe_expert_ids: DeviceBuf::alloc(prefill_cap * n_experts_used)?,
            d_moe_expert_weights: DeviceBuf::alloc(prefill_cap * n_experts_used)?,
            d_moe_unique: DeviceBuf::alloc(n_experts)?,
            d_moe_offsets: DeviceBuf::alloc(n_experts + 1)?,
            d_moe_pair_tokens: DeviceBuf::alloc(prefill_cap * n_experts_used)?,
            d_moe_pair_slots: DeviceBuf::alloc(prefill_cap * n_experts_used)?,
            d_moe_n_unique: DeviceBuf::alloc(1)?,
            d_moe_router_ws: DeviceBuf::alloc(router_ws_bytes)?,
            d_moe_h: DeviceBuf::alloc(prefill_cap * n_experts_used * moe_ff)?,
            d_moe_down_ws: DeviceBuf::alloc(down_ws_bytes)?,
            d_moe_out: DeviceBuf::alloc(prefill_cap * embd)?,
            d_final_norm: DeviceBuf::alloc(prefill_cap * embd)?,
            d_logits: DeviceBuf::alloc(MAX_VERIFY_M * vocab_unpadded)?,
            d_argmax_ids: DeviceBuf::alloc(MAX_VERIFY_M)?,
            d_argmax_vals: DeviceBuf::alloc(MAX_VERIFY_M)?,
            d_lm_ws: DeviceBuf::alloc(lm_ws_bytes)?,
            d_captured_features: DeviceBuf::alloc(prefill_cap * n_extract * embd)?,
            profiler: InklingStageProfiler::new(profile_enabled)?,
        };
        stream.sync()?;
        Ok(exec)
    }

    pub fn gpu_alloc_bytes(&self) -> usize {
        self.swa_k_cache.byte_len()
            + self.swa_v_cache.byte_len()
            + self.full_k_cache.byte_len()
            + self.full_v_cache.byte_len()
            + self.kv_conv_hist_all.byte_len()
            + self.post_conv_hist_all.byte_len()
            + self.kv_conv_raw_verify.byte_len()
            + self.post_conv_raw_verify.byte_len()
            + self.d_embd.byte_len()
            + self.d_cur.byte_len()
            + self.d_prelude.byte_len()
            + self.d_ffn_inp.byte_len()
            + self.d_blocks.byte_len()
            + self.d_bank_blocks.byte_len()
            + self.d_bank_out.byte_len()
            + self.d_messages.byte_len()
            + self.d_mixed.byte_len()
            + self.d_in_qkv.byte_len()
            + self.d_ctrl_concat.byte_len()
            + self.d_ctrl_gate.byte_len()
            + self.d_ctrl_ws.byte_len()
            + self.d_q_raw.byte_len()
            + self.d_q_out.byte_len()
            + self.d_q_proj.byte_len()
            + self.d_k_raw.byte_len()
            + self.d_v_raw.byte_len()
            + self.d_r_raw.byte_len()
            + self.d_r_out.byte_len()
            + self.d_sinks.byte_len()
            + self.d_gate.byte_len()
            + self.d_k_dyn.byte_len()
            + self.d_v_dyn.byte_len()
            + self.d_attn_ctx.byte_len()
            + self.d_wo_out.byte_len()
            + self.d_x_q8_1.byte_len()
            + self.d_attn_ws.byte_len()
            + self.d_tq_params.byte_len()
            + self.d_moe_h.byte_len()
            + self.d_moe_down_ws.byte_len()
            + self.d_moe_out.byte_len()
            + self.d_final_norm.byte_len()
            + self.d_logits.byte_len()
            + self.d_captured_features.byte_len()
    }

    #[inline]
    pub fn sconv_snapshot_bytes(&self) -> usize {
        self.kv_conv_hist_all.byte_len() + self.post_conv_hist_all.byte_len()
    }

    #[inline]
    pub fn recurrent_snapshot_bytes(&self) -> usize {
        self.sconv_snapshot_bytes() + self.swa_k_cache.byte_len() + self.swa_v_cache.byte_len()
    }

    #[inline]
    pub fn captured_features_ptr(&self) -> *const f32 {
        self.d_captured_features.as_ptr()
    }

    #[inline]
    pub fn captured_features_offset_ptr(&self, token_offset: usize) -> *const f32 {
        let feat_dim = self.extract_steps.len().max(1) * self.embd;
        unsafe { self.d_captured_features.as_ptr().add(token_offset * feat_dim) }
    }

    #[inline]
    pub fn hip_graph_enabled(&self) -> bool {
        self.hip_graph_enabled
    }

    #[inline]
    pub fn max_paged_prefill_chunk(&self) -> usize {
        if self.is_paged_pool {
            self.swa_kv_cap
                .saturating_sub(self.spec.swa_window + 32)
                .min(self.prefill_cap)
                .max(64)
        } else {
            self.prefill_cap
        }
    }

    pub fn invalidate_graphs(&mut self, stream: &HipStream) -> Result<(), String> {
        if self.decode_graph.is_some() || !self.batched_graphs.is_empty() {
            stream.sync()?;
            self.decode_graph = None;
            self.batched_graphs.clear();
        }
        Ok(())
    }

    pub fn reset(&mut self, stream: &HipStream) -> Result<(), String> {
        self.kv_conv_hist_all.zero_async(stream)?;
        self.post_conv_hist_all.zero_async(stream)?;
        for row in &mut self.batch_bt_shadow {
            row.clear();
        }
        self.n_past = 0;
        Ok(())
    }

    /// Resets a single active slot's recurrent state (`sconv` histories + SWA ring) cleanly.
    pub fn reset_slot(&mut self, slot_id: usize, stream: &HipStream) -> Result<(), String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "reset_slot: slot_id {} >= max_slots {}",
                slot_id, self.max_slots
            ));
        }
        self.kv_conv_hist_all.zero_range_async(
            slot_id * self.kv_hist_slot_stride_floats,
            self.kv_hist_slot_stride_floats,
            stream,
        )?;
        self.post_conv_hist_all.zero_range_async(
            slot_id * self.post_hist_slot_stride_floats,
            self.post_hist_slot_stride_floats,
            stream,
        )?;
        Ok(())
    }

    /// Captures a compact Host-RAM recurrent checkpoint for `slot_id` at exact `pos_tokens`:
    /// uses pre-allocated `pinned_ckpt_buf` for zero-bounce-buffer DMA of `sconv` (`3.66 MiB`)
    /// + ONLY the `min(pos_tokens, 1024)` live trailing SWA tokens per layer.
    pub fn snapshot_slot_compact(
        &mut self,
        slot_id: usize,
        pos_tokens: usize,
        stream: &HipStream,
    ) -> Result<Vec<u8>, String> {
        if slot_id >= self.max_slots {
            return Err(format!("snapshot_slot_compact: invalid slot {}", slot_id));
        }
        let n_live = pos_tokens.min(self.spec.swa_window);
        let n_swa = self.slot_kv_index.iter().filter(|&&(s, _)| s).count();
        let kv_hist_bytes = self.kv_hist_slot_stride_floats * 4;
        let post_hist_bytes = self.post_hist_slot_stride_floats * 4;
        let swa_layer_live_bytes = n_live * self.kv_slot_bytes;
        let swa_total = n_swa * 2 * swa_layer_live_bytes;
        let payload_bytes = kv_hist_bytes + post_hist_bytes + swa_total;
        let total_bytes = 24 + payload_bytes;

        let mut blob = Vec::<u8>::with_capacity(total_bytes);
        blob.extend_from_slice(&INKLING_COMPACT_CKPT_MAGIC.to_le_bytes());
        blob.extend_from_slice(&(pos_tokens as u32).to_le_bytes());
        blob.extend_from_slice(&(n_live as u32).to_le_bytes());
        blob.extend_from_slice(&self.kv_code.to_le_bytes());
        blob.extend_from_slice(&(self.kv_slot_bytes as u32).to_le_bytes());

        #[cfg(abyss_rocm)]
        {
            if self.pinned_ckpt_buf.as_slice().len() < payload_bytes {
                self.pinned_ckpt_buf = PinnedBuf::alloc(payload_bytes)?;
            }
            let pinned_all = &mut self.pinned_ckpt_buf.as_mut_slice()[..payload_bytes];
            let (kv_bytes_mut, rest) = pinned_all.split_at_mut(kv_hist_bytes);
            let (post_bytes_mut, swa_buf) = rest.split_at_mut(post_hist_bytes);
            let kv_h = unsafe {
                std::slice::from_raw_parts_mut(
                    kv_bytes_mut.as_mut_ptr() as *mut f32,
                    self.kv_hist_slot_stride_floats,
                )
            };
            let post_h = unsafe {
                std::slice::from_raw_parts_mut(
                    post_bytes_mut.as_mut_ptr() as *mut f32,
                    self.post_hist_slot_stride_floats,
                )
            };
            self.kv_conv_hist_all.copy_to_host_async_at(
                slot_id * self.kv_hist_slot_stride_floats,
                kv_h,
                stream,
            )?;
            self.post_conv_hist_all.copy_to_host_async_at(
                slot_id * self.post_hist_slot_stride_floats,
                post_h,
                stream,
            )?;

            if n_live > 0 {
                let start_pos = pos_tokens - n_live;
                let ring_start = start_pos % self.swa_kv_cap;
                let first_len = n_live.min(self.swa_kv_cap - ring_start);
                let second_len = n_live - first_len;
                let first_bytes = first_len * self.kv_slot_bytes;
                let second_bytes = second_len * self.kv_slot_bytes;
                let slot_base = slot_id * self.swa_slot_stride_bytes;

                for layer_idx in 0..n_swa {
                    let layer_dev_base = slot_base + layer_idx * self.swa_kv_layer_bytes;
                    let k_dst_off = (layer_idx * 2) * swa_layer_live_bytes;
                    let v_dst_off = (layer_idx * 2 + 1) * swa_layer_live_bytes;

                    self.swa_k_cache.copy_to_host_async_at(
                        layer_dev_base + ring_start * self.kv_slot_bytes,
                        &mut swa_buf[k_dst_off..k_dst_off + first_bytes],
                        stream,
                    )?;
                    if second_bytes > 0 {
                        self.swa_k_cache.copy_to_host_async_at(
                            layer_dev_base,
                            &mut swa_buf[k_dst_off + first_bytes..k_dst_off + swa_layer_live_bytes],
                            stream,
                        )?;
                    }
                    self.swa_v_cache.copy_to_host_async_at(
                        layer_dev_base + ring_start * self.kv_slot_bytes,
                        &mut swa_buf[v_dst_off..v_dst_off + first_bytes],
                        stream,
                    )?;
                    if second_bytes > 0 {
                        self.swa_v_cache.copy_to_host_async_at(
                            layer_dev_base,
                            &mut swa_buf[v_dst_off + first_bytes..v_dst_off + swa_layer_live_bytes],
                            stream,
                        )?;
                    }
                }
            }
            stream.sync()?;
            blob.extend_from_slice(&self.pinned_ckpt_buf.as_slice()[..payload_bytes]);
            Ok(blob)
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = stream;
            blob.resize(total_bytes, 0);
            Ok(blob)
        }
    }

    /// Restores a compact Host-RAM recurrent checkpoint into `slot_id` via pinned DMA.
    pub fn restore_slot_compact(
        &mut self,
        slot_id: usize,
        blob: &[u8],
        stream: &HipStream,
    ) -> Result<usize, String> {
        if slot_id >= self.max_slots {
            return Err(format!("restore_slot_compact: invalid slot {}", slot_id));
        }
        if blob.len() < 24 {
            return Err("Compact Inkling checkpoint truncated".into());
        }
        let magic = u64::from_le_bytes(blob[0..8].try_into().unwrap());
        if magic != INKLING_COMPACT_CKPT_MAGIC {
            return Err("Invalid Inkling compact checkpoint magic".into());
        }
        let pos_tokens = u32::from_le_bytes(blob[8..12].try_into().unwrap()) as usize;
        let n_live = u32::from_le_bytes(blob[12..16].try_into().unwrap()) as usize;
        let kv_code = i32::from_le_bytes(blob[16..20].try_into().unwrap());
        let kv_slot_bytes = u32::from_le_bytes(blob[20..24].try_into().unwrap()) as usize;
        if kv_code != self.kv_code || kv_slot_bytes != self.kv_slot_bytes {
            return Err("Inkling compact checkpoint KV format mismatch".into());
        }

        let n_swa = self.slot_kv_index.iter().filter(|&&(s, _)| s).count();
        let kv_hist_bytes = self.kv_hist_slot_stride_floats * 4;
        let post_hist_bytes = self.post_hist_slot_stride_floats * 4;
        let swa_layer_live_bytes = n_live * self.kv_slot_bytes;
        let payload_bytes = kv_hist_bytes + post_hist_bytes + n_swa * 2 * swa_layer_live_bytes;
        let expected = 24 + payload_bytes;
        if blob.len() != expected {
            return Err(format!(
                "Inkling compact checkpoint byte size mismatch: got {}, expected {}",
                blob.len(),
                expected
            ));
        }

        #[cfg(abyss_rocm)]
        {
            if self.pinned_ckpt_buf.as_slice().len() < payload_bytes {
                self.pinned_ckpt_buf = PinnedBuf::alloc(payload_bytes)?;
            }
            self.pinned_ckpt_buf.as_mut_slice()[..payload_bytes].copy_from_slice(&blob[24..]);
            let pinned_all = &self.pinned_ckpt_buf.as_slice()[..payload_bytes];
            let (kv_bytes_slice, rest) = pinned_all.split_at(kv_hist_bytes);
            let (post_bytes_slice, swa_slice) = rest.split_at(post_hist_bytes);
            let kv_h = unsafe {
                std::slice::from_raw_parts(
                    kv_bytes_slice.as_ptr() as *const f32,
                    self.kv_hist_slot_stride_floats,
                )
            };
            let post_h = unsafe {
                std::slice::from_raw_parts(
                    post_bytes_slice.as_ptr() as *const f32,
                    self.post_hist_slot_stride_floats,
                )
            };
            self.kv_conv_hist_all.copy_from_host_async_at(
                slot_id * self.kv_hist_slot_stride_floats,
                kv_h,
                stream,
            )?;
            self.post_conv_hist_all.copy_from_host_async_at(
                slot_id * self.post_hist_slot_stride_floats,
                post_h,
                stream,
            )?;

            if n_live > 0 {
                let start_pos = pos_tokens - n_live;
                let ring_start = start_pos % self.swa_kv_cap;
                let first_len = n_live.min(self.swa_kv_cap - ring_start);
                let second_len = n_live - first_len;
                let first_bytes = first_len * self.kv_slot_bytes;
                let second_bytes = second_len * self.kv_slot_bytes;
                let slot_base = slot_id * self.swa_slot_stride_bytes;

                for layer_idx in 0..n_swa {
                    let layer_dev_base = slot_base + layer_idx * self.swa_kv_layer_bytes;
                    let k_src_off = (layer_idx * 2) * swa_layer_live_bytes;
                    let v_src_off = (layer_idx * 2 + 1) * swa_layer_live_bytes;

                    self.swa_k_cache.copy_from_host_async_at(
                        layer_dev_base + ring_start * self.kv_slot_bytes,
                        &swa_slice[k_src_off..k_src_off + first_bytes],
                        stream,
                    )?;
                    if second_bytes > 0 {
                        self.swa_k_cache.copy_from_host_async_at(
                            layer_dev_base,
                            &swa_slice[k_src_off + first_bytes..k_src_off + swa_layer_live_bytes],
                            stream,
                        )?;
                    }
                    self.swa_v_cache.copy_from_host_async_at(
                        layer_dev_base + ring_start * self.kv_slot_bytes,
                        &swa_slice[v_src_off..v_src_off + first_bytes],
                        stream,
                    )?;
                    if second_bytes > 0 {
                        self.swa_v_cache.copy_from_host_async_at(
                            layer_dev_base,
                            &swa_slice[v_src_off + first_bytes..v_src_off + swa_layer_live_bytes],
                            stream,
                        )?;
                    }
                }
            }
            stream.sync()?;
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = stream;
        }
        Ok(pos_tokens)
    }

    pub fn set_kv_type(&mut self, kv_type: KvCacheType, stream: &HipStream) -> Result<(), String> {
        if kv_type == self.kv_type {
            return self.reset(stream);
        }
        if self.is_paged_pool {
            return Err(
                "Dynamic KV type switching is not supported in continuous-batching paged pool mode"
                    .to_string(),
            );
        }
        let kv_code = kv_type_to_inkling_code(kv_type)?;
        let plan = InklingMemoryPlan::compute(&self.spec, self.ctx_size, kv_type)?;
        // Destroy captured graphs BEFORE reallocating KV buffers!
        self.invalidate_graphs(stream)?;
        self.swa_k_cache = DeviceBuf::alloc_zeroed(plan.swa_k_cache_bytes, stream)?;
        self.swa_v_cache = DeviceBuf::alloc_zeroed(plan.swa_v_cache_bytes, stream)?;
        self.full_k_cache = DeviceBuf::alloc_zeroed(plan.full_k_cache_bytes, stream)?;
        self.full_v_cache = DeviceBuf::alloc_zeroed(plan.full_v_cache_bytes, stream)?;
        self.kv_type = kv_type;
        self.kv_code = kv_code;
        self.kv_slot_bytes = plan.kv_slot_bytes;
        self.swa_kv_layer_bytes = plan.swa_kv_layer_bytes;
        self.full_kv_layer_bytes = plan.full_kv_layer_bytes;
        self.reset(stream)?;
        stream.sync()
    }

    pub fn snapshot_recurrent(&self, stream: &HipStream) -> Result<InklingRecurrentSnapshot, String> {
        // Avoid CPU zero-filling ~165 MiB before async GPU D2H overwrites every byte!
        #[cfg(abyss_rocm)]
        let (mut kv_conv_hist, mut post_conv_hist, mut swa_k_cache, mut swa_v_cache) = {
            let mut a = Vec::<f32>::with_capacity(self.kv_conv_hist_all.len());
            let mut b = Vec::<f32>::with_capacity(self.post_conv_hist_all.len());
            let mut c = Vec::<u8>::with_capacity(self.swa_k_cache.len());
            let mut d = Vec::<u8>::with_capacity(self.swa_v_cache.len());
            unsafe {
                a.set_len(self.kv_conv_hist_all.len());
                b.set_len(self.post_conv_hist_all.len());
                c.set_len(self.swa_k_cache.len());
                d.set_len(self.swa_v_cache.len());
            }
            (a, b, c, d)
        };
        #[cfg(not(abyss_rocm))]
        let (mut kv_conv_hist, mut post_conv_hist, mut swa_k_cache, mut swa_v_cache) = (
            vec![0.0f32; self.kv_conv_hist_all.len()],
            vec![0.0f32; self.post_conv_hist_all.len()],
            vec![0u8; self.swa_k_cache.len()],
            vec![0u8; self.swa_v_cache.len()],
        );
        self.kv_conv_hist_all
            .copy_to_host_async(&mut kv_conv_hist, stream)?;
        self.post_conv_hist_all
            .copy_to_host_async(&mut post_conv_hist, stream)?;
        self.swa_k_cache
            .copy_to_host_async(&mut swa_k_cache, stream)?;
        self.swa_v_cache
            .copy_to_host_async(&mut swa_v_cache, stream)?;
        stream.sync()?;
        Ok(InklingRecurrentSnapshot {
            n_past: self.n_past,
            kv_conv_hist,
            post_conv_hist,
            swa_k_cache,
            swa_v_cache,
        })
    }

    pub fn restore_recurrent(
        &mut self,
        snap: &InklingRecurrentSnapshot,
        stream: &HipStream,
    ) -> Result<(), String> {
        if snap.kv_conv_hist.len() != self.kv_conv_hist_all.len()
            || snap.post_conv_hist.len() != self.post_conv_hist_all.len()
            || snap.swa_k_cache.len() != self.swa_k_cache.len()
            || snap.swa_v_cache.len() != self.swa_v_cache.len()
        {
            return Err("InklingRecurrentSnapshot buffer length mismatch".to_string());
        }
        self.kv_conv_hist_all
            .copy_from_host_async(&snap.kv_conv_hist, stream)?;
        self.post_conv_hist_all
            .copy_from_host_async(&snap.post_conv_hist, stream)?;
        self.swa_k_cache
            .copy_from_host_async(&snap.swa_k_cache, stream)?;
        self.swa_v_cache
            .copy_from_host_async(&snap.swa_v_cache, stream)?;
        self.n_past = snap.n_past;
        stream.sync()
    }

    /// Double-buffered pinned CPU embedding lookup + async H2D copy into `self.d_embd`.
    fn stage_embeddings_h2d(
        &mut self,
        weights: &InklingWeights,
        tokens: &[u32],
        step_pos_opt: Option<i32>,
        stream: &HipStream,
    ) -> Result<(), String> {
        let m = tokens.len();
        if m == 0 || m > self.prefill_cap {
            return Err(format!(
                "stage_embeddings_h2d: invalid token count {} (max {})",
                m, self.prefill_cap
            ));
        }
        let slot = self.h2d_slot;
        self.h2d_slot ^= 1;
        if self.h2d_recorded[slot] {
            self.ev_h2d[slot].sync()?;
        }
        let n_floats = m * self.embd;
        weights
            .token_embd
            .embed_tokens_into(tokens, &mut self.pinned_embd[slot].as_mut_slice()[..n_floats]);
        let t_h2d = self.profiler.mark_start(stream);
        self.d_embd
            .copy_from_host_async(&self.pinned_embd[slot].as_slice()[..n_floats], stream)?;
        if let Some(pos) = step_pos_opt {
            self.pinned_step_pos[slot].as_mut_slice()[0] = pos;
            self.d_step_pos
                .copy_from_host_async(self.pinned_step_pos[slot].as_slice(), stream)?;
        }
        self.profiler
            .mark_end(InklingProfileStage::EmbedAndNorm, t_h2d, stream);
        self.ev_h2d[slot].record(stream)?;
        self.h2d_recorded[slot] = true;
        Ok(())
    }

    /// Double-buffered pinned CPU embedding lookup + per-sequence `(pos, slot_id)` staging
    /// into `d_embd`, `d_batch_pos`, and `d_batch_slot_ids` for `B = 1..=8` batched/paged steps.
    #[cfg(abyss_rocm)]
    fn stage_batch_embd_and_meta_h2d(
        &mut self,
        weights: &InklingWeights,
        tokens: &[u32],
        positions: &[i32],
        slot_ids: &[i32],
        stream: &HipStream,
    ) -> Result<(), String> {
        let b = tokens.len();
        if b == 0 || b > MAX_VERIFY_M || positions.len() != b || slot_ids.len() != b {
            return Err(format!(
                "stage_batch_embd_and_meta_h2d: invalid batch size {} (max {})",
                b, MAX_VERIFY_M
            ));
        }
        let slot = self.h2d_slot;
        self.h2d_slot ^= 1;
        if self.h2d_recorded[slot] {
            self.ev_h2d[slot].sync()?;
        }
        let n_floats = b * self.embd;
        weights
            .token_embd
            .embed_tokens_into(tokens, &mut self.pinned_embd[slot].as_mut_slice()[..n_floats]);
        self.pinned_batch_pos[slot].as_mut_slice()[..b].copy_from_slice(positions);
        self.pinned_batch_slot_ids[slot].as_mut_slice()[..b].copy_from_slice(slot_ids);

        let t_h2d = self.profiler.mark_start(stream);
        self.d_embd
            .copy_from_host_async(&self.pinned_embd[slot].as_slice()[..n_floats], stream)?;
        self.d_batch_pos.copy_from_host_async_at(
            0,
            &self.pinned_batch_pos[slot].as_slice()[..b],
            stream,
        )?;
        self.d_batch_slot_ids.copy_from_host_async_at(
            0,
            &self.pinned_batch_slot_ids[slot].as_slice()[..b],
            stream,
        )?;
        self.profiler
            .mark_end(InklingProfileStage::EmbedAndNorm, t_h2d, stream);
        self.ev_h2d[slot].record(stream)?;
        self.h2d_recorded[slot] = true;
        Ok(())
    }

    /// Uploads one sequence's Full-KV block table into row `row` of `d_batch_block_tables`.
    /// Uses `batch_bt_shadow[row]` so steady-state decode (`B = 1..=8`) copies `0 B` for 63/64
    /// steps and only `4 B` on each `64`-token page boundary!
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
                "row {} block_table len {} exceeds max_pages_per_seq {}",
                row, len, stride
            ));
        }
        if len == 0 {
            return Ok(());
        }
        if self.batch_bt_shadow[row].as_slice() == block_table {
            return Ok(());
        }
        let base = row * stride;
        let shadow_len = self.batch_bt_shadow[row].len();
        if len > shadow_len && block_table[..shadow_len] == self.batch_bt_shadow[row][..] {
            // Pure append: writes to disjoint tail `[base + shadow_len .. base + len]`.
            let dst =
                &mut self.pinned_batch_block_tables.as_mut_slice()[base + shadow_len..base + len];
            for (d, &p) in dst.iter_mut().zip(&block_table[shadow_len..len]) {
                *d = p as i32;
            }
            self.d_batch_block_tables.copy_from_host_async_at(
                base + shadow_len,
                &self.pinned_batch_block_tables.as_slice()[base + shadow_len..base + len],
                stream,
            )?;
            self.batch_bt_shadow[row].extend_from_slice(&block_table[shadow_len..len]);
            return Ok(());
        }
        // Full row rewrite: sync stream once if this row previously held live pinned data.
        if shadow_len > 0 && !*synced_already {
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

    /// Uploads per-sequence block tables for a `B = 2..=8` continuous batching decode tick
    /// using the 8-row `batch_bt_shadow` (0 B H2D on 63/64 steps, 4 B on page append!).
    #[cfg(abyss_rocm)]
    fn upload_batch_block_tables(
        &mut self,
        items: &[BatchedDecodeItem<'_>],
        stream: &HipStream,
    ) -> Result<(), String> {
        let mut synced = false;
        for (row, item) in items.iter().enumerate() {
            self.upload_block_table_row(row, item.block_table, &mut synced, stream)?;
        }
        Ok(())
    }

    /// Copies `[M, embd]` from `src_dev` into feature slot `feat_slot` of `d_captured_features`
    /// (`[M, n_extract * embd]` interleaved per token) via pure GPU kernel (100% HIP-Graph-safe!).
    #[cfg(abyss_rocm)]
    fn capture_feature_slot(
        &mut self,
        src_dev: *const f32,
        feat_slot: usize,
        m: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let n_extract = self.extract_steps.len();
        if feat_slot >= n_extract {
            return Ok(());
        }
        hip_check(
            unsafe {
                inkling_dflash_capture_hidden(
                    src_dev,
                    self.d_captured_features.as_mut_ptr(),
                    m as i32,
                    self.embd as i32,
                    n_extract as i32,
                    feat_slot as i32,
                    st,
                )
            },
            "inkling dflash_capture_hidden",
        )
    }

    /// Core 48-logical-visit forward pass from `self.d_embd [M, H]` -> `self.d_final_norm`.
    /// When `graph_bucket.is_some()`, uses `_graph` kernels reading `*d_step_pos` (for `M == 1`).
    /// When `need_any_final_norm == false && !capture_features`, skips the final mix+norm kernel
    /// completely (intermediate prefill / unscored PPL chunks).
    /// When `need_any_final_norm == true && !need_all_final_norm && !capture_features && m > 1`,
    /// computes `d_final_norm` ONLY for the final token `m - 1` (`d_final_norm[0..H]`)!
    #[cfg(abyss_rocm)]
    #[allow(clippy::too_many_arguments)]
    fn record_forward_body(
        &mut self,
        weights: &InklingWeights,
        m: usize,
        base_pos: usize,
        update_hist: bool,
        capture_features: bool,
        need_any_final_norm: bool,
        need_all_final_norm: bool,
        graph_bucket: Option<InklingDecodeGraphBucket>,
        stream: &HipStream,
    ) -> Result<(), String> {
        self.record_forward_body_with_mode(
            weights,
            m,
            InklingDispatchMode::Linear {
                base_pos,
                graph_bucket,
            },
            update_hist,
            capture_features,
            need_any_final_norm,
            need_all_final_norm,
            stream,
        )
    }

    #[cfg(abyss_rocm)]
    #[allow(clippy::too_many_arguments)]
    fn record_forward_body_with_mode(
        &mut self,
        weights: &InklingWeights,
        m: usize,
        dispatch_mode: InklingDispatchMode,
        update_hist: bool,
        capture_features: bool,
        need_any_final_norm: bool,
        need_all_final_norm: bool,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let m_i32 = m as i32;
        let h = self.embd;
        let h_i32 = h as i32;
        let q_dim_i32 = self.q_dim as i32;
        let kv_dim_i32 = self.kv_dim as i32;
        let rel_dim_i32 = self.rel_dim as i32;
        let n_head_i32 = self.n_head as i32;
        let dyn_dim_i32 = self.dyn_dim as i32;
        let moe_ff_i32 = self.moe_ff as i32;
        let n_exp_i32 = self.n_experts as i32;
        let top_k_i32 = self.n_experts_used as i32;
        let rank_i32 = self.spec.loop_gate_rank as i32;
        let eps = self.spec.rms_norm_eps;
        let qk_clip = self.spec.qk_clip;
        let rel_clip = self.spec.rel_clip;
        let log_floor = self.spec.log_scale_floor as i32;
        let log_alpha = self.spec.log_scale_alpha;
        let swa_window = self.spec.swa_window as i32;
        let route_scale = self.spec.route_scale;
        let situ_beta = self.spec.situ_beta;
        let situ_linear_beta = self.spec.situ_linear_beta;
        let upd_i32 = if update_hist { 1 } else { 0 };
        let mh = m * h;
        let block_stride = self.block_stride_floats;
        let use_q8 = self.use_q8_1 && m <= MAX_VERIFY_M;
        let ctrl_ws_opt = if m > 8 {
            self.d_ctrl_ws.as_mut_void_ptr()
        } else {
            std::ptr::null_mut()
        };
        let is_graph = match dispatch_mode {
            InklingDispatchMode::Linear { graph_bucket, .. } => graph_bucket.is_some(),
            InklingDispatchMode::SingleSeqPaged { .. }
            | InklingDispatchMode::PackedPaged { .. } => false,
            InklingDispatchMode::BatchedPaged { is_graph, .. } => is_graph,
        };
        let prof = !is_graph && self.profiler.enabled;

        // 1. Embedding RMSNorm: d_embd -> d_cur
        let t_emb = if prof { self.profiler.mark_start(stream) } else { None };
        hip_check(
            unsafe {
                inkling_rmsnorm_f32(
                    self.d_embd.as_ptr(),
                    weights.token_embd_norm.dev_ptr,
                    weights.token_embd_norm.dtype_id(),
                    self.d_cur.as_mut_ptr(),
                    m_i32,
                    h_i32,
                    eps,
                    st,
                )
            },
            "inkling token_embd_norm",
        )?;
        if prof {
            self.profiler
                .mark_end(InklingProfileStage::EmbedAndNorm, t_emb, stream);
        }

        let prelude_n_blocks = if self.spec.is_looped {
            self.spec.loop_start / self.spec.attn_res_block_size
        } else {
            0
        };
        let mut n_blocks: usize = 0;
        let mut n_bank_blocks: usize = 0;
        let n_visits = self.schedule.len();

        for visit_idx in 0..n_visits {
            let visit = self.schedule[visit_idx];
            let layer = &weights.layers[visit.phys_layer];
            let slot = visit.cache_slot;
            let is_swa = visit.is_swa;
            let is_swa_i32 = if is_swa { 1 } else { 0 };
            let n_extent = self.spec.rel_extent_layer(visit.phys_layer) as i32;

            // ---- A. Loop pass transition + Block AttnRes + Rank-64 Cross-Pass Controller ----
            if visit.resets_for_next_pass || visit.has_loop_ctrl {
                let t_lc = if prof { self.profiler.mark_start(stream) } else { None };
                if visit.resets_for_next_pass {
                    // bank = blocks[prelude_n_blocks + 1 .. n_blocks], bank_out = cur,
                    // cur = prelude, blocks = prelude_blocks (exact match to inkling2-loop.cpp:94-99!)
                    n_bank_blocks = n_blocks.saturating_sub(prelude_n_blocks + 1);
                    for b in 0..n_bank_blocks {
                        let src_blk = unsafe {
                            self.d_blocks
                                .as_ptr()
                                .add((prelude_n_blocks + 1 + b) * block_stride)
                        };
                        hip_check(
                            unsafe {
                                inkling_push_block_f32(
                                    src_blk,
                                    self.d_bank_blocks.as_mut_ptr(),
                                    b as i32,
                                    block_stride,
                                    m_i32,
                                    h_i32,
                                    st,
                                )
                            },
                            "inkling loop bank push",
                        )?;
                    }
                    hip_check(
                        unsafe {
                            inkling_push_block_f32(
                                self.d_cur.as_ptr(),
                                self.d_bank_out.as_mut_ptr(),
                                0,
                                block_stride,
                                m_i32,
                                h_i32,
                                st,
                            )
                        },
                        "inkling loop bank_out copy",
                    )?;
                    hip_check(
                        unsafe {
                            inkling_push_block_f32(
                                self.d_prelude.as_ptr(),
                                self.d_cur.as_mut_ptr(),
                                0,
                                block_stride,
                                m_i32,
                                h_i32,
                                st,
                            )
                        },
                        "inkling loop prelude reset",
                    )?;
                    n_blocks = prelude_n_blocks;
                }

                // Cross-pass message mixing (`pass > 0` in looped core) -> d_messages [4, M, H]
                if visit.has_loop_ctrl {
                    let lc = layer.loop_ctrl.as_ref().ok_or_else(|| {
                        format!(
                            "Missing loop_ctrl weights on physical layer {}",
                            visit.phys_layer
                        )
                    })?;
                    let bank_ptr = if n_bank_blocks > 0 {
                        self.d_bank_blocks.as_ptr()
                    } else {
                        std::ptr::null()
                    };
                    hip_check(
                        unsafe {
                            inkling_attn_res_mix(
                                bank_ptr,
                                block_stride,
                                n_bank_blocks as i32,
                                self.d_bank_out.as_ptr(),
                                lc.msg_query.as_f32_ptr(),
                                LOOP_CTRL_COUNT as i32,
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                0,
                                self.d_messages.as_mut_ptr(),
                                m_i32,
                                h_i32,
                                eps,
                                st,
                            )
                        },
                        "inkling loop msg mix",
                    )?;
                }
                if prof {
                    self.profiler
                        .mark_end(InklingProfileStage::LoopCtrl, t_lc, stream);
                }
            }

            // Compute attention inputs `in_q`, `in_k`, `in_v` inside `self.d_in_qkv`
            let shared_qkv_in: bool;
            if layer.attn_res_query.is_none() {
                let t_res = if prof { self.profiler.mark_start(stream) } else { None };
                // Layer 0 (SWA, prelude, no loop ctrl): just RMSNorm(cur, attn_norm)
                let norm = match layer.attn_norm {
                    InklingAttnNorm::Swa { norm } => norm,
                    InklingAttnNorm::Full { q_norm, .. } => q_norm,
                };
                hip_check(
                    unsafe {
                        inkling_rmsnorm_f32(
                            self.d_cur.as_ptr(),
                            norm.dev_ptr,
                            norm.dtype_id(),
                            self.d_in_qkv.as_mut_ptr(),
                            m_i32,
                            h_i32,
                            eps,
                            st,
                        )
                    },
                    "inkling L0 attn_norm",
                )?;
                if prof {
                    self.profiler
                        .mark_end(InklingProfileStage::AttnResMix, t_res, stream);
                }
                shared_qkv_in = true;
            } else if !visit.has_loop_ctrl {
                let t_res = if prof { self.profiler.mark_start(stream) } else { None };
                let arq = layer.attn_res_query.as_ref().unwrap();
                let blocks_ptr = if n_blocks > 0 {
                    self.d_blocks.as_ptr()
                } else {
                    std::ptr::null()
                };
                match layer.attn_norm {
                    InklingAttnNorm::Swa { norm } => {
                        hip_check(
                            unsafe {
                                inkling_attn_res_mix(
                                    blocks_ptr,
                                    block_stride,
                                    n_blocks as i32,
                                    self.d_cur.as_ptr(),
                                    arq.as_f32_ptr(),
                                    1,
                                    norm.dev_ptr,
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    norm.dtype_id(),
                                    self.d_in_qkv.as_mut_ptr(),
                                    m_i32,
                                    h_i32,
                                    eps,
                                    st,
                                )
                            },
                            "inkling swa attn_res_mix+norm",
                        )?;
                        shared_qkv_in = true;
                    }
                    InklingAttnNorm::Full {
                        q_norm,
                        k_norm,
                        v_norm,
                    } => {
                        hip_check(
                            unsafe {
                                inkling_attn_res_mix(
                                    blocks_ptr,
                                    block_stride,
                                    n_blocks as i32,
                                    self.d_cur.as_ptr(),
                                    arq.as_f32_ptr(),
                                    3,
                                    q_norm.dev_ptr,
                                    k_norm.dev_ptr,
                                    v_norm.dev_ptr,
                                    q_norm.dtype_id(),
                                    self.d_in_qkv.as_mut_ptr(),
                                    m_i32,
                                    h_i32,
                                    eps,
                                    st,
                                )
                            },
                            "inkling full attn_res_mix+norm",
                        )?;
                        shared_qkv_in = false;
                    }
                }
                if prof {
                    self.profiler
                        .mark_end(InklingProfileStage::AttnResMix, t_res, stream);
                }
            } else {
                // Looped core pass 1 or 2: mix without norm -> 3 rank-64 controllers -> RMSNorm!
                let t_res = if prof { self.profiler.mark_start(stream) } else { None };
                let arq = layer.attn_res_query.as_ref().unwrap();
                let lc = layer.loop_ctrl.as_ref().unwrap();
                let blocks_ptr = if n_blocks > 0 {
                    self.d_blocks.as_ptr()
                } else {
                    std::ptr::null()
                };
                let n_q = if is_swa { 1 } else { 3 };
                hip_check(
                    unsafe {
                        inkling_attn_res_mix(
                            blocks_ptr,
                            block_stride,
                            n_blocks as i32,
                            self.d_cur.as_ptr(),
                            arq.as_f32_ptr(),
                            n_q,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            self.d_mixed.as_mut_ptr(),
                            m_i32,
                            h_i32,
                            eps,
                            st,
                        )
                    },
                    "inkling loop attn_res_mix",
                )?;
                if prof {
                    self.profiler
                        .mark_end(InklingProfileStage::AttnResMix, t_res, stream);
                }

                let t_lc = if prof { self.profiler.mark_start(stream) } else { None };
                let norms: [GpuTensor; 3] = match layer.attn_norm {
                    InklingAttnNorm::Swa { norm } => [norm, norm, norm],
                    InklingAttnNorm::Full {
                        q_norm,
                        k_norm,
                        v_norm,
                    } => [q_norm, k_norm, v_norm],
                };
                for j in 0..3usize {
                    let mixed_j = unsafe {
                        self.d_mixed
                            .as_ptr()
                            .add(if is_swa { 0 } else { j * mh })
                    };
                    let msg_j = unsafe { self.d_messages.as_ptr().add(j * mh) };
                    let dst_j = unsafe { self.d_in_qkv.as_mut_ptr().add(j * mh) };
                    let down_is_flt = matches!(
                        lc.ctrl_down[j].dtype,
                        GgmlType::BF16 | GgmlType::F16 | GgmlType::F32
                    );
                    let gf_same_as_down = lc.ctrl_gain[j].dtype == lc.ctrl_down[j].dtype
                        && lc.ctrl_forget[j].dtype == lc.ctrl_down[j].dtype;
                    if m > 8 && rank_i32 <= 64 && down_is_flt && gf_same_as_down {
                        hip_check(
                            unsafe {
                                inkling_loop_ctrl_fused(
                                    mixed_j,
                                    msg_j,
                                    lc.ctrl_down[j].dev_ptr,
                                    lc.ctrl_gain[j].dev_ptr,
                                    lc.ctrl_forget[j].dev_ptr,
                                    lc.ctrl_down[j].dtype_id(),
                                    norms[j].dev_ptr,
                                    norms[j].dtype_id(),
                                    dst_j,
                                    m_i32,
                                    h_i32,
                                    rank_i32,
                                    eps,
                                    st,
                                )
                            },
                            "inkling loop ctrl fused",
                        )?;
                    } else {
                        if m > 8 && rank_i32 <= 64 && down_is_flt {
                            hip_check(
                                unsafe {
                                    inkling_loop_ctrl_norm_down(
                                        mixed_j,
                                        msg_j,
                                        lc.ctrl_down[j].dev_ptr,
                                        lc.ctrl_down[j].dtype_id(),
                                        self.d_ctrl_gate.as_mut_ptr(),
                                        m_i32,
                                        h_i32,
                                        rank_i32,
                                        eps,
                                        st,
                                    )
                                },
                                "inkling loop ctrl norm_down",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    inkling_loop_ctrl_norm_concat(
                                        mixed_j,
                                        msg_j,
                                        self.d_ctrl_concat.as_mut_ptr(),
                                        m_i32,
                                        h_i32,
                                        eps,
                                        st,
                                    )
                                },
                                "inkling loop ctrl norm_concat",
                            )?;
                            hip_check(
                                unsafe {
                                    inkling_gemm_f32(
                                        lc.ctrl_down[j].dev_ptr,
                                        lc.ctrl_down[j].dtype_id(),
                                        self.d_ctrl_concat.as_ptr(),
                                        self.d_ctrl_gate.as_mut_ptr(),
                                        m_i32,
                                        rank_i32,
                                        2 * h_i32,
                                        0,
                                        st,
                                    )
                                },
                                "inkling loop ctrl down",
                            )?;
                        }
                        hip_check(
                            unsafe {
                                inkling_loop_ctrl_apply_norm(
                                    mixed_j,
                                    msg_j,
                                    self.d_ctrl_gate.as_ptr(),
                                    lc.ctrl_gain[j].dev_ptr,
                                    lc.ctrl_forget[j].dev_ptr,
                                    lc.ctrl_gain[j].dtype_id(),
                                    norms[j].dev_ptr,
                                    norms[j].dtype_id(),
                                    dst_j,
                                    ctrl_ws_opt,
                                    m_i32,
                                    h_i32,
                                    rank_i32,
                                    eps,
                                    st,
                                )
                            },
                            "inkling loop ctrl apply_norm",
                        )?;
                    }
                }
                if prof {
                    self.profiler
                        .mark_end(InklingProfileStage::LoopCtrl, t_lc, stream);
                }
                shared_qkv_in = false;
            }

            // ---- B. Attention Projections (Q, K, V, R, Sinks, Gate, optional Full dyn taps) ----
            let t_ap = if prof { self.profiler.mark_start(stream) } else { None };
            let in_q = self.d_in_qkv.as_ptr();
            let in_k = if shared_qkv_in {
                in_q
            } else {
                unsafe { self.d_in_qkv.as_ptr().add(mh) }
            };
            let in_v = if shared_qkv_in {
                in_q
            } else {
                unsafe { self.d_in_qkv.as_ptr().add(2 * mh) }
            };

            // Route K_raw/V_raw directly into verify staging when update_hist == false (0 copies!)
            let (k_raw_mut, v_raw_mut) = if !update_hist {
                let k_off = (2 * slot) * MAX_VERIFY_M * self.kv_dim;
                let v_off = (2 * slot + 1) * MAX_VERIFY_M * self.kv_dim;
                unsafe {
                    (
                        self.kv_conv_raw_verify.as_mut_ptr().add(k_off),
                        self.kv_conv_raw_verify.as_mut_ptr().add(v_off),
                    )
                }
            } else {
                (self.d_k_raw.as_mut_ptr(), self.d_v_raw.as_mut_ptr())
            };

            let q_q8_opt = if use_q8
                && (dtype_supports_inkling_q8_1(layer.wq.dtype)
                    || dtype_supports_inkling_q8_1(layer.attn_rel.dtype)
                    || dtype_supports_inkling_q8_1(layer.wqkv_gate.dtype)
                    || (shared_qkv_in
                        && (dtype_supports_inkling_q8_1(layer.wk.dtype)
                            || dtype_supports_inkling_q8_1(layer.wv.dtype))))
            {
                hip_check(
                    unsafe {
                        inkling_quantize_x_q8_1(
                            in_q,
                            self.d_x_q8_1.as_mut_void_ptr(),
                            m_i32,
                            h_i32,
                            st,
                        )
                    },
                    "inkling quantize_x_q8_1 in_q",
                )?;
                Some(self.d_x_q8_1.as_void_ptr())
            } else {
                None
            };

            dispatch_inkling_gemm(
                &layer.wq,
                in_q,
                q_q8_opt,
                self.d_q_raw.as_mut_ptr(),
                m_i32,
                q_dim_i32,
                h_i32,
                0,
                st,
                "inkling wq",
            )?;
            dispatch_inkling_gemm(
                &layer.attn_rel,
                in_q,
                q_q8_opt,
                self.d_r_raw.as_mut_ptr(),
                m_i32,
                rel_dim_i32,
                h_i32,
                0,
                st,
                "inkling attn_rel",
            )?;
            dispatch_inkling_gemm(
                &layer.wqkv_gate,
                in_q,
                q_q8_opt,
                self.d_gate.as_mut_ptr(),
                m_i32,
                q_dim_i32,
                h_i32,
                0,
                st,
                "inkling wqkv_gate",
            )?;
            dispatch_inkling_gemm(
                &layer.attn_sink_proj,
                in_q,
                None,
                self.d_sinks.as_mut_ptr(),
                m_i32,
                n_head_i32,
                h_i32,
                0,
                st,
                "inkling attn_sink_proj",
            )?;

            if shared_qkv_in {
                dispatch_inkling_gemm(
                    &layer.wk,
                    in_q,
                    q_q8_opt,
                    k_raw_mut,
                    m_i32,
                    kv_dim_i32,
                    h_i32,
                    0,
                    st,
                    "inkling wk",
                )?;
                dispatch_inkling_gemm(
                    &layer.wv,
                    in_q,
                    q_q8_opt,
                    v_raw_mut,
                    m_i32,
                    kv_dim_i32,
                    h_i32,
                    0,
                    st,
                    "inkling wv",
                )?;
            } else {
                let k_q8_opt = if use_q8 && dtype_supports_inkling_q8_1(layer.wk.dtype) {
                    hip_check(
                        unsafe {
                            inkling_quantize_x_q8_1(
                                in_k,
                                self.d_x_q8_1.as_mut_void_ptr(),
                                m_i32,
                                h_i32,
                                st,
                            )
                        },
                        "inkling quantize_x_q8_1 in_k",
                    )?;
                    Some(self.d_x_q8_1.as_void_ptr())
                } else {
                    None
                };
                dispatch_inkling_gemm(
                    &layer.wk,
                    in_k,
                    k_q8_opt,
                    k_raw_mut,
                    m_i32,
                    kv_dim_i32,
                    h_i32,
                    0,
                    st,
                    "inkling wk",
                )?;
                if let Some(ref kp) = layer.attn_k_conv_proj {
                    dispatch_inkling_gemm(
                        kp,
                        in_k,
                        None,
                        self.d_k_dyn.as_mut_ptr(),
                        m_i32,
                        dyn_dim_i32,
                        h_i32,
                        0,
                        st,
                        "inkling k_conv_proj",
                    )?;
                }

                let v_q8_opt = if use_q8 && dtype_supports_inkling_q8_1(layer.wv.dtype) {
                    hip_check(
                        unsafe {
                            inkling_quantize_x_q8_1(
                                in_v,
                                self.d_x_q8_1.as_mut_void_ptr(),
                                m_i32,
                                h_i32,
                                st,
                            )
                        },
                        "inkling quantize_x_q8_1 in_v",
                    )?;
                    Some(self.d_x_q8_1.as_void_ptr())
                } else {
                    None
                };
                dispatch_inkling_gemm(
                    &layer.wv,
                    in_v,
                    v_q8_opt,
                    v_raw_mut,
                    m_i32,
                    kv_dim_i32,
                    h_i32,
                    0,
                    st,
                    "inkling wv",
                )?;
                if let Some(ref vp) = layer.attn_v_conv_proj {
                    dispatch_inkling_gemm(
                        vp,
                        in_v,
                        None,
                        self.d_v_dyn.as_mut_ptr(),
                        m_i32,
                        dyn_dim_i32,
                        h_i32,
                        0,
                        st,
                        "inkling v_conv_proj",
                    )?;
                }
            }
            if prof {
                self.profiler
                    .mark_end(InklingProfileStage::AttnProj, t_ap, stream);
            }

            // ---- C. Fused Attention Prep: K/V SConv + Q/K/R Clip + Full Tau + V RMSNorm + KV Store ----
            let t_prep = if prof { self.profiler.mark_start(stream) } else { None };
            let (slot_is_swa, sub_idx) = self.slot_kv_index[slot];
            debug_assert_eq!(slot_is_swa, is_swa);
            let active_slot = match dispatch_mode {
                InklingDispatchMode::SingleSeqPaged { slot_id, .. } => slot_id,
                _ => 0usize,
            };
            let (k_cache_ptr, v_cache_ptr, kv_cap_i32) = if is_swa {
                let off = active_slot * self.swa_slot_stride_bytes + sub_idx * self.swa_kv_layer_bytes;
                unsafe {
                    (
                        self.swa_k_cache.as_mut_ptr().add(off) as *mut c_void,
                        self.swa_v_cache.as_mut_ptr().add(off) as *mut c_void,
                        self.swa_kv_cap as i32,
                    )
                }
            } else {
                let off = sub_idx * self.full_kv_layer_bytes;
                unsafe {
                    (
                        self.full_k_cache.as_mut_ptr().add(off) as *mut c_void,
                        self.full_v_cache.as_mut_ptr().add(off) as *mut c_void,
                        0i32,
                    )
                }
            };
            let k_hist_layer_off = (2 * slot) * 3 * self.kv_dim;
            let v_hist_layer_off = (2 * slot + 1) * 3 * self.kv_dim;
            let k_hist_ptr = unsafe {
                self.kv_conv_hist_all
                    .as_mut_ptr()
                    .add(active_slot * self.kv_hist_slot_stride_floats + k_hist_layer_off)
            };
            let v_hist_ptr = unsafe {
                self.kv_conv_hist_all
                    .as_mut_ptr()
                    .add(active_slot * self.kv_hist_slot_stride_floats + v_hist_layer_off)
            };
            let k_dyn_opt = if is_swa {
                std::ptr::null()
            } else {
                self.d_k_dyn.as_ptr()
            };
            let v_dyn_opt = if is_swa {
                std::ptr::null()
            } else {
                self.d_v_dyn.as_ptr()
            };

            match dispatch_mode {
                InklingDispatchMode::Linear {
                    base_pos,
                    graph_bucket,
                } => {
                    let is_lin_graph = graph_bucket.is_some();
                    if self.kv_code == INKLING_KV_TURBO4 {
                        if is_lin_graph {
                            hip_check(
                                unsafe {
                                    inkling_attn_prep_and_store_turbo4_graph(
                                        self.d_q_raw.as_ptr(),
                                        k_raw_mut as *const f32,
                                        v_raw_mut as *const f32,
                                        self.d_r_raw.as_ptr(),
                                        layer.attn_q_clip.as_f32_ptr(),
                                        layer.attn_rel_clip.as_f32_ptr(),
                                        layer.attn_k_conv.dev_ptr,
                                        layer.attn_v_conv.dev_ptr,
                                        layer.attn_k_conv.dtype_id(),
                                        k_dyn_opt,
                                        v_dyn_opt,
                                        self.d_tq_params.as_ptr(),
                                        k_hist_ptr,
                                        v_hist_ptr,
                                        self.d_q_out.as_mut_ptr(),
                                        self.d_q_proj.as_mut_ptr(),
                                        self.d_r_out.as_mut_ptr(),
                                        k_cache_ptr,
                                        v_cache_ptr,
                                        kv_cap_i32,
                                        is_swa_i32,
                                        m_i32,
                                        self.d_step_pos.as_ptr(),
                                        qk_clip,
                                        rel_clip,
                                        log_floor,
                                        log_alpha,
                                        eps,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "inkling attn_prep_and_store_turbo4_graph",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    inkling_attn_prep_and_store_turbo4(
                                        self.d_q_raw.as_ptr(),
                                        k_raw_mut as *const f32,
                                        v_raw_mut as *const f32,
                                        self.d_r_raw.as_ptr(),
                                        layer.attn_q_clip.as_f32_ptr(),
                                        layer.attn_rel_clip.as_f32_ptr(),
                                        layer.attn_k_conv.dev_ptr,
                                        layer.attn_v_conv.dev_ptr,
                                        layer.attn_k_conv.dtype_id(),
                                        k_dyn_opt,
                                        v_dyn_opt,
                                        self.d_tq_params.as_ptr(),
                                        k_hist_ptr,
                                        v_hist_ptr,
                                        self.d_q_out.as_mut_ptr(),
                                        self.d_q_proj.as_mut_ptr(),
                                        self.d_r_out.as_mut_ptr(),
                                        k_cache_ptr,
                                        v_cache_ptr,
                                        kv_cap_i32,
                                        is_swa_i32,
                                        m_i32,
                                        base_pos as i32,
                                        qk_clip,
                                        rel_clip,
                                        log_floor,
                                        log_alpha,
                                        eps,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "inkling attn_prep_and_store_turbo4",
                            )?;
                        }
                    } else if is_lin_graph {
                        hip_check(
                            unsafe {
                                inkling_attn_prep_and_store_graph(
                                    self.d_q_raw.as_ptr(),
                                    k_raw_mut as *const f32,
                                    v_raw_mut as *const f32,
                                    self.d_r_raw.as_ptr(),
                                    layer.attn_q_clip.as_f32_ptr(),
                                    layer.attn_rel_clip.as_f32_ptr(),
                                    layer.attn_k_conv.dev_ptr,
                                    layer.attn_v_conv.dev_ptr,
                                    layer.attn_k_conv.dtype_id(),
                                    k_dyn_opt,
                                    v_dyn_opt,
                                    k_hist_ptr,
                                    v_hist_ptr,
                                    self.d_q_out.as_mut_ptr(),
                                    self.d_r_out.as_mut_ptr(),
                                    k_cache_ptr,
                                    v_cache_ptr,
                                    self.kv_code,
                                    kv_cap_i32,
                                    is_swa_i32,
                                    m_i32,
                                    self.d_step_pos.as_ptr(),
                                    qk_clip,
                                    rel_clip,
                                    log_floor,
                                    log_alpha,
                                    eps,
                                    upd_i32,
                                    st,
                                )
                            },
                            "inkling attn_prep_and_store_graph",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                inkling_attn_prep_and_store(
                                    self.d_q_raw.as_ptr(),
                                    k_raw_mut as *const f32,
                                    v_raw_mut as *const f32,
                                    self.d_r_raw.as_ptr(),
                                    layer.attn_q_clip.as_f32_ptr(),
                                    layer.attn_rel_clip.as_f32_ptr(),
                                    layer.attn_k_conv.dev_ptr,
                                    layer.attn_v_conv.dev_ptr,
                                    layer.attn_k_conv.dtype_id(),
                                    k_dyn_opt,
                                    v_dyn_opt,
                                    k_hist_ptr,
                                    v_hist_ptr,
                                    self.d_q_out.as_mut_ptr(),
                                    self.d_r_out.as_mut_ptr(),
                                    k_cache_ptr,
                                    v_cache_ptr,
                                    self.kv_code,
                                    kv_cap_i32,
                                    is_swa_i32,
                                    m_i32,
                                    base_pos as i32,
                                    qk_clip,
                                    rel_clip,
                                    log_floor,
                                    log_alpha,
                                    eps,
                                    upd_i32,
                                    st,
                                )
                            },
                            "inkling attn_prep_and_store",
                        )?;
                    }
                }
                InklingDispatchMode::SingleSeqPaged {
                    base_pos,
                    d_block_table,
                    ..
                } => {
                    let bt_opt = if is_swa { std::ptr::null() } else { d_block_table };
                    if self.kv_code == INKLING_KV_TURBO4 {
                        hip_check(
                            unsafe {
                                inkling_attn_prep_and_store_turbo4_paged(
                                    self.d_q_raw.as_ptr(),
                                    k_raw_mut as *const f32,
                                    v_raw_mut as *const f32,
                                    self.d_r_raw.as_ptr(),
                                    layer.attn_q_clip.as_f32_ptr(),
                                    layer.attn_rel_clip.as_f32_ptr(),
                                    layer.attn_k_conv.dev_ptr,
                                    layer.attn_v_conv.dev_ptr,
                                    layer.attn_k_conv.dtype_id(),
                                    k_dyn_opt,
                                    v_dyn_opt,
                                    self.d_tq_params.as_ptr(),
                                    k_hist_ptr,
                                    v_hist_ptr,
                                    self.d_q_out.as_mut_ptr(),
                                    self.d_q_proj.as_mut_ptr(),
                                    self.d_r_out.as_mut_ptr(),
                                    k_cache_ptr,
                                    v_cache_ptr,
                                    bt_opt,
                                    kv_cap_i32,
                                    is_swa_i32,
                                    m_i32,
                                    base_pos as i32,
                                    qk_clip,
                                    rel_clip,
                                    log_floor,
                                    log_alpha,
                                    eps,
                                    upd_i32,
                                    st,
                                )
                            },
                            "inkling attn_prep_and_store_turbo4_paged",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                inkling_attn_prep_and_store_paged(
                                    self.d_q_raw.as_ptr(),
                                    k_raw_mut as *const f32,
                                    v_raw_mut as *const f32,
                                    self.d_r_raw.as_ptr(),
                                    layer.attn_q_clip.as_f32_ptr(),
                                    layer.attn_rel_clip.as_f32_ptr(),
                                    layer.attn_k_conv.dev_ptr,
                                    layer.attn_v_conv.dev_ptr,
                                    layer.attn_k_conv.dtype_id(),
                                    k_dyn_opt,
                                    v_dyn_opt,
                                    k_hist_ptr,
                                    v_hist_ptr,
                                    self.d_q_out.as_mut_ptr(),
                                    self.d_r_out.as_mut_ptr(),
                                    k_cache_ptr,
                                    v_cache_ptr,
                                    bt_opt,
                                    self.kv_code,
                                    kv_cap_i32,
                                    is_swa_i32,
                                    m_i32,
                                    base_pos as i32,
                                    qk_clip,
                                    rel_clip,
                                    log_floor,
                                    log_alpha,
                                    eps,
                                    upd_i32,
                                    st,
                                )
                            },
                            "inkling attn_prep_and_store_paged",
                        )?;
                    }
                }
                InklingDispatchMode::BatchedPaged { .. } => {
                    let cache_slot_stride = if is_swa {
                        self.swa_slot_stride_bytes
                    } else {
                        0usize
                    };
                    let bt_opt = if is_swa {
                        std::ptr::null()
                    } else {
                        self.d_batch_block_tables.as_ptr()
                    };
                    if self.kv_code == INKLING_KV_TURBO4 {
                        hip_check(
                            unsafe {
                                inkling_attn_prep_and_store_turbo4_batched(
                                    self.d_q_raw.as_ptr(),
                                    k_raw_mut as *const f32,
                                    v_raw_mut as *const f32,
                                    self.d_r_raw.as_ptr(),
                                    layer.attn_q_clip.as_f32_ptr(),
                                    layer.attn_rel_clip.as_f32_ptr(),
                                    layer.attn_k_conv.dev_ptr,
                                    layer.attn_v_conv.dev_ptr,
                                    layer.attn_k_conv.dtype_id(),
                                    k_dyn_opt,
                                    v_dyn_opt,
                                    self.d_tq_params.as_ptr(),
                                    self.kv_conv_hist_all.as_mut_ptr(),
                                    self.kv_hist_slot_stride_floats,
                                    k_hist_layer_off,
                                    v_hist_layer_off,
                                    self.d_q_out.as_mut_ptr(),
                                    self.d_q_proj.as_mut_ptr(),
                                    self.d_r_out.as_mut_ptr(),
                                    k_cache_ptr,
                                    v_cache_ptr,
                                    cache_slot_stride,
                                    bt_opt,
                                    self.max_pages_per_seq as i32,
                                    self.d_batch_pos.as_ptr(),
                                    self.d_batch_slot_ids.as_ptr(),
                                    kv_cap_i32,
                                    is_swa_i32,
                                    m_i32,
                                    qk_clip,
                                    rel_clip,
                                    log_floor,
                                    log_alpha,
                                    eps,
                                    upd_i32,
                                    st,
                                )
                            },
                            "inkling attn_prep_and_store_turbo4_batched",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                inkling_attn_prep_and_store_batched(
                                    self.d_q_raw.as_ptr(),
                                    k_raw_mut as *const f32,
                                    v_raw_mut as *const f32,
                                    self.d_r_raw.as_ptr(),
                                    layer.attn_q_clip.as_f32_ptr(),
                                    layer.attn_rel_clip.as_f32_ptr(),
                                    layer.attn_k_conv.dev_ptr,
                                    layer.attn_v_conv.dev_ptr,
                                    layer.attn_k_conv.dtype_id(),
                                    k_dyn_opt,
                                    v_dyn_opt,
                                    self.kv_conv_hist_all.as_mut_ptr(),
                                    self.kv_hist_slot_stride_floats,
                                    k_hist_layer_off,
                                    v_hist_layer_off,
                                    self.d_q_out.as_mut_ptr(),
                                    self.d_r_out.as_mut_ptr(),
                                    k_cache_ptr,
                                    v_cache_ptr,
                                    cache_slot_stride,
                                    bt_opt,
                                    self.max_pages_per_seq as i32,
                                    self.d_batch_pos.as_ptr(),
                                    self.d_batch_slot_ids.as_ptr(),
                                    self.kv_code,
                                    kv_cap_i32,
                                    is_swa_i32,
                                    m_i32,
                                    qk_clip,
                                    rel_clip,
                                    log_floor,
                                    log_alpha,
                                    eps,
                                    upd_i32,
                                    st,
                                )
                            },
                            "inkling attn_prep_and_store_batched",
                        )?;
                    }
                }
                InklingDispatchMode::PackedPaged {
                    segments,
                    n_segments,
                } => {
                    let segs = unsafe { std::slice::from_raw_parts(segments, n_segments) };
                    for seg in segs {
                        let seg_m = seg.len as i32;
                        let (seg_k_cache, seg_v_cache) = if is_swa {
                            let off = seg.slot_id * self.swa_slot_stride_bytes
                                + sub_idx * self.swa_kv_layer_bytes;
                            unsafe {
                                (
                                    self.swa_k_cache.as_mut_ptr().add(off) as *mut c_void,
                                    self.swa_v_cache.as_mut_ptr().add(off) as *mut c_void,
                                )
                            }
                        } else {
                            (k_cache_ptr, v_cache_ptr)
                        };
                        let seg_bt = if is_swa {
                            std::ptr::null()
                        } else {
                            unsafe {
                                self.d_batch_block_tables
                                    .as_ptr()
                                    .add(seg.bt_row * self.max_pages_per_seq)
                            }
                        };
                        let seg_k_hist = unsafe {
                            self.kv_conv_hist_all.as_mut_ptr().add(
                                seg.slot_id * self.kv_hist_slot_stride_floats + k_hist_layer_off,
                            )
                        };
                        let seg_v_hist = unsafe {
                            self.kv_conv_hist_all.as_mut_ptr().add(
                                seg.slot_id * self.kv_hist_slot_stride_floats + v_hist_layer_off,
                            )
                        };
                        let seg_k_dyn = if is_swa {
                            std::ptr::null()
                        } else {
                            unsafe { self.d_k_dyn.as_ptr().add(seg.offset * self.dyn_dim) }
                        };
                        let seg_v_dyn = if is_swa {
                            std::ptr::null()
                        } else {
                            unsafe { self.d_v_dyn.as_ptr().add(seg.offset * self.dyn_dim) }
                        };
                        let seg_q_in = unsafe { self.d_q_raw.as_ptr().add(seg.offset * self.q_dim) };
                        let seg_k_in =
                            unsafe { (k_raw_mut as *const f32).add(seg.offset * self.kv_dim) };
                        let seg_v_in =
                            unsafe { (v_raw_mut as *const f32).add(seg.offset * self.kv_dim) };
                        let seg_r_in =
                            unsafe { self.d_r_raw.as_ptr().add(seg.offset * self.rel_dim) };
                        let seg_q_out =
                            unsafe { self.d_q_out.as_mut_ptr().add(seg.offset * self.q_dim) };
                        let seg_r_out =
                            unsafe { self.d_r_out.as_mut_ptr().add(seg.offset * self.rel_dim) };
                        if self.kv_code == INKLING_KV_TURBO4 {
                            let seg_q_proj =
                                unsafe { self.d_q_proj.as_mut_ptr().add(seg.offset * self.q_dim) };
                            hip_check(
                                unsafe {
                                    inkling_attn_prep_and_store_turbo4_paged(
                                        seg_q_in,
                                        seg_k_in,
                                        seg_v_in,
                                        seg_r_in,
                                        layer.attn_q_clip.as_f32_ptr(),
                                        layer.attn_rel_clip.as_f32_ptr(),
                                        layer.attn_k_conv.dev_ptr,
                                        layer.attn_v_conv.dev_ptr,
                                        layer.attn_k_conv.dtype_id(),
                                        seg_k_dyn,
                                        seg_v_dyn,
                                        self.d_tq_params.as_ptr(),
                                        seg_k_hist,
                                        seg_v_hist,
                                        seg_q_out,
                                        seg_q_proj,
                                        seg_r_out,
                                        seg_k_cache,
                                        seg_v_cache,
                                        seg_bt,
                                        kv_cap_i32,
                                        is_swa_i32,
                                        seg_m,
                                        seg.base_pos as i32,
                                        qk_clip,
                                        rel_clip,
                                        log_floor,
                                        log_alpha,
                                        eps,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "inkling attn_prep_and_store_turbo4_paged (packed)",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    inkling_attn_prep_and_store_paged(
                                        seg_q_in,
                                        seg_k_in,
                                        seg_v_in,
                                        seg_r_in,
                                        layer.attn_q_clip.as_f32_ptr(),
                                        layer.attn_rel_clip.as_f32_ptr(),
                                        layer.attn_k_conv.dev_ptr,
                                        layer.attn_v_conv.dev_ptr,
                                        layer.attn_k_conv.dtype_id(),
                                        seg_k_dyn,
                                        seg_v_dyn,
                                        seg_k_hist,
                                        seg_v_hist,
                                        seg_q_out,
                                        seg_r_out,
                                        seg_k_cache,
                                        seg_v_cache,
                                        seg_bt,
                                        self.kv_code,
                                        kv_cap_i32,
                                        is_swa_i32,
                                        seg_m,
                                        seg.base_pos as i32,
                                        qk_clip,
                                        rel_clip,
                                        log_floor,
                                        log_alpha,
                                        eps,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "inkling attn_prep_and_store_paged (packed)",
                            )?;
                        }
                    }
                }
            }
            if prof {
                self.profiler
                    .mark_end(InklingProfileStage::AttnPrepAndStore, t_prep, stream);
            }

            // ---- D. Zero-kq_b FlashAttention (SWA & Full, Per-Query Sinks, Fused Gate) ----
            let t_fa = if prof { self.profiler.mark_start(stream) } else { None };
            match dispatch_mode {
                InklingDispatchMode::Linear {
                    base_pos,
                    graph_bucket,
                } => {
                    if self.kv_code == INKLING_KV_TURBO4 {
                        if let Some(bucket) = graph_bucket {
                            let fixed_splits = if is_swa {
                                bucket.swa_splits()
                            } else {
                                bucket.full_splits(self.kv_code)
                            };
                            hip_check(
                                unsafe {
                                    inkling_flash_attn_turbo4_graph(
                                        self.d_q_out.as_ptr(),
                                        self.d_q_proj.as_ptr(),
                                        self.d_r_out.as_ptr(),
                                        layer.attn_rel_bias.as_f32_ptr(),
                                        self.d_sinks.as_ptr(),
                                        self.d_gate.as_ptr(),
                                        k_cache_ptr as *const c_void,
                                        v_cache_ptr as *const c_void,
                                        self.d_tq_params.as_ptr(),
                                        self.d_attn_ctx.as_mut_ptr(),
                                        self.d_attn_ws.as_mut_void_ptr(),
                                        self.d_attn_ws.byte_len(),
                                        kv_cap_i32,
                                        is_swa_i32,
                                        swa_window,
                                        n_extent,
                                        m_i32,
                                        self.d_step_pos.as_ptr(),
                                        fixed_splits,
                                        st,
                                    )
                                },
                                "inkling flash_attn_turbo4_graph",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    inkling_flash_attn_turbo4(
                                        self.d_q_out.as_ptr(),
                                        self.d_q_proj.as_ptr(),
                                        self.d_r_out.as_ptr(),
                                        layer.attn_rel_bias.as_f32_ptr(),
                                        self.d_sinks.as_ptr(),
                                        self.d_gate.as_ptr(),
                                        k_cache_ptr as *const c_void,
                                        v_cache_ptr as *const c_void,
                                        self.d_tq_params.as_ptr(),
                                        self.d_attn_ctx.as_mut_ptr(),
                                        self.d_attn_ws.as_mut_void_ptr(),
                                        self.d_attn_ws.byte_len(),
                                        kv_cap_i32,
                                        is_swa_i32,
                                        swa_window,
                                        n_extent,
                                        m_i32,
                                        base_pos as i32,
                                        st,
                                    )
                                },
                                "inkling flash_attn_turbo4",
                            )?;
                        }
                    } else if let Some(bucket) = graph_bucket {
                        let fixed_splits = if is_swa {
                            bucket.swa_splits()
                        } else {
                            bucket.full_splits(self.kv_code)
                        };
                        hip_check(
                            unsafe {
                                inkling_flash_attn_graph(
                                    self.d_q_out.as_ptr(),
                                    self.d_r_out.as_ptr(),
                                    layer.attn_rel_bias.as_f32_ptr(),
                                    self.d_sinks.as_ptr(),
                                    self.d_gate.as_ptr(),
                                    k_cache_ptr as *const c_void,
                                    v_cache_ptr as *const c_void,
                                    self.d_attn_ctx.as_mut_ptr(),
                                    self.d_attn_ws.as_mut_void_ptr(),
                                    self.d_attn_ws.byte_len(),
                                    self.kv_code,
                                    kv_cap_i32,
                                    is_swa_i32,
                                    swa_window,
                                    n_extent,
                                    m_i32,
                                    self.d_step_pos.as_ptr(),
                                    fixed_splits,
                                    st,
                                )
                            },
                            "inkling flash_attn_graph",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                inkling_flash_attn(
                                    self.d_q_out.as_ptr(),
                                    self.d_r_out.as_ptr(),
                                    layer.attn_rel_bias.as_f32_ptr(),
                                    self.d_sinks.as_ptr(),
                                    self.d_gate.as_ptr(),
                                    k_cache_ptr as *const c_void,
                                    v_cache_ptr as *const c_void,
                                    self.d_attn_ctx.as_mut_ptr(),
                                    self.d_attn_ws.as_mut_void_ptr(),
                                    self.d_attn_ws.byte_len(),
                                    self.kv_code,
                                    kv_cap_i32,
                                    is_swa_i32,
                                    swa_window,
                                    n_extent,
                                    m_i32,
                                    base_pos as i32,
                                    st,
                                )
                            },
                            "inkling flash_attn",
                        )?;
                    }
                }
                InklingDispatchMode::SingleSeqPaged {
                    base_pos,
                    d_block_table,
                    ..
                } => {
                    let bt_opt = if is_swa { std::ptr::null() } else { d_block_table };
                    if self.kv_code == INKLING_KV_TURBO4 {
                        hip_check(
                            unsafe {
                                inkling_flash_attn_turbo4_paged(
                                    self.d_q_out.as_ptr(),
                                    self.d_q_proj.as_ptr(),
                                    self.d_r_out.as_ptr(),
                                    layer.attn_rel_bias.as_f32_ptr(),
                                    self.d_sinks.as_ptr(),
                                    self.d_gate.as_ptr(),
                                    k_cache_ptr as *const c_void,
                                    v_cache_ptr as *const c_void,
                                    bt_opt,
                                    self.d_tq_params.as_ptr(),
                                    self.d_attn_ctx.as_mut_ptr(),
                                    self.d_attn_ws.as_mut_void_ptr(),
                                    self.d_attn_ws.byte_len(),
                                    kv_cap_i32,
                                    is_swa_i32,
                                    swa_window,
                                    n_extent,
                                    m_i32,
                                    base_pos as i32,
                                    st,
                                )
                            },
                            "inkling flash_attn_turbo4_paged",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                inkling_flash_attn_paged(
                                    self.d_q_out.as_ptr(),
                                    self.d_r_out.as_ptr(),
                                    layer.attn_rel_bias.as_f32_ptr(),
                                    self.d_sinks.as_ptr(),
                                    self.d_gate.as_ptr(),
                                    k_cache_ptr as *const c_void,
                                    v_cache_ptr as *const c_void,
                                    bt_opt,
                                    self.d_attn_ctx.as_mut_ptr(),
                                    self.d_attn_ws.as_mut_void_ptr(),
                                    self.d_attn_ws.byte_len(),
                                    self.kv_code,
                                    kv_cap_i32,
                                    is_swa_i32,
                                    swa_window,
                                    n_extent,
                                    m_i32,
                                    base_pos as i32,
                                    st,
                                )
                            },
                            "inkling flash_attn_paged",
                        )?;
                    }
                }
                InklingDispatchMode::BatchedPaged {
                    fixed_swa_splits,
                    fixed_full_splits,
                    ..
                } => {
                    let fixed_splits = if is_swa {
                        fixed_swa_splits
                    } else {
                        fixed_full_splits
                    };
                    let cache_slot_stride = if is_swa {
                        self.swa_slot_stride_bytes
                    } else {
                        0usize
                    };
                    let bt_opt = if is_swa {
                        std::ptr::null()
                    } else {
                        self.d_batch_block_tables.as_ptr()
                    };
                    if self.kv_code == INKLING_KV_TURBO4 {
                        hip_check(
                            unsafe {
                                inkling_flash_attn_turbo4_batched(
                                    self.d_q_out.as_ptr(),
                                    self.d_q_proj.as_ptr(),
                                    self.d_r_out.as_ptr(),
                                    layer.attn_rel_bias.as_f32_ptr(),
                                    self.d_sinks.as_ptr(),
                                    self.d_gate.as_ptr(),
                                    k_cache_ptr as *const c_void,
                                    v_cache_ptr as *const c_void,
                                    cache_slot_stride,
                                    bt_opt,
                                    self.max_pages_per_seq as i32,
                                    self.d_batch_pos.as_ptr(),
                                    self.d_batch_slot_ids.as_ptr(),
                                    self.d_tq_params.as_ptr(),
                                    self.d_attn_ctx.as_mut_ptr(),
                                    self.d_attn_ws.as_mut_void_ptr(),
                                    self.d_attn_ws.byte_len(),
                                    kv_cap_i32,
                                    is_swa_i32,
                                    swa_window,
                                    n_extent,
                                    m_i32,
                                    fixed_splits,
                                    st,
                                )
                            },
                            "inkling flash_attn_turbo4_batched",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                inkling_flash_attn_batched(
                                    self.d_q_out.as_ptr(),
                                    self.d_r_out.as_ptr(),
                                    layer.attn_rel_bias.as_f32_ptr(),
                                    self.d_sinks.as_ptr(),
                                    self.d_gate.as_ptr(),
                                    k_cache_ptr as *const c_void,
                                    v_cache_ptr as *const c_void,
                                    cache_slot_stride,
                                    bt_opt,
                                    self.max_pages_per_seq as i32,
                                    self.d_batch_pos.as_ptr(),
                                    self.d_batch_slot_ids.as_ptr(),
                                    self.d_attn_ctx.as_mut_ptr(),
                                    self.d_attn_ws.as_mut_void_ptr(),
                                    self.d_attn_ws.byte_len(),
                                    self.kv_code,
                                    kv_cap_i32,
                                    is_swa_i32,
                                    swa_window,
                                    n_extent,
                                    m_i32,
                                    fixed_splits,
                                    st,
                                )
                            },
                            "inkling flash_attn_batched",
                        )?;
                    }
                }
                InklingDispatchMode::PackedPaged {
                    segments,
                    n_segments,
                } => {
                    let segs = unsafe { std::slice::from_raw_parts(segments, n_segments) };
                    for seg in segs {
                        let seg_m = seg.len as i32;
                        let (seg_k_cache, seg_v_cache) = if is_swa {
                            let off = seg.slot_id * self.swa_slot_stride_bytes
                                + sub_idx * self.swa_kv_layer_bytes;
                            unsafe {
                                (
                                    self.swa_k_cache.as_ptr().add(off) as *const c_void,
                                    self.swa_v_cache.as_ptr().add(off) as *const c_void,
                                )
                            }
                        } else {
                            (k_cache_ptr as *const c_void, v_cache_ptr as *const c_void)
                        };
                        let seg_bt = if is_swa {
                            std::ptr::null()
                        } else {
                            unsafe {
                                self.d_batch_block_tables
                                    .as_ptr()
                                    .add(seg.bt_row * self.max_pages_per_seq)
                            }
                        };
                        let seg_q_out = unsafe { self.d_q_out.as_ptr().add(seg.offset * self.q_dim) };
                        let seg_r_out =
                            unsafe { self.d_r_out.as_ptr().add(seg.offset * self.rel_dim) };
                        let seg_sinks =
                            unsafe { self.d_sinks.as_ptr().add(seg.offset * self.n_head) };
                        let seg_gate = unsafe { self.d_gate.as_ptr().add(seg.offset * self.q_dim) };
                        let seg_attn_ctx =
                            unsafe { self.d_attn_ctx.as_mut_ptr().add(seg.offset * self.q_dim) };
                        if self.kv_code == INKLING_KV_TURBO4 {
                            let seg_q_proj =
                                unsafe { self.d_q_proj.as_ptr().add(seg.offset * self.q_dim) };
                            hip_check(
                                unsafe {
                                    inkling_flash_attn_turbo4_paged(
                                        seg_q_out,
                                        seg_q_proj,
                                        seg_r_out,
                                        layer.attn_rel_bias.as_f32_ptr(),
                                        seg_sinks,
                                        seg_gate,
                                        seg_k_cache,
                                        seg_v_cache,
                                        seg_bt,
                                        self.d_tq_params.as_ptr(),
                                        seg_attn_ctx,
                                        self.d_attn_ws.as_mut_void_ptr(),
                                        self.d_attn_ws.byte_len(),
                                        kv_cap_i32,
                                        is_swa_i32,
                                        swa_window,
                                        n_extent,
                                        seg_m,
                                        seg.base_pos as i32,
                                        st,
                                    )
                                },
                                "inkling flash_attn_turbo4_paged (packed)",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    inkling_flash_attn_paged(
                                        seg_q_out,
                                        seg_r_out,
                                        layer.attn_rel_bias.as_f32_ptr(),
                                        seg_sinks,
                                        seg_gate,
                                        seg_k_cache,
                                        seg_v_cache,
                                        seg_bt,
                                        seg_attn_ctx,
                                        self.d_attn_ws.as_mut_void_ptr(),
                                        self.d_attn_ws.byte_len(),
                                        self.kv_code,
                                        kv_cap_i32,
                                        is_swa_i32,
                                        swa_window,
                                        n_extent,
                                        seg_m,
                                        seg.base_pos as i32,
                                        st,
                                    )
                                },
                                "inkling flash_attn_paged (packed)",
                            )?;
                        }
                    }
                }
            }
            if prof {
                self.profiler
                    .mark_end(InklingProfileStage::FlashAttn, t_fa, stream);
            }

            // ---- E. Attention Out Projection + Block-AttnRes Push + attn_post_conv ----
            let t_wo = if prof { self.profiler.mark_start(stream) } else { None };
            let wo_out_ptr = if !update_hist {
                unsafe {
                    self.post_conv_raw_verify
                        .as_mut_ptr()
                        .add((2 * slot) * MAX_VERIFY_M * h)
                }
            } else {
                self.d_wo_out.as_mut_ptr()
            };
            let wo_q8_opt = if use_q8 && dtype_supports_inkling_q8_1(layer.wo.dtype) {
                hip_check(
                    unsafe {
                        inkling_quantize_x_q8_1(
                            self.d_attn_ctx.as_ptr(),
                            self.d_x_q8_1.as_mut_void_ptr(),
                            m_i32,
                            q_dim_i32,
                            st,
                        )
                    },
                    "inkling quantize_x_q8_1 attn_ctx",
                )?;
                Some(self.d_x_q8_1.as_void_ptr())
            } else {
                None
            };
            dispatch_inkling_gemm(
                &layer.wo,
                self.d_attn_ctx.as_ptr(),
                wo_q8_opt,
                wo_out_ptr,
                m_i32,
                h_i32,
                q_dim_i32,
                0,
                st,
                "inkling wo",
            )?;
            if prof {
                self.profiler
                    .mark_end(InklingProfileStage::AttnWo, t_wo, stream);
            }

            let t_asc = if prof { self.profiler.mark_start(stream) } else { None };
            let attn_post_layer_off = (2 * slot) * 3 * h;
            let attn_post_hist = unsafe {
                self.post_conv_hist_all
                    .as_mut_ptr()
                    .add(active_slot * self.post_hist_slot_stride_floats + attn_post_layer_off)
            };
            let add_res_opt = if visit.starts_new_res_block {
                // Start new residual stream: push `inpSA` (d_cur) into `d_blocks[n_blocks]`,
                // do NOT add `inpSA` to `attn_out` (inkling2.cpp:381-385)!
                hip_check(
                    unsafe {
                        inkling_push_block_f32(
                            self.d_cur.as_ptr(),
                            self.d_blocks.as_mut_ptr(),
                            n_blocks as i32,
                            block_stride,
                            m_i32,
                            h_i32,
                            st,
                        )
                    },
                    "inkling push_block inpSA",
                )?;
                n_blocks += 1;
                std::ptr::null()
            } else {
                self.d_cur.as_ptr()
            };

            match dispatch_mode {
                InklingDispatchMode::BatchedPaged { .. } => {
                    hip_check(
                        unsafe {
                            inkling_sconv_residual_batched(
                                wo_out_ptr as *const f32,
                                layer.attn_post_conv.dev_ptr,
                                layer.attn_post_conv.dtype_id(),
                                std::ptr::null(),
                                add_res_opt,
                                self.post_conv_hist_all.as_mut_ptr(),
                                self.post_hist_slot_stride_floats,
                                attn_post_layer_off,
                                self.d_batch_slot_ids.as_ptr(),
                                self.d_ffn_inp.as_mut_ptr(),
                                m_i32,
                                h_i32,
                                0,
                                upd_i32,
                                st,
                            )
                        },
                        "inkling attn_post_conv batched",
                    )?;
                }
                InklingDispatchMode::PackedPaged {
                    segments,
                    n_segments,
                } => {
                    let segs = unsafe { std::slice::from_raw_parts(segments, n_segments) };
                    for seg in segs {
                        let seg_hist = unsafe {
                            self.post_conv_hist_all.as_mut_ptr().add(
                                seg.slot_id * self.post_hist_slot_stride_floats
                                    + attn_post_layer_off,
                            )
                        };
                        let seg_res = if add_res_opt.is_null() {
                            std::ptr::null()
                        } else {
                            unsafe { self.d_cur.as_ptr().add(seg.offset * h) }
                        };
                        hip_check(
                            unsafe {
                                inkling_sconv_residual(
                                    (wo_out_ptr as *const f32).add(seg.offset * h),
                                    layer.attn_post_conv.dev_ptr,
                                    layer.attn_post_conv.dtype_id(),
                                    std::ptr::null(),
                                    seg_res,
                                    seg_hist,
                                    self.d_ffn_inp.as_mut_ptr().add(seg.offset * h),
                                    seg.len as i32,
                                    h_i32,
                                    0,
                                    upd_i32,
                                    st,
                                )
                            },
                            "inkling attn_post_conv (packed)",
                        )?;
                    }
                }
                _ => {
                    hip_check(
                        unsafe {
                            inkling_sconv_residual(
                                wo_out_ptr as *const f32,
                                layer.attn_post_conv.dev_ptr,
                                layer.attn_post_conv.dtype_id(),
                                std::ptr::null(),
                                add_res_opt,
                                attn_post_hist,
                                self.d_ffn_inp.as_mut_ptr(),
                                m_i32,
                                h_i32,
                                0,
                                upd_i32,
                                st,
                            )
                        },
                        "inkling attn_post_conv",
                    )?;
                }
            }
            if prof {
                self.profiler
                    .mark_end(InklingProfileStage::AttnPostSconv, t_asc, stream);
            }

            // ---- F. FFN Input Mix + Optional Loop Controller + FFN RMSNorm ----
            let blocks_ptr = if n_blocks > 0 {
                self.d_blocks.as_ptr()
            } else {
                std::ptr::null()
            };
            let ffn_in_mut = self.d_in_qkv.as_mut_ptr();
            if !visit.has_loop_ctrl {
                let t_fres = if prof { self.profiler.mark_start(stream) } else { None };
                hip_check(
                    unsafe {
                        inkling_attn_res_mix(
                            blocks_ptr,
                            block_stride,
                            n_blocks as i32,
                            self.d_ffn_inp.as_ptr(),
                            layer.ffn_res_query.as_f32_ptr(),
                            1,
                            layer.ffn_norm.dev_ptr,
                            std::ptr::null(),
                            std::ptr::null(),
                            layer.ffn_norm.dtype_id(),
                            ffn_in_mut,
                            m_i32,
                            h_i32,
                            eps,
                            st,
                        )
                    },
                    "inkling ffn_res_mix+norm",
                )?;
                if prof {
                    self.profiler
                        .mark_end(InklingProfileStage::AttnResMix, t_fres, stream);
                }
            } else {
                let t_fres = if prof { self.profiler.mark_start(stream) } else { None };
                let lc = layer.loop_ctrl.as_ref().unwrap();
                let msg_ffn = unsafe { self.d_messages.as_ptr().add(3 * mh) };
                hip_check(
                    unsafe {
                        inkling_attn_res_mix(
                            blocks_ptr,
                            block_stride,
                            n_blocks as i32,
                            self.d_ffn_inp.as_ptr(),
                            layer.ffn_res_query.as_f32_ptr(),
                            1,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            self.d_mixed.as_mut_ptr(),
                            m_i32,
                            h_i32,
                            eps,
                            st,
                        )
                    },
                    "inkling loop ffn_res_mix",
                )?;
                if prof {
                    self.profiler
                        .mark_end(InklingProfileStage::AttnResMix, t_fres, stream);
                }
                let t_flc = if prof { self.profiler.mark_start(stream) } else { None };
                let ffn_down_is_flt = matches!(
                    lc.ctrl_down[3].dtype,
                    GgmlType::BF16 | GgmlType::F16 | GgmlType::F32
                );
                let ffn_gf_same = lc.ctrl_gain[3].dtype == lc.ctrl_down[3].dtype
                    && lc.ctrl_forget[3].dtype == lc.ctrl_down[3].dtype;
                if m > 8 && rank_i32 <= 64 && ffn_down_is_flt && ffn_gf_same {
                    hip_check(
                        unsafe {
                            inkling_loop_ctrl_fused(
                                self.d_mixed.as_ptr(),
                                msg_ffn,
                                lc.ctrl_down[3].dev_ptr,
                                lc.ctrl_gain[3].dev_ptr,
                                lc.ctrl_forget[3].dev_ptr,
                                lc.ctrl_down[3].dtype_id(),
                                layer.ffn_norm.dev_ptr,
                                layer.ffn_norm.dtype_id(),
                                ffn_in_mut,
                                m_i32,
                                h_i32,
                                rank_i32,
                                eps,
                                st,
                            )
                        },
                        "inkling loop ffn ctrl_fused",
                    )?;
                } else {
                    if m > 8 && rank_i32 <= 64 && ffn_down_is_flt {
                        hip_check(
                            unsafe {
                                inkling_loop_ctrl_norm_down(
                                    self.d_mixed.as_ptr(),
                                    msg_ffn,
                                    lc.ctrl_down[3].dev_ptr,
                                    lc.ctrl_down[3].dtype_id(),
                                    self.d_ctrl_gate.as_mut_ptr(),
                                    m_i32,
                                    h_i32,
                                    rank_i32,
                                    eps,
                                    st,
                                )
                            },
                            "inkling loop ffn norm_down",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                inkling_loop_ctrl_norm_concat(
                                    self.d_mixed.as_ptr(),
                                    msg_ffn,
                                    self.d_ctrl_concat.as_mut_ptr(),
                                    m_i32,
                                    h_i32,
                                    eps,
                                    st,
                                )
                            },
                            "inkling loop ffn norm_concat",
                        )?;
                        hip_check(
                            unsafe {
                                inkling_gemm_f32(
                                    lc.ctrl_down[3].dev_ptr,
                                    lc.ctrl_down[3].dtype_id(),
                                    self.d_ctrl_concat.as_ptr(),
                                    self.d_ctrl_gate.as_mut_ptr(),
                                    m_i32,
                                    rank_i32,
                                    2 * h_i32,
                                    0,
                                    st,
                                )
                            },
                            "inkling loop ffn ctrl_down",
                        )?;
                    }
                    hip_check(
                        unsafe {
                            inkling_loop_ctrl_apply_norm(
                                self.d_mixed.as_ptr(),
                                msg_ffn,
                                self.d_ctrl_gate.as_ptr(),
                                lc.ctrl_gain[3].dev_ptr,
                                lc.ctrl_forget[3].dev_ptr,
                                lc.ctrl_gain[3].dtype_id(),
                                layer.ffn_norm.dev_ptr,
                                layer.ffn_norm.dtype_id(),
                                ffn_in_mut,
                                ctrl_ws_opt,
                                m_i32,
                                h_i32,
                                rank_i32,
                                eps,
                                st,
                            )
                        },
                        "inkling loop ffn ctrl_apply_norm",
                    )?;
                }
                if prof {
                    self.profiler
                        .mark_end(InklingProfileStage::LoopCtrl, t_flc, stream);
                }
            }

            // ---- G. 128×Top-8 SITU MoE ----
            let t_rt = if prof { self.profiler.mark_start(stream) } else { None };
            let bias_opt = layer
                .ffn_exp_probs_b
                .as_ref()
                .map(|t| t.as_f32_ptr())
                .unwrap_or(std::ptr::null());
            hip_check(
                unsafe {
                    inkling_moe_router_topk(
                        ffn_in_mut as *const f32,
                        layer.ffn_gate_inp.dev_ptr,
                        layer.ffn_gate_inp.dtype_id(),
                        bias_opt,
                        self.d_moe_expert_ids.as_mut_ptr(),
                        self.d_moe_expert_weights.as_mut_ptr(),
                        self.d_moe_unique.as_mut_ptr(),
                        self.d_moe_offsets.as_mut_ptr(),
                        self.d_moe_pair_tokens.as_mut_ptr(),
                        self.d_moe_pair_slots.as_mut_ptr(),
                        self.d_moe_n_unique.as_mut_ptr(),
                        self.d_moe_router_ws.as_mut_void_ptr(),
                        m_i32,
                        h_i32,
                        n_exp_i32,
                        top_k_i32,
                        1,
                        route_scale,
                        st,
                    )
                },
                "inkling moe_router_topk",
            )?;
            if prof {
                self.profiler
                    .mark_end(InklingProfileStage::MoeRouter, t_rt, stream);
            }

            let t_w13 = if prof { self.profiler.mark_start(stream) } else { None };
            let w13_scales_opt = layer
                .ffn_gate_up_exps_nvfp4_scale
                .as_ref()
                .map(|t| t.as_f32_ptr())
                .unwrap_or(std::ptr::null());
            hip_check(
                unsafe {
                    inkling_moe_w13_situ(
                        layer.ffn_gate_up_exps.dev_ptr,
                        layer.ffn_gate_up_exps.dtype_id(),
                        w13_scales_opt,
                        ffn_in_mut as *const f32,
                        self.d_moe_unique.as_ptr(),
                        self.d_moe_offsets.as_ptr(),
                        self.d_moe_pair_tokens.as_ptr(),
                        self.d_moe_pair_slots.as_ptr(),
                        self.d_moe_n_unique.as_ptr(),
                        self.d_moe_h.as_mut_ptr(),
                        m_i32,
                        moe_ff_i32,
                        h_i32,
                        n_exp_i32,
                        top_k_i32,
                        situ_beta,
                        situ_linear_beta,
                        st,
                    )
                },
                "inkling moe_w13_situ",
            )?;
            if prof {
                self.profiler
                    .mark_end(InklingProfileStage::MoeW13Situ, t_w13, stream);
            }

            let t_w2 = if prof { self.profiler.mark_start(stream) } else { None };
            let moe_out_ptr = if !update_hist {
                unsafe {
                    self.post_conv_raw_verify
                        .as_mut_ptr()
                        .add((2 * slot + 1) * MAX_VERIFY_M * h)
                }
            } else {
                self.d_moe_out.as_mut_ptr()
            };
            let w2_scales_opt = layer
                .ffn_down_exps_nvfp4_scale
                .as_ref()
                .map(|t| t.as_f32_ptr())
                .unwrap_or(std::ptr::null());
            hip_check(
                unsafe {
                    inkling_moe_w2_accum(
                        layer.ffn_down_exps.dev_ptr,
                        layer.ffn_down_exps.dtype_id(),
                        w2_scales_opt,
                        self.d_moe_h.as_ptr(),
                        self.d_moe_expert_weights.as_ptr(),
                        self.d_moe_unique.as_ptr(),
                        self.d_moe_offsets.as_ptr(),
                        self.d_moe_pair_tokens.as_ptr(),
                        self.d_moe_pair_slots.as_ptr(),
                        self.d_moe_n_unique.as_ptr(),
                        moe_out_ptr,
                        self.d_moe_down_ws.as_mut_void_ptr(),
                        m_i32,
                        h_i32,
                        moe_ff_i32,
                        n_exp_i32,
                        top_k_i32,
                        st,
                    )
                },
                "inkling moe_w2_accum",
            )?;
            if prof {
                self.profiler
                    .mark_end(InklingProfileStage::MoeW2Accum, t_w2, stream);
            }

            // ---- H. ffn_post_conv + Residual (`d_cur = ffn_inp + sconv(moe_out)`) ----
            let t_fsc = if prof { self.profiler.mark_start(stream) } else { None };
            let ffn_post_layer_off = (2 * slot + 1) * 3 * h;
            let ffn_post_hist = unsafe {
                self.post_conv_hist_all
                    .as_mut_ptr()
                    .add(active_slot * self.post_hist_slot_stride_floats + ffn_post_layer_off)
            };
            match dispatch_mode {
                InklingDispatchMode::BatchedPaged { .. } => {
                    hip_check(
                        unsafe {
                            inkling_sconv_residual_batched(
                                moe_out_ptr as *const f32,
                                layer.ffn_post_conv.dev_ptr,
                                layer.ffn_post_conv.dtype_id(),
                                std::ptr::null(),
                                self.d_ffn_inp.as_ptr(),
                                self.post_conv_hist_all.as_mut_ptr(),
                                self.post_hist_slot_stride_floats,
                                ffn_post_layer_off,
                                self.d_batch_slot_ids.as_ptr(),
                                self.d_cur.as_mut_ptr(),
                                m_i32,
                                h_i32,
                                0,
                                upd_i32,
                                st,
                            )
                        },
                        "inkling ffn_post_conv batched",
                    )?;
                }
                InklingDispatchMode::PackedPaged {
                    segments,
                    n_segments,
                } => {
                    let segs = unsafe { std::slice::from_raw_parts(segments, n_segments) };
                    for seg in segs {
                        let seg_hist = unsafe {
                            self.post_conv_hist_all.as_mut_ptr().add(
                                seg.slot_id * self.post_hist_slot_stride_floats
                                    + ffn_post_layer_off,
                            )
                        };
                        hip_check(
                            unsafe {
                                inkling_sconv_residual(
                                    (moe_out_ptr as *const f32).add(seg.offset * h),
                                    layer.ffn_post_conv.dev_ptr,
                                    layer.ffn_post_conv.dtype_id(),
                                    std::ptr::null(),
                                    self.d_ffn_inp.as_ptr().add(seg.offset * h),
                                    seg_hist,
                                    self.d_cur.as_mut_ptr().add(seg.offset * h),
                                    seg.len as i32,
                                    h_i32,
                                    0,
                                    upd_i32,
                                    st,
                                )
                            },
                            "inkling ffn_post_conv (packed)",
                        )?;
                    }
                }
                _ => {
                    hip_check(
                        unsafe {
                            inkling_sconv_residual(
                                moe_out_ptr as *const f32,
                                layer.ffn_post_conv.dev_ptr,
                                layer.ffn_post_conv.dtype_id(),
                                std::ptr::null(),
                                self.d_ffn_inp.as_ptr(),
                                ffn_post_hist,
                                self.d_cur.as_mut_ptr(),
                                m_i32,
                                h_i32,
                                0,
                                upd_i32,
                                st,
                            )
                        },
                        "inkling ffn_post_conv",
                    )?;
                }
            }
            if prof {
                self.profiler
                    .mark_end(InklingProfileStage::FfnPostSconv, t_fsc, stream);
            }

            // Save prelude output right after the last prelude layer (`step == loop_start - 1`)
            if self.spec.is_looped && visit.step + 1 == self.spec.loop_start {
                hip_check(
                    unsafe {
                        inkling_push_block_f32(
                            self.d_cur.as_ptr(),
                            self.d_prelude.as_mut_ptr(),
                            0,
                            block_stride,
                            m_i32,
                            h_i32,
                            st,
                        )
                    },
                    "inkling save prelude",
                )?;
            }

            // Capture DFlash2 target feature if `visit.step` is in `extract_steps` (e.g. 5, 23, 41)
            if capture_features {
                if let Some(feat_slot) = self.extract_steps.iter().position(|&s| s == visit.step) {
                    let cur_ptr = self.d_cur.as_ptr();
                    self.capture_feature_slot(cur_ptr, feat_slot, m, stream)?;
                }
            }
        }

        // ---- I. Final Block-AttnRes + Output RMSNorm ----
        if need_any_final_norm || capture_features {
            let t_outn = if prof { self.profiler.mark_start(stream) } else { None };
            let blocks_ptr = if n_blocks > 0 {
                self.d_blocks.as_ptr()
            } else {
                std::ptr::null()
            };
            if need_all_final_norm || capture_features || m == 1 {
                hip_check(
                    unsafe {
                        inkling_attn_res_mix(
                            blocks_ptr,
                            block_stride,
                            n_blocks as i32,
                            self.d_cur.as_ptr(),
                            weights.output_res_query.as_f32_ptr(),
                            1,
                            weights.output_norm.dev_ptr,
                            std::ptr::null(),
                            std::ptr::null(),
                            weights.output_norm.dtype_id(),
                            self.d_final_norm.as_mut_ptr(),
                            m_i32,
                            h_i32,
                            eps,
                            st,
                        )
                    },
                    "inkling output_res_mix+norm",
                )?;
                if capture_features {
                    if let Some(feat_slot) =
                        self.extract_steps.iter().position(|&s| s == self.n_logical)
                    {
                        let fn_ptr = self.d_final_norm.as_ptr();
                        self.capture_feature_slot(fn_ptr, feat_slot, m, stream)?;
                    }
                }
            } else {
                // Fast last-token-only final mix+norm for prefill chunks without feature capture
                let last_off = (m - 1) * h;
                let blocks_last = if n_blocks > 0 {
                    unsafe { blocks_ptr.add(last_off) }
                } else {
                    std::ptr::null()
                };
                hip_check(
                    unsafe {
                        inkling_attn_res_mix(
                            blocks_last,
                            block_stride,
                            n_blocks as i32,
                            self.d_cur.as_ptr().add(last_off),
                            weights.output_res_query.as_f32_ptr(),
                            1,
                            weights.output_norm.dev_ptr,
                            std::ptr::null(),
                            std::ptr::null(),
                            weights.output_norm.dtype_id(),
                            self.d_final_norm.as_mut_ptr(),
                            1,
                            h_i32,
                            eps,
                            st,
                        )
                    },
                    "inkling output_res_mix+norm (last)",
                )?;
            }
            if prof {
                self.profiler
                    .mark_end(InklingProfileStage::AttnResMix, t_outn, stream);
            }
        }

        Ok(())
    }

    /// Prefills one chunk (`1..=prefill_cap` tokens) advancing KV & shortconv caches.
    /// When `sample_last` is `Some`, computes the next token from the final position's logits.
    pub fn forward_prefill_chunk(
        &mut self,
        weights: &InklingWeights,
        tokens: &[u32],
        capture_features: bool,
        sample_last: Option<(&ExtendedSamplingParams, &[u32], &mut PhiloxRng)>,
        stream: &HipStream,
    ) -> Result<Option<u32>, String> {
        let m = tokens.len();
        if m == 0 {
            return Ok(None);
        }
        if self.n_past + m > self.full_max_kv_slots {
            return Err(format!(
                "KV cache overflow: n_past ({}) + m ({}) > max ({})",
                self.n_past, m, self.full_max_kv_slots
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, capture_features, sample_last, stream);
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            let base_pos = self.n_past;
            self.profiler.begin_round();
            self.stage_embeddings_h2d(weights, tokens, None, stream)?;
            self.record_forward_body(
                weights,
                m,
                base_pos,
                true,
                capture_features,
                sample_last.is_some(),
                false,
                None,
                stream,
            )?;

            let mut next_tok: Option<u32> = None;
            if let Some((sampling, history, rng)) = sample_last {
                let st = stream.raw();
                let x_last = if capture_features && m > 1 {
                    unsafe { self.d_final_norm.as_ptr().add((m - 1) * self.embd) }
                } else {
                    self.d_final_norm.as_ptr()
                };
                let t_lm = if self.profiler.enabled {
                    self.profiler.mark_start(stream)
                } else {
                    None
                };
                if sampling.is_fast_gpu_greedy() {
                    hip_check(
                        unsafe {
                            inkling_lm_head_logits(
                                weights.output_weight.dev_ptr,
                                weights.output_weight.dtype_id(),
                                x_last,
                                self.spec.final_logit_softcap,
                                std::ptr::null_mut(),
                                self.d_argmax_ids.as_mut_ptr(),
                                self.d_argmax_vals.as_mut_ptr(),
                                self.d_lm_ws.as_mut_void_ptr(),
                                1,
                                self.vocab_unpadded as i32,
                                self.embd as i32,
                                st,
                            )
                        },
                        "inkling prefill lm_head greedy",
                    )?;
                    if self.profiler.enabled {
                        self.profiler
                            .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                    }
                    self.d_argmax_ids
                        .copy_to_host_async(&mut self.pinned_argmax_ids.as_mut_slice()[..1], stream)?;
                    stream.sync()?;
                    next_tok = Some(self.pinned_argmax_ids.as_slice()[0]);
                } else {
                    hip_check(
                        unsafe {
                            inkling_lm_head_logits(
                                weights.output_weight.dev_ptr,
                                weights.output_weight.dtype_id(),
                                x_last,
                                self.spec.final_logit_softcap,
                                self.d_logits.as_mut_ptr(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                1,
                                self.vocab_unpadded as i32,
                                self.embd as i32,
                                st,
                            )
                        },
                        "inkling prefill lm_head logits",
                    )?;
                    if self.profiler.enabled {
                        self.profiler
                            .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                    }
                    self.d_logits.copy_to_host_async(
                        &mut self.pinned_logits.as_mut_slice()[..self.vocab_unpadded],
                        stream,
                    )?;
                    stream.sync()?;
                    let mut logits = self.pinned_logits.as_slice()[..self.vocab_unpadded].to_vec();
                    let dist = TopPDistribution::from_logits_ext(&mut logits, sampling, history);
                    next_tok = Some(dist.sample(rng));
                }
            } else if self.profiler.enabled {
                stream.sync()?;
            }

            self.n_past += m;
            self.profiler.finish_round();
            Ok(next_tok)
        }
    }

    /// Single-token autoregressive decode step (`M = 1`), using a replayable 48-visit HIP Graph
    /// when `ABYSS_INKLING_HIP_GRAPH=1` (default ON unless `ABYSS_INKLING_PROFILE=1`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decode_one(
        &mut self,
        weights: &InklingWeights,
        token: u32,
        sampling: &ExtendedSamplingParams,
        repeat_window: &[u32],
        rng: &mut PhiloxRng,
        capture_features: bool,
        stream: &HipStream,
    ) -> Result<u32, String> {
        if self.n_past + 1 > self.full_max_kv_slots {
            return Err(format!(
                "KV cache overflow during decode: n_past ({}) >= max ({})",
                self.n_past, self.full_max_kv_slots
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, token, sampling, repeat_window, rng, capture_features, stream);
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            let base_pos = self.n_past;
            let greedy = sampling.is_fast_gpu_greedy();
            let use_graph = self.hip_graph_enabled && !self.profiler.enabled;

            if use_graph {
                let bucket = InklingDecodeGraphBucket::for_pos(base_pos);
                let key = InklingDecodeGraphKey {
                    bucket,
                    greedy,
                    capture_features,
                };
                self.stage_embeddings_h2d(weights, &[token], Some(base_pos as i32), stream)?;

                let need_capture = match &self.decode_graph {
                    Some((k, _)) => *k != key,
                    None => true,
                };
                if need_capture {
                    // Synchronize before destroying any prior graph or beginning capture!
                    stream.sync()?;
                    self.decode_graph = None;
                    let captured = HipGraphExec::capture(stream, || {
                        self.record_forward_body(
                            weights,
                            1,
                            base_pos,
                            true,
                            capture_features,
                            true,
                            true,
                            Some(bucket),
                            stream,
                        )?;
                        let st = stream.raw();
                        if greedy {
                            hip_check(
                                unsafe {
                                    inkling_lm_head_logits(
                                        weights.output_weight.dev_ptr,
                                        weights.output_weight.dtype_id(),
                                        self.d_final_norm.as_ptr(),
                                        self.spec.final_logit_softcap,
                                        std::ptr::null_mut(),
                                        self.d_argmax_ids.as_mut_ptr(),
                                        self.d_argmax_vals.as_mut_ptr(),
                                        self.d_lm_ws.as_mut_void_ptr(),
                                        1,
                                        self.vocab_unpadded as i32,
                                        self.embd as i32,
                                        st,
                                    )
                                },
                                "inkling graph lm_head greedy",
                            )
                        } else {
                            hip_check(
                                unsafe {
                                    inkling_lm_head_logits(
                                        weights.output_weight.dev_ptr,
                                        weights.output_weight.dtype_id(),
                                        self.d_final_norm.as_ptr(),
                                        self.spec.final_logit_softcap,
                                        self.d_logits.as_mut_ptr(),
                                        std::ptr::null_mut(),
                                        std::ptr::null_mut(),
                                        std::ptr::null_mut(),
                                        1,
                                        self.vocab_unpadded as i32,
                                        self.embd as i32,
                                        st,
                                    )
                                },
                                "inkling graph lm_head logits",
                            )
                        }
                    })?;
                    self.decode_graph = Some((key, captured));
                }

                let (_, ref graph_exec) = self.decode_graph.as_ref().unwrap();
                graph_exec.launch(stream)?;
            } else {
                self.profiler.begin_round();
                self.stage_embeddings_h2d(weights, &[token], None, stream)?;
                self.record_forward_body(
                    weights,
                    1,
                    base_pos,
                    true,
                    capture_features,
                    true,
                    true,
                    None,
                    stream,
                )?;
                let st = stream.raw();
                let t_lm = if self.profiler.enabled {
                    self.profiler.mark_start(stream)
                } else {
                    None
                };
                if greedy {
                    hip_check(
                        unsafe {
                            inkling_lm_head_logits(
                                weights.output_weight.dev_ptr,
                                weights.output_weight.dtype_id(),
                                self.d_final_norm.as_ptr(),
                                self.spec.final_logit_softcap,
                                std::ptr::null_mut(),
                                self.d_argmax_ids.as_mut_ptr(),
                                self.d_argmax_vals.as_mut_ptr(),
                                self.d_lm_ws.as_mut_void_ptr(),
                                1,
                                self.vocab_unpadded as i32,
                                self.embd as i32,
                                st,
                            )
                        },
                        "inkling decode lm_head greedy",
                    )?;
                } else {
                    hip_check(
                        unsafe {
                            inkling_lm_head_logits(
                                weights.output_weight.dev_ptr,
                                weights.output_weight.dtype_id(),
                                self.d_final_norm.as_ptr(),
                                self.spec.final_logit_softcap,
                                self.d_logits.as_mut_ptr(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                1,
                                self.vocab_unpadded as i32,
                                self.embd as i32,
                                st,
                            )
                        },
                        "inkling decode lm_head logits",
                    )?;
                }
                if self.profiler.enabled {
                    self.profiler
                        .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                }
            }

            let next_tok = if greedy {
                self.d_argmax_ids
                    .copy_to_host_async(&mut self.pinned_argmax_ids.as_mut_slice()[..1], stream)?;
                stream.sync()?;
                self.pinned_argmax_ids.as_slice()[0]
            } else {
                self.d_logits.copy_to_host_async(
                    &mut self.pinned_logits.as_mut_slice()[..self.vocab_unpadded],
                    stream,
                )?;
                stream.sync()?;
                let mut logits = self.pinned_logits.as_slice()[..self.vocab_unpadded].to_vec();
                let dist = TopPDistribution::from_logits_ext(&mut logits, sampling, repeat_window);
                dist.sample(rng)
            };

            self.n_past += 1;
            if !use_graph {
                self.profiler.finish_round();
            }
            Ok(next_tok)
        }
    }

    /// Rollback-safe speculative verification pass for `M = 1..=8` linear-chain tokens.
    /// Keeps all 192 short-conv histories read-only while staging raw pre-conv inputs for
    /// `commit_verify_linear(accepted_len, stream)`.
    pub fn forward_verify_linear(
        &mut self,
        weights: &InklingWeights,
        tokens: &[u32],
        capture_features: bool,
        greedy: bool,
        stream: &HipStream,
    ) -> Result<InklingVerifyOutput, String> {
        let m = tokens.len();
        if m == 0 || m > MAX_VERIFY_M {
            return Err(format!(
                "forward_verify_linear: invalid M={} (expected 1..={})",
                m, MAX_VERIFY_M
            ));
        }
        if self.n_past + m > self.full_max_kv_slots {
            return Err(format!(
                "KV cache overflow during verify: n_past ({}) + m ({}) > max ({})",
                self.n_past, m, self.full_max_kv_slots
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, capture_features, greedy, stream);
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            let base_pos = self.n_past;
            self.profiler.begin_round();
            self.stage_embeddings_h2d(weights, tokens, None, stream)?;
            self.record_forward_body(
                weights,
                m,
                base_pos,
                false,
                capture_features,
                true,
                true,
                None,
                stream,
            )?;

            let st = stream.raw();
            let t_lm = if self.profiler.enabled {
                self.profiler.mark_start(stream)
            } else {
                None
            };
            let out = if greedy {
                hip_check(
                    unsafe {
                        inkling_lm_head_logits(
                            weights.output_weight.dev_ptr,
                            weights.output_weight.dtype_id(),
                            self.d_final_norm.as_ptr(),
                            self.spec.final_logit_softcap,
                            std::ptr::null_mut(),
                            self.d_argmax_ids.as_mut_ptr(),
                            self.d_argmax_vals.as_mut_ptr(),
                            self.d_lm_ws.as_mut_void_ptr(),
                            m as i32,
                            self.vocab_unpadded as i32,
                            self.embd as i32,
                            st,
                        )
                    },
                    "inkling verify lm_head greedy",
                )?;
                if self.profiler.enabled {
                    self.profiler
                        .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                }
                self.d_argmax_ids
                    .copy_to_host_async(&mut self.pinned_argmax_ids.as_mut_slice()[..m], stream)?;
                stream.sync()?;
                InklingVerifyOutput::GreedyIds(self.pinned_argmax_ids.as_slice()[..m].to_vec())
            } else {
                hip_check(
                    unsafe {
                        inkling_lm_head_logits(
                            weights.output_weight.dev_ptr,
                            weights.output_weight.dtype_id(),
                            self.d_final_norm.as_ptr(),
                            self.spec.final_logit_softcap,
                            self.d_logits.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            m as i32,
                            self.vocab_unpadded as i32,
                            self.embd as i32,
                            st,
                        )
                    },
                    "inkling verify lm_head logits",
                )?;
                if self.profiler.enabled {
                    self.profiler
                        .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                }
                let n_logits = m * self.vocab_unpadded;
                self.d_logits
                    .copy_to_host_async(&mut self.pinned_logits.as_mut_slice()[..n_logits], stream)?;
                stream.sync()?;
                InklingVerifyOutput::FullLogits {
                    m,
                    logits: self.pinned_logits.as_slice()[..n_logits].to_vec(),
                }
            };
            self.profiler.finish_round();
            Ok(out)
        }
    }

    /// Commits `committed_len` (`1..=8`) accepted prefix tokens across ALL 192 short-conv
    /// histories in just 2 batched GPU kernel launches!
    pub fn commit_verify_linear(
        &mut self,
        committed_len: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if committed_len == 0 || committed_len > MAX_VERIFY_M {
            return Err(format!(
                "commit_verify_linear: invalid committed_len {}",
                committed_len
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = stream;
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            let st = stream.raw();
            let n_streams = (self.n_logical * 2) as i32;
            hip_check(
                unsafe {
                    inkling_sconv_commit_batched(
                        self.kv_conv_hist_all.as_mut_ptr(),
                        self.kv_conv_raw_verify.as_ptr(),
                        n_streams,
                        self.kv_dim as i32,
                        3 * self.kv_dim,
                        MAX_VERIFY_M * self.kv_dim,
                        committed_len as i32,
                        st,
                    )
                },
                "inkling commit kv sconv_hist",
            )?;
            hip_check(
                unsafe {
                    inkling_sconv_commit_batched(
                        self.post_conv_hist_all.as_mut_ptr(),
                        self.post_conv_raw_verify.as_ptr(),
                        n_streams,
                        self.embd as i32,
                        3 * self.embd,
                        MAX_VERIFY_M * self.embd,
                        committed_len as i32,
                        st,
                    )
                },
                "inkling commit post sconv_hist",
            )?;
            self.n_past += committed_len;
            Ok(())
        }
    }

    /// Commits `committed_len` (`1..=8`) accepted prefix tokens into `slot_id`'s short-conv
    /// histories (`kv_conv_hist_all` and `post_conv_hist_all`) in 2 batched GPU kernel launches.
    pub fn commit_verify_linear_slot(
        &mut self,
        slot_id: usize,
        committed_len: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        self.commit_verify_linear_slot_at(slot_id, 0, committed_len, stream)
    }

    /// Commits `committed_len` (`1..=8`) accepted prefix tokens starting at row `raw_row_offset`
    /// of the verify staging buffers (`raw_row_offset + committed_len <= MAX_VERIFY_M`) into
    /// `slot_id`'s short-conv histories — enables zero-new-kernel `B = 2` batched `DFlash2` commit!
    pub fn commit_verify_linear_slot_at(
        &mut self,
        slot_id: usize,
        raw_row_offset: usize,
        committed_len: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "commit_verify_linear_slot_at: invalid slot_id {} (max {})",
                slot_id, self.max_slots
            ));
        }
        if committed_len == 0 || raw_row_offset + committed_len > MAX_VERIFY_M {
            return Err(format!(
                "commit_verify_linear_slot_at: invalid offset {} + len {} (max {})",
                raw_row_offset, committed_len, MAX_VERIFY_M
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = stream;
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            let st = stream.raw();
            let n_streams = (self.n_logical * 2) as i32;
            let kv_hist_dst = unsafe {
                self.kv_conv_hist_all
                    .as_mut_ptr()
                    .add(slot_id * self.kv_hist_slot_stride_floats)
            };
            let post_hist_dst = unsafe {
                self.post_conv_hist_all
                    .as_mut_ptr()
                    .add(slot_id * self.post_hist_slot_stride_floats)
            };
            let kv_raw_src = unsafe {
                self.kv_conv_raw_verify
                    .as_ptr()
                    .add(raw_row_offset * self.kv_dim)
            };
            let post_raw_src = unsafe {
                self.post_conv_raw_verify
                    .as_ptr()
                    .add(raw_row_offset * self.embd)
            };
            hip_check(
                unsafe {
                    inkling_sconv_commit_batched(
                        kv_hist_dst,
                        kv_raw_src,
                        n_streams,
                        self.kv_dim as i32,
                        3 * self.kv_dim,
                        MAX_VERIFY_M * self.kv_dim,
                        committed_len as i32,
                        st,
                    )
                },
                "inkling commit kv sconv_hist (slot)",
            )?;
            hip_check(
                unsafe {
                    inkling_sconv_commit_batched(
                        post_hist_dst,
                        post_raw_src,
                        n_streams,
                        self.embd as i32,
                        3 * self.embd,
                        MAX_VERIFY_M * self.embd,
                        committed_len as i32,
                        st,
                    )
                },
                "inkling commit post sconv_hist (slot)",
            )?;
            Ok(())
        }
    }

    /// Prefills one chunk into `slot_id`'s SWA/sconv caches and Paged Full KV pages (`block_table`).
    /// When `want_logits` is `true`, returns either `PrefillOutput::GreedyToken` (zero-logits fused
    /// GPU argmax when `fast_gpu_greedy == true`) or `PrefillOutput::FullLogits` for the last token.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_chunk_paged(
        &mut self,
        weights: &InklingWeights,
        slot_id: usize,
        tokens: &[u32],
        start_pos: usize,
        block_table: &[u32],
        want_logits: bool,
        fast_gpu_greedy: bool,
        capture_features: bool,
        stream: &HipStream,
    ) -> Result<Option<PrefillOutput>, String> {
        let m = tokens.len();
        if m == 0 {
            return Ok(None);
        }
        if slot_id >= self.max_slots {
            return Err(format!(
                "forward_prefill_chunk_paged: invalid slot_id {} (max {})",
                slot_id, self.max_slots
            ));
        }
        let end_pos = start_pos + m;
        let needed_pages = end_pos.div_ceil(KV_PAGE_SIZE);
        if needed_pages > block_table.len() {
            return Err(format!(
                "forward_prefill_chunk_paged: block_table too short ({} < {} pages for end_pos {})",
                block_table.len(),
                needed_pages,
                end_pos
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, want_logits, fast_gpu_greedy, capture_features, stream);
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            let max_safe_chunk = if self.is_paged_pool {
                self.swa_kv_cap
                    .saturating_sub(self.spec.swa_window + 32)
                    .min(self.prefill_cap)
                    .max(64)
            } else {
                self.prefill_cap
            };
            self.upload_single_block_table(block_table, stream)?;
            let bt_ptr = self.d_batch_block_tables.as_ptr();

            let mut off = 0usize;
            let mut last_sub_m = 0usize;
            while off < m {
                let sub_m = (m - off).min(max_safe_chunk);
                let is_last = off + sub_m == m;
                let sub_want_logits = want_logits && is_last;
                let sub_capture = capture_features && is_last;
                last_sub_m = sub_m;

                self.profiler.begin_round();
                self.stage_embeddings_h2d(weights, &tokens[off..off + sub_m], None, stream)?;
                self.record_forward_body_with_mode(
                    weights,
                    sub_m,
                    InklingDispatchMode::SingleSeqPaged {
                        slot_id,
                        base_pos: start_pos + off,
                        d_block_table: bt_ptr,
                    },
                    true,
                    sub_capture,
                    sub_want_logits,
                    false,
                    stream,
                )?;
                if !sub_want_logits && self.profiler.enabled {
                    stream.sync()?;
                    self.profiler.finish_round();
                }
                off += sub_m;
            }

            if want_logits {
                let st = stream.raw();
                let x_last = if capture_features && last_sub_m > 1 {
                    unsafe { self.d_final_norm.as_ptr().add((last_sub_m - 1) * self.embd) }
                } else {
                    self.d_final_norm.as_ptr()
                };
                let t_lm = if self.profiler.enabled {
                    self.profiler.mark_start(stream)
                } else {
                    None
                };
                if fast_gpu_greedy {
                    hip_check(
                        unsafe {
                            inkling_lm_head_logits(
                                weights.output_weight.dev_ptr,
                                weights.output_weight.dtype_id(),
                                x_last,
                                self.spec.final_logit_softcap,
                                std::ptr::null_mut(),
                                self.d_argmax_ids.as_mut_ptr(),
                                self.d_argmax_vals.as_mut_ptr(),
                                self.d_lm_ws.as_mut_void_ptr(),
                                1,
                                self.vocab_unpadded as i32,
                                self.embd as i32,
                                st,
                            )
                        },
                        "inkling paged prefill lm_head greedy",
                    )?;
                    if self.profiler.enabled {
                        self.profiler
                            .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                    }
                    self.d_argmax_ids
                        .copy_to_host_async(&mut self.pinned_argmax_ids.as_mut_slice()[..1], stream)?;
                    stream.sync()?;
                    self.profiler.finish_round();
                    Ok(Some(PrefillOutput::GreedyToken(
                        self.pinned_argmax_ids.as_slice()[0],
                    )))
                } else {
                    hip_check(
                        unsafe {
                            inkling_lm_head_logits(
                                weights.output_weight.dev_ptr,
                                weights.output_weight.dtype_id(),
                                x_last,
                                self.spec.final_logit_softcap,
                                self.d_logits.as_mut_ptr(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                1,
                                self.vocab_unpadded as i32,
                                self.embd as i32,
                                st,
                            )
                        },
                        "inkling paged prefill lm_head logits",
                    )?;
                    if self.profiler.enabled {
                        self.profiler
                            .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                    }
                    self.d_logits.copy_to_host_async(
                        &mut self.pinned_logits.as_mut_slice()[..self.vocab_unpadded],
                        stream,
                    )?;
                    stream.sync()?;
                    let logits = self.pinned_logits.as_slice()[..self.vocab_unpadded].to_vec();
                    self.profiler.finish_round();
                    Ok(Some(PrefillOutput::FullLogits(logits)))
                }
            } else {
                Ok(None)
            }
        }
    }

    /// Unified `B = 1..=8` paged decode execution with replayable HIP Graphs (`batched_graphs`)
    /// and HIP-Graph-safe exact GPU Top-256 stochastic sampling (zero `4 MiB` D2H stall!).
    #[cfg(abyss_rocm)]
    #[allow(clippy::too_many_arguments)]
    fn run_batched_paged_decode_core(
        &mut self,
        weights: &InklingWeights,
        b: usize,
        fixed_swa_splits: i32,
        fixed_full_splits: i32,
        all_greedy: bool,
        capture_features: bool,
        samplings: &[ExtendedSamplingParams],
        recent_tokens: &[&[u32]],
        rngs: &mut [&mut PhiloxRng],
        stream: &HipStream,
    ) -> Result<Vec<u32>, String> {
        let use_graph = self.hip_graph_enabled && !self.profiler.enabled;
        if !all_greedy {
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

        if use_graph {
            let key = InklingBatchedGraphKey {
                batch_size: b,
                fixed_swa_splits,
                fixed_full_splits,
                greedy: all_greedy,
                capture_features,
            };
            if !self.batched_graphs.contains_key(&key) {
                stream.sync()?;
                if self.batched_graphs.len() >= MAX_CACHED_BATCHED_GRAPHS {
                    self.batched_graphs.clear();
                }
                let captured = HipGraphExec::capture(stream, || {
                    self.record_forward_body_with_mode(
                        weights,
                        b,
                        InklingDispatchMode::BatchedPaged {
                            fixed_swa_splits,
                            fixed_full_splits,
                            is_graph: true,
                        },
                        true,
                        capture_features,
                        true,
                        true,
                        stream,
                    )?;
                    let st = stream.raw();
                    if all_greedy {
                        hip_check(
                            unsafe {
                                inkling_lm_head_logits(
                                    weights.output_weight.dev_ptr,
                                    weights.output_weight.dtype_id(),
                                    self.d_final_norm.as_ptr(),
                                    self.spec.final_logit_softcap,
                                    std::ptr::null_mut(),
                                    self.d_argmax_ids.as_mut_ptr(),
                                    self.d_argmax_vals.as_mut_ptr(),
                                    self.d_lm_ws.as_mut_void_ptr(),
                                    b as i32,
                                    self.vocab_unpadded as i32,
                                    self.embd as i32,
                                    st,
                                )
                            },
                            "inkling batched paged graph lm_head greedy",
                        )
                    } else {
                        hip_check(
                            unsafe {
                                inkling_lm_head_logits(
                                    weights.output_weight.dev_ptr,
                                    weights.output_weight.dtype_id(),
                                    self.d_final_norm.as_ptr(),
                                    self.spec.final_logit_softcap,
                                    self.d_logits.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    b as i32,
                                    self.vocab_unpadded as i32,
                                    self.embd as i32,
                                    st,
                                )
                            },
                            "inkling batched paged graph lm_head logits",
                        )?;
                        hip_check(
                            unsafe {
                                inkling_logits_sample_top256_batched(
                                    self.d_logits.as_ptr(),
                                    self.d_sample_params.as_ptr(),
                                    self.d_sample_part_max.as_mut_ptr(),
                                    self.d_sample_part_argmax.as_mut_ptr(),
                                    self.d_sample_out.as_mut_ptr(),
                                    b as i32,
                                    self.vocab_unpadded as i32,
                                    st,
                                )
                            },
                            "inkling batched paged graph top256 sample",
                        )
                    }
                })?;
                self.batched_graphs.insert(key, captured);
            }
            let graph_exec = self.batched_graphs.get(&key).unwrap();
            graph_exec.launch(stream)?;
        } else {
            self.profiler.begin_round();
            self.record_forward_body_with_mode(
                weights,
                b,
                InklingDispatchMode::BatchedPaged {
                    fixed_swa_splits,
                    fixed_full_splits,
                    is_graph: false,
                },
                true,
                capture_features,
                true,
                true,
                stream,
            )?;
            let st = stream.raw();
            let t_lm = if self.profiler.enabled {
                self.profiler.mark_start(stream)
            } else {
                None
            };
            if all_greedy {
                hip_check(
                    unsafe {
                        inkling_lm_head_logits(
                            weights.output_weight.dev_ptr,
                            weights.output_weight.dtype_id(),
                            self.d_final_norm.as_ptr(),
                            self.spec.final_logit_softcap,
                            std::ptr::null_mut(),
                            self.d_argmax_ids.as_mut_ptr(),
                            self.d_argmax_vals.as_mut_ptr(),
                            self.d_lm_ws.as_mut_void_ptr(),
                            b as i32,
                            self.vocab_unpadded as i32,
                            self.embd as i32,
                            st,
                        )
                    },
                    "inkling batched paged lm_head greedy",
                )?;
            } else {
                hip_check(
                    unsafe {
                        inkling_lm_head_logits(
                            weights.output_weight.dev_ptr,
                            weights.output_weight.dtype_id(),
                            self.d_final_norm.as_ptr(),
                            self.spec.final_logit_softcap,
                            self.d_logits.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            b as i32,
                            self.vocab_unpadded as i32,
                            self.embd as i32,
                            st,
                        )
                    },
                    "inkling batched paged lm_head logits",
                )?;
                hip_check(
                    unsafe {
                        inkling_logits_sample_top256_batched(
                            self.d_logits.as_ptr(),
                            self.d_sample_params.as_ptr(),
                            self.d_sample_part_max.as_mut_ptr(),
                            self.d_sample_part_argmax.as_mut_ptr(),
                            self.d_sample_out.as_mut_ptr(),
                            b as i32,
                            self.vocab_unpadded as i32,
                            st,
                        )
                    },
                    "inkling batched paged top256 sample",
                )?;
            }
            if self.profiler.enabled {
                self.profiler
                    .mark_end(InklingProfileStage::LmHead, t_lm, stream);
            }
        }

        let out_tokens = if all_greedy {
            self.d_argmax_ids
                .copy_to_host_async(&mut self.pinned_argmax_ids.as_mut_slice()[..b], stream)?;
            stream.sync()?;
            self.pinned_argmax_ids.as_slice()[..b].to_vec()
        } else {
            let n_words = b * GPU_TOP256_ROW_WORDS;
            self.d_sample_out
                .copy_to_host_async(&mut self.pinned_sample_out.as_mut_slice()[..n_words], stream)?;
            stream.sync()?;
            let mut res = Vec::with_capacity(b);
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
                        i * self.vocab_unpadded,
                        &mut self.pinned_logits.as_mut_slice()[..self.vocab_unpadded],
                        stream,
                    )?;
                    stream.sync()?;
                    let row_mut = &mut self.pinned_logits.as_mut_slice()[..self.vocab_unpadded];
                    sample_token_from_logits(row_mut, &samplings[i], recent_tokens[i], rngs[i])
                };
                res.push(tok);
            }
            res
        };

        if !use_graph {
            self.profiler.finish_round();
        }
        Ok(out_tokens)
    }

    /// Zero-regression `B = 1` paged decode step using replayable `batched_graphs` HIP Graph.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decode_b1_paged(
        &mut self,
        weights: &InklingWeights,
        slot_id: usize,
        token: u32,
        pos: usize,
        block_table: &[u32],
        sampling: &ExtendedSamplingParams,
        repeat_window: &[u32],
        rng: &mut PhiloxRng,
        capture_features: bool,
        stream: &HipStream,
    ) -> Result<u32, String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "forward_decode_b1_paged: invalid slot_id {} (max {})",
                slot_id, self.max_slots
            ));
        }
        if (pos / KV_PAGE_SIZE) >= block_table.len() {
            return Err(format!(
                "forward_decode_b1_paged: block_table len {} missing page {} for pos {}",
                block_table.len(),
                pos / KV_PAGE_SIZE,
                pos
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, token, sampling, repeat_window, rng, capture_features, stream);
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            let greedy = sampling.is_fast_gpu_greedy();
            let bucket = InklingDecodeGraphBucket::for_pos(pos);
            let fixed_swa_splits = bucket.swa_splits();
            let fixed_full_splits = bucket.full_splits(self.kv_code);

            self.upload_single_block_table(block_table, stream)?;
            self.stage_batch_embd_and_meta_h2d(
                weights,
                &[token],
                &[pos as i32],
                &[slot_id as i32],
                stream,
            )?;

            let samplings = [*sampling];
            let recent = [repeat_window];
            let mut rngs = [rng];
            let toks = self.run_batched_paged_decode_core(
                weights,
                1,
                fixed_swa_splits,
                fixed_full_splits,
                greedy,
                capture_features,
                &samplings,
                &recent,
                &mut rngs,
                stream,
            )?;
            Ok(toks[0])
        }
    }

    /// Rollback-safe `B = 1` speculative verification (`M = 1..=8`) over Paged Full KV and
    /// `slot_id`'s SWA/sconv state. Follow with `commit_verify_linear_slot(slot_id, accepted, stream)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_verify_linear_paged(
        &mut self,
        weights: &InklingWeights,
        slot_id: usize,
        tokens: &[u32],
        base_pos: usize,
        block_table: &[u32],
        capture_features: bool,
        greedy: bool,
        stream: &HipStream,
    ) -> Result<InklingVerifyOutput, String> {
        let m = tokens.len();
        if m == 0 || m > MAX_VERIFY_M {
            return Err(format!(
                "forward_verify_linear_paged: invalid M={} (expected 1..={})",
                m, MAX_VERIFY_M
            ));
        }
        if slot_id >= self.max_slots {
            return Err(format!(
                "forward_verify_linear_paged: invalid slot_id {} (max {})",
                slot_id, self.max_slots
            ));
        }
        let needed_pages = (base_pos + m).div_ceil(KV_PAGE_SIZE);
        if needed_pages > block_table.len() {
            return Err(format!(
                "forward_verify_linear_paged: block_table len {} < {} pages for pos {}+{}",
                block_table.len(),
                needed_pages,
                base_pos,
                m
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, capture_features, greedy, stream);
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            self.profiler.begin_round();
            self.upload_single_block_table(block_table, stream)?;
            self.stage_embeddings_h2d(weights, tokens, None, stream)?;
            let bt_ptr = self.d_batch_block_tables.as_ptr();
            self.record_forward_body_with_mode(
                weights,
                m,
                InklingDispatchMode::SingleSeqPaged {
                    slot_id,
                    base_pos,
                    d_block_table: bt_ptr,
                },
                false,
                capture_features,
                true,
                true,
                stream,
            )?;

            let st = stream.raw();
            let t_lm = if self.profiler.enabled {
                self.profiler.mark_start(stream)
            } else {
                None
            };
            let out = if greedy {
                hip_check(
                    unsafe {
                        inkling_lm_head_logits(
                            weights.output_weight.dev_ptr,
                            weights.output_weight.dtype_id(),
                            self.d_final_norm.as_ptr(),
                            self.spec.final_logit_softcap,
                            std::ptr::null_mut(),
                            self.d_argmax_ids.as_mut_ptr(),
                            self.d_argmax_vals.as_mut_ptr(),
                            self.d_lm_ws.as_mut_void_ptr(),
                            m as i32,
                            self.vocab_unpadded as i32,
                            self.embd as i32,
                            st,
                        )
                    },
                    "inkling paged verify lm_head greedy",
                )?;
                if self.profiler.enabled {
                    self.profiler
                        .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                }
                self.d_argmax_ids
                    .copy_to_host_async(&mut self.pinned_argmax_ids.as_mut_slice()[..m], stream)?;
                stream.sync()?;
                InklingVerifyOutput::GreedyIds(self.pinned_argmax_ids.as_slice()[..m].to_vec())
            } else {
                hip_check(
                    unsafe {
                        inkling_lm_head_logits(
                            weights.output_weight.dev_ptr,
                            weights.output_weight.dtype_id(),
                            self.d_final_norm.as_ptr(),
                            self.spec.final_logit_softcap,
                            self.d_logits.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            m as i32,
                            self.vocab_unpadded as i32,
                            self.embd as i32,
                            st,
                        )
                    },
                    "inkling paged verify lm_head logits",
                )?;
                if self.profiler.enabled {
                    self.profiler
                        .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                }
                let n_logits = m * self.vocab_unpadded;
                self.d_logits
                    .copy_to_host_async(&mut self.pinned_logits.as_mut_slice()[..n_logits], stream)?;
                stream.sync()?;
                InklingVerifyOutput::FullLogits {
                    m,
                    logits: self.pinned_logits.as_slice()[..n_logits].to_vec(),
                }
            };
            self.profiler.finish_round();
            Ok(out)
        }
    }

    /// Rollback-safe `B = 2` batched `DFlash2` linear-chain verification (`L0 + L1 <= 8` tokens
    /// across 2 independent sequences verified in ONE shared 48-visit MoE/GEMM/AttnRes pass!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_verify_b2_paged(
        &mut self,
        weights: &InklingWeights,
        slot_ids: [usize; 2],
        tokens: [&[u32]; 2],
        base_pos: [usize; 2],
        block_tables: [&[u32]; 2],
        capture_features: bool,
        all_greedy: bool,
        stream: &HipStream,
    ) -> Result<InklingVerifyOutput, String> {
        let l0 = tokens[0].len();
        let l1 = tokens[1].len();
        let m = l0 + l1;
        if l0 == 0 || l1 == 0 || m > MAX_VERIFY_M {
            return Err(format!(
                "forward_verify_b2_paged: invalid lengths ({}, {}) sum={} (max {})",
                l0, l1, m, MAX_VERIFY_M
            ));
        }
        for k in 0..2 {
            if slot_ids[k] >= self.max_slots {
                return Err(format!(
                    "forward_verify_b2_paged: invalid slot_id {} (max {})",
                    slot_ids[k], self.max_slots
                ));
            }
            let needed_pages = (base_pos[k] + tokens[k].len()).div_ceil(KV_PAGE_SIZE);
            if needed_pages > block_tables[k].len() {
                return Err(format!(
                    "forward_verify_b2_paged: seq {} block_table len {} < {} pages",
                    k,
                    block_tables[k].len(),
                    needed_pages
                ));
            }
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, capture_features, all_greedy, stream);
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            self.profiler.begin_round();
            let mut synced = false;
            self.upload_block_table_row(0, block_tables[0], &mut synced, stream)?;
            self.upload_block_table_row(1, block_tables[1], &mut synced, stream)?;

            let mut packed_toks = [0u32; MAX_VERIFY_M];
            packed_toks[..l0].copy_from_slice(tokens[0]);
            packed_toks[l0..m].copy_from_slice(tokens[1]);
            self.stage_embeddings_h2d(weights, &packed_toks[..m], None, stream)?;

            let segs = [
                InklingPackedSegment {
                    slot_id: slot_ids[0],
                    offset: 0,
                    len: l0,
                    base_pos: base_pos[0],
                    bt_row: 0,
                },
                InklingPackedSegment {
                    slot_id: slot_ids[1],
                    offset: l0,
                    len: l1,
                    base_pos: base_pos[1],
                    bt_row: 1,
                },
            ];
            self.record_forward_body_with_mode(
                weights,
                m,
                InklingDispatchMode::PackedPaged {
                    segments: segs.as_ptr(),
                    n_segments: 2,
                },
                false,
                capture_features,
                true,
                true,
                stream,
            )?;

            let st = stream.raw();
            let t_lm = if self.profiler.enabled {
                self.profiler.mark_start(stream)
            } else {
                None
            };
            let out = if all_greedy {
                hip_check(
                    unsafe {
                        inkling_lm_head_logits(
                            weights.output_weight.dev_ptr,
                            weights.output_weight.dtype_id(),
                            self.d_final_norm.as_ptr(),
                            self.spec.final_logit_softcap,
                            std::ptr::null_mut(),
                            self.d_argmax_ids.as_mut_ptr(),
                            self.d_argmax_vals.as_mut_ptr(),
                            self.d_lm_ws.as_mut_void_ptr(),
                            m as i32,
                            self.vocab_unpadded as i32,
                            self.embd as i32,
                            st,
                        )
                    },
                    "inkling b2 verify lm_head greedy",
                )?;
                if self.profiler.enabled {
                    self.profiler
                        .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                }
                self.d_argmax_ids
                    .copy_to_host_async(&mut self.pinned_argmax_ids.as_mut_slice()[..m], stream)?;
                stream.sync()?;
                InklingVerifyOutput::GreedyIds(self.pinned_argmax_ids.as_slice()[..m].to_vec())
            } else {
                hip_check(
                    unsafe {
                        inkling_lm_head_logits(
                            weights.output_weight.dev_ptr,
                            weights.output_weight.dtype_id(),
                            self.d_final_norm.as_ptr(),
                            self.spec.final_logit_softcap,
                            self.d_logits.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            m as i32,
                            self.vocab_unpadded as i32,
                            self.embd as i32,
                            st,
                        )
                    },
                    "inkling b2 verify lm_head logits",
                )?;
                if self.profiler.enabled {
                    self.profiler
                        .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                }
                let n_logits = m * self.vocab_unpadded;
                self.d_logits
                    .copy_to_host_async(&mut self.pinned_logits.as_mut_slice()[..n_logits], stream)?;
                stream.sync()?;
                InklingVerifyOutput::FullLogits {
                    m,
                    logits: self.pinned_logits.as_slice()[..n_logits].to_vec(),
                }
            };
            self.profiler.finish_round();
            Ok(out)
        }
    }

    /// Packs `K = 2..=8` prefilling sequences (`sum(len) <= max_paged_prefill_chunk()`) into ONE
    /// shared 48-visit MoE/GEMM/AttnRes/LoopCtrl pass + ONE batched LM-head pass for all
    /// finishing segments!
    pub fn forward_prefill_packed_paged(
        &mut self,
        weights: &InklingWeights,
        items: &[PackedPrefillItem<'_>],
        stream: &HipStream,
    ) -> Result<Vec<Option<PrefillOutput>>, String> {
        let k = items.len();
        if k == 0 {
            return Ok(Vec::new());
        }
        if k > MAX_VERIFY_M {
            return Err(format!(
                "forward_prefill_packed_paged: k={} exceeds max {}",
                k, MAX_VERIFY_M
            ));
        }
        let max_safe = self.max_paged_prefill_chunk();
        let mut m_total = 0usize;
        for (i, item) in items.iter().enumerate() {
            if item.tokens.is_empty() {
                return Err(format!("forward_prefill_packed_paged: segment {} empty", i));
            }
            if item.slot_id >= self.max_slots {
                return Err(format!(
                    "forward_prefill_packed_paged: segment {} invalid slot_id {} (max {})",
                    i, item.slot_id, self.max_slots
                ));
            }
            let end_pos = item.start_pos + item.tokens.len();
            let needed_pages = end_pos.div_ceil(KV_PAGE_SIZE);
            if needed_pages > item.block_table.len() {
                return Err(format!(
                    "forward_prefill_packed_paged: segment {} block_table len {} < {} pages",
                    i,
                    item.block_table.len(),
                    needed_pages
                ));
            }
            m_total += item.tokens.len();
        }
        if m_total > max_safe {
            return Err(format!(
                "forward_prefill_packed_paged: m_total {} exceeds max_safe_chunk {}",
                m_total, max_safe
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, stream);
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            let mut synced = false;
            let mut packed_toks = Vec::with_capacity(m_total);
            let mut segs = [InklingPackedSegment {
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
                segs[i] = InklingPackedSegment {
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

            let any_want_logits = !lm_seg_indices.is_empty();
            self.profiler.begin_round();
            self.stage_embeddings_h2d(weights, &packed_toks, None, stream)?;
            self.record_forward_body_with_mode(
                weights,
                m_total,
                InklingDispatchMode::PackedPaged {
                    segments: segs.as_ptr(),
                    n_segments: k,
                },
                true,
                any_capture,
                any_want_logits,
                any_want_logits,
                stream,
            )?;

            let mut results: Vec<Option<PrefillOutput>> = (0..k).map(|_| None).collect();
            if any_want_logits {
                let st = stream.raw();
                let h = self.embd;
                let k_lm = lm_seg_indices.len();
                // Gather the `k_lm` finishing segments' last-token final_norm rows into `d_cur[0..k_lm]`
                // so ONE single LM-head weight read serves ALL finishing subagents!
                for (lm_idx, &seg_idx) in lm_seg_indices.iter().enumerate() {
                    let last_row = segs[seg_idx].offset + segs[seg_idx].len - 1;
                    let src_ptr = unsafe { self.d_final_norm.as_ptr().add(last_row * h) };
                    hip_check(
                        unsafe {
                            inkling_push_block_f32(
                                src_ptr,
                                self.d_cur.as_mut_ptr(),
                                lm_idx as i32,
                                h,
                                1,
                                h as i32,
                                st,
                            )
                        },
                        "inkling packed prefill gather lm rows",
                    )?;
                }

                let all_fast_greedy = lm_seg_indices.iter().all(|&i| items[i].fast_gpu_greedy);
                let t_lm = if self.profiler.enabled {
                    self.profiler.mark_start(stream)
                } else {
                    None
                };
                if all_fast_greedy {
                    hip_check(
                        unsafe {
                            inkling_lm_head_logits(
                                weights.output_weight.dev_ptr,
                                weights.output_weight.dtype_id(),
                                self.d_cur.as_ptr(),
                                self.spec.final_logit_softcap,
                                std::ptr::null_mut(),
                                self.d_argmax_ids.as_mut_ptr(),
                                self.d_argmax_vals.as_mut_ptr(),
                                self.d_lm_ws.as_mut_void_ptr(),
                                k_lm as i32,
                                self.vocab_unpadded as i32,
                                h as i32,
                                st,
                            )
                        },
                        "inkling packed prefill lm_head greedy",
                    )?;
                    if self.profiler.enabled {
                        self.profiler
                            .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                    }
                    self.d_argmax_ids.copy_to_host_async(
                        &mut self.pinned_argmax_ids.as_mut_slice()[..k_lm],
                        stream,
                    )?;
                    stream.sync()?;
                    for (lm_idx, &seg_idx) in lm_seg_indices.iter().enumerate() {
                        results[seg_idx] = Some(PrefillOutput::GreedyToken(
                            self.pinned_argmax_ids.as_slice()[lm_idx],
                        ));
                    }
                } else {
                    hip_check(
                        unsafe {
                            inkling_lm_head_logits(
                                weights.output_weight.dev_ptr,
                                weights.output_weight.dtype_id(),
                                self.d_cur.as_ptr(),
                                self.spec.final_logit_softcap,
                                self.d_logits.as_mut_ptr(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                k_lm as i32,
                                self.vocab_unpadded as i32,
                                h as i32,
                                st,
                            )
                        },
                        "inkling packed prefill lm_head logits",
                    )?;
                    if self.profiler.enabled {
                        self.profiler
                            .mark_end(InklingProfileStage::LmHead, t_lm, stream);
                    }
                    let n_logits = k_lm * self.vocab_unpadded;
                    self.d_logits.copy_to_host_async(
                        &mut self.pinned_logits.as_mut_slice()[..n_logits],
                        stream,
                    )?;
                    stream.sync()?;
                    let slice = self.pinned_logits.as_slice();
                    for (lm_idx, &seg_idx) in lm_seg_indices.iter().enumerate() {
                        let row =
                            &slice[lm_idx * self.vocab_unpadded..(lm_idx + 1) * self.vocab_unpadded];
                        results[seg_idx] = Some(PrefillOutput::FullLogits(row.to_vec()));
                    }
                }
            }
            self.profiler.finish_round();
            Ok(results)
        }
    }

    /// Batched `B = 1..=8` continuous-batching decode tick across independent sequences.
    /// Automatically dispatches `B = 1` onto the replayable `batched_b1_graph` fast path!
    pub fn forward_decode_batched_paged(
        &mut self,
        weights: &InklingWeights,
        items: &[BatchedDecodeItem<'_>],
        recent_tokens: &[&[u32]],
        rngs: &mut [&mut PhiloxRng],
        stream: &HipStream,
    ) -> Result<Vec<u32>, String> {
        let b = items.len();
        if b == 0 || b > MAX_VERIFY_M {
            return Err(format!(
                "forward_decode_batched_paged: invalid batch size {} (max {})",
                b, MAX_VERIFY_M
            ));
        }
        if recent_tokens.len() != b || rngs.len() != b {
            return Err("forward_decode_batched_paged: recent_tokens/rngs length mismatch".into());
        }
        if b == 1 {
            let item = &items[0];
            let tok = self.forward_decode_b1_paged(
                weights,
                item.slot_id,
                item.token,
                item.pos,
                item.block_table,
                &item.sampling,
                recent_tokens[0],
                rngs[0],
                false,
                stream,
            )?;
            return Ok(vec![tok]);
        }

        for (i, item) in items.iter().enumerate() {
            if item.slot_id >= self.max_slots {
                return Err(format!(
                    "forward_decode_batched_paged: item {} invalid slot_id {} (max {})",
                    i, item.slot_id, self.max_slots
                ));
            }
            if (item.pos / KV_PAGE_SIZE) >= item.block_table.len() {
                return Err(format!(
                    "forward_decode_batched_paged: item {} block_table len {} missing page {}",
                    i,
                    item.block_table.len(),
                    item.pos / KV_PAGE_SIZE
                ));
            }
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, stream);
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            let mut tokens = [0u32; MAX_VERIFY_M];
            let mut positions = [0i32; MAX_VERIFY_M];
            let mut slot_ids = [0i32; MAX_VERIFY_M];
            let mut samplings = [ExtendedSamplingParams::default(); MAX_VERIFY_M];
            let mut max_pos = 0usize;
            let mut all_greedy = true;

            for (i, item) in items.iter().enumerate() {
                tokens[i] = item.token;
                positions[i] = item.pos as i32;
                slot_ids[i] = item.slot_id as i32;
                samplings[i] = item.sampling;
                if item.pos > max_pos {
                    max_pos = item.pos;
                }
                if !item.sampling.is_fast_gpu_greedy() {
                    all_greedy = false;
                }
            }

            let bucket = InklingDecodeGraphBucket::for_pos(max_pos);
            let fixed_swa_splits = if max_pos < 256 && b >= 4 {
                1
            } else if b >= 4 {
                bucket.swa_splits().min(2)
            } else {
                bucket.swa_splits()
            };
            let fixed_full_splits = bucket.full_splits(self.kv_code);

            self.upload_batch_block_tables(items, stream)?;
            self.stage_batch_embd_and_meta_h2d(
                weights,
                &tokens[..b],
                &positions[..b],
                &slot_ids[..b],
                stream,
            )?;
            self.run_batched_paged_decode_core(
                weights,
                b,
                fixed_swa_splits,
                fixed_full_splits,
                all_greedy,
                false,
                &samplings[..b],
                recent_tokens,
                rngs,
                stream,
            )
        }
    }

    /// Evaluates exact FP64 `-log_softmax` NLL over positions `[first..chunk.len() - 1]` of one
    /// independent `chunk` (matching `llama-perplexity` second-half scoring).
    pub fn forward_prefill_eval_nll(
        &mut self,
        weights: &InklingWeights,
        chunk: &[u32],
        first: usize,
        stream: &HipStream,
    ) -> Result<(f64, f64, usize), String> {
        let len = chunk.len();
        if len < 2 || len > self.full_max_kv_slots {
            return Err(format!(
                "forward_prefill_eval_nll: chunk len {} out of bounds (max {})",
                len, self.full_max_kv_slots
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, first, stream);
            Err("ROCm support not compiled in".to_string())
        }

        #[cfg(abyss_rocm)]
        {
            self.reset(stream)?;
            let pref_chunk = resolve_prefill_chunk_size();
            let vocab = self.vocab_unpadded;
            let mut d_ppl_logits = DeviceBuf::<f32>::alloc(PPL_LM_BATCH * vocab)?;
            let mut h_ppl_logits = vec![0.0f32; PPL_LM_BATCH * vocab];

            let mut total_nll = 0.0f64;
            let mut total_nll2 = 0.0f64;
            let mut total_cnt = 0usize;

            let mut cur = 0usize;
            while cur < len {
                let end = (cur + pref_chunk).min(len);
                let cm = end - cur;
                let score_start_global = first.max(cur);
                let score_end_global = (len - 1).min(end);
                let need_score = score_start_global < score_end_global;

                self.stage_embeddings_h2d(weights, &chunk[cur..end], None, stream)?;
                self.record_forward_body(
                    weights,
                    cm,
                    cur,
                    true,
                    false,
                    need_score,
                    need_score,
                    None,
                    stream,
                )?;
                self.n_past += cm;

                if need_score {
                    let local_start = score_start_global - cur;
                    let local_end = score_end_global - cur;
                    let st = stream.raw();
                    let mut b0 = local_start;
                    while b0 < local_end {
                        let bm = (local_end - b0).min(PPL_LM_BATCH);
                        let x_ptr = unsafe { self.d_final_norm.as_ptr().add(b0 * self.embd) };
                        hip_check(
                            unsafe {
                                inkling_lm_head_logits(
                                    weights.output_weight.dev_ptr,
                                    weights.output_weight.dtype_id(),
                                    x_ptr,
                                    self.spec.final_logit_softcap,
                                    d_ppl_logits.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    bm as i32,
                                    vocab as i32,
                                    self.embd as i32,
                                    st,
                                )
                            },
                            "inkling ppl lm_head",
                        )?;
                        let n_vals = bm * vocab;
                        d_ppl_logits.copy_to_host_async(&mut h_ppl_logits[..n_vals], stream)?;
                        stream.sync()?;
                        for r in 0..bm {
                            let target_id = chunk[cur + b0 + r + 1];
                            let nll = compute_log_softmax_nll(
                                &h_ppl_logits[r * vocab..(r + 1) * vocab],
                                target_id,
                            );
                            total_nll += nll;
                            total_nll2 += nll * nll;
                            total_cnt += 1;
                        }
                        b0 += bm;
                    }
                }
                cur = end;
            }
            stream.sync()?;
            Ok((total_nll, total_nll2, total_cnt))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inkling_memory_plan_and_graph_buckets() {
        let spec = InklingSpec::default();
        let plan_f16 = InklingMemoryPlan::compute(&spec, 16_384, KvCacheType::F16).unwrap();
        assert_eq!(plan_f16.n_logical, 48);
        assert_eq!(plan_f16.n_swa_logical, 40);
        assert_eq!(plan_f16.n_full_logical, 8);
        assert_eq!(plan_f16.swa_kv_cap, 1024 + MAX_PREFILL_CHUNK);
        assert_eq!(plan_f16.kv_slot_bytes, 2048);
        // Exact 3.83 MB short-conv state: 48 * 3 * (2*1024 + 2*2304) * 4 = 3,833,856 bytes!
        assert_eq!(plan_f16.sconv_snapshot_bytes, 3_833_856);

        let plan_q8 = InklingMemoryPlan::compute(&spec, 262_144, KvCacheType::Q8_0).unwrap();
        assert_eq!(plan_q8.kv_slot_bytes, 1088);
        assert!(plan_q8.full_k_cache_bytes > 2_000_000_000);

        let plan_t4_256k =
            InklingMemoryPlan::compute(&spec, 262_144, KvCacheType::TurboQuant4).unwrap();
        assert_eq!(plan_t4_256k.kv_slot_bytes, 576);
        let t4_256k_full_kv = plan_t4_256k.full_k_cache_bytes + plan_t4_256k.full_v_cache_bytes;
        // 8 Full layers x 262,168 slots x 576 B x 2 (K+V) = ~2.25 GiB (2,416,140,288 B)
        assert!(
            t4_256k_full_kv > 2_400_000_000 && t4_256k_full_kv < 2_500_000_000,
            "unexpected 256K Turbo4 Full KV bytes: {}",
            t4_256k_full_kv
        );
        // 40 SWA layers x 3072 slots x 576 B x 2 = 141,557,760 B (~135.0 MiB)
        assert_eq!(
            plan_t4_256k.swa_kv_snapshot_bytes,
            40 * (1024 + MAX_PREFILL_CHUNK) * 576 * 2
        );

        let plan_t4_1m =
            InklingMemoryPlan::compute(&spec, 1_048_576, KvCacheType::TurboQuant4).unwrap();
        let t4_1m_full_kv = plan_t4_1m.full_k_cache_bytes + plan_t4_1m.full_v_cache_bytes;
        // ~9.00 GiB (9,663,897,600 B)
        assert!(
            t4_1m_full_kv > 9_600_000_000 && t4_1m_full_kv < 9_750_000_000,
            "unexpected 1M Turbo4 Full KV bytes: {}",
            t4_1m_full_kv
        );

        assert_eq!(
            InklingDecodeGraphBucket::for_pos(0),
            InklingDecodeGraphBucket::Short
        );
        assert_eq!(
            InklingDecodeGraphBucket::for_pos(512),
            InklingDecodeGraphBucket::Mid
        );
        assert_eq!(
            InklingDecodeGraphBucket::for_pos(2048),
            InklingDecodeGraphBucket::Long
        );
        assert_eq!(
            InklingDecodeGraphBucket::for_pos(8500),
            InklingDecodeGraphBucket::VeryLong
        );
        assert_eq!(
            InklingDecodeGraphBucket::for_pos(131_072),
            InklingDecodeGraphBucket::UltraLong
        );
        assert_eq!(
            InklingDecodeGraphBucket::UltraLong.full_splits(INKLING_KV_TURBO4),
            64
        );
        assert_eq!(
            InklingDecodeGraphBucket::UltraLong.full_splits(INKLING_KV_F16),
            32
        );
    }

    #[test]
    fn test_inkling_log_softmax_nll_exactness() {
        let logits = [0.0f32, 0.0, 0.0, 0.0];
        let nll = compute_log_softmax_nll(&logits, 2);
        assert!((nll - (4.0f64).ln()).abs() < 1e-12);
    }
}
