//! GPU target executor for `Qwen4-35B-A3B` (`qwen4moe`) on ROCm/gfx1151.
//!
//! Architecture & hot-path summary:
//! - **Flagship `Q8_0` path**:
//!   - All 81 HC sites call `qwen4m_hc_mix_q8_1(..., QWEN4M_Q8_FMT_GROUP128)` -> zero extra
//!     `quantize_q8_1` launches!
//!   - 30L DeltaNet: 4-way fused `qwen38_gemm_q8_multi_decode` (`attn_qkv`, `attn_gate`,
//!     `ssm_beta`, `ssm_alpha`; auto-delegates `M > 24` to INT8 WMMA) + `qwen38_gemm_q8_{decode,prefill}` for `ssm_out`.
//!   - 10L QSA: 3-way fused `qwen38_gemm_q8_multi_decode` (`attn_q`, `attn_k`, `attn_v`) +
//!     `BF16` Lightning Indexer + `qwen38_gemm_q8_{decode,prefill}` for `attn_output`.
//!   - 40L Shared Expert: `qwen38_ffn_gate_up_swiglu_q8_decode` + `qwen4m_gemm_q8_k512_decode`
//!     on decode (`M <= 24`), INT8 WMMA `qwen38_gemm_q8_prefill` + `qwen38_swiglu_to_q8_1_prefill`
//!     on prefill (`M > 24`).
//!   - 40L Routed MoE: `qwen4_moe_router_topk` (`BF16`) -> `qwen4m_moe_gate_up_swiglu_q8_0[_prefill]`
//!     -> `qwen4m_moe_down_accum_q8_0[_prefill]` (fusing `sigmoid(shexp_gate) * shexp_out`!).
//!   - LM Head: `qwen38_lm_head_argmax_q8` (greedy, 0 logits write) or `qwen4m_lm_head_logits_q8_0`
//!     (sampling / `--ppl` / parity dump).
//! - **Full Multi-Quant Parity**: Cleanly supports `BF16` (for bit-exact PyTorch oracle parity)
//!   and Abyss-Native `102..105` / standard GGUF quants (`n >= 1280` `FAST32` heuristic).
//! - **Full KV Cache Matrix**: `KvCacheType::F16`, `KvCacheType::Q8_0`, and `KvCacheType::TurboQuant4`
//!   in BOTH contiguous linear mode and paged continuous-batching mode (`KV_PAGE_SIZE = 64`, `B <= 8`).
//! - **Single Full-40L Replayable HIP Graph**: Covers L0..L39 + `output_hc` + LM head (+ GPU
//!   Top-256 sampler for batched) with zero mid-pass host syncs (GPU-resident `token_embd` +
//!   GPU-resident PLE hash/gather; also supports `ABYSS_QWEN4_PLE_NVME=1` by pre-uploading
//!   host-gathered `ple_emb` before launching the same single full-40L graph!).

#![allow(dead_code)]

#[cfg(abyss_rocm)]
use crate::paged_kv::KV_PAGE_SIZE;
#[cfg(abyss_rocm)]
use crate::quant::KvCacheType;
#[cfg(abyss_rocm)]
use crate::qwen4_engine::ffi::*;
#[cfg(abyss_rocm)]
use crate::qwen4_engine::residency::{
    GpuTensor, HcModuleTensors, Qwen4AttnKind, Qwen4DeltaNetTensors, Qwen4MoeTensors,
    Qwen4QsaTensors, Qwen4Weights,
};
#[cfg(abyss_rocm)]
use crate::quant::GgmlType;
#[cfg(abyss_rocm)]
use crate::scheduler::{PackedPrefillItem, PrefillOutput};
#[cfg(abyss_rocm)]
use std::collections::HashMap;
#[cfg(abyss_rocm)]
use std::ffi::c_void;

pub const MAX_VERIFY_M: usize = 8;
pub const MAX_BATCH_SEQS: usize = 8;
pub const DEFAULT_PREFILL_CHUNK: usize = 512;
pub const QWEN4_SAMPLE_TOP256_ROW_WORDS: usize = 516;
pub const QWEN4_SAMPLE_TOP256_SPLITS: usize = 32;

/// Host-RAM compact checkpoint for a single sequence slot (30L DeltaNet state+conv,
/// Layer-1 PLE conv+rolling history, and 10L QSA indexer partial tails).
#[derive(Clone)]
pub struct Qwen4SlotCheckpoint {
    pub n_past: usize,
    pub dn_state_is_f16: bool,
    pub dn_states: Vec<u8>,
    pub dn_conv_hist: Vec<f32>,
    pub ple_conv_hist: Vec<f32>,
    pub ple_hist_tokens: [u32; 2],
    pub qsa_idx_tail: Vec<f32>,
}

/// Statistics for one 4-stream HC tensor snapshot (matches `qwen4_parity_oracle.py`).
#[derive(Debug, Clone)]
pub struct Qwen4TensorStats {
    pub layer: usize,
    pub l2_norm: f64,
    pub rms: f64,
    pub mean: f64,
    pub std: f64,
    pub max_abs: f64,
    pub has_nan_or_inf: bool,
}

impl Qwen4TensorStats {
    pub fn from_slice(layer: usize, xs: &[f32]) -> Self {
        let n = xs.len().max(1) as f64;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut max_abs = 0.0f64;
        let mut has_nan_or_inf = false;
        for &v in xs {
            if !v.is_finite() {
                has_nan_or_inf = true;
                continue;
            }
            let d = v as f64;
            sum += d;
            sum_sq += d * d;
            let a = d.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let mean = sum / n;
        let rms = (sum_sq / n).sqrt();
        let var = (sum_sq / n - mean * mean).max(0.0);
        Self {
            layer,
            l2_norm: sum_sq.sqrt(),
            rms,
            mean,
            std: var.sqrt(),
            max_abs,
            has_nan_or_inf,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4QsaSelStat {
    pub layer_idx: usize,
    pub kv_len: usize,
    pub num_selected_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct Qwen4LogitsSummary {
    pub argmax_id: u32,
    pub top1_logit: f32,
    pub top20_ids: Vec<u32>,
    pub top20_logits: Vec<f32>,
    pub top20_logprobs: Vec<f32>,
    pub has_nan_or_inf: bool,
}

impl Qwen4LogitsSummary {
    pub fn from_logits(logits: &[f32]) -> Self {
        let mut has_nan_or_inf = false;
        let mut max_v = f32::NEG_INFINITY;
        let mut max_i = 0u32;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                has_nan_or_inf = true;
                continue;
            }
            if v > max_v {
                max_v = v;
                max_i = i as u32;
            }
        }
        let mut sum_exp = 0.0f64;
        if max_v.is_finite() {
            for &v in logits {
                if v.is_finite() {
                    sum_exp += ((v - max_v) as f64).exp();
                }
            }
        }
        let log_z = (max_v as f64) + sum_exp.max(1e-30).ln();

        // Maintain top-20 via tiny insertion array (zero full-vocab sort!)
        let k = 20.min(logits.len());
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        for (i, &v) in logits.iter().enumerate() {
            let val = if v.is_finite() { v } else { f32::NEG_INFINITY };
            if top.len() < k || val > top.last().unwrap().1 {
                let pos = top
                    .iter()
                    .position(|&(_, tv)| val > tv)
                    .unwrap_or(top.len());
                top.insert(pos, (i as u32, val));
                if top.len() > k {
                    top.pop();
                }
            }
        }
        let top20_ids: Vec<u32> = top.iter().map(|&(id, _)| id).collect();
        let top20_logits: Vec<f32> = top.iter().map(|&(_, v)| v).collect();
        let top20_logprobs: Vec<f32> = top
            .iter()
            .map(|&(_, v)| (v as f64 - log_z) as f32)
            .collect();

        Self {
            argmax_id: max_i,
            top1_logit: if max_v.is_finite() { max_v } else { 0.0 },
            top20_ids,
            top20_logits,
            top20_logprobs,
            has_nan_or_inf,
        }
    }
}

/// Complete parity diagnostic record written when `ABYSS_QWEN4_DUMP_PARITY=<path.json>` is set.
#[derive(Debug, Clone, Default)]
pub struct Qwen4ParityCapture {
    pub prompt_len: usize,
    pub prefill_last_logits: Option<Qwen4LogitsSummary>,
    pub per_layer_hidden_norms: Vec<Qwen4TensorStats>,
    pub qsa_indexer_last_token: Vec<Qwen4QsaSelStat>,
    pub greedy_token_ids: Vec<u32>,
    pub mtp_draft_token_ids: Vec<u32>,
}

impl Qwen4ParityCapture {
    pub fn to_json_string(&self) -> String {
        let mut s = String::with_capacity(8192);
        s.push_str("{\n");
        s.push_str(&format!("  \"prompt_len\": {},\n", self.prompt_len));

        if let Some(ref pl) = self.prefill_last_logits {
            s.push_str("  \"prefill_last_logits\": {\n");
            s.push_str(&format!("    \"argmax_id\": {},\n", pl.argmax_id));
            s.push_str(&format!("    \"top1_logit\": {:.7},\n", pl.top1_logit));
            s.push_str(&format!(
                "    \"has_nan_or_inf\": {},\n",
                pl.has_nan_or_inf
            ));
            s.push_str("    \"top20_ids\": [");
            for (i, id) in pl.top20_ids.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&id.to_string());
            }
            s.push_str("],\n    \"top20_logits\": [");
            for (i, v) in pl.top20_logits.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&format!("{:.7}", v));
            }
            s.push_str("],\n    \"top20_logprobs\": [");
            for (i, v) in pl.top20_logprobs.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&format!("{:.7}", v));
            }
            s.push_str("]\n  },\n");
        }

        s.push_str("  \"per_layer_hidden_norms\": [\n");
        for (i, st) in self.per_layer_hidden_norms.iter().enumerate() {
            s.push_str(&format!(
                "    {{\"layer\": {}, \"l2_norm\": {:.7}, \"rms\": {:.7}, \"mean\": {:.7}, \"std\": {:.7}, \"max_abs\": {:.7}, \"has_nan_or_inf\": {}}}{}\n",
                st.layer,
                st.l2_norm,
                st.rms,
                st.mean,
                st.std,
                st.max_abs,
                st.has_nan_or_inf,
                if i + 1 < self.per_layer_hidden_norms.len() { "," } else { "" }
            ));
        }
        s.push_str("  ],\n");

        s.push_str("  \"qsa_indexer_last_token\": {\n");
        for (i, q) in self.qsa_indexer_last_token.iter().enumerate() {
            s.push_str(&format!(
                "    \"{}\": {{\"kv_len\": {}, \"num_selected_tokens\": {}}}{}\n",
                q.layer_idx,
                q.kv_len,
                q.num_selected_tokens,
                if i + 1 < self.qsa_indexer_last_token.len() { "," } else { "" }
            ));
        }
        s.push_str("  },\n");

        s.push_str("  \"greedy_token_ids\": [");
        for (i, id) in self.greedy_token_ids.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&id.to_string());
        }
        s.push_str("],\n");

        s.push_str("  \"mtp\": {\n    \"draft_token_ids\": [");
        for (i, id) in self.mtp_draft_token_ids.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&id.to_string());
        }
        s.push_str("]\n  }\n}\n");
        s
    }
}

/// Output of one batched paged decode step (`B = 1..=8`).
pub struct BatchedStepOutput {
    /// Greedy argmax token IDs `[B]`.
    pub argmax_ids: Vec<u32>,
    /// Packed GPU Top-256 output words `[B * 516]` (populated when `need_top256 == true`).
    pub top256_packed: Vec<u32>,
    /// Optional full FP32 logits `[B * vocab]` (populated only if `need_full_logits == true`).
    pub full_logits: Vec<f32>,
}

// ============================================================================
// Shared Low-Level Dispatch Helpers (reused by both `target.rs` and `mtp.rs`)
// ============================================================================

#[cfg(abyss_rocm)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HcQ8Target {
    None,
    Group128,
    Fast32,
}

#[cfg(abyss_rocm)]
#[inline]
pub(crate) fn wants_fast32_q8_1(dtype: GgmlType) -> bool {
    dtype.is_abyss_native()
        || matches!(
            dtype,
            GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::IQ4_NL
                | GgmlType::IQ4_XS
        )
}

#[cfg(abyss_rocm)]
#[inline]
pub(crate) fn select_hc_q8_target_for_dense(dtype: GgmlType) -> HcQ8Target {
    if dtype == GgmlType::Q8_0 {
        HcQ8Target::Group128
    } else if wants_fast32_q8_1(dtype) {
        HcQ8Target::Fast32
    } else {
        HcQ8Target::None
    }
}

#[cfg(abyss_rocm)]
#[inline]
pub(crate) fn kv_codes_for(kv_type: KvCacheType) -> Result<(i32, i32), String> {
    match kv_type {
        KvCacheType::F16 => Ok((QWEN4M_KV_F16, QWEN4M_KV_F16)),
        KvCacheType::Q8_0 => Ok((QWEN4M_KV_Q8_0, QWEN4M_KV_Q8_0)),
        KvCacheType::TurboQuant4 => Ok((QWEN4M_KV_TURBO4, QWEN4M_KV_Q8_0)),
    }
}

#[cfg(abyss_rocm)]
#[inline]
pub(crate) fn kv_slot_bytes_for(kv_type: KvCacheType) -> usize {
    unsafe {
        match kv_type {
            KvCacheType::F16 => qwen4m_qsa_kv_slot_bytes(QWEN4M_KV_F16),
            KvCacheType::Q8_0 => qwen4m_qsa_kv_slot_bytes(QWEN4M_KV_Q8_0),
            KvCacheType::TurboQuant4 => qwen4m_turbo4_kv_slot_bytes(),
        }
    }
}

#[cfg(abyss_rocm)]
#[inline]
pub(crate) fn copy_h2d_sync<T>(
    dst: &mut DeviceBuf<T>,
    src: &[T],
    stream: &HipStream,
) -> Result<(), String> {
    dst.copy_from_host_async(src, stream)?;
    stream.sync()
}

#[cfg(abyss_rocm)]
#[inline]
pub(crate) fn align_up_256(x: usize) -> usize {
    (x + 255) & !255
}

/// Runs 4-stream HC pre-block mix, optionally fusing Q8_1 quantization directly into
/// `d_x_q8_group` (`GROUP128`) or `d_x_q8_fast32` (`FAST32`).
#[cfg(abyss_rocm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_hc_mix(
    hc: &HcModuleTensors,
    res_hc: *const f32,
    mixed_out: *mut f32,
    q8_target: HcQ8Target,
    d_x_q8_group: *mut c_void,
    d_x_q8_fast32: *mut c_void,
    inject_w_out: *mut f32,
    workspace: *mut c_void,
    m: i32,
    hc_count: i32,
    embd: i32,
    hc_lr: i32,
    eps: f32,
    st: Qwen4mStream,
) -> Result<(Option<*const c_void>, Option<*const c_void>), String> {
    let (inj_ptr, inj_ty, inj_out) = match hc.inject {
        Some(t) => (t.dev_ptr, t.dtype_id(), inject_w_out),
        None => (std::ptr::null(), 0, std::ptr::null_mut()),
    };
    let (q8_ptr, q8_fmt, ret_grp, ret_f32) = match q8_target {
        HcQ8Target::Group128 => (
            d_x_q8_group,
            QWEN4M_Q8_FMT_GROUP128,
            Some(d_x_q8_group as *const c_void),
            None,
        ),
        HcQ8Target::Fast32 => (
            d_x_q8_fast32,
            QWEN4M_Q8_FMT_FAST32,
            None,
            Some(d_x_q8_fast32 as *const c_void),
        ),
        HcQ8Target::None => (std::ptr::null_mut(), QWEN4M_Q8_FMT_GROUP128, None, None),
    };
    hip_check(
        unsafe {
            qwen4m_hc_mix_q8_1(
                res_hc,
                hc.norm.as_f32_ptr(),
                hc.down.dev_ptr,
                hc.down.dtype_id(),
                hc.up.dev_ptr,
                hc.up.dtype_id(),
                inj_ptr,
                inj_ty,
                mixed_out,
                q8_ptr,
                q8_fmt,
                inj_out,
                workspace,
                m,
                hc_count,
                embd,
                hc_lr,
                eps,
                st,
            )
        },
        "qwen4m_hc_mix_q8_1",
    )?;
    Ok((ret_grp, ret_f32))
}

/// Runs fused previous-block HC combine (in-place on `res_hc`) + next HC pre-block mix,
/// optionally emitting Q8_1 directly into `d_x_q8_group` (`GROUP128`) or `d_x_q8_fast32` (`FAST32`).
#[cfg(abyss_rocm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_hc_combine_and_mix(
    hc: &HcModuleTensors,
    res_hc: *mut f32,
    prev_combine: Option<(*const f32, *const f32)>,
    mixed_out: *mut f32,
    q8_target: HcQ8Target,
    d_x_q8_group: *mut c_void,
    d_x_q8_fast32: *mut c_void,
    inject_w_out: *mut f32,
    workspace: *mut c_void,
    m: i32,
    hc_count: i32,
    embd: i32,
    hc_lr: i32,
    eps: f32,
    st: Qwen4mStream,
) -> Result<(Option<*const c_void>, Option<*const c_void>), String> {
    let (prev_blk, prev_inj) = match prev_combine {
        Some((b, w)) => (b, w),
        None => (std::ptr::null(), std::ptr::null()),
    };
    let (inj_ptr, inj_ty, inj_out) = match hc.inject {
        Some(t) => (t.dev_ptr, t.dtype_id(), inject_w_out),
        None => (std::ptr::null(), 0, std::ptr::null_mut()),
    };
    let (q8_ptr, q8_fmt, ret_grp, ret_f32) = match q8_target {
        HcQ8Target::Group128 => (
            d_x_q8_group,
            QWEN4M_Q8_FMT_GROUP128,
            Some(d_x_q8_group as *const c_void),
            None,
        ),
        HcQ8Target::Fast32 => (
            d_x_q8_fast32,
            QWEN4M_Q8_FMT_FAST32,
            None,
            Some(d_x_q8_fast32 as *const c_void),
        ),
        HcQ8Target::None => (std::ptr::null_mut(), QWEN4M_Q8_FMT_GROUP128, None, None),
    };
    hip_check(
        unsafe {
            qwen4m_hc_combine_and_mix_q8_1(
                res_hc,
                prev_blk,
                prev_inj,
                hc.norm.as_f32_ptr(),
                hc.down.dev_ptr,
                hc.down.dtype_id(),
                hc.up.dev_ptr,
                hc.up.dtype_id(),
                inj_ptr,
                inj_ty,
                mixed_out,
                q8_ptr,
                q8_fmt,
                inj_out,
                workspace,
                m,
                hc_count,
                embd,
                hc_lr,
                eps,
                st,
            )
        },
        "qwen4m_hc_combine_and_mix_q8_1",
    )?;
    Ok((ret_grp, ret_f32))
}

/// Runs fused final-layer HC combine (in-place on `res_hc` so pre-`output_hc` 4-stream state
/// remains exact for MTP!) + `output_hc` collapse.
#[cfg(abyss_rocm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_hc_combine_and_output_mix(
    hc: &HcModuleTensors,
    res_hc: *mut f32,
    prev_combine: Option<(*const f32, *const f32)>,
    out_embd: *mut f32,
    emit_group128: bool,
    d_x_q8_group: *mut c_void,
    workspace: *mut c_void,
    m: i32,
    hc_count: i32,
    embd: i32,
    hc_lr: i32,
    eps: f32,
    st: Qwen4mStream,
) -> Result<Option<*const c_void>, String> {
    let (prev_blk, prev_inj) = match prev_combine {
        Some((b, w)) => (b, w),
        None => (std::ptr::null(), std::ptr::null()),
    };
    let q8_ptr = if emit_group128 {
        d_x_q8_group
    } else {
        std::ptr::null_mut()
    };
    hip_check(
        unsafe {
            qwen4m_hc_combine_and_output_mix(
                res_hc,
                prev_blk,
                prev_inj,
                hc.norm.as_f32_ptr(),
                hc.down.dev_ptr,
                hc.down.dtype_id(),
                hc.up.dev_ptr,
                hc.up.dtype_id(),
                out_embd,
                q8_ptr,
                QWEN4M_Q8_FMT_GROUP128,
                workspace,
                m,
                hc_count,
                embd,
                hc_lr,
                eps,
                st,
            )
        },
        "qwen4m_hc_combine_and_output_mix",
    )?;
    Ok(if emit_group128 {
        Some(d_x_q8_group as *const c_void)
    } else {
        None
    })
}

/// Runs final output HC collapse (`output_hc` or `mtp.output_hc`), emitting `GROUP128` Q8_1
/// when `output_weight` is `Q8_0` (0 extra quantize launch!).
#[cfg(abyss_rocm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_output_hc_mix(
    hc: &HcModuleTensors,
    res_hc: *const f32,
    out_embd: *mut f32,
    emit_group128: bool,
    d_x_q8_group: *mut c_void,
    workspace: *mut c_void,
    m: i32,
    hc_count: i32,
    embd: i32,
    hc_lr: i32,
    eps: f32,
    st: Qwen4mStream,
) -> Result<Option<*const c_void>, String> {
    let q8_ptr = if emit_group128 {
        d_x_q8_group
    } else {
        std::ptr::null_mut()
    };
    hip_check(
        unsafe {
            qwen4m_output_hc_mix(
                res_hc,
                hc.norm.as_f32_ptr(),
                hc.down.dev_ptr,
                hc.down.dtype_id(),
                hc.up.dev_ptr,
                hc.up.dtype_id(),
                out_embd,
                q8_ptr,
                QWEN4M_Q8_FMT_GROUP128,
                workspace,
                m,
                hc_count,
                embd,
                hc_lr,
                eps,
                st,
            )
        },
        "qwen4m_output_hc_mix",
    )?;
    Ok(if emit_group128 {
        Some(d_x_q8_group as *const c_void)
    } else {
        None
    })
}

/// Dispatches a single dense GEMM (`out = [residual +] x @ W^T`) across `Q8_0` (flagship
/// `qwen38_gemm_q8_{decode,prefill}` / `qwen4m_gemm_q8_k512_decode`), Abyss-Native `102..105`,
/// standard GGUF (`n >= 1280` `FAST32` heuristic), and lossless `BF16`/`F16`/`F32`.
#[cfg(abyss_rocm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_gemm(
    w: &GpuTensor,
    x_f32: *const f32,
    x_q8_group_opt: Option<*const c_void>,
    x_q8_fast32_opt: Option<*const c_void>,
    scratch_q8_group: *mut c_void,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    add_residual: i32,
    st: Qwen4mStream,
    label: &str,
) -> Result<(), String> {
    if w.dtype == GgmlType::Q8_0 {
        let x_grp = match x_q8_group_opt {
            Some(ptr) => ptr,
            None => {
                hip_check(
                    unsafe { qwen38_quantize_q8_1(x_f32, scratch_q8_group, m, k, st) },
                    "qwen38_quantize_q8_1",
                )?;
                scratch_q8_group as *const c_void
            }
        };
        let rc = unsafe {
            if k == 512 && m <= 24 {
                qwen4m_gemm_q8_k512_decode(w.dev_ptr, x_grp, out, m, n, k, add_residual, st)
            } else if m <= 24 {
                qwen38_gemm_q8_decode(w.dev_ptr, x_grp, out, m, n, k, add_residual, st)
            } else {
                qwen38_gemm_q8_prefill(w.dev_ptr, x_grp, out, m, n, k, add_residual, st)
            }
        };
        return hip_check(rc, label);
    }

    if w.dtype.is_abyss_native() {
        let rc = unsafe {
            if m <= MAX_VERIFY_M as i32 {
                if let Some(xq) = x_q8_fast32_opt {
                    qwen4_native_gemm_q8_1(
                        w.dev_ptr,
                        w.dtype_id(),
                        xq,
                        out,
                        m,
                        n,
                        k,
                        add_residual,
                        st,
                    )
                } else {
                    qwen4_native_gemm_f32(
                        w.dev_ptr,
                        w.dtype_id(),
                        x_f32,
                        out,
                        m,
                        n,
                        k,
                        add_residual,
                        st,
                    )
                }
            } else {
                qwen4_native_gemm_f32(
                    w.dev_ptr,
                    w.dtype_id(),
                    x_f32,
                    out,
                    m,
                    n,
                    k,
                    add_residual,
                    st,
                )
            }
        };
        return hip_check(rc, label);
    }

    // High-BW coalesced uint4 BF16 GEMV (M <= 8) / native BF16 WMMA (M > 8)
    if w.dtype == GgmlType::BF16
        && ((m <= MAX_VERIFY_M as i32 && (k & 7) == 0) || (m > MAX_VERIFY_M as i32 && (k & 15) == 0))
    {
        return hip_check(
            unsafe { qwen4m_gemm_bf16(w.dev_ptr, x_f32, out, m, n, k, add_residual, st) },
            label,
        );
    }

    // Standard GGUF quant or BF16/F16/F32 (`n >= 1280` heuristic per Qwen4-35B-A3B geometry)
    if m <= MAX_VERIFY_M as i32 && n >= 1280 && wants_fast32_q8_1(w.dtype) {
        if let Some(xq) = x_q8_fast32_opt {
            return hip_check(
                unsafe {
                    qwen4_gemm_q8_1(w.dev_ptr, w.dtype_id(), xq, out, m, n, k, add_residual, st)
                },
                label,
            );
        }
    }

    hip_check(
        unsafe { qwen4_gemm_f32(w.dev_ptr, w.dtype_id(), x_f32, out, m, n, k, add_residual, st) },
        label,
    )
}

/// Dispatches QSA Q/K/V projections (3-way fused `qwen38_gemm_q8_multi_decode` on `Q8_0`!).
#[cfg(abyss_rocm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_qsa_qkv(
    qsa: &Qwen4QsaTensors,
    x_f32: *const f32,
    x_q8_group_opt: Option<*const c_void>,
    x_q8_fast32_opt: Option<*const c_void>,
    scratch_q8_group: *mut c_void,
    out_q: *mut f32,
    out_k: *mut f32,
    out_v: *mut f32,
    m: i32,
    embd: i32,
    q_full_dim: i32,
    kv_dim: i32,
    st: Qwen4mStream,
) -> Result<(), String> {
    if qsa.attn_q.dtype == GgmlType::Q8_0
        && qsa.attn_k.dtype == GgmlType::Q8_0
        && qsa.attn_v.dtype == GgmlType::Q8_0
    {
        if let Some(x_grp) = x_q8_group_opt {
            let w_ptrs = [qsa.attn_q.dev_ptr, qsa.attn_k.dev_ptr, qsa.attn_v.dev_ptr];
            let out_ptrs = [out_q, out_k, out_v];
            let n_rows = [q_full_dim, kv_dim, kv_dim];
            return hip_check(
                unsafe {
                    qwen38_gemm_q8_multi_decode(
                        3,
                        w_ptrs.as_ptr(),
                        out_ptrs.as_ptr(),
                        n_rows.as_ptr(),
                        x_grp,
                        m,
                        embd,
                        st,
                    )
                },
                "qwen38_gemm_q8_multi_decode(qsa_qkv)",
            );
        }
    }
    dispatch_gemm(
        &qsa.attn_q,
        x_f32,
        x_q8_group_opt,
        x_q8_fast32_opt,
        scratch_q8_group,
        out_q,
        m,
        q_full_dim,
        embd,
        0,
        st,
        "gemm(attn_q)",
    )?;
    dispatch_gemm(
        &qsa.attn_k,
        x_f32,
        x_q8_group_opt,
        x_q8_fast32_opt,
        scratch_q8_group,
        out_k,
        m,
        kv_dim,
        embd,
        0,
        st,
        "gemm(attn_k)",
    )?;
    dispatch_gemm(
        &qsa.attn_v,
        x_f32,
        x_q8_group_opt,
        x_q8_fast32_opt,
        scratch_q8_group,
        out_v,
        m,
        kv_dim,
        embd,
        0,
        st,
        "gemm(attn_v)",
    )
}

/// Dispatches DeltaNet 4-way input projections (`attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`):
/// single 4-way fused `qwen38_gemm_q8_multi_decode` on `Q8_0`!
#[cfg(abyss_rocm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_deltanet_in_proj(
    dn: &Qwen4DeltaNetTensors,
    x_f32: *const f32,
    x_q8_group_opt: Option<*const c_void>,
    x_q8_fast32_opt: Option<*const c_void>,
    scratch_q8_group: *mut c_void,
    out_qkv: *mut f32,
    out_gate: *mut f32,
    out_beta: *mut f32,
    out_alpha: *mut f32,
    m: i32,
    embd: i32,
    conv_dim: i32,
    val_dim: i32,
    v_heads: i32,
    st: Qwen4mStream,
) -> Result<(), String> {
    if dn.attn_qkv.dtype == GgmlType::Q8_0
        && dn.attn_gate.dtype == GgmlType::Q8_0
        && dn.ssm_beta.dtype == GgmlType::Q8_0
        && dn.ssm_alpha.dtype == GgmlType::Q8_0
    {
        if let Some(x_grp) = x_q8_group_opt {
            let w_ptrs = [
                dn.attn_qkv.dev_ptr,
                dn.attn_gate.dev_ptr,
                dn.ssm_beta.dev_ptr,
                dn.ssm_alpha.dev_ptr,
            ];
            let out_ptrs = [out_qkv, out_gate, out_beta, out_alpha];
            let n_rows = [conv_dim, val_dim, v_heads, v_heads];
            return hip_check(
                unsafe {
                    qwen38_gemm_q8_multi_decode(
                        4,
                        w_ptrs.as_ptr(),
                        out_ptrs.as_ptr(),
                        n_rows.as_ptr(),
                        x_grp,
                        m,
                        embd,
                        st,
                    )
                },
                "qwen38_gemm_q8_multi_decode(deltanet_4way)",
            );
        }
    }
    dispatch_gemm(
        &dn.attn_qkv,
        x_f32,
        x_q8_group_opt,
        x_q8_fast32_opt,
        scratch_q8_group,
        out_qkv,
        m,
        conv_dim,
        embd,
        0,
        st,
        "gemm(attn_qkv)",
    )?;
    dispatch_gemm(
        &dn.attn_gate,
        x_f32,
        x_q8_group_opt,
        x_q8_fast32_opt,
        scratch_q8_group,
        out_gate,
        m,
        val_dim,
        embd,
        0,
        st,
        "gemm(attn_gate)",
    )?;
    dispatch_gemm(
        &dn.ssm_beta,
        x_f32,
        x_q8_group_opt,
        x_q8_fast32_opt,
        scratch_q8_group,
        out_beta,
        m,
        v_heads,
        embd,
        0,
        st,
        "gemm(ssm_beta)",
    )?;
    dispatch_gemm(
        &dn.ssm_alpha,
        x_f32,
        x_q8_group_opt,
        x_q8_fast32_opt,
        scratch_q8_group,
        out_alpha,
        m,
        v_heads,
        embd,
        0,
        st,
        "gemm(ssm_alpha)",
    )
}

/// Scratch buffer bundle for MoE + Shared Expert dispatch (shared by `target.rs` and `mtp.rs`).
#[cfg(abyss_rocm)]
pub(crate) struct MoeScratch<'a> {
    pub expert_ids: *mut i32,
    pub expert_weights: *mut f32,
    pub unique_experts: *mut i32,
    pub offsets: *mut i32,
    pub pair_tokens: *mut i32,
    pub pair_slots: *mut i32,
    pub n_unique: *mut i32,
    pub router_ws: *mut c_void,
    pub moe_h_q8_group: *mut c_void,
    pub moe_h_f32: *mut f32,
    pub moe_h_q8_fast32: *mut c_void,
    pub moe_down_ws: *mut c_void,
    pub moe_down_ws_max_m: usize,
    pub shexp_h_q8_group: *mut c_void,
    pub shexp_gate_f32: *mut f32,
    pub shexp_up_f32: *mut f32,
    pub shexp_h_f32: *mut f32,
    pub shexp_h_q8_fast32: *mut c_void,
    pub shexp_out: *mut f32,
    // Static 1-expert CSR schedule for non-Q8_0/non-native shared expert (`BF16`/standard GGUF)
    pub shexp_unique: *const i32,
    pub shexp_offsets_m: *const i32,
    pub shexp_pair_tokens: *const i32,
    pub shexp_pair_slots: *const i32,
    pub shexp_n_unique: *const i32,
    pub scratch_q8_group: *mut c_void,
    pub _marker: std::marker::PhantomData<&'a ()>,
}

/// Dispatches Router (`BF16`) + Shared Expert + Routed MoE with fused `sigmoid(shexp_gate) * shexp_out`.
#[cfg(abyss_rocm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_moe_block(
    moe: &Qwen4MoeTensors,
    x_f32: *const f32,
    x_q8_group_opt: Option<*const c_void>,
    x_q8_fast32_opt: Option<*const c_void>,
    out_f32: *mut f32,
    sc: &MoeScratch<'_>,
    m: i32,
    embd: i32,
    n_experts: i32,
    top_k: i32,
    moe_ff: i32,
    shexp_ff: i32,
    st: Qwen4mStream,
) -> Result<(), String> {
    // 1. Router (BF16 fast path: coalesced uint4 GEMV / BF16 WMMA + zero-LDS Wave32 TopK!)
    if moe.ffn_gate_inp.dtype == GgmlType::BF16 && n_experts <= 256 && top_k <= 16 {
        hip_check(
            unsafe {
                qwen4m_moe_router_topk_bf16(
                    x_f32,
                    moe.ffn_gate_inp.dev_ptr,
                    sc.expert_ids,
                    sc.expert_weights,
                    sc.unique_experts,
                    sc.offsets,
                    sc.pair_tokens,
                    sc.pair_slots,
                    sc.n_unique,
                    sc.router_ws,
                    m,
                    embd,
                    n_experts,
                    top_k,
                    1,   // norm_topk_prob = true
                    1.0, // weights_scale = 1.0
                    st,
                )
            },
            "qwen4m_moe_router_topk_bf16",
        )?;
    } else {
        hip_check(
            unsafe {
                qwen4_moe_router_topk(
                    x_f32,
                    moe.ffn_gate_inp.dev_ptr,
                    moe.ffn_gate_inp.dtype_id(),
                    sc.expert_ids,
                    sc.expert_weights,
                    sc.unique_experts,
                    sc.offsets,
                    sc.pair_tokens,
                    sc.pair_slots,
                    sc.n_unique,
                    sc.router_ws,
                    m,
                    embd,
                    n_experts,
                    top_k,
                    1,   // norm_topk_prob = true
                    1.0, // weights_scale = 1.0
                    st,
                )
            },
            "qwen4_moe_router_topk",
        )?;
    }

    // Check if M == 1 Q8_0 routed down + Q8_0 shared-expert down can fuse into a single 9-expert launch!
    let fuse_m1_shexp_down = m == 1
        && shexp_ff == 512
        && moe_ff == 512
        && moe.ffn_gate_exps.dtype == GgmlType::Q8_0
        && moe.ffn_up_exps.dtype == GgmlType::Q8_0
        && moe.ffn_down_exps.dtype == GgmlType::Q8_0
        && moe.ffn_gate_shexp.dtype == GgmlType::Q8_0
        && moe.ffn_up_shexp.dtype == GgmlType::Q8_0
        && moe.ffn_down_shexp.dtype == GgmlType::Q8_0;

    // 2. Shared Expert -> `sc.shexp_out [M, embd]` (or `sc.shexp_h_q8_group` when fused at M==1!)
    if moe.ffn_gate_shexp.dtype == GgmlType::Q8_0
        && moe.ffn_up_shexp.dtype == GgmlType::Q8_0
        && moe.ffn_down_shexp.dtype == GgmlType::Q8_0
    {
        let x_grp = match x_q8_group_opt {
            Some(p) => p,
            None => {
                hip_check(
                    unsafe { qwen38_quantize_q8_1(x_f32, sc.scratch_q8_group, m, embd, st) },
                    "qwen38_quantize_q8_1(shexp)",
                )?;
                sc.scratch_q8_group as *const c_void
            }
        };
        if m <= 24 {
            hip_check(
                unsafe {
                    qwen38_ffn_gate_up_swiglu_q8_decode(
                        moe.ffn_gate_shexp.dev_ptr,
                        moe.ffn_up_shexp.dev_ptr,
                        x_grp,
                        sc.shexp_h_q8_group,
                        m,
                        shexp_ff,
                        embd,
                        st,
                    )
                },
                "qwen38_ffn_gate_up_swiglu_q8_decode(shexp)",
            )?;
            if !fuse_m1_shexp_down {
                let rc = unsafe {
                    if shexp_ff == 512 {
                        qwen4m_gemm_q8_k512_decode(
                            moe.ffn_down_shexp.dev_ptr,
                            sc.shexp_h_q8_group as *const c_void,
                            sc.shexp_out,
                            m,
                            embd,
                            shexp_ff,
                            0,
                            st,
                        )
                    } else {
                        qwen38_gemm_q8_decode(
                            moe.ffn_down_shexp.dev_ptr,
                            sc.shexp_h_q8_group as *const c_void,
                            sc.shexp_out,
                            m,
                            embd,
                            shexp_ff,
                            0,
                            st,
                        )
                    }
                };
                hip_check(rc, "gemm(shexp_down_q8_decode)")?;
            }
        } else {
            hip_check(
                unsafe {
                    qwen38_gemm_q8_prefill(
                        moe.ffn_gate_shexp.dev_ptr,
                        x_grp,
                        sc.shexp_gate_f32,
                        m,
                        shexp_ff,
                        embd,
                        0,
                        st,
                    )
                },
                "qwen38_gemm_q8_prefill(shexp_gate)",
            )?;
            hip_check(
                unsafe {
                    qwen38_gemm_q8_prefill(
                        moe.ffn_up_shexp.dev_ptr,
                        x_grp,
                        sc.shexp_up_f32,
                        m,
                        shexp_ff,
                        embd,
                        0,
                        st,
                    )
                },
                "qwen38_gemm_q8_prefill(shexp_up)",
            )?;
            hip_check(
                unsafe {
                    qwen38_swiglu_to_q8_1_prefill(
                        sc.shexp_gate_f32,
                        sc.shexp_up_f32,
                        sc.shexp_h_q8_group,
                        m,
                        shexp_ff,
                        st,
                    )
                },
                "qwen38_swiglu_to_q8_1_prefill(shexp)",
            )?;
            hip_check(
                unsafe {
                    qwen38_gemm_q8_prefill(
                        moe.ffn_down_shexp.dev_ptr,
                        sc.shexp_h_q8_group as *const c_void,
                        sc.shexp_out,
                        m,
                        embd,
                        shexp_ff,
                        0,
                        st,
                    )
                },
                "qwen38_gemm_q8_prefill(shexp_down)",
            )?;
        }
    } else if moe.ffn_gate_shexp.dtype.is_abyss_native()
        && moe.ffn_gate_shexp.dtype == moe.ffn_up_shexp.dtype
        && m <= MAX_VERIFY_M as i32
        && x_q8_fast32_opt.is_some()
    {
        let xq = x_q8_fast32_opt.unwrap();
        if moe.ffn_down_shexp.dtype.is_abyss_native() {
            hip_check(
                unsafe {
                    qwen4_native_shexp_gate_up_swiglu_q8_1(
                        moe.ffn_gate_shexp.dev_ptr,
                        moe.ffn_gate_shexp.dtype_id(),
                        moe.ffn_up_shexp.dev_ptr,
                        moe.ffn_up_shexp.dtype_id(),
                        xq,
                        sc.shexp_h_q8_fast32,
                        std::ptr::null_mut(),
                        m,
                        shexp_ff,
                        embd,
                        st,
                    )
                },
                "qwen4_native_shexp_gate_up_swiglu_q8_1",
            )?;
            hip_check(
                unsafe {
                    qwen4_native_gemm_q8_1(
                        moe.ffn_down_shexp.dev_ptr,
                        moe.ffn_down_shexp.dtype_id(),
                        sc.shexp_h_q8_fast32 as *const c_void,
                        sc.shexp_out,
                        m,
                        embd,
                        shexp_ff,
                        0,
                        st,
                    )
                },
                "qwen4_native_gemm_q8_1(shexp_down)",
            )?;
        } else {
            hip_check(
                unsafe {
                    qwen4_native_shexp_gate_up_swiglu_q8_1(
                        moe.ffn_gate_shexp.dev_ptr,
                        moe.ffn_gate_shexp.dtype_id(),
                        moe.ffn_up_shexp.dev_ptr,
                        moe.ffn_up_shexp.dtype_id(),
                        xq,
                        std::ptr::null_mut(),
                        sc.shexp_h_f32,
                        m,
                        shexp_ff,
                        embd,
                        st,
                    )
                },
                "qwen4_native_shexp_gate_up_swiglu_q8_1(f32)",
            )?;
            dispatch_gemm(
                &moe.ffn_down_shexp,
                sc.shexp_h_f32,
                None,
                None,
                sc.scratch_q8_group,
                sc.shexp_out,
                m,
                embd,
                shexp_ff,
                0,
                st,
                "gemm(shexp_down)",
            )?;
        }
    } else {
        // Universal fallback (BF16 parity / standard GGUF / native prefill): static 1-expert CSR
        if moe.ffn_gate_shexp.dtype.is_abyss_native()
            && moe.ffn_up_shexp.dtype.is_abyss_native()
        {
            hip_check(
                unsafe {
                    qwen4_native_moe_gate_up_swiglu(
                        moe.ffn_gate_shexp.dev_ptr,
                        moe.ffn_gate_shexp.dtype_id(),
                        moe.ffn_up_shexp.dev_ptr,
                        moe.ffn_up_shexp.dtype_id(),
                        x_f32,
                        sc.shexp_unique,
                        sc.shexp_offsets_m,
                        sc.shexp_pair_tokens,
                        sc.shexp_pair_slots,
                        sc.shexp_n_unique,
                        sc.shexp_h_f32,
                        m,
                        shexp_ff,
                        embd,
                        1,
                        1,
                        st,
                    )
                },
                "qwen4_native_moe_gate_up_swiglu(shexp)",
            )?;
        } else {
            hip_check(
                unsafe {
                    qwen4_moe_gate_up_swiglu(
                        moe.ffn_gate_shexp.dev_ptr,
                        moe.ffn_gate_shexp.dtype_id(),
                        moe.ffn_up_shexp.dev_ptr,
                        moe.ffn_up_shexp.dtype_id(),
                        x_f32,
                        sc.shexp_unique,
                        sc.shexp_offsets_m,
                        sc.shexp_pair_tokens,
                        sc.shexp_pair_slots,
                        sc.shexp_n_unique,
                        sc.shexp_h_f32,
                        m,
                        shexp_ff,
                        embd,
                        1,
                        1,
                        st,
                    )
                },
                "qwen4_moe_gate_up_swiglu(shexp)",
            )?;
        }
        dispatch_gemm(
            &moe.ffn_down_shexp,
            sc.shexp_h_f32,
            None,
            None,
            sc.scratch_q8_group,
            sc.shexp_out,
            m,
            embd,
            shexp_ff,
            0,
            st,
            "gemm(shexp_down)",
        )?;
    }

    // 3. Routed MoE + fused `sigmoid(shexp_gate . x) * shexp_out` -> `out_f32 [M, embd]`
    let down_ws = if (m as usize) <= sc.moe_down_ws_max_m {
        sc.moe_down_ws
    } else {
        std::ptr::null_mut()
    };

    if moe.ffn_gate_exps.dtype == GgmlType::Q8_0
        && moe.ffn_up_exps.dtype == GgmlType::Q8_0
        && moe.ffn_down_exps.dtype == GgmlType::Q8_0
    {
        let x_grp = match x_q8_group_opt {
            Some(p) => p,
            None => {
                hip_check(
                    unsafe { qwen38_quantize_q8_1(x_f32, sc.scratch_q8_group, m, embd, st) },
                    "qwen38_quantize_q8_1(moe)",
                )?;
                sc.scratch_q8_group as *const c_void
            }
        };
        if m <= 24 {
            // M == 1 runs single-launch fused deterministic path without CSR lookup overhead!
            let (u_ptr, o_ptr, pt_ptr, ps_ptr, nu_ptr, ws_ptr) = if m == 1 {
                (
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            } else {
                (
                    sc.unique_experts as *const i32,
                    sc.offsets as *const i32,
                    sc.pair_tokens as *const i32,
                    sc.pair_slots as *const i32,
                    sc.n_unique as *const i32,
                    down_ws,
                )
            };
            hip_check(
                unsafe {
                    qwen4m_moe_gate_up_swiglu_q8_0(
                        moe.ffn_gate_exps.dev_ptr,
                        moe.ffn_up_exps.dev_ptr,
                        x_grp,
                        u_ptr,
                        o_ptr,
                        pt_ptr,
                        ps_ptr,
                        nu_ptr,
                        sc.expert_ids as *const i32,
                        sc.moe_h_q8_group,
                        std::ptr::null_mut(),
                        m,
                        moe_ff,
                        embd,
                        n_experts,
                        top_k,
                        st,
                    )
                },
                "qwen4m_moe_gate_up_swiglu_q8_0",
            )?;
            if fuse_m1_shexp_down {
                return hip_check(
                    unsafe {
                        qwen4m_moe_down_shexp_m1_fused_q8_0(
                            moe.ffn_down_exps.dev_ptr,
                            sc.moe_h_q8_group as *const c_void,
                            sc.expert_weights as *const f32,
                            sc.expert_ids as *const i32,
                            x_f32,
                            moe.ffn_gate_inp_shexp.dev_ptr,
                            moe.ffn_gate_inp_shexp.dtype_id(),
                            moe.ffn_down_shexp.dev_ptr,
                            sc.shexp_h_q8_group as *const c_void,
                            out_f32,
                            0,
                            embd,
                            moe_ff,
                            n_experts,
                            top_k,
                            st,
                        )
                    },
                    "qwen4m_moe_down_shexp_m1_fused_q8_0",
                );
            }
            return hip_check(
                unsafe {
                    qwen4m_moe_down_accum_q8_0(
                        moe.ffn_down_exps.dev_ptr,
                        sc.moe_h_q8_group as *const c_void,
                        sc.expert_weights as *const f32,
                        u_ptr,
                        o_ptr,
                        pt_ptr,
                        ps_ptr,
                        nu_ptr,
                        sc.expert_ids as *const i32,
                        x_f32,
                        moe.ffn_gate_inp_shexp.dev_ptr,
                        moe.ffn_gate_inp_shexp.dtype_id(),
                        sc.shexp_out as *const f32,
                        out_f32,
                        ws_ptr,
                        0, // overwrite out_f32
                        m,
                        embd,
                        moe_ff,
                        n_experts,
                        top_k,
                        st,
                    )
                },
                "qwen4m_moe_down_accum_q8_0",
            );
        } else {
            // Prefill M > 24: INT8 WMMA grouped Q8_0 MoE!
            hip_check(
                unsafe {
                    qwen4m_moe_gate_up_swiglu_q8_0_prefill(
                        moe.ffn_gate_exps.dev_ptr,
                        moe.ffn_up_exps.dev_ptr,
                        x_grp,
                        sc.unique_experts as *const i32,
                        sc.offsets as *const i32,
                        sc.pair_tokens as *const i32,
                        sc.pair_slots as *const i32,
                        sc.n_unique as *const i32,
                        sc.moe_h_q8_group,
                        std::ptr::null_mut(),
                        m,
                        moe_ff,
                        embd,
                        n_experts,
                        top_k,
                        st,
                    )
                },
                "qwen4m_moe_gate_up_swiglu_q8_0_prefill",
            )?;
            return hip_check(
                unsafe {
                    qwen4m_moe_down_accum_q8_0_prefill(
                        moe.ffn_down_exps.dev_ptr,
                        sc.moe_h_q8_group as *const c_void,
                        sc.expert_weights as *const f32,
                        sc.unique_experts as *const i32,
                        sc.offsets as *const i32,
                        sc.pair_tokens as *const i32,
                        sc.pair_slots as *const i32,
                        sc.n_unique as *const i32,
                        x_f32,
                        moe.ffn_gate_inp_shexp.dev_ptr,
                        moe.ffn_gate_inp_shexp.dtype_id(),
                        sc.shexp_out as *const f32,
                        out_f32,
                        down_ws,
                        0,
                        m,
                        embd,
                        moe_ff,
                        n_experts,
                        top_k,
                        st,
                    )
                },
                "qwen4m_moe_down_accum_q8_0_prefill",
            );
        }
    }

    if moe.ffn_gate_exps.dtype.is_abyss_native()
        && moe.ffn_up_exps.dtype.is_abyss_native()
        && moe.ffn_down_exps.dtype.is_abyss_native()
    {
        let (x_any, x_is_q8) = if m <= MAX_VERIFY_M as i32 && x_q8_fast32_opt.is_some() {
            (x_q8_fast32_opt.unwrap(), 1)
        } else {
            (x_f32 as *const c_void, 0)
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
                    sc.unique_experts,
                    sc.offsets,
                    sc.pair_tokens,
                    sc.pair_slots,
                    sc.n_unique,
                    sc.moe_h_q8_fast32,
                    m,
                    moe_ff,
                    embd,
                    n_experts,
                    top_k,
                    st,
                )
            },
            "qwen4_native_moe_gate_up_swiglu_to_q8_1",
        )?;
        return hip_check(
            unsafe {
                qwen4_native_moe_down_accum_q8_1(
                    moe.ffn_down_exps.dev_ptr,
                    moe.ffn_down_exps.dtype_id(),
                    sc.moe_h_q8_fast32 as *const c_void,
                    sc.expert_weights,
                    sc.unique_experts,
                    sc.offsets,
                    sc.pair_tokens,
                    sc.pair_slots,
                    sc.n_unique,
                    x_f32,
                    moe.ffn_gate_inp_shexp.dev_ptr,
                    moe.ffn_gate_inp_shexp.dtype_id(),
                    sc.shexp_out,
                    out_f32,
                    down_ws,
                    m,
                    embd,
                    moe_ff,
                    n_experts,
                    top_k,
                    st,
                )
            },
            "qwen4_native_moe_down_accum_q8_1",
        );
    }

    // BF16 / F16 / F32 exact path (for exact PyTorch BF16 parity!)
    if matches!(
        moe.ffn_gate_exps.dtype,
        GgmlType::BF16 | GgmlType::F16 | GgmlType::F32
    ) {
        hip_check(
            unsafe {
                qwen4_moe_gate_up_swiglu(
                    moe.ffn_gate_exps.dev_ptr,
                    moe.ffn_gate_exps.dtype_id(),
                    moe.ffn_up_exps.dev_ptr,
                    moe.ffn_up_exps.dtype_id(),
                    x_f32,
                    sc.unique_experts,
                    sc.offsets,
                    sc.pair_tokens,
                    sc.pair_slots,
                    sc.n_unique,
                    sc.moe_h_f32,
                    m,
                    moe_ff,
                    embd,
                    n_experts,
                    top_k,
                    st,
                )
            },
            "qwen4_moe_gate_up_swiglu(float)",
        )?;
        return hip_check(
            unsafe {
                qwen4_moe_down_accum(
                    moe.ffn_down_exps.dev_ptr,
                    moe.ffn_down_exps.dtype_id(),
                    sc.moe_h_f32,
                    sc.expert_weights,
                    sc.unique_experts,
                    sc.offsets,
                    sc.pair_tokens,
                    sc.pair_slots,
                    sc.n_unique,
                    x_f32,
                    moe.ffn_gate_inp_shexp.dev_ptr,
                    moe.ffn_gate_inp_shexp.dtype_id(),
                    sc.shexp_out,
                    out_f32,
                    down_ws,
                    m,
                    embd,
                    moe_ff,
                    n_experts,
                    top_k,
                    st,
                )
            },
            "qwen4_moe_down_accum(float)",
        );
    }

    // Standard quantized GGUF MoE (Q4_K / Q5_K / IQ4_NL / etc.)
    hip_check(
        unsafe {
            qwen4_moe_gate_up_swiglu_to_q8_1(
                moe.ffn_gate_exps.dev_ptr,
                moe.ffn_gate_exps.dtype_id(),
                moe.ffn_up_exps.dev_ptr,
                moe.ffn_up_exps.dtype_id(),
                x_f32,
                sc.unique_experts,
                sc.offsets,
                sc.pair_tokens,
                sc.pair_slots,
                sc.n_unique,
                sc.moe_h_q8_fast32,
                m,
                moe_ff,
                embd,
                n_experts,
                top_k,
                st,
            )
        },
        "qwen4_moe_gate_up_swiglu_to_q8_1",
    )?;
    hip_check(
        unsafe {
            qwen4_moe_down_accum_q8_1(
                moe.ffn_down_exps.dev_ptr,
                moe.ffn_down_exps.dtype_id(),
                sc.moe_h_q8_fast32 as *const c_void,
                sc.expert_weights,
                sc.unique_experts,
                sc.offsets,
                sc.pair_tokens,
                sc.pair_slots,
                sc.n_unique,
                x_f32,
                moe.ffn_gate_inp_shexp.dev_ptr,
                moe.ffn_gate_inp_shexp.dtype_id(),
                sc.shexp_out,
                out_f32,
                down_ws,
                m,
                embd,
                moe_ff,
                n_experts,
                top_k,
                st,
            )
        },
        "qwen4_moe_down_accum_q8_1",
    )
}

/// Dispatches LM head (`Q8_0` flagship argmax / full-logits, Abyss-Native, or BF16/GGUF).
#[cfg(abyss_rocm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_lm_head(
    output_weight: &GpuTensor,
    x_f32: *const f32,
    x_q8_group_opt: Option<*const c_void>,
    scratch_q8_group: *mut c_void,
    out_logits_opt: *mut f32,
    out_argmax_ids_opt: *mut u32,
    out_argmax_vals_opt: *mut f32,
    lm_ws: *mut c_void,
    m: i32,
    vocab: i32,
    embd: i32,
    st: Qwen4mStream,
) -> Result<(), String> {
    if output_weight.dtype == GgmlType::Q8_0 {
        let x_grp = match x_q8_group_opt {
            Some(p) => p,
            None => {
                hip_check(
                    unsafe { qwen38_quantize_q8_1(x_f32, scratch_q8_group, m, embd, st) },
                    "qwen38_quantize_q8_1(lm_head)",
                )?;
                scratch_q8_group as *const c_void
            }
        };
        if out_logits_opt.is_null() && !out_argmax_ids_opt.is_null() {
            // Greedy peak-BW path: 221.5 GB/s, ZERO logits DRAM write!
            return hip_check(
                unsafe {
                    qwen38_lm_head_argmax_q8(
                        output_weight.dev_ptr,
                        x_grp,
                        out_argmax_ids_opt,
                        std::ptr::null_mut(),
                        lm_ws,
                        m,
                        vocab,
                        embd,
                        st,
                    )
                },
                "qwen38_lm_head_argmax_q8",
            );
        }
        // Full logits path: 219 GB/s persistent sudot4 / WMMA!
        hip_check(
            unsafe {
                qwen4m_lm_head_logits_q8_0(
                    output_weight.dev_ptr,
                    x_grp,
                    out_logits_opt,
                    m,
                    vocab,
                    embd,
                    st,
                )
            },
            "qwen4m_lm_head_logits_q8_0",
        )?;
        if !out_argmax_ids_opt.is_null() {
            hip_check(
                unsafe {
                    qwen4m_argmax_token(
                        out_logits_opt as *const f32,
                        out_argmax_ids_opt,
                        out_argmax_vals_opt,
                        m,
                        vocab,
                        st,
                    )
                },
                "qwen4m_argmax_token",
            )?;
        }
        return Ok(());
    }

    if output_weight.dtype.is_abyss_native() {
        return hip_check(
            unsafe {
                qwen4_native_lm_head_logits(
                    output_weight.dev_ptr,
                    output_weight.dtype_id(),
                    x_f32,
                    out_logits_opt,
                    out_argmax_ids_opt,
                    out_argmax_vals_opt,
                    lm_ws,
                    m,
                    vocab,
                    embd,
                    st,
                )
            },
            "qwen4_native_lm_head_logits",
        );
    }

    hip_check(
        unsafe {
            qwen4_lm_head_logits(
                output_weight.dev_ptr,
                output_weight.dtype_id(),
                x_f32,
                out_logits_opt,
                out_argmax_ids_opt,
                out_argmax_vals_opt,
                lm_ws,
                m,
                vocab,
                embd,
                st,
            )
        },
        "qwen4_lm_head_logits",
    )
}

// ============================================================================
// ROCm Qwen4TargetExecutor
// ============================================================================

#[cfg(abyss_rocm)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DecodeGraphKey {
    need_logits: bool,
    use_sparse: bool,
    fixed_n_splits: i32,
    gpu_ple: bool,
    dn_buf_idx: usize,
    capture_draft: bool,
}

#[cfg(abyss_rocm)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VerifyGraphKey {
    m: usize,
    need_logits: bool,
    use_sparse: bool,
    fixed_n_splits: i32,
    gpu_ple: bool,
    dn_buf_idx: usize,
    capture_draft: bool,
}

#[cfg(abyss_rocm)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CommitGraphKey {
    l: usize,
    dn_buf_idx: usize,
    gpu_ple: bool,
    skip_dn_state: bool,
}

#[cfg(abyss_rocm)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BatchedGraphKey {
    batch_size: usize,
    need_top256: bool,
    use_sparse: bool,
    fixed_n_splits: i32,
    gpu_ple: bool,
}

#[cfg(abyss_rocm)]
pub struct Qwen4TargetExecutor {
    // CRITICAL DROP ORDER: destroy captured HIP Graph execs BEFORE freeing any DeviceBuf!
    decode_graphs: HashMap<DecodeGraphKey, HipGraphExec>,
    verify_graphs: HashMap<VerifyGraphKey, HipGraphExec>,
    commit_graphs: HashMap<CommitGraphKey, HipGraphExec>,
    batched_graphs: HashMap<BatchedGraphKey, HipGraphExec>,

    pub ctx_size: usize,
    pub max_kv_slots: usize,
    pub max_idx_blocks: usize,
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
    pub kv_layer_stride_bytes: usize,
    pub idx_layer_stride_bytes: usize,
    pub dn_state_is_f16: bool,
    pub dn_state_layer_bytes: usize,
    pub n_past: usize,
    pub prefill_cap: usize,
    pub graphs_enabled: bool,

    // Multi-slot recurrent pool strides
    dn_state_slot_stride_bytes: usize,
    dn_conv_slot_stride_floats: usize,
    ple_conv_slot_stride_floats: usize,
    qsa_idx_tail_slot_stride_floats: usize,

    // Cached spec geometry
    pub embd: usize,
    pub hc_count: usize,
    pub hc_dim: usize,
    pub hc_low_rank: usize,
    pub n_layers: usize,
    pub n_dn_layers: usize,
    pub n_qsa_layers: usize,
    pub dn_conv_dim: usize,
    pub dn_val_dim: usize,
    pub dn_v_heads: usize,
    pub qsa_q_dim: usize,
    pub qsa_q_full_dim: usize,
    pub qsa_kv_dim: usize,
    pub idx_q_dim: usize,
    pub idx_head_dim: usize,
    pub idx_top_k_blocks: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub moe_ff: usize,
    pub shexp_ff: usize,
    pub vocab: usize,
    pub eps: f32,
    pub has_ple: bool,
    pub ple_total_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_conv_dilation: usize,
    pub ple_conv_hist_len: usize,
    pub ple_eos_token_id: u32,
    pub gpu_token_embd: bool,
    pub gpu_ple: bool,

    // TurboQuant4 GPU parameter table (`[66094]` f32 when active, 0-sized otherwise)
    d_tq_params: DeviceBuf<f32>,

    // GPU PLE hash tables (constant `[3]`, `[16]`, `[16]` i64) + rolling history `[max_slots, 2]` u32
    d_ple_multipliers: DeviceBuf<i64>,
    d_ple_vocab_sizes: DeviceBuf<i64>,
    d_ple_offsets: DeviceBuf<i64>,
    d_ple_hist: DeviceBuf<u32>,
    ple_prev_tokens_pool: Vec<[u32; 2]>,

    // Double-buffered pinned H2D staging (zero overwrite race across consecutive chunks/steps!)
    pinned_tokens: [PinnedBuf<u32>; 2],
    pinned_embd: [PinnedBuf<f32>; 2],
    pinned_ple: [PinnedBuf<f32>; 2],
    pinned_step_pos: [PinnedBuf<i32>; 2],
    d_step_tokens: DeviceBuf<u32>,
    d_step_pos: DeviceBuf<i32>,
    ev_h2d: [HipEvent; 2],
    h2d_recorded: [bool; 2],
    h2d_slot: usize,

    // Pinned D2H buffers for argmax / logits
    pinned_argmax_id: PinnedBuf<u32>,
    pinned_argmax_val: PinnedBuf<f32>,
    pinned_logits: PinnedBuf<f32>,

    // Persistent QSA KV & Pooled Indexer caches (`n_qsa_layers`)
    qsa_k_cache: DeviceBuf<u8>,
    qsa_v_cache: DeviceBuf<u8>,
    qsa_idx_k_cache: DeviceBuf<u8>,
    qsa_idx_tail: DeviceBuf<f32>,

    // Persistent Recurrent State (`max_slots` x 30L DeltaNet + Layer-1 PLE)
    // Plus ping-pong `dn_states_alt` for 0.00 ms zero-copy DeltaNet verify commit on slot 0!
    dn_states: DeviceBuf<u8>,
    dn_states_alt: DeviceBuf<u8>,
    dn_active_buf: usize,
    dn_conv_hist: DeviceBuf<f32>,
    ple_conv_hist: DeviceBuf<f32>,

    // Paged & Batched B<=8 metadata buffers
    pinned_batch_tokens: PinnedBuf<u32>,
    pinned_batch_pos: PinnedBuf<i32>,
    pinned_batch_slot_ids: PinnedBuf<i32>,
    pinned_batch_block_tables: PinnedBuf<i32>,
    d_batch_tokens: DeviceBuf<u32>,
    d_batch_pos: DeviceBuf<i32>,
    d_batch_slot_ids: DeviceBuf<i32>,
    d_batch_block_tables: DeviceBuf<i32>,
    d_single_block_table: DeviceBuf<i32>,

    // HIP-Graph-safe GPU Top-256 sampler buffers (B = 1..8)
    pinned_sample_params: PinnedBuf<f32>,
    pinned_sample_out: PinnedBuf<u32>,
    d_sample_params: DeviceBuf<f32>,
    d_sample_part_max: DeviceBuf<f32>,
    d_sample_part_argmax: DeviceBuf<u32>,
    d_sample_out: DeviceBuf<u32>,

    // Rollback-safe verify staging buffers (for `M = 1..=MAX_VERIFY_M` linear MTP commit)
    d_verify_tokens: DeviceBuf<u32>,
    d_dn_qkv_verify: DeviceBuf<f32>,
    d_dn_conv_out_verify: DeviceBuf<f32>,
    d_dn_alpha_verify: DeviceBuf<f32>,
    d_dn_beta_verify: DeviceBuf<f32>,
    d_ple_norm_verify: DeviceBuf<f32>,
    d_qsa_idx_raw_verify: DeviceBuf<f32>,
    d_dn_ssm_dt_ptrs: DeviceBuf<usize>,
    d_dn_ssm_a_ptrs: DeviceBuf<usize>,
    verify_last_base_pos: usize,
    verify_last_m: usize,

    // Shared layer activation & scratch buffers (sized for `prefill_cap`)
    d_embd_in: DeviceBuf<f32>,
    d_ple_emb: DeviceBuf<f32>,
    d_res_hc: DeviceBuf<f32>, // [prefill_cap, hc_dim] — persists pre-output_hc for MTP!
    d_mixed: DeviceBuf<f32>,  // [prefill_cap, embd]
    d_inject_w: [DeviceBuf<f32>; 2], // ping-pong [prefill_cap, hc_count] for fused HC combine+mix!
    d_block_out: DeviceBuf<f32>, // [prefill_cap, embd]
    d_x_q8_group: DeviceBuf<u8>,
    d_x_q8_fast32: DeviceBuf<u8>,
    d_hc_ws: DeviceBuf<u8>,
    d_ple_ws: DeviceBuf<u8>,

    // DeltaNet scratch
    d_dn_qkv: DeviceBuf<f32>,
    d_dn_conv_out: DeviceBuf<f32>,
    d_dn_gate: DeviceBuf<f32>,
    d_dn_alpha: DeviceBuf<f32>,
    d_dn_beta: DeviceBuf<f32>,
    d_dn_core_out: DeviceBuf<f32>,

    // QSA scratch
    d_qsa_q_full: DeviceBuf<f32>,
    d_qsa_k: DeviceBuf<f32>,
    d_qsa_v: DeviceBuf<f32>,
    d_qsa_q_rot: DeviceBuf<f32>,
    d_qsa_q_proj: DeviceBuf<f32>, // TurboQuant4 S @ R(Q_rope)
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
    // Static 1-expert CSR for non-Q8_0 shared expert
    d_shexp_unique: DeviceBuf<i32>,
    d_shexp_offsets_table: DeviceBuf<i32>, // [prefill_cap + 1, 2] -> [0, m] at row m!
    d_shexp_pair_tokens: DeviceBuf<i32>,
    d_shexp_pair_slots: DeviceBuf<i32>,
    d_shexp_n_unique: DeviceBuf<i32>,

    // LM Head buffers
    d_logits: DeviceBuf<f32>,
    d_argmax_ids: DeviceBuf<u32>,
    d_argmax_vals: DeviceBuf<f32>,
    d_lm_ws: DeviceBuf<u8>,
    logits_cap_m: usize,

    // DFlash2 POST-layer 4-stream HC mean feature capture (`[prefill_cap, 5 * 2048]` FP32)
    d_draft_feats: Option<DeviceBuf<f32>>,
    draft_capture_layers: [i32; QWEN4M_DFLASH_TARGET_TAPS],
    draft_capture_count: usize,
    draft_capture_enabled: bool,
}

#[cfg(abyss_rocm)]
impl Qwen4TargetExecutor {
    pub fn new(
        weights: &Qwen4Weights,
        ctx_size: usize,
        kv_type: KvCacheType,
        dn_state_is_f16: bool,
        paged_pool_pages: Option<(usize, usize)>, // Some((num_kv_pages, max_slots))
        stream: &HipStream,
    ) -> Result<Self, String> {
        let spec = &weights.spec;
        let (kv_code, idx_kv_code) = kv_codes_for(kv_type)?;
        let kv_slot_bytes = kv_slot_bytes_for(kv_type);
        let idx_block_bytes = unsafe { qwen4m_qsa_idx_block_bytes(idx_kv_code) };
        let dn_state_layer_bytes =
            unsafe { qwen4m_deltanet_state_bytes(if dn_state_is_f16 { 1 } else { 0 }) };

        let (is_paged_pool, num_kv_pages, max_slots, max_kv_slots, max_idx_blocks, max_pages_per_seq) =
            if let Some((n_pages, slots)) = paged_pool_pages {
                let slots = slots.clamp(1, MAX_BATCH_SEQS);
                let max_p_seq = ctx_size.div_ceil(KV_PAGE_SIZE).max(1);
                (
                    true,
                    n_pages,
                    slots,
                    n_pages * KV_PAGE_SIZE,
                    n_pages * (KV_PAGE_SIZE / 4),
                    max_p_seq,
                )
            } else {
                let slots = ctx_size.max(64);
                (false, 0, 1, slots, slots.div_ceil(4).max(1), 1)
            };

        let max_seq_idx_blocks = ctx_size.div_ceil(4).max(1);
        let kv_layer_stride_bytes = align_up_256(max_kv_slots * kv_slot_bytes);
        let idx_layer_stride_bytes = align_up_256(max_idx_blocks * idx_block_bytes);

        let default_prefill_chunk = if !is_paged_pool && ctx_size <= 32768 {
            2048
        } else {
            1024
        };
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
        let n_layers = spec.n_layers;
        let n_dn_layers = spec.n_deltanet_layers();
        let n_qsa_layers = spec.n_qsa_layers();
        let dn_conv_dim = spec.dn_conv_dim();
        let dn_val_dim = spec.dn_val_dim;
        let dn_v_heads = spec.dn_v_heads;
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
        let has_ple = spec.has_ple();
        let ple_total_dim = if has_ple { spec.ple_total_dim() } else { embd };
        let ple_conv_kernel = spec.ple_conv_kernel;
        let ple_conv_dilation = spec.ple_conv_dilation;
        let ple_conv_hist_len = if has_ple { spec.ple_conv_hist_len() } else { 0 };
        let ple_eos_token_id = spec.ple_eos_token_id;
        let gpu_token_embd = weights.token_embd_gpu.is_some();
        let gpu_ple = has_ple && weights.ple_gpu.is_some();

        let dn_state_slot_stride_bytes = n_dn_layers * dn_state_layer_bytes;
        let dn_conv_slot_stride_floats = n_dn_layers * 3 * dn_conv_dim;
        let ple_conv_slot_stride_floats = ple_conv_hist_len * hc_dim;
        let qsa_idx_tail_slot_stride_floats = n_qsa_layers * 3 * idx_head_dim;

        // TurboQuant4 table
        let d_tq_params = if kv_type == KvCacheType::TurboQuant4 {
            let params = crate::turboquant::parameters();
            let mut buf = DeviceBuf::<f32>::alloc(params.len())?;
            copy_h2d_sync(&mut buf, params, stream)?;
            buf
        } else {
            DeviceBuf::<f32>::alloc(1)?
        };

        // GPU PLE hash tables + rolling history initialized to [eos, eos]
        let mut d_ple_multipliers = DeviceBuf::<i64>::alloc(spec.ple_ngram_size.max(3))?;
        let mut d_ple_vocab_sizes = DeviceBuf::<i64>::alloc(spec.ple_n_heads().max(16))?;
        let mut d_ple_offsets = DeviceBuf::<i64>::alloc(spec.ple_n_heads().max(16))?;
        if has_ple {
            let mult: Vec<i64> = spec
                .ple_layer_multipliers
                .iter()
                .map(|&v| v as i64)
                .collect();
            let vsz: Vec<i64> = spec
                .ple_head_vocab_sizes
                .iter()
                .map(|&v| v as i64)
                .collect();
            let off: Vec<i64> = spec.ple_head_offsets.iter().map(|&v| v as i64).collect();
            copy_h2d_sync(&mut d_ple_multipliers, &mult, stream)?;
            copy_h2d_sync(&mut d_ple_vocab_sizes, &vsz, stream)?;
            copy_h2d_sync(&mut d_ple_offsets, &off, stream)?;
        }
        let mut d_ple_hist = DeviceBuf::<u32>::alloc(max_slots * 2)?;
        let init_hist = vec![ple_eos_token_id; max_slots * 2];
        copy_h2d_sync(&mut d_ple_hist, &init_hist, stream)?;
        let ple_prev_tokens_pool = vec![[ple_eos_token_id; 2]; max_slots];

        // Double-buffered pinned staging
        let pinned_tokens = [
            PinnedBuf::<u32>::alloc(prefill_cap)?,
            PinnedBuf::<u32>::alloc(prefill_cap)?,
        ];
        let pinned_embd = [
            PinnedBuf::<f32>::alloc(prefill_cap * embd)?,
            PinnedBuf::<f32>::alloc(prefill_cap * embd)?,
        ];
        let pinned_ple = [
            PinnedBuf::<f32>::alloc(prefill_cap * ple_total_dim)?,
            PinnedBuf::<f32>::alloc(prefill_cap * ple_total_dim)?,
        ];
        let pinned_step_pos = [PinnedBuf::<i32>::alloc(1)?, PinnedBuf::<i32>::alloc(1)?];
        let d_step_tokens = DeviceBuf::<u32>::alloc(prefill_cap)?;
        let d_step_pos = DeviceBuf::<i32>::alloc(1)?;
        let ev_h2d = [HipEvent::new()?, HipEvent::new()?];

        let logits_cap_m = MAX_VERIFY_M.max(MAX_BATCH_SEQS);
        let pinned_argmax_id = PinnedBuf::<u32>::alloc(logits_cap_m)?;
        let pinned_argmax_val = PinnedBuf::<f32>::alloc(logits_cap_m)?;
        let pinned_logits = PinnedBuf::<f32>::alloc(logits_cap_m * vocab)?;

        // Persistent KV & Indexer caches
        let qsa_k_cache = DeviceBuf::<u8>::alloc((n_qsa_layers * kv_layer_stride_bytes).max(256))?;
        let qsa_v_cache = DeviceBuf::<u8>::alloc((n_qsa_layers * kv_layer_stride_bytes).max(256))?;
        let qsa_idx_k_cache =
            DeviceBuf::<u8>::alloc((n_qsa_layers * idx_layer_stride_bytes).max(256))?;
        let qsa_idx_tail =
            DeviceBuf::<f32>::alloc((max_slots * qsa_idx_tail_slot_stride_floats).max(1))?;
        qsa_idx_tail.zero_async(stream)?;

        // Persistent recurrent state pools (zeroed!) + ping-pong slot-0 DeltaNet buffer
        let dn_states =
            DeviceBuf::<u8>::alloc((max_slots * dn_state_slot_stride_bytes).max(256))?;
        dn_states.zero_async(stream)?;
        let dn_states_alt = if !is_paged_pool && dn_state_slot_stride_bytes > 0 {
            let buf = DeviceBuf::<u8>::alloc(dn_state_slot_stride_bytes)?;
            buf.zero_async(stream)?;
            buf
        } else {
            DeviceBuf::<u8>::alloc(1)?
        };
        let dn_conv_hist =
            DeviceBuf::<f32>::alloc((max_slots * dn_conv_slot_stride_floats).max(1))?;
        dn_conv_hist.zero_async(stream)?;
        let ple_conv_hist =
            DeviceBuf::<f32>::alloc((max_slots * ple_conv_slot_stride_floats).max(1))?;
        ple_conv_hist.zero_async(stream)?;

        // Paged & Batched metadata
        let bt_elems = MAX_BATCH_SEQS * max_pages_per_seq;
        let pinned_batch_tokens = PinnedBuf::<u32>::alloc(MAX_BATCH_SEQS)?;
        let pinned_batch_pos = PinnedBuf::<i32>::alloc(MAX_BATCH_SEQS)?;
        let pinned_batch_slot_ids = PinnedBuf::<i32>::alloc(MAX_BATCH_SEQS)?;
        let pinned_batch_block_tables = PinnedBuf::<i32>::alloc(bt_elems.max(1))?;
        let d_batch_tokens = DeviceBuf::<u32>::alloc(MAX_BATCH_SEQS)?;
        let d_batch_pos = DeviceBuf::<i32>::alloc(MAX_BATCH_SEQS)?;
        let d_batch_slot_ids = DeviceBuf::<i32>::alloc(MAX_BATCH_SEQS)?;
        let d_batch_block_tables = DeviceBuf::<i32>::alloc(bt_elems.max(1))?;
        let d_single_block_table = DeviceBuf::<i32>::alloc(max_pages_per_seq.max(1))?;

        // GPU Top-256 sampler buffers
        let pinned_sample_params = PinnedBuf::<f32>::alloc(MAX_BATCH_SEQS * 2)?;
        let pinned_sample_out =
            PinnedBuf::<u32>::alloc(MAX_BATCH_SEQS * QWEN4_SAMPLE_TOP256_ROW_WORDS)?;
        let d_sample_params = DeviceBuf::<f32>::alloc(MAX_BATCH_SEQS * 2)?;
        let d_sample_part_max = DeviceBuf::<f32>::alloc(MAX_BATCH_SEQS * QWEN4_SAMPLE_TOP256_SPLITS)?;
        let d_sample_part_argmax =
            DeviceBuf::<u32>::alloc(MAX_BATCH_SEQS * QWEN4_SAMPLE_TOP256_SPLITS)?;
        let d_sample_out =
            DeviceBuf::<u32>::alloc(MAX_BATCH_SEQS * QWEN4_SAMPLE_TOP256_ROW_WORDS)?;

        // Rollback-safe verify staging buffers (for M <= MAX_VERIFY_M linear MTP verify/commit)
        let d_verify_tokens = DeviceBuf::<u32>::alloc(MAX_VERIFY_M)?;
        let d_dn_qkv_verify =
            DeviceBuf::<f32>::alloc((n_dn_layers * MAX_VERIFY_M * dn_conv_dim).max(1))?;
        let d_dn_conv_out_verify =
            DeviceBuf::<f32>::alloc((n_dn_layers * MAX_VERIFY_M * dn_conv_dim).max(1))?;
        let d_dn_alpha_verify =
            DeviceBuf::<f32>::alloc((n_dn_layers * MAX_VERIFY_M * dn_v_heads).max(1))?;
        let d_dn_beta_verify =
            DeviceBuf::<f32>::alloc((n_dn_layers * MAX_VERIFY_M * dn_v_heads).max(1))?;
        let d_ple_norm_verify = DeviceBuf::<f32>::alloc((MAX_VERIFY_M * hc_dim).max(1))?;
        let d_qsa_idx_raw_verify =
            DeviceBuf::<f32>::alloc((n_qsa_layers * MAX_VERIFY_M * idx_head_dim).max(1))?;

        let mut dn_dt_ptrs_host = Vec::with_capacity(n_dn_layers);
        let mut dn_a_ptrs_host = Vec::with_capacity(n_dn_layers);
        for l in &weights.layers {
            if let Qwen4AttnKind::DeltaNet(dn) = &l.attn {
                dn_dt_ptrs_host.push(dn.ssm_dt_bias.dev_ptr as usize);
                dn_a_ptrs_host.push(dn.ssm_a.dev_ptr as usize);
            }
        }
        let mut d_dn_ssm_dt_ptrs = DeviceBuf::<usize>::alloc(n_dn_layers.max(1))?;
        let mut d_dn_ssm_a_ptrs = DeviceBuf::<usize>::alloc(n_dn_layers.max(1))?;
        if !dn_dt_ptrs_host.is_empty() {
            copy_h2d_sync(&mut d_dn_ssm_dt_ptrs, &dn_dt_ptrs_host, stream)?;
            copy_h2d_sync(&mut d_dn_ssm_a_ptrs, &dn_a_ptrs_host, stream)?;
        }

        // Layer activations & workspaces
        let max_k = embd.max(dn_val_dim).max(qsa_q_dim);
        let q8_grp_row = unsafe { qwen4m_q8_group_row_bytes(max_k as i32) };
        let q8_f32_row = unsafe { qwen4_q8_1_row_bytes(max_k as i32) };
        let hc_ws_bytes = unsafe {
            qwen4m_hc_mix_workspace_bytes(
                prefill_cap as i32,
                hc_count as i32,
                embd as i32,
                hc_low_rank as i32,
            )
        };
        let ple_ws_bytes = unsafe {
            qwen4m_ple_workspace_bytes(prefill_cap as i32, hc_count as i32, embd as i32)
        };
        let qsa_idx_ws_bytes = unsafe {
            qwen4m_qsa_indexer_workspace_bytes(prefill_cap as i32, max_seq_idx_blocks as i32)
        };
        let qsa_attn_ws_bytes = unsafe {
            qwen4m_qsa_attn_workspace_bytes(prefill_cap as i32)
                .max(qwen4m_turbo4_attn_workspace_bytes(prefill_cap as i32))
        };

        let d_embd_in = DeviceBuf::<f32>::alloc(prefill_cap * embd)?;
        let d_ple_emb = DeviceBuf::<f32>::alloc(prefill_cap * ple_total_dim)?;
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
        let d_ple_ws = DeviceBuf::<u8>::alloc(ple_ws_bytes.max(256))?;

        // DeltaNet scratch
        let d_dn_qkv = DeviceBuf::<f32>::alloc(prefill_cap * dn_conv_dim)?;
        let d_dn_conv_out = DeviceBuf::<f32>::alloc(prefill_cap * dn_conv_dim)?;
        let d_dn_gate = DeviceBuf::<f32>::alloc(prefill_cap * dn_val_dim)?;
        let d_dn_alpha = DeviceBuf::<f32>::alloc(prefill_cap * dn_v_heads)?;
        let d_dn_beta = DeviceBuf::<f32>::alloc(prefill_cap * dn_v_heads)?;
        let d_dn_core_out = DeviceBuf::<f32>::alloc(prefill_cap * dn_val_dim)?;

        // QSA scratch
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

        // MoE + Shared Expert scratch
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
        // Full deterministic zero-atomic MoE reduction workspace across all prefill chunks!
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
        let d_shexp_gate_f32 = DeviceBuf::<f32>::alloc(prefill_cap.max(32) * shexp_ff)?;
        let d_shexp_up_f32 = DeviceBuf::<f32>::alloc(prefill_cap.max(32) * shexp_ff)?;
        let d_shexp_h_f32 = DeviceBuf::<f32>::alloc(prefill_cap * shexp_ff)?;
        let d_shexp_h_q8_fast32 = DeviceBuf::<u8>::alloc(shexp_f32_q8_bytes.max(256))?;
        let d_shexp_out = DeviceBuf::<f32>::alloc(prefill_cap * embd)?;

        // Static 1-expert CSR for non-Q8_0 shared expert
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

        // LM head buffers
        let lm_ws_bytes = unsafe {
            qwen38_lm_head_argmax_workspace_bytes(logits_cap_m as i32, vocab as i32)
                .max(qwen4_lm_head_workspace_bytes(logits_cap_m as i32, vocab as i32))
                .max(qwen4_native_lm_head_workspace_bytes(
                    logits_cap_m as i32,
                    vocab as i32,
                ))
        };
        let d_logits = DeviceBuf::<f32>::alloc(logits_cap_m * vocab)?;
        let d_argmax_ids = DeviceBuf::<u32>::alloc(logits_cap_m)?;
        let d_argmax_vals = DeviceBuf::<f32>::alloc(logits_cap_m)?;
        let d_lm_ws = DeviceBuf::<u8>::alloc(lm_ws_bytes.max(256))?;

        stream.sync()?;

        Ok(Self {
            decode_graphs: HashMap::new(),
            verify_graphs: HashMap::new(),
            commit_graphs: HashMap::new(),
            batched_graphs: HashMap::new(),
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
            kv_layer_stride_bytes,
            idx_layer_stride_bytes,
            dn_state_is_f16,
            dn_state_layer_bytes,
            n_past: 0,
            prefill_cap,
            graphs_enabled,
            dn_state_slot_stride_bytes,
            dn_conv_slot_stride_floats,
            ple_conv_slot_stride_floats,
            qsa_idx_tail_slot_stride_floats,
            embd,
            hc_count,
            hc_dim,
            hc_low_rank,
            n_layers,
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
            eps: spec.rms_norm_eps,
            has_ple,
            ple_total_dim,
            ple_conv_kernel,
            ple_conv_dilation,
            ple_conv_hist_len,
            ple_eos_token_id,
            gpu_token_embd,
            gpu_ple,
            d_tq_params,
            d_ple_multipliers,
            d_ple_vocab_sizes,
            d_ple_offsets,
            d_ple_hist,
            ple_prev_tokens_pool,
            pinned_tokens,
            pinned_embd,
            pinned_ple,
            pinned_step_pos,
            d_step_tokens,
            d_step_pos,
            ev_h2d,
            h2d_recorded: [false, false],
            h2d_slot: 0,
            pinned_argmax_id,
            pinned_argmax_val,
            pinned_logits,
            qsa_k_cache,
            qsa_v_cache,
            qsa_idx_k_cache,
            qsa_idx_tail,
            dn_states,
            dn_states_alt,
            dn_active_buf: 0,
            dn_conv_hist,
            ple_conv_hist,
            pinned_batch_tokens,
            pinned_batch_pos,
            pinned_batch_slot_ids,
            pinned_batch_block_tables,
            d_batch_tokens,
            d_batch_pos,
            d_batch_slot_ids,
            d_batch_block_tables,
            d_single_block_table,
            pinned_sample_params,
            pinned_sample_out,
            d_sample_params,
            d_sample_part_max,
            d_sample_part_argmax,
            d_sample_out,
            d_verify_tokens,
            d_dn_qkv_verify,
            d_dn_conv_out_verify,
            d_dn_alpha_verify,
            d_dn_beta_verify,
            d_ple_norm_verify,
            d_qsa_idx_raw_verify,
            d_dn_ssm_dt_ptrs,
            d_dn_ssm_a_ptrs,
            verify_last_base_pos: 0,
            verify_last_m: 0,
            d_embd_in,
            d_ple_emb,
            d_res_hc,
            d_mixed,
            d_inject_w,
            d_block_out,
            d_x_q8_group,
            d_x_q8_fast32,
            d_hc_ws,
            d_ple_ws,
            d_dn_qkv,
            d_dn_conv_out,
            d_dn_gate,
            d_dn_alpha,
            d_dn_beta,
            d_dn_core_out,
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
            d_logits,
            d_argmax_ids,
            d_argmax_vals,
            d_lm_ws,
            logits_cap_m,
            d_draft_feats: None,
            draft_capture_layers: [-1; QWEN4M_DFLASH_TARGET_TAPS],
            draft_capture_count: 0,
            draft_capture_enabled: false,
        })
    }

    /// Enables GPU feature capture (`[prefill_cap, n_taps * 2048]` FP32, 4-stream HC mean)
    /// for the specified 0-based POST-layer indices (e.g. `[19, 23, 27, 31, 35]`).
    pub fn enable_draft_feature_capture(&mut self, capture_layers: &[usize]) -> Result<(), String> {
        if capture_layers.is_empty() || capture_layers.len() > QWEN4M_DFLASH_TARGET_TAPS {
            return Err(format!(
                "enable_draft_feature_capture: expected 1..={} capture layers, got {}",
                QWEN4M_DFLASH_TARGET_TAPS,
                capture_layers.len()
            ));
        }
        let mut slots = [-1i32; QWEN4M_DFLASH_TARGET_TAPS];
        for (i, &l) in capture_layers.iter().enumerate() {
            if l >= self.n_layers {
                return Err(format!(
                    "enable_draft_feature_capture: layer {} >= n_layers {}",
                    l, self.n_layers
                ));
            }
            slots[i] = l as i32;
        }
        let needed_elems = self.prefill_cap * capture_layers.len() * self.embd;
        let need_alloc = match self.d_draft_feats {
            Some(ref b) => b.len() < needed_elems,
            None => true,
        };
        if need_alloc {
            self.d_draft_feats = Some(DeviceBuf::<f32>::alloc(needed_elems)?);
        }
        self.draft_capture_layers = slots;
        self.draft_capture_count = capture_layers.len();
        self.draft_capture_enabled = true;
        self.invalidate_graphs();
        Ok(())
    }

    /// Toggles whether subsequent target forward passes populate `d_draft_feats`.
    #[inline]
    pub fn set_draft_capture_enabled(&mut self, enabled: bool) {
        self.draft_capture_enabled = enabled && self.d_draft_feats.is_some();
    }

    #[inline]
    pub fn draft_capture_active(&self) -> bool {
        self.draft_capture_enabled
            && self.d_draft_feats.is_some()
            && self.draft_capture_count > 0
    }

    /// GPU pointer to `[M, n_taps * embd]` captured DFlash2 target features (row 0).
    #[inline]
    pub fn captured_features_ptr(&self) -> *const f32 {
        self.d_draft_feats
            .as_ref()
            .map(|b| b.as_ptr())
            .unwrap_or(std::ptr::null())
    }

    /// GPU pointer to row `row` of `[M, n_taps * embd]` captured DFlash2 target features.
    #[inline]
    pub fn captured_features_offset_ptr(&self, row: usize) -> *const f32 {
        match self.d_draft_feats {
            Some(ref b) => unsafe { b.as_ptr().add(row * self.draft_capture_count * self.embd) },
            None => std::ptr::null(),
        }
    }

    #[inline]
    fn launch_draft_capture_if_needed(
        &self,
        completed_layer: usize,
        m: i32,
        capture_active: bool,
        st: Qwen4mStream,
    ) -> Result<(), String> {
        if !capture_active {
            return Ok(());
        }
        let Some(ref feats) = self.d_draft_feats else {
            return Ok(());
        };
        let target_l = completed_layer as i32;
        let mut feat_slot: Option<i32> = None;
        for idx in 0..self.draft_capture_count {
            if self.draft_capture_layers[idx] == target_l {
                feat_slot = Some(idx as i32);
                break;
            }
        }
        let Some(slot_i32) = feat_slot else {
            return Ok(());
        };
        hip_check(
            unsafe {
                qwen4m_dflash_capture_hc_mean(
                    self.d_res_hc.as_ptr(),
                    feats.as_ptr() as *mut f32,
                    m,
                    self.hc_count as i32,
                    self.embd as i32,
                    self.draft_capture_count as i32,
                    slot_i32,
                    st,
                )
            },
            "qwen4m_dflash_capture_hc_mean",
        )
    }

    /// Exposes the pre-`output_hc` 4-stream HC hidden state `[M, hc_dim]` on GPU for native MTP!
    #[inline]
    pub fn d_res_hc_ptr(&self) -> *const f32 {
        self.d_res_hc.as_ptr()
    }

    #[inline]
    pub fn d_tq_params_ptr(&self) -> *const f32 {
        self.d_tq_params.as_ptr()
    }

    #[inline]
    fn dn_buf_ptr(&self, buf_idx: usize) -> *mut u8 {
        if !self.is_paged_pool && buf_idx == 1 {
            self.dn_states_alt.as_ptr() as *mut u8
        } else {
            self.dn_states.as_ptr() as *mut u8
        }
    }

    #[inline]
    fn active_dn_state_slot_ptr(&self, slot: usize) -> *mut u8 {
        if !self.is_paged_pool && slot == 0 {
            self.dn_buf_ptr(self.dn_active_buf)
        } else {
            unsafe { (self.dn_states.as_ptr() as *mut u8).add(slot * self.dn_state_slot_stride_bytes) }
        }
    }

    pub fn invalidate_graphs(&mut self) {
        self.decode_graphs.clear();
        self.verify_graphs.clear();
        self.commit_graphs.clear();
        self.batched_graphs.clear();
    }

    /// Drop-before-alloc KV cache type switcher (never holds 2x KV VRAM at once!).
    pub fn set_kv_type(&mut self, new_kv: KvCacheType, stream: &HipStream) -> Result<(), String> {
        if new_kv == self.kv_type {
            return Ok(());
        }
        stream.sync()?;
        self.invalidate_graphs();

        let (kv_code, idx_kv_code) = kv_codes_for(new_kv)?;
        let kv_slot_bytes = kv_slot_bytes_for(new_kv);
        let idx_block_bytes = unsafe { qwen4m_qsa_idx_block_bytes(idx_kv_code) };
        let kv_layer_stride_bytes = align_up_256(self.max_kv_slots * kv_slot_bytes);
        let idx_layer_stride_bytes = align_up_256(self.max_idx_blocks * idx_block_bytes);

        // Drop old KV buffers BEFORE allocating new ones!
        self.qsa_k_cache = DeviceBuf::<u8>::alloc(1)?;
        self.qsa_v_cache = DeviceBuf::<u8>::alloc(1)?;
        self.qsa_idx_k_cache = DeviceBuf::<u8>::alloc(1)?;
        self.d_qsa_q_proj = DeviceBuf::<f32>::alloc(1)?;
        self.d_tq_params = DeviceBuf::<f32>::alloc(1)?;

        self.qsa_k_cache =
            DeviceBuf::<u8>::alloc((self.n_qsa_layers * kv_layer_stride_bytes).max(256))?;
        self.qsa_v_cache =
            DeviceBuf::<u8>::alloc((self.n_qsa_layers * kv_layer_stride_bytes).max(256))?;
        self.qsa_idx_k_cache =
            DeviceBuf::<u8>::alloc((self.n_qsa_layers * idx_layer_stride_bytes).max(256))?;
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
        self.kv_layer_stride_bytes = kv_layer_stride_bytes;
        self.idx_layer_stride_bytes = idx_layer_stride_bytes;
        self.reset(stream)
    }

    pub fn reset(&mut self, stream: &HipStream) -> Result<(), String> {
        self.n_past = 0;
        self.dn_active_buf = 0;
        self.dn_states.zero_async(stream)?;
        if !self.is_paged_pool && self.dn_state_slot_stride_bytes > 0 {
            self.dn_states_alt.zero_async(stream)?;
        }
        self.dn_conv_hist.zero_async(stream)?;
        self.ple_conv_hist.zero_async(stream)?;
        self.qsa_idx_tail.zero_async(stream)?;
        let init_hist = vec![self.ple_eos_token_id; self.max_slots * 2];
        copy_h2d_sync(&mut self.d_ple_hist, &init_hist, stream)?;
        for h in &mut self.ple_prev_tokens_pool {
            *h = [self.ple_eos_token_id; 2];
        }
        stream.sync()
    }

    /// Resets a single recurrent slot (`slot in 0..max_slots`) for paged serving.
    pub fn reset_slot(&mut self, slot: usize, stream: &HipStream) -> Result<(), String> {
        if slot >= self.max_slots {
            return Err(format!(
                "slot {} out of bounds (max_slots={})",
                slot, self.max_slots
            ));
        }
        if !self.is_paged_pool && slot == 0 {
            self.dn_active_buf = 0;
            if self.dn_state_slot_stride_bytes > 0 {
                self.dn_states_alt.zero_async(stream)?;
            }
        }
        let st = stream.raw();
        unsafe {
            if self.dn_state_slot_stride_bytes > 0 {
                let dst = self.dn_states.as_mut_ptr().add(slot * self.dn_state_slot_stride_bytes);
                hip_check(
                    crate::qwen38_engine::ffi::hipMemsetAsync(
                        dst as *mut c_void,
                        0,
                        self.dn_state_slot_stride_bytes,
                        st,
                    ),
                    "hipMemsetAsync(dn_states slot)",
                )?;
            }
            if self.dn_conv_slot_stride_floats > 0 {
                let dst = self.dn_conv_hist.as_mut_ptr().add(slot * self.dn_conv_slot_stride_floats);
                hip_check(
                    crate::qwen38_engine::ffi::hipMemsetAsync(
                        dst as *mut c_void,
                        0,
                        self.dn_conv_slot_stride_floats * 4,
                        st,
                    ),
                    "hipMemsetAsync(dn_conv_hist slot)",
                )?;
            }
            if self.ple_conv_slot_stride_floats > 0 {
                let dst = self.ple_conv_hist.as_mut_ptr().add(slot * self.ple_conv_slot_stride_floats);
                hip_check(
                    crate::qwen38_engine::ffi::hipMemsetAsync(
                        dst as *mut c_void,
                        0,
                        self.ple_conv_slot_stride_floats * 4,
                        st,
                    ),
                    "hipMemsetAsync(ple_conv_hist slot)",
                )?;
            }
            if self.qsa_idx_tail_slot_stride_floats > 0 {
                let dst = self.qsa_idx_tail.as_mut_ptr().add(slot * self.qsa_idx_tail_slot_stride_floats);
                hip_check(
                    crate::qwen38_engine::ffi::hipMemsetAsync(
                        dst as *mut c_void,
                        0,
                        self.qsa_idx_tail_slot_stride_floats * 4,
                        st,
                    ),
                    "hipMemsetAsync(qsa_idx_tail slot)",
                )?;
            }
            let hist_init = [self.ple_eos_token_id, self.ple_eos_token_id];
            hip_check(
                hipMemcpyAsync(
                    self.d_ple_hist.as_mut_ptr().add(slot * 2) as *mut c_void,
                    hist_init.as_ptr() as *const c_void,
                    8,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "hipMemcpyAsync(d_ple_hist reset_slot)",
            )?;
        }
        self.ple_prev_tokens_pool[slot] = [self.ple_eos_token_id; 2];
        stream.sync()
    }

    pub fn snapshot_slot(
        &self,
        slot: usize,
        n_past: usize,
        stream: &HipStream,
    ) -> Result<Qwen4SlotCheckpoint, String> {
        if slot >= self.max_slots {
            return Err(format!("snapshot_slot: invalid slot {}", slot));
        }
        stream.sync()?;
        let mut dn_states = vec![0u8; self.dn_state_slot_stride_bytes];
        let mut dn_conv_hist = vec![0.0f32; self.dn_conv_slot_stride_floats];
        let mut ple_conv_hist = vec![0.0f32; self.ple_conv_slot_stride_floats];
        let mut qsa_idx_tail = vec![0.0f32; self.qsa_idx_tail_slot_stride_floats];
        let mut ple_hist_tokens = [self.ple_eos_token_id; 2];

        let st = stream.raw();
        unsafe {
            if !dn_states.is_empty() {
                hip_check(
                    hipMemcpyAsync(
                        dn_states.as_mut_ptr() as *mut c_void,
                        self.active_dn_state_slot_ptr(slot) as *const c_void,
                        dn_states.len(),
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "snapshot(dn_states)",
                )?;
            }
            if !dn_conv_hist.is_empty() {
                hip_check(
                    hipMemcpyAsync(
                        dn_conv_hist.as_mut_ptr() as *mut c_void,
                        self.dn_conv_hist.as_ptr().add(slot * self.dn_conv_slot_stride_floats)
                            as *const c_void,
                        dn_conv_hist.len() * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "snapshot(dn_conv_hist)",
                )?;
            }
            if !ple_conv_hist.is_empty() {
                hip_check(
                    hipMemcpyAsync(
                        ple_conv_hist.as_mut_ptr() as *mut c_void,
                        self.ple_conv_hist.as_ptr().add(slot * self.ple_conv_slot_stride_floats)
                            as *const c_void,
                        ple_conv_hist.len() * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "snapshot(ple_conv_hist)",
                )?;
            }
            if !qsa_idx_tail.is_empty() {
                hip_check(
                    hipMemcpyAsync(
                        qsa_idx_tail.as_mut_ptr() as *mut c_void,
                        self.qsa_idx_tail.as_ptr().add(slot * self.qsa_idx_tail_slot_stride_floats)
                            as *const c_void,
                        qsa_idx_tail.len() * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "snapshot(qsa_idx_tail)",
                )?;
            }
            hip_check(
                hipMemcpyAsync(
                    ple_hist_tokens.as_mut_ptr() as *mut c_void,
                    self.d_ple_hist.as_ptr().add(slot * 2) as *const c_void,
                    8,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    st,
                ),
                "snapshot(d_ple_hist)",
            )?;
        }
        stream.sync()?;
        if !self.gpu_ple {
            ple_hist_tokens = self.ple_prev_tokens_pool[slot];
        }
        Ok(Qwen4SlotCheckpoint {
            n_past,
            dn_state_is_f16: self.dn_state_is_f16,
            dn_states,
            dn_conv_hist,
            ple_conv_hist,
            ple_hist_tokens,
            qsa_idx_tail,
        })
    }

    pub fn restore_slot(
        &mut self,
        slot: usize,
        ckpt: &Qwen4SlotCheckpoint,
        stream: &HipStream,
    ) -> Result<(), String> {
        if slot >= self.max_slots {
            return Err(format!("restore_slot: invalid slot {}", slot));
        }
        if ckpt.dn_state_is_f16 != self.dn_state_is_f16 {
            return Err(format!(
                "restore_slot: DeltaNet state dtype mismatch (ckpt f16={} vs engine f16={})",
                ckpt.dn_state_is_f16, self.dn_state_is_f16
            ));
        }
        if !ckpt.dn_states.is_empty() && ckpt.dn_states.len() != self.dn_state_slot_stride_bytes {
            return Err(format!(
                "restore_slot: dn_states byte len {} != expected {}",
                ckpt.dn_states.len(),
                self.dn_state_slot_stride_bytes
            ));
        }
        if !ckpt.dn_conv_hist.is_empty()
            && ckpt.dn_conv_hist.len() != self.dn_conv_slot_stride_floats
        {
            return Err(format!(
                "restore_slot: dn_conv_hist len {} != expected {}",
                ckpt.dn_conv_hist.len(),
                self.dn_conv_slot_stride_floats
            ));
        }
        if !ckpt.ple_conv_hist.is_empty()
            && ckpt.ple_conv_hist.len() != self.ple_conv_slot_stride_floats
        {
            return Err(format!(
                "restore_slot: ple_conv_hist len {} != expected {}",
                ckpt.ple_conv_hist.len(),
                self.ple_conv_slot_stride_floats
            ));
        }
        if !ckpt.qsa_idx_tail.is_empty()
            && ckpt.qsa_idx_tail.len() != self.qsa_idx_tail_slot_stride_floats
        {
            return Err(format!(
                "restore_slot: qsa_idx_tail len {} != expected {}",
                ckpt.qsa_idx_tail.len(),
                self.qsa_idx_tail_slot_stride_floats
            ));
        }
        if !self.is_paged_pool && slot == 0 {
            self.dn_active_buf = 0;
        }
        let st = stream.raw();
        unsafe {
            if !ckpt.dn_states.is_empty() {
                hip_check(
                    hipMemcpyAsync(
                        self.active_dn_state_slot_ptr(slot) as *mut c_void,
                        ckpt.dn_states.as_ptr() as *const c_void,
                        ckpt.dn_states.len(),
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "restore(dn_states)",
                )?;
            }
            if !ckpt.dn_conv_hist.is_empty() {
                hip_check(
                    hipMemcpyAsync(
                        self.dn_conv_hist.as_mut_ptr().add(slot * self.dn_conv_slot_stride_floats)
                            as *mut c_void,
                        ckpt.dn_conv_hist.as_ptr() as *const c_void,
                        ckpt.dn_conv_hist.len() * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "restore(dn_conv_hist)",
                )?;
            }
            if !ckpt.ple_conv_hist.is_empty() {
                hip_check(
                    hipMemcpyAsync(
                        self.ple_conv_hist.as_mut_ptr().add(slot * self.ple_conv_slot_stride_floats)
                            as *mut c_void,
                        ckpt.ple_conv_hist.as_ptr() as *const c_void,
                        ckpt.ple_conv_hist.len() * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "restore(ple_conv_hist)",
                )?;
            }
            if !ckpt.qsa_idx_tail.is_empty() {
                hip_check(
                    hipMemcpyAsync(
                        self.qsa_idx_tail
                            .as_mut_ptr()
                            .add(slot * self.qsa_idx_tail_slot_stride_floats)
                            as *mut c_void,
                        ckpt.qsa_idx_tail.as_ptr() as *const c_void,
                        ckpt.qsa_idx_tail.len() * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "restore(qsa_idx_tail)",
                )?;
            }
            hip_check(
                hipMemcpyAsync(
                    self.d_ple_hist.as_mut_ptr().add(slot * 2) as *mut c_void,
                    ckpt.ple_hist_tokens.as_ptr() as *const c_void,
                    8,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "restore(d_ple_hist)",
            )?;
        }
        self.ple_prev_tokens_pool[slot] = ckpt.ple_hist_tokens;
        if !self.is_paged_pool && slot == 0 {
            self.n_past = ckpt.n_past;
        }
        stream.sync()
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

    /// Uploads input tokens (or host-dequantized embeddings + optional host PLE) using
    /// double-buffered pinned staging (`[PinnedBuf; 2]` + `[HipEvent; 2]`) with zero overwrite race!
    fn stage_inputs_async(
        &mut self,
        weights: &Qwen4Weights,
        tokens: &[u32],
        slot: usize,
        update_host_ple_hist: bool,
        stream: &HipStream,
    ) -> Result<(), String> {
        let m = tokens.len();
        let hslot = self.h2d_slot;
        if self.h2d_recorded[hslot] {
            self.ev_h2d[hslot].sync()?;
        }
        let st = stream.raw();

        if self.gpu_token_embd {
            self.pinned_tokens[hslot].as_mut_slice()[..m].copy_from_slice(tokens);
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_step_tokens.as_mut_ptr() as *mut c_void,
                        self.pinned_tokens[hslot].as_slice().as_ptr() as *const c_void,
                        m * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "hipMemcpyAsync(d_step_tokens)",
                )?;
            }
        } else {
            weights
                .token_embd_host
                .embed_tokens_into(tokens, &mut self.pinned_embd[hslot].as_mut_slice()[..m * self.embd]);
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_embd_in.as_mut_ptr() as *mut c_void,
                        self.pinned_embd[hslot].as_slice().as_ptr() as *const c_void,
                        m * self.embd * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "hipMemcpyAsync(d_embd_in)",
                )?;
            }
        }

        if self.has_ple && !self.gpu_ple {
            let ple_tbl = weights
                .ple_table_host
                .as_ref()
                .ok_or_else(|| "Missing host PleTable in PLE_NVME mode".to_string())?;
            let prev = self.ple_prev_tokens_pool[slot];
            ple_tbl.gather_sequence_into(
                &prev,
                tokens,
                &mut self.pinned_ple[hslot].as_mut_slice()[..m * self.ple_total_dim],
            );
            if update_host_ple_hist {
                advance_host_ple_hist(&mut self.ple_prev_tokens_pool[slot], tokens);
            }
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_ple_emb.as_mut_ptr() as *mut c_void,
                        self.pinned_ple[hslot].as_slice().as_ptr() as *const c_void,
                        m * self.ple_total_dim * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "hipMemcpyAsync(d_ple_emb)",
                )?;
            }
        }

        self.ev_h2d[hslot].record(stream)?;
        self.h2d_recorded[hslot] = true;
        self.h2d_slot ^= 1;
        Ok(())
    }

    fn upload_single_block_table(&mut self, bt: &[u32], stream: &HipStream) -> Result<(), String> {
        if bt.len() > self.max_pages_per_seq {
            return Err(format!(
                "block table len {} exceeds max_pages_per_seq {}",
                bt.len(),
                self.max_pages_per_seq
            ));
        }
        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.d_single_block_table.as_mut_ptr() as *mut c_void,
                    bt.as_ptr() as *const c_void,
                    bt.len() * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    stream.raw(),
                ),
                "hipMemcpyAsync(d_single_block_table)",
            )
        }
    }

    /// Launches layers `0..n_layers` + optional parity capture for a single sequence
    /// (prefill `M >= 1`, non-graph decode `M = 1`, or rollback-safe verify `M <= 8`).
    #[allow(clippy::too_many_arguments)]
    fn launch_single_seq_layers(
        &self,
        weights: &Qwen4Weights,
        m: usize,
        base_pos: usize,
        slot: usize,
        is_prefill: bool,
        update_state: bool,
        save_verify: bool,
        capture_draft: bool,
        paged_bt_ptr: Option<*const i32>,
        stream: &HipStream,
        mut parity_out: Option<&mut Qwen4ParityCapture>,
    ) -> Result<(), String> {
        let st = stream.raw();
        let m_i32 = m as i32;
        let base_pos_i32 = base_pos as i32;
        let embd_i32 = self.embd as i32;
        let hc_i32 = self.hc_count as i32;
        let hc_lr_i32 = self.hc_low_rank as i32;
        let state_f16_i32 = if self.dn_state_is_f16 { 1 } else { 0 };
        let upd_i32 = if update_state { 1 } else { 0 };
        let moe_sc = self.moe_scratch(m);

        // 0. Embedding -> 4-stream HC + optional GPU PLE gather
        if let Some(tok_w) = weights.token_embd_gpu {
            hip_check(
                unsafe {
                    qwen4m_token_embd_gather(
                        tok_w.dev_ptr,
                        tok_w.dtype_id(),
                        self.d_step_tokens.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        m_i32,
                        hc_i32,
                        embd_i32,
                        self.vocab as i32,
                        st,
                    )
                },
                "qwen4m_token_embd_gather",
            )?;
        } else {
            hip_check(
                unsafe {
                    qwen4m_hc_init_from_embd(
                        self.d_embd_in.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        m_i32,
                        hc_i32,
                        embd_i32,
                        st,
                    )
                },
                "qwen4m_hc_init_from_embd",
            )?;
        }

        if self.gpu_ple {
            let ple_w = weights.ple_gpu.unwrap();
            let hist_ptr = unsafe { (self.d_ple_hist.as_ptr() as *mut u32).add(slot * 2) };
            hip_check(
                unsafe {
                    qwen4m_ple_ngram_gather(
                        ple_w.dev_ptr,
                        ple_w.dtype_id(),
                        self.d_ple_multipliers.as_ptr(),
                        self.d_ple_vocab_sizes.as_ptr(),
                        self.d_ple_offsets.as_ptr(),
                        self.d_step_tokens.as_ptr(),
                        hist_ptr,
                        self.d_ple_emb.as_ptr() as *mut f32,
                        m_i32,
                        self.ple_eos_token_id,
                        upd_i32,
                        st,
                    )
                },
                "qwen4m_ple_ngram_gather",
            )?;
        }

        let dn_state_slot_base = self.active_dn_state_slot_ptr(slot);
        let use_dn_pingpong = save_verify && !update_state && !self.is_paged_pool && slot == 0;
        let dn_state_alt_base = if use_dn_pingpong {
            self.dn_buf_ptr(self.dn_active_buf ^ 1)
        } else {
            std::ptr::null_mut()
        };
        let dn_conv_slot_base =
            unsafe { (self.dn_conv_hist.as_ptr() as *mut f32).add(slot * self.dn_conv_slot_stride_floats) };
        let ple_conv_slot_base =
            unsafe { (self.ple_conv_hist.as_ptr() as *mut f32).add(slot * self.ple_conv_slot_stride_floats) };
        let idx_tail_slot_base = unsafe {
            (self.qsa_idx_tail.as_ptr() as *mut f32).add(slot * self.qsa_idx_tail_slot_stride_floats)
        };

        let sparse_needed = (base_pos + m) > (self.idx_top_k_blocks * 4 + 3);
        let mut pending_combine = false;
        let mut inj_cur: usize = 0;

        for layer in &weights.layers {
            // 0. Optional Layer-1 PLE Gated Injection + Dilated Conv1D (BEFORE Attention!)
            if let Some(ple) = &layer.ple {
                if pending_combine {
                    hip_check(
                        unsafe {
                            qwen4m_hc_combine(
                                self.d_res_hc.as_ptr() as *mut f32,
                                self.d_block_out.as_ptr(),
                                self.d_inject_w[inj_cur].as_ptr(),
                                m_i32,
                                hc_i32,
                                embd_i32,
                                st,
                            )
                        },
                        "qwen4m_hc_combine(pre_ple)",
                    )?;
                    pending_combine = false;
                }
                if layer.layer_idx > 0 {
                    self.launch_draft_capture_if_needed(
                        layer.layer_idx - 1,
                        m_i32,
                        capture_draft,
                        st,
                    )?;
                }
                let norm_save = if save_verify {
                    self.d_ple_norm_verify.as_ptr() as *mut f32
                } else {
                    std::ptr::null_mut()
                };
                hip_check(
                    unsafe {
                        qwen4m_ple_forward(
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
                            ple_conv_slot_base,
                            self.d_res_hc.as_ptr() as *mut f32,
                            norm_save,
                            self.d_ple_ws.as_ptr() as *mut c_void,
                            m_i32,
                            hc_i32,
                            embd_i32,
                            self.ple_conv_kernel as i32,
                            self.ple_conv_dilation as i32,
                            self.eps,
                            upd_i32,
                            st,
                        )
                    },
                    "qwen4m_ple_forward",
                )?;
            }

            // 1. Attention HC Mix (fuses previous layer's FFN hc_combine whenever pending!)
            let attn_q8_target = match &layer.attn {
                Qwen4AttnKind::DeltaNet(dn) => select_hc_q8_target_for_dense(dn.attn_qkv.dtype),
                Qwen4AttnKind::Qsa(qsa) => select_hc_q8_target_for_dense(qsa.attn_q.dtype),
            };
            let prev_comb = if pending_combine {
                Some((
                    self.d_block_out.as_ptr(),
                    self.d_inject_w[inj_cur].as_ptr(),
                ))
            } else {
                None
            };
            let inj_next = inj_cur ^ 1;
            let (attn_grp, attn_f32) = launch_hc_combine_and_mix(
                &layer.hc_attn,
                self.d_res_hc.as_ptr() as *mut f32,
                prev_comb,
                self.d_mixed.as_ptr() as *mut f32,
                attn_q8_target,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_x_q8_fast32.as_ptr() as *mut c_void,
                self.d_inject_w[inj_next].as_ptr() as *mut f32,
                self.d_hc_ws.as_ptr() as *mut c_void,
                m_i32,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            inj_cur = inj_next;
            if layer.layer_idx > 0 && layer.ple.is_none() {
                self.launch_draft_capture_if_needed(layer.layer_idx - 1, m_i32, capture_draft, st)?;
            }

            // 2. DeltaNet or QSA Attention -> `d_block_out [M, embd]`
            match &layer.attn {
                Qwen4AttnKind::DeltaNet(dn) => {
                    let qkv_dst = if save_verify {
                        unsafe {
                            (self.d_dn_qkv_verify.as_ptr() as *mut f32)
                                .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_conv_dim)
                        }
                    } else {
                        self.d_dn_qkv.as_ptr() as *mut f32
                    };
                    let conv_dst = if save_verify {
                        unsafe {
                            (self.d_dn_conv_out_verify.as_ptr() as *mut f32)
                                .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_conv_dim)
                        }
                    } else {
                        self.d_dn_conv_out.as_ptr() as *mut f32
                    };
                    let alpha_dst = if save_verify {
                        unsafe {
                            (self.d_dn_alpha_verify.as_ptr() as *mut f32)
                                .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_v_heads)
                        }
                    } else {
                        self.d_dn_alpha.as_ptr() as *mut f32
                    };
                    let beta_dst = if save_verify {
                        unsafe {
                            (self.d_dn_beta_verify.as_ptr() as *mut f32)
                                .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_v_heads)
                        }
                    } else {
                        self.d_dn_beta.as_ptr() as *mut f32
                    };

                    dispatch_deltanet_in_proj(
                        dn,
                        self.d_mixed.as_ptr(),
                        attn_grp,
                        attn_f32,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        qkv_dst,
                        self.d_dn_gate.as_ptr() as *mut f32,
                        beta_dst,
                        alpha_dst,
                        m_i32,
                        embd_i32,
                        self.dn_conv_dim as i32,
                        self.dn_val_dim as i32,
                        self.dn_v_heads as i32,
                        st,
                    )?;

                    let conv_hist = unsafe { dn_conv_slot_base.add(dn.deltanet_idx * 3 * self.dn_conv_dim) };
                    let dn_state = unsafe {
                        dn_state_slot_base.add(dn.deltanet_idx * self.dn_state_layer_bytes)
                            as *mut c_void
                    };
                    if is_prefill && update_state {
                        hip_check(
                            unsafe {
                                qwen4m_deltanet_conv1d_prefill(
                                    qkv_dst as *const f32,
                                    dn.ssm_conv1d.as_f32_ptr(),
                                    conv_hist,
                                    conv_dst,
                                    self.dn_conv_dim as i32,
                                    m_i32,
                                    st,
                                )
                            },
                            "qwen4m_deltanet_conv1d_prefill",
                        )?;
                        hip_check(
                            unsafe {
                                qwen4m_deltanet_prefill(
                                    conv_dst as *const f32,
                                    self.d_dn_gate.as_ptr(),
                                    alpha_dst as *const f32,
                                    beta_dst as *const f32,
                                    dn.ssm_dt_bias.as_f32_ptr(),
                                    dn.ssm_a.as_f32_ptr(),
                                    dn.ssm_norm.as_f32_ptr(),
                                    dn_state,
                                    state_f16_i32,
                                    self.d_dn_core_out.as_ptr() as *mut f32,
                                    m_i32,
                                    self.eps,
                                    st,
                                )
                            },
                            "qwen4m_deltanet_prefill",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                qwen4m_deltanet_conv1d_decode(
                                    qkv_dst as *const f32,
                                    dn.ssm_conv1d.as_f32_ptr(),
                                    conv_hist,
                                    conv_dst,
                                    self.dn_conv_dim as i32,
                                    m_i32,
                                    upd_i32,
                                    st,
                                )
                            },
                            "qwen4m_deltanet_conv1d_decode",
                        )?;
                        if use_dn_pingpong {
                            let dn_state_out = unsafe {
                                dn_state_alt_base.add(dn.deltanet_idx * self.dn_state_layer_bytes)
                                    as *mut c_void
                            };
                            hip_check(
                                unsafe {
                                    qwen4m_deltanet_decode_pingpong(
                                        conv_dst as *const f32,
                                        self.d_dn_gate.as_ptr(),
                                        alpha_dst as *const f32,
                                        beta_dst as *const f32,
                                        dn.ssm_dt_bias.as_f32_ptr(),
                                        dn.ssm_a.as_f32_ptr(),
                                        dn.ssm_norm.as_f32_ptr(),
                                        dn_state as *const c_void,
                                        dn_state_out,
                                        state_f16_i32,
                                        self.d_dn_core_out.as_ptr() as *mut f32,
                                        m_i32,
                                        self.eps,
                                        st,
                                    )
                                },
                                "qwen4m_deltanet_decode_pingpong",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    qwen4m_deltanet_decode(
                                        conv_dst as *const f32,
                                        self.d_dn_gate.as_ptr(),
                                        alpha_dst as *const f32,
                                        beta_dst as *const f32,
                                        dn.ssm_dt_bias.as_f32_ptr(),
                                        dn.ssm_a.as_f32_ptr(),
                                        dn.ssm_norm.as_f32_ptr(),
                                        dn_state,
                                        state_f16_i32,
                                        self.d_dn_core_out.as_ptr() as *mut f32,
                                        m_i32,
                                        self.eps,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "qwen4m_deltanet_decode",
                            )?;
                        }
                    }

                    let out_f32_q8 = if !is_prefill
                        && m <= MAX_VERIFY_M
                        && wants_fast32_q8_1(dn.ssm_out.dtype)
                    {
                        hip_check(
                            unsafe {
                                qwen4_quantize_x_q8_1(
                                    self.d_dn_core_out.as_ptr(),
                                    self.d_x_q8_fast32.as_ptr() as *mut c_void,
                                    m_i32,
                                    self.dn_val_dim as i32,
                                    st,
                                )
                            },
                            "qwen4_quantize_x_q8_1(ssm_out)",
                        )?;
                        Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
                    } else {
                        None
                    };
                    dispatch_gemm(
                        &dn.ssm_out,
                        self.d_dn_core_out.as_ptr(),
                        None,
                        out_f32_q8,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_block_out.as_ptr() as *mut f32,
                        m_i32,
                        embd_i32,
                        self.dn_val_dim as i32,
                        0,
                        st,
                        "gemm(ssm_out)",
                    )?;
                }

                Qwen4AttnKind::Qsa(qsa) => {
                    dispatch_qsa_qkv(
                        qsa,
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

                    // Indexer Q/K projections (BF16 lossless)
                    let idx_k_dst = if save_verify {
                        unsafe {
                            (self.d_qsa_idx_raw_verify.as_ptr() as *mut f32)
                                .add(qsa.qsa_idx * MAX_VERIFY_M * self.idx_head_dim)
                        }
                    } else {
                        self.d_idx_k.as_ptr() as *mut f32
                    };
                    dispatch_gemm(
                        &qsa.indexer_q_proj,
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
                        "gemm(indexer.q_proj)",
                    )?;
                    dispatch_gemm(
                        &qsa.indexer_k_proj,
                        self.d_mixed.as_ptr(),
                        None,
                        None,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        idx_k_dst,
                        m_i32,
                        self.idx_head_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(indexer.k_proj)",
                    )?;

                    let k_cache = unsafe {
                        (self.qsa_k_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.kv_layer_stride_bytes)
                            as *mut c_void
                    };
                    let v_cache = unsafe {
                        (self.qsa_v_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.kv_layer_stride_bytes)
                            as *mut c_void
                    };
                    let idx_cache = unsafe {
                        (self.qsa_idx_k_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.idx_layer_stride_bytes)
                            as *mut c_void
                    };
                    let idx_tail =
                        unsafe { idx_tail_slot_base.add(qsa.qsa_idx * 3 * self.idx_head_dim) };

                    if self.kv_type == KvCacheType::TurboQuant4 {
                        if let Some(bt_ptr) = paged_bt_ptr {
                            hip_check(
                                unsafe {
                                    qwen4m_turbo4_qsa_prep_and_store_paged(
                                        self.d_qsa_q_full.as_ptr(),
                                        self.d_qsa_k.as_ptr(),
                                        self.d_qsa_v.as_ptr(),
                                        qsa.attn_q_norm.as_f32_ptr(),
                                        qsa.attn_k_norm.as_f32_ptr(),
                                        std::ptr::null(),
                                        self.d_tq_params.as_ptr(),
                                        self.d_qsa_q_rot.as_ptr() as *mut f32,
                                        self.d_qsa_q_proj.as_ptr() as *mut f32,
                                        self.d_qsa_gate.as_ptr() as *mut f32,
                                        k_cache,
                                        v_cache,
                                        bt_ptr,
                                        m_i32,
                                        base_pos_i32,
                                        self.eps,
                                        st,
                                    )
                                },
                                "qwen4m_turbo4_qsa_prep_and_store_paged",
                            )?;
                            // Indexer-only prep (`q_full = NULL`)
                            hip_check(
                                unsafe {
                                    qwen4m_qsa_prep_and_store_paged(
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
                                        bt_ptr,
                                        self.d_idx_q.as_ptr(),
                                        idx_k_dst as *const f32,
                                        qsa.indexer_q_norm.as_f32_ptr(),
                                        qsa.indexer_k_norm.as_f32_ptr(),
                                        self.d_idx_q_rot.as_ptr() as *mut f32,
                                        idx_cache,
                                        idx_tail,
                                        QWEN4M_KV_F16,
                                        self.idx_kv_code,
                                        m_i32,
                                        base_pos_i32,
                                        self.eps,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "qwen4m_qsa_prep_and_store_paged(idx_only)",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    qwen4m_turbo4_qsa_prep_and_store(
                                        self.d_qsa_q_full.as_ptr(),
                                        self.d_qsa_k.as_ptr(),
                                        self.d_qsa_v.as_ptr(),
                                        qsa.attn_q_norm.as_f32_ptr(),
                                        qsa.attn_k_norm.as_f32_ptr(),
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
                                "qwen4m_turbo4_qsa_prep_and_store",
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
                                        idx_k_dst as *const f32,
                                        qsa.indexer_q_norm.as_f32_ptr(),
                                        qsa.indexer_k_norm.as_f32_ptr(),
                                        self.d_idx_q_rot.as_ptr() as *mut f32,
                                        idx_cache,
                                        idx_tail,
                                        QWEN4M_KV_F16,
                                        self.idx_kv_code,
                                        m_i32,
                                        base_pos_i32,
                                        self.eps,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "qwen4m_qsa_prep_and_store(idx_only)",
                            )?;
                        }
                    } else if let Some(bt_ptr) = paged_bt_ptr {
                        hip_check(
                            unsafe {
                                qwen4m_qsa_prep_and_store_paged(
                                    self.d_qsa_q_full.as_ptr(),
                                    self.d_qsa_k.as_ptr(),
                                    self.d_qsa_v.as_ptr(),
                                    qsa.attn_q_norm.as_f32_ptr(),
                                    qsa.attn_k_norm.as_f32_ptr(),
                                    std::ptr::null(),
                                    self.d_qsa_q_rot.as_ptr() as *mut f32,
                                    self.d_qsa_gate.as_ptr() as *mut f32,
                                    k_cache,
                                    v_cache,
                                    bt_ptr,
                                    self.d_idx_q.as_ptr(),
                                    idx_k_dst as *const f32,
                                    qsa.indexer_q_norm.as_f32_ptr(),
                                    qsa.indexer_k_norm.as_f32_ptr(),
                                    self.d_idx_q_rot.as_ptr() as *mut f32,
                                    idx_cache,
                                    idx_tail,
                                    self.kv_code,
                                    self.idx_kv_code,
                                    m_i32,
                                    base_pos_i32,
                                    self.eps,
                                    upd_i32,
                                    st,
                                )
                            },
                            "qwen4m_qsa_prep_and_store_paged",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                qwen4m_qsa_prep_and_store(
                                    self.d_qsa_q_full.as_ptr(),
                                    self.d_qsa_k.as_ptr(),
                                    self.d_qsa_v.as_ptr(),
                                    qsa.attn_q_norm.as_f32_ptr(),
                                    qsa.attn_k_norm.as_f32_ptr(),
                                    std::ptr::null(),
                                    self.d_qsa_q_rot.as_ptr() as *mut f32,
                                    self.d_qsa_gate.as_ptr() as *mut f32,
                                    k_cache,
                                    v_cache,
                                    self.d_idx_q.as_ptr(),
                                    idx_k_dst as *const f32,
                                    qsa.indexer_q_norm.as_f32_ptr(),
                                    qsa.indexer_k_norm.as_f32_ptr(),
                                    self.d_idx_q_rot.as_ptr() as *mut f32,
                                    idx_cache,
                                    idx_tail,
                                    self.kv_code,
                                    self.idx_kv_code,
                                    m_i32,
                                    base_pos_i32,
                                    self.eps,
                                    upd_i32,
                                    st,
                                )
                            },
                            "qwen4m_qsa_prep_and_store",
                        )?;
                    }

                    let (sel_ptr, nsel_ptr) = if sparse_needed {
                        if let Some(bt_ptr) = paged_bt_ptr {
                            hip_check(
                                unsafe {
                                    qwen4m_qsa_indexer_topk_paged(
                                        self.d_idx_q_rot.as_ptr(),
                                        idx_cache as *const c_void,
                                        bt_ptr,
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
                                "qwen4m_qsa_indexer_topk_paged",
                            )?;
                        } else {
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
                                "qwen4m_qsa_indexer_topk",
                            )?;
                        }
                        (
                            self.d_qsa_sel_blocks.as_ptr(),
                            self.d_qsa_n_selected.as_ptr(),
                        )
                    } else {
                        (std::ptr::null(), std::ptr::null())
                    };

                    if let Some(ref mut pcap) = parity_out {
                        let kv_len = base_pos + m;
                        let num_sel = if sparse_needed {
                            stream.sync()?;
                            let mut n_sel_host = 0i32;
                            unsafe {
                                hip_check(
                                    hipMemcpyAsync(
                                        &mut n_sel_host as *mut i32 as *mut c_void,
                                        self.d_qsa_n_selected.as_ptr().add(m - 1) as *const c_void,
                                        4,
                                        HIP_MEMCPY_DEVICE_TO_HOST,
                                        st,
                                    ),
                                    "parity(d_qsa_n_selected)",
                                )?;
                            }
                            stream.sync()?;
                            (n_sel_host.max(0) as usize) * 4 + (kv_len % 4)
                        } else {
                            kv_len
                        };
                        pcap.qsa_indexer_last_token.push(Qwen4QsaSelStat {
                            layer_idx: layer.layer_idx,
                            kv_len,
                            num_selected_tokens: num_sel,
                        });
                    }

                    if self.kv_type == KvCacheType::TurboQuant4 {
                        if let Some(bt_ptr) = paged_bt_ptr {
                            hip_check(
                                unsafe {
                                    qwen4m_turbo4_qsa_sparse_attn_paged(
                                        self.d_qsa_q_rot.as_ptr(),
                                        self.d_qsa_q_proj.as_ptr(),
                                        self.d_qsa_gate.as_ptr(),
                                        k_cache as *const c_void,
                                        v_cache as *const c_void,
                                        bt_ptr,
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
                                "qwen4m_turbo4_qsa_sparse_attn_paged",
                            )?;
                        } else {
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
                                "qwen4m_turbo4_qsa_sparse_attn",
                            )?;
                        }
                    } else if let Some(bt_ptr) = paged_bt_ptr {
                        hip_check(
                            unsafe {
                                qwen4m_qsa_sparse_attn_paged(
                                    self.d_qsa_q_rot.as_ptr(),
                                    self.d_qsa_gate.as_ptr(),
                                    k_cache as *const c_void,
                                    v_cache as *const c_void,
                                    bt_ptr,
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
                            "qwen4m_qsa_sparse_attn_paged",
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
                            "qwen4m_qsa_sparse_attn",
                        )?;
                    }

                    let out_f32_q8 = if !is_prefill
                        && m <= MAX_VERIFY_M
                        && wants_fast32_q8_1(qsa.attn_output.dtype)
                    {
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
                            "qwen4_quantize_x_q8_1(attn_output)",
                        )?;
                        Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
                    } else {
                        None
                    };
                    dispatch_gemm(
                        &qsa.attn_output,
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
                        "gemm(attn_output)",
                    )?;
                }
            }

            // 3+5. Fused Attention HC Combine + FFN HC Mix (eliminates 40 combine launches + 5.3GB prefill DRAM!)
            let ffn_q8_target = if layer.moe.ffn_gate_exps.dtype == GgmlType::Q8_0
                || layer.moe.ffn_gate_shexp.dtype == GgmlType::Q8_0
            {
                HcQ8Target::Group128
            } else if wants_fast32_q8_1(layer.moe.ffn_gate_exps.dtype) {
                HcQ8Target::Fast32
            } else {
                HcQ8Target::None
            };
            let inj_next = inj_cur ^ 1;
            let (ffn_grp, ffn_f32) = launch_hc_combine_and_mix(
                &layer.hc_ffn,
                self.d_res_hc.as_ptr() as *mut f32,
                Some((
                    self.d_block_out.as_ptr(),
                    self.d_inject_w[inj_cur].as_ptr(),
                )),
                self.d_mixed.as_ptr() as *mut f32,
                ffn_q8_target,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_x_q8_fast32.as_ptr() as *mut c_void,
                self.d_inject_w[inj_next].as_ptr() as *mut f32,
                self.d_hc_ws.as_ptr() as *mut c_void,
                m_i32,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            inj_cur = inj_next;

            // 6. MoE + Shared Expert -> `d_block_out [M, embd]`
            dispatch_moe_block(
                &layer.moe,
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
            pending_combine = true;

            // Optional per-layer parity capture on last token (must flush FFN combine first!)
            if let Some(ref mut pcap) = parity_out {
                hip_check(
                    unsafe {
                        qwen4m_hc_combine(
                            self.d_res_hc.as_ptr() as *mut f32,
                            self.d_block_out.as_ptr(),
                            self.d_inject_w[inj_cur].as_ptr(),
                            m_i32,
                            hc_i32,
                            embd_i32,
                            st,
                        )
                    },
                    "qwen4m_hc_combine(ffn_parity)",
                )?;
                pending_combine = false;
                stream.sync()?;
                let mut host_hc = vec![0.0f32; self.hc_dim];
                unsafe {
                    hip_check(
                        hipMemcpyAsync(
                            host_hc.as_mut_ptr() as *mut c_void,
                            self.d_res_hc.as_ptr().add((m - 1) * self.hc_dim) as *const c_void,
                            self.hc_dim * 4,
                            HIP_MEMCPY_DEVICE_TO_HOST,
                            st,
                        ),
                        "parity(d_res_hc)",
                    )?;
                }
                stream.sync()?;
                pcap.per_layer_hidden_norms
                    .push(Qwen4TensorStats::from_slice(layer.layer_idx, &host_hc));
            }
        }

        // Flush final layer-39 FFN HC combine so all M rows of d_res_hc are ready for MTP / output_hc!
        if pending_combine {
            hip_check(
                unsafe {
                    qwen4m_hc_combine(
                        self.d_res_hc.as_ptr() as *mut f32,
                        self.d_block_out.as_ptr(),
                        self.d_inject_w[inj_cur].as_ptr(),
                        m_i32,
                        hc_i32,
                        embd_i32,
                        st,
                    )
                },
                "qwen4m_hc_combine(ffn_final)",
            )?;
        }
        if self.n_layers > 0 {
            self.launch_draft_capture_if_needed(self.n_layers - 1, m_i32, capture_draft, st)?;
        }

        Ok(())
    }

    /// Launches a SINGLE full-40L graphable `M = 1` contiguous decode body (reads `d_step_pos`
    /// and `d_step_tokens` on GPU -> 0 mid-pass host syncs!).
    fn launch_m1_graph_body(
        &self,
        weights: &Qwen4Weights,
        key: DecodeGraphKey,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let embd_i32 = self.embd as i32;
        let hc_i32 = self.hc_count as i32;
        let hc_lr_i32 = self.hc_low_rank as i32;
        let state_f16_i32 = if self.dn_state_is_f16 { 1 } else { 0 };
        let use_sparse_i32 = if key.use_sparse { 1 } else { 0 };
        let moe_sc = self.moe_scratch(1);

        // 0. GPU Token Embedding + GPU PLE Gather (or pre-uploaded d_embd_in / d_ple_emb)
        if let Some(tok_w) = weights.token_embd_gpu {
            hip_check(
                unsafe {
                    qwen4m_token_embd_gather(
                        tok_w.dev_ptr,
                        tok_w.dtype_id(),
                        self.d_step_tokens.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        1,
                        hc_i32,
                        embd_i32,
                        self.vocab as i32,
                        st,
                    )
                },
                "qwen4m_token_embd_gather(graph)",
            )?;
        } else {
            hip_check(
                unsafe {
                    qwen4m_hc_init_from_embd(
                        self.d_embd_in.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        1,
                        hc_i32,
                        embd_i32,
                        st,
                    )
                },
                "qwen4m_hc_init_from_embd(graph)",
            )?;
        }

        if key.gpu_ple {
            let ple_w = weights.ple_gpu.unwrap();
            hip_check(
                unsafe {
                    qwen4m_ple_ngram_gather(
                        ple_w.dev_ptr,
                        ple_w.dtype_id(),
                        self.d_ple_multipliers.as_ptr(),
                        self.d_ple_vocab_sizes.as_ptr(),
                        self.d_ple_offsets.as_ptr(),
                        self.d_step_tokens.as_ptr(),
                        self.d_ple_hist.as_ptr() as *mut u32,
                        self.d_ple_emb.as_ptr() as *mut f32,
                        1,
                        self.ple_eos_token_id,
                        1,
                        st,
                    )
                },
                "qwen4m_ple_ngram_gather(graph)",
            )?;
        }

        let dn_state_base = self.dn_buf_ptr(key.dn_buf_idx);
        let mut pending_combine = false;
        let mut inj_cur: usize = 0;

        for layer in &weights.layers {
            if let Some(ple) = &layer.ple {
                if pending_combine {
                    hip_check(
                        unsafe {
                            qwen4m_hc_combine(
                                self.d_res_hc.as_ptr() as *mut f32,
                                self.d_block_out.as_ptr(),
                                self.d_inject_w[inj_cur].as_ptr(),
                                1,
                                hc_i32,
                                embd_i32,
                                st,
                            )
                        },
                        "qwen4m_hc_combine(pre_ple_graph)",
                    )?;
                    pending_combine = false;
                }
                if layer.layer_idx > 0 {
                    self.launch_draft_capture_if_needed(
                        layer.layer_idx - 1,
                        1,
                        key.capture_draft,
                        st,
                    )?;
                }
                hip_check(
                    unsafe {
                        qwen4m_ple_forward(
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
                            self.ple_conv_hist.as_ptr() as *mut f32,
                            self.d_res_hc.as_ptr() as *mut f32,
                            std::ptr::null_mut(),
                            self.d_ple_ws.as_ptr() as *mut c_void,
                            1,
                            hc_i32,
                            embd_i32,
                            self.ple_conv_kernel as i32,
                            self.ple_conv_dilation as i32,
                            self.eps,
                            1,
                            st,
                        )
                    },
                    "qwen4m_ple_forward(graph)",
                )?;
            }

            let attn_q8_target = match &layer.attn {
                Qwen4AttnKind::DeltaNet(dn) => select_hc_q8_target_for_dense(dn.attn_qkv.dtype),
                Qwen4AttnKind::Qsa(qsa) => select_hc_q8_target_for_dense(qsa.attn_q.dtype),
            };
            let prev_comb = if pending_combine {
                Some((
                    self.d_block_out.as_ptr(),
                    self.d_inject_w[inj_cur].as_ptr(),
                ))
            } else {
                None
            };
            let inj_next = inj_cur ^ 1;
            let (attn_grp, attn_f32) = launch_hc_combine_and_mix(
                &layer.hc_attn,
                self.d_res_hc.as_ptr() as *mut f32,
                prev_comb,
                self.d_mixed.as_ptr() as *mut f32,
                attn_q8_target,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_x_q8_fast32.as_ptr() as *mut c_void,
                self.d_inject_w[inj_next].as_ptr() as *mut f32,
                self.d_hc_ws.as_ptr() as *mut c_void,
                1,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            inj_cur = inj_next;
            if layer.layer_idx > 0 && layer.ple.is_none() {
                self.launch_draft_capture_if_needed(layer.layer_idx - 1, 1, key.capture_draft, st)?;
            }

            match &layer.attn {
                Qwen4AttnKind::DeltaNet(dn) => {
                    dispatch_deltanet_in_proj(
                        dn,
                        self.d_mixed.as_ptr(),
                        attn_grp,
                        attn_f32,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_dn_qkv.as_ptr() as *mut f32,
                        self.d_dn_gate.as_ptr() as *mut f32,
                        self.d_dn_beta.as_ptr() as *mut f32,
                        self.d_dn_alpha.as_ptr() as *mut f32,
                        1,
                        embd_i32,
                        self.dn_conv_dim as i32,
                        self.dn_val_dim as i32,
                        self.dn_v_heads as i32,
                        st,
                    )?;
                    let conv_hist = unsafe {
                        (self.dn_conv_hist.as_ptr() as *mut f32)
                            .add(dn.deltanet_idx * 3 * self.dn_conv_dim)
                    };
                    let dn_state = unsafe {
                        dn_state_base.add(dn.deltanet_idx * self.dn_state_layer_bytes)
                            as *mut c_void
                    };
                    hip_check(
                        unsafe {
                            qwen4m_deltanet_conv1d_decode(
                                self.d_dn_qkv.as_ptr(),
                                dn.ssm_conv1d.as_f32_ptr(),
                                conv_hist,
                                self.d_dn_conv_out.as_ptr() as *mut f32,
                                self.dn_conv_dim as i32,
                                1,
                                1,
                                st,
                            )
                        },
                        "qwen4m_deltanet_conv1d_decode(graph)",
                    )?;
                    hip_check(
                        unsafe {
                            qwen4m_deltanet_decode(
                                self.d_dn_conv_out.as_ptr(),
                                self.d_dn_gate.as_ptr(),
                                self.d_dn_alpha.as_ptr(),
                                self.d_dn_beta.as_ptr(),
                                dn.ssm_dt_bias.as_f32_ptr(),
                                dn.ssm_a.as_f32_ptr(),
                                dn.ssm_norm.as_f32_ptr(),
                                dn_state,
                                state_f16_i32,
                                self.d_dn_core_out.as_ptr() as *mut f32,
                                1,
                                self.eps,
                                1,
                                st,
                            )
                        },
                        "qwen4m_deltanet_decode(graph)",
                    )?;
                    let out_f32_q8 = if wants_fast32_q8_1(dn.ssm_out.dtype) {
                        hip_check(
                            unsafe {
                                qwen4_quantize_x_q8_1(
                                    self.d_dn_core_out.as_ptr(),
                                    self.d_x_q8_fast32.as_ptr() as *mut c_void,
                                    1,
                                    self.dn_val_dim as i32,
                                    st,
                                )
                            },
                            "qwen4_quantize_x_q8_1(ssm_out_graph)",
                        )?;
                        Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
                    } else {
                        None
                    };
                    dispatch_gemm(
                        &dn.ssm_out,
                        self.d_dn_core_out.as_ptr(),
                        None,
                        out_f32_q8,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_block_out.as_ptr() as *mut f32,
                        1,
                        embd_i32,
                        self.dn_val_dim as i32,
                        0,
                        st,
                        "gemm(ssm_out_graph)",
                    )?;
                }

                Qwen4AttnKind::Qsa(qsa) => {
                    dispatch_qsa_qkv(
                        qsa,
                        self.d_mixed.as_ptr(),
                        attn_grp,
                        attn_f32,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_qsa_q_full.as_ptr() as *mut f32,
                        self.d_qsa_k.as_ptr() as *mut f32,
                        self.d_qsa_v.as_ptr() as *mut f32,
                        1,
                        embd_i32,
                        self.qsa_q_full_dim as i32,
                        self.qsa_kv_dim as i32,
                        st,
                    )?;
                    dispatch_gemm(
                        &qsa.indexer_q_proj,
                        self.d_mixed.as_ptr(),
                        None,
                        None,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_idx_q.as_ptr() as *mut f32,
                        1,
                        self.idx_q_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(indexer.q_proj_graph)",
                    )?;
                    dispatch_gemm(
                        &qsa.indexer_k_proj,
                        self.d_mixed.as_ptr(),
                        None,
                        None,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_idx_k.as_ptr() as *mut f32,
                        1,
                        self.idx_head_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(indexer.k_proj_graph)",
                    )?;

                    let k_cache = unsafe {
                        (self.qsa_k_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.kv_layer_stride_bytes)
                            as *mut c_void
                    };
                    let v_cache = unsafe {
                        (self.qsa_v_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.kv_layer_stride_bytes)
                            as *mut c_void
                    };
                    let idx_cache = unsafe {
                        (self.qsa_idx_k_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.idx_layer_stride_bytes)
                            as *mut c_void
                    };
                    let idx_tail = unsafe {
                        (self.qsa_idx_tail.as_ptr() as *mut f32)
                            .add(qsa.qsa_idx * 3 * self.idx_head_dim)
                    };

                    if self.kv_type == KvCacheType::TurboQuant4 {
                        hip_check(
                            unsafe {
                                qwen4m_turbo4_qsa_prep_and_store_graph(
                                    self.d_qsa_q_full.as_ptr(),
                                    self.d_qsa_k.as_ptr(),
                                    self.d_qsa_v.as_ptr(),
                                    qsa.attn_q_norm.as_f32_ptr(),
                                    qsa.attn_k_norm.as_f32_ptr(),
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
                            "qwen4m_turbo4_qsa_prep_and_store_graph",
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
                                    qsa.indexer_q_norm.as_f32_ptr(),
                                    qsa.indexer_k_norm.as_f32_ptr(),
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
                            "qwen4m_qsa_prep_and_store_graph(idx_only)",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                qwen4m_qsa_prep_and_store_graph(
                                    self.d_qsa_q_full.as_ptr(),
                                    self.d_qsa_k.as_ptr(),
                                    self.d_qsa_v.as_ptr(),
                                    qsa.attn_q_norm.as_f32_ptr(),
                                    qsa.attn_k_norm.as_f32_ptr(),
                                    std::ptr::null(),
                                    self.d_qsa_q_rot.as_ptr() as *mut f32,
                                    self.d_qsa_gate.as_ptr() as *mut f32,
                                    k_cache,
                                    v_cache,
                                    self.d_idx_q.as_ptr(),
                                    self.d_idx_k.as_ptr(),
                                    qsa.indexer_q_norm.as_f32_ptr(),
                                    qsa.indexer_k_norm.as_f32_ptr(),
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
                            "qwen4m_qsa_prep_and_store_graph",
                        )?;
                    }

                    let (sel_ptr, nsel_ptr) = if key.use_sparse {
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
                            "qwen4m_qsa_indexer_topk_graph",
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
                                    key.fixed_n_splits,
                                    st,
                                )
                            },
                            "qwen4m_turbo4_qsa_sparse_attn_graph",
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
                                    key.fixed_n_splits,
                                    st,
                                )
                            },
                            "qwen4m_qsa_sparse_attn_graph",
                        )?;
                    }

                    let out_f32_q8 = if wants_fast32_q8_1(qsa.attn_output.dtype) {
                        hip_check(
                            unsafe {
                                qwen4_quantize_x_q8_1(
                                    self.d_qsa_attn_out.as_ptr(),
                                    self.d_x_q8_fast32.as_ptr() as *mut c_void,
                                    1,
                                    self.qsa_q_dim as i32,
                                    st,
                                )
                            },
                            "qwen4_quantize_x_q8_1(attn_output_graph)",
                        )?;
                        Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
                    } else {
                        None
                    };
                    dispatch_gemm(
                        &qsa.attn_output,
                        self.d_qsa_attn_out.as_ptr(),
                        None,
                        out_f32_q8,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_block_out.as_ptr() as *mut f32,
                        1,
                        embd_i32,
                        self.qsa_q_dim as i32,
                        0,
                        st,
                        "gemm(attn_output_graph)",
                    )?;
                }
            }

            let ffn_q8_target = if layer.moe.ffn_gate_exps.dtype == GgmlType::Q8_0
                || layer.moe.ffn_gate_shexp.dtype == GgmlType::Q8_0
            {
                HcQ8Target::Group128
            } else if wants_fast32_q8_1(layer.moe.ffn_gate_exps.dtype) {
                HcQ8Target::Fast32
            } else {
                HcQ8Target::None
            };
            let inj_next = inj_cur ^ 1;
            let (ffn_grp, ffn_f32) = launch_hc_combine_and_mix(
                &layer.hc_ffn,
                self.d_res_hc.as_ptr() as *mut f32,
                Some((
                    self.d_block_out.as_ptr(),
                    self.d_inject_w[inj_cur].as_ptr(),
                )),
                self.d_mixed.as_ptr() as *mut f32,
                ffn_q8_target,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_x_q8_fast32.as_ptr() as *mut c_void,
                self.d_inject_w[inj_next].as_ptr() as *mut f32,
                self.d_hc_ws.as_ptr() as *mut c_void,
                1,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            inj_cur = inj_next;

            dispatch_moe_block(
                &layer.moe,
                self.d_mixed.as_ptr(),
                ffn_grp,
                ffn_f32,
                self.d_block_out.as_ptr() as *mut f32,
                &moe_sc,
                1,
                embd_i32,
                self.n_experts as i32,
                self.n_experts_used as i32,
                self.moe_ff as i32,
                self.shexp_ff as i32,
                st,
            )?;
            pending_combine = true;
        }

        // Fused L39 FFN HC Combine (in-place -> exact post-L39 d_res_hc!) + Output HC collapse + LM Head
        let emit_q8 = weights.output_weight.dtype == GgmlType::Q8_0;
        let final_comb = if pending_combine {
            Some((
                self.d_block_out.as_ptr(),
                self.d_inject_w[inj_cur].as_ptr(),
            ))
        } else {
            None
        };
        let out_q8 = launch_hc_combine_and_output_mix(
            &weights.output_hc,
            self.d_res_hc.as_ptr() as *mut f32,
            final_comb,
            self.d_mixed.as_ptr() as *mut f32,
            emit_q8,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_hc_ws.as_ptr() as *mut c_void,
            1,
            hc_i32,
            embd_i32,
            hc_lr_i32,
            self.eps,
            st,
        )?;
        if self.n_layers > 0 {
            self.launch_draft_capture_if_needed(self.n_layers - 1, 1, key.capture_draft, st)?;
        }
        let logits_ptr = if key.need_logits {
            self.d_logits.as_ptr() as *mut f32
        } else {
            std::ptr::null_mut()
        };
        dispatch_lm_head(
            &weights.output_weight,
            self.d_mixed.as_ptr(),
            out_q8,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            logits_ptr,
            self.d_argmax_ids.as_ptr() as *mut u32,
            self.d_argmax_vals.as_ptr() as *mut f32,
            self.d_lm_ws.as_ptr() as *mut c_void,
            1,
            self.vocab as i32,
            embd_i32,
            st,
        )
    }

    /// Launches a SINGLE full-40L graphable linear-verify body (`M = 1..=MAX_VERIFY_M`) for MTP!
    /// - Reads `d_step_pos` and `d_step_tokens` on GPU (zero host launches/syncs during replay!)
    /// - Ping-pong DeltaNet decode: reads `dn_buf_idx` (untouched!), writes post-`M` state to `dn_buf_idx ^ 1`
    ///   so full-accept (`L == M`) commits in `0.00 ms` via a host pointer flip!
    /// - Fuses 79/80 HC combine+mix transitions (updating `d_res_hc` in place for MTP commit!).
    fn launch_verify_graph_body(
        &self,
        weights: &Qwen4Weights,
        key: VerifyGraphKey,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let m = key.m;
        let m_i32 = m as i32;
        let embd_i32 = self.embd as i32;
        let hc_i32 = self.hc_count as i32;
        let hc_lr_i32 = self.hc_low_rank as i32;
        let state_f16_i32 = if self.dn_state_is_f16 { 1 } else { 0 };
        let use_sparse_i32 = if key.use_sparse { 1 } else { 0 };
        let moe_sc = self.moe_scratch(m);

        // 0. GPU Token Embedding + GPU PLE Gather (read-only d_ple_hist!)
        if let Some(tok_w) = weights.token_embd_gpu {
            hip_check(
                unsafe {
                    qwen4m_token_embd_gather(
                        tok_w.dev_ptr,
                        tok_w.dtype_id(),
                        self.d_step_tokens.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        m_i32,
                        hc_i32,
                        embd_i32,
                        self.vocab as i32,
                        st,
                    )
                },
                "qwen4m_token_embd_gather(verify_graph)",
            )?;
        } else {
            hip_check(
                unsafe {
                    qwen4m_hc_init_from_embd(
                        self.d_embd_in.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        m_i32,
                        hc_i32,
                        embd_i32,
                        st,
                    )
                },
                "qwen4m_hc_init_from_embd(verify_graph)",
            )?;
        }

        if key.gpu_ple {
            let ple_w = weights.ple_gpu.unwrap();
            hip_check(
                unsafe {
                    qwen4m_ple_ngram_gather(
                        ple_w.dev_ptr,
                        ple_w.dtype_id(),
                        self.d_ple_multipliers.as_ptr(),
                        self.d_ple_vocab_sizes.as_ptr(),
                        self.d_ple_offsets.as_ptr(),
                        self.d_step_tokens.as_ptr(),
                        self.d_ple_hist.as_ptr() as *mut u32,
                        self.d_ple_emb.as_ptr() as *mut f32,
                        m_i32,
                        self.ple_eos_token_id,
                        0, // update_hist = 0 (rollback-safe!)
                        st,
                    )
                },
                "qwen4m_ple_ngram_gather(verify_graph)",
            )?;
        }

        let dn_state_in_base = self.dn_buf_ptr(key.dn_buf_idx);
        let dn_state_out_base = self.dn_buf_ptr(key.dn_buf_idx ^ 1);
        let mut pending_combine = false;
        let mut inj_cur: usize = 0;

        for layer in &weights.layers {
            if let Some(ple) = &layer.ple {
                if pending_combine {
                    hip_check(
                        unsafe {
                            qwen4m_hc_combine(
                                self.d_res_hc.as_ptr() as *mut f32,
                                self.d_block_out.as_ptr(),
                                self.d_inject_w[inj_cur].as_ptr(),
                                m_i32,
                                hc_i32,
                                embd_i32,
                                st,
                            )
                        },
                        "qwen4m_hc_combine(pre_ple_verify_graph)",
                    )?;
                    pending_combine = false;
                }
                if layer.layer_idx > 0 {
                    self.launch_draft_capture_if_needed(
                        layer.layer_idx - 1,
                        m_i32,
                        key.capture_draft,
                        st,
                    )?;
                }
                hip_check(
                    unsafe {
                        qwen4m_ple_forward(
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
                            self.ple_conv_hist.as_ptr() as *mut f32,
                            self.d_res_hc.as_ptr() as *mut f32,
                            self.d_ple_norm_verify.as_ptr() as *mut f32,
                            self.d_ple_ws.as_ptr() as *mut c_void,
                            m_i32,
                            hc_i32,
                            embd_i32,
                            self.ple_conv_kernel as i32,
                            self.ple_conv_dilation as i32,
                            self.eps,
                            0, // update_hist = 0
                            st,
                        )
                    },
                    "qwen4m_ple_forward(verify_graph)",
                )?;
            }

            let attn_q8_target = match &layer.attn {
                Qwen4AttnKind::DeltaNet(dn) => select_hc_q8_target_for_dense(dn.attn_qkv.dtype),
                Qwen4AttnKind::Qsa(qsa) => select_hc_q8_target_for_dense(qsa.attn_q.dtype),
            };
            let prev_comb = if pending_combine {
                Some((
                    self.d_block_out.as_ptr(),
                    self.d_inject_w[inj_cur].as_ptr(),
                ))
            } else {
                None
            };
            let inj_next = inj_cur ^ 1;
            let (attn_grp, attn_f32) = launch_hc_combine_and_mix(
                &layer.hc_attn,
                self.d_res_hc.as_ptr() as *mut f32,
                prev_comb,
                self.d_mixed.as_ptr() as *mut f32,
                attn_q8_target,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_x_q8_fast32.as_ptr() as *mut c_void,
                self.d_inject_w[inj_next].as_ptr() as *mut f32,
                self.d_hc_ws.as_ptr() as *mut c_void,
                m_i32,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            inj_cur = inj_next;
            if layer.layer_idx > 0 && layer.ple.is_none() {
                self.launch_draft_capture_if_needed(
                    layer.layer_idx - 1,
                    m_i32,
                    key.capture_draft,
                    st,
                )?;
            }

            match &layer.attn {
                Qwen4AttnKind::DeltaNet(dn) => {
                    let qkv_dst = unsafe {
                        (self.d_dn_qkv_verify.as_ptr() as *mut f32)
                            .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_conv_dim)
                    };
                    let conv_dst = unsafe {
                        (self.d_dn_conv_out_verify.as_ptr() as *mut f32)
                            .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_conv_dim)
                    };
                    let alpha_dst = unsafe {
                        (self.d_dn_alpha_verify.as_ptr() as *mut f32)
                            .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_v_heads)
                    };
                    let beta_dst = unsafe {
                        (self.d_dn_beta_verify.as_ptr() as *mut f32)
                            .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_v_heads)
                    };
                    dispatch_deltanet_in_proj(
                        dn,
                        self.d_mixed.as_ptr(),
                        attn_grp,
                        attn_f32,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        qkv_dst,
                        self.d_dn_gate.as_ptr() as *mut f32,
                        beta_dst,
                        alpha_dst,
                        m_i32,
                        embd_i32,
                        self.dn_conv_dim as i32,
                        self.dn_val_dim as i32,
                        self.dn_v_heads as i32,
                        st,
                    )?;
                    let conv_hist = unsafe {
                        (self.dn_conv_hist.as_ptr() as *mut f32)
                            .add(dn.deltanet_idx * 3 * self.dn_conv_dim)
                    };
                    let dn_state_in = unsafe {
                        dn_state_in_base.add(dn.deltanet_idx * self.dn_state_layer_bytes)
                            as *const c_void
                    };
                    let dn_state_out = unsafe {
                        dn_state_out_base.add(dn.deltanet_idx * self.dn_state_layer_bytes)
                            as *mut c_void
                    };
                    hip_check(
                        unsafe {
                            qwen4m_deltanet_conv1d_decode(
                                qkv_dst as *const f32,
                                dn.ssm_conv1d.as_f32_ptr(),
                                conv_hist,
                                conv_dst,
                                self.dn_conv_dim as i32,
                                m_i32,
                                0, // update_hist = 0
                                st,
                            )
                        },
                        "qwen4m_deltanet_conv1d_decode(verify_graph)",
                    )?;
                    hip_check(
                        unsafe {
                            qwen4m_deltanet_decode_pingpong(
                                conv_dst as *const f32,
                                self.d_dn_gate.as_ptr(),
                                alpha_dst as *const f32,
                                beta_dst as *const f32,
                                dn.ssm_dt_bias.as_f32_ptr(),
                                dn.ssm_a.as_f32_ptr(),
                                dn.ssm_norm.as_f32_ptr(),
                                dn_state_in,
                                dn_state_out,
                                state_f16_i32,
                                self.d_dn_core_out.as_ptr() as *mut f32,
                                m_i32,
                                self.eps,
                                st,
                            )
                        },
                        "qwen4m_deltanet_decode_pingpong(verify_graph)",
                    )?;
                    let out_f32_q8 = if wants_fast32_q8_1(dn.ssm_out.dtype) {
                        hip_check(
                            unsafe {
                                qwen4_quantize_x_q8_1(
                                    self.d_dn_core_out.as_ptr(),
                                    self.d_x_q8_fast32.as_ptr() as *mut c_void,
                                    m_i32,
                                    self.dn_val_dim as i32,
                                    st,
                                )
                            },
                            "qwen4_quantize_x_q8_1(ssm_out_verify_graph)",
                        )?;
                        Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
                    } else {
                        None
                    };
                    dispatch_gemm(
                        &dn.ssm_out,
                        self.d_dn_core_out.as_ptr(),
                        None,
                        out_f32_q8,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_block_out.as_ptr() as *mut f32,
                        m_i32,
                        embd_i32,
                        self.dn_val_dim as i32,
                        0,
                        st,
                        "gemm(ssm_out_verify_graph)",
                    )?;
                }

                Qwen4AttnKind::Qsa(qsa) => {
                    dispatch_qsa_qkv(
                        qsa,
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
                    let idx_k_dst = unsafe {
                        (self.d_qsa_idx_raw_verify.as_ptr() as *mut f32)
                            .add(qsa.qsa_idx * MAX_VERIFY_M * self.idx_head_dim)
                    };
                    dispatch_gemm(
                        &qsa.indexer_q_proj,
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
                        "gemm(indexer.q_proj_verify_graph)",
                    )?;
                    dispatch_gemm(
                        &qsa.indexer_k_proj,
                        self.d_mixed.as_ptr(),
                        None,
                        None,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        idx_k_dst,
                        m_i32,
                        self.idx_head_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(indexer.k_proj_verify_graph)",
                    )?;

                    let k_cache = unsafe {
                        (self.qsa_k_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.kv_layer_stride_bytes)
                            as *mut c_void
                    };
                    let v_cache = unsafe {
                        (self.qsa_v_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.kv_layer_stride_bytes)
                            as *mut c_void
                    };
                    let idx_cache = unsafe {
                        (self.qsa_idx_k_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.idx_layer_stride_bytes)
                            as *mut c_void
                    };
                    let idx_tail = unsafe {
                        (self.qsa_idx_tail.as_ptr() as *mut f32)
                            .add(qsa.qsa_idx * 3 * self.idx_head_dim)
                    };

                    if self.kv_type == KvCacheType::TurboQuant4 {
                        hip_check(
                            unsafe {
                                qwen4m_turbo4_qsa_prep_and_store_verify_graph(
                                    self.d_qsa_q_full.as_ptr(),
                                    self.d_qsa_k.as_ptr(),
                                    self.d_qsa_v.as_ptr(),
                                    qsa.attn_q_norm.as_f32_ptr(),
                                    qsa.attn_k_norm.as_f32_ptr(),
                                    std::ptr::null(),
                                    self.d_tq_params.as_ptr(),
                                    self.d_qsa_q_rot.as_ptr() as *mut f32,
                                    self.d_qsa_q_proj.as_ptr() as *mut f32,
                                    self.d_qsa_gate.as_ptr() as *mut f32,
                                    k_cache,
                                    v_cache,
                                    self.d_step_pos.as_ptr(),
                                    m_i32,
                                    self.eps,
                                    st,
                                )
                            },
                            "qwen4m_turbo4_qsa_prep_and_store_verify_graph",
                        )?;
                        hip_check(
                            unsafe {
                                qwen4m_qsa_prep_and_store_verify_graph(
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
                                    idx_k_dst as *const f32,
                                    qsa.indexer_q_norm.as_f32_ptr(),
                                    qsa.indexer_k_norm.as_f32_ptr(),
                                    self.d_idx_q_rot.as_ptr() as *mut f32,
                                    idx_cache,
                                    idx_tail,
                                    QWEN4M_KV_F16,
                                    self.idx_kv_code,
                                    m_i32,
                                    self.d_step_pos.as_ptr(),
                                    self.eps,
                                    0, // update_tail = 0 (rollback-safe!)
                                    st,
                                )
                            },
                            "qwen4m_qsa_prep_and_store_verify_graph(idx_only)",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                qwen4m_qsa_prep_and_store_verify_graph(
                                    self.d_qsa_q_full.as_ptr(),
                                    self.d_qsa_k.as_ptr(),
                                    self.d_qsa_v.as_ptr(),
                                    qsa.attn_q_norm.as_f32_ptr(),
                                    qsa.attn_k_norm.as_f32_ptr(),
                                    std::ptr::null(),
                                    self.d_qsa_q_rot.as_ptr() as *mut f32,
                                    self.d_qsa_gate.as_ptr() as *mut f32,
                                    k_cache,
                                    v_cache,
                                    self.d_idx_q.as_ptr(),
                                    idx_k_dst as *const f32,
                                    qsa.indexer_q_norm.as_f32_ptr(),
                                    qsa.indexer_k_norm.as_f32_ptr(),
                                    self.d_idx_q_rot.as_ptr() as *mut f32,
                                    idx_cache,
                                    idx_tail,
                                    self.kv_code,
                                    self.idx_kv_code,
                                    m_i32,
                                    self.d_step_pos.as_ptr(),
                                    self.eps,
                                    0, // update_tail = 0 (rollback-safe!)
                                    st,
                                )
                            },
                            "qwen4m_qsa_prep_and_store_verify_graph",
                        )?;
                    }

                    let (sel_ptr, nsel_ptr) = if key.use_sparse {
                        hip_check(
                            unsafe {
                                qwen4m_qsa_indexer_topk_verify_graph(
                                    self.d_idx_q_rot.as_ptr(),
                                    idx_cache as *const c_void,
                                    self.d_qsa_sel_blocks.as_ptr() as *mut i32,
                                    self.d_qsa_n_selected.as_ptr() as *mut i32,
                                    self.d_qsa_idx_ws.as_ptr() as *mut c_void,
                                    self.idx_kv_code,
                                    m_i32,
                                    self.d_step_pos.as_ptr(),
                                    self.idx_top_k_blocks as i32,
                                    st,
                                )
                            },
                            "qwen4m_qsa_indexer_topk_verify_graph",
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
                                qwen4m_turbo4_qsa_sparse_attn_verify_graph(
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
                                    m_i32,
                                    self.idx_top_k_blocks as i32,
                                    use_sparse_i32,
                                    key.fixed_n_splits,
                                    st,
                                )
                            },
                            "qwen4m_turbo4_qsa_sparse_attn_verify_graph",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                qwen4m_qsa_sparse_attn_verify_graph(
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
                                    self.d_step_pos.as_ptr(),
                                    self.idx_top_k_blocks as i32,
                                    use_sparse_i32,
                                    key.fixed_n_splits,
                                    st,
                                )
                            },
                            "qwen4m_qsa_sparse_attn_verify_graph",
                        )?;
                    }

                    let out_f32_q8 = if wants_fast32_q8_1(qsa.attn_output.dtype) {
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
                            "qwen4_quantize_x_q8_1(attn_output_verify_graph)",
                        )?;
                        Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
                    } else {
                        None
                    };
                    dispatch_gemm(
                        &qsa.attn_output,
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
                        "gemm(attn_output_verify_graph)",
                    )?;
                }
            }

            let ffn_q8_target = if layer.moe.ffn_gate_exps.dtype == GgmlType::Q8_0
                || layer.moe.ffn_gate_shexp.dtype == GgmlType::Q8_0
            {
                HcQ8Target::Group128
            } else if wants_fast32_q8_1(layer.moe.ffn_gate_exps.dtype) {
                HcQ8Target::Fast32
            } else {
                HcQ8Target::None
            };
            let inj_next = inj_cur ^ 1;
            let (ffn_grp, ffn_f32) = launch_hc_combine_and_mix(
                &layer.hc_ffn,
                self.d_res_hc.as_ptr() as *mut f32,
                Some((
                    self.d_block_out.as_ptr(),
                    self.d_inject_w[inj_cur].as_ptr(),
                )),
                self.d_mixed.as_ptr() as *mut f32,
                ffn_q8_target,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_x_q8_fast32.as_ptr() as *mut c_void,
                self.d_inject_w[inj_next].as_ptr() as *mut f32,
                self.d_hc_ws.as_ptr() as *mut c_void,
                m_i32,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            inj_cur = inj_next;

            dispatch_moe_block(
                &layer.moe,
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
            pending_combine = true;
        }

        // Fused L39 FFN HC Combine (updates d_res_hc [M, 8192] IN PLACE for MTP!) + Output HC + LM Head!
        let emit_q8 = weights.output_weight.dtype == GgmlType::Q8_0;
        let final_comb = if pending_combine {
            Some((
                self.d_block_out.as_ptr(),
                self.d_inject_w[inj_cur].as_ptr(),
            ))
        } else {
            None
        };
        let out_q8 = launch_hc_combine_and_output_mix(
            &weights.output_hc,
            self.d_res_hc.as_ptr() as *mut f32,
            final_comb,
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
        if self.n_layers > 0 {
            self.launch_draft_capture_if_needed(
                self.n_layers - 1,
                m_i32,
                key.capture_draft,
                st,
            )?;
        }
        let logits_ptr = if key.need_logits {
            self.d_logits.as_ptr() as *mut f32
        } else {
            std::ptr::null_mut()
        };
        dispatch_lm_head(
            &weights.output_weight,
            self.d_mixed.as_ptr(),
            out_q8,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            logits_ptr,
            self.d_argmax_ids.as_ptr() as *mut u32,
            self.d_argmax_vals.as_ptr() as *mut f32,
            self.d_lm_ws.as_ptr() as *mut c_void,
            m_i32,
            self.vocab as i32,
            embd_i32,
            st,
        )
    }

    /// Launches a graphable verify-prefix commit body for contiguous slot 0 (reads `d_step_pos` on GPU).
    /// When `key.skip_dn_state == true` (full accept `L == M`), skips the 62.9 MB DeltaNet state
    /// commit completely (host flips `dn_active_buf ^= 1` in `0.00 ms`!).
    fn launch_commit_graph_body(
        &self,
        key: CommitGraphKey,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let l_i32 = key.l as i32;
        let state_f16_i32 = if self.dn_state_is_f16 { 1 } else { 0 };
        let state_layer_elems = self.dn_state_layer_bytes / if self.dn_state_is_f16 { 2 } else { 4 };

        if self.n_dn_layers > 0 {
            hip_check(
                unsafe {
                    qwen4m_deltanet_conv1d_commit_batched(
                        self.dn_conv_hist.as_ptr() as *mut f32,
                        self.d_dn_qkv_verify.as_ptr(),
                        self.n_dn_layers as i32,
                        self.dn_conv_dim as i32,
                        3 * self.dn_conv_dim,
                        MAX_VERIFY_M * self.dn_conv_dim,
                        l_i32,
                        st,
                    )
                },
                "qwen4m_deltanet_conv1d_commit_batched(graph)",
            )?;
            if !key.skip_dn_state {
                let dn_state_slot = self.dn_buf_ptr(key.dn_buf_idx) as *mut c_void;
                hip_check(
                    unsafe {
                        qwen4m_deltanet_state_commit_batched(
                            self.d_dn_conv_out_verify.as_ptr(),
                            self.d_dn_alpha_verify.as_ptr(),
                            self.d_dn_beta_verify.as_ptr(),
                            self.d_dn_ssm_dt_ptrs.as_ptr() as *const *const f32,
                            self.d_dn_ssm_a_ptrs.as_ptr() as *const *const f32,
                            dn_state_slot,
                            state_f16_i32,
                            self.n_dn_layers as i32,
                            MAX_VERIFY_M * self.dn_conv_dim,
                            MAX_VERIFY_M * self.dn_v_heads,
                            state_layer_elems,
                            l_i32,
                            self.eps,
                            st,
                        )
                    },
                    "qwen4m_deltanet_state_commit_batched(graph)",
                )?;
            }
        }

        if self.has_ple {
            if key.gpu_ple {
                hip_check(
                    unsafe {
                        qwen4m_ple_hist_commit(
                            self.d_ple_hist.as_ptr() as *mut u32,
                            self.d_verify_tokens.as_ptr(),
                            l_i32,
                            st,
                        )
                    },
                    "qwen4m_ple_hist_commit(graph)",
                )?;
            }
            hip_check(
                unsafe {
                    qwen4m_ple_conv_commit(
                        self.ple_conv_hist.as_ptr() as *mut f32,
                        self.d_ple_norm_verify.as_ptr(),
                        self.hc_dim as i32,
                        self.ple_conv_hist_len as i32,
                        l_i32,
                        st,
                    )
                },
                "qwen4m_ple_conv_commit(graph)",
            )?;
        }

        for qsa_idx in 0..self.n_qsa_layers {
            let tail = unsafe {
                (self.qsa_idx_tail.as_ptr() as *mut f32).add(qsa_idx * 3 * self.idx_head_dim)
            };
            let raw = unsafe {
                self.d_qsa_idx_raw_verify
                    .as_ptr()
                    .add(qsa_idx * MAX_VERIFY_M * self.idx_head_dim)
            };
            hip_check(
                unsafe {
                    qwen4m_qsa_idx_tail_commit_graph(
                        tail,
                        raw,
                        self.d_step_pos.as_ptr(),
                        l_i32,
                        st,
                    )
                },
                "qwen4m_qsa_idx_tail_commit_graph",
            )?;
        }
        Ok(())
    }

    /// Launches ONE chunk (`m <= prefill_cap`) of prefill (contiguous or paged).
    /// When `eval_last_lm_head == true`, computes LM head on the final token `m - 1`.
    /// Leaves `self.d_res_hc [m, hc_dim]` intact on GPU for immediate MTP feeding!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_chunk(
        &mut self,
        weights: &Qwen4Weights,
        tokens: &[u32],
        base_pos: usize,
        slot: usize,
        paged_bt_opt: Option<&[u32]>,
        eval_last_lm_head: bool,
        need_logits: bool,
        stream: &HipStream,
        mut parity_out: Option<&mut Qwen4ParityCapture>,
    ) -> Result<Option<(u32, Option<Vec<f32>>)>, String> {
        let m = tokens.len();
        if m == 0 || m > self.prefill_cap {
            return Err(format!(
                "forward_prefill_chunk: m={} out of range 1..={}",
                m, self.prefill_cap
            ));
        }
        if base_pos + m > self.ctx_size {
            return Err(format!(
                "Context length overflow: base_pos({}) + m({}) > ctx_size({})",
                base_pos, m, self.ctx_size
            ));
        }

        self.stage_inputs_async(weights, tokens, slot, true, stream)?;
        let bt_ptr = if let Some(bt) = paged_bt_opt {
            self.upload_single_block_table(bt, stream)?;
            Some(self.d_single_block_table.as_ptr())
        } else {
            None
        };

        let capture_draft = self.draft_capture_active();
        self.launch_single_seq_layers(
            weights,
            m,
            base_pos,
            slot,
            m > 1,
            true,
            false,
            capture_draft,
            bt_ptr,
            stream,
            parity_out.as_deref_mut(),
        )?;

        if !self.is_paged_pool && slot == 0 {
            self.n_past = base_pos + m;
        }

        if !eval_last_lm_head {
            return Ok(None);
        }

        let st = stream.raw();
        let last_hc_ptr = unsafe { self.d_res_hc.as_ptr().add((m - 1) * self.hc_dim) };
        let emit_q8 = weights.output_weight.dtype == GgmlType::Q8_0;
        let out_q8 = launch_output_hc_mix(
            &weights.output_hc,
            last_hc_ptr,
            self.d_mixed.as_ptr() as *mut f32,
            emit_q8,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_hc_ws.as_ptr() as *mut c_void,
            1,
            self.hc_count as i32,
            self.embd as i32,
            self.hc_low_rank as i32,
            self.eps,
            st,
        )?;

        let want_logits = need_logits || parity_out.is_some();
        let logits_ptr = if want_logits {
            self.d_logits.as_ptr() as *mut f32
        } else {
            std::ptr::null_mut()
        };
        dispatch_lm_head(
            &weights.output_weight,
            self.d_mixed.as_ptr(),
            out_q8,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            logits_ptr,
            self.d_argmax_ids.as_ptr() as *mut u32,
            self.d_argmax_vals.as_ptr() as *mut f32,
            self.d_lm_ws.as_ptr() as *mut c_void,
            1,
            self.vocab as i32,
            self.embd as i32,
            st,
        )?;

        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.pinned_argmax_id.as_mut_slice().as_mut_ptr() as *mut c_void,
                    self.d_argmax_ids.as_ptr() as *const c_void,
                    4,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    st,
                ),
                "d2h(argmax_id)",
            )?;
            if want_logits {
                hip_check(
                    hipMemcpyAsync(
                        self.pinned_logits.as_mut_slice().as_mut_ptr() as *mut c_void,
                        self.d_logits.as_ptr() as *const c_void,
                        self.vocab * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "d2h(logits)",
                )?;
            }
        }
        stream.sync()?;

        let argmax_id = self.pinned_argmax_id.as_slice()[0];
        let logits_opt = if want_logits {
            let v = self.pinned_logits.as_slice()[..self.vocab].to_vec();
            if let Some(pcap) = parity_out {
                pcap.prefill_last_logits = Some(Qwen4LogitsSummary::from_logits(&v));
            }
            if need_logits {
                Some(v)
            } else {
                None
            }
        } else {
            None
        };

        Ok(Some((argmax_id, logits_opt)))
    }

    /// Serial `M = 1` contiguous decode step using a SINGLE replayable full-40L HIP Graph!
    pub fn forward_decode_m1(
        &mut self,
        weights: &Qwen4Weights,
        token: u32,
        need_logits: bool,
        stream: &HipStream,
    ) -> Result<(u32, Option<Vec<f32>>), String> {
        let pos = self.n_past;
        if pos >= self.ctx_size {
            return Err(format!(
                "Context length overflow at decode pos {} >= ctx_size {}",
                pos, self.ctx_size
            ));
        }

        // Stage token/pos (and host PLE if PLE_NVME) via double-buffered pinned H2D
        let hslot = self.h2d_slot;
        if self.h2d_recorded[hslot] {
            self.ev_h2d[hslot].sync()?;
        }
        let st = stream.raw();
        self.pinned_step_pos[hslot].as_mut_slice()[0] = pos as i32;
        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.d_step_pos.as_mut_ptr() as *mut c_void,
                    self.pinned_step_pos[hslot].as_slice().as_ptr() as *const c_void,
                    4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "hipMemcpyAsync(d_step_pos)",
            )?;
        }
        if self.gpu_token_embd {
            self.pinned_tokens[hslot].as_mut_slice()[0] = token;
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_step_tokens.as_mut_ptr() as *mut c_void,
                        self.pinned_tokens[hslot].as_slice().as_ptr() as *const c_void,
                        4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "hipMemcpyAsync(d_step_tokens m1)",
                )?;
            }
        } else {
            weights
                .token_embd_host
                .embed_tokens_into(&[token], &mut self.pinned_embd[hslot].as_mut_slice()[..self.embd]);
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_embd_in.as_mut_ptr() as *mut c_void,
                        self.pinned_embd[hslot].as_slice().as_ptr() as *const c_void,
                        self.embd * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "hipMemcpyAsync(d_embd_in m1)",
                )?;
            }
        }
        if self.has_ple && !self.gpu_ple {
            let ple_tbl = weights
                .ple_table_host
                .as_ref()
                .ok_or_else(|| "Missing host PleTable".to_string())?;
            let prev = self.ple_prev_tokens_pool[0];
            ple_tbl.gather_single_into(
                &prev,
                token,
                &mut self.pinned_ple[hslot].as_mut_slice()[..self.ple_total_dim],
            );
            advance_host_ple_hist(&mut self.ple_prev_tokens_pool[0], &[token]);
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_ple_emb.as_mut_ptr() as *mut c_void,
                        self.pinned_ple[hslot].as_slice().as_ptr() as *const c_void,
                        self.ple_total_dim * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "hipMemcpyAsync(d_ple_emb m1)",
                )?;
            }
        }
        self.ev_h2d[hslot].record(stream)?;
        self.h2d_recorded[hslot] = true;
        self.h2d_slot ^= 1;

        let use_sparse = (pos + 1) > (self.idx_top_k_blocks * 4 + 3);
        let fixed_n_splits = 16;
        let key = DecodeGraphKey {
            need_logits,
            use_sparse,
            fixed_n_splits,
            gpu_ple: self.gpu_ple,
            dn_buf_idx: self.dn_active_buf,
            capture_draft: self.draft_capture_active(),
        };

        if self.graphs_enabled {
            if !self.decode_graphs.contains_key(&key) {
                stream.sync()?;
                let exec = HipGraphExec::capture(stream, || {
                    self.launch_m1_graph_body(weights, key, stream)
                })?;
                self.decode_graphs.insert(key, exec);
            }
            self.decode_graphs.get(&key).unwrap().launch(stream)?;
        } else {
            self.launch_m1_graph_body(weights, key, stream)?;
        }

        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.pinned_argmax_id.as_mut_slice().as_mut_ptr() as *mut c_void,
                    self.d_argmax_ids.as_ptr() as *const c_void,
                    4,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    st,
                ),
                "d2h(argmax_id m1)",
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
                    "d2h(logits m1)",
                )?;
            }
        }
        stream.sync()?;
        self.n_past = pos + 1;

        let argmax = self.pinned_argmax_id.as_slice()[0];
        let logits_opt = if need_logits {
            Some(self.pinned_logits.as_slice()[..self.vocab].to_vec())
        } else {
            None
        };
        Ok((argmax, logits_opt))
    }

    /// Rollback-safe linear verification pass (`M = 1..=MAX_VERIFY_M`) for Native 1L MTP!
    /// Never mutates recurrent state (DeltaNet S/conv, PLE hist/conv, QSA idx tail).
    /// Leaves `self.d_res_hc [M, hc_dim]` intact on GPU for immediate MTP commit/sync!
    pub fn forward_verify_linear(
        &mut self,
        weights: &Qwen4Weights,
        tokens: &[u32],
        base_pos: usize,
        slot: usize,
        paged_bt_opt: Option<&[u32]>,
        need_logits: bool,
        stream: &HipStream,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), String> {
        let m = tokens.len();
        if m == 0 || m > MAX_VERIFY_M {
            return Err(format!(
                "forward_verify_linear: m={} out of range 1..={}",
                m, MAX_VERIFY_M
            ));
        }
        if base_pos + m > self.ctx_size {
            return Err(format!(
                "Context length overflow in verify: {} + {} > {}",
                base_pos, m, self.ctx_size
            ));
        }

        // Stage tokens + base_pos via double-buffered pinned H2D without mutating host PLE history
        let hslot = self.h2d_slot;
        if self.h2d_recorded[hslot] {
            self.ev_h2d[hslot].sync()?;
        }
        let st = stream.raw();
        self.pinned_step_pos[hslot].as_mut_slice()[0] = base_pos as i32;
        self.pinned_tokens[hslot].as_mut_slice()[..m].copy_from_slice(tokens);
        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.d_step_pos.as_mut_ptr() as *mut c_void,
                    self.pinned_step_pos[hslot].as_slice().as_ptr() as *const c_void,
                    4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "hipMemcpyAsync(d_step_pos verify)",
            )?;
            hip_check(
                hipMemcpyAsync(
                    self.d_verify_tokens.as_mut_ptr() as *mut c_void,
                    self.pinned_tokens[hslot].as_slice().as_ptr() as *const c_void,
                    m * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "hipMemcpyAsync(d_verify_tokens)",
            )?;
        }
        if self.gpu_token_embd {
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_step_tokens.as_mut_ptr() as *mut c_void,
                        self.pinned_tokens[hslot].as_slice().as_ptr() as *const c_void,
                        m * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "hipMemcpyAsync(d_step_tokens verify)",
                )?;
            }
        } else {
            weights
                .token_embd_host
                .embed_tokens_into(tokens, &mut self.pinned_embd[hslot].as_mut_slice()[..m * self.embd]);
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_embd_in.as_mut_ptr() as *mut c_void,
                        self.pinned_embd[hslot].as_slice().as_ptr() as *const c_void,
                        m * self.embd * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "hipMemcpyAsync(d_embd_in verify)",
                )?;
            }
        }
        if self.has_ple && !self.gpu_ple {
            let ple_tbl = weights
                .ple_table_host
                .as_ref()
                .ok_or_else(|| "Missing host PleTable".to_string())?;
            let prev = self.ple_prev_tokens_pool[slot];
            ple_tbl.gather_sequence_into(
                &prev,
                tokens,
                &mut self.pinned_ple[hslot].as_mut_slice()[..m * self.ple_total_dim],
            );
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_ple_emb.as_mut_ptr() as *mut c_void,
                        self.pinned_ple[hslot].as_slice().as_ptr() as *const c_void,
                        m * self.ple_total_dim * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "hipMemcpyAsync(d_ple_emb verify)",
                )?;
            }
        }
        self.ev_h2d[hslot].record(stream)?;
        self.h2d_recorded[hslot] = true;
        self.h2d_slot ^= 1;

        self.verify_last_base_pos = base_pos;
        self.verify_last_m = m;

        // Replayable full-40L Verify HIP Graph on contiguous slot 0 (eliminates ~5 ms CPU launch tax!)
        let capture_draft = self.draft_capture_active();
        let use_verify_graph = self.graphs_enabled && !self.is_paged_pool && slot == 0 && paged_bt_opt.is_none();
        if use_verify_graph {
            let use_sparse = (base_pos + m) > (self.idx_top_k_blocks * 4 + 3);
            let key = VerifyGraphKey {
                m,
                need_logits,
                use_sparse,
                fixed_n_splits: 16,
                gpu_ple: self.gpu_ple,
                dn_buf_idx: self.dn_active_buf,
                capture_draft,
            };
            if !self.verify_graphs.contains_key(&key) {
                stream.sync()?;
                let exec = HipGraphExec::capture(stream, || {
                    self.launch_verify_graph_body(weights, key, stream)
                })?;
                self.verify_graphs.insert(key, exec);
            }
            self.verify_graphs.get(&key).unwrap().launch(stream)?;
        } else {
            let bt_ptr = if let Some(bt) = paged_bt_opt {
                self.upload_single_block_table(bt, stream)?;
                Some(self.d_single_block_table.as_ptr())
            } else {
                None
            };

            self.launch_single_seq_layers(
                weights,
                m,
                base_pos,
                slot,
                false,
                false, // update_state = false (rollback-safe!)
                true,  // save_verify = true
                capture_draft,
                bt_ptr,
                stream,
                None,
            )?;

            // Output HC collapse + LM head for all M tokens!
            let emit_q8 = weights.output_weight.dtype == GgmlType::Q8_0;
            let out_q8 = launch_output_hc_mix(
                &weights.output_hc,
                self.d_res_hc.as_ptr(),
                self.d_mixed.as_ptr() as *mut f32,
                emit_q8,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_hc_ws.as_ptr() as *mut c_void,
                m as i32,
                self.hc_count as i32,
                self.embd as i32,
                self.hc_low_rank as i32,
                self.eps,
                st,
            )?;

            let logits_ptr = if need_logits {
                self.d_logits.as_ptr() as *mut f32
            } else {
                std::ptr::null_mut()
            };
            dispatch_lm_head(
                &weights.output_weight,
                self.d_mixed.as_ptr(),
                out_q8,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                logits_ptr,
                self.d_argmax_ids.as_ptr() as *mut u32,
                self.d_argmax_vals.as_ptr() as *mut f32,
                self.d_lm_ws.as_ptr() as *mut c_void,
                m as i32,
                self.vocab as i32,
                self.embd as i32,
                st,
            )?;
        }

        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.pinned_argmax_id.as_mut_slice().as_mut_ptr() as *mut c_void,
                    self.d_argmax_ids.as_ptr() as *const c_void,
                    m * 4,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    st,
                ),
                "d2h(verify argmax_ids)",
            )?;
            if need_logits {
                hip_check(
                    hipMemcpyAsync(
                        self.pinned_logits.as_mut_slice().as_mut_ptr() as *mut c_void,
                        self.d_logits.as_ptr() as *const c_void,
                        m * self.vocab * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "d2h(verify logits)",
                )?;
            }
        }
        stream.sync()?;

        let argmax = self.pinned_argmax_id.as_slice()[..m].to_vec();
        let logits_opt = if need_logits {
            Some(self.pinned_logits.as_slice()[..m * self.vocab].to_vec())
        } else {
            None
        };
        Ok((argmax, logits_opt))
    }

    /// Commits `accepted_len` (`1..=M`) verified prefix tokens into all recurrent states
    /// (30L DeltaNet conv+state, Layer-1 PLE hist+conv, 10L QSA indexer tails).
    pub fn commit_verify_prefix(
        &mut self,
        accepted_len: usize,
        accepted_tokens: &[u32],
        slot: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if accepted_len == 0 || accepted_len > self.verify_last_m {
            return Err(format!(
                "commit_verify_prefix: accepted_len={} invalid (verify_last_m={})",
                accepted_len, self.verify_last_m
            ));
        }
        let can_pingpong = !self.is_paged_pool && slot == 0 && self.n_dn_layers > 0;
        let full_accept_flip = can_pingpong && accepted_len == self.verify_last_m;

        // Graphed commit on contiguous slot 0 (0.00 ms DeltaNet state flip on full-accept L==M!)
        if self.graphs_enabled && !self.is_paged_pool && slot == 0 {
            if self.has_ple && !self.gpu_ple {
                advance_host_ple_hist(
                    &mut self.ple_prev_tokens_pool[0],
                    &accepted_tokens[..accepted_len],
                );
            }
            let ckey = CommitGraphKey {
                l: accepted_len,
                dn_buf_idx: self.dn_active_buf,
                gpu_ple: self.gpu_ple,
                skip_dn_state: full_accept_flip,
            };
            if !self.commit_graphs.contains_key(&ckey) {
                stream.sync()?;
                let exec = HipGraphExec::capture(stream, || {
                    self.launch_commit_graph_body(ckey, stream)
                })?;
                self.commit_graphs.insert(ckey, exec);
            }
            self.commit_graphs.get(&ckey).unwrap().launch(stream)?;
            if full_accept_flip {
                self.dn_active_buf ^= 1;
            }
            self.n_past = self.verify_last_base_pos + accepted_len;
            return Ok(());
        }

        let st = stream.raw();
        let l_i32 = accepted_len as i32;
        let state_f16_i32 = if self.dn_state_is_f16 { 1 } else { 0 };
        let state_layer_elems = self.dn_state_layer_bytes / if self.dn_state_is_f16 { 2 } else { 4 };

        let dn_state_slot = self.active_dn_state_slot_ptr(slot) as *mut c_void;
        let dn_conv_slot = unsafe {
            (self.dn_conv_hist.as_ptr() as *mut f32).add(slot * self.dn_conv_slot_stride_floats)
        };
        let ple_conv_slot = unsafe {
            (self.ple_conv_hist.as_ptr() as *mut f32).add(slot * self.ple_conv_slot_stride_floats)
        };
        let idx_tail_slot = unsafe {
            (self.qsa_idx_tail.as_ptr() as *mut f32).add(slot * self.qsa_idx_tail_slot_stride_floats)
        };

        if self.n_dn_layers > 0 {
            hip_check(
                unsafe {
                    qwen4m_deltanet_conv1d_commit_batched(
                        dn_conv_slot,
                        self.d_dn_qkv_verify.as_ptr(),
                        self.n_dn_layers as i32,
                        self.dn_conv_dim as i32,
                        3 * self.dn_conv_dim,
                        MAX_VERIFY_M * self.dn_conv_dim,
                        l_i32,
                        st,
                    )
                },
                "qwen4m_deltanet_conv1d_commit_batched",
            )?;
            if !full_accept_flip {
                hip_check(
                    unsafe {
                        qwen4m_deltanet_state_commit_batched(
                            self.d_dn_conv_out_verify.as_ptr(),
                            self.d_dn_alpha_verify.as_ptr(),
                            self.d_dn_beta_verify.as_ptr(),
                            self.d_dn_ssm_dt_ptrs.as_ptr() as *const *const f32,
                            self.d_dn_ssm_a_ptrs.as_ptr() as *const *const f32,
                            dn_state_slot,
                            state_f16_i32,
                            self.n_dn_layers as i32,
                            MAX_VERIFY_M * self.dn_conv_dim,
                            MAX_VERIFY_M * self.dn_v_heads,
                            state_layer_elems,
                            l_i32,
                            self.eps,
                            st,
                        )
                    },
                    "qwen4m_deltanet_state_commit_batched",
                )?;
            }
        }

        if self.has_ple {
            if self.gpu_ple {
                let hist_ptr = unsafe { (self.d_ple_hist.as_ptr() as *mut u32).add(slot * 2) };
                hip_check(
                    unsafe {
                        qwen4m_ple_hist_commit(hist_ptr, self.d_verify_tokens.as_ptr(), l_i32, st)
                    },
                    "qwen4m_ple_hist_commit",
                )?;
            } else {
                advance_host_ple_hist(
                    &mut self.ple_prev_tokens_pool[slot],
                    &accepted_tokens[..accepted_len],
                );
            }
            hip_check(
                unsafe {
                    qwen4m_ple_conv_commit(
                        ple_conv_slot,
                        self.d_ple_norm_verify.as_ptr(),
                        self.hc_dim as i32,
                        self.ple_conv_hist_len as i32,
                        l_i32,
                        st,
                    )
                },
                "qwen4m_ple_conv_commit",
            )?;
        }

        for qsa_idx in 0..self.n_qsa_layers {
            let tail = unsafe { idx_tail_slot.add(qsa_idx * 3 * self.idx_head_dim) };
            let raw = unsafe {
                self.d_qsa_idx_raw_verify
                    .as_ptr()
                    .add(qsa_idx * MAX_VERIFY_M * self.idx_head_dim)
            };
            hip_check(
                unsafe {
                    qwen4m_qsa_idx_tail_commit(
                        tail,
                        raw,
                        self.verify_last_base_pos as i32,
                        l_i32,
                        st,
                    )
                },
                "qwen4m_qsa_idx_tail_commit",
            )?;
        }

        if full_accept_flip {
            self.dn_active_buf ^= 1;
        }
        if !self.is_paged_pool && slot == 0 {
            self.n_past = self.verify_last_base_pos + accepted_len;
        }
        Ok(())
    }

    /// Commits `accepted_len` (`1..=MAX_VERIFY_M`) verified prefix tokens starting at
    /// `row_offset` inside the shared verify staging buffers into `slot`'s recurrent states
    /// (30L DeltaNet conv+state for BOTH FP32 & `--dn-state-f16`, Layer-1 PLE hist+conv,
    /// and 10L QSA indexer tails across `f16`/`q8_0`/`turbo4`).
    ///
    /// Zero new commit kernels needed: pure pointer arithmetic (`+ row_offset * stride`)
    /// preserving the existing `MAX_VERIFY_M * stride` layer strides!
    #[allow(clippy::too_many_arguments)]
    pub fn commit_verify_prefix_at(
        &mut self,
        accepted_len: usize,
        row_offset: usize,
        base_pos: usize,
        accepted_tokens: &[u32],
        slot: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if slot >= self.max_slots {
            return Err(format!(
                "commit_verify_prefix_at: invalid slot {} (max {})",
                slot, self.max_slots
            ));
        }
        if accepted_len == 0 || row_offset + accepted_len > MAX_VERIFY_M {
            return Err(format!(
                "commit_verify_prefix_at: range {}..{} out of MAX_VERIFY_M={}",
                row_offset,
                row_offset + accepted_len,
                MAX_VERIFY_M
            ));
        }
        if accepted_tokens.len() < accepted_len {
            return Err(format!(
                "commit_verify_prefix_at: accepted_tokens len {} < accepted_len {}",
                accepted_tokens.len(),
                accepted_len
            ));
        }

        let st = stream.raw();
        let l_i32 = accepted_len as i32;
        let state_f16_i32 = if self.dn_state_is_f16 { 1 } else { 0 };
        let state_layer_elems =
            self.dn_state_layer_bytes / if self.dn_state_is_f16 { 2 } else { 4 };

        let dn_state_slot = self.active_dn_state_slot_ptr(slot) as *mut c_void;
        let dn_conv_slot = unsafe {
            (self.dn_conv_hist.as_ptr() as *mut f32).add(slot * self.dn_conv_slot_stride_floats)
        };
        let ple_conv_slot = unsafe {
            (self.ple_conv_hist.as_ptr() as *mut f32).add(slot * self.ple_conv_slot_stride_floats)
        };
        let idx_tail_slot = unsafe {
            (self.qsa_idx_tail.as_ptr() as *mut f32)
                .add(slot * self.qsa_idx_tail_slot_stride_floats)
        };

        if self.n_dn_layers > 0 {
            let dn_qkv_src =
                unsafe { self.d_dn_qkv_verify.as_ptr().add(row_offset * self.dn_conv_dim) };
            let dn_conv_src = unsafe {
                self.d_dn_conv_out_verify
                    .as_ptr()
                    .add(row_offset * self.dn_conv_dim)
            };
            let dn_alpha_src =
                unsafe { self.d_dn_alpha_verify.as_ptr().add(row_offset * self.dn_v_heads) };
            let dn_beta_src =
                unsafe { self.d_dn_beta_verify.as_ptr().add(row_offset * self.dn_v_heads) };

            hip_check(
                unsafe {
                    qwen4m_deltanet_conv1d_commit_batched(
                        dn_conv_slot,
                        dn_qkv_src,
                        self.n_dn_layers as i32,
                        self.dn_conv_dim as i32,
                        3 * self.dn_conv_dim,
                        MAX_VERIFY_M * self.dn_conv_dim,
                        l_i32,
                        st,
                    )
                },
                "qwen4m_deltanet_conv1d_commit_batched(at)",
            )?;
            hip_check(
                unsafe {
                    qwen4m_deltanet_state_commit_batched(
                        dn_conv_src,
                        dn_alpha_src,
                        dn_beta_src,
                        self.d_dn_ssm_dt_ptrs.as_ptr() as *const *const f32,
                        self.d_dn_ssm_a_ptrs.as_ptr() as *const *const f32,
                        dn_state_slot,
                        state_f16_i32,
                        self.n_dn_layers as i32,
                        MAX_VERIFY_M * self.dn_conv_dim,
                        MAX_VERIFY_M * self.dn_v_heads,
                        state_layer_elems,
                        l_i32,
                        self.eps,
                        st,
                    )
                },
                "qwen4m_deltanet_state_commit_batched(at)",
            )?;
        }

        if self.has_ple {
            if self.gpu_ple {
                let hist_ptr = unsafe { (self.d_ple_hist.as_ptr() as *mut u32).add(slot * 2) };
                let tok_src = unsafe { self.d_verify_tokens.as_ptr().add(row_offset) };
                hip_check(
                    unsafe { qwen4m_ple_hist_commit(hist_ptr, tok_src, l_i32, st) },
                    "qwen4m_ple_hist_commit(at)",
                )?;
            } else {
                advance_host_ple_hist(
                    &mut self.ple_prev_tokens_pool[slot],
                    &accepted_tokens[..accepted_len],
                );
            }
            let ple_norm_src =
                unsafe { self.d_ple_norm_verify.as_ptr().add(row_offset * self.hc_dim) };
            hip_check(
                unsafe {
                    qwen4m_ple_conv_commit(
                        ple_conv_slot,
                        ple_norm_src,
                        self.hc_dim as i32,
                        self.ple_conv_hist_len as i32,
                        l_i32,
                        st,
                    )
                },
                "qwen4m_ple_conv_commit(at)",
            )?;
        }

        for qsa_idx in 0..self.n_qsa_layers {
            let tail = unsafe { idx_tail_slot.add(qsa_idx * 3 * self.idx_head_dim) };
            let raw = unsafe {
                self.d_qsa_idx_raw_verify
                    .as_ptr()
                    .add((qsa_idx * MAX_VERIFY_M + row_offset) * self.idx_head_dim)
            };
            hip_check(
                unsafe {
                    qwen4m_qsa_idx_tail_commit(tail, raw, base_pos as i32, l_i32, st)
                },
                "qwen4m_qsa_idx_tail_commit(at)",
            )?;
        }

        Ok(())
    }

    /// Launches all 40 layers in shared `PackedPaged` mode over `segments` (`sum(len) == m_total`):
    /// - **Shared across `m_total`:** token embed, all 80 HC combine+mix ops, all dense QKV/O/SSM
    ///   projections, all 40L MoE + shared expert GEMMs, DFlash2 HC-mean feature capture.
    /// - **Per-segment loop ONLY for stateful ops:** Layer-1 PLE (`d_ple_hist`/`ple_conv_hist`),
    ///   30L DeltaNet conv1d+core (`dn_conv_hist`/`dn_states`, FP32 or FP16), and 10L QSA
    ///   prep/indexer/attn (`f16`/`q8_0`/`turbo4` paged!).
    #[allow(clippy::too_many_arguments)]
    fn launch_packed_paged_layers(
        &self,
        weights: &Qwen4Weights,
        segments: &[Qwen4PackedSegment],
        m_total: usize,
        update_state: bool,
        save_verify: bool,
        capture_draft: bool,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let m_i32 = m_total as i32;
        let embd_i32 = self.embd as i32;
        let hc_i32 = self.hc_count as i32;
        let hc_lr_i32 = self.hc_low_rank as i32;
        let state_f16_i32 = if self.dn_state_is_f16 { 1 } else { 0 };
        let upd_i32 = if update_state { 1 } else { 0 };
        let moe_sc = self.moe_scratch(m_total);

        // 0. Shared token embedding -> 4-stream HC [m_total, hc_dim]
        if let Some(tok_w) = weights.token_embd_gpu {
            hip_check(
                unsafe {
                    qwen4m_token_embd_gather(
                        tok_w.dev_ptr,
                        tok_w.dtype_id(),
                        self.d_step_tokens.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        m_i32,
                        hc_i32,
                        embd_i32,
                        self.vocab as i32,
                        st,
                    )
                },
                "qwen4m_token_embd_gather(packed)",
            )?;
        } else {
            hip_check(
                unsafe {
                    qwen4m_hc_init_from_embd(
                        self.d_embd_in.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        m_i32,
                        hc_i32,
                        embd_i32,
                        st,
                    )
                },
                "qwen4m_hc_init_from_embd(packed)",
            )?;
        }

        // Per-segment GPU PLE n-gram gather (uses each segment's own `d_ple_hist[slot_id]`)
        if self.gpu_ple {
            let ple_w = weights.ple_gpu.unwrap();
            for seg in segments {
                let tok_ptr = unsafe { self.d_step_tokens.as_ptr().add(seg.offset) };
                let hist_ptr =
                    unsafe { (self.d_ple_hist.as_ptr() as *mut u32).add(seg.slot_id * 2) };
                let emb_ptr = unsafe {
                    (self.d_ple_emb.as_ptr() as *mut f32).add(seg.offset * self.ple_total_dim)
                };
                hip_check(
                    unsafe {
                        qwen4m_ple_ngram_gather(
                            ple_w.dev_ptr,
                            ple_w.dtype_id(),
                            self.d_ple_multipliers.as_ptr(),
                            self.d_ple_vocab_sizes.as_ptr(),
                            self.d_ple_offsets.as_ptr(),
                            tok_ptr,
                            hist_ptr,
                            emb_ptr,
                            seg.len as i32,
                            self.ple_eos_token_id,
                            upd_i32,
                            st,
                        )
                    },
                    "qwen4m_ple_ngram_gather(packed)",
                )?;
            }
        }

        let mut pending_combine = false;
        let mut inj_cur: usize = 0;

        for layer in &weights.layers {
            // 0. Layer-1 PLE Gated Injection + Dilated Conv1D (per-segment stateful conv!)
            if let Some(ple) = &layer.ple {
                if pending_combine {
                    hip_check(
                        unsafe {
                            qwen4m_hc_combine(
                                self.d_res_hc.as_ptr() as *mut f32,
                                self.d_block_out.as_ptr(),
                                self.d_inject_w[inj_cur].as_ptr(),
                                m_i32,
                                hc_i32,
                                embd_i32,
                                st,
                            )
                        },
                        "qwen4m_hc_combine(pre_ple_packed)",
                    )?;
                    pending_combine = false;
                }
                if layer.layer_idx > 0 {
                    self.launch_draft_capture_if_needed(
                        layer.layer_idx - 1,
                        m_i32,
                        capture_draft,
                        st,
                    )?;
                }
                for seg in segments {
                    let res_seg =
                        unsafe { self.d_res_hc.as_ptr().add(seg.offset * self.hc_dim) };
                    let ple_emb_seg =
                        unsafe { self.d_ple_emb.as_ptr().add(seg.offset * self.ple_total_dim) };
                    let ple_conv_slot = unsafe {
                        (self.ple_conv_hist.as_ptr() as *mut f32)
                            .add(seg.slot_id * self.ple_conv_slot_stride_floats)
                    };
                    let norm_save = if save_verify {
                        unsafe {
                            (self.d_ple_norm_verify.as_ptr() as *mut f32)
                                .add(seg.offset * self.hc_dim)
                        }
                    } else {
                        std::ptr::null_mut()
                    };
                    hip_check(
                        unsafe {
                            qwen4m_ple_forward(
                                res_seg,
                                ple_emb_seg,
                                ple.ple_key.dev_ptr,
                                ple.ple_key.dtype_id(),
                                ple.ple_value.dev_ptr,
                                ple.ple_value.dtype_id(),
                                ple.ple_norm_key.as_f32_ptr(),
                                ple.ple_norm_query.as_f32_ptr(),
                                ple.ple_norm_conv.as_f32_ptr(),
                                ple.ple_conv1d.dev_ptr,
                                ple.ple_conv1d.dtype_id(),
                                ple_conv_slot,
                                res_seg as *mut f32,
                                norm_save,
                                self.d_ple_ws.as_ptr() as *mut c_void,
                                seg.len as i32,
                                hc_i32,
                                embd_i32,
                                self.ple_conv_kernel as i32,
                                self.ple_conv_dilation as i32,
                                self.eps,
                                upd_i32,
                                st,
                            )
                        },
                        "qwen4m_ple_forward(packed)",
                    )?;
                }
            }

            // 1. Shared Attention HC Combine + Mix across ALL `m_total` tokens
            let attn_q8_target = match &layer.attn {
                Qwen4AttnKind::DeltaNet(dn) => select_hc_q8_target_for_dense(dn.attn_qkv.dtype),
                Qwen4AttnKind::Qsa(qsa) => select_hc_q8_target_for_dense(qsa.attn_q.dtype),
            };
            let prev_comb = if pending_combine {
                Some((
                    self.d_block_out.as_ptr(),
                    self.d_inject_w[inj_cur].as_ptr(),
                ))
            } else {
                None
            };
            let inj_next = inj_cur ^ 1;
            let (attn_grp, attn_f32) = launch_hc_combine_and_mix(
                &layer.hc_attn,
                self.d_res_hc.as_ptr() as *mut f32,
                prev_comb,
                self.d_mixed.as_ptr() as *mut f32,
                attn_q8_target,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_x_q8_fast32.as_ptr() as *mut c_void,
                self.d_inject_w[inj_next].as_ptr() as *mut f32,
                self.d_hc_ws.as_ptr() as *mut c_void,
                m_i32,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            inj_cur = inj_next;
            if layer.layer_idx > 0 && layer.ple.is_none() {
                self.launch_draft_capture_if_needed(
                    layer.layer_idx - 1,
                    m_i32,
                    capture_draft,
                    st,
                )?;
            }

            // 2. DeltaNet or QSA Attention: shared GEMMs across `m_total`, per-segment stateful core!
            match &layer.attn {
                Qwen4AttnKind::DeltaNet(dn) => {
                    let qkv_dst = if save_verify {
                        unsafe {
                            (self.d_dn_qkv_verify.as_ptr() as *mut f32)
                                .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_conv_dim)
                        }
                    } else {
                        self.d_dn_qkv.as_ptr() as *mut f32
                    };
                    let conv_dst = if save_verify {
                        unsafe {
                            (self.d_dn_conv_out_verify.as_ptr() as *mut f32)
                                .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_conv_dim)
                        }
                    } else {
                        self.d_dn_conv_out.as_ptr() as *mut f32
                    };
                    let alpha_dst = if save_verify {
                        unsafe {
                            (self.d_dn_alpha_verify.as_ptr() as *mut f32)
                                .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_v_heads)
                        }
                    } else {
                        self.d_dn_alpha.as_ptr() as *mut f32
                    };
                    let beta_dst = if save_verify {
                        unsafe {
                            (self.d_dn_beta_verify.as_ptr() as *mut f32)
                                .add(dn.deltanet_idx * MAX_VERIFY_M * self.dn_v_heads)
                        }
                    } else {
                        self.d_dn_beta.as_ptr() as *mut f32
                    };

                    // Shared in-proj across ALL `m_total` tokens
                    dispatch_deltanet_in_proj(
                        dn,
                        self.d_mixed.as_ptr(),
                        attn_grp,
                        attn_f32,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        qkv_dst,
                        self.d_dn_gate.as_ptr() as *mut f32,
                        beta_dst,
                        alpha_dst,
                        m_i32,
                        embd_i32,
                        self.dn_conv_dim as i32,
                        self.dn_val_dim as i32,
                        self.dn_v_heads as i32,
                        st,
                    )?;

                    // Per-segment DeltaNet conv1d + recurrent core (supports FP32 & --dn-state-f16!)
                    for seg in segments {
                        let seg_m = seg.len as i32;
                        let qkv_seg = unsafe { qkv_dst.add(seg.offset * self.dn_conv_dim) };
                        let conv_seg = unsafe { conv_dst.add(seg.offset * self.dn_conv_dim) };
                        let gate_seg = unsafe {
                            self.d_dn_gate.as_ptr().add(seg.offset * self.dn_val_dim)
                        };
                        let alpha_seg = unsafe { alpha_dst.add(seg.offset * self.dn_v_heads) };
                        let beta_seg = unsafe { beta_dst.add(seg.offset * self.dn_v_heads) };
                        let core_seg = unsafe {
                            (self.d_dn_core_out.as_ptr() as *mut f32)
                                .add(seg.offset * self.dn_val_dim)
                        };
                        let conv_hist = unsafe {
                            (self.dn_conv_hist.as_ptr() as *mut f32).add(
                                seg.slot_id * self.dn_conv_slot_stride_floats
                                    + dn.deltanet_idx * 3 * self.dn_conv_dim,
                            )
                        };
                        let dn_state = unsafe {
                            self.active_dn_state_slot_ptr(seg.slot_id)
                                .add(dn.deltanet_idx * self.dn_state_layer_bytes)
                                as *mut c_void
                        };

                        if seg.len > 1 && update_state {
                            hip_check(
                                unsafe {
                                    qwen4m_deltanet_conv1d_prefill(
                                        qkv_seg as *const f32,
                                        dn.ssm_conv1d.as_f32_ptr(),
                                        conv_hist,
                                        conv_seg,
                                        self.dn_conv_dim as i32,
                                        seg_m,
                                        st,
                                    )
                                },
                                "qwen4m_deltanet_conv1d_prefill(packed)",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen4m_deltanet_prefill(
                                        conv_seg as *const f32,
                                        gate_seg,
                                        alpha_seg as *const f32,
                                        beta_seg as *const f32,
                                        dn.ssm_dt_bias.as_f32_ptr(),
                                        dn.ssm_a.as_f32_ptr(),
                                        dn.ssm_norm.as_f32_ptr(),
                                        dn_state,
                                        state_f16_i32,
                                        core_seg,
                                        seg_m,
                                        self.eps,
                                        st,
                                    )
                                },
                                "qwen4m_deltanet_prefill(packed)",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    qwen4m_deltanet_conv1d_decode(
                                        qkv_seg as *const f32,
                                        dn.ssm_conv1d.as_f32_ptr(),
                                        conv_hist,
                                        conv_seg,
                                        self.dn_conv_dim as i32,
                                        seg_m,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "qwen4m_deltanet_conv1d_decode(packed)",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen4m_deltanet_decode(
                                        conv_seg as *const f32,
                                        gate_seg,
                                        alpha_seg as *const f32,
                                        beta_seg as *const f32,
                                        dn.ssm_dt_bias.as_f32_ptr(),
                                        dn.ssm_a.as_f32_ptr(),
                                        dn.ssm_norm.as_f32_ptr(),
                                        dn_state,
                                        state_f16_i32,
                                        core_seg,
                                        seg_m,
                                        self.eps,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "qwen4m_deltanet_decode(packed)",
                            )?;
                        }
                    }

                    // Shared ssm_out projection across ALL `m_total` tokens
                    let out_f32_q8 = if !update_state
                        && m_total <= MAX_VERIFY_M
                        && wants_fast32_q8_1(dn.ssm_out.dtype)
                    {
                        hip_check(
                            unsafe {
                                qwen4_quantize_x_q8_1(
                                    self.d_dn_core_out.as_ptr(),
                                    self.d_x_q8_fast32.as_ptr() as *mut c_void,
                                    m_i32,
                                    self.dn_val_dim as i32,
                                    st,
                                )
                            },
                            "qwen4_quantize_x_q8_1(ssm_out_packed)",
                        )?;
                        Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
                    } else {
                        None
                    };
                    dispatch_gemm(
                        &dn.ssm_out,
                        self.d_dn_core_out.as_ptr(),
                        None,
                        out_f32_q8,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_block_out.as_ptr() as *mut f32,
                        m_i32,
                        embd_i32,
                        self.dn_val_dim as i32,
                        0,
                        st,
                        "gemm(ssm_out_packed)",
                    )?;
                }

                Qwen4AttnKind::Qsa(qsa) => {
                    // Shared QKV + Indexer Q/K projections across ALL `m_total` tokens
                    dispatch_qsa_qkv(
                        qsa,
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
                    let idx_k_dst = if save_verify {
                        unsafe {
                            (self.d_qsa_idx_raw_verify.as_ptr() as *mut f32)
                                .add(qsa.qsa_idx * MAX_VERIFY_M * self.idx_head_dim)
                        }
                    } else {
                        self.d_idx_k.as_ptr() as *mut f32
                    };
                    dispatch_gemm(
                        &qsa.indexer_q_proj,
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
                        "gemm(indexer.q_proj_packed)",
                    )?;
                    dispatch_gemm(
                        &qsa.indexer_k_proj,
                        self.d_mixed.as_ptr(),
                        None,
                        None,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        idx_k_dst,
                        m_i32,
                        self.idx_head_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(indexer.k_proj_packed)",
                    )?;

                    let k_cache = unsafe {
                        (self.qsa_k_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.kv_layer_stride_bytes)
                            as *mut c_void
                    };
                    let v_cache = unsafe {
                        (self.qsa_v_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.kv_layer_stride_bytes)
                            as *mut c_void
                    };
                    let idx_cache = unsafe {
                        (self.qsa_idx_k_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.idx_layer_stride_bytes)
                            as *mut c_void
                    };

                    // Per-segment QSA prep/store + indexer top-k + paged attention (f16, q8_0, turbo4!)
                    for seg in segments {
                        let seg_m = seg.len as i32;
                        let seg_pos = seg.base_pos as i32;
                        let bt_ptr = unsafe {
                            self.d_batch_block_tables
                                .as_ptr()
                                .add(seg.bt_row * self.max_pages_per_seq)
                        };
                        let idx_tail = unsafe {
                            (self.qsa_idx_tail.as_ptr() as *mut f32).add(
                                seg.slot_id * self.qsa_idx_tail_slot_stride_floats
                                    + qsa.qsa_idx * 3 * self.idx_head_dim,
                            )
                        };

                        let q_full_seg =
                            unsafe { self.d_qsa_q_full.as_ptr().add(seg.offset * self.qsa_q_full_dim) };
                        let k_seg = unsafe { self.d_qsa_k.as_ptr().add(seg.offset * self.qsa_kv_dim) };
                        let v_seg = unsafe { self.d_qsa_v.as_ptr().add(seg.offset * self.qsa_kv_dim) };
                        let q_rot_seg = unsafe {
                            (self.d_qsa_q_rot.as_ptr() as *mut f32).add(seg.offset * self.qsa_q_dim)
                        };
                        let gate_seg = unsafe {
                            (self.d_qsa_gate.as_ptr() as *mut f32).add(seg.offset * self.qsa_q_dim)
                        };
                        let attn_out_seg = unsafe {
                            (self.d_qsa_attn_out.as_ptr() as *mut f32)
                                .add(seg.offset * self.qsa_q_dim)
                        };
                        let idx_q_seg =
                            unsafe { self.d_idx_q.as_ptr().add(seg.offset * self.idx_q_dim) };
                        let idx_k_seg =
                            unsafe { (idx_k_dst as *const f32).add(seg.offset * self.idx_head_dim) };
                        let idx_q_rot_seg = unsafe {
                            (self.d_idx_q_rot.as_ptr() as *mut f32).add(seg.offset * self.idx_q_dim)
                        };

                        if self.kv_type == KvCacheType::TurboQuant4 {
                            let q_proj_seg = unsafe {
                                (self.d_qsa_q_proj.as_ptr() as *mut f32)
                                    .add(seg.offset * self.qsa_q_dim)
                            };
                            hip_check(
                                unsafe {
                                    qwen4m_turbo4_qsa_prep_and_store_paged(
                                        q_full_seg,
                                        k_seg,
                                        v_seg,
                                        qsa.attn_q_norm.as_f32_ptr(),
                                        qsa.attn_k_norm.as_f32_ptr(),
                                        std::ptr::null(),
                                        self.d_tq_params.as_ptr(),
                                        q_rot_seg,
                                        q_proj_seg,
                                        gate_seg,
                                        k_cache,
                                        v_cache,
                                        bt_ptr,
                                        seg_m,
                                        seg_pos,
                                        self.eps,
                                        st,
                                    )
                                },
                                "qwen4m_turbo4_qsa_prep_and_store_paged(packed)",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen4m_qsa_prep_and_store_paged(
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
                                        bt_ptr,
                                        idx_q_seg,
                                        idx_k_seg,
                                        qsa.indexer_q_norm.as_f32_ptr(),
                                        qsa.indexer_k_norm.as_f32_ptr(),
                                        idx_q_rot_seg,
                                        idx_cache,
                                        idx_tail,
                                        QWEN4M_KV_F16,
                                        self.idx_kv_code,
                                        seg_m,
                                        seg_pos,
                                        self.eps,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "qwen4m_qsa_prep_and_store_paged(packed_idx_only)",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    qwen4m_qsa_prep_and_store_paged(
                                        q_full_seg,
                                        k_seg,
                                        v_seg,
                                        qsa.attn_q_norm.as_f32_ptr(),
                                        qsa.attn_k_norm.as_f32_ptr(),
                                        std::ptr::null(),
                                        q_rot_seg,
                                        gate_seg,
                                        k_cache,
                                        v_cache,
                                        bt_ptr,
                                        idx_q_seg,
                                        idx_k_seg,
                                        qsa.indexer_q_norm.as_f32_ptr(),
                                        qsa.indexer_k_norm.as_f32_ptr(),
                                        idx_q_rot_seg,
                                        idx_cache,
                                        idx_tail,
                                        self.kv_code,
                                        self.idx_kv_code,
                                        seg_m,
                                        seg_pos,
                                        self.eps,
                                        upd_i32,
                                        st,
                                    )
                                },
                                "qwen4m_qsa_prep_and_store_paged(packed)",
                            )?;
                        }

                        let seg_sparse = (seg.base_pos + seg.len) > (self.idx_top_k_blocks * 4 + 3);
                        let (sel_ptr, nsel_ptr) = if seg_sparse {
                            hip_check(
                                unsafe {
                                    qwen4m_qsa_indexer_topk_paged(
                                        idx_q_rot_seg as *const f32,
                                        idx_cache as *const c_void,
                                        bt_ptr,
                                        self.d_qsa_sel_blocks.as_ptr() as *mut i32,
                                        self.d_qsa_n_selected.as_ptr() as *mut i32,
                                        self.d_qsa_idx_ws.as_ptr() as *mut c_void,
                                        self.idx_kv_code,
                                        seg_m,
                                        seg_pos,
                                        self.idx_top_k_blocks as i32,
                                        st,
                                    )
                                },
                                "qwen4m_qsa_indexer_topk_paged(packed)",
                            )?;
                            (
                                self.d_qsa_sel_blocks.as_ptr(),
                                self.d_qsa_n_selected.as_ptr(),
                            )
                        } else {
                            (std::ptr::null(), std::ptr::null())
                        };

                        if self.kv_type == KvCacheType::TurboQuant4 {
                            let q_proj_seg = unsafe {
                                self.d_qsa_q_proj.as_ptr().add(seg.offset * self.qsa_q_dim)
                            };
                            hip_check(
                                unsafe {
                                    qwen4m_turbo4_qsa_sparse_attn_paged(
                                        q_rot_seg as *const f32,
                                        q_proj_seg,
                                        gate_seg as *const f32,
                                        k_cache as *const c_void,
                                        v_cache as *const c_void,
                                        bt_ptr,
                                        sel_ptr,
                                        nsel_ptr,
                                        self.d_tq_params.as_ptr(),
                                        attn_out_seg,
                                        self.d_qsa_attn_ws.as_ptr() as *mut c_void,
                                        self.d_qsa_attn_ws.len(),
                                        seg_m,
                                        seg_pos,
                                        self.idx_top_k_blocks as i32,
                                        st,
                                    )
                                },
                                "qwen4m_turbo4_qsa_sparse_attn_paged(packed)",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    qwen4m_qsa_sparse_attn_paged(
                                        q_rot_seg as *const f32,
                                        gate_seg as *const f32,
                                        k_cache as *const c_void,
                                        v_cache as *const c_void,
                                        bt_ptr,
                                        sel_ptr,
                                        nsel_ptr,
                                        attn_out_seg,
                                        self.d_qsa_attn_ws.as_ptr() as *mut c_void,
                                        self.d_qsa_attn_ws.len(),
                                        self.kv_code,
                                        seg_m,
                                        seg_pos,
                                        self.idx_top_k_blocks as i32,
                                        st,
                                    )
                                },
                                "qwen4m_qsa_sparse_attn_paged(packed)",
                            )?;
                        }
                    }

                    // Shared attn_output projection across ALL `m_total` tokens
                    let out_f32_q8 = if !update_state
                        && m_total <= MAX_VERIFY_M
                        && wants_fast32_q8_1(qsa.attn_output.dtype)
                    {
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
                            "qwen4_quantize_x_q8_1(attn_output_packed)",
                        )?;
                        Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
                    } else {
                        None
                    };
                    dispatch_gemm(
                        &qsa.attn_output,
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
                        "gemm(attn_output_packed)",
                    )?;
                }
            }

            // 3+5. Shared Fused Attention HC Combine + FFN HC Mix across ALL `m_total` tokens
            let ffn_q8_target = if layer.moe.ffn_gate_exps.dtype == GgmlType::Q8_0
                || layer.moe.ffn_gate_shexp.dtype == GgmlType::Q8_0
            {
                HcQ8Target::Group128
            } else if wants_fast32_q8_1(layer.moe.ffn_gate_exps.dtype) {
                HcQ8Target::Fast32
            } else {
                HcQ8Target::None
            };
            let inj_next = inj_cur ^ 1;
            let (ffn_grp, ffn_f32) = launch_hc_combine_and_mix(
                &layer.hc_ffn,
                self.d_res_hc.as_ptr() as *mut f32,
                Some((
                    self.d_block_out.as_ptr(),
                    self.d_inject_w[inj_cur].as_ptr(),
                )),
                self.d_mixed.as_ptr() as *mut f32,
                ffn_q8_target,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_x_q8_fast32.as_ptr() as *mut c_void,
                self.d_inject_w[inj_next].as_ptr() as *mut f32,
                self.d_hc_ws.as_ptr() as *mut c_void,
                m_i32,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            inj_cur = inj_next;

            // 6. Shared MoE + Shared Expert across ALL `m_total` tokens!
            dispatch_moe_block(
                &layer.moe,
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
            pending_combine = true;
        }

        // Flush final layer-39 FFN HC combine across all `m_total` tokens
        if pending_combine {
            hip_check(
                unsafe {
                    qwen4m_hc_combine(
                        self.d_res_hc.as_ptr() as *mut f32,
                        self.d_block_out.as_ptr(),
                        self.d_inject_w[inj_cur].as_ptr(),
                        m_i32,
                        hc_i32,
                        embd_i32,
                        st,
                    )
                },
                "qwen4m_hc_combine(ffn_final_packed)",
            )?;
        }
        if self.n_layers > 0 {
            self.launch_draft_capture_if_needed(self.n_layers - 1, m_i32, capture_draft, st)?;
        }
        Ok(())
    }

    /// Rollback-safe `B = 2` batched `DFlash2` linear-chain verification (`L0 + L1 <= MAX_VERIFY_M = 8`
    /// tokens across 2 independent sequences verified in ONE shared 40-layer MoE/GEMM/HC/LM-head pass!).
    /// Leaves per-segment DFlash2 features in `self.d_draft_feats [L0 + L1, 5 * 2048]` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_verify_b2_paged(
        &mut self,
        weights: &Qwen4Weights,
        slot_ids: [usize; 2],
        tokens: [&[u32]; 2],
        base_pos: [usize; 2],
        block_tables: [&[u32]; 2],
        capture_draft: bool,
        need_logits: bool,
        stream: &HipStream,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), String> {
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
        for k in 0..2 {
            if slot_ids[k] >= self.max_slots {
                return Err(format!(
                    "forward_verify_b2_paged: slot_id {} >= max_slots {}",
                    slot_ids[k], self.max_slots
                ));
            }
            let total_len = base_pos[k] + tokens[k].len();
            if total_len > self.ctx_size {
                return Err(format!(
                    "forward_verify_b2_paged: seq {} end {} exceeds ctx_size {}",
                    k, total_len, self.ctx_size
                ));
            }
            if block_tables[k].len() > self.max_pages_per_seq
                || total_len > block_tables[k].len() * KV_PAGE_SIZE
            {
                return Err(format!(
                    "forward_verify_b2_paged: seq {} end {} exceeds block table capacity {} (max_pages {})",
                    k,
                    total_len,
                    block_tables[k].len() * KV_PAGE_SIZE,
                    self.max_pages_per_seq
                ));
            }
        }

        // Wait for previous H2D event before mutating single-buffered `pinned_batch_block_tables`
        let prev_hslot = self.h2d_slot ^ 1;
        if self.h2d_recorded[prev_hslot] {
            self.ev_h2d[prev_hslot].sync()?;
        }
        let hslot = self.h2d_slot;
        if self.h2d_recorded[hslot] {
            self.ev_h2d[hslot].sync()?;
        }
        let st = stream.raw();

        let mut packed_toks = [0u32; MAX_VERIFY_M];
        packed_toks[..l0].copy_from_slice(tokens[0]);
        packed_toks[l0..m].copy_from_slice(tokens[1]);
        self.pinned_tokens[hslot].as_mut_slice()[..m].copy_from_slice(&packed_toks[..m]);

        for k in 0..2 {
            let row = &mut self.pinned_batch_block_tables.as_mut_slice()
                [k * self.max_pages_per_seq..(k + 1) * self.max_pages_per_seq];
            for (j, &p) in block_tables[k].iter().enumerate() {
                row[j] = p as i32;
            }
        }

        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.d_batch_block_tables.as_mut_ptr() as *mut c_void,
                    self.pinned_batch_block_tables.as_slice().as_ptr() as *const c_void,
                    2 * self.max_pages_per_seq * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "h2d(d_batch_block_tables b2_verify)",
            )?;
            hip_check(
                hipMemcpyAsync(
                    self.d_verify_tokens.as_mut_ptr() as *mut c_void,
                    self.pinned_tokens[hslot].as_slice().as_ptr() as *const c_void,
                    m * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "h2d(d_verify_tokens b2_verify)",
            )?;
        }

        if self.gpu_token_embd || self.gpu_ple {
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_step_tokens.as_mut_ptr() as *mut c_void,
                        self.pinned_tokens[hslot].as_slice().as_ptr() as *const c_void,
                        m * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "h2d(d_step_tokens b2_verify)",
                )?;
            }
        }
        if !self.gpu_token_embd {
            weights.token_embd_host.embed_tokens_into(
                &packed_toks[..m],
                &mut self.pinned_embd[hslot].as_mut_slice()[..m * self.embd],
            );
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_embd_in.as_mut_ptr() as *mut c_void,
                        self.pinned_embd[hslot].as_slice().as_ptr() as *const c_void,
                        m * self.embd * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "h2d(d_embd_in b2_verify)",
                )?;
            }
        }

        if self.has_ple && !self.gpu_ple {
            let ple_tbl = weights
                .ple_table_host
                .as_ref()
                .ok_or_else(|| "Missing host PleTable in PLE_NVME mode".to_string())?;
            let offsets = [0usize, l0];
            for k in 0..2 {
                let prev = self.ple_prev_tokens_pool[slot_ids[k]];
                let lo = offsets[k] * self.ple_total_dim;
                let hi = (offsets[k] + tokens[k].len()) * self.ple_total_dim;
                ple_tbl.gather_sequence_into(
                    &prev,
                    tokens[k],
                    &mut self.pinned_ple[hslot].as_mut_slice()[lo..hi],
                );
            }
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_ple_emb.as_mut_ptr() as *mut c_void,
                        self.pinned_ple[hslot].as_slice().as_ptr() as *const c_void,
                        m * self.ple_total_dim * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "h2d(d_ple_emb b2_verify)",
                )?;
            }
        }

        self.ev_h2d[hslot].record(stream)?;
        self.h2d_recorded[hslot] = true;
        self.h2d_slot ^= 1;

        let segs = [
            Qwen4PackedSegment {
                slot_id: slot_ids[0],
                offset: 0,
                len: l0,
                base_pos: base_pos[0],
                bt_row: 0,
            },
            Qwen4PackedSegment {
                slot_id: slot_ids[1],
                offset: l0,
                len: l1,
                base_pos: base_pos[1],
                bt_row: 1,
            },
        ];

        let eff_capture = capture_draft && self.d_draft_feats.is_some() && self.draft_capture_count > 0;
        self.launch_packed_paged_layers(
            weights,
            &segs,
            m,
            false, // update_state = false (rollback-safe!)
            true,  // save_verify = true
            eff_capture,
            stream,
        )?;

        // Shared batched Output HC Mix + LM Head across all `m = l0 + l1` tokens!
        let emit_q8 = weights.output_weight.dtype == GgmlType::Q8_0;
        let out_q8 = launch_output_hc_mix(
            &weights.output_hc,
            self.d_res_hc.as_ptr(),
            self.d_mixed.as_ptr() as *mut f32,
            emit_q8,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_hc_ws.as_ptr() as *mut c_void,
            m as i32,
            self.hc_count as i32,
            self.embd as i32,
            self.hc_low_rank as i32,
            self.eps,
            st,
        )?;
        let logits_ptr = if need_logits {
            self.d_logits.as_ptr() as *mut f32
        } else {
            std::ptr::null_mut()
        };
        dispatch_lm_head(
            &weights.output_weight,
            self.d_mixed.as_ptr(),
            out_q8,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            logits_ptr,
            self.d_argmax_ids.as_ptr() as *mut u32,
            self.d_argmax_vals.as_ptr() as *mut f32,
            self.d_lm_ws.as_ptr() as *mut c_void,
            m as i32,
            self.vocab as i32,
            self.embd as i32,
            st,
        )?;

        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.pinned_argmax_id.as_mut_slice().as_mut_ptr() as *mut c_void,
                    self.d_argmax_ids.as_ptr() as *const c_void,
                    m * 4,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    st,
                ),
                "d2h(b2_verify argmax_ids)",
            )?;
            if need_logits {
                hip_check(
                    hipMemcpyAsync(
                        self.pinned_logits.as_mut_slice().as_mut_ptr() as *mut c_void,
                        self.d_logits.as_ptr() as *const c_void,
                        m * self.vocab * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "d2h(b2_verify logits)",
                )?;
            }
        }
        stream.sync()?;

        let argmax = self.pinned_argmax_id.as_slice()[..m].to_vec();
        let logits_opt = if need_logits {
            Some(self.pinned_logits.as_slice()[..m * self.vocab].to_vec())
        } else {
            None
        };
        Ok((argmax, logits_opt))
    }

    /// Packs `K = 1..=MAX_BATCH_SEQS` prefilling sequences (`sum(len) <= prefill_cap`) into ONE
    /// shared 40-layer MoE/GEMM/HC pass + ONE batched LM-head pass for all finishing segments!
    /// Leaves per-segment DFlash2 features in `self.d_draft_feats [m_total, 5 * 2048]` whenever
    /// any segment requests `draft_slot.is_some()` and capture is configured.
    pub fn forward_prefill_packed_paged(
        &mut self,
        weights: &Qwen4Weights,
        items: &[PackedPrefillItem<'_>],
        stream: &HipStream,
    ) -> Result<Vec<Option<PrefillOutput>>, String> {
        let k = items.len();
        if k == 0 {
            return Ok(Vec::new());
        }
        if !self.is_paged_pool {
            return Err("forward_prefill_packed_paged requires paged pool mode".to_string());
        }
        if k > MAX_BATCH_SEQS {
            return Err(format!(
                "forward_prefill_packed_paged: k={} exceeds max {}",
                k, MAX_BATCH_SEQS
            ));
        }

        let mut m_total = 0usize;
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
            if total_len > self.ctx_size {
                return Err(format!(
                    "forward_prefill_packed_paged: seg {} end {} exceeds ctx_size {}",
                    i, total_len, self.ctx_size
                ));
            }
            if item.block_table.len() > self.max_pages_per_seq
                || total_len > item.block_table.len() * KV_PAGE_SIZE
            {
                return Err(format!(
                    "forward_prefill_packed_paged: seg {} end {} exceeds block table capacity {}",
                    i,
                    total_len,
                    item.block_table.len() * KV_PAGE_SIZE
                ));
            }
            m_total += item.tokens.len();
        }
        if m_total > self.prefill_cap {
            return Err(format!(
                "forward_prefill_packed_paged: m_total {} exceeds prefill_cap {}",
                m_total, self.prefill_cap
            ));
        }

        let prev_hslot = self.h2d_slot ^ 1;
        if self.h2d_recorded[prev_hslot] {
            self.ev_h2d[prev_hslot].sync()?;
        }
        let hslot = self.h2d_slot;
        if self.h2d_recorded[hslot] {
            self.ev_h2d[hslot].sync()?;
        }
        let st = stream.raw();

        let mut packed_toks = Vec::with_capacity(m_total);
        let mut segs = Vec::with_capacity(k);
        let mut lm_seg_indices = Vec::with_capacity(k);
        let mut any_capture = false;
        let mut off = 0usize;

        for (i, item) in items.iter().enumerate() {
            let row = &mut self.pinned_batch_block_tables.as_mut_slice()
                [i * self.max_pages_per_seq..(i + 1) * self.max_pages_per_seq];
            for (j, &p) in item.block_table.iter().enumerate() {
                row[j] = p as i32;
            }
            packed_toks.extend_from_slice(item.tokens);
            segs.push(Qwen4PackedSegment {
                slot_id: item.slot_id,
                offset: off,
                len: item.tokens.len(),
                base_pos: item.start_pos,
                bt_row: i,
            });
            if item.want_logits {
                lm_seg_indices.push(i);
            }
            if item.draft_slot.is_some() {
                any_capture = true;
            }
            off += item.tokens.len();
        }

        self.pinned_tokens[hslot].as_mut_slice()[..m_total].copy_from_slice(&packed_toks);
        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.d_batch_block_tables.as_mut_ptr() as *mut c_void,
                    self.pinned_batch_block_tables.as_slice().as_ptr() as *const c_void,
                    k * self.max_pages_per_seq * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "h2d(d_batch_block_tables packed_prefill)",
            )?;
        }

        if self.gpu_token_embd || self.gpu_ple {
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_step_tokens.as_mut_ptr() as *mut c_void,
                        self.pinned_tokens[hslot].as_slice().as_ptr() as *const c_void,
                        m_total * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "h2d(d_step_tokens packed_prefill)",
                )?;
            }
        }
        if !self.gpu_token_embd {
            weights.token_embd_host.embed_tokens_into(
                &packed_toks,
                &mut self.pinned_embd[hslot].as_mut_slice()[..m_total * self.embd],
            );
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_embd_in.as_mut_ptr() as *mut c_void,
                        self.pinned_embd[hslot].as_slice().as_ptr() as *const c_void,
                        m_total * self.embd * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "h2d(d_embd_in packed_prefill)",
                )?;
            }
        }

        if self.has_ple && !self.gpu_ple {
            let ple_tbl = weights
                .ple_table_host
                .as_ref()
                .ok_or_else(|| "Missing host PleTable in PLE_NVME mode".to_string())?;
            for (item, seg) in items.iter().zip(segs.iter()) {
                let prev = self.ple_prev_tokens_pool[item.slot_id];
                let lo = seg.offset * self.ple_total_dim;
                let hi = (seg.offset + seg.len) * self.ple_total_dim;
                ple_tbl.gather_sequence_into(
                    &prev,
                    item.tokens,
                    &mut self.pinned_ple[hslot].as_mut_slice()[lo..hi],
                );
                advance_host_ple_hist(&mut self.ple_prev_tokens_pool[item.slot_id], item.tokens);
            }
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_ple_emb.as_mut_ptr() as *mut c_void,
                        self.pinned_ple[hslot].as_slice().as_ptr() as *const c_void,
                        m_total * self.ple_total_dim * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "h2d(d_ple_emb packed_prefill)",
                )?;
            }
        }

        self.ev_h2d[hslot].record(stream)?;
        self.h2d_recorded[hslot] = true;
        self.h2d_slot ^= 1;

        let eff_capture = any_capture && self.d_draft_feats.is_some() && self.draft_capture_count > 0;
        self.launch_packed_paged_layers(
            weights,
            &segs,
            m_total,
            true,  // update_state = true
            false, // save_verify = false
            eff_capture,
            stream,
        )?;

        let mut results: Vec<Option<PrefillOutput>> = (0..k).map(|_| None).collect();
        if !lm_seg_indices.is_empty() {
            let k_lm = lm_seg_indices.len();
            let emit_q8 = weights.output_weight.dtype == GgmlType::Q8_0;
            let q8_row_bytes = unsafe { qwen4m_q8_group_row_bytes(self.embd as i32) };

            // Collapse each finishing segment's final token directly into contiguous rows `0..k_lm`
            // so ONE single LM-head weight pass serves ALL finishing subagents!
            for (lm_idx, &seg_idx) in lm_seg_indices.iter().enumerate() {
                let last_row = segs[seg_idx].offset + segs[seg_idx].len - 1;
                let last_hc_ptr = unsafe { self.d_res_hc.as_ptr().add(last_row * self.hc_dim) };
                let mixed_dst =
                    unsafe { (self.d_mixed.as_ptr() as *mut f32).add(lm_idx * self.embd) };
                let q8_dst = unsafe {
                    (self.d_x_q8_group.as_ptr() as *mut u8).add(lm_idx * q8_row_bytes)
                        as *mut c_void
                };
                let _ = launch_output_hc_mix(
                    &weights.output_hc,
                    last_hc_ptr,
                    mixed_dst,
                    emit_q8,
                    q8_dst,
                    self.d_hc_ws.as_ptr() as *mut c_void,
                    1,
                    self.hc_count as i32,
                    self.embd as i32,
                    self.hc_low_rank as i32,
                    self.eps,
                    st,
                )?;
            }

            let all_fast_greedy = lm_seg_indices.iter().all(|&i| items[i].fast_gpu_greedy);
            let out_q8 = if emit_q8 {
                Some(self.d_x_q8_group.as_ptr() as *const c_void)
            } else {
                None
            };
            let logits_ptr = if all_fast_greedy {
                std::ptr::null_mut()
            } else {
                self.d_logits.as_ptr() as *mut f32
            };
            dispatch_lm_head(
                &weights.output_weight,
                self.d_mixed.as_ptr(),
                out_q8,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                logits_ptr,
                self.d_argmax_ids.as_ptr() as *mut u32,
                self.d_argmax_vals.as_ptr() as *mut f32,
                self.d_lm_ws.as_ptr() as *mut c_void,
                k_lm as i32,
                self.vocab as i32,
                self.embd as i32,
                st,
            )?;

            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.pinned_argmax_id.as_mut_slice().as_mut_ptr() as *mut c_void,
                        self.d_argmax_ids.as_ptr() as *const c_void,
                        k_lm * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "d2h(packed_prefill argmax)",
                )?;
                if !all_fast_greedy {
                    hip_check(
                        hipMemcpyAsync(
                            self.pinned_logits.as_mut_slice().as_mut_ptr() as *mut c_void,
                            self.d_logits.as_ptr() as *const c_void,
                            k_lm * self.vocab * 4,
                            HIP_MEMCPY_DEVICE_TO_HOST,
                            st,
                        ),
                        "d2h(packed_prefill logits)",
                    )?;
                }
            }
            stream.sync()?;

            for (lm_idx, &seg_idx) in lm_seg_indices.iter().enumerate() {
                if items[seg_idx].fast_gpu_greedy {
                    results[seg_idx] = Some(PrefillOutput::GreedyToken(
                        self.pinned_argmax_id.as_slice()[lm_idx],
                    ));
                } else {
                    let lo = lm_idx * self.vocab;
                    let hi = lo + self.vocab;
                    results[seg_idx] = Some(PrefillOutput::FullLogits(
                        self.pinned_logits.as_slice()[lo..hi].to_vec(),
                    ));
                }
            }
        }

        Ok(results)
    }

    /// Evaluates FP64 log-likelihood (`sum_nll`, `sum_nll_sq`, `count`) over a prefill chunk for `--ppl`!
    pub fn forward_prefill_eval_nll(
        &mut self,
        weights: &Qwen4Weights,
        tokens: &[u32],
        base_pos: usize,
        eval_start: usize, // index within `tokens` whose target `tokens[i+1]` is scored
        stream: &HipStream,
    ) -> Result<(f64, f64, usize), String> {
        let m = tokens.len();
        if m < 2 || m > self.prefill_cap {
            return Err(format!("forward_prefill_eval_nll: invalid m={}", m));
        }
        self.stage_inputs_async(weights, tokens, 0, true, stream)?;
        self.launch_single_seq_layers(
            weights, m, base_pos, 0, true, true, false, false, None, stream, None,
        )?;
        self.n_past = base_pos + m;

        // Score predictions for indices `eval_start .. m - 1` in batches of `logits_cap_m`
        let st = stream.raw();
        let emit_q8 = weights.output_weight.dtype == GgmlType::Q8_0;
        let mut total_nll = 0.0f64;
        let mut total_nll_sq = 0.0f64;
        let mut total_cnt = 0usize;
        let mut i = eval_start.min(m - 1);
        while i < m - 1 {
            let batch = (m - 1 - i).min(self.logits_cap_m);
            let hc_ptr = unsafe { self.d_res_hc.as_ptr().add(i * self.hc_dim) };
            let out_q8 = launch_output_hc_mix(
                &weights.output_hc,
                hc_ptr,
                self.d_mixed.as_ptr() as *mut f32,
                emit_q8,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_hc_ws.as_ptr() as *mut c_void,
                batch as i32,
                self.hc_count as i32,
                self.embd as i32,
                self.hc_low_rank as i32,
                self.eps,
                st,
            )?;
            dispatch_lm_head(
                &weights.output_weight,
                self.d_mixed.as_ptr(),
                out_q8,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_logits.as_ptr() as *mut f32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                self.d_lm_ws.as_ptr() as *mut c_void,
                batch as i32,
                self.vocab as i32,
                self.embd as i32,
                st,
            )?;
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.pinned_logits.as_mut_slice().as_mut_ptr() as *mut c_void,
                        self.d_logits.as_ptr() as *const c_void,
                        batch * self.vocab * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "d2h(ppl logits)",
                )?;
            }
            stream.sync()?;

            let host_logits = self.pinned_logits.as_slice();
            for b in 0..batch {
                let target_tok = tokens[i + b + 1] as usize;
                let row = &host_logits[b * self.vocab..(b + 1) * self.vocab];
                let mut max_v = f64::NEG_INFINITY;
                for &v in row {
                    let vd = v as f64;
                    if vd > max_v {
                        max_v = vd;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &v in row {
                    sum_exp += ((v as f64) - max_v).exp();
                }
                let nll = -(row[target_tok] as f64 - max_v - sum_exp.ln());
                total_nll += nll;
                total_nll_sq += nll * nll;
                total_cnt += 1;
            }
            i += batch;
        }
        Ok((total_nll, total_nll_sq, total_cnt))
    }

    /// Launches the graphable full-40L batched paged decode body (`B = 1..=8`).
    fn launch_batched_graph_body(
        &self,
        weights: &Qwen4Weights,
        key: BatchedGraphKey,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let b = key.batch_size;
        let b_i32 = b as i32;
        let embd_i32 = self.embd as i32;
        let hc_i32 = self.hc_count as i32;
        let hc_lr_i32 = self.hc_low_rank as i32;
        let state_f16_i32 = if self.dn_state_is_f16 { 1 } else { 0 };
        let use_sparse_i32 = if key.use_sparse { 1 } else { 0 };
        let moe_sc = self.moe_scratch(b);

        if let Some(tok_w) = weights.token_embd_gpu {
            hip_check(
                unsafe {
                    qwen4m_token_embd_gather(
                        tok_w.dev_ptr,
                        tok_w.dtype_id(),
                        self.d_batch_tokens.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        b_i32,
                        hc_i32,
                        embd_i32,
                        self.vocab as i32,
                        st,
                    )
                },
                "qwen4m_token_embd_gather(batched)",
            )?;
        } else {
            hip_check(
                unsafe {
                    qwen4m_hc_init_from_embd(
                        self.d_embd_in.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        b_i32,
                        hc_i32,
                        embd_i32,
                        st,
                    )
                },
                "qwen4m_hc_init_from_embd(batched)",
            )?;
        }

        if key.gpu_ple {
            let ple_w = weights.ple_gpu.unwrap();
            hip_check(
                unsafe {
                    qwen4m_ple_ngram_gather_batched(
                        ple_w.dev_ptr,
                        ple_w.dtype_id(),
                        self.d_ple_multipliers.as_ptr(),
                        self.d_ple_vocab_sizes.as_ptr(),
                        self.d_ple_offsets.as_ptr(),
                        self.d_batch_tokens.as_ptr(),
                        self.d_ple_hist.as_ptr() as *mut u32,
                        self.d_batch_slot_ids.as_ptr(),
                        self.d_ple_emb.as_ptr() as *mut f32,
                        b_i32,
                        self.ple_eos_token_id,
                        1,
                        st,
                    )
                },
                "qwen4m_ple_ngram_gather_batched",
            )?;
        }

        let mut pending_combine = false;
        let mut inj_cur: usize = 0;

        for layer in &weights.layers {
            if let Some(ple) = &layer.ple {
                if pending_combine {
                    hip_check(
                        unsafe {
                            qwen4m_hc_combine(
                                self.d_res_hc.as_ptr() as *mut f32,
                                self.d_block_out.as_ptr(),
                                self.d_inject_w[inj_cur].as_ptr(),
                                b_i32,
                                hc_i32,
                                embd_i32,
                                st,
                            )
                        },
                        "qwen4m_hc_combine(pre_ple_batched)",
                    )?;
                    pending_combine = false;
                }
                hip_check(
                    unsafe {
                        qwen4m_ple_forward_batched(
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
                            self.ple_conv_hist.as_ptr() as *mut f32,
                            self.ple_conv_slot_stride_floats,
                            self.d_batch_slot_ids.as_ptr(),
                            self.d_res_hc.as_ptr() as *mut f32,
                            self.d_ple_ws.as_ptr() as *mut c_void,
                            b_i32,
                            hc_i32,
                            embd_i32,
                            self.ple_conv_kernel as i32,
                            self.ple_conv_dilation as i32,
                            self.eps,
                            1,
                            st,
                        )
                    },
                    "qwen4m_ple_forward_batched",
                )?;
            }

            let attn_q8_target = match &layer.attn {
                Qwen4AttnKind::DeltaNet(dn) => select_hc_q8_target_for_dense(dn.attn_qkv.dtype),
                Qwen4AttnKind::Qsa(qsa) => select_hc_q8_target_for_dense(qsa.attn_q.dtype),
            };
            let prev_comb = if pending_combine {
                Some((
                    self.d_block_out.as_ptr(),
                    self.d_inject_w[inj_cur].as_ptr(),
                ))
            } else {
                None
            };
            let inj_next = inj_cur ^ 1;
            let (attn_grp, attn_f32) = launch_hc_combine_and_mix(
                &layer.hc_attn,
                self.d_res_hc.as_ptr() as *mut f32,
                prev_comb,
                self.d_mixed.as_ptr() as *mut f32,
                attn_q8_target,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_x_q8_fast32.as_ptr() as *mut c_void,
                self.d_inject_w[inj_next].as_ptr() as *mut f32,
                self.d_hc_ws.as_ptr() as *mut c_void,
                b_i32,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            inj_cur = inj_next;

            match &layer.attn {
                Qwen4AttnKind::DeltaNet(dn) => {
                    dispatch_deltanet_in_proj(
                        dn,
                        self.d_mixed.as_ptr(),
                        attn_grp,
                        attn_f32,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_dn_qkv.as_ptr() as *mut f32,
                        self.d_dn_gate.as_ptr() as *mut f32,
                        self.d_dn_beta.as_ptr() as *mut f32,
                        self.d_dn_alpha.as_ptr() as *mut f32,
                        b_i32,
                        embd_i32,
                        self.dn_conv_dim as i32,
                        self.dn_val_dim as i32,
                        self.dn_v_heads as i32,
                        st,
                    )?;
                    hip_check(
                        unsafe {
                            qwen4m_deltanet_conv1d_batched(
                                self.d_dn_qkv.as_ptr(),
                                dn.ssm_conv1d.as_f32_ptr(),
                                self.dn_conv_hist.as_ptr() as *mut f32,
                                self.dn_conv_slot_stride_floats,
                                dn.deltanet_idx * 3 * self.dn_conv_dim,
                                self.d_batch_slot_ids.as_ptr(),
                                self.d_dn_conv_out.as_ptr() as *mut f32,
                                self.dn_conv_dim as i32,
                                b_i32,
                                1,
                                st,
                            )
                        },
                        "qwen4m_deltanet_conv1d_batched",
                    )?;
                    hip_check(
                        unsafe {
                            qwen4m_deltanet_decode_batched(
                                self.d_dn_conv_out.as_ptr(),
                                self.d_dn_gate.as_ptr(),
                                self.d_dn_alpha.as_ptr(),
                                self.d_dn_beta.as_ptr(),
                                dn.ssm_dt_bias.as_f32_ptr(),
                                dn.ssm_a.as_f32_ptr(),
                                dn.ssm_norm.as_f32_ptr(),
                                self.dn_states.as_ptr() as *mut c_void,
                                self.dn_state_slot_stride_bytes,
                                dn.deltanet_idx * self.dn_state_layer_bytes,
                                self.d_batch_slot_ids.as_ptr(),
                                state_f16_i32,
                                self.d_dn_core_out.as_ptr() as *mut f32,
                                b_i32,
                                self.eps,
                                1,
                                st,
                            )
                        },
                        "qwen4m_deltanet_decode_batched",
                    )?;
                    let out_f32_q8 = if wants_fast32_q8_1(dn.ssm_out.dtype) {
                        hip_check(
                            unsafe {
                                qwen4_quantize_x_q8_1(
                                    self.d_dn_core_out.as_ptr(),
                                    self.d_x_q8_fast32.as_ptr() as *mut c_void,
                                    b_i32,
                                    self.dn_val_dim as i32,
                                    st,
                                )
                            },
                            "qwen4_quantize_x_q8_1(ssm_out_batched)",
                        )?;
                        Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
                    } else {
                        None
                    };
                    dispatch_gemm(
                        &dn.ssm_out,
                        self.d_dn_core_out.as_ptr(),
                        None,
                        out_f32_q8,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_block_out.as_ptr() as *mut f32,
                        b_i32,
                        embd_i32,
                        self.dn_val_dim as i32,
                        0,
                        st,
                        "gemm(ssm_out_batched)",
                    )?;
                }

                Qwen4AttnKind::Qsa(qsa) => {
                    dispatch_qsa_qkv(
                        qsa,
                        self.d_mixed.as_ptr(),
                        attn_grp,
                        attn_f32,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_qsa_q_full.as_ptr() as *mut f32,
                        self.d_qsa_k.as_ptr() as *mut f32,
                        self.d_qsa_v.as_ptr() as *mut f32,
                        b_i32,
                        embd_i32,
                        self.qsa_q_full_dim as i32,
                        self.qsa_kv_dim as i32,
                        st,
                    )?;
                    dispatch_gemm(
                        &qsa.indexer_q_proj,
                        self.d_mixed.as_ptr(),
                        None,
                        None,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_idx_q.as_ptr() as *mut f32,
                        b_i32,
                        self.idx_q_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(indexer.q_proj_batched)",
                    )?;
                    dispatch_gemm(
                        &qsa.indexer_k_proj,
                        self.d_mixed.as_ptr(),
                        None,
                        None,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_idx_k.as_ptr() as *mut f32,
                        b_i32,
                        self.idx_head_dim as i32,
                        embd_i32,
                        0,
                        st,
                        "gemm(indexer.k_proj_batched)",
                    )?;

                    let k_cache = unsafe {
                        (self.qsa_k_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.kv_layer_stride_bytes)
                            as *mut c_void
                    };
                    let v_cache = unsafe {
                        (self.qsa_v_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.kv_layer_stride_bytes)
                            as *mut c_void
                    };
                    let idx_cache = unsafe {
                        (self.qsa_idx_k_cache.as_ptr() as *mut u8)
                            .add(qsa.qsa_idx * self.idx_layer_stride_bytes)
                            as *mut c_void
                    };

                    if self.kv_type == KvCacheType::TurboQuant4 {
                        hip_check(
                            unsafe {
                                qwen4m_turbo4_qsa_prep_and_store_batched(
                                    self.d_qsa_q_full.as_ptr(),
                                    self.d_qsa_k.as_ptr(),
                                    self.d_qsa_v.as_ptr(),
                                    qsa.attn_q_norm.as_f32_ptr(),
                                    qsa.attn_k_norm.as_f32_ptr(),
                                    self.d_tq_params.as_ptr(),
                                    self.d_qsa_q_rot.as_ptr() as *mut f32,
                                    self.d_qsa_q_proj.as_ptr() as *mut f32,
                                    self.d_qsa_gate.as_ptr() as *mut f32,
                                    k_cache,
                                    v_cache,
                                    self.d_batch_block_tables.as_ptr(),
                                    self.max_pages_per_seq as i32,
                                    self.d_batch_pos.as_ptr(),
                                    b_i32,
                                    self.eps,
                                    st,
                                )
                            },
                            "qwen4m_turbo4_qsa_prep_and_store_batched",
                        )?;
                        hip_check(
                            unsafe {
                                qwen4m_qsa_prep_and_store_batched(
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    self.d_batch_block_tables.as_ptr(),
                                    self.max_pages_per_seq as i32,
                                    self.d_batch_pos.as_ptr(),
                                    self.d_batch_slot_ids.as_ptr(),
                                    self.d_idx_q.as_ptr(),
                                    self.d_idx_k.as_ptr(),
                                    qsa.indexer_q_norm.as_f32_ptr(),
                                    qsa.indexer_k_norm.as_f32_ptr(),
                                    self.d_idx_q_rot.as_ptr() as *mut f32,
                                    idx_cache,
                                    self.qsa_idx_tail.as_ptr() as *mut f32,
                                    self.qsa_idx_tail_slot_stride_floats,
                                    qsa.qsa_idx * 3 * self.idx_head_dim,
                                    QWEN4M_KV_F16,
                                    self.idx_kv_code,
                                    b_i32,
                                    self.eps,
                                    1,
                                    st,
                                )
                            },
                            "qwen4m_qsa_prep_and_store_batched(idx_only)",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                qwen4m_qsa_prep_and_store_batched(
                                    self.d_qsa_q_full.as_ptr(),
                                    self.d_qsa_k.as_ptr(),
                                    self.d_qsa_v.as_ptr(),
                                    qsa.attn_q_norm.as_f32_ptr(),
                                    qsa.attn_k_norm.as_f32_ptr(),
                                    self.d_qsa_q_rot.as_ptr() as *mut f32,
                                    self.d_qsa_gate.as_ptr() as *mut f32,
                                    k_cache,
                                    v_cache,
                                    self.d_batch_block_tables.as_ptr(),
                                    self.max_pages_per_seq as i32,
                                    self.d_batch_pos.as_ptr(),
                                    self.d_batch_slot_ids.as_ptr(),
                                    self.d_idx_q.as_ptr(),
                                    self.d_idx_k.as_ptr(),
                                    qsa.indexer_q_norm.as_f32_ptr(),
                                    qsa.indexer_k_norm.as_f32_ptr(),
                                    self.d_idx_q_rot.as_ptr() as *mut f32,
                                    idx_cache,
                                    self.qsa_idx_tail.as_ptr() as *mut f32,
                                    self.qsa_idx_tail_slot_stride_floats,
                                    qsa.qsa_idx * 3 * self.idx_head_dim,
                                    self.kv_code,
                                    self.idx_kv_code,
                                    b_i32,
                                    self.eps,
                                    1,
                                    st,
                                )
                            },
                            "qwen4m_qsa_prep_and_store_batched",
                        )?;
                    }

                    let (sel_ptr, nsel_ptr) = if key.use_sparse {
                        hip_check(
                            unsafe {
                                qwen4m_qsa_indexer_topk_batched(
                                    self.d_idx_q_rot.as_ptr(),
                                    idx_cache as *const c_void,
                                    self.d_batch_block_tables.as_ptr(),
                                    self.max_pages_per_seq as i32,
                                    self.d_batch_pos.as_ptr(),
                                    self.d_qsa_sel_blocks.as_ptr() as *mut i32,
                                    self.d_qsa_n_selected.as_ptr() as *mut i32,
                                    self.d_qsa_idx_ws.as_ptr() as *mut c_void,
                                    self.max_seq_idx_blocks as i32,
                                    self.idx_kv_code,
                                    b_i32,
                                    self.idx_top_k_blocks as i32,
                                    st,
                                )
                            },
                            "qwen4m_qsa_indexer_topk_batched",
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
                                qwen4m_turbo4_qsa_sparse_attn_batched(
                                    self.d_qsa_q_rot.as_ptr(),
                                    self.d_qsa_q_proj.as_ptr(),
                                    self.d_qsa_gate.as_ptr(),
                                    k_cache as *const c_void,
                                    v_cache as *const c_void,
                                    self.d_batch_block_tables.as_ptr(),
                                    self.max_pages_per_seq as i32,
                                    self.d_batch_pos.as_ptr(),
                                    sel_ptr,
                                    nsel_ptr,
                                    self.d_tq_params.as_ptr(),
                                    self.d_qsa_attn_out.as_ptr() as *mut f32,
                                    self.d_qsa_attn_ws.as_ptr() as *mut c_void,
                                    self.d_qsa_attn_ws.len(),
                                    b_i32,
                                    self.idx_top_k_blocks as i32,
                                    use_sparse_i32,
                                    key.fixed_n_splits,
                                    st,
                                )
                            },
                            "qwen4m_turbo4_qsa_sparse_attn_batched",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                qwen4m_qsa_sparse_attn_batched(
                                    self.d_qsa_q_rot.as_ptr(),
                                    self.d_qsa_gate.as_ptr(),
                                    k_cache as *const c_void,
                                    v_cache as *const c_void,
                                    self.d_batch_block_tables.as_ptr(),
                                    self.max_pages_per_seq as i32,
                                    self.d_batch_pos.as_ptr(),
                                    sel_ptr,
                                    nsel_ptr,
                                    self.d_qsa_attn_out.as_ptr() as *mut f32,
                                    self.d_qsa_attn_ws.as_ptr() as *mut c_void,
                                    self.d_qsa_attn_ws.len(),
                                    self.kv_code,
                                    b_i32,
                                    self.idx_top_k_blocks as i32,
                                    use_sparse_i32,
                                    key.fixed_n_splits,
                                    st,
                                )
                            },
                            "qwen4m_qsa_sparse_attn_batched",
                        )?;
                    }

                    let out_f32_q8 = if wants_fast32_q8_1(qsa.attn_output.dtype) {
                        hip_check(
                            unsafe {
                                qwen4_quantize_x_q8_1(
                                    self.d_qsa_attn_out.as_ptr(),
                                    self.d_x_q8_fast32.as_ptr() as *mut c_void,
                                    b_i32,
                                    self.qsa_q_dim as i32,
                                    st,
                                )
                            },
                            "qwen4_quantize_x_q8_1(attn_output_batched)",
                        )?;
                        Some(self.d_x_q8_fast32.as_ptr() as *const c_void)
                    } else {
                        None
                    };
                    dispatch_gemm(
                        &qsa.attn_output,
                        self.d_qsa_attn_out.as_ptr(),
                        None,
                        out_f32_q8,
                        self.d_x_q8_group.as_ptr() as *mut c_void,
                        self.d_block_out.as_ptr() as *mut f32,
                        b_i32,
                        embd_i32,
                        self.qsa_q_dim as i32,
                        0,
                        st,
                        "gemm(attn_output_batched)",
                    )?;
                }
            }

            let ffn_q8_target = if layer.moe.ffn_gate_exps.dtype == GgmlType::Q8_0
                || layer.moe.ffn_gate_shexp.dtype == GgmlType::Q8_0
            {
                HcQ8Target::Group128
            } else if wants_fast32_q8_1(layer.moe.ffn_gate_exps.dtype) {
                HcQ8Target::Fast32
            } else {
                HcQ8Target::None
            };
            let inj_next = inj_cur ^ 1;
            let (ffn_grp, ffn_f32) = launch_hc_combine_and_mix(
                &layer.hc_ffn,
                self.d_res_hc.as_ptr() as *mut f32,
                Some((
                    self.d_block_out.as_ptr(),
                    self.d_inject_w[inj_cur].as_ptr(),
                )),
                self.d_mixed.as_ptr() as *mut f32,
                ffn_q8_target,
                self.d_x_q8_group.as_ptr() as *mut c_void,
                self.d_x_q8_fast32.as_ptr() as *mut c_void,
                self.d_inject_w[inj_next].as_ptr() as *mut f32,
                self.d_hc_ws.as_ptr() as *mut c_void,
                b_i32,
                hc_i32,
                embd_i32,
                hc_lr_i32,
                self.eps,
                st,
            )?;
            inj_cur = inj_next;

            dispatch_moe_block(
                &layer.moe,
                self.d_mixed.as_ptr(),
                ffn_grp,
                ffn_f32,
                self.d_block_out.as_ptr() as *mut f32,
                &moe_sc,
                b_i32,
                embd_i32,
                self.n_experts as i32,
                self.n_experts_used as i32,
                self.moe_ff as i32,
                self.shexp_ff as i32,
                st,
            )?;
            pending_combine = true;
        }

        // Fused L39 FFN HC Combine + Output HC collapse + LM head (+ GPU Top-256 sampler!)
        let emit_q8 = weights.output_weight.dtype == GgmlType::Q8_0;
        let final_comb = if pending_combine {
            Some((
                self.d_block_out.as_ptr(),
                self.d_inject_w[inj_cur].as_ptr(),
            ))
        } else {
            None
        };
        let out_q8 = launch_hc_combine_and_output_mix(
            &weights.output_hc,
            self.d_res_hc.as_ptr() as *mut f32,
            final_comb,
            self.d_mixed.as_ptr() as *mut f32,
            emit_q8,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            self.d_hc_ws.as_ptr() as *mut c_void,
            b_i32,
            hc_i32,
            embd_i32,
            hc_lr_i32,
            self.eps,
            st,
        )?;
        let logits_ptr = if key.need_top256 {
            self.d_logits.as_ptr() as *mut f32
        } else {
            std::ptr::null_mut()
        };
        dispatch_lm_head(
            &weights.output_weight,
            self.d_mixed.as_ptr(),
            out_q8,
            self.d_x_q8_group.as_ptr() as *mut c_void,
            logits_ptr,
            self.d_argmax_ids.as_ptr() as *mut u32,
            self.d_argmax_vals.as_ptr() as *mut f32,
            self.d_lm_ws.as_ptr() as *mut c_void,
            b_i32,
            self.vocab as i32,
            embd_i32,
            st,
        )?;
        if key.need_top256 {
            hip_check(
                unsafe {
                    qwen4_logits_sample_top256_batched(
                        self.d_logits.as_ptr(),
                        self.d_sample_params.as_ptr(),
                        self.d_sample_part_max.as_ptr() as *mut f32,
                        self.d_sample_part_argmax.as_ptr() as *mut u32,
                        self.d_sample_out.as_ptr() as *mut u32,
                        b_i32,
                        self.vocab as i32,
                        st,
                    )
                },
                "qwen4_logits_sample_top256_batched",
            )?;
        }
        Ok(())
    }

    /// Batched paged decode step (`B = 1..=8`) for continuous batching (`--serve`),
    /// powered by a SINGLE replayable full-40L HIP Graph per `(B, need_top256, sparse, splits)`!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decode_batched_paged(
        &mut self,
        weights: &Qwen4Weights,
        tokens: &[u32],
        positions: &[usize],
        slot_ids: &[usize],
        block_tables: &[&[u32]],
        sample_params: Option<&[(f32, f32)]>, // (temp, thresh_delta <= 0)
        need_full_logits: bool,
        stream: &HipStream,
    ) -> Result<BatchedStepOutput, String> {
        let b = tokens.len();
        if b == 0 || b > MAX_BATCH_SEQS {
            return Err(format!(
                "forward_decode_batched_paged: B={} out of range 1..={}",
                b, MAX_BATCH_SEQS
            ));
        }
        if !self.is_paged_pool {
            return Err("forward_decode_batched_paged requires paged pool mode".to_string());
        }

        let st = stream.raw();
        let need_top256 = sample_params.is_some() || need_full_logits;

        self.pinned_batch_tokens.as_mut_slice()[..b].copy_from_slice(tokens);
        let mut max_pos = 0usize;
        for i in 0..b {
            max_pos = max_pos.max(positions[i]);
            self.pinned_batch_pos.as_mut_slice()[i] = positions[i] as i32;
            self.pinned_batch_slot_ids.as_mut_slice()[i] = slot_ids[i] as i32;
            let row = &mut self.pinned_batch_block_tables.as_mut_slice()
                [i * self.max_pages_per_seq..(i + 1) * self.max_pages_per_seq];
            let bt = block_tables[i];
            for (j, &p) in bt.iter().enumerate() {
                row[j] = p as i32;
            }
        }

        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.d_batch_tokens.as_mut_ptr() as *mut c_void,
                    self.pinned_batch_tokens.as_slice().as_ptr() as *const c_void,
                    b * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "h2d(d_batch_tokens)",
            )?;
            hip_check(
                hipMemcpyAsync(
                    self.d_batch_pos.as_mut_ptr() as *mut c_void,
                    self.pinned_batch_pos.as_slice().as_ptr() as *const c_void,
                    b * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "h2d(d_batch_pos)",
            )?;
            hip_check(
                hipMemcpyAsync(
                    self.d_batch_slot_ids.as_mut_ptr() as *mut c_void,
                    self.pinned_batch_slot_ids.as_slice().as_ptr() as *const c_void,
                    b * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "h2d(d_batch_slot_ids)",
            )?;
            hip_check(
                hipMemcpyAsync(
                    self.d_batch_block_tables.as_mut_ptr() as *mut c_void,
                    self.pinned_batch_block_tables.as_slice().as_ptr() as *const c_void,
                    b * self.max_pages_per_seq * 4,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    st,
                ),
                "h2d(d_batch_block_tables)",
            )?;
        }

        if !self.gpu_token_embd {
            weights
                .token_embd_host
                .embed_tokens_into(tokens, &mut self.pinned_embd[0].as_mut_slice()[..b * self.embd]);
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_embd_in.as_mut_ptr() as *mut c_void,
                        self.pinned_embd[0].as_slice().as_ptr() as *const c_void,
                        b * self.embd * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "h2d(d_embd_in batched)",
                )?;
            }
        }
        if self.has_ple && !self.gpu_ple {
            let ple_tbl = weights
                .ple_table_host
                .as_ref()
                .ok_or_else(|| "Missing host PleTable".to_string())?;
            for i in 0..b {
                let s = slot_ids[i];
                let prev = self.ple_prev_tokens_pool[s];
                ple_tbl.gather_single_into(
                    &prev,
                    tokens[i],
                    &mut self.pinned_ple[0].as_mut_slice()
                        [i * self.ple_total_dim..(i + 1) * self.ple_total_dim],
                );
                advance_host_ple_hist(&mut self.ple_prev_tokens_pool[s], &[tokens[i]]);
            }
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_ple_emb.as_mut_ptr() as *mut c_void,
                        self.pinned_ple[0].as_slice().as_ptr() as *const c_void,
                        b * self.ple_total_dim * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "h2d(d_ple_emb batched)",
                )?;
            }
        }

        if need_top256 {
            let sp = self.pinned_sample_params.as_mut_slice();
            for i in 0..b {
                let (t, d) = sample_params.and_then(|s| s.get(i).copied()).unwrap_or((1.0, -20.0));
                sp[i * 2] = t;
                sp[i * 2 + 1] = d;
            }
            unsafe {
                hip_check(
                    hipMemcpyAsync(
                        self.d_sample_params.as_mut_ptr() as *mut c_void,
                        self.pinned_sample_params.as_slice().as_ptr() as *const c_void,
                        b * 2 * 4,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        st,
                    ),
                    "h2d(d_sample_params)",
                )?;
            }
        }

        let use_sparse = (max_pos + 1) > (self.idx_top_k_blocks * 4 + 3);
        let fixed_n_splits = if max_pos < 256 {
            1
        } else {
            (16 / b).max(1) as i32
        };
        let key = BatchedGraphKey {
            batch_size: b,
            need_top256,
            use_sparse,
            fixed_n_splits,
            gpu_ple: self.gpu_ple,
        };

        if self.graphs_enabled {
            if !self.batched_graphs.contains_key(&key) {
                stream.sync()?;
                let exec = HipGraphExec::capture(stream, || {
                    self.launch_batched_graph_body(weights, key, stream)
                })?;
                self.batched_graphs.insert(key, exec);
            }
            self.batched_graphs.get(&key).unwrap().launch(stream)?;
        } else {
            self.launch_batched_graph_body(weights, key, stream)?;
        }

        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.pinned_argmax_id.as_mut_slice().as_mut_ptr() as *mut c_void,
                    self.d_argmax_ids.as_ptr() as *const c_void,
                    b * 4,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    st,
                ),
                "d2h(batched argmax)",
            )?;
            if need_top256 {
                hip_check(
                    hipMemcpyAsync(
                        self.pinned_sample_out.as_mut_slice().as_mut_ptr() as *mut c_void,
                        self.d_sample_out.as_ptr() as *const c_void,
                        b * QWEN4_SAMPLE_TOP256_ROW_WORDS * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "d2h(batched top256)",
                )?;
            }
            if need_full_logits {
                hip_check(
                    hipMemcpyAsync(
                        self.pinned_logits.as_mut_slice().as_mut_ptr() as *mut c_void,
                        self.d_logits.as_ptr() as *const c_void,
                        b * self.vocab * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        st,
                    ),
                    "d2h(batched full logits)",
                )?;
            }
        }
        stream.sync()?;

        Ok(BatchedStepOutput {
            argmax_ids: self.pinned_argmax_id.as_slice()[..b].to_vec(),
            top256_packed: if need_top256 {
                self.pinned_sample_out.as_slice()[..b * QWEN4_SAMPLE_TOP256_ROW_WORDS].to_vec()
            } else {
                Vec::new()
            },
            full_logits: if need_full_logits {
                self.pinned_logits.as_slice()[..b * self.vocab].to_vec()
            } else {
                Vec::new()
            },
        })
    }

    /// Reads the last `b * vocab` full logits currently on GPU (used on rare GPU Top-256 overflow!).
    pub fn download_last_batch_logits(
        &mut self,
        b: usize,
        stream: &HipStream,
    ) -> Result<Vec<f32>, String> {
        let count = b * self.vocab;
        unsafe {
            hip_check(
                hipMemcpyAsync(
                    self.pinned_logits.as_mut_slice().as_mut_ptr() as *mut c_void,
                    self.d_logits.as_ptr() as *const c_void,
                    count * 4,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    stream.raw(),
                ),
                "d2h(overflow logits)",
            )?;
        }
        stream.sync()?;
        Ok(self.pinned_logits.as_slice()[..count].to_vec())
    }
}

#[cfg(abyss_rocm)]
#[derive(Debug, Clone, Copy)]
struct Qwen4PackedSegment {
    slot_id: usize,
    offset: usize,
    len: usize,
    base_pos: usize,
    bt_row: usize,
}

#[cfg(abyss_rocm)]
#[inline]
fn advance_host_ple_hist(hist: &mut [u32; 2], tokens: &[u32]) {
    for &t in tokens {
        hist[0] = hist[1];
        hist[1] = t;
    }
}
