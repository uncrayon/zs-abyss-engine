//! 100% GPU-resident MoE-aware DFlash2 speculative drafter for `thinkingmachines/Inkling-2-Mini`.
//!
//! Architectural specifics (verified against `incoai/Inkling-2-Mini-DFlash2` `config.json` &
//! `sglang_inkling_dflash2.py`):
//! - 5-layer bidirectional block-diffusion drafter (`embd=2304`, `inter=6912`, `32Q/8KV/D=128`)
//! - `mask_token_id = 200056`, `valid_vocab = 200058`, `vocab_padded = 201024`
//! - `rope_theta = 10000.0` (standard NeoX full-128 RoPE — distinct from No-RoPE target!)
//! - Captures target post-residual hidden states at visits `[5, 23, 41]` and post-final-norm at `48`
//!   (`fc.weight` `[9216 -> 2304]`)
//! - 2048-token sliding-window ring buffer KV cache (`F16`, `40 MiB` across 5 layers)
//! - Dynamic grouped causal conv2 (`k=2`, `group_size=16`, `144` groups, `conv_proj_dim=576`)
//! - Exact `selector_softcap_mode = "after_correction"`: raw unary top-16 logits from borrowed
//!   target `output.weight` over `valid_vocab = 200058` (`unary_softcap = 0.0`), followed by
//!   rank-256 selector edge correction + `30.0 * tanh(raw / 30.0)` (`post_softcap = 30.0`)
//! - Ultra-fast `M <= 8` LDS-shared quarter-wave hardware `sudot4` GEMMs (`inkling_dflash_gemm_q8_1`)
//!   + fused FFN Gate+Up+SwiGLU (`inkling_dflash_gate_up_swiglu_q8_1`) for `Q8_0`, `ABYSS_Q5_128Z6`,
//!   and `ABYSS_Q4_128Z6` drafters
//! - MoE-optimal linear-chain verification (`M = 1..=8`, fixed or confidence-adaptive `auto`) via
//!   Bellman backward DP maximizing expected accepted prefix length.

#![allow(dead_code)]

use crate::gguf::GgufFile;
use crate::inkling_engine::ffi::{
    DeviceBuf, HipGraphExec, HipStream, PinnedBuf, INKLING_DFLASH_BLOCK_SIZE,
    INKLING_DFLASH_CONV_GROUP, INKLING_DFLASH_CONV_KERNEL, INKLING_DFLASH_CONV_PROJ_DIM,
    INKLING_DFLASH_FC_IN_DIM, INKLING_DFLASH_HEAD_DIM, INKLING_DFLASH_HIDDEN, INKLING_DFLASH_INTER,
    INKLING_DFLASH_KV_HEADS, INKLING_DFLASH_LAYERS, INKLING_DFLASH_LOGIT_SOFTCAP,
    INKLING_DFLASH_MASK_TOKEN_ID, INKLING_DFLASH_Q_HEADS, INKLING_DFLASH_RMS_EPS,
    INKLING_DFLASH_ROPE_THETA, INKLING_DFLASH_SEL_RANK, INKLING_DFLASH_SEL_TOPK,
    INKLING_DFLASH_SWA_WINDOW, INKLING_DFLASH_TARGET_TAPS, INKLING_DFLASH_VOCAB_PADDED,
};
use crate::inkling_engine::residency::{GpuResidentMultiGguf, GpuTensor, InklingWeights};
use crate::inkling_engine::target::DEFAULT_INKLING_EXTRACT_LAYERS;
use crate::inkling_engine::InklingSpec;
use crate::quant::GgmlType;
use crate::sampler::DraftTreeNode;
use std::collections::HashMap;
use std::path::Path;

#[cfg(abyss_rocm)]
use crate::inkling_engine::ffi::{
    hip_check, inkling_dflash_conv2, inkling_dflash_gate_up_swiglu_q8_1, inkling_dflash_gemm_q8_1,
    inkling_dflash_lm_head_top16, inkling_dflash_lm_head_top16_workspace_bytes,
    inkling_dflash_qk_rope_and_cache, inkling_dflash_qk_rope_and_cache_graph,
    inkling_dflash_quantize_x_q8_1, inkling_dflash_rmsnorm, inkling_dflash_selector_transitions,
    inkling_dflash_selector_transitions_graph, inkling_dflash_swa_attn,
    inkling_dflash_swa_attn_graph, inkling_dflash_swa_workspace_bytes, inkling_dflash_swiglu,
    inkling_gemm_f32, inkling_q8_1_row_bytes, inkling_rmsnorm_f32, InklingStream,
};

pub const DRAFT_N_LAYERS: usize = INKLING_DFLASH_LAYERS; // 5
pub const DRAFT_N_EMBD: usize = INKLING_DFLASH_HIDDEN; // 2304
pub const DRAFT_N_FF: usize = INKLING_DFLASH_INTER; // 6912
pub const DRAFT_N_HEAD: usize = INKLING_DFLASH_Q_HEADS; // 32
pub const DRAFT_N_KV_HEAD: usize = INKLING_DFLASH_KV_HEADS; // 8
pub const DRAFT_HEAD_DIM: usize = INKLING_DFLASH_HEAD_DIM; // 128
pub const DRAFT_Q_DIM: usize = DRAFT_N_HEAD * DRAFT_HEAD_DIM; // 4096
pub const DRAFT_KV_DIM: usize = DRAFT_N_KV_HEAD * DRAFT_HEAD_DIM; // 1024
pub const DRAFT_BLOCK_SIZE: usize = INKLING_DFLASH_BLOCK_SIZE; // 8
pub const DRAFT_N_POS: usize = DRAFT_BLOCK_SIZE - 1; // 7
pub const DRAFT_CONV_KERNEL: usize = INKLING_DFLASH_CONV_KERNEL; // 2
pub const DRAFT_CONV_GROUP: usize = INKLING_DFLASH_CONV_GROUP; // 16
pub const DRAFT_CONV_PROJ_DIM: usize = INKLING_DFLASH_CONV_PROJ_DIM; // 576
pub const DRAFT_SEL_RANK: usize = INKLING_DFLASH_SEL_RANK; // 256
pub const DRAFT_TOP_K: usize = INKLING_DFLASH_SEL_TOPK; // 16
pub const DRAFT_TARGET_TAPS: usize = INKLING_DFLASH_TARGET_TAPS; // 4
pub const DRAFT_FC_IN_DIM: usize = INKLING_DFLASH_FC_IN_DIM; // 9216
pub const DRAFT_SWA_WINDOW: usize = INKLING_DFLASH_SWA_WINDOW; // 2048
pub const MAX_INJECT_CHUNK: usize = 256;

/// Default minimum cumulative acceptance probability for confidence-adaptive truncation (`M=4..=8`).
pub const DEFAULT_ADAPTIVE_MIN_PROB: f32 = 0.05;
/// Default minimum linear chain length when confidence-adaptive truncation is enabled.
pub const DEFAULT_ADAPTIVE_MIN_LEN: usize = 4;

#[cfg(abyss_rocm)]
#[inline]
fn dflash_dtype_supports_q8_1(dtype: GgmlType) -> bool {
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
fn dispatch_inkling_dflash_gemm(
    w: &GpuTensor,
    x_f32: *const f32,
    x_q8_1_opt: Option<*const std::ffi::c_void>,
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
            if m <= DRAFT_BLOCK_SIZE as i32
                && (k & 31) == 0
                && dflash_dtype_supports_q8_1(w.dtype)
            {
                inkling_dflash_gemm_q8_1(w.dev_ptr, w.dtype_id(), x_q8, out, m, n, k, add_residual, st)
            } else {
                inkling_gemm_f32(w.dev_ptr, w.dtype_id(), x_f32, out, m, n, k, add_residual, st)
            }
        } else {
            inkling_gemm_f32(w.dev_ptr, w.dtype_id(), x_f32, out, m, n, k, add_residual, st)
        }
    };
    hip_check(rc, label)
}

/// Parsed architectural metadata for an `Inkling-2-Mini-DFlash2` drafter GGUF.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingDraftSpec {
    pub n_layers: usize,
    pub embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub selector_softcap: f32,
    pub selector_softcap_mode: String,
    pub target_layers: Vec<usize>,
    pub quant_format: String,
}

impl InklingDraftSpec {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let meta = &gguf.metadata;
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Draft GGUF missing 'general.architecture'".to_string())?;
        if arch != "dflash" {
            return Err(format!(
                "Expected draft GGUF architecture 'dflash', got '{}'",
                arch
            ));
        }

        let get_usize = |k: &str, def: usize| -> usize {
            meta.get(k).and_then(|v| v.as_usize()).unwrap_or(def)
        };
        let n_layers = get_usize("dflash.block_count", DRAFT_N_LAYERS);
        let embd = get_usize("dflash.embedding_length", DRAFT_N_EMBD);
        let n_ff = get_usize("dflash.feed_forward_length", DRAFT_N_FF);
        let n_head = get_usize("dflash.attention.head_count", DRAFT_N_HEAD);
        let n_kv_head = get_usize("dflash.attention.head_count_kv", DRAFT_N_KV_HEAD);
        let head_dim = get_usize("dflash.attention.key_length", DRAFT_HEAD_DIM);
        let block_size = get_usize("dflash.block_size", DRAFT_BLOCK_SIZE);
        let conv_kernel = get_usize("dflash.conv_kernel_size", DRAFT_CONV_KERNEL);
        let conv_group = get_usize("dflash.conv_group_size", DRAFT_CONV_GROUP);
        let selector_rank = get_usize("dflash.selector_rank", DRAFT_SEL_RANK);
        let selector_top_k = get_usize("dflash.selector_top_k", DRAFT_TOP_K);
        let sliding_window = get_usize("dflash.attention.sliding_window", DRAFT_SWA_WINDOW);
        let rope_theta = meta
            .get("dflash.rope.freq_base")
            .and_then(|v| v.as_f32())
            .unwrap_or(INKLING_DFLASH_ROPE_THETA);
        let rms_eps = meta
            .get("dflash.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(INKLING_DFLASH_RMS_EPS);

        let mask_token_id = meta
            .get("tokenizer.ggml.mask_token_id")
            .or_else(|| meta.get("dflash.mask_token_id"))
            .and_then(|v| v.as_u32())
            .unwrap_or(INKLING_DFLASH_MASK_TOKEN_ID);

        let target_layers = meta
            .get("dflash.target_layers")
            .and_then(|v| v.as_usize_vec())
            .unwrap_or_else(|| DEFAULT_INKLING_EXTRACT_LAYERS.to_vec());

        let selector_softcap = meta
            .get("dflash.selector_softcap")
            .or_else(|| meta.get("dflash.final_logit_softcapping"))
            .and_then(|v| v.as_f32())
            .unwrap_or(INKLING_DFLASH_LOGIT_SOFTCAP);

        let selector_softcap_mode = meta
            .get("dflash.selector_softcap_mode")
            .and_then(|v| v.as_str())
            .unwrap_or("after_correction")
            .to_string();
        if selector_softcap_mode != "after_correction"
            && selector_softcap_mode != "before_correction"
        {
            return Err(format!(
                "Unsupported dflash.selector_softcap_mode '{}'",
                selector_softcap_mode
            ));
        }

        let vocab_size = gguf
            .tensors
            .get("selector_predecessor.weight")
            .and_then(|t| t.dims.get(1).copied())
            .or_else(|| meta.get("dflash.vocab_size").and_then(|v| v.as_usize()))
            .unwrap_or(INKLING_DFLASH_VOCAB_PADDED);

        let quant_format = meta
            .get("abyss.quant_format")
            .and_then(|v| v.as_str())
            .unwrap_or("DFLASH2")
            .to_string();

        if n_layers != DRAFT_N_LAYERS
            || embd != DRAFT_N_EMBD
            || n_ff != DRAFT_N_FF
            || n_head != DRAFT_N_HEAD
            || n_kv_head != DRAFT_N_KV_HEAD
            || head_dim != DRAFT_HEAD_DIM
            || block_size != DRAFT_BLOCK_SIZE
            || conv_kernel != DRAFT_CONV_KERNEL
            || conv_group != DRAFT_CONV_GROUP
            || selector_rank != DRAFT_SEL_RANK
            || selector_top_k != DRAFT_TOP_K
            || sliding_window != DRAFT_SWA_WINDOW
            || target_layers.len() != DRAFT_TARGET_TAPS
        {
            return Err(format!(
                "Unsupported Inkling-2-Mini DFlash2 geometry: layers={} embd={} ff={} q={} kv={} d={} blk={} swa={} targets={:?}",
                n_layers, embd, n_ff, n_head, n_kv_head, head_dim, block_size, sliding_window, target_layers
            ));
        }

        Ok(Self {
            n_layers,
            embd,
            n_ff,
            n_head,
            n_kv_head,
            head_dim,
            block_size,
            conv_kernel,
            conv_group,
            selector_rank,
            selector_top_k,
            sliding_window,
            rope_theta,
            rms_eps,
            mask_token_id,
            vocab_size,
            selector_softcap,
            selector_softcap_mode,
            target_layers,
            quant_format,
        })
    }

    #[inline]
    pub fn softcap_after_correction(&self) -> bool {
        self.selector_softcap_mode == "after_correction"
    }

    pub fn validate_against_target(&self, target: &InklingSpec) -> Result<(), String> {
        if self.embd != target.hidden_size {
            return Err(format!(
                "Draft embd ({}) != target hidden_size ({})",
                self.embd, target.hidden_size
            ));
        }
        if self.vocab_size != target.vocab_padded {
            return Err(format!(
                "Draft vocab ({}) != target vocab_padded ({})",
                self.vocab_size, target.vocab_padded
            ));
        }
        if (self.mask_token_id as usize) >= target.vocab_padded {
            return Err(format!(
                "Draft mask_token_id ({}) >= target vocab_padded ({})",
                self.mask_token_id, target.vocab_padded
            ));
        }
        let max_visit = target.n_logical_layers();
        for w in self.target_layers.windows(2) {
            if w[0] >= w[1] {
                return Err(format!(
                    "Draft target_layers must be strictly increasing, got {:?}",
                    self.target_layers
                ));
            }
        }
        for &l in &self.target_layers {
            if l > max_visit {
                return Err(format!(
                    "Draft target_layer {} > target n_logical_layers {}",
                    l, max_visit
                ));
            }
        }
        Ok(())
    }
}

/// Fast header-only check verifying a draft GGUF matches `Inkling-2-Mini-DFlash2` (`dflash`, embd=2304).
pub fn is_inkling_dflash2_gguf<P: AsRef<Path>>(path: P) -> bool {
    let Ok(gguf) = GgufFile::open(path) else {
        return false;
    };
    InklingDraftSpec::from_gguf(&gguf).is_ok()
}

#[derive(Debug, Clone, Copy)]
pub struct InklingDraftLayerWeights {
    pub attn_norm: GpuTensor,
    pub attn_conv_base: GpuTensor,
    pub attn_conv_proj: GpuTensor,
    pub attn_q: GpuTensor,
    pub attn_k: GpuTensor,
    pub attn_v: GpuTensor,
    pub attn_q_norm: GpuTensor,
    pub attn_k_norm: GpuTensor,
    pub attn_output: GpuTensor,
    pub ffn_norm: GpuTensor,
    pub ffn_conv_base: GpuTensor,
    pub ffn_conv_proj: GpuTensor,
    pub ffn_gate: GpuTensor,
    pub ffn_up: GpuTensor,
    pub ffn_down: GpuTensor,
}

/// Zero-copy GPU-resident Inkling-2-Mini DFlash2 drafter weights (mixed-quant agnostic).
pub struct InklingDraftWeights {
    pub resident: GpuResidentMultiGguf,
    pub spec: InklingDraftSpec,
    pub fc_weight: GpuTensor,
    pub enc_output_norm: GpuTensor,
    pub output_norm: GpuTensor,
    pub selector_hidden: GpuTensor,
    pub selector_predecessor: GpuTensor,
    pub selector_successor: GpuTensor,
    pub layers: Vec<InklingDraftLayerWeights>,
}

impl InklingDraftWeights {
    pub fn load<P: AsRef<Path>>(path: P, target_spec: &InklingSpec) -> Result<Self, String> {
        let resident = GpuResidentMultiGguf::open_and_register(path, |_| true)?;
        let spec = InklingDraftSpec::from_gguf(resident.multi.primary())?;
        spec.validate_against_target(target_spec)?;

        let fc_weight =
            resident.resolve_tensor("fc.weight", &[DRAFT_FC_IN_DIM, DRAFT_N_EMBD], None)?;
        let enc_output_norm =
            resident.resolve_tensor("enc.output_norm.weight", &[DRAFT_N_EMBD], Some(GgmlType::F32))?;
        let output_norm =
            resident.resolve_tensor("output_norm.weight", &[DRAFT_N_EMBD], Some(GgmlType::F32))?;
        let selector_hidden = resident.resolve_tensor(
            "selector_hidden.weight",
            &[DRAFT_N_EMBD, DRAFT_SEL_RANK],
            None,
        )?;
        let selector_predecessor = resident.resolve_tensor(
            "selector_predecessor.weight",
            &[DRAFT_SEL_RANK, spec.vocab_size],
            None,
        )?;
        let selector_successor = resident.resolve_tensor(
            "selector_successor.weight",
            &[DRAFT_SEL_RANK, spec.vocab_size],
            None,
        )?;

        let mut layers = Vec::with_capacity(DRAFT_N_LAYERS);
        for il in 0..DRAFT_N_LAYERS {
            let p = |suffix: &str| format!("blk.{}.{}", il, suffix);
            layers.push(InklingDraftLayerWeights {
                attn_norm: resident.resolve_tensor(
                    &p("attn_norm.weight"),
                    &[DRAFT_N_EMBD],
                    Some(GgmlType::F32),
                )?,
                attn_conv_base: resident.resolve_tensor(
                    &p("attn_conv_base"),
                    &[DRAFT_N_EMBD, DRAFT_CONV_KERNEL, 2],
                    Some(GgmlType::F32),
                )?,
                attn_conv_proj: resident.resolve_tensor(
                    &p("attn_conv_proj.weight"),
                    &[DRAFT_N_EMBD, DRAFT_CONV_PROJ_DIM],
                    None,
                )?,
                attn_q: resident.resolve_tensor(
                    &p("attn_q.weight"),
                    &[DRAFT_N_EMBD, DRAFT_Q_DIM],
                    None,
                )?,
                attn_k: resident.resolve_tensor(
                    &p("attn_k.weight"),
                    &[DRAFT_N_EMBD, DRAFT_KV_DIM],
                    None,
                )?,
                attn_v: resident.resolve_tensor(
                    &p("attn_v.weight"),
                    &[DRAFT_N_EMBD, DRAFT_KV_DIM],
                    None,
                )?,
                attn_q_norm: resident.resolve_tensor(
                    &p("attn_q_norm.weight"),
                    &[DRAFT_HEAD_DIM],
                    Some(GgmlType::F32),
                )?,
                attn_k_norm: resident.resolve_tensor(
                    &p("attn_k_norm.weight"),
                    &[DRAFT_HEAD_DIM],
                    Some(GgmlType::F32),
                )?,
                attn_output: resident.resolve_tensor(
                    &p("attn_output.weight"),
                    &[DRAFT_Q_DIM, DRAFT_N_EMBD],
                    None,
                )?,
                ffn_norm: resident.resolve_tensor(
                    &p("ffn_norm.weight"),
                    &[DRAFT_N_EMBD],
                    Some(GgmlType::F32),
                )?,
                ffn_conv_base: resident.resolve_tensor(
                    &p("ffn_conv_base"),
                    &[DRAFT_N_EMBD, DRAFT_CONV_KERNEL, 2],
                    Some(GgmlType::F32),
                )?,
                ffn_conv_proj: resident.resolve_tensor(
                    &p("ffn_conv_proj.weight"),
                    &[DRAFT_N_EMBD, DRAFT_CONV_PROJ_DIM],
                    None,
                )?,
                ffn_gate: resident.resolve_tensor(
                    &p("ffn_gate.weight"),
                    &[DRAFT_N_EMBD, DRAFT_N_FF],
                    None,
                )?,
                ffn_up: resident.resolve_tensor(
                    &p("ffn_up.weight"),
                    &[DRAFT_N_EMBD, DRAFT_N_FF],
                    None,
                )?,
                ffn_down: resident.resolve_tensor(
                    &p("ffn_down.weight"),
                    &[DRAFT_N_FF, DRAFT_N_EMBD],
                    None,
                )?,
            });
        }

        Ok(Self {
            resident,
            spec,
            fc_weight,
            enc_output_norm,
            output_norm,
            selector_hidden,
            selector_predecessor,
            selector_successor,
            layers,
        })
    }
}

/// Host-RAM snapshot of the 5-layer DFlash2 2048-slot SWA ring buffer (~40 MiB in F16).
#[derive(Clone)]
pub struct InklingDFlash2SwaSnapshot {
    pub inject_pos: i32,
    pub ring_write_pos: i32,
    pub valid_len: usize,
    pub swa_k: Vec<Vec<u8>>,
    pub swa_v: Vec<Vec<u8>>,
}

impl InklingDFlash2SwaSnapshot {
    pub fn memory_bytes(&self) -> usize {
        self.swa_k.iter().map(|v| v.len()).sum::<usize>()
            + self.swa_v.iter().map(|v| v.len()).sum::<usize>()
            + 8
    }
}

/// Linear verification chain (`1 <= len <= 8`) built from Bellman DP over the rank-256 selector.
#[derive(Debug, Clone)]
pub struct InklingDraftLinearChain {
    /// `[anchor_token, draft_1, ..., draft_{M-1}]` (`len = M in 1..=8`).
    pub tokens: Vec<u32>,
    /// Linear `DraftTreeNode` representation (`parent[i] = i-1`, `children[i-1] = [i]`)
    /// with full top-16 conditional `sibling_dist` for lossless rejection sampling (`T > 0`).
    pub nodes: Vec<DraftTreeNode>,
    /// Cumulative prefix acceptance probability estimate at each node (`cum_probs[0] = 1.0`).
    pub cum_probs: Vec<f32>,
}

impl InklingDraftLinearChain {
    pub fn single_anchor(anchor_token: u32) -> Self {
        Self {
            tokens: vec![anchor_token],
            nodes: vec![DraftTreeNode {
                node_idx: 0,
                parent_idx: None,
                token_id: anchor_token,
                depth: 0,
                draft_prob: 1.0,
                sibling_dist: Vec::new(),
                children: Vec::new(),
            }],
            cum_probs: vec![1.0],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn n_drafted(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }
}

/// Exact Bellman backward DP maximizing expected accepted prefix length `E[accepted]`
/// over the 16x16 Markov chain transitions `transitions[d, u, v]` (`d = 0..7`), with
/// optional confidence-adaptive truncation (`adaptive_min_len` .. `max_chain_len`).
pub fn build_bellman_optimal_linear_chain(
    anchor_token: u32,
    top16_ids: &[u32],
    transitions: &[f32],
    max_chain_len: usize,
    adaptive_min_len: Option<usize>,
    adaptive_min_prob: f32,
) -> InklingDraftLinearChain {
    let max_len = max_chain_len.clamp(1, DRAFT_BLOCK_SIZE);
    let n_steps = max_len - 1;
    if n_steps == 0 {
        return InklingDraftLinearChain::single_anchor(anchor_token);
    }
    debug_assert!(top16_ids.len() >= n_steps * DRAFT_TOP_K);
    debug_assert!(transitions.len() >= n_steps * DRAFT_TOP_K * DRAFT_TOP_K);

    // 1. Row-wise softmax -> exact conditional transition probabilities p[d][u][v]
    let mut probs = vec![0.0f32; n_steps * DRAFT_TOP_K * DRAFT_TOP_K];
    for d in 0..n_steps {
        let n_u = if d == 0 { 1 } else { DRAFT_TOP_K };
        for u in 0..n_u {
            let base = (d * DRAFT_TOP_K + u) * DRAFT_TOP_K;
            let row = &transitions[base..base + DRAFT_TOP_K];
            let mut max_s = f32::NEG_INFINITY;
            for &s in row {
                if s.is_finite() && s > max_s {
                    max_s = s;
                }
            }
            if !max_s.is_finite() {
                let unif = 1.0f32 / (DRAFT_TOP_K as f32);
                for v in 0..DRAFT_TOP_K {
                    probs[base + v] = unif;
                }
                continue;
            }
            let mut exps = [0.0f64; DRAFT_TOP_K];
            let mut sum_exp = 0.0f64;
            for v in 0..DRAFT_TOP_K {
                let s = row[v];
                let e = if s.is_finite() {
                    ((s - max_s) as f64).exp()
                } else {
                    0.0
                };
                exps[v] = e;
                sum_exp += e;
            }
            let inv = if sum_exp > 0.0 {
                1.0 / sum_exp
            } else {
                1.0 / (DRAFT_TOP_K as f64)
            };
            for v in 0..DRAFT_TOP_K {
                probs[base + v] = if sum_exp > 0.0 {
                    (exps[v] * inv) as f32
                } else {
                    inv as f32
                };
            }
        }
    }

    // 2. Bellman backward DP:
    //    V[n_steps][u] = 0
    //    V[d][u] = max_v p[d][u][v] * (1.0 + V[d + 1][v])
    let mut val_next = [0.0f64; DRAFT_TOP_K];
    let mut val_cur = [0.0f64; DRAFT_TOP_K];
    let mut argmax_next = vec![0usize; n_steps * DRAFT_TOP_K];

    for d in (0..n_steps).rev() {
        let n_u = if d == 0 { 1 } else { DRAFT_TOP_K };
        for u in 0..n_u {
            let base = (d * DRAFT_TOP_K + u) * DRAFT_TOP_K;
            let mut best_v = 0usize;
            let mut best_val = -1.0f64;
            for v in 0..DRAFT_TOP_K {
                let p = probs[base + v] as f64;
                let cand = p * (1.0 + val_next[v]);
                if cand > best_val {
                    best_val = cand;
                    best_v = v;
                }
            }
            val_cur[u] = best_val.max(0.0);
            argmax_next[d * DRAFT_TOP_K + u] = best_v;
        }
        val_next = val_cur;
    }

    // 3. Forward trace from anchor (u = 0) with optional confidence-adaptive truncation
    let mut tokens = Vec::with_capacity(max_len);
    let mut nodes = Vec::with_capacity(max_len);
    let mut cum_probs = Vec::with_capacity(max_len);
    tokens.push(anchor_token);
    cum_probs.push(1.0);
    nodes.push(DraftTreeNode {
        node_idx: 0,
        parent_idx: None,
        token_id: anchor_token,
        depth: 0,
        draft_prob: 1.0,
        sibling_dist: Vec::new(),
        children: Vec::new(),
    });

    let mut prev_u = 0usize;
    let mut cum_p = 1.0f32;
    let min_keep = adaptive_min_len.unwrap_or(max_len).clamp(1, max_len);

    for d in 0..n_steps {
        let u = if d == 0 { 0 } else { prev_u };
        let v = argmax_next[d * DRAFT_TOP_K + u];
        let base = (d * DRAFT_TOP_K + u) * DRAFT_TOP_K;
        let step_p = probs[base + v];
        cum_p *= step_p;

        if adaptive_min_len.is_some() && tokens.len() >= min_keep && cum_p < adaptive_min_prob {
            break;
        }

        let tok = top16_ids[d * DRAFT_TOP_K + v];
        let mut sibling_dist = Vec::with_capacity(DRAFT_TOP_K);
        for r in 0..DRAFT_TOP_K {
            let p_r = probs[base + r];
            if p_r > 0.0 {
                sibling_dist.push((top16_ids[d * DRAFT_TOP_K + r], p_r));
            }
        }

        let parent_idx = tokens.len() - 1;
        let node_idx = tokens.len();
        nodes[parent_idx].children.push(node_idx);
        nodes.push(DraftTreeNode {
            node_idx,
            parent_idx: Some(parent_idx),
            token_id: tok,
            depth: d + 1,
            draft_prob: step_p,
            sibling_dist,
            children: Vec::new(),
        });
        tokens.push(tok);
        cum_probs.push(cum_p);
        prev_u = v;
    }

    InklingDraftLinearChain {
        tokens,
        nodes,
        cum_probs,
    }
}

/// Greedy step-by-step walk (`ABYSS_DFLASH_WALK=greedy`) matching SGLang's greedy `sample_path`.
pub fn build_greedy_linear_chain(
    anchor_token: u32,
    top16_ids: &[u32],
    transitions: &[f32],
    max_chain_len: usize,
    adaptive_min_len: Option<usize>,
    adaptive_min_prob: f32,
) -> InklingDraftLinearChain {
    let max_len = max_chain_len.clamp(1, DRAFT_BLOCK_SIZE);
    let n_steps = max_len - 1;
    if n_steps == 0 {
        return InklingDraftLinearChain::single_anchor(anchor_token);
    }

    let mut tokens = Vec::with_capacity(max_len);
    let mut nodes = Vec::with_capacity(max_len);
    let mut cum_probs = Vec::with_capacity(max_len);
    tokens.push(anchor_token);
    cum_probs.push(1.0);
    nodes.push(DraftTreeNode {
        node_idx: 0,
        parent_idx: None,
        token_id: anchor_token,
        depth: 0,
        draft_prob: 1.0,
        sibling_dist: Vec::new(),
        children: Vec::new(),
    });

    let mut prev_u = 0usize;
    let mut cum_p = 1.0f32;
    let min_keep = adaptive_min_len.unwrap_or(max_len).clamp(1, max_len);

    for d in 0..n_steps {
        let u = if d == 0 { 0 } else { prev_u };
        let base = (d * DRAFT_TOP_K + u) * DRAFT_TOP_K;
        let row = &transitions[base..base + DRAFT_TOP_K];

        let mut best_v = 0usize;
        let mut max_s = f32::NEG_INFINITY;
        for (v, &s) in row.iter().enumerate() {
            if s.is_finite() && s > max_s {
                max_s = s;
                best_v = v;
            }
        }
        let mut exps = [0.0f64; DRAFT_TOP_K];
        let mut sum_exp = 0.0f64;
        if max_s.is_finite() {
            for v in 0..DRAFT_TOP_K {
                let s = row[v];
                let e = if s.is_finite() {
                    ((s - max_s) as f64).exp()
                } else {
                    0.0
                };
                exps[v] = e;
                sum_exp += e;
            }
        }
        let inv = if sum_exp > 0.0 {
            1.0 / sum_exp
        } else {
            1.0 / (DRAFT_TOP_K as f64)
        };
        let step_p = if sum_exp > 0.0 {
            (exps[best_v] * inv) as f32
        } else {
            inv as f32
        };
        cum_p *= step_p;
        if adaptive_min_len.is_some() && tokens.len() >= min_keep && cum_p < adaptive_min_prob {
            break;
        }

        let tok = top16_ids[d * DRAFT_TOP_K + best_v];
        let mut sibling_dist = Vec::with_capacity(DRAFT_TOP_K);
        for r in 0..DRAFT_TOP_K {
            let p_r = if sum_exp > 0.0 {
                (exps[r] * inv) as f32
            } else {
                inv as f32
            };
            if p_r > 0.0 {
                sibling_dist.push((top16_ids[d * DRAFT_TOP_K + r], p_r));
            }
        }
        let parent_idx = tokens.len() - 1;
        let node_idx = tokens.len();
        nodes[parent_idx].children.push(node_idx);
        nodes.push(DraftTreeNode {
            node_idx,
            parent_idx: Some(parent_idx),
            token_id: tok,
            depth: d + 1,
            draft_prob: step_p,
            sibling_dist,
            children: Vec::new(),
        });
        tokens.push(tok);
        cum_probs.push(cum_p);
        prev_u = best_v;
    }

    InklingDraftLinearChain {
        tokens,
        nodes,
        cum_probs,
    }
}

/// GPU-resident executor for the 5-layer `Inkling-2-Mini-DFlash2` speculative drafter.
pub struct InklingDFlash2Executor {
    /// Captured 5-layer noise-block + LM-head top-16 + selector HIP Graphs keyed by
    /// `(draft_slot, fixed_n_splits)`. MUST be declared FIRST so graphs drop before `DeviceBuf`s!
    draft_graphs: HashMap<(usize, i32), HipGraphExec>,
    pub inject_pos: i32,
    /// Next logical write index into the 2048-slot SWA ring (`0..`; decoupled from `inject_pos`
    /// when resuming from a Radix prefix hit so `swa_k[0..valid_len]` has zero empty slots!).
    pub ring_write_pos: i32,
    /// Number of contiguous recent positions populated in `swa_k`/`swa_v` (`0..=DRAFT_SWA_WINDOW`).
    /// Reset to `0` by `skip_evicted_prefix`; checkpoint SWA snapshots require `is_swa_complete()`.
    pub valid_len: usize,
    num_slots: usize,
    slot_inject_pos: Vec<i32>,
    slot_ring_write_pos: Vec<i32>,
    slot_valid_len: Vec<usize>,
    pub kv_is_f16: i32,
    pub mask_token_id: u32,
    pub rope_theta: f32,
    pub vocab_padded: usize,
    pub valid_vocab: usize,
    pub unary_softcap: f32,
    pub post_softcap: f32,
    use_greedy_walk: bool,
    embed_norm_noise: bool,
    use_hip_graph: bool,

    // Multi-slot 5-layer 2048-slot SWA ring buffers (`num_slots` x 5 layers; F16: 40 MiB/slot)
    swa_k: Vec<Vec<DeviceBuf<u8>>>,
    swa_v: Vec<Vec<DeviceBuf<u8>>>,
    swa_layer_bytes: usize,

    // Feature injection staging (chunk <= 256)
    d_inj_inp: DeviceBuf<f32>,
    d_inj_k: DeviceBuf<f32>,
    d_inj_v: DeviceBuf<f32>,

    // Noise block forward buffers (M = 8)
    pinned_noise_embd: PinnedBuf<f32>,
    pinned_draft_meta: PinnedBuf<u32>,
    d_draft_meta: DeviceBuf<u32>,
    d_inp_l: DeviceBuf<f32>,
    d_x_norm: DeviceBuf<f32>,
    d_dyn: DeviceBuf<f32>,
    d_x_conv: DeviceBuf<f32>,
    d_q: DeviceBuf<f32>,
    d_k: DeviceBuf<f32>,
    d_v: DeviceBuf<f32>,
    d_attn_out: DeviceBuf<f32>,
    d_proj_out: DeviceBuf<f32>,
    d_ffn_gate: DeviceBuf<f32>,
    d_ffn_up: DeviceBuf<f32>,
    d_x_q8_1: DeviceBuf<u8>,
    d_swa_ws: DeviceBuf<u8>,

    // Final top-16 LM head + rank-256 selector buffers (M = 7 rows: positions 1..7)
    d_gate: DeviceBuf<f32>,
    d_top16_ids: DeviceBuf<u32>,
    d_top16_vals: DeviceBuf<f32>,
    d_top16_ws: DeviceBuf<u8>,
    d_transitions: DeviceBuf<f32>,

    // Single ~7.6 KiB pinned D2H landing buffers
    pinned_top16_ids: PinnedBuf<u32>,
    pinned_transitions: PinnedBuf<f32>,
}

impl InklingDFlash2Executor {
    pub fn new(
        target_weights: &InklingWeights,
        draft_weights: &InklingDraftWeights,
        stream: &HipStream,
    ) -> Result<Self, String> {
        Self::new_with_slots(target_weights, draft_weights, 1, stream)
    }

    pub fn new_with_slots(
        target_weights: &InklingWeights,
        draft_weights: &InklingDraftWeights,
        num_slots: usize,
        stream: &HipStream,
    ) -> Result<Self, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (target_weights, draft_weights, num_slots, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let num_slots = num_slots.max(1);
            let kv_is_f16 = 1i32;
            let elem_bytes = 2usize; // F16
            let swa_layer_bytes = DRAFT_SWA_WINDOW * DRAFT_KV_DIM * elem_bytes;
            let mut swa_k = Vec::with_capacity(num_slots);
            let mut swa_v = Vec::with_capacity(num_slots);
            for _ in 0..num_slots {
                let mut sk = Vec::with_capacity(DRAFT_N_LAYERS);
                let mut sv = Vec::with_capacity(DRAFT_N_LAYERS);
                for _ in 0..DRAFT_N_LAYERS {
                    sk.push(DeviceBuf::<u8>::alloc_zeroed(swa_layer_bytes, stream)?);
                    sv.push(DeviceBuf::<u8>::alloc_zeroed(swa_layer_bytes, stream)?);
                }
                swa_k.push(sk);
                swa_v.push(sv);
            }

            let swa_ws_bytes = unsafe {
                inkling_dflash_swa_workspace_bytes(
                    DRAFT_BLOCK_SIZE as i32,
                    DRAFT_N_HEAD as i32,
                    DRAFT_HEAD_DIM as i32,
                )
            }
            .max(256);
            let vocab_padded = draft_weights.spec.vocab_size;
            let valid_vocab = target_weights.spec.vocab_unpadded;
            let top16_ws_bytes = unsafe {
                inkling_dflash_lm_head_top16_workspace_bytes(
                    DRAFT_N_POS as i32,
                    valid_vocab as i32,
                )
            }
            .max(256);

            // Pre-embed MASK token (`200056`) into rows 1..7 ONCE so each draft step only
            // embeds row 0 (anchor_token, 9 KiB)!
            let mut pinned_noise_embd = PinnedBuf::<f32>::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?;
            let mask_id = draft_weights.spec.mask_token_id;
            let mask_ids = [mask_id; DRAFT_N_POS];
            target_weights.token_embd.embed_tokens_into(
                &mask_ids,
                &mut pinned_noise_embd.as_mut_slice()
                    [DRAFT_N_EMBD..DRAFT_BLOCK_SIZE * DRAFT_N_EMBD],
            );

            let q8_1_max_k = DRAFT_FC_IN_DIM.max(DRAFT_N_FF).max(DRAFT_Q_DIM);
            let q8_1_bytes =
                DRAFT_BLOCK_SIZE * unsafe { inkling_q8_1_row_bytes(q8_1_max_k as i32) };

            let (unary_softcap, post_softcap) = if draft_weights.spec.softcap_after_correction() {
                (0.0f32, draft_weights.spec.selector_softcap)
            } else {
                (draft_weights.spec.selector_softcap, 0.0f32)
            };

            let use_greedy_walk = std::env::var("ABYSS_DFLASH_WALK")
                .map(|v| v.eq_ignore_ascii_case("greedy"))
                .unwrap_or(false);
            // Inkling-2-Mini applies `token_embd_norm` immediately after embedding lookup;
            // verified live (`5.33 tok/step` with `embed_norm=true` vs `1.01` without).
            let embed_norm_noise = std::env::var("ABYSS_INKLING_DFLASH_EMBED_NORM")
                .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                .unwrap_or(true);
            let global_graph_ok = std::env::var("ABYSS_HIP_GRAPH")
                .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                .unwrap_or(true);
            let use_hip_graph = global_graph_ok
                && std::env::var("ABYSS_DFLASH_HIP_GRAPH")
                    .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                    .unwrap_or(true);

            let exec = Self {
                draft_graphs: HashMap::new(),
                inject_pos: 0,
                ring_write_pos: 0,
                valid_len: 0,
                num_slots,
                slot_inject_pos: vec![0i32; num_slots],
                slot_ring_write_pos: vec![0i32; num_slots],
                slot_valid_len: vec![0usize; num_slots],
                kv_is_f16,
                mask_token_id: mask_id,
                rope_theta: draft_weights.spec.rope_theta,
                vocab_padded,
                valid_vocab,
                unary_softcap,
                post_softcap,
                use_greedy_walk,
                embed_norm_noise,
                use_hip_graph,
                swa_k,
                swa_v,
                swa_layer_bytes,
                d_inj_inp: DeviceBuf::alloc(MAX_INJECT_CHUNK * DRAFT_N_EMBD)?,
                d_inj_k: DeviceBuf::alloc(MAX_INJECT_CHUNK * DRAFT_KV_DIM)?,
                d_inj_v: DeviceBuf::alloc(MAX_INJECT_CHUNK * DRAFT_KV_DIM)?,
                pinned_noise_embd,
                pinned_draft_meta: PinnedBuf::alloc(3)?,
                d_draft_meta: DeviceBuf::alloc(3)?,
                d_inp_l: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
                d_x_norm: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
                d_dyn: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_CONV_PROJ_DIM)?,
                d_x_conv: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
                d_q: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_Q_DIM)?,
                d_k: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_KV_DIM)?,
                d_v: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_KV_DIM)?,
                d_attn_out: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_Q_DIM)?,
                d_proj_out: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
                d_ffn_gate: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_FF)?,
                d_ffn_up: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_FF)?,
                d_x_q8_1: DeviceBuf::alloc(q8_1_bytes)?,
                d_swa_ws: DeviceBuf::alloc(swa_ws_bytes)?,
                d_gate: DeviceBuf::alloc(DRAFT_N_POS * DRAFT_SEL_RANK)?,
                d_top16_ids: DeviceBuf::alloc(DRAFT_N_POS * DRAFT_TOP_K)?,
                d_top16_vals: DeviceBuf::alloc(DRAFT_N_POS * DRAFT_TOP_K)?,
                d_top16_ws: DeviceBuf::alloc(top16_ws_bytes)?,
                d_transitions: DeviceBuf::alloc(DRAFT_N_POS * DRAFT_TOP_K * DRAFT_TOP_K)?,
                pinned_top16_ids: PinnedBuf::alloc(DRAFT_N_POS * DRAFT_TOP_K)?,
                pinned_transitions: PinnedBuf::alloc(DRAFT_N_POS * DRAFT_TOP_K * DRAFT_TOP_K)?,
            };
            stream.sync()?;
            Ok(exec)
        }
    }

    #[inline]
    fn sync_slot0_fields(&mut self) {
        self.inject_pos = self.slot_inject_pos[0];
        self.ring_write_pos = self.slot_ring_write_pos[0];
        self.valid_len = self.slot_valid_len[0];
    }

    #[inline]
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    #[inline]
    pub fn inject_pos_slot(&self, slot: usize) -> i32 {
        self.slot_inject_pos[slot]
    }

    #[inline]
    pub fn valid_len_slot(&self, slot: usize) -> usize {
        self.slot_valid_len[slot]
    }

    pub fn gpu_alloc_bytes(&self) -> usize {
        self.num_slots * self.swa_layer_bytes * DRAFT_N_LAYERS * 2
            + self.d_inj_inp.byte_len()
            + self.d_inj_k.byte_len()
            + self.d_inj_v.byte_len()
            + self.d_swa_ws.byte_len()
            + self.d_top16_ws.byte_len()
    }

    pub fn swa_snapshot_bytes(&self) -> usize {
        self.swa_layer_bytes * DRAFT_N_LAYERS * 2 + 8
    }

    pub fn reset(&mut self, stream: &HipStream) -> Result<(), String> {
        self.reset_slot(0, stream)
    }

    pub fn reset_slot(&mut self, slot: usize, stream: &HipStream) -> Result<(), String> {
        if slot >= self.num_slots {
            return Err(format!(
                "InklingDFlash2Executor::reset_slot invalid slot {} (max {})",
                slot, self.num_slots
            ));
        }
        for il in 0..DRAFT_N_LAYERS {
            self.swa_k[slot][il].zero_async(stream)?;
            self.swa_v[slot][il].zero_async(stream)?;
        }
        self.slot_inject_pos[slot] = 0;
        self.slot_ring_write_pos[slot] = 0;
        self.slot_valid_len[slot] = 0;
        if slot == 0 {
            self.sync_slot0_fields();
        }
        Ok(())
    }

    /// Advances `inject_pos` for early prompt tokens that will be overwritten by the 2048-token
    /// SWA ring anyway, keeping RoPE positions 100% aligned with `target_exec.n_past`.
    #[inline]
    pub fn skip_evicted_prefix(&mut self, n_tokens: usize) {
        self.skip_evicted_prefix_slot(0, n_tokens);
    }

    #[inline]
    pub fn skip_evicted_prefix_slot(&mut self, slot: usize, n_tokens: usize) {
        if n_tokens > 0 && slot < self.num_slots {
            self.slot_inject_pos[slot] += n_tokens as i32;
            self.slot_ring_write_pos[slot] = 0;
            self.slot_valid_len[slot] = 0;
            if slot == 0 {
                self.sync_slot0_fields();
            }
        }
    }

    /// Returns `true` iff all `min(inject_pos, DRAFT_SWA_WINDOW)` ring slots are populated
    /// with contiguous target features (zero gaps).
    #[inline]
    pub fn is_swa_complete(&self) -> bool {
        self.is_swa_complete_slot(0)
    }

    #[inline]
    pub fn is_swa_complete_slot(&self, slot: usize) -> bool {
        slot < self.num_slots
            && self.slot_valid_len[slot]
                == (self.slot_inject_pos[slot].max(0) as usize).min(DRAFT_SWA_WINDOW)
    }

    pub fn snapshot_swa(&self, stream: &HipStream) -> Result<InklingDFlash2SwaSnapshot, String> {
        self.snapshot_swa_slot(0, stream)
    }

    pub fn snapshot_swa_slot(
        &self,
        slot: usize,
        stream: &HipStream,
    ) -> Result<InklingDFlash2SwaSnapshot, String> {
        if slot >= self.num_slots {
            return Err(format!(
                "InklingDFlash2Executor::snapshot_swa_slot invalid slot {}",
                slot
            ));
        }
        let mut swa_k = Vec::with_capacity(DRAFT_N_LAYERS);
        let mut swa_v = Vec::with_capacity(DRAFT_N_LAYERS);
        for il in 0..DRAFT_N_LAYERS {
            let mut kb = vec![0u8; self.swa_layer_bytes];
            let mut vb = vec![0u8; self.swa_layer_bytes];
            self.swa_k[slot][il].copy_to_host_async(&mut kb, stream)?;
            self.swa_v[slot][il].copy_to_host_async(&mut vb, stream)?;
            swa_k.push(kb);
            swa_v.push(vb);
        }
        stream.sync()?;
        Ok(InklingDFlash2SwaSnapshot {
            inject_pos: self.slot_inject_pos[slot],
            ring_write_pos: self.slot_ring_write_pos[slot],
            valid_len: self.slot_valid_len[slot],
            swa_k,
            swa_v,
        })
    }

    pub fn restore_swa(
        &mut self,
        snap: &InklingDFlash2SwaSnapshot,
        stream: &HipStream,
    ) -> Result<(), String> {
        self.restore_swa_slot(0, snap, stream)
    }

    pub fn restore_swa_slot(
        &mut self,
        slot: usize,
        snap: &InklingDFlash2SwaSnapshot,
        stream: &HipStream,
    ) -> Result<(), String> {
        if slot >= self.num_slots {
            return Err(format!(
                "InklingDFlash2Executor::restore_swa_slot invalid slot {}",
                slot
            ));
        }
        if snap.swa_k.len() != DRAFT_N_LAYERS || snap.swa_v.len() != DRAFT_N_LAYERS {
            return Err("Inkling DFlash2 SWA snapshot layer count mismatch".to_string());
        }
        for il in 0..DRAFT_N_LAYERS {
            self.swa_k[slot][il].copy_from_host_async(&snap.swa_k[il], stream)?;
            self.swa_v[slot][il].copy_from_host_async(&snap.swa_v[il], stream)?;
        }
        self.slot_inject_pos[slot] = snap.inject_pos;
        self.slot_ring_write_pos[slot] = snap.ring_write_pos;
        self.slot_valid_len[slot] = snap.valid_len;
        if slot == 0 {
            self.sync_slot0_fields();
        }
        stream.sync()?;
        Ok(())
    }

    /// Injects `n_tokens` contiguous target captured features (`[n_tokens, 9216]` FP32 on GPU)
    /// into all 5 DFlash2 SWA ring buffers of slot `0` (zero D2H transfers!).
    pub fn inject_features_gpu(
        &mut self,
        draft_weights: &InklingDraftWeights,
        d_features: *const f32,
        n_tokens: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        self.inject_features_gpu_slot(0, draft_weights, d_features, n_tokens, stream)
    }

    /// Injects `n_tokens` contiguous target captured features into drafter SWA slot `slot`.
    pub fn inject_features_gpu_slot(
        &mut self,
        slot: usize,
        draft_weights: &InklingDraftWeights,
        d_features: *const f32,
        n_tokens: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if n_tokens == 0 {
            return Ok(());
        }
        if slot >= self.num_slots {
            return Err(format!(
                "InklingDFlash2Executor::inject_features_gpu_slot invalid slot {} (max {})",
                slot, self.num_slots
            ));
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (draft_weights, d_features, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let st = stream.raw();
            let eps = draft_weights.spec.rms_eps;
            let mut offset = 0usize;
            while offset < n_tokens {
                let chunk = (n_tokens - offset).min(MAX_INJECT_CHUNK);
                let c_i32 = chunk as i32;
                let base_pos = self.slot_inject_pos[slot];
                let ring_pos = self.slot_ring_write_pos[slot];
                let feat_chunk_ptr = unsafe { d_features.add(offset * DRAFT_FC_IN_DIM) };

                // 1. fc projection: [c, 9216] -> [c, 2304]
                let fc_q8_opt = if chunk <= DRAFT_BLOCK_SIZE
                    && dflash_dtype_supports_q8_1(draft_weights.fc_weight.dtype)
                {
                    hip_check(
                        unsafe {
                            inkling_dflash_quantize_x_q8_1(
                                feat_chunk_ptr,
                                self.d_x_q8_1.as_mut_void_ptr(),
                                c_i32,
                                DRAFT_FC_IN_DIM as i32,
                                st,
                            )
                        },
                        "inkling dflash inject fc quantize_q8_1",
                    )?;
                    Some(self.d_x_q8_1.as_void_ptr())
                } else {
                    None
                };
                dispatch_inkling_dflash_gemm(
                    &draft_weights.fc_weight,
                    feat_chunk_ptr,
                    fc_q8_opt,
                    self.d_inj_inp.as_mut_ptr(),
                    c_i32,
                    DRAFT_N_EMBD as i32,
                    DRAFT_FC_IN_DIM as i32,
                    0,
                    st,
                    "inkling dflash inject fc",
                )?;

                // 2. enc.output_norm in-place
                hip_check(
                    unsafe {
                        inkling_dflash_rmsnorm(
                            self.d_inj_inp.as_ptr(),
                            draft_weights.enc_output_norm.as_f32_ptr(),
                            self.d_inj_inp.as_mut_ptr(),
                            c_i32,
                            DRAFT_N_EMBD as i32,
                            eps,
                            st,
                        )
                    },
                    "inkling dflash inject enc_output_norm",
                )?;

                let inj_q8_opt = if chunk <= DRAFT_BLOCK_SIZE {
                    hip_check(
                        unsafe {
                            inkling_dflash_quantize_x_q8_1(
                                self.d_inj_inp.as_ptr(),
                                self.d_x_q8_1.as_mut_void_ptr(),
                                c_i32,
                                DRAFT_N_EMBD as i32,
                                st,
                            )
                        },
                        "inkling dflash inject kv quantize_q8_1",
                    )?;
                    Some(self.d_x_q8_1.as_void_ptr())
                } else {
                    None
                };

                // 3. Per-layer K/V projection + K-norm + RoPE(10000) + ring write
                for il in 0..DRAFT_N_LAYERS {
                    let layer = &draft_weights.layers[il];
                    dispatch_inkling_dflash_gemm(
                        &layer.attn_k,
                        self.d_inj_inp.as_ptr(),
                        inj_q8_opt,
                        self.d_inj_k.as_mut_ptr(),
                        c_i32,
                        DRAFT_KV_DIM as i32,
                        DRAFT_N_EMBD as i32,
                        0,
                        st,
                        "inkling dflash inject attn_k",
                    )?;
                    dispatch_inkling_dflash_gemm(
                        &layer.attn_v,
                        self.d_inj_inp.as_ptr(),
                        inj_q8_opt,
                        self.d_inj_v.as_mut_ptr(),
                        c_i32,
                        DRAFT_KV_DIM as i32,
                        DRAFT_N_EMBD as i32,
                        0,
                        st,
                        "inkling dflash inject attn_v",
                    )?;
                    hip_check(
                        unsafe {
                            inkling_dflash_qk_rope_and_cache(
                                std::ptr::null(),
                                self.d_inj_k.as_ptr(),
                                self.d_inj_v.as_ptr(),
                                std::ptr::null(),
                                layer.attn_k_norm.as_f32_ptr(),
                                std::ptr::null(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                self.swa_k[slot][il].as_mut_void_ptr(),
                                self.swa_v[slot][il].as_mut_void_ptr(),
                                self.kv_is_f16,
                                c_i32,
                                base_pos,
                                ring_pos,
                                DRAFT_SWA_WINDOW as i32,
                                self.rope_theta,
                                eps,
                                st,
                            )
                        },
                        "inkling dflash inject qk_rope_and_cache",
                    )?;
                }

                self.slot_inject_pos[slot] += c_i32;
                self.slot_ring_write_pos[slot] += c_i32;
                self.slot_valid_len[slot] =
                    (self.slot_valid_len[slot] + chunk).min(DRAFT_SWA_WINDOW);
                offset += chunk;
            }
            if slot == 0 {
                self.sync_slot0_fields();
            }
            Ok(())
        }
    }

    #[cfg(abyss_rocm)]
    #[allow(clippy::too_many_arguments)]
    fn record_draft_noise_block(
        &mut self,
        slot: usize,
        use_graph: bool,
        fixed_n_splits: i32,
        base_pos: i32,
        swa_len: i32,
        anchor_token: u32,
        target_weights: &InklingWeights,
        draft_weights: &InklingDraftWeights,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let eps = draft_weights.spec.rms_eps;
        let m8 = DRAFT_BLOCK_SIZE as i32;
        let d_base_pos = self.d_draft_meta.as_ptr() as *const i32;
        let d_swa_len = unsafe { (self.d_draft_meta.as_ptr() as *const i32).add(1) };
        let d_anchor_token = unsafe { self.d_draft_meta.as_ptr().add(2) };

        if self.embed_norm_noise {
            hip_check(
                unsafe {
                    inkling_rmsnorm_f32(
                        self.d_inp_l.as_ptr(),
                        target_weights.token_embd_norm.dev_ptr,
                        target_weights.token_embd_norm.dtype_id(),
                        self.d_inp_l.as_mut_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        target_weights.spec.rms_norm_eps,
                        st,
                    )
                },
                "inkling dflash embed_norm_noise",
            )?;
        }

        for il in 0..DRAFT_N_LAYERS {
            let layer = &draft_weights.layers[il];

            // ---- Attention block ----
            hip_check(
                unsafe {
                    inkling_dflash_rmsnorm(
                        self.d_inp_l.as_ptr(),
                        layer.attn_norm.as_f32_ptr(),
                        self.d_x_norm.as_mut_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        eps,
                        st,
                    )
                },
                "inkling dflash attn rmsnorm",
            )?;
            let conv_q8_opt = if dflash_dtype_supports_q8_1(layer.attn_conv_proj.dtype) {
                hip_check(
                    unsafe {
                        inkling_dflash_quantize_x_q8_1(
                            self.d_x_norm.as_ptr(),
                            self.d_x_q8_1.as_mut_void_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            st,
                        )
                    },
                    "inkling dflash attn_conv_proj quantize_q8_1",
                )?;
                Some(self.d_x_q8_1.as_void_ptr())
            } else {
                None
            };
            dispatch_inkling_dflash_gemm(
                &layer.attn_conv_proj,
                self.d_x_norm.as_ptr(),
                conv_q8_opt,
                self.d_dyn.as_mut_ptr(),
                m8,
                DRAFT_CONV_PROJ_DIM as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "inkling dflash attn_conv_proj",
            )?;
            hip_check(
                unsafe {
                    inkling_dflash_conv2(
                        self.d_x_norm.as_ptr(),
                        self.d_dyn.as_ptr(),
                        layer.attn_conv_base.as_f32_ptr(),
                        std::ptr::null(),
                        self.d_x_conv.as_mut_ptr(),
                        DRAFT_N_EMBD as i32,
                        DRAFT_CONV_GROUP as i32,
                        m8,
                        m8,
                        0,
                        st,
                    )
                },
                "inkling dflash attn_conv2 side0",
            )?;

            hip_check(
                unsafe {
                    inkling_dflash_quantize_x_q8_1(
                        self.d_x_conv.as_ptr(),
                        self.d_x_q8_1.as_mut_void_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        st,
                    )
                },
                "inkling dflash attn qkv quantize_q8_1",
            )?;
            let qkv_q8 = Some(self.d_x_q8_1.as_void_ptr());
            dispatch_inkling_dflash_gemm(
                &layer.attn_q,
                self.d_x_conv.as_ptr(),
                qkv_q8,
                self.d_q.as_mut_ptr(),
                m8,
                DRAFT_Q_DIM as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "inkling dflash attn_q",
            )?;
            dispatch_inkling_dflash_gemm(
                &layer.attn_k,
                self.d_x_conv.as_ptr(),
                qkv_q8,
                self.d_k.as_mut_ptr(),
                m8,
                DRAFT_KV_DIM as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "inkling dflash attn_k",
            )?;
            dispatch_inkling_dflash_gemm(
                &layer.attn_v,
                self.d_x_conv.as_ptr(),
                qkv_q8,
                self.d_v.as_mut_ptr(),
                m8,
                DRAFT_KV_DIM as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "inkling dflash attn_v",
            )?;

            if use_graph {
                hip_check(
                    unsafe {
                        inkling_dflash_qk_rope_and_cache_graph(
                            self.d_q.as_ptr(),
                            self.d_k.as_ptr(),
                            layer.attn_q_norm.as_f32_ptr(),
                            layer.attn_k_norm.as_f32_ptr(),
                            self.d_q.as_mut_ptr(),
                            self.d_k.as_mut_ptr(),
                            self.kv_is_f16,
                            m8,
                            d_base_pos,
                            self.rope_theta,
                            eps,
                            st,
                        )
                    },
                    "inkling dflash noise qk_rope_graph",
                )?;
                hip_check(
                    unsafe {
                        inkling_dflash_swa_attn_graph(
                            self.d_q.as_ptr(),
                            self.swa_k[slot][il].as_void_ptr(),
                            self.swa_v[slot][il].as_void_ptr(),
                            self.d_k.as_ptr(),
                            self.d_v.as_ptr(),
                            self.d_attn_out.as_mut_ptr(),
                            self.d_swa_ws.as_mut_void_ptr(),
                            self.d_swa_ws.byte_len(),
                            self.kv_is_f16,
                            d_swa_len,
                            m8,
                            fixed_n_splits,
                            st,
                        )
                    },
                    "inkling dflash swa_attn_graph",
                )?;
            } else {
                hip_check(
                    unsafe {
                        inkling_dflash_qk_rope_and_cache(
                            self.d_q.as_ptr(),
                            self.d_k.as_ptr(),
                            std::ptr::null(),
                            layer.attn_q_norm.as_f32_ptr(),
                            layer.attn_k_norm.as_f32_ptr(),
                            std::ptr::null(),
                            self.d_q.as_mut_ptr(),
                            self.d_k.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            self.kv_is_f16,
                            m8,
                            base_pos,
                            0,
                            DRAFT_SWA_WINDOW as i32,
                            self.rope_theta,
                            eps,
                            st,
                        )
                    },
                    "inkling dflash noise qk_rope",
                )?;

                let k_ring_ptr = if swa_len == 0 {
                    std::ptr::null()
                } else {
                    self.swa_k[slot][il].as_void_ptr()
                };
                let v_ring_ptr = if swa_len == 0 {
                    std::ptr::null()
                } else {
                    self.swa_v[slot][il].as_void_ptr()
                };
                hip_check(
                    unsafe {
                        inkling_dflash_swa_attn(
                            self.d_q.as_ptr(),
                            k_ring_ptr,
                            v_ring_ptr,
                            self.d_k.as_ptr(),
                            self.d_v.as_ptr(),
                            self.d_attn_out.as_mut_ptr(),
                            self.d_swa_ws.as_mut_void_ptr(),
                            self.d_swa_ws.byte_len(),
                            self.kv_is_f16,
                            swa_len,
                            m8,
                            st,
                        )
                    },
                    "inkling dflash swa_attn",
                )?;
            }

            hip_check(
                unsafe {
                    inkling_dflash_quantize_x_q8_1(
                        self.d_attn_out.as_ptr(),
                        self.d_x_q8_1.as_mut_void_ptr(),
                        m8,
                        DRAFT_Q_DIM as i32,
                        st,
                    )
                },
                "inkling dflash attn_out quantize_q8_1",
            )?;
            dispatch_inkling_dflash_gemm(
                &layer.attn_output,
                self.d_attn_out.as_ptr(),
                Some(self.d_x_q8_1.as_void_ptr()),
                self.d_proj_out.as_mut_ptr(),
                m8,
                DRAFT_N_EMBD as i32,
                DRAFT_Q_DIM as i32,
                0,
                st,
                "inkling dflash attn_output",
            )?;
            hip_check(
                unsafe {
                    inkling_dflash_conv2(
                        self.d_proj_out.as_ptr(),
                        self.d_dyn.as_ptr(),
                        layer.attn_conv_base.as_f32_ptr(),
                        self.d_inp_l.as_ptr(),
                        self.d_inp_l.as_mut_ptr(),
                        DRAFT_N_EMBD as i32,
                        DRAFT_CONV_GROUP as i32,
                        m8,
                        m8,
                        1,
                        st,
                    )
                },
                "inkling dflash attn_conv2 side1+res",
            )?;

            // ---- FFN block ----
            hip_check(
                unsafe {
                    inkling_dflash_rmsnorm(
                        self.d_inp_l.as_ptr(),
                        layer.ffn_norm.as_f32_ptr(),
                        self.d_x_norm.as_mut_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        eps,
                        st,
                    )
                },
                "inkling dflash ffn rmsnorm",
            )?;
            let ffn_conv_q8 = if dflash_dtype_supports_q8_1(layer.ffn_conv_proj.dtype) {
                hip_check(
                    unsafe {
                        inkling_dflash_quantize_x_q8_1(
                            self.d_x_norm.as_ptr(),
                            self.d_x_q8_1.as_mut_void_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            st,
                        )
                    },
                    "inkling dflash ffn_conv_proj quantize_q8_1",
                )?;
                Some(self.d_x_q8_1.as_void_ptr())
            } else {
                None
            };
            dispatch_inkling_dflash_gemm(
                &layer.ffn_conv_proj,
                self.d_x_norm.as_ptr(),
                ffn_conv_q8,
                self.d_dyn.as_mut_ptr(),
                m8,
                DRAFT_CONV_PROJ_DIM as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "inkling dflash ffn_conv_proj",
            )?;
            hip_check(
                unsafe {
                    inkling_dflash_conv2(
                        self.d_x_norm.as_ptr(),
                        self.d_dyn.as_ptr(),
                        layer.ffn_conv_base.as_f32_ptr(),
                        std::ptr::null(),
                        self.d_x_conv.as_mut_ptr(),
                        DRAFT_N_EMBD as i32,
                        DRAFT_CONV_GROUP as i32,
                        m8,
                        m8,
                        0,
                        st,
                    )
                },
                "inkling dflash ffn_conv2 side0",
            )?;
            hip_check(
                unsafe {
                    inkling_dflash_quantize_x_q8_1(
                        self.d_x_conv.as_ptr(),
                        self.d_x_q8_1.as_mut_void_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        st,
                    )
                },
                "inkling dflash ffn gate_up quantize_q8_1",
            )?;
            if layer.ffn_gate.dtype == layer.ffn_up.dtype
                && dflash_dtype_supports_q8_1(layer.ffn_gate.dtype)
            {
                hip_check(
                    unsafe {
                        inkling_dflash_gate_up_swiglu_q8_1(
                            layer.ffn_gate.dev_ptr,
                            layer.ffn_up.dev_ptr,
                            layer.ffn_gate.dtype_id(),
                            self.d_x_q8_1.as_void_ptr(),
                            self.d_ffn_gate.as_mut_ptr(),
                            m8,
                            DRAFT_N_FF as i32,
                            DRAFT_N_EMBD as i32,
                            st,
                        )
                    },
                    "inkling dflash ffn gate_up_swiglu_q8_1",
                )?;
            } else {
                let fg_q8 = Some(self.d_x_q8_1.as_void_ptr());
                dispatch_inkling_dflash_gemm(
                    &layer.ffn_gate,
                    self.d_x_conv.as_ptr(),
                    fg_q8,
                    self.d_ffn_gate.as_mut_ptr(),
                    m8,
                    DRAFT_N_FF as i32,
                    DRAFT_N_EMBD as i32,
                    0,
                    st,
                    "inkling dflash ffn_gate",
                )?;
                dispatch_inkling_dflash_gemm(
                    &layer.ffn_up,
                    self.d_x_conv.as_ptr(),
                    fg_q8,
                    self.d_ffn_up.as_mut_ptr(),
                    m8,
                    DRAFT_N_FF as i32,
                    DRAFT_N_EMBD as i32,
                    0,
                    st,
                    "inkling dflash ffn_up",
                )?;
                hip_check(
                    unsafe {
                        inkling_dflash_swiglu(
                            self.d_ffn_gate.as_ptr(),
                            self.d_ffn_up.as_ptr(),
                            self.d_ffn_gate.as_mut_ptr(),
                            (DRAFT_BLOCK_SIZE * DRAFT_N_FF) as i32,
                            st,
                        )
                    },
                    "inkling dflash ffn swiglu",
                )?;
            }

            hip_check(
                unsafe {
                    inkling_dflash_quantize_x_q8_1(
                        self.d_ffn_gate.as_ptr(),
                        self.d_x_q8_1.as_mut_void_ptr(),
                        m8,
                        DRAFT_N_FF as i32,
                        st,
                    )
                },
                "inkling dflash ffn_down quantize_q8_1",
            )?;
            dispatch_inkling_dflash_gemm(
                &layer.ffn_down,
                self.d_ffn_gate.as_ptr(),
                Some(self.d_x_q8_1.as_void_ptr()),
                self.d_proj_out.as_mut_ptr(),
                m8,
                DRAFT_N_EMBD as i32,
                DRAFT_N_FF as i32,
                0,
                st,
                "inkling dflash ffn_down",
            )?;
            hip_check(
                unsafe {
                    inkling_dflash_conv2(
                        self.d_proj_out.as_ptr(),
                        self.d_dyn.as_ptr(),
                        layer.ffn_conv_base.as_f32_ptr(),
                        self.d_inp_l.as_ptr(),
                        self.d_inp_l.as_mut_ptr(),
                        DRAFT_N_EMBD as i32,
                        DRAFT_CONV_GROUP as i32,
                        m8,
                        m8,
                        1,
                        st,
                    )
                },
                "inkling dflash ffn_conv2 side1+res",
            )?;
        }

        // ---- Final head + Rank-256 selector on rows 1..7 ONLY (skipping anchor row 0!) ----
        let m7 = DRAFT_N_POS as i32;
        let inp_rows_1_to_7 = unsafe { self.d_inp_l.as_ptr().add(DRAFT_N_EMBD) };
        hip_check(
            unsafe {
                inkling_dflash_rmsnorm(
                    inp_rows_1_to_7,
                    draft_weights.output_norm.as_f32_ptr(),
                    self.d_x_norm.as_mut_ptr(),
                    m7,
                    DRAFT_N_EMBD as i32,
                    eps,
                    st,
                )
            },
            "inkling dflash output_norm rows 1..7",
        )?;

        hip_check(
            unsafe {
                inkling_dflash_lm_head_top16(
                    target_weights.output_weight.dev_ptr,
                    target_weights.output_weight.dtype_id(),
                    self.d_x_norm.as_ptr(),
                    self.unary_softcap,
                    self.d_top16_ids.as_mut_ptr(),
                    self.d_top16_vals.as_mut_ptr(),
                    self.d_top16_ws.as_mut_void_ptr(),
                    m7,
                    self.valid_vocab as i32,
                    DRAFT_N_EMBD as i32,
                    st,
                )
            },
            "inkling dflash lm_head_top16",
        )?;

        let sel_q8_opt = if dflash_dtype_supports_q8_1(draft_weights.selector_hidden.dtype) {
            hip_check(
                unsafe {
                    inkling_dflash_quantize_x_q8_1(
                        self.d_x_norm.as_ptr(),
                        self.d_x_q8_1.as_mut_void_ptr(),
                        m7,
                        DRAFT_N_EMBD as i32,
                        st,
                    )
                },
                "inkling dflash selector_hidden quantize_q8_1",
            )?;
            Some(self.d_x_q8_1.as_void_ptr())
        } else {
            None
        };
        dispatch_inkling_dflash_gemm(
            &draft_weights.selector_hidden,
            self.d_x_norm.as_ptr(),
            sel_q8_opt,
            self.d_gate.as_mut_ptr(),
            m7,
            DRAFT_SEL_RANK as i32,
            DRAFT_N_EMBD as i32,
            0,
            st,
            "inkling dflash selector_hidden",
        )?;

        if use_graph {
            hip_check(
                unsafe {
                    inkling_dflash_selector_transitions_graph(
                        self.d_gate.as_ptr(),
                        self.d_top16_ids.as_ptr(),
                        self.d_top16_vals.as_ptr(),
                        draft_weights.selector_predecessor.dev_ptr,
                        draft_weights.selector_predecessor.dtype_id(),
                        draft_weights.selector_successor.dev_ptr,
                        draft_weights.selector_successor.dtype_id(),
                        d_anchor_token,
                        self.post_softcap,
                        self.d_transitions.as_mut_ptr(),
                        m7,
                        self.vocab_padded as i32,
                        0,
                        st,
                    )
                },
                "inkling dflash selector_transitions_graph",
            )
        } else {
            hip_check(
                unsafe {
                    inkling_dflash_selector_transitions(
                        self.d_gate.as_ptr(),
                        self.d_top16_ids.as_ptr(),
                        self.d_top16_vals.as_ptr(),
                        draft_weights.selector_predecessor.dev_ptr,
                        draft_weights.selector_predecessor.dtype_id(),
                        draft_weights.selector_successor.dev_ptr,
                        draft_weights.selector_successor.dtype_id(),
                        anchor_token,
                        self.post_softcap,
                        self.d_transitions.as_mut_ptr(),
                        m7,
                        self.vocab_padded as i32,
                        0,
                        st,
                    )
                },
                "inkling dflash selector_transitions",
            )
        }
    }

    /// Runs the 5-layer GPU-resident Inkling-2-Mini DFlash2 noise block (`M = 8`) on slot `0`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_linear_chain(
        &mut self,
        anchor_token: u32,
        target_weights: &InklingWeights,
        draft_weights: &InklingDraftWeights,
        max_chain_len: usize,
        adaptive_min_len: Option<usize>,
        adaptive_min_prob: f32,
        stream: &HipStream,
    ) -> Result<InklingDraftLinearChain, String> {
        self.draft_linear_chain_slot(
            0,
            anchor_token,
            target_weights,
            draft_weights,
            max_chain_len,
            adaptive_min_len,
            adaptive_min_prob,
            stream,
        )
    }

    /// Runs the 5-layer GPU-resident Inkling-2-Mini DFlash2 noise block (`M = 8`) on `slot`
    /// using a single replayable HIP Graph launch (when enabled) + ~7.6 KiB D2H copy.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_linear_chain_slot(
        &mut self,
        slot: usize,
        anchor_token: u32,
        target_weights: &InklingWeights,
        draft_weights: &InklingDraftWeights,
        max_chain_len: usize,
        adaptive_min_len: Option<usize>,
        adaptive_min_prob: f32,
        stream: &HipStream,
    ) -> Result<InklingDraftLinearChain, String> {
        let max_len = max_chain_len.clamp(1, DRAFT_BLOCK_SIZE);
        if max_len == 1 {
            return Ok(InklingDraftLinearChain::single_anchor(anchor_token));
        }
        if slot >= self.num_slots {
            return Err(format!(
                "InklingDFlash2Executor::draft_linear_chain_slot invalid slot {} (max {})",
                slot, self.num_slots
            ));
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (
                target_weights,
                draft_weights,
                adaptive_min_len,
                adaptive_min_prob,
                stream,
            );
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            // Embed ONLY row 0 (anchor_token); rows 1..7 hold pre-embedded mask_token_id (200056).
            target_weights.token_embd.embed_tokens_into(
                &[anchor_token],
                &mut self.pinned_noise_embd.as_mut_slice()[..DRAFT_N_EMBD],
            );
            self.d_inp_l
                .copy_from_host_async(self.pinned_noise_embd.as_slice(), stream)?;

            let base_pos = self.slot_inject_pos[slot];
            let swa_len = self.slot_valid_len[slot].min(DRAFT_SWA_WINDOW) as i32;

            if self.use_hip_graph {
                let meta = self.pinned_draft_meta.as_mut_slice();
                meta[0] = base_pos as u32;
                meta[1] = swa_len as u32;
                meta[2] = anchor_token;
                self.d_draft_meta
                    .copy_from_host_async(self.pinned_draft_meta.as_slice(), stream)?;

                let fixed_n_splits = if swa_len <= 128 { 1i32 } else { 8i32 };
                let key = (slot, fixed_n_splits);
                if !self.draft_graphs.contains_key(&key) {
                    stream.sync()?;
                    let captured = HipGraphExec::capture(stream, || {
                        self.record_draft_noise_block(
                            slot,
                            true,
                            fixed_n_splits,
                            base_pos,
                            swa_len,
                            anchor_token,
                            target_weights,
                            draft_weights,
                            stream,
                        )
                    })?;
                    self.draft_graphs.insert(key, captured);
                }
                self.draft_graphs.get(&key).unwrap().launch(stream)?;
            } else {
                self.record_draft_noise_block(
                    slot,
                    false,
                    1,
                    base_pos,
                    swa_len,
                    anchor_token,
                    target_weights,
                    draft_weights,
                    stream,
                )?;
            }

            // Single tiny ~7.6 KiB D2H transfer + sync!
            self.d_top16_ids
                .copy_to_host_async(self.pinned_top16_ids.as_mut_slice(), stream)?;
            self.d_transitions
                .copy_to_host_async(self.pinned_transitions.as_mut_slice(), stream)?;
            stream.sync()?;

            if self.use_greedy_walk {
                Ok(build_greedy_linear_chain(
                    anchor_token,
                    self.pinned_top16_ids.as_slice(),
                    self.pinned_transitions.as_slice(),
                    max_len,
                    adaptive_min_len,
                    adaptive_min_prob,
                ))
            } else {
                Ok(build_bellman_optimal_linear_chain(
                    anchor_token,
                    self.pinned_top16_ids.as_slice(),
                    self.pinned_transitions.as_slice(),
                    max_len,
                    adaptive_min_len,
                    adaptive_min_prob,
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inkling_bellman_optimal_linear_chain_and_adaptive_truncation() {
        let mut top16_ids = vec![0u32; DRAFT_N_POS * DRAFT_TOP_K];
        let mut transitions = vec![-20.0f32; DRAFT_N_POS * DRAFT_TOP_K * DRAFT_TOP_K];
        for d in 0..DRAFT_N_POS {
            for r in 0..DRAFT_TOP_K {
                top16_ids[d * DRAFT_TOP_K + r] = ((d + 1) * 100 + r) as u32;
            }
            for u in 0..DRAFT_TOP_K {
                let base = (d * DRAFT_TOP_K + u) * DRAFT_TOP_K;
                if d < 3 {
                    transitions[base + 2] = 10.0;
                    transitions[base + 0] = 0.0;
                } else {
                    for v in 0..DRAFT_TOP_K {
                        transitions[base + v] = 0.0;
                    }
                }
            }
        }

        let full = build_bellman_optimal_linear_chain(42, &top16_ids, &transitions, 8, None, 0.05);
        assert_eq!(full.len(), 8);
        assert_eq!(full.tokens[0], 42);
        assert_eq!(full.tokens[1], 102);
        assert_eq!(full.tokens[2], 202);
        assert_eq!(full.tokens[3], 302);
        assert_eq!(full.nodes.len(), 8);
        for i in 1..8 {
            assert_eq!(full.nodes[i].parent_idx, Some(i - 1));
            assert_eq!(full.nodes[i - 1].children, vec![i]);
            assert_eq!(full.nodes[i].depth, i);
        }

        let adapt =
            build_bellman_optimal_linear_chain(42, &top16_ids, &transitions, 8, Some(4), 0.05);
        assert!(
            adapt.len() >= 4 && adapt.len() < 8,
            "expected adaptive truncation to 4..7, got {}",
            adapt.len()
        );

        let greedy = build_greedy_linear_chain(42, &top16_ids, &transitions, 8, None, 0.05);
        assert_eq!(greedy.tokens[..4], full.tokens[..4]);
    }

    #[test]
    fn test_inkling_dflash2_real_packed_ggufs() {
        let Ok(models_dir) = std::env::var("ABYSS_TEST_MODELS_DIR") else {
            return;
        };
        let base = Path::new(&models_dir);
        let target_spec = InklingSpec::default();
        for rel in [
            "inkling-2-mini/gguf/Inkling-2-Mini-DFlash2-Q8_0.gguf",
            "inkling-2-mini/gguf/Inkling-2-Mini-DFlash2-Q5.gguf",
            "inkling-2-mini/gguf/Inkling-2-Mini-DFlash2-Q4.gguf",
        ] {
            let p = base.join(rel);
            if !p.is_file() {
                continue;
            }
            assert!(
                is_inkling_dflash2_gguf(&p),
                "expected valid DFlash2 GGUF: {}",
                p.display()
            );
            let gguf = GgufFile::open(&p).unwrap();
            let spec = InklingDraftSpec::from_gguf(&gguf).unwrap();
            spec.validate_against_target(&target_spec).unwrap();
            assert_eq!(spec.n_layers, 5);
            assert_eq!(spec.embd, 2304);
            assert_eq!(spec.n_ff, 6912);
            assert_eq!(spec.mask_token_id, 200_056);
            assert_eq!(spec.target_layers, vec![5, 23, 41, 48]);
            assert!(spec.softcap_after_correction());
            assert!((spec.selector_softcap - 30.0).abs() < 1e-6);
            assert_eq!(gguf.tensors.len(), 81);
        }
    }
}
