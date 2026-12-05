//! 100% GPU-resident MoE-aware DFlash2 speculative drafter for `Qwen3.8-Flash-Next` (`qwen4exp`).
//!
//! Architectural specifics (verified against `Qwen3.8-Flash-Next-DFlash2` GGUFs):
//! - 5-layer bidirectional block-diffusion drafter (`embd=2560`, `inter=7680`, `32Q/8KV/D=128`)
//! - `mask_token_id = 248077` (read from `tokenizer.ggml.mask_token_id` / `dflash.mask_token_id`)
//! - `rope_theta = 10000.0` (standard NeoX full-128 RoPE, NOT target's `1e7` IMRoPE!)
//! - Captures target 4-stream HC mean at `dflash.target_layers = [6, 16, 26, 36, 46]` (`[M, 12800]`)
//! - 2048-token sliding-window ring buffer KV cache (`F16`, 40 MiB across 5 layers)
//! - Mixed-quantization weight support (`Q4_0`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_K`, `BF16`, `F16`, `F32`,
//!   and Abyss-Native `ABYSS_Q4_G32`/`ABYSS_Q5_G32`) via `qwen4_gemm_f32` / `qwen4_native_gemm_f32`
//! - MoE-optimal linear-chain verification (`M = 1..=8`) selected by Bellman backward DP
//!   maximizing expected accepted prefix length (with optional confidence-adaptive `M = 4..=8`)
//!   rather than wide 16-32 trees that inflate 512-expert MoE union reads.

#![allow(dead_code)]

use crate::flash_next_engine::ffi::{
    DeviceBuf, HipGraphExec, HipStream, PinnedBuf, QWEN4_DFLASH_BLOCK_SIZE,
    QWEN4_DFLASH_CONV_GROUP, QWEN4_DFLASH_CONV_KERNEL, QWEN4_DFLASH_HEAD_DIM, QWEN4_DFLASH_HIDDEN,
    QWEN4_DFLASH_INTER, QWEN4_DFLASH_KV_HEADS, QWEN4_DFLASH_LAYERS, QWEN4_DFLASH_MASK_TOKEN_ID,
    QWEN4_DFLASH_Q_HEADS, QWEN4_DFLASH_ROPE_THETA, QWEN4_DFLASH_SEL_RANK, QWEN4_DFLASH_SEL_TOPK,
    QWEN4_DFLASH_SWA_WINDOW,
};
use crate::flash_next_engine::residency::{FlashNextWeights, GpuResidentMultiGguf, GpuTensor};
use crate::flash_next_engine::FlashNextSpec;
use crate::gguf::GgufFile;
use crate::quant::GgmlType;
use crate::sampler::DraftTreeNode;
use std::collections::HashMap;
use std::path::Path;

#[cfg(abyss_rocm)]
use crate::flash_next_engine::ffi::{
    hip_check, qwen4_dflash_conv2, qwen4_dflash_lm_head_top16,
    qwen4_dflash_lm_head_top16_workspace_bytes, qwen4_dflash_qk_rope_and_cache,
    qwen4_dflash_qk_rope_and_cache_graph, qwen4_dflash_rmsnorm, qwen4_dflash_selector_transitions,
    qwen4_dflash_selector_transitions_graph, qwen4_dflash_swa_attn, qwen4_dflash_swa_attn_graph,
    qwen4_dflash_swa_workspace_bytes, qwen4_dflash_swiglu, qwen4_gemm_f32, qwen4_gemm_q8_1,
    qwen4_native_gemm_f32, qwen4_native_gemm_q8_1, qwen4_q8_1_row_bytes, qwen4_quantize_x_q8_1,
    Qwen4Stream,
};

pub const DRAFT_N_LAYERS: usize = QWEN4_DFLASH_LAYERS; // 5
pub const DRAFT_N_EMBD: usize = QWEN4_DFLASH_HIDDEN; // 2560
pub const DRAFT_N_FF: usize = QWEN4_DFLASH_INTER; // 7680
pub const DRAFT_N_HEAD: usize = QWEN4_DFLASH_Q_HEADS; // 32
pub const DRAFT_N_KV_HEAD: usize = QWEN4_DFLASH_KV_HEADS; // 8
pub const DRAFT_HEAD_DIM: usize = QWEN4_DFLASH_HEAD_DIM; // 128
pub const DRAFT_Q_DIM: usize = DRAFT_N_HEAD * DRAFT_HEAD_DIM; // 4096
pub const DRAFT_KV_DIM: usize = DRAFT_N_KV_HEAD * DRAFT_HEAD_DIM; // 1024
pub const DRAFT_BLOCK_SIZE: usize = QWEN4_DFLASH_BLOCK_SIZE; // 8
pub const DRAFT_N_POS: usize = DRAFT_BLOCK_SIZE - 1; // 7
pub const DRAFT_CONV_GROUP: usize = QWEN4_DFLASH_CONV_GROUP; // 16
pub const DRAFT_CONV_PROJ_DIM: usize =
    2 * QWEN4_DFLASH_CONV_KERNEL * (DRAFT_N_EMBD / DRAFT_CONV_GROUP); // 640
pub const DRAFT_SEL_RANK: usize = QWEN4_DFLASH_SEL_RANK; // 256
pub const DRAFT_TOP_K: usize = QWEN4_DFLASH_SEL_TOPK; // 16
pub const DRAFT_FC_IN_DIM: usize = 5 * DRAFT_N_EMBD; // 12800
pub const DRAFT_SWA_WINDOW: usize = QWEN4_DFLASH_SWA_WINDOW; // 2048
pub const MAX_INJECT_CHUNK: usize = 256;

/// Default minimum cumulative acceptance probability for confidence-adaptive truncation (`M=4..=8`).
pub const DEFAULT_ADAPTIVE_MIN_PROB: f32 = 0.05;
/// Default minimum linear chain length when confidence-adaptive truncation is enabled.
pub const DEFAULT_ADAPTIVE_MIN_LEN: usize = 4;

#[cfg(abyss_rocm)]
#[inline]
fn draft_dtype_supports_q8_1(dtype: GgmlType) -> bool {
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
fn dispatch_draft_gemm_f32(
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
fn dispatch_draft_gemm_q8_1(
    w: &GpuTensor,
    x_f32: *const f32,
    x_q8_1: *const std::ffi::c_void,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    add_residual: i32,
    st: Qwen4Stream,
    label: &str,
) -> Result<(), String> {
    if m <= DRAFT_BLOCK_SIZE as i32 && (k & 31) == 0 && draft_dtype_supports_q8_1(w.dtype) {
        let rc = unsafe {
            if w.dtype.is_abyss_native() {
                qwen4_native_gemm_q8_1(w.dev_ptr, w.dtype_id(), x_q8_1, out, m, n, k, add_residual, st)
            } else {
                qwen4_gemm_q8_1(w.dev_ptr, w.dtype_id(), x_q8_1, out, m, n, k, add_residual, st)
            }
        };
        return hip_check(rc, label);
    }
    dispatch_draft_gemm_f32(w, x_f32, out, m, n, k, add_residual, st, label)
}

/// Parsed architectural metadata for a Flash-Next DFlash2 drafter GGUF.
#[derive(Debug, Clone, PartialEq)]
pub struct FlashNextDraftSpec {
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
    pub target_layers: Vec<usize>,
}

impl FlashNextDraftSpec {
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
        let conv_kernel = get_usize("dflash.conv_kernel_size", QWEN4_DFLASH_CONV_KERNEL);
        let conv_group = get_usize("dflash.conv_group_size", DRAFT_CONV_GROUP);
        let selector_rank = get_usize("dflash.selector_rank", DRAFT_SEL_RANK);
        let selector_top_k = get_usize("dflash.selector_top_k", DRAFT_TOP_K);
        let sliding_window = get_usize("dflash.attention.sliding_window", DRAFT_SWA_WINDOW);
        let rope_theta = meta
            .get("dflash.rope.freq_base")
            .and_then(|v| v.as_f32())
            .unwrap_or(QWEN4_DFLASH_ROPE_THETA);
        let rms_eps = meta
            .get("dflash.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-6);

        // CRITICAL: Flash-Next DFlash2 uses mask_token_id = 248077 (NOT 248070!).
        let mask_token_id = meta
            .get("tokenizer.ggml.mask_token_id")
            .or_else(|| meta.get("dflash.mask_token_id"))
            .and_then(|v| v.as_u32())
            .unwrap_or(QWEN4_DFLASH_MASK_TOKEN_ID);

        let target_layers = meta
            .get("dflash.target_layers")
            .and_then(|v| v.as_usize_vec())
            .unwrap_or_else(|| crate::flash_next_engine::DEFAULT_FLASH_NEXT_EXTRACT_LAYERS.to_vec());

        let vocab_size = gguf
            .tensors
            .get("selector_predecessor.weight")
            .and_then(|t| t.dims.get(1).copied())
            .unwrap_or(crate::flash_next_engine::FLASH_NEXT_VOCAB);

        if n_layers != DRAFT_N_LAYERS
            || embd != DRAFT_N_EMBD
            || n_ff != DRAFT_N_FF
            || n_head != DRAFT_N_HEAD
            || n_kv_head != DRAFT_N_KV_HEAD
            || head_dim != DRAFT_HEAD_DIM
            || block_size != DRAFT_BLOCK_SIZE
            || conv_kernel != QWEN4_DFLASH_CONV_KERNEL
            || conv_group != DRAFT_CONV_GROUP
            || selector_rank != DRAFT_SEL_RANK
            || selector_top_k != DRAFT_TOP_K
            || sliding_window != DRAFT_SWA_WINDOW
            || target_layers.len() != 5
        {
            return Err(format!(
                "Unsupported Flash-Next DFlash2 geometry: layers={} embd={} ff={} q={} kv={} d={} blk={} swa={} targets={:?}",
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
            target_layers,
        })
    }

    pub fn validate_against_target(&self, target: &FlashNextSpec) -> Result<(), String> {
        if self.embd != target.embd {
            return Err(format!(
                "Draft embd ({}) != target embd ({})",
                self.embd, target.embd
            ));
        }
        if self.vocab_size != target.vocab {
            return Err(format!(
                "Draft vocab ({}) != target vocab ({})",
                self.vocab_size, target.vocab
            ));
        }
        if (self.mask_token_id as usize) >= target.vocab {
            return Err(format!(
                "Draft mask_token_id ({}) >= target vocab ({})",
                self.mask_token_id, target.vocab
            ));
        }
        for &l in &self.target_layers {
            if l >= target.n_layers {
                return Err(format!(
                    "Draft target_layer {} >= target n_layers {}",
                    l, target.n_layers
                ));
            }
        }
        Ok(())
    }
}

/// Fast header-only check verifying a draft GGUF matches Flash-Next DFlash2 (`dflash`, embd=2560).
pub fn is_flash_next_dflash2_gguf<P: AsRef<Path>>(path: P) -> bool {
    let Ok(gguf) = GgufFile::open(path) else {
        return false;
    };
    FlashNextDraftSpec::from_gguf(&gguf).is_ok()
}

#[derive(Debug, Clone, Copy)]
pub struct FlashNextDraftLayerWeights {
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

/// Zero-copy GPU-resident Flash-Next DFlash2 drafter weights (mixed-quant agnostic).
pub struct FlashNextDraftWeights {
    pub resident: GpuResidentMultiGguf,
    pub spec: FlashNextDraftSpec,
    pub fc_weight: GpuTensor,
    pub enc_output_norm: GpuTensor,
    pub output_norm: GpuTensor,
    pub selector_hidden: GpuTensor,
    pub selector_predecessor: GpuTensor,
    pub selector_successor: GpuTensor,
    pub layers: Vec<FlashNextDraftLayerWeights>,
}

impl FlashNextDraftWeights {
    pub fn load<P: AsRef<Path>>(path: P, target_spec: &FlashNextSpec) -> Result<Self, String> {
        let resident = GpuResidentMultiGguf::open_and_register(path, |_| true)?;
        let spec = FlashNextDraftSpec::from_gguf(resident.multi.primary())?;
        spec.validate_against_target(target_spec)?;

        let fc_weight = resident.resolve_tensor("fc.weight", &[DRAFT_FC_IN_DIM, DRAFT_N_EMBD], None)?;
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
            layers.push(FlashNextDraftLayerWeights {
                attn_norm: resident.resolve_tensor(
                    &p("attn_norm.weight"),
                    &[DRAFT_N_EMBD],
                    Some(GgmlType::F32),
                )?,
                attn_conv_base: resident.resolve_tensor(
                    &p("attn_conv_base"),
                    &[DRAFT_N_EMBD, 2, 2],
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
                    &[DRAFT_N_EMBD, 2, 2],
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

/// Host-RAM snapshot of the 5-layer DFlash2 F16 SWA ring buffer (`~40 MiB`) for multi-turn
/// prefix checkpoints.
#[derive(Clone)]
pub struct DFlash2SwaSnapshot {
    pub inject_pos: i32,
    pub ring_write_pos: i32,
    pub valid_len: usize,
    pub swa_k: Vec<Vec<u8>>,
    pub swa_v: Vec<Vec<u8>>,
}

impl DFlash2SwaSnapshot {
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.swa_k.iter().map(|v| v.len()).sum::<usize>()
            + self.swa_v.iter().map(|v| v.len()).sum::<usize>()
            + 16
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.valid_len == (self.inject_pos.max(0) as usize).min(DRAFT_SWA_WINDOW)
    }
}

/// MoE-optimal linear speculative chain (`1 <= len <= 8`) with exact per-step draft distributions
/// (`nodes`) for zero-loss rejection sampling at `T > 0`.
#[derive(Debug, Clone)]
pub struct DraftLinearChain {
    /// `[anchor, d_1, d_2, ..., d_{M-1}]` (`1 <= tokens.len() <= 8`).
    pub tokens: Vec<u32>,
    /// Linear-chain `DraftTreeNode` representation (`0 -> 1 -> ... -> M-1`) compatible with
    /// `crate::sampler::verify_speculative_tree_rejection_ext`.
    pub nodes: Vec<DraftTreeNode>,
    /// Cumulative acceptance probability along the drafted chain (`cum_probs[0] == 1.0`).
    pub cum_probs: Vec<f32>,
}

impl DraftLinearChain {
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
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub fn n_drafted(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }
}

/// Extracts the Bellman-optimal linear speculative chain maximizing expected accepted tokens
/// `E[L] = sum_{d=0..D-1} prod_{t=0..d} P(r_t | r_{t-1})` over the `7 x 16 x 16` rank-256
/// selector transition matrix.
///
/// - `max_chain_len`: maximum total length including anchor (`1..=8`).
/// - `adaptive_min_len`: when `Some(min_len)` (e.g. `Some(4)`), stops extending past `min_len`
///   if cumulative acceptance probability drops below `adaptive_min_prob` (saving 512-expert MoE
///   union reads on low-confidence rounds).
pub fn build_bellman_optimal_linear_chain(
    anchor_token: u32,
    top16_ids: &[u32],
    transitions: &[f32],
    max_chain_len: usize,
    adaptive_min_len: Option<usize>,
    adaptive_min_prob: f32,
) -> DraftLinearChain {
    debug_assert_eq!(top16_ids.len(), DRAFT_N_POS * DRAFT_TOP_K);
    debug_assert_eq!(transitions.len(), DRAFT_N_POS * DRAFT_TOP_K * DRAFT_TOP_K);

    let max_len = max_chain_len.clamp(1, DRAFT_BLOCK_SIZE);
    let n_steps = max_len - 1;
    if n_steps == 0 {
        return DraftLinearChain::single_anchor(anchor_token);
    }

    // 1. Convert raw transition scores into row-normalized probabilities P(v | u) at each step d.
    let mut probs = [[[0.0f32; DRAFT_TOP_K]; DRAFT_TOP_K]; DRAFT_N_POS];
    for d in 0..n_steps {
        let u_limit = if d == 0 { 1 } else { DRAFT_TOP_K };
        for u in 0..u_limit {
            let base = (d * DRAFT_TOP_K + u) * DRAFT_TOP_K;
            let row = &transitions[base..base + DRAFT_TOP_K];
            let mut max_s = f32::NEG_INFINITY;
            for &s in row {
                if s.is_finite() && s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f64;
            let mut exps = [0.0f64; DRAFT_TOP_K];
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
            for v in 0..DRAFT_TOP_K {
                probs[d][u][v] = if sum_exp > 0.0 {
                    (exps[v] * inv) as f32
                } else {
                    inv as f32
                };
            }
        }
    }

    // 2. Bellman backward DP: V[d][u] = max_v P(v | u) * (1 + V[d+1][v]).
    let mut val = [[0.0f64; DRAFT_TOP_K]; DRAFT_N_POS + 1];
    let mut best_next = [[0usize; DRAFT_TOP_K]; DRAFT_N_POS];
    for d in (0..n_steps).rev() {
        let u_limit = if d == 0 { 1 } else { DRAFT_TOP_K };
        for u in 0..u_limit {
            let mut best_v = 0usize;
            let mut best_score = -1.0f64;
            for v in 0..DRAFT_TOP_K {
                let p = probs[d][u][v] as f64;
                let score = p * (1.0 + val[d + 1][v]);
                if score > best_score {
                    best_score = score;
                    best_v = v;
                }
            }
            val[d][u] = best_score;
            best_next[d][u] = best_v;
        }
    }

    // 3. Forward trace with optional confidence-adaptive truncation (for MoE bandwidth efficiency).
    let mut tokens = Vec::with_capacity(max_len);
    let mut nodes = Vec::with_capacity(max_len);
    let mut cum_probs = Vec::with_capacity(max_len);

    tokens.push(anchor_token);
    cum_probs.push(1.0f32);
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
        let v = best_next[d][prev_u];
        let step_p = probs[d][prev_u][v];
        cum_p *= step_p;

        // If adaptive truncation is enabled and we already met min_keep tokens, stop if tail is dead.
        if adaptive_min_len.is_some() && tokens.len() >= min_keep && cum_p < adaptive_min_prob {
            break;
        }

        let tok = top16_ids[d * DRAFT_TOP_K + v];
        let mut sibling_dist = Vec::with_capacity(DRAFT_TOP_K);
        for r in 0..DRAFT_TOP_K {
            let p_r = probs[d][prev_u][r];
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

    DraftLinearChain {
        tokens,
        nodes,
        cum_probs,
    }
}

/// Greedy selector walk matching `llama.cpp-dflash2/common/speculative.cpp:1274-1292` verbatim:
/// at each position `d`, picks `argmax_v transitions[d][prev_u][v]` while recording the exact
/// row-normalized softmax `sibling_dist` for lossless `T > 0` rejection sampling.
pub fn build_greedy_linear_chain(
    anchor_token: u32,
    top16_ids: &[u32],
    transitions: &[f32],
    max_chain_len: usize,
    adaptive_min_len: Option<usize>,
    adaptive_min_prob: f32,
) -> DraftLinearChain {
    debug_assert_eq!(top16_ids.len(), DRAFT_N_POS * DRAFT_TOP_K);
    debug_assert_eq!(transitions.len(), DRAFT_N_POS * DRAFT_TOP_K * DRAFT_TOP_K);

    let max_len = max_chain_len.clamp(1, DRAFT_BLOCK_SIZE);
    let n_steps = max_len - 1;
    if n_steps == 0 {
        return DraftLinearChain::single_anchor(anchor_token);
    }

    let mut tokens = Vec::with_capacity(max_len);
    let mut nodes = Vec::with_capacity(max_len);
    let mut cum_probs = Vec::with_capacity(max_len);

    tokens.push(anchor_token);
    cum_probs.push(1.0f32);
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

    DraftLinearChain {
        tokens,
        nodes,
        cum_probs,
    }
}

/// GPU-resident executor for the 5-layer Flash-Next DFlash2 drafter.
pub struct FlashNextDFlash2Executor {
    /// Captured 5-layer noise-block + LM-head top-16 + selector HIP Graphs keyed by
    /// `(draft_slot, fixed_n_splits)`. MUST be declared FIRST so graphs drop before `DeviceBuf`s!
    draft_graphs: HashMap<(usize, i32), HipGraphExec>,
    pub inject_pos: i32,
    /// Contiguous ring-buffer write cursor (`0..`), decoupled from `inject_pos` so skipping an
    /// evicted/Radix-cached prefix writes densely starting at ring slot `0` with zero empty holes.
    pub ring_write_pos: i32,
    /// Number of contiguous recent positions populated in `swa_k`/`swa_v` (`0..=DRAFT_SWA_WINDOW`).
    /// Reset to `0` by `skip_evicted_prefix`; a checkpoint SWA snapshot is only valid when
    /// `is_swa_complete()` holds (prevents zero-filled holes on 250K mid-prefill rollback!).
    pub valid_len: usize,
    num_slots: usize,
    slot_inject_pos: Vec<i32>,
    slot_ring_write_pos: Vec<i32>,
    slot_valid_len: Vec<usize>,
    pub kv_is_f16: i32,
    pub mask_token_id: u32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    use_greedy_walk: bool,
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

impl FlashNextDFlash2Executor {
    pub fn new(
        target_weights: &FlashNextWeights,
        draft_weights: &FlashNextDraftWeights,
        stream: &HipStream,
    ) -> Result<Self, String> {
        Self::new_with_slots(target_weights, draft_weights, 1, stream)
    }

    pub fn new_with_slots(
        target_weights: &FlashNextWeights,
        draft_weights: &FlashNextDraftWeights,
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
                qwen4_dflash_swa_workspace_bytes(
                    DRAFT_BLOCK_SIZE as i32,
                    DRAFT_N_HEAD as i32,
                    DRAFT_HEAD_DIM as i32,
                )
            };
            let vocab = draft_weights.spec.vocab_size;
            let top16_ws_bytes = unsafe {
                qwen4_dflash_lm_head_top16_workspace_bytes(DRAFT_N_POS as i32, vocab as i32)
            };

            // Pre-embed MASK token (`248077`) into rows 1..7 ONCE so each draft step only
            // embeds row 0 (anchor_token, 10 KiB)!
            let mut pinned_noise_embd = PinnedBuf::<f32>::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?;
            let mask_id = draft_weights.spec.mask_token_id;
            let mask_ids = [mask_id; DRAFT_N_POS];
            target_weights.token_embd.embed_tokens_into(
                &mask_ids,
                &mut pinned_noise_embd.as_mut_slice()[DRAFT_N_EMBD..DRAFT_BLOCK_SIZE * DRAFT_N_EMBD],
            );

            let q8_1_max_k = DRAFT_FC_IN_DIM.max(DRAFT_N_FF).max(DRAFT_Q_DIM);
            let q8_1_bytes = DRAFT_BLOCK_SIZE * unsafe { qwen4_q8_1_row_bytes(q8_1_max_k as i32) };

            let use_greedy_walk = std::env::var("ABYSS_DFLASH_WALK")
                .map(|v| v.eq_ignore_ascii_case("greedy"))
                .unwrap_or(false);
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
                vocab_size: vocab,
                use_greedy_walk,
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
                "FlashNextDFlash2Executor::reset_slot invalid slot {} (max {})",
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
    /// SWA window anyway, keeping RoPE positions 100% aligned with `target_exec.n_past`.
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

    /// Returns `true` iff all `min(inject_pos, DRAFT_SWA_WINDOW)` ring slots are populated with
    /// contiguous target features (zero gaps / zero uninitialized slots).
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

    pub fn snapshot_swa(&self, stream: &HipStream) -> Result<DFlash2SwaSnapshot, String> {
        self.snapshot_swa_slot(0, stream)
    }

    pub fn snapshot_swa_slot(
        &self,
        slot: usize,
        stream: &HipStream,
    ) -> Result<DFlash2SwaSnapshot, String> {
        if slot >= self.num_slots {
            return Err(format!(
                "FlashNextDFlash2Executor::snapshot_swa_slot invalid slot {}",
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
        Ok(DFlash2SwaSnapshot {
            inject_pos: self.slot_inject_pos[slot],
            ring_write_pos: self.slot_ring_write_pos[slot],
            valid_len: self.slot_valid_len[slot],
            swa_k,
            swa_v,
        })
    }

    pub fn restore_swa(
        &mut self,
        snap: &DFlash2SwaSnapshot,
        stream: &HipStream,
    ) -> Result<(), String> {
        self.restore_swa_slot(0, snap, stream)
    }

    pub fn restore_swa_slot(
        &mut self,
        slot: usize,
        snap: &DFlash2SwaSnapshot,
        stream: &HipStream,
    ) -> Result<(), String> {
        if slot >= self.num_slots {
            return Err(format!(
                "FlashNextDFlash2Executor::restore_swa_slot invalid slot {}",
                slot
            ));
        }
        if snap.swa_k.len() != DRAFT_N_LAYERS || snap.swa_v.len() != DRAFT_N_LAYERS {
            return Err("DFlash2 SWA snapshot layer count mismatch".to_string());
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

    /// Injects `n_tokens` contiguous target HC-mean features (`[n_tokens, 12800]` FP32 on GPU)
    /// into all 5 DFlash2 SWA ring buffers of slot `0` (0 D2H transfers!).
    pub fn inject_features_gpu(
        &mut self,
        draft_weights: &FlashNextDraftWeights,
        d_features: *const f32,
        n_tokens: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        self.inject_features_gpu_slot(0, draft_weights, d_features, n_tokens, stream)
    }

    /// Injects `n_tokens` contiguous target HC-mean features into drafter SWA slot `slot`.
    pub fn inject_features_gpu_slot(
        &mut self,
        slot: usize,
        draft_weights: &FlashNextDraftWeights,
        d_features: *const f32,
        n_tokens: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if n_tokens == 0 {
            return Ok(());
        }
        if slot >= self.num_slots {
            return Err(format!(
                "FlashNextDFlash2Executor::inject_features_gpu_slot invalid slot {} (max {})",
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

                // 1. fc projection: [c, 12800] -> [c, 2560]
                if chunk <= DRAFT_BLOCK_SIZE
                    && draft_dtype_supports_q8_1(draft_weights.fc_weight.dtype)
                {
                    hip_check(
                        unsafe {
                            qwen4_quantize_x_q8_1(
                                feat_chunk_ptr,
                                self.d_x_q8_1.as_mut_void_ptr(),
                                c_i32,
                                DRAFT_FC_IN_DIM as i32,
                                st,
                            )
                        },
                        "dflash inject fc quantize_q8_1",
                    )?;
                    dispatch_draft_gemm_q8_1(
                        &draft_weights.fc_weight,
                        feat_chunk_ptr,
                        self.d_x_q8_1.as_void_ptr(),
                        self.d_inj_inp.as_mut_ptr(),
                        c_i32,
                        DRAFT_N_EMBD as i32,
                        DRAFT_FC_IN_DIM as i32,
                        0,
                        st,
                        "dflash inject fc q8_1",
                    )?;
                } else {
                    dispatch_draft_gemm_f32(
                        &draft_weights.fc_weight,
                        feat_chunk_ptr,
                        self.d_inj_inp.as_mut_ptr(),
                        c_i32,
                        DRAFT_N_EMBD as i32,
                        DRAFT_FC_IN_DIM as i32,
                        0,
                        st,
                        "dflash inject fc",
                    )?;
                }

                // 2. enc.output_norm in-place
                hip_check(
                    unsafe {
                        qwen4_dflash_rmsnorm(
                            self.d_inj_inp.as_ptr(),
                            draft_weights.enc_output_norm.as_f32_ptr(),
                            self.d_inj_inp.as_mut_ptr(),
                            c_i32,
                            DRAFT_N_EMBD as i32,
                            eps,
                            st,
                        )
                    },
                    "dflash inject enc_output_norm",
                )?;

                let inj_q8_ready = chunk <= DRAFT_BLOCK_SIZE;
                if inj_q8_ready {
                    hip_check(
                        unsafe {
                            qwen4_quantize_x_q8_1(
                                self.d_inj_inp.as_ptr(),
                                self.d_x_q8_1.as_mut_void_ptr(),
                                c_i32,
                                DRAFT_N_EMBD as i32,
                                st,
                            )
                        },
                        "dflash inject kv quantize_q8_1",
                    )?;
                }

                // 3. Per-layer K/V projection + K-norm + RoPE(10000) + ring write
                for il in 0..DRAFT_N_LAYERS {
                    let layer = &draft_weights.layers[il];
                    if inj_q8_ready {
                        dispatch_draft_gemm_q8_1(
                            &layer.attn_k,
                            self.d_inj_inp.as_ptr(),
                            self.d_x_q8_1.as_void_ptr(),
                            self.d_inj_k.as_mut_ptr(),
                            c_i32,
                            DRAFT_KV_DIM as i32,
                            DRAFT_N_EMBD as i32,
                            0,
                            st,
                            "dflash inject attn_k q8_1",
                        )?;
                        dispatch_draft_gemm_q8_1(
                            &layer.attn_v,
                            self.d_inj_inp.as_ptr(),
                            self.d_x_q8_1.as_void_ptr(),
                            self.d_inj_v.as_mut_ptr(),
                            c_i32,
                            DRAFT_KV_DIM as i32,
                            DRAFT_N_EMBD as i32,
                            0,
                            st,
                            "dflash inject attn_v q8_1",
                        )?;
                    } else {
                        dispatch_draft_gemm_f32(
                            &layer.attn_k,
                            self.d_inj_inp.as_ptr(),
                            self.d_inj_k.as_mut_ptr(),
                            c_i32,
                            DRAFT_KV_DIM as i32,
                            DRAFT_N_EMBD as i32,
                            0,
                            st,
                            "dflash inject attn_k",
                        )?;
                        dispatch_draft_gemm_f32(
                            &layer.attn_v,
                            self.d_inj_inp.as_ptr(),
                            self.d_inj_v.as_mut_ptr(),
                            c_i32,
                            DRAFT_KV_DIM as i32,
                            DRAFT_N_EMBD as i32,
                            0,
                            st,
                            "dflash inject attn_v",
                        )?;
                    }
                    hip_check(
                        unsafe {
                            qwen4_dflash_qk_rope_and_cache(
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
                        "dflash inject qk_rope_and_cache",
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
        target_weights: &FlashNextWeights,
        draft_weights: &FlashNextDraftWeights,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let eps = draft_weights.spec.rms_eps;
        let m8 = DRAFT_BLOCK_SIZE as i32;
        let d_base_pos = self.d_draft_meta.as_ptr() as *const i32;
        let d_swa_len = unsafe { (self.d_draft_meta.as_ptr() as *const i32).add(1) };
        let d_anchor_token = unsafe { self.d_draft_meta.as_ptr().add(2) };

        for il in 0..DRAFT_N_LAYERS {
            let layer = &draft_weights.layers[il];

            // ---- Attention block ----
            hip_check(
                unsafe {
                    qwen4_dflash_rmsnorm(
                        self.d_inp_l.as_ptr(),
                        layer.attn_norm.as_f32_ptr(),
                        self.d_x_norm.as_mut_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        eps,
                        st,
                    )
                },
                "dflash attn rmsnorm",
            )?;
            dispatch_draft_gemm_f32(
                &layer.attn_conv_proj,
                self.d_x_norm.as_ptr(),
                self.d_dyn.as_mut_ptr(),
                m8,
                DRAFT_CONV_PROJ_DIM as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "dflash attn_conv_proj",
            )?;
            hip_check(
                unsafe {
                    qwen4_dflash_conv2(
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
                "dflash attn_conv2 side0",
            )?;

            hip_check(
                unsafe {
                    qwen4_quantize_x_q8_1(
                        self.d_x_conv.as_ptr(),
                        self.d_x_q8_1.as_mut_void_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        st,
                    )
                },
                "dflash attn qkv quantize_q8_1",
            )?;
            dispatch_draft_gemm_q8_1(
                &layer.attn_q,
                self.d_x_conv.as_ptr(),
                self.d_x_q8_1.as_void_ptr(),
                self.d_q.as_mut_ptr(),
                m8,
                DRAFT_Q_DIM as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "dflash attn_q",
            )?;
            dispatch_draft_gemm_q8_1(
                &layer.attn_k,
                self.d_x_conv.as_ptr(),
                self.d_x_q8_1.as_void_ptr(),
                self.d_k.as_mut_ptr(),
                m8,
                DRAFT_KV_DIM as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "dflash attn_k",
            )?;
            dispatch_draft_gemm_q8_1(
                &layer.attn_v,
                self.d_x_conv.as_ptr(),
                self.d_x_q8_1.as_void_ptr(),
                self.d_v.as_mut_ptr(),
                m8,
                DRAFT_KV_DIM as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "dflash attn_v",
            )?;

            if use_graph {
                hip_check(
                    unsafe {
                        qwen4_dflash_qk_rope_and_cache_graph(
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
                    "dflash noise qk_rope_graph",
                )?;
                hip_check(
                    unsafe {
                        qwen4_dflash_swa_attn_graph(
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
                    "dflash swa_attn_graph",
                )?;
            } else {
                hip_check(
                    unsafe {
                        qwen4_dflash_qk_rope_and_cache(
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
                    "dflash noise qk_rope",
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
                        qwen4_dflash_swa_attn(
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
                    "dflash swa_attn",
                )?;
            }

            hip_check(
                unsafe {
                    qwen4_quantize_x_q8_1(
                        self.d_attn_out.as_ptr(),
                        self.d_x_q8_1.as_mut_void_ptr(),
                        m8,
                        DRAFT_Q_DIM as i32,
                        st,
                    )
                },
                "dflash attn_out quantize_q8_1",
            )?;
            dispatch_draft_gemm_q8_1(
                &layer.attn_output,
                self.d_attn_out.as_ptr(),
                self.d_x_q8_1.as_void_ptr(),
                self.d_proj_out.as_mut_ptr(),
                m8,
                DRAFT_N_EMBD as i32,
                DRAFT_Q_DIM as i32,
                0,
                st,
                "dflash attn_output",
            )?;
            hip_check(
                unsafe {
                    qwen4_dflash_conv2(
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
                "dflash attn_conv2 side1+res",
            )?;

            // ---- FFN block ----
            hip_check(
                unsafe {
                    qwen4_dflash_rmsnorm(
                        self.d_inp_l.as_ptr(),
                        layer.ffn_norm.as_f32_ptr(),
                        self.d_x_norm.as_mut_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        eps,
                        st,
                    )
                },
                "dflash ffn rmsnorm",
            )?;
            dispatch_draft_gemm_f32(
                &layer.ffn_conv_proj,
                self.d_x_norm.as_ptr(),
                self.d_dyn.as_mut_ptr(),
                m8,
                DRAFT_CONV_PROJ_DIM as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "dflash ffn_conv_proj",
            )?;
            hip_check(
                unsafe {
                    qwen4_dflash_conv2(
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
                "dflash ffn_conv2 side0",
            )?;
            hip_check(
                unsafe {
                    qwen4_quantize_x_q8_1(
                        self.d_x_conv.as_ptr(),
                        self.d_x_q8_1.as_mut_void_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        st,
                    )
                },
                "dflash ffn gate_up quantize_q8_1",
            )?;
            dispatch_draft_gemm_q8_1(
                &layer.ffn_gate,
                self.d_x_conv.as_ptr(),
                self.d_x_q8_1.as_void_ptr(),
                self.d_ffn_gate.as_mut_ptr(),
                m8,
                DRAFT_N_FF as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "dflash ffn_gate",
            )?;
            dispatch_draft_gemm_q8_1(
                &layer.ffn_up,
                self.d_x_conv.as_ptr(),
                self.d_x_q8_1.as_void_ptr(),
                self.d_ffn_up.as_mut_ptr(),
                m8,
                DRAFT_N_FF as i32,
                DRAFT_N_EMBD as i32,
                0,
                st,
                "dflash ffn_up",
            )?;
            hip_check(
                unsafe {
                    qwen4_dflash_swiglu(
                        self.d_ffn_gate.as_ptr(),
                        self.d_ffn_up.as_ptr(),
                        self.d_ffn_gate.as_mut_ptr(),
                        (DRAFT_BLOCK_SIZE * DRAFT_N_FF) as i32,
                        st,
                    )
                },
                "dflash ffn swiglu",
            )?;
            hip_check(
                unsafe {
                    qwen4_quantize_x_q8_1(
                        self.d_ffn_gate.as_ptr(),
                        self.d_x_q8_1.as_mut_void_ptr(),
                        m8,
                        DRAFT_N_FF as i32,
                        st,
                    )
                },
                "dflash ffn_down quantize_q8_1",
            )?;
            dispatch_draft_gemm_q8_1(
                &layer.ffn_down,
                self.d_ffn_gate.as_ptr(),
                self.d_x_q8_1.as_void_ptr(),
                self.d_proj_out.as_mut_ptr(),
                m8,
                DRAFT_N_EMBD as i32,
                DRAFT_N_FF as i32,
                0,
                st,
                "dflash ffn_down",
            )?;
            hip_check(
                unsafe {
                    qwen4_dflash_conv2(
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
                "dflash ffn_conv2 side1+res",
            )?;
        }

        // ---- Final head + Rank-256 selector on rows 1..7 ONLY (skipping anchor row 0!) ----
        let m7 = DRAFT_N_POS as i32;
        let inp_rows_1_to_7 = unsafe { self.d_inp_l.as_ptr().add(DRAFT_N_EMBD) };
        hip_check(
            unsafe {
                qwen4_dflash_rmsnorm(
                    inp_rows_1_to_7,
                    draft_weights.output_norm.as_f32_ptr(),
                    self.d_x_norm.as_mut_ptr(),
                    m7,
                    DRAFT_N_EMBD as i32,
                    eps,
                    st,
                )
            },
            "dflash output_norm rows 1..7",
        )?;

        hip_check(
            unsafe {
                qwen4_dflash_lm_head_top16(
                    target_weights.output_weight.dev_ptr,
                    target_weights.output_weight.dtype_id(),
                    self.d_x_norm.as_ptr(),
                    self.d_top16_ids.as_mut_ptr(),
                    self.d_top16_vals.as_mut_ptr(),
                    self.d_top16_ws.as_mut_void_ptr(),
                    m7,
                    self.vocab_size as i32,
                    DRAFT_N_EMBD as i32,
                    st,
                )
            },
            "dflash lm_head_top16",
        )?;

        dispatch_draft_gemm_f32(
            &draft_weights.selector_hidden,
            self.d_x_norm.as_ptr(),
            self.d_gate.as_mut_ptr(),
            m7,
            DRAFT_SEL_RANK as i32,
            DRAFT_N_EMBD as i32,
            0,
            st,
            "dflash selector_hidden",
        )?;

        if use_graph {
            hip_check(
                unsafe {
                    qwen4_dflash_selector_transitions_graph(
                        self.d_gate.as_ptr(),
                        self.d_top16_ids.as_ptr(),
                        self.d_top16_vals.as_ptr(),
                        draft_weights.selector_predecessor.dev_ptr,
                        draft_weights.selector_predecessor.dtype_id(),
                        draft_weights.selector_successor.dev_ptr,
                        draft_weights.selector_successor.dtype_id(),
                        d_anchor_token,
                        self.d_transitions.as_mut_ptr(),
                        m7,
                        self.vocab_size as i32,
                        0,
                        st,
                    )
                },
                "dflash selector_transitions_graph",
            )
        } else {
            hip_check(
                unsafe {
                    qwen4_dflash_selector_transitions(
                        self.d_gate.as_ptr(),
                        self.d_top16_ids.as_ptr(),
                        self.d_top16_vals.as_ptr(),
                        draft_weights.selector_predecessor.dev_ptr,
                        draft_weights.selector_predecessor.dtype_id(),
                        draft_weights.selector_successor.dev_ptr,
                        draft_weights.selector_successor.dtype_id(),
                        anchor_token,
                        self.d_transitions.as_mut_ptr(),
                        m7,
                        self.vocab_size as i32,
                        0,
                        st,
                    )
                },
                "dflash selector_transitions",
            )
        }
    }

    /// Runs the 5-layer GPU-resident DFlash2 noise block (`M = 8`) on slot `0`.
    pub fn draft_linear_chain(
        &mut self,
        anchor_token: u32,
        target_weights: &FlashNextWeights,
        draft_weights: &FlashNextDraftWeights,
        max_chain_len: usize,
        adaptive_min_len: Option<usize>,
        adaptive_min_prob: f32,
        stream: &HipStream,
    ) -> Result<DraftLinearChain, String> {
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

    /// Runs the 5-layer GPU-resident DFlash2 noise block (`M = 8`) on `slot` using a single
    /// replayable HIP Graph launch (when enabled) + ~7.6 KiB D2H copy.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_linear_chain_slot(
        &mut self,
        slot: usize,
        anchor_token: u32,
        target_weights: &FlashNextWeights,
        draft_weights: &FlashNextDraftWeights,
        max_chain_len: usize,
        adaptive_min_len: Option<usize>,
        adaptive_min_prob: f32,
        stream: &HipStream,
    ) -> Result<DraftLinearChain, String> {
        let max_len = max_chain_len.clamp(1, DRAFT_BLOCK_SIZE);
        if max_len == 1 {
            return Ok(DraftLinearChain::single_anchor(anchor_token));
        }
        if slot >= self.num_slots {
            return Err(format!(
                "FlashNextDFlash2Executor::draft_linear_chain_slot invalid slot {} (max {})",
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
            // Embed ONLY row 0 (anchor_token); rows 1..7 hold pre-embedded mask_token_id (248077).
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
    fn test_bellman_optimal_linear_chain_and_adaptive_truncation() {
        let mut top16_ids = vec![0u32; DRAFT_N_POS * DRAFT_TOP_K];
        let mut transitions = vec![-20.0f32; DRAFT_N_POS * DRAFT_TOP_K * DRAFT_TOP_K];
        for d in 0..DRAFT_N_POS {
            for r in 0..DRAFT_TOP_K {
                top16_ids[d * DRAFT_TOP_K + r] = ((d + 1) * 100 + r) as u32;
            }
            for u in 0..DRAFT_TOP_K {
                let base = (d * DRAFT_TOP_K + u) * DRAFT_TOP_K;
                if d < 3 {
                    // Very high confidence on rank 2 for steps 0..2
                    transitions[base + 2] = 10.0;
                    transitions[base + 0] = 0.0;
                } else {
                    // Uniform / flat distribution at step >= 3 (p = 1/16 = 0.0625 each)
                    for v in 0..DRAFT_TOP_K {
                        transitions[base + v] = 0.0;
                    }
                }
            }
        }

        // Fixed M = 8 emits full length 8 with exact chosen tokens 102, 202, 302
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

        // Confidence-adaptive M = 4..=8 stops once cum_prob < 0.05 (keeps 4..5 tokens, not 8!)
        let adapt =
            build_bellman_optimal_linear_chain(42, &top16_ids, &transitions, 8, Some(4), 0.05);
        assert!(
            adapt.len() >= 4 && adapt.len() < 8,
            "expected adaptive chain in 4..8, got {}",
            adapt.len()
        );
        assert_eq!(&adapt.tokens[..4], &[42, 102, 202, 302]);

        // M = 1 returns single anchor
        let single = build_bellman_optimal_linear_chain(99, &top16_ids, &transitions, 1, None, 0.05);
        assert_eq!(single.tokens, vec![99]);
        assert_eq!(single.n_drafted(), 0);
    }

    #[test]
    fn test_greedy_vs_bellman_linear_chain_walk() {
        let mut top16_ids = vec![0u32; DRAFT_N_POS * DRAFT_TOP_K];
        let mut transitions = vec![-20.0f32; DRAFT_N_POS * DRAFT_TOP_K * DRAFT_TOP_K];
        for d in 0..DRAFT_N_POS {
            for r in 0..DRAFT_TOP_K {
                top16_ids[d * DRAFT_TOP_K + r] = ((d + 1) * 100 + r) as u32;
            }
        }
        // Step 0 (u=0): rank 0 has higher immediate prob (~0.62) than rank 1 (~0.38).
        transitions[0] = 2.0;
        transitions[1] = 1.5;
        // Steps 1..6: branch from rank 0 is flat/uncertain (p = 1/16 each), whereas branch
        // from rank 1 -> rank 3 -> rank 3 ... has near-1.0 confidence all the way to step 6.
        for d in 1..DRAFT_N_POS {
            for u in 0..DRAFT_TOP_K {
                let base = (d * DRAFT_TOP_K + u) * DRAFT_TOP_K;
                if (d == 1 && u == 1) || (d > 1 && u == 3) {
                    transitions[base + 3] = 12.0;
                } else {
                    for v in 0..DRAFT_TOP_K {
                        transitions[base + v] = 0.0;
                    }
                }
            }
        }

        let greedy = build_greedy_linear_chain(42, &top16_ids, &transitions, 8, None, 0.05);
        let bellman = build_bellman_optimal_linear_chain(42, &top16_ids, &transitions, 8, None, 0.05);

        assert_eq!(greedy.len(), 8);
        assert_eq!(bellman.len(), 8);
        // Greedy matches llama.cpp-dflash2/common/speculative.cpp:1274-1292 (picks argmax rank 0 at step 0).
        assert_eq!(greedy.tokens[0], 42);
        assert_eq!(greedy.tokens[1], 100);
        // Bellman DP sacrifices small step-0 margin to unlock 6 high-confidence follow-on tokens.
        assert_eq!(bellman.tokens[0], 42);
        assert_eq!(bellman.tokens[1], 101);
        assert_eq!(&bellman.tokens[2..], &[203, 303, 403, 503, 603, 703]);

        // Expected accepted length E[L] = sum_{i=1..8} cum_probs[i] is strictly higher for Bellman.
        let e_greedy: f32 = greedy.cum_probs[1..].iter().sum();
        let e_bellman: f32 = bellman.cum_probs[1..].iter().sum();
        assert!(
            e_bellman > e_greedy + 1.5,
            "expected Bellman E[L] ({:.3}) >> Greedy E[L] ({:.3})",
            e_bellman,
            e_greedy
        );

        // Verify normalized sibling_dist for lossless T > 0 rejection sampling on both walks.
        for chain in [&greedy, &bellman] {
            for node in &chain.nodes[1..] {
                let sum_p: f32 = node.sibling_dist.iter().map(|&(_, p)| p).sum();
                assert!((sum_p - 1.0).abs() < 1e-4, "sibling_dist sum={}", sum_p);
            }
        }

        // Adaptive truncation on greedy walk stops quickly on the uncertain branch.
        let greedy_adapt =
            build_greedy_linear_chain(42, &top16_ids, &transitions, 8, Some(2), 0.05);
        assert!(
            greedy_adapt.len() < 5,
            "expected adaptive greedy chain to truncate early, got {}",
            greedy_adapt.len()
        );
    }

    #[test]
    fn test_dflash2_swa_snapshot_completeness_guard() {
        let mk = |inject_pos: i32, valid_len: usize| DFlash2SwaSnapshot {
            inject_pos,
            ring_write_pos: valid_len as i32,
            valid_len,
            swa_k: Vec::new(),
            swa_v: Vec::new(),
        };
        assert!(mk(0, 0).is_complete());
        assert!(mk(512, 512).is_complete());
        assert!(mk(DRAFT_SWA_WINDOW as i32, DRAFT_SWA_WINDOW).is_complete());
        assert!(mk(250_000, DRAFT_SWA_WINDOW).is_complete());
        // Post-skip_evicted_prefix gapped or partial SWA rings MUST be rejected.
        assert!(!mk(16_384, 0).is_complete());
        assert!(!mk(16_384, 1024).is_complete());
        assert!(!mk(512, 511).is_complete());
    }

    #[test]
    fn test_real_flash_next_dflash2_gguf_header_metadata() {
        let Ok(models_dir) = std::env::var("ABYSS_TEST_MODELS_DIR") else {
            return;
        };
        let p = Path::new(&models_dir)
            .join("qwen3.8-flash-next-dflash2-gguf/qwen3.8-flash-next-dflash2-q4_0.gguf");
        if !p.exists() {
            return;
        }
        let gguf = GgufFile::open(&p).expect("open Flash-Next DFlash2 Q4_0 GGUF");
        let spec = FlashNextDraftSpec::from_gguf(&gguf).expect("parse FlashNextDraftSpec");
        assert_eq!(spec.n_layers, 5);
        assert_eq!(spec.embd, 2560);
        assert_eq!(spec.n_ff, 7680);
        assert_eq!(spec.n_head, 32);
        assert_eq!(spec.n_kv_head, 8);
        assert_eq!(spec.head_dim, 128);
        assert_eq!(spec.mask_token_id, 248077);
        assert!((spec.rope_theta - 10000.0).abs() < 1e-3);
        assert_eq!(spec.target_layers, vec![6, 16, 26, 36, 46]);
        assert_eq!(spec.sliding_window, 2048);
        assert_eq!(spec.vocab_size, 248320);
        assert_eq!(gguf.tensors.len(), 81);
    }
}
