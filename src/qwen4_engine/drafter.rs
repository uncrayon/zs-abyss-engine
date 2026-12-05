//! 100% GPU-resident MoE-aware DFlash2 speculative drafter for `RadixArk/Qwen4-35B-A3B-Dflash2`.
//!
//! Architectural specifics (empirically verified against `RadixArk/Qwen4-35B-A3B-Dflash2`):
//! - 5-layer GQA=8 (`16Q / 2KV / D=128`) block-diffusion drafter (`embd=2048`, `inter=6144`).
//! - Raw-`w` RMSNorm (`use_gemma_norm = false`, NEVER `1 + w`!) with `rms_eps = 1e-6`.
//! - Full-128 NeoX RoPE with `rope_theta = 1e7` (CRITICAL delta vs Flash-Next/Inkling `1e4`!).
//! - Captures 4-stream HC mean of target POST-layer outputs `[19, 23, 27, 31, 35]` (`[M, 10240]`).
//! - 2-slot `F16` 2048-token circular SWA KV ring pool (`2 x 10 MiB = 20 MiB`) for both `B=1`
//!   and Stage 2 `B=2` batched speculative serving.
//! - Dynamic grouped causal Conv2 (`k=2`, `group_size=16`, `128` groups, `conv_proj_dim=512`).
//! - Borrowed target `token_embd.weight` (raw, NO `token_embd_norm`) and borrowed target
//!   `output.weight` exact Sub32 Top-16 (`output_multiplier = 1.0`, NO logit softcapping), with
//!   optional draft-only `Q4_0` LM head (`ABYSS_QWEN4_DFLASH_LM_Q4`) while target verification
//!   remains 100% lossless `Q8_0`.
//! - Single-replay HIP Graph per `(slot, fixed_n_splits)` covering GPU noise embed + 5L noise
//!   block + output_norm + borrowed `lm_head_top16` + rank-256 `selector_full_graph`.
//! - MoE-optimal linear-chain verification (`M = 1..=8`, fixed or confidence-adaptive `auto`) via
//!   Bellman backward DP maximizing expected accepted prefix length.

#![allow(dead_code)]

use crate::gguf::GgufFile;
use crate::quant::GgmlType;
use crate::qwen4_engine::ffi::{
    DeviceBuf, HipGraphExec, HipStream, PinnedBuf, Qwen4DFlashGraphMeta, QWEN4M_DFLASH_BLOCK_SIZE,
    QWEN4M_DFLASH_CONV_GROUP, QWEN4M_DFLASH_CONV_KERNEL, QWEN4M_DFLASH_CONV_PROJ_DIM,
    QWEN4M_DFLASH_DRAFT_POS, QWEN4M_DFLASH_FC_IN_DIM, QWEN4M_DFLASH_HEAD_DIM,
    QWEN4M_DFLASH_HIDDEN, QWEN4M_DFLASH_INTER, QWEN4M_DFLASH_KV_DIM, QWEN4M_DFLASH_KV_HEADS,
    QWEN4M_DFLASH_LAYERS, QWEN4M_DFLASH_MASK_TOKEN_ID, QWEN4M_DFLASH_Q_DIM, QWEN4M_DFLASH_Q_HEADS,
    QWEN4M_DFLASH_RMS_EPS, QWEN4M_DFLASH_ROPE_THETA, QWEN4M_DFLASH_SEL_RANK,
    QWEN4M_DFLASH_SEL_TOPK, QWEN4M_DFLASH_SWA_WINDOW, QWEN4M_DFLASH_TARGET_TAPS,
    QWEN4M_DFLASH_VOCAB_SIZE,
};
use crate::qwen4_engine::residency::{GpuResidentMultiGguf, GpuTensor, Qwen4Weights};
use crate::qwen4_engine::{Qwen4Spec, QWEN4_ARCH};
use crate::sampler::DraftTreeNode;
use std::collections::HashMap;
use std::path::Path;

#[cfg(abyss_rocm)]
use crate::qwen4_engine::ffi::{
    hip_check, qwen4m_dflash_conv2, qwen4m_dflash_embed_noise_block,
    qwen4m_dflash_embed_noise_block_graph, qwen4m_dflash_fc_norm,
    qwen4m_dflash_ffn_gate_up_swiglu, qwen4m_dflash_gemm, qwen4m_dflash_gemm_multi,
    qwen4m_dflash_k_norm_rope_and_store_swa, qwen4m_dflash_lm_head_top16,
    qwen4m_dflash_lm_head_top16_workspace_bytes, qwen4m_dflash_q8_1_group_row_bytes,
    qwen4m_dflash_qk_norm_rope_noise, qwen4m_dflash_qk_norm_rope_noise_graph,
    qwen4m_dflash_rmsnorm, qwen4m_dflash_selector_full_graph, qwen4m_dflash_selector_transitions,
    qwen4m_dflash_swa_attn, qwen4m_dflash_swa_attn_graph, qwen4m_dflash_swa_workspace_bytes,
    qwen4m_q4_0_matrix_bytes, qwen4m_requant_q8_0_to_q4_0,
};

pub const DRAFT_N_LAYERS: usize = QWEN4M_DFLASH_LAYERS; // 5
pub const DRAFT_N_EMBD: usize = QWEN4M_DFLASH_HIDDEN; // 2048
pub const DRAFT_N_FF: usize = QWEN4M_DFLASH_INTER; // 6144
pub const DRAFT_N_HEAD: usize = QWEN4M_DFLASH_Q_HEADS; // 16
pub const DRAFT_N_KV_HEAD: usize = QWEN4M_DFLASH_KV_HEADS; // 2
pub const DRAFT_HEAD_DIM: usize = QWEN4M_DFLASH_HEAD_DIM; // 128
pub const DRAFT_Q_DIM: usize = QWEN4M_DFLASH_Q_DIM; // 2048
pub const DRAFT_KV_DIM: usize = QWEN4M_DFLASH_KV_DIM; // 256
pub const DRAFT_BLOCK_SIZE: usize = QWEN4M_DFLASH_BLOCK_SIZE; // 8
pub const DRAFT_N_POS: usize = QWEN4M_DFLASH_DRAFT_POS; // 7
pub const DRAFT_CONV_KERNEL: usize = QWEN4M_DFLASH_CONV_KERNEL; // 2
pub const DRAFT_CONV_GROUP: usize = QWEN4M_DFLASH_CONV_GROUP; // 16
pub const DRAFT_CONV_PROJ_DIM: usize = QWEN4M_DFLASH_CONV_PROJ_DIM; // 512
pub const DRAFT_SEL_RANK: usize = QWEN4M_DFLASH_SEL_RANK; // 256
pub const DRAFT_TOP_K: usize = QWEN4M_DFLASH_SEL_TOPK; // 16
pub const DRAFT_TARGET_TAPS: usize = QWEN4M_DFLASH_TARGET_TAPS; // 5
pub const DRAFT_FC_IN_DIM: usize = QWEN4M_DFLASH_FC_IN_DIM; // 10240
pub const DRAFT_SWA_WINDOW: usize = QWEN4M_DFLASH_SWA_WINDOW; // 2048
pub const MAX_INJECT_CHUNK: usize = 256;
pub const DEFAULT_QWEN4_DFLASH_SLOTS: usize = 2;

/// Default 0-based POST-layer target tap indices (`RadixArk/Qwen4-35B-A3B-Dflash2`).
pub const DEFAULT_QWEN4_DFLASH_TARGET_LAYERS: [usize; DRAFT_TARGET_TAPS] = [19, 23, 27, 31, 35];

/// Default minimum cumulative acceptance probability for confidence-adaptive truncation (`M=4..=8`).
pub const DEFAULT_ADAPTIVE_MIN_PROB: f32 = 0.05;
/// Default minimum linear chain length when confidence-adaptive truncation is enabled.
pub const DEFAULT_ADAPTIVE_MIN_LEN: usize = 4;

/// Default `ABYSS_QWEN4_DFLASH_POS_OFFSET` (calibrated on real `Qwen4-35B-A3B` Q8 target).
pub const DEFAULT_QWEN4_DFLASH_POS_OFFSET: i32 = 0;
/// Default `ABYSS_QWEN4_DFLASH_LM_Q4` (calibrated on real `Qwen4-35B-A3B` Q8 target).
pub const DEFAULT_QWEN4_DFLASH_LM_Q4: bool = false;

#[cfg(abyss_rocm)]
#[inline]
fn dtype_uses_q8_1_sudot4(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::AbyssQ4G32
            | GgmlType::AbyssQ5G32
            | GgmlType::AbyssQ4_128Z6
            | GgmlType::AbyssQ5_128Z6
    )
}

/// Parsed architectural metadata for a `RadixArk/Qwen4-35B-A3B-Dflash2` drafter GGUF.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4DFlash2Spec {
    pub target_architecture: String,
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
    pub is_causal: bool,
    pub use_gemma_norm: bool,
    pub output_multiplier: f32,
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub target_layers: Vec<usize>,
    pub quant_format: String,
}

impl Qwen4DFlash2Spec {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab_from_tensor = gguf
            .tensors
            .get("selector_predecessor.weight")
            .and_then(|t| t.dims.get(1).copied());
        Self::from_metadata(&gguf.metadata, vocab_from_tensor)
    }

    pub fn from_metadata(
        meta: &HashMap<String, crate::gguf::GgufValue>,
        vocab_from_tensor: Option<usize>,
    ) -> Result<Self, String> {
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Draft GGUF missing 'general.architecture'".to_string())?;
        if arch != "dflash" && arch != "dflash2" {
            return Err(format!(
                "Expected draft GGUF architecture 'dflash', got '{}'",
                arch
            ));
        }

        let target_architecture = meta
            .get("dflash.target_architecture")
            .and_then(|v| v.as_str())
            .unwrap_or(QWEN4_ARCH)
            .to_string();
        if target_architecture != QWEN4_ARCH {
            return Err(format!(
                "Draft GGUF targets '{}', expected '{}' for Qwen4Engine",
                target_architecture, QWEN4_ARCH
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
        let sliding_window = meta
            .get("dflash.sliding_window")
            .or_else(|| meta.get("dflash.attention.sliding_window"))
            .and_then(|v| v.as_usize())
            .unwrap_or(DRAFT_SWA_WINDOW);
        let rope_theta = meta
            .get("dflash.rope_theta")
            .or_else(|| meta.get("dflash.rope.freq_base"))
            .and_then(|v| v.as_f32())
            .unwrap_or(QWEN4M_DFLASH_ROPE_THETA);
        let rms_eps = meta
            .get("dflash.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(QWEN4M_DFLASH_RMS_EPS);
        let is_causal = meta
            .get("dflash.is_causal")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let use_gemma_norm = meta
            .get("dflash.use_gemma_norm")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if use_gemma_norm {
            return Err(
                "Qwen4-35B-A3B DFlash2 requires use_gemma_norm=false (raw w norms)".to_string(),
            );
        }
        let output_multiplier = meta
            .get("dflash.output_multiplier")
            .and_then(|v| v.as_f32())
            .unwrap_or(1.0);
        let mask_token_id = meta
            .get("dflash.mask_token_id")
            .or_else(|| meta.get("tokenizer.ggml.mask_token_id"))
            .and_then(|v| v.as_u32())
            .unwrap_or(QWEN4M_DFLASH_MASK_TOKEN_ID);
        let target_layers = meta
            .get("dflash.target_layer_ids")
            .or_else(|| meta.get("dflash.target_layers"))
            .and_then(|v| v.as_usize_vec())
            .unwrap_or_else(|| DEFAULT_QWEN4_DFLASH_TARGET_LAYERS.to_vec());
        let vocab_size = vocab_from_tensor
            .or_else(|| meta.get("dflash.vocab_size").and_then(|v| v.as_usize()))
            .unwrap_or(QWEN4M_DFLASH_VOCAB_SIZE);
        let quant_format = meta
            .get("abyss.quant_format")
            .and_then(|v| v.as_str())
            .unwrap_or("QWEN4_DFLASH2")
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
                "Unsupported Qwen4-35B-A3B DFlash2 geometry: layers={} embd={} ff={} q={} kv={} d={} blk={} k={} grp={} rank={} topk={} swa={} targets={:?}",
                n_layers, embd, n_ff, n_head, n_kv_head, head_dim, block_size, conv_kernel, conv_group, selector_rank, selector_top_k, sliding_window, target_layers
            ));
        }

        Ok(Self {
            target_architecture,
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
            is_causal,
            use_gemma_norm,
            output_multiplier,
            mask_token_id,
            vocab_size,
            target_layers,
            quant_format,
        })
    }

    pub fn validate_against_target(&self, target: &Qwen4Spec) -> Result<(), String> {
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
        for w in self.target_layers.windows(2) {
            if w[0] >= w[1] {
                return Err(format!(
                    "Draft target_layer_ids must be strictly increasing, got {:?}",
                    self.target_layers
                ));
            }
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

/// Fast header-only check verifying a draft GGUF matches `Qwen4-35B-A3B-Dflash2`.
pub fn is_qwen4_dflash2_gguf<P: AsRef<Path>>(path: P) -> bool {
    let Ok(gguf) = GgufFile::open(path) else {
        return false;
    };
    Qwen4DFlash2Spec::from_gguf(&gguf).is_ok()
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4DFlash2LayerWeights {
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

/// Zero-copy GPU-resident `RadixArk/Qwen4-35B-A3B-Dflash2` drafter weights (`q8`/`q5`/`bf16`).
pub struct Qwen4DFlash2Weights {
    pub resident: GpuResidentMultiGguf,
    pub spec: Qwen4DFlash2Spec,
    pub fc_weight: GpuTensor,
    pub enc_output_norm: GpuTensor,
    pub output_norm: GpuTensor,
    pub selector_hidden: GpuTensor,
    pub selector_predecessor: GpuTensor,
    pub selector_successor: GpuTensor,
    pub layers: Vec<Qwen4DFlash2LayerWeights>,
}

impl Qwen4DFlash2Weights {
    pub fn load<P: AsRef<Path>>(path: P, target_spec: &Qwen4Spec) -> Result<Self, String> {
        let resident = GpuResidentMultiGguf::open_and_register(path, |_| true)?;
        Self::from_resident(resident, target_spec)
    }

    pub fn load_host_only<P: AsRef<Path>>(path: P, target_spec: &Qwen4Spec) -> Result<Self, String> {
        let resident = GpuResidentMultiGguf::open_host_only(path.as_ref())?;
        Self::from_resident(resident, target_spec)
    }

    fn from_resident(
        resident: GpuResidentMultiGguf,
        target_spec: &Qwen4Spec,
    ) -> Result<Self, String> {
        let spec = Qwen4DFlash2Spec::from_gguf(resident.multi().primary())?;
        spec.validate_against_target(target_spec)?;

        let fc_weight =
            resident.resolve_tensor("fc.weight", &[DRAFT_FC_IN_DIM, DRAFT_N_EMBD], None)?;
        let enc_output_norm = resident.resolve_tensor(
            "enc.output_norm.weight",
            &[DRAFT_N_EMBD],
            Some(GgmlType::F32),
        )?;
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
            layers.push(Qwen4DFlash2LayerWeights {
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

    pub fn total_bytes(&self) -> usize {
        self.resident
            .multi()
            .tensors
            .values()
            .map(|l| l.nbytes)
            .sum()
    }
}

/// Linear verification chain (`1 <= len <= 8`) built from Bellman backward DP over the
/// rank-256 candidate selector transitions.
#[derive(Debug, Clone)]
pub struct Qwen4DFlash2LinearChain {
    /// `[anchor_token, draft_1, ..., draft_{M-1}]` (`len = M in 1..=8`).
    pub tokens: Vec<u32>,
    /// Linear `DraftTreeNode` representation (`parent[i] = i-1`, `children[i-1] = [i]`)
    /// with full top-16 conditional `sibling_dist` for lossless rejection sampling (`T > 0`).
    pub nodes: Vec<DraftTreeNode>,
    /// Cumulative prefix acceptance probability estimate at each node (`cum_probs[0] = 1.0`).
    pub cum_probs: Vec<f32>,
}

impl Qwen4DFlash2LinearChain {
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

/// Exact Bellman backward DP maximizing expected accepted prefix length `E[accepted]`
/// over the 16x16 Markov chain transitions `transitions[d, u, v]` (`d = 0..7`), with
/// optional confidence-adaptive truncation (`adaptive_min_len`..=`max_chain_len`).
pub fn build_bellman_optimal_linear_chain(
    anchor_token: u32,
    top16_ids: &[u32],
    transitions: &[f32],
    max_chain_len: usize,
    adaptive_min_len: Option<usize>,
    adaptive_min_prob: f32,
) -> Qwen4DFlash2LinearChain {
    let max_len = max_chain_len.clamp(1, DRAFT_BLOCK_SIZE);
    let n_steps = max_len - 1;
    if n_steps == 0 {
        return Qwen4DFlash2LinearChain::single_anchor(anchor_token);
    }
    debug_assert!(top16_ids.len() >= n_steps * DRAFT_TOP_K);
    debug_assert!(transitions.len() >= n_steps * DRAFT_TOP_K * DRAFT_TOP_K);

    // 1. Row-wise softmax -> conditional transition probabilities p[d][u][v]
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

    Qwen4DFlash2LinearChain {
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
) -> Qwen4DFlash2LinearChain {
    let max_len = max_chain_len.clamp(1, DRAFT_BLOCK_SIZE);
    let n_steps = max_len - 1;
    if n_steps == 0 {
        return Qwen4DFlash2LinearChain::single_anchor(anchor_token);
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

    Qwen4DFlash2LinearChain {
        tokens,
        nodes,
        cum_probs,
    }
}

/// GPU-resident executor for `RadixArk/Qwen4-35B-A3B-Dflash2` with a 2-slot F16 SWA KV ring
/// pool (`2 x 10 MiB = 20 MiB`) and single-replay HIP Graphs per `(slot, fixed_n_splits)`.
pub struct Qwen4DFlash2Executor {
    /// Captured full 5L noise-block + borrowed LM head top-16 + selector HIP Graphs keyed by
    /// `(draft_slot, fixed_n_splits)`. MUST be declared FIRST so graphs drop before `DeviceBuf`s!
    draft_graphs: HashMap<(usize, i32), HipGraphExec>,

    // Slot-0 mirrored public state (convenient for CLI / telemetry)
    pub inject_pos: i32,
    pub ring_write_pos: i32,
    pub valid_len: usize,

    // Multi-slot SWA ring state (`num_slots == 2` by default for Stage 2 B=2!)
    num_slots: usize,
    slot_inject_pos: Vec<i32>,
    slot_ring_write_pos: Vec<i32>,
    slot_valid_len: Vec<usize>,

    pub kv_is_f16: i32,
    pub mask_token_id: u32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    pub is_causal: bool,
    pub pos_offset: i32,
    use_greedy_walk: bool,
    use_hip_graph: bool,

    // Optional draft-only Q4_0 requantized LM head (~273 MiB, target verify stays 100% lossless Q8_0!)
    d_draft_lm_q4: Option<DeviceBuf<u8>>,

    // 2-slot 5-layer 2048-slot F16 SWA ring buffers (`2 x 10.0 MiB = 20.0 MiB`)
    swa_k: Vec<Vec<DeviceBuf<u8>>>,
    swa_v: Vec<Vec<DeviceBuf<u8>>>,
    swa_layer_bytes: usize,

    // Context feature injection staging (chunk <= 256)
    d_inj_fc_q8_1: DeviceBuf<u8>,
    d_inj_inp: DeviceBuf<f32>,
    d_inj_h_q8_1: DeviceBuf<u8>,
    d_inj_k: DeviceBuf<f32>,
    d_inj_v: DeviceBuf<f32>,

    // Noise block forward buffers (M = 8)
    pinned_noise_embd: PinnedBuf<f32>, // fallback only if token_embd_gpu is None
    pinned_draft_meta: PinnedBuf<Qwen4DFlashGraphMeta>,
    d_draft_meta: DeviceBuf<Qwen4DFlashGraphMeta>,
    d_inp_l: DeviceBuf<f32>,
    d_x_norm: DeviceBuf<f32>,
    d_dyn: DeviceBuf<f32>,
    d_x_conv: DeviceBuf<f32>,
    d_q: DeviceBuf<f32>,
    d_k: DeviceBuf<f32>,
    d_v: DeviceBuf<f32>,
    d_attn_out: DeviceBuf<f32>,
    d_proj_out: DeviceBuf<f32>,
    d_x_q8_1: DeviceBuf<u8>,
    d_ffn_q8_1: DeviceBuf<u8>,
    d_ffn_f32: DeviceBuf<f32>,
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

impl Qwen4DFlash2Executor {
    pub fn new(
        target_weights: &Qwen4Weights,
        draft_weights: &Qwen4DFlash2Weights,
        stream: &HipStream,
    ) -> Result<Self, String> {
        Self::new_with_slots(
            target_weights,
            draft_weights,
            DEFAULT_QWEN4_DFLASH_SLOTS,
            stream,
        )
    }

    pub fn new_with_slots(
        target_weights: &Qwen4Weights,
        draft_weights: &Qwen4DFlash2Weights,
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

            let vocab_size = draft_weights.spec.vocab_size;
            let mask_id = draft_weights.spec.mask_token_id;
            let swa_ws_bytes = unsafe {
                qwen4m_dflash_swa_workspace_bytes(
                    DRAFT_BLOCK_SIZE as i32,
                    DRAFT_N_HEAD as i32,
                    DRAFT_HEAD_DIM as i32,
                )
            }
            .max(256);
            let top16_ws_bytes = unsafe {
                qwen4m_dflash_lm_head_top16_workspace_bytes(
                    DRAFT_N_POS as i32,
                    vocab_size as i32,
                    DRAFT_N_EMBD as i32,
                )
            }
            .max(256);

            let fc_q8_row_bytes =
                unsafe { qwen4m_dflash_q8_1_group_row_bytes(DRAFT_FC_IN_DIM as i32) };
            let embd_q8_row_bytes =
                unsafe { qwen4m_dflash_q8_1_group_row_bytes(DRAFT_N_EMBD as i32) };
            let ff_q8_row_bytes = unsafe { qwen4m_dflash_q8_1_group_row_bytes(DRAFT_N_FF as i32) };

            let is_causal = match std::env::var("ABYSS_QWEN4_DFLASH_CAUSAL") {
                Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
                Err(_) => draft_weights.spec.is_causal,
            };
            let pos_offset = std::env::var("ABYSS_QWEN4_DFLASH_POS_OFFSET")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(DEFAULT_QWEN4_DFLASH_POS_OFFSET)
                .clamp(-1, 0);
            let lm_q4_enabled = std::env::var("ABYSS_QWEN4_DFLASH_LM_Q4")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(DEFAULT_QWEN4_DFLASH_LM_Q4);
            let use_greedy_walk = std::env::var("ABYSS_DFLASH_WALK")
                .map(|v| v.eq_ignore_ascii_case("greedy"))
                .unwrap_or(false);
            let global_graph_ok = std::env::var("ABYSS_HIP_GRAPH")
                .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                .unwrap_or(true)
                && std::env::var("ABYSS_QWEN4_NO_GRAPH")
                    .map(|v| !(v == "1" || v.eq_ignore_ascii_case("true")))
                    .unwrap_or(true);
            let use_hip_graph = global_graph_ok
                && std::env::var("ABYSS_DFLASH_HIP_GRAPH")
                    .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                    .unwrap_or(true);

            // Optional draft-only Q4_0 LM head (~273 MiB, GPU-requantized in ~4ms from Q8_0 output.weight).
            // Target verification ALWAYS uses untouched 100% lossless Q8_0 output.weight!
            let d_draft_lm_q4 = if lm_q4_enabled
                && target_weights.output_weight.dtype == GgmlType::Q8_0
                && (DRAFT_N_EMBD & 127) == 0
                && DRAFT_N_EMBD <= 2048
            {
                let bytes =
                    unsafe { qwen4m_q4_0_matrix_bytes(vocab_size as i32, DRAFT_N_EMBD as i32) };
                let buf = DeviceBuf::<u8>::alloc(bytes.max(256))?;
                hip_check(
                    unsafe {
                        qwen4m_requant_q8_0_to_q4_0(
                            target_weights.output_weight.dev_ptr,
                            buf.as_ptr() as *mut std::ffi::c_void,
                            vocab_size as i32,
                            DRAFT_N_EMBD as i32,
                            stream.raw(),
                        )
                    },
                    "qwen4m_requant_q8_0_to_q4_0(dflash2 lm_head)",
                )?;
                Some(buf)
            } else {
                None
            };

            // Pre-embed MASK rows 1..7 on host ONLY if GPU token_embd is unavailable.
            let mut pinned_noise_embd = PinnedBuf::<f32>::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?;
            if target_weights.token_embd_gpu.is_none() {
                let mask_ids = [mask_id; DRAFT_N_POS];
                target_weights.token_embd_host.embed_tokens_into(
                    &mask_ids,
                    &mut pinned_noise_embd.as_mut_slice()
                        [DRAFT_N_EMBD..DRAFT_BLOCK_SIZE * DRAFT_N_EMBD],
                );
            }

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
                vocab_size,
                is_causal,
                pos_offset,
                use_greedy_walk,
                use_hip_graph,
                d_draft_lm_q4,
                swa_k,
                swa_v,
                swa_layer_bytes,
                d_inj_fc_q8_1: DeviceBuf::alloc((MAX_INJECT_CHUNK * fc_q8_row_bytes).max(256))?,
                d_inj_inp: DeviceBuf::alloc(MAX_INJECT_CHUNK * DRAFT_N_EMBD)?,
                d_inj_h_q8_1: DeviceBuf::alloc((MAX_INJECT_CHUNK * embd_q8_row_bytes).max(256))?,
                d_inj_k: DeviceBuf::alloc(MAX_INJECT_CHUNK * DRAFT_KV_DIM)?,
                d_inj_v: DeviceBuf::alloc(MAX_INJECT_CHUNK * DRAFT_KV_DIM)?,
                pinned_noise_embd,
                pinned_draft_meta: PinnedBuf::alloc(1)?,
                d_draft_meta: DeviceBuf::alloc(1)?,
                d_inp_l: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
                d_x_norm: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
                d_dyn: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_CONV_PROJ_DIM)?,
                d_x_conv: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
                d_q: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_Q_DIM)?,
                d_k: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_KV_DIM)?,
                d_v: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_KV_DIM)?,
                d_attn_out: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_Q_DIM)?,
                d_proj_out: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
                d_x_q8_1: DeviceBuf::alloc((DRAFT_BLOCK_SIZE * embd_q8_row_bytes).max(256))?,
                d_ffn_q8_1: DeviceBuf::alloc((DRAFT_BLOCK_SIZE * ff_q8_row_bytes).max(256))?,
                d_ffn_f32: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_FF)?,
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
    pub fn ring_write_pos_slot(&self, slot: usize) -> i32 {
        self.slot_ring_write_pos[slot]
    }

    #[inline]
    pub fn valid_len_slot(&self, slot: usize) -> usize {
        self.slot_valid_len[slot]
    }

    #[inline]
    pub fn draft_lm_is_q4(&self) -> bool {
        self.d_draft_lm_q4.is_some()
    }

    #[inline]
    pub fn hip_graph_enabled(&self) -> bool {
        self.use_hip_graph
    }

    pub fn swa_pool_bytes(&self) -> usize {
        self.num_slots * self.swa_layer_bytes * DRAFT_N_LAYERS * 2
    }

    pub fn reset(&mut self, stream: &HipStream) -> Result<(), String> {
        for s in 0..self.num_slots {
            self.reset_slot(s, stream)?;
        }
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize, stream: &HipStream) -> Result<(), String> {
        if slot >= self.num_slots {
            return Err(format!(
                "Qwen4DFlash2Executor::reset_slot invalid slot {} (max {})",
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

    /// Advances `inject_pos` for early prompt tokens outside the trailing 2048-token SWA window
    /// (zero GPU projection work!), resetting `ring_write_pos`/`valid_len` to avoid holes.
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

    /// Injects `m` contiguous captured target feature rows (`[m, 10240]` FP32 on GPU) starting at
    /// `base_pos` into drafter SWA `slot` (zero D2H transfers!).
    ///
    /// Automatically aligns `slot_inject_pos[slot]` to `base_pos` (handling Radix prefix skips)
    /// and skips leading rows if `m > DRAFT_SWA_WINDOW` (keeping only the trailing 2048 tokens).
    #[allow(clippy::too_many_arguments)]
    pub fn inject_features_gpu_slot(
        &mut self,
        slot: usize,
        draft_weights: &Qwen4DFlash2Weights,
        d_features: *const f32,
        m: usize,
        base_pos: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if slot >= self.num_slots {
            return Err(format!(
                "Qwen4DFlash2Executor::inject_features_gpu_slot invalid slot {} (max {})",
                slot, self.num_slots
            ));
        }

        // Align slot position to `base_pos` cleanly
        let cur_inj = self.slot_inject_pos[slot].max(0) as usize;
        if cur_inj != base_pos {
            if base_pos > cur_inj {
                self.skip_evicted_prefix_slot(slot, base_pos - cur_inj);
            } else {
                self.reset_slot(slot, stream)?;
                if base_pos > 0 {
                    self.skip_evicted_prefix_slot(slot, base_pos);
                }
            }
        }

        // Skip leading rows if a single injection chunk exceeds the 2048-token SWA window
        let skip_rows = m.saturating_sub(DRAFT_SWA_WINDOW);
        if skip_rows > 0 {
            self.skip_evicted_prefix_slot(slot, skip_rows);
        }
        let active_m = m - skip_rows;
        let active_feats = unsafe { d_features.add(skip_rows * DRAFT_FC_IN_DIM) };

        #[cfg(not(abyss_rocm))]
        {
            let _ = (draft_weights, active_feats, active_m, stream);
            return Err("ROCm support not compiled in".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let st = stream.raw();
            let eps = draft_weights.spec.rms_eps;
            let fc_needs_q8 = dtype_uses_q8_1_sudot4(draft_weights.fc_weight.dtype);
            let kv_needs_q8 = draft_weights
                .layers
                .iter()
                .any(|l| dtype_uses_q8_1_sudot4(l.attn_k.dtype) || dtype_uses_q8_1_sudot4(l.attn_v.dtype));

            let mut offset = 0usize;
            while offset < active_m {
                let chunk = (active_m - offset).min(MAX_INJECT_CHUNK);
                let c_i32 = chunk as i32;
                let cur_pos = self.slot_inject_pos[slot];
                let cur_ring_pos = self.slot_ring_write_pos[slot];
                let feat_chunk_ptr = unsafe { active_feats.add(offset * DRAFT_FC_IN_DIM) };

                // 1. Fused fc projection ([c, 10240] -> [c, 2048]) + raw-w hidden_norm (+ optional q8_1)
                let tmp_fc_q8 = if fc_needs_q8 {
                    self.d_inj_fc_q8_1.as_mut_void_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let h_ctx_q8_out = if kv_needs_q8 {
                    self.d_inj_h_q8_1.as_mut_void_ptr()
                } else {
                    std::ptr::null_mut()
                };
                hip_check(
                    unsafe {
                        qwen4m_dflash_fc_norm(
                            draft_weights.fc_weight.dev_ptr,
                            draft_weights.fc_weight.dtype_id(),
                            draft_weights.enc_output_norm.as_f32_ptr(),
                            feat_chunk_ptr,
                            tmp_fc_q8,
                            self.d_inj_inp.as_mut_ptr(),
                            h_ctx_q8_out,
                            c_i32,
                            DRAFT_N_EMBD as i32,
                            DRAFT_FC_IN_DIM as i32,
                            eps,
                            st,
                        )
                    },
                    "qwen4m_dflash_fc_norm",
                )?;

                let h_ctx_q8_in = if kv_needs_q8 {
                    self.d_inj_h_q8_1.as_void_ptr()
                } else {
                    std::ptr::null()
                };

                // 2. Per-layer fused K+V proj + raw-w K-norm + RoPE(1e7) + F16 circular SWA ring write
                for il in 0..DRAFT_N_LAYERS {
                    let layer = &draft_weights.layers[il];
                    let w_ptrs = [layer.attn_k.dev_ptr, layer.attn_v.dev_ptr];
                    let w_types = [layer.attn_k.dtype_id(), layer.attn_v.dtype_id()];
                    let out_ptrs = [self.d_inj_k.as_mut_ptr(), self.d_inj_v.as_mut_ptr()];
                    let n_rows = [DRAFT_KV_DIM as i32, DRAFT_KV_DIM as i32];
                    hip_check(
                        unsafe {
                            qwen4m_dflash_gemm_multi(
                                2,
                                w_ptrs.as_ptr(),
                                w_types.as_ptr(),
                                out_ptrs.as_ptr(),
                                n_rows.as_ptr(),
                                h_ctx_q8_in,
                                self.d_inj_inp.as_ptr(),
                                c_i32,
                                DRAFT_N_EMBD as i32,
                                st,
                            )
                        },
                        "qwen4m_dflash_gemm_multi(inject kv)",
                    )?;

                    hip_check(
                        unsafe {
                            qwen4m_dflash_k_norm_rope_and_store_swa(
                                self.d_inj_k.as_ptr(),
                                self.d_inj_v.as_ptr(),
                                layer.attn_k_norm.as_f32_ptr(),
                                std::ptr::null(),
                                self.swa_k[slot][il].as_mut_void_ptr(),
                                self.swa_v[slot][il].as_mut_void_ptr(),
                                self.kv_is_f16,
                                c_i32,
                                cur_pos,
                                cur_ring_pos,
                                DRAFT_SWA_WINDOW as i32,
                                self.rope_theta,
                                eps,
                                st,
                            )
                        },
                        "qwen4m_dflash_k_norm_rope_and_store_swa",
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
        ring_write_pos: i32,
        anchor_token: u32,
        target_weights: &Qwen4Weights,
        draft_weights: &Qwen4DFlash2Weights,
        stream: &HipStream,
    ) -> Result<(), String> {
        let st = stream.raw();
        let eps = draft_weights.spec.rms_eps;
        let m8 = DRAFT_BLOCK_SIZE as i32;
        let m7 = DRAFT_N_POS as i32;
        let is_causal_i32 = if self.is_causal { 1 } else { 0 };
        let d_meta = self.d_draft_meta.as_ptr();

        // 0. GPU-resident raw embedding lookup for [anchor_token, 248077 x 7] (NO token_embd_norm!)
        if let Some(tok_w) = target_weights.token_embd_gpu {
            if use_graph {
                hip_check(
                    unsafe {
                        qwen4m_dflash_embed_noise_block_graph(
                            tok_w.dev_ptr,
                            tok_w.dtype_id(),
                            d_meta,
                            self.mask_token_id,
                            self.d_inp_l.as_mut_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            self.vocab_size as i32,
                            st,
                        )
                    },
                    "qwen4m_dflash_embed_noise_block_graph",
                )?;
            } else {
                hip_check(
                    unsafe {
                        qwen4m_dflash_embed_noise_block(
                            tok_w.dev_ptr,
                            tok_w.dtype_id(),
                            anchor_token,
                            self.mask_token_id,
                            self.d_inp_l.as_mut_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            self.vocab_size as i32,
                            st,
                        )
                    },
                    "qwen4m_dflash_embed_noise_block",
                )?;
            }
        }

        // 1. 5-layer DFlash2 noise block (M = 8)
        for il in 0..DRAFT_N_LAYERS {
            let layer = &draft_weights.layers[il];

            // ---- Attention sub-block ----
            let attn_conv_q8 = dtype_uses_q8_1_sudot4(layer.attn_conv_proj.dtype);
            hip_check(
                unsafe {
                    qwen4m_dflash_rmsnorm(
                        self.d_inp_l.as_ptr(),
                        layer.attn_norm.as_f32_ptr(),
                        self.d_x_norm.as_mut_ptr(),
                        if attn_conv_q8 {
                            self.d_x_q8_1.as_mut_void_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        m8,
                        DRAFT_N_EMBD as i32,
                        eps,
                        st,
                    )
                },
                "qwen4m_dflash_rmsnorm(attn)",
            )?;

            hip_check(
                unsafe {
                    qwen4m_dflash_gemm(
                        layer.attn_conv_proj.dev_ptr,
                        layer.attn_conv_proj.dtype_id(),
                        if attn_conv_q8 {
                            self.d_x_q8_1.as_void_ptr()
                        } else {
                            std::ptr::null()
                        },
                        self.d_x_norm.as_ptr(),
                        self.d_dyn.as_mut_ptr(),
                        m8,
                        DRAFT_CONV_PROJ_DIM as i32,
                        DRAFT_N_EMBD as i32,
                        0,
                        st,
                    )
                },
                "qwen4m_dflash_gemm(attn_conv_proj)",
            )?;

            let qkv_uses_q8 = dtype_uses_q8_1_sudot4(layer.attn_q.dtype)
                || dtype_uses_q8_1_sudot4(layer.attn_k.dtype)
                || dtype_uses_q8_1_sudot4(layer.attn_v.dtype);
            hip_check(
                unsafe {
                    qwen4m_dflash_conv2(
                        self.d_x_norm.as_ptr(),
                        self.d_dyn.as_ptr(),
                        layer.attn_conv_base.as_f32_ptr(),
                        std::ptr::null(),
                        self.d_x_conv.as_mut_ptr(),
                        if qkv_uses_q8 {
                            self.d_x_q8_1.as_mut_void_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        DRAFT_N_EMBD as i32,
                        DRAFT_CONV_GROUP as i32,
                        m8,
                        m8,
                        0,
                        st,
                    )
                },
                "qwen4m_dflash_conv2(attn side0)",
            )?;

            let qkv_w_ptrs = [
                layer.attn_q.dev_ptr,
                layer.attn_k.dev_ptr,
                layer.attn_v.dev_ptr,
            ];
            let qkv_w_types = [
                layer.attn_q.dtype_id(),
                layer.attn_k.dtype_id(),
                layer.attn_v.dtype_id(),
            ];
            let qkv_out_ptrs = [
                self.d_q.as_mut_ptr(),
                self.d_k.as_mut_ptr(),
                self.d_v.as_mut_ptr(),
            ];
            let qkv_n_rows = [
                DRAFT_Q_DIM as i32,
                DRAFT_KV_DIM as i32,
                DRAFT_KV_DIM as i32,
            ];
            hip_check(
                unsafe {
                    qwen4m_dflash_gemm_multi(
                        3,
                        qkv_w_ptrs.as_ptr(),
                        qkv_w_types.as_ptr(),
                        qkv_out_ptrs.as_ptr(),
                        qkv_n_rows.as_ptr(),
                        if qkv_uses_q8 {
                            self.d_x_q8_1.as_void_ptr()
                        } else {
                            std::ptr::null()
                        },
                        self.d_x_conv.as_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        st,
                    )
                },
                "qwen4m_dflash_gemm_multi(qkv)",
            )?;

            let o_uses_q8 = dtype_uses_q8_1_sudot4(layer.attn_output.dtype);
            let attn_q8_out = if o_uses_q8 {
                self.d_x_q8_1.as_mut_void_ptr()
            } else {
                std::ptr::null_mut()
            };

            if use_graph {
                hip_check(
                    unsafe {
                        qwen4m_dflash_qk_norm_rope_noise_graph(
                            self.d_q.as_ptr(),
                            self.d_k.as_ptr(),
                            layer.attn_q_norm.as_f32_ptr(),
                            layer.attn_k_norm.as_f32_ptr(),
                            self.d_q.as_mut_ptr(),
                            self.d_k.as_mut_ptr(),
                            d_meta,
                            m8,
                            self.rope_theta,
                            eps,
                            st,
                        )
                    },
                    "qwen4m_dflash_qk_norm_rope_noise_graph",
                )?;
                hip_check(
                    unsafe {
                        qwen4m_dflash_swa_attn_graph(
                            self.d_q.as_ptr(),
                            self.swa_k[slot][il].as_void_ptr(),
                            self.swa_v[slot][il].as_void_ptr(),
                            self.d_k.as_ptr(),
                            self.d_v.as_ptr(),
                            self.d_attn_out.as_mut_ptr(),
                            attn_q8_out,
                            self.d_swa_ws.as_mut_void_ptr(),
                            self.d_swa_ws.byte_len(),
                            self.kv_is_f16,
                            d_meta,
                            DRAFT_SWA_WINDOW as i32,
                            m8,
                            fixed_n_splits,
                            is_causal_i32,
                            st,
                        )
                    },
                    "qwen4m_dflash_swa_attn_graph",
                )?;
            } else {
                hip_check(
                    unsafe {
                        qwen4m_dflash_qk_norm_rope_noise(
                            self.d_q.as_ptr(),
                            self.d_k.as_ptr(),
                            layer.attn_q_norm.as_f32_ptr(),
                            layer.attn_k_norm.as_f32_ptr(),
                            self.d_q.as_mut_ptr(),
                            self.d_k.as_mut_ptr(),
                            m8,
                            base_pos,
                            self.rope_theta,
                            eps,
                            st,
                        )
                    },
                    "qwen4m_dflash_qk_norm_rope_noise",
                )?;
                let (k_ring, v_ring) = if swa_len == 0 {
                    (std::ptr::null(), std::ptr::null())
                } else {
                    (
                        self.swa_k[slot][il].as_void_ptr(),
                        self.swa_v[slot][il].as_void_ptr(),
                    )
                };
                hip_check(
                    unsafe {
                        qwen4m_dflash_swa_attn(
                            self.d_q.as_ptr(),
                            k_ring,
                            v_ring,
                            self.d_k.as_ptr(),
                            self.d_v.as_ptr(),
                            self.d_attn_out.as_mut_ptr(),
                            attn_q8_out,
                            self.d_swa_ws.as_mut_void_ptr(),
                            self.d_swa_ws.byte_len(),
                            self.kv_is_f16,
                            swa_len,
                            ring_write_pos,
                            DRAFT_SWA_WINDOW as i32,
                            m8,
                            is_causal_i32,
                            st,
                        )
                    },
                    "qwen4m_dflash_swa_attn",
                )?;
            }

            hip_check(
                unsafe {
                    qwen4m_dflash_gemm(
                        layer.attn_output.dev_ptr,
                        layer.attn_output.dtype_id(),
                        if o_uses_q8 {
                            self.d_x_q8_1.as_void_ptr()
                        } else {
                            std::ptr::null()
                        },
                        self.d_attn_out.as_ptr(),
                        self.d_proj_out.as_mut_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        DRAFT_Q_DIM as i32,
                        0,
                        st,
                    )
                },
                "qwen4m_dflash_gemm(attn_output)",
            )?;

            hip_check(
                unsafe {
                    qwen4m_dflash_conv2(
                        self.d_proj_out.as_ptr(),
                        self.d_dyn.as_ptr(),
                        layer.attn_conv_base.as_f32_ptr(),
                        self.d_inp_l.as_ptr(),
                        self.d_inp_l.as_mut_ptr(),
                        std::ptr::null_mut(),
                        DRAFT_N_EMBD as i32,
                        DRAFT_CONV_GROUP as i32,
                        m8,
                        m8,
                        1,
                        st,
                    )
                },
                "qwen4m_dflash_conv2(attn side1+res)",
            )?;

            // ---- FFN sub-block ----
            let ffn_conv_q8 = dtype_uses_q8_1_sudot4(layer.ffn_conv_proj.dtype);
            hip_check(
                unsafe {
                    qwen4m_dflash_rmsnorm(
                        self.d_inp_l.as_ptr(),
                        layer.ffn_norm.as_f32_ptr(),
                        self.d_x_norm.as_mut_ptr(),
                        if ffn_conv_q8 {
                            self.d_x_q8_1.as_mut_void_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        m8,
                        DRAFT_N_EMBD as i32,
                        eps,
                        st,
                    )
                },
                "qwen4m_dflash_rmsnorm(ffn)",
            )?;

            hip_check(
                unsafe {
                    qwen4m_dflash_gemm(
                        layer.ffn_conv_proj.dev_ptr,
                        layer.ffn_conv_proj.dtype_id(),
                        if ffn_conv_q8 {
                            self.d_x_q8_1.as_void_ptr()
                        } else {
                            std::ptr::null()
                        },
                        self.d_x_norm.as_ptr(),
                        self.d_dyn.as_mut_ptr(),
                        m8,
                        DRAFT_CONV_PROJ_DIM as i32,
                        DRAFT_N_EMBD as i32,
                        0,
                        st,
                    )
                },
                "qwen4m_dflash_gemm(ffn_conv_proj)",
            )?;

            let ffn_in_q8 = dtype_uses_q8_1_sudot4(layer.ffn_gate.dtype);
            hip_check(
                unsafe {
                    qwen4m_dflash_conv2(
                        self.d_x_norm.as_ptr(),
                        self.d_dyn.as_ptr(),
                        layer.ffn_conv_base.as_f32_ptr(),
                        std::ptr::null(),
                        self.d_x_conv.as_mut_ptr(),
                        if ffn_in_q8 {
                            self.d_x_q8_1.as_mut_void_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        DRAFT_N_EMBD as i32,
                        DRAFT_CONV_GROUP as i32,
                        m8,
                        m8,
                        0,
                        st,
                    )
                },
                "qwen4m_dflash_conv2(ffn side0)",
            )?;

            let down_uses_q8 = dtype_uses_q8_1_sudot4(layer.ffn_down.dtype);
            let ffn_out_q8 = if down_uses_q8 {
                self.d_ffn_q8_1.as_mut_void_ptr()
            } else {
                std::ptr::null_mut()
            };
            let ffn_out_f32 = if !down_uses_q8 {
                self.d_ffn_f32.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };

            hip_check(
                unsafe {
                    qwen4m_dflash_ffn_gate_up_swiglu(
                        layer.ffn_gate.dev_ptr,
                        layer.ffn_up.dev_ptr,
                        layer.ffn_gate.dtype_id(),
                        if ffn_in_q8 {
                            self.d_x_q8_1.as_void_ptr()
                        } else {
                            std::ptr::null()
                        },
                        self.d_x_conv.as_ptr(),
                        ffn_out_q8,
                        ffn_out_f32,
                        m8,
                        DRAFT_N_FF as i32,
                        DRAFT_N_EMBD as i32,
                        st,
                    )
                },
                "qwen4m_dflash_ffn_gate_up_swiglu",
            )?;

            hip_check(
                unsafe {
                    qwen4m_dflash_gemm(
                        layer.ffn_down.dev_ptr,
                        layer.ffn_down.dtype_id(),
                        if down_uses_q8 {
                            self.d_ffn_q8_1.as_void_ptr()
                        } else {
                            std::ptr::null()
                        },
                        if !down_uses_q8 {
                            self.d_ffn_f32.as_ptr()
                        } else {
                            std::ptr::null()
                        },
                        self.d_proj_out.as_mut_ptr(),
                        m8,
                        DRAFT_N_EMBD as i32,
                        DRAFT_N_FF as i32,
                        0,
                        st,
                    )
                },
                "qwen4m_dflash_gemm(ffn_down)",
            )?;

            hip_check(
                unsafe {
                    qwen4m_dflash_conv2(
                        self.d_proj_out.as_ptr(),
                        self.d_dyn.as_ptr(),
                        layer.ffn_conv_base.as_f32_ptr(),
                        self.d_inp_l.as_ptr(),
                        self.d_inp_l.as_mut_ptr(),
                        std::ptr::null_mut(),
                        DRAFT_N_EMBD as i32,
                        DRAFT_CONV_GROUP as i32,
                        m8,
                        m8,
                        1,
                        st,
                    )
                },
                "qwen4m_dflash_conv2(ffn side1+res)",
            )?;
        }

        // 2. Final output_norm + borrowed LM head top-16 + rank-256 selector on rows 1..7 ONLY!
        let (lm_ptr, lm_dtype) = if let Some(ref q4) = self.d_draft_lm_q4 {
            (q4.as_void_ptr(), GgmlType::Q4_0)
        } else {
            (
                target_weights.output_weight.dev_ptr,
                target_weights.output_weight.dtype,
            )
        };
        let need_head_q8 = dtype_uses_q8_1_sudot4(lm_dtype)
            || dtype_uses_q8_1_sudot4(draft_weights.selector_hidden.dtype);
        let inp_rows_1_to_7 = unsafe { self.d_inp_l.as_ptr().add(DRAFT_N_EMBD) };

        hip_check(
            unsafe {
                qwen4m_dflash_rmsnorm(
                    inp_rows_1_to_7,
                    draft_weights.output_norm.as_f32_ptr(),
                    self.d_x_norm.as_mut_ptr(),
                    if need_head_q8 {
                        self.d_x_q8_1.as_mut_void_ptr()
                    } else {
                        std::ptr::null_mut()
                    },
                    m7,
                    DRAFT_N_EMBD as i32,
                    eps,
                    st,
                )
            },
            "qwen4m_dflash_rmsnorm(output_norm)",
        )?;

        hip_check(
            unsafe {
                qwen4m_dflash_lm_head_top16(
                    lm_ptr,
                    lm_dtype as i32,
                    if dtype_uses_q8_1_sudot4(lm_dtype) {
                        self.d_x_q8_1.as_void_ptr()
                    } else {
                        std::ptr::null()
                    },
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
            "qwen4m_dflash_lm_head_top16",
        )?;

        let sel_h_q8 = if dtype_uses_q8_1_sudot4(draft_weights.selector_hidden.dtype) {
            self.d_x_q8_1.as_void_ptr()
        } else {
            std::ptr::null()
        };

        if use_graph {
            hip_check(
                unsafe {
                    qwen4m_dflash_selector_full_graph(
                        sel_h_q8,
                        self.d_x_norm.as_ptr(),
                        draft_weights.selector_hidden.dev_ptr,
                        draft_weights.selector_hidden.dtype_id(),
                        self.d_gate.as_mut_ptr(),
                        self.d_top16_ids.as_ptr(),
                        self.d_top16_vals.as_ptr(),
                        draft_weights.selector_predecessor.dev_ptr,
                        draft_weights.selector_predecessor.dtype_id(),
                        draft_weights.selector_successor.dev_ptr,
                        draft_weights.selector_successor.dtype_id(),
                        d_meta,
                        self.d_transitions.as_mut_ptr(),
                        m7,
                        DRAFT_N_EMBD as i32,
                        self.vocab_size as i32,
                        st,
                    )
                },
                "qwen4m_dflash_selector_full_graph",
            )
        } else {
            hip_check(
                unsafe {
                    qwen4m_dflash_gemm(
                        draft_weights.selector_hidden.dev_ptr,
                        draft_weights.selector_hidden.dtype_id(),
                        sel_h_q8,
                        self.d_x_norm.as_ptr(),
                        self.d_gate.as_mut_ptr(),
                        m7,
                        DRAFT_SEL_RANK as i32,
                        DRAFT_N_EMBD as i32,
                        0,
                        st,
                    )
                },
                "qwen4m_dflash_gemm(selector_hidden)",
            )?;
            hip_check(
                unsafe {
                    qwen4m_dflash_selector_transitions(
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
                "qwen4m_dflash_selector_transitions",
            )
        }
    }

    /// Runs the 5-layer GPU-resident `Qwen4-35B-A3B` DFlash2 noise block (`M = 8`) on `slot`
    /// using a single replayable HIP Graph per `(slot, fixed_n_splits)` + ~7.6 KiB D2H copy.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_linear_chain_slot(
        &mut self,
        slot: usize,
        anchor_token: u32,
        target_weights: &Qwen4Weights,
        draft_weights: &Qwen4DFlash2Weights,
        max_chain_len: usize,
        adaptive_min_len: Option<usize>,
        adaptive_min_prob: f32,
        stream: &HipStream,
    ) -> Result<Qwen4DFlash2LinearChain, String> {
        let max_len = max_chain_len.clamp(1, DRAFT_BLOCK_SIZE);
        if max_len == 1 {
            return Ok(Qwen4DFlash2LinearChain::single_anchor(anchor_token));
        }
        if slot >= self.num_slots {
            return Err(format!(
                "Qwen4DFlash2Executor::draft_linear_chain_slot invalid slot {} (max {})",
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
            // Fallback host embedding ONLY if target token_embd is not GPU-resident
            if target_weights.token_embd_gpu.is_none() {
                target_weights.token_embd_host.embed_tokens_into(
                    &[anchor_token],
                    &mut self.pinned_noise_embd.as_mut_slice()[..DRAFT_N_EMBD],
                );
                self.d_inp_l
                    .copy_from_host_async(self.pinned_noise_embd.as_slice(), stream)?;
            }

            let base_pos = (self.slot_inject_pos[slot] + self.pos_offset).max(0);
            let swa_len = self.slot_valid_len[slot].min(DRAFT_SWA_WINDOW) as i32;
            let ring_write_pos = self.slot_ring_write_pos[slot];

            if self.use_hip_graph {
                // Single 16-byte H2D metadata update before replaying the entire 5L + LM + selector graph!
                self.pinned_draft_meta.as_mut_slice()[0] = Qwen4DFlashGraphMeta {
                    base_pos,
                    swa_len,
                    ring_write_pos,
                    anchor_token,
                };
                self.d_draft_meta
                    .copy_from_host_async(self.pinned_draft_meta.as_slice(), stream)?;

                // Optimal gfx1151 split buckets (2 KV heads x 20 splits = 40 WGs = 100% CU fill at SWA=2048!)
                let fixed_n_splits = if swa_len <= 64 {
                    1i32
                } else if swa_len <= 256 {
                    8i32
                } else if swa_len <= 1024 {
                    16i32
                } else {
                    20i32
                };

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
                            ring_write_pos,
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
                    ring_write_pos,
                    anchor_token,
                    target_weights,
                    draft_weights,
                    stream,
                )?;
            }

            // Single tiny ~7.6 KiB D2H copy + sync!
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
    use crate::gguf::GgufValue;

    #[test]
    fn test_qwen4_dflash2_graph_meta_layout() {
        assert_eq!(std::mem::size_of::<Qwen4DFlashGraphMeta>(), 16);
        assert_eq!(std::mem::align_of::<Qwen4DFlashGraphMeta>(), 4);
    }

    #[test]
    fn test_qwen4_dflash2_bellman_and_adaptive_truncation() {
        let mut top16_ids = vec![0u32; DRAFT_N_POS * DRAFT_TOP_K];
        let mut transitions = vec![-20.0f32; DRAFT_N_POS * DRAFT_TOP_K * DRAFT_TOP_K];
        for d in 0..DRAFT_N_POS {
            for r in 0..DRAFT_TOP_K {
                top16_ids[d * DRAFT_TOP_K + r] = ((d + 1) * 100 + r) as u32;
            }
            for u in 0..DRAFT_TOP_K {
                let base = (d * DRAFT_TOP_K + u) * DRAFT_TOP_K;
                if d < 3 {
                    transitions[base + 5] = 12.0;
                    transitions[base + 0] = 0.0;
                } else {
                    for v in 0..DRAFT_TOP_K {
                        transitions[base + v] = 0.0;
                    }
                }
            }
        }

        let full = build_bellman_optimal_linear_chain(77, &top16_ids, &transitions, 8, None, 0.05);
        assert_eq!(full.len(), 8);
        assert_eq!(full.n_drafted(), 7);
        assert_eq!(full.tokens[0], 77);
        assert_eq!(full.tokens[1], 105);
        assert_eq!(full.tokens[2], 205);
        assert_eq!(full.tokens[3], 305);
        assert_eq!(full.nodes.len(), 8);
        for i in 1..8 {
            assert_eq!(full.nodes[i].parent_idx, Some(i - 1));
            assert_eq!(full.nodes[i - 1].children, vec![i]);
            assert_eq!(full.nodes[i].depth, i);
        }

        let adapt =
            build_bellman_optimal_linear_chain(77, &top16_ids, &transitions, 8, Some(4), 0.05);
        assert!(
            adapt.len() >= 4 && adapt.len() < 8,
            "expected adaptive truncation to 4..7, got {}",
            adapt.len()
        );

        let greedy = build_greedy_linear_chain(77, &top16_ids, &transitions, 8, None, 0.05);
        assert_eq!(greedy.tokens[..4], full.tokens[..4]);

        let single =
            build_bellman_optimal_linear_chain(77, &top16_ids, &transitions, 1, None, 0.05);
        assert_eq!(single.tokens, vec![77]);
        assert_eq!(single.n_drafted(), 0);
    }

    #[test]
    fn test_qwen4_dflash2_spec_parsing_and_guards() {
        let mut meta: HashMap<String, GgufValue> = HashMap::new();
        meta.insert("general.architecture".into(), GgufValue::String("dflash".into()));
        meta.insert(
            "dflash.target_architecture".into(),
            GgufValue::String("qwen4moe".into()),
        );
        meta.insert("dflash.block_count".into(), GgufValue::U32(5));
        meta.insert("dflash.embedding_length".into(), GgufValue::U32(2048));
        meta.insert("dflash.feed_forward_length".into(), GgufValue::U32(6144));
        meta.insert("dflash.attention.head_count".into(), GgufValue::U32(16));
        meta.insert("dflash.attention.head_count_kv".into(), GgufValue::U32(2));
        meta.insert("dflash.attention.key_length".into(), GgufValue::U32(128));
        meta.insert("dflash.block_size".into(), GgufValue::U32(8));
        meta.insert("dflash.conv_kernel_size".into(), GgufValue::U32(2));
        meta.insert("dflash.conv_group_size".into(), GgufValue::U32(16));
        meta.insert("dflash.selector_rank".into(), GgufValue::U32(256));
        meta.insert("dflash.selector_top_k".into(), GgufValue::U32(16));
        meta.insert("dflash.sliding_window".into(), GgufValue::U32(2048));
        meta.insert("dflash.rope_theta".into(), GgufValue::F32(10_000_000.0));
        meta.insert("dflash.is_causal".into(), GgufValue::Bool(true));
        meta.insert("dflash.use_gemma_norm".into(), GgufValue::Bool(false));
        meta.insert("dflash.mask_token_id".into(), GgufValue::U32(248077));
        meta.insert("dflash.vocab_size".into(), GgufValue::U32(248320));
        meta.insert(
            "dflash.target_layer_ids".into(),
            GgufValue::Array(vec![
                GgufValue::U32(19),
                GgufValue::U32(23),
                GgufValue::U32(27),
                GgufValue::U32(31),
                GgufValue::U32(35),
            ]),
        );

        let spec = Qwen4DFlash2Spec::from_metadata(&meta, None).expect("valid spec should parse");
        assert_eq!(spec.target_architecture, "qwen4moe");
        assert_eq!(spec.target_layers, vec![19, 23, 27, 31, 35]);
        assert!((spec.rope_theta - 1e7).abs() < 1.0);
        assert!(spec.is_causal);
        assert!(!spec.use_gemma_norm);
        assert_eq!(spec.mask_token_id, 248077);
        assert_eq!(spec.vocab_size, 248320);

        // Guard: gemma norm rejected
        let mut bad_gemma = meta.clone();
        bad_gemma.insert("dflash.use_gemma_norm".into(), GgufValue::Bool(true));
        assert!(Qwen4DFlash2Spec::from_metadata(&bad_gemma, None).is_err());

        // Guard: wrong target arch rejected
        let mut bad_arch = meta;
        bad_arch.insert(
            "dflash.target_architecture".into(),
            GgufValue::String("inkling2_loop".into()),
        );
        assert!(Qwen4DFlash2Spec::from_metadata(&bad_arch, None).is_err());
    }
}
