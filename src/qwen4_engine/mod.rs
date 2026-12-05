//! Complete isolated GPU engine for `Qwen4-35B-A3B` (`qwen4moe`) on ROCm/gfx1151.
//!
//! Features:
//! - Flagship `Q8_0` peak-BW kernels (`qwen4_q8_moe`, `qwen38_gemm`, `qwen4_ops` GROUP128)
//!   plus lossless `BF16` parity and Abyss-Native `104/105` support.
//! - Full KV Cache Matrix: `KvCacheType::F16`, `KvCacheType::Q8_0`, AND `KvCacheType::TurboQuant4`.
//! - Single Full-40L Replayable HIP Graph for `M = 1` serial decode AND `B <= 8` batched serving.
//! - Native 1-Layer MTP (`mtp.*`) speculative decoding (`K = 1..=4`, default `3`), bit-exact
//!   greedy verification + lossless stochastic rejection sampling, with full KV matrix support.
//! - Implements BOTH `ServerEngine` (`src/server.rs`) and `ContinuousBatchBackend` (`src/scheduler.rs`),
//!   plus FP64 sliding-window perplexity (`--ppl`), one-shot CLI generation, and `ABYSS_QWEN4_DUMP_PARITY`.

#![allow(dead_code)]

pub mod drafter;
pub mod ffi;
pub mod mtp;
pub mod residency;
pub mod target;

use crate::engine::GenerationRequest;
use crate::gguf::{GgufFile, GgufValue, MultiGgufFile};
#[cfg(abyss_rocm)]
use crate::paged_kv::KV_PAGE_SIZE;
use crate::quant::KvCacheType;
#[cfg(abyss_rocm)]
use crate::qwen4_chat::encode_qwen4_single_turn_prompt;
#[cfg(abyss_rocm)]
use crate::qwen4_engine::drafter::{
    Qwen4DFlash2Executor, Qwen4DFlash2LinearChain, DEFAULT_ADAPTIVE_MIN_LEN,
    DEFAULT_ADAPTIVE_MIN_PROB, DEFAULT_QWEN4_DFLASH_SLOTS, DRAFT_SWA_WINDOW,
};
use crate::qwen4_engine::drafter::Qwen4DFlash2Weights;
use crate::qwen4_engine::ffi::rocm_device_available;
#[cfg(abyss_rocm)]
use crate::qwen4_engine::ffi::HipStream;
#[cfg(abyss_rocm)]
use crate::qwen4_engine::mtp::Qwen4MtpExecutor;
use crate::qwen4_engine::mtp::{Qwen4MtpCheckpoint, DEFAULT_MTP_STEPS, MAX_MTP_STEPS};
use crate::qwen4_engine::residency::{
    Qwen4ResidencyOptions, Qwen4ResidencySummary, Qwen4Weights,
};
use crate::qwen4_engine::target::Qwen4SlotCheckpoint;
#[cfg(abyss_rocm)]
use crate::qwen4_engine::target::{
    Qwen4ParityCapture, Qwen4TargetExecutor, MAX_BATCH_SEQS, MAX_VERIFY_M,
    QWEN4_SAMPLE_TOP256_ROW_WORDS,
};
use crate::qwen38_engine::StopReason;
#[cfg(abyss_rocm)]
use crate::sampler::{
    gpu_top256_row_params, sample_from_gpu_top256_row, sample_token_from_logits,
    verify_speculative_tree_rejection_ext, DraftTreeNode, TopPDistribution,
};
use crate::sampler::{ExtendedSamplingParams, PhiloxRng, SamplingParams};
use crate::scheduler::{
    B1DecodeStepResult, B1SpecStepResult, B2SpecItem, B2SpecStepResult, BackendMetadata,
    BatchedDecodeItem, BatchedDecodeStepResult, ContinuousBatchBackend, PackedPrefillItem,
    PrefillOutput,
};
#[cfg(abyss_rocm)]
use crate::server::ServerStopReason;
use crate::server::{BenchRequestOptions, ServerEngine, ServerGenerationOutput};
#[cfg(abyss_rocm)]
use crate::tokenizer::Utf8StreamDecoder;
use crate::tokenizer::{QwenTokenizer, ReasoningEffort};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(abyss_rocm)]
use std::time::Instant;

pub const QWEN4_ARCH: &str = "qwen4moe";
const QWEN4_SLOT_CKPT_MAGIC: &[u8; 8] = b"QW4KPT01";

// ============================================================================
// Architecture Specification (`Qwen4Spec`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct Qwen4Spec {
    pub arch: String,
    pub embd: usize,
    pub n_layers: usize,
    pub vocab: usize,
    pub ctx: usize,
    pub rms_norm_eps: f32,

    // Hyper-Connections
    pub hc_count: usize,
    pub hc_low_rank: usize,

    // Hybrid DeltaNet / QSA schedule
    pub full_attn_interval: usize,
    pub compress_ratios: Vec<i32>,

    // Gated DeltaNet
    pub dn_conv_kernel: usize,
    pub dn_head_dim: usize,
    pub dn_k_heads: usize,
    pub dn_v_heads: usize,
    pub dn_val_dim: usize,
    pub dn_v_head_layout: String,
    pub dn_output_gate_type: String,

    // QSA Attention + Lightning Indexer
    pub qsa_q_heads: usize,
    pub qsa_kv_heads: usize,
    pub qsa_head_dim: usize,
    pub qsa_rope_dim: usize,
    pub qsa_rope_freq_base: f32,
    pub qsa_mrope_sections: [i32; 4],
    pub idx_heads: usize,
    pub idx_kv_heads: usize,
    pub idx_head_dim: usize,
    pub idx_top_k_tokens: usize,

    // Sparse MoE + Shared Expert
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub moe_ff: usize,
    pub shexp_ff: usize,

    // Per-Layer Embedding (Layer 1)
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_conv_dilation: usize,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,

    // Native 1-Layer MTP
    pub mtp_layer_count: usize,
    pub mtp_rope_theta: f32,

    // Sampling defaults from generation_config.json
    pub default_temp: Option<f32>,
    pub default_top_p: Option<f32>,
    pub default_top_k: Option<i32>,
}

impl Qwen4Spec {
    pub fn from_metadata(meta: &HashMap<String, GgufValue>) -> Result<Self, String> {
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if arch != QWEN4_ARCH {
            return Err(format!(
                "Expected general.architecture='{}', got '{}'",
                QWEN4_ARCH, arch
            ));
        }

        let get_u = |k: &str| -> Option<usize> {
            meta.get(&format!("{QWEN4_ARCH}.{k}")).and_then(val_as_usize)
        };
        let get_f = |k: &str| -> Option<f32> {
            meta.get(&format!("{QWEN4_ARCH}.{k}")).and_then(val_as_f32)
        };
        let get_s = |k: &str| -> Option<String> {
            meta.get(&format!("{QWEN4_ARCH}.{k}"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        };
        let get_i32_arr = |k: &str| -> Option<Vec<i32>> {
            meta.get(&format!("{QWEN4_ARCH}.{k}")).and_then(val_as_i32_vec)
        };
        let get_u64_arr = |k: &str| -> Option<Vec<u64>> {
            meta.get(&format!("{QWEN4_ARCH}.{k}")).and_then(val_as_u64_vec)
        };

        let embd = get_u("embedding_length").unwrap_or(2048);
        let n_layers = get_u("block_count").unwrap_or(40);
        let ctx = get_u("context_length").unwrap_or(1_048_576);
        let vocab = get_u("vocab_size")
            .or_else(|| {
                meta.get("tokenizer.ggml.tokens")
                    .and_then(|v| match v {
                        GgufValue::Array(a) => Some(a.len()),
                        _ => None,
                    })
            })
            .unwrap_or(248_320);
        let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);

        let hc_count = get_u("hyper_connection.count").unwrap_or(4);
        let hc_low_rank = get_u("hyper_connection.low_rank").unwrap_or(256);

        let full_attn_interval = get_u("full_attention_interval").unwrap_or(4).max(1);
        let compress_ratios = get_i32_arr("attention.compress_ratios")
            .or_else(|| get_i32_arr("qsa.compress_ratios"))
            .filter(|v| v.len() == n_layers)
            .unwrap_or_else(|| {
                (0..n_layers)
                    .map(|i| if (i + 1) % full_attn_interval == 0 { 4 } else { 0 })
                    .collect()
            });

        let dn_conv_kernel = get_u("ssm.conv_kernel").unwrap_or(4);
        let dn_head_dim = get_u("ssm.state_size").unwrap_or(128);
        let dn_k_heads = get_u("ssm.group_count").unwrap_or(16);
        let dn_v_heads = get_u("ssm.time_step_rank").unwrap_or(32);
        let dn_val_dim = get_u("ssm.inner_size").unwrap_or(dn_v_heads * dn_head_dim);
        let dn_v_head_layout =
            get_s("ssm.v_head_layout").unwrap_or_else(|| "hf_interleaved".to_string());
        let dn_output_gate_type =
            get_s("ssm.output_gate_type").unwrap_or_else(|| "sigmoid".to_string());

        let qsa_q_heads = get_u("attention.head_count").unwrap_or(16);
        let qsa_kv_heads = get_u("attention.head_count_kv").unwrap_or(2);
        let qsa_head_dim = get_u("attention.key_length").unwrap_or(256);
        let qsa_rope_dim = get_u("rope.dimension_count").unwrap_or(64);
        let qsa_rope_freq_base = get_f("rope.freq_base").unwrap_or(1e7);
        let mut qsa_mrope_sections = [11i32, 11, 10, 0];
        if let Some(secs) = get_i32_arr("rope.dimension_sections") {
            for i in 0..secs.len().min(4) {
                qsa_mrope_sections[i] = secs[i];
            }
        }
        let idx_heads = get_u("attention.indexer.head_count").unwrap_or(4);
        let idx_kv_heads = get_u("attention.indexer.head_count_kv").unwrap_or(1);
        let idx_head_dim = get_u("attention.indexer.key_length").unwrap_or(128);
        let idx_top_k_tokens = get_u("attention.indexer.top_k").unwrap_or(2048);

        let n_experts = get_u("expert_count").unwrap_or(256);
        let n_experts_used = get_u("expert_used_count").unwrap_or(8);
        let moe_ff = get_u("expert_feed_forward_length").unwrap_or(512);
        let shexp_ff = get_u("expert_shared_feed_forward_length").unwrap_or(512);

        let ple_layers: Vec<usize> = get_u64_arr("ple.layers")
            .or_else(|| get_u64_arr("ple.layer_ids"))
            .map(|v| v.into_iter().map(|x| x as usize).collect())
            .unwrap_or_default();
        let ple_ngram_size = get_u("ple.ngram_size").unwrap_or(3);
        let ple_heads_per_ngram = get_u("ple.heads_per_ngram").unwrap_or(8);
        let ple_head_dim = get_u("embedding_length_per_layer_input").unwrap_or(128);
        let ple_conv_kernel = get_u("ple.conv_kernel").unwrap_or(4);
        let ple_conv_dilation =
            get_u("ple.conv_dilation").unwrap_or(ple_conv_kernel.saturating_sub(1).max(1));
        let ple_eos_token_id = get_u("ple.eos_token_id").unwrap_or(248_044) as u32;
        let ple_image_token_id = get_u("ple.image_token_id").unwrap_or(248_056) as u32;
        let ple_layer_multipliers = get_u64_arr("ple.layer_multipliers").unwrap_or_default();
        let ple_head_offsets = get_u64_arr("ple.head_offsets").unwrap_or_default();
        let ple_head_vocab_sizes = get_u64_arr("ple.head_vocab_sizes").unwrap_or_default();

        let mtp_layer_count = get_u("mtp.layer_count").unwrap_or(0);
        let mtp_rope_theta = get_f("mtp.rope_theta").unwrap_or(qsa_rope_freq_base);

        let default_temp = meta.get("general.sampling.temp").and_then(val_as_f32);
        let default_top_p = meta.get("general.sampling.top_p").and_then(val_as_f32);
        let default_top_k = meta
            .get("general.sampling.top_k")
            .and_then(val_as_usize)
            .map(|v| v as i32);

        // Validate kernel-fixed geometry invariants
        if embd != 2048 || hc_count != 4 || hc_low_rank != 256 {
            return Err(format!(
                "Unsupported Qwen4 HC geometry (embd={}, hc={}, hc_lr={}): kernels require (2048, 4, 256)",
                embd, hc_count, hc_low_rank
            ));
        }
        if qsa_q_heads != 16 || qsa_kv_heads != 2 || qsa_head_dim != 256 {
            return Err(format!(
                "Unsupported Qwen4 QSA geometry ({}Q/{}KV/D={}): kernels require 16Q/2KV/D=256",
                qsa_q_heads, qsa_kv_heads, qsa_head_dim
            ));
        }
        if dn_k_heads != 16 || dn_v_heads != 32 || dn_head_dim != 128 {
            return Err(format!(
                "Unsupported Qwen4 DeltaNet geometry ({}K/{}V/D={}): kernels require 16K/32V/D=128",
                dn_k_heads, dn_v_heads, dn_head_dim
            ));
        }
        if dn_v_head_layout != "hf_interleaved" {
            return Err(format!(
                "Unsupported Qwen4 ssm.v_head_layout '{}': expected 'hf_interleaved'",
                dn_v_head_layout
            ));
        }
        if !ple_layers.is_empty() {
            let expected_heads = ple_ngram_size.saturating_sub(1) * ple_heads_per_ngram;
            if ple_layer_multipliers.len() != ple_ngram_size
                || ple_head_offsets.len() != expected_heads
                || ple_head_vocab_sizes.len() != expected_heads
            {
                return Err(format!(
                    "Malformed PLE metadata arrays (mult={}, off={}, vsz={}, expected heads={})",
                    ple_layer_multipliers.len(),
                    ple_head_offsets.len(),
                    ple_head_vocab_sizes.len(),
                    expected_heads
                ));
            }
        }

        Ok(Self {
            arch,
            embd,
            n_layers,
            vocab,
            ctx,
            rms_norm_eps,
            hc_count,
            hc_low_rank,
            full_attn_interval,
            compress_ratios,
            dn_conv_kernel,
            dn_head_dim,
            dn_k_heads,
            dn_v_heads,
            dn_val_dim,
            dn_v_head_layout,
            dn_output_gate_type,
            qsa_q_heads,
            qsa_kv_heads,
            qsa_head_dim,
            qsa_rope_dim,
            qsa_rope_freq_base,
            qsa_mrope_sections,
            idx_heads,
            idx_kv_heads,
            idx_head_dim,
            idx_top_k_tokens,
            n_experts,
            n_experts_used,
            moe_ff,
            shexp_ff,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_head_dim,
            ple_conv_kernel,
            ple_conv_dilation,
            ple_eos_token_id,
            ple_image_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            mtp_layer_count,
            mtp_rope_theta,
            default_temp,
            default_top_p,
            default_top_k,
        })
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        Self::from_metadata(&gguf.metadata)
    }

    pub fn from_multi_gguf(multi: &MultiGgufFile) -> Result<Self, String> {
        Self::from_metadata(multi.metadata())
    }

    #[inline]
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.embd
    }

    #[inline]
    pub fn dn_key_dim(&self) -> usize {
        self.dn_k_heads * self.dn_head_dim
    }

    #[inline]
    pub fn dn_conv_dim(&self) -> usize {
        2 * self.dn_key_dim() + self.dn_val_dim
    }

    #[inline]
    pub fn qsa_q_dim(&self) -> usize {
        self.qsa_q_heads * self.qsa_head_dim
    }

    #[inline]
    pub fn qsa_q_full_dim(&self) -> usize {
        2 * self.qsa_q_dim()
    }

    #[inline]
    pub fn qsa_kv_dim(&self) -> usize {
        self.qsa_kv_heads * self.qsa_head_dim
    }

    #[inline]
    pub fn idx_q_dim(&self) -> usize {
        self.idx_heads * self.idx_head_dim
    }

    #[inline]
    pub fn idx_top_k_blocks(&self) -> usize {
        (self.idx_top_k_tokens / 4).max(1)
    }

    #[inline]
    pub fn has_ple(&self) -> bool {
        !self.ple_layers.is_empty()
    }

    #[inline]
    pub fn ple_n_heads(&self) -> usize {
        self.ple_ngram_size.saturating_sub(1) * self.ple_heads_per_ngram
    }

    #[inline]
    pub fn ple_total_dim(&self) -> usize {
        self.ple_n_heads() * self.ple_head_dim
    }

    #[inline]
    pub fn ple_conv_hist_len(&self) -> usize {
        self.ple_conv_kernel.saturating_sub(1) * self.ple_conv_dilation
    }

    #[inline]
    pub fn is_qsa_layer(&self, il: usize) -> bool {
        self.compress_ratios.get(il).copied().unwrap_or(0) > 0
    }

    #[inline]
    pub fn n_qsa_layers(&self) -> usize {
        (0..self.n_layers).filter(|&i| self.is_qsa_layer(i)).count()
    }

    #[inline]
    pub fn n_deltanet_layers(&self) -> usize {
        self.n_layers - self.n_qsa_layers()
    }
}

fn val_as_usize(v: &GgufValue) -> Option<usize> {
    match *v {
        GgufValue::U8(x) => Some(x as usize),
        GgufValue::I8(x) if x >= 0 => Some(x as usize),
        GgufValue::U16(x) => Some(x as usize),
        GgufValue::I16(x) if x >= 0 => Some(x as usize),
        GgufValue::U32(x) => Some(x as usize),
        GgufValue::I32(x) if x >= 0 => Some(x as usize),
        GgufValue::U64(x) => Some(x as usize),
        GgufValue::I64(x) if x >= 0 => Some(x as usize),
        _ => None,
    }
}

fn val_as_f32(v: &GgufValue) -> Option<f32> {
    match *v {
        GgufValue::F32(x) => Some(x),
        GgufValue::F64(x) => Some(x as f32),
        GgufValue::I32(x) => Some(x as f32),
        GgufValue::U32(x) => Some(x as f32),
        _ => None,
    }
}

fn val_as_i32_vec(v: &GgufValue) -> Option<Vec<i32>> {
    match v {
        GgufValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let x = match *item {
                    GgufValue::I32(n) => n,
                    GgufValue::U32(n) => n as i32,
                    GgufValue::I64(n) => n as i32,
                    GgufValue::U64(n) => n as i32,
                    GgufValue::I16(n) => n as i32,
                    GgufValue::U16(n) => n as i32,
                    GgufValue::I8(n) => n as i32,
                    GgufValue::U8(n) => n as i32,
                    _ => return None,
                };
                out.push(x);
            }
            Some(out)
        }
        _ => None,
    }
}

fn val_as_u64_vec(v: &GgufValue) -> Option<Vec<u64>> {
    match v {
        GgufValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let x = match *item {
                    GgufValue::U64(n) => n,
                    GgufValue::I64(n) if n >= 0 => n as u64,
                    GgufValue::U32(n) => n as u64,
                    GgufValue::I32(n) if n >= 0 => n as u64,
                    GgufValue::U16(n) => n as u64,
                    GgufValue::U8(n) => n as u64,
                    _ => return None,
                };
                out.push(x);
            }
            Some(out)
        }
        _ => None,
    }
}

/// Checks quickly whether `path` is a `qwen4moe` GGUF file (header metadata read only).
pub fn is_qwen4_gguf(path: &Path) -> bool {
    let Ok(gguf) = GgufFile::open(path) else {
        return false;
    };
    gguf.metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        == Some(QWEN4_ARCH)
}

pub fn can_handle_paths(model_path: &Path, kv_type: KvCacheType, device_id: i32) -> bool {
    if !matches!(
        kv_type,
        KvCacheType::F16 | KvCacheType::Q8_0 | KvCacheType::TurboQuant4
    ) {
        return false;
    }
    if !rocm_device_available(device_id) {
        return false;
    }
    is_qwen4_gguf(model_path)
}

// ============================================================================
// Slot Checkpoint Serialization (for RadixKvPool Host-RAM Checkpoints)
// ============================================================================

pub fn serialize_slot_checkpoint(ckpt: &Qwen4SlotCheckpoint) -> Vec<u8> {
    let total = 8
        + 8
        + 1
        + 8
        + 4 * 4
        + ckpt.dn_states.len()
        + ckpt.dn_conv_hist.len() * 4
        + ckpt.ple_conv_hist.len() * 4
        + ckpt.qsa_idx_tail.len() * 4;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(QWEN4_SLOT_CKPT_MAGIC);
    out.extend_from_slice(&(ckpt.n_past as u64).to_le_bytes());
    out.push(if ckpt.dn_state_is_f16 { 1 } else { 0 });
    out.extend_from_slice(&ckpt.ple_hist_tokens[0].to_le_bytes());
    out.extend_from_slice(&ckpt.ple_hist_tokens[1].to_le_bytes());
    out.extend_from_slice(&(ckpt.dn_states.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ckpt.dn_conv_hist.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ckpt.ple_conv_hist.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ckpt.qsa_idx_tail.len() as u32).to_le_bytes());
    out.extend_from_slice(&ckpt.dn_states);
    for &v in &ckpt.dn_conv_hist {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &ckpt.ple_conv_hist {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &ckpt.qsa_idx_tail {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn deserialize_slot_checkpoint(data: &[u8]) -> Result<Qwen4SlotCheckpoint, String> {
    let header_len = 8 + 8 + 1 + 8 + 16;
    if data.len() < header_len || &data[0..8] != QWEN4_SLOT_CKPT_MAGIC {
        return Err("Invalid Qwen4 slot checkpoint header".to_string());
    }
    let n_past = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
    let dn_state_is_f16 = data[16] != 0;
    let p0 = u32::from_le_bytes(data[17..21].try_into().unwrap());
    let p1 = u32::from_le_bytes(data[21..25].try_into().unwrap());
    let dn_st_len = u32::from_le_bytes(data[25..29].try_into().unwrap()) as usize;
    let dn_cv_len = u32::from_le_bytes(data[29..33].try_into().unwrap()) as usize;
    let ple_cv_len = u32::from_le_bytes(data[33..37].try_into().unwrap()) as usize;
    let tail_len = u32::from_le_bytes(data[37..41].try_into().unwrap()) as usize;

    let expected = header_len + dn_st_len + (dn_cv_len + ple_cv_len + tail_len) * 4;
    if data.len() != expected {
        return Err(format!(
            "Truncated/corrupt Qwen4 slot checkpoint: got {} B, expected {} B",
            data.len(),
            expected
        ));
    }

    let mut cur = header_len;
    let dn_states = data[cur..cur + dn_st_len].to_vec();
    cur += dn_st_len;

    let read_f32s = |src: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(count);
        for _ in 0..count {
            let f = f32::from_le_bytes(src[*off..*off + 4].try_into().unwrap());
            *off += 4;
            v.push(f);
        }
        v
    };
    let dn_conv_hist = read_f32s(data, &mut cur, dn_cv_len);
    let ple_conv_hist = read_f32s(data, &mut cur, ple_cv_len);
    let qsa_idx_tail = read_f32s(data, &mut cur, tail_len);

    Ok(Qwen4SlotCheckpoint {
        n_past,
        dn_state_is_f16,
        dn_states,
        dn_conv_hist,
        ple_conv_hist,
        ple_hist_tokens: [p0, p1],
        qsa_idx_tail,
    })
}

// ============================================================================
// Engine Configuration & Statistics
// ============================================================================

#[derive(Debug, Clone)]
pub struct Qwen4EngineConfig {
    pub model_path: PathBuf,
    pub draft_model_path: Option<PathBuf>,
    pub draft_len: usize,
    pub adaptive_draft: bool,
    pub ctx_size: usize,
    pub kv_type: KvCacheType,
    pub sampling: SamplingParams,
    pub top_k: u32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
    pub aliases: Vec<String>,
    pub reasoning_effort: ReasoningEffort,
    pub mtp_enabled: bool,
    pub mtp_steps: usize,
    pub dn_state_is_f16: bool,
    pub residency: Qwen4ResidencyOptions,
    pub paged_serve_mode: bool,
    pub max_seqs: usize,
    pub kv_pool_gb: f64,
    pub device_id: i32,
}

impl Qwen4EngineConfig {
    pub fn new(model_path: PathBuf) -> Self {
        let mtp_enabled = std::env::var("ABYSS_QWEN4_MTP")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let mtp_steps = std::env::var("ABYSS_QWEN4_MTP_STEPS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MTP_STEPS)
            .clamp(1, MAX_MTP_STEPS);
        let dn_state_is_f16 = std::env::var("ABYSS_QWEN4_DN_F16")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        Self {
            model_path,
            draft_model_path: None,
            draft_len: 8,
            adaptive_draft: false,
            ctx_size: 32_768,
            kv_type: KvCacheType::F16,
            sampling: SamplingParams::default(),
            top_k: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
            aliases: Vec::new(),
            reasoning_effort: ReasoningEffort::Default,
            mtp_enabled,
            mtp_steps,
            dn_state_is_f16,
            residency: Qwen4ResidencyOptions::from_env(),
            paged_serve_mode: false,
            max_seqs: 8,
            kv_pool_gb: 8.0,
            device_id: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4PerplexityOutput {
    pub ppl: f64,
    pub ppl_stderr: f64,
    pub nll: f64,
    pub tokens_scored: usize,
    pub windows: usize,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone)]
pub struct Qwen4GenerateOutput {
    pub text: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tok_per_sec: f64,
    pub draft_n: usize,
    pub draft_n_accepted: usize,
    pub acceptance_rate: f32,
    pub steps: usize,
    pub draft_ms: f64,
    pub target_ms: f64,
    pub finish_ms: f64,
    pub stop_reason: StopReason,
}

// ============================================================================
// Qwen4Engine
// ============================================================================

pub struct Qwen4Engine {
    pub cfg: Qwen4EngineConfig,
    pub spec: Qwen4Spec,
    pub tokenizer: Arc<QwenTokenizer>,
    pub weights: Qwen4Weights,
    pub dflash_weights: Option<Qwen4DFlash2Weights>,
    pub residency_summary: Qwen4ResidencySummary,

    #[cfg(abyss_rocm)]
    stream: HipStream,
    #[cfg(abyss_rocm)]
    target: Qwen4TargetExecutor,
    #[cfg(abyss_rocm)]
    dflash: Option<Qwen4DFlash2Executor>,
    #[cfg(abyss_rocm)]
    mtp: Option<Qwen4MtpExecutor>,

    // Paged server MTP sync tracker (single active sequence slot `0` when B == 1)
    mtp_synced_slot: Option<usize>,

    // Single-slot linear session cache (for ServerEngine multi-turn reuse)
    active_tokens: Vec<u32>,
    saved_slot_ckpt: Option<(Vec<u32>, Qwen4SlotCheckpoint, Option<Qwen4MtpCheckpoint>)>,
}

impl Qwen4Engine {
    pub fn can_handle_paths(model_path: &Path, kv_type: KvCacheType, device_id: i32) -> bool {
        can_handle_paths(model_path, kv_type, device_id)
    }

    pub fn load(cfg: Qwen4EngineConfig) -> Result<Self, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = cfg;
            return Err("Qwen4Engine requires ROCm GPU support (--features rocm)".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let t_load_start = Instant::now();
            ffi::set_device(cfg.device_id)?;
            let gguf = GgufFile::open(&cfg.model_path)?;
            let spec = Qwen4Spec::from_gguf(&gguf)?;
            let tokenizer = Arc::new(QwenTokenizer::from_gguf(&gguf)?);
            drop(gguf);

            let mut cfg = cfg;
            if cfg.ctx_size == 0 || cfg.ctx_size > spec.ctx {
                cfg.ctx_size = spec.ctx.min(262_144);
            }
            cfg.mtp_steps = cfg.mtp_steps.clamp(1, MAX_MTP_STEPS);
            cfg.draft_len = cfg.draft_len.clamp(1, MAX_VERIFY_M);

            let weights = Qwen4Weights::load(&cfg.model_path, spec.clone(), cfg.residency)?;
            let residency_summary = weights.residency_summary();
            let stream = HipStream::new()?;

            let paged_spec = if cfg.paged_serve_mode {
                let max_slots = cfg.max_seqs.clamp(1, MAX_BATCH_SEQS);
                let num_pages = compute_paged_kv_pages(
                    &spec,
                    cfg.kv_type,
                    cfg.ctx_size,
                    max_slots,
                    cfg.kv_pool_gb,
                );
                Some((num_pages, max_slots))
            } else {
                None
            };

            let mut target = Qwen4TargetExecutor::new(
                &weights,
                cfg.ctx_size,
                cfg.kv_type,
                cfg.dn_state_is_f16,
                paged_spec,
                &stream,
            )?;

            // When -md / --draft-model is provided, load RadixArk Qwen4-35B-A3B-Dflash2 and
            // supersede native 1-layer MTP. Without -md, native MTP stays default 100% unchanged!
            let (dflash_weights, dflash) = if let Some(ref draft_path) = cfg.draft_model_path {
                let dw = Qwen4DFlash2Weights::load(draft_path, &spec)?;
                target.enable_draft_feature_capture(&dw.spec.target_layers)?;
                let de = Qwen4DFlash2Executor::new_with_slots(
                    &weights,
                    &dw,
                    DEFAULT_QWEN4_DFLASH_SLOTS,
                    &stream,
                )?;
                (Some(dw), Some(de))
            } else {
                (None, None)
            };

            let mtp = if dflash.is_none() && weights.mtp.is_some() {
                Some(Qwen4MtpExecutor::new(&weights, cfg.ctx_size, cfg.kv_type, &stream)?)
            } else {
                None
            };

            let load_s = t_load_start.elapsed().as_secs_f64();
            let gpu_weights_mib = residency_summary.total_gpu_bytes / (1024 * 1024);
            let drafter_desc = if let (Some(ref dw), Some(ref de)) = (&dflash_weights, &dflash) {
                format!(
                    "dflash2({}, {} MiB, {} slots, causal={}, pos_off={}, draft_lm={}, graph={}, len={}{})",
                    dw.spec.quant_format,
                    dw.total_bytes() / (1024 * 1024),
                    de.num_slots(),
                    if de.is_causal { 1 } else { 0 },
                    de.pos_offset,
                    if de.draft_lm_is_q4() { "q4_0" } else { "full" },
                    if de.hip_graph_enabled() { "on" } else { "off" },
                    cfg.draft_len,
                    if cfg.adaptive_draft { ",auto" } else { "" },
                )
            } else if let Some(ref m) = mtp {
                if cfg.mtp_enabled {
                    format!(
                        "native-1L-mtp(K={}, draft_lm={})",
                        cfg.mtp_steps,
                        if m.draft_lm_is_q4() { "q4_0" } else { "full" }
                    )
                } else {
                    "mtp-loaded(disabled)".to_string()
                }
            } else {
                "none".to_string()
            };
            eprintln!(
                "[qwen4] ready in {:.2}s | gpu_weights={} MiB | {} ({}L: {} DN + {} QSA, vocab={}, kv={}, dn_state={}, residency={}, gpu_ple={}, drafter={})",
                load_s,
                gpu_weights_mib,
                cfg.model_path.display(),
                spec.n_layers,
                spec.n_deltanet_layers(),
                spec.n_qsa_layers(),
                spec.vocab,
                cfg.kv_type.as_str(),
                if cfg.dn_state_is_f16 { "f16" } else { "f32" },
                if residency_summary.is_device_local_slabs {
                    format!("slabs({})", residency_summary.slab_count)
                } else {
                    format!("zero-copy({} chunks)", residency_summary.registered_chunk_count)
                },
                residency_summary.gpu_ple,
                drafter_desc,
            );

            Ok(Self {
                cfg,
                spec,
                tokenizer,
                weights,
                dflash_weights,
                residency_summary,
                stream,
                target,
                dflash,
                mtp,
                mtp_synced_slot: None,
                active_tokens: Vec::new(),
                saved_slot_ckpt: None,
            })
        }
    }

    pub fn has_dflash2(&self) -> bool {
        #[cfg(abyss_rocm)]
        {
            self.dflash.is_some() && self.dflash_weights.is_some()
        }
        #[cfg(not(abyss_rocm))]
        {
            false
        }
    }

    pub fn dflash2_active(&self) -> bool {
        self.has_dflash2()
    }

    pub fn has_mtp(&self) -> bool {
        #[cfg(abyss_rocm)]
        {
            self.mtp.is_some()
        }
        #[cfg(not(abyss_rocm))]
        {
            false
        }
    }

    pub fn mtp_active(&self) -> bool {
        !self.dflash2_active() && self.cfg.mtp_enabled && self.has_mtp()
    }

    pub fn target_max_slots(&self) -> usize {
        #[cfg(abyss_rocm)]
        {
            self.target.max_slots
        }
        #[cfg(not(abyss_rocm))]
        {
            1
        }
    }

    pub fn target_num_kv_pages(&self) -> usize {
        #[cfg(abyss_rocm)]
        {
            self.target.num_kv_pages
        }
        #[cfg(not(abyss_rocm))]
        {
            0
        }
    }

    pub fn hip_graph_enabled(&self) -> bool {
        #[cfg(abyss_rocm)]
        {
            self.target.graphs_enabled
        }
        #[cfg(not(abyss_rocm))]
        {
            false
        }
    }

    pub fn set_kv_type(&mut self, kv: KvCacheType) -> Result<(), String> {
        #[cfg(abyss_rocm)]
        {
            self.target.set_kv_type(kv, &self.stream)?;
            if let Some(ref mut dflash) = self.dflash {
                dflash.reset(&self.stream)?;
            }
            if let Some(ref mut mtp) = self.mtp {
                mtp.set_kv_type(kv, &self.stream)?;
            }
            self.cfg.kv_type = kv;
            self.active_tokens.clear();
            self.saved_slot_ckpt = None;
            self.mtp_synced_slot = None;
            Ok(())
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = kv;
            Err("ROCm required".to_string())
        }
    }

    pub fn reset(&mut self) -> Result<(), String> {
        #[cfg(abyss_rocm)]
        {
            self.target.reset(&self.stream)?;
            if let Some(ref mut dflash) = self.dflash {
                dflash.reset(&self.stream)?;
            }
            if let Some(ref mut mtp) = self.mtp {
                mtp.reset(&self.stream)?;
            }
            self.active_tokens.clear();
            self.mtp_synced_slot = None;
            Ok(())
        }
        #[cfg(not(abyss_rocm))]
        {
            Ok(())
        }
    }

    /// One-shot / streaming generation supporting both serial HIP Graph (`M = 1`) and
    /// Native 1-Layer MTP (`K = 1..=4`, bit-exact greedy + lossless stochastic rejection).
    pub fn generate_streaming(
        &mut self,
        req: &GenerationRequest,
        opts: &BenchRequestOptions,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<Qwen4GenerateOutput, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (req, opts, on_token);
            return Err("Qwen4Engine requires ROCm GPU support (--features rocm)".to_string());
        }
        #[cfg(abyss_rocm)]
        {
            self.generate_streaming_rocm(req, opts, on_token)
        }
    }

    #[cfg(abyss_rocm)]
    fn generate_streaming_rocm(
        &mut self,
        req: &GenerationRequest,
        opts: &BenchRequestOptions,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<Qwen4GenerateOutput, String> {
        // Resolve prompt token IDs
        let prompt_ids: Vec<u32> = if let Some(ref ids) = opts.prompt_ids_override {
            ids.clone()
        } else if req.use_chat_template {
            let encoded = encode_qwen4_single_turn_prompt(
                &self.tokenizer,
                req.system_prompt.as_deref(),
                &req.prompt,
                self.cfg.reasoning_effort,
            )?;
            encoded.tokens
        } else {
            self.tokenizer.encode(&req.prompt)
        };
        if prompt_ids.is_empty() {
            return Err("Empty prompt token sequence".to_string());
        }

        let ext_sampling = ExtendedSamplingParams {
            temperature: opts.temperature.unwrap_or(self.cfg.sampling.temperature),
            top_p: opts.top_p.unwrap_or(self.cfg.sampling.top_p),
            top_k: opts.top_k.unwrap_or(self.cfg.top_k),
            repeat_penalty: opts.repeat_penalty.unwrap_or(self.cfg.repeat_penalty),
            repeat_last_n: opts.repeat_last_n.unwrap_or(self.cfg.repeat_last_n),
            use_rejection_sampling: true,
            p_min: 0.0,
        };
        let is_greedy = ext_sampling.is_greedy() && !ext_sampling.has_repeat_penalty();
        let seed = opts.seed.unwrap_or(self.cfg.seed);
        let mut rng = PhiloxRng::new(seed);

        let parity_dump_path = std::env::var("ABYSS_QWEN4_DUMP_PARITY")
            .ok()
            .filter(|s| !s.is_empty());
        let mut parity_cap = parity_dump_path.as_ref().map(|_| Qwen4ParityCapture {
            prompt_len: prompt_ids.len(),
            ..Default::default()
        });

        let use_dflash2 =
            !opts.no_draft && self.dflash.is_some() && self.dflash_weights.is_some();
        let use_mtp =
            !use_dflash2 && self.cfg.mtp_enabled && !opts.no_draft && self.mtp.is_some();
        let feed_mtp_during_prefill =
            !use_dflash2 && self.mtp.is_some() && (use_mtp || parity_cap.is_some());

        // Reset target + DFlash2/MTP cleanly for exact determinism
        self.target.reset(&self.stream)?;
        self.target.set_draft_capture_enabled(use_dflash2);
        if let Some(ref mut dflash) = self.dflash {
            dflash.reset_slot(0, &self.stream)?;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.reset(&self.stream)?;
        }
        self.active_tokens.clear();

        // 1. Chunked Prefill (feeding DFlash2 trailing <= 2048 SWA window OR MTP incrementally!)
        let t_prefill_start = Instant::now();
        let p_len = prompt_ids.len();
        let swa_cutoff = p_len.saturating_sub(DRAFT_SWA_WINDOW);
        let chunk_cap = self.target.prefill_cap;
        let mut cur = 0usize;
        let mut first_argmax = 0u32;
        let mut first_logits: Option<Vec<f32>> = None;

        while cur < p_len {
            let end = (cur + chunk_cap).min(p_len);
            let is_last = end == p_len;
            let chunk_toks = &prompt_ids[cur..end];

            if use_dflash2 {
                // Skip capturing features for early chunks completely outside trailing 2048 SWA!
                self.target.set_draft_capture_enabled(end > swa_cutoff);
            }

            let out = self.target.forward_prefill_chunk(
                &self.weights,
                chunk_toks,
                cur,
                0,
                None,
                is_last,
                is_last && !is_greedy,
                &self.stream,
                if is_last { parity_cap.as_mut() } else { None },
            )?;

            if use_dflash2 {
                let d_weights = self.dflash_weights.as_ref().unwrap();
                let d_exec = self.dflash.as_mut().unwrap();
                if end <= swa_cutoff {
                    d_exec.skip_evicted_prefix_slot(0, end - cur);
                } else {
                    let skip_in_chunk = swa_cutoff.saturating_sub(cur);
                    if skip_in_chunk > 0 {
                        d_exec.skip_evicted_prefix_slot(0, skip_in_chunk);
                    }
                    let inj_len = (end - cur) - skip_in_chunk;
                    let feat_ptr = self.target.captured_features_offset_ptr(skip_in_chunk);
                    d_exec.inject_features_gpu_slot(
                        0,
                        d_weights,
                        feat_ptr,
                        inj_len,
                        cur + skip_in_chunk,
                        &self.stream,
                    )?;
                }
            } else if feed_mtp_during_prefill {
                if let Some(ref mut mtp) = self.mtp {
                    if cur > 0 {
                        // Pair previous chunk's last target_h (stored in d_pending_h) with chunk_toks[0]
                        let pending_ptr = mtp.n_past; // sanity: mtp.n_past == cur - 1
                        let _ = pending_ptr;
                        // Feed previous chunk's pending_h with chunk_toks[0] via save/feed
                        // Note: since cur > 0, chunk_toks[0] is prompt_ids[cur], paired with h_{cur-1}!
                        let h_prev_ptr = self.target.d_res_hc_ptr(); // unused below, we pass d_pending_h via helper
                        let _ = h_prev_ptr;
                    }
                    // Actually feed seamlessly:
                    // - If cur > 0: we already fed (h_{0..cur-2}, prompt[1..cur-1]) and saved h_{cur-1} in d_pending_h?
                    // Even simpler and zero-sync: when cur + m < p_len, we HAVE prompt_ids[cur+1..end+1] right now!
                    // So for every non-final chunk (end < p_len), feed ALL `m` pairs (target_h[0..m], prompt_ids[cur+1..end+1])!
                    // And for the final chunk (end == p_len), feed `m - 1` pairs (target_h[0..m-1], prompt_ids[cur+1..end])
                    // and save target_h[m-1] -> d_pending_h!
                    let d_hc = self.target.d_res_hc_ptr();
                    if !is_last {
                        let shifted = &prompt_ids[cur + 1..end + 1];
                        mtp.feed_prefill_chunk(&self.weights, d_hc, shifted, &self.stream)?;
                    } else {
                        let m = end - cur;
                        if m > 1 {
                            let shifted = &prompt_ids[cur + 1..end];
                            mtp.feed_prefill_chunk(&self.weights, d_hc, shifted, &self.stream)?;
                        }
                        mtp.save_pending_h_from(d_hc, m - 1, &self.stream)?;
                    }
                }
            }

            if let Some((amax, logits_opt)) = out {
                first_argmax = amax;
                first_logits = logits_opt;
            }
            cur = end;
        }
        if use_dflash2 {
            self.target.set_draft_capture_enabled(true);
        }
        let prefill_ms = t_prefill_start.elapsed().as_secs_f64() * 1000.0;

        // First generated token (from final prompt position)
        let mut recent_tokens = prompt_ids.clone();
        let first_tok = if is_greedy {
            first_argmax
        } else {
            let mut l = first_logits.unwrap();
            sample_token_from_logits(&mut l, &ext_sampling, &recent_tokens, &mut rng)
        };

        // Parity MTP probe right after prefill (when ABYSS_QWEN4_DUMP_PARITY is set!)
        if let Some(ref mut pcap) = parity_cap {
            if let Some(ref mut mtp) = self.mtp {
                let probe_k = if p_len > 2048 { 2 } else { 4 };
                if let Ok(drafts) =
                    mtp.probe_parity_drafts(&self.weights, first_tok, probe_k, &self.stream)
                {
                    pcap.mtp_draft_token_ids = drafts;
                }
            }
        }

        let mut generated_tokens: Vec<u32> = Vec::with_capacity(req.max_new_tokens);
        let mut generated_text = String::new();
        let mut utf8 = Utf8StreamDecoder::new();
        let mut stop_reason = StopReason::Length;

        let mut emit_token = |tok: u32,
                              gen_toks: &mut Vec<u32>,
                              gen_text: &mut String,
                              recent: &mut Vec<u32>,
                              pcap: &mut Option<Qwen4ParityCapture>,
                              stop_r: &mut StopReason|
         -> bool {
            if let Some(ref mut pc) = pcap {
                pc.greedy_token_ids.push(tok);
            }
            if self.tokenizer.is_eog(tok) && req.stop_on_eos {
                *stop_r = StopReason::Eos;
                return true;
            }
            gen_toks.push(tok);
            recent.push(tok);
            let mut raw_bytes = Vec::with_capacity(16);
            self.tokenizer.decode_token_bytes(tok, false, &mut raw_bytes);
            let piece = utf8.push_bytes(&raw_bytes);
            if !piece.is_empty() {
                gen_text.push_str(&piece);
                on_token(&piece, tok);
            }
            if !opts.stop_sequences.is_empty()
                && opts.stop_sequences.iter().any(|s| gen_text.ends_with(s))
            {
                *stop_r = StopReason::StopSequence;
                return true;
            }
            gen_toks.len() >= req.max_new_tokens
        };

        let t_decode_start = Instant::now();
        let mut draft_n = 0usize;
        let mut draft_n_accepted = 0usize;
        let mut steps = 0usize;
        let mut draft_ms = 0.0f64;
        let mut target_ms = 0.0f64;
        let mut finish_ms = 0.0f64;

        let mut cur_tok = first_tok;
        let mut done = emit_token(
            cur_tok,
            &mut generated_tokens,
            &mut generated_text,
            &mut recent_tokens,
            &mut parity_cap,
            &mut stop_reason,
        );

        // 2. Decode Loop (DFlash2 M<=8, Native 1-Layer MTP, OR Single Full-40L HIP Graph M=1)
        while !done {
            let remaining = req.max_new_tokens.saturating_sub(generated_tokens.len());
            if remaining == 0 {
                break;
            }
            let headroom = self.cfg.ctx_size.saturating_sub(self.target.n_past);
            if headroom == 0 {
                stop_reason = StopReason::Length;
                break;
            }

            if use_dflash2 && remaining >= 2 && headroom >= 2 {
                let max_chain_len = self
                    .cfg
                    .draft_len
                    .clamp(1, MAX_VERIFY_M)
                    .min(remaining)
                    .min(headroom);
                let adaptive_min_len = if self.cfg.adaptive_draft {
                    Some(DEFAULT_ADAPTIVE_MIN_LEN.min(max_chain_len))
                } else {
                    None
                };

                // A. Single-replay HIP Graph DFlash2 drafting (M <= 8) + Bellman backward DP walk
                let t0 = Instant::now();
                let chain = if max_chain_len == 1 {
                    Qwen4DFlash2LinearChain::single_anchor(cur_tok)
                } else {
                    let d_weights = self.dflash_weights.as_ref().unwrap();
                    let d_exec = self.dflash.as_mut().unwrap();
                    d_exec.draft_linear_chain_slot(
                        0,
                        cur_tok,
                        &self.weights,
                        d_weights,
                        max_chain_len,
                        adaptive_min_len,
                        DEFAULT_ADAPTIVE_MIN_PROB,
                        &self.stream,
                    )?
                };
                draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
                let n_draft = chain.n_drafted();

                // B. Target rollback-safe single-graph linear verify over chain.tokens (M = 1..=8)
                let t1 = Instant::now();
                let base_pos = self.target.n_past;
                let (t_argmax, t_logits_opt) = self.target.forward_verify_linear(
                    &self.weights,
                    &chain.tokens,
                    base_pos,
                    0,
                    None,
                    !is_greedy,
                    &self.stream,
                )?;
                target_ms += t1.elapsed().as_secs_f64() * 1000.0;

                // C. Exact Verification (bit-exact greedy OR mathematically lossless rejection!)
                let t2 = Instant::now();
                let (accepted_drafts, bonus_tok): (Vec<u32>, u32) = if is_greedy {
                    let mut acc = Vec::with_capacity(n_draft);
                    let mut bonus = t_argmax[0];
                    for i in 0..n_draft {
                        if t_argmax[i] == chain.tokens[i + 1] {
                            acc.push(chain.tokens[i + 1]);
                            bonus = t_argmax[i + 1];
                        } else {
                            bonus = t_argmax[i];
                            break;
                        }
                    }
                    (acc, bonus)
                } else {
                    let mut logits_mut = t_logits_opt.unwrap();
                    let vr = verify_speculative_tree_rejection_ext(
                        &chain.nodes,
                        &mut logits_mut,
                        self.spec.vocab,
                        &ext_sampling,
                        &recent_tokens,
                        &mut rng,
                    );
                    let acc: Vec<u32> = vr.accepted_drafts.iter().map(|&(t, _)| t).collect();
                    (acc, vr.bonus_token)
                };

                let a = accepted_drafts.len();
                let committed_len = a + 1;
                draft_n += n_draft;
                draft_n_accepted += a;
                steps += 1;

                // D. Exact Target Commit (0.00ms DeltaNet ping-pong on full-accept) + DFlash2 SWA inject
                self.target.commit_verify_prefix(
                    committed_len,
                    &chain.tokens[..committed_len],
                    0,
                    &self.stream,
                )?;
                {
                    let d_weights = self.dflash_weights.as_ref().unwrap();
                    let d_exec = self.dflash.as_mut().unwrap();
                    d_exec.inject_features_gpu_slot(
                        0,
                        d_weights,
                        self.target.captured_features_ptr(),
                        committed_len,
                        base_pos,
                        &self.stream,
                    )?;
                }
                finish_ms += t2.elapsed().as_secs_f64() * 1000.0;

                // Emit accepted drafts + bonus token
                for &dtok in &accepted_drafts {
                    done = emit_token(
                        dtok,
                        &mut generated_tokens,
                        &mut generated_text,
                        &mut recent_tokens,
                        &mut parity_cap,
                        &mut stop_reason,
                    );
                    if done {
                        break;
                    }
                }
                if !done {
                    cur_tok = bonus_tok;
                    done = emit_token(
                        cur_tok,
                        &mut generated_tokens,
                        &mut generated_text,
                        &mut recent_tokens,
                        &mut parity_cap,
                        &mut stop_reason,
                    );
                }
            } else if use_mtp && remaining >= 2 && headroom >= 2 {
                let k_steps = self
                    .cfg
                    .mtp_steps
                    .min(MAX_MTP_STEPS)
                    .min(remaining - 1)
                    .min(headroom - 1);

                // A. Chained MTP drafting (K = 1..=4, HIP Graph accelerated!)
                let t0 = Instant::now();
                let mtp = self.mtp.as_mut().unwrap();
                let mut draft_recent = recent_tokens.clone();
                let draft_out = mtp.draft_chain(
                    &self.weights,
                    cur_tok,
                    k_steps,
                    !is_greedy,
                    |argmax, logits_opt| {
                        if is_greedy {
                            draft_recent.push(argmax);
                            (argmax, None)
                        } else {
                            let dist = TopPDistribution::from_logits_ext(
                                logits_opt.unwrap(),
                                &ext_sampling,
                                &draft_recent,
                            );
                            let tok = dist.sample(&mut rng);
                            draft_recent.push(tok);
                            (tok, Some(dist))
                        }
                    },
                    &self.stream,
                )?;
                draft_ms += t0.elapsed().as_secs_f64() * 1000.0;

                // B. Target rollback-safe linear verify over [cur_tok, d_1..d_K] (M = K + 1)
                let t1 = Instant::now();
                let mut verify_toks = Vec::with_capacity(k_steps + 1);
                verify_toks.push(cur_tok);
                verify_toks.extend_from_slice(&draft_out.draft_tokens);

                let base_pos = self.target.n_past;
                let (t_argmax, t_logits_opt) = self.target.forward_verify_linear(
                    &self.weights,
                    &verify_toks,
                    base_pos,
                    0,
                    None,
                    !is_greedy,
                    &self.stream,
                )?;
                target_ms += t1.elapsed().as_secs_f64() * 1000.0;

                // C. Exact Verification (bit-identical greedy OR lossless stochastic rejection!)
                let t2 = Instant::now();
                let (accepted_drafts, bonus_tok): (Vec<u32>, u32) = if is_greedy {
                    let mut acc = Vec::with_capacity(k_steps);
                    let mut bonus = t_argmax[0];
                    for i in 0..k_steps {
                        if t_argmax[i] == draft_out.draft_tokens[i] {
                            acc.push(draft_out.draft_tokens[i]);
                            bonus = t_argmax[i + 1];
                        } else {
                            bonus = t_argmax[i];
                            break;
                        }
                    }
                    (acc, bonus)
                } else {
                    // Build linear chain DraftTreeNode[0..=K] for exact rejection sampling!
                    let mut tree = Vec::with_capacity(k_steps + 1);
                    tree.push(DraftTreeNode {
                        node_idx: 0,
                        parent_idx: None,
                        token_id: cur_tok,
                        depth: 0,
                        draft_prob: 1.0,
                        sibling_dist: Vec::new(),
                        children: if k_steps > 0 { vec![1] } else { Vec::new() },
                    });
                    for i in 0..k_steps {
                        let dtok = draft_out.draft_tokens[i];
                        let dist = &draft_out.draft_dists[i];
                        let dp = dist
                            .items
                            .iter()
                            .find(|&&(id, _)| id == dtok)
                            .map(|&(_, p)| p)
                            .unwrap_or(0.0);
                        tree.push(DraftTreeNode {
                            node_idx: i + 1,
                            parent_idx: Some(i),
                            token_id: dtok,
                            depth: i + 1,
                            draft_prob: dp,
                            sibling_dist: dist.items.clone(),
                            children: if i + 1 < k_steps {
                                vec![i + 2]
                            } else {
                                Vec::new()
                            },
                        });
                    }
                    let mut logits_mut = t_logits_opt.unwrap();
                    let vr = verify_speculative_tree_rejection_ext(
                        &tree,
                        &mut logits_mut,
                        self.spec.vocab,
                        &ext_sampling,
                        &recent_tokens,
                        &mut rng,
                    );
                    let acc: Vec<u32> = vr.accepted_drafts.iter().map(|&(t, _)| t).collect();
                    (acc, vr.bonus_token)
                };

                let a = accepted_drafts.len();
                let committed_len = a + 1;
                draft_n += k_steps;
                draft_n_accepted += a;
                steps += 1;

                // D. Exact Target Commit + Exact MTP State Sync
                self.target.commit_verify_prefix(
                    committed_len,
                    &verify_toks[..committed_len],
                    0,
                    &self.stream,
                )?;
                let target_hc = self.target.d_res_hc_ptr();
                self.mtp.as_mut().unwrap().commit_after_verify(
                    &self.weights,
                    target_hc,
                    &accepted_drafts,
                    &self.stream,
                )?;
                finish_ms += t2.elapsed().as_secs_f64() * 1000.0;

                // Emit accepted drafts + bonus token
                for &dtok in &accepted_drafts {
                    done = emit_token(
                        dtok,
                        &mut generated_tokens,
                        &mut generated_text,
                        &mut recent_tokens,
                        &mut parity_cap,
                        &mut stop_reason,
                    );
                    if done {
                        break;
                    }
                }
                if !done {
                    cur_tok = bonus_tok;
                    done = emit_token(
                        cur_tok,
                        &mut generated_tokens,
                        &mut generated_text,
                        &mut recent_tokens,
                        &mut parity_cap,
                        &mut stop_reason,
                    );
                }
            } else {
                // Serial M = 1 Single Full-40L Replayable HIP Graph!
                let t1 = Instant::now();
                let (argmax, logits_opt) = self.target.forward_decode_m1(
                    &self.weights,
                    cur_tok,
                    !is_greedy,
                    &self.stream,
                )?;
                target_ms += t1.elapsed().as_secs_f64() * 1000.0;
                steps += 1;

                let next_tok = if is_greedy {
                    argmax
                } else {
                    let mut l = logits_opt.unwrap();
                    sample_token_from_logits(&mut l, &ext_sampling, &recent_tokens, &mut rng)
                };
                cur_tok = next_tok;
                done = emit_token(
                    cur_tok,
                    &mut generated_tokens,
                    &mut generated_text,
                    &mut recent_tokens,
                    &mut parity_cap,
                    &mut stop_reason,
                );
            }
        }

        // Flush any trailing UTF-8 bytes
        let rem_str = utf8.flush();
        if !rem_str.is_empty() {
            generated_text.push_str(&rem_str);
            on_token(&rem_str, 0);
        }

        let decode_ms = t_decode_start.elapsed().as_secs_f64() * 1000.0;
        let gen_decode_toks = generated_tokens.len().saturating_sub(1);
        let tok_per_sec = if decode_ms > 0.0 {
            (gen_decode_toks as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let acceptance_rate = if draft_n > 0 {
            draft_n_accepted as f32 / draft_n as f32
        } else {
            0.0
        };

        self.active_tokens = recent_tokens;

        if let (Some(path), Some(pcap)) = (parity_dump_path, parity_cap) {
            std::fs::write(&path, pcap.to_json_string())
                .map_err(|e| format!("Failed writing ABYSS_QWEN4_DUMP_PARITY '{}': {}", path, e))?;
        }

        Ok(Qwen4GenerateOutput {
            text: generated_text,
            tokens: generated_tokens,
            prompt_tokens: p_len,
            cached_tokens: 0,
            prefill_ms,
            decode_ms,
            tok_per_sec,
            draft_n,
            draft_n_accepted,
            acceptance_rate,
            steps,
            draft_ms,
            target_ms,
            finish_ms,
            stop_reason,
        })
    }

    /// Exact FP64 sliding-window perplexity evaluation (`--ppl`).
    pub fn eval_perplexity(
        &mut self,
        text: &str,
        window_size: usize,
        max_chunks: usize,
    ) -> Result<Qwen4PerplexityOutput, String> {
        let tokens = self.tokenizer.encode(text);
        let stride = (window_size / 2).max(1);
        self.eval_perplexity_tokens(&tokens, window_size, stride, max_chunks)
    }

    pub fn eval_perplexity_tokens(
        &mut self,
        tokens: &[u32],
        window_size: usize,
        stride: usize,
        max_chunks: usize,
    ) -> Result<Qwen4PerplexityOutput, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (tokens, window_size, stride, max_chunks);
            return Err("ROCm required for Qwen4 perplexity".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            if tokens.len() < 2 {
                return Err("Perplexity requires at least 2 tokens".to_string());
            }
            let win = window_size.min(self.cfg.ctx_size).max(2);
            let step = stride.clamp(1, win);
            let t0 = Instant::now();
            let mut total_nll = 0.0f64;
            let mut total_nll_sq = 0.0f64;
            let mut total_count = 0usize;
            let mut windows = 0usize;
            let mut pos = 0usize;
            let chunk_cap = self.target.prefill_cap;
            self.target.set_draft_capture_enabled(false);

            while pos < tokens.len() - 1 {
                if max_chunks > 0 && windows >= max_chunks {
                    break;
                }
                let end = (pos + win).min(tokens.len());
                let slice = &tokens[pos..end];
                if slice.len() < 2 {
                    break;
                }
                let score_from = if pos == 0 {
                    0
                } else {
                    slice.len().saturating_sub(step + 1)
                };

                self.target.reset(&self.stream)?;
                let mut c = 0usize;
                while c < slice.len() {
                    let c_end = (c + chunk_cap).min(slice.len());
                    let chunk = &slice[c..c_end];
                    if chunk.len() >= 2 && c_end > score_from {
                        let local_eval_start = score_from.saturating_sub(c);
                        let (nll, nll_sq, cnt) = self.target.forward_prefill_eval_nll(
                            &self.weights,
                            chunk,
                            c,
                            local_eval_start,
                            &self.stream,
                        )?;
                        total_nll += nll;
                        total_nll_sq += nll_sq;
                        total_count += cnt;
                    } else {
                        self.target.forward_prefill_chunk(
                            &self.weights,
                            chunk,
                            c,
                            0,
                            None,
                            false,
                            false,
                            &self.stream,
                            None,
                        )?;
                    }
                    c = c_end;
                }
                windows += 1;
                if end == tokens.len() {
                    break;
                }
                pos += step;
            }

            let n = total_count.max(1) as f64;
            let mean_nll = total_nll / n;
            let var_nll = (total_nll_sq / n - mean_nll * mean_nll).max(0.0);
            let nll_se = (var_nll / n).sqrt();
            let ppl = mean_nll.exp();
            let ppl_stderr = ppl * nll_se;
            let elapsed_s = t0.elapsed().as_secs_f64();
            eprintln!(
                "Final estimate: PPL = {:.4} +/- {:.4} (tokens={}, windows={}, kv={}, {:.2}s)",
                ppl,
                ppl_stderr,
                total_count,
                windows,
                self.cfg.kv_type.as_str(),
                elapsed_s
            );
            Ok(Qwen4PerplexityOutput {
                ppl,
                ppl_stderr,
                nll: mean_nll,
                tokens_scored: total_count,
                windows,
                elapsed_s,
            })
        }
    }
}

#[cfg(abyss_rocm)]
fn compute_paged_kv_pages(
    spec: &Qwen4Spec,
    kv_type: KvCacheType,
    ctx_size: usize,
    max_slots: usize,
    kv_pool_gb: f64,
) -> usize {
    let (_, idx_kv_code) = target::kv_codes_for(kv_type).unwrap_or((0, 0));
    let kv_slot_bytes = target::kv_slot_bytes_for(kv_type);
    let idx_block_bytes = unsafe { ffi::qwen4m_qsa_idx_block_bytes(idx_kv_code) };
    let n_qsa = spec.n_qsa_layers().max(1);
    let bytes_per_page = n_qsa * (2 * KV_PAGE_SIZE * kv_slot_bytes + (KV_PAGE_SIZE / 4) * idx_block_bytes);
    let budget_bytes = (kv_pool_gb.max(0.25) * 1024.0 * 1024.0 * 1024.0) as usize;
    let by_budget = budget_bytes / bytes_per_page.max(1);
    let min_pages = ctx_size.div_ceil(KV_PAGE_SIZE).max(4) + 2;
    let max_useful = ctx_size.div_ceil(KV_PAGE_SIZE) * max_slots.max(1) + max_slots * 2;
    by_budget.clamp(min_pages, max_useful.max(min_pages))
}

// ============================================================================
// ServerEngine implementation (single-stream server compatibility)
// ============================================================================

impl ServerEngine for Qwen4Engine {
    fn ctx_size(&self) -> usize {
        self.cfg.ctx_size
    }

    fn model_path_display(&self) -> String {
        self.cfg.model_path.display().to_string()
    }

    fn aliases(&self) -> &[String] {
        &self.cfg.aliases
    }

    fn kv_type(&self) -> KvCacheType {
        self.cfg.kv_type
    }

    fn set_kv_type(&mut self, kv: KvCacheType) -> Result<(), String> {
        Qwen4Engine::set_kv_type(self, kv)
    }

    fn sampling(&self) -> SamplingParams {
        self.cfg.sampling
    }

    fn set_temperature(&mut self, temp: f32) {
        self.cfg.sampling.temperature = temp;
    }

    fn set_top_p(&mut self, top_p: f32) {
        self.cfg.sampling.top_p = top_p;
    }

    fn set_seed(&mut self, seed: u64) {
        self.cfg.seed = seed;
    }

    fn reasoning_effort(&self) -> ReasoningEffort {
        self.cfg.reasoning_effort
    }

    fn set_reasoning_effort(&mut self, effort: ReasoningEffort) {
        self.cfg.reasoning_effort = effort;
    }

    fn is_qwen4_chat(&self) -> bool {
        true
    }

    fn qwen4_tokenizer(&self) -> Option<&QwenTokenizer> {
        Some(&self.tokenizer)
    }

    fn active_slot_tokens(&self) -> usize {
        self.active_tokens.len()
    }

    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn save_slot_file(&self, _filename: &str) -> Result<usize, String> {
        Ok(self.active_tokens.len())
    }

    fn restore_slot_file(&mut self, _filename: &str) -> Result<usize, String> {
        Ok(self.active_tokens.len())
    }

    fn erase_slot_state(&mut self) -> usize {
        let prev = self.active_tokens.len();
        let _ = self.reset();
        prev
    }

    fn generate_streaming_server(
        &mut self,
        req: &GenerationRequest,
        opts: &BenchRequestOptions,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<ServerGenerationOutput, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (req, opts, on_token);
            return Err("ROCm required".to_string());
        }
        #[cfg(abyss_rocm)]
        {
            let out = self.generate_streaming(req, opts, on_token)?;
            let stop_reason = match out.stop_reason {
                StopReason::Eos => ServerStopReason::Eos,
                StopReason::Length => ServerStopReason::Length,
                StopReason::StopSequence => ServerStopReason::StopSequence,
            };
            Ok(ServerGenerationOutput {
                text: out.text,
                tokens: out.tokens,
                prompt_tokens: out.prompt_tokens,
                cached_tokens: out.cached_tokens,
                prefill_ms: out.prefill_ms,
                decode_ms: out.decode_ms,
                tok_per_sec: out.tok_per_sec,
                draft_n: out.draft_n,
                draft_n_accepted: out.draft_n_accepted,
                acceptance_rate: out.acceptance_rate,
                steps: out.steps,
                draft_ms: out.draft_ms,
                target_ms: out.target_ms,
                finish_ms: out.finish_ms,
                target_n_past: self.target.n_past,
                draft_inject_pos: self
                    .dflash
                    .as_ref()
                    .map(|d| d.inject_pos)
                    .or_else(|| self.mtp.as_ref().map(|m| m.n_past as i32))
                    .unwrap_or(-1),
                stop_reason,
            })
        }
    }
}

// ============================================================================
// ContinuousBatchBackend implementation (`--serve` concurrent batched engine)
// ============================================================================

impl ContinuousBatchBackend for Qwen4Engine {
    fn metadata(&self) -> BackendMetadata {
        BackendMetadata {
            ctx_size: self.cfg.ctx_size,
            max_slots: self.target_max_slots(),
            vocab_size: self.spec.vocab,
            num_kv_pages: self.target_num_kv_pages(),
            model_path_display: self.cfg.model_path.display().to_string(),
            aliases: self.cfg.aliases.clone(),
            kv_type: self.cfg.kv_type,
            default_sampling: ExtendedSamplingParams {
                temperature: self.cfg.sampling.temperature,
                top_p: self.cfg.sampling.top_p,
                top_k: self.cfg.top_k,
                repeat_penalty: self.cfg.repeat_penalty,
                repeat_last_n: self.cfg.repeat_last_n,
                use_rejection_sampling: true,
                p_min: 0.0,
            },
            default_seed: self.cfg.seed,
            reasoning_effort: self.cfg.reasoning_effort,
            is_inkling_chat: false,
            inkling_reasoning_effort: crate::inkling_engine::InklingReasoningEffort::High,
            supports_dflash2: self.dflash2_active() || self.mtp_active(),
        }
    }

    fn drafter_num_slots(&self) -> usize {
        #[cfg(abyss_rocm)]
        {
            if self.dflash2_active() {
                return self.dflash.as_ref().map(|d| d.num_slots()).unwrap_or(0);
            }
        }
        if self.mtp_active() {
            1
        } else {
            0
        }
    }

    fn max_prefill_chunk(&self) -> usize {
        #[cfg(abyss_rocm)]
        {
            self.target.prefill_cap
        }
        #[cfg(not(abyss_rocm))]
        {
            512
        }
    }

    fn is_qwen4_chat(&self) -> bool {
        true
    }

    fn thread_safe_qwen4_tokenizer(&self) -> Option<Arc<QwenTokenizer>> {
        Some(Arc::clone(&self.tokenizer))
    }

    fn thread_safe_encoder(&self) -> Option<Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>> {
        let tok = Arc::clone(&self.tokenizer);
        Some(Arc::new(move |s: &str| tok.encode(s)))
    }

    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn is_eog(&self, token_id: u32) -> bool {
        self.tokenizer.is_eog(token_id)
    }

    fn decode_token_bytes(&self, token_id: u32, out: &mut Vec<u8>) {
        self.tokenizer.decode_token_bytes(token_id, false, out);
    }

    fn requires_recurrent_checkpoint(&self) -> bool {
        true
    }

    fn reset_slot(&mut self, slot_id: usize) -> Result<(), String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = slot_id;
            return Err("ROCm required".to_string());
        }
        #[cfg(abyss_rocm)]
        {
            if self.mtp_synced_slot == Some(slot_id) {
                self.mtp_synced_slot = None;
            }
            self.target.reset_slot(slot_id, &self.stream)
        }
    }

    fn snapshot_slot(&mut self, slot_id: usize, pos_tokens: usize) -> Result<Vec<u8>, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (slot_id, pos_tokens);
            return Err("ROCm required".to_string());
        }
        #[cfg(abyss_rocm)]
        {
            let ckpt = self.target.snapshot_slot(slot_id, pos_tokens, &self.stream)?;
            Ok(serialize_slot_checkpoint(&ckpt))
        }
    }

    fn restore_slot(&mut self, slot_id: usize, data: &[u8]) -> Result<(), String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (slot_id, data);
            return Err("ROCm required".to_string());
        }
        #[cfg(abyss_rocm)]
        {
            if self.mtp_synced_slot == Some(slot_id) {
                self.mtp_synced_slot = None;
            }
            let ckpt = deserialize_slot_checkpoint(data)?;
            self.target.restore_slot(slot_id, &ckpt, &self.stream)
        }
    }

    fn invalidate_drafter(&mut self) {
        #[cfg(abyss_rocm)]
        if let Some(ref mut dflash) = self.dflash {
            let _ = dflash.reset(&self.stream);
        }
        self.mtp_synced_slot = None;
    }

    fn invalidate_drafter_slot(&mut self, draft_slot: usize) {
        #[cfg(abyss_rocm)]
        if let Some(ref mut dflash) = self.dflash {
            if draft_slot < dflash.num_slots() {
                let _ = dflash.reset_slot(draft_slot, &self.stream);
            }
        }
        if draft_slot == 0 {
            self.mtp_synced_slot = None;
        }
    }

    fn prefill_chunk_paged(
        &mut self,
        slot_id: usize,
        tokens: &[u32],
        start_pos: usize,
        block_table: &[u32],
        want_logits: bool,
        fast_gpu_greedy: bool,
        capture_draft_features: bool,
    ) -> Result<Option<PrefillOutput>, String> {
        self.prefill_chunk_paged_with_draft_slot(
            slot_id,
            tokens,
            start_pos,
            block_table,
            want_logits,
            fast_gpu_greedy,
            if capture_draft_features { Some(0) } else { None },
        )
    }

    fn prefill_chunk_paged_with_draft_slot(
        &mut self,
        slot_id: usize,
        tokens: &[u32],
        start_pos: usize,
        block_table: &[u32],
        want_logits: bool,
        fast_gpu_greedy: bool,
        draft_slot: Option<usize>,
    ) -> Result<Option<PrefillOutput>, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (
                slot_id,
                tokens,
                start_pos,
                block_table,
                want_logits,
                fast_gpu_greedy,
                draft_slot,
            );
            return Err("ROCm required".to_string());
        }
        #[cfg(abyss_rocm)]
        {
            if tokens.is_empty() {
                return Ok(None);
            }
            let active_dflash_slot = if self.dflash2_active() {
                draft_slot.filter(|&ds| {
                    self.dflash
                        .as_ref()
                        .map(|d| ds < d.num_slots())
                        .unwrap_or(false)
                })
            } else {
                None
            };
            let max_sub = self.target.prefill_cap;
            let mut off = 0usize;
            let mut final_out = None;

            while off < tokens.len() {
                let sub_len = (tokens.len() - off).min(max_sub);
                let is_last = off + sub_len == tokens.len();
                let sub_pos = start_pos + off;
                let sub_toks = &tokens[off..off + sub_len];
                let need_full_logits = want_logits && is_last && !fast_gpu_greedy;

                self.target.set_draft_capture_enabled(active_dflash_slot.is_some());
                let out = self.target.forward_prefill_chunk(
                    &self.weights,
                    sub_toks,
                    sub_pos,
                    slot_id,
                    Some(block_table),
                    want_logits && is_last,
                    need_full_logits,
                    &self.stream,
                    None,
                )?;

                if let Some(dslot) = active_dflash_slot {
                    let d_weights = self.dflash_weights.as_ref().unwrap();
                    let d_exec = self.dflash.as_mut().unwrap();
                    d_exec.inject_features_gpu_slot(
                        dslot,
                        d_weights,
                        self.target.captured_features_ptr(),
                        sub_len,
                        sub_pos,
                        &self.stream,
                    )?;
                } else if draft_slot == Some(0) && self.mtp_active() {
                    if let Some(ref mut mtp) = self.mtp {
                        let d_hc = self.target.d_res_hc_ptr();
                        if sub_pos == 0 {
                            mtp.reset(&self.stream)?;
                            if sub_len > 1 {
                                mtp.feed_prefill_chunk(
                                    &self.weights,
                                    d_hc,
                                    &sub_toks[1..sub_len],
                                    &self.stream,
                                )?;
                            }
                            mtp.save_pending_h_from(d_hc, sub_len - 1, &self.stream)?;
                            self.mtp_synced_slot = Some(slot_id);
                        } else if self.mtp_synced_slot == Some(slot_id)
                            && mtp.n_past + 1 == sub_pos
                        {
                            mtp.feed_pending_single_token(&self.weights, sub_toks[0], &self.stream)?;
                            if sub_len > 1 {
                                mtp.feed_prefill_chunk(
                                    &self.weights,
                                    d_hc,
                                    &sub_toks[1..sub_len],
                                    &self.stream,
                                )?;
                            }
                            mtp.save_pending_h_from(d_hc, sub_len - 1, &self.stream)?;
                        } else {
                            self.mtp_synced_slot = None;
                        }
                    }
                }

                if is_last {
                    final_out = match out {
                        None => None,
                        Some((_, Some(logits))) => Some(PrefillOutput::FullLogits(logits)),
                        Some((argmax, None)) => Some(PrefillOutput::GreedyToken(argmax)),
                    };
                }
                off += sub_len;
            }
            Ok(final_out)
        }
    }

    fn prefill_packed_paged(
        &mut self,
        segments: &[PackedPrefillItem<'_>],
    ) -> Result<Vec<Option<PrefillOutput>>, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = segments;
            return Err("ROCm required".to_string());
        }
        #[cfg(abyss_rocm)]
        {
            if segments.is_empty() {
                return Ok(Vec::new());
            }
            let packed_enabled = std::env::var("ABYSS_PACKED_PREFILL")
                .map(|v| v != "0")
                .unwrap_or(true);
            let total_tokens: usize = segments.iter().map(|s| s.tokens.len()).sum();
            if !packed_enabled
                || segments.len() == 1
                || segments.len() > MAX_BATCH_SEQS
                || total_tokens > self.target.prefill_cap
            {
                let mut outs = Vec::with_capacity(segments.len());
                for seg in segments {
                    outs.push(self.prefill_chunk_paged_with_draft_slot(
                        seg.slot_id,
                        seg.tokens,
                        seg.start_pos,
                        seg.block_table,
                        seg.want_logits,
                        seg.fast_gpu_greedy,
                        seg.draft_slot,
                    )?);
                }
                return Ok(outs);
            }

            let outs = self
                .target
                .forward_prefill_packed_paged(&self.weights, segments, &self.stream)?;

            if self.dflash2_active() {
                let mut tok_off = 0usize;
                for seg in segments {
                    let seg_len = seg.tokens.len();
                    if let Some(dslot) = seg.draft_slot {
                        if let (Some(d_weights), Some(d_exec)) =
                            (self.dflash_weights.as_ref(), self.dflash.as_mut())
                        {
                            if dslot < d_exec.num_slots() {
                                d_exec.inject_features_gpu_slot(
                                    dslot,
                                    d_weights,
                                    self.target.captured_features_offset_ptr(tok_off),
                                    seg_len,
                                    seg.start_pos,
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                    tok_off += seg_len;
                }
            } else if self.mtp_active() {
                // Multi-prompt packed prefill invalidates single-slot MTP history cleanly.
                self.mtp_synced_slot = None;
            }
            Ok(outs)
        }
    }

    fn step_b1_speculative_paged(
        &mut self,
        slot_id: usize,
        anchor_token: u32,
        anchor_pos: usize,
        block_table: &[u32],
        sampling: &ExtendedSamplingParams,
        recent_tokens: &[u32],
        rng: &mut PhiloxRng,
    ) -> Result<B1SpecStepResult, String> {
        self.step_b1_speculative_paged_slot(
            slot_id,
            0,
            anchor_token,
            anchor_pos,
            block_table,
            sampling,
            recent_tokens,
            rng,
        )
    }

    fn step_b1_speculative_paged_slot(
        &mut self,
        slot_id: usize,
        draft_slot: usize,
        anchor_token: u32,
        anchor_pos: usize,
        block_table: &[u32],
        sampling: &ExtendedSamplingParams,
        recent_tokens: &[u32],
        rng: &mut PhiloxRng,
    ) -> Result<B1SpecStepResult, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (
                slot_id,
                draft_slot,
                anchor_token,
                anchor_pos,
                block_table,
                sampling,
                recent_tokens,
                rng,
            );
            return Err("ROCm required".to_string());
        }
        #[cfg(abyss_rocm)]
        {
            let headroom = self.cfg.ctx_size.saturating_sub(anchor_pos);
            let max_bt_toks = block_table.len() * KV_PAGE_SIZE;
            let page_headroom = max_bt_toks.saturating_sub(anchor_pos);

            // Path 1: RadixArk Qwen4-35B-A3B DFlash2 (2-slot SWA pool, M <= 8)
            if self.dflash2_active() {
                let dflash_ready = self
                    .dflash
                    .as_ref()
                    .map(|de| {
                        draft_slot < de.num_slots()
                            && de.inject_pos_slot(draft_slot).max(0) as usize == anchor_pos
                            && de.valid_len_slot(draft_slot) > 0
                    })
                    .unwrap_or(false);
                if !dflash_ready || headroom < 2 || page_headroom < 2 {
                    let dec = self.step_b1_decode_paged(
                        slot_id,
                        anchor_token,
                        anchor_pos,
                        block_table,
                        sampling,
                        recent_tokens,
                        rng,
                    )?;
                    return Ok(B1SpecStepResult {
                        emitted_tokens: vec![dec.token],
                        target_ms: dec.target_ms,
                        ..Default::default()
                    });
                }

                let round_max_len = self
                    .cfg
                    .draft_len
                    .clamp(1, MAX_VERIFY_M)
                    .min(headroom)
                    .min(page_headroom)
                    .max(1);
                let adaptive_min_len = if self.cfg.adaptive_draft {
                    Some(DEFAULT_ADAPTIVE_MIN_LEN.min(round_max_len))
                } else {
                    None
                };
                let is_greedy = sampling.is_greedy() && !sampling.has_repeat_penalty();

                let t0 = Instant::now();
                let chain = if round_max_len == 1 {
                    Qwen4DFlash2LinearChain::single_anchor(anchor_token)
                } else {
                    let d_weights = self.dflash_weights.as_ref().unwrap();
                    let d_exec = self.dflash.as_mut().unwrap();
                    d_exec.draft_linear_chain_slot(
                        draft_slot,
                        anchor_token,
                        &self.weights,
                        d_weights,
                        round_max_len,
                        adaptive_min_len,
                        DEFAULT_ADAPTIVE_MIN_PROB,
                        &self.stream,
                    )?
                };
                let draft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let n_draft = chain.n_drafted();

                let t1 = Instant::now();
                self.target.set_draft_capture_enabled(true);
                let (t_argmax, t_logits_opt) = self.target.forward_verify_linear(
                    &self.weights,
                    &chain.tokens,
                    anchor_pos,
                    slot_id,
                    Some(block_table),
                    !is_greedy,
                    &self.stream,
                )?;
                let target_ms = t1.elapsed().as_secs_f64() * 1000.0;

                let t2 = Instant::now();
                let (accepted_drafts, bonus_tok): (Vec<u32>, u32) = if is_greedy {
                    let mut acc = Vec::with_capacity(n_draft);
                    let mut bonus = t_argmax[0];
                    for i in 0..n_draft {
                        if t_argmax[i] == chain.tokens[i + 1] {
                            acc.push(chain.tokens[i + 1]);
                            bonus = t_argmax[i + 1];
                        } else {
                            bonus = t_argmax[i];
                            break;
                        }
                    }
                    (acc, bonus)
                } else {
                    let mut logits_mut = t_logits_opt.unwrap();
                    let vr = verify_speculative_tree_rejection_ext(
                        &chain.nodes,
                        &mut logits_mut,
                        self.spec.vocab,
                        sampling,
                        recent_tokens,
                        rng,
                    );
                    let acc: Vec<u32> = vr.accepted_drafts.iter().map(|&(t, _)| t).collect();
                    (acc, vr.bonus_token)
                };

                let mut emitted = Vec::with_capacity(accepted_drafts.len() + 1);
                let mut hit_eog = false;
                for &tok in &accepted_drafts {
                    emitted.push(tok);
                    if self.tokenizer.is_eog(tok) {
                        hit_eog = true;
                        break;
                    }
                }
                if !hit_eog {
                    emitted.push(bonus_tok);
                }
                let draft_n_accepted = if hit_eog {
                    emitted.len()
                } else {
                    accepted_drafts.len()
                };
                let committed_len = emitted.len();

                self.target.commit_verify_prefix(
                    committed_len,
                    &chain.tokens[..committed_len],
                    slot_id,
                    &self.stream,
                )?;
                {
                    let d_weights = self.dflash_weights.as_ref().unwrap();
                    let d_exec = self.dflash.as_mut().unwrap();
                    d_exec.inject_features_gpu_slot(
                        draft_slot,
                        d_weights,
                        self.target.captured_features_ptr(),
                        committed_len,
                        anchor_pos,
                        &self.stream,
                    )?;
                }
                let finish_ms = t2.elapsed().as_secs_f64() * 1000.0;

                return Ok(B1SpecStepResult {
                    emitted_tokens: emitted,
                    draft_n: n_draft,
                    draft_n_accepted,
                    draft_ms,
                    target_ms,
                    finish_ms,
                });
            }

            // Path 2: Native 1-Layer MTP fallback (when no -md draft model was loaded)
            let mtp_ready = draft_slot == 0
                && self.mtp_active()
                && self.mtp_synced_slot == Some(slot_id)
                && self
                    .mtp
                    .as_ref()
                    .map(|m| m.n_past + 1 == anchor_pos)
                    .unwrap_or(false);

            if !mtp_ready || headroom < 2 || page_headroom < 2 {
                let dec = self.step_b1_decode_paged(
                    slot_id,
                    anchor_token,
                    anchor_pos,
                    block_table,
                    sampling,
                    recent_tokens,
                    rng,
                )?;
                return Ok(B1SpecStepResult {
                    emitted_tokens: vec![dec.token],
                    target_ms: dec.target_ms,
                    ..Default::default()
                });
            }

            let k_steps = self
                .cfg
                .mtp_steps
                .min(MAX_MTP_STEPS)
                .min(headroom - 1)
                .min(page_headroom - 1);
            let is_greedy = sampling.is_greedy() && !sampling.has_repeat_penalty();

            let t0 = Instant::now();
            let mtp = self.mtp.as_mut().unwrap();
            let mut draft_recent = recent_tokens.to_vec();
            let draft_out = mtp.draft_chain(
                &self.weights,
                anchor_token,
                k_steps,
                !is_greedy,
                |argmax, logits_opt| {
                    if is_greedy {
                        draft_recent.push(argmax);
                        (argmax, None)
                    } else {
                        let dist = TopPDistribution::from_logits_ext(
                            logits_opt.unwrap(),
                            sampling,
                            &draft_recent,
                        );
                        let tok = dist.sample(rng);
                        draft_recent.push(tok);
                        (tok, Some(dist))
                    }
                },
                &self.stream,
            )?;
            let draft_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let mut verify_toks = Vec::with_capacity(k_steps + 1);
            verify_toks.push(anchor_token);
            verify_toks.extend_from_slice(&draft_out.draft_tokens);
            let (t_argmax, t_logits_opt) = self.target.forward_verify_linear(
                &self.weights,
                &verify_toks,
                anchor_pos,
                slot_id,
                Some(block_table),
                !is_greedy,
                &self.stream,
            )?;
            let target_ms = t1.elapsed().as_secs_f64() * 1000.0;

            let t2 = Instant::now();
            let (accepted_drafts, bonus_tok): (Vec<u32>, u32) = if is_greedy {
                let mut acc = Vec::with_capacity(k_steps);
                let mut bonus = t_argmax[0];
                for i in 0..k_steps {
                    if t_argmax[i] == draft_out.draft_tokens[i] {
                        acc.push(draft_out.draft_tokens[i]);
                        bonus = t_argmax[i + 1];
                    } else {
                        bonus = t_argmax[i];
                        break;
                    }
                }
                (acc, bonus)
            } else {
                let mut tree = Vec::with_capacity(k_steps + 1);
                tree.push(DraftTreeNode {
                    node_idx: 0,
                    parent_idx: None,
                    token_id: anchor_token,
                    depth: 0,
                    draft_prob: 1.0,
                    sibling_dist: Vec::new(),
                    children: if k_steps > 0 { vec![1] } else { Vec::new() },
                });
                for i in 0..k_steps {
                    let dtok = draft_out.draft_tokens[i];
                    let dist = &draft_out.draft_dists[i];
                    let dp = dist
                        .items
                        .iter()
                        .find(|&&(id, _)| id == dtok)
                        .map(|&(_, p)| p)
                        .unwrap_or(0.0);
                    tree.push(DraftTreeNode {
                        node_idx: i + 1,
                        parent_idx: Some(i),
                        token_id: dtok,
                        depth: i + 1,
                        draft_prob: dp,
                        sibling_dist: dist.items.clone(),
                        children: if i + 1 < k_steps {
                            vec![i + 2]
                        } else {
                            Vec::new()
                        },
                    });
                }
                let mut logits_mut = t_logits_opt.unwrap();
                let vr = verify_speculative_tree_rejection_ext(
                    &tree,
                    &mut logits_mut,
                    self.spec.vocab,
                    sampling,
                    recent_tokens,
                    rng,
                );
                let acc: Vec<u32> = vr.accepted_drafts.iter().map(|&(t, _)| t).collect();
                (acc, vr.bonus_token)
            };

            let a = accepted_drafts.len();
            let committed_len = a + 1;
            self.target.commit_verify_prefix(
                committed_len,
                &verify_toks[..committed_len],
                slot_id,
                &self.stream,
            )?;
            let target_hc = self.target.d_res_hc_ptr();
            self.mtp.as_mut().unwrap().commit_after_verify(
                &self.weights,
                target_hc,
                &accepted_drafts,
                &self.stream,
            )?;
            let finish_ms = t2.elapsed().as_secs_f64() * 1000.0;

            let mut emitted = Vec::with_capacity(a + 1);
            emitted.extend_from_slice(&accepted_drafts);
            emitted.push(bonus_tok);

            Ok(B1SpecStepResult {
                emitted_tokens: emitted,
                draft_n: k_steps,
                draft_n_accepted: a,
                draft_ms,
                target_ms,
                finish_ms,
            })
        }
    }

    fn step_b2_speculative_paged(
        &mut self,
        items: &[B2SpecItem<'_>; 2],
        recent_tokens: [&[u32]; 2],
        rngs: [&mut PhiloxRng; 2],
    ) -> Result<B2SpecStepResult, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (items, recent_tokens, rngs);
            return Err("ROCm required".to_string());
        }
        #[cfg(abyss_rocm)]
        {
            let b2_enabled = std::env::var("ABYSS_B2_DFLASH")
                .map(|v| v != "0")
                .unwrap_or(true);
            let both_ready = if b2_enabled && self.dflash2_active() {
                match (&self.dflash_weights, &self.dflash) {
                    (Some(_), Some(de)) => {
                        items[0].draft_slot != items[1].draft_slot
                            && items.iter().all(|it| {
                                let headroom = self.cfg.ctx_size.saturating_sub(it.anchor_pos);
                                let page_headroom = (it.block_table.len() * KV_PAGE_SIZE)
                                    .saturating_sub(it.anchor_pos);
                                it.draft_slot < de.num_slots()
                                    && de.inject_pos_slot(it.draft_slot).max(0) as usize
                                        == it.anchor_pos
                                    && de.valid_len_slot(it.draft_slot) > 0
                                    && headroom >= 2
                                    && page_headroom >= 2
                            })
                    }
                    _ => false,
                }
            } else {
                false
            };

            if !both_ready {
                let dec_items = [
                    BatchedDecodeItem {
                        slot_id: items[0].slot_id,
                        token: items[0].anchor_token,
                        pos: items[0].anchor_pos,
                        block_table: items[0].block_table,
                        sampling: items[0].sampling,
                    },
                    BatchedDecodeItem {
                        slot_id: items[1].slot_id,
                        token: items[1].anchor_token,
                        pos: items[1].anchor_pos,
                        block_table: items[1].block_table,
                        sampling: items[1].sampling,
                    },
                ];
                let mut rng_refs = rngs;
                let out =
                    self.step_batched_decode_paged(&dec_items, &recent_tokens, &mut rng_refs)?;
                return Ok(B2SpecStepResult {
                    seqs: [
                        B1SpecStepResult {
                            emitted_tokens: vec![out.tokens[0]],
                            target_ms: out.target_ms,
                            ..Default::default()
                        },
                        B1SpecStepResult {
                            emitted_tokens: vec![out.tokens[1]],
                            target_ms: out.target_ms,
                            ..Default::default()
                        },
                    ],
                });
            }

            self.mtp_synced_slot = None;

            // 1. Draft both slots sequentially (2-slot SWA pool, M_k <= 4 so L0 + L1 <= 8)
            let t_draft = Instant::now();
            let mut chains: [Qwen4DFlash2LinearChain; 2] = [
                Qwen4DFlash2LinearChain::single_anchor(items[0].anchor_token),
                Qwen4DFlash2LinearChain::single_anchor(items[1].anchor_token),
            ];
            for k in 0..2 {
                let it = &items[k];
                let max_by_bt =
                    (it.block_table.len() * KV_PAGE_SIZE).saturating_sub(it.anchor_pos);
                let max_by_ctx = self.cfg.ctx_size.saturating_sub(it.anchor_pos);
                let round_max = self
                    .cfg
                    .draft_len
                    .clamp(1, 4)
                    .min(it.max_draft_len.max(1))
                    .min(max_by_bt)
                    .min(max_by_ctx)
                    .max(1);
                if round_max > 1 {
                    let d_weights = self.dflash_weights.as_ref().unwrap();
                    let d_exec = self.dflash.as_mut().unwrap();
                    chains[k] = d_exec.draft_linear_chain_slot(
                        it.draft_slot,
                        it.anchor_token,
                        &self.weights,
                        d_weights,
                        round_max,
                        None,
                        DEFAULT_ADAPTIVE_MIN_PROB,
                        &self.stream,
                    )?;
                }
            }
            let draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;

            // 2. ONE shared 40L MoE/GEMM/HC/LM-head verification pass across L0 + L1 <= 8 tokens!
            let t_target = Instant::now();
            let is_greedy = [
                items[0].sampling.is_greedy() && !items[0].sampling.has_repeat_penalty(),
                items[1].sampling.is_greedy() && !items[1].sampling.has_repeat_penalty(),
            ];
            let need_logits = !(is_greedy[0] && is_greedy[1]);
            let (t_argmax, mut t_logits_opt) = self.target.forward_verify_b2_paged(
                &self.weights,
                [items[0].slot_id, items[1].slot_id],
                [&chains[0].tokens, &chains[1].tokens],
                [items[0].anchor_pos, items[1].anchor_pos],
                [items[0].block_table, items[1].block_table],
                true,
                need_logits,
                &self.stream,
            )?;
            let target_ms = t_target.elapsed().as_secs_f64() * 1000.0;

            // 3. Per-sequence greedy or lossless stochastic rejection + pointer-offset state commit
            let t_fin = Instant::now();
            let l0 = chains[0].len();
            let l1 = chains[1].len();
            let row_offsets = [0usize, l0];
            let lens = [l0, l1];
            let vocab = self.spec.vocab;
            let [rng0, rng1] = rngs;
            let rng_muts = [rng0, rng1];

            let mut verified: [(Vec<u32>, u32); 2] = [(Vec::new(), 0), (Vec::new(), 0)];
            for k in 0..2 {
                if is_greedy[k] {
                    let slice = &t_argmax[row_offsets[k]..row_offsets[k] + lens[k]];
                    let n_draft = chains[k].n_drafted();
                    let mut accepted = Vec::with_capacity(n_draft);
                    let mut bonus = slice[0];
                    for d in 0..n_draft {
                        if slice[d] == chains[k].tokens[d + 1] {
                            accepted.push(chains[k].tokens[d + 1]);
                            bonus = slice[d + 1];
                        } else {
                            bonus = slice[d];
                            break;
                        }
                    }
                    verified[k] = (accepted, bonus);
                } else {
                    let logits = t_logits_opt.as_mut().unwrap();
                    let lo = row_offsets[k] * vocab;
                    let hi = (row_offsets[k] + lens[k]) * vocab;
                    let vr = verify_speculative_tree_rejection_ext(
                        &chains[k].nodes,
                        &mut logits[lo..hi],
                        vocab,
                        &items[k].sampling,
                        recent_tokens[k],
                        rng_muts[k],
                    );
                    let accepted: Vec<u32> = vr.accepted_drafts.iter().map(|&(t, _)| t).collect();
                    verified[k] = (accepted, vr.bonus_token);
                }
            }

            let mut seq_results = [B1SpecStepResult::default(), B1SpecStepResult::default()];
            for k in 0..2 {
                let (ref accepted_drafts, bonus_token) = verified[k];
                let mut emitted_tokens = Vec::with_capacity(accepted_drafts.len() + 1);
                let mut hit_eog = false;
                for &tok in accepted_drafts {
                    emitted_tokens.push(tok);
                    if self.tokenizer.is_eog(tok) {
                        hit_eog = true;
                        break;
                    }
                }
                if !hit_eog {
                    emitted_tokens.push(bonus_token);
                }
                let draft_n_accepted = if hit_eog {
                    emitted_tokens.len()
                } else {
                    accepted_drafts.len()
                };
                let committed_len = emitted_tokens.len();

                self.target.commit_verify_prefix_at(
                    committed_len,
                    row_offsets[k],
                    items[k].anchor_pos,
                    &chains[k].tokens[..committed_len],
                    items[k].slot_id,
                    &self.stream,
                )?;
                {
                    let d_weights = self.dflash_weights.as_ref().unwrap();
                    let d_exec = self.dflash.as_mut().unwrap();
                    d_exec.inject_features_gpu_slot(
                        items[k].draft_slot,
                        d_weights,
                        self.target.captured_features_offset_ptr(row_offsets[k]),
                        committed_len,
                        items[k].anchor_pos,
                        &self.stream,
                    )?;
                }

                seq_results[k] = B1SpecStepResult {
                    emitted_tokens,
                    draft_n: chains[k].n_drafted(),
                    draft_n_accepted,
                    draft_ms,
                    target_ms,
                    finish_ms: 0.0,
                };
            }
            let finish_ms = t_fin.elapsed().as_secs_f64() * 1000.0;
            seq_results[0].finish_ms = finish_ms;
            seq_results[1].finish_ms = finish_ms;

            Ok(B2SpecStepResult { seqs: seq_results })
        }
    }

    fn step_b1_decode_paged(
        &mut self,
        slot_id: usize,
        token: u32,
        pos: usize,
        block_table: &[u32],
        sampling: &ExtendedSamplingParams,
        recent_tokens: &[u32],
        rng: &mut PhiloxRng,
    ) -> Result<B1DecodeStepResult, String> {
        if self.mtp_synced_slot == Some(slot_id) {
            self.mtp_synced_slot = None;
        }
        let item = BatchedDecodeItem {
            slot_id,
            token,
            pos,
            block_table,
            sampling: *sampling,
        };
        let rec = [recent_tokens];
        let mut rngs = [rng];
        let out = self.step_batched_decode_paged(&[item], &rec, &mut rngs)?;
        Ok(B1DecodeStepResult {
            token: out.tokens[0],
            target_ms: out.target_ms,
        })
    }

    fn step_batched_decode_paged(
        &mut self,
        items: &[BatchedDecodeItem<'_>],
        recent_tokens: &[&[u32]],
        rngs: &mut [&mut PhiloxRng],
    ) -> Result<BatchedDecodeStepResult, String> {
        #[cfg(not(abyss_rocm))]
        {
            let _ = (items, recent_tokens, rngs);
            return Err("ROCm required".to_string());
        }
        #[cfg(abyss_rocm)]
        {
            let b = items.len();
            if b == 0 {
                return Ok(BatchedDecodeStepResult::default());
            }
            self.mtp_synced_slot = None;

            let tokens: Vec<u32> = items.iter().map(|it| it.token).collect();
            let positions: Vec<usize> = items.iter().map(|it| it.pos).collect();
            let slot_ids: Vec<usize> = items.iter().map(|it| it.slot_id).collect();
            let block_tables: Vec<&[u32]> = items.iter().map(|it| it.block_table).collect();

            let all_pure_greedy = items
                .iter()
                .all(|it| it.sampling.is_greedy() && !it.sampling.has_repeat_penalty());
            let any_repeat_penalty = items.iter().any(|it| it.sampling.has_repeat_penalty());
            let sample_params: Option<Vec<(f32, f32)>> = if all_pure_greedy {
                None
            } else {
                Some(
                    items
                        .iter()
                        .map(|it| gpu_top256_row_params(&it.sampling))
                        .collect(),
                )
            };

            let t0 = Instant::now();
            let step_out = self.target.forward_decode_batched_paged(
                &self.weights,
                &tokens,
                &positions,
                &slot_ids,
                &block_tables,
                sample_params.as_deref(),
                any_repeat_penalty,
                &self.stream,
            )?;
            let target_ms = t0.elapsed().as_secs_f64() * 1000.0;

            if all_pure_greedy {
                return Ok(BatchedDecodeStepResult {
                    tokens: step_out.argmax_ids,
                    target_ms,
                });
            }

            let mut picked = vec![0u32; b];
            let mut overflow_rows: Vec<usize> = Vec::new();
            let mut full_logits = step_out.full_logits;

            for i in 0..b {
                let p = &items[i].sampling;
                if p.is_greedy() && !p.has_repeat_penalty() {
                    picked[i] = step_out.argmax_ids[i];
                    continue;
                }
                if !p.has_repeat_penalty() && !step_out.top256_packed.is_empty() {
                    let row = &step_out.top256_packed
                        [i * QWEN4_SAMPLE_TOP256_ROW_WORDS..(i + 1) * QWEN4_SAMPLE_TOP256_ROW_WORDS];
                    if let Some(tok) = sample_from_gpu_top256_row(row, p, rngs[i]) {
                        picked[i] = tok;
                        continue;
                    }
                }
                overflow_rows.push(i);
            }

            if !overflow_rows.is_empty() {
                if full_logits.is_empty() {
                    full_logits = self.target.download_last_batch_logits(b, &self.stream)?;
                }
                let vocab = self.spec.vocab;
                for i in overflow_rows {
                    let row = &mut full_logits[i * vocab..(i + 1) * vocab];
                    picked[i] = sample_token_from_logits(
                        row,
                        &items[i].sampling,
                        recent_tokens[i],
                        rngs[i],
                    );
                }
            }

            Ok(BatchedDecodeStepResult {
                tokens: picked,
                target_ms,
            })
        }
    }
}

// ============================================================================
// Pure-CPU Unit Tests (run under `ABYSS_FORCE_CPU=1 cargo test` & `--features rocm`)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_engine::target::{Qwen4LogitsSummary, Qwen4ParityCapture, Qwen4TensorStats};

    fn make_test_metadata() -> HashMap<String, GgufValue> {
        let mut m = HashMap::new();
        m.insert("general.architecture".into(), GgufValue::String("qwen4moe".into()));
        m.insert("qwen4moe.embedding_length".into(), GgufValue::U32(2048));
        m.insert("qwen4moe.block_count".into(), GgufValue::U32(4));
        m.insert("qwen4moe.context_length".into(), GgufValue::U32(65536));
        m.insert("qwen4moe.vocab_size".into(), GgufValue::U32(4096));
        m.insert("qwen4moe.attention.layer_norm_rms_epsilon".into(), GgufValue::F32(1e-6));
        m.insert("qwen4moe.hyper_connection.count".into(), GgufValue::U32(4));
        m.insert("qwen4moe.hyper_connection.low_rank".into(), GgufValue::U32(256));
        m.insert("qwen4moe.full_attention_interval".into(), GgufValue::U32(4));
        m.insert(
            "qwen4moe.attention.compress_ratios".into(),
            GgufValue::Array(vec![
                GgufValue::I32(0),
                GgufValue::I32(0),
                GgufValue::I32(0),
                GgufValue::I32(4),
            ]),
        );
        m.insert("qwen4moe.ssm.conv_kernel".into(), GgufValue::U32(4));
        m.insert("qwen4moe.ssm.state_size".into(), GgufValue::U32(128));
        m.insert("qwen4moe.ssm.group_count".into(), GgufValue::U32(16));
        m.insert("qwen4moe.ssm.time_step_rank".into(), GgufValue::U32(32));
        m.insert("qwen4moe.ssm.inner_size".into(), GgufValue::U32(4096));
        m.insert("qwen4moe.ssm.v_head_layout".into(), GgufValue::String("hf_interleaved".into()));
        m.insert("qwen4moe.ssm.output_gate_type".into(), GgufValue::String("sigmoid".into()));
        m.insert("qwen4moe.attention.head_count".into(), GgufValue::U32(16));
        m.insert("qwen4moe.attention.head_count_kv".into(), GgufValue::U32(2));
        m.insert("qwen4moe.attention.key_length".into(), GgufValue::U32(256));
        m.insert("qwen4moe.rope.dimension_count".into(), GgufValue::U32(64));
        m.insert("qwen4moe.rope.freq_base".into(), GgufValue::F32(1e7));
        m.insert("qwen4moe.attention.indexer.head_count".into(), GgufValue::U32(4));
        m.insert("qwen4moe.attention.indexer.head_count_kv".into(), GgufValue::U32(1));
        m.insert("qwen4moe.attention.indexer.key_length".into(), GgufValue::U32(128));
        m.insert("qwen4moe.attention.indexer.top_k".into(), GgufValue::U32(2048));
        m.insert("qwen4moe.expert_count".into(), GgufValue::U32(256));
        m.insert("qwen4moe.expert_used_count".into(), GgufValue::U32(8));
        m.insert("qwen4moe.expert_feed_forward_length".into(), GgufValue::U32(512));
        m.insert("qwen4moe.expert_shared_feed_forward_length".into(), GgufValue::U32(512));
        m.insert("qwen4moe.ple.layers".into(), GgufValue::Array(vec![GgufValue::U32(1)]));
        m.insert("qwen4moe.ple.ngram_size".into(), GgufValue::U32(3));
        m.insert("qwen4moe.ple.heads_per_ngram".into(), GgufValue::U32(8));
        m.insert("qwen4moe.embedding_length_per_layer_input".into(), GgufValue::U32(128));
        m.insert("qwen4moe.ple.conv_kernel".into(), GgufValue::U32(4));
        m.insert("qwen4moe.ple.conv_dilation".into(), GgufValue::U32(3));
        m.insert("qwen4moe.ple.eos_token_id".into(), GgufValue::U32(248044));
        m.insert(
            "qwen4moe.ple.layer_multipliers".into(),
            GgufValue::Array(vec![GgufValue::U64(11), GgufValue::U64(13), GgufValue::U64(17)]),
        );
        m.insert(
            "qwen4moe.ple.head_offsets".into(),
            GgufValue::Array((0..16u64).map(|i| GgufValue::U64(i * 100)).collect()),
        );
        m.insert(
            "qwen4moe.ple.head_vocab_sizes".into(),
            GgufValue::Array((0..16u64).map(|_| GgufValue::U64(100)).collect()),
        );
        m.insert("qwen4moe.mtp.layer_count".into(), GgufValue::U32(1));
        m.insert("qwen4moe.mtp.rope_theta".into(), GgufValue::F32(1e7));
        m
    }

    #[test]
    fn test_qwen4_spec_from_metadata() {
        let meta = make_test_metadata();
        let spec = Qwen4Spec::from_metadata(&meta).expect("Qwen4Spec parse failed");
        assert_eq!(spec.embd, 2048);
        assert_eq!(spec.hc_dim(), 8192);
        assert_eq!(spec.n_deltanet_layers(), 3);
        assert_eq!(spec.n_qsa_layers(), 1);
        assert!(!spec.is_qsa_layer(0));
        assert!(spec.is_qsa_layer(3));
        assert_eq!(spec.dn_conv_dim(), 8192);
        assert_eq!(spec.qsa_q_full_dim(), 8192);
        assert_eq!(spec.qsa_kv_dim(), 512);
        assert_eq!(spec.idx_top_k_blocks(), 512);
        assert_eq!(spec.ple_n_heads(), 16);
        assert_eq!(spec.ple_total_dim(), 2048);
        assert_eq!(spec.ple_conv_hist_len(), 9);
        assert_eq!(spec.mtp_layer_count, 1);
    }

    #[test]
    fn test_qwen4_slot_checkpoint_roundtrip() {
        for dn_state_is_f16 in [true, false] {
            let ckpt = Qwen4SlotCheckpoint {
                n_past: 1234,
                dn_state_is_f16,
                dn_states: if dn_state_is_f16 {
                    vec![1, 2, 3, 4, 5, 6]
                } else {
                    vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
                },
                dn_conv_hist: vec![0.25, -1.5, 3.0],
                ple_conv_hist: vec![7.5, -0.125],
                ple_hist_tokens: [248044, 991],
                qsa_idx_tail: vec![1.0, 2.0, 3.0, 4.0],
            };
            let bytes = serialize_slot_checkpoint(&ckpt);
            let back = deserialize_slot_checkpoint(&bytes).expect("deserialize failed");
            assert_eq!(back.n_past, 1234);
            assert_eq!(back.dn_state_is_f16, dn_state_is_f16);
            assert_eq!(back.dn_states, ckpt.dn_states);
            assert_eq!(back.dn_conv_hist, ckpt.dn_conv_hist);
            assert_eq!(back.ple_conv_hist, ckpt.ple_conv_hist);
            assert_eq!(back.ple_hist_tokens, [248044, 991]);
            assert_eq!(back.qsa_idx_tail, ckpt.qsa_idx_tail);
        }
    }

    #[test]
    fn test_qwen4_parity_capture_json() {
        let logits = vec![-1.0f32, 2.5, 0.25, 4.0, 1.0];
        let summary = Qwen4LogitsSummary::from_logits(&logits);
        assert_eq!(summary.argmax_id, 3);
        assert!((summary.top1_logit - 4.0).abs() < 1e-6);
        assert_eq!(summary.top20_ids[0], 3);
        assert_eq!(summary.top20_ids[1], 1);
        assert!(!summary.has_nan_or_inf);

        let stats = Qwen4TensorStats::from_slice(0, &[1.0, -1.0, 1.0, -1.0]);
        assert!((stats.rms - 1.0).abs() < 1e-6);
        assert!(stats.mean.abs() < 1e-6);

        let cap = Qwen4ParityCapture {
            prompt_len: 16,
            prefill_last_logits: Some(summary),
            per_layer_hidden_norms: vec![stats],
            qsa_indexer_last_token: vec![],
            greedy_token_ids: vec![3, 1],
            mtp_draft_token_ids: vec![2, 4],
        };
        let js = cap.to_json_string();
        assert!(js.contains("\"prefill_last_logits\""));
        assert!(js.contains("\"per_layer_hidden_norms\""));
        assert!(js.contains("\"greedy_token_ids\": [3, 1]"));
        assert!(js.contains("\"draft_token_ids\": [2, 4]"));
    }
}
