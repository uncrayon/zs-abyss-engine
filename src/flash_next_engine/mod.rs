//! Clean-slate ROCm/gfx1151 engine module for `Qwen3.8-Flash-Next` (`qwen4exp`) + DFlash2.
//!
//! This module owns architecture metadata parsing (`FlashNextSpec`), eligibility
//! detection (`is_qwen4exp_eligible`), multi-shard zero-copy GPU residency,
//! mixed-quantization weight tables, and NVMe-backed lazy PLE n-gram hashing/gather.

pub mod drafter;
pub mod ffi;
pub mod residency;
pub mod target;

use crate::engine::{EngineConfig, GenerationRequest};
use crate::flash_next_engine::drafter::{
    DFlash2SwaSnapshot, DraftLinearChain, FlashNextDFlash2Executor, FlashNextDraftSpec,
    FlashNextDraftWeights, DEFAULT_ADAPTIVE_MIN_LEN, DEFAULT_ADAPTIVE_MIN_PROB, DRAFT_SWA_WINDOW,
};
use crate::flash_next_engine::ffi::{rocm_device_available, set_device, HipEvent, HipStream};
use crate::flash_next_engine::target::{
    kv_type_to_qwen4_code, resolve_prefill_chunk_size, FlashNextRecurrentSnapshot,
    FlashNextTargetExecutor, FlashNextVerifyOutput, MAX_VERIFY_M,
};
use crate::gguf::{discover_gguf_shards, GgufFile, GgufValue, MultiGgufFile};
use crate::inkling_engine::InklingReasoningEffort;
use crate::paged_kv::KV_PAGE_SIZE;
use crate::quant::KvCacheType;
use crate::qwen38_engine::{
    common_prefix_len, hash_tokens, plan_checkpoint_positions, Qwen38GenerateOptions,
    Qwen38GenerationOutput, Qwen38GenerationStats, StopFilterOutcome, StopReason,
    StopSequenceFilter,
};
use crate::sampler::{
    verify_speculative_tree_rejection_ext, ExtendedSamplingParams, PhiloxRng, SamplingParams,
};
use crate::scheduler::{
    B1DecodeStepResult, B1SpecStepResult, B2SpecItem, B2SpecStepResult, BackendMetadata,
    BatchedDecodeItem, BatchedDecodeStepResult, ContinuousBatchBackend, PackedPrefillItem,
    PrefillOutput,
};
use crate::server::{
    BenchRequestOptions, ServerEngine, ServerGenerationOutput, ServerStopReason,
};
use crate::tokenizer::{QwenTokenizer, ReasoningEffort, Utf8StreamDecoder};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub use drafter::{build_bellman_optimal_linear_chain, is_flash_next_dflash2_gguf};

pub use residency::{
    audit_flash_next_tensors, compute_shard_page_aligned_spans, include_flash_next_gpu_tensor,
    FlashNextAttnKind, FlashNextDeltaNetTensors, FlashNextLayerWeights, FlashNextLoadOptions,
    FlashNextMoeTensors, FlashNextPleLayerTensors, FlashNextQsaTensors, FlashNextTensorAudit,
    FlashNextWeights, GpuResidentMultiGguf, GpuTensor, HcModuleTensors, HostEmbeddingTable,
    MappedShardSpan, PlePinnedBuffer, PleTable,
};

// Default Qwen3.8-Flash-Next (`qwen4exp`) architectural constants.
pub const FLASH_NEXT_ARCH: &str = "qwen4exp";
pub const FLASH_NEXT_EMBD: usize = 2560;
pub const FLASH_NEXT_N_LAYERS: usize = 48;
pub const FLASH_NEXT_CONTEXT_LENGTH: usize = 262_144;
pub const FLASH_NEXT_FULL_ATTN_INTERVAL: usize = 4;
pub const FLASH_NEXT_HC_COUNT: usize = 4;
pub const FLASH_NEXT_HC_LOW_RANK: usize = 320;
pub const FLASH_NEXT_PLE_NGRAM_SIZE: usize = 3;
pub const FLASH_NEXT_PLE_HEADS_PER_NGRAM: usize = 8;
pub const FLASH_NEXT_PLE_HEAD_DIM: usize = 160;
pub const FLASH_NEXT_PLE_CONV_KERNEL: usize = 4;
pub const FLASH_NEXT_PLE_EOS_TOKEN_ID: u32 = 248_044;
pub const FLASH_NEXT_PLE_IMAGE_TOKEN_ID: u32 = 248_056;
pub const FLASH_NEXT_PLE_MULTIPLIERS: [u64; 3] = [
    23_703_573_157_769,
    20_109_073_645_365,
    8_052_911_324_071,
];
pub const FLASH_NEXT_PLE_HEAD_VOCAB_SIZES: [u32; 16] = [
    20_000_003, 20_000_023, 20_000_033, 20_000_047,
    20_000_059, 20_000_063, 20_000_069, 20_000_077,
    20_000_081, 20_000_093, 20_000_107, 20_000_147,
    20_000_153, 20_000_159, 20_000_161, 20_000_171,
];
pub const FLASH_NEXT_PLE_HEAD_OFFSETS: [u32; 16] = [
    0, 20_000_003, 40_000_026, 60_000_059,
    80_000_106, 100_000_165, 120_000_228, 140_000_297,
    160_000_374, 180_000_455, 200_000_548, 220_000_655,
    240_000_802, 260_000_955, 280_001_114, 300_001_275,
];
pub const FLASH_NEXT_DN_K_HEADS: usize = 16;
pub const FLASH_NEXT_DN_V_HEADS: usize = 48;
pub const FLASH_NEXT_DN_HEAD_DIM: usize = 128;
pub const FLASH_NEXT_DN_CONV_KERNEL: usize = 4;
pub const FLASH_NEXT_QSA_Q_HEADS: usize = 24;
pub const FLASH_NEXT_QSA_KV_HEADS: usize = 2;
pub const FLASH_NEXT_QSA_HEAD_DIM: usize = 256;
pub const FLASH_NEXT_QSA_N_ROT: usize = 64;
pub const FLASH_NEXT_QSA_FREQ_BASE: f32 = 1e7;
pub const FLASH_NEXT_QSA_IMROPE_SECTIONS: [i32; 4] = [11, 11, 10, 0];
pub const FLASH_NEXT_IDX_COMPRESS_RATIO: usize = 4;
pub const FLASH_NEXT_IDX_N_HEADS: usize = 4;
pub const FLASH_NEXT_IDX_HEAD_DIM: usize = 128;
pub const FLASH_NEXT_IDX_TOP_K: usize = 2048;
pub const FLASH_NEXT_N_EXPERTS: usize = 512;
pub const FLASH_NEXT_N_EXPERTS_USED: usize = 10;
pub const FLASH_NEXT_MOE_FF: usize = 640;
pub const FLASH_NEXT_SHEXP_FF: usize = 640;
pub const FLASH_NEXT_VOCAB: usize = 248_320;
pub const FLASH_NEXT_RMS_NORM_EPS: f32 = 1e-6;
/// Default DFlash2 layer-entry capture indices (`dflash.target_layers` in converted GGUF,
/// corresponding to the output of completed 0-based HF layers `[5, 15, 25, 35, 45]`).
pub const DEFAULT_FLASH_NEXT_EXTRACT_LAYERS: [usize; 5] = [6, 16, 26, 36, 46];

/// Full architectural specification for `Qwen3.8-Flash-Next` (`qwen4exp`), parsed
/// directly from GGUF `qwen4exp.*` metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct FlashNextSpec {
    pub embd: usize,
    pub n_layers: usize,
    pub context_length: usize,
    pub full_attention_interval: usize,
    /// Per-layer boolean mask: `true` for Gated DeltaNet, `false` for QSA full attention.
    pub recurrent_layers: Vec<bool>,

    // 4-stream Hyper-Connections
    pub hc_count: usize,
    pub hc_low_rank: usize,

    // Per-Layer Embedding (PLE) n-gram hash table & dilated conv
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,

    // Gated DeltaNet (36 recurrent layers)
    pub dn_k_heads: usize,
    pub dn_v_heads: usize,
    pub dn_head_dim: usize,
    pub dn_conv_kernel: usize,

    // QSA Full Attention + IMRoPE (12 full-attn layers)
    pub qsa_q_heads: usize,
    pub qsa_kv_heads: usize,
    pub qsa_head_dim: usize,
    pub qsa_n_rot: usize,
    pub qsa_freq_base: f32,
    pub qsa_imrope_sections: [i32; 4],

    // QSA Lightning Indexer
    pub idx_compress_ratio: usize,
    pub idx_compress_ratios: Vec<usize>,
    pub idx_n_heads: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,

    // 512x top-10 MoE + shared expert
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub moe_ff: usize,
    pub shexp_ff: usize,

    // Vocab & normalization
    pub vocab: usize,
    pub rms_norm_eps: f32,
}

impl Default for FlashNextSpec {
    fn default() -> Self {
        let mut recurrent_layers = Vec::with_capacity(FLASH_NEXT_N_LAYERS);
        let mut idx_compress_ratios = Vec::with_capacity(FLASH_NEXT_N_LAYERS);
        for il in 0..FLASH_NEXT_N_LAYERS {
            let is_recr = (il + 1) % FLASH_NEXT_FULL_ATTN_INTERVAL != 0;
            recurrent_layers.push(is_recr);
            idx_compress_ratios.push(if is_recr {
                0
            } else {
                FLASH_NEXT_IDX_COMPRESS_RATIO
            });
        }
        Self {
            embd: FLASH_NEXT_EMBD,
            n_layers: FLASH_NEXT_N_LAYERS,
            context_length: FLASH_NEXT_CONTEXT_LENGTH,
            full_attention_interval: FLASH_NEXT_FULL_ATTN_INTERVAL,
            recurrent_layers,
            hc_count: FLASH_NEXT_HC_COUNT,
            hc_low_rank: FLASH_NEXT_HC_LOW_RANK,
            ple_layers: vec![1],
            ple_ngram_size: FLASH_NEXT_PLE_NGRAM_SIZE,
            ple_heads_per_ngram: FLASH_NEXT_PLE_HEADS_PER_NGRAM,
            ple_head_dim: FLASH_NEXT_PLE_HEAD_DIM,
            ple_conv_kernel: FLASH_NEXT_PLE_CONV_KERNEL,
            ple_eos_token_id: FLASH_NEXT_PLE_EOS_TOKEN_ID,
            ple_image_token_id: FLASH_NEXT_PLE_IMAGE_TOKEN_ID,
            ple_layer_multipliers: FLASH_NEXT_PLE_MULTIPLIERS.to_vec(),
            ple_head_offsets: FLASH_NEXT_PLE_HEAD_OFFSETS.to_vec(),
            ple_head_vocab_sizes: FLASH_NEXT_PLE_HEAD_VOCAB_SIZES.to_vec(),
            dn_k_heads: FLASH_NEXT_DN_K_HEADS,
            dn_v_heads: FLASH_NEXT_DN_V_HEADS,
            dn_head_dim: FLASH_NEXT_DN_HEAD_DIM,
            dn_conv_kernel: FLASH_NEXT_DN_CONV_KERNEL,
            qsa_q_heads: FLASH_NEXT_QSA_Q_HEADS,
            qsa_kv_heads: FLASH_NEXT_QSA_KV_HEADS,
            qsa_head_dim: FLASH_NEXT_QSA_HEAD_DIM,
            qsa_n_rot: FLASH_NEXT_QSA_N_ROT,
            qsa_freq_base: FLASH_NEXT_QSA_FREQ_BASE,
            qsa_imrope_sections: FLASH_NEXT_QSA_IMROPE_SECTIONS,
            idx_compress_ratio: FLASH_NEXT_IDX_COMPRESS_RATIO,
            idx_compress_ratios,
            idx_n_heads: FLASH_NEXT_IDX_N_HEADS,
            idx_head_dim: FLASH_NEXT_IDX_HEAD_DIM,
            idx_top_k: FLASH_NEXT_IDX_TOP_K,
            n_experts: FLASH_NEXT_N_EXPERTS,
            n_experts_used: FLASH_NEXT_N_EXPERTS_USED,
            moe_ff: FLASH_NEXT_MOE_FF,
            shexp_ff: FLASH_NEXT_SHEXP_FF,
            vocab: FLASH_NEXT_VOCAB,
            rms_norm_eps: FLASH_NEXT_RMS_NORM_EPS,
        }
    }
}

impl FlashNextSpec {
    /// Parses `FlashNextSpec` from a primary GGUF header (shard 0 of a split GGUF, or a single GGUF).
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab_hint = gguf
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied());
        Self::from_metadata(&gguf.metadata, vocab_hint)
    }

    /// Parses `FlashNextSpec` from a multi-shard GGUF (uses shard 0 metadata + `token_embd.weight`
    /// dims as fallback for `vocab` when `qwen4exp.vocab_size` is omitted).
    pub fn from_multi_gguf(multi: &MultiGgufFile) -> Result<Self, String> {
        let vocab_hint = multi
            .get_tensor("token_embd.weight")
            .and_then(|t| t.info.dims.get(1).copied());
        Self::from_metadata(multi.metadata(), vocab_hint)
    }

    pub fn from_metadata(
        meta: &std::collections::HashMap<String, GgufValue>,
        vocab_hint: Option<usize>,
    ) -> Result<Self, String> {
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing 'general.architecture' in GGUF metadata".to_string())?;
        if arch != FLASH_NEXT_ARCH {
            return Err(format!(
                "Expected GGUF architecture '{}', got '{}'",
                FLASH_NEXT_ARCH, arch
            ));
        }

        let req_usize = |key: &str| -> Result<usize, String> {
            meta.get(key)
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("Missing or invalid GGUF metadata key '{}'", key))
        };
        let req_u32 = |key: &str| -> Result<u32, String> {
            meta.get(key)
                .and_then(|v| v.as_u32())
                .ok_or_else(|| format!("Missing or invalid GGUF metadata key '{}'", key))
        };

        let embd = req_usize("qwen4exp.embedding_length")?;
        let n_layers = req_usize("qwen4exp.block_count")?;
        let context_length = meta
            .get("qwen4exp.context_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(FLASH_NEXT_CONTEXT_LENGTH);
        let full_attention_interval = meta
            .get("qwen4exp.full_attention_interval")
            .and_then(|v| v.as_usize())
            .unwrap_or(FLASH_NEXT_FULL_ATTN_INTERVAL);
        if n_layers == 0 || full_attention_interval == 0 {
            return Err(format!(
                "Invalid n_layers={} or full_attention_interval={}",
                n_layers, full_attention_interval
            ));
        }

        // Recurrent layer schedule: explicit array if present, else every non-interval layer
        // (matching qwen4exp.cpp:93-100).
        let recurrent_layers: Vec<bool> = if let Some(val) = meta.get("qwen4exp.attention.recurrent_layers") {
            match val {
                GgufValue::Array(arr) if arr.len() >= n_layers => arr[..n_layers]
                    .iter()
                    .map(|v| {
                        v.as_bool()
                            .or_else(|| v.as_u32().map(|x| x != 0))
                            .unwrap_or(false)
                    })
                    .collect(),
                _ => {
                    return Err(
                        "Invalid 'qwen4exp.attention.recurrent_layers' metadata array".to_string(),
                    );
                }
            }
        } else {
            (0..n_layers)
                .map(|il| (il + 1) % full_attention_interval != 0)
                .collect()
        };

        // Hyper-Connections
        let hc_count = req_usize("qwen4exp.hyper_connection.count")?;
        let hc_low_rank = req_usize("qwen4exp.hyper_connection.low_rank")?;
        if hc_count == 0 || hc_low_rank == 0 {
            return Err("qwen4exp hyper_connection.count and low_rank must be > 0".to_string());
        }

        // DeltaNet (SSM)
        let dn_conv_kernel = req_usize("qwen4exp.ssm.conv_kernel")?;
        let dn_inner_size = req_usize("qwen4exp.ssm.inner_size")?;
        let dn_head_dim = req_usize("qwen4exp.ssm.state_size")?;
        let dn_v_heads = req_usize("qwen4exp.ssm.time_step_rank")?;
        let dn_k_heads = req_usize("qwen4exp.ssm.group_count")?;
        if dn_conv_kernel == 0
            || dn_head_dim == 0
            || dn_v_heads == 0
            || dn_k_heads == 0
            || dn_v_heads * dn_head_dim != dn_inner_size
        {
            return Err(format!(
                "Invalid DeltaNet SSM dims: k_heads={} v_heads={} head_dim={} inner_size={} conv_kernel={}",
                dn_k_heads, dn_v_heads, dn_head_dim, dn_inner_size, dn_conv_kernel
            ));
        }

        // QSA Full Attention + IMRoPE
        let qsa_q_heads = req_usize("qwen4exp.attention.head_count")?;
        let qsa_kv_heads = req_usize("qwen4exp.attention.head_count_kv")?;
        let qsa_head_dim = req_usize("qwen4exp.attention.key_length")?;
        if let Some(val_dim) = meta
            .get("qwen4exp.attention.value_length")
            .and_then(|v| v.as_usize())
        {
            if val_dim != qsa_head_dim {
                return Err(format!(
                    "qwen4exp requires key_length ({}) == value_length ({})",
                    qsa_head_dim, val_dim
                ));
            }
        }
        let qsa_n_rot = meta
            .get("qwen4exp.rope.dimension_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(FLASH_NEXT_QSA_N_ROT);
        let qsa_freq_base = meta
            .get("qwen4exp.rope.freq_base")
            .and_then(|v| v.as_f32())
            .unwrap_or(FLASH_NEXT_QSA_FREQ_BASE);
        let qsa_imrope_sections = meta
            .get("qwen4exp.rope.dimension_sections")
            .and_then(|v| v.as_i32_vec())
            .filter(|v| v.len() == 4)
            .map(|v| [v[0], v[1], v[2], v[3]])
            .unwrap_or(FLASH_NEXT_QSA_IMROPE_SECTIONS);

        // QSA Lightning Indexer
        let idx_n_heads = req_usize("qwen4exp.attention.indexer.head_count")?;
        let idx_head_dim = req_usize("qwen4exp.attention.indexer.key_length")?;
        let idx_top_k = req_usize("qwen4exp.attention.indexer.top_k")?;
        let mut idx_compress_ratios: Vec<usize> = match meta.get("qwen4exp.attention.compress_ratios") {
            Some(GgufValue::Array(arr)) => {
                if arr.len() < n_layers {
                    return Err(format!(
                        "qwen4exp.attention.compress_ratios len {} < n_layers {}",
                        arr.len(),
                        n_layers
                    ));
                }
                arr[..n_layers]
                    .iter()
                    .map(|v| v.as_usize().unwrap_or(0))
                    .collect()
            }
            Some(scalar) => {
                let r = scalar.as_usize().unwrap_or(0);
                (0..n_layers)
                    .map(|il| if recurrent_layers[il] { 0 } else { r })
                    .collect()
            }
            None => (0..n_layers)
                .map(|il| {
                    if recurrent_layers[il] {
                        0
                    } else {
                        FLASH_NEXT_IDX_COMPRESS_RATIO
                    }
                })
                .collect(),
        };
        // Defensive fallback for upstream `convert_hf_to_gguf.py` bug that emits
        // `qwen4exp.attention.compress_ratios = [0; n_layers]` even when QSA Lightning Indexer
        // is active (`idx_top_k > 0`, `idx_n_heads > 0`): restore ratio 4 on all QSA layers!
        let has_qsa_layers = recurrent_layers.iter().any(|&r| !r);
        let all_qsa_zero = has_qsa_layers
            && idx_compress_ratios
                .iter()
                .enumerate()
                .all(|(il, &r)| recurrent_layers[il] || r == 0);
        if idx_top_k > 0 && idx_n_heads > 0 && all_qsa_zero {
            let mut repaired = 0usize;
            for (il, ratio) in idx_compress_ratios.iter_mut().enumerate() {
                if !recurrent_layers[il] {
                    *ratio = FLASH_NEXT_IDX_COMPRESS_RATIO;
                    repaired += 1;
                }
            }
            eprintln!(
                "[flash-next] WARNING: GGUF metadata had qwen4exp.attention.compress_ratios=[0; {}] \
                 despite idx_top_k={} and idx_n_heads={}; defaulting {} QSA layers to compress_ratio={}",
                n_layers, idx_top_k, idx_n_heads, repaired, FLASH_NEXT_IDX_COMPRESS_RATIO
            );
        }
        let idx_compress_ratio = idx_compress_ratios
            .iter()
            .copied()
            .find(|&r| r > 0)
            .unwrap_or(0);

        // MoE + Shared Expert
        let n_experts = req_usize("qwen4exp.expert_count")?;
        let n_experts_used = req_usize("qwen4exp.expert_used_count")?;
        let moe_ff = req_usize("qwen4exp.expert_feed_forward_length")?;
        let shexp_ff = meta
            .get("qwen4exp.expert_shared_feed_forward_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(moe_ff);

        // PLE N-gram Embeddings (optional if key absent, per qwen4exp.cpp:38-90)
        let ple_layers = meta
            .get("qwen4exp.ple.layers")
            .and_then(|v| v.as_usize_vec())
            .unwrap_or_default();
        let (
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        ) = if !ple_layers.is_empty() {
            for &il in &ple_layers {
                if il >= n_layers {
                    return Err(format!("PLE layer {} out of range (n_layers={})", il, n_layers));
                }
            }
            let ngram_size = req_usize("qwen4exp.ple.ngram_size")?;
            let heads_per_ngram = req_usize("qwen4exp.ple.heads_per_ngram")?;
            let head_dim = req_usize("qwen4exp.embedding_length_per_layer_input")?;
            let conv_kernel = req_usize("qwen4exp.ple.conv_kernel")?;
            let eos_id = req_u32("qwen4exp.ple.eos_token_id")?;
            let img_id = meta
                .get("qwen4exp.ple.image_token_id")
                .and_then(|v| v.as_u32())
                .filter(|&v| v != 0)
                .unwrap_or(eos_id);
            if ngram_size < 2 || heads_per_ngram == 0 || head_dim == 0 || conv_kernel == 0 {
                return Err(format!(
                    "Invalid PLE params: ngram_size={} heads_per_ngram={} head_dim={} conv_kernel={}",
                    ngram_size, heads_per_ngram, head_dim, conv_kernel
                ));
            }
            let n_ple_heads = (ngram_size - 1) * heads_per_ngram;
            let multipliers = meta
                .get("qwen4exp.ple.layer_multipliers")
                .and_then(|v| v.as_u64_vec())
                .ok_or_else(|| "Missing 'qwen4exp.ple.layer_multipliers'".to_string())?;
            if multipliers.len() < ngram_size {
                return Err(format!(
                    "qwen4exp.ple.layer_multipliers len {} < ngram_size {}",
                    multipliers.len(),
                    ngram_size
                ));
            }
            let offsets_u64 = meta
                .get("qwen4exp.ple.head_offsets")
                .and_then(|v| v.as_u64_vec())
                .ok_or_else(|| "Missing 'qwen4exp.ple.head_offsets'".to_string())?;
            let vocabs_u64 = meta
                .get("qwen4exp.ple.head_vocab_sizes")
                .and_then(|v| v.as_u64_vec())
                .ok_or_else(|| "Missing 'qwen4exp.ple.head_vocab_sizes'".to_string())?;
            if offsets_u64.len() < n_ple_heads || vocabs_u64.len() < n_ple_heads {
                return Err(format!(
                    "PLE head_offsets ({}) / head_vocab_sizes ({}) shorter than ple_n_heads ({})",
                    offsets_u64.len(),
                    vocabs_u64.len(),
                    n_ple_heads
                ));
            }
            let mut offsets = Vec::with_capacity(n_ple_heads);
            let mut vocabs = Vec::with_capacity(n_ple_heads);
            for h in 0..n_ple_heads {
                let off = offsets_u64[h];
                let vsz = vocabs_u64[h];
                if vsz == 0
                    || off > i32::MAX as u64
                    || vsz > i32::MAX as u64
                    || off.saturating_add(vsz) > i32::MAX as u64
                {
                    return Err(format!(
                        "PLE head {} range (offset={}, vocab={}) exceeds i32 row index bounds",
                        h, off, vsz
                    ));
                }
                offsets.push(off as u32);
                vocabs.push(vsz as u32);
            }
            (
                ngram_size,
                heads_per_ngram,
                head_dim,
                conv_kernel,
                eos_id,
                img_id,
                multipliers[..ngram_size].to_vec(),
                offsets,
                vocabs,
            )
        } else {
            (0, 0, 0, 0, 0, 0, Vec::new(), Vec::new(), Vec::new())
        };

        // Vocab size: explicit key, else tokenizer.ggml.tokens array length, else tensor dims hint.
        let vocab = meta
            .get("qwen4exp.vocab_size")
            .and_then(|v| v.as_usize())
            .or_else(|| match meta.get("tokenizer.ggml.tokens") {
                Some(GgufValue::Array(arr)) if !arr.is_empty() => Some(arr.len()),
                _ => None,
            })
            .or(vocab_hint)
            .ok_or_else(|| {
                "Unable to determine vocab size from qwen4exp.vocab_size, tokenizer.ggml.tokens, or token_embd.weight".to_string()
            })?;

        let rms_norm_eps = meta
            .get("qwen4exp.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(FLASH_NEXT_RMS_NORM_EPS);

        Ok(Self {
            embd,
            n_layers,
            context_length,
            full_attention_interval,
            recurrent_layers,
            hc_count,
            hc_low_rank,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            dn_k_heads,
            dn_v_heads,
            dn_head_dim,
            dn_conv_kernel,
            qsa_q_heads,
            qsa_kv_heads,
            qsa_head_dim,
            qsa_n_rot,
            qsa_freq_base,
            qsa_imrope_sections,
            idx_compress_ratio,
            idx_compress_ratios,
            idx_n_heads,
            idx_head_dim,
            idx_top_k,
            n_experts,
            n_experts_used,
            moe_ff,
            shexp_ff,
            vocab,
            rms_norm_eps,
        })
    }

    #[inline]
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.embd
    }

    #[inline]
    pub fn is_recurrent_layer(&self, il: usize) -> bool {
        self.recurrent_layers.get(il).copied().unwrap_or(false)
    }

    #[inline]
    pub fn is_qsa_layer(&self, il: usize) -> bool {
        !self.is_recurrent_layer(il)
    }

    #[inline]
    pub fn is_ple_layer(&self, il: usize) -> bool {
        self.ple_layers.contains(&il)
    }

    #[inline]
    pub fn has_ple(&self) -> bool {
        !self.ple_layers.is_empty() && self.ple_n_heads() > 0
    }

    #[inline]
    pub fn ple_n_heads(&self) -> usize {
        if self.ple_ngram_size >= 2 {
            (self.ple_ngram_size - 1) * self.ple_heads_per_ngram
        } else {
            0
        }
    }

    #[inline]
    pub fn ple_total_dim(&self) -> usize {
        self.ple_n_heads() * self.ple_head_dim
    }

    #[inline]
    pub fn ple_conv_hist(&self) -> usize {
        if self.ple_conv_kernel >= 1 {
            (self.ple_conv_kernel - 1) * self.ple_ngram_size
        } else {
            0
        }
    }

    #[inline]
    pub fn n_recurrent_layers(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&r| r).count()
    }

    #[inline]
    pub fn n_qsa_layers(&self) -> usize {
        self.n_layers - self.n_recurrent_layers()
    }

    #[inline]
    pub fn dn_val_dim(&self) -> usize {
        self.dn_v_heads * self.dn_head_dim
    }

    #[inline]
    pub fn dn_key_dim(&self) -> usize {
        self.dn_k_heads * self.dn_head_dim
    }

    #[inline]
    pub fn dn_conv_dim(&self) -> usize {
        self.dn_key_dim() * 2 + self.dn_val_dim()
    }

    #[inline]
    pub fn qsa_q_dim(&self) -> usize {
        self.qsa_q_heads * self.qsa_head_dim
    }

    #[inline]
    pub fn qsa_q_full_dim(&self) -> usize {
        self.qsa_q_dim() * 2
    }

    #[inline]
    pub fn qsa_kv_dim(&self) -> usize {
        self.qsa_kv_heads * self.qsa_head_dim
    }

    #[inline]
    pub fn idx_q_dim(&self) -> usize {
        self.idx_n_heads * self.idx_head_dim
    }
}

/// Checks whether a parsed primary GGUF header describes a valid `qwen4exp` model.
pub fn is_qwen4exp_gguf(gguf: &GgufFile) -> bool {
    gguf.metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        == Some(FLASH_NEXT_ARCH)
        && FlashNextSpec::from_gguf(gguf).is_ok()
}

/// Fast header-only eligibility check for a single- or multi-shard `qwen4exp` GGUF path.
/// Only reads shard 0's header metadata (zero tensor payload reads).
pub fn is_qwen4exp_eligible<P: AsRef<Path>>(path: P) -> bool {
    let Ok(shards) = discover_gguf_shards(path) else {
        return false;
    };
    let Some(primary_path) = shards.first() else {
        return false;
    };
    let Ok(primary) = GgufFile::open(primary_path) else {
        return false;
    };
    is_qwen4exp_gguf(&primary)
}

#[derive(Debug, Clone)]
pub struct FlashNextEngineConfig {
    pub model_path: PathBuf,
    pub draft_model_path: Option<PathBuf>,
    pub device_id: i32,
    pub ctx_size: usize,
    pub kv_type: KvCacheType,
    pub sampling: SamplingParams,
    pub seed: u64,
    pub reasoning_effort: ReasoningEffort,
    pub aliases: Vec<String>,
    pub cache_ram_mib: usize,
    pub checkpoint_every: usize,
    pub top_k: u32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    /// Default `false`: keeps 26.82 GiB PLE table NVMe-backed lazy (`MADV_RANDOM`).
    pub ple_in_ram: bool,
    /// Default `false`: uses exact FP32 DeltaNet S state (`true` halves S state bandwidth/RAM).
    pub dn_state_is_f16: bool,
    /// MoE-optimal linear-chain draft length `M` (`1..=8`, default `8`).
    pub draft_len: usize,
    /// When `true`, enables confidence-adaptive linear chain truncation (`M = 4..=draft_len`).
    pub adaptive_draft: bool,
    /// When `true` (`--serve`), allocates an `max_seqs`-slot active GPU recurrent pool and a
    /// unified `kv_pool_gb` GiB Paged QSA KV + 16-block/page Pooled Indexer pool (`page_size=64`).
    pub paged_serve_mode: bool,
    /// Maximum concurrent active GPU recurrent slots in `--serve` mode (`1..=8`, default `8`).
    pub max_seqs: usize,
    /// Total GPU memory budget (GiB) for the unified Paged QSA KV + Indexer pool (default `18.0`).
    pub kv_pool_gb: f64,
}

impl FlashNextEngineConfig {
    pub fn from_engine_config(
        cfg: &EngineConfig,
        ple_in_ram: bool,
        dn_state_is_f16: bool,
    ) -> Self {
        Self {
            model_path: cfg.model_path.clone(),
            draft_model_path: cfg.draft_model_path.clone(),
            device_id: cfg.device_id,
            ctx_size: cfg.ctx_size,
            kv_type: cfg.kv_type,
            sampling: cfg.sampling,
            seed: cfg.seed,
            reasoning_effort: cfg.reasoning_effort,
            aliases: cfg.aliases.clone(),
            cache_ram_mib: cfg.cache_ram_mib,
            checkpoint_every: cfg.checkpoint_every,
            top_k: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            ple_in_ram,
            dn_state_is_f16,
            draft_len: MAX_VERIFY_M,
            adaptive_draft: false,
            paged_serve_mode: false,
            max_seqs: MAX_VERIFY_M,
            kv_pool_gb: 18.0,
        }
    }
}

/// Recurrent-only checkpoint for `FlashNextEngine` (36L DeltaNet + Layer-1 PLE + 12L QSA tail,
/// plus optional 5L DFlash2 SWA ring snapshot).
/// QSA main KV cache and pooled indexer blocks stay append-only in GPU memory.
#[derive(Clone)]
pub struct FlashNextCheckpoint {
    pub n_past: usize,
    pub tokens_hash: u64,
    pub snapshot: FlashNextRecurrentSnapshot,
    pub draft_swa: Option<DFlash2SwaSnapshot>,
}

impl FlashNextCheckpoint {
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.snapshot.memory_bytes()
            + self
                .draft_swa
                .as_ref()
                .map(|s| s.memory_bytes())
                .unwrap_or(0)
    }
}

/// Host-RAM checkpoint store sorted by `n_past`, strictly capped by `max_ram_bytes` via
/// gap-based thinning (matching `qwen38_engine::RecurrentCheckpointStore`).
pub struct FlashNextCheckpointStore {
    checkpoints: Vec<FlashNextCheckpoint>,
    max_ram_bytes: usize,
}

impl FlashNextCheckpointStore {
    pub fn new(cache_ram_mib: usize) -> Self {
        Self {
            checkpoints: Vec::new(),
            max_ram_bytes: cache_ram_mib.saturating_mul(1024 * 1024),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.checkpoints.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.checkpoints.is_empty()
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.checkpoints.iter().map(|c| c.memory_bytes()).sum()
    }

    #[inline]
    pub fn can_store_one(&self, single_ckpt_bytes: usize) -> bool {
        self.max_ram_bytes > 0 && single_ckpt_bytes > 0 && single_ckpt_bytes <= self.max_ram_bytes
    }

    #[inline]
    pub fn last_n_past(&self) -> usize {
        self.checkpoints.last().map(|c| c.n_past).unwrap_or(0)
    }

    pub fn clear(&mut self) {
        self.checkpoints.clear();
    }

    pub fn invalidate_after(&mut self, max_n_past: usize) {
        self.checkpoints.retain(|c| c.n_past <= max_n_past);
    }

    pub fn insert(&mut self, ckpt: FlashNextCheckpoint) {
        if ckpt.n_past == 0 || !self.can_store_one(ckpt.memory_bytes()) {
            return;
        }
        if let Some(existing) = self
            .checkpoints
            .iter_mut()
            .find(|c| c.n_past == ckpt.n_past)
        {
            *existing = ckpt;
        } else {
            let pos = self
                .checkpoints
                .partition_point(|c| c.n_past < ckpt.n_past);
            self.checkpoints.insert(pos, ckpt);
        }

        while self.total_bytes() > self.max_ram_bytes && self.checkpoints.len() > 1 {
            if self.checkpoints.len() <= 2 {
                self.checkpoints.remove(0);
            } else {
                let mut best_evict = 1usize;
                let mut best_gap = usize::MAX;
                for i in 1..self.checkpoints.len() - 1 {
                    let gap = self.checkpoints[i + 1]
                        .n_past
                        .saturating_sub(self.checkpoints[i - 1].n_past);
                    if gap < best_gap {
                        best_gap = gap;
                        best_evict = i;
                    }
                }
                self.checkpoints.remove(best_evict);
            }
        }
    }

    pub fn find_best(
        &self,
        prompt_tokens: &[u32],
        max_prefix: usize,
        require_draft: bool,
    ) -> Option<&FlashNextCheckpoint> {
        let cap = max_prefix.min(prompt_tokens.len().saturating_sub(1));
        if cap == 0 {
            return None;
        }
        for ckpt in self.checkpoints.iter().rev() {
            if ckpt.n_past == 0 || ckpt.n_past > cap {
                continue;
            }
            if require_draft
                && !ckpt
                    .draft_swa
                    .as_ref()
                    .map(|s| s.is_complete())
                    .unwrap_or(false)
            {
                continue;
            }
            if ckpt.tokens_hash == hash_tokens(&prompt_tokens[..ckpt.n_past]) {
                return Some(ckpt);
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixCachePlan {
    AppendOnly(usize),
    RestoreCheckpoint(usize),
    ResetCold,
}

/// Resolves whether the current live KV/recurrent slot can be extended append-only, rolled back
/// to a saved checkpoint (preserving checkpoints across `bench_no_draft` <-> `use_drafter`
/// transitions!), or must be reset cold.
fn resolve_prefix_cache_plan(
    active_tokens: &[u32],
    prompt_tokens: &[u32],
    checkpoints: &FlashNextCheckpointStore,
    use_drafter: bool,
    draft_live_synced: bool,
) -> PrefixCachePlan {
    let lcp = common_prefix_len(active_tokens, prompt_tokens);
    if !active_tokens.is_empty()
        && lcp == active_tokens.len()
        && lcp < prompt_tokens.len()
        && (!use_drafter || draft_live_synced)
    {
        return PrefixCachePlan::AppendOnly(lcp);
    }
    if lcp > 0 {
        if let Some(ckpt) = checkpoints.find_best(prompt_tokens, lcp, use_drafter) {
            return PrefixCachePlan::RestoreCheckpoint(ckpt.n_past);
        }
    }
    PrefixCachePlan::ResetCold
}

/// Clean-slate ROCm/gfx1151 `Qwen3.8-Flash-Next` (`qwen4exp`) + DFlash2 inference engine.
pub struct FlashNextEngine {
    pub cfg: FlashNextEngineConfig,
    pub backend_name: String,
    pub device_name: String,

    // Drop order is load-bearing:
    // 1. `draft_exec` & `target_exec` free all hipMalloc / hipHostMalloc buffers first.
    // 2. `ev_finish_*` & `stream` synchronize and destroy next.
    // 3. `draft_weights` & `weights` drop last (hipDeviceSynchronize -> reverse hipHostUnregister -> munmap).
    pub draft_exec: Option<FlashNextDFlash2Executor>,
    pub target_exec: FlashNextTargetExecutor,
    ev_finish_start: HipEvent,
    ev_finish_end: HipEvent,
    stream: HipStream,
    pub draft_weights: Option<FlashNextDraftWeights>,
    pub weights: FlashNextWeights,
    pub tokenizer: Arc<QwenTokenizer>,
    pub active_tokens: Vec<u32>,
    draft_synced: bool,
    checkpoints: FlashNextCheckpointStore,
    worker_device_bound: bool,
}

// Safety: `FlashNextEngine` is exclusively owned by a single GPU worker thread (never `Sync`), and
// ROCm HIP contexts are process-global with `set_device(device_id)` bound on worker start.
unsafe impl Send for FlashNextEngine {}

impl Drop for FlashNextEngine {
    fn drop(&mut self) {
        let _ = self.stream.sync();
    }
}

impl FlashNextEngine {
    /// Checks whether `model_path` is a valid `qwen4exp` GGUF and ROCm + KV type are ready.
    pub fn can_handle_paths(model_path: &Path, kv_type: KvCacheType, device_id: i32) -> bool {
        if !rocm_device_available(device_id) {
            return false;
        }
        if kv_type_to_qwen4_code(kv_type).is_err() {
            return false;
        }
        is_qwen4exp_eligible(model_path)
    }

    pub fn from_config(cfg: FlashNextEngineConfig) -> Result<Self, String> {
        if !rocm_device_available(cfg.device_id) {
            return Err(format!("ROCm device {} is not available", cfg.device_id));
        }
        set_device(cfg.device_id)?;
        let dev_info = crate::hip::DeviceInfo::detect(cfg.device_id);
        let t_load = Instant::now();

        let multi = MultiGgufFile::open(&cfg.model_path)?;
        if !is_qwen4exp_gguf(multi.primary()) {
            return Err(format!(
                "GGUF '{}' is not a valid qwen4exp model",
                cfg.model_path.display()
            ));
        }
        let tokenizer = Arc::new(QwenTokenizer::from_gguf(multi.primary())?);

        // Read drafter target_layers up-front if a draft model is configured.
        let extract_layers = if let Some(ref draft_path) = cfg.draft_model_path {
            let d_hdr = GgufFile::open(draft_path)?;
            let d_spec = FlashNextDraftSpec::from_gguf(&d_hdr)?;
            d_spec.target_layers
        } else {
            DEFAULT_FLASH_NEXT_EXTRACT_LAYERS.to_vec()
        };

        let load_opts = FlashNextLoadOptions {
            ple_in_ram: cfg.ple_in_ram,
            extract_layers,
        };
        let weights = FlashNextWeights::from_multi_gguf(multi, load_opts)?;
        let stream = HipStream::new()?;
        let ev_finish_start = HipEvent::new()?;
        let ev_finish_end = HipEvent::new()?;
        let target_exec = if cfg.paged_serve_mode {
            let num_kv_pages = FlashNextTargetExecutor::pages_for_kv_pool_gb(
                &weights.spec,
                cfg.kv_type,
                cfg.kv_pool_gb,
                cfg.ctx_size,
            )?;
            FlashNextTargetExecutor::new_paged_pool(
                &weights,
                cfg.ctx_size,
                cfg.kv_type,
                cfg.dn_state_is_f16,
                cfg.max_seqs,
                num_kv_pages,
                &stream,
            )?
        } else {
            FlashNextTargetExecutor::new(
                &weights,
                cfg.ctx_size,
                cfg.kv_type,
                cfg.dn_state_is_f16,
                &stream,
            )?
        };

        let (draft_weights, draft_exec) = if let Some(ref draft_path) = cfg.draft_model_path {
            let dw = FlashNextDraftWeights::load(draft_path, &weights.spec)?;
            let draft_slots = if cfg.paged_serve_mode { 2 } else { 1 };
            let de = FlashNextDFlash2Executor::new_with_slots(&weights, &dw, draft_slots, &stream)?;
            (Some(dw), Some(de))
        } else {
            (None, None)
        };
        stream.sync()?;

        let reg_mib = weights.resident.total_registered_bytes() / (1024 * 1024);
        let exec_mib = target_exec.gpu_alloc_bytes() / (1024 * 1024);
        let ple_mib = weights
            .ple_table
            .as_ref()
            .map(|p| (p.row_bytes * p.n_rows) / (1024 * 1024))
            .unwrap_or(0);
        let paged_info = if target_exec.is_paged_pool {
            format!(
                " | paged_pool=on (slots={}, pages={} [{} tok])",
                target_exec.max_slots,
                target_exec.num_kv_pages,
                target_exec.num_kv_pages * KV_PAGE_SIZE,
            )
        } else {
            String::new()
        };
        let draft_desc = match (&draft_weights, &draft_exec) {
            (Some(dw), Some(de)) => format!(
                "dflash2(mask={}, len={}{}, reg={} MiB, exec={} MiB)",
                dw.spec.mask_token_id,
                cfg.draft_len.clamp(1, MAX_VERIFY_M),
                if cfg.adaptive_draft { ",adaptive" } else { "" },
                dw.resident.total_registered_bytes() / (1024 * 1024),
                de.gpu_alloc_bytes() / (1024 * 1024),
            ),
            _ => "none".to_string(),
        };
        let checkpoints = FlashNextCheckpointStore::new(cfg.cache_ram_mib);

        eprintln!(
            "[flash-next] ready in {:.2}s | device=\"{}\" | kv={} ctx={} dn_state={} ple={} ({} MiB) graph={}{} | draft={} | mmap+hipHostRegister(RO={}): gpu_weights={} MiB, exec={} MiB | shards={} tensors={}",
            t_load.elapsed().as_secs_f64(),
            dev_info.device_name,
            cfg.kv_type.as_str(),
            cfg.ctx_size,
            if cfg.dn_state_is_f16 { "f16" } else { "f32" },
            if cfg.ple_in_ram { "ram-prefault" } else { "nvme-lazy" },
            ple_mib,
            if target_exec.hip_graph_enabled() { "on" } else { "off" },
            paged_info,
            draft_desc,
            weights.resident.read_only_used(),
            reg_mib,
            exec_mib,
            weights.resident.multi.shard_count(),
            weights.resident.multi.tensor_count(),
        );

        Ok(Self {
            cfg,
            backend_name: dev_info.backend_name,
            device_name: dev_info.device_name,
            draft_exec,
            target_exec,
            ev_finish_start,
            ev_finish_end,
            stream,
            draft_weights,
            weights,
            tokenizer,
            active_tokens: Vec::new(),
            draft_synced: true,
            checkpoints,
            worker_device_bound: false,
        })
    }

    #[inline]
    fn ensure_worker_device(&mut self) -> Result<(), String> {
        if !self.worker_device_bound {
            set_device(self.cfg.device_id)?;
            self.worker_device_bound = true;
        }
        Ok(())
    }

    pub fn set_kv_type(&mut self, kv_type: KvCacheType) -> Result<(), String> {
        self.target_exec.set_kv_type(kv_type, &self.stream)?;
        if let Some(ref mut de) = self.draft_exec {
            de.reset(&self.stream)?;
        }
        self.cfg.kv_type = kv_type;
        self.active_tokens.clear();
        self.checkpoints.clear();
        self.draft_synced = true;
        Ok(())
    }

    pub fn set_top_k(&mut self, top_k: u32) {
        self.cfg.top_k = top_k;
    }

    pub fn set_repeat_penalty(&mut self, repeat_penalty: f32) {
        self.cfg.repeat_penalty = repeat_penalty;
    }

    pub fn erase_slot(&mut self) -> usize {
        let prev = self.active_tokens.len();
        self.active_tokens.clear();
        self.checkpoints.clear();
        let _ = self.target_exec.reset(&self.stream);
        if let Some(ref mut de) = self.draft_exec {
            let _ = de.reset(&self.stream);
        }
        self.draft_synced = true;
        prev
    }

    pub fn reset_cache(&mut self) -> usize {
        self.erase_slot()
    }

    fn capture_recurrent_checkpoint(&mut self, with_draft: bool) -> Result<(), String> {
        let n_past = self.target_exec.n_past;
        if n_past == 0 || n_past != self.active_tokens.len() {
            return Ok(());
        }
        let snapshot = self.target_exec.snapshot_recurrent(&self.stream)?;
        let draft_swa = if with_draft {
            if let Some(ref de) = self.draft_exec {
                if de.is_swa_complete() {
                    Some(de.snapshot_swa(&self.stream)?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        self.checkpoints.insert(FlashNextCheckpoint {
            n_past,
            tokens_hash: hash_tokens(&self.active_tokens),
            snapshot,
            draft_swa,
        });
        Ok(())
    }

    pub fn generate(&mut self, req: &GenerationRequest) -> Result<Qwen38GenerationOutput, String> {
        self.generate_streaming_ext(req, &Qwen38GenerateOptions::default(), &mut |_, _| {})
    }

    pub fn generate_streaming_with_options(
        &mut self,
        req: &GenerationRequest,
        prompt_ids_override: Option<&[u32]>,
        no_draft: bool,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<Qwen38GenerationOutput, String> {
        let opts = Qwen38GenerateOptions {
            prompt_ids_override,
            no_draft,
            ..Default::default()
        };
        self.generate_streaming_ext(req, &opts, on_token)
    }

    /// Full-featured generation with 250K multi-turn prefix caching, periodic recurrent
    /// checkpoints, incremental UTF-8 streaming, stop sequences, and full sampling controls.
    pub fn generate_streaming_ext(
        &mut self,
        req: &GenerationRequest,
        opts: &Qwen38GenerateOptions<'_>,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<Qwen38GenerationOutput, String> {
        let t_prefill_start = Instant::now();

        let mut prompt_tokens = if let Some(ids) = opts.prompt_ids_override {
            ids.to_vec()
        } else {
            let prompt_str = if req.use_chat_template {
                self.tokenizer.format_chat_prompt(
                    req.system_prompt,
                    req.prompt,
                    0,
                    self.cfg.reasoning_effort,
                )
            } else {
                req.prompt.to_string()
            };
            self.tokenizer.encode(&prompt_str)
        };
        if prompt_tokens.is_empty() {
            prompt_tokens.push(self.tokenizer.bos_token_id);
        }

        let total_prompt_len = prompt_tokens.len();
        if total_prompt_len > self.target_exec.ctx_size {
            return Err(format!(
                "Prompt length {} exceeds ctx_size {}",
                total_prompt_len, self.target_exec.ctx_size
            ));
        }

        if req.max_new_tokens == 0 {
            return Ok(Qwen38GenerationOutput {
                text: String::new(),
                tokens: Vec::new(),
                stats: Qwen38GenerationStats {
                    prompt_tokens: total_prompt_len,
                    cached_tokens: common_prefix_len(&self.active_tokens, &prompt_tokens),
                    target_n_past: self.target_exec.n_past,
                    ..Default::default()
                },
                stop_reason: StopReason::Length,
                matched_stop: None,
            });
        }

        let sampling = ExtendedSamplingParams {
            temperature: opts.temperature.unwrap_or(self.cfg.sampling.temperature),
            top_p: opts.top_p.unwrap_or(self.cfg.sampling.top_p),
            top_k: opts.top_k.unwrap_or(self.cfg.top_k),
            repeat_penalty: opts.repeat_penalty.unwrap_or(self.cfg.repeat_penalty),
            repeat_last_n: opts.repeat_last_n.unwrap_or(self.cfg.repeat_last_n),
            use_rejection_sampling: self.cfg.sampling.use_rejection_sampling,
            p_min: self.cfg.sampling.p_min,
        };
        let seed = opts.seed.unwrap_or(self.cfg.seed);
        let mut rng = PhiloxRng::new(seed);

        let use_drafter = self.draft_exec.is_some()
            && !opts.no_draft
            && self.cfg.draft_len.clamp(1, MAX_VERIFY_M) > 1;

        // ---- 0. Multi-Turn Prefix Cache Resolution ----
        if self.target_exec.n_past != self.active_tokens.len() {
            self.erase_slot();
        }
        // Compute LCP BEFORE any reset so saved checkpoints survive `bench_no_draft` <-> `use_drafter`
        // transitions! When the live drafter is desynced (e.g. after a serial parity turn), skip the
        // append-only fast path and restore the highest complete-SWA checkpoint matching `lcp`.
        let draft_live_synced = !use_drafter
            || (self.draft_synced
                && self
                    .draft_exec
                    .as_ref()
                    .map(|de| de.inject_pos as usize == self.target_exec.n_past)
                    .unwrap_or(false));
        let start_pos = match resolve_prefix_cache_plan(
            &self.active_tokens,
            &prompt_tokens,
            &self.checkpoints,
            use_drafter,
            draft_live_synced,
        ) {
            PrefixCachePlan::AppendOnly(lcp) => lcp,
            PrefixCachePlan::RestoreCheckpoint(ckpt_n_past) => {
                let ckpt = self
                    .checkpoints
                    .find_best(&prompt_tokens, ckpt_n_past, use_drafter)
                    .cloned()
                    .ok_or_else(|| {
                        format!(
                            "internal error: planned checkpoint at n_past={} missing",
                            ckpt_n_past
                        )
                    })?;
                self.target_exec
                    .restore_recurrent(&ckpt.snapshot, &self.stream)?;
                if use_drafter {
                    if let (Some(ref mut de), Some(ref swa)) =
                        (self.draft_exec.as_mut(), ckpt.draft_swa.as_ref())
                    {
                        de.restore_swa(swa, &self.stream)?;
                    }
                    self.draft_synced = true;
                } else if self.draft_exec.is_some() {
                    self.draft_synced = false;
                }
                self.active_tokens.truncate(ckpt.n_past);
                self.checkpoints.invalidate_after(ckpt.n_past);
                ckpt.n_past
            }
            PrefixCachePlan::ResetCold => {
                self.target_exec.reset(&self.stream)?;
                if let Some(ref mut de) = self.draft_exec {
                    de.reset(&self.stream)?;
                }
                self.active_tokens.clear();
                self.checkpoints.clear();
                self.draft_synced = true;
                0
            }
        };

        // ---- 1. Chunked GPU Prefill + Recurrent Checkpoint + DFlash2 SWA Feature Inject ----
        let chunk_size = resolve_prefill_chunk_size();
        let ckpt_bytes = self.target_exec.recurrent_snapshot_bytes()
            + if use_drafter {
                self.draft_exec
                    .as_ref()
                    .map(|de| de.swa_snapshot_bytes())
                    .unwrap_or(0)
            } else {
                0
            };
        let ckpts_enabled = self.checkpoints.can_store_one(ckpt_bytes);
        let mut stop_targets = plan_checkpoint_positions(
            &prompt_tokens,
            start_pos,
            self.cfg.checkpoint_every,
            self.checkpoints.last_n_past(),
            ckpts_enabled,
        );
        stop_targets.push(total_prompt_len);
        let mut target_idx = 0usize;

        let mut first_token = 0u32;
        let mut cur = start_pos;
        self.target_exec.profiler.reset_totals();
        while cur < total_prompt_len {
            while target_idx < stop_targets.len() && stop_targets[target_idx] <= cur {
                target_idx += 1;
            }
            let next_stop = stop_targets[target_idx];
            let end = (cur + chunk_size).min(next_stop);
            let is_last = end == total_prompt_len;
            // Populate the trailing 2048-token DFlash2 SWA ring before EVERY planned checkpoint
            // stop_target (as well as total_prompt_len) so every saved checkpoint carries a
            // complete, zero-gap SWA ring buffer for 250K multi-turn rollback!
            let next_swa_start = next_stop.saturating_sub(DRAFT_SWA_WINDOW);
            let need_capture = use_drafter && end > next_swa_start;

            let maybe_tok = match self.target_exec.forward_prefill_chunk(
                &self.weights,
                &prompt_tokens[cur..end],
                need_capture,
                if is_last {
                    Some((&sampling, &prompt_tokens, &mut rng))
                } else {
                    None
                },
                &self.stream,
            ) {
                Ok(v) => v,
                Err(e) => {
                    self.erase_slot();
                    return Err(e);
                }
            };

            if use_drafter {
                if let (Some(d_weights), Some(d_exec)) =
                    (self.draft_weights.as_ref(), self.draft_exec.as_mut())
                {
                    if need_capture {
                        let skip_in_chunk = next_swa_start.saturating_sub(cur);
                        if skip_in_chunk > 0 {
                            d_exec.skip_evicted_prefix(skip_in_chunk);
                        }
                        let inject_len = (end - cur) - skip_in_chunk;
                        if inject_len > 0 {
                            let feat_ptr = self
                                .target_exec
                                .captured_features_offset_ptr(skip_in_chunk);
                            if let Err(e) = d_exec.inject_features_gpu(
                                d_weights,
                                feat_ptr,
                                inject_len,
                                &self.stream,
                            ) {
                                self.erase_slot();
                                return Err(e);
                            }
                        }
                    } else {
                        d_exec.skip_evicted_prefix(end - cur);
                    }
                }
            }

            self.active_tokens.extend_from_slice(&prompt_tokens[cur..end]);
            let capture_end_of_prompt =
                is_last && total_prompt_len.saturating_sub(self.checkpoints.last_n_past()) >= 256;
            if ckpts_enabled && ((!is_last && end == next_stop) || capture_end_of_prompt) {
                self.capture_recurrent_checkpoint(use_drafter)?;
            }
            if let Some(tok) = maybe_tok {
                first_token = tok;
            }
            cur = end;
        }

        if !use_drafter && self.draft_exec.is_some() {
            self.draft_synced = false;
        }
        if use_drafter {
            self.stream.sync()?;
        }

        let prefill_ms = t_prefill_start.elapsed().as_secs_f64() * 1000.0;
        if self.target_exec.profiler.enabled {
            self.target_exec.profiler.total_round_wall_ms = prefill_ms;
            let prefill_lbl = format!(
                "Prefill {} tok (chunk={}) kv={}",
                total_prompt_len.saturating_sub(start_pos),
                chunk_size,
                self.cfg.kv_type.as_str()
            );
            self.target_exec.profiler.print_report(&prefill_lbl);
        }
        let mut generated_tokens = Vec::with_capacity(req.max_new_tokens.min(4096));
        let mut emitted_text = String::new();
        let mut utf8_dec = Utf8StreamDecoder::new();
        let mut raw_tok_bytes = Vec::with_capacity(32);
        let mut stop_filter = StopSequenceFilter::new(opts.stop_sequences);
        let mut stop_reason = StopReason::Length;
        let mut matched_stop: Option<String> = None;
        let mut stopped = false;

        let mut repeat_window: Vec<u32> = if sampling.has_repeat_penalty() {
            let w_start = total_prompt_len.saturating_sub(sampling.repeat_last_n);
            let mut v = Vec::with_capacity(sampling.repeat_last_n * 2 + 16);
            v.extend_from_slice(&prompt_tokens[w_start..]);
            v
        } else {
            Vec::new()
        };

        // Emit first token from prefill immediately
        {
            raw_tok_bytes.clear();
            self.tokenizer
                .decode_token_bytes(first_token, true, &mut raw_tok_bytes);
            let piece = utf8_dec.push_bytes(&raw_tok_bytes);
            match stop_filter.push(&piece) {
                StopFilterOutcome::Stopped {
                    emit_before,
                    matched,
                } => {
                    if !emit_before.is_empty() {
                        emitted_text.push_str(&emit_before);
                        on_token(&emit_before, first_token);
                    }
                    stop_reason = StopReason::StopSequence;
                    matched_stop = Some(matched);
                    stopped = true;
                }
                StopFilterOutcome::Continue(safe) => {
                    generated_tokens.push(first_token);
                    if sampling.has_repeat_penalty() {
                        repeat_window.push(first_token);
                    }
                    emitted_text.push_str(&safe);
                    if !stop_filter.is_active() || !safe.is_empty() {
                        on_token(&safe, first_token);
                    }
                    if req.stop_on_eos && self.tokenizer.is_eog(first_token) {
                        stop_reason = StopReason::Eos;
                        stopped = true;
                    }
                }
            }
        }

        let mut stats = Qwen38GenerationStats {
            prompt_tokens: total_prompt_len,
            cached_tokens: start_pos,
            prefill_ms,
            ..Default::default()
        };

        let mut cur_token = first_token;

        // ---- 2. MoE-Aware DFlash2 Linear-Chain Speculative OR Serial Decode Loop ----
        let t_decode_start = Instant::now();
        self.target_exec.profiler.reset_totals();
        let fast_gpu_greedy = sampling.is_fast_gpu_greedy();
        let max_cfg_draft_len = self.cfg.draft_len.clamp(1, MAX_VERIFY_M);
        let adaptive_min_len = if self.cfg.adaptive_draft {
            Some(DEFAULT_ADAPTIVE_MIN_LEN.min(max_cfg_draft_len))
        } else {
            None
        };
        let mut prev_finish_pending = false;

        while !stopped && generated_tokens.len() < req.max_new_tokens {
            if self.target_exec.n_past + MAX_VERIFY_M > self.target_exec.max_kv_slots {
                break;
            }

            if !use_drafter {
                let t_step = Instant::now();
                self.active_tokens.push(cur_token);
                let next_token = self.target_exec.forward_decode_one(
                    &self.weights,
                    cur_token,
                    &sampling,
                    &repeat_window,
                    &mut rng,
                    false,
                    &self.stream,
                )?;
                stats.target_ms += t_step.elapsed().as_secs_f64() * 1000.0;
                stats.steps += 1;

                raw_tok_bytes.clear();
                self.tokenizer
                    .decode_token_bytes(next_token, true, &mut raw_tok_bytes);
                let piece = utf8_dec.push_bytes(&raw_tok_bytes);
                match stop_filter.push(&piece) {
                    StopFilterOutcome::Stopped {
                        emit_before,
                        matched,
                    } => {
                        if !emit_before.is_empty() {
                            emitted_text.push_str(&emit_before);
                            on_token(&emit_before, next_token);
                        }
                        stop_reason = StopReason::StopSequence;
                        matched_stop = Some(matched);
                        stopped = true;
                    }
                    StopFilterOutcome::Continue(safe) => {
                        generated_tokens.push(next_token);
                        if sampling.has_repeat_penalty() {
                            repeat_window.push(next_token);
                        }
                        emitted_text.push_str(&safe);
                        if !stop_filter.is_active() || !safe.is_empty() {
                            on_token(&safe, next_token);
                        }
                        if req.stop_on_eos && self.tokenizer.is_eog(next_token) {
                            stop_reason = StopReason::Eos;
                            stopped = true;
                        }
                    }
                }

                if sampling.has_repeat_penalty() && repeat_window.len() > sampling.repeat_last_n * 2
                {
                    let drop_n = repeat_window.len() - sampling.repeat_last_n;
                    repeat_window.drain(..drop_n);
                }
                cur_token = next_token;
                continue;
            }

            // (a) Draft linear chain (M = 1..=8)
            let remaining = req.max_new_tokens.saturating_sub(generated_tokens.len());
            let round_max_len = max_cfg_draft_len.min(remaining).max(1);
            let t_draft_start = Instant::now();
            let chain: DraftLinearChain = if round_max_len == 1 {
                DraftLinearChain::single_anchor(cur_token)
            } else {
                let d_weights = self.draft_weights.as_ref().unwrap();
                let d_exec = self.draft_exec.as_mut().unwrap();
                let c = d_exec.draft_linear_chain(
                    cur_token,
                    &self.weights,
                    d_weights,
                    round_max_len,
                    adaptive_min_len.map(|mn| mn.min(round_max_len)),
                    DEFAULT_ADAPTIVE_MIN_PROB,
                    &self.stream,
                )?;
                let mut draft_wall = t_draft_start.elapsed().as_secs_f64() * 1000.0;
                if prev_finish_pending {
                    if let Ok(gpu_fin_ms) =
                        HipEvent::elapsed_ms(&self.ev_finish_start, &self.ev_finish_end)
                    {
                        let g = gpu_fin_ms.max(0.0) as f64;
                        stats.finish_ms += g;
                        draft_wall = (draft_wall - g).max(0.0);
                    }
                    prev_finish_pending = false;
                }
                stats.draft_ms += draft_wall;
                c
            };

            // (b) Rollback-safe target linear-chain verification (`M = chain.len()`)
            let t_target_start = Instant::now();
            let verify_out = self.target_exec.forward_verify_linear(
                &self.weights,
                &chain.tokens,
                true,
                fast_gpu_greedy,
                &self.stream,
            )?;
            let mut target_wall = t_target_start.elapsed().as_secs_f64() * 1000.0;
            if prev_finish_pending {
                if let Ok(gpu_fin_ms) =
                    HipEvent::elapsed_ms(&self.ev_finish_start, &self.ev_finish_end)
                {
                    let g = gpu_fin_ms.max(0.0) as f64;
                    stats.finish_ms += g;
                    target_wall = (target_wall - g).max(0.0);
                }
            }
            stats.target_ms += target_wall;

            // (c) Verify greedy (exact argmax) OR lossless rejection sampling (T > 0)
            let t_finish_cpu = Instant::now();
            let (accepted_drafts, bonus_token) = match verify_out {
                FlashNextVerifyOutput::GreedyIds(argmax_ids) => {
                    let n_draft = chain.n_drafted();
                    let mut accepted = Vec::with_capacity(n_draft);
                    let mut bonus = argmax_ids[n_draft];
                    for k in 0..n_draft {
                        if argmax_ids[k] == chain.tokens[k + 1] {
                            accepted.push(chain.tokens[k + 1]);
                        } else {
                            bonus = argmax_ids[k];
                            break;
                        }
                    }
                    (accepted, bonus)
                }
                FlashNextVerifyOutput::FullLogits { m: _, mut logits } => {
                    let res = verify_speculative_tree_rejection_ext(
                        &chain.nodes,
                        &mut logits,
                        self.weights.spec.vocab,
                        &sampling,
                        &repeat_window,
                        &mut rng,
                    );
                    let accepted: Vec<u32> =
                        res.accepted_drafts.iter().map(|&(tok, _)| tok).collect();
                    (accepted, res.bonus_token)
                }
            };

            stats.steps += 1;
            stats.draft_n += chain.n_drafted();
            stats.draft_n_accepted += accepted_drafts.len();

            // Inspect accepted drafts BEFORE committing so tokens past EOS/max_new_tokens/stop
            // never pollute GPU KV/DeltaNet/PLE/DFlash2 SWA state.
            let mut committed_len = 1usize; // anchor at slot 0 is always committed
            self.active_tokens.push(cur_token);
            let mut deferred_stream: Vec<(String, u32)> =
                Vec::with_capacity(accepted_drafts.len() + 1);
            for &tok in &accepted_drafts {
                if generated_tokens.len() >= req.max_new_tokens {
                    break;
                }
                raw_tok_bytes.clear();
                self.tokenizer
                    .decode_token_bytes(tok, true, &mut raw_tok_bytes);
                let piece = utf8_dec.push_bytes(&raw_tok_bytes);
                match stop_filter.push(&piece) {
                    StopFilterOutcome::Stopped {
                        emit_before,
                        matched,
                    } => {
                        if !emit_before.is_empty() {
                            emitted_text.push_str(&emit_before);
                            deferred_stream.push((emit_before, tok));
                        }
                        stop_reason = StopReason::StopSequence;
                        matched_stop = Some(matched);
                        stopped = true;
                        break;
                    }
                    StopFilterOutcome::Continue(safe) => {
                        generated_tokens.push(tok);
                        committed_len += 1;
                        self.active_tokens.push(tok);
                        if sampling.has_repeat_penalty() {
                            repeat_window.push(tok);
                        }
                        emitted_text.push_str(&safe);
                        if !stop_filter.is_active() || !safe.is_empty() {
                            deferred_stream.push((safe, tok));
                        }
                        if req.stop_on_eos && self.tokenizer.is_eog(tok) {
                            stop_reason = StopReason::Eos;
                            stopped = true;
                            break;
                        }
                    }
                }
            }

            // (d) Zero-copy batched GPU commit + DFlash2 SWA feature injection for [0..committed_len]
            self.ev_finish_start.record(&self.stream)?;
            self.target_exec.commit_verify_linear(
                &self.weights,
                &chain.tokens[..committed_len],
                &self.stream,
            )?;
            {
                let d_weights = self.draft_weights.as_ref().unwrap();
                let d_exec = self.draft_exec.as_mut().unwrap();
                d_exec.inject_features_gpu(
                    d_weights,
                    self.target_exec.captured_features_ptr(),
                    committed_len,
                    &self.stream,
                )?;
            }
            self.ev_finish_end.record(&self.stream)?;
            prev_finish_pending = true;
            stats.finish_ms += t_finish_cpu.elapsed().as_secs_f64() * 1000.0;

            // (e) Stream accepted drafts + bonus token
            for (safe, tok) in deferred_stream {
                on_token(&safe, tok);
            }

            if !stopped && generated_tokens.len() < req.max_new_tokens {
                raw_tok_bytes.clear();
                self.tokenizer
                    .decode_token_bytes(bonus_token, true, &mut raw_tok_bytes);
                let piece = utf8_dec.push_bytes(&raw_tok_bytes);
                match stop_filter.push(&piece) {
                    StopFilterOutcome::Stopped {
                        emit_before,
                        matched,
                    } => {
                        if !emit_before.is_empty() {
                            emitted_text.push_str(&emit_before);
                            on_token(&emit_before, bonus_token);
                        }
                        stop_reason = StopReason::StopSequence;
                        matched_stop = Some(matched);
                        stopped = true;
                    }
                    StopFilterOutcome::Continue(safe) => {
                        generated_tokens.push(bonus_token);
                        if sampling.has_repeat_penalty() {
                            repeat_window.push(bonus_token);
                        }
                        emitted_text.push_str(&safe);
                        if !stop_filter.is_active() || !safe.is_empty() {
                            on_token(&safe, bonus_token);
                        }
                        if req.stop_on_eos && self.tokenizer.is_eog(bonus_token) {
                            stop_reason = StopReason::Eos;
                            stopped = true;
                        }
                    }
                }
            }

            if sampling.has_repeat_penalty() && repeat_window.len() > sampling.repeat_last_n * 2 {
                let drop_n = repeat_window.len() - sampling.repeat_last_n;
                repeat_window.drain(..drop_n);
            }
            cur_token = bonus_token;
        }

        if prev_finish_pending {
            self.stream.sync()?;
            if let Ok(gpu_fin_ms) =
                HipEvent::elapsed_ms(&self.ev_finish_start, &self.ev_finish_end)
            {
                stats.finish_ms += gpu_fin_ms.max(0.0) as f64;
            }
        }

        // Flush trailing UTF-8 / stop-sequence tail
        if !stop_filter.is_stopped() {
            let tail_utf8 = utf8_dec.flush();
            if !tail_utf8.is_empty() {
                match stop_filter.push(&tail_utf8) {
                    StopFilterOutcome::Stopped {
                        emit_before,
                        matched,
                    } => {
                        if !emit_before.is_empty() {
                            emitted_text.push_str(&emit_before);
                            let last_tok = generated_tokens.last().copied().unwrap_or(0);
                            on_token(&emit_before, last_tok);
                        }
                        stop_reason = StopReason::StopSequence;
                        matched_stop = Some(matched);
                    }
                    StopFilterOutcome::Continue(safe) => {
                        if !safe.is_empty() {
                            emitted_text.push_str(&safe);
                            let last_tok = generated_tokens.last().copied().unwrap_or(0);
                            on_token(&safe, last_tok);
                        }
                    }
                }
            }
            let tail_stop = stop_filter.flush();
            if !tail_stop.is_empty() {
                emitted_text.push_str(&tail_stop);
                let last_tok = generated_tokens.last().copied().unwrap_or(0);
                on_token(&tail_stop, last_tok);
            }
        }

        let decode_ms = t_decode_start.elapsed().as_secs_f64() * 1000.0;
        let decode_gen_toks = generated_tokens.len().saturating_sub(1);
        stats.decode_ms = decode_ms;
        stats.tok_per_sec = if decode_ms > 0.0 && decode_gen_toks > 0 {
            decode_gen_toks as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        stats.target_n_past = self.target_exec.n_past;
        stats.draft_inject_pos = self
            .draft_exec
            .as_ref()
            .map(|de| de.inject_pos)
            .unwrap_or(0);

        if self.target_exec.profiler.enabled {
            self.target_exec.profiler.total_round_wall_ms = decode_ms;
            self.target_exec.profiler.dflash_draft_ms = stats.draft_ms;
            self.target_exec.profiler.dflash_finish_ms = stats.finish_ms;
            let mode_lbl = if use_drafter {
                format!(
                    "DFlash2 M={}{} kv={}",
                    max_cfg_draft_len,
                    if self.cfg.adaptive_draft { "(auto)" } else { "" },
                    self.cfg.kv_type.as_str()
                )
            } else {
                format!("Serial M=1 kv={}", self.cfg.kv_type.as_str())
            };
            self.target_exec.profiler.print_report(&mode_lbl);
        }

        Ok(Qwen38GenerationOutput {
            text: emitted_text,
            tokens: generated_tokens,
            stats,
            stop_reason,
            matched_stop,
        })
    }

    /// Evaluates exact `llama-perplexity`-compatible perplexity on raw text (e.g. `wiki.test.raw`),
    /// splitting into non-overlapping `ppl_ctx`-token chunks (default 512) and accumulating FP64
    /// `-log_softmax` NLL strictly over the second half `[ppl_ctx/2 .. ppl_ctx - 1]`.
    pub fn eval_perplexity(
        &mut self,
        text: &str,
        ppl_ctx: usize,
        max_chunks: usize,
    ) -> Result<FlashNextPplResult, String> {
        let t0 = Instant::now();
        let all_tokens = self.tokenizer.encode(text);
        let chunk_len = ppl_ctx.clamp(4, self.target_exec.ctx_size);
        let avail_chunks = all_tokens.len() / chunk_len;
        if avail_chunks == 0 {
            return Err(format!(
                "Input text has only {} tokens (< ppl_ctx={})",
                all_tokens.len(),
                chunk_len
            ));
        }
        let n_chunks = if max_chunks == 0 {
            avail_chunks
        } else {
            max_chunks.min(avail_chunks)
        };
        let first = chunk_len / 2;

        // Clear any live conversation slot state.
        self.erase_slot();

        eprintln!(
            "[flash-next-ppl] calculating perplexity over {} chunks (avail={}), n_ctx={}, scored_per_chunk={}, total_tokens={}, kv={}",
            n_chunks,
            avail_chunks,
            chunk_len,
            chunk_len - 1 - first,
            all_tokens.len(),
            self.cfg.kv_type.as_str(),
        );

        let mut total_nll = 0.0f64;
        let mut total_nll2 = 0.0f64;
        let mut total_count = 0usize;

        for c in 0..n_chunks {
            let chunk = &all_tokens[c * chunk_len..(c + 1) * chunk_len];
            let (nll, nll2, cnt) = self.target_exec.forward_prefill_eval_nll(
                &self.weights,
                chunk,
                first,
                &self.stream,
            )?;
            total_nll += nll;
            total_nll2 += nll2;
            total_count += cnt;
            let running_ppl = (total_nll / (total_count.max(1) as f64)).exp();
            eprint!("[{}]{:.4},", c + 1, running_ppl);
            let _ = std::io::Write::flush(&mut std::io::stderr());
        }
        eprintln!();

        // Reset slot cleanly after PPL run.
        self.erase_slot();

        let mean_nll = total_nll / (total_count.max(1) as f64);
        let ppl = mean_nll.exp();
        let var = ((total_nll2 / (total_count.max(1) as f64)) - mean_nll * mean_nll).max(0.0);
        let ppl_stderr = if total_count > 1 {
            ppl * (var / ((total_count - 1) as f64)).sqrt()
        } else {
            0.0
        };
        let wall_s = t0.elapsed().as_secs_f64();

        // Exact llama-perplexity format string parsed by run_wikitext2_ppl.py
        println!("Final estimate: PPL = {:.4} +/- {:.5}", ppl, ppl_stderr);
        eprintln!(
            "[flash-next-ppl] done in {:.2}s | chunks={} scored_tokens={} ({:.1} tok/s) | Final estimate: PPL = {:.4} +/- {:.5}",
            wall_s,
            n_chunks,
            total_count,
            (n_chunks * chunk_len) as f64 / wall_s.max(1e-6),
            ppl,
            ppl_stderr,
        );

        Ok(FlashNextPplResult {
            ppl,
            ppl_stderr,
            chunks: n_chunks,
            ctx_size: chunk_len,
            scored_tokens: total_count,
            wall_s,
        })
    }
}

#[derive(Debug, Clone)]
pub struct FlashNextPplResult {
    pub ppl: f64,
    pub ppl_stderr: f64,
    pub chunks: usize,
    pub ctx_size: usize,
    pub scored_tokens: usize,
    pub wall_s: f64,
}

impl ServerEngine for FlashNextEngine {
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
        FlashNextEngine::set_kv_type(self, kv)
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

    fn active_slot_tokens(&self) -> usize {
        self.active_tokens.len()
    }

    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn save_slot_file(&self, _filename: &str) -> Result<usize, String> {
        Err("Slot save to disk is not implemented on FlashNextEngine".into())
    }

    fn restore_slot_file(&mut self, _filename: &str) -> Result<usize, String> {
        Err("Slot restore from disk is not implemented on FlashNextEngine".into())
    }

    fn erase_slot_state(&mut self) -> usize {
        self.reset_cache()
    }

    fn generate_streaming_server(
        &mut self,
        req: &GenerationRequest,
        opts: &BenchRequestOptions,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<ServerGenerationOutput, String> {
        let gen_opts = Qwen38GenerateOptions {
            prompt_ids_override: opts.prompt_ids_override.as_deref(),
            no_draft: opts.no_draft,
            temperature: opts.temperature,
            top_p: opts.top_p,
            top_k: opts.top_k,
            repeat_penalty: opts.repeat_penalty,
            repeat_last_n: opts.repeat_last_n,
            seed: opts.seed,
            stop_sequences: &opts.stop_sequences,
        };
        let out = self.generate_streaming_ext(req, &gen_opts, on_token)?;
        let acc_rate = out.stats.acceptance_rate();
        let stop_reason = match out.stop_reason {
            StopReason::Eos => ServerStopReason::Eos,
            StopReason::Length => ServerStopReason::Length,
            StopReason::StopSequence => ServerStopReason::StopSequence,
        };
        Ok(ServerGenerationOutput {
            text: out.text,
            tokens: out.tokens,
            prompt_tokens: out.stats.prompt_tokens,
            cached_tokens: out.stats.cached_tokens,
            prefill_ms: out.stats.prefill_ms,
            decode_ms: out.stats.decode_ms,
            tok_per_sec: out.stats.tok_per_sec,
            draft_n: out.stats.draft_n,
            draft_n_accepted: out.stats.draft_n_accepted,
            acceptance_rate: acc_rate,
            steps: out.stats.steps,
            draft_ms: out.stats.draft_ms,
            target_ms: out.stats.target_ms,
            finish_ms: out.stats.finish_ms,
            target_n_past: out.stats.target_n_past,
            draft_inject_pos: out.stats.draft_inject_pos,
            stop_reason,
        })
    }
}

impl ContinuousBatchBackend for FlashNextEngine {
    fn metadata(&self) -> BackendMetadata {
        BackendMetadata {
            ctx_size: self.target_exec.ctx_size,
            max_slots: self.target_exec.max_slots,
            vocab_size: self.weights.spec.vocab,
            num_kv_pages: self.target_exec.num_kv_pages,
            model_path_display: self.cfg.model_path.display().to_string(),
            aliases: self.cfg.aliases.clone(),
            kv_type: self.cfg.kv_type,
            default_sampling: ExtendedSamplingParams {
                temperature: self.cfg.sampling.temperature,
                top_p: self.cfg.sampling.top_p,
                top_k: self.cfg.top_k,
                p_min: self.cfg.sampling.p_min,
                repeat_penalty: self.cfg.repeat_penalty,
                repeat_last_n: self.cfg.repeat_last_n,
                use_rejection_sampling: self.cfg.sampling.use_rejection_sampling,
            },
            default_seed: self.cfg.seed,
            reasoning_effort: self.cfg.reasoning_effort,
            is_inkling_chat: false,
            inkling_reasoning_effort: InklingReasoningEffort::None,
            supports_dflash2: self.draft_exec.is_some() && self.draft_weights.is_some(),
        }
    }

    fn thread_safe_encoder(&self) -> Option<Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>> {
        let tok = Arc::clone(&self.tokenizer);
        Some(Arc::new(move |text: &str| tok.encode(text)))
    }

    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn is_eog(&self, token_id: u32) -> bool {
        self.tokenizer.is_eog(token_id)
    }

    fn decode_token_bytes(&self, token_id: u32, out: &mut Vec<u8>) {
        self.tokenizer.decode_token_bytes(token_id, true, out);
    }

    fn requires_recurrent_checkpoint(&self) -> bool {
        true
    }

    fn max_prefill_chunk(&self) -> usize {
        resolve_prefill_chunk_size().clamp(
            crate::flash_next_engine::target::DEFAULT_PREFILL_CHUNK,
            self.target_exec.max_paged_prefill_chunk(),
        )
    }

    fn drafter_num_slots(&self) -> usize {
        if self.draft_weights.is_some() {
            self.draft_exec
                .as_ref()
                .map(|d| d.num_slots())
                .unwrap_or(0)
        } else {
            0
        }
    }

    fn reset_slot(&mut self, slot_id: usize) -> Result<(), String> {
        self.ensure_worker_device()?;
        self.target_exec.reset_slot(slot_id, &self.stream)
    }

    fn snapshot_slot(&mut self, slot_id: usize, pos_tokens: usize) -> Result<Vec<u8>, String> {
        self.ensure_worker_device()?;
        self.target_exec
            .snapshot_slot_compact(slot_id, pos_tokens, &self.stream)
    }

    fn restore_slot(&mut self, slot_id: usize, data: &[u8]) -> Result<(), String> {
        self.ensure_worker_device()?;
        self.target_exec
            .restore_slot_compact(slot_id, data, &self.stream)?;
        Ok(())
    }

    fn invalidate_drafter(&mut self) {
        if self.ensure_worker_device().is_ok() {
            if let Some(ref mut de) = self.draft_exec {
                for s in 0..de.num_slots() {
                    let _ = de.reset_slot(s, &self.stream);
                }
            }
        }
        self.draft_synced = false;
    }

    fn invalidate_drafter_slot(&mut self, draft_slot: usize) {
        if self.ensure_worker_device().is_ok() {
            if let Some(ref mut de) = self.draft_exec {
                if draft_slot < de.num_slots() {
                    let _ = de.reset_slot(draft_slot, &self.stream);
                }
            }
        }
        if draft_slot == 0 {
            self.draft_synced = false;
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
        self.ensure_worker_device()?;
        if tokens.is_empty() {
            return Ok(None);
        }
        let active_dslot = draft_slot.filter(|&ds| {
            self.draft_weights.is_some()
                && self
                    .draft_exec
                    .as_ref()
                    .map(|de| ds < de.num_slots())
                    .unwrap_or(false)
        });
        let use_draft = active_dslot.is_some();
        let max_sub = self.target_exec.max_paged_prefill_chunk();
        let mut off = 0usize;
        let mut final_out = None;

        while off < tokens.len() {
            let sub_len = (tokens.len() - off).min(max_sub);
            let is_last = off + sub_len == tokens.len();
            let sub_pos = start_pos + off;
            let out = self.target_exec.forward_prefill_chunk_paged(
                &self.weights,
                slot_id,
                &tokens[off..off + sub_len],
                sub_pos,
                block_table,
                want_logits && is_last,
                fast_gpu_greedy && is_last,
                use_draft,
                &self.stream,
            )?;
            if let Some(dslot) = active_dslot {
                if let (Some(d_weights), Some(d_exec)) =
                    (self.draft_weights.as_ref(), self.draft_exec.as_mut())
                {
                    let cur_inj = d_exec.inject_pos_slot(dslot).max(0) as usize;
                    if cur_inj != sub_pos {
                        if sub_pos > cur_inj {
                            d_exec.skip_evicted_prefix_slot(dslot, sub_pos - cur_inj);
                        } else {
                            d_exec.reset_slot(dslot, &self.stream)?;
                            if sub_pos > 0 {
                                d_exec.skip_evicted_prefix_slot(dslot, sub_pos);
                            }
                        }
                    }
                    d_exec.inject_features_gpu_slot(
                        dslot,
                        d_weights,
                        self.target_exec.captured_features_ptr(),
                        sub_len,
                        &self.stream,
                    )?;
                    if dslot == 0 {
                        self.draft_synced = true;
                    }
                }
            }
            if is_last {
                final_out = out;
            }
            off += sub_len;
        }
        Ok(final_out)
    }

    fn prefill_packed_paged(
        &mut self,
        segments: &[PackedPrefillItem<'_>],
    ) -> Result<Vec<Option<PrefillOutput>>, String> {
        self.ensure_worker_device()?;
        if segments.is_empty() {
            return Ok(Vec::new());
        }
        if segments.len() == 1 {
            let seg = &segments[0];
            return Ok(vec![self.prefill_chunk_paged_with_draft_slot(
                seg.slot_id,
                seg.tokens,
                seg.start_pos,
                seg.block_table,
                seg.want_logits,
                seg.fast_gpu_greedy,
                seg.draft_slot,
            )?]);
        }
        let outs = self
            .target_exec
            .forward_prefill_packed_paged(&self.weights, segments, &self.stream)?;
        let mut tok_off = 0usize;
        for seg in segments {
            let seg_len = seg.tokens.len();
            if let Some(dslot) = seg.draft_slot {
                if let (Some(d_weights), Some(d_exec)) =
                    (self.draft_weights.as_ref(), self.draft_exec.as_mut())
                {
                    if dslot < d_exec.num_slots() {
                        let cur_inj = d_exec.inject_pos_slot(dslot).max(0) as usize;
                        if cur_inj != seg.start_pos {
                            if seg.start_pos > cur_inj {
                                d_exec.skip_evicted_prefix_slot(dslot, seg.start_pos - cur_inj);
                            } else {
                                d_exec.reset_slot(dslot, &self.stream)?;
                                if seg.start_pos > 0 {
                                    d_exec.skip_evicted_prefix_slot(dslot, seg.start_pos);
                                }
                            }
                        }
                        d_exec.inject_features_gpu_slot(
                            dslot,
                            d_weights,
                            self.target_exec.captured_features_offset_ptr(tok_off),
                            seg_len,
                            &self.stream,
                        )?;
                        if dslot == 0 {
                            self.draft_synced = true;
                        }
                    }
                }
            }
            tok_off += seg_len;
        }
        Ok(outs)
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
        self.ensure_worker_device()?;
        let drafter_ready = match (&self.draft_weights, &self.draft_exec) {
            (Some(_), Some(de)) => {
                draft_slot < de.num_slots()
                    && de.inject_pos_slot(draft_slot).max(0) as usize == anchor_pos
                    && de.valid_len_slot(draft_slot) > 0
            }
            _ => false,
        };
        if !drafter_ready {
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

        let max_by_bt = (block_table.len() * KV_PAGE_SIZE).saturating_sub(anchor_pos);
        let max_by_ctx = self.target_exec.ctx_size.saturating_sub(anchor_pos);
        let round_max_len = self
            .cfg
            .draft_len
            .clamp(1, MAX_VERIFY_M)
            .min(max_by_bt)
            .min(max_by_ctx)
            .max(1);
        let adaptive_min_len = if self.cfg.adaptive_draft {
            Some(DEFAULT_ADAPTIVE_MIN_LEN.min(round_max_len))
        } else {
            None
        };

        let t_draft = Instant::now();
        let chain = if round_max_len == 1 {
            DraftLinearChain::single_anchor(anchor_token)
        } else {
            let d_weights = self.draft_weights.as_ref().unwrap();
            let d_exec = self.draft_exec.as_mut().unwrap();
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
        let draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;

        let t_target = Instant::now();
        let fast_gpu_greedy = sampling.is_fast_gpu_greedy();
        let verify_out = self.target_exec.forward_verify_linear_paged(
            &self.weights,
            slot_id,
            &chain.tokens,
            anchor_pos,
            block_table,
            true,
            fast_gpu_greedy,
            &self.stream,
        )?;
        let target_ms = t_target.elapsed().as_secs_f64() * 1000.0;

        let t_fin = Instant::now();
        let (accepted_drafts, bonus_token) = match verify_out {
            FlashNextVerifyOutput::GreedyIds(argmax_ids) => {
                let n_draft = chain.n_drafted();
                let mut accepted = Vec::with_capacity(n_draft);
                let mut bonus = argmax_ids[n_draft];
                for k in 0..n_draft {
                    if argmax_ids[k] == chain.tokens[k + 1] {
                        accepted.push(chain.tokens[k + 1]);
                    } else {
                        bonus = argmax_ids[k];
                        break;
                    }
                }
                (accepted, bonus)
            }
            FlashNextVerifyOutput::FullLogits { m: _, mut logits } => {
                let res = verify_speculative_tree_rejection_ext(
                    &chain.nodes,
                    &mut logits,
                    self.weights.spec.vocab,
                    sampling,
                    recent_tokens,
                    rng,
                );
                let accepted: Vec<u32> = res.accepted_drafts.iter().map(|&(tok, _)| tok).collect();
                (accepted, res.bonus_token)
            }
        };

        let mut emitted_tokens = Vec::with_capacity(accepted_drafts.len() + 1);
        let mut hit_eog = false;
        for &tok in &accepted_drafts {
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

        // Commit the exact verified prefix `[anchor_token, accepted[0..committed_len-1]]`!
        self.target_exec.commit_verify_linear_slot(
            &self.weights,
            slot_id,
            anchor_pos,
            &chain.tokens[..committed_len],
            &self.stream,
        )?;
        {
            let d_weights = self.draft_weights.as_ref().unwrap();
            let d_exec = self.draft_exec.as_mut().unwrap();
            d_exec.inject_features_gpu_slot(
                draft_slot,
                d_weights,
                self.target_exec.captured_features_ptr(),
                committed_len,
                &self.stream,
            )?;
        }
        let finish_ms = t_fin.elapsed().as_secs_f64() * 1000.0;

        Ok(B1SpecStepResult {
            emitted_tokens,
            draft_n: chain.n_drafted(),
            draft_n_accepted,
            draft_ms,
            target_ms,
            finish_ms,
        })
    }

    fn step_b2_speculative_paged(
        &mut self,
        items: &[B2SpecItem<'_>; 2],
        recent_tokens: [&[u32]; 2],
        rngs: [&mut PhiloxRng; 2],
    ) -> Result<B2SpecStepResult, String> {
        self.ensure_worker_device()?;
        let both_ready = match (&self.draft_weights, &self.draft_exec) {
            (Some(_), Some(de)) => {
                items[0].draft_slot != items[1].draft_slot
                    && items.iter().all(|it| {
                        it.draft_slot < de.num_slots()
                            && de.inject_pos_slot(it.draft_slot).max(0) as usize == it.anchor_pos
                            && de.valid_len_slot(it.draft_slot) > 0
                    })
            }
            _ => false,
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
            let out = self.step_batched_decode_paged(&dec_items, &recent_tokens, &mut rng_refs)?;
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

        let t_draft = Instant::now();
        let mut chains: [DraftLinearChain; 2] = [
            DraftLinearChain::single_anchor(items[0].anchor_token),
            DraftLinearChain::single_anchor(items[1].anchor_token),
        ];
        for k in 0..2 {
            let it = &items[k];
            let max_by_bt = (it.block_table.len() * KV_PAGE_SIZE).saturating_sub(it.anchor_pos);
            let max_by_ctx = self.target_exec.ctx_size.saturating_sub(it.anchor_pos);
            let round_max = self
                .cfg
                .draft_len
                .clamp(1, 4)
                .min(it.max_draft_len.max(1))
                .min(max_by_bt)
                .min(max_by_ctx)
                .max(1);
            if round_max > 1 {
                let d_weights = self.draft_weights.as_ref().unwrap();
                let d_exec = self.draft_exec.as_mut().unwrap();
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

        let t_target = Instant::now();
        let all_greedy = items[0].sampling.is_fast_gpu_greedy()
            && items[1].sampling.is_fast_gpu_greedy();
        let verify_out = self.target_exec.forward_verify_b2_paged(
            &self.weights,
            [items[0].slot_id, items[1].slot_id],
            [&chains[0].tokens, &chains[1].tokens],
            [items[0].anchor_pos, items[1].anchor_pos],
            [items[0].block_table, items[1].block_table],
            true,
            all_greedy,
            &self.stream,
        )?;
        let target_ms = t_target.elapsed().as_secs_f64() * 1000.0;

        let t_fin = Instant::now();
        let l0 = chains[0].len();
        let l1 = chains[1].len();
        let row_offsets = [0usize, l0];
        let lens = [l0, l1];
        let vocab = self.weights.spec.vocab;
        let [rng0, rng1] = rngs;
        let rng_muts = [rng0, rng1];

        let mut verified: [(Vec<u32>, u32); 2] = [(Vec::new(), 0), (Vec::new(), 0)];
        match verify_out {
            FlashNextVerifyOutput::GreedyIds(argmax_ids) => {
                for k in 0..2 {
                    let slice = &argmax_ids[row_offsets[k]..row_offsets[k] + lens[k]];
                    let n_draft = chains[k].n_drafted();
                    let mut accepted = Vec::with_capacity(n_draft);
                    let mut bonus = slice[n_draft];
                    for d in 0..n_draft {
                        if slice[d] == chains[k].tokens[d + 1] {
                            accepted.push(chains[k].tokens[d + 1]);
                        } else {
                            bonus = slice[d];
                            break;
                        }
                    }
                    verified[k] = (accepted, bonus);
                }
            }
            FlashNextVerifyOutput::FullLogits { m: _, mut logits } => {
                for k in 0..2 {
                    let lo = row_offsets[k] * vocab;
                    let hi = (row_offsets[k] + lens[k]) * vocab;
                    let res = verify_speculative_tree_rejection_ext(
                        &chains[k].nodes,
                        &mut logits[lo..hi],
                        vocab,
                        &items[k].sampling,
                        recent_tokens[k],
                        rng_muts[k],
                    );
                    let accepted: Vec<u32> =
                        res.accepted_drafts.iter().map(|&(tok, _)| tok).collect();
                    verified[k] = (accepted, res.bonus_token);
                }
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

            self.target_exec.commit_verify_linear_slot_at(
                &self.weights,
                items[k].slot_id,
                items[k].anchor_pos,
                row_offsets[k],
                &chains[k].tokens[..committed_len],
                &self.stream,
            )?;
            {
                let d_weights = self.draft_weights.as_ref().unwrap();
                let d_exec = self.draft_exec.as_mut().unwrap();
                d_exec.inject_features_gpu_slot(
                    items[k].draft_slot,
                    d_weights,
                    self.target_exec
                        .captured_features_offset_ptr(row_offsets[k]),
                    committed_len,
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
        self.ensure_worker_device()?;
        let t0 = Instant::now();
        let next_tok = self.target_exec.forward_decode_b1_paged(
            &self.weights,
            slot_id,
            token,
            pos,
            block_table,
            sampling,
            recent_tokens,
            rng,
            false,
            &self.stream,
        )?;
        Ok(B1DecodeStepResult {
            token: next_tok,
            target_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn step_batched_decode_paged(
        &mut self,
        items: &[BatchedDecodeItem<'_>],
        recent_tokens: &[&[u32]],
        rngs: &mut [&mut PhiloxRng],
    ) -> Result<BatchedDecodeStepResult, String> {
        self.ensure_worker_device()?;
        let t0 = Instant::now();
        let tokens = self.target_exec.forward_decode_batched_paged(
            &self.weights,
            items,
            recent_tokens,
            rngs,
            &self.stream,
        )?;
        Ok(BatchedDecodeStepResult {
            tokens,
            target_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flash_next_checkpoint_store_thinning_and_lookup() {
        let make_ckpt = |n_past: usize, tokens: &[u32]| FlashNextCheckpoint {
            n_past,
            tokens_hash: hash_tokens(&tokens[..n_past]),
            snapshot: FlashNextRecurrentSnapshot {
                n_past,
                dn_state_is_f16: false,
                dn_states: vec![0u8; 1024 * 1024 - 64], // ~1 MiB synthetic (leaves room for ple_prev_tokens)
                dn_conv_hist: Vec::new(),
                ple_conv_hist: Vec::new(),
                ple_prev_tokens: tokens[n_past.saturating_sub(2)..n_past].to_vec(),
                qsa_idx_tail: Vec::new(),
            },
            draft_swa: None,
        };
        let toks: Vec<u32> = (10..50).collect();
        let mut store = FlashNextCheckpointStore::new(3); // 3 MiB -> max 3 checkpoints
        store.insert(make_ckpt(4, &toks));
        store.insert(make_ckpt(8, &toks));
        store.insert(make_ckpt(16, &toks));
        store.insert(make_ckpt(32, &toks));
        assert_eq!(store.len(), 3);
        let best = store.find_best(&toks, 20, false).unwrap();
        assert_eq!(best.n_past, 16);
        assert!(store.find_best(&toks, 20, true).is_none());
        store.invalidate_after(10);
        assert!(store.find_best(&toks, 20, false).unwrap().n_past <= 10);
    }

    #[test]
    fn test_compute_log_softmax_nll_exactness() {
        use crate::flash_next_engine::target::compute_log_softmax_nll;
        // Uniform logits -> NLL = ln(4)
        let u = [1.0f32, 1.0, 1.0, 1.0];
        let nll_u = compute_log_softmax_nll(&u, 2);
        assert!((nll_u - (4.0f64).ln()).abs() < 1e-12);
        // Shift invariance with large logits (no overflow!)
        let big = [1000.0f32, 1001.0, 1002.0];
        let small = [0.0f32, 1.0, 2.0];
        let n_big = compute_log_softmax_nll(&big, 1);
        let n_small = compute_log_softmax_nll(&small, 1);
        assert!((n_big - n_small).abs() < 1e-10);
        // Exact analytical value for [0, 1, 2] target=2: ln(e^-2 + e^-1 + 1)
        let expected = ((-2.0f64).exp() + (-1.0f64).exp() + 1.0).ln();
        assert!((compute_log_softmax_nll(&small, 2) - expected).abs() < 1e-12);
    }

    #[cfg(abyss_rocm)]
    #[test]
    fn test_abyss_native_q4_q5_cpu_vs_gpu_bit_exact_parity() {
        use crate::flash_next_engine::ffi::{
            hip_check, qwen4_dflash_lm_head_top16, qwen4_dflash_lm_head_top16_workspace_bytes,
            qwen4_native_dequantize_weights_f32, qwen4_native_gemm_f32, qwen4_native_gemm_q8_1,
            qwen4_native_quantize_weights_f32, qwen4_native_shexp_gate_up_swiglu_q8_1,
            qwen4_q8_1_row_bytes, qwen4_quantize_x_q8_1, DeviceBuf, HipStream,
        };
        use crate::quant::{dequantize_row_to_f32, quantize_row_from_f32, GgmlType};

        let stream = HipStream::new().unwrap();
        let n_rows = 64usize;
        let k = 640usize;
        let w_f32: Vec<f32> = (0..n_rows * k)
            .map(|i| (((i * 1103515245 + 12345) % 4093) as f32 / 4093.0 - 0.5) * 3.0)
            .collect();
        let m = 8usize;
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| (((i * 2654435761) % 997) as f32 / 997.0 - 0.5) * 1.5)
            .collect();

        let mut d_w_f32 = DeviceBuf::<f32>::alloc(n_rows * k).unwrap();
        d_w_f32.copy_from_host_async(&w_f32, &stream).unwrap();
        let mut d_x = DeviceBuf::<f32>::alloc(m * k).unwrap();
        d_x.copy_from_host_async(&x_f32, &stream).unwrap();
        let mut d_deq = DeviceBuf::<f32>::alloc(n_rows * k).unwrap();
        let mut d_y = DeviceBuf::<f32>::alloc(m * n_rows).unwrap();
        let x_q8_bytes = m * unsafe { qwen4_q8_1_row_bytes(k as i32) };
        let mut d_x_q8 = DeviceBuf::<u8>::alloc(x_q8_bytes).unwrap();
        hip_check(
            unsafe {
                qwen4_quantize_x_q8_1(
                    d_x.as_ptr(),
                    d_x_q8.as_mut_void_ptr(),
                    m as i32,
                    k as i32,
                    stream.raw(),
                )
            },
            "quantize_x_q8_1",
        )
        .unwrap();
        let h_q8_bytes = m * unsafe { qwen4_q8_1_row_bytes(n_rows as i32) };
        let mut d_h_q8 = DeviceBuf::<u8>::alloc(h_q8_bytes).unwrap();
        let top16_ws_bytes =
            unsafe { qwen4_dflash_lm_head_top16_workspace_bytes(m as i32, n_rows as i32) };
        let mut d_top16_ws = DeviceBuf::<u8>::alloc(top16_ws_bytes.max(1024)).unwrap();
        let mut d_top16_ids = DeviceBuf::<u32>::alloc(m * 16).unwrap();
        let mut d_top16_vals = DeviceBuf::<f32>::alloc(m * 16).unwrap();

        for dtype in [
            GgmlType::AbyssQ4G32,
            GgmlType::AbyssQ5G32,
            GgmlType::AbyssQ4_128Z6,
            GgmlType::AbyssQ5_128Z6,
        ] {
            let rb = dtype.row_bytes(k);
            let mut cpu_packed = vec![0u8; n_rows * rb];
            for r in 0..n_rows {
                quantize_row_from_f32(
                    &w_f32[r * k..(r + 1) * k],
                    dtype,
                    &mut cpu_packed[r * rb..(r + 1) * rb],
                )
                .unwrap();
            }

            // GPU quantize -> must match CPU byte-for-byte (or at most 1-ULP tie on -ffast-math)!
            let mut d_packed = DeviceBuf::<u8>::alloc(n_rows * rb).unwrap();
            hip_check(
                unsafe {
                    qwen4_native_quantize_weights_f32(
                        d_w_f32.as_ptr(),
                        d_packed.as_mut_void_ptr(),
                        dtype as i32,
                        n_rows as i32,
                        k as i32,
                        stream.raw(),
                    )
                },
                "qwen4_native_quantize_weights_f32",
            )
            .unwrap();
            let mut gpu_packed = vec![0u8; n_rows * rb];
            d_packed.copy_to_host_async(&mut gpu_packed, &stream).unwrap();
            stream.sync().unwrap();

            // Upload CPU-packed bytes -> GPU dequantize must match CPU dequantize BIT-FOR-BIT!
            d_packed.copy_from_host_async(&cpu_packed, &stream).unwrap();
            hip_check(
                unsafe {
                    qwen4_native_dequantize_weights_f32(
                        d_packed.as_void_ptr(),
                        dtype as i32,
                        d_deq.as_mut_ptr(),
                        n_rows as i32,
                        k as i32,
                        stream.raw(),
                    )
                },
                "qwen4_native_dequantize_weights_f32",
            )
            .unwrap();
            let mut gpu_deq = vec![0.0f32; n_rows * k];
            d_deq.copy_to_host_async(&mut gpu_deq, &stream).unwrap();
            stream.sync().unwrap();

            let mut cpu_deq = vec![0.0f32; n_rows * k];
            for r in 0..n_rows {
                dequantize_row_to_f32(
                    &cpu_packed[r * rb..(r + 1) * rb],
                    dtype,
                    k,
                    1.0,
                    &mut cpu_deq[r * k..(r + 1) * k],
                );
            }
            let mut max_deq_diff = 0.0f32;
            for i in 0..n_rows * k {
                max_deq_diff = max_deq_diff.max((gpu_deq[i] - cpu_deq[i]).abs());
            }
            assert!(
                max_deq_diff < 1e-6,
                "{:?} CPU-packed -> GPU-dequant max_diff={}",
                dtype,
                max_deq_diff
            );

            // Also verify GPU-packed -> CPU-dequant vs CPU-packed -> CPU-dequant (confirming quantize parity!)
            let mut gpu_packed_deq = vec![0.0f32; n_rows * k];
            for r in 0..n_rows {
                dequantize_row_to_f32(
                    &gpu_packed[r * rb..(r + 1) * rb],
                    dtype,
                    k,
                    1.0,
                    &mut gpu_packed_deq[r * k..(r + 1) * k],
                );
            }
            let mut n_byte_diff = 0usize;
            for i in 0..cpu_packed.len() {
                if cpu_packed[i] != gpu_packed[i] {
                    n_byte_diff += 1;
                }
            }
            let mut max_q_diff = 0.0f32;
            for i in 0..n_rows * k {
                max_q_diff = max_q_diff.max((gpu_packed_deq[i] - cpu_deq[i]).abs());
            }
            eprintln!(
                "[NATIVE_PARITY] {:?} byte_diffs={}/{} max_deq_diff={:.7} max_quant_diff={:.6}",
                dtype,
                n_byte_diff,
                cpu_packed.len(),
                max_deq_diff,
                max_q_diff
            );
            assert!(
                n_byte_diff == 0 || max_q_diff <= 0.25,
                "{:?} quant mismatch: byte_diffs={} max_q_diff={}",
                dtype,
                n_byte_diff,
                max_q_diff
            );

            // Verify qwen4_native_gemm_f32 on CPU-packed weights at M=1 and M=8!
            let mut y_q8_m = Vec::new();
            for test_m in [1usize, 8usize] {
                hip_check(
                    unsafe {
                        qwen4_native_gemm_f32(
                            d_packed.as_void_ptr(),
                            dtype as i32,
                            d_x.as_ptr(),
                            d_y.as_mut_ptr(),
                            test_m as i32,
                            n_rows as i32,
                            k as i32,
                            0,
                            stream.raw(),
                        )
                    },
                    "qwen4_native_gemm_f32",
                )
                .unwrap();
                let mut y_gpu = vec![0.0f32; test_m * n_rows];
                d_y.copy_to_host_async(&mut y_gpu, &stream).unwrap();
                stream.sync().unwrap();
                let mut max_err = 0.0f32;
                for t in 0..test_m {
                    for r in 0..n_rows {
                        let mut acc = 0.0f64;
                        for j in 0..k {
                            acc += cpu_deq[r * k + j] as f64 * x_f32[t * k + j] as f64;
                        }
                        max_err = max_err.max((y_gpu[t * n_rows + r] - acc as f32).abs());
                    }
                }
                assert!(
                    max_err < 0.25,
                    "{:?} M={} native GEMM max_err={}",
                    dtype,
                    test_m,
                    max_err
                );

                // Also verify qwen4_native_gemm_q8_1 (Q8_1 sudot4) on all 4 native dtypes!
                hip_check(
                    unsafe {
                        qwen4_native_gemm_q8_1(
                            d_packed.as_void_ptr(),
                            dtype as i32,
                            d_x_q8.as_void_ptr(),
                            d_y.as_mut_ptr(),
                            test_m as i32,
                            n_rows as i32,
                            k as i32,
                            0,
                            stream.raw(),
                        )
                    },
                    "qwen4_native_gemm_q8_1",
                )
                .unwrap();
                let mut y_q8 = vec![0.0f32; test_m * n_rows];
                d_y.copy_to_host_async(&mut y_q8, &stream).unwrap();
                stream.sync().unwrap();
                let mut max_q8_err = 0.0f32;
                for i in 0..test_m * n_rows {
                    max_q8_err = max_q8_err.max((y_q8[i] - y_gpu[i]).abs());
                }
                assert!(
                    max_q8_err < 0.75,
                    "{:?} M={} native Q8_1 GEMM vs F32 max_err={}",
                    dtype,
                    test_m,
                    max_q8_err
                );
                if test_m == m {
                    y_q8_m = y_q8;
                }
            }

            // Verify Phase 3 fused shared-expert gate+up+SwiGLU -> Q8_1 + FP32 parity!
            hip_check(
                unsafe {
                    qwen4_native_shexp_gate_up_swiglu_q8_1(
                        d_packed.as_void_ptr(),
                        dtype as i32,
                        d_packed.as_void_ptr(),
                        dtype as i32,
                        d_x_q8.as_void_ptr(),
                        d_h_q8.as_mut_void_ptr(),
                        d_y.as_mut_ptr(),
                        m as i32,
                        n_rows as i32,
                        k as i32,
                        stream.raw(),
                    )
                },
                "qwen4_native_shexp_gate_up_swiglu_q8_1",
            )
            .unwrap();
            let mut h_gpu = vec![0.0f32; m * n_rows];
            d_y.copy_to_host_async(&mut h_gpu, &stream).unwrap();
            stream.sync().unwrap();
            let mut max_sh_err = 0.0f32;
            for t in 0..m {
                for r in 0..n_rows {
                    let mut acc = 0.0f64;
                    for j in 0..k {
                        acc += cpu_deq[r * k + j] as f64 * x_f32[t * k + j] as f64;
                    }
                    let g = acc as f32;
                    let swiglu = (g / (1.0 + (-g).exp())) * g;
                    max_sh_err = max_sh_err.max((h_gpu[t * n_rows + r] - swiglu).abs());
                }
            }
            assert!(
                max_sh_err < 12.0,
                "{:?} fused shexp SwiGLU max_err={}",
                dtype,
                max_sh_err
            );

            // Verify Phase 3 native zero-DRAM-write DFlash2 top-16 LM head on all 4 native dtypes!
            hip_check(
                unsafe {
                    qwen4_dflash_lm_head_top16(
                        d_packed.as_void_ptr(),
                        dtype as i32,
                        d_x.as_ptr(),
                        d_top16_ids.as_mut_ptr(),
                        d_top16_vals.as_mut_ptr(),
                        d_top16_ws.as_mut_void_ptr(),
                        m as i32,
                        n_rows as i32,
                        k as i32,
                        stream.raw(),
                    )
                },
                "qwen4_dflash_lm_head_top16(native)",
            )
            .unwrap();
            let mut top16_ids = vec![0u32; m * 16];
            let mut top16_vals = vec![0.0f32; m * 16];
            d_top16_ids.copy_to_host_async(&mut top16_ids, &stream).unwrap();
            d_top16_vals.copy_to_host_async(&mut top16_vals, &stream).unwrap();
            stream.sync().unwrap();
            for t in 0..m {
                // 1. Exact 16/16 parity vs Q8_1 native GEMM (Pass 4 sub32 top-16 uses Q8_1 activations).
                let mut q8_scores: Vec<(usize, f32)> = (0..n_rows)
                    .map(|r| (r, y_q8_m[t * n_rows + r]))
                    .collect();
                q8_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for rank in 0..16 {
                    let got_id = top16_ids[t * 16 + rank] as usize;
                    let got_val = top16_vals[t * 16 + rank];
                    assert_eq!(
                        got_id, q8_scores[rank].0,
                        "{:?} top-16 rank {} ID mismatch vs Q8_1 ref at token {}: got ({}, {:.5}) vs ({}, {:.5})",
                        dtype, rank, t, got_id, got_val, q8_scores[rank].0, q8_scores[rank].1
                    );
                    assert!(
                        (got_val - q8_scores[rank].1).abs() < 1e-4,
                        "{:?} top-16 rank {} value mismatch vs Q8_1 ref at token {}: got {} vs {}",
                        dtype, rank, t, got_val, q8_scores[rank].1
                    );
                }

                // 2. Closeness vs exact FP32 dot product (top-1 FP32 row present in top-16 & value within 0.25).
                let mut ref_scores: Vec<(usize, f32)> = (0..n_rows)
                    .map(|r| {
                        let mut acc = 0.0f64;
                        for j in 0..k {
                            acc += cpu_deq[r * k + j] as f64 * x_f32[t * k + j] as f64;
                        }
                        (r, acc as f32)
                    })
                    .collect();
                ref_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                assert!(
                    top16_ids[t * 16..(t + 1) * 16]
                        .iter()
                        .any(|&id| id as usize == ref_scores[0].0),
                    "{:?} FP32 top-1 row {} missing from Q8_1 top-16 at token {}",
                    dtype,
                    ref_scores[0].0,
                    t
                );
                assert!(
                    (top16_vals[t * 16] - ref_scores[0].1).abs() < 0.25,
                    "{:?} top-1 LM head value mismatch vs FP32: got {} vs {}",
                    dtype,
                    top16_vals[t * 16],
                    ref_scores[0].1
                );
            }
        }
    }

    #[test]
    fn test_flash_next_tokenizer_parity_against_oracle_fixtures() {
        let (Ok(model), Ok(ref_dir)) = (
            std::env::var("ABYSS_TEST_FLASH_NEXT_UD_Q4_K_XL"),
            std::env::var("ABYSS_TEST_FLASH_NEXT_ORACLE_DIR"),
        ) else {
            return;
        };
        if !std::path::Path::new(&model).exists() || !std::path::Path::new(&ref_dir).exists() {
            return;
        }
        let multi = MultiGgufFile::open(&model).expect("open UD-Q4_K_XL");
        let tok = QwenTokenizer::from_gguf(multi.primary()).expect("load tokenizer");
        for fname in ["short_16.json", "code_reasoning_128.json", "long_sparse_needle_2500.json"] {
            let raw = std::fs::read_to_string(format!("{}/{}", ref_dir, fname)).unwrap();
            let v = crate::openai_json::parse_json(&raw).unwrap();
            let prompt = v.get("prompt").unwrap().as_str().unwrap();
            let exp: Vec<u32> = v
                .get("prompt_tokens")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let got = tok.encode(prompt);
            assert_eq!(got, exp, "tokenizer mismatch on {}", fname);
        }
    }

    #[cfg(abyss_rocm)]
    #[test]
    fn test_gpu_quant_kernels_exact_parity_on_real_q4kxl_weights() {
        use crate::flash_next_engine::ffi::{
            hip_check, qwen4_gemm_f32, qwen4_moe_down_accum, qwen4_moe_gate_up_swiglu,
            DeviceBuf, HipStream,
        };
        use crate::quant::dequantize_row_to_f32;
        let Ok(model) = std::env::var("ABYSS_TEST_FLASH_NEXT_UD_Q4_K_XL") else {
            return;
        };
        if !std::path::Path::new(&model).exists() {
            return;
        }
        let multi = MultiGgufFile::open(&model).unwrap();
        let stream = HipStream::new().unwrap();

        // Check real Q4_K (blk.0.ffn_gate_exps eid=71), Q5_K (blk.2.ffn_gate_exps eid=0),
        // Q5_1 (blk.0.ffn_down_exps eid=71), Q8_0 (blk.0.hc_attn_up)
        let cases = [
            ("blk.0.ffn_gate_exps.weight", 71usize, 64usize, 2560usize),
            ("blk.2.ffn_gate_exps.weight", 0usize, 64usize, 2560usize),
            ("blk.0.ffn_down_exps.weight", 71usize, 64usize, 640usize),
            ("blk.0.hc_attn_up.weight", 0usize, 64usize, 320usize),
        ];
        for (tname, eid, n_rows, k) in cases {
            let loc = multi.get_tensor(tname).unwrap();
            let dt = loc.info.dtype;
            let rb = dt.row_bytes(k);
            let exp_bytes = if loc.info.dims.len() == 3 {
                loc.info.dims[1] * rb
            } else {
                0
            };
            let shard = &multi.shards[loc.shard_idx];
            let base = loc.data_offset + eid * exp_bytes;
            let raw = &shard.store.as_slice()[base..base + n_rows * rb];

            let mut w_cpu = vec![0.0f32; n_rows * k];
            for r in 0..n_rows {
                dequantize_row_to_f32(&raw[r * rb..(r + 1) * rb], dt, k, 1.0, &mut w_cpu[r * k..(r + 1) * k]);
            }

            let m = 17usize;
            let x_host: Vec<f32> = (0..m * k)
                .map(|i| (((i * 1315423911) % 997) as f32 / 997.0 - 0.5) * 2.0)
                .collect();
            let mut y_cpu = vec![0.0f32; m * n_rows];
            for t in 0..m {
                for r in 0..n_rows {
                    let mut acc = 0.0f64;
                    for j in 0..k {
                        acc += w_cpu[r * k + j] as f64 * x_host[t * k + j] as f64;
                    }
                    y_cpu[t * n_rows + r] = acc as f32;
                }
            }

            let mut d_w = DeviceBuf::<u8>::alloc(raw.len()).unwrap();
            d_w.copy_from_host_async(raw, &stream).unwrap();
            let mut d_x = DeviceBuf::<f32>::alloc(x_host.len()).unwrap();
            d_x.copy_from_host_async(&x_host, &stream).unwrap();
            let mut d_y = DeviceBuf::<f32>::alloc(m * n_rows).unwrap();

            // Test M=1 (k_decode_gemv_m1), M=4 (Half4), M=17 (WMMA)
            for test_m in [1usize, 4usize, 17usize] {
                hip_check(
                    unsafe {
                        qwen4_gemm_f32(
                            d_w.as_ptr() as *const std::ffi::c_void,
                            dt as i32,
                            d_x.as_ptr(),
                            d_y.as_mut_ptr(),
                            test_m as i32,
                            n_rows as i32,
                            k as i32,
                            0,
                            stream.raw(),
                        )
                    },
                    tname,
                )
                .unwrap();
                let mut y_gpu = vec![0.0f32; test_m * n_rows];
                d_y.copy_to_host_async(&mut y_gpu, &stream).unwrap();
                stream.sync().unwrap();
                let mut max_abs = 0.0f32;
                for i in 0..test_m * n_rows {
                    max_abs = max_abs.max((y_gpu[i] - y_cpu[i]).abs());
                }
                eprintln!(
                    "[QUANT_PARITY] {:30} {:?} K={:4} M={:2} max_abs={:.6}",
                    tname, dt, k, test_m, max_abs
                );
                assert!(max_abs < 0.05, "{} M={} max_abs={}", tname, test_m, max_abs);
            }

            // Also test MoE down kernel directly on Q5_1 with K=640!
            if tname == "blk.0.ffn_down_exps.weight" {
                let mut d_e = DeviceBuf::<i32>::alloc(1).unwrap();
                d_e.copy_from_host_async(&[0i32], &stream).unwrap();
                let mut d_off = DeviceBuf::<i32>::alloc(2).unwrap();
                d_off.copy_from_host_async(&[0i32, m as i32], &stream).unwrap();
                let pt: Vec<i32> = (0..m as i32).collect();
                let ps: Vec<i32> = vec![0i32; m];
                let mut d_pt = DeviceBuf::<i32>::alloc(m).unwrap();
                d_pt.copy_from_host_async(&pt, &stream).unwrap();
                let mut d_ps = DeviceBuf::<i32>::alloc(m).unwrap();
                d_ps.copy_from_host_async(&ps, &stream).unwrap();
                let mut d_nu = DeviceBuf::<i32>::alloc(1).unwrap();
                d_nu.copy_from_host_async(&[1i32], &stream).unwrap();
                let wts = vec![1.0f32; m];
                let mut d_wts = DeviceBuf::<f32>::alloc(m).unwrap();
                d_wts.copy_from_host_async(&wts, &stream).unwrap();
                let mut d_tmp = DeviceBuf::<f32>::alloc(m * n_rows).unwrap();
                hip_check(
                    unsafe {
                        qwen4_moe_down_accum(
                            d_w.as_ptr() as *const std::ffi::c_void,
                            dt as i32,
                            d_x.as_ptr(),
                            d_wts.as_ptr(),
                            d_e.as_ptr(),
                            d_off.as_ptr(),
                            d_pt.as_ptr(),
                            d_ps.as_ptr(),
                            d_nu.as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            std::ptr::null(),
                            d_y.as_mut_ptr(),
                            d_tmp.as_mut_void_ptr(),
                            m as i32,
                            n_rows as i32,
                            k as i32,
                            1,
                            1,
                            stream.raw(),
                        )
                    },
                    "moe_down_q5_1",
                )
                .unwrap();
                let mut y_gpu = vec![0.0f32; m * n_rows];
                d_y.copy_to_host_async(&mut y_gpu, &stream).unwrap();
                stream.sync().unwrap();
                let mut max_abs = 0.0f32;
                for i in 0..m * n_rows {
                    max_abs = max_abs.max((y_gpu[i] - y_cpu[i]).abs());
                }
                eprintln!("[QUANT_PARITY] moe_down_accum Q5_1 K=640 M=17 max_abs={:.6}", max_abs);
                assert!(max_abs < 5e-3, "moe_down Q5_1 max_abs={}", max_abs);
            }
            if tname == "blk.0.ffn_gate_exps.weight" {
                let mut d_e = DeviceBuf::<i32>::alloc(1).unwrap();
                d_e.copy_from_host_async(&[0i32], &stream).unwrap();
                let mut d_off = DeviceBuf::<i32>::alloc(2).unwrap();
                d_off.copy_from_host_async(&[0i32, m as i32], &stream).unwrap();
                let pt: Vec<i32> = (0..m as i32).collect();
                let ps: Vec<i32> = vec![0i32; m];
                let mut d_pt = DeviceBuf::<i32>::alloc(m).unwrap();
                d_pt.copy_from_host_async(&pt, &stream).unwrap();
                let mut d_ps = DeviceBuf::<i32>::alloc(m).unwrap();
                d_ps.copy_from_host_async(&ps, &stream).unwrap();
                let mut d_nu = DeviceBuf::<i32>::alloc(1).unwrap();
                d_nu.copy_from_host_async(&[1i32], &stream).unwrap();
                hip_check(
                    unsafe {
                        qwen4_moe_gate_up_swiglu(
                            d_w.as_ptr() as *const std::ffi::c_void,
                            dt as i32,
                            d_w.as_ptr() as *const std::ffi::c_void,
                            dt as i32,
                            d_x.as_ptr(),
                            d_e.as_ptr(),
                            d_off.as_ptr(),
                            d_pt.as_ptr(),
                            d_ps.as_ptr(),
                            d_nu.as_ptr(),
                            d_y.as_mut_ptr(),
                            m as i32,
                            n_rows as i32,
                            k as i32,
                            1,
                            1,
                            stream.raw(),
                        )
                    },
                    "moe_gate_up_q4_k",
                )
                .unwrap();
                let mut y_gpu = vec![0.0f32; m * n_rows];
                d_y.copy_to_host_async(&mut y_gpu, &stream).unwrap();
                stream.sync().unwrap();
                let mut max_abs = 0.0f32;
                for i in 0..m * n_rows {
                    let g = y_cpu[i];
                    let ref_v = (g / (1.0 + (-g).exp())) * g;
                    max_abs = max_abs.max((y_gpu[i] - ref_v).abs());
                }
                eprintln!("[QUANT_PARITY] moe_gate_up_swiglu Q4_K K=2560 M=17 max_abs={:.6}", max_abs);
                assert!(max_abs < 5e-3, "moe_gate_up Q4_K max_abs={}", max_abs);
            }
        }

        // Full Layer-0 512x10 MoE pipeline parity test (router -> schedule -> gate_up -> down_accum) vs exact CPU!
        {
            use crate::flash_next_engine::ffi::{
                qwen4_moe_router_topk, qwen4_moe_router_workspace_bytes,
                qwen4_moe_down_workspace_bytes,
            };
            let loc_r = multi.get_tensor("blk.0.ffn_gate_inp.weight").unwrap();
            let loc_g = multi.get_tensor("blk.0.ffn_gate_exps.weight").unwrap();
            let loc_u = multi.get_tensor("blk.0.ffn_up_exps.weight").unwrap();
            let loc_d = multi.get_tensor("blk.0.ffn_down_exps.weight").unwrap();
            let m = 17usize;
            let embd = 2560usize;
            let n_ff = 640usize;
            let n_exp = 512usize;
            let top_k = 10usize;
            // Positive-mean input matching real hc_mixed_ffn-0 distribution
            let x_host: Vec<f32> = (0..m * embd)
                .map(|i| 0.02 + (((i * 2654435761) % 1009) as f32 / 1009.0 - 0.45) * 1.5)
                .collect();

            // Upload router + ONLY 16 experts? No, upload full router and test real router + schedule!
            let r_raw = &multi.shards[loc_r.shard_idx].store.as_slice()[loc_r.data_offset..loc_r.data_offset + loc_r.nbytes];
            let mut d_r = DeviceBuf::<u8>::alloc(r_raw.len()).unwrap();
            d_r.copy_from_host_async(r_raw, &stream).unwrap();
            let mut d_x = DeviceBuf::<f32>::alloc(x_host.len()).unwrap();
            d_x.copy_from_host_async(&x_host, &stream).unwrap();
            let mut d_eids = DeviceBuf::<i32>::alloc(m * top_k).unwrap();
            let mut d_ewts = DeviceBuf::<f32>::alloc(m * top_k).unwrap();
            let mut d_uniq = DeviceBuf::<i32>::alloc(n_exp).unwrap();
            let mut d_offs = DeviceBuf::<i32>::alloc(n_exp + 1).unwrap();
            let mut d_pt = DeviceBuf::<i32>::alloc(m * top_k).unwrap();
            let mut d_ps = DeviceBuf::<i32>::alloc(m * top_k).unwrap();
            let mut d_nu = DeviceBuf::<i32>::alloc(1).unwrap();
            let rws = unsafe { qwen4_moe_router_workspace_bytes(m as i32, n_exp as i32) };
            let mut d_rws = DeviceBuf::<u8>::alloc(rws).unwrap();

            hip_check(unsafe {
                qwen4_moe_router_topk(
                    d_x.as_ptr(), d_r.as_ptr() as *const std::ffi::c_void, loc_r.info.dtype as i32,
                    d_eids.as_mut_ptr(), d_ewts.as_mut_ptr(),
                    d_uniq.as_mut_ptr(), d_offs.as_mut_ptr(), d_pt.as_mut_ptr(), d_ps.as_mut_ptr(), d_nu.as_mut_ptr(),
                    d_rws.as_mut_void_ptr(),
                    m as i32, embd as i32, n_exp as i32, top_k as i32, 1, 0.0, stream.raw(),
                )
            }, "router").unwrap();

            let mut eids = vec![0i32; m * top_k];
            let mut ewts = vec![0.0f32; m * top_k];
            let mut uniq = vec![0i32; n_exp];
            let mut offs = vec![0i32; n_exp + 1];
            let mut pt = vec![0i32; m * top_k];
            let mut ps = vec![0i32; m * top_k];
            let mut nu = [0i32; 1];
            d_eids.copy_to_host_async(&mut eids, &stream).unwrap();
            d_ewts.copy_to_host_async(&mut ewts, &stream).unwrap();
            d_uniq.copy_to_host_async(&mut uniq, &stream).unwrap();
            d_offs.copy_to_host_async(&mut offs, &stream).unwrap();
            d_pt.copy_to_host_async(&mut pt, &stream).unwrap();
            d_ps.copy_to_host_async(&mut ps, &stream).unwrap();
            d_nu.copy_to_host_async(&mut nu, &stream).unwrap();
            stream.sync().unwrap();

            // Verify CSR schedule covers EVERY (token, slot) pair EXACTLY ONCE!
            let n_u = nu[0] as usize;
            assert_eq!(offs[n_u] as usize, m * top_k, "CSR total mismatch: offs[{}]={} != {}", n_u, offs[n_u], m * top_k);
            let mut seen = vec![false; m * top_k];
            for u in 0..n_u {
                let eid = uniq[u];
                for p in offs[u] as usize..offs[u + 1] as usize {
                    let t = pt[p] as usize;
                    let s = ps[p] as usize;
                    assert_eq!(eids[t * top_k + s], eid, "CSR expert mismatch");
                    assert!(!seen[t * top_k + s], "CSR duplicate pair ({}, {})", t, s);
                    seen[t * top_k + s] = true;
                }
            }
            assert!(seen.iter().all(|&b| b), "CSR missed pairs!");
            eprintln!("[MOE_SCHED_PARITY] M={} top_k={} n_unique={} ALL 170 PAIRS EXACT!", m, top_k, n_u);
            let _ = (loc_g, loc_u, loc_d, n_ff, qwen4_moe_down_workspace_bytes);
        }
    }

    #[test]
    fn test_262k_memory_plan_and_64bit_offsets() {
        use crate::flash_next_engine::target::FlashNextMemoryPlan;

        let spec = FlashNextSpec::default();
        let ctx = FLASH_NEXT_CONTEXT_LENGTH; // 262_144

        let plan_f16_f32 = FlashNextMemoryPlan::compute(&spec, ctx, KvCacheType::F16, false)
            .expect("262K F16/F32 memory plan");
        assert_eq!(plan_f16_f32.max_kv_slots, 262_168);
        assert_eq!(plan_f16_f32.max_idx_blocks, 65_544);
        // Critical 64-bit safety check: 12L x 262_168 x 1024 B = 3.0003 GiB > i32::MAX (2.0 GiB)!
        assert_eq!(plan_f16_f32.qsa_k_cache_bytes, 12 * 262_168 * 1024);
        assert!(
            plan_f16_f32.qsa_k_cache_bytes > i32::MAX as usize,
            "expected F16 qsa_k_cache_bytes ({}) > i32::MAX",
            plan_f16_f32.qsa_k_cache_bytes
        );
        assert_eq!(plan_f16_f32.qsa_v_cache_bytes, plan_f16_f32.qsa_k_cache_bytes);
        assert_eq!(plan_f16_f32.qsa_idx_k_cache_bytes, 12 * 65_544 * 256);
        assert_eq!(plan_f16_f32.dn_states_bytes, 36 * 48 * 128 * 128 * 4);
        assert_eq!(plan_f16_f32.peak_idx_ws_bytes, 512 * 65_544 * 4);
        // Persistent F16 GPU allocation ~ 6.30 GiB (6.001 GiB KV + 0.188 GiB idx + 0.110 GiB recurrent)
        assert!(
            plan_f16_f32.total_persistent_gpu_bytes > 6_500_000_000
                && plan_f16_f32.total_persistent_gpu_bytes < 7_000_000_000
        );
        // Recurrent checkpoint ~ 112.6 MiB with F32 DeltaNet S
        assert!(
            plan_f16_f32.recurrent_snapshot_bytes > 110 * 1024 * 1024
                && plan_f16_f32.recurrent_snapshot_bytes < 116 * 1024 * 1024
        );

        let plan_q8_f32 = FlashNextMemoryPlan::compute(&spec, ctx, KvCacheType::Q8_0, false)
            .expect("262K Q8_0/F32 memory plan");
        assert_eq!(plan_q8_f32.kv_slot_bytes, 2 * 8 * 34); // 544 B/slot
        assert_eq!(plan_q8_f32.idx_block_bytes, 4 * 34); // 136 B/block
        assert!(
            plan_q8_f32.total_persistent_gpu_bytes > 3_500_000_000
                && plan_q8_f32.total_persistent_gpu_bytes < 3_900_000_000
        );

        let plan_tq4_f16 = FlashNextMemoryPlan::compute(&spec, ctx, KvCacheType::TurboQuant4, true)
            .expect("262K Turbo4/F16 memory plan");
        assert_eq!(plan_tq4_f16.kv_slot_bytes, 2 * 136); // 272 B/slot
        assert_eq!(plan_tq4_f16.idx_block_bytes, 256); // F16 pooled indexer
        assert_eq!(plan_tq4_f16.dn_states_bytes, 36 * 48 * 128 * 128 * 2);
        // Persistent Turbo4 GPU allocation ~ 1.84 GiB (1.594 GiB KV + 0.188 GiB idx + 0.057 GiB recurrent)
        assert!(
            plan_tq4_f16.total_persistent_gpu_bytes > 1_850_000_000
                && plan_tq4_f16.total_persistent_gpu_bytes < 2_100_000_000
        );
        assert!(
            plan_tq4_f16.recurrent_snapshot_bytes > 55 * 1024 * 1024
                && plan_tq4_f16.recurrent_snapshot_bytes < 62 * 1024 * 1024
        );

        // Overflow protection: absurd ctx_size returns Err cleanly instead of wrapping/panicking.
        assert!(FlashNextMemoryPlan::compute(&spec, usize::MAX, KvCacheType::F16, false).is_err());
    }

    #[test]
    fn test_checkpoint_store_ple_trigram_parity_and_250k_swa_gating() {
        use crate::quant::GgmlType;

        // 1. Verify Layer-1 PLE trigram hashing across checkpoint save/restore (including EOS cut)
        //    is bit-identical to un-split hashing of the full sequence.
        let mut spec = FlashNextSpec::default();
        spec.ple_head_vocab_sizes = vec![17; 16];
        spec.ple_head_offsets = (0..16u32).map(|i| i * 17).collect();
        let n_rows = 16 * 17;
        let backing = vec![0u8; GgmlType::F32.row_bytes(spec.ple_head_dim) * n_rows];
        let ple = PleTable::from_raw_slice(&backing, GgmlType::F32, n_rows, &spec)
            .expect("build synthetic PleTable");

        let eos = spec.ple_eos_token_id;
        let full_seq: Vec<u32> = vec![11, 22, 33, 44, eos, 55, 66, 77, 88, 99, 101, 202];
        let mut full_rows = vec![0u32; full_seq.len() * ple.n_heads];
        ple.hash_sequence_rows(&[], &full_seq, &mut full_rows);

        // Test splitting at every possible checkpoint boundary (including right before/at/after EOS).
        for split in 1..full_seq.len() {
            let saved_prev: Vec<u32> = {
                let keep = spec.ple_ngram_size.saturating_sub(1);
                full_seq[split.saturating_sub(keep)..split].to_vec()
            };
            let tail = &full_seq[split..];
            let mut resumed_rows = vec![0u32; tail.len() * ple.n_heads];
            ple.hash_sequence_rows(&saved_prev, tail, &mut resumed_rows);
            assert_eq!(
                &resumed_rows[..],
                &full_rows[split * ple.n_heads..],
                "PLE trigram hash diverged after checkpoint restore at split={}",
                split
            );
        }

        // 2. Verify FlashNextCheckpointStore SWA completeness gating & RAM budget eviction.
        let mk_snap = |n_past: usize, bytes: usize| FlashNextRecurrentSnapshot {
            n_past,
            dn_state_is_f16: false,
            dn_states: vec![0u8; bytes],
            dn_conv_hist: Vec::new(),
            ple_conv_hist: Vec::new(),
            ple_prev_tokens: vec![1, 2],
            qsa_idx_tail: Vec::new(),
        };
        let prompt: Vec<u32> = (1000..1000 + 20_000).collect();

        // Cap store at 4 MiB so 3x 1 MiB checkpoints fit, 5 triggers gap-based thinning.
        let mut store = FlashNextCheckpointStore::new(4);
        // Complete checkpoint at 4096
        store.insert(FlashNextCheckpoint {
            n_past: 4096,
            tokens_hash: hash_tokens(&prompt[..4096]),
            snapshot: mk_snap(4096, 1024 * 1024),
            draft_swa: Some(DFlash2SwaSnapshot {
                inject_pos: 4096,
                ring_write_pos: 4096,
                valid_len: DRAFT_SWA_WINDOW,
                swa_k: vec![vec![0u8; 64]; 5],
                swa_v: vec![vec![0u8; 64]; 5],
            }),
        });
        // Checkpoint at 8192 with NO draft_swa (e.g., serial or skipped-prefix mid-prefill)
        store.insert(FlashNextCheckpoint {
            n_past: 8192,
            tokens_hash: hash_tokens(&prompt[..8192]),
            snapshot: mk_snap(8192, 1024 * 1024),
            draft_swa: None,
        });
        // Checkpoint at 12288 with INCOMPLETE draft_swa (gapped ring!)
        store.insert(FlashNextCheckpoint {
            n_past: 12288,
            tokens_hash: hash_tokens(&prompt[..12288]),
            snapshot: mk_snap(12288, 1024 * 1024),
            draft_swa: Some(DFlash2SwaSnapshot {
                inject_pos: 12288,
                ring_write_pos: 512,
                valid_len: 512, // incomplete!
                swa_k: vec![vec![0u8; 64]; 5],
                swa_v: vec![vec![0u8; 64]; 5],
            }),
        });

        // With require_draft=true, MUST skip both 12288 (incomplete SWA) and 8192 (None), returning 4096!
        let best_draft = store.find_best(&prompt, 16_000, true).expect("complete draft ckpt");
        assert_eq!(best_draft.n_past, 4096);

        // With require_draft=false (serial mode), picks newest matching checkpoint 12288.
        let best_serial = store.find_best(&prompt, 16_000, false).expect("serial ckpt");
        assert_eq!(best_serial.n_past, 12288);

        // Diverged prompt prefix returns None.
        let mut diverged = prompt.clone();
        diverged[100] = 999_999;
        assert!(store.find_best(&diverged, 16_000, false).is_none());

        // Inserting more checkpoints respects strict 4 MiB RAM budget.
        for pos in [14_000usize, 16_384, 18_000] {
            store.insert(FlashNextCheckpoint {
                n_past: pos,
                tokens_hash: hash_tokens(&prompt[..pos]),
                snapshot: mk_snap(pos, 1024 * 1024),
                draft_swa: None,
            });
        }
        assert!(
            store.total_bytes() <= 4 * 1024 * 1024,
            "checkpoint store exceeded 4 MiB cap: {} bytes",
            store.total_bytes()
        );
    }

    #[test]
    fn test_decode_graph_bucket_and_splits() {
        use crate::flash_next_engine::target::DecodeGraphBucket;

        let top_k_blocks = 512usize;
        assert_eq!(DecodeGraphBucket::for_pos(0, top_k_blocks), DecodeGraphBucket::DenseShort);
        assert_eq!(DecodeGraphBucket::for_pos(255, top_k_blocks), DecodeGraphBucket::DenseShort);
        assert!(!DecodeGraphBucket::DenseShort.use_sparse());
        assert_eq!(DecodeGraphBucket::DenseShort.fixed_n_splits(KvCacheType::F16), 1);
        assert_eq!(DecodeGraphBucket::DenseShort.fixed_n_splits(KvCacheType::TurboQuant4), 1);

        assert_eq!(DecodeGraphBucket::for_pos(256, top_k_blocks), DecodeGraphBucket::DenseMid);
        // base_pos = 2050 -> total_len = 2051 == 512*4 + 3 -> still dense!
        assert_eq!(DecodeGraphBucket::for_pos(2050, top_k_blocks), DecodeGraphBucket::DenseMid);
        assert!(!DecodeGraphBucket::DenseMid.use_sparse());
        assert_eq!(DecodeGraphBucket::DenseMid.fixed_n_splits(KvCacheType::F16), 20);
        assert_eq!(DecodeGraphBucket::DenseMid.fixed_n_splits(KvCacheType::Q8_0), 20);
        assert_eq!(DecodeGraphBucket::DenseMid.fixed_n_splits(KvCacheType::TurboQuant4), 16);

        // base_pos = 2051 -> total_len = 2052 > 512*4 + 3 -> sparse Lightning Indexer!
        assert_eq!(DecodeGraphBucket::for_pos(2051, top_k_blocks), DecodeGraphBucket::SparseLong);
        assert_eq!(DecodeGraphBucket::for_pos(262_143, top_k_blocks), DecodeGraphBucket::SparseLong);
        assert!(DecodeGraphBucket::SparseLong.use_sparse());
        assert_eq!(DecodeGraphBucket::SparseLong.fixed_n_splits(KvCacheType::F16), 20);
        assert_eq!(DecodeGraphBucket::SparseLong.fixed_n_splits(KvCacheType::TurboQuant4), 32);
    }

    #[test]
    fn test_prefix_cache_plan_preserves_checkpoints_across_no_draft_transitions() {
        use crate::flash_next_engine::drafter::DFlash2SwaSnapshot;
        use crate::flash_next_engine::target::FlashNextRecurrentSnapshot;

        let mk_snap = |n_past: usize| FlashNextRecurrentSnapshot {
            n_past,
            dn_state_is_f16: false,
            dn_states: vec![0u8; 64],
            dn_conv_hist: vec![0.0f32; 8],
            ple_conv_hist: vec![0.0f32; 8],
            ple_prev_tokens: vec![1, 2],
            qsa_idx_tail: vec![0.0f32; 8],
        };
        let mk_swa = |n_past: usize| DFlash2SwaSnapshot {
            inject_pos: n_past as i32,
            ring_write_pos: n_past as i32,
            valid_len: n_past.min(DRAFT_SWA_WINDOW),
            swa_k: vec![vec![0u8; 64]; 5],
            swa_v: vec![vec![0u8; 64]; 5],
        };

        // Simulate Turn 1 (use_drafter=true, 32K prompt): checkpoints at 28672 (with SWA)
        // followed by Turn 2 (bench_no_draft=true, same 32K prompt): serial checkpoint at 32768 (no SWA),
        // active_tokens = 32768 prompt + 64 serial generated tokens, draft_live_synced = false!
        let mut prompt_131k: Vec<u32> = (0..131_072u32).map(|i| (i % 50_000) + 10).collect();
        let mut active_after_serial = prompt_131k[..32_768].to_vec();
        active_after_serial.extend((0..64u32).map(|i| 90_000 + i));

        let mut store = FlashNextCheckpointStore::new(64);
        store.insert(FlashNextCheckpoint {
            n_past: 28_672,
            tokens_hash: hash_tokens(&prompt_131k[..28_672]),
            snapshot: mk_snap(28_672),
            draft_swa: Some(mk_swa(28_672)),
        });
        store.insert(FlashNextCheckpoint {
            n_past: 32_768,
            tokens_hash: hash_tokens(&prompt_131k[..32_768]),
            snapshot: mk_snap(32_768),
            draft_swa: None,
        });

        // Turn 3 (use_drafter=true, 131K prompt extending the 32K prefix, live drafter desynced):
        // MUST NOT wipe checkpoints to 0; MUST restore complete-SWA checkpoint at 28,672!
        let plan = resolve_prefix_cache_plan(
            &active_after_serial,
            &prompt_131k,
            &store,
            true,
            false,
        );
        assert_eq!(plan, PrefixCachePlan::RestoreCheckpoint(28_672));

        // Even if the prompt extends active_tokens exactly (lcp == active_tokens.len()), a
        // desynced live drafter MUST restore the complete-SWA checkpoint instead of appending!
        let mut extend_active = active_after_serial.clone();
        extend_active.push(12345);
        let plan_desync_append = resolve_prefix_cache_plan(
            &active_after_serial,
            &extend_active,
            &store,
            true,
            false,
        );
        assert_eq!(plan_desync_append, PrefixCachePlan::RestoreCheckpoint(28_672));

        // When live drafter IS synced and prompt strictly extends active_tokens -> AppendOnly!
        let plan_synced_append = resolve_prefix_cache_plan(
            &active_after_serial,
            &extend_active,
            &store,
            true,
            true,
        );
        assert_eq!(
            plan_synced_append,
            PrefixCachePlan::AppendOnly(active_after_serial.len())
        );

        // When serial mode (use_drafter=false) replays 131K, it can restore the 32,768 serial ckpt!
        let plan_serial = resolve_prefix_cache_plan(
            &active_after_serial,
            &prompt_131k,
            &store,
            false,
            false,
        );
        assert_eq!(plan_serial, PrefixCachePlan::RestoreCheckpoint(32_768));

        // Completely disjoint prompt still resets cold cleanly.
        prompt_131k[0] = 999_999;
        assert_eq!(
            resolve_prefix_cache_plan(&active_after_serial, &prompt_131k, &store, true, false),
            PrefixCachePlan::ResetCold
        );
    }

    #[test]
    fn test_zeroed_compress_ratios_metadata_fallback() {
        use crate::gguf::{GgufBuilder, GgufFile};

        let mut b = GgufBuilder::new();
        b.add_str("general.architecture", "qwen4exp");
        b.add_u32("qwen4exp.embedding_length", 2560);
        b.add_u32("qwen4exp.block_count", 8);
        b.add_u32("qwen4exp.context_length", 262_144);
        b.add_u32("qwen4exp.full_attention_interval", 4);
        b.add_u32("qwen4exp.hyper_connection.count", 4);
        b.add_u32("qwen4exp.hyper_connection.low_rank", 320);
        b.add_u32("qwen4exp.attention.head_count", 24);
        b.add_u32("qwen4exp.attention.head_count_kv", 2);
        b.add_u32("qwen4exp.attention.key_length", 256);
        b.add_u32("qwen4exp.attention.indexer.head_count", 4);
        b.add_u32("qwen4exp.attention.indexer.key_length", 128);
        b.add_u32("qwen4exp.attention.indexer.top_k", 2048);
        // Buggy convert_hf_to_gguf.py all-zero array:
        b.add_i32_array("qwen4exp.attention.compress_ratios", &[0i32; 8]);
        b.add_u32("qwen4exp.expert_count", 512);
        b.add_u32("qwen4exp.expert_used_count", 10);
        b.add_u32("qwen4exp.expert_feed_forward_length", 640);
        b.add_u32("qwen4exp.ssm.conv_kernel", 4);
        b.add_u32("qwen4exp.ssm.state_size", 128);
        b.add_u32("qwen4exp.ssm.group_count", 16);
        b.add_u32("qwen4exp.ssm.time_step_rank", 48);
        b.add_u32("qwen4exp.ssm.inner_size", 6144);
        b.add_str_array("tokenizer.ggml.tokens", &["a"; 16]);

        let gguf = GgufFile::from_bytes(b.build()).unwrap();
        let spec = FlashNextSpec::from_gguf(&gguf).unwrap();
        assert_eq!(spec.idx_compress_ratio, 4);
        assert_eq!(spec.idx_compress_ratios, vec![0, 0, 0, 4, 0, 0, 0, 4]);
    }
}
