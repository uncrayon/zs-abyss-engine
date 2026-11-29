//! Clean-slate, 100%-isolated ROCm/gfx1151 engine module for
//! `thinkingmachines/Inkling-2-Mini` (`inkling2_loop` / `inkling2`).
//!
//! Architecture summary (`Inkling-2-Mini`):
//! - 24 physical layers -> 48 logical layer visits:
//!   * Prelude `L0..5` (6 layers, 1×)
//!   * Looped Core `L6..17` (12 layers, `num_passes = 3` -> 36 visits, rank-64 cross-pass controllers on passes 1 & 2)
//!   * Coda `L18..23` (6 layers, 1×)
//! - Hybrid 5:1 attention: 20 physical SWA layers (`window = 1024`) + 4 physical Full layers (`[5, 11, 17, 23]`)
//!   -> 40 logical SWA + 8 logical Full KV/conv slots.
//! - NO RoPE: learned relative-position bias (`d_rel = 16`, `rel_extent = 1024`), log-position scaling
//!   on Full layers (`tau = 1 + 0.1 * ln(max(1, (pos + 1) / 8192))`), L2 clipping (`Q/K <= 22.6274`,
//!   `R <= 8.0`), parameterless RMSNorm on V, per-query attention sinks, sigmoid output gate.
//! - 4 short causal convolutions per layer (`k = 4`, 3-token ring state per logical slot `0..47`),
//!   plus input-dependent per-head dynamic taps on Full layers (`k_sconv`, `v_sconv`).
//! - Block Attention Residuals (`block_size = 6`) + 128×top-8 SITU MoE (`d_ff = 1152`,
//!   `4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25)`, sigmoid router `route_scale = 8.0`).
//! - Untied padded embed/unembed (`201,024` padded / `200,058` unpadded), `final_logit_softcap = 30.0`.

pub mod drafter;
pub mod ffi;
pub mod residency;
pub mod target;
pub mod tokenizer_chat;

use crate::engine::{EngineConfig, GenerationRequest};
use crate::gguf::{discover_gguf_shards, GgufFile, GgufValue, MultiGgufFile};
use crate::inkling_engine::drafter::{
    InklingDFlash2Executor, InklingDFlash2SwaSnapshot, InklingDraftLinearChain, InklingDraftWeights,
    DEFAULT_ADAPTIVE_MIN_LEN, DEFAULT_ADAPTIVE_MIN_PROB, DRAFT_SWA_WINDOW,
};
use crate::inkling_engine::ffi::{rocm_device_available, set_device, HipEvent, HipStream};
use crate::inkling_engine::target::{
    kv_type_to_inkling_code, resolve_prefill_chunk_size, InklingRecurrentSnapshot,
    InklingTargetExecutor, DEFAULT_INKLING_EXTRACT_LAYERS, MAX_VERIFY_M,
};
use crate::openai_json::JsonValue;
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
use crate::tokenizer::{ReasoningEffort, Utf8StreamDecoder};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub use drafter::{
    build_bellman_optimal_linear_chain, build_greedy_linear_chain, is_inkling_dflash2_gguf,
    InklingDraftSpec,
};

pub use residency::{
    audit_inkling_tensors, compute_shard_page_aligned_spans, include_inkling_gpu_tensor,
    GpuResidentMultiGguf, GpuTensor, HostEmbeddingTable, InklingAttnNorm, InklingLayerWeights,
    InklingLoopLayerWeights, InklingTensorAudit, InklingWeights, MappedShardSpan,
};
pub use target::{
    compute_log_softmax_nll, InklingDecodeGraphBucket, InklingMemoryPlan, InklingProfileStage,
    InklingStageProfiler, InklingVerifyOutput, DEFAULT_PREFILL_CHUNK, MAX_PREFILL_CHUNK,
};
pub use tokenizer_chat::{
    parse_inkling_output, render_inkling_chat_prompt, InklingChatRenderOptions, InklingParsedOutput,
    InklingParsedToolCall, InklingReasoningEffort, InklingRenderedPrompt, InklingStreamEvent,
    InklingStreamParser, InklingTokenizer, INKLING_TOKEN_BEGIN_OF_TEXT,
    INKLING_TOKEN_CONTENT_IMAGE, INKLING_TOKEN_CONTENT_INVOKE_TOOL_JSON,
    INKLING_TOKEN_CONTENT_INVOKE_TOOL_TEXT, INKLING_TOKEN_CONTENT_MODEL_END_SAMPLING,
    INKLING_TOKEN_CONTENT_TEXT, INKLING_TOKEN_CONTENT_THINKING, INKLING_TOKEN_CONTENT_TOOL_ERROR,
    INKLING_TOKEN_CONTENT_XML, INKLING_TOKEN_DFLASH_MASK, INKLING_TOKEN_ENDOFTEXT,
    INKLING_TOKEN_END_MESSAGE, INKLING_TOKEN_EOS, INKLING_TOKEN_IMAGE_PLACEHOLDER,
    INKLING_TOKEN_MESSAGE_MODEL, INKLING_TOKEN_MESSAGE_SYSTEM, INKLING_TOKEN_MESSAGE_TOOL,
    INKLING_TOKEN_MESSAGE_USER, INKLING_TOKEN_PAD,
};

// Default Inkling-2-Mini (`inkling2_loop`) architectural constants.
pub const INKLING_ARCH: &str = "inkling2";
pub const INKLING_LOOP_ARCH: &str = "inkling2_loop";

pub const INKLING_HIDDEN: usize = 2304;
pub const INKLING_N_LAYERS: usize = 24;
pub const INKLING_LOOP_START: usize = 6;
pub const INKLING_LOOP_END: usize = 18;
pub const INKLING_NUM_PASSES: usize = 3;
pub const INKLING_LOOP_GATE_RANK: usize = 64;
pub const INKLING_N_LOGICAL_LAYERS: usize = 48;

pub const INKLING_N_HEAD: usize = 24;
pub const INKLING_N_HEAD_KV: usize = 8;
pub const INKLING_HEAD_DIM: usize = 128;
pub const INKLING_D_REL: usize = 16;
pub const INKLING_REL_EXTENT: usize = 1024;
pub const INKLING_SWA_WINDOW: usize = 1024;
pub const INKLING_ATTN_RES_BLOCK_SIZE: usize = 6;
pub const INKLING_SCONV_KERNEL: usize = 4;

pub const INKLING_N_EXPERTS: usize = 128;
pub const INKLING_N_EXPERTS_USED: usize = 8;
pub const INKLING_MOE_FF: usize = 1152;
pub const INKLING_ROUTE_SCALE: f32 = 8.0;
pub const INKLING_SITU_BETA: f32 = 4.0;
pub const INKLING_SITU_LINEAR_BETA: f32 = 25.0;

pub const INKLING_QK_CLIP: f32 = 22.627_417; // 16 * sqrt(2)
pub const INKLING_REL_CLIP: f32 = 8.0;
pub const INKLING_LOG_SCALE_FLOOR: usize = 8192;
pub const INKLING_LOG_SCALE_ALPHA: f32 = 0.1;
pub const INKLING_FINAL_LOGIT_SOFTCAP: f32 = 30.0;
pub const INKLING_RMS_NORM_EPS: f32 = 1e-6;
pub const INKLING_EXPERT_WEIGHTS_NORM_EPS: f32 = 1e-20;

pub const INKLING_VOCAB_PADDED: usize = 201_024;
pub const INKLING_VOCAB_UNPADDED: usize = 200_058;
pub const INKLING_CONTEXT_LENGTH: usize = 1_048_576;
pub const INKLING_FULL_LAYERS: [usize; 4] = [5, 11, 17, 23];

/// Cross-pass loop controller slot indices matching `llama.cpp`'s `LOOP_CTRL_*`.
pub const LOOP_CTRL_Q: usize = 0;
pub const LOOP_CTRL_K: usize = 1;
pub const LOOP_CTRL_V: usize = 2;
pub const LOOP_CTRL_FFN: usize = 3;
pub const LOOP_CTRL_COUNT: usize = 4;

/// One logical layer visit in the unrolled execution order of `Inkling-2-Mini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingLogicalVisit {
    /// Execution order index (`0..n_logical_layers`, `0..48` for Inkling-2-Mini).
    pub step: usize,
    /// Cache slot index (`il` in `inkling2-loop.cpp`):
    /// - Prelude `0..6` -> `0..6`
    /// - Core pass 0 `6..18` -> `6..18`
    /// - Core pass 1 `6..18` -> `24..36`
    /// - Core pass 2 `6..18` -> `36..48`
    /// - Coda `18..24` -> `18..24`
    pub cache_slot: usize,
    /// Physical weight layer index (`ip` in `0..n_layers`, `0..24`).
    pub phys_layer: usize,
    /// Loop pass index (`0` for prelude, core pass 0, and coda; `1..num_passes` for core passes 1+).
    pub pass: usize,
    /// `true` if this layer uses sliding-window attention (`window = swa_window`).
    pub is_swa: bool,
    /// `true` if cross-pass message mixing + rank-64 controllers apply (`pass > 0` in looped core).
    pub has_loop_ctrl: bool,
    /// `true` if `phys_layer % attn_res_block_size == 0` (pushes `inpSA` into block bank).
    pub starts_new_res_block: bool,
    /// `true` if this step begins a fresh loop pass (`pass > 0 && phys_layer == loop_start`),
    /// where `cur` & `blocks` reset to prelude outputs and `bank` is captured from the prior pass.
    pub resets_for_next_pass: bool,
}

/// Full architectural specification for `Inkling-2` / `Inkling-2-Mini` (`inkling2` / `inkling2_loop`),
/// parsed cleanly from GGUF metadata matching `llama.cpp/src/models/inkling2.cpp` + `inkling2-loop.cpp`.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingSpec {
    pub arch: String,
    pub hidden_size: usize,
    /// Number of unique physical layers (`24` for Inkling-2-Mini).
    pub n_layers: usize,
    pub context_length: usize,

    // Attention geometry (per physical layer; uniform `24Q / 8KV / D=128` on Inkling-2-Mini)
    pub n_head: Vec<usize>,
    pub n_head_kv: Vec<usize>,
    pub head_dim: usize,
    pub head_dim_swa: usize,

    // Hybrid SWA / Full schedule
    pub swa_window: usize,
    pub is_swa: Vec<bool>,

    // Relative-position bias & Full-attn log-position scaling (NO RoPE!)
    pub d_rel: usize,
    pub rel_extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,

    // Norms, Block-AttnRes, and Short Causal Convolutions
    pub rms_norm_eps: f32,
    pub attn_res_block_size: usize,
    pub sconv_kernel: usize,

    // 128×top-8 SITU MoE
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub moe_ff: Vec<usize>,
    pub route_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,

    // Vocab & output softcapping
    pub final_logit_softcap: f32,
    pub vocab_padded: usize,
    pub vocab_unpadded: usize,

    // Looped-core parameters (`inkling2_loop`)
    pub is_looped: bool,
    pub loop_start: usize,
    pub loop_end: usize,
    pub num_passes: usize,
    pub loop_gate_rank: usize,
    pub loop_varying: bool,
}

impl Default for InklingSpec {
    fn default() -> Self {
        let is_swa = (0..INKLING_N_LAYERS)
            .map(|i| !INKLING_FULL_LAYERS.contains(&i))
            .collect();
        Self {
            arch: INKLING_LOOP_ARCH.to_string(),
            hidden_size: INKLING_HIDDEN,
            n_layers: INKLING_N_LAYERS,
            context_length: INKLING_CONTEXT_LENGTH,
            n_head: vec![INKLING_N_HEAD; INKLING_N_LAYERS],
            n_head_kv: vec![INKLING_N_HEAD_KV; INKLING_N_LAYERS],
            head_dim: INKLING_HEAD_DIM,
            head_dim_swa: INKLING_HEAD_DIM,
            swa_window: INKLING_SWA_WINDOW,
            is_swa,
            d_rel: INKLING_D_REL,
            rel_extent: INKLING_REL_EXTENT,
            qk_clip: INKLING_QK_CLIP,
            rel_clip: INKLING_REL_CLIP,
            log_scale_floor: INKLING_LOG_SCALE_FLOOR,
            log_scale_alpha: INKLING_LOG_SCALE_ALPHA,
            rms_norm_eps: INKLING_RMS_NORM_EPS,
            attn_res_block_size: INKLING_ATTN_RES_BLOCK_SIZE,
            sconv_kernel: INKLING_SCONV_KERNEL,
            n_experts: INKLING_N_EXPERTS,
            n_experts_used: INKLING_N_EXPERTS_USED,
            moe_ff: vec![INKLING_MOE_FF; INKLING_N_LAYERS],
            route_scale: INKLING_ROUTE_SCALE,
            situ_beta: INKLING_SITU_BETA,
            situ_linear_beta: INKLING_SITU_LINEAR_BETA,
            final_logit_softcap: INKLING_FINAL_LOGIT_SOFTCAP,
            vocab_padded: INKLING_VOCAB_PADDED,
            vocab_unpadded: INKLING_VOCAB_UNPADDED,
            is_looped: true,
            loop_start: INKLING_LOOP_START,
            loop_end: INKLING_LOOP_END,
            num_passes: INKLING_NUM_PASSES,
            loop_gate_rank: INKLING_LOOP_GATE_RANK,
            loop_varying: false,
        }
    }
}

fn get_usize_array_or_scalar(
    meta: &HashMap<String, GgufValue>,
    key: &str,
    n_layers: usize,
) -> Result<Vec<usize>, String> {
    let val = meta
        .get(key)
        .ok_or_else(|| format!("Missing GGUF metadata key '{}'", key))?;
    match val {
        GgufValue::Array(arr) => {
            if arr.len() < n_layers {
                return Err(format!(
                    "GGUF key '{}' array len {} < n_layers {}",
                    key,
                    arr.len(),
                    n_layers
                ));
            }
            let mut out = Vec::with_capacity(n_layers);
            for (idx, item) in arr[..n_layers].iter().enumerate() {
                let v = item.as_usize().ok_or_else(|| {
                    format!("GGUF key '{}'[{}] is not a valid non-negative integer", key, idx)
                })?;
                out.push(v);
            }
            Ok(out)
        }
        other => {
            let v = other
                .as_usize()
                .ok_or_else(|| format!("GGUF key '{}' is not a valid non-negative integer", key))?;
            Ok(vec![v; n_layers])
        }
    }
}

fn get_bool_array(
    meta: &HashMap<String, GgufValue>,
    key: &str,
    n_layers: usize,
) -> Result<Vec<bool>, String> {
    let val = meta
        .get(key)
        .ok_or_else(|| format!("Missing GGUF metadata key '{}'", key))?;
    match val {
        GgufValue::Array(arr) => {
            if arr.len() != n_layers {
                return Err(format!(
                    "GGUF key '{}' array len {} != n_layers {}",
                    key,
                    arr.len(),
                    n_layers
                ));
            }
            let mut out = Vec::with_capacity(n_layers);
            for (idx, item) in arr.iter().enumerate() {
                let b = item
                    .as_bool()
                    .or_else(|| item.as_u32().map(|x| x != 0))
                    .ok_or_else(|| format!("GGUF key '{}'[{}] is not a valid bool", key, idx))?;
                out.push(b);
            }
            Ok(out)
        }
        _ => Err(format!("GGUF key '{}' must be a bool array", key)),
    }
}

impl InklingSpec {
    /// Parses `InklingSpec` from a primary GGUF header.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab_hint = gguf
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied());
        Self::from_metadata(&gguf.metadata, vocab_hint)
    }

    /// Parses `InklingSpec` from a single- or multi-shard GGUF file.
    pub fn from_multi_gguf(multi: &MultiGgufFile) -> Result<Self, String> {
        let vocab_hint = multi
            .get_tensor("token_embd.weight")
            .and_then(|t| t.info.dims.get(1).copied());
        Self::from_metadata(multi.metadata(), vocab_hint)
    }

    /// Parses `InklingSpec` from GGUF metadata, supporting both `"inkling2_loop"` and `"inkling2"`.
    pub fn from_metadata(
        meta: &HashMap<String, GgufValue>,
        vocab_hint: Option<usize>,
    ) -> Result<Self, String> {
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Missing 'general.architecture' in GGUF metadata".to_string())?;
        if arch != INKLING_LOOP_ARCH && arch != INKLING_ARCH {
            return Err(format!(
                "Expected GGUF architecture '{}' or '{}', got '{}'",
                INKLING_LOOP_ARCH, INKLING_ARCH, arch
            ));
        }

        // Helper accepting `{arch}.<suffix>` (standard llama.cpp) and falling back to
        // `inkling2.<suffix>` if an external exporter used the base prefix.
        let get_val = |suffix: &str| -> Option<&GgufValue> {
            let k1 = format!("{}.{}", arch, suffix);
            meta.get(&k1).or_else(|| {
                if arch != INKLING_ARCH {
                    meta.get(&format!("{}.{}", INKLING_ARCH, suffix))
                } else {
                    None
                }
            })
        };
        let req_usize = |suffix: &str| -> Result<usize, String> {
            get_val(suffix)
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("Missing or invalid GGUF key '{}.{}'", arch, suffix))
        };
        let req_f32 = |suffix: &str| -> Result<f32, String> {
            get_val(suffix)
                .and_then(|v| v.as_f32())
                .ok_or_else(|| format!("Missing or invalid GGUF key '{}.{}'", arch, suffix))
        };

        let hidden_size = req_usize("embedding_length")?;
        let n_layers = req_usize("block_count")?;
        if hidden_size == 0 || n_layers == 0 {
            return Err(format!(
                "inkling2: invalid hidden_size={} or n_layers={}",
                hidden_size, n_layers
            ));
        }

        let context_length = get_val("context_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(INKLING_CONTEXT_LENGTH);

        let key_with_fallback = |suffix: &str| -> String {
            let k1 = format!("{}.{}", arch, suffix);
            if meta.contains_key(&k1) {
                k1
            } else {
                format!("{}.{}", INKLING_ARCH, suffix)
            }
        };

        let n_head = get_usize_array_or_scalar(meta, &key_with_fallback("attention.head_count"), n_layers)?;
        let n_head_kv =
            get_usize_array_or_scalar(meta, &key_with_fallback("attention.head_count_kv"), n_layers)?;
        let head_dim = req_usize("attention.key_length")?;
        if let Some(v_dim) = get_val("attention.value_length").and_then(|v| v.as_usize()) {
            if v_dim != head_dim {
                return Err(format!(
                    "inkling2: key_length ({}) != value_length ({})",
                    head_dim, v_dim
                ));
            }
        }
        let head_dim_swa = get_val("attention.key_length_swa")
            .and_then(|v| v.as_usize())
            .unwrap_or(head_dim);
        if let Some(v_swa) = get_val("attention.value_length_swa").and_then(|v| v.as_usize()) {
            if v_swa != head_dim_swa {
                return Err(format!(
                    "inkling2: key_length_swa ({}) != value_length_swa ({})",
                    head_dim_swa, v_swa
                ));
            }
        }

        let swa_window = req_usize("attention.sliding_window")?;
        let is_swa = get_bool_array(
            meta,
            &key_with_fallback("attention.sliding_window_pattern"),
            n_layers,
        )?;

        let d_rel = req_usize("attention.relative_length")?;
        let rel_extent = req_usize("attention.relative_extent")?;
        let qk_clip = req_f32("attention.qk_clip")?;
        let rel_clip = req_f32("attention.relative_clip")?;
        let log_scale_floor = req_usize("attention.log_scale_floor")?;
        let log_scale_alpha = req_f32("attention.log_scale_alpha")?;
        let rms_norm_eps = req_f32("attention.layer_norm_rms_epsilon")?;

        let attn_res_block_size = req_usize("attn_res.block_size")?;
        let sconv_kernel = req_usize("shortconv.l_cache")?;

        let n_experts = req_usize("expert_count")?;
        let n_experts_used = req_usize("expert_used_count")?;
        let moe_ff = get_usize_array_or_scalar(
            meta,
            &key_with_fallback("expert_feed_forward_length"),
            n_layers,
        )?;
        let route_scale = get_val("expert_weights_scale")
            .and_then(|v| v.as_f32())
            .unwrap_or(1.0);
        let situ_beta = req_f32("activation.situ_beta")?;
        let situ_linear_beta = req_f32("activation.situ_linear_beta")?;
        let final_logit_softcap = get_val("final_logit_softcapping")
            .and_then(|v| v.as_f32())
            .unwrap_or(0.0);

        let vocab_padded = get_val("vocab_size")
            .and_then(|v| v.as_usize())
            .or(vocab_hint)
            .ok_or_else(|| format!("Missing GGUF key '{}.vocab_size'", arch))?;
        let vocab_unpadded = get_val("vocab_size_unpadded")
            .and_then(|v| v.as_usize())
            .or_else(|| match meta.get("tokenizer.ggml.tokens") {
                Some(GgufValue::Array(arr)) if !arr.is_empty() => Some(arr.len()),
                _ => None,
            })
            .unwrap_or(vocab_padded);

        // Validate base Inkling2 invariants matching llama.cpp/src/models/inkling2.cpp:38-78.
        if d_rel == 0
            || rel_extent == 0
            || swa_window == 0
            || attn_res_block_size == 0
            || log_scale_floor == 0
            || sconv_kernel < 2
            || sconv_kernel > 64
            || rel_extent > i32::MAX as usize
            || swa_window > i32::MAX as usize
            || vocab_unpadded == 0
            || vocab_unpadded > vocab_padded
        {
            return Err("inkling2: invalid dimensions, vocabulary, or layer pattern".to_string());
        }
        for (label, val) in [
            ("rms_norm_eps", rms_norm_eps),
            ("qk_clip", qk_clip),
            ("rel_clip", rel_clip),
            ("situ_beta", situ_beta),
            ("situ_linear_beta", situ_linear_beta),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(format!("inkling2: {} must be finite and positive, got {}", label, val));
            }
        }
        if !log_scale_alpha.is_finite() || log_scale_alpha < 0.0 {
            return Err(format!("inkling2: invalid log_scale_alpha={}", log_scale_alpha));
        }
        if !final_logit_softcap.is_finite() || final_logit_softcap < 0.0 {
            return Err(format!(
                "inkling2: invalid final_logit_softcap={}",
                final_logit_softcap
            ));
        }

        for il in 0..n_layers {
            if n_head[il] == 0
                || n_head_kv[il] == 0
                || n_head[il] % n_head_kv[il] != 0
                || n_experts_used == 0
                || n_experts_used > n_experts
                || moe_ff[il] == 0
            {
                return Err(format!(
                    "inkling2: invalid attention/MoE dimensions at layer {}",
                    il
                ));
            }
        }

        // Loop parameters (`inkling2_loop`) matching llama.cpp/src/models/inkling2-loop.cpp:10-27.
        let is_looped = arch == INKLING_LOOP_ARCH;
        let (loop_start, loop_end, num_passes, loop_gate_rank, loop_varying) = if is_looped {
            let start = req_usize("loop.start")?;
            let end = req_usize("loop.end")?;
            let passes = req_usize("loop.count")?;
            let rank = req_usize("loop.gate_rank")?;
            let varying = get_val("loop.varying")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let min_passes = if varying { 1 } else { 2 };
            if passes < min_passes
                || rank == 0
                || start == 0
                || start >= end
                || end > n_layers
                || start % attn_res_block_size != 0
                || end % attn_res_block_size != 0
            {
                return Err(format!(
                    "inkling2_loop: invalid loop core [{}, {}) with block_size={}, passes={}, gate_rank={} for {} layers",
                    start, end, attn_res_block_size, passes, rank, n_layers
                ));
            }
            (start, end, passes, rank, varying)
        } else {
            (0, 0, 1, 0, false)
        };

        Ok(Self {
            arch: arch.to_string(),
            hidden_size,
            n_layers,
            context_length,
            n_head,
            n_head_kv,
            head_dim,
            head_dim_swa,
            swa_window,
            is_swa,
            d_rel,
            rel_extent,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            rms_norm_eps,
            attn_res_block_size,
            sconv_kernel,
            n_experts,
            n_experts_used,
            moe_ff,
            route_scale,
            situ_beta,
            situ_linear_beta,
            final_logit_softcap,
            vocab_padded,
            vocab_unpadded,
            is_looped,
            loop_start,
            loop_end,
            num_passes,
            loop_gate_rank,
            loop_varying,
        })
    }

    #[inline]
    pub fn n_core_layers(&self) -> usize {
        if self.is_looped {
            self.loop_end - self.loop_start
        } else {
            0
        }
    }

    /// Total logical layer visits / KV & shortconv cache slots (`48` for Inkling-2-Mini).
    #[inline]
    pub fn n_logical_layers(&self) -> usize {
        if self.is_looped && self.num_passes > 1 {
            self.n_layers + (self.num_passes - 1) * (self.loop_end - self.loop_start)
        } else {
            self.n_layers
        }
    }

    /// Maps a logical cache slot `il` (`0..n_logical_layers()`) back to its physical layer index
    /// (`0..n_layers`), matching `llama_model_inkling2_loop::layer_phys(il)`.
    #[inline]
    pub fn layer_phys(&self, cache_slot: usize) -> usize {
        if cache_slot < self.n_layers || !self.is_looped {
            cache_slot
        } else {
            self.loop_start + (cache_slot - self.n_layers) % (self.loop_end - self.loop_start)
        }
    }

    #[inline]
    pub fn is_swa_layer(&self, phys_layer: usize) -> bool {
        self.is_swa.get(phys_layer).copied().unwrap_or(false)
    }

    #[inline]
    pub fn is_full_layer(&self, phys_layer: usize) -> bool {
        !self.is_swa_layer(phys_layer)
    }

    #[inline]
    pub fn is_core_layer(&self, phys_layer: usize) -> bool {
        self.is_looped && phys_layer >= self.loop_start && phys_layer < self.loop_end
    }

    #[inline]
    pub fn n_head_layer(&self, phys_layer: usize) -> usize {
        self.n_head[phys_layer]
    }

    #[inline]
    pub fn n_head_kv_layer(&self, phys_layer: usize) -> usize {
        self.n_head_kv[phys_layer]
    }

    #[inline]
    pub fn head_dim_layer(&self, phys_layer: usize) -> usize {
        if self.is_swa_layer(phys_layer) {
            self.head_dim_swa
        } else {
            self.head_dim
        }
    }

    #[inline]
    pub fn q_dim_layer(&self, phys_layer: usize) -> usize {
        self.n_head_layer(phys_layer) * self.head_dim_layer(phys_layer)
    }

    #[inline]
    pub fn kv_dim_layer(&self, phys_layer: usize) -> usize {
        self.n_head_kv_layer(phys_layer) * self.head_dim_layer(phys_layer)
    }

    #[inline]
    pub fn moe_ff_layer(&self, phys_layer: usize) -> usize {
        self.moe_ff[phys_layer]
    }

    #[inline]
    pub fn rel_extent_layer(&self, phys_layer: usize) -> usize {
        if self.is_swa_layer(phys_layer) {
            self.swa_window
        } else {
            self.rel_extent
        }
    }

    /// Widest per-logical-slot shortconv channel count: `max_l (2 * kv_dim(l) + 2 * hidden_size)`.
    /// Equal to `2 * 1024 + 2 * 2304 = 6656` for Inkling-2-Mini.
    pub fn sconv_channels(&self) -> usize {
        (0..self.n_layers)
            .map(|il| 2 * self.kv_dim_layer(il) + 2 * self.hidden_size)
            .max()
            .unwrap_or(0)
    }

    /// Physical indices of all Full-Attention layers (`[5, 11, 17, 23]` for Inkling-2-Mini).
    pub fn full_layer_ids(&self) -> Vec<usize> {
        (0..self.n_layers)
            .filter(|&i| self.is_full_layer(i))
            .collect()
    }

    /// Full unrolled execution schedule matching `inkling2-loop.cpp:83-113` (48 visits for Inkling-2-Mini).
    pub fn logical_schedule(&self) -> Vec<InklingLogicalVisit> {
        let total = self.n_logical_layers();
        let mut visits = Vec::with_capacity(total);
        if !self.is_looped {
            for il in 0..self.n_layers {
                visits.push(InklingLogicalVisit {
                    step: il,
                    cache_slot: il,
                    phys_layer: il,
                    pass: 0,
                    is_swa: self.is_swa_layer(il),
                    has_loop_ctrl: false,
                    starts_new_res_block: il % self.attn_res_block_size == 0,
                    resets_for_next_pass: false,
                });
            }
            return visits;
        }

        let mut step = 0usize;
        // 1. Prelude: physical layers 0..loop_start
        for ip in 0..self.loop_start {
            visits.push(InklingLogicalVisit {
                step,
                cache_slot: ip,
                phys_layer: ip,
                pass: 0,
                is_swa: self.is_swa_layer(ip),
                has_loop_ctrl: false,
                starts_new_res_block: ip % self.attn_res_block_size == 0,
                resets_for_next_pass: false,
            });
            step += 1;
        }
        // 2. Looped core: `num_passes` passes over `loop_start..loop_end`
        let core_len = self.loop_end - self.loop_start;
        for pass in 0..self.num_passes {
            for ip in self.loop_start..self.loop_end {
                let cache_slot = if pass == 0 {
                    ip
                } else {
                    self.n_layers + (pass - 1) * core_len + (ip - self.loop_start)
                };
                visits.push(InklingLogicalVisit {
                    step,
                    cache_slot,
                    phys_layer: ip,
                    pass,
                    is_swa: self.is_swa_layer(ip),
                    has_loop_ctrl: pass > 0,
                    starts_new_res_block: ip % self.attn_res_block_size == 0,
                    resets_for_next_pass: pass > 0 && ip == self.loop_start,
                });
                step += 1;
            }
        }
        // 3. Coda: physical layers `loop_end..n_layers`
        for ip in self.loop_end..self.n_layers {
            visits.push(InklingLogicalVisit {
                step,
                cache_slot: ip,
                phys_layer: ip,
                pass: 0,
                is_swa: self.is_swa_layer(ip),
                has_loop_ctrl: false,
                starts_new_res_block: ip % self.attn_res_block_size == 0,
                resets_for_next_pass: false,
            });
            step += 1;
        }
        visits
    }

    pub fn n_swa_logical(&self) -> usize {
        self.logical_schedule().iter().filter(|v| v.is_swa).count()
    }

    pub fn n_full_logical(&self) -> usize {
        self.logical_schedule().iter().filter(|v| !v.is_swa).count()
    }
}

/// Checks whether a parsed primary GGUF header describes a valid `inkling2` or `inkling2_loop` model.
pub fn is_inkling_gguf(gguf: &GgufFile) -> bool {
    matches!(
        gguf.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str()),
        Some(INKLING_LOOP_ARCH | INKLING_ARCH)
    ) && InklingSpec::from_gguf(gguf).is_ok()
}

/// Fast header-only eligibility check for a single- or multi-shard Inkling2 GGUF path.
pub fn is_inkling_eligible<P: AsRef<Path>>(path: P) -> bool {
    let Ok(shards) = discover_gguf_shards(path) else {
        return false;
    };
    let Some(primary_path) = shards.first() else {
        return false;
    };
    let Ok(primary) = GgufFile::open(primary_path) else {
        return false;
    };
    is_inkling_gguf(&primary)
}

#[inline]
pub fn map_reasoning_effort(effort: ReasoningEffort) -> InklingReasoningEffort {
    match effort {
        ReasoningEffort::None => InklingReasoningEffort::None,
        ReasoningEffort::Low => InklingReasoningEffort::Low,
        ReasoningEffort::Medium => InklingReasoningEffort::Medium,
        ReasoningEffort::High | ReasoningEffort::Default => InklingReasoningEffort::High,
        ReasoningEffort::XHigh => InklingReasoningEffort::XHigh,
    }
}

#[derive(Debug, Clone)]
pub struct InklingEngineConfig {
    pub model_path: PathBuf,
    pub draft_model_path: Option<PathBuf>,
    pub device_id: i32,
    pub ctx_size: usize,
    pub kv_type: KvCacheType,
    pub sampling: SamplingParams,
    pub seed: u64,
    pub reasoning_effort: ReasoningEffort,
    pub inkling_effort: InklingReasoningEffort,
    pub aliases: Vec<String>,
    pub cache_ram_mib: usize,
    pub checkpoint_every: usize,
    pub draft_len: usize,
    pub adaptive_draft: bool,
    pub top_k: u32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    /// Continuous-batching paged KV pool mode (`--serve`).
    pub paged_serve_mode: bool,
    pub max_seqs: usize,
    pub kv_pool_gb: f64,
}

impl InklingEngineConfig {
    pub fn from_engine_config(cfg: &EngineConfig, raw_effort: Option<&str>) -> Self {
        let inkling_effort = raw_effort
            .and_then(|s| InklingReasoningEffort::from_api_str(s).ok())
            .unwrap_or_else(|| map_reasoning_effort(cfg.reasoning_effort));
        Self {
            model_path: cfg.model_path.clone(),
            draft_model_path: cfg.draft_model_path.clone(),
            device_id: cfg.device_id,
            ctx_size: cfg.ctx_size,
            kv_type: cfg.kv_type,
            sampling: cfg.sampling,
            seed: cfg.seed,
            reasoning_effort: cfg.reasoning_effort,
            inkling_effort,
            aliases: cfg.aliases.clone(),
            cache_ram_mib: cfg.cache_ram_mib,
            checkpoint_every: cfg.checkpoint_every,
            draft_len: MAX_VERIFY_M,
            adaptive_draft: false,
            top_k: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            paged_serve_mode: false,
            max_seqs: 8,
            kv_pool_gb: 32.0,
        }
    }
}

/// Host-RAM prefix checkpoint for `InklingEngine` (48-visit sconv histories + 40×SWA KV ring +
/// optional complete 5L DFlash2 2048-slot SWA ring).
#[derive(Clone)]
pub struct InklingCheckpoint {
    pub n_past: usize,
    pub tokens_hash: u64,
    pub snapshot: InklingRecurrentSnapshot,
    pub draft_swa: Option<InklingDFlash2SwaSnapshot>,
}

impl InklingCheckpoint {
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

/// Host-RAM checkpoint store sorted by `n_past` with gap-based thinning under `max_ram_bytes`.
pub struct InklingCheckpointStore {
    checkpoints: Vec<InklingCheckpoint>,
    max_ram_bytes: usize,
}

impl InklingCheckpointStore {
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

    pub fn insert(&mut self, ckpt: InklingCheckpoint) {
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
        require_draft_swa: bool,
    ) -> Option<&InklingCheckpoint> {
        let cap = max_prefix.min(prompt_tokens.len().saturating_sub(1));
        if cap == 0 {
            return None;
        }
        for ckpt in self.checkpoints.iter().rev() {
            if ckpt.n_past == 0 || ckpt.n_past > cap {
                continue;
            }
            if require_draft_swa && ckpt.draft_swa.is_none() {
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
enum InklingPrefixPlan {
    AppendOnly(usize),
    RestoreCheckpoint(usize),
    ResetCold,
}

fn resolve_inkling_prefix_plan(
    active_tokens: &[u32],
    prompt_tokens: &[u32],
    checkpoints: &InklingCheckpointStore,
    use_drafter: bool,
    draft_live_synced: bool,
) -> InklingPrefixPlan {
    let lcp = common_prefix_len(active_tokens, prompt_tokens);
    if !active_tokens.is_empty()
        && lcp == active_tokens.len()
        && lcp < prompt_tokens.len()
        && (!use_drafter || draft_live_synced)
    {
        return InklingPrefixPlan::AppendOnly(lcp);
    }
    if lcp > 0 {
        if let Some(ckpt) = checkpoints.find_best(prompt_tokens, lcp, use_drafter) {
            return InklingPrefixPlan::RestoreCheckpoint(ckpt.n_past);
        }
    }
    InklingPrefixPlan::ResetCold
}

#[derive(Debug, Clone)]
pub struct InklingPplResult {
    pub ppl: f64,
    pub ppl_stderr: f64,
    pub chunks: usize,
    pub ctx_size: usize,
    pub scored_tokens: usize,
    pub wall_s: f64,
}

/// Clean-slate ROCm/gfx1151 `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) engine
/// with optional 5-layer GPU-resident `Inkling-2-Mini-DFlash2` speculative decoding.
pub struct InklingEngine {
    pub cfg: InklingEngineConfig,
    pub backend_name: String,
    pub device_name: String,

    // Drop order is load-bearing:
    // 1. `draft_exec` & `target_exec` destroy captured HIP graphs & free hipMalloc/hipHostMalloc first.
    // 2. `ev_finish_*` & `stream` synchronize and destroy next.
    // 3. `draft_weights` & `weights` drop last (hipDeviceSynchronize -> reverse hipHostUnregister -> munmap).
    pub draft_exec: Option<InklingDFlash2Executor>,
    pub target_exec: InklingTargetExecutor,
    ev_finish_start: HipEvent,
    ev_finish_end: HipEvent,
    stream: HipStream,
    pub draft_weights: Option<InklingDraftWeights>,
    pub weights: InklingWeights,
    pub tokenizer: Arc<InklingTokenizer>,
    pub active_tokens: Vec<u32>,
    checkpoints: InklingCheckpointStore,
    draft_synced: bool,
    worker_device_bound: bool,
}

// Safety: `InklingEngine` is exclusively owned by a single GPU thread (never `Sync`), and
// ROCm HIP contexts are process-global with `set_device(device_id)` bound on worker start.
unsafe impl Send for InklingEngine {}

impl Drop for InklingEngine {
    fn drop(&mut self) {
        let _ = self.stream.sync();
    }
}

impl InklingEngine {
    /// Checks whether `model_path` is a valid `inkling2`/`inkling2_loop` GGUF and ROCm + KV type are ready.
    pub fn can_handle_paths(model_path: &Path, kv_type: KvCacheType, device_id: i32) -> bool {
        if !rocm_device_available(device_id) {
            return false;
        }
        if kv_type_to_inkling_code(kv_type).is_err() {
            return false;
        }
        is_inkling_eligible(model_path)
    }

    pub fn from_config(cfg: InklingEngineConfig) -> Result<Self, String> {
        if !rocm_device_available(cfg.device_id) {
            return Err(format!("ROCm device {} is not available", cfg.device_id));
        }
        set_device(cfg.device_id)?;
        let dev_info = crate::hip::DeviceInfo::detect(cfg.device_id);
        let t_load = Instant::now();

        let multi = MultiGgufFile::open(&cfg.model_path)?;
        if !is_inkling_gguf(multi.primary()) {
            return Err(format!(
                "GGUF '{}' is not a valid inkling2/inkling2_loop model",
                cfg.model_path.display()
            ));
        }
        let tokenizer = Arc::new(InklingTokenizer::from_gguf(multi.primary())?);
        let weights = InklingWeights::from_multi_gguf(multi)?;
        let stream = HipStream::new()?;
        let ev_finish_start = HipEvent::new()?;
        let ev_finish_end = HipEvent::new()?;

        let (draft_weights, draft_exec, extract_steps) = if let Some(ref dpath) = cfg.draft_model_path
        {
            let dw = InklingDraftWeights::load(dpath, &weights.spec)?;
            let steps = dw.spec.target_layers.clone();
            let draft_slots = if cfg.paged_serve_mode { 2 } else { 1 };
            let de = InklingDFlash2Executor::new_with_slots(&weights, &dw, draft_slots, &stream)?;
            (Some(dw), Some(de), steps)
        } else {
            (None, None, DEFAULT_INKLING_EXTRACT_LAYERS.to_vec())
        };

        let target_exec = if cfg.paged_serve_mode {
            let num_kv_pages = InklingTargetExecutor::pages_for_kv_pool_gb(
                &weights.spec,
                cfg.kv_type,
                cfg.kv_pool_gb,
                cfg.ctx_size,
            )?;
            InklingTargetExecutor::new_paged_pool(
                &weights,
                cfg.ctx_size,
                cfg.kv_type,
                cfg.max_seqs,
                num_kv_pages,
                extract_steps,
                &stream,
            )?
        } else {
            InklingTargetExecutor::new(
                &weights,
                cfg.ctx_size,
                cfg.kv_type,
                extract_steps,
                &stream,
            )?
        };
        stream.sync()?;

        let reg_mib = weights.resident.total_registered_bytes() / (1024 * 1024);
        let exec_mib = target_exec.gpu_alloc_bytes() / (1024 * 1024);
        let sconv_kb = target_exec.sconv_snapshot_bytes() / 1024;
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
        let draft_info = match (&draft_weights, &draft_exec) {
            (Some(dw), Some(de)) => format!(
                " | dflash2={} ({}L, M={}{}, w={} MiB, swa={} MiB)",
                dw.spec.quant_format,
                dw.spec.n_layers,
                cfg.draft_len.clamp(1, MAX_VERIFY_M),
                if cfg.adaptive_draft { "/auto" } else { "" },
                dw.resident.total_registered_bytes() / (1024 * 1024),
                de.gpu_alloc_bytes() / (1024 * 1024),
            ),
            _ => String::new(),
        };
        let checkpoints = InklingCheckpointStore::new(cfg.cache_ram_mib);

        eprintln!(
            "[inkling] ready in {:.2}s | device=\"{}\" | arch={} ({}L -> {} visits) | kv={} ctx={} graph={}{} | {}: gpu_weights={} MiB, exec={} MiB (sconv={} KiB){} | shards={} tensors={}",
            t_load.elapsed().as_secs_f64(),
            dev_info.device_name,
            weights.spec.arch,
            weights.spec.n_layers,
            weights.spec.n_logical_layers(),
            cfg.kv_type.as_str(),
            cfg.ctx_size,
            if target_exec.hip_graph_enabled() { "on" } else { "off" },
            paged_info,
            weights.resident.residency_mode_label(),
            reg_mib,
            exec_mib,
            sconv_kb,
            draft_info,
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
            checkpoints,
            draft_synced: true,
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

    fn capture_checkpoint(&mut self, with_draft: bool) -> Result<(), String> {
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
        self.checkpoints.insert(InklingCheckpoint {
            n_past,
            tokens_hash: hash_tokens(&self.active_tokens),
            snapshot,
            draft_swa,
        });
        Ok(())
    }

    fn format_single_turn_chat_prompt(
        &self,
        system_prompt: Option<&str>,
        user_prompt: &str,
    ) -> Result<String, String> {
        let mut msgs = Vec::with_capacity(2);
        if let Some(sys) = system_prompt {
            if !sys.is_empty() {
                msgs.push(JsonValue::Object(vec![
                    ("role".into(), JsonValue::String("system".into())),
                    ("content".into(), JsonValue::String(sys.to_string())),
                ]));
            }
        }
        msgs.push(JsonValue::Object(vec![
            ("role".into(), JsonValue::String("user".into())),
            ("content".into(), JsonValue::String(user_prompt.to_string())),
        ]));
        let opts = InklingChatRenderOptions {
            reasoning_effort: self.cfg.inkling_effort,
        };
        Ok(render_inkling_chat_prompt(&msgs, None, &opts)?.prompt)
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

    pub fn generate_streaming_ext(
        &mut self,
        req: &GenerationRequest,
        opts: &Qwen38GenerateOptions<'_>,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<Qwen38GenerationOutput, String> {
        self.generate_streaming_internal(req, opts, false, on_token)
    }

    fn generate_streaming_internal(
        &mut self,
        req: &GenerationRequest,
        opts: &Qwen38GenerateOptions<'_>,
        preserve_chat_framing: bool,
        on_token: &mut dyn FnMut(&str, u32),
    ) -> Result<Qwen38GenerationOutput, String> {
        let t_prefill_start = Instant::now();

        let mut prompt_tokens = if let Some(ids) = opts.prompt_ids_override {
            ids.to_vec()
        } else {
            let prompt_str = if req.use_chat_template {
                self.format_single_turn_chat_prompt(req.system_prompt, req.prompt)?
            } else {
                req.prompt.to_string()
            };
            self.tokenizer.encode(&prompt_str)
        };
        if prompt_tokens.is_empty() {
            prompt_tokens.push(INKLING_TOKEN_BEGIN_OF_TEXT);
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
        let draft_live_synced = !use_drafter
            || (self.draft_synced
                && self
                    .draft_exec
                    .as_ref()
                    .map(|de| de.inject_pos as usize == self.target_exec.n_past)
                    .unwrap_or(false));
        let start_pos = match resolve_inkling_prefix_plan(
            &self.active_tokens,
            &prompt_tokens,
            &self.checkpoints,
            use_drafter,
            draft_live_synced,
        ) {
            InklingPrefixPlan::AppendOnly(lcp) => lcp,
            InklingPrefixPlan::RestoreCheckpoint(ckpt_n_past) => {
                let ckpt = self
                    .checkpoints
                    .find_best(&prompt_tokens, ckpt_n_past, use_drafter)
                    .cloned()
                    .ok_or_else(|| {
                        format!(
                            "internal error: planned Inkling checkpoint at n_past={} missing",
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
            InklingPrefixPlan::ResetCold => {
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

        // ---- 1. Chunked GPU Prefill (`DEFAULT_PREFILL_CHUNK = 1024`, up to `2048`) ----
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

            self.active_tokens
                .extend_from_slice(&prompt_tokens[cur..end]);
            let capture_end_of_prompt =
                is_last && total_prompt_len.saturating_sub(self.checkpoints.last_n_past()) >= 256;
            if ckpts_enabled && ((!is_last && end == next_stop) || capture_end_of_prompt) {
                self.capture_checkpoint(use_drafter)?;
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
            let lbl = format!(
                "Prefill {} tok (chunk={}) kv={}",
                total_prompt_len.saturating_sub(start_pos),
                chunk_size,
                self.cfg.kv_type.as_str()
            );
            self.target_exec.profiler.print_report(&lbl);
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
            if preserve_chat_framing {
                self.tokenizer
                    .decode_token_bytes_for_chat(first_token, &mut raw_tok_bytes);
            } else {
                self.tokenizer
                    .decode_token_bytes(first_token, true, &mut raw_tok_bytes);
            }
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
        let mut cur_token = first_token;

        while !stopped && generated_tokens.len() < req.max_new_tokens {
            if self.target_exec.n_past + MAX_VERIFY_M > self.target_exec.full_max_kv_slots {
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
                if preserve_chat_framing {
                    self.tokenizer
                        .decode_token_bytes_for_chat(next_token, &mut raw_tok_bytes);
                } else {
                    self.tokenizer
                        .decode_token_bytes(next_token, true, &mut raw_tok_bytes);
                }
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
            let chain: InklingDraftLinearChain = if round_max_len == 1 {
                InklingDraftLinearChain::single_anchor(cur_token)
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

            // (c) Verify exact greedy OR lossless rejection sampling (T > 0)
            let t_finish_cpu = Instant::now();
            let (accepted_drafts, bonus_token) = match verify_out {
                InklingVerifyOutput::GreedyIds(argmax_ids) => {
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
                InklingVerifyOutput::FullLogits { m: _, mut logits } => {
                    let res = verify_speculative_tree_rejection_ext(
                        &chain.nodes,
                        &mut logits,
                        self.weights.spec.vocab_unpadded,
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
            // never pollute GPU KV/shortconv/DFlash2 SWA state.
            let mut committed_len = 1usize; // anchor at slot 0 is always committed
            self.active_tokens.push(cur_token);
            let mut deferred_stream: Vec<(String, u32)> =
                Vec::with_capacity(accepted_drafts.len() + 1);
            for &tok in &accepted_drafts {
                if generated_tokens.len() >= req.max_new_tokens {
                    break;
                }
                raw_tok_bytes.clear();
                if preserve_chat_framing {
                    self.tokenizer
                        .decode_token_bytes_for_chat(tok, &mut raw_tok_bytes);
                } else {
                    self.tokenizer
                        .decode_token_bytes(tok, true, &mut raw_tok_bytes);
                }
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
            self.target_exec
                .commit_verify_linear(committed_len, &self.stream)?;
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
                if preserve_chat_framing {
                    self.tokenizer
                        .decode_token_bytes_for_chat(bonus_token, &mut raw_tok_bytes);
                } else {
                    self.tokenizer
                        .decode_token_bytes(bonus_token, true, &mut raw_tok_bytes);
                }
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

        // Flush trailing UTF-8 / stop-sequence buffer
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
                format!("Decode M=1 kv={}", self.cfg.kv_type.as_str())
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

    /// Evaluates exact `llama-perplexity`-compatible WikiText-2 perplexity (FP64 `-log_softmax`
    /// NLL over second half `[ppl_ctx/2 .. ppl_ctx - 1]` of each chunk).
    pub fn eval_perplexity(
        &mut self,
        text: &str,
        ppl_ctx: usize,
        max_chunks: usize,
    ) -> Result<InklingPplResult, String> {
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

        self.erase_slot();
        eprintln!(
            "[inkling-ppl] calculating perplexity over {} chunks (avail={}), n_ctx={}, scored_per_chunk={}, total_tokens={}, kv={}",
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

        println!("Final estimate: PPL = {:.4} +/- {:.5}", ppl, ppl_stderr);
        eprintln!(
            "[inkling-ppl] done in {:.2}s | chunks={} scored_tokens={} ({:.1} tok/s) | Final estimate: PPL = {:.4} +/- {:.5}",
            wall_s,
            n_chunks,
            total_count,
            (n_chunks * chunk_len) as f64 / wall_s.max(1e-6),
            ppl,
            ppl_stderr,
        );

        Ok(InklingPplResult {
            ppl,
            ppl_stderr,
            chunks: n_chunks,
            ctx_size: chunk_len,
            scored_tokens: total_count,
            wall_s,
        })
    }
}

impl ServerEngine for InklingEngine {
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
        InklingEngine::set_kv_type(self, kv)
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
        self.cfg.inkling_effort = map_reasoning_effort(effort);
    }

    fn is_inkling_chat(&self) -> bool {
        true
    }

    fn inkling_reasoning_effort(&self) -> InklingReasoningEffort {
        self.cfg.inkling_effort
    }

    fn active_slot_tokens(&self) -> usize {
        self.active_tokens.len()
    }

    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn save_slot_file(&self, _filename: &str) -> Result<usize, String> {
        Err("Slot save to disk is not implemented on InklingEngine".into())
    }

    fn restore_slot_file(&mut self, _filename: &str) -> Result<usize, String> {
        Err("Slot restore from disk is not implemented on InklingEngine".into())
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
        let preserve_chat_framing = opts.prompt_ids_override.is_none();
        let out = self.generate_streaming_internal(req, &gen_opts, preserve_chat_framing, on_token)?;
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

impl ContinuousBatchBackend for InklingEngine {
    fn metadata(&self) -> BackendMetadata {
        BackendMetadata {
            ctx_size: self.target_exec.ctx_size,
            max_slots: self.target_exec.max_slots,
            vocab_size: self.weights.spec.vocab_unpadded,
            num_kv_pages: self.target_exec.num_kv_pages,
            model_path_display: self.cfg.model_path.display().to_string(),
            aliases: self.cfg.aliases.clone(),
            kv_type: self.cfg.kv_type,
            default_sampling: ExtendedSamplingParams {
                temperature: self.cfg.sampling.temperature,
                top_p: self.cfg.sampling.top_p,
                top_k: self.cfg.top_k,
                p_min: 0.0,
                repeat_penalty: self.cfg.repeat_penalty,
                repeat_last_n: self.cfg.repeat_last_n,
                use_rejection_sampling: self.cfg.sampling.use_rejection_sampling,
            },
            default_seed: self.cfg.seed,
            reasoning_effort: self.cfg.reasoning_effort,
            is_inkling_chat: true,
            inkling_reasoning_effort: self.cfg.inkling_effort,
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
        self.tokenizer.decode_token_bytes_for_chat(token_id, out);
    }

    fn requires_recurrent_checkpoint(&self) -> bool {
        true
    }

    fn max_prefill_chunk(&self) -> usize {
        self.target_exec.max_paged_prefill_chunk()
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
            InklingDraftLinearChain::single_anchor(anchor_token)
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
            InklingVerifyOutput::GreedyIds(argmax_ids) => {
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
            InklingVerifyOutput::FullLogits { m: _, mut logits } => {
                let res = verify_speculative_tree_rejection_ext(
                    &chain.nodes,
                    &mut logits,
                    self.weights.spec.vocab_unpadded,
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

        self.target_exec
            .commit_verify_linear_slot(slot_id, committed_len, &self.stream)?;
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
        let mut chains: [InklingDraftLinearChain; 2] = [
            InklingDraftLinearChain::single_anchor(items[0].anchor_token),
            InklingDraftLinearChain::single_anchor(items[1].anchor_token),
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
        let vocab = self.weights.spec.vocab_unpadded;
        let [rng0, rng1] = rngs;
        let rng_muts = [rng0, rng1];

        let mut verified: [(Vec<u32>, u32); 2] = [(Vec::new(), 0), (Vec::new(), 0)];
        match verify_out {
            InklingVerifyOutput::GreedyIds(argmax_ids) => {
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
            InklingVerifyOutput::FullLogits { m: _, mut logits } => {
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
                items[k].slot_id,
                row_offsets[k],
                committed_len,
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
    use crate::gguf::GgufBuilder;

    fn build_inkling_loop_metadata(scalar_heads: bool) -> GgufFile {
        let mut b = GgufBuilder::new();
        b.add_str("general.architecture", INKLING_LOOP_ARCH);
        b.add_u32("inkling2_loop.embedding_length", 2304);
        b.add_u32("inkling2_loop.block_count", 24);
        b.add_u32("inkling2_loop.context_length", 1_048_576);
        if scalar_heads {
            b.add_u32("inkling2_loop.attention.head_count", 24);
            b.add_u32("inkling2_loop.attention.head_count_kv", 8);
            b.add_u32("inkling2_loop.expert_feed_forward_length", 1152);
        } else {
            b.add_u32_array("inkling2_loop.attention.head_count", &[24u32; 24]);
            b.add_u32_array("inkling2_loop.attention.head_count_kv", &[8u32; 24]);
            b.add_u32_array("inkling2_loop.expert_feed_forward_length", &[1152u32; 24]);
        }
        b.add_u32("inkling2_loop.attention.key_length", 128);
        b.add_u32("inkling2_loop.attention.value_length", 128);
        b.add_u32("inkling2_loop.attention.key_length_swa", 128);
        b.add_u32("inkling2_loop.attention.value_length_swa", 128);
        b.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6);
        b.add_f32("inkling2_loop.attention.qk_clip", INKLING_QK_CLIP);
        b.add_u32("inkling2_loop.attention.relative_length", 16);
        b.add_u32("inkling2_loop.attention.relative_extent", 1024);
        b.add_f32("inkling2_loop.attention.relative_clip", 8.0);
        b.add_u32("inkling2_loop.attention.log_scale_floor", 8192);
        b.add_f32("inkling2_loop.attention.log_scale_alpha", 0.1);
        b.add_u32("inkling2_loop.attention.sliding_window", 1024);
        let swa: Vec<GgufValue> = (0..24)
            .map(|i| GgufValue::Bool(!INKLING_FULL_LAYERS.contains(&i)))
            .collect();
        b.add_value(
            "inkling2_loop.attention.sliding_window_pattern",
            &GgufValue::Array(swa),
        );
        b.add_u32("inkling2_loop.attn_res.block_size", 6);
        b.add_u32("inkling2_loop.shortconv.l_cache", 4);
        b.add_u32("inkling2_loop.expert_count", 128);
        b.add_u32("inkling2_loop.expert_used_count", 8);
        b.add_f32("inkling2_loop.expert_weights_scale", 8.0);
        b.add_f32("inkling2_loop.activation.situ_beta", 4.0);
        b.add_f32("inkling2_loop.activation.situ_linear_beta", 25.0);
        b.add_f32("inkling2_loop.final_logit_softcapping", 30.0);
        b.add_u32("inkling2_loop.vocab_size", 201_024);
        b.add_u32("inkling2_loop.vocab_size_unpadded", 200_058);
        b.add_u32("inkling2_loop.loop.start", 6);
        b.add_u32("inkling2_loop.loop.end", 18);
        b.add_u32("inkling2_loop.loop.count", 3);
        b.add_u32("inkling2_loop.loop.gate_rank", 64);
        b.add_value("inkling2_loop.loop.varying", &GgufValue::Bool(false));
        GgufFile::from_bytes(b.build()).unwrap()
    }

    #[test]
    fn test_inkling_spec_parse_scalar_and_array_and_schedule() {
        for scalar in [true, false] {
            let gguf = build_inkling_loop_metadata(scalar);
            assert!(is_inkling_gguf(&gguf));
            let spec = InklingSpec::from_gguf(&gguf).unwrap();
            assert_eq!(spec, InklingSpec::default());
            assert_eq!(spec.n_logical_layers(), 48);
            assert_eq!(spec.n_swa_logical(), 40);
            assert_eq!(spec.n_full_logical(), 8);
            assert_eq!(spec.full_layer_ids(), vec![5, 11, 17, 23]);
            assert_eq!(spec.sconv_channels(), 6656);

            let sched = spec.logical_schedule();
            assert_eq!(sched.len(), 48);

            // Prelude: steps 0..6 -> phys 0..6, cache 0..6, pass 0
            for i in 0..6 {
                assert_eq!(sched[i].phys_layer, i);
                assert_eq!(sched[i].cache_slot, i);
                assert_eq!(sched[i].pass, 0);
                assert!(!sched[i].has_loop_ctrl);
                assert_eq!(sched[i].starts_new_res_block, i == 0);
            }
            // Core pass 0: steps 6..18 -> phys 6..18, cache 6..18
            for j in 0..12 {
                let v = sched[6 + j];
                assert_eq!(v.phys_layer, 6 + j);
                assert_eq!(v.cache_slot, 6 + j);
                assert_eq!(v.pass, 0);
                assert!(!v.has_loop_ctrl);
                assert!(!v.resets_for_next_pass);
            }
            // Core pass 1: steps 18..30 -> phys 6..18, cache 24..36
            for j in 0..12 {
                let v = sched[18 + j];
                assert_eq!(v.phys_layer, 6 + j);
                assert_eq!(v.cache_slot, 24 + j);
                assert_eq!(v.pass, 1);
                assert!(v.has_loop_ctrl);
                assert_eq!(v.resets_for_next_pass, j == 0);
                assert_eq!(spec.layer_phys(v.cache_slot), 6 + j);
            }
            // Core pass 2: steps 30..42 -> phys 6..18, cache 36..48
            for j in 0..12 {
                let v = sched[30 + j];
                assert_eq!(v.phys_layer, 6 + j);
                assert_eq!(v.cache_slot, 36 + j);
                assert_eq!(v.pass, 2);
                assert!(v.has_loop_ctrl);
                assert_eq!(v.resets_for_next_pass, j == 0);
                assert_eq!(spec.layer_phys(v.cache_slot), 6 + j);
            }
            // Coda: steps 42..48 -> phys 18..24, cache 18..24
            for j in 0..6 {
                let v = sched[42 + j];
                assert_eq!(v.phys_layer, 18 + j);
                assert_eq!(v.cache_slot, 18 + j);
                assert_eq!(v.pass, 0);
                assert!(!v.has_loop_ctrl);
            }

            // Every logical cache slot 0..48 appears exactly once!
            let mut seen = [false; 48];
            for v in &sched {
                assert!(!seen[v.cache_slot], "duplicate cache_slot {}", v.cache_slot);
                seen[v.cache_slot] = true;
            }
            assert!(seen.iter().all(|&x| x));
        }
    }

    #[test]
    fn test_inkling_checkpoint_store_and_prefix_plan() {
        let mut store = InklingCheckpointStore::new(1); // 1 MiB budget
        let tokens: Vec<u32> = (1..=64).collect();
        let make_ckpt = |n_past: usize, with_swa: bool| InklingCheckpoint {
            n_past,
            tokens_hash: hash_tokens(&tokens[..n_past]),
            snapshot: InklingRecurrentSnapshot {
                n_past,
                kv_conv_hist: vec![0.0; 1024],
                post_conv_hist: vec![0.0; 1024],
                swa_k_cache: vec![0u8; 4096],
                swa_v_cache: vec![0u8; 4096],
            },
            draft_swa: if with_swa {
                Some(InklingDFlash2SwaSnapshot {
                    inject_pos: n_past as i32,
                    ring_write_pos: n_past as i32,
                    valid_len: n_past,
                    swa_k: vec![vec![0u8; 64]; 5],
                    swa_v: vec![vec![0u8; 64]; 5],
                })
            } else {
                None
            },
        };
        store.insert(make_ckpt(16, true));
        store.insert(make_ckpt(32, true));
        store.insert(make_ckpt(48, false));
        assert_eq!(store.len(), 3);

        // Append-only when active_tokens is a strict prefix of prompt_tokens
        assert_eq!(
            resolve_inkling_prefix_plan(&tokens[..32], &tokens[..40], &store, false, true),
            InklingPrefixPlan::AppendOnly(32)
        );
        // Diverged after token 40 -> restore checkpoint at 32
        let mut diverged = tokens[..40].to_vec();
        diverged.push(9999);
        assert_eq!(
            resolve_inkling_prefix_plan(&tokens[..48], &diverged, &store, true, true),
            InklingPrefixPlan::RestoreCheckpoint(32)
        );
        // When drafter is desynced, skips AppendOnly and restores latest checkpoint with draft_swa
        assert_eq!(
            resolve_inkling_prefix_plan(&tokens[..48], &tokens[..56], &store, true, false),
            InklingPrefixPlan::RestoreCheckpoint(32)
        );
        // Completely unrelated prompt -> reset cold
        assert_eq!(
            resolve_inkling_prefix_plan(&tokens[..48], &[777, 888, 999], &store, false, true),
            InklingPrefixPlan::ResetCold
        );
    }
}
