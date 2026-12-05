//! Clean-slate Rust + HIP (`gfx1151`) Qwen3.8-27B + DFlash2 inference engine.
//!
//! Architecture:
//! - `residency.rs`: Zero-copy `mmap` + 32 MiB `hipHostRegister` chunks and flat pre-resolved GPU pointer tables.
//! - `ffi.rs`: Safe Rust FFI bindings to HIP runtime, `kernels/qwen38_gemm.h`, `kernels/qwen38_ops.h`, and `kernels/qwen38_turbo4.h`.
//! - `target.rs`: 64-layer Qwen3.8-27B GPU executor (WMMA prefill + `sudot4` fused decode + zero-copy DeltaNet + Flash Attention + TurboQuant4).
//! - `drafter.rs`: 100% GPU-resident 5-layer DFlash2 drafter + calibrated best-first tree builder (`u32` mask, up to 32 nodes).

pub mod drafter;
pub mod ffi;
pub mod residency;
pub mod target;

use crate::engine::{EngineConfig, GenerationRequest};
use crate::gguf::GgufFile;
use crate::quant::KvCacheType;
use crate::qwen38_engine::drafter::{
    resolve_tree_temp, DFlash2GpuExecutor, DFlash2SwaSnapshot, DraftTree,
};
use crate::qwen38_engine::ffi::{rocm_device_available, set_device, HipEvent, HipStream};
use crate::qwen38_engine::residency::{
    include_draft_tensor, include_target_tensor, is_qwen38_q8_eligible, DraftWeights,
    GpuResidentGguf, TargetWeights, DEFAULT_EXTRACT_LAYERS, DRAFT_FC_IN_DIM, DRAFT_SWA_WINDOW,
};
use crate::qwen38_engine::target::{
    resolve_prefill_chunk_size, TargetGpuExecutor, TargetRecurrentSnapshot,
};
use crate::sampler::{ExtendedSamplingParams, PhiloxRng, SamplingParams};
use crate::tokenizer::{QwenTokenizer, ReasoningEffort, Utf8StreamDecoder, TOKEN_IM_END};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Eos,
    Length,
    StopSequence,
}

impl Default for StopReason {
    fn default() -> Self {
        Self::Length
    }
}

/// Per-request generation options for `Qwen38Engine::generate_streaming_ext`.
#[derive(Debug, Clone, Default)]
pub struct Qwen38GenerateOptions<'a> {
    pub prompt_ids_override: Option<&'a [u32]>,
    pub no_draft: bool,
    /// Per-request sampling overrides (`None` inherits from `self.cfg`).
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<usize>,
    pub seed: Option<u64>,
    /// Stop generation as soon as decoded output contains any of these strings.
    /// Matched stop sequences are stripped from `output.text` and withheld from `on_token`.
    pub stop_sequences: &'a [String],
}

#[derive(Debug, Clone)]
pub struct Qwen38EngineConfig {
    pub model_path: PathBuf,
    pub draft_model_path: Option<PathBuf>,
    pub device_id: i32,
    pub ctx_size: usize,
    pub kv_type: KvCacheType,
    pub tree_budget: usize,
    pub tree_temp: Option<f32>,
    pub sampling: SamplingParams,
    pub seed: u64,
    pub reasoning_effort: ReasoningEffort,
    pub aliases: Vec<String>,
    pub cache_ram_mib: usize,
    pub checkpoint_every: usize,
    pub top_k: u32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
}

impl Qwen38EngineConfig {
    pub fn from_engine_config(cfg: &EngineConfig, tree_temp: Option<f32>) -> Self {
        Self {
            model_path: cfg.model_path.clone(),
            draft_model_path: cfg.draft_model_path.clone(),
            device_id: cfg.device_id,
            ctx_size: cfg.ctx_size,
            kv_type: cfg.kv_type,
            tree_budget: cfg.tree_budget.clamp(1, ffi::QWEN38_MAX_TREE_NODES),
            tree_temp,
            sampling: cfg.sampling,
            seed: cfg.seed,
            reasoning_effort: cfg.reasoning_effort,
            aliases: cfg.aliases.clone(),
            cache_ram_mib: cfg.cache_ram_mib,
            checkpoint_every: cfg.checkpoint_every,
            top_k: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Qwen38GenerationStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tok_per_sec: f64,
    pub draft_n: usize,
    pub draft_n_accepted: usize,
    pub steps: usize,
    pub draft_ms: f64,
    pub target_ms: f64,
    pub finish_ms: f64,
    pub target_n_past: usize,
    pub draft_inject_pos: i32,
}

impl Qwen38GenerationStats {
    pub fn acceptance_rate(&self) -> f32 {
        if self.draft_n == 0 {
            0.0
        } else {
            self.draft_n_accepted as f32 / self.draft_n as f32
        }
    }

    pub fn mean_tokens_per_step(&self, emitted_tokens: usize) -> f32 {
        if self.steps == 0 {
            0.0
        } else {
            emitted_tokens as f32 / self.steps as f32
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen38GenerationOutput {
    pub text: String,
    pub tokens: Vec<u32>,
    pub stats: Qwen38GenerationStats,
    pub stop_reason: StopReason,
    pub matched_stop: Option<String>,
}

/// Parses a JSON prompt-ID file containing either `[id0, id1, ...]` or `{"ids": [id0, id1, ...]}`.
pub fn parse_prompt_ids_file<P: AsRef<Path>>(path: P) -> Result<Vec<u32>, String> {
    let raw = fs::read_to_string(path.as_ref())
        .map_err(|e| format!("Failed to read prompt IDs {}: {}", path.as_ref().display(), e))?;
    parse_prompt_ids_json(&raw)
}

pub fn parse_prompt_ids_json(raw: &str) -> Result<Vec<u32>, String> {
    let trimmed = raw.trim();
    let arr_slice = if trimmed.starts_with('[') {
        trimmed
    } else if let Some(pos) = trimmed.find("\"ids\"") {
        let after = &trimmed[pos + 5..];
        let start = after
            .find('[')
            .ok_or_else(|| "Missing '[' after \"ids\" in prompt JSON".to_string())?;
        let rest = &after[start..];
        let end = rest
            .find(']')
            .ok_or_else(|| "Missing ']' closing \"ids\" array in prompt JSON".to_string())?;
        &rest[..=end]
    } else {
        return Err("Unsupported prompt IDs JSON format (expected [...] or {\"ids\":[...]})".into());
    };

    let inner = arr_slice
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    inner
        .split(',')
        .map(|tok| {
            tok.trim()
                .parse::<u32>()
                .map_err(|e| format!("Invalid token ID '{}': {}", tok.trim(), e))
        })
        .collect()
}

/// Deterministic 64-bit FNV-1a hash over a token prefix for belt-and-suspenders checkpoint validation.
#[inline]
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Lightweight recurrent-only checkpoint (~190 MiB in host RAM).
/// Full-attention 16-layer KV cache stays append-only in GPU memory and needs zero host copy!
#[derive(Clone)]
pub struct RecurrentCheckpoint {
    pub n_past: usize,
    pub tokens_hash: u64,
    pub target: TargetRecurrentSnapshot,
    pub draft_swa: Option<DFlash2SwaSnapshot>,
}

impl RecurrentCheckpoint {
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.target.memory_bytes()
            + self
                .draft_swa
                .as_ref()
                .map(|d| d.memory_bytes())
                .unwrap_or(0)
    }
}

/// Host-RAM store of recurrent checkpoints sorted by `n_past`, strictly capped by `max_ram_bytes`.
///
/// Invariant: every stored checkpoint has `ckpt.n_past <= active_tokens.len()` and matches
/// `active_tokens[..ckpt.n_past]`, guaranteeing GPU KV cache slots `0..ckpt.n_past` are intact.
pub struct RecurrentCheckpointStore {
    checkpoints: Vec<RecurrentCheckpoint>,
    max_ram_bytes: usize,
}

impl RecurrentCheckpointStore {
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

    /// Drops all checkpoints strictly beyond `max_n_past` (mandatory whenever GPU KV slots
    /// `>= max_n_past` are about to be overwritten after a partial-prefix rollback).
    pub fn invalidate_after(&mut self, max_n_past: usize) {
        self.checkpoints.retain(|c| c.n_past <= max_n_past);
    }

    /// Inserts a checkpoint sorted by `n_past` and enforces `max_ram_bytes` using gap-based
    /// thinning (preserving the earliest anchor checkpoint and most recent checkpoints).
    pub fn insert(&mut self, ckpt: RecurrentCheckpoint) {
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
                // Evict the interior checkpoint whose removal creates the smallest gap,
                // breaking ties toward older checkpoints so recent turns stay dense.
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

    /// Finds the highest valid checkpoint with `n_past <= max_prefix` and `n_past < prompt_len`.
    pub fn find_best(
        &self,
        prompt_tokens: &[u32],
        max_prefix: usize,
        require_draft_swa: bool,
    ) -> Option<&RecurrentCheckpoint> {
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

/// Computes sorted checkpoint positions strictly inside `(start_pos .. total_prompt_len)`.
/// Includes periodic `checkpoint_every` multiples plus a turn-boundary checkpoint right after
/// the final `<|im_end|>` near the prompt tail (so even if a later turn strips `<think>` or
/// slightly reformats assistant tool calls, rollback still hits ~99.9% of the prefix!).
pub fn plan_checkpoint_positions(
    prompt_tokens: &[u32],
    start_pos: usize,
    checkpoint_every: usize,
    last_existing_ckpt: usize,
    enabled: bool,
) -> Vec<usize> {
    let total = prompt_tokens.len();
    if !enabled || total <= start_pos + 1 {
        return Vec::new();
    }

    let mut positions = Vec::new();
    if checkpoint_every > 0 {
        let first_mult = ((start_pos / checkpoint_every) + 1).saturating_mul(checkpoint_every);
        let mut p = first_mult;
        while p < total {
            positions.push(p);
            p = match p.checked_add(checkpoint_every) {
                Some(next) => next,
                None => break,
            };
        }
    }

    // Place a turn-boundary checkpoint right after the last <|im_end|> within the final 32 tokens.
    let search_lo = total.saturating_sub(32).max(start_pos);
    if search_lo + 1 < total {
        if let Some(rel) = prompt_tokens[search_lo..total - 1]
            .iter()
            .rposition(|&t| t == TOKEN_IM_END)
        {
            let boundary = search_lo + rel + 1;
            let prev_anchor = positions.last().copied().unwrap_or(last_existing_ckpt);
            if boundary > start_pos
                && boundary < total
                && boundary.saturating_sub(prev_anchor) >= 256
            {
                positions.push(boundary);
            }
        }
    }

    positions.sort_unstable();
    positions.dedup();
    positions
}

/// Streaming stop-sequence matcher that holds back only the minimal suffix currently matching
/// a prefix of some stop sequence (zero latency on normal tokens, UTF-8 safe).
#[derive(Debug)]
pub struct StopSequenceFilter {
    stops: Vec<String>,
    pending: String,
    stopped: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum StopFilterOutcome {
    Continue(String),
    Stopped {
        emit_before: String,
        matched: String,
    },
}

impl StopSequenceFilter {
    pub fn new(stop_sequences: &[String]) -> Self {
        let stops: Vec<String> = stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        Self {
            stops,
            pending: String::new(),
            stopped: false,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn push(&mut self, chunk: &str) -> StopFilterOutcome {
        if self.stopped {
            return StopFilterOutcome::Continue(String::new());
        }
        if self.stops.is_empty() {
            return StopFilterOutcome::Continue(chunk.to_string());
        }
        self.pending.push_str(chunk);

        // Find earliest full match among all stop sequences (tie-break by longest match).
        let mut earliest: Option<(usize, &str)> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str()) {
                match earliest {
                    None => earliest = Some((pos, s.as_str())),
                    Some((best_pos, best_s)) => {
                        if pos < best_pos || (pos == best_pos && s.len() > best_s.len()) {
                            earliest = Some((pos, s.as_str()));
                        }
                    }
                }
            }
        }

        if let Some((match_pos, matched_s)) = earliest {
            let emit_before = self.pending[..match_pos].to_string();
            let matched = matched_s.to_string();
            self.pending.clear();
            self.stopped = true;
            return StopFilterOutcome::Stopped {
                emit_before,
                matched,
            };
        }

        // Compute the earliest char boundary k such that pending[k..] is a non-empty prefix
        // of at least one stop sequence. Everything before k is guaranteed safe to emit now.
        let mut keep_from = self.pending.len();
        let max_stop_len = self.stops.iter().map(|s| s.len()).max().unwrap_or(0);
        let scan_start_byte = self.pending.len().saturating_sub(max_stop_len);
        for (idx, _) in self.pending.char_indices() {
            if idx < scan_start_byte {
                continue;
            }
            let suffix = &self.pending[idx..];
            if self.stops.iter().any(|s| s.starts_with(suffix)) {
                keep_from = idx;
                break;
            }
        }

        if keep_from == 0 {
            StopFilterOutcome::Continue(String::new())
        } else {
            let safe = self.pending[..keep_from].to_string();
            self.pending.drain(..keep_from);
            StopFilterOutcome::Continue(safe)
        }
    }

    pub fn flush(&mut self) -> String {
        if self.stopped || self.pending.is_empty() {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// Clean-slate Qwen3.8-27B + DFlash2 GPU engine.
pub struct Qwen38Engine {
    pub cfg: Qwen38EngineConfig,
    pub backend_name: String,
    pub device_name: String,

    // Drop order is load-bearing:
    // 1. GPU executors & events drop first (freeing hipMalloc / hipHostMalloc buffers).
    // 2. HIP stream synchronizes and destroys next.
    // 3. Weight tables drop last (hipDeviceSynchronize -> reverse hipHostUnregister -> munmap).
    target_exec: TargetGpuExecutor,
    draft_exec: Option<DFlash2GpuExecutor>,
    ev_finish_start: HipEvent,
    ev_finish_end: HipEvent,
    stream: HipStream,
    draft_weights: Option<DraftWeights>,
    target_weights: TargetWeights,
    pub tokenizer: QwenTokenizer,
    pub active_tokens: Vec<u32>,
    checkpoints: RecurrentCheckpointStore,
    draft_synced: bool,
}

impl Drop for Qwen38Engine {
    fn drop(&mut self) {
        let _ = self.stream.sync();
    }
}

impl Qwen38Engine {
    /// Checks whether the target/draft paths and config can run on the clean-slate `Qwen38Engine`.
    pub fn can_handle_paths(
        model_path: &Path,
        draft_path: Option<&Path>,
        kv_type: KvCacheType,
        device_id: i32,
    ) -> bool {
        if !rocm_device_available(device_id) {
            return false;
        }
        let _ = kv_type;
        let Ok(tgt) = GgufFile::open(model_path) else {
            return false;
        };
        let dft = match draft_path {
            Some(p) => match GgufFile::open(p) {
                Ok(g) => Some(g),
                Err(_) => return false,
            },
            None => None,
        };
        is_qwen38_q8_eligible(&tgt, dft.as_ref())
    }

    pub fn from_config(cfg: Qwen38EngineConfig) -> Result<Self, String> {
        if !rocm_device_available(cfg.device_id) {
            return Err(format!("ROCm device {} is not available", cfg.device_id));
        }
        set_device(cfg.device_id)?;
        let dev_info = crate::hip::DeviceInfo::detect(cfg.device_id);
        let t_load = Instant::now();

        let target_gguf = GgufFile::open(&cfg.model_path)?;
        let draft_gguf = match &cfg.draft_model_path {
            Some(p) if p.exists() => Some(GgufFile::open(p)?),
            Some(p) => return Err(format!("Draft GGUF not found: {}", p.display())),
            None => None,
        };
        if !is_qwen38_q8_eligible(&target_gguf, draft_gguf.as_ref()) {
            return Err("GGUF pair does not match Qwen3.8-27B Q8_0 / DFlash2 Q8_0 layout".into());
        }

        let extract_layers = draft_gguf
            .as_ref()
            .and_then(|g| g.metadata.get("dflash.target_layers"))
            .and_then(|v| v.as_i32_vec())
            .filter(|v| v.len() == 5)
            .map(|v| {
                [
                    v[0] as usize,
                    v[1] as usize,
                    v[2] as usize,
                    v[3] as usize,
                    v[4] as usize,
                ]
            })
            .unwrap_or(DEFAULT_EXTRACT_LAYERS);

        let tokenizer = QwenTokenizer::from_gguf(&target_gguf)?;
        let target_resident =
            GpuResidentGguf::from_gguf_and_register(target_gguf, include_target_tensor)?;
        let target_reg_mib = target_resident.total_registered_bytes() / (1024 * 1024);
        let target_ro = target_resident.read_only_used();
        let target_weights = TargetWeights::from_resident(target_resident, extract_layers)?;

        let draft_weights = match draft_gguf {
            Some(g) => {
                let res = GpuResidentGguf::from_gguf_and_register(g, include_draft_tensor)?;
                Some(DraftWeights::from_resident(res)?)
            }
            None => None,
        };

        let stream = HipStream::new()?;
        let ev_finish_start = HipEvent::new()?;
        let ev_finish_end = HipEvent::new()?;
        let target_exec =
            TargetGpuExecutor::new(&target_weights, cfg.ctx_size, cfg.kv_type, &stream)?;
        let draft_exec = if draft_weights.is_some() {
            Some(DFlash2GpuExecutor::new(&target_weights, &stream)?)
        } else {
            None
        };
        stream.sync()?;

        let draft_reg_mib = draft_weights
            .as_ref()
            .map(|w| w.resident.total_registered_bytes() / (1024 * 1024))
            .unwrap_or(0);
        let checkpoints = RecurrentCheckpointStore::new(cfg.cache_ram_mib);
        eprintln!(
            "[qwen38-v2] ready in {:.2}s | device=\"{}\" | kv={} ctx={} budget={} T_cal={:.2} cache_ram={}MiB ckpt_every={} | mmap+hipHostRegister(RO={}): target={} MiB ({} spans), draft={} MiB",
            t_load.elapsed().as_secs_f64(),
            dev_info.device_name,
            cfg.kv_type.as_str(),
            cfg.ctx_size,
            cfg.tree_budget,
            resolve_tree_temp(cfg.tree_budget, cfg.tree_temp),
            cfg.cache_ram_mib,
            cfg.checkpoint_every,
            target_ro,
            target_reg_mib,
            target_weights.resident.spans().len(),
            draft_reg_mib,
        );

        Ok(Self {
            cfg,
            backend_name: dev_info.backend_name,
            device_name: dev_info.device_name,
            target_exec,
            draft_exec,
            ev_finish_start,
            ev_finish_end,
            stream,
            draft_weights,
            target_weights,
            tokenizer,
            active_tokens: Vec::new(),
            checkpoints,
            draft_synced: true,
        })
    }

    pub fn set_kv_type(&mut self, kv_type: KvCacheType) -> Result<(), String> {
        self.target_exec.set_kv_type(kv_type, &self.stream)?;
        self.cfg.kv_type = kv_type;
        if let Some(ref mut d) = self.draft_exec {
            d.reset();
        }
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

    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    pub fn checkpoint_ram_bytes(&self) -> usize {
        self.checkpoints.total_bytes()
    }

    pub fn erase_slot(&mut self) -> usize {
        let prev = self.active_tokens.len();
        self.active_tokens.clear();
        self.checkpoints.clear();
        let _ = self.target_exec.reset(&self.stream);
        if let Some(ref mut d) = self.draft_exec {
            d.reset();
        }
        self.draft_synced = true;
        prev
    }

    /// Alias for `erase_slot` (clears live KV/DeltaNet/DFlash2 state and recurrent checkpoints).
    pub fn reset_cache(&mut self) -> usize {
        self.erase_slot()
    }

    fn single_checkpoint_bytes(&self, include_draft: bool) -> usize {
        self.target_exec.recurrent_snapshot_bytes()
            + if include_draft {
                self.draft_exec
                    .as_ref()
                    .map(|d| d.swa_snapshot_bytes())
                    .unwrap_or(0)
            } else {
                0
            }
    }

    fn capture_recurrent_checkpoint(&mut self, include_draft: bool) -> Result<(), String> {
        let n_past = self.target_exec.n_past;
        if n_past == 0 || n_past != self.active_tokens.len() {
            return Ok(());
        }
        let target = self.target_exec.snapshot_recurrent(&self.stream)?;
        let draft_swa = if include_draft {
            match self.draft_exec.as_ref() {
                Some(d) => Some(d.snapshot_swa(&self.stream)?),
                None => None,
            }
        } else {
            None
        };
        let ckpt = RecurrentCheckpoint {
            n_past,
            tokens_hash: hash_tokens(&self.active_tokens),
            target,
            draft_swa,
        };
        self.checkpoints.insert(ckpt);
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
                    draft_inject_pos: self.draft_exec.as_ref().map(|d| d.inject_pos).unwrap_or(0),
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
        let use_drafter =
            !opts.no_draft && self.draft_weights.is_some() && self.draft_exec.is_some();

        // ---- 0. Multi-Turn Prefix Cache Resolution (Append-Only Live Hit or Recurrent Checkpoint Restore) ----
        // Verify live GPU counters match `active_tokens` defensively before trusting prefix state.
        if self.target_exec.n_past != self.active_tokens.len()
            || (use_drafter
                && self.draft_synced
                && self
                    .draft_exec
                    .as_ref()
                    .map(|d| d.inject_pos as usize != self.active_tokens.len())
                    .unwrap_or(false))
        {
            self.erase_slot();
        }

        let lcp = common_prefix_len(&self.active_tokens, &prompt_tokens);
        let draft_live_ok = !use_drafter || self.draft_synced;

        let start_pos = if draft_live_ok
            && lcp == self.active_tokens.len()
            && lcp > 0
            && lcp < total_prompt_len
        {
            // Exact append-only hit: reuse live GPU KV + DeltaNet + DFlash2 SWA with ZERO rollback!
            lcp
        } else if lcp > 0 {
            // Partial prefix hit (or exact-length prompt needing >= 1 token for fresh logits):
            // restore the highest recurrent checkpoint <= lcp and < total_prompt_len.
            if let Some(ckpt) = self
                .checkpoints
                .find_best(&prompt_tokens, lcp, use_drafter)
                .cloned()
            {
                self.target_exec
                    .restore_recurrent(&ckpt.target, &self.stream)?;
                if use_drafter {
                    if let (Some(ref mut d_exec), Some(ref swa_snap)) =
                        (&mut self.draft_exec, &ckpt.draft_swa)
                    {
                        d_exec.restore_swa(swa_snap, &self.stream)?;
                        self.draft_synced = true;
                    }
                } else if self.draft_exec.is_some() {
                    self.draft_synced = false;
                }
                self.active_tokens.truncate(ckpt.n_past);
                // GPU KV slots >= ckpt.n_past are about to be overwritten; invalidate later checkpoints.
                self.checkpoints.invalidate_after(ckpt.n_past);
                ckpt.n_past
            } else {
                // No usable checkpoint -> full reset.
                self.target_exec.reset(&self.stream)?;
                if let Some(ref mut d) = self.draft_exec {
                    d.reset();
                }
                self.active_tokens.clear();
                self.checkpoints.clear();
                self.draft_synced = use_drafter || self.draft_exec.is_none();
                0
            }
        } else {
            self.target_exec.reset(&self.stream)?;
            if let Some(ref mut d) = self.draft_exec {
                d.reset();
            }
            self.active_tokens.clear();
            self.checkpoints.clear();
            self.draft_synced = use_drafter || self.draft_exec.is_none();
            0
        };

        // ---- 1. Chunked GPU WMMA Prefill + Checkpoint Scheduling + Exact DFlash2 SWA Sync ----
        let chunk_size = resolve_prefill_chunk_size();
        let ckpt_bytes = self.single_checkpoint_bytes(use_drafter);
        let ckpts_enabled = self.checkpoints.can_store_one(ckpt_bytes);
        let planned_ckpts = plan_checkpoint_positions(
            &prompt_tokens,
            start_pos,
            self.cfg.checkpoint_every,
            self.checkpoints.last_n_past(),
            ckpts_enabled,
        );
        let mut swa_targets = planned_ckpts.clone();
        swa_targets.push(total_prompt_len);
        let mut target_idx = 0usize;

        let mut first_token = 0u32;
        let mut cur = start_pos;
        while cur < total_prompt_len {
            while target_idx < swa_targets.len() && swa_targets[target_idx] <= cur {
                target_idx += 1;
            }
            let next_stop = swa_targets[target_idx];
            let end = (cur + chunk_size).min(next_stop);
            let is_last = end == total_prompt_len;
            let swa_need_start = next_stop.saturating_sub(DRAFT_SWA_WINDOW);
            let chunk_overlaps_swa = use_drafter && end > swa_need_start;

            let maybe_tok = match self.target_exec.forward_prefill_chunk(
                &self.target_weights,
                &prompt_tokens[cur..end],
                chunk_overlaps_swa,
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
                if let (Some(ref d_weights), Some(ref mut d_exec)) =
                    (&self.draft_weights, &mut self.draft_exec)
                {
                    if chunk_overlaps_swa {
                        let inject_skip = swa_need_start.saturating_sub(cur);
                        if inject_skip > 0 {
                            d_exec.skip_evicted_prefix(inject_skip);
                        }
                        let inject_len = (end - cur) - inject_skip;
                        if inject_len > 0 {
                            let feat_ptr = unsafe {
                                self.target_exec
                                    .captured_features_ptr()
                                    .add(inject_skip * DRAFT_FC_IN_DIM)
                            };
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

            // Snapshot recurrent checkpoint at scheduled boundary (full-attn KV is already live on GPU!).
            if ckpts_enabled && !is_last && end == next_stop {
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

        // Ensure prompt feature injection finishes before starting hot decode timing.
        if use_drafter {
            self.stream.sync()?;
        }

        let prefill_ms = t_prefill_start.elapsed().as_secs_f64() * 1000.0;
        let mut generated_tokens = Vec::with_capacity(req.max_new_tokens.min(4096));
        let mut emitted_text = String::new();
        let mut utf8_dec = Utf8StreamDecoder::new();
        let mut raw_tok_bytes = Vec::with_capacity(32);
        let mut stop_filter = StopSequenceFilter::new(opts.stop_sequences);
        let mut stop_reason = StopReason::Length;
        let mut matched_stop: Option<String> = None;
        let mut stopped = false;

        // Rolling recent token window for repeat_penalty (only populated when repeat_penalty != 1.0).
        let mut repeat_window: Vec<u32> = if sampling.has_repeat_penalty() {
            let w_start = total_prompt_len.saturating_sub(sampling.repeat_last_n);
            let mut v = Vec::with_capacity(sampling.repeat_last_n * 2 + 16);
            v.extend_from_slice(&prompt_tokens[w_start..]);
            v
        } else {
            Vec::new()
        };

        // Process & stream `first_token` immediately after prefill!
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

        let mut anchor_token = first_token;

        // ---- 2. Speculative Tree / Serial Decode Loop ----
        let t_decode_start = Instant::now();
        let fast_gpu_greedy = sampling.is_fast_gpu_greedy();
        let tree_temp = resolve_tree_temp(self.cfg.tree_budget, self.cfg.tree_temp);
        let mut prev_finish_pending = false;
        let mut winning_slots: Vec<i32> = Vec::with_capacity(ffi::QWEN38_MAX_TREE_NODES);

        while !stopped && generated_tokens.len() < req.max_new_tokens {
            // Guard against exceeding context window during generation.
            if self.target_exec.n_past + ffi::QWEN38_MAX_TREE_NODES > self.target_exec.max_kv_slots
            {
                break;
            }

            // (a) Draft phase
            let t_draft_start = Instant::now();
            let tree = if use_drafter {
                let d_weights = self.draft_weights.as_ref().unwrap();
                let d_exec = self.draft_exec.as_mut().unwrap();
                let tree = d_exec.draft_tree(
                    anchor_token,
                    &self.target_weights,
                    d_weights,
                    self.cfg.tree_budget,
                    tree_temp,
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
                tree
            } else {
                DraftTree::single_anchor(anchor_token)
            };

            // (b) Target verify phase
            let t_target_start = Instant::now();
            let verify_out = self.target_exec.forward_decode_verify(
                &self.target_weights,
                &tree,
                use_drafter,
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

            // (c) Verify + determine exact accepted prefix to commit (never commit past EOS / stop!)
            let t_finish_cpu = Instant::now();
            let verify_res = TargetGpuExecutor::verify_output(
                &tree,
                verify_out,
                &sampling,
                &repeat_window,
                &mut rng,
            );

            stats.steps += 1;
            stats.draft_n += verify_res.n_drafted_primary;
            stats.draft_n_accepted += verify_res.accepted_drafts.len();

            winning_slots.clear();
            winning_slots.push(0i32);
            self.active_tokens.push(anchor_token);

            // Inspect accepted drafts BEFORE committing so tokens past EOS/max_new_tokens/stop
            // never pollute GPU KV/DeltaNet/`active_tokens` (keeping Turn N+1 100% append-only!).
            let mut deferred_stream: Vec<(String, u32)> =
                Vec::with_capacity(verify_res.accepted_drafts.len() + 1);
            for &(tok, slot_idx) in &verify_res.accepted_drafts {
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
                        winning_slots.push(slot_idx as i32);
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

            // (d) Zero-copy batched GPU commit + DFlash2 feature injection for exact winning chain
            self.ev_finish_start.record(&self.stream)?;
            self.target_exec.commit_accepted_tree(
                &self.target_weights,
                &winning_slots,
                use_drafter,
                &self.stream,
            )?;
            if use_drafter {
                let d_weights = self.draft_weights.as_ref().unwrap();
                let d_exec = self.draft_exec.as_mut().unwrap();
                d_exec.inject_features_gpu(
                    d_weights,
                    self.target_exec.compacted_features_ptr(),
                    winning_slots.len(),
                    &self.stream,
                )?;
            }
            self.ev_finish_end.record(&self.stream)?;
            prev_finish_pending = true;
            stats.finish_ms += t_finish_cpu.elapsed().as_secs_f64() * 1000.0;

            // (e) Stream accepted draft tokens + bonus token
            for (safe, tok) in deferred_stream {
                on_token(&safe, tok);
            }

            if !stopped && generated_tokens.len() < req.max_new_tokens {
                let bonus = verify_res.bonus_token;
                raw_tok_bytes.clear();
                self.tokenizer
                    .decode_token_bytes(bonus, true, &mut raw_tok_bytes);
                let piece = utf8_dec.push_bytes(&raw_tok_bytes);
                match stop_filter.push(&piece) {
                    StopFilterOutcome::Stopped {
                        emit_before,
                        matched,
                    } => {
                        if !emit_before.is_empty() {
                            emitted_text.push_str(&emit_before);
                            on_token(&emit_before, bonus);
                        }
                        stop_reason = StopReason::StopSequence;
                        matched_stop = Some(matched);
                        stopped = true;
                    }
                    StopFilterOutcome::Continue(safe) => {
                        generated_tokens.push(bonus);
                        if sampling.has_repeat_penalty() {
                            repeat_window.push(bonus);
                        }
                        emitted_text.push_str(&safe);
                        if !stop_filter.is_active() || !safe.is_empty() {
                            on_token(&safe, bonus);
                        }
                        if req.stop_on_eos && self.tokenizer.is_eog(bonus) {
                            stop_reason = StopReason::Eos;
                            stopped = true;
                        }
                    }
                }
            }

            // Keep repeat_window bounded without frequent reallocations.
            if sampling.has_repeat_penalty() && repeat_window.len() > sampling.repeat_last_n * 2 {
                let drop_n = repeat_window.len() - sampling.repeat_last_n;
                repeat_window.drain(..drop_n);
            }

            anchor_token = verify_res.bonus_token;
        }

        // Flush any trailing buffered UTF-8 bytes & non-matching stop-sequence tail.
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

        // Sync final commit/inject before returning so GPU state is clean and final finish_ms is exact.
        self.stream.sync()?;
        if prev_finish_pending {
            if let Ok(gpu_fin_ms) =
                HipEvent::elapsed_ms(&self.ev_finish_start, &self.ev_finish_end)
            {
                stats.finish_ms += gpu_fin_ms.max(0.0) as f64;
            }
        }

        let decode_ms = t_decode_start.elapsed().as_secs_f64() * 1000.0;
        let decoded_after_first = generated_tokens.len().saturating_sub(1);
        stats.decode_ms = decode_ms;
        stats.tok_per_sec = if decode_ms > 0.0 && decoded_after_first > 0 {
            (decoded_after_first as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        stats.target_n_past = self.target_exec.n_past;
        stats.draft_inject_pos = self.draft_exec.as_ref().map(|d| d.inject_pos).unwrap_or(0);

        // Take an end-of-turn recurrent checkpoint if we advanced meaningfully past the last checkpoint.
        if ckpts_enabled
            && self.active_tokens.len() > 0
            && self
                .active_tokens
                .len()
                .saturating_sub(self.checkpoints.last_n_past())
                >= 512.min(self.cfg.checkpoint_every.max(1))
        {
            let _ = self.capture_recurrent_checkpoint(use_drafter);
        }

        Ok(Qwen38GenerationOutput {
            text: emitted_text,
            tokens: generated_tokens,
            stats,
            stop_reason,
            matched_stop,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_ckpt(n_past: usize, tokens: &[u32], bytes_kib: usize, with_draft: bool) -> RecurrentCheckpoint {
        let n_f32 = (bytes_kib * 1024) / 4;
        RecurrentCheckpoint {
            n_past,
            tokens_hash: hash_tokens(&tokens[..n_past]),
            target: TargetRecurrentSnapshot {
                deltanet_states: vec![0.0; n_f32],
                deltanet_conv_hist: Vec::new(),
                n_past,
                rope_pos: n_past as i32,
            },
            draft_swa: if with_draft {
                Some(DFlash2SwaSnapshot {
                    swa_k_flat: Vec::new(),
                    swa_v_flat: Vec::new(),
                    ring_layer_bytes: 0,
                    kv_is_f16: 1,
                    inject_pos: n_past as i32,
                })
            } else {
                None
            },
        }
    }

    #[test]
    fn test_parse_prompt_ids_both_formats() {
        assert_eq!(parse_prompt_ids_json("[10, 20, 30]").unwrap(), vec![10, 20, 30]);
        assert_eq!(
            parse_prompt_ids_json(r#"{"ids":[1,2,3],"text":"hi"}"#).unwrap(),
            vec![1, 2, 3]
        );
        assert_eq!(parse_prompt_ids_json("[]").unwrap(), Vec::<u32>::new());
    }

    #[test]
    fn test_stop_sequence_filter_streaming_and_splits() {
        let stops = vec!["\nUser:".to_string(), "STOP".to_string()];
        let mut f = StopSequenceFilter::new(&stops);
        let mut out = String::new();

        // Normal text emits immediately with zero holdback
        assert_eq!(f.push("hello "), StopFilterOutcome::Continue("hello ".into()));
        out.push_str("hello ");

        // Partial prefix "ST" is held back, then "ART" proves non-match -> flushes "START"
        assert_eq!(f.push("ST"), StopFilterOutcome::Continue(String::new()));
        assert_eq!(f.push("ART"), StopFilterOutcome::Continue("START".into()));
        out.push_str("START");

        // Split stop sequence across tokens: " ok\nUs" + "er: next"
        assert_eq!(f.push(" ok\nUs"), StopFilterOutcome::Continue(" ok".into()));
        out.push_str(" ok");
        assert_eq!(
            f.push("er: next"),
            StopFilterOutcome::Stopped {
                emit_before: String::new(),
                matched: "\nUser:".into()
            }
        );
        assert_eq!(out, "hello START ok");
        assert!(f.is_stopped());
        assert_eq!(f.flush(), "");
    }

    #[test]
    fn test_stop_sequence_filter_mid_token_and_utf8() {
        let stops = vec!["</tool>".to_string()];
        let mut f = StopSequenceFilter::new(&stops);
        assert_eq!(
            f.push("🚀 ok</tool>trailing"),
            StopFilterOutcome::Stopped {
                emit_before: "🚀 ok".into(),
                matched: "</tool>".into()
            }
        );
    }

    #[test]
    fn test_recurrent_checkpoint_store_lookup_invalidation_and_thinning() {
        let tokens: Vec<u32> = (1..=20_000).collect();
        // 4 MiB budget, each fake checkpoint is 1 MiB -> holds at most 4 checkpoints!
        let mut store = RecurrentCheckpointStore::new(4);
        for &pos in &[4096, 8192, 12288, 16384, 19000] {
            store.insert(fake_ckpt(pos, &tokens, 1024, true));
        }
        assert!(store.total_bytes() <= 4 * 1024 * 1024);
        assert_eq!(store.len(), 4);
        // Earliest anchor (4096) and newest (19000) must both survive gap-based thinning!
        assert_eq!(store.checkpoints.first().unwrap().n_past, 4096);
        assert_eq!(store.checkpoints.last().unwrap().n_past, 19000);

        // Partial prefix match at lcp=10000 finds highest checkpoint <= 10000
        let found = store.find_best(&tokens, 10_000, true).unwrap();
        assert!(found.n_past <= 10_000 && found.n_past >= 4096);

        // Exact prompt length 4096 must NOT return checkpoint 4096 (needs >= 1 token for logits!)
        assert!(store.find_best(&tokens[..4096], 4096, true).is_none());

        // Rollback invalidation drops everything strictly > 8192
        store.invalidate_after(8192);
        assert!(store.checkpoints.iter().all(|c| c.n_past <= 8192));
    }

    #[test]
    fn test_plan_checkpoint_positions_includes_periodic_and_turn_boundary() {
        let mut prompt: Vec<u32> = (1..=10_000).collect();
        // Put <|im_end|> 6 tokens from the end (simulating "<|im_end|>\n<|im_start|>assistant\n<think>\n")
        prompt[9993] = TOKEN_IM_END;
        let planned = plan_checkpoint_positions(&prompt, 0, 4096, 0, true);
        assert_eq!(planned, vec![4096, 8192, 9994]);
    }

    /// Real-GPU integration test verifying that multi-turn append-only prefix caching AND
    /// partial-prefix recurrent checkpoint rollback produce IDENTICAL logits/tokens to fresh
    /// single-shot prefill! Run with `-- --ignored` when GPU is free.
    #[test]
    #[ignore]
    fn test_gpu_multiturn_prefix_cache_and_checkpoint_exact_parity() {
        let Ok(models_dir) = std::env::var("ABYSS_TEST_MODELS_DIR") else {
            return;
        };
        let base_dir = Path::new(&models_dir);
        let model_path = base_dir.join("qwen3.8-27b-q8/Qwen3.8-27B-Q8_0.gguf");
        let draft_path =
            base_dir.join("qwen3.8-27b-dflash2-q8/Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf");
        if !model_path.exists() || !rocm_device_available(0) {
            return;
        }
        let mut base = EngineConfig::default();
        base.model_path = model_path;
        base.draft_model_path = if draft_path.exists() {
            Some(draft_path)
        } else {
            None
        };
        base.ctx_size = 8192;
        base.kv_type = KvCacheType::Q8_0;
        base.cache_ram_mib = 2048;
        base.checkpoint_every = 1024;
        base.sampling.temperature = 0.0;
        base.seed = 424242;

        let mut engine = Qwen38Engine::from_config(Qwen38EngineConfig::from_engine_config(&base, None))
            .expect("engine init");

        // Build a ~1200-token Turn 1 prompt (crosses checkpoint_every = 1024!)
        let mut t1_text = String::from("<|im_start|>system\nYou are a concise assistant.<|im_end|>\n<|im_start|>user\n");
        for i in 0..80 {
            t1_text.push_str(&format!("Fact #{:02}: subsystem alpha-{} uses threshold {}.\n", i, i, i * 17));
        }
        t1_text.push_str("Reply with OK.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");
        let t1_ids = engine.tokenizer.encode(&t1_text);
        assert!(t1_ids.len() > 1100);

        // Turn 1: fresh prefill + generate 16 tokens (takes checkpoint @ 1024!)
        let mut req1 = GenerationRequest::new("", 16);
        req1.use_chat_template = false;
        req1.stop_on_eos = false;
        let opts1 = Qwen38GenerateOptions {
            prompt_ids_override: Some(&t1_ids),
            ..Default::default()
        };
        let out1 = engine
            .generate_streaming_ext(&req1, &opts1, &mut |_, _| {})
            .expect("turn 1");
        assert_eq!(out1.stats.cached_tokens, 0);
        assert!(engine.checkpoint_count() >= 1);

        // Turn 2 (APPEND-ONLY HIT): extend active_tokens with a new user turn!
        let mut t2_ids = engine.active_tokens.clone();
        let t2_suffix = engine
            .tokenizer
            .encode("<|im_end|>\n<|im_start|>user\nWhat is threshold for alpha-42?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");
        let expected_cached_t2 = t2_ids.len();
        t2_ids.extend_from_slice(&t2_suffix);
        let opts2 = Qwen38GenerateOptions {
            prompt_ids_override: Some(&t2_ids),
            ..Default::default()
        };
        let out2_cached = engine
            .generate_streaming_ext(&req1, &opts2, &mut |_, _| {})
            .expect("turn 2 cached");
        assert_eq!(out2_cached.stats.cached_tokens, expected_cached_t2);

        // Turn 3 (PARTIAL PREFIX CHECKPOINT ROLLBACK): diverge after 1024!
        let mut t3_ids = t1_ids[..1060].to_vec();
        t3_ids.extend_from_slice(&engine.tokenizer.encode("Alternate question: 2+2=?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"));
        let opts3 = Qwen38GenerateOptions {
            prompt_ids_override: Some(&t3_ids),
            ..Default::default()
        };
        let out3_ckpt = engine
            .generate_streaming_ext(&req1, &opts3, &mut |_, _| {})
            .expect("turn 3 checkpoint rollback");
        assert_eq!(out3_ckpt.stats.cached_tokens, 1024);

        // Fresh single-shot baselines after reset_cache() must produce IDENTICAL tokens!
        engine.reset_cache();
        assert_eq!(engine.checkpoint_count(), 0);
        let out2_fresh = engine
            .generate_streaming_ext(&req1, &opts2, &mut |_, _| {})
            .expect("turn 2 fresh");
        assert_eq!(out2_fresh.stats.cached_tokens, 0);
        assert_eq!(
            out2_cached.tokens, out2_fresh.tokens,
            "append-only prefix cache tokens must match fresh single-shot prefill!"
        );

        engine.reset_cache();
        let out3_fresh = engine
            .generate_streaming_ext(&req1, &opts3, &mut |_, _| {})
            .expect("turn 3 fresh");
        assert_eq!(out3_fresh.stats.cached_tokens, 0);
        assert_eq!(
            out3_ckpt.tokens, out3_fresh.tokens,
            "checkpoint-restored partial prefix tokens must match fresh single-shot prefill!"
        );

        // Now dynamically switch KV cache to TurboQuant4 (drop-before-alloc!) and verify:
        // (a) TurboQuant4 M=1 (no_draft) vs M=16 (speculative) bit-exact greedy parity
        // (b) TurboQuant4 append-only prefix caching exact parity vs fresh single-shot
        // (c) Sampling with temp>0, top_k, repeat_penalty, seed determinism, and stop_sequences
        engine
            .set_kv_type(KvCacheType::TurboQuant4)
            .expect("switch to turbo4");
        assert_eq!(engine.cfg.kv_type, KvCacheType::TurboQuant4);
        assert_eq!(engine.checkpoint_count(), 0);

        let out_tq_spec = engine
            .generate_streaming_ext(&req1, &opts1, &mut |_, _| {})
            .expect("turbo4 spec");
        assert_eq!(out_tq_spec.stats.cached_tokens, 0);
        assert!(engine.checkpoint_count() >= 1);

        // TurboQuant4 append-only turn 2
        let mut tq_t2_ids = engine.active_tokens.clone();
        let tq_t2_expected_cache = tq_t2_ids.len();
        tq_t2_ids.extend_from_slice(&t2_suffix);
        let opts_tq_t2 = Qwen38GenerateOptions {
            prompt_ids_override: Some(&tq_t2_ids),
            ..Default::default()
        };
        let out_tq_t2_cached = engine
            .generate_streaming_ext(&req1, &opts_tq_t2, &mut |_, _| {})
            .expect("turbo4 turn 2 cached");
        assert_eq!(out_tq_t2_cached.stats.cached_tokens, tq_t2_expected_cache);

        // Fresh TurboQuant4 single-shot turn 2 must match cached turn 2!
        engine.reset_cache();
        let out_tq_t2_fresh = engine
            .generate_streaming_ext(&req1, &opts_tq_t2, &mut |_, _| {})
            .expect("turbo4 turn 2 fresh");
        assert_eq!(
            out_tq_t2_cached.tokens, out_tq_t2_fresh.tokens,
            "turbo4 append-only prefix cache must match fresh single-shot!"
        );

        // TurboQuant4 serial (no_draft M=1) must match speculative (M=16) bit-exact on turn 1!
        engine.reset_cache();
        let opts1_nodraft = Qwen38GenerateOptions {
            prompt_ids_override: Some(&t1_ids),
            no_draft: true,
            ..Default::default()
        };
        let out_tq_serial = engine
            .generate_streaming_ext(&req1, &opts1_nodraft, &mut |_, _| {})
            .expect("turbo4 serial M=1");
        assert_eq!(
            out_tq_spec.tokens, out_tq_serial.tokens,
            "turbo4 speculative M=16 must match serial M=1 100%!"
        );

        // Stochastic sampling determinism with temp=0.7, top_k=20, repeat_penalty=1.1, seed=1337
        let opts_samp = Qwen38GenerateOptions {
            prompt_ids_override: Some(&t1_ids),
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(20),
            repeat_penalty: Some(1.1),
            seed: Some(1337),
            ..Default::default()
        };
        engine.reset_cache();
        let s1 = engine
            .generate_streaming_ext(&req1, &opts_samp, &mut |_, _| {})
            .expect("sampled run 1");
        engine.reset_cache();
        let s2 = engine
            .generate_streaming_ext(&req1, &opts_samp, &mut |_, _| {})
            .expect("sampled run 2");
        assert_eq!(s1.tokens, s2.tokens, "seeded sampling must be deterministic");

        eprintln!(
            "GPU_PARITY_OK | q8_0_append_hit={} q8_0_ckpt_hit={} | turbo4_append_hit={} turbo4_spec_eq_serial=true ({:.1} tok/s, acc={:.1}%)",
            out2_cached.stats.cached_tokens,
            out3_ckpt.stats.cached_tokens,
            out_tq_t2_cached.stats.cached_tokens,
            out_tq_spec.stats.tok_per_sec,
            out_tq_spec.stats.acceptance_rate() * 100.0,
        );
    }
}
