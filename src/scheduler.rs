//! Engine-agnostic Iteration-Level Continuous Batching Scheduler.
//!
//! Owns the GPU backend on a single dedicated worker thread (zero lock contention on GPU
//! submission), coordinates `RadixKvPool` (`page_size = 64`), manages an `N`-slot active
//! recurrent pool (`--max-seqs 8`), runs interleaved chunked prefill + batched `B <= 8`
//! decode, preserves the `0.0%`-regression `B = 1` + `DFlash2` + HIP Graph fast path, and
//! guarantees instant cancel-on-disconnect and graceful preemption under memory pressure.

use crate::inkling_engine::InklingReasoningEffort;
use crate::paged_kv::{
    CheckpointKind, KvPoolMetrics, NodeId, PurgeStats, RadixKvConfig, RadixKvPool,
    SequencePageTable, DEFAULT_CHECKPOINT_STRIDE_TOKENS, KV_PAGE_SIZE,
};
use crate::quant::KvCacheType;
use crate::sampler::{sample_token_from_logits, ExtendedSamplingParams, PhiloxRng};
use crate::server::ServerStopReason;
use crate::tokenizer::{ReasoningEffort, Utf8StreamDecoder};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Maximum speculative verify draft window (used for pre-allocating page-boundary headroom on `B=1`).
pub const SCHEDULER_MAX_VERIFY_M: usize = 8;

/// Configuration for the continuous-batching GPU scheduler.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Maximum concurrently active sequences (`--max-seqs`, default 8).
    pub max_running_seqs: usize,
    /// Chunk size in tokens for interleaved prefill (`--prefill-chunk`, default 512).
    pub prefill_chunk_tokens: usize,
    /// Number of batched decode ticks between prefill chunks when decoders are active.
    pub decode_ticks_per_prefill_chunk: usize,
    /// Pinned KV pool fraction above which the scheduler preempts the newest sequence.
    pub preemption_watermark: f64,
    /// Periodic Host-RAM recurrent checkpoint interval during long prefills (tokens).
    pub checkpoint_stride_tokens: usize,
    /// Idle TTL reaper poll interval.
    pub reaper_interval: Duration,
    /// Unified Paged KV + Radix Prefix Tree + Host-RAM checkpoint configuration.
    pub kv_config: RadixKvConfig,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_running_seqs: 8,
            prefill_chunk_tokens: 512,
            decode_ticks_per_prefill_chunk: 2,
            preemption_watermark: 0.95,
            checkpoint_stride_tokens: DEFAULT_CHECKPOINT_STRIDE_TOKENS,
            reaper_interval: Duration::from_secs(5),
            kv_config: RadixKvConfig::default(),
        }
    }
}

/// Static model/engine metadata cached for lock-free HTTP handlers (`/v1/models`, `/props`, etc.).
#[derive(Debug, Clone)]
pub struct BackendMetadata {
    pub ctx_size: usize,
    pub max_slots: usize,
    pub vocab_size: usize,
    pub num_kv_pages: usize,
    pub model_path_display: String,
    pub aliases: Vec<String>,
    pub kv_type: KvCacheType,
    pub default_sampling: ExtendedSamplingParams,
    pub default_seed: u64,
    pub reasoning_effort: ReasoningEffort,
    pub is_inkling_chat: bool,
    pub inkling_reasoning_effort: InklingReasoningEffort,
    pub supports_dflash2: bool,
}

/// Per-sequence input descriptor for a `B <= 8` batched decode tick.
#[derive(Debug, Clone)]
pub struct BatchedDecodeItem<'a> {
    pub slot_id: usize,
    pub token: u32,
    pub pos: usize,
    pub block_table: &'a [u32],
    pub sampling: ExtendedSamplingParams,
}

/// Output of a `B = 1` speculative (`DFlash2`) decode step.
#[derive(Debug, Clone, Default)]
pub struct B1SpecStepResult {
    pub emitted_tokens: Vec<u32>,
    pub draft_n: usize,
    pub draft_n_accepted: usize,
    pub draft_ms: f64,
    pub target_ms: f64,
    pub finish_ms: f64,
}

/// Output of a `B = 1` serial (`M = 1` HIP Graph) decode step.
#[derive(Debug, Clone, Default)]
pub struct B1DecodeStepResult {
    pub token: u32,
    pub target_ms: f64,
}

/// Output of a `B <= 8` batched decode tick.
#[derive(Debug, Clone, Default)]
pub struct BatchedDecodeStepResult {
    pub tokens: Vec<u32>,
    pub target_ms: f64,
}

/// Output of the final chunk of paged prefill (`want_logits == true`).
pub enum PrefillOutput {
    /// Fast fused GPU greedy argmax token (`4` bytes D2H, zero CPU vocab scan).
    GreedyToken(u32),
    /// Full `[vocab]` FP32 logits for general temperature/top-p/top-k/repeat-penalty sampling.
    FullLogits(Vec<f32>),
}

/// Per-sequence input descriptor for a `B = 2` batched `DFlash2` speculative step
/// (`2` sequences x `M <= 4` = `<= 8` total tokens verified in ONE target forward pass).
#[derive(Debug, Clone)]
pub struct B2SpecItem<'a> {
    pub slot_id: usize,
    pub draft_slot: usize,
    pub anchor_token: u32,
    pub anchor_pos: usize,
    pub block_table: &'a [u32],
    pub sampling: ExtendedSamplingParams,
    /// Upper bound on total verified tokens for this sequence (`1..=4`).
    pub max_draft_len: usize,
}

/// Output of a `B = 2` batched `DFlash2` speculative decode step.
#[derive(Debug, Clone, Default)]
pub struct B2SpecStepResult {
    pub seqs: [B1SpecStepResult; 2],
}

/// Per-sequence segment for `prefill_packed_paged` (packs `K = 2..=8` prefilling sequences
/// into ONE shared MoE/GEMM/HC/AttnRes forward pass).
#[derive(Debug, Clone)]
pub struct PackedPrefillItem<'a> {
    pub slot_id: usize,
    pub tokens: &'a [u32],
    pub start_pos: usize,
    pub block_table: &'a [u32],
    pub want_logits: bool,
    pub fast_gpu_greedy: bool,
    /// Optional DFlash2 drafter slot (`Some(0)` or `Some(1)`) to capture & inject features into.
    pub draft_slot: Option<usize>,
}

/// Engine-agnostic GPU backend trait implemented by `InklingEngine` (Phase 1) and
/// `FlashNextEngine` (Phase 2). All methods run exclusively on the single GPU scheduler thread.
pub trait ContinuousBatchBackend: Send + 'static {
    fn metadata(&self) -> BackendMetadata;

    /// Returns the backend's preferred maximum single-sequence prefill chunk size (e.g. `1024`)
    /// used automatically when no other sequence is actively decoding. Returning `0` keeps
    /// `SchedulerConfig::prefill_chunk_tokens`.
    fn max_prefill_chunk(&self) -> usize {
        0
    }

    /// Number of independent GPU DFlash2 SWA ring slots supported concurrently (`0`, `1`, or `2`).
    fn drafter_num_slots(&self) -> usize {
        if self.metadata().supports_dflash2 {
            1
        } else {
            0
        }
    }

    /// Returns a thread-safe prompt encoder closure so HTTP worker threads tokenize in parallel
    /// off the GPU critical path (return `None` to fall back to `encode_text` on the GPU thread).
    fn thread_safe_encoder(&self) -> Option<Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>> {
        None
    }

    /// Returns `true` when this backend uses the Qwen4 (`qwen4moe`) chat template, anti-injection
    /// encoding, and `<think>` / `<tool_call>` parser.
    fn is_qwen4_chat(&self) -> bool {
        false
    }

    /// Returns a thread-safe `QwenTokenizer` for parallel Qwen4 anti-injection chat encoding.
    fn thread_safe_qwen4_tokenizer(&self) -> Option<Arc<crate::tokenizer::QwenTokenizer>> {
        None
    }

    fn encode_text(&self, text: &str) -> Vec<u32>;
    fn is_eog(&self, token_id: u32) -> bool;
    fn decode_token_bytes(&self, token_id: u32, out: &mut Vec<u8>);

    /// Whether prefix hits require a stored recurrent checkpoint at the resume boundary.
    /// `true` for hybrid recurrent models (`Inkling` `sconv`+SWA, `Flash-Next` `DeltaNet`).
    fn requires_recurrent_checkpoint(&self) -> bool {
        true
    }

    fn set_kv_type(&mut self, kv: KvCacheType) -> Result<(), String> {
        let _ = kv;
        Err("Dynamic KV type switching is not supported in continuous-batching server mode".into())
    }

    /// Resets per-slot GPU recurrent state (`sconv`+SWA or `DeltaNet`+Conv1D+PLE+idx_tail) to 0.
    fn reset_slot(&mut self, slot_id: usize) -> Result<(), String>;

    /// Captures a compact Host-RAM recurrent checkpoint for `slot_id` at exact page-aligned `pos_tokens`.
    fn snapshot_slot(&mut self, slot_id: usize, pos_tokens: usize) -> Result<Vec<u8>, String>;

    /// Restores a previously captured Host-RAM recurrent checkpoint into `slot_id`.
    fn restore_slot(&mut self, slot_id: usize, data: &[u8]) -> Result<(), String>;

    /// Invalidates/resets all DFlash2 drafter slots.
    fn invalidate_drafter(&mut self) {}

    /// Invalidates/resets one specific DFlash2 drafter slot (`0` or `1`).
    fn invalidate_drafter_slot(&mut self, draft_slot: usize) {
        if draft_slot == 0 {
            self.invalidate_drafter();
        }
    }

    /// Runs one chunk of single-sequence paged prefill into `slot_id`.
    ///
    /// - Writes Full/QSA KV into physical pages referenced by `block_table`.
    /// - When `want_logits` is `true`, returns either `PrefillOutput::GreedyToken` (when
    ///   `fast_gpu_greedy` is `true`) or `PrefillOutput::FullLogits` for the final token in `tokens`.
    /// - When `capture_draft_features` is `true`, feeds trailing hidden states to DFlash2 slot `0`.
    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk_paged(
        &mut self,
        slot_id: usize,
        tokens: &[u32],
        start_pos: usize,
        block_table: &[u32],
        want_logits: bool,
        fast_gpu_greedy: bool,
        capture_draft_features: bool,
    ) -> Result<Option<PrefillOutput>, String>;

    /// Single-sequence paged prefill targeting an explicit optional DFlash2 drafter slot (`0` or `1`).
    #[allow(clippy::too_many_arguments)]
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
        self.prefill_chunk_paged(
            slot_id,
            tokens,
            start_pos,
            block_table,
            want_logits,
            fast_gpu_greedy,
            draft_slot == Some(0),
        )
    }

    /// Packs `K = 2..=8` prefilling sequences into ONE shared MoE/GEMM/HC/AttnRes forward pass.
    /// Default fallback loops `prefill_chunk_paged_with_draft_slot` sequentially.
    fn prefill_packed_paged(
        &mut self,
        segments: &[PackedPrefillItem<'_>],
    ) -> Result<Vec<Option<PrefillOutput>>, String> {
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
        Ok(outs)
    }

    /// Zero-regression `B = 1` + `DFlash2` (`M <= 8`) speculative decode step over Paged KV (slot 0).
    fn step_b1_speculative_paged(
        &mut self,
        slot_id: usize,
        anchor_token: u32,
        anchor_pos: usize,
        block_table: &[u32],
        sampling: &ExtendedSamplingParams,
        recent_tokens: &[u32],
        rng: &mut PhiloxRng,
    ) -> Result<B1SpecStepResult, String>;

    /// `B = 1` + `DFlash2` (`M <= 8`) speculative decode step using an explicit drafter slot (`0` or `1`).
    #[allow(clippy::too_many_arguments)]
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
        if draft_slot == 0 {
            self.step_b1_speculative_paged(
                slot_id,
                anchor_token,
                anchor_pos,
                block_table,
                sampling,
                recent_tokens,
                rng,
            )
        } else {
            let dec = self.step_b1_decode_paged(
                slot_id,
                anchor_token,
                anchor_pos,
                block_table,
                sampling,
                recent_tokens,
                rng,
            )?;
            Ok(B1SpecStepResult {
                emitted_tokens: vec![dec.token],
                target_ms: dec.target_ms,
                ..Default::default()
            })
        }
    }

    /// Batched `B = 2` `DFlash2` speculative decode (`2` sequences x `M <= 4` = `<= 8` tokens
    /// verified in ONE target forward pass). Default falls back to `step_batched_decode_paged`.
    fn step_b2_speculative_paged(
        &mut self,
        items: &[B2SpecItem<'_>; 2],
        recent_tokens: [&[u32]; 2],
        rngs: [&mut PhiloxRng; 2],
    ) -> Result<B2SpecStepResult, String> {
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
        Ok(B2SpecStepResult {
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
        })
    }

    /// Zero-regression `B = 1` serial (`M = 1` HIP Graph) decode step over Paged KV.
    fn step_b1_decode_paged(
        &mut self,
        slot_id: usize,
        token: u32,
        pos: usize,
        block_table: &[u32],
        sampling: &ExtendedSamplingParams,
        recent_tokens: &[u32],
        rng: &mut PhiloxRng,
    ) -> Result<B1DecodeStepResult, String>;

    /// Batched `B <= 8` continuous-batching decode tick across independent sequences.
    fn step_batched_decode_paged(
        &mut self,
        items: &[BatchedDecodeItem<'_>],
        recent_tokens: &[&[u32]],
        rngs: &mut [&mut PhiloxRng],
    ) -> Result<BatchedDecodeStepResult, String>;
}

/// State preserved across graceful preemption so resumed requests emit zero duplicate tokens
/// and report accurate end-to-end totals.
#[derive(Debug)]
struct PreemptedSeqState {
    original_prompt_len: usize,
    generated_tokens: Vec<u32>,
    emitted_text: String,
    pending_text: String,
    utf8_decoder: Utf8StreamDecoder,
    prefill_ms: f64,
    decode_start: Option<Instant>,
    steps: usize,
    target_ms: f64,
}

/// Unified request submitted by `/v1/chat/completions`, `/v1/responses`, or `/v1/completions`.
#[derive(Debug)]
pub struct ScheduledRequest {
    pub req_id: u64,
    /// Pre-encoded prompt token IDs (if empty, `prompt_text` is encoded on the scheduler thread).
    pub prompt_tokens: Vec<u32>,
    pub prompt_text: String,
    /// Optional character/token boundary of system prompt + tools for priority checkpointing.
    pub system_prefix_tokens: usize,
    pub max_new_tokens: usize,
    pub stop_on_eos: bool,
    pub stop_sequences: Vec<String>,
    pub sampling: ExtendedSamplingParams,
    pub seed: u64,
    pub no_draft: bool,
    pub session_key: Option<String>,
    pub stream_tx: mpsc::Sender<StreamEventMsg>,
    preempt_state: Option<PreemptedSeqState>,
}

impl ScheduledRequest {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        req_id: u64,
        prompt_tokens: Vec<u32>,
        prompt_text: String,
        system_prefix_tokens: usize,
        max_new_tokens: usize,
        stop_on_eos: bool,
        stop_sequences: Vec<String>,
        sampling: ExtendedSamplingParams,
        seed: u64,
        no_draft: bool,
        session_key: Option<String>,
        stream_tx: mpsc::Sender<StreamEventMsg>,
    ) -> Self {
        Self {
            req_id,
            prompt_tokens,
            prompt_text,
            system_prefix_tokens,
            max_new_tokens,
            stop_on_eos,
            stop_sequences,
            sampling,
            seed,
            no_draft,
            session_key,
            stream_tx,
            preempt_state: None,
        }
    }
}

/// Completion summary emitted at the end of a scheduled request.
#[derive(Debug, Clone)]
pub struct CompletedRequestSummary {
    pub full_text: String,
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
    pub target_n_past: usize,
    pub stop_reason: ServerStopReason,
}

/// Streaming events delivered from the GPU scheduler thread to an HTTP worker thread.
#[derive(Debug, Clone)]
pub enum StreamEventMsg {
    Token { piece: String, token_id: u32 },
    Finished(CompletedRequestSummary),
    Error(String),
}

/// Live telemetry snapshot served at `GET /v1/metrics`.
#[derive(Debug, Clone, Default)]
pub struct SchedulerMetricsSnapshot {
    pub running_seqs: usize,
    pub waiting_seqs: usize,
    pub max_running_seqs: usize,
    pub active_slots_used: usize,
    pub active_slots_total: usize,
    pub completed_requests_total: u64,
    pub cancelled_requests_total: u64,
    pub preemptions_total: u64,
    pub b1_fast_steps_total: u64,
    pub b2_spec_steps_total: u64,
    pub batched_decode_steps_total: u64,
    pub prefill_chunks_total: u64,
    pub packed_prefill_batches_total: u64,
    pub kv: KvPoolMetrics,
}

enum SchedulerCommand {
    Submit(ScheduledRequest),
    Cancel(u64),
    GetMetrics(mpsc::Sender<SchedulerMetricsSnapshot>),
    PurgeSession {
        key: String,
        reply: mpsc::Sender<PurgeStats>,
    },
    EraseCache(mpsc::Sender<PurgeStats>),
    SetKvType {
        kv: KvCacheType,
        reply: mpsc::Sender<Result<(), String>>,
    },
    Shutdown,
}

/// Thread-safe handle shared by all HTTP worker threads to submit/cancel requests and query metrics.
#[derive(Clone)]
pub struct SchedulerHandle {
    cmd_tx: mpsc::Sender<SchedulerCommand>,
    meta: Arc<BackendMetadata>,
    encoder: Option<Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>>,
    qwen4_chat: bool,
    qwen4_tokenizer: Option<Arc<crate::tokenizer::QwenTokenizer>>,
    next_req_id: Arc<AtomicU64>,
    shutdown_flag: Arc<AtomicBool>,
}

impl SchedulerHandle {
    #[inline]
    pub fn metadata(&self) -> &BackendMetadata {
        &self.meta
    }

    #[inline]
    pub fn is_qwen4_chat(&self) -> bool {
        self.qwen4_chat
    }

    #[inline]
    pub fn qwen4_tokenizer(&self) -> Option<&crate::tokenizer::QwenTokenizer> {
        self.qwen4_tokenizer.as_deref()
    }

    #[inline]
    pub fn is_shutdown(&self) -> bool {
        self.shutdown_flag.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn alloc_req_id(&self) -> u64 {
        self.next_req_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Tokenizes on the calling HTTP worker thread when a thread-safe encoder is available.
    pub fn try_encode_parallel(&self, text: &str) -> Option<Vec<u32>> {
        self.encoder.as_ref().map(|f| f(text))
    }

    pub fn submit(
        &self,
        req: ScheduledRequest,
    ) -> Result<(), String> {
        self.cmd_tx
            .send(SchedulerCommand::Submit(req))
            .map_err(|_| "GPU scheduler thread has stopped".to_string())
    }

    pub fn cancel(&self, req_id: u64) {
        let _ = self.cmd_tx.send(SchedulerCommand::Cancel(req_id));
    }

    pub fn metrics(&self) -> Result<SchedulerMetricsSnapshot, String> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(SchedulerCommand::GetMetrics(tx))
            .map_err(|_| "GPU scheduler thread has stopped".to_string())?;
        rx.recv_timeout(Duration::from_secs(10))
            .map_err(|_| "Timed out waiting for scheduler metrics".to_string())
    }

    pub fn purge_session(&self, key: String) -> Result<PurgeStats, String> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(SchedulerCommand::PurgeSession { key, reply: tx })
            .map_err(|_| "GPU scheduler thread has stopped".to_string())?;
        rx.recv_timeout(Duration::from_secs(10))
            .map_err(|_| "Timed out waiting for session purge".to_string())
    }

    pub fn erase_cache(&self) -> Result<PurgeStats, String> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(SchedulerCommand::EraseCache(tx))
            .map_err(|_| "GPU scheduler thread has stopped".to_string())?;
        rx.recv_timeout(Duration::from_secs(10))
            .map_err(|_| "Timed out waiting for cache erase".to_string())
    }

    pub fn set_kv_type(&self, kv: KvCacheType) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(SchedulerCommand::SetKvType { kv, reply: tx })
            .map_err(|_| "GPU scheduler thread has stopped".to_string())?;
        rx.recv_timeout(Duration::from_secs(10))
            .map_err(|_| "Timed out waiting for set_kv_type".to_string())?
    }

    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Relaxed);
        let _ = self.cmd_tx.send(SchedulerCommand::Shutdown);
    }
}

/// Running GPU scheduler thread wrapper (joins cleanly on drop/shutdown).
pub struct SchedulerRunner {
    handle: SchedulerHandle,
    join: Option<JoinHandle<()>>,
}

impl SchedulerRunner {
    pub fn spawn<B: ContinuousBatchBackend>(backend: B, mut cfg: SchedulerConfig) -> Self {
        let meta = backend.metadata();
        let encoder = backend.thread_safe_encoder();
        let qwen4_chat = backend.is_qwen4_chat();
        let qwen4_tokenizer = backend.thread_safe_qwen4_tokenizer();
        cfg.max_running_seqs = cfg.max_running_seqs.clamp(1, meta.max_slots.max(1));
        cfg.kv_config.num_pages = meta.num_kv_pages.max(1);
        cfg.prefill_chunk_tokens = cfg.prefill_chunk_tokens.clamp(KV_PAGE_SIZE, 2048);

        let (cmd_tx, cmd_rx) = mpsc::channel();
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let handle = SchedulerHandle {
            cmd_tx,
            meta: Arc::new(meta),
            encoder,
            qwen4_chat,
            qwen4_tokenizer,
            next_req_id: Arc::new(AtomicU64::new(1)),
            shutdown_flag: Arc::clone(&shutdown_flag),
        };

        let join = thread::Builder::new()
            .name("abyss-gpu-scheduler".into())
            .spawn(move || {
                let mut core = SchedulerCore::new(backend, cfg, cmd_rx, shutdown_flag);
                core.run_loop();
            })
            .expect("failed to spawn abyss-gpu-scheduler thread");

        Self {
            handle,
            join: Some(join),
        }
    }

    pub fn handle(&self) -> SchedulerHandle {
        self.handle.clone()
    }

    pub fn shutdown_and_join(mut self) {
        self.handle.shutdown();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for SchedulerRunner {
    fn drop(&mut self) {
        self.handle.shutdown();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

// ============================================================================
// Internal Active Sequence State & Stop-Sequence Filter
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeqPhase {
    Prefilling,
    Decoding,
}

struct ActiveSequence {
    req_id: u64,
    slot_id: usize,
    phase: SeqPhase,
    prompt_tokens: Vec<u32>,
    original_prompt_len: usize,
    /// All committed tokens so far (`prompt_tokens[..pos]` during prefill, then `+ generated`).
    all_tokens: Vec<u32>,
    /// Number of tokens processed into GPU KV + recurrent state so far.
    pos: usize,
    /// Number of prompt tokens satisfied from Radix KV prefix cache.
    cached_tokens: usize,
    /// Pending anchor token to feed on the next decode step (already emitted to the client!).
    pending_token: Option<u32>,
    /// Page-aligned system prompt + tools boundary for `SystemBoundary` checkpointing.
    system_boundary_pos: usize,
    /// Last committed Radix `NodeId` that received a Host-RAM checkpoint.
    last_ckpt_node: Option<NodeId>,
    /// Whether `SystemBoundary` checkpoint has been stored for this sequence.
    system_ckpt_saved: bool,
    /// Page table pinning this sequence's physical GPU KV pages.
    page_table: SequencePageTable,
    /// Generation parameters & per-sequence RNG.
    max_new_tokens: usize,
    stop_on_eos: bool,
    stop_sequences: Vec<String>,
    max_stop_len: usize,
    sampling: ExtendedSamplingParams,
    rng: PhiloxRng,
    no_draft: bool,
    session_key: Option<String>,
    /// Streaming UTF-8 & stop-sequence state.
    utf8_decoder: Utf8StreamDecoder,
    raw_bytes_buf: Vec<u8>,
    generated_tokens: Vec<u32>,
    /// Unsent tail held back to match potential multi-token stop sequences cleanly.
    pending_text: String,
    /// Full emitted text delivered to the client so far.
    emitted_text: String,
    stream_tx: mpsc::Sender<StreamEventMsg>,
    /// Timing & speculative counters.
    prefill_ms: f64,
    decode_start: Option<Instant>,
    draft_n: usize,
    draft_n_accepted: usize,
    steps: usize,
    draft_ms: f64,
    target_ms: f64,
    finish_ms: f64,
    admitted_at: Instant,
}

impl ActiveSequence {
    /// Pushes one newly generated token, updates UTF-8 & stop-sequence holdback, and streams
    /// safe pieces to `stream_tx`. Returns `Some(stop_reason)` if generation should terminate,
    /// or `Err(())` if the client disconnected (channel receiver dropped).
    fn on_generated_token(
        &mut self,
        backend: &dyn ContinuousBatchBackend,
        tok_id: u32,
    ) -> Result<Option<ServerStopReason>, ()> {
        if self.stop_on_eos && backend.is_eog(tok_id) {
            self.flush_pending_text(None)?;
            return Ok(Some(ServerStopReason::Eos));
        }

        self.generated_tokens.push(tok_id);
        self.raw_bytes_buf.clear();
        backend.decode_token_bytes(tok_id, &mut self.raw_bytes_buf);
        let piece = self.utf8_decoder.push_bytes(&self.raw_bytes_buf);

        if self.stop_sequences.is_empty() {
            if !piece.is_empty() {
                self.emitted_text.push_str(&piece);
            }
            self.stream_tx
                .send(StreamEventMsg::Token {
                    piece,
                    token_id: tok_id,
                })
                .map_err(|_| ())?;
        } else {
            self.pending_text.push_str(&piece);
            if let Some(cut_idx) = find_earliest_stop(&self.pending_text, &self.stop_sequences) {
                let emit_prefix = self.pending_text[..cut_idx].to_string();
                self.pending_text.clear();
                if !emit_prefix.is_empty() {
                    self.emitted_text.push_str(&emit_prefix);
                    self.stream_tx
                        .send(StreamEventMsg::Token {
                            piece: emit_prefix,
                            token_id: tok_id,
                        })
                        .map_err(|_| ())?;
                }
                return Ok(Some(ServerStopReason::StopSequence));
            }

            // Emit any safe prefix that cannot possibly be the start of any stop sequence.
            let hold = self.max_stop_len.saturating_sub(1);
            if self.pending_text.len() > hold {
                let mut split_at = self.pending_text.len() - hold;
                while split_at > 0 && !self.pending_text.is_char_boundary(split_at) {
                    split_at -= 1;
                }
                if split_at > 0 {
                    let safe = self.pending_text[..split_at].to_string();
                    self.pending_text.drain(..split_at);
                    self.emitted_text.push_str(&safe);
                    self.stream_tx
                        .send(StreamEventMsg::Token {
                            piece: safe,
                            token_id: tok_id,
                        })
                        .map_err(|_| ())?;
                }
            }
        }

        if self.max_new_tokens > 0 && self.generated_tokens.len() >= self.max_new_tokens {
            self.flush_pending_text(Some(tok_id))?;
            return Ok(Some(ServerStopReason::Length));
        }

        Ok(None)
    }

    fn flush_pending_text(&mut self, last_tok_id: Option<u32>) -> Result<(), ()> {
        let tail_utf8 = self.utf8_decoder.flush();
        if !tail_utf8.is_empty() {
            self.pending_text.push_str(&tail_utf8);
        }
        if !self.pending_text.is_empty() {
            let cut = find_earliest_stop(&self.pending_text, &self.stop_sequences);
            let to_emit = match cut {
                Some(idx) => self.pending_text[..idx].to_string(),
                None => std::mem::take(&mut self.pending_text),
            };
            self.pending_text.clear();
            if !to_emit.is_empty() {
                self.emitted_text.push_str(&to_emit);
                self.stream_tx
                    .send(StreamEventMsg::Token {
                        piece: to_emit,
                        token_id: last_tok_id.unwrap_or(0),
                    })
                    .map_err(|_| ())?;
            }
        }
        Ok(())
    }

    fn build_summary(&self, stop_reason: ServerStopReason) -> CompletedRequestSummary {
        let decode_ms = self
            .decode_start
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let n_gen = self.generated_tokens.len();
        let tok_per_sec = if decode_ms > 0.0 && n_gen > 0 {
            n_gen as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let acceptance_rate = if self.draft_n > 0 {
            self.draft_n_accepted as f32 / self.draft_n as f32
        } else {
            0.0
        };
        CompletedRequestSummary {
            full_text: self.emitted_text.clone(),
            tokens: self.generated_tokens.clone(),
            prompt_tokens: self.original_prompt_len,
            cached_tokens: self.cached_tokens,
            prefill_ms: self.prefill_ms,
            decode_ms,
            tok_per_sec,
            draft_n: self.draft_n,
            draft_n_accepted: self.draft_n_accepted,
            acceptance_rate,
            steps: self.steps,
            draft_ms: self.draft_ms,
            target_ms: self.target_ms,
            finish_ms: self.finish_ms,
            target_n_past: self.pos,
            stop_reason,
        }
    }
}

fn find_earliest_stop(haystack: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(idx) = haystack.find(stop.as_str()) {
            best = Some(match best {
                Some(b) => b.min(idx),
                None => idx,
            });
        }
    }
    best
}

// ============================================================================
// Single-Thread Continuous Batching Scheduler Core
// ============================================================================

struct SchedulerCore<B: ContinuousBatchBackend> {
    backend: B,
    cfg: SchedulerConfig,
    cmd_rx: mpsc::Receiver<SchedulerCommand>,
    shutdown_flag: Arc<AtomicBool>,
    kv_pool: RadixKvPool,
    free_slots: Vec<usize>,
    waiting: VecDeque<ScheduledRequest>,
    running: Vec<ActiveSequence>,
    /// Tracks which `req_id` owns each live DFlash2 SWA drafter slot (`0` and `1`).
    drafter_slots: [Option<u64>; 2],
    b2_dflash_enabled: bool,
    packed_prefill_enabled: bool,
    decode_ticks_since_prefill: usize,
    last_reap_at: Instant,
    completed_requests_total: u64,
    cancelled_requests_total: u64,
    preemptions_total: u64,
    b1_fast_steps_total: u64,
    b2_spec_steps_total: u64,
    batched_decode_steps_total: u64,
    prefill_chunks_total: u64,
    packed_prefill_batches_total: u64,
}

impl<B: ContinuousBatchBackend> SchedulerCore<B> {
    fn new(
        backend: B,
        cfg: SchedulerConfig,
        cmd_rx: mpsc::Receiver<SchedulerCommand>,
        shutdown_flag: Arc<AtomicBool>,
    ) -> Self {
        let max_slots = cfg.max_running_seqs.max(1);
        let mut free_slots = Vec::with_capacity(max_slots);
        // Pop hands out slots 0, 1, 2, ... deterministically so solo B=1 prefers slot 0.
        for s in (0..max_slots).rev() {
            free_slots.push(s);
        }
        let kv_pool = RadixKvPool::new(cfg.kv_config.clone());
        let b2_dflash_enabled = std::env::var("ABYSS_B2_DFLASH")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true);
        let packed_prefill_enabled = std::env::var("ABYSS_PACKED_PREFILL")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true);
        Self {
            backend,
            cfg,
            cmd_rx,
            shutdown_flag,
            kv_pool,
            free_slots,
            waiting: VecDeque::new(),
            running: Vec::new(),
            drafter_slots: [None, None],
            b2_dflash_enabled,
            packed_prefill_enabled,
            decode_ticks_since_prefill: 0,
            last_reap_at: Instant::now(),
            completed_requests_total: 0,
            cancelled_requests_total: 0,
            preemptions_total: 0,
            b1_fast_steps_total: 0,
            b2_spec_steps_total: 0,
            batched_decode_steps_total: 0,
            prefill_chunks_total: 0,
            packed_prefill_batches_total: 0,
        }
    }

    #[inline]
    fn max_drafter_slots(&self) -> usize {
        let raw = self.backend.drafter_num_slots().min(2);
        if self.b2_dflash_enabled {
            raw
        } else {
            raw.min(1)
        }
    }

    #[inline]
    fn drafter_slot_of(&self, req_id: u64) -> Option<usize> {
        self.drafter_slots
            .iter()
            .position(|&owner| owner == Some(req_id))
    }

    fn ensure_drafter_slot_for(&mut self, req_id: u64) -> Option<usize> {
        if let Some(s) = self.drafter_slot_of(req_id) {
            return Some(s);
        }
        let limit = self.max_drafter_slots();
        for s in 0..limit {
            if self.drafter_slots[s].is_none() {
                self.backend.invalidate_drafter_slot(s);
                self.drafter_slots[s] = Some(req_id);
                return Some(s);
            }
        }
        // Evict stale owner (if a req_id is no longer in `running`)
        for s in 0..limit {
            if let Some(old_id) = self.drafter_slots[s] {
                if !self.running.iter().any(|r| r.req_id == old_id) {
                    self.backend.invalidate_drafter_slot(s);
                    self.drafter_slots[s] = Some(req_id);
                    return Some(s);
                }
            }
        }
        None
    }

    fn release_drafter_slot_of(&mut self, req_id: u64, reset_gpu: bool) {
        for s in 0..self.drafter_slots.len() {
            if self.drafter_slots[s] == Some(req_id) {
                self.drafter_slots[s] = None;
                if reset_gpu {
                    self.backend.invalidate_drafter_slot(s);
                }
            }
        }
    }

    fn release_all_drafter_slots(&mut self) {
        if self.drafter_slots.iter().any(|s| s.is_some()) {
            self.drafter_slots = [None, None];
            self.backend.invalidate_drafter();
        }
    }

    fn run_loop(&mut self) {
        loop {
            if self.running.is_empty() && self.waiting.is_empty() {
                match self.cmd_rx.recv_timeout(self.cfg.reaper_interval) {
                    Ok(cmd) => {
                        if !self.handle_command(cmd) {
                            break;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        self.maybe_reap_idle();
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }

            // Drain all queued commands without blocking before every GPU step.
            let mut should_stop = false;
            while let Ok(cmd) = self.cmd_rx.try_recv() {
                if !self.handle_command(cmd) {
                    should_stop = true;
                    break;
                }
            }
            if should_stop || self.shutdown_flag.load(Ordering::Relaxed) {
                break;
            }

            self.maybe_reap_idle();
            self.admit_waiting();

            if self.running.is_empty() {
                continue;
            }

            self.step_once();
        }

        // Clean shutdown: release all active sequences cleanly.
        let now = Instant::now();
        for mut seq in self.running.drain(..) {
            self.kv_pool.release_sequence(&mut seq.page_table, now);
            self.free_slots.push(seq.slot_id);
        }
    }

    fn handle_command(&mut self, cmd: SchedulerCommand) -> bool {
        match cmd {
            SchedulerCommand::Submit(mut req) => {
                if req.prompt_tokens.is_empty() && !req.prompt_text.is_empty() {
                    req.prompt_tokens = self.backend.encode_text(&req.prompt_text);
                }
                if req.prompt_tokens.is_empty() {
                    let _ = req
                        .stream_tx
                        .send(StreamEventMsg::Error("Empty prompt tokens".into()));
                    return true;
                }
                let ctx_limit = self.backend.metadata().ctx_size;
                if req.prompt_tokens.len() >= ctx_limit {
                    let _ = req.stream_tx.send(StreamEventMsg::Error(format!(
                        "Prompt length ({} tokens) exceeds model context window ({})",
                        req.prompt_tokens.len(),
                        ctx_limit
                    )));
                    return true;
                }
                self.waiting.push_back(req);
                true
            }
            SchedulerCommand::Cancel(req_id) => {
                self.cancel_request(req_id);
                true
            }
            SchedulerCommand::GetMetrics(reply) => {
                let _ = reply.send(self.build_metrics());
                true
            }
            SchedulerCommand::PurgeSession { key, reply } => {
                let stats = self.kv_pool.purge_session(&key);
                let _ = reply.send(stats);
                true
            }
            SchedulerCommand::EraseCache(reply) => {
                let stats = self.kv_pool.clear_unreferenced();
                if self.running.is_empty() {
                    self.release_all_drafter_slots();
                }
                let _ = reply.send(stats);
                true
            }
            SchedulerCommand::SetKvType { kv, reply } => {
                let res = if !self.running.is_empty() {
                    Err("Cannot change kv_type while requests are actively running".into())
                } else {
                    self.kv_pool.clear_unreferenced();
                    self.release_all_drafter_slots();
                    self.backend.set_kv_type(kv)
                };
                let _ = reply.send(res);
                true
            }
            SchedulerCommand::Shutdown => false,
        }
    }

    fn maybe_reap_idle(&mut self) {
        let now = Instant::now();
        if now.saturating_duration_since(self.last_reap_at) >= self.cfg.reaper_interval {
            self.kv_pool.reap_idle(now);
            self.last_reap_at = now;
        }
    }

    fn cancel_request(&mut self, req_id: u64) {
        if let Some(pos) = self.waiting.iter().position(|r| r.req_id == req_id) {
            self.waiting.remove(pos);
            self.cancelled_requests_total += 1;
            return;
        }
        if let Some(idx) = self.running.iter().position(|s| s.req_id == req_id) {
            let now = Instant::now();
            let mut seq = self.running.remove(idx);
            self.kv_pool.release_sequence(&mut seq.page_table, now);
            self.free_slots.push(seq.slot_id);
            self.release_drafter_slot_of(req_id, true);
            self.cancelled_requests_total += 1;
        }
    }

    fn admit_waiting(&mut self) {
        let now = Instant::now();
        let require_ckpt = self.backend.requires_recurrent_checkpoint();

        while self.running.len() < self.cfg.max_running_seqs
            && !self.free_slots.is_empty()
            && !self.waiting.is_empty()
        {
            let front = self.waiting.front().unwrap();
            let prompt_len = front.prompt_tokens.len();
            let total_prompt_pages = prompt_len.div_ceil(KV_PAGE_SIZE);

            // Reject impossible prompts that exceed the entire GPU KV pool even when solo.
            if total_prompt_pages > self.kv_pool.num_pages() {
                let req = self.waiting.pop_front().unwrap();
                let _ = req.stream_tx.send(StreamEventMsg::Error(format!(
                    "Prompt requires {} KV pages ({} tokens), exceeding GPU KV pool capacity ({} pages / {} tokens)",
                    total_prompt_pages,
                    prompt_len,
                    self.kv_pool.num_pages(),
                    self.kv_pool.num_pages() * KV_PAGE_SIZE
                )));
                continue;
            }

            let m = self.kv_pool.match_prefix(&front.prompt_tokens, require_ckpt);
            let pin_pages = if require_ckpt {
                m.checkpoint_pages
            } else {
                m.matched_nodes.len()
            };
            let matched_tokens = pin_pages * KV_PAGE_SIZE;
            let remaining_tokens = prompt_len.saturating_sub(matched_tokens);
            let first_chunk_pages = remaining_tokens
                .min(self.cfg.prefill_chunk_tokens)
                .div_ceil(KV_PAGE_SIZE)
                .max(1);

            // If other sequences are running, enforce headroom before admitting a new sequence.
            if !self.running.is_empty() {
                let projected_pinned = self.kv_pool.active_pinned_pages() + first_chunk_pages;
                let max_pinned =
                    ((self.kv_pool.num_pages() as f64) * self.cfg.preemption_watermark) as usize;
                if self.kv_pool.available_page_count() < first_chunk_pages
                    || projected_pinned > max_pinned
                {
                    break;
                }
            } else if self.kv_pool.available_page_count() < first_chunk_pages {
                break;
            }

            let req = self.waiting.pop_front().unwrap();
            let slot_id = self.free_slots.pop().unwrap();

            let page_table = self.kv_pool.pin_prefix(
                &m,
                pin_pages,
                req.prompt_tokens.len(),
                req.session_key.as_deref(),
                now,
            );

            // Restore recurrent checkpoint at `pin_pages * 64` or cold-reset slot.
            let restore_res = if pin_pages > 0 {
                if let Some(ckpt_node) = m.checkpoint_node {
                    if let Some(blob) = self.kv_pool.get_checkpoint(ckpt_node, now) {
                        let blob_owned = blob.to_vec();
                        self.backend.restore_slot(slot_id, &blob_owned)
                    } else {
                        self.backend.reset_slot(slot_id)
                    }
                } else {
                    self.backend.reset_slot(slot_id)
                }
            } else {
                self.backend.reset_slot(slot_id)
            };

            if let Err(err) = restore_res {
                let mut pt = page_table;
                self.kv_pool.release_sequence(&mut pt, now);
                self.free_slots.push(slot_id);
                let _ = req.stream_tx.send(StreamEventMsg::Error(err));
                continue;
            }

            let system_boundary_pos = if req.system_prefix_tokens >= KV_PAGE_SIZE {
                req.system_prefix_tokens & !(KV_PAGE_SIZE - 1)
            } else {
                0
            };
            let max_stop_len = req
                .stop_sequences
                .iter()
                .map(|s| s.len())
                .max()
                .unwrap_or(0);

            let mut all_tokens =
                Vec::with_capacity(req.prompt_tokens.len() + req.max_new_tokens.min(4096));
            all_tokens.extend_from_slice(&req.prompt_tokens[..matched_tokens]);

            let (
                original_prompt_len,
                generated_tokens,
                emitted_text,
                pending_text,
                utf8_decoder,
                prefill_ms,
                decode_start,
                steps,
                target_ms,
            ) = match req.preempt_state {
                Some(ps) => (
                    ps.original_prompt_len,
                    ps.generated_tokens,
                    ps.emitted_text,
                    ps.pending_text,
                    ps.utf8_decoder,
                    ps.prefill_ms,
                    ps.decode_start,
                    ps.steps,
                    ps.target_ms,
                ),
                None => (
                    req.prompt_tokens.len(),
                    Vec::new(),
                    String::new(),
                    String::new(),
                    Utf8StreamDecoder::new(),
                    0.0,
                    None,
                    0,
                    0.0,
                ),
            };

            let seq = ActiveSequence {
                req_id: req.req_id,
                slot_id,
                phase: SeqPhase::Prefilling,
                prompt_tokens: req.prompt_tokens,
                original_prompt_len,
                all_tokens,
                pos: matched_tokens,
                cached_tokens: matched_tokens,
                pending_token: None,
                system_boundary_pos,
                last_ckpt_node: m.checkpoint_node,
                system_ckpt_saved: matched_tokens >= system_boundary_pos && system_boundary_pos > 0,
                page_table,
                max_new_tokens: req.max_new_tokens,
                stop_on_eos: req.stop_on_eos,
                stop_sequences: req.stop_sequences,
                max_stop_len,
                sampling: req.sampling,
                rng: PhiloxRng::new(req.seed),
                no_draft: req.no_draft,
                session_key: req.session_key,
                utf8_decoder,
                raw_bytes_buf: Vec::with_capacity(64),
                generated_tokens,
                pending_text,
                emitted_text,
                stream_tx: req.stream_tx,
                prefill_ms,
                decode_start,
                draft_n: 0,
                draft_n_accepted: 0,
                steps,
                draft_ms: 0.0,
                target_ms,
                finish_ms: 0.0,
                admitted_at: now,
            };
            self.running.push(seq);

            // If we now exceed the backend's concurrent DFlash2 slot count (e.g. >2), release all drafter slots.
            if self.running.len() > self.max_drafter_slots() {
                self.release_all_drafter_slots();
            }
        }
    }

    fn step_once(&mut self) {
        let prefill_count = self
            .running
            .iter()
            .filter(|s| s.phase == SeqPhase::Prefilling)
            .count();
        let has_prefill = prefill_count > 0;
        let has_decode = self.running.iter().any(|s| s.phase == SeqPhase::Decoding);

        let do_prefill = has_prefill
            && (!has_decode
                || self.decode_ticks_since_prefill >= self.cfg.decode_ticks_per_prefill_chunk);

        if do_prefill {
            if self.packed_prefill_enabled && prefill_count >= 2 {
                self.step_prefill_packed();
                self.decode_ticks_since_prefill = 0;
            } else if let Some(idx) = self
                .running
                .iter()
                .position(|s| s.phase == SeqPhase::Prefilling)
            {
                self.step_prefill_chunk(idx);
                self.decode_ticks_since_prefill = 0;
            }
        } else if has_decode {
            self.step_decode();
            self.decode_ticks_since_prefill += 1;
        }
    }

    /// Ensures `running[idx]` has pages for `target_tokens`; if the pool is saturated,
    /// gracefully preempts the newest OTHER running sequence (returns `true` if capacity is
    /// ready, `false` if even solo it cannot fit — in which case caller errors the request).
    fn ensure_pages_with_preemption(
        &mut self,
        idx: usize,
        target_tokens: usize,
        now: Instant,
    ) -> Result<usize, String> {
        let req_id = self.running[idx].req_id;
        loop {
            let cur_idx = self
                .running
                .iter()
                .position(|s| s.req_id == req_id)
                .ok_or_else(|| "Sequence vanished during preemption".to_string())?;
            if self
                .kv_pool
                .ensure_capacity_for_tokens(&mut self.running[cur_idx].page_table, target_tokens, now)
                .is_ok()
            {
                return Ok(cur_idx);
            }
            if !self.preempt_one_other(req_id, now) {
                return Err(format!(
                    "GPU KV pool exhausted ({} pages) while serving {} tokens",
                    self.kv_pool.num_pages(),
                    target_tokens
                ));
            }
        }
    }

    /// Preempts the newest running sequence other than `protected_req_id`, releasing all of its
    /// pinned GPU KV pages and active slot, and re-queuing it at the front of `waiting`.
    fn preempt_one_other(&mut self, protected_req_id: u64, now: Instant) -> bool {
        let victim_idx = self
            .running
            .iter()
            .enumerate()
            .filter(|(_, s)| s.req_id != protected_req_id)
            .max_by_key(|(_, s)| s.admitted_at)
            .map(|(i, _)| i);

        let Some(vidx) = victim_idx else {
            return false;
        };

        let mut victim = self.running.remove(vidx);
        self.kv_pool.release_sequence(&mut victim.page_table, now);
        self.free_slots.push(victim.slot_id);
        self.release_drafter_slot_of(victim.req_id, true);
        self.preemptions_total += 1;

        // Re-queue at the front of `waiting` with all tokens generated so far folded into its
        // original prompt so even multi-preemption resumes cleanly with zero duplicate tokens!
        let base_len = victim.original_prompt_len.min(victim.prompt_tokens.len());
        let mut resumed_prompt = Vec::with_capacity(base_len + victim.generated_tokens.len());
        resumed_prompt.extend_from_slice(&victim.prompt_tokens[..base_len]);
        resumed_prompt.extend_from_slice(&victim.generated_tokens);
        let requeued = ScheduledRequest {
            req_id: victim.req_id,
            prompt_tokens: resumed_prompt,
            prompt_text: String::new(),
            system_prefix_tokens: victim.system_boundary_pos,
            max_new_tokens: victim.max_new_tokens,
            stop_on_eos: victim.stop_on_eos,
            stop_sequences: victim.stop_sequences,
            sampling: victim.sampling,
            seed: victim.rng.next_u64(),
            no_draft: victim.no_draft,
            session_key: victim.session_key,
            stream_tx: victim.stream_tx,
            preempt_state: Some(PreemptedSeqState {
                original_prompt_len: victim.original_prompt_len,
                generated_tokens: victim.generated_tokens,
                emitted_text: victim.emitted_text,
                pending_text: victim.pending_text,
                utf8_decoder: victim.utf8_decoder,
                prefill_ms: victim.prefill_ms,
                decode_start: victim.decode_start,
                steps: victim.steps,
                target_ms: victim.target_ms,
            }),
        };
        self.waiting.push_front(requeued);
        true
    }

    fn effective_prefill_chunk_budget(&self) -> usize {
        // Dynamic prefill chunk sizing: keep `--prefill-chunk` (512) whenever any decoder is
        // actively streaming tokens to protect ITL, but automatically expand to the backend's
        // optimal full chunk (1024/2048) when no decoders are running (e.g. solo cold prefill
        // or Hermes Parent/Subagent ingestion) for 2x better MoE arithmetic intensity!
        let any_decoding = self.running.iter().any(|s| s.phase == SeqPhase::Decoding);
        let backend_max_chunk = self.backend.max_prefill_chunk();
        if any_decoding || backend_max_chunk == 0 {
            self.cfg.prefill_chunk_tokens
        } else {
            self.cfg.prefill_chunk_tokens.max(backend_max_chunk)
        }
    }

    fn plan_prefill_segment(
        &self,
        idx: usize,
        max_chunk: usize,
        ram_ckpt_enabled: bool,
    ) -> (usize, usize, usize, bool, Option<CheckpointKind>) {
        let seq = &self.running[idx];
        let start_pos = seq.pos;
        let prompt_len = seq.prompt_tokens.len();
        let remaining = prompt_len - start_pos;
        let mut chunk_len = remaining.min(max_chunk);
        let mut ckpt_kind: Option<CheckpointKind> = None;

        if ram_ckpt_enabled {
            // 1. Align to exact page-aligned SystemBoundary checkpoint if crossed.
            if !seq.system_ckpt_saved
                && seq.system_boundary_pos > start_pos
                && seq.system_boundary_pos <= start_pos + chunk_len
                && seq.system_boundary_pos < prompt_len
            {
                chunk_len = seq.system_boundary_pos - start_pos;
                ckpt_kind = Some(CheckpointKind::SystemBoundary);
            }

            // 2. Align to periodic `16,384`-token checkpoint stride if crossed.
            let stride = self.cfg.checkpoint_stride_tokens;
            if stride >= KV_PAGE_SIZE {
                let next_periodic = ((start_pos / stride) + 1) * stride;
                if next_periodic > start_pos
                    && next_periodic < prompt_len
                    && next_periodic <= start_pos + chunk_len
                {
                    chunk_len = next_periodic - start_pos;
                    if ckpt_kind.is_none() {
                        ckpt_kind = Some(CheckpointKind::Periodic);
                    }
                }
            }

            // 3. Before the final `< 64`-token tail, align cleanly to the last full `64`-token
            //    page boundary for prompts >= 3 pages (192 tokens) so TurnEnd checkpointing is
            //    100% page-aligned, while avoiding splitting short `< 192`-tok prompts into
            //    two full-model passes (cutting short-prompt TTFT nearly in half!).
            if prompt_len >= KV_PAGE_SIZE * 3 {
                let last_full_page_end = (prompt_len.saturating_sub(1)) & !(KV_PAGE_SIZE - 1);
                if last_full_page_end > start_pos && last_full_page_end <= start_pos + chunk_len {
                    if last_full_page_end < start_pos + chunk_len {
                        chunk_len = last_full_page_end - start_pos;
                    }
                    if ckpt_kind.is_none() {
                        ckpt_kind = Some(CheckpointKind::TurnEnd);
                    }
                }
            }
        }

        let is_last = start_pos + chunk_len == prompt_len;
        (start_pos, prompt_len, chunk_len, is_last, ckpt_kind)
    }

    fn resolve_prefill_draft_slot(
        &mut self,
        idx: usize,
        target_tokens: usize,
        prompt_len: usize,
    ) -> Option<usize> {
        let max_dslots = self.max_drafter_slots();
        let req_id = self.running[idx].req_id;
        let eligible = max_dslots > 0
            && self.running.len() <= max_dslots
            && (self.running.len() + self.waiting.len()) <= max_dslots
            && !self.running[idx].no_draft
            && self.backend.metadata().supports_dflash2;
        if !eligible {
            self.release_drafter_slot_of(req_id, true);
            return None;
        }
        let dslot = self.ensure_drafter_slot_for(req_id)?;
        // DFlash2 SWA ring only holds the trailing 2,048 tokens: skip target feature capture
        // and 5-layer drafter injection on all earlier prefill chunks!
        const DFLASH_PREFILL_CAPTURE_WINDOW: usize = 2048;
        if target_tokens > prompt_len.saturating_sub(DFLASH_PREFILL_CAPTURE_WINDOW) {
            Some(dslot)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_prefill_segment_result(
        &mut self,
        req_id: u64,
        chunk_tokens: &[u32],
        target_tokens: usize,
        is_last_chunk: bool,
        ckpt_kind_after: Option<CheckpointKind>,
        ram_ckpt_enabled: bool,
        elapsed_ms: f64,
        prefill_out_opt: Option<PrefillOutput>,
        now_after: Instant,
    ) {
        let Some(idx) = self.running.iter().position(|s| s.req_id == req_id) else {
            return;
        };
        let slot_id = self.running[idx].slot_id;
        {
            let seq = &mut self.running[idx];
            seq.prefill_ms += elapsed_ms;
            seq.all_tokens.extend_from_slice(chunk_tokens);
            seq.pos = target_tokens;
        }

        // Commit any newly completed full 64-token pages into the Radix Prefix Tree.
        let last_committed_node = self.commit_full_pages_for(idx, now_after);

        // Save Host-RAM recurrent checkpoint if we just landed cleanly on a checkpoint boundary!
        if ram_ckpt_enabled && target_tokens % KV_PAGE_SIZE == 0 {
            if let (Some(kind), Some(nid)) = (ckpt_kind_after, last_committed_node) {
                if self.running[idx].last_ckpt_node != Some(nid) {
                    if let Ok(blob) = self.backend.snapshot_slot(slot_id, target_tokens) {
                        if self.kv_pool.store_checkpoint(nid, kind, blob, now_after) {
                            self.running[idx].last_ckpt_node = Some(nid);
                            if kind == CheckpointKind::SystemBoundary {
                                self.running[idx].system_ckpt_saved = true;
                            }
                        }
                    }
                }
            }
        }

        if is_last_chunk {
            let first_tok = match prefill_out_opt {
                Some(PrefillOutput::GreedyToken(tok)) => {
                    self.running[idx].decode_start = Some(now_after);
                    tok
                }
                Some(PrefillOutput::FullLogits(mut logits)) if !logits.is_empty() => {
                    let seq = &mut self.running[idx];
                    seq.decode_start = Some(now_after);
                    sample_token_from_logits(
                        &mut logits,
                        &seq.sampling,
                        &seq.all_tokens,
                        &mut seq.rng,
                    )
                }
                _ => {
                    self.fail_running_seq(
                        idx,
                        "Backend returned empty logits on final prefill chunk".into(),
                        now_after,
                    );
                    return;
                }
            };

            let stop_res = self.running[idx].on_generated_token(&self.backend, first_tok);
            match stop_res {
                Ok(Some(reason)) => {
                    self.finish_running_seq(idx, reason, now_after);
                }
                Ok(None) => {
                    let seq = &mut self.running[idx];
                    seq.pending_token = Some(first_tok);
                    seq.phase = SeqPhase::Decoding;
                }
                Err(()) => {
                    self.cancel_request(req_id);
                }
            }
        }
    }

    fn step_prefill_chunk(&mut self, orig_idx: usize) {
        let now = Instant::now();
        let ram_ckpt_enabled =
            self.backend.requires_recurrent_checkpoint() && self.kv_pool.checkpoints.max_bytes() > 0;
        let effective_chunk = self.effective_prefill_chunk_budget();
        let (start_pos, prompt_len, chunk_len, is_last_chunk, ckpt_kind_after) =
            self.plan_prefill_segment(orig_idx, effective_chunk, ram_ckpt_enabled);

        let target_tokens = start_pos + chunk_len;
        let idx = match self.ensure_pages_with_preemption(orig_idx, target_tokens, now) {
            Ok(i) => i,
            Err(err) => {
                self.fail_running_seq(orig_idx, err, now);
                return;
            }
        };

        let req_id = self.running[idx].req_id;
        let draft_slot = self.resolve_prefill_draft_slot(idx, target_tokens, prompt_len);
        let slot_id = self.running[idx].slot_id;
        let fast_gpu_greedy = is_last_chunk && self.running[idx].sampling.is_fast_gpu_greedy();
        let chunk_tokens: Vec<u32> =
            self.running[idx].prompt_tokens[start_pos..target_tokens].to_vec();
        let block_table_copy: Vec<u32> = self.running[idx].page_table.block_table.clone();

        let t0 = Instant::now();
        let prefill_res = self.backend.prefill_chunk_paged_with_draft_slot(
            slot_id,
            &chunk_tokens,
            start_pos,
            &block_table_copy,
            is_last_chunk,
            fast_gpu_greedy,
            draft_slot,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.prefill_chunks_total += 1;

        let prefill_out_opt = match prefill_res {
            Ok(l) => l,
            Err(err) => {
                self.fail_running_seq(idx, err, Instant::now());
                return;
            }
        };

        let now_after = Instant::now();
        self.apply_prefill_segment_result(
            req_id,
            &chunk_tokens,
            target_tokens,
            is_last_chunk,
            ckpt_kind_after,
            ram_ckpt_enabled,
            elapsed_ms,
            prefill_out_opt,
            now_after,
        );
    }

    /// Packs `K = 2..=8` concurrently prefilling sequences (up to `effective_chunk` total tokens)
    /// into ONE shared MoE/GEMM/HC/AttnRes forward pass (`prefill_packed_paged`) — slashing
    /// Hermes 4-subagent wave prefill & multi-user simultaneous TTFT by ~2–3x!
    fn step_prefill_packed(&mut self) {
        let now = Instant::now();
        let ram_ckpt_enabled =
            self.backend.requires_recurrent_checkpoint() && self.kv_pool.checkpoints.max_bytes() > 0;
        let total_budget = self.effective_prefill_chunk_budget();
        let backend_cap = self.backend.max_prefill_chunk();
        let max_total = if backend_cap > 0 {
            total_budget.min(backend_cap)
        } else {
            total_budget
        };

        struct PlannedSeg {
            req_id: u64,
            start_pos: usize,
            prompt_len: usize,
            chunk_len: usize,
            is_last_chunk: bool,
            ckpt_kind_after: Option<CheckpointKind>,
        }

        let mut planned: Vec<PlannedSeg> = Vec::with_capacity(SCHEDULER_MAX_VERIFY_M);
        let mut remaining_budget = max_total;
        for (idx, seq) in self.running.iter().enumerate() {
            if seq.phase != SeqPhase::Prefilling {
                continue;
            }
            if remaining_budget == 0 || planned.len() >= SCHEDULER_MAX_VERIFY_M {
                break;
            }
            let (start_pos, prompt_len, chunk_len, is_last_chunk, ckpt_kind_after) =
                self.plan_prefill_segment(idx, remaining_budget, ram_ckpt_enabled);
            if chunk_len == 0 {
                continue;
            }
            planned.push(PlannedSeg {
                req_id: seq.req_id,
                start_pos,
                prompt_len,
                chunk_len,
                is_last_chunk,
                ckpt_kind_after,
            });
            remaining_budget = remaining_budget.saturating_sub(chunk_len);
        }

        if planned.len() <= 1 {
            if let Some(first_idx) = self
                .running
                .iter()
                .position(|s| s.phase == SeqPhase::Prefilling)
            {
                self.step_prefill_chunk(first_idx);
            }
            return;
        }

        // Reserve KV pages for each planned segment (handling rare preemption safely by req_id).
        let mut ready: Vec<PlannedSeg> = Vec::with_capacity(planned.len());
        for seg in planned {
            let Some(cur_idx) = self.running.iter().position(|s| s.req_id == seg.req_id) else {
                continue;
            };
            let target_tokens = seg.start_pos + seg.chunk_len;
            match self.ensure_pages_with_preemption(cur_idx, target_tokens, now) {
                Ok(_) => ready.push(seg),
                Err(err) => {
                    if let Some(ei) = self.running.iter().position(|s| s.req_id == seg.req_id) {
                        self.fail_running_seq(ei, err, now);
                    }
                }
            }
        }
        // Filter out any earlier segment that got preempted by a later segment's reservation.
        ready.retain(|seg| self.running.iter().any(|s| s.req_id == seg.req_id));
        if ready.is_empty() {
            return;
        }
        if ready.len() == 1 {
            if let Some(idx) = self
                .running
                .iter()
                .position(|s| s.req_id == ready[0].req_id)
            {
                self.step_prefill_chunk(idx);
            }
            return;
        }

        let k = ready.len();
        let mut slot_ids = Vec::with_capacity(k);
        let mut token_bufs: Vec<Vec<u32>> = Vec::with_capacity(k);
        let mut block_tables: Vec<Vec<u32>> = Vec::with_capacity(k);
        let mut fast_greedies = Vec::with_capacity(k);
        let mut draft_slots = Vec::with_capacity(k);

        for seg in &ready {
            let idx = self
                .running
                .iter()
                .position(|s| s.req_id == seg.req_id)
                .unwrap();
            let target_tokens = seg.start_pos + seg.chunk_len;
            let dslot = self.resolve_prefill_draft_slot(idx, target_tokens, seg.prompt_len);
            let seq = &self.running[idx];
            slot_ids.push(seq.slot_id);
            token_bufs.push(seq.prompt_tokens[seg.start_pos..target_tokens].to_vec());
            block_tables.push(seq.page_table.block_table.clone());
            fast_greedies.push(seg.is_last_chunk && seq.sampling.is_fast_gpu_greedy());
            draft_slots.push(dslot);
        }

        let items: Vec<PackedPrefillItem<'_>> = (0..k)
            .map(|i| PackedPrefillItem {
                slot_id: slot_ids[i],
                tokens: &token_bufs[i],
                start_pos: ready[i].start_pos,
                block_table: &block_tables[i],
                want_logits: ready[i].is_last_chunk,
                fast_gpu_greedy: fast_greedies[i],
                draft_slot: draft_slots[i],
            })
            .collect();

        let t0 = Instant::now();
        let res = self.backend.prefill_packed_paged(&items);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.prefill_chunks_total += k as u64;
        self.packed_prefill_batches_total += 1;

        let outs = match res {
            Ok(o) if o.len() == k => o,
            Ok(o) => {
                let err = format!(
                    "prefill_packed_paged returned {} outputs for {} segments",
                    o.len(),
                    k
                );
                for seg in &ready {
                    if let Some(ei) = self.running.iter().position(|s| s.req_id == seg.req_id) {
                        self.fail_running_seq(ei, err.clone(), Instant::now());
                    }
                }
                return;
            }
            Err(err) => {
                for seg in &ready {
                    if let Some(ei) = self.running.iter().position(|s| s.req_id == seg.req_id) {
                        self.fail_running_seq(ei, err.clone(), Instant::now());
                    }
                }
                return;
            }
        };

        let now_after = Instant::now();
        for (i, (seg, out_opt)) in ready.into_iter().zip(outs.into_iter()).enumerate() {
            let target_tokens = seg.start_pos + seg.chunk_len;
            self.apply_prefill_segment_result(
                seg.req_id,
                &token_bufs[i],
                target_tokens,
                seg.is_last_chunk,
                seg.ckpt_kind_after,
                ram_ckpt_enabled,
                elapsed_ms,
                out_opt,
                now_after,
            );
        }
    }

    fn step_decode(&mut self) {
        let now = Instant::now();
        let max_dslots = self.max_drafter_slots();

        // Fast Path 1: Solo `B = 1` with ZERO other running sequences!
        if self.running.len() == 1 && self.running[0].phase == SeqPhase::Decoding {
            self.step_decode_single_active(0, now);
            return;
        }

        // Fast Path 2: Batched `B = 2` DFlash2 (`2` decoding seqs with live drafter slots,
        // `2 x M <= 4 = <= 8` verified in ONE target forward pass)!
        if self.running.len() == 2
            && self.b2_dflash_enabled
            && max_dslots >= 2
            && self.backend.metadata().supports_dflash2
            && self.running[0].phase == SeqPhase::Decoding
            && self.running[1].phase == SeqPhase::Decoding
            && self.running[0].pending_token.is_some()
            && self.running[1].pending_token.is_some()
            && !self.running[0].no_draft
            && !self.running[1].no_draft
        {
            if let (Some(ds0), Some(ds1)) = (
                self.drafter_slot_of(self.running[0].req_id),
                self.drafter_slot_of(self.running[1].req_id),
            ) {
                if ds0 != ds1 {
                    self.step_decode_b2_speculative(ds0, ds1, now);
                    return;
                }
            }
        }

        // Fast Path 3: 1 active decoder while a 2nd sequence is prefilling and `max_dslots >= 2`
        // keeps seq 0 on full DFlash2 without invalidating its drafter slot!
        if self.running.len() <= max_dslots {
            let dec_indices: Vec<usize> = self
                .running
                .iter()
                .enumerate()
                .filter(|(_, s)| s.phase == SeqPhase::Decoding && s.pending_token.is_some())
                .map(|(i, _)| i)
                .collect();
            if dec_indices.len() == 1 {
                self.step_decode_single_active(dec_indices[0], now);
                return;
            }
        }

        // Batched `B <= 8` Continuous Batching Decode across all currently decoding sequences.
        self.release_all_drafter_slots();

        // Collect req_ids of decoding sequences (stable across any preemption index shift).
        let dec_req_ids: Vec<u64> = self
            .running
            .iter()
            .filter(|s| s.phase == SeqPhase::Decoding && s.pending_token.is_some())
            .map(|s| s.req_id)
            .collect();
        if dec_req_ids.is_empty() {
            return;
        }

        // Pre-allocate KV page capacity for `pos + 1` on every decoding sequence.
        for &rid in &dec_req_ids {
            let Some(cur_idx) = self.running.iter().position(|s| s.req_id == rid) else {
                continue;
            };
            let need_tokens = self.running[cur_idx].pos + 1;
            if let Err(err) = self.ensure_pages_with_preemption(cur_idx, need_tokens, now) {
                if let Some(ei) = self.running.iter().position(|s| s.req_id == rid) {
                    self.fail_running_seq(ei, err, now);
                }
            }
        }

        // Build final active batch indices (some may have been preempted above).
        let active_indices: Vec<usize> = self
            .running
            .iter()
            .enumerate()
            .filter(|(_, s)| s.phase == SeqPhase::Decoding && s.pending_token.is_some())
            .map(|(i, _)| i)
            .collect();
        if active_indices.is_empty() {
            return;
        }

        // If preemption reduced us down to 1 solo sequence, dispatch into B=1 fast path!
        if self.running.len() == 1 && active_indices.len() == 1 {
            self.step_decode_single_active(0, now);
            return;
        }

        // Snapshot block tables & recent tokens cleanly so we can borrow `rng` mutably.
        let batch_len = active_indices.len();
        let mut slot_ids = Vec::with_capacity(batch_len);
        let mut tokens_in = Vec::with_capacity(batch_len);
        let mut positions = Vec::with_capacity(batch_len);
        let mut block_tables: Vec<Vec<u32>> = Vec::with_capacity(batch_len);
        let mut samplings = Vec::with_capacity(batch_len);
        let mut recent_copies: Vec<Vec<u32>> = Vec::with_capacity(batch_len);
        let mut rng_clones: Vec<PhiloxRng> = Vec::with_capacity(batch_len);

        for &idx in &active_indices {
            let seq = &self.running[idx];
            let pending = seq.pending_token.unwrap();
            slot_ids.push(seq.slot_id);
            tokens_in.push(pending);
            positions.push(seq.pos);
            block_tables.push(seq.page_table.block_table.clone());
            samplings.push(seq.sampling);
            let rec = if seq.sampling.has_repeat_penalty() {
                let win_len = seq.sampling.repeat_last_n.max(1);
                let tail_start = seq.all_tokens.len().saturating_sub(win_len);
                let mut v = Vec::with_capacity(seq.all_tokens.len() - tail_start + 1);
                v.extend_from_slice(&seq.all_tokens[tail_start..]);
                v.push(pending);
                v
            } else {
                Vec::new()
            };
            recent_copies.push(rec);
            rng_clones.push(seq.rng.clone());
        }

        let items: Vec<BatchedDecodeItem<'_>> = (0..batch_len)
            .map(|b| BatchedDecodeItem {
                slot_id: slot_ids[b],
                token: tokens_in[b],
                pos: positions[b],
                block_table: &block_tables[b],
                sampling: samplings[b],
            })
            .collect();
        let recent_slices: Vec<&[u32]> = recent_copies.iter().map(|v| v.as_slice()).collect();
        let mut rng_refs: Vec<&mut PhiloxRng> = rng_clones.iter_mut().collect();

        let step_res = self
            .backend
            .step_batched_decode_paged(&items, &recent_slices, &mut rng_refs);
        self.batched_decode_steps_total += 1;

        let out = match step_res {
            Ok(o) if o.tokens.len() == batch_len => o,
            Ok(o) => {
                let err = format!(
                    "Batched decode returned {} tokens for batch size {}",
                    o.tokens.len(),
                    batch_len
                );
                for &idx in active_indices.iter().rev() {
                    self.fail_running_seq(idx, err.clone(), Instant::now());
                }
                return;
            }
            Err(err) => {
                for &idx in active_indices.iter().rev() {
                    self.fail_running_seq(idx, err.clone(), Instant::now());
                }
                return;
            }
        };

        let now_after = Instant::now();
        let ram_ckpt_enabled =
            self.backend.requires_recurrent_checkpoint() && self.kv_pool.checkpoints.max_bytes() > 0;
        let ctx_limit = self.backend.metadata().ctx_size;

        let mut to_finish: Vec<(u64, ServerStopReason)> = Vec::new();
        let mut to_cancel: Vec<u64> = Vec::new();

        for (b, &idx) in active_indices.iter().enumerate() {
            let next_tok = out.tokens[b];
            let fed_tok = tokens_in[b];
            let req_id = self.running[idx].req_id;
            let slot_id = self.running[idx].slot_id;
            let new_pos;

            {
                let seq = &mut self.running[idx];
                seq.rng = rng_clones[b].clone();
                seq.all_tokens.push(fed_tok);
                seq.pos += 1;
                new_pos = seq.pos;
                seq.steps += 1;
                seq.target_ms += out.target_ms;
            }

            // Commit completed 64-token page & update TurnEnd checkpoint every 256 tokens
            // (keeps decode overhead ~0% while guaranteeing <= 255-token re-prefill on Turn 2).
            if new_pos % KV_PAGE_SIZE == 0 {
                if let Some(nid) = self.commit_full_pages_for(idx, now_after) {
                    if ram_ckpt_enabled
                        && new_pos % (KV_PAGE_SIZE * 4) == 0
                        && self.running[idx].last_ckpt_node != Some(nid)
                    {
                        if let Ok(blob) = self.backend.snapshot_slot(slot_id, new_pos) {
                            if self
                                .kv_pool
                                .store_checkpoint(nid, CheckpointKind::TurnEnd, blob, now_after)
                            {
                                self.running[idx].last_ckpt_node = Some(nid);
                            }
                        }
                    }
                }
            }

            if new_pos + 1 >= ctx_limit {
                let _ = self.running[idx].on_generated_token(&self.backend, next_tok);
                to_finish.push((req_id, ServerStopReason::Length));
                continue;
            }

            match self.running[idx].on_generated_token(&self.backend, next_tok) {
                Ok(Some(reason)) => to_finish.push((req_id, reason)),
                Ok(None) => self.running[idx].pending_token = Some(next_tok),
                Err(()) => to_cancel.push(req_id),
            }
        }

        for (rid, reason) in to_finish {
            if let Some(idx) = self.running.iter().position(|s| s.req_id == rid) {
                self.finish_running_seq(idx, reason, now_after);
            }
        }
        for rid in to_cancel {
            self.cancel_request(rid);
        }
    }

    fn apply_spec_step_outcome(
        &mut self,
        idx: usize,
        anchor_tok: u32,
        step: B1SpecStepResult,
        rng_after: PhiloxRng,
        now_after: Instant,
    ) -> Result<Option<ServerStopReason>, ()> {
        let ctx_limit = self.backend.metadata().ctx_size;
        let slot_id = self.running[idx].slot_id;
        let n_emitted = step.emitted_tokens.len();
        {
            let seq = &mut self.running[idx];
            seq.rng = rng_after;
            seq.all_tokens.push(anchor_tok);
            for &t in &step.emitted_tokens[..n_emitted - 1] {
                seq.all_tokens.push(t);
            }
            seq.pos += n_emitted;
            seq.steps += 1;
            seq.draft_n += step.draft_n;
            seq.draft_n_accepted += step.draft_n_accepted;
            seq.draft_ms += step.draft_ms;
            seq.target_ms += step.target_ms;
            seq.finish_ms += step.finish_ms;
        }

        let committed_nid = self.commit_full_pages_for(idx, now_after);
        let new_pos = self.running[idx].pos;
        let ram_ckpt_enabled =
            self.backend.requires_recurrent_checkpoint() && self.kv_pool.checkpoints.max_bytes() > 0;
        if ram_ckpt_enabled && new_pos % (KV_PAGE_SIZE * 4) == 0 {
            if let Some(nid) = committed_nid {
                if self.running[idx].last_ckpt_node != Some(nid) {
                    if let Ok(blob) = self.backend.snapshot_slot(slot_id, new_pos) {
                        if self
                            .kv_pool
                            .store_checkpoint(nid, CheckpointKind::TurnEnd, blob, now_after)
                        {
                            self.running[idx].last_ckpt_node = Some(nid);
                        }
                    }
                }
            }
        }

        for (i, &tok) in step.emitted_tokens.iter().enumerate() {
            let is_last = i + 1 == n_emitted;
            match self.running[idx].on_generated_token(&self.backend, tok) {
                Ok(Some(reason)) => return Ok(Some(reason)),
                Ok(None) => {
                    if is_last {
                        if new_pos + 1 >= ctx_limit {
                            return Ok(Some(ServerStopReason::Length));
                        }
                        self.running[idx].pending_token = Some(tok);
                    }
                }
                Err(()) => return Err(()),
            }
        }
        Ok(None)
    }

    fn step_decode_b2_speculative(&mut self, ds0: usize, ds1: usize, now: Instant) {
        let ctx_limit = self.backend.metadata().ctx_size;
        let rids = [self.running[0].req_id, self.running[1].req_id];
        let mut max_advs = [0usize; 2];
        for k in 0..2 {
            let seq = &self.running[k];
            let rem_ctx = ctx_limit.saturating_sub(seq.pos);
            let rem_gen = if seq.max_new_tokens > 0 {
                seq.max_new_tokens.saturating_sub(seq.generated_tokens.len())
            } else {
                4
            };
            max_advs[k] = 4.min(rem_ctx).min(rem_gen);
            if max_advs[k] == 0 {
                self.finish_running_seq(k, ServerStopReason::Length, now);
                return;
            }
        }

        // Ensure KV pages for both sequences (up to pos + max_adv <= pos + 4).
        for k in 0..2 {
            let Some(cur_idx) = self.running.iter().position(|s| s.req_id == rids[k]) else {
                continue;
            };
            let need_tokens = self.running[cur_idx].pos + max_advs[k];
            if let Err(err) = self.ensure_pages_with_preemption(cur_idx, need_tokens, now) {
                if let Some(ei) = self.running.iter().position(|s| s.req_id == rids[k]) {
                    self.fail_running_seq(ei, err, now);
                }
            }
        }
        // If preemption reduced us below 2 sequences, finish via single-active fast path!
        if self.running.len() < 2 {
            if self.running.len() == 1 && self.running[0].phase == SeqPhase::Decoding {
                self.step_decode_single_active(0, now);
            }
            return;
        }
        let Some(idx0) = self.running.iter().position(|s| s.req_id == rids[0]) else {
            return;
        };
        let Some(idx1) = self.running.iter().position(|s| s.req_id == rids[1]) else {
            return;
        };
        let idxs = [idx0, idx1];
        let dslots = [ds0, ds1];

        let mut slot_ids = [0usize; 2];
        let mut anchors = [0u32; 2];
        let mut positions = [0usize; 2];
        let mut samplings = [ExtendedSamplingParams::default(); 2];
        let mut bts: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        let mut recents: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        let mut rng0 = self.running[idx0].rng.clone();
        let mut rng1 = self.running[idx1].rng.clone();

        for k in 0..2 {
            let seq = &self.running[idxs[k]];
            let anchor = seq.pending_token.unwrap();
            slot_ids[k] = seq.slot_id;
            anchors[k] = anchor;
            positions[k] = seq.pos;
            samplings[k] = seq.sampling;
            bts[k] = seq.page_table.block_table.clone();
            if seq.sampling.has_repeat_penalty() {
                let win_len = seq.sampling.repeat_last_n.max(1);
                let tail_start = seq.all_tokens.len().saturating_sub(win_len);
                let mut v = Vec::with_capacity(seq.all_tokens.len() - tail_start + 1);
                v.extend_from_slice(&seq.all_tokens[tail_start..]);
                v.push(anchor);
                recents[k] = v;
            }
        }

        let items = [
            B2SpecItem {
                slot_id: slot_ids[0],
                draft_slot: dslots[0],
                anchor_token: anchors[0],
                anchor_pos: positions[0],
                block_table: &bts[0],
                sampling: samplings[0],
                max_draft_len: max_advs[0],
            },
            B2SpecItem {
                slot_id: slot_ids[1],
                draft_slot: dslots[1],
                anchor_token: anchors[1],
                anchor_pos: positions[1],
                block_table: &bts[1],
                sampling: samplings[1],
                max_draft_len: max_advs[1],
            },
        ];

        let res = self.backend.step_b2_speculative_paged(
            &items,
            [recents[0].as_slice(), recents[1].as_slice()],
            [&mut rng0, &mut rng1],
        );
        self.b2_spec_steps_total += 1;
        self.batched_decode_steps_total += 1;

        let out = match res {
            Ok(o)
                if !o.seqs[0].emitted_tokens.is_empty() && !o.seqs[1].emitted_tokens.is_empty() =>
            {
                o
            }
            Ok(_) => {
                let err = "B=2 speculative step emitted 0 tokens".to_string();
                for &rid in rids.iter().rev() {
                    if let Some(ei) = self.running.iter().position(|s| s.req_id == rid) {
                        self.fail_running_seq(ei, err.clone(), Instant::now());
                    }
                }
                return;
            }
            Err(err) => {
                for &rid in rids.iter().rev() {
                    if let Some(ei) = self.running.iter().position(|s| s.req_id == rid) {
                        self.fail_running_seq(ei, err.clone(), Instant::now());
                    }
                }
                return;
            }
        };

        let now_after = Instant::now();
        let [step0, step1] = out.seqs;
        let steps = [step0, step1];
        let rngs_after = [rng0, rng1];
        let mut to_finish: Vec<(u64, ServerStopReason)> = Vec::new();
        let mut to_cancel: Vec<u64> = Vec::new();

        for (k, (step, rng_after)) in steps.into_iter().zip(rngs_after.into_iter()).enumerate() {
            let Some(cur_idx) = self.running.iter().position(|s| s.req_id == rids[k]) else {
                continue;
            };
            match self.apply_spec_step_outcome(cur_idx, anchors[k], step, rng_after, now_after) {
                Ok(Some(reason)) => to_finish.push((rids[k], reason)),
                Ok(None) => {}
                Err(()) => to_cancel.push(rids[k]),
            }
        }

        for (rid, reason) in to_finish {
            if let Some(idx) = self.running.iter().position(|s| s.req_id == rid) {
                self.finish_running_seq(idx, reason, now_after);
            }
        }
        for rid in to_cancel {
            self.cancel_request(rid);
        }
    }

    fn step_decode_single_active(&mut self, orig_idx: usize, now: Instant) {
        let req_id = self.running[orig_idx].req_id;
        let dslot_opt = if !self.running[orig_idx].no_draft
            && self.backend.metadata().supports_dflash2
        {
            self.drafter_slot_of(req_id)
        } else {
            None
        };
        let use_dflash = dslot_opt.is_some();
        let ctx_limit = self.backend.metadata().ctx_size;
        let cur_pos = self.running[orig_idx].pos;
        let max_advance = if use_dflash {
            SCHEDULER_MAX_VERIFY_M.min(ctx_limit.saturating_sub(cur_pos))
        } else {
            1.min(ctx_limit.saturating_sub(cur_pos))
        };
        if max_advance == 0 {
            self.finish_running_seq(orig_idx, ServerStopReason::Length, now);
            return;
        }

        let need_tokens = cur_pos + max_advance;
        let idx = match self.ensure_pages_with_preemption(orig_idx, need_tokens, now) {
            Ok(i) => i,
            Err(err) => {
                self.fail_running_seq(orig_idx, err, now);
                return;
            }
        };

        let slot_id = self.running[idx].slot_id;
        let anchor_tok = self.running[idx].pending_token.unwrap();
        let block_table_copy = self.running[idx].page_table.block_table.clone();
        let sampling = self.running[idx].sampling;
        let mut rng_copy = self.running[idx].rng.clone();

        let recent = if sampling.has_repeat_penalty() {
            let win_len = sampling.repeat_last_n.max(1);
            let tail_start = self.running[idx].all_tokens.len().saturating_sub(win_len);
            let mut v = Vec::with_capacity(self.running[idx].all_tokens.len() - tail_start + 1);
            v.extend_from_slice(&self.running[idx].all_tokens[tail_start..]);
            v.push(anchor_tok);
            v
        } else {
            Vec::new()
        };

        self.b1_fast_steps_total += 1;

        if let Some(dslot) = dslot_opt {
            let res = self.backend.step_b1_speculative_paged_slot(
                slot_id,
                dslot,
                anchor_tok,
                cur_pos,
                &block_table_copy,
                &sampling,
                &recent,
                &mut rng_copy,
            );
            let step = match res {
                Ok(s) if !s.emitted_tokens.is_empty() => s,
                Ok(_) => {
                    self.fail_running_seq(
                        idx,
                        "B=1 speculative step emitted 0 tokens".into(),
                        Instant::now(),
                    );
                    return;
                }
                Err(err) => {
                    self.fail_running_seq(idx, err, Instant::now());
                    return;
                }
            };

            let now_after = Instant::now();
            match self.apply_spec_step_outcome(idx, anchor_tok, step, rng_copy, now_after) {
                Ok(Some(reason)) => self.finish_running_seq(idx, reason, now_after),
                Ok(None) => {}
                Err(()) => self.cancel_request(req_id),
            }
        } else {
            let res = self.backend.step_b1_decode_paged(
                slot_id,
                anchor_tok,
                cur_pos,
                &block_table_copy,
                &sampling,
                &recent,
                &mut rng_copy,
            );
            let step = match res {
                Ok(s) => s,
                Err(err) => {
                    self.fail_running_seq(idx, err, Instant::now());
                    return;
                }
            };

            let now_after = Instant::now();
            let new_pos;
            {
                let seq = &mut self.running[idx];
                seq.rng = rng_copy;
                seq.all_tokens.push(anchor_tok);
                seq.pos += 1;
                new_pos = seq.pos;
                seq.steps += 1;
                seq.target_ms += step.target_ms;
            }

            if new_pos % KV_PAGE_SIZE == 0 {
                let ram_ckpt_enabled = self.backend.requires_recurrent_checkpoint()
                    && self.kv_pool.checkpoints.max_bytes() > 0;
                if let Some(nid) = self.commit_full_pages_for(idx, now_after) {
                    if ram_ckpt_enabled
                        && new_pos % (KV_PAGE_SIZE * 4) == 0
                        && self.running[idx].last_ckpt_node != Some(nid)
                    {
                        if let Ok(blob) = self.backend.snapshot_slot(slot_id, new_pos) {
                            if self
                                .kv_pool
                                .store_checkpoint(nid, CheckpointKind::TurnEnd, blob, now_after)
                            {
                                self.running[idx].last_ckpt_node = Some(nid);
                            }
                        }
                    }
                }
            }

            if new_pos + 1 >= ctx_limit {
                let _ = self.running[idx].on_generated_token(&self.backend, step.token);
                self.finish_running_seq(idx, ServerStopReason::Length, now_after);
                return;
            }

            match self.running[idx].on_generated_token(&self.backend, step.token) {
                Ok(Some(reason)) => self.finish_running_seq(idx, reason, now_after),
                Ok(None) => self.running[idx].pending_token = Some(step.token),
                Err(()) => self.cancel_request(req_id),
            }
        }
    }

    fn commit_full_pages_for(&mut self, idx: usize, now: Instant) -> Option<NodeId> {
        let mut last_nid = None;
        let seq = &mut self.running[idx];
        let full_pages = seq.pos / KV_PAGE_SIZE;
        while seq.page_table.num_committed_pages() < full_pages {
            let p = seq.page_table.num_committed_pages();
            let start = p * KV_PAGE_SIZE;
            let end = start + KV_PAGE_SIZE;
            if end > seq.all_tokens.len() {
                break;
            }
            let slice = &seq.all_tokens[start..end];
            if let Ok(nid) = self.kv_pool.commit_next_full_page(
                &mut seq.page_table,
                slice,
                seq.session_key.as_deref(),
                now,
            ) {
                last_nid = Some(nid);
            } else {
                break;
            }
        }
        last_nid
    }

    fn finish_running_seq(&mut self, idx: usize, stop_reason: ServerStopReason, now: Instant) {
        let mut seq = self.running.remove(idx);
        let summary = seq.build_summary(stop_reason);
        self.kv_pool.release_sequence(&mut seq.page_table, now);
        self.free_slots.push(seq.slot_id);
        self.release_drafter_slot_of(seq.req_id, false);
        self.completed_requests_total += 1;
        let _ = seq.stream_tx.send(StreamEventMsg::Finished(summary));
    }

    fn fail_running_seq(&mut self, idx: usize, err: String, now: Instant) {
        let mut seq = self.running.remove(idx);
        self.kv_pool.release_sequence(&mut seq.page_table, now);
        self.free_slots.push(seq.slot_id);
        self.release_drafter_slot_of(seq.req_id, true);
        let _ = seq.stream_tx.send(StreamEventMsg::Error(err));
    }

    fn build_metrics(&self) -> SchedulerMetricsSnapshot {
        let active_slots_total = self.cfg.max_running_seqs;
        let active_slots_used = active_slots_total.saturating_sub(self.free_slots.len());
        SchedulerMetricsSnapshot {
            running_seqs: self.running.len(),
            waiting_seqs: self.waiting.len(),
            max_running_seqs: self.cfg.max_running_seqs,
            active_slots_used,
            active_slots_total,
            completed_requests_total: self.completed_requests_total,
            cancelled_requests_total: self.cancelled_requests_total,
            preemptions_total: self.preemptions_total,
            b1_fast_steps_total: self.b1_fast_steps_total,
            b2_spec_steps_total: self.b2_spec_steps_total,
            batched_decode_steps_total: self.batched_decode_steps_total,
            prefill_chunks_total: self.prefill_chunks_total,
            packed_prefill_batches_total: self.packed_prefill_batches_total,
            kv: self.kv_pool.metrics(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic CPU mock GPU backend for validating scheduler interleaving,
    /// Radix prefix sharing, B=1 fast path, B>1 batching, preemption, and zero-leak cancel.
    struct MockBatchBackend {
        num_pages: usize,
        max_slots: usize,
        supports_dflash2: bool,
        slot_state: Vec<u64>,
        vocab_size: usize,
        eos_id: u32,
        step_delay: Duration,
    }

    impl MockBatchBackend {
        fn new(num_pages: usize, max_slots: usize, supports_dflash2: bool) -> Self {
            Self {
                num_pages,
                max_slots,
                supports_dflash2,
                slot_state: vec![0u64; max_slots],
                vocab_size: 256,
                eos_id: 255,
                step_delay: Duration::ZERO,
            }
        }

        fn next_tok_for(state: u64, pos: usize) -> u32 {
            // Emits printable ASCII tokens 'a'..'z' (97..123) deterministically.
            97 + (((state.wrapping_add(pos as u64)) % 26) as u32)
        }
    }

    impl ContinuousBatchBackend for MockBatchBackend {
        fn metadata(&self) -> BackendMetadata {
            BackendMetadata {
                ctx_size: 4096,
                max_slots: self.max_slots,
                vocab_size: self.vocab_size,
                num_kv_pages: self.num_pages,
                model_path_display: "/mock/model.gguf".into(),
                aliases: vec!["mock-moe".into()],
                kv_type: KvCacheType::Q8_0,
                default_sampling: ExtendedSamplingParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                default_seed: 42,
                reasoning_effort: ReasoningEffort::High,
                is_inkling_chat: false,
                inkling_reasoning_effort: InklingReasoningEffort::High,
                supports_dflash2: self.supports_dflash2,
            }
        }

        fn encode_text(&self, text: &str) -> Vec<u32> {
            text.bytes().map(|b| (b as u32).min(250)).collect()
        }

        fn is_eog(&self, token_id: u32) -> bool {
            token_id == self.eos_id
        }

        fn decode_token_bytes(&self, token_id: u32, out: &mut Vec<u8>) {
            if token_id < 128 {
                out.push(token_id as u8);
            }
        }

        fn reset_slot(&mut self, slot_id: usize) -> Result<(), String> {
            self.slot_state[slot_id] = 0x1234_5678;
            Ok(())
        }

        fn snapshot_slot(&mut self, slot_id: usize, _pos_tokens: usize) -> Result<Vec<u8>, String> {
            Ok(self.slot_state[slot_id].to_le_bytes().to_vec())
        }

        fn restore_slot(&mut self, slot_id: usize, data: &[u8]) -> Result<(), String> {
            if data.len() != 8 {
                return Err("bad mock checkpoint".into());
            }
            let mut arr = [0u8; 8];
            arr.copy_from_slice(data);
            self.slot_state[slot_id] = u64::from_le_bytes(arr);
            Ok(())
        }

        fn prefill_chunk_paged(
            &mut self,
            slot_id: usize,
            tokens: &[u32],
            start_pos: usize,
            block_table: &[u32],
            want_logits: bool,
            fast_gpu_greedy: bool,
            _capture_draft_features: bool,
        ) -> Result<Option<PrefillOutput>, String> {
            let need_pages = (start_pos + tokens.len()).div_ceil(KV_PAGE_SIZE);
            if block_table.len() < need_pages {
                return Err("block_table too small in mock prefill".into());
            }
            let mut h = self.slot_state[slot_id];
            for &t in tokens {
                h = h.wrapping_mul(31).wrapping_add(t as u64 + 1);
            }
            self.slot_state[slot_id] = h;
            if want_logits {
                let target = Self::next_tok_for(h, start_pos + tokens.len());
                if fast_gpu_greedy {
                    Ok(Some(PrefillOutput::GreedyToken(target)))
                } else {
                    let mut logits = vec![-10.0f32; self.vocab_size];
                    logits[target as usize] = 10.0;
                    Ok(Some(PrefillOutput::FullLogits(logits)))
                }
            } else {
                Ok(None)
            }
        }

        fn step_b1_speculative_paged(
            &mut self,
            slot_id: usize,
            anchor_token: u32,
            anchor_pos: usize,
            block_table: &[u32],
            _sampling: &ExtendedSamplingParams,
            _recent_tokens: &[u32],
            _rng: &mut PhiloxRng,
        ) -> Result<B1SpecStepResult, String> {
            let need_pages = (anchor_pos + 3).div_ceil(KV_PAGE_SIZE);
            if block_table.len() < need_pages {
                return Err("block_table too small in mock spec".into());
            }
            let mut emitted = Vec::with_capacity(3);
            let mut prev = anchor_token;
            for step in 0..3usize {
                let h = self.slot_state[slot_id]
                    .wrapping_mul(31)
                    .wrapping_add(prev as u64 + 1);
                self.slot_state[slot_id] = h;
                let nxt = Self::next_tok_for(h, anchor_pos + step + 1);
                emitted.push(nxt);
                prev = nxt;
            }
            Ok(B1SpecStepResult {
                emitted_tokens: emitted,
                draft_n: 2,
                draft_n_accepted: 2,
                draft_ms: 0.1,
                target_ms: 0.2,
                finish_ms: 0.05,
            })
        }

        fn step_b1_decode_paged(
            &mut self,
            slot_id: usize,
            token: u32,
            pos: usize,
            block_table: &[u32],
            _sampling: &ExtendedSamplingParams,
            _recent_tokens: &[u32],
            _rng: &mut PhiloxRng,
        ) -> Result<B1DecodeStepResult, String> {
            if !self.step_delay.is_zero() {
                thread::sleep(self.step_delay);
            }
            let need_pages = (pos + 1).div_ceil(KV_PAGE_SIZE);
            if block_table.len() < need_pages {
                return Err("block_table too small in mock b1 decode".into());
            }
            let h = self.slot_state[slot_id]
                .wrapping_mul(31)
                .wrapping_add(token as u64 + 1);
            self.slot_state[slot_id] = h;
            Ok(B1DecodeStepResult {
                token: Self::next_tok_for(h, pos + 1),
                target_ms: 0.1,
            })
        }

        fn step_batched_decode_paged(
            &mut self,
            items: &[BatchedDecodeItem<'_>],
            _recent_tokens: &[&[u32]],
            _rngs: &mut [&mut PhiloxRng],
        ) -> Result<BatchedDecodeStepResult, String> {
            if !self.step_delay.is_zero() {
                thread::sleep(self.step_delay);
            }
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                let need_pages = (it.pos + 1).div_ceil(KV_PAGE_SIZE);
                if it.block_table.len() < need_pages {
                    return Err("block_table too small in mock batched decode".into());
                }
                let h = self.slot_state[it.slot_id]
                    .wrapping_mul(31)
                    .wrapping_add(it.token as u64 + 1);
                self.slot_state[it.slot_id] = h;
                out.push(Self::next_tok_for(h, it.pos + 1));
            }
            Ok(BatchedDecodeStepResult {
                tokens: out,
                target_ms: 0.2,
            })
        }
    }

    fn make_req(
        handle: &SchedulerHandle,
        prompt_tokens: Vec<u32>,
        max_new: usize,
        sys_prefix: usize,
        session_key: Option<&str>,
    ) -> (ScheduledRequest, mpsc::Receiver<StreamEventMsg>) {
        let (tx, rx) = mpsc::channel();
        let req = ScheduledRequest::new(
            handle.alloc_req_id(),
            prompt_tokens,
            String::new(),
            sys_prefix,
            max_new,
            true,
            Vec::new(),
            ExtendedSamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            42,
            false,
            session_key.map(String::from),
            tx,
        );
        (req, rx)
    }

    fn drain_completion(rx: mpsc::Receiver<StreamEventMsg>) -> CompletedRequestSummary {
        loop {
            match rx.recv_timeout(Duration::from_secs(5)).expect("timed out") {
                StreamEventMsg::Token { .. } => {}
                StreamEventMsg::Finished(sum) => return sum,
                StreamEventMsg::Error(e) => panic!("unexpected error: {}", e),
            }
        }
    }

    #[test]
    fn test_scheduler_b1_dflash_fast_path_and_prefix_reuse_exact_parity() {
        let backend = MockBatchBackend::new(64, 8, true);
        let cfg = SchedulerConfig {
            max_running_seqs: 8,
            prefill_chunk_tokens: 128,
            ..Default::default()
        };
        let runner = SchedulerRunner::spawn(backend, cfg);
        let h = runner.handle();

        // Turn 1: 200-token prompt (3 full 64-tok pages + 8 tail) -> solo B=1 DFlash2!
        let p1: Vec<u32> = (0..200u32).map(|i| 10 + (i % 80)).collect();
        let (r1, rx1) = make_req(&h, p1.clone(), 12, 128, Some("parent"));
        h.submit(r1).unwrap();
        let out1 = drain_completion(rx1);
        assert_eq!(out1.tokens.len(), 12);
        assert_eq!(out1.cached_tokens, 0);
        assert!(out1.draft_n > 0, "Solo B=1 must use DFlash2 fast path");

        // Turn 2: Extend Turn 1 -> MUST hit 192 cached tokens cleanly and produce exact output!
        let mut p2 = p1.clone();
        p2.extend_from_slice(&out1.tokens);
        p2.extend_from_slice(&[50, 51, 52, 53]);
        let (r2, rx2) = make_req(&h, p2, 8, 128, Some("parent"));
        h.submit(r2).unwrap();
        let out2 = drain_completion(rx2);
        assert_eq!(out2.tokens.len(), 8);
        assert_eq!(out2.cached_tokens, 192);

        let metrics = h.metrics().unwrap();
        assert_eq!(metrics.running_seqs, 0);
        assert_eq!(metrics.kv.pages_pinned, 0);
        assert_eq!(metrics.kv.pages_private, 0);
        assert!(metrics.b1_fast_steps_total > 0);
        runner.shutdown_and_join();
    }

    #[test]
    fn test_scheduler_concurrent_4_subagents_batched_decode_and_zero_leak_cancel() {
        let mut backend = MockBatchBackend::new(128, 8, false);
        backend.step_delay = Duration::from_millis(2);
        let cfg = SchedulerConfig {
            max_running_seqs: 8,
            prefill_chunk_tokens: 128,
            ..Default::default()
        };
        let runner = SchedulerRunner::spawn(backend, cfg);
        let h = runner.handle();

        // Shared 128-token system prompt.
        let sys: Vec<u32> = (0..128u32).map(|i| 20 + (i % 50)).collect();

        // Warm system prompt via parent.
        let mut parent = sys.clone();
        parent.extend((0..140u32).map(|i| 100 + (i % 50)));
        let (rp, rxp) = make_req(&h, parent.clone(), 16, 128, Some("parent"));
        h.submit(rp).unwrap();
        let out_p = drain_completion(rxp);
        assert_eq!(out_p.tokens.len(), 16);

        // Launch 4 concurrent subagents sharing `sys`, cancel #3 mid-stream!
        let mut rxs = Vec::new();
        let mut ids = Vec::new();
        for s in 0..4u32 {
            let mut sub = sys.clone();
            sub.extend((0..90u32).map(|i| 150 + ((i + s * 13) % 50)));
            let (req, rx) = make_req(&h, sub, 40, 128, Some(&format!("sub-{}", s)));
            ids.push(req.req_id);
            h.submit(req).unwrap();
            rxs.push(rx);
        }

        // Cancel subagent #3 after receiving its first token.
        let _ = rxs[3].recv_timeout(Duration::from_secs(5));
        h.cancel(ids[3]);
        drop(rxs.pop());

        for rx in rxs {
            let sum = drain_completion(rx);
            assert_eq!(sum.tokens.len(), 40);
            assert_eq!(sum.cached_tokens, 128, "subagents must hit shared 128-tok system prefix");
        }

        // Wait briefly for cancel to drain and check zero leaks!
        thread::sleep(Duration::from_millis(20));
        let m = h.metrics().unwrap();
        assert_eq!(m.running_seqs, 0);
        assert_eq!(m.active_slots_used, 0);
        assert_eq!(m.kv.pages_pinned, 0);
        assert_eq!(m.kv.pages_private, 0);
        assert!(m.batched_decode_steps_total > 0);
        assert!(m.cancelled_requests_total >= 1);
        runner.shutdown_and_join();
    }

    #[test]
    fn test_scheduler_graceful_preemption_under_tight_kv_pool() {
        // Only 10 total pages (640 tokens), 2 concurrent sequences each wanting 6 pages (384 tokens)!
        // Total needed concurrently = 12 > 10 -> MUST preempt one, finish the other, then resume!
        let backend = MockBatchBackend::new(10, 4, false);
        let cfg = SchedulerConfig {
            max_running_seqs: 4,
            prefill_chunk_tokens: 128,
            preemption_watermark: 0.95,
            ..Default::default()
        };
        let runner = SchedulerRunner::spawn(backend, cfg);
        let h = runner.handle();

        let p_a: Vec<u32> = (0..330u32).map(|i| 1 + (i % 100)).collect();
        let p_b: Vec<u32> = (0..330u32).map(|i| 110 + (i % 100)).collect();
        let (ra, rxa) = make_req(&h, p_a, 16, 0, None);
        let (rb, rxb) = make_req(&h, p_b, 16, 0, None);
        h.submit(ra).unwrap();
        h.submit(rb).unwrap();

        let out_a = drain_completion(rxa);
        let out_b = drain_completion(rxb);
        assert_eq!(out_a.tokens.len(), 16);
        assert_eq!(out_b.tokens.len(), 16);

        let m = h.metrics().unwrap();
        assert_eq!(m.kv.pages_pinned, 0);
        assert_eq!(m.kv.pages_private, 0);
        runner.shutdown_and_join();
    }

    #[test]
    fn test_scheduler_b2_speculative_decode_and_slot_handoff() {
        struct MockB2Backend {
            inner: MockBatchBackend,
            b2_calls: Arc<AtomicU64>,
            b1_slot1_calls: Arc<AtomicU64>,
        }
        impl ContinuousBatchBackend for MockB2Backend {
            fn metadata(&self) -> BackendMetadata {
                self.inner.metadata()
            }
            fn drafter_num_slots(&self) -> usize {
                2
            }
            fn encode_text(&self, text: &str) -> Vec<u32> {
                self.inner.encode_text(text)
            }
            fn is_eog(&self, token_id: u32) -> bool {
                self.inner.is_eog(token_id)
            }
            fn decode_token_bytes(&self, token_id: u32, out: &mut Vec<u8>) {
                self.inner.decode_token_bytes(token_id, out);
            }
            fn reset_slot(&mut self, slot_id: usize) -> Result<(), String> {
                self.inner.reset_slot(slot_id)
            }
            fn snapshot_slot(&mut self, slot_id: usize, pos: usize) -> Result<Vec<u8>, String> {
                self.inner.snapshot_slot(slot_id, pos)
            }
            fn restore_slot(&mut self, slot_id: usize, data: &[u8]) -> Result<(), String> {
                self.inner.restore_slot(slot_id, data)
            }
            fn prefill_chunk_paged(
                &mut self,
                slot_id: usize,
                tokens: &[u32],
                start_pos: usize,
                block_table: &[u32],
                want_logits: bool,
                fast_gpu_greedy: bool,
                capture: bool,
            ) -> Result<Option<PrefillOutput>, String> {
                self.inner.prefill_chunk_paged(
                    slot_id,
                    tokens,
                    start_pos,
                    block_table,
                    want_logits,
                    fast_gpu_greedy,
                    capture,
                )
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
                self.inner.step_b1_speculative_paged(
                    slot_id,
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
                if draft_slot == 1 {
                    self.b1_slot1_calls.fetch_add(1, Ordering::Relaxed);
                }
                self.inner.step_b1_speculative_paged(
                    slot_id,
                    anchor_token,
                    anchor_pos,
                    block_table,
                    sampling,
                    recent_tokens,
                    rng,
                )
            }
            fn step_b2_speculative_paged(
                &mut self,
                items: &[B2SpecItem<'_>; 2],
                recent_tokens: [&[u32]; 2],
                rngs: [&mut PhiloxRng; 2],
            ) -> Result<B2SpecStepResult, String> {
                assert_ne!(items[0].draft_slot, items[1].draft_slot);
                self.b2_calls.fetch_add(1, Ordering::Relaxed);
                let mut res = [B1SpecStepResult::default(), B1SpecStepResult::default()];
                let mut rngs_arr = rngs;
                for k in 0..2 {
                    let it = &items[k];
                    let n_emit = it.max_draft_len.clamp(1, 3);
                    let mut emitted = Vec::with_capacity(n_emit);
                    let mut prev = it.anchor_token;
                    for s in 0..n_emit {
                        let h = self.inner.slot_state[it.slot_id]
                            .wrapping_mul(31)
                            .wrapping_add(prev as u64 + 1);
                        self.inner.slot_state[it.slot_id] = h;
                        let nxt = MockBatchBackend::next_tok_for(h, it.anchor_pos + s + 1);
                        emitted.push(nxt);
                        prev = nxt;
                    }
                    let _ = (recent_tokens[k], &mut rngs_arr[k]);
                    res[k] = B1SpecStepResult {
                        emitted_tokens: emitted,
                        draft_n: n_emit.saturating_sub(1),
                        draft_n_accepted: n_emit.saturating_sub(1),
                        draft_ms: 0.1,
                        target_ms: 0.2,
                        finish_ms: 0.05,
                    };
                }
                Ok(B2SpecStepResult { seqs: res })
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
                self.inner.step_b1_decode_paged(
                    slot_id,
                    token,
                    pos,
                    block_table,
                    sampling,
                    recent_tokens,
                    rng,
                )
            }
            fn step_batched_decode_paged(
                &mut self,
                items: &[BatchedDecodeItem<'_>],
                recent_tokens: &[&[u32]],
                rngs: &mut [&mut PhiloxRng],
            ) -> Result<BatchedDecodeStepResult, String> {
                self.inner
                    .step_batched_decode_paged(items, recent_tokens, rngs)
            }
        }

        let b2_calls = Arc::new(AtomicU64::new(0));
        let b1_slot1_calls = Arc::new(AtomicU64::new(0));
        let backend = MockB2Backend {
            inner: MockBatchBackend::new(64, 8, true),
            b2_calls: Arc::clone(&b2_calls),
            b1_slot1_calls: Arc::clone(&b1_slot1_calls),
        };
        let cfg = SchedulerConfig {
            max_running_seqs: 8,
            prefill_chunk_tokens: 256,
            ..Default::default()
        };
        let runner = SchedulerRunner::spawn(backend, cfg);
        let h = runner.handle();

        // Submit 2 concurrent requests: req0 finishes at 10 tokens while req1 runs to 24 tokens
        // so req1 smoothly transitions from B=2 DFlash2 (slot 1) -> solo B=1 DFlash2 (slot 1)!
        let p0: Vec<u32> = (0..80u32).map(|i| 10 + (i % 70)).collect();
        let p1: Vec<u32> = (0..80u32).map(|i| 25 + (i % 70)).collect();
        let (r0, rx0) = make_req(&h, p0, 10, 0, None);
        let (r1, rx1) = make_req(&h, p1, 24, 0, None);
        h.submit(r0).unwrap();
        h.submit(r1).unwrap();

        let out0 = drain_completion(rx0);
        let out1 = drain_completion(rx1);
        assert_eq!(out0.tokens.len(), 10);
        assert_eq!(out1.tokens.len(), 24);
        assert!(out0.draft_n > 0 && out1.draft_n > 0);
        assert!(b2_calls.load(Ordering::Relaxed) > 0, "expected B=2 speculative steps");

        let m = h.metrics().unwrap();
        assert!(m.b2_spec_steps_total > 0);
        assert!(m.packed_prefill_batches_total > 0, "expected 2-seq packed prefill");
        assert_eq!(m.kv.pages_pinned, 0);
        assert_eq!(m.kv.pages_private, 0);
        runner.shutdown_and_join();
    }

    #[test]
    fn test_scheduler_packed_multi_seq_prefill_four_subagents() {
        let backend = MockBatchBackend::new(128, 8, false);
        let cfg = SchedulerConfig {
            max_running_seqs: 8,
            prefill_chunk_tokens: 512,
            ..Default::default()
        };
        let runner = SchedulerRunner::spawn(backend, cfg);
        let h = runner.handle();

        // 4 concurrent subagents each with 100-tok prompt -> packed together in 1 batch!
        let mut rxs = Vec::new();
        for s in 0..4u32 {
            let p: Vec<u32> = (0..100u32).map(|i| 15 + ((i + s * 17) % 80)).collect();
            let (r, rx) = make_req(&h, p, 8, 0, Some(&format!("wave-sub-{}", s)));
            h.submit(r).unwrap();
            rxs.push(rx);
        }
        for rx in rxs {
            let out = drain_completion(rx);
            assert_eq!(out.tokens.len(), 8);
        }

        let m = h.metrics().unwrap();
        assert!(
            m.packed_prefill_batches_total >= 1,
            "4 concurrent subagents must pack prefill into shared batches"
        );
        assert_eq!(m.running_seqs, 0);
        assert_eq!(m.kv.pages_pinned, 0);
        assert_eq!(m.kv.pages_private, 0);
        runner.shutdown_and_join();
    }
}
