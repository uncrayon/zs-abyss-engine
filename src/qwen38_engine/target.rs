//! Clean-slate 64-layer Qwen3.8-27B GPU executor on AMD RDNA 3.5 (`gfx1151`).
//!
//! - Chunked WMMA prefill (default 1024 tokens, configurable via `ABYSS_PREFILL_CHUNK`)
//! - Zero-copy register-held DeltaNet tree verify + single-launch batched 48-layer commit
//! - Single-pass Flash-Decoding tree attention + single-launch batched 16-layer KV commit
//! - Fused multi-matrix decode projections + fused FFN Gate+Up+SwiGLU->Q8_1
//! - GPU greedy argmax LM head transferring only `M * 4` bytes back to CPU

#![allow(dead_code, unused_imports)]

use crate::quant::KvCacheType;
use crate::qwen38_engine::drafter::DraftTree;
use crate::qwen38_engine::ffi::{
    hip_check, q8_1_bytes, DeviceBuf, HipEvent, HipStream, PinnedBuf, QWEN38_KV_F16,
    QWEN38_KV_Q8_0, QWEN38_KV_TURBO4, QWEN38_MAX_TREE_NODES, QWEN38_TURBO4_HEAD_BYTES,
    QWEN38_TURBO4_PARAM_COUNT,
};
use crate::qwen38_engine::residency::{
    TargetLayerKind, TargetWeights, DRAFT_FC_IN_DIM, TARGET_ATTN_HEAD_DIM, TARGET_ATTN_KV_DIM,
    TARGET_ATTN_N_HEAD, TARGET_ATTN_N_HEAD_KV, TARGET_ATTN_Q_DIM, TARGET_ATTN_Q_FULL_DIM,
    TARGET_N_DELTANET_LAYERS, TARGET_N_EMBD, TARGET_N_FF, TARGET_N_FULL_ATTN_LAYERS,
    TARGET_N_LAYERS, TARGET_N_VOCAB, TARGET_SSM_CONV_DIM, TARGET_SSM_D_STATE,
    TARGET_SSM_HIST_STEPS, TARGET_SSM_V_HEADS, TARGET_SSM_Z_DIM,
};
use crate::sampler::{
    verify_speculative_tree_rejection_ext, ExtendedSamplingParams, PhiloxRng, TopPDistribution,
    TreeVerificationResult,
};
use std::ffi::c_void;

#[cfg(abyss_rocm)]
use crate::qwen38_engine::ffi::{
    qwen38_attn_prep_prefill, qwen38_attn_prep_tree, qwen38_capture_feature,
    qwen38_compact_features, qwen38_deltanet_conv1d_commit_batched, qwen38_deltanet_conv1d_prefill,
    qwen38_deltanet_conv1d_tree, qwen38_deltanet_prefill, qwen38_deltanet_tree_commit_batched,
    qwen38_deltanet_tree_verify, qwen38_ffn_gate_up_swiglu_q8_decode, qwen38_flash_attn_prefill,
    qwen38_flash_tree_attn_decode, qwen38_flash_tree_attn_workspace_bytes, qwen38_gemm_q8_decode,
    qwen38_gemm_q8_multi_decode, qwen38_gemm_q8_prefill, qwen38_kv_slot_bytes,
    qwen38_kv_tree_commit_batched, qwen38_lm_head_argmax_q8,
    qwen38_lm_head_argmax_workspace_bytes, qwen38_quantize_q8_1, qwen38_rmsnorm_to_q8_1,
    qwen38_swiglu_to_q8_1_prefill,
};

#[cfg(abyss_rocm)]
use crate::qwen38_engine::ffi::{
    qwen38_attn_prep_prefill_turbo4, qwen38_attn_prep_tree_turbo4,
    qwen38_flash_attn_prefill_turbo4, qwen38_flash_tree_attn_decode_turbo4,
    qwen38_kv_tree_commit_batched_turbo4, qwen38_turbo4_kv_slot_bytes,
    qwen38_turbo4_tree_attn_workspace_bytes,
};

pub const MAX_PREFILL_CHUNK: usize = 1024;
pub const STATE_LAYER_STRIDE: usize = TARGET_SSM_V_HEADS * TARGET_SSM_D_STATE * TARGET_SSM_D_STATE; // 786,432 floats
pub const HIST_LAYER_STRIDE: usize = TARGET_SSM_HIST_STEPS * TARGET_SSM_CONV_DIM; // 30,720 floats
pub const QKV_LAYER_STRIDE: usize = QWEN38_MAX_TREE_NODES * TARGET_SSM_CONV_DIM; // 327,680 floats
pub const AB_LAYER_STRIDE: usize = QWEN38_MAX_TREE_NODES * TARGET_SSM_V_HEADS; // 1,536 floats

// `d_proj_b` ([MAX_PREFILL_CHUNK, TARGET_N_FF]) doubles as non-aliasing storage for
// `q_rot` [0..MAX_PREFILL_CHUNK*6144] and `q_proj` [MAX_PREFILL_CHUNK*6144..2*MAX_PREFILL_CHUNK*6144]
// during TurboQuant4 full-attention layers.
const _: () = assert!(2 * TARGET_ATTN_Q_DIM <= TARGET_N_FF);

#[inline]
pub fn kv_type_to_code(kv: KvCacheType) -> Result<i32, String> {
    match kv {
        KvCacheType::F16 => Ok(QWEN38_KV_F16),
        KvCacheType::Q8_0 => Ok(QWEN38_KV_Q8_0),
        KvCacheType::TurboQuant4 => Ok(QWEN38_KV_TURBO4),
    }
}

/// Host-RAM snapshot of the 48-layer Target DeltaNet recurrent state (~149.6 MiB).
/// The 16-layer Full-Attention KV cache is append-only in GPU memory and requires zero copy.
#[derive(Clone)]
pub struct TargetRecurrentSnapshot {
    pub deltanet_states: Vec<f32>,
    pub deltanet_conv_hist: Vec<f32>,
    pub n_past: usize,
    pub rope_pos: i32,
}

impl TargetRecurrentSnapshot {
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        (self.deltanet_states.len() + self.deltanet_conv_hist.len()) * std::mem::size_of::<f32>()
    }
}

#[inline]
pub fn resolve_prefill_chunk_size() -> usize {
    if let Ok(v) = std::env::var("ABYSS_PREFILL_CHUNK") {
        if let Ok(n) = v.trim().parse::<usize>() {
            return n.clamp(64, MAX_PREFILL_CHUNK);
        }
    }
    MAX_PREFILL_CHUNK
}

pub enum VerifyOutput {
    GreedyArgmax(Vec<u32>),
    FullLogits(Vec<f32>),
}

/// Pure greedy verification directly on GPU-computed `[M]` argmax token IDs (0 logits readback).
pub fn verify_tree_greedy_ids(tree: &DraftTree, argmax_ids: &[u32]) -> TreeVerificationResult {
    debug_assert!(tree.len >= 1 && argmax_ids.len() >= tree.len);
    let mut accepted_drafts = Vec::with_capacity(tree.max_depth);
    let mut curr = 0usize;

    loop {
        let predicted = argmax_ids[curr];
        let node = &tree.nodes[curr];
        let mut matched_child = None;
        for &child_idx in &node.children {
            if tree.nodes[child_idx].token_id == predicted {
                matched_child = Some(child_idx);
                break;
            }
        }
        if let Some(c_idx) = matched_child {
            accepted_drafts.push((predicted, c_idx));
            curr = c_idx;
        } else {
            return TreeVerificationResult {
                accepted_drafts,
                bonus_token: predicted,
                terminal_node_idx: curr,
                n_drafted_primary: tree.max_depth,
            };
        }
    }
}

/// Complete GPU runtime state + pre-allocated flat scratch arenas for Qwen3.8-27B target.
pub struct TargetGpuExecutor {
    pub ctx_size: usize,
    pub max_kv_slots: usize,
    pub kv_type: KvCacheType,
    pub kv_code: i32,
    pub kv_layer_stride_bytes: usize,
    pub n_past: usize,
    pub rope_pos: i32,

    // Persistent recurrent state (48 DeltaNet layers)
    d_deltanet_states: DeviceBuf<f32>,    // [48, 786432]
    d_deltanet_conv_hist: DeviceBuf<f32>, // [48, 30720]
    d_ssm_dt_ptrs: DeviceBuf<*const f32>, // [48]
    d_ssm_a_ptrs: DeviceBuf<*const f32>,  // [48]

    // Persistent full-attention KV caches (16 layers)
    d_k_cache_all: DeviceBuf<u8>,
    d_v_cache_all: DeviceBuf<u8>,
    // Optional TurboQuant4 GPU parameter table (`crate::turboquant::parameters()`, 66,094 f32)
    d_tq_params: Option<DeviceBuf<f32>>,

    // Decode verify per-layer saved activations for single-launch batched commit (48 layers)
    d_verify_qkv_all: DeviceBuf<f32>,   // [48, 32 * 10240]
    d_verify_conv_all: DeviceBuf<f32>,  // [48, 32 * 10240]
    d_verify_alpha_all: DeviceBuf<f32>, // [48, 32 * 48]
    d_verify_beta_all: DeviceBuf<f32>,  // [48, 32 * 48]

    // Shared scratch arenas (sized for MAX_PREFILL_CHUNK = 1024, reused for decode M <= 32)
    d_hidden: DeviceBuf<f32>,          // [1024, 5120]
    d_x_q8: DeviceBuf<u8>,             // Q8_1 [1024, 5120]
    d_core_q8: DeviceBuf<u8>,          // Q8_1 [1024, 6144]
    d_ffn_q8: DeviceBuf<u8>,           // Q8_1 [1024, 17408]
    d_proj_a: DeviceBuf<f32>,          // [1024, 17408]
    d_proj_b: DeviceBuf<f32>,          // [1024, 17408]
    d_proj_c: DeviceBuf<f32>,          // [1024, 6144]
    d_core_out: DeviceBuf<f32>,        // [1024, 6144]
    d_k_tmp: DeviceBuf<f32>,           // [1024, 1024]
    d_v_tmp: DeviceBuf<f32>,           // [1024, 1024]
    d_alpha_tmp: DeviceBuf<f32>,       // [1024, 48]
    d_beta_tmp: DeviceBuf<f32>,        // [1024, 48]
    d_features: DeviceBuf<f32>,        // [1024, 25600]
    d_inject_features: DeviceBuf<f32>, // [32, 25600]

    // Attention & LM head workspaces
    d_tree_attn_ws: DeviceBuf<u8>,
    d_lm_head_ws: DeviceBuf<u8>,
    d_argmax_ids: DeviceBuf<u32>,
    d_logits_opt: Option<DeviceBuf<f32>>,

    // Tree metadata device arrays
    d_parents: DeviceBuf<i32>,
    d_tree_mask: DeviceBuf<u32>,
    d_pos_4d: DeviceBuf<i32>,
    d_accepted_nodes: DeviceBuf<i32>,

    // Pinned host staging buffers + H2D completion events (double-buffered `pinned_embd` so
    // CPU embedding of chunk k+1 overlaps GPU execution of chunk k with ZERO host-staging race!)
    pinned_embd: [PinnedBuf<f32>; 2],
    ev_embd_h2d: [HipEvent; 2],
    embd_slot_pending: [bool; 2],
    embd_slot_idx: usize,
    pinned_parents: PinnedBuf<i32>,
    pinned_tree_mask: PinnedBuf<u32>,
    pinned_pos_4d: PinnedBuf<i32>,
    pinned_accepted: PinnedBuf<i32>,
    ev_accepted_h2d: HipEvent,
    accepted_pending: bool,
    pinned_argmax_ids: PinnedBuf<u32>,
}

impl TargetGpuExecutor {
    pub fn new(
        weights: &TargetWeights,
        ctx_size: usize,
        kv_type: KvCacheType,
        stream: &HipStream,
    ) -> Result<Self, String> {
        let kv_code = kv_type_to_code(kv_type)?;
        let ctx_size = ctx_size.max(64);
        let max_kv_slots = ctx_size + QWEN38_MAX_TREE_NODES;
        let kv_slot_bytes = Self::calc_kv_slot_bytes(kv_code);
        let kv_layer_stride_bytes = max_kv_slots
            .checked_mul(kv_slot_bytes)
            .ok_or_else(|| "KV cache size overflow".to_string())?;
        let total_kv_bytes = kv_layer_stride_bytes
            .checked_mul(TARGET_N_FULL_ATTN_LAYERS)
            .ok_or_else(|| "Total KV cache size overflow".to_string())?;

        // Build per-layer DeltaNet parameter pointer arrays for 1-launch batched commit.
        let mut dt_ptrs = Vec::with_capacity(TARGET_N_DELTANET_LAYERS);
        let mut a_ptrs = Vec::with_capacity(TARGET_N_DELTANET_LAYERS);
        for layer in weights.layers.iter() {
            if let TargetLayerKind::DeltaNet(dn) = layer.kind {
                dt_ptrs.push(dn.ssm_dt_bias);
                a_ptrs.push(dn.ssm_a);
            }
        }
        assert_eq!(dt_ptrs.len(), TARGET_N_DELTANET_LAYERS);

        let mut d_ssm_dt_ptrs = DeviceBuf::<*const f32>::alloc(TARGET_N_DELTANET_LAYERS)?;
        let mut d_ssm_a_ptrs = DeviceBuf::<*const f32>::alloc(TARGET_N_DELTANET_LAYERS)?;
        d_ssm_dt_ptrs.copy_from_host_async(&dt_ptrs, stream)?;
        d_ssm_a_ptrs.copy_from_host_async(&a_ptrs, stream)?;

        let d_deltanet_states =
            DeviceBuf::<f32>::alloc_zeroed(TARGET_N_DELTANET_LAYERS * STATE_LAYER_STRIDE, stream)?;
        let d_deltanet_conv_hist =
            DeviceBuf::<f32>::alloc_zeroed(TARGET_N_DELTANET_LAYERS * HIST_LAYER_STRIDE, stream)?;

        let d_k_cache_all = DeviceBuf::<u8>::alloc(total_kv_bytes)?;
        let d_v_cache_all = DeviceBuf::<u8>::alloc(total_kv_bytes)?;
        let d_tq_params = if kv_type == KvCacheType::TurboQuant4 {
            let params = crate::turboquant::parameters();
            debug_assert_eq!(params.len(), QWEN38_TURBO4_PARAM_COUNT);
            let mut buf = DeviceBuf::<f32>::alloc(params.len())?;
            buf.copy_from_host_async(params, stream)?;
            Some(buf)
        } else {
            None
        };

        let tree_attn_ws_bytes = Self::calc_tree_attn_ws_bytes(kv_code);

        #[cfg(abyss_rocm)]
        let lm_head_ws_bytes = unsafe {
            qwen38_lm_head_argmax_workspace_bytes(
                QWEN38_MAX_TREE_NODES as i32,
                TARGET_N_VOCAB as i32,
            )
        };
        #[cfg(not(abyss_rocm))]
        let lm_head_ws_bytes = 0usize;

        stream.sync()?;

        Ok(Self {
            ctx_size,
            max_kv_slots,
            kv_type,
            kv_code,
            kv_layer_stride_bytes,
            n_past: 0,
            rope_pos: 0,
            d_deltanet_states,
            d_deltanet_conv_hist,
            d_ssm_dt_ptrs,
            d_ssm_a_ptrs,
            d_k_cache_all,
            d_v_cache_all,
            d_tq_params,
            d_verify_qkv_all: DeviceBuf::alloc(TARGET_N_DELTANET_LAYERS * QKV_LAYER_STRIDE)?,
            d_verify_conv_all: DeviceBuf::alloc(TARGET_N_DELTANET_LAYERS * QKV_LAYER_STRIDE)?,
            d_verify_alpha_all: DeviceBuf::alloc(TARGET_N_DELTANET_LAYERS * AB_LAYER_STRIDE)?,
            d_verify_beta_all: DeviceBuf::alloc(TARGET_N_DELTANET_LAYERS * AB_LAYER_STRIDE)?,
            d_hidden: DeviceBuf::alloc(MAX_PREFILL_CHUNK * TARGET_N_EMBD)?,
            d_x_q8: DeviceBuf::alloc(q8_1_bytes(MAX_PREFILL_CHUNK, TARGET_N_EMBD))?,
            d_core_q8: DeviceBuf::alloc(q8_1_bytes(MAX_PREFILL_CHUNK, TARGET_SSM_Z_DIM))?,
            d_ffn_q8: DeviceBuf::alloc(q8_1_bytes(MAX_PREFILL_CHUNK, TARGET_N_FF))?,
            d_proj_a: DeviceBuf::alloc(MAX_PREFILL_CHUNK * TARGET_N_FF)?,
            d_proj_b: DeviceBuf::alloc(MAX_PREFILL_CHUNK * TARGET_N_FF)?,
            d_proj_c: DeviceBuf::alloc(MAX_PREFILL_CHUNK * TARGET_ATTN_Q_DIM)?,
            d_core_out: DeviceBuf::alloc(MAX_PREFILL_CHUNK * TARGET_ATTN_Q_DIM)?,
            d_k_tmp: DeviceBuf::alloc(MAX_PREFILL_CHUNK * TARGET_ATTN_KV_DIM)?,
            d_v_tmp: DeviceBuf::alloc(MAX_PREFILL_CHUNK * TARGET_ATTN_KV_DIM)?,
            d_alpha_tmp: DeviceBuf::alloc(MAX_PREFILL_CHUNK * TARGET_SSM_V_HEADS)?,
            d_beta_tmp: DeviceBuf::alloc(MAX_PREFILL_CHUNK * TARGET_SSM_V_HEADS)?,
            d_features: DeviceBuf::alloc(MAX_PREFILL_CHUNK * DRAFT_FC_IN_DIM)?,
            d_inject_features: DeviceBuf::alloc(QWEN38_MAX_TREE_NODES * DRAFT_FC_IN_DIM)?,
            d_tree_attn_ws: DeviceBuf::alloc(tree_attn_ws_bytes)?,
            d_lm_head_ws: DeviceBuf::alloc(lm_head_ws_bytes)?,
            d_argmax_ids: DeviceBuf::alloc(QWEN38_MAX_TREE_NODES)?,
            d_logits_opt: None,
            d_parents: DeviceBuf::alloc(QWEN38_MAX_TREE_NODES)?,
            d_tree_mask: DeviceBuf::alloc(QWEN38_MAX_TREE_NODES)?,
            d_pos_4d: DeviceBuf::alloc(QWEN38_MAX_TREE_NODES * 4)?,
            d_accepted_nodes: DeviceBuf::alloc(QWEN38_MAX_TREE_NODES)?,
            pinned_embd: [
                PinnedBuf::alloc(MAX_PREFILL_CHUNK * TARGET_N_EMBD)?,
                PinnedBuf::alloc(MAX_PREFILL_CHUNK * TARGET_N_EMBD)?,
            ],
            ev_embd_h2d: [HipEvent::new()?, HipEvent::new()?],
            embd_slot_pending: [false, false],
            embd_slot_idx: 0,
            pinned_parents: PinnedBuf::alloc(QWEN38_MAX_TREE_NODES)?,
            pinned_tree_mask: PinnedBuf::alloc(QWEN38_MAX_TREE_NODES)?,
            pinned_pos_4d: PinnedBuf::alloc(QWEN38_MAX_TREE_NODES * 4)?,
            pinned_accepted: PinnedBuf::alloc(QWEN38_MAX_TREE_NODES)?,
            ev_accepted_h2d: HipEvent::new()?,
            accepted_pending: false,
            pinned_argmax_ids: PinnedBuf::alloc(QWEN38_MAX_TREE_NODES)?,
        })
    }

    /// Embeds `tokens` into the next free double-buffered pinned staging slot and queues an
    /// asynchronous H2D DMA into `self.d_hidden`, synchronizing ONLY that slot's prior H2D
    /// completion event so CPU embedding overlaps GPU compute with zero staging-buffer race.
    #[cfg(abyss_rocm)]
    fn upload_embeddings_async(
        &mut self,
        weights: &TargetWeights,
        tokens: &[u32],
        stream: &HipStream,
    ) -> Result<(), String> {
        let slot = self.embd_slot_idx;
        if self.embd_slot_pending[slot] {
            self.ev_embd_h2d[slot].sync()?;
            self.embd_slot_pending[slot] = false;
        }
        let embd_elems = tokens.len() * TARGET_N_EMBD;
        weights.embed_tokens_into(tokens, &mut self.pinned_embd[slot].as_mut_slice()[..embd_elems]);
        self.d_hidden
            .copy_from_host_async(&self.pinned_embd[slot].as_slice()[..embd_elems], stream)?;
        self.ev_embd_h2d[slot].record(stream)?;
        self.embd_slot_pending[slot] = true;
        self.embd_slot_idx ^= 1;
        Ok(())
    }

    fn calc_kv_slot_bytes(kv_code: i32) -> usize {
        if kv_code == QWEN38_KV_TURBO4 {
            #[cfg(abyss_rocm)]
            {
                return unsafe { qwen38_turbo4_kv_slot_bytes(TARGET_ATTN_N_HEAD_KV as i32) };
            }
            #[cfg(not(abyss_rocm))]
            {
                return TARGET_ATTN_N_HEAD_KV * QWEN38_TURBO4_HEAD_BYTES;
            }
        }
        #[cfg(abyss_rocm)]
        {
            unsafe {
                qwen38_kv_slot_bytes(
                    kv_code,
                    TARGET_ATTN_N_HEAD_KV as i32,
                    TARGET_ATTN_HEAD_DIM as i32,
                )
            }
        }
        #[cfg(not(abyss_rocm))]
        {
            if kv_code == QWEN38_KV_F16 {
                TARGET_ATTN_N_HEAD_KV * TARGET_ATTN_HEAD_DIM * 2
            } else {
                TARGET_ATTN_N_HEAD_KV * (TARGET_ATTN_HEAD_DIM / 32) * 34
            }
        }
    }

    fn calc_tree_attn_ws_bytes(kv_code: i32) -> usize {
        if kv_code == QWEN38_KV_TURBO4 {
            #[cfg(abyss_rocm)]
            {
                return unsafe {
                    qwen38_turbo4_tree_attn_workspace_bytes(
                        QWEN38_MAX_TREE_NODES as i32,
                        TARGET_ATTN_N_HEAD as i32,
                        TARGET_ATTN_HEAD_DIM as i32,
                    )
                };
            }
            #[cfg(not(abyss_rocm))]
            {
                return 0usize;
            }
        }
        #[cfg(abyss_rocm)]
        {
            unsafe {
                qwen38_flash_tree_attn_workspace_bytes(
                    QWEN38_MAX_TREE_NODES as i32,
                    TARGET_ATTN_N_HEAD as i32,
                    TARGET_ATTN_HEAD_DIM as i32,
                )
            }
        }
        #[cfg(not(abyss_rocm))]
        {
            0usize
        }
    }

    fn ensure_tq_params(&mut self, stream: &HipStream) -> Result<*const f32, String> {
        if self.d_tq_params.is_none() {
            let params = crate::turboquant::parameters();
            debug_assert_eq!(params.len(), QWEN38_TURBO4_PARAM_COUNT);
            let mut buf = DeviceBuf::<f32>::alloc(params.len())?;
            buf.copy_from_host_async(params, stream)?;
            stream.sync()?;
            self.d_tq_params = Some(buf);
        }
        Ok(self.d_tq_params.as_ref().unwrap().as_ptr())
    }

    /// Reconfigures the KV cache dtype (e.g., for `bench_kv` request overrides).
    /// Drops old KV buffers BEFORE allocating new ones to prevent a transient 24.5 GiB spike at 262K.
    pub fn set_kv_type(&mut self, kv_type: KvCacheType, stream: &HipStream) -> Result<(), String> {
        if self.kv_type == kv_type {
            return Ok(());
        }
        let kv_code = kv_type_to_code(kv_type)?;
        stream.sync()?;
        self.embd_slot_pending = [false, false];
        self.accepted_pending = false;
        let kv_slot_bytes = Self::calc_kv_slot_bytes(kv_code);
        let kv_layer_stride_bytes = self
            .max_kv_slots
            .checked_mul(kv_slot_bytes)
            .ok_or_else(|| "KV cache size overflow".to_string())?;
        let total_kv_bytes = kv_layer_stride_bytes
            .checked_mul(TARGET_N_FULL_ATTN_LAYERS)
            .ok_or_else(|| "Total KV cache size overflow".to_string())?;

        // Free old KV allocations first so peak GPU memory never holds old + new simultaneously.
        self.n_past = 0;
        self.rope_pos = 0;
        self.d_k_cache_all = DeviceBuf::alloc(0)?;
        self.d_v_cache_all = DeviceBuf::alloc(0)?;
        self.d_k_cache_all = DeviceBuf::alloc(total_kv_bytes)?;
        self.d_v_cache_all = DeviceBuf::alloc(total_kv_bytes)?;

        // Grow tree attention Split-K workspace if switching into 64-split TurboQuant4.
        let needed_ws = Self::calc_tree_attn_ws_bytes(kv_code);
        if needed_ws > self.d_tree_attn_ws.byte_len() {
            self.d_tree_attn_ws = DeviceBuf::alloc(0)?;
            self.d_tree_attn_ws = DeviceBuf::alloc(needed_ws)?;
        }

        if kv_type == KvCacheType::TurboQuant4 {
            self.ensure_tq_params(stream)?;
        }

        self.kv_type = kv_type;
        self.kv_code = kv_code;
        self.kv_layer_stride_bytes = kv_layer_stride_bytes;
        self.reset(stream)?;
        Ok(())
    }

    /// Exact host-RAM size of one `TargetRecurrentSnapshot` (~149.6 MiB).
    #[inline]
    pub fn recurrent_snapshot_bytes(&self) -> usize {
        self.d_deltanet_states.byte_len() + self.d_deltanet_conv_hist.byte_len()
    }

    /// Snapshots all 48 DeltaNet states & conv1d histories (~149.6 MiB) into host RAM.
    /// The 16-layer full-attention KV cache is append-only in GPU memory and stays on GPU.
    pub fn snapshot_recurrent(&self, stream: &HipStream) -> Result<TargetRecurrentSnapshot, String> {
        let mut deltanet_states = vec![0.0f32; self.d_deltanet_states.len()];
        let mut deltanet_conv_hist = vec![0.0f32; self.d_deltanet_conv_hist.len()];
        self.d_deltanet_states
            .copy_to_host_async(&mut deltanet_states, stream)?;
        self.d_deltanet_conv_hist
            .copy_to_host_async(&mut deltanet_conv_hist, stream)?;
        stream.sync()?;
        Ok(TargetRecurrentSnapshot {
            deltanet_states,
            deltanet_conv_hist,
            n_past: self.n_past,
            rope_pos: self.rope_pos,
        })
    }

    /// Restores all 48 DeltaNet states & conv1d histories from host RAM and rewinds `n_past`/`rope_pos`.
    pub fn restore_recurrent(
        &mut self,
        snap: &TargetRecurrentSnapshot,
        stream: &HipStream,
    ) -> Result<(), String> {
        if snap.deltanet_states.len() != self.d_deltanet_states.len()
            || snap.deltanet_conv_hist.len() != self.d_deltanet_conv_hist.len()
        {
            return Err("TargetRecurrentSnapshot size mismatch".into());
        }
        self.d_deltanet_states
            .copy_from_host_async(&snap.deltanet_states, stream)?;
        self.d_deltanet_conv_hist
            .copy_from_host_async(&snap.deltanet_conv_hist, stream)?;
        stream.sync()?;
        self.n_past = snap.n_past;
        self.rope_pos = snap.rope_pos;
        Ok(())
    }

    /// Resets KV position and zeroes all 48 DeltaNet states & conv1d histories asynchronously.
    pub fn reset(&mut self, stream: &HipStream) -> Result<(), String> {
        self.n_past = 0;
        self.rope_pos = 0;
        self.d_deltanet_states.zero_async(stream)?;
        self.d_deltanet_conv_hist.zero_async(stream)?;
        Ok(())
    }

    #[inline]
    pub fn captured_features_ptr(&self) -> *const f32 {
        self.d_features.as_ptr()
    }

    #[inline]
    pub fn compacted_features_ptr(&self) -> *const f32 {
        self.d_inject_features.as_ptr()
    }

    #[inline]
    unsafe fn state_ptr(&mut self, deltanet_idx: usize) -> *mut f32 {
        self.d_deltanet_states
            .as_mut_ptr()
            .add(deltanet_idx * STATE_LAYER_STRIDE)
    }

    #[inline]
    unsafe fn conv_hist_ptr(&mut self, deltanet_idx: usize) -> *mut f32 {
        self.d_deltanet_conv_hist
            .as_mut_ptr()
            .add(deltanet_idx * HIST_LAYER_STRIDE)
    }

    #[inline]
    unsafe fn k_cache_ptr(&mut self, attn_idx: usize) -> *mut c_void {
        self.d_k_cache_all
            .as_mut_ptr()
            .add(attn_idx * self.kv_layer_stride_bytes) as *mut c_void
    }

    #[inline]
    unsafe fn v_cache_ptr(&mut self, attn_idx: usize) -> *mut c_void {
        self.d_v_cache_all
            .as_mut_ptr()
            .add(attn_idx * self.kv_layer_stride_bytes) as *mut c_void
    }

    fn ensure_logits_buf(&mut self) -> Result<*mut f32, String> {
        if self.d_logits_opt.is_none() {
            self.d_logits_opt = Some(DeviceBuf::alloc(QWEN38_MAX_TREE_NODES * TARGET_N_VOCAB)?);
        }
        Ok(self.d_logits_opt.as_mut().unwrap().as_mut_ptr())
    }

    /// Prefills a chunk of `1 <= T <= MAX_PREFILL_CHUNK` tokens across all 64 layers on GPU.
    ///
    /// - If `capture_features` is true, captures raw layer-entry `hidden` at `[6, 20, 34, 48, 62]`
    ///   into `self.captured_features_ptr()` (`[T, 25600]` on GPU).
    /// - If `sample_last_token` is `Some((params, recent_tokens, rng))`, runs a single-token LM
    ///   head on token `T - 1` and returns `Ok(Some(first_generated_token))`.
    pub fn forward_prefill_chunk(
        &mut self,
        weights: &TargetWeights,
        tokens: &[u32],
        capture_features: bool,
        sample_last_token: Option<(&ExtendedSamplingParams, &[u32], &mut PhiloxRng)>,
        stream: &HipStream,
    ) -> Result<Option<u32>, String> {
        let t = tokens.len();
        if t == 0 || t > MAX_PREFILL_CHUNK {
            return Err(format!(
                "Invalid prefill chunk length {} (must be 1..={})",
                t, MAX_PREFILL_CHUNK
            ));
        }
        if self.n_past + t > self.max_kv_slots {
            return Err(format!(
                "KV cache capacity exceeded during prefill: n_past={} + chunk={} > max={}",
                self.n_past, t, self.max_kv_slots
            ));
        }

        #[cfg(abyss_rocm)]
        {
            self.upload_embeddings_async(weights, tokens, stream)?;

            let eps = weights.spec.rms_eps;
            let raw_stream = stream.raw();
            let base_pos = self.n_past as i32;
            let t_i32 = t as i32;
            let kv_code = self.kv_code;

            for il in 0..TARGET_N_LAYERS {
                let layer = &weights.layers[il];

                if capture_features {
                    if let Some(slot) = layer.extract_slot {
                        hip_check(
                            unsafe {
                                qwen38_capture_feature(
                                    self.d_hidden.as_ptr(),
                                    self.d_features.as_mut_ptr(),
                                    t_i32,
                                    TARGET_N_EMBD as i32,
                                    5,
                                    slot as i32,
                                    raw_stream,
                                )
                            },
                            "prefill capture_feature",
                        )?;
                    }
                }

                hip_check(
                    unsafe {
                        qwen38_rmsnorm_to_q8_1(
                            self.d_hidden.as_ptr(),
                            layer.attn_norm,
                            self.d_x_q8.as_mut_void_ptr(),
                            t_i32,
                            TARGET_N_EMBD as i32,
                            eps,
                            raw_stream,
                        )
                    },
                    "prefill attn_norm",
                )?;

                match layer.kind {
                    TargetLayerKind::DeltaNet(dn) => {
                        if t <= 24 {
                            let w_ptrs = [dn.attn_qkv, dn.attn_gate, dn.ssm_alpha, dn.ssm_beta];
                            let out_ptrs = [
                                self.d_proj_a.as_mut_ptr(),
                                self.d_proj_c.as_mut_ptr(),
                                self.d_alpha_tmp.as_mut_ptr(),
                                self.d_beta_tmp.as_mut_ptr(),
                            ];
                            let n_rows = [
                                TARGET_SSM_CONV_DIM as i32,
                                TARGET_SSM_Z_DIM as i32,
                                TARGET_SSM_V_HEADS as i32,
                                TARGET_SSM_V_HEADS as i32,
                            ];
                            hip_check(
                                unsafe {
                                    qwen38_gemm_q8_multi_decode(
                                        4,
                                        w_ptrs.as_ptr(),
                                        out_ptrs.as_ptr(),
                                        n_rows.as_ptr(),
                                        self.d_x_q8.as_void_ptr(),
                                        t_i32,
                                        TARGET_N_EMBD as i32,
                                        raw_stream,
                                    )
                                },
                                "prefill small deltanet multi_decode",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    qwen38_gemm_q8_prefill(
                                        dn.attn_qkv,
                                        self.d_x_q8.as_void_ptr(),
                                        self.d_proj_a.as_mut_ptr(),
                                        t_i32,
                                        TARGET_SSM_CONV_DIM as i32,
                                        TARGET_N_EMBD as i32,
                                        0,
                                        raw_stream,
                                    )
                                },
                                "prefill attn_qkv",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen38_gemm_q8_prefill(
                                        dn.attn_gate,
                                        self.d_x_q8.as_void_ptr(),
                                        self.d_proj_c.as_mut_ptr(),
                                        t_i32,
                                        TARGET_SSM_Z_DIM as i32,
                                        TARGET_N_EMBD as i32,
                                        0,
                                        raw_stream,
                                    )
                                },
                                "prefill attn_gate",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen38_gemm_q8_prefill(
                                        dn.ssm_alpha,
                                        self.d_x_q8.as_void_ptr(),
                                        self.d_alpha_tmp.as_mut_ptr(),
                                        t_i32,
                                        TARGET_SSM_V_HEADS as i32,
                                        TARGET_N_EMBD as i32,
                                        0,
                                        raw_stream,
                                    )
                                },
                                "prefill ssm_alpha",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen38_gemm_q8_prefill(
                                        dn.ssm_beta,
                                        self.d_x_q8.as_void_ptr(),
                                        self.d_beta_tmp.as_mut_ptr(),
                                        t_i32,
                                        TARGET_SSM_V_HEADS as i32,
                                        TARGET_N_EMBD as i32,
                                        0,
                                        raw_stream,
                                    )
                                },
                                "prefill ssm_beta",
                            )?;
                        }

                        let hist_ptr = unsafe { self.conv_hist_ptr(dn.deltanet_idx) };
                        let st_ptr = unsafe { self.state_ptr(dn.deltanet_idx) };
                        hip_check(
                            unsafe {
                                qwen38_deltanet_conv1d_prefill(
                                    self.d_proj_a.as_ptr(),
                                    dn.ssm_conv1d,
                                    hist_ptr,
                                    self.d_proj_b.as_mut_ptr(),
                                    TARGET_SSM_CONV_DIM as i32,
                                    t_i32,
                                    raw_stream,
                                )
                            },
                            "prefill deltanet_conv1d",
                        )?;
                        hip_check(
                            unsafe {
                                qwen38_deltanet_prefill(
                                    self.d_proj_b.as_ptr(),
                                    self.d_proj_c.as_ptr(),
                                    self.d_alpha_tmp.as_ptr(),
                                    self.d_beta_tmp.as_ptr(),
                                    dn.ssm_dt_bias,
                                    dn.ssm_a,
                                    dn.ssm_norm,
                                    st_ptr,
                                    self.d_core_out.as_mut_ptr(),
                                    t_i32,
                                    eps,
                                    raw_stream,
                                )
                            },
                            "prefill deltanet_recurrence",
                        )?;
                        hip_check(
                            unsafe {
                                qwen38_quantize_q8_1(
                                    self.d_core_out.as_ptr(),
                                    self.d_core_q8.as_mut_void_ptr(),
                                    t_i32,
                                    TARGET_SSM_Z_DIM as i32,
                                    raw_stream,
                                )
                            },
                            "prefill ssm_out quantize",
                        )?;
                        hip_check(
                            unsafe {
                                qwen38_gemm_q8_prefill(
                                    dn.ssm_out,
                                    self.d_core_q8.as_void_ptr(),
                                    self.d_hidden.as_mut_ptr(),
                                    t_i32,
                                    TARGET_N_EMBD as i32,
                                    TARGET_SSM_Z_DIM as i32,
                                    1, // fused residual add
                                    raw_stream,
                                )
                            },
                            "prefill ssm_out",
                        )?;
                    }
                    TargetLayerKind::FullAttn(fa) => {
                        if t <= 24 {
                            let w_ptrs = [fa.attn_q, fa.attn_k, fa.attn_v];
                            let out_ptrs = [
                                self.d_proj_a.as_mut_ptr(),
                                self.d_k_tmp.as_mut_ptr(),
                                self.d_v_tmp.as_mut_ptr(),
                            ];
                            let n_rows = [
                                TARGET_ATTN_Q_FULL_DIM as i32,
                                TARGET_ATTN_KV_DIM as i32,
                                TARGET_ATTN_KV_DIM as i32,
                            ];
                            hip_check(
                                unsafe {
                                    qwen38_gemm_q8_multi_decode(
                                        3,
                                        w_ptrs.as_ptr(),
                                        out_ptrs.as_ptr(),
                                        n_rows.as_ptr(),
                                        self.d_x_q8.as_void_ptr(),
                                        t_i32,
                                        TARGET_N_EMBD as i32,
                                        raw_stream,
                                    )
                                },
                                "prefill small attn multi_decode",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    qwen38_gemm_q8_prefill(
                                        fa.attn_q,
                                        self.d_x_q8.as_void_ptr(),
                                        self.d_proj_a.as_mut_ptr(),
                                        t_i32,
                                        TARGET_ATTN_Q_FULL_DIM as i32,
                                        TARGET_N_EMBD as i32,
                                        0,
                                        raw_stream,
                                    )
                                },
                                "prefill attn_q",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen38_gemm_q8_prefill(
                                        fa.attn_k,
                                        self.d_x_q8.as_void_ptr(),
                                        self.d_k_tmp.as_mut_ptr(),
                                        t_i32,
                                        TARGET_ATTN_KV_DIM as i32,
                                        TARGET_N_EMBD as i32,
                                        0,
                                        raw_stream,
                                    )
                                },
                                "prefill attn_k",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen38_gemm_q8_prefill(
                                        fa.attn_v,
                                        self.d_x_q8.as_void_ptr(),
                                        self.d_v_tmp.as_mut_ptr(),
                                        t_i32,
                                        TARGET_ATTN_KV_DIM as i32,
                                        TARGET_N_EMBD as i32,
                                        0,
                                        raw_stream,
                                    )
                                },
                                "prefill attn_v",
                            )?;
                        }

                        let k_cache = unsafe { self.k_cache_ptr(fa.attn_idx) };
                        let v_cache = unsafe { self.v_cache_ptr(fa.attn_idx) };
                        if kv_code == QWEN38_KV_TURBO4 {
                            let tq_params = self
                                .d_tq_params
                                .as_ref()
                                .ok_or_else(|| "TurboQuant4 params not initialized".to_string())?
                                .as_ptr();
                            let q_rot_ptr = self.d_proj_b.as_mut_ptr();
                            let q_proj_ptr =
                                unsafe { q_rot_ptr.add(MAX_PREFILL_CHUNK * TARGET_ATTN_Q_DIM) };
                            hip_check(
                                unsafe {
                                    qwen38_attn_prep_prefill_turbo4(
                                        self.d_proj_a.as_ptr(),
                                        self.d_k_tmp.as_ptr(),
                                        self.d_v_tmp.as_ptr(),
                                        fa.attn_q_norm,
                                        fa.attn_k_norm,
                                        std::ptr::null(),
                                        tq_params,
                                        q_rot_ptr,
                                        q_proj_ptr,
                                        self.d_proj_c.as_mut_ptr(),
                                        k_cache,
                                        v_cache,
                                        t_i32,
                                        base_pos,
                                        eps,
                                        raw_stream,
                                    )
                                },
                                "prefill attn_prep_turbo4",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen38_flash_attn_prefill_turbo4(
                                        q_rot_ptr as *const f32,
                                        q_proj_ptr as *const f32,
                                        self.d_proj_c.as_ptr(),
                                        k_cache as *const c_void,
                                        v_cache as *const c_void,
                                        tq_params,
                                        self.d_core_out.as_mut_ptr(),
                                        t_i32,
                                        base_pos,
                                        raw_stream,
                                    )
                                },
                                "prefill flash_attn_turbo4",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    qwen38_attn_prep_prefill(
                                        self.d_proj_a.as_ptr(),
                                        self.d_k_tmp.as_ptr(),
                                        self.d_v_tmp.as_ptr(),
                                        fa.attn_q_norm,
                                        fa.attn_k_norm,
                                        std::ptr::null(),
                                        self.d_proj_b.as_mut_ptr(),
                                        self.d_proj_c.as_mut_ptr(),
                                        k_cache,
                                        v_cache,
                                        kv_code,
                                        t_i32,
                                        base_pos,
                                        eps,
                                        raw_stream,
                                    )
                                },
                                "prefill attn_prep",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen38_flash_attn_prefill(
                                        self.d_proj_b.as_ptr(),
                                        self.d_proj_c.as_ptr(),
                                        k_cache as *const c_void,
                                        v_cache as *const c_void,
                                        self.d_core_out.as_mut_ptr(),
                                        kv_code,
                                        t_i32,
                                        base_pos,
                                        raw_stream,
                                    )
                                },
                                "prefill flash_attn",
                            )?;
                        }
                        hip_check(
                            unsafe {
                                qwen38_quantize_q8_1(
                                    self.d_core_out.as_ptr(),
                                    self.d_core_q8.as_mut_void_ptr(),
                                    t_i32,
                                    TARGET_ATTN_Q_DIM as i32,
                                    raw_stream,
                                )
                            },
                            "prefill attn_out quantize",
                        )?;
                        hip_check(
                            unsafe {
                                qwen38_gemm_q8_prefill(
                                    fa.attn_output,
                                    self.d_core_q8.as_void_ptr(),
                                    self.d_hidden.as_mut_ptr(),
                                    t_i32,
                                    TARGET_N_EMBD as i32,
                                    TARGET_ATTN_Q_DIM as i32,
                                    1, // fused residual add
                                    raw_stream,
                                )
                            },
                            "prefill attn_output",
                        )?;
                    }
                }

                // ---- FFN ----
                hip_check(
                    unsafe {
                        qwen38_rmsnorm_to_q8_1(
                            self.d_hidden.as_ptr(),
                            layer.post_attn_norm,
                            self.d_x_q8.as_mut_void_ptr(),
                            t_i32,
                            TARGET_N_EMBD as i32,
                            eps,
                            raw_stream,
                        )
                    },
                    "prefill post_attn_norm",
                )?;
                if t <= 24 {
                    hip_check(
                        unsafe {
                            qwen38_ffn_gate_up_swiglu_q8_decode(
                                layer.ffn_gate,
                                layer.ffn_up,
                                self.d_x_q8.as_void_ptr(),
                                self.d_ffn_q8.as_mut_void_ptr(),
                                t_i32,
                                TARGET_N_FF as i32,
                                TARGET_N_EMBD as i32,
                                raw_stream,
                            )
                        },
                        "prefill small ffn fused",
                    )?;
                } else {
                    hip_check(
                        unsafe {
                            qwen38_gemm_q8_prefill(
                                layer.ffn_gate,
                                self.d_x_q8.as_void_ptr(),
                                self.d_proj_a.as_mut_ptr(),
                                t_i32,
                                TARGET_N_FF as i32,
                                TARGET_N_EMBD as i32,
                                0,
                                raw_stream,
                            )
                        },
                        "prefill ffn_gate",
                    )?;
                    hip_check(
                        unsafe {
                            qwen38_gemm_q8_prefill(
                                layer.ffn_up,
                                self.d_x_q8.as_void_ptr(),
                                self.d_proj_b.as_mut_ptr(),
                                t_i32,
                                TARGET_N_FF as i32,
                                TARGET_N_EMBD as i32,
                                0,
                                raw_stream,
                            )
                        },
                        "prefill ffn_up",
                    )?;
                    hip_check(
                        unsafe {
                            qwen38_swiglu_to_q8_1_prefill(
                                self.d_proj_a.as_ptr(),
                                self.d_proj_b.as_ptr(),
                                self.d_ffn_q8.as_mut_void_ptr(),
                                t_i32,
                                TARGET_N_FF as i32,
                                raw_stream,
                            )
                        },
                        "prefill swiglu_to_q8_1",
                    )?;
                }
                hip_check(
                    unsafe {
                        qwen38_gemm_q8_prefill(
                            layer.ffn_down,
                            self.d_ffn_q8.as_void_ptr(),
                            self.d_hidden.as_mut_ptr(),
                            t_i32,
                            TARGET_N_EMBD as i32,
                            TARGET_N_FF as i32,
                            1, // fused residual add
                            raw_stream,
                        )
                    },
                    "prefill ffn_down",
                )?;
            }

            self.n_past += t;
            self.rope_pos += t_i32;

            if let Some((sampling, recent_tokens, rng)) = sample_last_token {
                let last_hidden = unsafe { self.d_hidden.as_ptr().add((t - 1) * TARGET_N_EMBD) };
                hip_check(
                    unsafe {
                        qwen38_rmsnorm_to_q8_1(
                            last_hidden,
                            weights.output_norm,
                            self.d_x_q8.as_mut_void_ptr(),
                            1,
                            TARGET_N_EMBD as i32,
                            eps,
                            raw_stream,
                        )
                    },
                    "prefill final output_norm",
                )?;
                if sampling.is_fast_gpu_greedy() {
                    hip_check(
                        unsafe {
                            qwen38_lm_head_argmax_q8(
                                weights.output_weight,
                                self.d_x_q8.as_void_ptr(),
                                self.d_argmax_ids.as_mut_ptr(),
                                std::ptr::null_mut(),
                                self.d_lm_head_ws.as_mut_void_ptr(),
                                1,
                                TARGET_N_VOCAB as i32,
                                TARGET_N_EMBD as i32,
                                raw_stream,
                            )
                        },
                        "prefill lm_head_argmax",
                    )?;
                    self.d_argmax_ids
                        .copy_to_host_async(&mut self.pinned_argmax_ids.as_mut_slice()[..1], stream)?;
                    stream.sync()?;
                    Ok(Some(self.pinned_argmax_ids.as_slice()[0]))
                } else {
                    let logits_ptr = self.ensure_logits_buf()?;
                    hip_check(
                        unsafe {
                            qwen38_lm_head_argmax_q8(
                                weights.output_weight,
                                self.d_x_q8.as_void_ptr(),
                                self.d_argmax_ids.as_mut_ptr(),
                                logits_ptr,
                                self.d_lm_head_ws.as_mut_void_ptr(),
                                1,
                                TARGET_N_VOCAB as i32,
                                TARGET_N_EMBD as i32,
                                raw_stream,
                            )
                        },
                        "prefill lm_head_logits",
                    )?;
                    let mut host_logits = vec![0.0f32; TARGET_N_VOCAB];
                    self.d_logits_opt
                        .as_ref()
                        .unwrap()
                        .copy_to_host_async(&mut host_logits, stream)?;
                    stream.sync()?;
                    let dist = TopPDistribution::from_logits_ext_mut(
                        &mut host_logits,
                        sampling,
                        recent_tokens,
                    );
                    let tok = if sampling.is_greedy() {
                        dist.argmax_token
                    } else {
                        dist.sample(rng)
                    };
                    Ok(Some(tok))
                }
            } else {
                Ok(None)
            }
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, capture_features, sample_last_token, stream);
            Err("ROCm support not compiled in".to_string())
        }
    }

    /// Runs target decode verification on a speculative tree (`1 <= M <= 32`) — also used with
    /// `M = 1` for serial (`bench_no_draft`) decoding so serial and speculative execute the
    /// exact same decode kernels for 100% lossless self-speculative parity.
    pub fn forward_decode_verify(
        &mut self,
        weights: &TargetWeights,
        tree: &DraftTree,
        capture_features: bool,
        greedy: bool,
        stream: &HipStream,
    ) -> Result<VerifyOutput, String> {
        let m = tree.len;
        if m == 0 || m > QWEN38_MAX_TREE_NODES {
            return Err(format!(
                "Invalid decode tree size {} (must be 1..={})",
                m, QWEN38_MAX_TREE_NODES
            ));
        }
        if self.n_past + m > self.max_kv_slots {
            return Err(format!(
                "KV cache capacity exceeded during decode: n_past={} + M={} > max={}",
                self.n_past, m, self.max_kv_slots
            ));
        }

        #[cfg(abyss_rocm)]
        {
            self.upload_embeddings_async(weights, &tree.tokens[..m], stream)?;
            self.pinned_parents.as_mut_slice()[..m].copy_from_slice(&tree.parents[..m]);
            self.pinned_tree_mask.as_mut_slice()[..m].copy_from_slice(&tree.ancestor_masks[..m]);
            {
                let pos_slice = self.pinned_pos_4d.as_mut_slice();
                let base_rope = self.rope_pos;
                for i in 0..m {
                    let p = base_rope + tree.depths[i];
                    pos_slice[i * 4] = p;
                    pos_slice[i * 4 + 1] = p;
                    pos_slice[i * 4 + 2] = p;
                    pos_slice[i * 4 + 3] = 0;
                }
            }

            self.d_parents
                .copy_from_host_async(&self.pinned_parents.as_slice()[..m], stream)?;
            self.d_tree_mask
                .copy_from_host_async(&self.pinned_tree_mask.as_slice()[..m], stream)?;
            self.d_pos_4d
                .copy_from_host_async(&self.pinned_pos_4d.as_slice()[..m * 4], stream)?;

            let eps = weights.spec.rms_eps;
            let raw_stream = stream.raw();
            let base_pos = self.n_past as i32;
            let m_i32 = m as i32;
            let kv_code = self.kv_code;
            let tree_attn_ws_bytes = self.d_tree_attn_ws.byte_len();

            for il in 0..TARGET_N_LAYERS {
                let layer = &weights.layers[il];

                if capture_features {
                    if let Some(slot) = layer.extract_slot {
                        hip_check(
                            unsafe {
                                qwen38_capture_feature(
                                    self.d_hidden.as_ptr(),
                                    self.d_features.as_mut_ptr(),
                                    m_i32,
                                    TARGET_N_EMBD as i32,
                                    5,
                                    slot as i32,
                                    raw_stream,
                                )
                            },
                            "decode capture_feature",
                        )?;
                    }
                }

                hip_check(
                    unsafe {
                        qwen38_rmsnorm_to_q8_1(
                            self.d_hidden.as_ptr(),
                            layer.attn_norm,
                            self.d_x_q8.as_mut_void_ptr(),
                            m_i32,
                            TARGET_N_EMBD as i32,
                            eps,
                            raw_stream,
                        )
                    },
                    "decode attn_norm",
                )?;

                match layer.kind {
                    TargetLayerKind::DeltaNet(dn) => {
                        let qkv_dst = unsafe {
                            self.d_verify_qkv_all
                                .as_mut_ptr()
                                .add(dn.deltanet_idx * QKV_LAYER_STRIDE)
                        };
                        let conv_dst = unsafe {
                            self.d_verify_conv_all
                                .as_mut_ptr()
                                .add(dn.deltanet_idx * QKV_LAYER_STRIDE)
                        };
                        let alpha_dst = unsafe {
                            self.d_verify_alpha_all
                                .as_mut_ptr()
                                .add(dn.deltanet_idx * AB_LAYER_STRIDE)
                        };
                        let beta_dst = unsafe {
                            self.d_verify_beta_all
                                .as_mut_ptr()
                                .add(dn.deltanet_idx * AB_LAYER_STRIDE)
                        };

                        let w_ptrs = [dn.attn_qkv, dn.attn_gate, dn.ssm_alpha, dn.ssm_beta];
                        let out_ptrs = [qkv_dst, self.d_proj_c.as_mut_ptr(), alpha_dst, beta_dst];
                        let n_rows = [
                            TARGET_SSM_CONV_DIM as i32,
                            TARGET_SSM_Z_DIM as i32,
                            TARGET_SSM_V_HEADS as i32,
                            TARGET_SSM_V_HEADS as i32,
                        ];
                        hip_check(
                            unsafe {
                                qwen38_gemm_q8_multi_decode(
                                    4,
                                    w_ptrs.as_ptr(),
                                    out_ptrs.as_ptr(),
                                    n_rows.as_ptr(),
                                    self.d_x_q8.as_void_ptr(),
                                    m_i32,
                                    TARGET_N_EMBD as i32,
                                    raw_stream,
                                )
                            },
                            "decode deltanet multi_decode",
                        )?;

                        let hist_ptr = unsafe { self.conv_hist_ptr(dn.deltanet_idx) } as *const f32;
                        let st_ptr = unsafe { self.state_ptr(dn.deltanet_idx) } as *const f32;

                        hip_check(
                            unsafe {
                                qwen38_deltanet_conv1d_tree(
                                    qkv_dst as *const f32,
                                    dn.ssm_conv1d,
                                    hist_ptr,
                                    self.d_parents.as_ptr(),
                                    conv_dst,
                                    TARGET_SSM_CONV_DIM as i32,
                                    m_i32,
                                    raw_stream,
                                )
                            },
                            "decode deltanet_conv1d_tree",
                        )?;
                        hip_check(
                            unsafe {
                                qwen38_deltanet_tree_verify(
                                    conv_dst as *const f32,
                                    self.d_proj_c.as_ptr(),
                                    alpha_dst as *const f32,
                                    beta_dst as *const f32,
                                    dn.ssm_dt_bias,
                                    dn.ssm_a,
                                    dn.ssm_norm,
                                    st_ptr,
                                    self.d_parents.as_ptr(),
                                    self.d_core_out.as_mut_ptr(),
                                    m_i32,
                                    eps,
                                    raw_stream,
                                )
                            },
                            "decode deltanet_tree_verify",
                        )?;
                        hip_check(
                            unsafe {
                                qwen38_quantize_q8_1(
                                    self.d_core_out.as_ptr(),
                                    self.d_core_q8.as_mut_void_ptr(),
                                    m_i32,
                                    TARGET_SSM_Z_DIM as i32,
                                    raw_stream,
                                )
                            },
                            "decode ssm_out quantize",
                        )?;
                        hip_check(
                            unsafe {
                                qwen38_gemm_q8_decode(
                                    dn.ssm_out,
                                    self.d_core_q8.as_void_ptr(),
                                    self.d_hidden.as_mut_ptr(),
                                    m_i32,
                                    TARGET_N_EMBD as i32,
                                    TARGET_SSM_Z_DIM as i32,
                                    1, // fused residual add
                                    raw_stream,
                                )
                            },
                            "decode ssm_out",
                        )?;
                    }
                    TargetLayerKind::FullAttn(fa) => {
                        let w_ptrs = [fa.attn_q, fa.attn_k, fa.attn_v];
                        let out_ptrs = [
                            self.d_proj_a.as_mut_ptr(),
                            self.d_k_tmp.as_mut_ptr(),
                            self.d_v_tmp.as_mut_ptr(),
                        ];
                        let n_rows = [
                            TARGET_ATTN_Q_FULL_DIM as i32,
                            TARGET_ATTN_KV_DIM as i32,
                            TARGET_ATTN_KV_DIM as i32,
                        ];
                        hip_check(
                            unsafe {
                                qwen38_gemm_q8_multi_decode(
                                    3,
                                    w_ptrs.as_ptr(),
                                    out_ptrs.as_ptr(),
                                    n_rows.as_ptr(),
                                    self.d_x_q8.as_void_ptr(),
                                    m_i32,
                                    TARGET_N_EMBD as i32,
                                    raw_stream,
                                )
                            },
                            "decode attn multi_decode",
                        )?;

                        let k_cache = unsafe { self.k_cache_ptr(fa.attn_idx) };
                        let v_cache = unsafe { self.v_cache_ptr(fa.attn_idx) };
                        if kv_code == QWEN38_KV_TURBO4 {
                            let tq_params = self
                                .d_tq_params
                                .as_ref()
                                .ok_or_else(|| "TurboQuant4 params not initialized".to_string())?
                                .as_ptr();
                            let q_rot_ptr = self.d_proj_b.as_mut_ptr();
                            let q_proj_ptr =
                                unsafe { q_rot_ptr.add(MAX_PREFILL_CHUNK * TARGET_ATTN_Q_DIM) };
                            hip_check(
                                unsafe {
                                    qwen38_attn_prep_tree_turbo4(
                                        self.d_proj_a.as_ptr(),
                                        self.d_k_tmp.as_ptr(),
                                        self.d_v_tmp.as_ptr(),
                                        fa.attn_q_norm,
                                        fa.attn_k_norm,
                                        self.d_pos_4d.as_ptr(),
                                        tq_params,
                                        q_rot_ptr,
                                        q_proj_ptr,
                                        self.d_proj_c.as_mut_ptr(),
                                        k_cache,
                                        v_cache,
                                        m_i32,
                                        base_pos,
                                        eps,
                                        raw_stream,
                                    )
                                },
                                "decode attn_prep_tree_turbo4",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen38_flash_tree_attn_decode_turbo4(
                                        q_rot_ptr as *const f32,
                                        q_proj_ptr as *const f32,
                                        self.d_proj_c.as_ptr(),
                                        k_cache as *const c_void,
                                        v_cache as *const c_void,
                                        self.d_tree_mask.as_ptr(),
                                        tq_params,
                                        self.d_core_out.as_mut_ptr(),
                                        self.d_tree_attn_ws.as_mut_void_ptr(),
                                        tree_attn_ws_bytes,
                                        m_i32,
                                        base_pos,
                                        raw_stream,
                                    )
                                },
                                "decode flash_tree_attn_turbo4",
                            )?;
                        } else {
                            hip_check(
                                unsafe {
                                    qwen38_attn_prep_tree(
                                        self.d_proj_a.as_ptr(),
                                        self.d_k_tmp.as_ptr(),
                                        self.d_v_tmp.as_ptr(),
                                        fa.attn_q_norm,
                                        fa.attn_k_norm,
                                        self.d_pos_4d.as_ptr(),
                                        self.d_proj_b.as_mut_ptr(),
                                        self.d_proj_c.as_mut_ptr(),
                                        k_cache,
                                        v_cache,
                                        kv_code,
                                        m_i32,
                                        base_pos,
                                        eps,
                                        raw_stream,
                                    )
                                },
                                "decode attn_prep_tree",
                            )?;
                            hip_check(
                                unsafe {
                                    qwen38_flash_tree_attn_decode(
                                        self.d_proj_b.as_ptr(),
                                        self.d_proj_c.as_ptr(),
                                        k_cache as *const c_void,
                                        v_cache as *const c_void,
                                        self.d_tree_mask.as_ptr(),
                                        self.d_core_out.as_mut_ptr(),
                                        self.d_tree_attn_ws.as_mut_void_ptr(),
                                        tree_attn_ws_bytes,
                                        kv_code,
                                        m_i32,
                                        base_pos,
                                        raw_stream,
                                    )
                                },
                                "decode flash_tree_attn",
                            )?;
                        }
                        hip_check(
                            unsafe {
                                qwen38_quantize_q8_1(
                                    self.d_core_out.as_ptr(),
                                    self.d_core_q8.as_mut_void_ptr(),
                                    m_i32,
                                    TARGET_ATTN_Q_DIM as i32,
                                    raw_stream,
                                )
                            },
                            "decode attn_out quantize",
                        )?;
                        hip_check(
                            unsafe {
                                qwen38_gemm_q8_decode(
                                    fa.attn_output,
                                    self.d_core_q8.as_void_ptr(),
                                    self.d_hidden.as_mut_ptr(),
                                    m_i32,
                                    TARGET_N_EMBD as i32,
                                    TARGET_ATTN_Q_DIM as i32,
                                    1, // fused residual add
                                    raw_stream,
                                )
                            },
                            "decode attn_output",
                        )?;
                    }
                }

                // ---- Fused FFN ----
                hip_check(
                    unsafe {
                        qwen38_rmsnorm_to_q8_1(
                            self.d_hidden.as_ptr(),
                            layer.post_attn_norm,
                            self.d_x_q8.as_mut_void_ptr(),
                            m_i32,
                            TARGET_N_EMBD as i32,
                            eps,
                            raw_stream,
                        )
                    },
                    "decode post_attn_norm",
                )?;
                if m <= 24 {
                    hip_check(
                        unsafe {
                            qwen38_ffn_gate_up_swiglu_q8_decode(
                                layer.ffn_gate,
                                layer.ffn_up,
                                self.d_x_q8.as_void_ptr(),
                                self.d_ffn_q8.as_mut_void_ptr(),
                                m_i32,
                                TARGET_N_FF as i32,
                                TARGET_N_EMBD as i32,
                                raw_stream,
                            )
                        },
                        "decode ffn_gate_up_swiglu",
                    )?;
                } else {
                    hip_check(
                        unsafe {
                            qwen38_gemm_q8_prefill(
                                layer.ffn_gate,
                                self.d_x_q8.as_void_ptr(),
                                self.d_proj_a.as_mut_ptr(),
                                m_i32,
                                TARGET_N_FF as i32,
                                TARGET_N_EMBD as i32,
                                0,
                                raw_stream,
                            )
                        },
                        "decode wide ffn_gate",
                    )?;
                    hip_check(
                        unsafe {
                            qwen38_gemm_q8_prefill(
                                layer.ffn_up,
                                self.d_x_q8.as_void_ptr(),
                                self.d_proj_b.as_mut_ptr(),
                                m_i32,
                                TARGET_N_FF as i32,
                                TARGET_N_EMBD as i32,
                                0,
                                raw_stream,
                            )
                        },
                        "decode wide ffn_up",
                    )?;
                    hip_check(
                        unsafe {
                            qwen38_swiglu_to_q8_1_prefill(
                                self.d_proj_a.as_ptr(),
                                self.d_proj_b.as_ptr(),
                                self.d_ffn_q8.as_mut_void_ptr(),
                                m_i32,
                                TARGET_N_FF as i32,
                                raw_stream,
                            )
                        },
                        "decode wide swiglu",
                    )?;
                }
                hip_check(
                    unsafe {
                        qwen38_gemm_q8_decode(
                            layer.ffn_down,
                            self.d_ffn_q8.as_void_ptr(),
                            self.d_hidden.as_mut_ptr(),
                            m_i32,
                            TARGET_N_EMBD as i32,
                            TARGET_N_FF as i32,
                            1, // fused residual add
                            raw_stream,
                        )
                    },
                    "decode ffn_down",
                )?;
            }

            // ---- Final RMSNorm + LM Head ----
            hip_check(
                unsafe {
                    qwen38_rmsnorm_to_q8_1(
                        self.d_hidden.as_ptr(),
                        weights.output_norm,
                        self.d_x_q8.as_mut_void_ptr(),
                        m_i32,
                        TARGET_N_EMBD as i32,
                        eps,
                        raw_stream,
                    )
                },
                "decode output_norm",
            )?;

            if greedy {
                hip_check(
                    unsafe {
                        qwen38_lm_head_argmax_q8(
                            weights.output_weight,
                            self.d_x_q8.as_void_ptr(),
                            self.d_argmax_ids.as_mut_ptr(),
                            std::ptr::null_mut(),
                            self.d_lm_head_ws.as_mut_void_ptr(),
                            m_i32,
                            TARGET_N_VOCAB as i32,
                            TARGET_N_EMBD as i32,
                            raw_stream,
                        )
                    },
                    "decode lm_head_argmax",
                )?;
                self.d_argmax_ids
                    .copy_to_host_async(&mut self.pinned_argmax_ids.as_mut_slice()[..m], stream)?;
                stream.sync()?;
                Ok(VerifyOutput::GreedyArgmax(
                    self.pinned_argmax_ids.as_slice()[..m].to_vec(),
                ))
            } else {
                let logits_ptr = self.ensure_logits_buf()?;
                hip_check(
                    unsafe {
                        qwen38_lm_head_argmax_q8(
                            weights.output_weight,
                            self.d_x_q8.as_void_ptr(),
                            self.d_argmax_ids.as_mut_ptr(),
                            logits_ptr,
                            self.d_lm_head_ws.as_mut_void_ptr(),
                            m_i32,
                            TARGET_N_VOCAB as i32,
                            TARGET_N_EMBD as i32,
                            raw_stream,
                        )
                    },
                    "decode lm_head_logits",
                )?;
                let mut host_logits = vec![0.0f32; m * TARGET_N_VOCAB];
                self.d_logits_opt
                    .as_ref()
                    .unwrap()
                    .copy_to_host_async(&mut host_logits, stream)?;
                stream.sync()?;
                Ok(VerifyOutput::FullLogits(host_logits))
            }
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, capture_features, greedy, stream);
            Err("ROCm support not compiled in".to_string())
        }
    }

    /// Commits the accepted tree chain (`accepted_nodes[0..L]`, starting with root `0`)
    /// using ONLY 3 batched GPU launches (+ 1 feature compaction launch if `compact_features`).
    /// Zero host syncs required — subsequent draft injection executes seamlessly on the same stream.
    pub fn commit_accepted_tree(
        &mut self,
        weights: &TargetWeights,
        accepted_nodes: &[i32],
        compact_features: bool,
        stream: &HipStream,
    ) -> Result<(), String> {
        let l = accepted_nodes.len();
        if l == 0 || l > QWEN38_MAX_TREE_NODES {
            return Err(format!("Invalid accepted chain length {}", l));
        }
        #[cfg(abyss_rocm)]
        {
            if self.accepted_pending {
                self.ev_accepted_h2d.sync()?;
                self.accepted_pending = false;
            }
            self.pinned_accepted.as_mut_slice()[..l].copy_from_slice(accepted_nodes);
            self.d_accepted_nodes
                .copy_from_host_async(&self.pinned_accepted.as_slice()[..l], stream)?;
            self.ev_accepted_h2d.record(stream)?;
            self.accepted_pending = true;

            let raw_stream = stream.raw();
            let l_i32 = l as i32;
            let eps = weights.spec.rms_eps;
            let base_pos = self.n_past as i32;

            // 1. Batched Conv1D commit across all 48 DeltaNet layers (1 launch)
            hip_check(
                unsafe {
                    qwen38_deltanet_conv1d_commit_batched(
                        self.d_deltanet_conv_hist.as_mut_ptr(),
                        self.d_verify_qkv_all.as_ptr(),
                        self.d_accepted_nodes.as_ptr(),
                        TARGET_N_DELTANET_LAYERS as i32,
                        TARGET_SSM_CONV_DIM as i32,
                        HIST_LAYER_STRIDE,
                        QKV_LAYER_STRIDE,
                        l_i32,
                        raw_stream,
                    )
                },
                "commit deltanet_conv1d_batched",
            )?;

            // 2. Batched DeltaNet state replay commit across all 48 layers (1 launch)
            hip_check(
                unsafe {
                    qwen38_deltanet_tree_commit_batched(
                        self.d_verify_conv_all.as_ptr(),
                        self.d_verify_alpha_all.as_ptr(),
                        self.d_verify_beta_all.as_ptr(),
                        self.d_ssm_dt_ptrs.as_ptr(),
                        self.d_ssm_a_ptrs.as_ptr(),
                        self.d_deltanet_states.as_mut_ptr(),
                        self.d_accepted_nodes.as_ptr(),
                        TARGET_N_DELTANET_LAYERS as i32,
                        QKV_LAYER_STRIDE,
                        AB_LAYER_STRIDE,
                        STATE_LAYER_STRIDE,
                        l_i32,
                        eps,
                        raw_stream,
                    )
                },
                "commit deltanet_tree_batched",
            )?;

            // 3. Batched KV compaction across all 16 full-attention layers (1 launch)
            if self.kv_code == QWEN38_KV_TURBO4 {
                hip_check(
                    unsafe {
                        qwen38_kv_tree_commit_batched_turbo4(
                            self.d_k_cache_all.as_mut_void_ptr(),
                            self.d_v_cache_all.as_mut_void_ptr(),
                            self.d_accepted_nodes.as_ptr(),
                            TARGET_N_FULL_ATTN_LAYERS as i32,
                            self.kv_layer_stride_bytes,
                            base_pos,
                            l_i32,
                            raw_stream,
                        )
                    },
                    "commit kv_tree_batched_turbo4",
                )?;
            } else {
                hip_check(
                    unsafe {
                        qwen38_kv_tree_commit_batched(
                            self.d_k_cache_all.as_mut_void_ptr(),
                            self.d_v_cache_all.as_mut_void_ptr(),
                            self.d_accepted_nodes.as_ptr(),
                            TARGET_N_FULL_ATTN_LAYERS as i32,
                            self.kv_code,
                            self.kv_layer_stride_bytes,
                            base_pos,
                            l_i32,
                            raw_stream,
                        )
                    },
                    "commit kv_tree_batched",
                )?;
            }

            // 4. Compact accepted features on GPU for DFlash2 injection (1 launch, 0 D2H)
            if compact_features {
                hip_check(
                    unsafe {
                        qwen38_compact_features(
                            self.d_features.as_ptr(),
                            self.d_accepted_nodes.as_ptr(),
                            self.d_inject_features.as_mut_ptr(),
                            l_i32,
                            DRAFT_FC_IN_DIM as i32,
                            raw_stream,
                        )
                    },
                    "commit compact_features",
                )?;
            }

            self.n_past += l;
            self.rope_pos += l_i32;
            Ok(())
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (weights, compact_features, stream);
            Err("ROCm support not compiled in".to_string())
        }
    }

    pub fn verify_output(
        tree: &DraftTree,
        output: VerifyOutput,
        params: &ExtendedSamplingParams,
        recent_tokens: &[u32],
        rng: &mut PhiloxRng,
    ) -> TreeVerificationResult {
        match output {
            VerifyOutput::GreedyArgmax(argmax_ids) => verify_tree_greedy_ids(tree, &argmax_ids),
            VerifyOutput::FullLogits(mut logits) => verify_speculative_tree_rejection_ext(
                &tree.nodes,
                &mut logits,
                TARGET_N_VOCAB,
                params,
                recent_tokens,
                rng,
            ),
        }
    }
}

impl Drop for TargetGpuExecutor {
    fn drop(&mut self) {
        for slot in 0..2 {
            if self.embd_slot_pending[slot] {
                let _ = self.ev_embd_h2d[slot].sync();
            }
        }
        if self.accepted_pending {
            let _ = self.ev_accepted_h2d.sync();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen38_engine::drafter::{build_calibrated_best_first_tree, N_DRAFT_POS, TOP_K};

    #[test]
    fn test_greedy_tree_verification_matches_rejection_verifier() {
        let mut top16_ids = vec![0u32; N_DRAFT_POS * TOP_K];
        let mut transitions = vec![-10.0f32; N_DRAFT_POS * TOP_K * TOP_K];
        for d in 0..N_DRAFT_POS {
            for r in 0..TOP_K {
                top16_ids[d * TOP_K + r] = ((d + 1) * 10 + r) as u32;
            }
            for u in 0..TOP_K {
                let base = d * TOP_K * TOP_K + u * TOP_K;
                transitions[base + 0] = 6.0;
                transitions[base + 1] = 5.0;
            }
        }
        let tree = build_calibrated_best_first_tree(1, &top16_ids, &transitions, 12, 1.65);

        // Pick a valid branch down depth 3, then diverge at depth 3
        let c1 = tree.nodes[0].children[0];
        let c2 = tree.nodes[c1].children[0];
        let c3 = tree.nodes[c2].children[0];
        let mut argmax = vec![999u32; tree.len];
        argmax[0] = tree.nodes[c1].token_id;
        argmax[c1] = tree.nodes[c2].token_id;
        argmax[c2] = tree.nodes[c3].token_id;
        argmax[c3] = 7777;

        let res = verify_tree_greedy_ids(&tree, &argmax);
        assert_eq!(res.accepted_drafts.len(), 3);
        assert_eq!(res.accepted_drafts[0], (tree.nodes[c1].token_id, c1));
        assert_eq!(res.accepted_drafts[1], (tree.nodes[c2].token_id, c2));
        assert_eq!(res.accepted_drafts[2], (tree.nodes[c3].token_id, c3));
        assert_eq!(res.bonus_token, 7777);
        assert_eq!(res.terminal_node_idx, c3);
    }
}
