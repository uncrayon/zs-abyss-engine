//! 100% GPU-resident DFlash2 drafter + calibrated best-first tree builder (`u32` ancestor mask,
//! supporting up to 32 speculative tree nodes with zero mid-draft CPU syncs).

#![allow(dead_code, unused_imports)]

use crate::qwen38_engine::ffi::{
    hip_check, q8_1_bytes, DeviceBuf, HipStream, PinnedBuf, QWEN38_DFLASH_SWA_WINDOW,
    QWEN38_MAX_TREE_NODES,
};
use crate::qwen38_engine::residency::{
    DraftWeights, TargetWeights, DRAFT_BLOCK_SIZE, DRAFT_CONV_PROJ_DIM, DRAFT_FC_IN_DIM,
    DRAFT_HEAD_DIM, DRAFT_KV_DIM, DRAFT_N_EMBD, DRAFT_N_FF, DRAFT_N_HEAD, DRAFT_N_LAYERS,
    DRAFT_Q_DIM, DRAFT_SELECTOR_RANK, DRAFT_SELECTOR_TOP_K, DRAFT_SWA_WINDOW, TARGET_N_EMBD,
    TARGET_N_VOCAB,
};
use crate::sampler::DraftTreeNode;
use crate::tokenizer::TOKEN_DFLASH_MASK;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ffi::c_void;

#[cfg(abyss_rocm)]
use crate::qwen38_engine::ffi::{
    qwen38_dflash_conv2, qwen38_dflash_qk_rope_and_cache, qwen38_dflash_selector_transitions,
    qwen38_dflash_swa_attn, qwen38_dflash_swa_workspace_bytes, qwen38_draft_lm_head_top16_q8,
    qwen38_draft_lm_head_top16_workspace_bytes, qwen38_ffn_gate_up_swiglu_q8_decode,
    qwen38_gemm_q8_decode, qwen38_gemm_q8_multi_decode, qwen38_gemm_q8_prefill,
    qwen38_quantize_q8_1, qwen38_rmsnorm_f32, qwen38_rmsnorm_to_q8_1,
};

pub const MAX_INJECT_CHUNK: usize = 1024;
pub const N_DRAFT_POS: usize = DRAFT_BLOCK_SIZE - 1; // 7
pub const TOP_K: usize = DRAFT_SELECTOR_TOP_K; // 16

/// Default calibrated best-first tree temperature (`T_cal`):
/// - `1.0` for `budget <= 8`
/// - `1.65` for `budget >= 12` (and `9..=11`)
/// Overridable via `--tree-temp` or `ABYSS_TREE_TEMP`.
#[inline]
pub fn resolve_tree_temp(tree_budget: usize, explicit_temp: Option<f32>) -> f32 {
    if let Some(t) = explicit_temp {
        if t.is_finite() && t > 0.0 {
            return t;
        }
    }
    if let Ok(env_val) = std::env::var("ABYSS_TREE_TEMP") {
        if let Ok(t) = env_val.trim().parse::<f32>() {
            if t.is_finite() && t > 0.0 {
                return t;
            }
        }
    }
    if tree_budget <= 8 {
        1.0
    } else {
        1.65
    }
}

/// Compact speculative tree representation ready for zero-allocation GPU verification.
#[derive(Debug, Clone)]
pub struct DraftTree {
    pub nodes: Vec<DraftTreeNode>,
    pub tokens: [u32; QWEN38_MAX_TREE_NODES],
    pub parents: [i32; QWEN38_MAX_TREE_NODES],
    pub depths: [i32; QWEN38_MAX_TREE_NODES],
    pub ancestor_masks: [u32; QWEN38_MAX_TREE_NODES],
    pub len: usize,
    pub max_depth: usize,
}

impl DraftTree {
    /// Trivial single-node tree (`M = 1`) for serial (`bench_no_draft`) decoding.
    pub fn single_anchor(anchor_token: u32) -> Self {
        let mut tokens = [0u32; QWEN38_MAX_TREE_NODES];
        let mut parents = [-1i32; QWEN38_MAX_TREE_NODES];
        let mut depths = [0i32; QWEN38_MAX_TREE_NODES];
        let mut ancestor_masks = [0u32; QWEN38_MAX_TREE_NODES];
        tokens[0] = anchor_token;
        parents[0] = -1;
        depths[0] = 0;
        ancestor_masks[0] = 1u32;
        Self {
            nodes: vec![DraftTreeNode {
                node_idx: 0,
                parent_idx: None,
                token_id: anchor_token,
                depth: 0,
                draft_prob: 1.0,
                sibling_dist: Vec::new(),
                children: Vec::new(),
            }],
            tokens,
            parents,
            depths,
            ancestor_masks,
            len: 1,
            max_depth: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HeapEdge {
    path_log_prob: f64,
    conditional_prob: f32,
    parent: usize,
    depth: usize,
    rank: usize,
    token: u32,
}

impl Ord for HeapEdge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.path_log_prob
            .total_cmp(&other.path_log_prob)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.token.cmp(&self.token))
            .then_with(|| other.parent.cmp(&self.parent))
            .then_with(|| other.rank.cmp(&self.rank))
    }
}

impl PartialOrd for HeapEdge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for HeapEdge {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapEdge {}

/// Exact calibrated best-first tree builder using `log_softmax(transitions / T_cal)`.
///
/// - `top16_ids`: `[7 * 16]` flat slice for draft positions `pos = 1..=7` (`depth_idx = 0..7`).
/// - `transitions`: `[7 * 16 * 16]` flat slice `[depth_idx][pred_rank][succ_rank]`.
/// - Produces a topologically ordered tree (`parent < child`) of up to `tree_budget` (`<= 32`)
///   nodes with exact `u32` ancestor masks.
pub fn build_calibrated_best_first_tree(
    anchor_token: u32,
    top16_ids: &[u32],
    transitions: &[f32],
    tree_budget: usize,
    tree_temp: f32,
) -> DraftTree {
    debug_assert_eq!(top16_ids.len(), N_DRAFT_POS * TOP_K);
    debug_assert_eq!(transitions.len(), N_DRAFT_POS * TOP_K * TOP_K);

    let budget = tree_budget.clamp(1, QWEN38_MAX_TREE_NODES);
    if budget == 1 {
        return DraftTree::single_anchor(anchor_token);
    }

    let inv_t = 1.0f64 / (tree_temp.max(1e-4) as f64);
    let mut frontier: BinaryHeap<HeapEdge> = BinaryHeap::with_capacity(budget * TOP_K);
    let mut siblings: Vec<Vec<(u32, f32)>> = Vec::with_capacity(budget);
    let mut nodes: Vec<DraftTreeNode> = Vec::with_capacity(budget);

    let mut tokens = [0u32; QWEN38_MAX_TREE_NODES];
    let mut parents = [-1i32; QWEN38_MAX_TREE_NODES];
    let mut depths = [0i32; QWEN38_MAX_TREE_NODES];
    let mut ancestor_masks = [0u32; QWEN38_MAX_TREE_NODES];

    // Node 0: root anchor token
    nodes.push(DraftTreeNode {
        node_idx: 0,
        parent_idx: None,
        token_id: anchor_token,
        depth: 0,
        draft_prob: 1.0,
        sibling_dist: Vec::new(),
        children: Vec::new(),
    });
    tokens[0] = anchor_token;
    parents[0] = -1;
    depths[0] = 0;
    ancestor_masks[0] = 1u32;

    siblings.push(expand_calibrated_frontier(
        top16_ids,
        transitions,
        inv_t,
        &mut frontier,
        0,
        1,
        0,
        0.0,
    ));

    let mut max_depth = 0usize;
    while nodes.len() < budget {
        let Some(edge) = frontier.pop() else {
            break;
        };
        // Defensive guard against duplicate child token under same parent
        if nodes[edge.parent]
            .children
            .iter()
            .any(|&c| nodes[c].token_id == edge.token)
        {
            continue;
        }
        let idx = nodes.len();
        nodes[edge.parent].children.push(idx);
        nodes.push(DraftTreeNode {
            node_idx: idx,
            parent_idx: Some(edge.parent),
            token_id: edge.token,
            depth: edge.depth,
            draft_prob: edge.conditional_prob,
            sibling_dist: siblings[edge.parent].clone(),
            children: Vec::new(),
        });
        tokens[idx] = edge.token;
        parents[idx] = edge.parent as i32;
        depths[idx] = edge.depth as i32;
        ancestor_masks[idx] = ancestor_masks[edge.parent] | (1u32 << idx);
        if edge.depth > max_depth {
            max_depth = edge.depth;
        }

        if nodes.len() < budget && edge.depth < N_DRAFT_POS {
            siblings.push(expand_calibrated_frontier(
                top16_ids,
                transitions,
                inv_t,
                &mut frontier,
                idx,
                edge.depth + 1,
                edge.rank,
                edge.path_log_prob,
            ));
        } else {
            siblings.push(Vec::new());
        }
    }

    let len = nodes.len();
    DraftTree {
        nodes,
        tokens,
        parents,
        depths,
        ancestor_masks,
        len,
        max_depth,
    }
}

fn expand_calibrated_frontier(
    top16_ids: &[u32],
    transitions: &[f32],
    inv_t: f64,
    frontier: &mut BinaryHeap<HeapEdge>,
    parent: usize,
    depth: usize,
    pred_rank: usize,
    parent_log_prob: f64,
) -> Vec<(u32, f32)> {
    debug_assert!((1..=N_DRAFT_POS).contains(&depth));
    let depth_idx = depth - 1;
    let id_row = &top16_ids[depth_idx * TOP_K..(depth_idx + 1) * TOP_K];
    let score_base = depth_idx * (TOP_K * TOP_K) + pred_rank * TOP_K;
    let scores = &transitions[score_base..score_base + TOP_K];

    let mut max_scaled = f64::NEG_INFINITY;
    for &s in scores {
        if s.is_finite() {
            let sc = (s as f64) * inv_t;
            if sc > max_scaled {
                max_scaled = sc;
            }
        }
    }
    if !max_scaled.is_finite() {
        return Vec::new();
    }

    let mut denom = 0.0f64;
    for &s in scores {
        if s.is_finite() {
            denom += ((s as f64) * inv_t - max_scaled).exp();
        }
    }
    let log_denom = denom.ln();

    let mut sibs = Vec::with_capacity(TOP_K);
    for rank in 0..TOP_K {
        let s = scores[rank];
        if !s.is_finite() {
            continue;
        }
        let cond_log_p = ((s as f64) * inv_t - max_scaled) - log_denom;
        let cond_prob = cond_log_p.exp() as f32;
        let token = id_row[rank];
        frontier.push(HeapEdge {
            path_log_prob: parent_log_prob + cond_log_p,
            conditional_prob: cond_prob,
            parent,
            depth,
            rank,
            token,
        });
        sibs.push((token, cond_prob));
    }
    sibs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    sibs
}

/// Host-RAM snapshot of the 5-layer DFlash2 SWA ring buffer (~40 MiB in F16).
#[derive(Clone)]
pub struct DFlash2SwaSnapshot {
    pub swa_k_flat: Vec<u8>,
    pub swa_v_flat: Vec<u8>,
    pub ring_layer_bytes: usize,
    pub kv_is_f16: i32,
    pub inject_pos: i32,
}

impl DFlash2SwaSnapshot {
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.swa_k_flat.len() + self.swa_v_flat.len()
    }
}

/// 100% GPU-resident DFlash2 runtime state & scratch arena.
pub struct DFlash2GpuExecutor {
    // 5-layer 2048-token SWA ring buffers (F16 by default, or F32 if ABYSS_DRAFT_KV_F32=1)
    swa_k: Vec<DeviceBuf<u8>>,
    swa_v: Vec<DeviceBuf<u8>>,
    kv_is_f16: i32,
    pub inject_pos: i32,

    // Feature injection scratch (supports chunks up to MAX_INJECT_CHUNK = 1024)
    d_inj_feat_q8: DeviceBuf<u8>,
    d_inj_inp_g: DeviceBuf<f32>,
    d_inj_inp_g_q8: DeviceBuf<u8>,
    d_inj_k: DeviceBuf<f32>,
    d_inj_v: DeviceBuf<f32>,

    // Noise block (M = 8) forward scratch
    pinned_noise_embd: PinnedBuf<f32>, // [8 * 5120]; rows 1..7 pre-filled with embed(MASK)
    d_inp_l: DeviceBuf<f32>,           // [8 * 5120]
    d_x_norm: DeviceBuf<f32>,          // [8 * 5120]
    d_x_q8: DeviceBuf<u8>,             // Q8_1 [8, 5120]
    d_dyn: DeviceBuf<f32>,             // [8 * 1280]
    d_x_conv: DeviceBuf<f32>,          // [8 * 5120]
    d_q: DeviceBuf<f32>,               // [8 * 4096]
    d_k: DeviceBuf<f32>,               // [8 * 1024]
    d_v: DeviceBuf<f32>,               // [8 * 1024]
    d_attn_out: DeviceBuf<f32>,        // [8 * 4096]
    d_attn_out_q8: DeviceBuf<u8>,      // Q8_1 [8, 4096]
    d_proj_out: DeviceBuf<f32>,        // [8 * 5120]
    d_ffn_q8: DeviceBuf<u8>,           // Q8_1 [8, 17408]
    d_swa_ws: DeviceBuf<u8>,

    // Head + selector scratch & tiny 7.6 KB pinned D2H readback buffers
    d_top16_ws: DeviceBuf<u8>,
    d_top16_ids: DeviceBuf<u32>,   // [7 * 16]
    d_top16_vals: DeviceBuf<f32>,  // [7 * 16]
    d_gate: DeviceBuf<f32>,        // [7 * 256]
    d_transitions: DeviceBuf<f32>, // [7 * 16 * 16]
    pinned_top16_ids: PinnedBuf<u32>,
    pinned_transitions: PinnedBuf<f32>,
}

impl DFlash2GpuExecutor {
    pub fn new(target_weights: &TargetWeights, stream: &HipStream) -> Result<Self, String> {
        let kv_is_f16 = if std::env::var("ABYSS_DRAFT_KV_F32").as_deref() == Ok("1") {
            0i32
        } else {
            1i32
        };
        let elem_bytes = if kv_is_f16 != 0 { 2usize } else { 4usize };
        let ring_layer_bytes = DRAFT_SWA_WINDOW * DRAFT_KV_DIM * elem_bytes;

        let mut swa_k = Vec::with_capacity(DRAFT_N_LAYERS);
        let mut swa_v = Vec::with_capacity(DRAFT_N_LAYERS);
        for _ in 0..DRAFT_N_LAYERS {
            swa_k.push(DeviceBuf::alloc_zeroed(ring_layer_bytes, stream)?);
            swa_v.push(DeviceBuf::alloc_zeroed(ring_layer_bytes, stream)?);
        }

        let mut pinned_noise_embd = PinnedBuf::<f32>::alloc(DRAFT_BLOCK_SIZE * TARGET_N_EMBD)?;
        // Pre-populate rows 1..7 with constant embedding of TOKEN_DFLASH_MASK (248070) ONCE!
        let mut mask_vec = vec![0.0f32; TARGET_N_EMBD];
        target_weights.embed_tokens_into(&[TOKEN_DFLASH_MASK], &mut mask_vec);
        {
            let slice = pinned_noise_embd.as_mut_slice();
            for row in 1..DRAFT_BLOCK_SIZE {
                slice[row * TARGET_N_EMBD..(row + 1) * TARGET_N_EMBD].copy_from_slice(&mask_vec);
            }
        }

        #[cfg(abyss_rocm)]
        let swa_ws_bytes = unsafe {
            qwen38_dflash_swa_workspace_bytes(
                DRAFT_BLOCK_SIZE as i32,
                DRAFT_N_HEAD as i32,
                DRAFT_HEAD_DIM as i32,
            )
        };
        #[cfg(not(abyss_rocm))]
        let swa_ws_bytes = 0usize;

        #[cfg(abyss_rocm)]
        let top16_ws_bytes = unsafe {
            qwen38_draft_lm_head_top16_workspace_bytes(N_DRAFT_POS as i32, TARGET_N_VOCAB as i32)
        };
        #[cfg(not(abyss_rocm))]
        let top16_ws_bytes = 0usize;

        Ok(Self {
            swa_k,
            swa_v,
            kv_is_f16,
            inject_pos: 0,
            d_inj_feat_q8: DeviceBuf::alloc(q8_1_bytes(MAX_INJECT_CHUNK, DRAFT_FC_IN_DIM))?,
            d_inj_inp_g: DeviceBuf::alloc(MAX_INJECT_CHUNK * DRAFT_N_EMBD)?,
            d_inj_inp_g_q8: DeviceBuf::alloc(q8_1_bytes(MAX_INJECT_CHUNK, DRAFT_N_EMBD))?,
            d_inj_k: DeviceBuf::alloc(MAX_INJECT_CHUNK * DRAFT_KV_DIM)?,
            d_inj_v: DeviceBuf::alloc(MAX_INJECT_CHUNK * DRAFT_KV_DIM)?,
            pinned_noise_embd,
            d_inp_l: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
            d_x_norm: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
            d_x_q8: DeviceBuf::alloc(q8_1_bytes(DRAFT_BLOCK_SIZE, DRAFT_N_EMBD))?,
            d_dyn: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_CONV_PROJ_DIM)?,
            d_x_conv: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
            d_q: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_Q_DIM)?,
            d_k: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_KV_DIM)?,
            d_v: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_KV_DIM)?,
            d_attn_out: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_Q_DIM)?,
            d_attn_out_q8: DeviceBuf::alloc(q8_1_bytes(DRAFT_BLOCK_SIZE, DRAFT_Q_DIM))?,
            d_proj_out: DeviceBuf::alloc(DRAFT_BLOCK_SIZE * DRAFT_N_EMBD)?,
            d_ffn_q8: DeviceBuf::alloc(q8_1_bytes(DRAFT_BLOCK_SIZE, DRAFT_N_FF))?,
            d_swa_ws: DeviceBuf::alloc(swa_ws_bytes)?,
            d_top16_ws: DeviceBuf::alloc(top16_ws_bytes)?,
            d_top16_ids: DeviceBuf::alloc(N_DRAFT_POS * TOP_K)?,
            d_top16_vals: DeviceBuf::alloc(N_DRAFT_POS * TOP_K)?,
            d_gate: DeviceBuf::alloc(N_DRAFT_POS * DRAFT_SELECTOR_RANK)?,
            d_transitions: DeviceBuf::alloc(N_DRAFT_POS * TOP_K * TOP_K)?,
            pinned_top16_ids: PinnedBuf::alloc(N_DRAFT_POS * TOP_K)?,
            pinned_transitions: PinnedBuf::alloc(N_DRAFT_POS * TOP_K * TOP_K)?,
        })
    }

    pub fn reset(&mut self) {
        self.inject_pos = 0;
    }

    /// Exact byte size of one `DFlash2SwaSnapshot` in host RAM (~40 MiB in F16).
    #[inline]
    pub fn swa_snapshot_bytes(&self) -> usize {
        self.swa_k.iter().map(|b| b.byte_len()).sum::<usize>()
            + self.swa_v.iter().map(|b| b.byte_len()).sum::<usize>()
    }

    /// Snapshots all 5 DFlash2 SWA ring buffers + `inject_pos` into host RAM for prefix checkpoints.
    pub fn snapshot_swa(&self, stream: &HipStream) -> Result<DFlash2SwaSnapshot, String> {
        let ring_layer_bytes = self.swa_k.first().map(|b| b.byte_len()).unwrap_or(0);
        let total = DRAFT_N_LAYERS * ring_layer_bytes;
        let mut swa_k_flat = vec![0u8; total];
        let mut swa_v_flat = vec![0u8; total];
        for il in 0..DRAFT_N_LAYERS {
            let off = il * ring_layer_bytes;
            self.swa_k[il]
                .copy_to_host_async(&mut swa_k_flat[off..off + ring_layer_bytes], stream)?;
            self.swa_v[il]
                .copy_to_host_async(&mut swa_v_flat[off..off + ring_layer_bytes], stream)?;
        }
        stream.sync()?;
        Ok(DFlash2SwaSnapshot {
            swa_k_flat,
            swa_v_flat,
            ring_layer_bytes,
            kv_is_f16: self.kv_is_f16,
            inject_pos: self.inject_pos,
        })
    }

    /// Restores all 5 DFlash2 SWA ring buffers + `inject_pos` from a host-RAM snapshot.
    pub fn restore_swa(
        &mut self,
        snap: &DFlash2SwaSnapshot,
        stream: &HipStream,
    ) -> Result<(), String> {
        let expected_layer_bytes = self.swa_k.first().map(|b| b.byte_len()).unwrap_or(0);
        if snap.kv_is_f16 != self.kv_is_f16 || snap.ring_layer_bytes != expected_layer_bytes {
            return Err(format!(
                "DFlash2 SWA snapshot mismatch: snap(f16={}, bytes={}) vs live(f16={}, bytes={})",
                snap.kv_is_f16, snap.ring_layer_bytes, self.kv_is_f16, expected_layer_bytes
            ));
        }
        for il in 0..DRAFT_N_LAYERS {
            let off = il * expected_layer_bytes;
            self.swa_k[il].copy_from_host_async(
                &snap.swa_k_flat[off..off + expected_layer_bytes],
                stream,
            )?;
            self.swa_v[il].copy_from_host_async(
                &snap.swa_v_flat[off..off + expected_layer_bytes],
                stream,
            )?;
        }
        stream.sync()?;
        self.inject_pos = snap.inject_pos;
        Ok(())
    }

    /// Advances `inject_pos` without computing K/V for older prompt chunks that will be completely
    /// evicted from the 2048-token sliding window before the first draft step.
    pub fn skip_evicted_prefix(&mut self, count: usize) {
        self.inject_pos += count as i32;
    }

    /// Injects `n_tokens` contiguous GPU target feature rows (`[n_tokens, 25600]`) directly into
    /// all 5 GPU-resident DFlash2 SWA ring buffers with ZERO host round-trips.
    pub fn inject_features_gpu(
        &mut self,
        draft_weights: &DraftWeights,
        d_features: *const f32,
        n_tokens: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if n_tokens == 0 {
            return Ok(());
        }
        #[cfg(abyss_rocm)]
        {
            let eps = draft_weights.spec.rms_eps;
            let raw_stream = stream.raw();
            let mut offset = 0usize;

            while offset < n_tokens {
                let chunk = (n_tokens - offset).min(MAX_INJECT_CHUNK);
                let feat_ptr = unsafe { d_features.add(offset * DRAFT_FC_IN_DIM) };
                let c_i32 = chunk as i32;

                hip_check(
                    unsafe {
                        qwen38_quantize_q8_1(
                            feat_ptr,
                            self.d_inj_feat_q8.as_mut_void_ptr(),
                            c_i32,
                            DRAFT_FC_IN_DIM as i32,
                            raw_stream,
                        )
                    },
                    "dflash inject quantize features",
                )?;

                hip_check(
                    unsafe {
                        qwen38_gemm_q8_prefill(
                            draft_weights.fc,
                            self.d_inj_feat_q8.as_void_ptr(),
                            self.d_inj_inp_g.as_mut_ptr(),
                            c_i32,
                            DRAFT_N_EMBD as i32,
                            DRAFT_FC_IN_DIM as i32,
                            0,
                            raw_stream,
                        )
                    },
                    "dflash inject fc",
                )?;

                hip_check(
                    unsafe {
                        qwen38_rmsnorm_to_q8_1(
                            self.d_inj_inp_g.as_ptr(),
                            draft_weights.enc_output_norm,
                            self.d_inj_inp_g_q8.as_mut_void_ptr(),
                            c_i32,
                            DRAFT_N_EMBD as i32,
                            eps,
                            raw_stream,
                        )
                    },
                    "dflash inject enc_output_norm",
                )?;

                let base_pos = self.inject_pos;
                for il in 0..DRAFT_N_LAYERS {
                    let layer = &draft_weights.layers[il];
                    if chunk <= 24 {
                        let w_ptrs = [layer.attn_k, layer.attn_v];
                        let out_ptrs = [self.d_inj_k.as_mut_ptr(), self.d_inj_v.as_mut_ptr()];
                        let n_rows = [DRAFT_KV_DIM as i32, DRAFT_KV_DIM as i32];
                        hip_check(
                            unsafe {
                                qwen38_gemm_q8_multi_decode(
                                    2,
                                    w_ptrs.as_ptr(),
                                    out_ptrs.as_ptr(),
                                    n_rows.as_ptr(),
                                    self.d_inj_inp_g_q8.as_void_ptr(),
                                    c_i32,
                                    DRAFT_N_EMBD as i32,
                                    raw_stream,
                                )
                            },
                            "dflash inject kv multi_decode",
                        )?;
                    } else {
                        hip_check(
                            unsafe {
                                qwen38_gemm_q8_prefill(
                                    layer.attn_k,
                                    self.d_inj_inp_g_q8.as_void_ptr(),
                                    self.d_inj_k.as_mut_ptr(),
                                    c_i32,
                                    DRAFT_KV_DIM as i32,
                                    DRAFT_N_EMBD as i32,
                                    0,
                                    raw_stream,
                                )
                            },
                            "dflash inject k prefill",
                        )?;
                        hip_check(
                            unsafe {
                                qwen38_gemm_q8_prefill(
                                    layer.attn_v,
                                    self.d_inj_inp_g_q8.as_void_ptr(),
                                    self.d_inj_v.as_mut_ptr(),
                                    c_i32,
                                    DRAFT_KV_DIM as i32,
                                    DRAFT_N_EMBD as i32,
                                    0,
                                    raw_stream,
                                )
                            },
                            "dflash inject v prefill",
                        )?;
                    }

                    hip_check(
                        unsafe {
                            qwen38_dflash_qk_rope_and_cache(
                                std::ptr::null(),
                                self.d_inj_k.as_ptr(),
                                self.d_inj_v.as_ptr(),
                                std::ptr::null(),
                                layer.attn_k_norm,
                                std::ptr::null(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                self.swa_k[il].as_mut_void_ptr(),
                                self.swa_v[il].as_mut_void_ptr(),
                                self.kv_is_f16,
                                c_i32,
                                base_pos,
                                base_pos,
                                QWEN38_DFLASH_SWA_WINDOW as i32,
                                eps,
                                raw_stream,
                            )
                        },
                        "dflash inject qk_rope_and_cache",
                    )?;
                }

                self.inject_pos += c_i32;
                offset += chunk;
            }
            Ok(())
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (draft_weights, d_features, stream);
            Err("ROCm support not compiled in".to_string())
        }
    }

    /// Runs the entire 5-layer GPU-resident DFlash2 noise block forward (`M = 8`), 7-row fused
    /// `output.weight` top-16, GPU rank-256 selector transitions, a SINGLE ~7.6 KB D2H transfer,
    /// and calibrated best-first tree construction.
    pub fn draft_tree(
        &mut self,
        anchor_token: u32,
        target_weights: &TargetWeights,
        draft_weights: &DraftWeights,
        tree_budget: usize,
        tree_temp: f32,
        stream: &HipStream,
    ) -> Result<DraftTree, String> {
        let budget = tree_budget.clamp(1, QWEN38_MAX_TREE_NODES);
        if budget == 1 {
            return Ok(DraftTree::single_anchor(anchor_token));
        }

        #[cfg(abyss_rocm)]
        {
            // Embed ONLY row 0 (anchor_token); rows 1..7 hold pre-embedded TOKEN_DFLASH_MASK.
            target_weights.embed_tokens_into(
                &[anchor_token],
                &mut self.pinned_noise_embd.as_mut_slice()[..TARGET_N_EMBD],
            );
            self.d_inp_l
                .copy_from_host_async(self.pinned_noise_embd.as_slice(), stream)?;

            let eps = draft_weights.spec.rms_eps;
            let raw_stream = stream.raw();
            let base_pos = self.inject_pos;
            let swa_len = (self.inject_pos.max(0) as usize).min(QWEN38_DFLASH_SWA_WINDOW) as i32;
            let m8 = DRAFT_BLOCK_SIZE as i32;

            for il in 0..DRAFT_N_LAYERS {
                let layer = &draft_weights.layers[il];

                // ---- Attention block ----
                hip_check(
                    unsafe {
                        qwen38_rmsnorm_f32(
                            self.d_inp_l.as_ptr(),
                            layer.attn_norm,
                            self.d_x_norm.as_mut_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            eps,
                            raw_stream,
                        )
                    },
                    "dflash attn rmsnorm",
                )?;
                hip_check(
                    unsafe {
                        qwen38_quantize_q8_1(
                            self.d_x_norm.as_ptr(),
                            self.d_x_q8.as_mut_void_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            raw_stream,
                        )
                    },
                    "dflash attn quantize",
                )?;
                hip_check(
                    unsafe {
                        qwen38_gemm_q8_decode(
                            layer.attn_conv_proj,
                            self.d_x_q8.as_void_ptr(),
                            self.d_dyn.as_mut_ptr(),
                            m8,
                            DRAFT_CONV_PROJ_DIM as i32,
                            DRAFT_N_EMBD as i32,
                            0,
                            raw_stream,
                        )
                    },
                    "dflash attn_conv_proj",
                )?;
                hip_check(
                    unsafe {
                        qwen38_dflash_conv2(
                            self.d_x_norm.as_ptr(),
                            self.d_dyn.as_ptr(),
                            layer.attn_conv_base,
                            std::ptr::null(),
                            self.d_x_conv.as_mut_ptr(),
                            DRAFT_N_EMBD as i32,
                            16,
                            m8,
                            m8,
                            0,
                            raw_stream,
                        )
                    },
                    "dflash attn_conv2 side0",
                )?;
                hip_check(
                    unsafe {
                        qwen38_quantize_q8_1(
                            self.d_x_conv.as_ptr(),
                            self.d_x_q8.as_mut_void_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            raw_stream,
                        )
                    },
                    "dflash attn_conv quantize",
                )?;

                let qkv_w: [*const c_void; 3] = [layer.attn_q, layer.attn_k, layer.attn_v];
                let qkv_out: [*mut f32; 3] = [
                    self.d_q.as_mut_ptr(),
                    self.d_k.as_mut_ptr(),
                    self.d_v.as_mut_ptr(),
                ];
                let qkv_rows: [i32; 3] = [
                    DRAFT_Q_DIM as i32,
                    DRAFT_KV_DIM as i32,
                    DRAFT_KV_DIM as i32,
                ];
                hip_check(
                    unsafe {
                        qwen38_gemm_q8_multi_decode(
                            3,
                            qkv_w.as_ptr(),
                            qkv_out.as_ptr(),
                            qkv_rows.as_ptr(),
                            self.d_x_q8.as_void_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            raw_stream,
                        )
                    },
                    "dflash qkv multi_decode",
                )?;

                hip_check(
                    unsafe {
                        qwen38_dflash_qk_rope_and_cache(
                            self.d_q.as_ptr(),
                            self.d_k.as_ptr(),
                            std::ptr::null(),
                            layer.attn_q_norm,
                            layer.attn_k_norm,
                            std::ptr::null(),
                            self.d_q.as_mut_ptr(),
                            self.d_k.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            self.kv_is_f16,
                            m8,
                            base_pos,
                            0,
                            QWEN38_DFLASH_SWA_WINDOW as i32,
                            eps,
                            raw_stream,
                        )
                    },
                    "dflash noise qk_rope",
                )?;

                let k_ring_ptr = if swa_len == 0 {
                    std::ptr::null()
                } else {
                    self.swa_k[il].as_void_ptr()
                };
                let v_ring_ptr = if swa_len == 0 {
                    std::ptr::null()
                } else {
                    self.swa_v[il].as_void_ptr()
                };
                hip_check(
                    unsafe {
                        qwen38_dflash_swa_attn(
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
                            raw_stream,
                        )
                    },
                    "dflash swa_attn",
                )?;

                hip_check(
                    unsafe {
                        qwen38_quantize_q8_1(
                            self.d_attn_out.as_ptr(),
                            self.d_attn_out_q8.as_mut_void_ptr(),
                            m8,
                            DRAFT_Q_DIM as i32,
                            raw_stream,
                        )
                    },
                    "dflash attn_out quantize",
                )?;
                hip_check(
                    unsafe {
                        qwen38_gemm_q8_decode(
                            layer.attn_output,
                            self.d_attn_out_q8.as_void_ptr(),
                            self.d_proj_out.as_mut_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            DRAFT_Q_DIM as i32,
                            0,
                            raw_stream,
                        )
                    },
                    "dflash attn_output",
                )?;
                hip_check(
                    unsafe {
                        qwen38_dflash_conv2(
                            self.d_proj_out.as_ptr(),
                            self.d_dyn.as_ptr(),
                            layer.attn_conv_base,
                            self.d_inp_l.as_ptr(),
                            self.d_inp_l.as_mut_ptr(),
                            DRAFT_N_EMBD as i32,
                            16,
                            m8,
                            m8,
                            1,
                            raw_stream,
                        )
                    },
                    "dflash attn_conv2 side1+res",
                )?;

                // ---- FFN block ----
                hip_check(
                    unsafe {
                        qwen38_rmsnorm_f32(
                            self.d_inp_l.as_ptr(),
                            layer.ffn_norm,
                            self.d_x_norm.as_mut_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            eps,
                            raw_stream,
                        )
                    },
                    "dflash ffn rmsnorm",
                )?;
                hip_check(
                    unsafe {
                        qwen38_quantize_q8_1(
                            self.d_x_norm.as_ptr(),
                            self.d_x_q8.as_mut_void_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            raw_stream,
                        )
                    },
                    "dflash ffn quantize",
                )?;
                hip_check(
                    unsafe {
                        qwen38_gemm_q8_decode(
                            layer.ffn_conv_proj,
                            self.d_x_q8.as_void_ptr(),
                            self.d_dyn.as_mut_ptr(),
                            m8,
                            DRAFT_CONV_PROJ_DIM as i32,
                            DRAFT_N_EMBD as i32,
                            0,
                            raw_stream,
                        )
                    },
                    "dflash ffn_conv_proj",
                )?;
                hip_check(
                    unsafe {
                        qwen38_dflash_conv2(
                            self.d_x_norm.as_ptr(),
                            self.d_dyn.as_ptr(),
                            layer.ffn_conv_base,
                            std::ptr::null(),
                            self.d_x_conv.as_mut_ptr(),
                            DRAFT_N_EMBD as i32,
                            16,
                            m8,
                            m8,
                            0,
                            raw_stream,
                        )
                    },
                    "dflash ffn_conv2 side0",
                )?;
                hip_check(
                    unsafe {
                        qwen38_quantize_q8_1(
                            self.d_x_conv.as_ptr(),
                            self.d_x_q8.as_mut_void_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            raw_stream,
                        )
                    },
                    "dflash ffn_conv quantize",
                )?;
                hip_check(
                    unsafe {
                        qwen38_ffn_gate_up_swiglu_q8_decode(
                            layer.ffn_gate,
                            layer.ffn_up,
                            self.d_x_q8.as_void_ptr(),
                            self.d_ffn_q8.as_mut_void_ptr(),
                            m8,
                            DRAFT_N_FF as i32,
                            DRAFT_N_EMBD as i32,
                            raw_stream,
                        )
                    },
                    "dflash ffn gate_up_swiglu",
                )?;
                hip_check(
                    unsafe {
                        qwen38_gemm_q8_decode(
                            layer.ffn_down,
                            self.d_ffn_q8.as_void_ptr(),
                            self.d_proj_out.as_mut_ptr(),
                            m8,
                            DRAFT_N_EMBD as i32,
                            DRAFT_N_FF as i32,
                            0,
                            raw_stream,
                        )
                    },
                    "dflash ffn_down",
                )?;
                hip_check(
                    unsafe {
                        qwen38_dflash_conv2(
                            self.d_proj_out.as_ptr(),
                            self.d_dyn.as_ptr(),
                            layer.ffn_conv_base,
                            self.d_inp_l.as_ptr(),
                            self.d_inp_l.as_mut_ptr(),
                            DRAFT_N_EMBD as i32,
                            16,
                            m8,
                            m8,
                            1,
                            raw_stream,
                        )
                    },
                    "dflash ffn_conv2 side1+res",
                )?;
            }

            // ---- Final head & rank-256 selector on rows 1..7 ONLY (skipping unused row 0!) ----
            let m7 = N_DRAFT_POS as i32;
            let inp_rows_1_to_7 = unsafe { self.d_inp_l.as_ptr().add(DRAFT_N_EMBD) };
            hip_check(
                unsafe {
                    qwen38_rmsnorm_to_q8_1(
                        inp_rows_1_to_7,
                        draft_weights.output_norm,
                        self.d_x_q8.as_mut_void_ptr(),
                        m7,
                        DRAFT_N_EMBD as i32,
                        eps,
                        raw_stream,
                    )
                },
                "dflash output_norm rows 1..7",
            )?;
            hip_check(
                unsafe {
                    qwen38_draft_lm_head_top16_q8(
                        target_weights.output_weight,
                        self.d_x_q8.as_void_ptr(),
                        self.d_top16_ids.as_mut_ptr(),
                        self.d_top16_vals.as_mut_ptr(),
                        self.d_top16_ws.as_mut_void_ptr(),
                        m7,
                        TARGET_N_VOCAB as i32,
                        DRAFT_N_EMBD as i32,
                        raw_stream,
                    )
                },
                "dflash draft_lm_head_top16",
            )?;
            hip_check(
                unsafe {
                    qwen38_gemm_q8_decode(
                        draft_weights.selector_hidden,
                        self.d_x_q8.as_void_ptr(),
                        self.d_gate.as_mut_ptr(),
                        m7,
                        DRAFT_SELECTOR_RANK as i32,
                        DRAFT_N_EMBD as i32,
                        0,
                        raw_stream,
                    )
                },
                "dflash selector_hidden",
            )?;
            hip_check(
                unsafe {
                    qwen38_dflash_selector_transitions(
                        self.d_gate.as_ptr(),
                        self.d_top16_ids.as_ptr(),
                        self.d_top16_vals.as_ptr(),
                        draft_weights.selector_predecessor,
                        draft_weights.selector_successor,
                        anchor_token,
                        self.d_transitions.as_mut_ptr(),
                        m7,
                        TARGET_N_VOCAB as i32,
                        0, // gate_has_row0 = 0 (we computed rows 1..7 directly)
                        raw_stream,
                    )
                },
                "dflash selector_transitions",
            )?;

            // Single tiny ~7.6 KB D2H copy + sync!
            self.d_top16_ids
                .copy_to_host_async(self.pinned_top16_ids.as_mut_slice(), stream)?;
            self.d_transitions
                .copy_to_host_async(self.pinned_transitions.as_mut_slice(), stream)?;
            stream.sync()?;

            Ok(build_calibrated_best_first_tree(
                anchor_token,
                self.pinned_top16_ids.as_slice(),
                self.pinned_transitions.as_slice(),
                budget,
                tree_temp,
            ))
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (anchor_token, target_weights, draft_weights, tree_temp, stream);
            Err("ROCm support not compiled in".to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calibrated_best_first_tree_wide_budget_and_masks() {
        let mut top16_ids = vec![0u32; N_DRAFT_POS * TOP_K];
        let mut transitions = vec![-10.0f32; N_DRAFT_POS * TOP_K * TOP_K];

        for d in 0..N_DRAFT_POS {
            for r in 0..TOP_K {
                top16_ids[d * TOP_K + r] = ((d + 1) * 100 + r) as u32;
            }
            for u in 0..TOP_K {
                // Create a strong primary branch (rank 0) and a close runner-up (rank 1)
                let base = d * TOP_K * TOP_K + u * TOP_K;
                transitions[base + 0] = 5.0;
                transitions[base + 1] = 4.2;
                transitions[base + 2] = 3.0;
                transitions[base + 3] = 2.0;
            }
        }

        let tree16 = build_calibrated_best_first_tree(42, &top16_ids, &transitions, 16, 1.65);
        assert_eq!(tree16.len, 16);
        assert_eq!(tree16.tokens[0], 42);
        assert_eq!(tree16.parents[0], -1);
        assert_eq!(tree16.ancestor_masks[0], 1u32);
        assert!(tree16.max_depth >= 3);

        // Verify topological order and exact ancestor bitmasks for every node
        for i in 1..tree16.len {
            let p = tree16.parents[i] as usize;
            assert!(p < i, "parent must precede child");
            assert_eq!(tree16.depths[i], tree16.depths[p] + 1);
            assert_eq!(
                tree16.ancestor_masks[i],
                tree16.ancestor_masks[p] | (1u32 << i)
            );
            assert!((tree16.ancestor_masks[i] & 1) == 1, "root must always be ancestor");
        }

        // Verify wide budget up to 24 uses bits 16..23 cleanly in u32 mask
        let tree24 = build_calibrated_best_first_tree(42, &top16_ids, &transitions, 24, 1.65);
        assert_eq!(tree24.len, 24);
        assert_ne!(tree24.ancestor_masks[23] & (1u32 << 23), 0);
        // Higher temperature widens branching at root compared to low temperature
        let tree_sharp = build_calibrated_best_first_tree(42, &top16_ids, &transitions, 16, 0.25);
        let tree_wide = build_calibrated_best_first_tree(42, &top16_ids, &transitions, 16, 3.0);
        assert!(
            tree_wide.nodes[0].children.len() >= tree_sharp.nodes[0].children.len(),
            "higher T_cal should branch at least as widely at root ({} vs {})",
            tree_wide.nodes[0].children.len(),
            tree_sharp.nodes[0].children.len()
        );
    }

    #[test]
    fn test_default_tree_temp_policy() {
        assert!((resolve_tree_temp(8, None) - 1.0).abs() < 1e-6);
        assert!((resolve_tree_temp(12, None) - 1.65).abs() < 1e-6);
        assert!((resolve_tree_temp(16, None) - 1.65).abs() < 1e-6);
        assert!((resolve_tree_temp(16, Some(1.75)) - 1.75).abs() < 1e-6);
    }
}
