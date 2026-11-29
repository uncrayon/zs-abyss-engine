use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Debug, Clone)]
pub struct PhiloxRng {
    state: u64,
    stream: u64,
}

impl PhiloxRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            stream: 0xBF58_476D_1CE4_E5B9,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state ^ self.stream;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as u32;
        (u as f32) * (1.0 / (1u32 << 24) as f32)
    }
}

/// Core sampling parameters (4 fields kept intact for legacy `AbyssEngine` compatibility).
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub use_rejection_sampling: bool,
    pub p_min: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            use_rejection_sampling: true,
            p_min: 0.0,
        }
    }
}

/// Full sampling configuration including `top_k`, `repeat_penalty`, and `repeat_last_n`.
#[derive(Debug, Clone, Copy)]
pub struct ExtendedSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub use_rejection_sampling: bool,
    pub p_min: f32,
}

impl Default for ExtendedSamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            use_rejection_sampling: true,
            p_min: 0.0,
        }
    }
}

impl From<SamplingParams> for ExtendedSamplingParams {
    fn from(s: SamplingParams) -> Self {
        Self {
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            use_rejection_sampling: s.use_rejection_sampling,
            p_min: s.p_min,
        }
    }
}

impl ExtendedSamplingParams {
    /// True when deterministic greedy argmax should be used instead of stochastic sampling.
    #[inline]
    pub fn is_greedy(&self) -> bool {
        !self.use_rejection_sampling || self.temperature <= 1e-6
    }

    /// True when repeat penalty is inactive (1.0).
    #[inline]
    pub fn has_repeat_penalty(&self) -> bool {
        self.repeat_last_n > 0
            && self.repeat_penalty.is_finite()
            && self.repeat_penalty > 0.0
            && (self.repeat_penalty - 1.0).abs() > 1e-6
    }

    /// True when the zero-logits GPU argmax fast path (`qwen38_lm_head_argmax_q8`) is exact.
    #[inline]
    pub fn is_fast_gpu_greedy(&self) -> bool {
        self.is_greedy() && !self.has_repeat_penalty()
    }
}

/// Applies standard multiplicative repetition penalty in-place to unique tokens appearing in the
/// last `repeat_last_n` entries of `recent_tokens`. Returns `(token_idx, original_logit)` pairs
/// so callers can restore the logits slice without cloning the entire vocabulary buffer.
pub fn apply_repeat_penalty_in_place(
    logits: &mut [f32],
    recent_tokens: &[u32],
    repeat_penalty: f32,
    repeat_last_n: usize,
) -> Vec<(usize, f32)> {
    if repeat_last_n == 0
        || recent_tokens.is_empty()
        || !repeat_penalty.is_finite()
        || repeat_penalty <= 0.0
        || (repeat_penalty - 1.0).abs() <= 1e-6
    {
        return Vec::new();
    }

    let start = recent_tokens.len().saturating_sub(repeat_last_n);
    let window = &recent_tokens[start..];
    let mut saved: Vec<(usize, f32)> = Vec::with_capacity(window.len().min(64));

    for &tok in window {
        let idx = tok as usize;
        if idx >= logits.len() {
            continue;
        }
        // Deduplicate so each unique token in the window is penalized exactly once.
        if saved.iter().any(|&(s_idx, _)| s_idx == idx) {
            continue;
        }
        let orig = logits[idx];
        saved.push((idx, orig));
        logits[idx] = if orig > 0.0 {
            orig / repeat_penalty
        } else {
            orig * repeat_penalty
        };
    }

    saved
}

#[inline]
fn restore_saved_logits(logits: &mut [f32], saved: &[(usize, f32)]) {
    for &(idx, orig) in saved {
        logits[idx] = orig;
    }
}

/// Min-heap entry for exact O(V + k log k) top-k selection (smaller logit pops first;
/// ties pop larger token ID first so smaller token IDs are retained).
#[derive(Debug, Clone, Copy)]
struct TopKMinEntry {
    val: f32,
    id: u32,
}

impl PartialEq for TopKMinEntry {
    fn eq(&self, other: &Self) -> bool {
        self.val.to_bits() == other.val.to_bits() && self.id == other.id
    }
}

impl Eq for TopKMinEntry {}

impl Ord for TopKMinEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed ordering so BinaryHeap acts as a min-heap on (val, Reverse(id)).
        other
            .val
            .total_cmp(&self.val)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for TopKMinEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone)]
pub struct TopPDistribution {
    pub items: Vec<(u32, f32)>,
    pub argmax_token: u32,
}

impl TopPDistribution {
    pub fn from_logits(logits: &[f32], temperature: f32, top_p: f32) -> Self {
        let params = ExtendedSamplingParams {
            temperature,
            top_p,
            top_k: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            use_rejection_sampling: true,
            p_min: 0.0,
        };
        Self::from_logits_slice_no_penalty(logits, &params)
    }

    /// Builds a sampling distribution applying `repeat_penalty`, `top_k`, `temperature`, and `top_p`.
    /// Restores any mutated logits before returning so `logits` is preserved cleanly.
    pub fn from_logits_ext_mut(
        logits: &mut [f32],
        params: &ExtendedSamplingParams,
        recent_tokens: &[u32],
    ) -> Self {
        let saved = if params.has_repeat_penalty() {
            apply_repeat_penalty_in_place(
                logits,
                recent_tokens,
                params.repeat_penalty,
                params.repeat_last_n,
            )
        } else {
            Vec::new()
        };
        let dist = Self::from_logits_slice_no_penalty(logits, params);
        if !saved.is_empty() {
            restore_saved_logits(logits, &saved);
        }
        dist
    }

    /// Immutable convenience wrapper around `from_logits_ext_mut`.
    pub fn from_logits_ext(
        logits: &[f32],
        params: &ExtendedSamplingParams,
        recent_tokens: &[u32],
    ) -> Self {
        if !params.has_repeat_penalty() || recent_tokens.is_empty() {
            return Self::from_logits_slice_no_penalty(logits, params);
        }
        let mut copy = logits.to_vec();
        Self::from_logits_ext_mut(&mut copy, params, recent_tokens)
    }

    fn from_logits_slice_no_penalty(logits: &[f32], params: &ExtendedSamplingParams) -> Self {
        assert!(!logits.is_empty());

        let mut max_logit = f32::NEG_INFINITY;
        let mut argmax_idx = 0u32;
        for (i, &v) in logits.iter().enumerate() {
            if v > max_logit {
                max_logit = v;
                argmax_idx = i as u32;
            }
        }

        let temperature = params.temperature;
        let top_p = params.top_p;
        if temperature <= 1e-6 || top_p <= 0.0 || params.top_k == 1 {
            return Self {
                items: vec![(argmax_idx, 1.0)],
                argmax_token: argmax_idx,
            };
        }

        let inv_temp = 1.0 / temperature;
        let mut candidates: Vec<(u32, f32)>;

        if params.top_k > 0 && (params.top_k as usize) < logits.len() {
            // Exact top-k selection before softmax & top-p (matches llama.cpp / HuggingFace).
            let k = params.top_k as usize;
            let mut heap: BinaryHeap<TopKMinEntry> = BinaryHeap::with_capacity(k + 1);
            let mut min_val = f32::NEG_INFINITY;

            for (i, &z) in logits.iter().enumerate() {
                if !z.is_finite() {
                    continue;
                }
                let id = i as u32;
                if heap.len() < k {
                    heap.push(TopKMinEntry { val: z, id });
                    if heap.len() == k {
                        min_val = heap.peek().unwrap().val;
                    }
                } else if z > min_val || (z == min_val && id < heap.peek().unwrap().id) {
                    heap.pop();
                    heap.push(TopKMinEntry { val: z, id });
                    min_val = heap.peek().unwrap().val;
                }
            }

            if heap.is_empty() {
                return Self {
                    items: vec![(argmax_idx, 1.0)],
                    argmax_token: argmax_idx,
                };
            }

            let mut top_entries: Vec<TopKMinEntry> = heap.into_vec();
            top_entries.sort_unstable_by(|a, b| {
                b.val
                    .total_cmp(&a.val)
                    .then_with(|| a.id.cmp(&b.id))
            });

            let top_max = top_entries[0].val;
            let mut sum_exp = 0.0f64;
            candidates = Vec::with_capacity(top_entries.len());
            for e in top_entries {
                let scaled = (e.val - top_max) * inv_temp;
                let w = if scaled > -80.0 { scaled.exp() } else { 0.0 };
                sum_exp += w as f64;
                candidates.push((e.id, w));
            }
            let inv_z = (1.0 / sum_exp.max(1e-30)) as f32;
            for item in &mut candidates {
                item.1 *= inv_z;
            }
        } else {
            // Capture every token within `exp(-13.82) ~= 1e-6` of the peak token so real LLM
            // distributions (including `top_p = 1.0`) never trigger a 200K+ full-vocab CPU sort.
            let fast_cutoff = max_logit - 13.8155 * temperature;
            let mut sum_exp = 0.0f64;
            candidates = Vec::with_capacity(256);

            for (i, &z) in logits.iter().enumerate() {
                let scaled = (z - max_logit) * inv_temp;
                if scaled > -20.0 {
                    let w = scaled.exp();
                    sum_exp += w as f64;
                    if z >= fast_cutoff {
                        candidates.push((i as u32, w));
                    }
                }
            }

            let inv_z = (1.0 / sum_exp.max(1e-30)) as f32;
            let mut cand_mass = 0.0f32;
            for item in &mut candidates {
                item.1 *= inv_z;
                cand_mass += item.1;
            }

            let effective_top_p = if top_p >= 0.9999 { 0.9999f32 } else { top_p };
            if cand_mass < effective_top_p && candidates.len() < logits.len() {
                candidates.clear();
                for (i, &z) in logits.iter().enumerate() {
                    let scaled = (z - max_logit) * inv_temp;
                    if scaled > -20.0 {
                        let p = scaled.exp() * inv_z;
                        if p >= 1e-6 {
                            candidates.push((i as u32, p));
                        }
                    }
                }
                if candidates.is_empty() {
                    candidates.push((argmax_idx, 1.0));
                }
            }

            candidates.sort_unstable_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
        }

        if candidates.is_empty() {
            return Self {
                items: vec![(argmax_idx, 1.0)],
                argmax_token: argmax_idx,
            };
        }

        let mut cum_prob = 0.0f32;
        if top_p >= 0.9999 {
            for &(_, p) in &candidates {
                cum_prob += p;
            }
        } else {
            let mut keep_len = 0usize;
            for &(_, p) in &candidates {
                cum_prob += p;
                keep_len += 1;
                if cum_prob >= top_p {
                    break;
                }
            }
            candidates.truncate(keep_len.max(1));
        }

        let norm = 1.0 / cum_prob.max(1e-12);
        for item in &mut candidates {
            item.1 *= norm;
        }

        Self {
            argmax_token: candidates[0].0,
            items: candidates,
        }
    }

    #[inline]
    pub fn prob(&self, token_id: u32) -> f32 {
        for &(id, p) in &self.items {
            if id == token_id {
                return p;
            }
        }
        0.0
    }

    pub fn sample(&self, rng: &mut PhiloxRng) -> u32 {
        if self.items.len() == 1 {
            return self.items[0].0;
        }
        let r = rng.next_f32();
        let mut cdf = 0.0f32;
        for &(id, p) in &self.items {
            cdf += p;
            if r <= cdf {
                return id;
            }
        }
        self.items.last().unwrap().0
    }
}

/// Samples a single token from `logits` using independent per-sequence `params`, `recent_tokens`,
/// and `rng` (restoring any logits temporarily modified by `repeat_penalty`).
pub fn sample_token_from_logits(
    logits: &mut [f32],
    params: &ExtendedSamplingParams,
    recent_tokens: &[u32],
    rng: &mut PhiloxRng,
) -> u32 {
    if params.is_fast_gpu_greedy() {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        return best_id;
    }
    let dist = TopPDistribution::from_logits_ext_mut(logits, params, recent_tokens);
    if params.is_greedy() {
        dist.argmax_token
    } else {
        dist.sample(rng)
    }
}

pub const GPU_TOP256_CAP: usize = 256;
pub const GPU_TOP256_SPLITS: usize = 32;
pub const GPU_TOP256_ROW_WORDS: usize = 4 + 2 * GPU_TOP256_CAP;

/// Returns `(temp, thresh_delta)` parameters for the HIP-Graph-safe GPU Top-256 sampler kernel.
/// Greedy or repeat-penalty rows emit `(0.0, 0.0)` so Pass 2 skips the vocab scan completely.
#[inline]
pub fn gpu_top256_row_params(params: &ExtendedSamplingParams) -> (f32, f32) {
    if params.has_repeat_penalty() || params.is_greedy() || params.top_p <= 0.0 || params.top_k == 1
    {
        return (0.0, 0.0);
    }
    let temp = params.temperature;
    let log_cut = if params.top_k == 0 && params.top_p < 0.9999 {
        -9.210_34f32 // 1e-4 of peak probability
    } else {
        -13.815_5f32 // 1e-6 of peak probability (matches CPU fast_cutoff)
    };
    (temp, log_cut * temp)
}

/// Exact zero-allocation host completion for one row of `*_logits_sample_top256_batched`.
///
/// Returns `Some(token_id)` if and only if the captured `<= 256` GPU candidates are mathematically
/// guaranteed to produce the exact same distribution as scanning the full vocabulary.
/// Returns `None` WITHOUT advancing `rng` when an exact full-row D2H fallback is needed
/// (e.g., active `repeat_penalty`, `cand_count > 256`, `top_k > cand_count`, or `cand_mass < top_p`).
pub fn sample_from_gpu_top256_row(
    packed_row: &[u32],
    params: &ExtendedSamplingParams,
    rng: &mut PhiloxRng,
) -> Option<u32> {
    if packed_row.len() < GPU_TOP256_ROW_WORDS || params.has_repeat_penalty() {
        return None;
    }
    let max_logit = f32::from_bits(packed_row[0]);
    let argmax_id = packed_row[1];
    if params.is_greedy() || params.top_p <= 0.0 || params.top_k == 1 {
        return Some(argmax_id);
    }
    let sum_exp = f32::from_bits(packed_row[2]);
    let cand_count = packed_row[3] as usize;
    if cand_count == 0
        || cand_count > GPU_TOP256_CAP
        || !max_logit.is_finite()
        || !sum_exp.is_finite()
        || sum_exp <= 0.0
    {
        return None;
    }

    let mut cands = [(0u32, 0.0f32); GPU_TOP256_CAP];
    let ids = &packed_row[4..4 + GPU_TOP256_CAP];
    let vals = &packed_row[4 + GPU_TOP256_CAP..GPU_TOP256_ROW_WORDS];
    for i in 0..cand_count {
        cands[i] = (ids[i], f32::from_bits(vals[i]));
    }
    let slice = &mut cands[..cand_count];
    slice.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let inv_temp = 1.0 / params.temperature;
    let active: &mut [(u32, f32)] = if params.top_k > 0 {
        let k = params.top_k as usize;
        if cand_count < k {
            return None;
        }
        let top_slice = &mut slice[..k];
        let top_max = top_slice[0].1;
        let mut sum_k = 0.0f64;
        for item in top_slice.iter_mut() {
            let scaled = (item.1 - top_max) * inv_temp;
            let w = if scaled > -80.0 { scaled.exp() } else { 0.0 };
            sum_k += w as f64;
            item.1 = w;
        }
        let inv_z = (1.0 / sum_k.max(1e-30)) as f32;
        for item in top_slice.iter_mut() {
            item.1 *= inv_z;
        }
        top_slice
    } else {
        let inv_z = (1.0f64 / (sum_exp as f64).max(1e-30)) as f32;
        let mut cand_mass = 0.0f32;
        for item in slice.iter_mut() {
            let scaled = (item.1 - max_logit) * inv_temp;
            let p = scaled.exp() * inv_z;
            item.1 = p;
            cand_mass += p;
        }
        let effective_top_p = if params.top_p >= 0.9999 {
            0.9999f32
        } else {
            params.top_p
        };
        if cand_mass < effective_top_p {
            return None;
        }
        slice.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        slice
    };

    let mut cum_prob = 0.0f32;
    let keep_len = if params.top_p >= 0.9999 {
        for &(_, p) in active.iter() {
            cum_prob += p;
        }
        active.len()
    } else {
        let mut klen = 0usize;
        for &(_, p) in active.iter() {
            cum_prob += p;
            klen += 1;
            if cum_prob >= params.top_p {
                break;
            }
        }
        klen.max(1)
    };

    let kept = &mut active[..keep_len];
    if kept.len() == 1 {
        return Some(kept[0].0);
    }
    let norm = 1.0 / cum_prob.max(1e-12);
    let r = rng.next_f32();
    let mut cdf = 0.0f32;
    for &(id, p) in kept.iter() {
        cdf += p * norm;
        if r <= cdf {
            return Some(id);
        }
    }
    Some(kept.last().unwrap().0)
}

#[derive(Debug, Clone)]
pub struct DraftTreeNode {
    pub node_idx: usize,
    pub parent_idx: Option<usize>,
    pub token_id: u32,
    pub depth: usize,
    pub draft_prob: f32,
    pub sibling_dist: Vec<(u32, f32)>,
    pub children: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct TreeVerificationResult {
    pub accepted_drafts: Vec<(u32, usize)>,
    pub bonus_token: u32,
    pub terminal_node_idx: usize,
    pub n_drafted_primary: usize,
}

impl TreeVerificationResult {
    #[inline]
    pub fn total_emitted_tokens(&self) -> usize {
        self.accepted_drafts.len() + 1
    }
}

/// Legacy speculative tree verification (preserves exact signature for `src/engine.rs`).
pub fn verify_speculative_tree_rejection(
    tree: &[DraftTreeNode],
    target_logits: &[f32],
    n_vocab: usize,
    params: &SamplingParams,
    rng: &mut PhiloxRng,
) -> TreeVerificationResult {
    let ext = ExtendedSamplingParams::from(*params);
    verify_speculative_tree_rejection_immutable(tree, target_logits, n_vocab, &ext, &[], rng)
}

/// Extended speculative tree verification supporting `top_k`, `repeat_penalty` (incrementally
/// updated along accepted tree branches!), `temperature`, `top_p`, and greedy or rejection sampling.
///
/// `recent_tokens` should contain the token history up to and including `tree[0].token_id`
/// (the root anchor token).
pub fn verify_speculative_tree_rejection_ext(
    tree: &[DraftTreeNode],
    target_logits: &mut [f32],
    n_vocab: usize,
    params: &ExtendedSamplingParams,
    recent_tokens: &[u32],
    rng: &mut PhiloxRng,
) -> TreeVerificationResult {
    assert!(!tree.is_empty());
    assert_eq!(target_logits.len(), tree.len() * n_vocab);

    let n_drafted_primary = tree.iter().map(|n| n.depth).max().unwrap_or(0);
    let mut accepted_drafts = Vec::with_capacity(n_drafted_primary);
    let mut curr_node_idx = 0usize;

    let mut path_recent: Vec<u32> = if params.has_repeat_penalty() {
        let start = recent_tokens.len().saturating_sub(params.repeat_last_n);
        let mut v = Vec::with_capacity(params.repeat_last_n + n_drafted_primary + 1);
        v.extend_from_slice(&recent_tokens[start..]);
        v
    } else {
        Vec::new()
    };

    loop {
        let node = &tree[curr_node_idx];
        let node_logits =
            &mut target_logits[curr_node_idx * n_vocab..(curr_node_idx + 1) * n_vocab];
        let mut p_dist = TopPDistribution::from_logits_ext_mut(node_logits, params, &path_recent);

        if node.children.is_empty() {
            let bonus_token = if params.is_greedy() {
                p_dist.argmax_token
            } else {
                p_dist.sample(rng)
            };
            return TreeVerificationResult {
                accepted_drafts,
                bonus_token,
                terminal_node_idx: curr_node_idx,
                n_drafted_primary,
            };
        }

        if params.is_greedy() {
            let mut matched_child = None;
            for &child_idx in &node.children {
                if tree[child_idx].token_id == p_dist.argmax_token {
                    matched_child = Some(child_idx);
                    break;
                }
            }
            if let Some(c_idx) = matched_child {
                let tok = tree[c_idx].token_id;
                accepted_drafts.push((tok, c_idx));
                if params.has_repeat_penalty() {
                    path_recent.push(tok);
                }
                curr_node_idx = c_idx;
                continue;
            } else {
                return TreeVerificationResult {
                    accepted_drafts,
                    bonus_token: p_dist.argmax_token,
                    terminal_node_idx: curr_node_idx,
                    n_drafted_primary,
                };
            }
        }

        let mut accepted_child = None;
        for &child_idx in &node.children {
            let child = &tree[child_idx];
            let x_draft = child.token_id;
            let p_x = p_dist.prob(x_draft);
            let q_x = child.draft_prob.max(1e-12);

            let accept_prob = (p_x / q_x).min(1.0);
            let r = rng.next_f32();

            if r < accept_prob {
                accepted_child = Some(child_idx);
                break;
            } else {
                let mut residual_sum = 0.0f32;
                for item in &mut p_dist.items {
                    let q_item = if item.0 == x_draft {
                        q_x
                    } else {
                        child
                            .sibling_dist
                            .iter()
                            .find(|&&(id, _)| id == item.0)
                            .map(|&(_, qp)| qp)
                            .unwrap_or(0.0)
                    };
                    item.1 = (item.1 - q_item).max(0.0);
                    residual_sum += item.1;
                }

                if residual_sum > 1e-12 {
                    let inv_res = 1.0 / residual_sum;
                    for item in &mut p_dist.items {
                        item.1 *= inv_res;
                    }
                    p_dist.items.retain(|&(_, p)| p > 0.0);
                } else {
                    p_dist.items = vec![(p_dist.argmax_token, 1.0)];
                }
            }
        }

        if let Some(c_idx) = accepted_child {
            let tok = tree[c_idx].token_id;
            accepted_drafts.push((tok, c_idx));
            if params.has_repeat_penalty() {
                path_recent.push(tok);
            }
            curr_node_idx = c_idx;
        } else {
            let recovery_token = p_dist.sample(rng);
            return TreeVerificationResult {
                accepted_drafts,
                bonus_token: recovery_token,
                terminal_node_idx: curr_node_idx,
                n_drafted_primary,
            };
        }
    }
}

fn verify_speculative_tree_rejection_immutable(
    tree: &[DraftTreeNode],
    target_logits: &[f32],
    n_vocab: usize,
    params: &ExtendedSamplingParams,
    recent_tokens: &[u32],
    rng: &mut PhiloxRng,
) -> TreeVerificationResult {
    assert!(!tree.is_empty());
    assert_eq!(target_logits.len(), tree.len() * n_vocab);

    let n_drafted_primary = tree.iter().map(|n| n.depth).max().unwrap_or(0);
    let mut accepted_drafts = Vec::with_capacity(n_drafted_primary);
    let mut curr_node_idx = 0usize;

    loop {
        let node = &tree[curr_node_idx];
        let node_logits = &target_logits[curr_node_idx * n_vocab..(curr_node_idx + 1) * n_vocab];
        let mut p_dist = TopPDistribution::from_logits_ext(node_logits, params, recent_tokens);

        if node.children.is_empty() {
            let bonus_token = if params.is_greedy() {
                p_dist.argmax_token
            } else {
                p_dist.sample(rng)
            };
            return TreeVerificationResult {
                accepted_drafts,
                bonus_token,
                terminal_node_idx: curr_node_idx,
                n_drafted_primary,
            };
        }

        if params.is_greedy() {
            let mut matched_child = None;
            for &child_idx in &node.children {
                if tree[child_idx].token_id == p_dist.argmax_token {
                    matched_child = Some(child_idx);
                    break;
                }
            }
            if let Some(c_idx) = matched_child {
                accepted_drafts.push((tree[c_idx].token_id, c_idx));
                curr_node_idx = c_idx;
                continue;
            } else {
                return TreeVerificationResult {
                    accepted_drafts,
                    bonus_token: p_dist.argmax_token,
                    terminal_node_idx: curr_node_idx,
                    n_drafted_primary,
                };
            }
        }

        let mut accepted_child = None;
        for &child_idx in &node.children {
            let child = &tree[child_idx];
            let x_draft = child.token_id;
            let p_x = p_dist.prob(x_draft);
            let q_x = child.draft_prob.max(1e-12);

            let accept_prob = (p_x / q_x).min(1.0);
            let r = rng.next_f32();

            if r < accept_prob {
                accepted_child = Some(child_idx);
                break;
            } else {
                let mut residual_sum = 0.0f32;
                for item in &mut p_dist.items {
                    let q_item = if item.0 == x_draft {
                        q_x
                    } else {
                        child
                            .sibling_dist
                            .iter()
                            .find(|&&(id, _)| id == item.0)
                            .map(|&(_, qp)| qp)
                            .unwrap_or(0.0)
                    };
                    item.1 = (item.1 - q_item).max(0.0);
                    residual_sum += item.1;
                }

                if residual_sum > 1e-12 {
                    let inv_res = 1.0 / residual_sum;
                    for item in &mut p_dist.items {
                        item.1 *= inv_res;
                    }
                    p_dist.items.retain(|&(_, p)| p > 0.0);
                } else {
                    p_dist.items = vec![(p_dist.argmax_token, 1.0)];
                }
            }
        }

        if let Some(c_idx) = accepted_child {
            accepted_drafts.push((tree[c_idx].token_id, c_idx));
            curr_node_idx = c_idx;
        } else {
            let recovery_token = p_dist.sample(rng);
            return TreeVerificationResult {
                accepted_drafts,
                bonus_token: recovery_token,
                terminal_node_idx: curr_node_idx,
                n_drafted_primary,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_top_p_distribution_exactness() {
        let mut logits = vec![-20.0f32; 1024];
        logits[10] = 5.0;
        logits[20] = 4.0;
        logits[30] = 3.0;

        let dist = TopPDistribution::from_logits(&logits, 1.0, 0.95);
        assert_eq!(dist.argmax_token, 10);
        assert!(dist.items.len() <= 3);
        let sum_p: f32 = dist.items.iter().map(|x| x.1).sum();
        assert!((sum_p - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_top_k_and_repeat_penalty() {
        let mut logits = vec![-10.0f32; 64];
        logits[5] = 4.0;
        logits[10] = 3.8;
        logits[15] = 3.5;
        logits[20] = 3.2;

        // top_k = 2 restricts support strictly to {5, 10}
        let params_k = ExtendedSamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 2,
            repeat_penalty: 1.0,
            ..Default::default()
        };
        let dist_k = TopPDistribution::from_logits_ext(&logits, &params_k, &[]);
        assert_eq!(dist_k.items.len(), 2);
        assert_eq!(dist_k.items[0].0, 5);
        assert_eq!(dist_k.items[1].0, 10);
        let sum_p: f32 = dist_k.items.iter().map(|x| x.1).sum();
        assert!((sum_p - 1.0).abs() < 1e-5);

        // repeat_penalty = 1.5 penalizes token 5 (4.0 / 1.5 = 2.667 < 3.8), so argmax flips to 10!
        let params_rp = ExtendedSamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repeat_penalty: 1.5,
            repeat_last_n: 16,
            ..Default::default()
        };
        assert!(!params_rp.is_fast_gpu_greedy());
        let orig_5 = logits[5];
        let dist_rp = TopPDistribution::from_logits_ext_mut(&mut logits, &params_rp, &[5, 5, 5]);
        assert_eq!(dist_rp.argmax_token, 10);
        // Verify logits slice was cleanly restored after mutation!
        assert_eq!(logits[5], orig_5);
    }

    #[test]
    fn test_seed_determinism_with_top_k() {
        let mut logits = vec![0.0f32; 128];
        for i in 0..16 {
            logits[i] = 2.0 + (i as f32) * 0.05;
        }
        let params = ExtendedSamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 8,
            repeat_penalty: 1.1,
            repeat_last_n: 32,
            ..Default::default()
        };
        let mut rng_a = PhiloxRng::new(987654);
        let mut rng_b = PhiloxRng::new(987654);
        let dist = TopPDistribution::from_logits_ext(&logits, &params, &[15, 14]);
        let seq_a: Vec<u32> = (0..32).map(|_| dist.sample(&mut rng_a)).collect();
        let seq_b: Vec<u32> = (0..32).map(|_| dist.sample(&mut rng_b)).collect();
        assert_eq!(seq_a, seq_b);
    }

    #[test]
    fn test_rejection_sampling_100_percent_acceptance_when_p_equals_q() {
        let n_vocab = 64;
        let mut logits = vec![-15.0f32; n_vocab * 4];
        for pos in 0..4 {
            logits[pos * n_vocab + (pos + 1)] = 4.0;
            logits[pos * n_vocab + (pos + 2)] = 3.5;
        }

        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            use_rejection_sampling: true,
            p_min: 0.0,
        };

        let mut tree = Vec::new();
        for pos in 0..4 {
            let p_dist = TopPDistribution::from_logits(
                &logits[pos * n_vocab..(pos + 1) * n_vocab],
                params.temperature,
                params.top_p,
            );
            let chosen_tok = (pos + 1) as u32;
            let q_prob = p_dist.prob(chosen_tok);
            tree.push(DraftTreeNode {
                node_idx: pos,
                parent_idx: if pos == 0 { None } else { Some(pos - 1) },
                token_id: if pos == 0 { 0 } else { pos as u32 },
                depth: pos,
                draft_prob: q_prob,
                sibling_dist: p_dist.items.clone(),
                children: if pos < 3 { vec![pos + 1] } else { vec![] },
            });
            if pos > 0 {
                let parent_dist = TopPDistribution::from_logits(
                    &logits[(pos - 1) * n_vocab..pos * n_vocab],
                    params.temperature,
                    params.top_p,
                );
                tree[pos].draft_prob = parent_dist.prob(tree[pos].token_id);
                tree[pos].sibling_dist = parent_dist.items;
            }
        }

        let mut rng = PhiloxRng::new(42);
        let res = verify_speculative_tree_rejection(&tree, &logits, n_vocab, &params, &mut rng);
        assert_eq!(res.accepted_drafts.len(), 3);
        assert_eq!(res.total_emitted_tokens(), 4);
    }

    #[test]
    fn test_rejection_sampling_unbiased_target_distribution() {
        let n_vocab = 4;
        let logits = vec![2.0f32, 1.5, 0.5, -10.0, 1.0, 2.0, 0.0, -10.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            use_rejection_sampling: true,
            p_min: 0.0,
        };
        let target_p = TopPDistribution::from_logits(&logits[0..4], 1.0, 0.95);

        let q_dist = vec![(2u32, 0.80f32), (0u32, 0.20f32)];
        let mut counts = [0usize; 4];
        let mut rng = PhiloxRng::new(12345);
        let trials = 20_000;

        for _ in 0..trials {
            let r_draft = rng.next_f32();
            let (draft_tok, draft_q) = if r_draft < 0.80 { (2u32, 0.80f32) } else { (0u32, 0.20f32) };
            let tree = vec![
                DraftTreeNode {
                    node_idx: 0,
                    parent_idx: None,
                    token_id: 0,
                    depth: 0,
                    draft_prob: 1.0,
                    sibling_dist: vec![],
                    children: vec![1],
                },
                DraftTreeNode {
                    node_idx: 1,
                    parent_idx: Some(0),
                    token_id: draft_tok,
                    depth: 1,
                    draft_prob: draft_q,
                    sibling_dist: q_dist.clone(),
                    children: vec![],
                },
            ];
            let res = verify_speculative_tree_rejection(&tree, &logits, n_vocab, &params, &mut rng);
            let first_emitted = if let Some(&(tok, _)) = res.accepted_drafts.first() {
                tok
            } else {
                res.bonus_token
            };
            counts[first_emitted as usize] += 1;
        }

        for tok in 0..3 {
            let empirical = counts[tok] as f32 / trials as f32;
            let exact = target_p.prob(tok as u32);
            assert!(
                (empirical - exact).abs() < 0.015,
                "Token {}: empirical={} vs exact={}",
                tok,
                empirical,
                exact
            );
        }
    }

    #[test]
    fn test_top_p_one_avoids_full_vocab_sort_stall() {
        // Simulate a realistic 200K-vocab LLM logit vector with a peaked distribution + long tail.
        let n_vocab = 200_704usize;
        let mut logits = vec![-15.0f32; n_vocab];
        for i in 0..n_vocab {
            logits[i] = -10.0 - ((i % 97) as f32) * 0.2;
        }
        logits[42] = 18.0;
        logits[100] = 17.2;
        logits[200] = 16.5;
        logits[300] = 15.0;

        let params = ExtendedSamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            repeat_penalty: 1.0,
            ..Default::default()
        };
        let dist = TopPDistribution::from_logits_ext(&logits, &params, &[]);
        assert_eq!(dist.argmax_token, 42);
        assert!(
            dist.items.len() <= 64,
            "top_p=1.0 should not collect the entire 200K tail, got {} items",
            dist.items.len()
        );
        let sum_p: f32 = dist.items.iter().map(|&(_, p)| p).sum();
        assert!((sum_p - 1.0).abs() < 1e-4);

        let mut rng = PhiloxRng::new(7);
        let tok = sample_token_from_logits(&mut logits, &params, &[], &mut rng);
        assert!(matches!(tok, 42 | 100 | 200 | 300));
    }

    #[test]
    fn test_gpu_top256_sampler_exact_equivalence_and_fallbacks() {
        fn simulate_gpu_pack(logits: &[f32], params: &ExtendedSamplingParams) -> [u32; GPU_TOP256_ROW_WORDS] {
            let mut out = [0u32; GPU_TOP256_ROW_WORDS];
            let mut best_v = f32::NEG_INFINITY;
            let mut best_id = 0u32;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = i as u32;
                }
            }
            out[0] = best_v.to_bits();
            out[1] = best_id;
            let (temp, thresh_delta) = gpu_top256_row_params(params);
            if temp <= 1e-6 || !best_v.is_finite() {
                return out;
            }
            let inv_t = 1.0 / temp;
            let cutoff = best_v + thresh_delta;
            let mut sum_exp = 0.0f32;
            let mut count = 0u32;
            for (i, &v) in logits.iter().enumerate() {
                let scaled = (v - best_v) * inv_t;
                if scaled > -20.0 {
                    sum_exp += scaled.exp();
                    if v >= cutoff {
                        if (count as usize) < GPU_TOP256_CAP {
                            out[4 + count as usize] = i as u32;
                            out[4 + GPU_TOP256_CAP + count as usize] = v.to_bits();
                        }
                        count += 1;
                    }
                }
            }
            out[2] = sum_exp.to_bits();
            out[3] = count;
            out
        }

        // 1. Realistic peaked distribution across greedy, T=0.7/top_p=0.95, top_p=1.0, top_k=4
        let mut logits = vec![-12.0f32; 4096];
        for i in 0..4096 {
            logits[i] = -8.0 - ((i % 53) as f32) * 0.25;
        }
        logits[17] = 14.5;
        logits[99] = 14.1;
        logits[512] = 13.7;
        logits[1024] = 13.2;
        logits[2048] = 12.6;
        logits[3000] = 11.8;

        let configs = [
            ExtendedSamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                ..Default::default()
            },
            ExtendedSamplingParams {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 0,
                ..Default::default()
            },
            ExtendedSamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                ..Default::default()
            },
            ExtendedSamplingParams {
                temperature: 0.8,
                top_p: 0.95,
                top_k: 4,
                ..Default::default()
            },
        ];
        for cfg in configs {
            let packed = simulate_gpu_pack(&logits, &cfg);
            for seed in 1..=32u64 {
                let mut rng_cpu = PhiloxRng::new(seed);
                let mut rng_gpu = PhiloxRng::new(seed);
                let mut logits_copy = logits.clone();
                let tok_cpu = sample_token_from_logits(&mut logits_copy, &cfg, &[], &mut rng_cpu);
                let tok_gpu = sample_from_gpu_top256_row(&packed, &cfg, &mut rng_gpu)
                    .expect("expected exact fast path hit");
                assert_eq!(tok_cpu, tok_gpu, "mismatch for cfg={:?} seed={}", cfg, seed);
                assert_eq!(rng_cpu.next_u64(), rng_gpu.next_u64(), "RNG drift!");
            }
        }

        // 2. Flat 500-token tie distribution (>256 overflow) must return None WITHOUT advancing RNG!
        let mut flat = vec![-20.0f32; 1024];
        for v in flat.iter_mut().take(500) {
            *v = 5.0;
        }
        let cfg_flat = ExtendedSamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            ..Default::default()
        };
        let packed_flat = simulate_gpu_pack(&flat, &cfg_flat);
        assert!(packed_flat[3] > GPU_TOP256_CAP as u32);
        let mut rng_before = PhiloxRng::new(99);
        let expected_next = rng_before.clone().next_u64();
        assert!(sample_from_gpu_top256_row(&packed_flat, &cfg_flat, &mut rng_before).is_none());
        assert_eq!(rng_before.next_u64(), expected_next);

        // 3. Repeat penalty active must return None WITHOUT advancing RNG!
        let cfg_rep = ExtendedSamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            repeat_penalty: 1.15,
            repeat_last_n: 64,
            ..Default::default()
        };
        let packed_rep = simulate_gpu_pack(&logits, &cfg_rep);
        let mut rng_rep = PhiloxRng::new(123);
        let expected_rep = rng_rep.clone().next_u64();
        assert!(sample_from_gpu_top256_row(&packed_rep, &cfg_rep, &mut rng_rep).is_none());
        assert_eq!(rng_rep.next_u64(), expected_rep);
    }
}
