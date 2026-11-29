//! Engine-agnostic Paged KV Block Allocator (`page_size = 64`), Content-Addressed
//! Radix Prefix Tree, Cost-Weighted Leaf-First Evictor, Idle TTL Reaper, and
//! Bounded Host-RAM Recurrent Checkpoint Store.
//!
//! Shared identically by `Inkling-2-Mini`, `Qwen3.8-Flash-Next`, and future
//! backends (including MI300X `gfx942`). Zero external dependencies.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

/// Unified KV page size in tokens.
///
/// Aligns simultaneously with:
/// - FlashAttention KV tile size (1 `int32` block-table lookup per 64-token tile)
/// - Compact `256K` block tables (`262,144 / 64 = 4,096` entries = `16 KiB` / slot)
/// - `Qwen3.8-Flash-Next` `4x`-pooled Lightning Indexer (`64 / 4 = 16` pooled entries/page)
/// - Dual-architecture coalescing (RDNA 3.5 Wave32 `gfx1151` & CDNA 3 Wave64 `gfx942`)
pub const KV_PAGE_SIZE: usize = 64;

/// Seed for deterministic chained 64-bit KV page hashing.
pub const RADIX_HASH_SEED: u64 = 0x517C_C1B7_2722_0A95;

/// Default periodic recurrent checkpoint stride during long prefills (tokens).
pub const DEFAULT_CHECKPOINT_STRIDE_TOKENS: usize = 16_384;

/// Branch length threshold separating short one-off/subagent leaves from deep orchestrators.
pub const DEEP_BRANCH_TOKEN_THRESHOLD: usize = 32_768;

/// Unique identifier for a node in the Radix Prefix Tree.
pub type NodeId = u32;

/// Sentinel root node ID (depth = 0, holds no physical GPU page).
pub const RADIX_ROOT_ID: NodeId = 0;

/// Computes a fast, deterministic 64-bit chained hash for one full `KV_PAGE_SIZE` token page.
#[inline]
pub fn hash_kv_page(prev_hash: u64, page_tokens: &[u32]) -> u64 {
    debug_assert_eq!(page_tokens.len(), KV_PAGE_SIZE);
    let mut h = prev_hash ^ 0x9E37_79B9_7F4A_7C15;
    for &tok in page_tokens {
        h ^= (tok as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointKind {
    /// Captured at the end of system prompt + tools declaration (highest keep priority).
    SystemBoundary,
    /// Captured at the latest 64-token boundary of a completed turn.
    TurnEnd,
    /// Captured every `16,384` tokens during long prefill (lowest keep priority).
    Periodic,
}

impl CheckpointKind {
    #[inline]
    fn priority_rank(self) -> u8 {
        match self {
            Self::Periodic => 0,
            Self::TurnEnd => 1,
            Self::SystemBoundary => 2,
        }
    }
}

/// Opaque engine-owned serialized recurrent state captured at a page-aligned `NodeId`.
#[derive(Debug, Clone)]
pub struct RecurrentCheckpoint {
    pub node_id: NodeId,
    pub pos_tokens: usize,
    pub kind: CheckpointKind,
    pub data: Vec<u8>,
    pub last_used_at: Instant,
}

/// Bounded Host-RAM LRU store for hybrid recurrent state checkpoints (`sconv`+SWA or `DeltaNet`).
#[derive(Debug)]
pub struct RecurrentCheckpointStore {
    max_bytes: usize,
    used_bytes: usize,
    entries: HashMap<NodeId, RecurrentCheckpoint>,
    evictions_total: u64,
}

impl RecurrentCheckpointStore {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            evictions_total: 0,
        }
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn contains(&self, node_id: NodeId) -> bool {
        self.entries.contains_key(&node_id)
    }

    pub fn get_touch(&mut self, node_id: NodeId, now: Instant) -> Option<&RecurrentCheckpoint> {
        if let Some(entry) = self.entries.get_mut(&node_id) {
            entry.last_used_at = now;
        }
        self.entries.get(&node_id)
    }

    /// Inserts or updates a checkpoint, evicting lowest-priority LRU entries as needed so
    /// `used_bytes` never exceeds `max_bytes`. Returns `false` if a single checkpoint exceeds
    /// `max_bytes` (or `max_bytes == 0`).
    pub fn insert(
        &mut self,
        node_id: NodeId,
        pos_tokens: usize,
        kind: CheckpointKind,
        data: Vec<u8>,
        now: Instant,
    ) -> bool {
        let new_bytes = data.len();
        if self.max_bytes == 0 || new_bytes > self.max_bytes {
            return false;
        }

        if let Some(old) = self.entries.remove(&node_id) {
            self.used_bytes = self.used_bytes.saturating_sub(old.data.len());
        }

        while self.used_bytes + new_bytes > self.max_bytes {
            let victim = self.pick_eviction_victim();
            match victim {
                Some(vid) => {
                    if let Some(removed) = self.entries.remove(&vid) {
                        self.used_bytes = self.used_bytes.saturating_sub(removed.data.len());
                        self.evictions_total += 1;
                    }
                }
                None => break,
            }
        }

        if self.used_bytes + new_bytes > self.max_bytes {
            return false;
        }

        self.used_bytes += new_bytes;
        self.entries.insert(
            node_id,
            RecurrentCheckpoint {
                node_id,
                pos_tokens,
                kind,
                data,
                last_used_at: now,
            },
        );
        true
    }

    /// Removes a checkpoint when its owning Radix node is evicted (coupled eviction).
    pub fn remove_node(&mut self, node_id: NodeId) -> usize {
        if let Some(old) = self.entries.remove(&node_id) {
            let bytes = old.data.len();
            self.used_bytes = self.used_bytes.saturating_sub(bytes);
            bytes
        } else {
            0
        }
    }

    pub fn clear(&mut self) -> usize {
        let freed = self.used_bytes;
        self.entries.clear();
        self.used_bytes = 0;
        freed
    }

    fn pick_eviction_victim(&self) -> Option<NodeId> {
        // Evict lowest priority_rank first (`Periodic` -> `TurnEnd` -> `SystemBoundary`),
        // tie-breaking by oldest `last_used_at`, then shallowest `pos_tokens`.
        self.entries
            .values()
            .min_by(|a, b| {
                a.kind
                    .priority_rank()
                    .cmp(&b.kind.priority_rank())
                    .then_with(|| a.last_used_at.cmp(&b.last_used_at))
                    .then_with(|| a.pos_tokens.cmp(&b.pos_tokens))
                    .then_with(|| a.node_id.cmp(&b.node_id))
            })
            .map(|e| e.node_id)
    }
}

#[derive(Debug, Clone)]
pub struct RadixKvConfig {
    /// Total physical KV pages pre-allocated in the unified GPU pool.
    pub num_pages: usize,
    /// Exponent `alpha` in `evict_score = idle_seconds / unique_branch_tokens^alpha`.
    pub eviction_alpha: f64,
    /// Idle TTL for short unreferenced leaves (`< 32K` branch tokens).
    pub short_leaf_ttl: Duration,
    /// Idle TTL for deep unreferenced branches (`>= 32K` branch tokens).
    pub deep_branch_ttl: Duration,
    /// Maximum Host-RAM bytes reserved for recurrent checkpoints.
    pub ram_checkpoint_max_bytes: usize,
}

impl Default for RadixKvConfig {
    fn default() -> Self {
        Self {
            num_pages: 4096,
            eviction_alpha: 1.0,
            short_leaf_ttl: Duration::from_secs(300),
            deep_branch_ttl: Duration::from_secs(900),
            ram_checkpoint_max_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone)]
struct RadixNode {
    id: NodeId,
    parent: Option<NodeId>,
    children: Vec<NodeId>,
    /// Physical GPU KV page index (`u32::MAX` only for the virtual root).
    phys_page: u32,
    /// Depth in pages from root (`0` for root, `1` for tokens `[0..64)`).
    depth_pages: usize,
    /// Chained 64-bit hash up through this page.
    chained_hash: u64,
    /// Exact token contents for collision-free verification (empty for root).
    tokens: Vec<u32>,
    /// Number of currently running sequences pinning this page.
    ref_cnt: u32,
    /// Last time this page (or any descendant) was matched or extended.
    last_used_at: Instant,
    /// Optional client session tags (`prompt_cache_key` / `user`) for explicit purge.
    session_tags: HashSet<String>,
    /// Whether this node slot is currently live in the arena.
    alive: bool,
}

/// Result of matching a prompt against the Radix Prefix Tree.
#[derive(Debug, Clone)]
pub struct PrefixMatch {
    /// All matched Radix nodes from depth 1 up to `matched_pages`.
    pub matched_nodes: Vec<NodeId>,
    /// Physical GPU page IDs corresponding 1:1 with `matched_nodes`.
    pub matched_phys_pages: Vec<u32>,
    /// Deepest page count `<= matched_nodes.len()` that has a valid recurrent checkpoint
    /// (for hybrid engines, prefill resumes at `checkpoint_pages * KV_PAGE_SIZE`).
    pub checkpoint_pages: usize,
    /// Radix `NodeId` holding that deepest checkpoint (if `checkpoint_pages > 0`).
    pub checkpoint_node: Option<NodeId>,
}

impl PrefixMatch {
    #[inline]
    pub fn matched_tokens(&self) -> usize {
        self.matched_nodes.len() * KV_PAGE_SIZE
    }

    #[inline]
    pub fn resumable_tokens(&self) -> usize {
        self.checkpoint_pages * KV_PAGE_SIZE
    }
}

/// Live telemetry snapshot exposed by `/v1/metrics`.
#[derive(Debug, Clone, Default)]
pub struct KvPoolMetrics {
    pub page_size: usize,
    pub pages_total: usize,
    pub pages_free: usize,
    pub pages_used: usize,
    pub pages_pinned: usize,
    pub pages_cached_unpinned: usize,
    pub pages_private: usize,
    pub radix_nodes: usize,
    pub radix_leaves: usize,
    pub prefix_tokens_matched_total: u64,
    pub prefix_tokens_requested_total: u64,
    pub evictions_total: u64,
    pub ttl_reaps_total: u64,
    pub session_purges_total: u64,
    pub ram_checkpoints_count: usize,
    pub ram_checkpoints_bytes: usize,
    pub ram_checkpoints_max_bytes: usize,
    pub ram_checkpoint_evictions_total: u64,
}

impl KvPoolMetrics {
    pub fn prefix_hit_rate(&self) -> f64 {
        if self.prefix_tokens_requested_total == 0 {
            0.0
        } else {
            self.prefix_tokens_matched_total as f64 / self.prefix_tokens_requested_total as f64
        }
    }

    pub fn utilization(&self) -> f64 {
        if self.pages_total == 0 {
            0.0
        } else {
            self.pages_used as f64 / self.pages_total as f64
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PurgeStats {
    pub pages_freed: usize,
    pub ram_bytes_freed: usize,
}

/// Tracks the exact GPU KV pages currently held by one active (running) sequence.
#[derive(Debug, Clone, Default)]
pub struct SequencePageTable {
    /// Committed full `64`-token Radix nodes pinned (`ref_cnt += 1`) by this sequence.
    pub radix_nodes: Vec<NodeId>,
    /// Physical page IDs for every logical page `0..block_table.len()` (`radix_nodes` followed
    /// by any uncommitted private pages being filled during prefill/decode).
    pub block_table: Vec<u32>,
    /// Private uncommitted physical pages owned exclusively by this sequence (e.g., partial
    /// trailing `< 64` token page or newly allocated pages awaiting `commit_page`).
    pub private_pages: Vec<u32>,
}

impl SequencePageTable {
    #[inline]
    pub fn num_pages(&self) -> usize {
        self.block_table.len()
    }

    #[inline]
    pub fn num_committed_pages(&self) -> usize {
        self.radix_nodes.len()
    }

    #[inline]
    pub fn capacity_tokens(&self) -> usize {
        self.block_table.len() * KV_PAGE_SIZE
    }
}

/// Unified GPU Paged KV Pool + Content-Addressed Radix Prefix Tree + Coupled RAM Checkpoints.
#[derive(Debug)]
pub struct RadixKvPool {
    cfg: RadixKvConfig,
    free_pages: Vec<u32>,
    nodes: Vec<RadixNode>,
    free_node_ids: Vec<NodeId>,
    /// Fast `(parent_id, chained_hash) -> Vec<NodeId>` lookup table for O(1) child lookup.
    child_index: HashMap<(NodeId, u64), Vec<NodeId>>,
    /// Active leaf nodes (`alive && id != RADIX_ROOT_ID && children.is_empty()`).
    leaves: HashSet<NodeId>,
    /// Number of currently live Radix nodes (excluding virtual root).
    live_radix_nodes: usize,
    /// Number of currently pinned Radix nodes (`ref_cnt > 0`).
    pinned_radix_nodes: usize,
    /// Number of currently allocated private (uncommitted) pages held by active sequences.
    private_pages_active: usize,
    /// Bounded Host-RAM recurrent checkpoint store (coupled eviction).
    pub checkpoints: RecurrentCheckpointStore,
    /// Monotonic telemetry counters.
    prefix_tokens_matched_total: u64,
    prefix_tokens_requested_total: u64,
    evictions_total: u64,
    ttl_reaps_total: u64,
    session_purges_total: u64,
}

impl RadixKvPool {
    pub fn new(cfg: RadixKvConfig) -> Self {
        let num_pages = cfg.num_pages;
        // Reverse order so `pop()` hands out pages `0, 1, 2, ...` deterministically.
        let mut free_pages = Vec::with_capacity(num_pages);
        for p in (0..num_pages as u32).rev() {
            free_pages.push(p);
        }

        let now = Instant::now();
        let root = RadixNode {
            id: RADIX_ROOT_ID,
            parent: None,
            children: Vec::new(),
            phys_page: u32::MAX,
            depth_pages: 0,
            chained_hash: RADIX_HASH_SEED,
            tokens: Vec::new(),
            ref_cnt: 0,
            last_used_at: now,
            session_tags: HashSet::new(),
            alive: true,
        };

        let checkpoints = RecurrentCheckpointStore::new(cfg.ram_checkpoint_max_bytes);
        Self {
            cfg,
            free_pages,
            nodes: vec![root],
            free_node_ids: Vec::new(),
            child_index: HashMap::new(),
            leaves: HashSet::new(),
            live_radix_nodes: 0,
            pinned_radix_nodes: 0,
            private_pages_active: 0,
            checkpoints,
            prefix_tokens_matched_total: 0,
            prefix_tokens_requested_total: 0,
            evictions_total: 0,
            ttl_reaps_total: 0,
            session_purges_total: 0,
        }
    }

    #[inline]
    pub fn num_pages(&self) -> usize {
        self.cfg.num_pages
    }

    #[inline]
    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    #[inline]
    pub fn evictable_page_count(&self) -> usize {
        self.live_radix_nodes.saturating_sub(self.pinned_radix_nodes)
    }

    /// Number of pages that can be obtained immediately (free + unpinned Radix pages).
    #[inline]
    pub fn available_page_count(&self) -> usize {
        self.free_pages.len() + self.evictable_page_count()
    }

    /// Number of pages strictly pinned by active sequences (`pinned_radix + private`).
    #[inline]
    pub fn active_pinned_pages(&self) -> usize {
        self.pinned_radix_nodes + self.private_pages_active
    }

    /// Fraction of total pool strictly pinned by running sequences (`[0.0, 1.0]`).
    #[inline]
    pub fn pinned_utilization(&self) -> f64 {
        if self.cfg.num_pages == 0 {
            1.0
        } else {
            self.active_pinned_pages() as f64 / self.cfg.num_pages as f64
        }
    }

    /// Matches the longest exact page-aligned prefix of `tokens` in the Radix tree.
    ///
    /// Leaves at least `1` token unmatched so callers always evaluate the final prompt token
    /// to obtain next-token logits.
    pub fn match_prefix(&self, tokens: &[u32], require_checkpoint: bool) -> PrefixMatch {
        let max_pages = tokens.len().saturating_sub(1) / KV_PAGE_SIZE;
        let mut matched_nodes = Vec::with_capacity(max_pages.min(256));
        let mut matched_phys_pages = Vec::with_capacity(max_pages.min(256));
        let mut checkpoint_pages = 0usize;
        let mut checkpoint_node = None;

        let mut curr = RADIX_ROOT_ID;
        let mut prev_hash = RADIX_HASH_SEED;

        for page_idx in 0..max_pages {
            let slice = &tokens[page_idx * KV_PAGE_SIZE..(page_idx + 1) * KV_PAGE_SIZE];
            let h = hash_kv_page(prev_hash, slice);
            let Some(child_id) = self.find_child(curr, h, slice) else {
                break;
            };
            let node = &self.nodes[child_id as usize];
            matched_nodes.push(child_id);
            matched_phys_pages.push(node.phys_page);
            if !require_checkpoint || self.checkpoints.contains(child_id) {
                checkpoint_pages = page_idx + 1;
                checkpoint_node = Some(child_id);
            }
            curr = child_id;
            prev_hash = h;
        }

        PrefixMatch {
            matched_nodes,
            matched_phys_pages,
            checkpoint_pages,
            checkpoint_node,
        }
    }

    /// Pins a matched prefix (`nodes[..pages_to_pin]`) into a new `SequencePageTable`,
    /// touching timestamps and optional `session_key` tags.
    pub fn pin_prefix(
        &mut self,
        m: &PrefixMatch,
        pages_to_pin: usize,
        prompt_len: usize,
        session_key: Option<&str>,
        now: Instant,
    ) -> SequencePageTable {
        let n = pages_to_pin.min(m.matched_nodes.len());
        self.prefix_tokens_requested_total += prompt_len as u64;
        self.prefix_tokens_matched_total += (n * KV_PAGE_SIZE) as u64;

        let mut table = SequencePageTable {
            radix_nodes: Vec::with_capacity(n + 16),
            block_table: Vec::with_capacity(n + 16),
            private_pages: Vec::new(),
        };

        for &nid in &m.matched_nodes[..n] {
            let node = &mut self.nodes[nid as usize];
            debug_assert!(node.alive);
            if node.ref_cnt == 0 {
                self.pinned_radix_nodes += 1;
            }
            node.ref_cnt += 1;
            node.last_used_at = now;
            if let Some(tag) = session_key {
                if !tag.is_empty() {
                    node.session_tags.insert(tag.to_string());
                }
            }
            table.radix_nodes.push(nid);
            table.block_table.push(node.phys_page);
        }

        table
    }

    /// Allocates one private physical GPU KV page for an active sequence, evicting the
    /// highest-score unreferenced Radix leaf if the free list is empty.
    ///
    /// Returns `None` only if 100% of physical pages are actively pinned (`ref_cnt > 0` or
    /// private), signaling the scheduler to preempt or defer.
    pub fn alloc_private_page(&mut self, table: &mut SequencePageTable, now: Instant) -> Option<u32> {
        let phys = self.alloc_raw_page(now)?;
        self.private_pages_active += 1;
        table.private_pages.push(phys);
        table.block_table.push(phys);
        Some(phys)
    }

    /// Ensures `table` has enough allocated physical pages to cover `target_tokens` tokens.
    /// Returns `Err(())` without leaking partial allocations if the pool cannot supply them.
    pub fn ensure_capacity_for_tokens(
        &mut self,
        table: &mut SequencePageTable,
        target_tokens: usize,
        now: Instant,
    ) -> Result<(), ()> {
        let needed_pages = target_tokens.div_ceil(KV_PAGE_SIZE);
        if table.block_table.len() >= needed_pages {
            return Ok(());
        }
        let add = needed_pages - table.block_table.len();
        if self.available_page_count() < add {
            return Err(());
        }
        let mut allocated = Vec::with_capacity(add);
        for _ in 0..add {
            match self.alloc_raw_page(now) {
                Some(p) => allocated.push(p),
                None => {
                    for p in allocated {
                        self.free_pages.push(p);
                    }
                    return Err(());
                }
            }
        }
        self.private_pages_active += allocated.len();
        for p in allocated {
            table.private_pages.push(p);
            table.block_table.push(p);
        }
        Ok(())
    }

    /// Commits the next full `KV_PAGE_SIZE`-token private page in `table` (at logical index
    /// `table.radix_nodes.len()`) into the Content-Addressed Radix Prefix Tree.
    ///
    /// If an identical page already exists under the parent Radix node (e.g., two parallel
    /// subagents concurrently prefilled the same shared prefix), deduplicates cleanly:
    /// pins the existing shared Radix node, updates `table.block_table[logical_idx]` to point
    /// to the shared physical page, and immediately frees the duplicate private page!
    ///
    /// Returns the committed `NodeId`.
    pub fn commit_next_full_page(
        &mut self,
        table: &mut SequencePageTable,
        page_tokens: &[u32],
        session_key: Option<&str>,
        now: Instant,
    ) -> Result<NodeId, String> {
        if page_tokens.len() != KV_PAGE_SIZE {
            return Err(format!(
                "commit_next_full_page requires exactly {} tokens, got {}",
                KV_PAGE_SIZE,
                page_tokens.len()
            ));
        }
        let logical_idx = table.radix_nodes.len();
        if logical_idx >= table.block_table.len() || table.private_pages.is_empty() {
            return Err(format!(
                "No private page available to commit at logical page {}",
                logical_idx
            ));
        }

        let phys_page = table.private_pages.remove(0);
        debug_assert_eq!(table.block_table[logical_idx], phys_page);
        self.private_pages_active = self.private_pages_active.saturating_sub(1);

        let parent_id = table.radix_nodes.last().copied().unwrap_or(RADIX_ROOT_ID);
        let parent_hash = self.nodes[parent_id as usize].chained_hash;
        let h = hash_kv_page(parent_hash, page_tokens);

        // Deduplicate if another sequence already committed the identical page under `parent_id`.
        if let Some(existing_id) = self.find_child(parent_id, h, page_tokens) {
            self.free_pages.push(phys_page);
            let existing_phys = {
                let node = &mut self.nodes[existing_id as usize];
                if node.ref_cnt == 0 {
                    self.pinned_radix_nodes += 1;
                }
                node.ref_cnt += 1;
                node.last_used_at = now;
                if let Some(tag) = session_key {
                    if !tag.is_empty() {
                        node.session_tags.insert(tag.to_string());
                    }
                }
                node.phys_page
            };
            self.touch_ancestors(parent_id, now);
            table.radix_nodes.push(existing_id);
            table.block_table[logical_idx] = existing_phys;
            return Ok(existing_id);
        }

        // Insert a brand-new Radix node owning `phys_page` with `ref_cnt = 1`.
        let depth_pages = self.nodes[parent_id as usize].depth_pages + 1;
        let mut session_tags = HashSet::new();
        if let Some(tag) = session_key {
            if !tag.is_empty() {
                session_tags.insert(tag.to_string());
            }
        }
        let new_id = self.alloc_node(RadixNode {
            id: 0, // filled in by alloc_node
            parent: Some(parent_id),
            children: Vec::new(),
            phys_page,
            depth_pages,
            chained_hash: h,
            tokens: page_tokens.to_vec(),
            ref_cnt: 1,
            last_used_at: now,
            session_tags,
            alive: true,
        });

        self.nodes[parent_id as usize].children.push(new_id);
        self.leaves.remove(&parent_id);
        self.leaves.insert(new_id);
        self.child_index
            .entry((parent_id, h))
            .or_default()
            .push(new_id);
        self.live_radix_nodes += 1;
        self.pinned_radix_nodes += 1;
        self.touch_ancestors(parent_id, now);

        table.radix_nodes.push(new_id);
        Ok(new_id)
    }

    /// Releases a finished, cancelled, or preempted sequence's `SequencePageTable`.
    ///
    /// - Every private (uncommitted trailing `< 64`-token) page is returned immediately to
    ///   `free_pages` (zero leaks!).
    /// - Every committed Radix node has `ref_cnt` decremented by 1 and its `last_used_at`
    ///   refreshed so reusable prefix pages stay warm in cache until evicted.
    pub fn release_sequence(&mut self, table: &mut SequencePageTable, now: Instant) {
        for phys in table.private_pages.drain(..) {
            self.private_pages_active = self.private_pages_active.saturating_sub(1);
            self.free_pages.push(phys);
        }
        for nid in table.radix_nodes.drain(..) {
            let node = &mut self.nodes[nid as usize];
            debug_assert!(node.alive && node.ref_cnt > 0);
            node.ref_cnt = node.ref_cnt.saturating_sub(1);
            node.last_used_at = now;
            if node.ref_cnt == 0 {
                self.pinned_radix_nodes = self.pinned_radix_nodes.saturating_sub(1);
            }
        }
        table.block_table.clear();
    }

    /// Stores a Host-RAM recurrent checkpoint on a committed Radix node.
    pub fn store_checkpoint(
        &mut self,
        node_id: NodeId,
        kind: CheckpointKind,
        data: Vec<u8>,
        now: Instant,
    ) -> bool {
        let Some(node) = self.nodes.get(node_id as usize) else {
            return false;
        };
        if !node.alive || node_id == RADIX_ROOT_ID {
            return false;
        }
        let pos_tokens = node.depth_pages * KV_PAGE_SIZE;
        self.checkpoints.insert(node_id, pos_tokens, kind, data, now)
    }

    /// Retrieves a stored Host-RAM recurrent checkpoint for `node_id`.
    pub fn get_checkpoint(&mut self, node_id: NodeId, now: Instant) -> Option<&[u8]> {
        self.checkpoints
            .get_touch(node_id, now)
            .map(|c| c.data.as_slice())
    }

    /// Evicts one unreferenced (`ref_cnt == 0`) leaf page using the cost-weighted score:
    ///
    /// `evict_score(leaf) = idle_seconds / unique_branch_tokens^alpha`
    ///
    /// Guarantees that sleeping deep orchestrator sessions (e.g., 200K Hermes parent) are
    /// protected while short finished subagents / one-off requests are harvested first.
    /// Internal shared nodes are NEVER evicted while any child leaf exists.
    pub fn evict_one_leaf(&mut self, now: Instant) -> Option<u32> {
        let victim = self.pick_highest_score_evictable_leaf(now)?;
        let (phys, _) = self.remove_leaf_node(victim);
        self.evictions_total += 1;
        Some(phys)
    }

    /// Proactively reaps unreferenced leaves whose idle age exceeds `short_leaf_ttl` (for
    /// branches `< 32K` tokens) or `deep_branch_ttl` (for branches `>= 32K` tokens).
    ///
    /// Cascades upward while freed ancestors remain unreferenced leaves past their TTL.
    pub fn reap_idle(&mut self, now: Instant) -> PurgeStats {
        let mut stats = PurgeStats::default();
        loop {
            let mut expired: Vec<NodeId> = Vec::new();
            for &leaf_id in &self.leaves {
                let node = &self.nodes[leaf_id as usize];
                if !node.alive || node.ref_cnt > 0 || !node.children.is_empty() {
                    continue;
                }
                let idle = now.saturating_duration_since(node.last_used_at);
                let branch_tokens = self.unique_branch_pages(leaf_id) * KV_PAGE_SIZE;
                let ttl = if branch_tokens >= DEEP_BRANCH_TOKEN_THRESHOLD {
                    self.cfg.deep_branch_ttl
                } else {
                    self.cfg.short_leaf_ttl
                };
                if idle >= ttl {
                    expired.push(leaf_id);
                }
            }
            if expired.is_empty() {
                break;
            }
            // Deterministic eviction order for tests and metrics.
            expired.sort_unstable();
            for leaf_id in expired {
                if self.is_evictable_leaf(leaf_id) {
                    let (phys, ram_freed) = self.remove_leaf_node(leaf_id);
                    self.free_pages.push(phys);
                    stats.pages_freed += 1;
                    stats.ram_bytes_freed += ram_freed;
                    self.ttl_reaps_total += 1;
                }
            }
        }
        stats
    }

    /// Explicitly purges all unreferenced Radix leaves tagged with `session_key` (cascading up
    /// through single-child ancestors tagged exclusively with `session_key`). Never disturbs
    /// pages actively pinned (`ref_cnt > 0`) or shared with other sessions!
    pub fn purge_session(&mut self, session_key: &str) -> PurgeStats {
        let mut stats = PurgeStats::default();
        if session_key.is_empty() {
            return stats;
        }
        loop {
            let mut targets: Vec<NodeId> = Vec::new();
            for &leaf_id in &self.leaves {
                let node = &self.nodes[leaf_id as usize];
                if !node.alive || node.ref_cnt > 0 || !node.children.is_empty() {
                    continue;
                }
                if node.session_tags.contains(session_key) && node.session_tags.len() == 1 {
                    targets.push(leaf_id);
                }
            }
            if targets.is_empty() {
                break;
            }
            targets.sort_unstable();
            for leaf_id in targets {
                if self.is_evictable_leaf(leaf_id) {
                    let (phys, ram_freed) = self.remove_leaf_node(leaf_id);
                    self.free_pages.push(phys);
                    stats.pages_freed += 1;
                    stats.ram_bytes_freed += ram_freed;
                }
            }
        }
        // Detach `session_key` from any remaining shared ancestor nodes so later purges stay exact.
        for node in &mut self.nodes {
            if node.alive {
                node.session_tags.remove(session_key);
            }
        }
        if stats.pages_freed > 0 {
            self.session_purges_total += 1;
        }
        stats
    }

    /// Erases all unreferenced (`ref_cnt == 0`) Radix pages and their RAM checkpoints.
    /// Returns the number of GPU pages freed.
    pub fn clear_unreferenced(&mut self) -> PurgeStats {
        let mut stats = PurgeStats::default();
        loop {
            let targets: Vec<NodeId> = self
                .leaves
                .iter()
                .copied()
                .filter(|&id| self.is_evictable_leaf(id))
                .collect();
            if targets.is_empty() {
                break;
            }
            for leaf_id in targets {
                if self.is_evictable_leaf(leaf_id) {
                    let (phys, ram_freed) = self.remove_leaf_node(leaf_id);
                    self.free_pages.push(phys);
                    stats.pages_freed += 1;
                    stats.ram_bytes_freed += ram_freed;
                }
            }
        }
        stats
    }

    /// Returns a live telemetry snapshot for `/v1/metrics`.
    pub fn metrics(&self) -> KvPoolMetrics {
        let pages_total = self.cfg.num_pages;
        let pages_free = self.free_pages.len();
        let pages_used = pages_total.saturating_sub(pages_free);
        let pages_pinned = self.pinned_radix_nodes + self.private_pages_active;
        let pages_cached_unpinned = self.live_radix_nodes.saturating_sub(self.pinned_radix_nodes);
        KvPoolMetrics {
            page_size: KV_PAGE_SIZE,
            pages_total,
            pages_free,
            pages_used,
            pages_pinned,
            pages_cached_unpinned,
            pages_private: self.private_pages_active,
            radix_nodes: self.live_radix_nodes,
            radix_leaves: self.leaves.len(),
            prefix_tokens_matched_total: self.prefix_tokens_matched_total,
            prefix_tokens_requested_total: self.prefix_tokens_requested_total,
            evictions_total: self.evictions_total,
            ttl_reaps_total: self.ttl_reaps_total,
            session_purges_total: self.session_purges_total,
            ram_checkpoints_count: self.checkpoints.len(),
            ram_checkpoints_bytes: self.checkpoints.used_bytes(),
            ram_checkpoints_max_bytes: self.checkpoints.max_bytes(),
            ram_checkpoint_evictions_total: self.checkpoints.evictions_total,
        }
    }

    /// Internal invariant checker (used in tests and assertions) ensuring zero page leaks.
    pub fn verify_invariants(&self) -> Result<(), String> {
        let accounted = self.free_pages.len() + self.live_radix_nodes + self.private_pages_active;
        if accounted != self.cfg.num_pages {
            return Err(format!(
                "Page accounting mismatch: free({}) + radix({}) + private({}) = {} != total({})",
                self.free_pages.len(),
                self.live_radix_nodes,
                self.private_pages_active,
                accounted,
                self.cfg.num_pages
            ));
        }
        let mut seen = vec![false; self.cfg.num_pages];
        for &p in &self.free_pages {
            let idx = p as usize;
            if idx >= self.cfg.num_pages || seen[idx] {
                return Err(format!("Duplicate or out-of-range free page {}", p));
            }
            seen[idx] = true;
        }
        let mut actual_live = 0usize;
        let mut actual_pinned = 0usize;
        for node in self.nodes.iter().skip(1) {
            if !node.alive {
                continue;
            }
            actual_live += 1;
            if node.ref_cnt > 0 {
                actual_pinned += 1;
            }
            let idx = node.phys_page as usize;
            if idx >= self.cfg.num_pages || seen[idx] {
                return Err(format!(
                    "Duplicate or out-of-range radix page {} on node {}",
                    node.phys_page, node.id
                ));
            }
            seen[idx] = true;
            if node.children.is_empty() && !self.leaves.contains(&node.id) {
                return Err(format!("Leaf node {} missing from leaves set", node.id));
            }
            if !node.children.is_empty() && self.leaves.contains(&node.id) {
                return Err(format!("Non-leaf node {} present in leaves set", node.id));
            }
        }
        if actual_live != self.live_radix_nodes {
            return Err(format!(
                "live_radix_nodes mismatch: {} vs {}",
                self.live_radix_nodes, actual_live
            ));
        }
        if actual_pinned != self.pinned_radix_nodes {
            return Err(format!(
                "pinned_radix_nodes mismatch: {} vs {}",
                self.pinned_radix_nodes, actual_pinned
            ));
        }
        // Verify zero orphaned checkpoints (every checkpoint must belong to an alive node).
        for &cid in self.checkpoints.entries.keys() {
            let alive = self
                .nodes
                .get(cid as usize)
                .map(|n| n.alive && cid != RADIX_ROOT_ID)
                .unwrap_or(false);
            if !alive {
                return Err(format!("Orphaned RAM checkpoint on dead node {}", cid));
            }
        }
        Ok(())
    }

    // ---- Private helpers ----

    fn alloc_raw_page(&mut self, now: Instant) -> Option<u32> {
        if let Some(p) = self.free_pages.pop() {
            return Some(p);
        }
        self.evict_one_leaf(now)
    }

    fn alloc_node(&mut self, mut node: RadixNode) -> NodeId {
        if let Some(id) = self.free_node_ids.pop() {
            node.id = id;
            self.nodes[id as usize] = node;
            id
        } else {
            let id = self.nodes.len() as NodeId;
            node.id = id;
            self.nodes.push(node);
            id
        }
    }

    fn find_child(&self, parent: NodeId, chained_hash: u64, page_tokens: &[u32]) -> Option<NodeId> {
        let bucket = self.child_index.get(&(parent, chained_hash))?;
        for &cid in bucket {
            let node = &self.nodes[cid as usize];
            if node.alive && node.tokens.as_slice() == page_tokens {
                return Some(cid);
            }
        }
        None
    }

    #[inline]
    fn is_evictable_leaf(&self, node_id: NodeId) -> bool {
        if node_id == RADIX_ROOT_ID {
            return false;
        }
        let Some(node) = self.nodes.get(node_id as usize) else {
            return false;
        };
        node.alive && node.ref_cnt == 0 && node.children.is_empty()
    }

    fn touch_ancestors(&mut self, start: NodeId, now: Instant) {
        let mut curr = start;
        while curr != RADIX_ROOT_ID {
            let node = &mut self.nodes[curr as usize];
            node.last_used_at = now;
            match node.parent {
                Some(p) => curr = p,
                None => break,
            }
        }
    }

    /// Counts the unique unshared suffix pages belonging exclusively to `leaf_id`'s branch
    /// (walking upward until reaching a branching ancestor with `children.len() > 1` or root).
    fn unique_branch_pages(&self, leaf_id: NodeId) -> usize {
        let mut count = 0usize;
        let mut curr = leaf_id;
        while curr != RADIX_ROOT_ID {
            let node = &self.nodes[curr as usize];
            if !node.alive {
                break;
            }
            count += 1;
            let Some(parent_id) = node.parent else {
                break;
            };
            if parent_id == RADIX_ROOT_ID {
                break;
            }
            let parent = &self.nodes[parent_id as usize];
            if parent.children.len() > 1 || parent.ref_cnt > 0 {
                break;
            }
            curr = parent_id;
        }
        count.max(1)
    }

    fn pick_highest_score_evictable_leaf(&self, now: Instant) -> Option<NodeId> {
        let alpha = self.cfg.eviction_alpha;
        let ttl_secs = self.cfg.short_leaf_ttl.as_secs_f64().max(1.0);
        let mut best_id: Option<NodeId> = None;
        let mut best_score = f64::NEG_INFINITY;
        let mut best_branch_pages = usize::MAX;

        for &leaf_id in &self.leaves {
            let node = &self.nodes[leaf_id as usize];
            if !node.alive || node.ref_cnt > 0 || !node.children.is_empty() {
                continue;
            }
            // Dampened idle weight:
            //   age_weight = 1 + ln(1 + idle / 10s) + (idle / short_leaf_ttl)^2
            // - Equal-size sessions still evict strictly in LRU order.
            // - A sleeping deep orchestrator (e.g. 200K parent idle 120s) stays 3x-5x safer
            //   than recently finished short subagents (15K-30K idle 1s-10s).
            // - Genuinely abandoned deep sessions (> 2x-3x TTL) smoothly rise and yield.
            let idle_secs = now
                .saturating_duration_since(node.last_used_at)
                .as_secs_f64()
                .max(0.0);
            let ttl_ratio = idle_secs / ttl_secs;
            let age_weight = 1.0 + (1.0 + idle_secs / 10.0).ln() + ttl_ratio * ttl_ratio;
            let branch_pages = self.unique_branch_pages(leaf_id);
            let branch_tokens = (branch_pages * KV_PAGE_SIZE) as f64;
            let denom = branch_tokens.powf(alpha).max(1.0);
            let score = age_weight / denom;

            let is_better = score > best_score
                || ((score - best_score).abs() <= 1e-15
                    && (branch_pages < best_branch_pages
                        || (branch_pages == best_branch_pages && Some(leaf_id) < best_id)));
            if is_better {
                best_id = Some(leaf_id);
                best_score = score;
                best_branch_pages = branch_pages;
            }
        }

        best_id
    }

    fn remove_leaf_node(&mut self, leaf_id: NodeId) -> (u32, usize) {
        debug_assert!(self.is_evictable_leaf(leaf_id));
        let (parent_id, phys_page, chained_hash) = {
            let node = &mut self.nodes[leaf_id as usize];
            node.alive = false;
            node.tokens.clear();
            node.session_tags.clear();
            (node.parent.unwrap_or(RADIX_ROOT_ID), node.phys_page, node.chained_hash)
        };

        self.leaves.remove(&leaf_id);
        self.live_radix_nodes = self.live_radix_nodes.saturating_sub(1);
        self.free_node_ids.push(leaf_id);

        // Coupled eviction: immediately drop any Host-RAM checkpoint attached to this Radix node.
        let ram_freed = self.checkpoints.remove_node(leaf_id);

        if let Some(bucket) = self.child_index.get_mut(&(parent_id, chained_hash)) {
            bucket.retain(|&id| id != leaf_id);
            if bucket.is_empty() {
                self.child_index.remove(&(parent_id, chained_hash));
            }
        }

        let parent = &mut self.nodes[parent_id as usize];
        parent.children.retain(|&id| id != leaf_id);
        if parent_id != RADIX_ROOT_ID && parent.children.is_empty() {
            self.leaves.insert(parent_id);
        }

        (phys_page, ram_freed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tokens(prefix: &[u32], seed: u32, len: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(len);
        out.extend_from_slice(&prefix[..prefix.len().min(len)]);
        let mut x = seed.wrapping_mul(2654435761) ^ 0xA5A5_5A5A;
        while out.len() < len {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            out.push(1000 + (x % 150_000));
        }
        out
    }

    fn commit_prompt(
        pool: &mut RadixKvPool,
        tokens: &[u32],
        session_key: Option<&str>,
        sys_boundary_pages: usize,
        store_ckpts: bool,
        now: Instant,
    ) -> SequencePageTable {
        let m = pool.match_prefix(tokens, store_ckpts);
        let pin_pages = if store_ckpts {
            m.checkpoint_pages
        } else {
            m.matched_nodes.len()
        };
        let mut tbl = pool.pin_prefix(&m, pin_pages, tokens.len(), session_key, now);
        let full_pages = tokens.len() / KV_PAGE_SIZE;
        pool.ensure_capacity_for_tokens(&mut tbl, tokens.len(), now)
            .expect("pool should have capacity");
        for p in pin_pages..full_pages {
            let slice = &tokens[p * KV_PAGE_SIZE..(p + 1) * KV_PAGE_SIZE];
            let nid = pool
                .commit_next_full_page(&mut tbl, slice, session_key, now)
                .unwrap();
            if store_ckpts && (p + 1 == sys_boundary_pages || p + 1 == full_pages) {
                let kind = if p + 1 == sys_boundary_pages {
                    CheckpointKind::SystemBoundary
                } else {
                    CheckpointKind::TurnEnd
                };
                assert!(pool.store_checkpoint(nid, kind, vec![7u8; 1024], now));
            }
        }
        tbl
    }

    #[test]
    fn test_radix_zero_copy_prefix_sharing_and_zero_leak_release() {
        let mut pool = RadixKvPool::new(RadixKvConfig {
            num_pages: 64,
            ..Default::default()
        });
        let t0 = Instant::now();

        // Shared 4-page (256-token) system prompt + tool schema.
        let sys_prefix = make_tokens(&[], 1, 256);

        // 1 parent + 4 subagents share the exact same 256-token prefix, each adding 2 unique pages.
        let parent_tokens = make_tokens(&sys_prefix, 10, 256 + 128 + 13);
        let mut parent_tbl = commit_prompt(&mut pool, &parent_tokens, Some("parent"), 4, true, t0);

        let mut sub_tbls = Vec::new();
        for s in 0..4u32 {
            let sub_toks = make_tokens(&sys_prefix, 100 + s, 256 + 128 + 7);
            let tbl = commit_prompt(
                &mut pool,
                &sub_toks,
                Some(&format!("sub-{}", s)),
                4,
                true,
                t0 + Duration::from_secs(1),
            );
            // First 4 physical pages MUST be identical to parent's physical pages (zero-copy!).
            assert_eq!(&tbl.block_table[..4], &parent_tbl.block_table[..4]);
            sub_tbls.push(tbl);
        }

        let m = pool.metrics();
        // 4 shared prefix pages + 5 * 2 unique committed pages = 14 radix pages + 5 private tail pages.
        assert_eq!(m.radix_nodes, 14);
        assert_eq!(m.pages_private, 5);
        assert_eq!(m.pages_pinned, 19);
        pool.verify_invariants().unwrap();

        // Release all 4 subagents and parent -> pinned + private must drop cleanly to 0!
        for mut st in sub_tbls {
            pool.release_sequence(&mut st, t0 + Duration::from_secs(2));
        }
        pool.release_sequence(&mut parent_tbl, t0 + Duration::from_secs(2));

        let m2 = pool.metrics();
        assert_eq!(m2.pages_pinned, 0);
        assert_eq!(m2.pages_private, 0);
        assert_eq!(m2.pages_cached_unpinned, 14);
        assert_eq!(m2.pages_free, 64 - 14);
        pool.verify_invariants().unwrap();
    }

    #[test]
    fn test_cost_weighted_eviction_protects_sleeping_deep_parent_across_subagent_waves() {
        // Tight pool: 200 total pages (~12.8K tokens)
        // - Shared system prefix: 16 pages (1,024 tokens)
        // - Deep Parent unique branch: 120 pages (7,680 unique tokens -> total 136 pages)
        // - Each subagent adds 14 unique pages + 1 private tail page = 15 pages
        // - 5 waves * 4 subagents = 20 subagents (280 unique subagent pages total >> 200 pool!).
        let mut pool = RadixKvPool::new(RadixKvConfig {
            num_pages: 200,
            eviction_alpha: 1.0,
            ram_checkpoint_max_bytes: 1024 * 1024,
            ..Default::default()
        });
        let t0 = Instant::now();
        let sys_prefix = make_tokens(&[], 42, 16 * KV_PAGE_SIZE);
        let parent_tokens = make_tokens(&sys_prefix, 999, 136 * KV_PAGE_SIZE + 5);

        // Parent runs and goes to sleep at t0 (ref_cnt drops to 0).
        let mut parent_tbl = commit_prompt(&mut pool, &parent_tokens, None, 16, true, t0);
        pool.release_sequence(&mut parent_tbl, t0);

        // Run 5 waves of 4 concurrent subagents while Parent sleeps for 60s!
        let mut now = t0;
        for wave in 0..5u32 {
            now += Duration::from_secs(10);
            let mut active = Vec::new();
            for s in 0..4u32 {
                let seed = 1000 + wave * 10 + s;
                let sub_toks = make_tokens(&sys_prefix, seed, (16 + 14) * KV_PAGE_SIZE + 3);
                let tbl = commit_prompt(&mut pool, &sub_toks, None, 16, true, now);
                active.push(tbl);
            }
            now += Duration::from_secs(2);
            for mut tbl in active {
                pool.release_sequence(&mut tbl, now);
            }
            pool.verify_invariants().unwrap();
        }

        // Parent wakes up after 60 seconds and 20 churning subagents:
        // Its ENTIRE 136-page prefix + TurnEnd checkpoint MUST still be 100% resident!
        let wake_match = pool.match_prefix(&parent_tokens, true);
        assert_eq!(
            wake_match.checkpoint_pages, 136,
            "Sleeping deep parent was prematurely evicted! Only {}/136 pages survived",
            wake_match.checkpoint_pages
        );
        assert!(pool.metrics().evictions_total > 0);
        pool.verify_invariants().unwrap();
    }

    #[test]
    fn test_coupled_eviction_and_idle_ttl_reaper_zero_ram_leaks() {
        let mut pool = RadixKvPool::new(RadixKvConfig {
            num_pages: 32,
            short_leaf_ttl: Duration::from_secs(60),
            deep_branch_ttl: Duration::from_secs(600),
            ram_checkpoint_max_bytes: 64 * 1024,
            ..Default::default()
        });
        let t0 = Instant::now();
        let toks = make_tokens(&[], 7, 10 * KV_PAGE_SIZE + 5);
        let mut tbl = commit_prompt(&mut pool, &toks, Some("ephemeral-sub"), 2, true, t0);
        pool.release_sequence(&mut tbl, t0);

        assert_eq!(pool.metrics().radix_nodes, 10);
        assert!(pool.metrics().ram_checkpoints_bytes > 0);

        // Before TTL (30s): nothing reaped.
        let r1 = pool.reap_idle(t0 + Duration::from_secs(30));
        assert_eq!(r1.pages_freed, 0);

        // Past short_leaf_ttl (61s): entire unreferenced branch AND its RAM checkpoints reaped!
        let r2 = pool.reap_idle(t0 + Duration::from_secs(61));
        assert_eq!(r2.pages_freed, 10);
        assert!(r2.ram_bytes_freed > 0);
        assert_eq!(pool.metrics().radix_nodes, 0);
        assert_eq!(pool.metrics().pages_free, 32);
        assert_eq!(pool.metrics().ram_checkpoints_count, 0);
        assert_eq!(pool.metrics().ram_checkpoints_bytes, 0);
        pool.verify_invariants().unwrap();
    }

    #[test]
    fn test_explicit_session_purge_preserves_shared_prefix() {
        let mut pool = RadixKvPool::new(RadixKvConfig {
            num_pages: 64,
            ..Default::default()
        });
        let t0 = Instant::now();
        let sys = make_tokens(&[], 1, 4 * KV_PAGE_SIZE);
        let a_toks = make_tokens(&sys, 2, 10 * KV_PAGE_SIZE + 1);
        let b_toks = make_tokens(&sys, 3, 8 * KV_PAGE_SIZE + 1);

        let mut ta = commit_prompt(&mut pool, &a_toks, Some("sess-a"), 4, true, t0);
        let mut tb = commit_prompt(&mut pool, &b_toks, Some("sess-b"), 4, true, t0);
        pool.release_sequence(&mut ta, t0);
        pool.release_sequence(&mut tb, t0);

        // Purge sess-a: frees its 6 unique pages + checkpoints, keeps 4 shared + 4 sess-b pages!
        let purged = pool.purge_session("sess-a");
        assert_eq!(purged.pages_freed, 6);
        assert_eq!(pool.metrics().radix_nodes, 8);
        assert_eq!(pool.match_prefix(&b_toks, true).checkpoint_pages, 8);
        assert_eq!(pool.match_prefix(&a_toks, true).matched_nodes.len(), 4);
        pool.verify_invariants().unwrap();
    }

    #[test]
    fn test_ram_checkpoint_lru_strict_byte_cap_and_priority() {
        let mut store = RecurrentCheckpointStore::new(2048);
        let t0 = Instant::now();

        assert!(store.insert(1, 64, CheckpointKind::SystemBoundary, vec![1u8; 1024], t0));
        assert!(store.insert(
            2,
            16384,
            CheckpointKind::Periodic,
            vec![2u8; 1024],
            t0 + Duration::from_secs(5),
        ));
        assert_eq!(store.used_bytes(), 2048);

        // Inserting a TurnEnd checkpoint must evict Periodic (node 2) and keep SystemBoundary (node 1)!
        assert!(store.insert(
            3,
            20000,
            CheckpointKind::TurnEnd,
            vec![3u8; 1024],
            t0 + Duration::from_secs(10),
        ));
        assert!(store.contains(1));
        assert!(!store.contains(2));
        assert!(store.contains(3));
        assert_eq!(store.used_bytes(), 2048);
    }
}
