use crate::dflash2::{
    build_speculative_tree_from_lattice, DFlash2DraftModel, DFlash2RuntimeState,
};
use crate::gguf::{GgufBuilder, GgufFile, GgufValue};
use crate::hip::{register_gguf_on_gpu, DeviceInfo, HipResidentArena};
use crate::model::{read_state_bytes, Qwen38RuntimeState, Qwen38TargetModel};
use crate::quant::{quantize_f32_to_q8_0, GgmlType, KvCacheType};
use crate::sampler::{verify_speculative_tree_rejection, PhiloxRng, SamplingParams};
use crate::tokenizer::{
    QwenTokenizer, ReasoningEffort, TOKEN_DFLASH_MASK, TOKEN_IMAGE_PAD, TOKEN_IM_END,
    TOKEN_IM_START, TOKEN_VISION_END, TOKEN_VISION_START,
};
use crate::vision::Qwen3VlVisionTower;
use std::collections::HashMap;
use std::convert::TryInto;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const SLOT_MAGIC: &[u8; 8] = b"ABYSSLOT";
// Version 1 fixes the TurboQuant packet layout, codebooks, and transform seeds.
const TURBO_SLOT_MAGIC: &[u8; 8] = b"ABYSTQ01";

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_path: PathBuf,
    pub draft_model_path: Option<PathBuf>,
    pub mmproj_path: Option<PathBuf>,
    pub device_id: i32,
    pub tree_budget: usize,
    pub n_draft: usize,
    pub sampling: SamplingParams,
    pub seed: u64,
    pub reasoning_effort: ReasoningEffort,
    pub kv_type: KvCacheType,
    pub ctx_size: usize,
    pub cache_ram_mib: usize,
    pub checkpoint_every: usize,
    pub max_checkpoints: usize,
    pub slot_save_path: PathBuf,
    pub aliases: Vec<String>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("/srv/models/qwen3.8-27b-q8/Qwen3.8-27B-Q8_0.gguf"),
            draft_model_path: Some(PathBuf::from(
                "/srv/models/qwen3.8-27b-dflash2-q8/Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf",
            )),
            mmproj_path: Some(PathBuf::from(
                "/srv/models/qwen3.8-27b-q8/mmproj-Qwen3.8-27B-F16.gguf",
            )),
            device_id: 0,
            tree_budget: 16,
            n_draft: 7,
            sampling: SamplingParams::default(),
            seed: 0xAB15_5EED_2026_u64,
            reasoning_effort: ReasoningEffort::XHigh,
            kv_type: KvCacheType::Q8_0,
            ctx_size: 262_144,
            cache_ram_mib: 32_768,
            checkpoint_every: 4096,
            max_checkpoints: 64,
            slot_save_path: PathBuf::from("/tmp/abyss-slots"),
            aliases: vec![
                "qwen3.8-27b-q8-dflash2".to_string(),
                "qwen3.8-27b-q8-mtp".to_string(),
                "qwen3.8-27b-rocmfp4-mtp".to_string(),
            ],
        }
    }
}

#[derive(Clone, Debug)]
pub struct PrefixCheckpoint {
    pub tokens: Vec<u32>,
    pub target_state: Qwen38RuntimeState,
    pub draft_state: Option<DFlash2RuntimeState>,
}

impl PrefixCheckpoint {
    pub fn memory_bytes(&self) -> usize {
        self.tokens.len() * 4 + self.target_state.memory_bytes()
    }
}

#[derive(Clone, Debug)]
pub struct PrefixCheckpointStore {
    pub checkpoints: Vec<PrefixCheckpoint>,
    pub checkpoint_every: usize,
    pub max_checkpoints: usize,
    pub max_ram_bytes: usize,
}

impl PrefixCheckpointStore {
    pub fn new(checkpoint_every: usize, max_checkpoints: usize, cache_ram_mib: usize) -> Self {
        Self {
            checkpoints: Vec::new(),
            checkpoint_every: checkpoint_every.max(1),
            max_checkpoints: max_checkpoints.max(1),
            max_ram_bytes: cache_ram_mib.saturating_mul(1024 * 1024),
        }
    }

    pub fn insert(&mut self, cp: PrefixCheckpoint) {
        if cp.tokens.is_empty() {
            return;
        }
        if let Some(existing) = self.checkpoints.iter_mut().find(|c| c.tokens == cp.tokens) {
            *existing = cp;
            return;
        }
        self.checkpoints.push(cp);
        while self.checkpoints.len() > self.max_checkpoints
            || (self.max_ram_bytes > 0 && self.total_bytes() > self.max_ram_bytes && self.checkpoints.len() > 1)
        {
            self.checkpoints.remove(0);
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.checkpoints.iter().map(|c| c.memory_bytes()).sum()
    }

    pub fn find_best_prefix(&self, target_tokens: &[u32]) -> Option<(&PrefixCheckpoint, usize)> {
        let mut best: Option<(&PrefixCheckpoint, usize)> = None;
        for cp in &self.checkpoints {
            if cp.tokens.len() <= target_tokens.len() && target_tokens[..cp.tokens.len()] == cp.tokens[..] {
                let len = cp.tokens.len();
                if best.map(|(_, b_len)| len > b_len).unwrap_or(true) {
                    best = Some((cp, len));
                }
            }
        }
        best
    }

    pub fn clear(&mut self) {
        self.checkpoints.clear();
    }
}

#[derive(Debug, Clone)]
pub struct GenerationRequest<'a> {
    pub prompt: &'a str,
    pub system_prompt: Option<&'a str>,
    pub use_chat_template: bool,
    pub max_new_tokens: usize,
    pub stop_on_eos: bool,
    pub image_rgb: Option<(&'a [f32], usize, usize)>,
}

impl<'a> GenerationRequest<'a> {
    pub fn new(prompt: &'a str, max_new_tokens: usize) -> Self {
        Self {
            prompt,
            system_prompt: None,
            use_chat_template: false,
            max_new_tokens,
            stop_on_eos: true,
            image_rgb: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpeculativeStats {
    pub verification_steps: usize,
    pub draft_tokens_proposed: usize,
    pub draft_tokens_accepted: usize,
    pub total_tokens_emitted: usize,
    pub tree_nodes_evaluated: usize,
}

impl SpeculativeStats {
    pub fn acceptance_rate(&self) -> f32 {
        if self.draft_tokens_proposed == 0 {
            0.0
        } else {
            self.draft_tokens_accepted as f32 / self.draft_tokens_proposed as f32
        }
    }

    pub fn mean_tokens_per_step(&self) -> f32 {
        if self.verification_steps == 0 {
            0.0
        } else {
            self.total_tokens_emitted as f32 / self.verification_steps as f32
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub text: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tok_per_sec: f64,
    pub spec_stats: SpeculativeStats,
    pub target_n_past: usize,
    pub draft_inject_pos: i32,
}

pub struct AbyssEngine {
    pub cfg: EngineConfig,
    pub device: DeviceInfo,
    pub arena: HipResidentArena,
    pub target_gguf: GgufFile,
    pub draft_gguf: Option<GgufFile>,
    pub mmproj_gguf: Option<GgufFile>,
    pub target_model: Qwen38TargetModel,
    pub draft_model: Option<DFlash2DraftModel>,
    pub vision_tower: Option<Qwen3VlVisionTower>,
    pub tokenizer: QwenTokenizer,
    pub checkpoint_store: PrefixCheckpointStore,
    pub active_slot: Option<PrefixCheckpoint>,
}

impl AbyssEngine {
    pub fn from_paths(cfg: EngineConfig) -> Result<Self, String> {
        let target_gguf = GgufFile::open(&cfg.model_path)?;
        let draft_gguf = match &cfg.draft_model_path {
            Some(p) if p.exists() => Some(GgufFile::open(p)?),
            Some(p) => return Err(format!("Draft GGUF not found: {}", p.display())),
            None => None,
        };
        let mmproj_gguf = match &cfg.mmproj_path {
            Some(p) if p.exists() => Some(GgufFile::open(p)?),
            _ => None,
        };
        Self::from_gguf_files(target_gguf, draft_gguf, mmproj_gguf, cfg)
    }

    pub fn from_gguf_files(
        target_gguf: GgufFile,
        draft_gguf: Option<GgufFile>,
        mmproj_gguf: Option<GgufFile>,
        cfg: EngineConfig,
    ) -> Result<Self, String> {
        let mut target_model = Qwen38TargetModel::from_gguf(&target_gguf);
        cfg.kv_type.validate_head_dim(target_model.cfg.head_dim)?;
        target_model.cfg.kv_type = cfg.kv_type;
        let device = DeviceInfo::detect(cfg.device_id);
        if device.is_rocm_gfx1151 {
            let _ = register_gguf_on_gpu(&target_gguf)?;
            if let Some(ref dft) = draft_gguf {
                let _ = register_gguf_on_gpu(dft)?;
            }
            if let Some(ref mm) = mmproj_gguf {
                let _ = register_gguf_on_gpu(mm)?;
            }
        }
        let draft_model = draft_gguf.as_ref().map(DFlash2DraftModel::from_gguf);
        if let Some(ref dm) = draft_model {
            target_model.cfg.extract_layers = dm.cfg.target_layers.clone();
        }
        let vision_tower = match mmproj_gguf.as_ref() {
            Some(g) => Some(Qwen3VlVisionTower::from_gguf(g)?),
            None => Some(Qwen3VlVisionTower {
                cfg: crate::vision::VisionConfig {
                    projection_dim: target_model.cfg.n_embd,
                    ..Default::default()
                },
            }),
        };
        let tokenizer = QwenTokenizer::from_gguf(&target_gguf)
            .unwrap_or_else(|_| fallback_tokenizer(target_model.cfg.n_vocab));

        let n_full_attn = (0..target_model.cfg.n_layer)
            .filter(|&il| !target_model.cfg.is_recurrent_layer(il))
            .count();
        let n_recurrent = target_model.cfg.n_layer - n_full_attn;
        let kv_dim = target_model.cfg.n_head_kv * target_model.cfg.head_dim;
        let ssm_elems = target_model.cfg.ssm_dt_rank
            * target_model.cfg.ssm_d_state
            * target_model.cfg.ssm_d_state;

        let arena = HipResidentArena::allocate(
            target_model.cfg.n_embd,
            target_model.cfg.n_ff,
            cfg.tree_budget.max(16),
            cfg.ctx_size.min(4096),
            n_full_attn,
            kv_dim,
            cfg.kv_type,
            n_recurrent,
            cfg.tree_budget.max(16),
            ssm_elems,
        );

        let checkpoint_store = PrefixCheckpointStore::new(
            cfg.checkpoint_every,
            cfg.max_checkpoints,
            cfg.cache_ram_mib,
        );

        Ok(Self {
            cfg,
            device,
            arena,
            target_gguf,
            draft_gguf,
            mmproj_gguf,
            target_model,
            draft_model,
            vision_tower,
            tokenizer,
            checkpoint_store,
            active_slot: None,
        })
    }

    pub fn generate(&mut self, req: &GenerationRequest) -> Result<GenerationOutput, String> {
        self.generate_streaming(req, |_, _| {})
    }

    pub fn generate_streaming<F>(
        &mut self,
        req: &GenerationRequest,
        mut on_token: F,
    ) -> Result<GenerationOutput, String>
    where
        F: FnMut(&str, u32),
    {
        let t_prefill_start = Instant::now();
        let max_slots = self.cfg.tree_budget.max(16);
        self.cfg.kv_type.validate_head_dim(self.target_model.cfg.head_dim)?;
        if self.target_model.cfg.kv_type != self.cfg.kv_type {
            self.erase_slot();
            self.target_model.cfg.kv_type = self.cfg.kv_type;
        }

        let encoded_img = if let Some((rgb, w, h)) = req.image_rgb {
            let tower = self
                .vision_tower
                .as_ref()
                .ok_or_else(|| "Vision tower not initialized".to_string())?;
            Some(tower.encode_rgb_image(self.mmproj_gguf.as_ref(), rgb, w, h)?)
        } else {
            None
        };

        let n_vis_tokens = encoded_img.as_ref().map(|e| e.n_merged_tokens).unwrap_or(0);
        let prompt_str = if req.use_chat_template {
            self.tokenizer.format_chat_prompt(
                req.system_prompt,
                req.prompt,
                n_vis_tokens,
                self.cfg.reasoning_effort,
            )
        } else if n_vis_tokens > 0 && !req.prompt.contains("<|image_pad|>") {
            let mut s = String::from("<|vision_start|>");
            for _ in 0..n_vis_tokens {
                s.push_str("<|image_pad|>");
            }
            s.push_str("<|vision_end|>");
            s.push_str(req.prompt);
            s
        } else {
            req.prompt.to_string()
        };

        let mut prompt_tokens = self.tokenizer.encode(&prompt_str);
        if prompt_tokens.is_empty() {
            prompt_tokens
                .push(self.tokenizer.bos_token_id.min((self.target_model.cfg.n_vocab - 1) as u32));
        }

        let n_embd = self.target_model.cfg.n_embd;
        let mut full_embd = Vec::with_capacity(prompt_tokens.len() * n_embd);
        let mut full_pos = Vec::with_capacity(prompt_tokens.len());
        let mut expanded_tokens = Vec::with_capacity(prompt_tokens.len());

        let mut temp_rope = 0i32;
        let mut idx = 0usize;
        let mut vis_consumed = false;
        while idx < prompt_tokens.len() {
            if prompt_tokens[idx] == TOKEN_IMAGE_PAD && !vis_consumed {
                if let Some(ref img) = encoded_img {
                    let mut pad_run = 0usize;
                    while idx + pad_run < prompt_tokens.len()
                        && prompt_tokens[idx + pad_run] == TOKEN_IMAGE_PAD
                        && pad_run < img.n_merged_tokens
                    {
                        pad_run += 1;
                    }
                    let (tgt_pos, _dft_pos, next_tgt, _next_dft) =
                        img.build_mrope_and_draft_positions(temp_rope, 0);
                    full_embd.extend_from_slice(&img.embeddings[..pad_run * n_embd]);
                    full_pos.extend_from_slice(&tgt_pos[..pad_run]);
                    for _ in 0..pad_run {
                        expanded_tokens.push(TOKEN_IMAGE_PAD);
                    }
                    temp_rope = next_tgt;
                    vis_consumed = true;
                    idx += pad_run;
                    continue;
                }
            }
            let tok_emb = self
                .target_model
                .embed_tokens(&self.target_gguf, &[prompt_tokens[idx]])?;
            full_embd.extend_from_slice(&tok_emb);
            full_pos.push([temp_rope, temp_rope, temp_rope, 0]);
            expanded_tokens.push(prompt_tokens[idx]);
            temp_rope += 1;
            idx += 1;
        }

        let total_prompt_len = full_pos.len();
        let prefix_len = total_prompt_len.saturating_sub(1);

        let mut target_state = Qwen38RuntimeState::new(&self.target_model.cfg, max_slots);
        let mut draft_state = self
            .draft_model
            .as_ref()
            .map(|dm| DFlash2RuntimeState::new(&dm.cfg));
        let mut cached_tokens = 0usize;

        if prefix_len > 0 && encoded_img.is_none() {
            let prefix_slice = &expanded_tokens[..prefix_len];
            if let Some((cp, matched_len)) = self.checkpoint_store.find_best_prefix(prefix_slice) {
                target_state = cp.target_state.restore_full_slots();
                draft_state = cp.draft_state.clone();
                cached_tokens = matched_len;
            }
            if let Some(ref slot) = self.active_slot {
                if slot.tokens.len() <= prefix_len
                    && slot.tokens.len() > cached_tokens
                    && prefix_slice[..slot.tokens.len()] == slot.tokens[..]
                {
                    target_state = slot.target_state.restore_full_slots();
                    draft_state = slot.draft_state.clone();
                    cached_tokens = slot.tokens.len();
                }
            }
        }

        if prefix_len > cached_tokens {
            let step_chunk = self.checkpoint_store.checkpoint_every.min(512).max(1);
            let mut cur_start = cached_tokens;
            while cur_start < prefix_len {
                let cur_end = (cur_start + step_chunk).min(prefix_len);
                let chunk_len = cur_end - cur_start;
                let prefill_out = self.target_model.forward_embd(
                    &self.target_gguf,
                    &mut target_state,
                    &full_embd[cur_start * n_embd..cur_end * n_embd],
                    &full_pos[cur_start..cur_end],
                    None,
                    false,
                )?;
                if let (Some(ref dm), Some(ref dft_gguf), Some(ref mut d_state)) =
                    (&self.draft_model, &self.draft_gguf, &mut draft_state)
                {
                    dm.inject_target_features(
                        dft_gguf,
                        d_state,
                        &prefill_out.extracted_dflash_features,
                        chunk_len,
                    )?;
                }
                target_state.rope_pos = full_pos[cur_end - 1][0] + 1;
                if cur_end % self.checkpoint_store.checkpoint_every == 0 {
                    target_state.sync_gpu_to_host(&self.target_model.cfg)?;
                    self.checkpoint_store.insert(PrefixCheckpoint {
                        tokens: expanded_tokens[..cur_end].to_vec(),
                        target_state: target_state.clone_slot0(),
                        draft_state: draft_state.clone(),
                    });
                }
                cur_start = cur_end;
            }
        }

        let mut committed_tokens = expanded_tokens[..prefix_len].to_vec();
        let mut anchor_token = *expanded_tokens.last().unwrap();
        let mut anchor_override_embd: Option<Vec<f32>> =
            Some(full_embd[prefix_len * n_embd..total_prompt_len * n_embd].to_vec());
        target_state.rope_pos = full_pos[prefix_len][0];

        let prefill_ms = t_prefill_start.elapsed().as_secs_f64() * 1000.0;
        let t_decode_start = Instant::now();

        let mut rng = PhiloxRng::new(self.cfg.seed);
        let mut generated_tokens = Vec::with_capacity(req.max_new_tokens);
        let mut spec_stats = SpeculativeStats::default();
        let n_extract = self.target_model.cfg.extract_layers.len();
        let n_embd_enc = n_extract * n_embd;
        let best_first_tree = self.cfg.sampling.temperature <= 1e-6
            && self.cfg.tree_budget == 8
            && std::env::var("ABYSS_FAST_DFLASH_TREE").as_deref() == Ok("1");

        while generated_tokens.len() < req.max_new_tokens {
            let tree = if let (Some(ref dm), Some(ref dft_gguf), Some(ref d_state)) =
                (&self.draft_model, &self.draft_gguf, &draft_state)
            {
                let lattice = dm.forward_noise_block_lattice(
                    dft_gguf,
                    Some(&self.target_gguf),
                    d_state,
                    anchor_token,
                    self.cfg.n_draft,
                )?;
                let selected = if best_first_tree {
                    crate::dflash2::best_first_tree::build_exact(&lattice, anchor_token)
                } else {
                    None
                };
                selected.unwrap_or_else(|| build_speculative_tree_from_lattice(
                    &lattice,
                    anchor_token,
                    &self.cfg.sampling,
                    self.cfg.tree_budget,
                    &mut rng,
                ))
            } else {
                vec![crate::sampler::DraftTreeNode {
                    node_idx: 0,
                    parent_idx: None,
                    token_id: anchor_token,
                    depth: 0,
                    draft_prob: 1.0,
                    sibling_dist: Vec::new(),
                    children: Vec::new(),
                }]
            };

            let n_tree = tree.len();
            let tree_tokens: Vec<u32> = tree.iter().map(|n| n.token_id).collect();
            let mut tree_embd = self
                .target_model
                .embed_tokens(&self.target_gguf, &tree_tokens)?;
            if let Some(first_embd) = anchor_override_embd.take() {
                tree_embd[..n_embd].copy_from_slice(&first_embd);
            }

            let base_rope = target_state.rope_pos;
            let tree_pos: Vec<[i32; 4]> = tree
                .iter()
                .map(|n| {
                    let p = base_rope + (n.depth as i32);
                    [p, p, p, 0]
                })
                .collect();
            let tree_parents: Vec<Option<usize>> = tree.iter().map(|n| n.parent_idx).collect();
            let base_n_past = target_state.n_past;

            let target_out = self.target_model.forward_embd(
                &self.target_gguf,
                &mut target_state,
                &tree_embd,
                &tree_pos,
                Some(&tree_parents),
                true,
            )?;

            let verify_res = verify_speculative_tree_rejection(
                &tree,
                &target_out.logits,
                self.target_model.cfg.n_vocab,
                &self.cfg.sampling,
                &mut rng,
            );

            spec_stats.verification_steps += 1;
            spec_stats.draft_tokens_proposed += verify_res.n_drafted_primary;
            spec_stats.draft_tokens_accepted += verify_res.accepted_drafts.len();
            spec_stats.tree_nodes_evaluated += n_tree;

            let mut winning_slots = Vec::with_capacity(1 + verify_res.accepted_drafts.len());
            winning_slots.push(0usize);
            for &(_, slot_idx) in &verify_res.accepted_drafts {
                winning_slots.push(slot_idx);
            }

            target_state.commit_verified_tree_path(
                &self.target_model.cfg,
                base_n_past,
                &winning_slots,
                verify_res.terminal_node_idx,
            );

            committed_tokens.push(anchor_token);
            for &(tok, _) in &verify_res.accepted_drafts {
                committed_tokens.push(tok);
            }

            if let (Some(ref dm), Some(ref dft_gguf), Some(ref mut d_state)) =
                (&self.draft_model, &self.draft_gguf, &mut draft_state)
            {
                let mut accepted_features = Vec::with_capacity(winning_slots.len() * n_embd_enc);
                for &slot in &winning_slots {
                    let src = &target_out.extracted_dflash_features
                        [slot * n_embd_enc..(slot + 1) * n_embd_enc];
                    accepted_features.extend_from_slice(src);
                }
                dm.inject_target_features(
                    dft_gguf,
                    d_state,
                    &accepted_features,
                    winning_slots.len(),
                )?;
            }

            let mut hit_eos = false;
            for &(tok, _) in &verify_res.accepted_drafts {
                if generated_tokens.len() < req.max_new_tokens {
                    generated_tokens.push(tok);
                    spec_stats.total_tokens_emitted += 1;
                    let piece = self.tokenizer.decode(&[tok], true);
                    if !piece.is_empty() {
                        on_token(&piece, tok);
                    }
                    if req.stop_on_eos && self.tokenizer.is_eog(tok) {
                        hit_eos = true;
                        break;
                    }
                }
            }

            if !hit_eos && generated_tokens.len() < req.max_new_tokens {
                generated_tokens.push(verify_res.bonus_token);
                spec_stats.total_tokens_emitted += 1;
                let piece = self.tokenizer.decode(&[verify_res.bonus_token], true);
                if !piece.is_empty() {
                    on_token(&piece, verify_res.bonus_token);
                }
                if req.stop_on_eos && self.tokenizer.is_eog(verify_res.bonus_token) {
                    hit_eos = true;
                }
            }

            anchor_token = verify_res.bonus_token;
            if hit_eos {
                break;
            }
        }

        target_state.sync_gpu_to_host(&self.target_model.cfg)?;
        let final_cp = PrefixCheckpoint {
            tokens: committed_tokens,
            target_state: target_state.clone_slot0(),
            draft_state: draft_state.clone(),
        };
        self.checkpoint_store.insert(final_cp.clone());
        self.active_slot = Some(final_cp);

        let decode_ms = t_decode_start.elapsed().as_secs_f64() * 1000.0;
        let tok_per_sec = if decode_ms > 0.0 {
            (generated_tokens.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let text = self.tokenizer.decode(&generated_tokens, true);
        let draft_inject_pos = draft_state.as_ref().map(|s| s.next_inject_pos).unwrap_or(0);

        Ok(GenerationOutput {
            text,
            tokens: generated_tokens,
            prompt_tokens: total_prompt_len,
            cached_tokens,
            prefill_ms,
            decode_ms,
            tok_per_sec,
            spec_stats,
            target_n_past: target_state.n_past,
            draft_inject_pos,
        })
    }

    pub fn save_slot(&self, filename: &str) -> Result<(PathBuf, PathBuf, usize), String> {
        fs::create_dir_all(&self.cfg.slot_save_path)
            .map_err(|e| format!("Failed to create slot dir: {}", e))?;
        let base_name = PathBuf::from(filename)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("slot0.bin")
            .to_string();
        let bin_path = self.cfg.slot_save_path.join(&base_name);
        let resume_path = self.cfg.slot_save_path.join(format!("{}.resume", base_name));

        let empty_cp;
        let slot = if let Some(ref s) = self.active_slot {
            s
        } else {
            empty_cp = PrefixCheckpoint {
                tokens: Vec::new(),
                target_state: Qwen38RuntimeState::new(&self.target_model.cfg, self.cfg.tree_budget.max(16)),
                draft_state: self.draft_model.as_ref().map(|dm| DFlash2RuntimeState::new(&dm.cfg)),
            };
            &empty_cp
        };

        let format = self.target_model.cfg.kv_type;
        if !slot.target_state.has_kv_format(format) {
            return Err("Slot KV cache format does not match the model".into());
        }
        let mut payload = Vec::new();
        payload.extend_from_slice(if format == KvCacheType::TurboQuant4 { TURBO_SLOT_MAGIC } else { SLOT_MAGIC });
        payload.extend_from_slice(&(slot.tokens.len() as u64).to_le_bytes());
        for &t in &slot.tokens {
            payload.extend_from_slice(&t.to_le_bytes());
        }
        let tgt_bytes = slot.target_state.to_bytes();
        payload.extend_from_slice(&(tgt_bytes.len() as u64).to_le_bytes());
        payload.extend_from_slice(&tgt_bytes);

        if let Some(ref d_state) = slot.draft_state {
            payload.push(1u8);
            let d_bytes = d_state.to_bytes();
            payload.extend_from_slice(&(d_bytes.len() as u64).to_le_bytes());
            payload.extend_from_slice(&d_bytes);
        } else {
            payload.push(0u8);
        }

        fs::write(&bin_path, &payload)
            .map_err(|e| format!("Failed to write slot file {}: {}", bin_path.display(), e))?;

        let resume_meta = format!(
            "{{\"filename\":\"{}\",\"n_tokens\":{},\"n_past\":{},\"kv_type\":\"{}\"}}\n",
            base_name,
            slot.tokens.len(),
            slot.target_state.n_past,
            format.as_str()
        );
        fs::write(&resume_path, resume_meta.as_bytes())
            .map_err(|e| format!("Failed to write resume file {}: {}", resume_path.display(), e))?;

        Ok((bin_path, resume_path, slot.tokens.len()))
    }

    pub fn restore_slot(&mut self, filename: &str) -> Result<usize, String> {
        self.cfg.kv_type.validate_head_dim(self.target_model.cfg.head_dim)?;
        let base_name = PathBuf::from(filename)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("slot0.bin")
            .to_string();
        let bin_path = self.cfg.slot_save_path.join(&base_name);
        let buf = fs::read(&bin_path)
            .map_err(|e| format!("Failed to read slot file {}: {}", bin_path.display(), e))?;
        let mut cursor = 0;
        let magic = read_state_bytes(&buf, &mut cursor, 8)?;
        if magic != SLOT_MAGIC && magic != TURBO_SLOT_MAGIC {
            return Err("Invalid slot archive magic".into());
        }
        if (magic == TURBO_SLOT_MAGIC) != (self.cfg.kv_type == KvCacheType::TurboQuant4) {
            return Err("Slot KV cache format differs from the configured format".into());
        }
        let read_len = |cursor: &mut usize| -> Result<usize, String> {
            let raw = read_state_bytes(&buf, cursor, 8)?;
            Ok(u64::from_le_bytes(raw.try_into().unwrap()) as usize)
        };
        let n_tok = read_len(&mut cursor)?;
        let token_bytes = n_tok.checked_mul(4).ok_or("Slot token length overflow")?;
        let tokens = read_state_bytes(&buf, &mut cursor, token_bytes)?.chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap())).collect::<Vec<_>>();
        let tgt_len = read_len(&mut cursor)?;
        let tgt_buf = read_state_bytes(&buf, &mut cursor, tgt_len)?;
        let mut tgt_cursor = 0usize;
        let target_state = Qwen38RuntimeState::from_bytes(tgt_buf, &mut tgt_cursor)?;
        let cfg = &self.target_model.cfg;
        if tgt_cursor != tgt_len || !target_state.has_kv_format(self.cfg.kv_type)
            || target_state.full_attn_kv.len() != cfg.n_layer
            || target_state.full_attn_kv.iter().enumerate().any(|(i, kv)| {
                if cfg.is_recurrent_layer(i) {
                    kv.is_some()
                } else {
                    kv.as_ref().is_none_or(|cache| cache.kv_dim != cfg.n_head_kv * cfg.head_dim)
                }
            })
        {
            return Err("Slot target state does not match the configured model and cache format".into());
        }

        let draft_state = match read_state_bytes(&buf, &mut cursor, 1)?[0] {
            0 => None,
            1 => {
                let d_len = read_len(&mut cursor)?;
                let d_buf = read_state_bytes(&buf, &mut cursor, d_len)?;
                let mut d_cursor = 0;
                let draft = DFlash2RuntimeState::from_bytes(d_buf, &mut d_cursor)?;
                if d_cursor != d_len {
                    return Err("Trailing data in draft slot state".into());
                }
                Some(draft)
            }
            tag => return Err(format!("Unknown draft slot tag {tag}")),
        };
        if cursor != buf.len() {
            return Err("Trailing data in slot archive".into());
        }

        let cp = PrefixCheckpoint {
            tokens,
            target_state,
            draft_state,
        };
        let restored_len = cp.tokens.len();
        if self.target_model.cfg.kv_type != self.cfg.kv_type {
            self.checkpoint_store.clear();
            self.target_model.cfg.kv_type = self.cfg.kv_type;
        }
        self.checkpoint_store.insert(cp.clone());
        self.active_slot = Some(cp);
        Ok(restored_len)
    }

    pub fn erase_slot(&mut self) -> usize {
        let prev = self.active_slot.as_ref().map(|s| s.tokens.len()).unwrap_or(0);
        self.active_slot = None;
        self.checkpoint_store.clear();
        prev
    }
}

fn fallback_tokenizer(n_vocab: usize) -> QwenTokenizer {
    let cap = n_vocab.max(64);
    let mut id_to_token = Vec::with_capacity(cap);
    let mut token_to_id = HashMap::with_capacity(cap);
    for i in 0..cap {
        let s = format!("tok{}", i);
        token_to_id.insert(s.clone(), i as u32);
        id_to_token.push(s);
    }
    QwenTokenizer {
        id_to_token,
        token_to_id,
        bpe_ranks: HashMap::new(),
        special_tokens: vec![
            ("<|vision_start|>".to_string(), TOKEN_VISION_START),
            ("<|vision_end|>".to_string(), TOKEN_VISION_END),
            ("<|image_pad|>".to_string(), TOKEN_IMAGE_PAD),
            ("<|im_start|>".to_string(), TOKEN_IM_START),
            ("<|im_end|>".to_string(), TOKEN_IM_END),
        ],
        byte_encoder: ['a'; 256],
        byte_decoder: HashMap::new(),
        eos_token_id: (cap - 1) as u32,
        bos_token_id: 0,
        mask_token_id: ((cap - 2) as u32).min(TOKEN_DFLASH_MASK),
    }
}

pub fn build_synthetic_qwen38_and_dflash2_ggufs() -> (GgufFile, GgufFile) {
    let n_vocab = 64usize;
    let n_embd = 32usize;
    let n_ff = 64usize;
    let n_layer = 4usize;
    let full_attn_interval = 4usize;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 32usize;
    let n_rot = 8usize;
    let ssm_d_conv = 4usize;
    let ssm_d_state = 8usize;
    let ssm_n_group = 2usize;
    let ssm_dt_rank = 4usize;
    let ssm_d_inner = ssm_dt_rank * ssm_d_state;
    let conv_dim = 2 * ssm_n_group * ssm_d_state + ssm_d_inner;

    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    };

    let mut tgt = GgufBuilder::new();
    tgt.add_str("general.architecture", "qwen35");
    tgt.add_u32("qwen35.embedding_length", n_embd as u32);
    tgt.add_u32("qwen35.feed_forward_length", n_ff as u32);
    tgt.add_u32("qwen35.block_count", n_layer as u32);
    tgt.add_u32("qwen35.full_attention_interval", full_attn_interval as u32);
    tgt.add_u32("qwen35.attention.head_count", n_head as u32);
    tgt.add_u32("qwen35.attention.head_count_kv", n_head_kv as u32);
    tgt.add_u32("qwen35.attention.key_length", head_dim as u32);
    tgt.add_u32("qwen35.rope.dimension_count", n_rot as u32);
    tgt.add_i32_array("qwen35.rope.dimension_sections", &[2, 1, 1, 0]);
    tgt.add_f32("qwen35.rope.freq_base", 10_000_000.0);
    tgt.add_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6);
    tgt.add_u32("qwen35.ssm.conv_kernel", ssm_d_conv as u32);
    tgt.add_u32("qwen35.ssm.state_size", ssm_d_state as u32);
    tgt.add_u32("qwen35.ssm.group_count", ssm_n_group as u32);
    tgt.add_u32("qwen35.ssm.time_step_rank", ssm_dt_rank as u32);
    tgt.add_u32("qwen35.ssm.inner_size", ssm_d_inner as u32);
    tgt.add_u32("tokenizer.ggml.eos_token_id", (n_vocab - 1) as u32);
    tgt.add_u32("tokenizer.ggml.bos_token_id", 0);
    tgt.add_u32("tokenizer.ggml.mask_token_id", (n_vocab - 2) as u32);

    let mut embd_f32 = vec![0.0f32; n_vocab * n_embd];
    for tok in 0..n_vocab {
        for d in 0..n_embd {
            embd_f32[tok * n_embd + d] = if d == (tok % n_embd) { 1.0 } else { 0.02 };
        }
    }
    let embd_q8 = quantize_f32_to_q8_0(&embd_f32);
    tgt.add_tensor("token_embd.weight", &[n_embd, n_vocab], GgmlType::Q8_0, embd_q8.clone());

    let mut lm_head_f32 = vec![0.0f32; n_vocab * n_embd];
    for r in 0..n_vocab {
        for c in 0..n_embd {
            lm_head_f32[r * n_embd + c] = if r == 7 { 3.0 } else { -1.0 };
        }
    }
    let lm_head_q8 = quantize_f32_to_q8_0(&lm_head_f32);
    tgt.add_tensor("output.weight", &[n_embd, n_vocab], GgmlType::Q8_0, lm_head_q8.clone());
    tgt.add_tensor("output_norm.weight", &[n_embd], GgmlType::F32, f32_bytes(&vec![1.0f32; n_embd]));

    for il in 0..n_layer {
        tgt.add_tensor(
            &format!("blk.{}.attn_norm.weight", il),
            &[n_embd],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; n_embd]),
        );
        tgt.add_tensor(
            &format!("blk.{}.post_attention_norm.weight", il),
            &[n_embd],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; n_embd]),
        );

        if (il + 1) % full_attn_interval != 0 {
            tgt.add_tensor(
                &format!("blk.{}.attn_qkv.weight", il),
                &[n_embd, conv_dim],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&vec![0.01f32; conv_dim * n_embd]),
            );
            tgt.add_tensor(
                &format!("blk.{}.attn_gate.weight", il),
                &[n_embd, ssm_d_inner],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&vec![0.01f32; ssm_d_inner * n_embd]),
            );
            tgt.add_tensor(
                &format!("blk.{}.ssm_beta.weight", il),
                &[n_embd, ssm_dt_rank],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&vec![0.01f32; ssm_dt_rank * n_embd]),
            );
            tgt.add_tensor(
                &format!("blk.{}.ssm_alpha.weight", il),
                &[n_embd, ssm_dt_rank],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&vec![0.01f32; ssm_dt_rank * n_embd]),
            );
            tgt.add_tensor(
                &format!("blk.{}.ssm_conv1d.weight", il),
                &[ssm_d_conv, conv_dim],
                GgmlType::F32,
                f32_bytes(&vec![0.1f32; ssm_d_conv * conv_dim]),
            );
            tgt.add_tensor(
                &format!("blk.{}.ssm_dt.bias", il),
                &[ssm_dt_rank],
                GgmlType::F32,
                f32_bytes(&vec![0.1f32; ssm_dt_rank]),
            );
            tgt.add_tensor(
                &format!("blk.{}.ssm_a", il),
                &[ssm_dt_rank],
                GgmlType::F32,
                f32_bytes(&vec![-0.5f32; ssm_dt_rank]),
            );
            tgt.add_tensor(
                &format!("blk.{}.ssm_norm.weight", il),
                &[ssm_d_state],
                GgmlType::F32,
                f32_bytes(&vec![1.0f32; ssm_d_state]),
            );
            tgt.add_tensor(
                &format!("blk.{}.ssm_out.weight", il),
                &[ssm_d_inner, n_embd],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&vec![0.01f32; n_embd * ssm_d_inner]),
            );
        } else {
            let q_full_dim = n_head * head_dim * 2;
            let kv_dim = n_head_kv * head_dim;
            let q_dim = n_head * head_dim;
            tgt.add_tensor(
                &format!("blk.{}.attn_q.weight", il),
                &[n_embd, q_full_dim],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&vec![0.01f32; q_full_dim * n_embd]),
            );
            tgt.add_tensor(
                &format!("blk.{}.attn_k.weight", il),
                &[n_embd, kv_dim],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&vec![0.01f32; kv_dim * n_embd]),
            );
            tgt.add_tensor(
                &format!("blk.{}.attn_v.weight", il),
                &[n_embd, kv_dim],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&vec![0.01f32; kv_dim * n_embd]),
            );
            tgt.add_tensor(
                &format!("blk.{}.attn_q_norm.weight", il),
                &[head_dim],
                GgmlType::F32,
                f32_bytes(&vec![1.0f32; head_dim]),
            );
            tgt.add_tensor(
                &format!("blk.{}.attn_k_norm.weight", il),
                &[head_dim],
                GgmlType::F32,
                f32_bytes(&vec![1.0f32; head_dim]),
            );
            tgt.add_tensor(
                &format!("blk.{}.attn_output.weight", il),
                &[q_dim, n_embd],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&vec![0.01f32; n_embd * q_dim]),
            );
        }

        tgt.add_tensor(
            &format!("blk.{}.ffn_gate.weight", il),
            &[n_embd, n_ff],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; n_ff * n_embd]),
        );
        tgt.add_tensor(
            &format!("blk.{}.ffn_up.weight", il),
            &[n_embd, n_ff],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; n_ff * n_embd]),
        );
        tgt.add_tensor(
            &format!("blk.{}.ffn_down.weight", il),
            &[n_ff, n_embd],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; n_embd * n_ff]),
        );
    }

    let mut dft = GgufBuilder::new();
    let dft_layers = 2usize;
    let dft_rank = 32usize;
    let dft_group_size = 8usize;
    let dft_n_groups = n_embd / dft_group_size;
    let dft_conv_proj_dim = 2 * 2 * dft_n_groups;

    dft.add_str("general.architecture", "dflash");
    dft.add_u32("dflash.block_count", dft_layers as u32);
    dft.add_u32("dflash.embedding_length", n_embd as u32);
    dft.add_u32("dflash.feed_forward_length", n_ff as u32);
    dft.add_u32("dflash.attention.head_count", n_head as u32);
    dft.add_u32("dflash.attention.head_count_kv", n_head_kv as u32);
    dft.add_u32("dflash.attention.key_length", head_dim as u32);
    dft.add_f32("dflash.rope.freq_base", 10_000_000.0);
    dft.add_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    dft.add_u32("dflash.block_size", 8);
    dft.add_u32("dflash.conv_kernel_size", 2);
    dft.add_u32("dflash.conv_group_size", dft_group_size as u32);
    dft.add_u32("dflash.selector_rank", dft_rank as u32);
    dft.add_u32("dflash.selector_top_k", 16);
    dft.add_u32("dflash.attention.sliding_window", 256);
    dft.add_i32_array("dflash.target_layers", &[0, 1, 2, 3]);
    dft.add_i32_array("dflash.rope.dimension_sections", &[4, 0, 0, 0]);
    dft.add_u32("tokenizer.ggml.mask_token_id", (n_vocab - 2) as u32);

    let n_embd_enc = 4 * n_embd;
    dft.add_tensor(
        "fc.weight",
        &[n_embd_enc, n_embd],
        GgmlType::Q8_0,
        quantize_f32_to_q8_0(&vec![0.02f32; n_embd * n_embd_enc]),
    );
    dft.add_tensor(
        "enc.output_norm.weight",
        &[n_embd],
        GgmlType::F32,
        f32_bytes(&vec![1.0f32; n_embd]),
    );
    dft.add_tensor("token_embd.weight", &[n_embd, n_vocab], GgmlType::Q8_0, embd_q8);
    dft.add_tensor("output.weight", &[n_embd, n_vocab], GgmlType::Q8_0, lm_head_q8);
    dft.add_tensor(
        "output_norm.weight",
        &[n_embd],
        GgmlType::F32,
        f32_bytes(&vec![1.0f32; n_embd]),
    );
    dft.add_tensor(
        "selector_hidden.weight",
        &[n_embd, dft_rank],
        GgmlType::Q8_0,
        quantize_f32_to_q8_0(&vec![0.02f32; dft_rank * n_embd]),
    );
    dft.add_tensor(
        "selector_predecessor.weight",
        &[dft_rank, n_vocab],
        GgmlType::Q8_0,
        quantize_f32_to_q8_0(&vec![0.02f32; n_vocab * dft_rank]),
    );
    dft.add_tensor(
        "selector_successor.weight",
        &[dft_rank, n_vocab],
        GgmlType::Q8_0,
        quantize_f32_to_q8_0(&vec![0.02f32; n_vocab * dft_rank]),
    );

    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    for il in 0..dft_layers {
        dft.add_tensor(
            &format!("blk.{}.attn_norm.weight", il),
            &[n_embd],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.attn_conv_proj.weight", il),
            &[n_embd, dft_conv_proj_dim],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; dft_conv_proj_dim * n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.attn_conv_base", il),
            &[2 * 2 * n_embd],
            GgmlType::F32,
            f32_bytes(&vec![0.5f32; 2 * 2 * n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.attn_q.weight", il),
            &[n_embd, q_dim],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; q_dim * n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.attn_k.weight", il),
            &[n_embd, kv_dim],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; kv_dim * n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.attn_v.weight", il),
            &[n_embd, kv_dim],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; kv_dim * n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.attn_q_norm.weight", il),
            &[head_dim],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; head_dim]),
        );
        dft.add_tensor(
            &format!("blk.{}.attn_k_norm.weight", il),
            &[head_dim],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; head_dim]),
        );
        dft.add_tensor(
            &format!("blk.{}.attn_output.weight", il),
            &[q_dim, n_embd],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; n_embd * q_dim]),
        );
        dft.add_tensor(
            &format!("blk.{}.ffn_norm.weight", il),
            &[n_embd],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.ffn_conv_proj.weight", il),
            &[n_embd, dft_conv_proj_dim],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; dft_conv_proj_dim * n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.ffn_conv_base", il),
            &[2 * 2 * n_embd],
            GgmlType::F32,
            f32_bytes(&vec![0.5f32; 2 * 2 * n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.ffn_gate.weight", il),
            &[n_embd, n_ff],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; n_ff * n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.ffn_up.weight", il),
            &[n_embd, n_ff],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; n_ff * n_embd]),
        );
        dft.add_tensor(
            &format!("blk.{}.ffn_down.weight", il),
            &[n_ff, n_embd],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&vec![0.01f32; n_embd * n_ff]),
        );
    }

    let mut tgt_gguf = GgufFile::from_bytes(tgt.build()).unwrap();
    let tok_array: Vec<GgufValue> = (0..n_vocab)
        .map(|i| match i {
            58 => GgufValue::String("<|vision_start|>".to_string()),
            59 => GgufValue::String("<|vision_end|>".to_string()),
            60 => GgufValue::String("<|image_pad|>".to_string()),
            61 => GgufValue::String("<|im_start|>".to_string()),
            62 => GgufValue::String("<|dflash_mask|>".to_string()),
            63 => GgufValue::String("<|im_end|>".to_string()),
            _ => GgufValue::String(format!("t{}", i)),
        })
        .collect();
    tgt_gguf
        .metadata
        .insert("tokenizer.ggml.tokens".to_string(), GgufValue::Array(tok_array));

    let dft_gguf = GgufFile::from_bytes(dft.build()).unwrap();
    (tgt_gguf, dft_gguf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_end_to_end_multimodal_and_speculative_rejection_sampling() {
        let (tgt_gguf, dft_gguf) = build_synthetic_qwen38_and_dflash2_ggufs();
        let mut cfg = EngineConfig::default();
        cfg.sampling = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            use_rejection_sampling: true,
            p_min: 0.0,
        };
        cfg.tree_budget = 16;

        let mut engine = AbyssEngine::from_gguf_files(tgt_gguf, Some(dft_gguf), None, cfg).unwrap();
        let rgb = vec![0.35f32; 64 * 64 * 3];
        let mut req = GenerationRequest::new("t1 t2 t3", 16);
        req.stop_on_eos = false;
        req.image_rgb = Some((&rgb, 64, 64));

        let out = engine.generate(&req).unwrap();
        assert_eq!(out.tokens.len(), 16);
        assert!(out.tokens.iter().all(|&t| t == 7));
        assert_eq!(out.target_n_past, out.draft_inject_pos as usize);
        assert!(out.spec_stats.acceptance_rate() >= 0.99);
        assert!(out.spec_stats.mean_tokens_per_step() >= 7.5);
    }

    #[test]
    fn test_q8_0_and_f16_kv_cache_parity_and_prefix_checkpoints() {
        let (tgt_q8, dft_q8) = build_synthetic_qwen38_and_dflash2_ggufs();
        let (tgt_f16, dft_f16) = build_synthetic_qwen38_and_dflash2_ggufs();

        let mut cfg_q8 = EngineConfig::default();
        cfg_q8.kv_type = KvCacheType::Q8_0;
        cfg_q8.checkpoint_every = 2;

        let mut cfg_f16 = EngineConfig::default();
        cfg_f16.kv_type = KvCacheType::F16;
        cfg_f16.checkpoint_every = 2;

        let mut eng_q8 = AbyssEngine::from_gguf_files(tgt_q8, Some(dft_q8), None, cfg_q8).unwrap();
        let mut eng_f16 = AbyssEngine::from_gguf_files(tgt_f16, Some(dft_f16), None, cfg_f16).unwrap();

        let mut req1 = GenerationRequest::new("t1 t2 t3 t4 t5", 8);
        req1.stop_on_eos = false;
        let out_q8 = eng_q8.generate(&req1).unwrap();
        let out_f16 = eng_f16.generate(&req1).unwrap();
        assert_eq!(out_q8.tokens, out_f16.tokens);

        let mut req2 = GenerationRequest::new("t1 t2 t3 t4 t5 t6", 8);
        req2.stop_on_eos = false;
        let out_cached = eng_q8.generate(&req2).unwrap();
        assert!(out_cached.cached_tokens >= 4);
        assert_eq!(out_cached.tokens, out_q8.tokens);
    }

    #[test]
    fn test_slot_save_and_restore_with_resume_file() {
        let (tgt_gguf, dft_gguf) = build_synthetic_qwen38_and_dflash2_ggufs();
        let mut cfg = EngineConfig::default();
        cfg.slot_save_path = std::env::temp_dir().join("abyss-test-slots");
        let mut engine = AbyssEngine::from_gguf_files(tgt_gguf, Some(dft_gguf), None, cfg).unwrap();

        let mut req = GenerationRequest::new("t1 t2 t3 t4", 8);
        req.stop_on_eos = false;
        let _ = engine.generate(&req).unwrap();

        let (bin_path, resume_path, n_saved) = engine.save_slot("test_slot.bin").unwrap();
        assert!(bin_path.exists());
        assert!(resume_path.exists());
        assert!(n_saved > 0);

        let erased = engine.erase_slot();
        assert_eq!(erased, n_saved);
        assert!(engine.active_slot.is_none());

        let restored = engine.restore_slot("test_slot.bin").unwrap();
        assert_eq!(restored, n_saved);
        assert!(engine.active_slot.is_some());
    }
}
