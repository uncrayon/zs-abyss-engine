use crate::gguf::GgufFile;
use crate::hip::{
    dispatch_gemm, fused_qkv_gate_imrope_kv_prep, fused_residual_rmsnorm_q8_1, rmsnorm_batch,
    swiglu_batch,
};
#[cfg(abyss_rocm)]
use crate::quant::GgmlType;
use crate::quant::{
    dequantize_row_to_f32, dot_f16_f32, dot_q8_0_f32, f32_to_fp16, mad_f16_f32, mad_q8_0_f32,
    quantize_row_q8_0_into, BlockQ8_1, KvCacheType,
};
use crate::turboquant;
use std::convert::TryInto;
#[cfg(abyss_rocm)]
use std::ffi::c_void;
#[cfg(abyss_rocm)]
use std::sync::{
    atomic::{AtomicU64, Ordering as AtomicOrdering},
    Mutex, OnceLock,
};

pub const FLASH_TILE_KV: usize = 64;

#[derive(Debug, Clone)]
pub struct Qwen38Config {
    pub n_vocab: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub full_attn_interval: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub mrope_sections: [usize; 4],
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub ssm_d_conv: usize,
    pub ssm_d_state: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    pub ssm_d_inner: usize,
    pub extract_layers: Vec<usize>,
    pub kv_type: KvCacheType,
}

impl Default for Qwen38Config {
    fn default() -> Self {
        Self {
            n_vocab: 248_320,
            n_layer: 64,
            n_embd: 5120,
            n_ff: 17_408,
            full_attn_interval: 4,
            n_head: 24,
            n_head_kv: 4,
            head_dim: 256,
            n_rot: 64,
            mrope_sections: [11, 11, 10, 0],
            rope_freq_base: 10_000_000.0,
            rms_eps: 1e-6,
            ssm_d_conv: 4,
            ssm_d_state: 128,
            ssm_n_group: 16,
            ssm_dt_rank: 48,
            ssm_d_inner: 6144,
            extract_layers: vec![6, 20, 34, 48, 62],
            kv_type: KvCacheType::Q8_0,
        }
    }
}

impl Qwen38Config {
    pub fn from_gguf(gguf: &GgufFile) -> Self {
        let mut cfg = Self::default();
        if let Some(v) = gguf.metadata.get("qwen35.embedding_length").and_then(|v| v.as_u32()) {
            cfg.n_embd = v as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.feed_forward_length").and_then(|v| v.as_u32()) {
            cfg.n_ff = v as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.block_count").and_then(|v| v.as_u32()) {
            let nextn = gguf
                .metadata
                .get("qwen35.nextn_predict_layers")
                .and_then(|x| x.as_u32())
                .unwrap_or(0);
            cfg.n_layer = (v.saturating_sub(nextn)) as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.attention.head_count").and_then(|v| v.as_u32()) {
            cfg.n_head = v as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.attention.head_count_kv").and_then(|v| v.as_u32()) {
            cfg.n_head_kv = v as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.attention.key_length").and_then(|v| v.as_u32()) {
            cfg.head_dim = v as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.rope.dimension_count").and_then(|v| v.as_u32()) {
            cfg.n_rot = v as usize;
        }
        if let Some(arr) = gguf.metadata.get("qwen35.rope.dimension_sections").and_then(|v| v.as_i32_vec()) {
            for (i, &val) in arr.iter().take(4).enumerate() {
                cfg.mrope_sections[i] = val.max(0) as usize;
            }
        }
        if let Some(v) = gguf.metadata.get("qwen35.rope.freq_base").and_then(|v| v.as_f32()) {
            cfg.rope_freq_base = v;
        }
        if let Some(v) = gguf
            .metadata
            .get("qwen35.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
        {
            cfg.rms_eps = v;
        }
        if let Some(v) = gguf.metadata.get("qwen35.ssm.conv_kernel").and_then(|v| v.as_u32()) {
            cfg.ssm_d_conv = v as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.ssm.state_size").and_then(|v| v.as_u32()) {
            cfg.ssm_d_state = v as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.ssm.group_count").and_then(|v| v.as_u32()) {
            cfg.ssm_n_group = v as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.ssm.time_step_rank").and_then(|v| v.as_u32()) {
            cfg.ssm_dt_rank = v as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.ssm.inner_size").and_then(|v| v.as_u32()) {
            cfg.ssm_d_inner = v as usize;
        }
        if let Some(v) = gguf.metadata.get("qwen35.full_attention_interval").and_then(|v| v.as_u32()) {
            cfg.full_attn_interval = v as usize;
        }
        if let Ok((info, _)) = gguf.tensor_bytes("token_embd.weight") {
            if info.dims.len() >= 2 {
                cfg.n_vocab = info.dims[1];
            }
        }
        cfg
    }

    #[inline]
    pub fn is_recurrent_layer(&self, il: usize) -> bool {
        (il + 1) % self.full_attn_interval != 0
    }

    #[inline]
    pub fn ssm_conv_dim(&self) -> usize {
        2 * self.ssm_n_group * self.ssm_d_state + self.ssm_d_inner
    }
}

#[derive(Clone, Debug)]
pub struct DeltaNetLayerState {
    pub conv_hist: Vec<f32>,
    pub ssm_state: Vec<f32>,
}

impl DeltaNetLayerState {
    pub fn new(cfg: &Qwen38Config) -> Self {
        let conv_dim = cfg.ssm_conv_dim();
        let hist_len = cfg.ssm_d_conv.saturating_sub(1) * conv_dim;
        let state_len = cfg.ssm_dt_rank * cfg.ssm_d_state * cfg.ssm_d_state;
        Self {
            conv_hist: vec![0.0f32; hist_len],
            ssm_state: vec![0.0f32; state_len],
        }
    }
}

#[derive(Clone, Debug)]
pub struct FullAttentionKvCache {
    pub kv_type: KvCacheType,
    pub kv_dim: usize,
    pub k_q8: Vec<u8>,
    pub v_q8: Vec<u8>,
    pub k_f16: Vec<u16>,
    pub v_f16: Vec<u16>,
    k_turbo: Vec<u8>,
    v_turbo: Vec<u8>,
    pub k_f32_fallback: Vec<f32>,
    pub v_f32_fallback: Vec<f32>,
    pub len: usize,
}

impl FullAttentionKvCache {
    pub fn new(kv_dim: usize, initial_cap: usize, kv_type: KvCacheType) -> Self {
        let use_q8 = kv_type == KvCacheType::Q8_0 && kv_dim % 32 == 0;
        let row_q8 = if use_q8 { (kv_dim / 32) * 34 } else { 0 };
        let turbo = kv_type == KvCacheType::TurboQuant4;
        let row_turbo = if turbo { kv_type.row_bytes(kv_dim) } else { 0 };
        let float_fallback = !use_q8 && !turbo && kv_type != KvCacheType::F16;
        Self {
            kv_type,
            kv_dim,
            k_q8: Vec::with_capacity(initial_cap * row_q8),
            v_q8: Vec::with_capacity(initial_cap * row_q8),
            k_f16: if kv_type == KvCacheType::F16 {
                Vec::with_capacity(initial_cap * kv_dim)
            } else {
                Vec::new()
            },
            v_f16: if kv_type == KvCacheType::F16 {
                Vec::with_capacity(initial_cap * kv_dim)
            } else {
                Vec::new()
            },
            k_turbo: Vec::with_capacity(initial_cap * row_turbo),
            v_turbo: Vec::with_capacity(initial_cap * row_turbo),
            k_f32_fallback: if float_fallback {
                Vec::with_capacity(initial_cap * kv_dim)
            } else {
                Vec::new()
            },
            v_f32_fallback: if float_fallback {
                Vec::with_capacity(initial_cap * kv_dim)
            } else {
                Vec::new()
            },
            len: 0,
        }
    }

    #[inline]
    pub fn is_q8_aligned(&self) -> bool {
        self.kv_type == KvCacheType::Q8_0 && self.kv_dim % 32 == 0
    }

    pub fn push_token_kv(&mut self, k_row: &[f32], v_row: &[f32]) {
        if self.is_q8_aligned() {
            let row_bytes = (self.kv_dim / 32) * 34;
            let old_len = self.k_q8.len();
            self.k_q8.resize(old_len + row_bytes, 0);
            self.v_q8.resize(old_len + row_bytes, 0);
            quantize_row_q8_0_into(k_row, &mut self.k_q8[old_len..old_len + row_bytes]);
            quantize_row_q8_0_into(v_row, &mut self.v_q8[old_len..old_len + row_bytes]);
        } else if self.kv_type == KvCacheType::F16 {
            self.k_f16.extend(k_row.iter().map(|&x| f32_to_fp16(x)));
            self.v_f16.extend(v_row.iter().map(|&x| f32_to_fp16(x)));
        } else if self.kv_type == KvCacheType::TurboQuant4 {
            let rb = self.kv_type.row_bytes(self.kv_dim);
            let start = self.k_turbo.len();
            assert_eq!(k_row.len(), self.kv_dim);
            assert_eq!(v_row.len(), self.kv_dim);
            assert_eq!(self.kv_dim % turboquant::HEAD_DIM, 0);
            self.k_turbo.resize(start + rb, 0);
            self.v_turbo.resize(start + rb, 0);
            for (input, packet) in k_row.chunks_exact(turboquant::HEAD_DIM)
                .zip(self.k_turbo[start..].chunks_exact_mut(turboquant::HEAD_BYTES))
            {
                turboquant::encode_key(input, packet);
            }
            for (input, packet) in v_row.chunks_exact(turboquant::HEAD_DIM)
                .zip(self.v_turbo[start..].chunks_exact_mut(turboquant::HEAD_BYTES))
            {
                turboquant::encode_value(input, packet);
            }
        } else {
            self.k_f32_fallback.extend_from_slice(k_row);
            self.v_f32_fallback.extend_from_slice(v_row);
        }
        self.len += 1;
    }

    pub fn copy_slot(&mut self, src_idx: usize, dst_idx: usize) {
        if src_idx == dst_idx {
            return;
        }
        if self.is_q8_aligned() {
            let rb = (self.kv_dim / 32) * 34;
            self.k_q8.copy_within(src_idx * rb..(src_idx + 1) * rb, dst_idx * rb);
            self.v_q8.copy_within(src_idx * rb..(src_idx + 1) * rb, dst_idx * rb);
        } else if self.kv_type == KvCacheType::F16 {
            let d = self.kv_dim;
            self.k_f16.copy_within(src_idx * d..(src_idx + 1) * d, dst_idx * d);
            self.v_f16.copy_within(src_idx * d..(src_idx + 1) * d, dst_idx * d);
        } else if self.kv_type == KvCacheType::TurboQuant4 {
            let rb = self.kv_type.row_bytes(self.kv_dim);
            self.k_turbo.copy_within(src_idx * rb..(src_idx + 1) * rb, dst_idx * rb);
            self.v_turbo.copy_within(src_idx * rb..(src_idx + 1) * rb, dst_idx * rb);
        } else {
            let d = self.kv_dim;
            self.k_f32_fallback.copy_within(src_idx * d..(src_idx + 1) * d, dst_idx * d);
            self.v_f32_fallback.copy_within(src_idx * d..(src_idx + 1) * d, dst_idx * d);
        }
    }

    pub fn truncate(&mut self, new_len: usize, _kv_dim: usize) {
        if new_len < self.len {
            self.len = new_len;
            if self.is_q8_aligned() {
                let rb = (self.kv_dim / 32) * 34;
                self.k_q8.truncate(new_len * rb);
                self.v_q8.truncate(new_len * rb);
            } else if self.kv_type == KvCacheType::F16 {
                self.k_f16.truncate(new_len * self.kv_dim);
                self.v_f16.truncate(new_len * self.kv_dim);
            } else if self.kv_type == KvCacheType::TurboQuant4 {
                let bytes = new_len * self.kv_type.row_bytes(self.kv_dim);
                self.k_turbo.truncate(bytes);
                self.v_turbo.truncate(bytes);
            } else {
                self.k_f32_fallback.truncate(new_len * self.kv_dim);
                self.v_f32_fallback.truncate(new_len * self.kv_dim);
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.k_q8.len()
            + self.v_q8.len()
            + self.k_turbo.len() + self.v_turbo.len()
            + (self.k_f16.len() + self.v_f16.len()) * 2
            + (self.k_f32_fallback.len() + self.v_f32_fallback.len()) * 4
    }
}

#[derive(Clone, Debug)]
pub struct Qwen38RuntimeState {
    pub deltanet_slots: Vec<Option<Vec<DeltaNetLayerState>>>,
    pub full_attn_kv: Vec<Option<FullAttentionKvCache>>,
    pub n_past: usize,
    pub rope_pos: i32,
    pub max_tree_slots: usize,
    pub gpu_epoch: u64,
    pub gpu_step_seq: u64,
}

impl Qwen38RuntimeState {
    pub fn new(cfg: &Qwen38Config, max_tree_slots: usize) -> Self {
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let mut deltanet_slots = Vec::with_capacity(cfg.n_layer);
        let mut full_attn_kv = Vec::with_capacity(cfg.n_layer);

        for il in 0..cfg.n_layer {
            if cfg.is_recurrent_layer(il) {
                let slots = (0..max_tree_slots.max(1))
                    .map(|_| DeltaNetLayerState::new(cfg))
                    .collect();
                deltanet_slots.push(Some(slots));
                full_attn_kv.push(None);
            } else {
                deltanet_slots.push(None);
                full_attn_kv.push(Some(FullAttentionKvCache::new(kv_dim, 256, cfg.kv_type)));
            }
        }

        Self {
            deltanet_slots,
            full_attn_kv,
            n_past: 0,
            rope_pos: 0,
            max_tree_slots: max_tree_slots.max(1),
            gpu_epoch: 0,
            gpu_step_seq: 0,
        }
    }

    pub fn clone_slot0(&self) -> Self {
        let deltanet_slots = self
            .deltanet_slots
            .iter()
            .map(|opt| opt.as_ref().map(|slots| vec![slots[0].clone()]))
            .collect();
        Self {
            deltanet_slots,
            full_attn_kv: self.full_attn_kv.clone(),
            n_past: self.n_past,
            rope_pos: self.rope_pos,
            max_tree_slots: self.max_tree_slots,
            gpu_epoch: self.gpu_epoch,
            gpu_step_seq: self.gpu_step_seq,
        }
    }

    pub fn restore_full_slots(&self) -> Self {
        let max_slots = self.max_tree_slots.max(1);
        let deltanet_slots = self
            .deltanet_slots
            .iter()
            .map(|opt| {
                opt.as_ref().map(|slots| {
                    let s0 = slots[0].clone();
                    if slots.len() >= max_slots {
                        slots.clone()
                    } else {
                        (0..max_slots).map(|_| s0.clone()).collect()
                    }
                })
            })
            .collect();
        Self {
            deltanet_slots,
            full_attn_kv: self.full_attn_kv.clone(),
            n_past: self.n_past,
            rope_pos: self.rope_pos,
            max_tree_slots: max_slots,
            gpu_epoch: self.gpu_epoch,
            gpu_step_seq: self.gpu_step_seq,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let mut total = 0usize;
        for s_opt in &self.deltanet_slots {
            if let Some(slots) = s_opt {
                if let Some(s0) = slots.first() {
                    total += (s0.conv_hist.len() + s0.ssm_state.len()) * 4;
                }
            }
        }
        for kv_opt in &self.full_attn_kv {
            if let Some(kv) = kv_opt {
                total += kv.memory_bytes();
            }
        }
        total
    }

    pub fn commit_verified_tree_path(
        &mut self,
        cfg: &Qwen38Config,
        base_n_past: usize,
        accepted_tree_slots: &[usize],
        terminal_slot: usize,
    ) {
        #[cfg(abyss_rocm)]
        if self.gpu_epoch != 0 {
            gpu_target::gpu_commit_verified_tree_path(
                self,
                cfg,
                base_n_past,
                accepted_tree_slots,
                terminal_slot,
            );
            return;
        }
        let _ = cfg;

        if terminal_slot != 0 {
            for layer_opt in &mut self.deltanet_slots {
                if let Some(slots) = layer_opt {
                    let chosen = slots[terminal_slot].clone();
                    slots[0] = chosen;
                }
            }
        }

        for kv_opt in &mut self.full_attn_kv {
            if let Some(kv) = kv_opt {
                let kv_dim = kv.kv_dim;
                for (new_offset, &tree_slot) in accepted_tree_slots.iter().enumerate() {
                    let src_idx = base_n_past + tree_slot;
                    let dst_idx = base_n_past + new_offset;
                    kv.copy_slot(src_idx, dst_idx);
                }
                kv.truncate(base_n_past + accepted_tree_slots.len(), kv_dim);
            }
        }

        self.n_past = base_n_past + accepted_tree_slots.len();
        self.rope_pos += accepted_tree_slots.len() as i32;
    }

    pub(crate) fn has_kv_format(&self, format: KvCacheType) -> bool {
        self.full_attn_kv.iter().flatten().all(|layer| layer.kv_type == format)
    }

    pub fn sync_gpu_to_host(&mut self, cfg: &Qwen38Config) -> Result<(), String> {
        #[cfg(abyss_rocm)]
        if self.gpu_epoch != 0 {
            gpu_target::gpu_sync_to_host(self, cfg)?;
        }
        let _ = cfg;
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.n_past as u64).to_le_bytes());
        out.extend_from_slice(&self.rope_pos.to_le_bytes());
        out.extend_from_slice(&(self.max_tree_slots as u64).to_le_bytes());
        out.extend_from_slice(&(self.deltanet_slots.len() as u64).to_le_bytes());

        for il in 0..self.deltanet_slots.len() {
            if let Some(ref slots) = self.deltanet_slots[il] {
                out.push(1u8);
                let s0 = &slots[0];
                out.extend_from_slice(&(s0.conv_hist.len() as u64).to_le_bytes());
                for &v in &s0.conv_hist {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out.extend_from_slice(&(s0.ssm_state.len() as u64).to_le_bytes());
                for &v in &s0.ssm_state {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            } else if let Some(ref kv) = self.full_attn_kv[il] {
                out.push(2u8);
                let kt = match kv.kv_type {
                    KvCacheType::Q8_0 => 0u8,
                    KvCacheType::F16 => 1u8,
                    KvCacheType::TurboQuant4 => 2u8,
                };
                out.push(kt);
                out.extend_from_slice(&(kv.kv_dim as u64).to_le_bytes());
                out.extend_from_slice(&(kv.len as u64).to_le_bytes());
                let (keys, values) = match kv.kv_type {
                    KvCacheType::TurboQuant4 => (&kv.k_turbo, &kv.v_turbo),
                    _ => (&kv.k_q8, &kv.v_q8),
                };
                for packed in [keys, values] {
                    out.extend_from_slice(&(packed.len() as u64).to_le_bytes());
                    out.extend_from_slice(packed);
                }
                out.extend_from_slice(&(kv.k_f16.len() as u64).to_le_bytes());
                for &u in &kv.k_f16 {
                    out.extend_from_slice(&u.to_le_bytes());
                }
                out.extend_from_slice(&(kv.v_f16.len() as u64).to_le_bytes());
                for &u in &kv.v_f16 {
                    out.extend_from_slice(&u.to_le_bytes());
                }
                out.extend_from_slice(&(kv.k_f32_fallback.len() as u64).to_le_bytes());
                for &f in &kv.k_f32_fallback {
                    out.extend_from_slice(&f.to_le_bytes());
                }
                out.extend_from_slice(&(kv.v_f32_fallback.len() as u64).to_le_bytes());
                for &f in &kv.v_f32_fallback {
                    out.extend_from_slice(&f.to_le_bytes());
                }
            } else {
                out.push(0u8);
            }
        }
        out
    }

    pub fn from_bytes(buf: &[u8], cursor: &mut usize) -> Result<Self, String> {
        let read_u64 = |b: &[u8], c: &mut usize| -> Result<u64, String> {
            Ok(u64::from_le_bytes(read_state_bytes(b, c, 8)?.try_into().unwrap()))
        };
        let n_past = read_u64(buf, cursor)? as usize;
        if *cursor + 4 > buf.len() {
            return Err("EOF reading rope_pos".into());
        }
        let rope_pos = i32::from_le_bytes(buf[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        let max_tree_slots = read_u64(buf, cursor)? as usize;
        let n_layer = read_u64(buf, cursor)? as usize;
        if n_layer > buf.len().saturating_sub(*cursor) {
            return Err("Checkpoint layer count exceeds the remaining data".into());
        }

        let mut deltanet_slots = Vec::with_capacity(n_layer);
        let mut full_attn_kv = Vec::with_capacity(n_layer);

        for _ in 0..n_layer {
            let tag = read_state_bytes(buf, cursor, 1)?[0];
            if tag == 1 {
                let c_len = read_u64(buf, cursor)? as usize;
                let conv_hist = read_state_array(buf, cursor, c_len, f32::from_le_bytes)?;
                let s_len = read_u64(buf, cursor)? as usize;
                let ssm_state = read_state_array(buf, cursor, s_len, f32::from_le_bytes)?;
                let base = DeltaNetLayerState { conv_hist, ssm_state };
                let slots = (0..max_tree_slots.max(1)).map(|_| base.clone()).collect();
                deltanet_slots.push(Some(slots));
                full_attn_kv.push(None);
            } else if tag == 2 {
                let kv_type = match read_state_bytes(buf, cursor, 1)?[0] {
                    0 => KvCacheType::Q8_0,
                    1 => KvCacheType::F16,
                    2 => KvCacheType::TurboQuant4,
                    tag => return Err(format!("Unknown checkpoint KV format {tag}")),
                };
                let kv_dim = read_u64(buf, cursor)? as usize;
                let len = read_u64(buf, cursor)? as usize;
                let keys_len = read_u64(buf, cursor)? as usize;
                let keys = read_state_bytes(buf, cursor, keys_len)?;
                let values_len = read_u64(buf, cursor)? as usize;
                let values = read_state_bytes(buf, cursor, values_len)?;
                let kf16_len = read_u64(buf, cursor)? as usize;
                let k_f16 = read_state_array(buf, cursor, kf16_len, u16::from_le_bytes)?;
                let vf16_len = read_u64(buf, cursor)? as usize;
                let v_f16 = read_state_array(buf, cursor, vf16_len, u16::from_le_bytes)?;
                let kf32_len = read_u64(buf, cursor)? as usize;
                let k_f32_fallback = read_state_array(buf, cursor, kf32_len, f32::from_le_bytes)?;
                let vf32_len = read_u64(buf, cursor)? as usize;
                let v_f32_fallback = read_state_array(buf, cursor, vf32_len, f32::from_le_bytes)?;
                let (k_q8, v_q8, k_turbo, v_turbo) = if kv_type == KvCacheType::TurboQuant4 {
                    let expected = len.checked_mul(kv_type.row_bytes(kv_dim));
                    if kv_dim == 0 || kv_dim % turboquant::HEAD_DIM != 0 || n_past != len
                        || expected != Some(keys.len()) || keys.len() != values.len()
                        || [kf16_len, vf16_len, kf32_len, vf32_len] != [0; 4]
                    {
                        return Err("Invalid TurboQuant checkpoint KV geometry".into());
                    }
                    (Vec::new(), Vec::new(), keys.to_vec(), values.to_vec())
                } else {
                    (keys.to_vec(), values.to_vec(), Vec::new(), Vec::new())
                };
                deltanet_slots.push(None);
                full_attn_kv.push(Some(FullAttentionKvCache {
                    kv_type,
                    kv_dim,
                    k_q8,
                    v_q8,
                    k_f16,
                    v_f16,
                    k_turbo,
                    v_turbo,
                    k_f32_fallback,
                    v_f32_fallback,
                    len,
                }));
            } else if tag == 0 {
                deltanet_slots.push(None);
                full_attn_kv.push(None);
            } else {
                return Err(format!("Unknown checkpoint layer tag {tag}"));
            }
        }

        Ok(Self {
            deltanet_slots,
            full_attn_kv,
            n_past,
            rope_pos,
            max_tree_slots,
            gpu_epoch: 0,
            gpu_step_seq: 0,
        })
    }
}

pub(crate) fn read_state_bytes<'a>(buf: &'a [u8], cursor: &mut usize, count: usize) -> Result<&'a [u8], String> {
    let end = cursor.checked_add(count).ok_or("Checkpoint offset overflow")?;
    let bytes = buf.get(*cursor..end).ok_or("Truncated checkpoint")?;
    *cursor = end;
    Ok(bytes)
}

fn read_state_array<T, const SIZE: usize>(
    buf: &[u8], cursor: &mut usize, count: usize, decode: impl Fn([u8; SIZE]) -> T,
) -> Result<Vec<T>, String> {
    let bytes = count.checked_mul(SIZE).ok_or("Checkpoint array length overflow")?;
    Ok(read_state_bytes(buf, cursor, bytes)?.chunks_exact(SIZE)
        .map(|bytes| decode(bytes.try_into().unwrap())).collect())
}

pub struct TargetForwardOutput {
    pub logits: Vec<f32>,
    pub extracted_dflash_features: Vec<f32>,
}

pub fn build_tree_causal_bitmask(n_tokens: usize, tree_parents: Option<&[Option<usize>]>) -> [u16; 64] {
    let mut masks = [0u16; 64];
    for t in 0..n_tokens.min(64) {
        if let Some(parents) = tree_parents {
            let mut cur = Some(t);
            while let Some(node_idx) = cur {
                if node_idx < 16 {
                    masks[t] |= 1u16 << node_idx;
                }
                cur = parents[node_idx];
            }
        } else {
            for j in 0..=t.min(15) {
                masks[t] |= 1u16 << j;
            }
        }
    }
    masks
}

pub fn tree_flash_decoding_gqa(
    q_normed: &[f32],
    gate: &[f32],
    kv_cache: &FullAttentionKvCache,
    n_tokens: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    base_n_past: usize,
    tree_parents: Option<&[Option<usize>]>,
) -> Vec<f32> {
    let q_dim = n_head * head_dim;
    let gqa_ratio = n_head / n_head_kv;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let tree_masks = build_tree_causal_bitmask(n_tokens, tree_parents);

    let n_queries = n_tokens * n_head;
    let mut m_i = vec![f32::NEG_INFINITY; n_queries];
    let mut l_i = vec![0.0f32; n_queries];
    let mut acc_o = vec![0.0f32; n_tokens * q_dim];

    let max_kv_total = base_n_past + n_tokens;
    let use_q8_head = kv_cache.is_q8_aligned() && head_dim % 32 == 0;
    let head_q8_bytes = (head_dim / 32) * 34;
    let turbo_queries = (kv_cache.kv_type == KvCacheType::TurboQuant4).then(|| {
        q_normed.chunks_exact(turboquant::HEAD_DIM).map(turboquant::prepare_query).collect::<Vec<_>>()
    });

    for kv_h in 0..n_head_kv {
        for page_start in (0..max_kv_total).step_by(FLASH_TILE_KV) {
            let page_end = (page_start + FLASH_TILE_KV).min(max_kv_total);
            for kv_idx in page_start..page_end {
                for t in 0..n_tokens {
                    if kv_idx > base_n_past + t {
                        continue;
                    }
                    if kv_idx >= base_n_past && tree_parents.is_some() {
                        let slot = kv_idx - base_n_past;
                        if slot < 16 && ((tree_masks[t] >> slot) & 1) == 0 {
                            continue;
                        }
                    }

                    for gh in 0..gqa_ratio {
                        let h = kv_h * gqa_ratio + gh;
                        let q_idx = t * n_head + h;
                        let q_vec = &q_normed[q_idx * head_dim..(q_idx + 1) * head_dim];

                        let turbo_offset = (kv_idx * n_head_kv + kv_h) * turboquant::HEAD_BYTES;
                        let dot = if let Some(queries) = &turbo_queries {
                            turboquant::key_dot(&queries[q_idx], &kv_cache.k_turbo[
                                turbo_offset..turbo_offset + turboquant::HEAD_BYTES])
                        } else if use_q8_head {
                            let off = (kv_idx * n_head_kv + kv_h) * head_q8_bytes;
                            dot_q8_0_f32(&kv_cache.k_q8[off..off + head_q8_bytes], q_vec)
                        } else if kv_cache.kv_type == KvCacheType::F16 {
                            let off = (kv_idx * n_head_kv + kv_h) * head_dim;
                            dot_f16_f32(&kv_cache.k_f16[off..off + head_dim], q_vec)
                        } else {
                            let off = (kv_idx * n_head_kv + kv_h) * head_dim;
                            let k_slice = &kv_cache.k_f32_fallback[off..off + head_dim];
                            let mut d_acc = 0.0f32;
                            for d in 0..head_dim {
                                d_acc = q_vec[d].mul_add(k_slice[d], d_acc);
                            }
                            d_acc
                        };

                        let s = dot * scale;
                        let m_prev = m_i[q_idx];
                        let m_new = m_prev.max(s);
                        let alpha = if m_prev == f32::NEG_INFINITY {
                            0.0
                        } else {
                            (m_prev - m_new).exp()
                        };
                        let p = (s - m_new).exp();
                        l_i[q_idx] = l_i[q_idx] * alpha + p;
                        m_i[q_idx] = m_new;

                        let out_slice = &mut acc_o[q_idx * head_dim..(q_idx + 1) * head_dim];
                        if alpha != 1.0 {
                            for v in out_slice.iter_mut() {
                                *v *= alpha;
                            }
                        }
                        if turbo_queries.is_some() {
                            turboquant::value_mad(&kv_cache.v_turbo[
                                turbo_offset..turbo_offset + turboquant::HEAD_BYTES], p, out_slice);
                        } else if use_q8_head {
                            let off = (kv_idx * n_head_kv + kv_h) * head_q8_bytes;
                            mad_q8_0_f32(&kv_cache.v_q8[off..off + head_q8_bytes], p, out_slice);
                        } else if kv_cache.kv_type == KvCacheType::F16 {
                            let off = (kv_idx * n_head_kv + kv_h) * head_dim;
                            mad_f16_f32(&kv_cache.v_f16[off..off + head_dim], p, out_slice);
                        } else {
                            let off = (kv_idx * n_head_kv + kv_h) * head_dim;
                            let v_slice = &kv_cache.v_f32_fallback[off..off + head_dim];
                            for d in 0..head_dim {
                                out_slice[d] = p.mul_add(v_slice[d], out_slice[d]);
                            }
                        }
                    }
                }
            }
        }
    }

    for q_idx in 0..n_queries {
        let inv_l = 1.0 / l_i[q_idx].max(1e-12);
        let out_slice = &mut acc_o[q_idx * head_dim..(q_idx + 1) * head_dim];
        let gate_slice = &gate[q_idx * head_dim..(q_idx + 1) * head_dim];
        if turbo_queries.is_some() {
            turboquant::inverse_rotate_in_place(out_slice);
        }
        for d in 0..head_dim {
            let sig_g = 1.0 / (1.0 + (-gate_slice[d]).exp());
            out_slice[d] = (out_slice[d] * inv_l) * sig_g;
        }
    }

    acc_o
}

pub struct Qwen38TargetModel {
    pub cfg: Qwen38Config,
}

impl Qwen38TargetModel {
    pub fn from_gguf(gguf: &GgufFile) -> Self {
        Self {
            cfg: Qwen38Config::from_gguf(gguf),
        }
    }

    pub fn embed_tokens(&self, gguf: &GgufFile, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let (info, raw) = gguf.tensor_bytes("token_embd.weight")?;
        let n_embd = self.cfg.n_embd;
        let row_bytes = info.dtype.row_bytes(n_embd);
        let mut out = vec![0.0f32; tokens.len() * n_embd];

        for (i, &tok) in tokens.iter().enumerate() {
            let idx = (tok as usize).min(self.cfg.n_vocab - 1);
            let row_slice = &raw[idx * row_bytes..(idx + 1) * row_bytes];
            dequantize_row_to_f32(row_slice, info.dtype, n_embd, 1.0, &mut out[i * n_embd..(i + 1) * n_embd]);
        }
        Ok(out)
    }

    pub fn forward_embd(
        &self,
        gguf: &GgufFile,
        state: &mut Qwen38RuntimeState,
        input_embd: &[f32],
        pos_4d: &[[i32; 4]],
        tree_parents: Option<&[Option<usize>]>,
        compute_all_logits: bool,
    ) -> Result<TargetForwardOutput, String> {
        self.cfg.kv_type.validate_head_dim(self.cfg.head_dim)?;
        if !state.has_kv_format(self.cfg.kv_type) {
            return Err("Target runtime KV cache format does not match the model".into());
        }
        let n_tokens = pos_4d.len();
        assert_eq!(input_embd.len(), n_tokens * self.cfg.n_embd);

        #[cfg(abyss_rocm)]
        if let Some(gpu_res) = gpu_target::try_forward_embd_gpu(
            self,
            gguf,
            state,
            input_embd,
            pos_4d,
            tree_parents,
            compute_all_logits,
        )? {
            return Ok(gpu_res);
        }

        let n_embd = self.cfg.n_embd;
        let n_extract = self.cfg.extract_layers.len();
        let n_embd_enc = n_extract * n_embd;
        let mut extracted_dflash_features = vec![0.0f32; n_tokens * n_embd_enc];

        let mut hidden = input_embd.to_vec();
        let mut normed = vec![0.0f32; n_tokens * n_embd];
        let mut q8_1_scratch = vec![
            BlockQ8_1 {
                d: 0,
                s: 0,
                qs: [0; 8]
            };
            n_tokens * (n_embd / 32).max(1)
        ];

        let base_n_past = state.n_past;
        let is_tree_mode = tree_parents.is_some();

        for il in 0..self.cfg.n_layer {
            if let Some(ext_pos) = self.cfg.extract_layers.iter().position(|&x| x == il) {
                for t in 0..n_tokens {
                    let src = &hidden[t * n_embd..(t + 1) * n_embd];
                    let dst = &mut extracted_dflash_features
                        [t * n_embd_enc + ext_pos * n_embd..t * n_embd_enc + (ext_pos + 1) * n_embd];
                    dst.copy_from_slice(src);
                }
            }

            let attn_norm_w = gguf.tensor_to_f32_vec(&format!("blk.{}.attn_norm.weight", il))?;
            fused_residual_rmsnorm_q8_1(
                &mut hidden,
                None,
                &attn_norm_w,
                &mut normed,
                Some(&mut q8_1_scratch),
                n_embd,
                n_tokens,
                self.cfg.rms_eps,
            );

            let attn_out = if self.cfg.is_recurrent_layer(il) {
                self.forward_layer_deltanet(
                    gguf,
                    il,
                    &normed,
                    n_tokens,
                    state.deltanet_slots[il].as_mut().unwrap(),
                    tree_parents,
                )?
            } else {
                self.forward_layer_full_attn(
                    gguf,
                    il,
                    &normed,
                    pos_4d,
                    n_tokens,
                    state.full_attn_kv[il].as_mut().unwrap(),
                    base_n_past,
                    tree_parents,
                )?
            };

            let post_norm_w = gguf.tensor_to_f32_vec(&format!("blk.{}.post_attention_norm.weight", il))?;
            fused_residual_rmsnorm_q8_1(
                &mut hidden,
                Some(&attn_out),
                &post_norm_w,
                &mut normed,
                Some(&mut q8_1_scratch),
                n_embd,
                n_tokens,
                self.cfg.rms_eps,
            );

            let ffn_out = self.forward_layer_ffn(gguf, il, &normed, n_tokens)?;
            for i in 0..hidden.len() {
                hidden[i] += ffn_out[i];
            }
        }

        if !is_tree_mode {
            state.n_past = base_n_past + n_tokens;
        }

        let out_norm_w = gguf.tensor_to_f32_vec("output_norm.weight")?;
        let out_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let (out_info, out_raw) = gguf.tensor_bytes(out_name)?;
        let out_scale = gguf.optional_scalar_scale(out_name);

        let logits = if compute_all_logits || is_tree_mode {
            rmsnorm_batch(&hidden, &out_norm_w, &mut normed, n_embd, n_tokens, self.cfg.rms_eps);
            let mut all_logits = vec![0.0f32; n_tokens * self.cfg.n_vocab];
            dispatch_gemm(
                out_raw,
                out_info.dtype,
                out_scale,
                None,
                &normed,
                &mut all_logits,
                n_embd,
                self.cfg.n_vocab,
                n_tokens,
            );
            all_logits
        } else {
            let last_hidden = &hidden[(n_tokens - 1) * n_embd..n_tokens * n_embd];
            let mut last_normed = vec![0.0f32; n_embd];
            rmsnorm_batch(last_hidden, &out_norm_w, &mut last_normed, n_embd, 1, self.cfg.rms_eps);
            let mut last_logits = vec![0.0f32; self.cfg.n_vocab];
            dispatch_gemm(
                out_raw,
                out_info.dtype,
                out_scale,
                None,
                &last_normed,
                &mut last_logits,
                n_embd,
                self.cfg.n_vocab,
                1,
            );
            last_logits
        };

        Ok(TargetForwardOutput {
            logits,
            extracted_dflash_features,
        })
    }

    fn forward_layer_deltanet(
        &self,
        gguf: &GgufFile,
        il: usize,
        normed: &[f32],
        n_tokens: usize,
        slots: &mut [DeltaNetLayerState],
        tree_parents: Option<&[Option<usize>]>,
    ) -> Result<Vec<f32>, String> {
        let n_embd = self.cfg.n_embd;
        let d_state = self.cfg.ssm_d_state;
        let n_k_heads = self.cfg.ssm_n_group;
        let n_v_heads = self.cfg.ssm_dt_rank;
        let key_dim = n_k_heads * d_state;
        let val_dim = n_v_heads * d_state;
        let conv_dim = 2 * key_dim + val_dim;
        let d_conv = self.cfg.ssm_d_conv;

        let qkv_name = format!("blk.{}.attn_qkv.weight", il);
        let (qkv_info, qkv_raw) = gguf.tensor_bytes(&qkv_name)?;
        let qkv_s = gguf.optional_scalar_scale(&qkv_name);
        let mut qkv_mixed = vec![0.0f32; n_tokens * conv_dim];
        dispatch_gemm(qkv_raw, qkv_info.dtype, qkv_s, None, normed, &mut qkv_mixed, n_embd, conv_dim, n_tokens);

        let gate_name = format!("blk.{}.attn_gate.weight", il);
        let (gate_info, gate_raw) = gguf.tensor_bytes(&gate_name)?;
        let gate_s = gguf.optional_scalar_scale(&gate_name);
        let mut z_gate = vec![0.0f32; n_tokens * val_dim];
        dispatch_gemm(gate_raw, gate_info.dtype, gate_s, None, normed, &mut z_gate, n_embd, val_dim, n_tokens);

        let beta_name = format!("blk.{}.ssm_beta.weight", il);
        let (beta_info, beta_raw) = gguf.tensor_bytes(&beta_name)?;
        let beta_s = gguf.optional_scalar_scale(&beta_name);
        let mut beta_proj = vec![0.0f32; n_tokens * n_v_heads];
        dispatch_gemm(beta_raw, beta_info.dtype, beta_s, None, normed, &mut beta_proj, n_embd, n_v_heads, n_tokens);

        let alpha_name = format!("blk.{}.ssm_alpha.weight", il);
        let (alpha_info, alpha_raw) = gguf.tensor_bytes(&alpha_name)?;
        let alpha_s = gguf.optional_scalar_scale(&alpha_name);
        let mut alpha_proj = vec![0.0f32; n_tokens * n_v_heads];
        dispatch_gemm(alpha_raw, alpha_info.dtype, alpha_s, None, normed, &mut alpha_proj, n_embd, n_v_heads, n_tokens);

        let conv_w = gguf.tensor_to_f32_vec(&format!("blk.{}.ssm_conv1d.weight", il))?;
        let ssm_dt = gguf.tensor_to_f32_vec(&format!("blk.{}.ssm_dt.bias", il))?;
        let ssm_a = gguf.tensor_to_f32_vec(&format!("blk.{}.ssm_a", il))?;
        let ssm_norm_w = gguf.tensor_to_f32_vec(&format!("blk.{}.ssm_norm.weight", il))?;

        let inv_sqrt_d = 1.0 / (d_state as f32).sqrt();
        let eps = self.cfg.rms_eps;

        let mut core_out = vec![0.0f32; n_tokens * val_dim];
        let mut conv_out = vec![0.0f32; conv_dim];

        for m in 0..n_tokens {
            let (src_slot, dst_slot) = if let Some(parents) = tree_parents {
                let p = parents[m].unwrap_or(0);
                (p, m)
            } else {
                (0, 0)
            };

            if src_slot != dst_slot {
                let cloned = slots[src_slot].clone();
                slots[dst_slot] = cloned;
            }
            let st = &mut slots[dst_slot];
            let qkv_m = &qkv_mixed[m * conv_dim..(m + 1) * conv_dim];

            let hist_steps = d_conv.saturating_sub(1);
            for c in 0..conv_dim {
                let mut acc = 0.0f32;
                for tap in 0..hist_steps {
                    let h_val = st.conv_hist[tap * conv_dim + c];
                    acc = h_val.mul_add(conv_w[c * d_conv + tap], acc);
                }
                acc = qkv_m[c].mul_add(conv_w[c * d_conv + hist_steps], acc);
                conv_out[c] = acc / (1.0 + (-acc).exp());
            }

            if hist_steps > 1 {
                st.conv_hist.copy_within(conv_dim..hist_steps * conv_dim, 0);
            }
            if hist_steps > 0 {
                st.conv_hist[(hist_steps - 1) * conv_dim..hist_steps * conv_dim].copy_from_slice(qkv_m);
            }

            let mut q_normed = vec![0.0f32; key_dim];
            let mut k_normed = vec![0.0f32; key_dim];
            for kh in 0..n_k_heads {
                let q_slice = &conv_out[kh * d_state..(kh + 1) * d_state];
                let k_slice = &conv_out[key_dim + kh * d_state..key_dim + (kh + 1) * d_state];
                let q_sq: f32 = q_slice.iter().map(|&v| v * v).sum();
                let k_sq: f32 = k_slice.iter().map(|&v| v * v).sum();
                let q_scale = (1.0 / q_sq.max(eps * eps).sqrt()) * inv_sqrt_d;
                let k_scale = 1.0 / k_sq.max(eps * eps).sqrt();
                for d in 0..d_state {
                    q_normed[kh * d_state + d] = q_slice[d] * q_scale;
                    k_normed[kh * d_state + d] = k_slice[d] * k_scale;
                }
            }

            for vh in 0..n_v_heads {
                let kh = vh % n_k_heads;
                let q_h = &q_normed[kh * d_state..(kh + 1) * d_state];
                let k_h = &k_normed[kh * d_state..(kh + 1) * d_state];
                let v_h = &conv_out[2 * key_dim + vh * d_state..2 * key_dim + (vh + 1) * d_state];
                let z_h = &z_gate[m * val_dim + vh * d_state..m * val_dim + (vh + 1) * d_state];

                let a_in = alpha_proj[m * n_v_heads + vh] + ssm_dt[vh];
                let softplus = if a_in > 20.0 { a_in } else { (1.0 + a_in.exp()).ln() };
                let decay = (ssm_a[vh] * softplus).exp();
                let beta = 1.0 / (1.0 + (-beta_proj[m * n_v_heads + vh]).exp());

                let s_head = &mut st.ssm_state[vh * d_state * d_state..(vh + 1) * d_state * d_state];
                let mut o_h = vec![0.0f32; d_state];

                for col in 0..d_state {
                    let mut sk = 0.0f32;
                    for row in 0..d_state {
                        let sv = s_head[row * d_state + col] * decay;
                        s_head[row * d_state + col] = sv;
                        sk = sv.mul_add(k_h[row], sk);
                    }
                    let delta = beta * (v_h[col] - sk);
                    let mut o_val = 0.0f32;
                    for row in 0..d_state {
                        let sv_new = k_h[row].mul_add(delta, s_head[row * d_state + col]);
                        s_head[row * d_state + col] = sv_new;
                        o_val = sv_new.mul_add(q_h[row], o_val);
                    }
                    o_h[col] = o_val;
                }

                let o_sq: f32 = o_h.iter().map(|&v| v * v).sum();
                let inv_rms = 1.0 / (o_sq / (d_state as f32) + eps).sqrt();
                let out_dst = &mut core_out[m * val_dim + vh * d_state..m * val_dim + (vh + 1) * d_state];
                for d in 0..d_state {
                    let silu_z = z_h[d] / (1.0 + (-z_h[d]).exp());
                    out_dst[d] = (o_h[d] * inv_rms * ssm_norm_w[d]) * silu_z;
                }
            }
        }

        let out_name = format!("blk.{}.ssm_out.weight", il);
        let (out_info, out_raw) = gguf.tensor_bytes(&out_name)?;
        let out_s = gguf.optional_scalar_scale(&out_name);
        let mut layer_out = vec![0.0f32; n_tokens * n_embd];
        dispatch_gemm(out_raw, out_info.dtype, out_s, None, &core_out, &mut layer_out, val_dim, n_embd, n_tokens);
        Ok(layer_out)
    }

    fn forward_layer_full_attn(
        &self,
        gguf: &GgufFile,
        il: usize,
        normed: &[f32],
        pos_4d: &[[i32; 4]],
        n_tokens: usize,
        kv_cache: &mut FullAttentionKvCache,
        base_n_past: usize,
        tree_parents: Option<&[Option<usize>]>,
    ) -> Result<Vec<f32>, String> {
        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let q_full_dim = n_head * head_dim * 2;
        let kv_dim = n_head_kv * head_dim;
        let q_dim = n_head * head_dim;

        let wq_name = format!("blk.{}.attn_q.weight", il);
        let (wq_info, wq_raw) = gguf.tensor_bytes(&wq_name)?;
        let wq_s = gguf.optional_scalar_scale(&wq_name);
        let wq_b = gguf.tensor_to_f32_vec(&format!("blk.{}.attn_q.bias", il)).ok();
        let mut q_full = vec![0.0f32; n_tokens * q_full_dim];
        dispatch_gemm(wq_raw, wq_info.dtype, wq_s, wq_b.as_deref(), normed, &mut q_full, n_embd, q_full_dim, n_tokens);

        let wk_name = format!("blk.{}.attn_k.weight", il);
        let (wk_info, wk_raw) = gguf.tensor_bytes(&wk_name)?;
        let wk_s = gguf.optional_scalar_scale(&wk_name);
        let wk_b = gguf.tensor_to_f32_vec(&format!("blk.{}.attn_k.bias", il)).ok();
        let mut k_cur = vec![0.0f32; n_tokens * kv_dim];
        dispatch_gemm(wk_raw, wk_info.dtype, wk_s, wk_b.as_deref(), normed, &mut k_cur, n_embd, kv_dim, n_tokens);

        let wv_name = format!("blk.{}.attn_v.weight", il);
        let (wv_info, wv_raw) = gguf.tensor_bytes(&wv_name)?;
        let wv_s = gguf.optional_scalar_scale(&wv_name);
        let wv_b = gguf.tensor_to_f32_vec(&format!("blk.{}.attn_v.bias", il)).ok();
        let mut v_cur = vec![0.0f32; n_tokens * kv_dim];
        dispatch_gemm(wv_raw, wv_info.dtype, wv_s, wv_b.as_deref(), normed, &mut v_cur, n_embd, kv_dim, n_tokens);

        let q_norm_w = gguf.tensor_to_f32_vec(&format!("blk.{}.attn_q_norm.weight", il))?;
        let k_norm_w = gguf.tensor_to_f32_vec(&format!("blk.{}.attn_k_norm.weight", il))?;

        let (q_normed, k_normed, gate) = fused_qkv_gate_imrope_kv_prep(
            &q_full,
            &k_cur,
            &q_norm_w,
            &k_norm_w,
            pos_4d,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            self.cfg.n_rot,
            self.cfg.mrope_sections,
            self.cfg.rope_freq_base,
            self.cfg.rms_eps,
        );

        kv_cache.truncate(base_n_past, kv_dim);
        for t in 0..n_tokens {
            kv_cache.push_token_kv(
                &k_normed[t * kv_dim..(t + 1) * kv_dim],
                &v_cur[t * kv_dim..(t + 1) * kv_dim],
            );
        }

        let attn_gated = tree_flash_decoding_gqa(
            &q_normed,
            &gate,
            kv_cache,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            base_n_past,
            tree_parents,
        );

        let wo_name = format!("blk.{}.attn_output.weight", il);
        let (wo_info, wo_raw) = gguf.tensor_bytes(&wo_name)?;
        let wo_s = gguf.optional_scalar_scale(&wo_name);
        let mut attn_out = vec![0.0f32; n_tokens * n_embd];
        dispatch_gemm(wo_raw, wo_info.dtype, wo_s, None, &attn_gated, &mut attn_out, q_dim, n_embd, n_tokens);
        Ok(attn_out)
    }

    fn forward_layer_ffn(
        &self,
        gguf: &GgufFile,
        il: usize,
        normed: &[f32],
        n_tokens: usize,
    ) -> Result<Vec<f32>, String> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff;

        let gate_name = format!("blk.{}.ffn_gate.weight", il);
        let (gate_info, gate_raw) = gguf.tensor_bytes(&gate_name)?;
        let gate_s = gguf.optional_scalar_scale(&gate_name);
        let mut gate_buf = vec![0.0f32; n_tokens * n_ff];
        dispatch_gemm(gate_raw, gate_info.dtype, gate_s, None, normed, &mut gate_buf, n_embd, n_ff, n_tokens);

        let up_name = format!("blk.{}.ffn_up.weight", il);
        let (up_info, up_raw) = gguf.tensor_bytes(&up_name)?;
        let up_s = gguf.optional_scalar_scale(&up_name);
        let mut up_buf = vec![0.0f32; n_tokens * n_ff];
        dispatch_gemm(up_raw, up_info.dtype, up_s, None, normed, &mut up_buf, n_embd, n_ff, n_tokens);

        let mut swiglu_buf = vec![0.0f32; n_tokens * n_ff];
        swiglu_batch(&gate_buf, &up_buf, &mut swiglu_buf);

        let down_name = format!("blk.{}.ffn_down.weight", il);
        let (down_info, down_raw) = gguf.tensor_bytes(&down_name)?;
        let down_s = gguf.optional_scalar_scale(&down_name);
        let mut ffn_out = vec![0.0f32; n_tokens * n_embd];
        dispatch_gemm(down_raw, down_info.dtype, down_s, None, &swiglu_buf, &mut ffn_out, n_ff, n_embd, n_tokens);
        Ok(ffn_out)
    }
}

#[cfg(abyss_rocm)]
mod gpu_target {
    use super::*;
    use crate::hip::{
        abyss_hip_device_count, abyss_hip_free, abyss_hip_malloc, abyss_hip_memcpy_d2d,
        abyss_hip_memcpy_d2h, abyss_hip_memcpy_h2d, abyss_hip_memset, abyss_launch_add_f32,
        abyss_launch_deltanet_conv1d_silu, abyss_launch_fused_qkv_gate_imrope_kv_append,
        abyss_launch_fused_residual_rmsnorm_q8_1, abyss_launch_gated_deltanet_tree_step,
        abyss_launch_gemm_f16, abyss_launch_gemm_f32, abyss_launch_gemm_q8_0,
        abyss_launch_gemm_rocmfp4_fast, abyss_launch_rmsnorm_f32, abyss_launch_swiglu_f32,
        abyss_launch_tree_flash_decoding_gqa_f16, abyss_launch_tree_flash_decoding_gqa_q8_0,
        resolve_gpu_ptr,
    };

    #[repr(C)]
    struct VerifyProjection {
        weight: *const c_void,
        out: *mut f32,
        scale: f32,
        rows: i32,
    }

    unsafe extern "C" {
        fn abyss_dflash2_fast_verify_available() -> i32;
        fn abyss_dflash2_q8_project_m8(
            weight: *const c_void, input: *const f32, scratch: *mut c_void,
            out: *mut f32, scale: f32, k: i32, n: i32,
        ) -> i32;
        fn abyss_dflash2_q8_group_m8(
            input: *const f32, scratch: *mut c_void, projections: *const VerifyProjection, count: usize,
        ) -> i32;
        fn abyss_dflash2_q8_ffn_m8(
            gate: *const c_void, up: *const c_void, down: *const c_void, input: *const f32,
            scratch: *mut c_void, activated: *mut c_void, out: *mut f32,
            gate_scale: f32, up_scale: f32, down_scale: f32,
        ) -> i32;
    }

    fn verify_launch(status: i32, operation: &str) -> Result<(), String> {
        if status == 0 { Ok(()) }
        else { Err(format!("DFlash2 verifier {operation} failed with HIP status {status}")) }
    }

    static GPU_EPOCH_CTR: AtomicU64 = AtomicU64::new(1);
    static GPU_LIVE_STATE: OnceLock<Mutex<Option<GpuLiveTargetState>>> = OnceLock::new();

    struct GpuKvLayer {
        k_ptr: *mut c_void,
        v_ptr: *mut c_void,
        cap_tokens: usize,
        row_bytes: usize,
    }

    struct GpuDeltaNetLayer {
        ssm_bank: *mut f32,
        conv_bank: *mut f32,
        ssm_slot_bytes: usize,
        conv_slot_bytes: usize,
    }

    struct GpuScratchBuf {
        ptr: usize,
        cap: usize,
    }

    struct GpuLiveTargetState {
        epoch: u64,
        step_seq: u64,
        n_layer: usize,
        kv_type: KvCacheType,
        max_tree_slots: usize,
        n_past: usize,
        deltanet_layers: Vec<Option<GpuDeltaNetLayer>>,
        kv_layers: Vec<Option<GpuKvLayer>>,
        hidden: GpuScratchBuf,
        normed: GpuScratchBuf,
        q8_1: GpuScratchBuf,
        exact_q8_workspace: GpuScratchBuf,
        verify_attention_workspace: GpuScratchBuf,
        attn_tmp: GpuScratchBuf,
        attn_out: GpuScratchBuf,
        qkv_mixed: GpuScratchBuf,
        z_gate: GpuScratchBuf,
        beta_proj: GpuScratchBuf,
        alpha_proj: GpuScratchBuf,
        conv_out: GpuScratchBuf,
        q_full: GpuScratchBuf,
        k_cur: GpuScratchBuf,
        v_cur: GpuScratchBuf,
        turbo_k_prepared: GpuScratchBuf,
        turbo_params: GpuScratchBuf,
        q_normed: GpuScratchBuf,
        gate: GpuScratchBuf,
        ffn_gate: GpuScratchBuf,
        ffn_up: GpuScratchBuf,
        ffn_swiglu: GpuScratchBuf,
        ffn_out: GpuScratchBuf,
        extracted: GpuScratchBuf,
        logits: GpuScratchBuf,
        pos_4d: GpuScratchBuf,
        tree_mask: GpuScratchBuf,
        parent_slot: GpuScratchBuf,
        out_slot: GpuScratchBuf,
    }

    unsafe impl Send for GpuLiveTargetState {}

    impl GpuScratchBuf {
        fn new() -> Self {
            Self { ptr: 0, cap: 0 }
        }

        fn ensure(&mut self, bytes: usize) -> Option<*mut c_void> {
            let need = bytes.max(64);
            if self.cap >= need && self.ptr != 0 {
                return Some(self.ptr as *mut c_void);
            }
            unsafe {
                if self.ptr != 0 {
                    abyss_hip_free(self.ptr as *mut c_void);
                    self.ptr = 0;
                    self.cap = 0;
                }
                let alloc_b = need.next_power_of_two().max(4096);
                let p = abyss_hip_malloc(alloc_b);
                if p.is_null() {
                    return None;
                }
                self.ptr = p as usize;
                self.cap = alloc_b;
                Some(p)
            }
        }
    }

    impl Drop for GpuLiveTargetState {
        fn drop(&mut self) {
            unsafe {
                for opt in &self.deltanet_layers {
                    if let Some(l) = opt {
                        abyss_hip_free(l.ssm_bank as *mut c_void);
                        abyss_hip_free(l.conv_bank as *mut c_void);
                    }
                }
                for opt in &self.kv_layers {
                    if let Some(l) = opt {
                        abyss_hip_free(l.k_ptr);
                        abyss_hip_free(l.v_ptr);
                    }
                }
                for b in [
                    &self.hidden, &self.normed, &self.q8_1, &self.exact_q8_workspace,
                    &self.verify_attention_workspace, &self.attn_tmp, &self.attn_out,
                    &self.qkv_mixed, &self.z_gate, &self.beta_proj, &self.alpha_proj,
                    &self.conv_out, &self.q_full, &self.k_cur, &self.v_cur, &self.q_normed,
                    &self.turbo_k_prepared, &self.turbo_params,
                    &self.gate, &self.ffn_gate, &self.ffn_up, &self.ffn_swiglu, &self.ffn_out,
                    &self.extracted, &self.logits, &self.pos_4d, &self.tree_mask,
                    &self.parent_slot, &self.out_slot,
                ] {
                    if b.ptr != 0 {
                        abyss_hip_free(b.ptr as *mut c_void);
                    }
                }
            }
        }
    }

    impl GpuLiveTargetState {
        fn new(cfg: &Qwen38Config, max_tree_slots: usize) -> Option<Self> {
            let kv_dim = cfg.n_head_kv * cfg.head_dim;
            let row_bytes = cfg.kv_type.row_bytes(kv_dim);
            let init_kv_cap = 4096usize;
            let conv_dim = cfg.ssm_conv_dim();
            let conv_slot_bytes = cfg.ssm_d_conv.saturating_sub(1) * conv_dim * 4;
            let ssm_slot_bytes = cfg.ssm_dt_rank * cfg.ssm_d_state * cfg.ssm_d_state * 4;
            let slots = max_tree_slots.max(16);

            let mut deltanet_layers = Vec::with_capacity(cfg.n_layer);
            let mut kv_layers = Vec::with_capacity(cfg.n_layer);

            for il in 0..cfg.n_layer {
                if cfg.is_recurrent_layer(il) {
                    let ssm_bank = unsafe { abyss_hip_malloc(slots * ssm_slot_bytes) } as *mut f32;
                    let conv_bank = unsafe { abyss_hip_malloc(slots * conv_slot_bytes) } as *mut f32;
                    if ssm_bank.is_null() || conv_bank.is_null() {
                        if !ssm_bank.is_null() {
                            unsafe { abyss_hip_free(ssm_bank as *mut c_void) };
                        }
                        if !conv_bank.is_null() {
                            unsafe { abyss_hip_free(conv_bank as *mut c_void) };
                        }
                        return None;
                    }
                    unsafe {
                        abyss_hip_memset(ssm_bank as *mut c_void, 0, slots * ssm_slot_bytes);
                        abyss_hip_memset(conv_bank as *mut c_void, 0, slots * conv_slot_bytes);
                    }
                    deltanet_layers.push(Some(GpuDeltaNetLayer {
                        ssm_bank,
                        conv_bank,
                        ssm_slot_bytes,
                        conv_slot_bytes,
                    }));
                    kv_layers.push(None);
                } else {
                    let k_ptr = unsafe { abyss_hip_malloc(init_kv_cap * row_bytes) };
                    let v_ptr = unsafe { abyss_hip_malloc(init_kv_cap * row_bytes) };
                    if k_ptr.is_null() || v_ptr.is_null() {
                        if !k_ptr.is_null() {
                            unsafe { abyss_hip_free(k_ptr) };
                        }
                        if !v_ptr.is_null() {
                            unsafe { abyss_hip_free(v_ptr) };
                        }
                        return None;
                    }
                    deltanet_layers.push(None);
                    kv_layers.push(Some(GpuKvLayer {
                        k_ptr,
                        v_ptr,
                        cap_tokens: init_kv_cap,
                        row_bytes,
                    }));
                }
            }

            let mut state = Self {
                epoch: GPU_EPOCH_CTR.fetch_add(1, AtomicOrdering::SeqCst),
                step_seq: 0,
                n_layer: cfg.n_layer,
                kv_type: cfg.kv_type,
                max_tree_slots: slots,
                n_past: 0,
                deltanet_layers,
                kv_layers,
                hidden: GpuScratchBuf::new(),
                normed: GpuScratchBuf::new(),
                q8_1: GpuScratchBuf::new(),
                exact_q8_workspace: GpuScratchBuf::new(),
                verify_attention_workspace: GpuScratchBuf::new(),
                attn_tmp: GpuScratchBuf::new(),
                attn_out: GpuScratchBuf::new(),
                qkv_mixed: GpuScratchBuf::new(),
                z_gate: GpuScratchBuf::new(),
                beta_proj: GpuScratchBuf::new(),
                alpha_proj: GpuScratchBuf::new(),
                conv_out: GpuScratchBuf::new(),
                q_full: GpuScratchBuf::new(),
                k_cur: GpuScratchBuf::new(),
                v_cur: GpuScratchBuf::new(),
                turbo_k_prepared: GpuScratchBuf::new(),
                turbo_params: GpuScratchBuf::new(),
                q_normed: GpuScratchBuf::new(),
                gate: GpuScratchBuf::new(),
                ffn_gate: GpuScratchBuf::new(),
                ffn_up: GpuScratchBuf::new(),
                ffn_swiglu: GpuScratchBuf::new(),
                ffn_out: GpuScratchBuf::new(),
                extracted: GpuScratchBuf::new(),
                logits: GpuScratchBuf::new(),
                pos_4d: GpuScratchBuf::new(),
                tree_mask: GpuScratchBuf::new(),
                parent_slot: GpuScratchBuf::new(),
                out_slot: GpuScratchBuf::new(),
            };
            if cfg.kv_type == KvCacheType::TurboQuant4 {
                let params = turboquant::parameters();
                let bytes = std::mem::size_of_val(params);
                let device = state.turbo_params.ensure(bytes)?;
                if unsafe { abyss_hip_memcpy_h2d(device, params.as_ptr().cast(), bytes) } != 0 {
                    return None;
                }
            }
            Some(state)
        }

        fn ensure_kv_capacity(&mut self, needed_tokens: usize) -> bool {
            for kv_opt in &mut self.kv_layers {
                if let Some(kv) = kv_opt {
                    if needed_tokens > kv.cap_tokens {
                        let new_cap = needed_tokens.next_power_of_two().max(kv.cap_tokens * 2);
                        let new_k = unsafe { abyss_hip_malloc(new_cap * kv.row_bytes) };
                        let new_v = unsafe { abyss_hip_malloc(new_cap * kv.row_bytes) };
                        if new_k.is_null() || new_v.is_null() {
                            if !new_k.is_null() {
                                unsafe { abyss_hip_free(new_k) };
                            }
                            if !new_v.is_null() {
                                unsafe { abyss_hip_free(new_v) };
                            }
                            return false;
                        }
                        if self.n_past > 0 {
                            let used = self.n_past * kv.row_bytes;
                            unsafe {
                                if abyss_hip_memcpy_d2d(new_k, kv.k_ptr, used) != 0
                                    || abyss_hip_memcpy_d2d(new_v, kv.v_ptr, used) != 0
                                {
                                    abyss_hip_free(new_k);
                                    abyss_hip_free(new_v);
                                    return false;
                                }
                            }
                        }
                        unsafe {
                            abyss_hip_free(kv.k_ptr);
                            abyss_hip_free(kv.v_ptr);
                        }
                        kv.k_ptr = new_k;
                        kv.v_ptr = new_v;
                        kv.cap_tokens = new_cap;
                    }
                }
            }
            true
        }

        fn upload_from_host(&mut self, host: &Qwen38RuntimeState) -> bool {
            if !self.ensure_kv_capacity(host.n_past + 64) {
                return false;
            }
            for il in 0..self.n_layer {
                if let (Some(g_dn), Some(h_slots)) = (&self.deltanet_layers[il], &host.deltanet_slots[il]) {
                    if host.n_past == 0 {
                        unsafe {
                            abyss_hip_memset(g_dn.ssm_bank as *mut c_void, 0, g_dn.ssm_slot_bytes);
                            abyss_hip_memset(g_dn.conv_bank as *mut c_void, 0, g_dn.conv_slot_bytes);
                        }
                    } else {
                        let s0 = &h_slots[0];
                        unsafe {
                            abyss_hip_memcpy_h2d(
                                g_dn.ssm_bank as *mut c_void,
                                s0.ssm_state.as_ptr() as *const c_void,
                                g_dn.ssm_slot_bytes,
                            );
                            abyss_hip_memcpy_h2d(
                                g_dn.conv_bank as *mut c_void,
                                s0.conv_hist.as_ptr() as *const c_void,
                                g_dn.conv_slot_bytes,
                            );
                        }
                    }
                }
                if let (Some(g_kv), Some(h_kv)) = (&self.kv_layers[il], &host.full_attn_kv[il]) {
                    if h_kv.len > 0 {
                        let copy_bytes = h_kv.len * g_kv.row_bytes;
                        unsafe {
                            if h_kv.is_q8_aligned() {
                                abyss_hip_memcpy_h2d(g_kv.k_ptr, h_kv.k_q8.as_ptr() as *const c_void, copy_bytes);
                                abyss_hip_memcpy_h2d(g_kv.v_ptr, h_kv.v_q8.as_ptr() as *const c_void, copy_bytes);
                            } else if h_kv.kv_type == KvCacheType::TurboQuant4 {
                                if h_kv.k_turbo.len() != copy_bytes || h_kv.v_turbo.len() != copy_bytes
                                    || abyss_hip_memcpy_h2d(g_kv.k_ptr, h_kv.k_turbo.as_ptr().cast(), copy_bytes) != 0
                                    || abyss_hip_memcpy_h2d(g_kv.v_ptr, h_kv.v_turbo.as_ptr().cast(), copy_bytes) != 0
                                {
                                    return false;
                                }
                            } else {
                                abyss_hip_memcpy_h2d(g_kv.k_ptr, h_kv.k_f16.as_ptr() as *const c_void, copy_bytes);
                                abyss_hip_memcpy_h2d(g_kv.v_ptr, h_kv.v_f16.as_ptr() as *const c_void, copy_bytes);
                            }
                        }
                    }
                }
            }
            self.n_past = host.n_past;
            self.step_seq = 0;
            self.epoch = GPU_EPOCH_CTR.fetch_add(1, AtomicOrdering::SeqCst);
            true
        }

        fn download_to_host(&self, host: &mut Qwen38RuntimeState) -> Result<(), String> {
            host.n_past = self.n_past;
            for il in 0..self.n_layer {
                if let (Some(g_dn), Some(h_slots)) = (&self.deltanet_layers[il], &mut host.deltanet_slots[il]) {
                    let s0 = &mut h_slots[0];
                    unsafe {
                        abyss_hip_memcpy_d2h(
                            s0.ssm_state.as_mut_ptr() as *mut c_void,
                            g_dn.ssm_bank as *const c_void,
                            g_dn.ssm_slot_bytes,
                        );
                        abyss_hip_memcpy_d2h(
                            s0.conv_hist.as_mut_ptr() as *mut c_void,
                            g_dn.conv_bank as *const c_void,
                            g_dn.conv_slot_bytes,
                        );
                    }
                }
                if let (Some(g_kv), Some(h_kv)) = (&self.kv_layers[il], &mut host.full_attn_kv[il]) {
                    let bytes = self.n_past * g_kv.row_bytes;
                    h_kv.len = self.n_past;
                    if h_kv.is_q8_aligned() {
                        h_kv.k_q8.resize(bytes, 0);
                        h_kv.v_q8.resize(bytes, 0);
                        if bytes > 0 {
                            unsafe {
                                abyss_hip_memcpy_d2h(h_kv.k_q8.as_mut_ptr() as *mut c_void, g_kv.k_ptr, bytes);
                                abyss_hip_memcpy_d2h(h_kv.v_q8.as_mut_ptr() as *mut c_void, g_kv.v_ptr, bytes);
                            }
                        }
                    } else if h_kv.kv_type == KvCacheType::TurboQuant4 {
                        h_kv.k_turbo.resize(bytes, 0);
                        h_kv.v_turbo.resize(bytes, 0);
                        if bytes > 0 && unsafe {
                            abyss_hip_memcpy_d2h(h_kv.k_turbo.as_mut_ptr().cast(), g_kv.k_ptr, bytes) != 0
                                || abyss_hip_memcpy_d2h(h_kv.v_turbo.as_mut_ptr().cast(), g_kv.v_ptr, bytes) != 0
                        } {
                            return Err("TurboQuant KV readback failed".into());
                        }
                    } else if h_kv.kv_type == KvCacheType::F16 {
                        let elems = self.n_past * h_kv.kv_dim;
                        h_kv.k_f16.resize(elems, 0);
                        h_kv.v_f16.resize(elems, 0);
                        if bytes > 0 {
                            unsafe {
                                abyss_hip_memcpy_d2h(h_kv.k_f16.as_mut_ptr() as *mut c_void, g_kv.k_ptr, bytes);
                                abyss_hip_memcpy_d2h(h_kv.v_f16.as_mut_ptr() as *mut c_void, g_kv.v_ptr, bytes);
                            }
                        }
                    }
                }
            }
            Ok(())
        }
    }

    fn resolve_tensor_dev_ptr(gguf: &GgufFile, name: &str) -> Result<(GgmlType, f32, *const c_void), String> {
        let (info, raw) = gguf.tensor_bytes(name)?;
        let ptr = resolve_gpu_ptr(raw)
            .ok_or_else(|| format!("Tensor {} not mapped on GPU", name))?;
        let scale = gguf.optional_scalar_scale(name);
        Ok((info.dtype, scale, ptr as *const c_void))
    }

    fn input_projections<const N: usize>(
        fast_verify: bool, input: *const f32, scratch: *mut c_void, k: usize,
        layers: [(GgmlType, *const c_void, *mut f32, f32, usize); N],
        projection: &mut impl FnMut(GgmlType, *const c_void, *const f32, *mut f32, f32, usize, usize)
            -> Result<(), String>,
    ) -> Result<(), String> {
        if fast_verify && layers.iter().all(|p| p.0 == GgmlType::Q8_0) {
            // fast_verify checks the model dimensions before the fixed-shape launch.
            let group = layers.map(|(_, weight, out, scale, rows)| VerifyProjection {
                weight, out, scale, rows: rows as i32,
            });
            return verify_launch(unsafe {
                abyss_dflash2_q8_group_m8(input, scratch, group.as_ptr(), N)
            }, "grouped projections");
        }
        for (dtype, weight, out, scale, rows) in layers {
            projection(dtype, weight, input, out, scale, k, rows)?;
        }
        Ok(())
    }

    unsafe fn launch_gemm_dev(
        dtype: GgmlType,
        w_ptr: *const c_void,
        d_in: *const f32,
        d_q8_scratch: *mut c_void,
        d_out: *mut f32,
        scale: f32,
        n_cols: usize,
        n_rows: usize,
        m_tokens: usize,
    ) {
        match dtype {
            GgmlType::Q8_0 => abyss_launch_gemm_q8_0(
                w_ptr, d_in, d_q8_scratch, std::ptr::null(), d_out, scale,
                n_cols as i32, n_rows as i32, m_tokens as i32,
            ),
            GgmlType::Q4_0RocmFp4Fast => abyss_launch_gemm_rocmfp4_fast(
                w_ptr, d_in, std::ptr::null(), d_out, scale,
                n_cols as i32, n_rows as i32, m_tokens as i32,
            ),
            GgmlType::F16 => abyss_launch_gemm_f16(
                w_ptr, d_in, std::ptr::null(), d_out, scale,
                n_cols as i32, n_rows as i32, m_tokens as i32,
            ),
            GgmlType::F32 => abyss_launch_gemm_f32(
                w_ptr, d_in, std::ptr::null(), d_out, scale,
                n_cols as i32, n_rows as i32, m_tokens as i32,
            ),
            _ => {}
        }
    }

    pub fn try_forward_embd_gpu(
        model: &Qwen38TargetModel,
        gguf: &GgufFile,
        state: &mut Qwen38RuntimeState,
        input_embd: &[f32],
        pos_4d: &[[i32; 4]],
        tree_parents: Option<&[Option<usize>]>,
        compute_all_logits: bool,
    ) -> Result<Option<TargetForwardOutput>, String> {
        let cfg = &model.cfg;
        if std::env::var_os("ABYSS_FORCE_CPU").is_some() {
            return Ok(None);
        }
        if cfg.ssm_dt_rank != 48 || cfg.ssm_d_state != 128 || cfg.ssm_conv_dim() != 10240 {
            return Ok(None);
        }
        if unsafe { abyss_hip_device_count() } <= 0 {
            return Ok(None);
        }
        if resolve_gpu_ptr(gguf.tensor_bytes("output_norm.weight")?.1).is_none() {
            return Ok(None);
        }

        let live_lock = GPU_LIVE_STATE.get_or_init(|| Mutex::new(None));
        let mut live_guard = live_lock.lock().unwrap();
        let need_new = match live_guard.as_ref() {
            Some(l) => l.n_layer != cfg.n_layer || l.kv_type != cfg.kv_type || l.max_tree_slots < state.max_tree_slots,
            None => true,
        };
        if need_new {
            let created = GpuLiveTargetState::new(cfg, state.max_tree_slots);
            if created.is_none() {
                return Ok(None);
            }
            *live_guard = created;
        }
        let live = live_guard.as_mut().unwrap();
        if state.gpu_epoch != live.epoch || state.gpu_step_seq != live.step_seq || state.n_past == 0 {
            if !live.upload_from_host(state) {
                return Ok(None);
            }
        }

        let n_tokens = pos_4d.len();
        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let base_n_past = state.n_past;
        if !live.ensure_kv_capacity(base_n_past + n_tokens) {
            if cfg.kv_type == KvCacheType::TurboQuant4 && state.gpu_epoch != 0 {
                return Err("TurboQuant device KV cache expansion failed".into());
            }
            return Ok(None);
        }

        let n_extract = cfg.extract_layers.len();
        let n_embd_enc = n_extract * n_embd;
        let val_dim = cfg.ssm_dt_rank * cfg.ssm_d_state;
        let conv_dim = cfg.ssm_conv_dim();
        let q_full_dim = cfg.n_head * cfg.head_dim * 2;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let q_dim = cfg.n_head * cfg.head_dim;

        let d_hidden = live.hidden.ensure(n_tokens * n_embd * 4).unwrap() as *mut f32;
        let d_normed = live.normed.ensure(n_tokens * n_embd * 4).unwrap() as *mut f32;
        let max_input_dim = n_embd.max(n_ff).max(val_dim).max(q_dim);
        let d_q8_1 = live.q8_1.ensure(n_tokens * (max_input_dim / 32) * 36).unwrap();
        let d_attn_tmp = live.attn_tmp.ensure(n_tokens * val_dim.max(q_dim) * 4).unwrap() as *mut f32;
        let d_attn_out = live.attn_out.ensure(n_tokens * n_embd * 4).unwrap() as *mut f32;
        let d_qkv_mixed = live.qkv_mixed.ensure(n_tokens * conv_dim * 4).unwrap() as *mut f32;
        let d_z_gate = live.z_gate.ensure(n_tokens * val_dim * 4).unwrap() as *mut f32;
        let d_beta_proj = live.beta_proj.ensure(n_tokens * cfg.ssm_dt_rank * 4).unwrap() as *mut f32;
        let d_alpha_proj = live.alpha_proj.ensure(n_tokens * cfg.ssm_dt_rank * 4).unwrap() as *mut f32;
        let d_conv_out = live.conv_out.ensure(n_tokens * conv_dim * 4).unwrap() as *mut f32;
        let d_q_full = live.q_full.ensure(n_tokens * q_full_dim * 4).unwrap() as *mut f32;
        let d_k_cur = live.k_cur.ensure(n_tokens * kv_dim * 4).unwrap() as *mut f32;
        let d_v_cur = live.v_cur.ensure(n_tokens * kv_dim * 4).unwrap() as *mut f32;
        let turbo_buffers = if cfg.kv_type == KvCacheType::TurboQuant4 {
            let prepared = live.turbo_k_prepared.ensure(n_tokens * kv_dim * 4)
                .ok_or("TurboQuant prepared-key allocation failed")?.cast::<f32>();
            Some((prepared, live.turbo_params.ptr as *const f32))
        } else {
            None
        };
        let d_q_normed = live.q_normed.ensure(n_tokens * q_dim * 4).unwrap() as *mut f32;
        let d_gate = live.gate.ensure(n_tokens * q_dim * 4).unwrap() as *mut f32;
        let d_ffn_gate = live.ffn_gate.ensure(n_tokens * n_ff * 4).unwrap() as *mut f32;
        let d_ffn_up = live.ffn_up.ensure(n_tokens * n_ff * 4).unwrap() as *mut f32;
        let d_ffn_swiglu = live.ffn_swiglu.ensure(n_tokens * n_ff * 4).unwrap() as *mut f32;
        let d_ffn_out = live.ffn_out.ensure(n_tokens * n_embd * 4).unwrap() as *mut f32;
        let d_extracted = live.extracted.ensure((n_tokens * n_embd_enc * 4).max(4)).unwrap() as *mut f32;
        let is_tree_mode = tree_parents.is_some();
        let logits_rows = if compute_all_logits || is_tree_mode { n_tokens } else { 1 };
        let d_logits = live.logits.ensure(logits_rows * cfg.n_vocab * 4).unwrap() as *mut f32;
        let d_pos_4d = live.pos_4d.ensure(n_tokens * 16).unwrap() as *mut i32;
        let d_tree_mask = live.tree_mask.ensure(n_tokens.max(16) * 2).unwrap() as *mut u16;
        let d_parent_slot = live.parent_slot.ensure(n_tokens * 4).unwrap() as *mut i32;
        let d_out_slot = live.out_slot.ensure(n_tokens * 4).unwrap() as *mut i32;

        let pos_flat: Vec<i32> = pos_4d.iter().flat_map(|p| p.iter().copied()).collect();
        let mut h_parent_slot = vec![0i32; n_tokens];
        let mut h_out_slot = vec![0i32; n_tokens];
        if let Some(parents) = tree_parents {
            for m in 0..n_tokens {
                h_parent_slot[m] = parents[m].unwrap_or(0) as i32;
                h_out_slot[m] = m as i32;
            }
        }
        let masks = build_tree_causal_bitmask(n_tokens.min(64), tree_parents);

        unsafe {
            abyss_hip_memcpy_h2d(d_hidden as *mut c_void, input_embd.as_ptr() as *const c_void, input_embd.len() * 4);
            abyss_hip_memcpy_h2d(d_pos_4d as *mut c_void, pos_flat.as_ptr() as *const c_void, pos_flat.len() * 4);
            abyss_hip_memcpy_h2d(d_parent_slot as *mut c_void, h_parent_slot.as_ptr() as *const c_void, h_parent_slot.len() * 4);
            abyss_hip_memcpy_h2d(d_out_slot as *mut c_void, h_out_slot.as_ptr() as *const c_void, h_out_slot.len() * 4);
            if is_tree_mode {
                abyss_hip_memcpy_h2d(d_tree_mask as *mut c_void, masks.as_ptr() as *const c_void, n_tokens.min(64) * 2);
            }
        }

        let exact_prefill = !is_tree_mode
            && matches!(n_tokens, 511 | 512)
            && std::env::var("ABYSS_EXACT_Q8_PREFILL").as_deref() == Ok("1");
        let fast_verify = is_tree_mode && n_tokens == 8
            && (n_embd, n_ff, conv_dim, val_dim, cfg.ssm_dt_rank) == (5120, 17408, 10240, 6144, 48)
            && (q_full_dim, kv_dim, q_dim) == (12288, 1024, 6144)
            && std::env::var("ABYSS_FAST_DFLASH_VERIFY").as_deref() == Ok("1")
            && unsafe { abyss_dflash2_fast_verify_available() != 0 };
        let cache_positions = base_n_past + n_tokens;
        // The score kernel dispatches a 64-position chunk per grid.z entry.
        let verify_attention_workspace = if fast_verify
            && matches!(cfg.kv_type, KvCacheType::F16 | KvCacheType::Q8_0)
            && (cfg.n_head, cfg.n_head_kv, cfg.head_dim) == (24, 4, 256)
            && cache_positions <= usize::from(u16::MAX) * 64
            && std::env::var("ABYSS_FAST_DFLASH_VERIFY_ATTENTION").as_deref() == Ok("1")
        {
            // One score and two softmax coefficients per query and cache row.
            let words = n_tokens * cfg.n_head * (3 * cache_positions + 1);
            let workspace = live.verify_attention_workspace
                .ensure(words * std::mem::size_of::<f32>())
                .ok_or("Tiled tree attention workspace allocation failed")?;
            Some(workspace.cast::<f32>())
        } else {
            None
        };
        let mut projection = |dtype, weights: *const c_void, input: *const f32, output, scale, k, n| {
            if fast_verify && dtype == GgmlType::Q8_0
                && matches!((k, n), (6144 | 17408, 5120) | (5120, 17408 | 248320))
            {
                return verify_launch(unsafe { abyss_dflash2_q8_project_m8(
                    weights, input, d_q8_1, output, scale, k as i32, n as i32,
                ) }, "paired-row projection");
            }
            if exact_prefill && dtype == GgmlType::Q8_0 && scale == 1.0
                && weights.addr() % 2 == 0 && input.addr() % 16 == 0
            {
                let bytes = unsafe { crate::hip::abyss_exact_q8_prefill_workspace_bytes(k, n, n_tokens) };
                if bytes > 0 {
                    let workspace = live.exact_q8_workspace.ensure(bytes)
                        .ok_or("Exact Q8 prefill workspace allocation failed")?;
                    let status = unsafe { crate::hip::abyss_launch_exact_q8_prefill(
                        weights, input, d_q8_1, workspace, output, k as i32, n as i32, n_tokens as i32,
                    ) };
                    if status != 0 {
                        return Err(format!("Exact Q8 prefill projection failed with HIP status {status}"));
                    }
                    return Ok(());
                }
            }
            unsafe { launch_gemm_dev(dtype, weights, input, d_q8_1, output, scale, k, n, n_tokens) };
            Ok(())
        };

        let mask_arg = if is_tree_mode { d_tree_mask as *const u16 } else { std::ptr::null() };

        for il in 0..cfg.n_layer {
            if let Some(ext_pos) = cfg.extract_layers.iter().position(|&x| x == il) {
                let features = unsafe { d_extracted.add(ext_pos * n_embd) };
                if exact_prefill {
                    let status = unsafe { crate::hip::abyss_launch_exact_prefill_extract_features(
                        d_hidden, features, n_tokens, n_embd, n_embd_enc,
                    ) };
                    if status != 0 {
                        return Err(format!("DFlash2 prefill feature copy failed with HIP status {status}"));
                    }
                } else {
                    let row_bytes = n_embd * 4;
                    for t in 0..n_tokens {
                        unsafe {
                            abyss_hip_memcpy_d2d(
                                features.add(t * n_embd_enc).cast(),
                                d_hidden.add(t * n_embd).cast(),
                                row_bytes,
                            );
                        }
                    }
                }
            }

            let (_, _, d_attn_norm) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.attn_norm.weight", il))?;
            unsafe {
                abyss_launch_fused_residual_rmsnorm_q8_1(
                    d_hidden,
                    std::ptr::null(),
                    d_attn_norm as *const f32,
                    d_normed,
                    std::ptr::null_mut(),
                    n_embd as i32,
                    n_tokens as i32,
                    cfg.rms_eps,
                );
            }

            if cfg.is_recurrent_layer(il) {
                let (qkv_t, qkv_s, qkv_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.attn_qkv.weight", il))?;
                let (gate_t, gate_s, gate_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.attn_gate.weight", il))?;
                let (beta_t, beta_s, beta_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.ssm_beta.weight", il))?;
                let (alpha_t, alpha_s, alpha_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.ssm_alpha.weight", il))?;
                let (_, _, conv_w_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.ssm_conv1d.weight", il))?;
                let (_, _, dt_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.ssm_dt.bias", il))?;
                let (_, _, a_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.ssm_a", il))?;
                let (_, _, snorm_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.ssm_norm.weight", il))?;
                let (out_t, out_s, out_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.ssm_out.weight", il))?;

                let dn_layer = live.deltanet_layers[il].as_ref().unwrap();
                unsafe {
                    input_projections(fast_verify, d_normed, d_q8_1, n_embd, [
                        (qkv_t, qkv_p, d_qkv_mixed, qkv_s, conv_dim),
                        (gate_t, gate_p, d_z_gate, gate_s, val_dim),
                        (beta_t, beta_p, d_beta_proj, beta_s, cfg.ssm_dt_rank),
                        (alpha_t, alpha_p, d_alpha_proj, alpha_s, cfg.ssm_dt_rank),
                    ], &mut projection)?;

                    abyss_launch_deltanet_conv1d_silu(
                        d_qkv_mixed,
                        conv_w_p as *const f32,
                        dn_layer.conv_bank,
                        d_conv_out,
                        d_parent_slot,
                        d_out_slot,
                        conv_dim as i32,
                        cfg.ssm_d_conv as i32,
                        n_tokens as i32,
                    );
                    abyss_launch_gated_deltanet_tree_step(
                        d_conv_out,
                        d_z_gate,
                        d_alpha_proj,
                        d_beta_proj,
                        dt_p as *const f32,
                        a_p as *const f32,
                        snorm_p as *const f32,
                        dn_layer.ssm_bank,
                        d_parent_slot,
                        d_out_slot,
                        d_attn_tmp,
                        n_tokens as i32,
                        cfg.rms_eps,
                    );
                    projection(out_t, out_p, d_attn_tmp, d_attn_out, out_s, val_dim, n_embd)?;
                }
            } else {
                let (wq_t, wq_s, wq_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.attn_q.weight", il))?;
                let (wk_t, wk_s, wk_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.attn_k.weight", il))?;
                let (wv_t, wv_s, wv_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.attn_v.weight", il))?;
                let (_, _, qnw_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.attn_q_norm.weight", il))?;
                let (_, _, knw_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.attn_k_norm.weight", il))?;
                let (wo_t, wo_s, wo_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.attn_output.weight", il))?;

                let kv_layer = live.kv_layers[il].as_ref().unwrap();
                unsafe {
                    input_projections(fast_verify, d_normed, d_q8_1, n_embd, [
                        (wq_t, wq_p, d_q_full, wq_s, q_full_dim),
                        (wk_t, wk_p, d_k_cur, wk_s, kv_dim),
                        (wv_t, wv_p, d_v_cur, wv_s, kv_dim),
                    ], &mut projection)?;

                    if let Some((prepared_k, params)) = turbo_buffers {
                        use crate::hip::{abyss_launch_qkv_imrope_prepare, abyss_launch_turboquant_append,
                            abyss_launch_turboquant_attention};
                        let check = |status, operation| {
                            if status == 0 { Ok(()) }
                            else { Err(format!("TurboQuant {operation} failed with HIP status {status}")) }
                        };
                        check(abyss_launch_qkv_imrope_prepare(
                            d_q_full, d_k_cur, qnw_p.cast(), knw_p.cast(), d_pos_4d,
                            d_q_normed, d_gate, prepared_k, n_tokens as i32,
                            cfg.n_head as i32, cfg.n_head_kv as i32, cfg.head_dim as i32,
                            cfg.n_rot as i32, cfg.mrope_sections[0] as i32,
                            cfg.mrope_sections[1] as i32, cfg.mrope_sections[2] as i32,
                            1, cfg.rope_freq_base, cfg.rms_eps,
                        ), "key preparation")?;
                        check(abyss_launch_turboquant_append(
                            prepared_k, d_v_cur, kv_layer.k_ptr, kv_layer.v_ptr, params,
                            n_tokens as i32, cfg.n_head_kv as i32, base_n_past as i32,
                        ), "KV append")?;
                        check(abyss_launch_turboquant_attention(
                            d_q_normed, d_gate, kv_layer.k_ptr, kv_layer.v_ptr, mask_arg,
                            d_attn_tmp, params, n_tokens as i32, cfg.n_head as i32,
                            cfg.n_head_kv as i32, base_n_past as i32,
                        ), "attention")?;
                    } else {
                        let (k_f16, v_f16, k_q8, v_q8) = if cfg.kv_type == KvCacheType::F16 {
                            (kv_layer.k_ptr as *mut u16, kv_layer.v_ptr as *mut u16, std::ptr::null_mut(), std::ptr::null_mut())
                        } else {
                            (std::ptr::null_mut(), std::ptr::null_mut(), kv_layer.k_ptr, kv_layer.v_ptr)
                        };
                        abyss_launch_fused_qkv_gate_imrope_kv_append(
                            d_q_full,
                            d_k_cur,
                            d_v_cur,
                            qnw_p as *const f32,
                            knw_p as *const f32,
                            d_pos_4d,
                            d_q_normed,
                            d_gate,
                            k_f16,
                            v_f16,
                            k_q8,
                            v_q8,
                            n_tokens as i32,
                            cfg.n_head as i32,
                            cfg.n_head_kv as i32,
                            cfg.head_dim as i32,
                            cfg.n_rot as i32,
                            cfg.mrope_sections[0] as i32,
                            cfg.mrope_sections[1] as i32,
                            cfg.mrope_sections[2] as i32,
                            1,
                            cfg.rope_freq_base,
                            cfg.rms_eps,
                            base_n_past as i32,
                        );

                        if let Some(workspace) = verify_attention_workspace {
                            verify_launch(crate::hip::abyss_launch_dflash2_tree_attention(
                                d_q_normed, d_gate, kv_layer.k_ptr, kv_layer.v_ptr, mask_arg,
                                d_attn_tmp, workspace, base_n_past as i32,
                                i32::from(cfg.kv_type == KvCacheType::Q8_0),
                            ), "tiled tree attention")?;
                        } else if cfg.kv_type == KvCacheType::F16 {
                            abyss_launch_tree_flash_decoding_gqa_f16(
                                d_q_normed, d_gate, kv_layer.k_ptr as *const u16, kv_layer.v_ptr as *const u16,
                                mask_arg, d_attn_tmp,
                                n_tokens as i32, cfg.n_head as i32, cfg.n_head_kv as i32, cfg.head_dim as i32, base_n_past as i32,
                            );
                        } else {
                            abyss_launch_tree_flash_decoding_gqa_q8_0(
                                d_q_normed, d_gate, kv_layer.k_ptr as *const c_void, kv_layer.v_ptr as *const c_void,
                                mask_arg, d_attn_tmp,
                                n_tokens as i32, cfg.n_head as i32, cfg.n_head_kv as i32, cfg.head_dim as i32, base_n_past as i32,
                            );
                        }
                    }
                    projection(wo_t, wo_p, d_attn_tmp, d_attn_out, wo_s, q_dim, n_embd)?;
                }
            }

            let (_, _, d_post_norm) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.post_attention_norm.weight", il))?;
            let (fg_t, fg_s, fg_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.ffn_gate.weight", il))?;
            let (fu_t, fu_s, fu_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.ffn_up.weight", il))?;
            let (fd_t, fd_s, fd_p) = resolve_tensor_dev_ptr(gguf, &format!("blk.{}.ffn_down.weight", il))?;

            unsafe {
                abyss_launch_fused_residual_rmsnorm_q8_1(
                    d_hidden, d_attn_out, d_post_norm as *const f32, d_normed, std::ptr::null_mut(),
                    n_embd as i32, n_tokens as i32, cfg.rms_eps,
                );
                if fast_verify && [fg_t, fu_t, fd_t] == [GgmlType::Q8_0; 3] {
                    // The SwiGLU float buffer has room for the packed Q8_1 down input.
                    verify_launch(abyss_dflash2_q8_ffn_m8(
                        fg_p, fu_p, fd_p, d_normed, d_q8_1, d_ffn_swiglu.cast(), d_ffn_out,
                        fg_s, fu_s, fd_s,
                    ), "packed FFN")?;
                } else {
                    projection(fg_t, fg_p, d_normed, d_ffn_gate, fg_s, n_embd, n_ff)?;
                    projection(fu_t, fu_p, d_normed, d_ffn_up, fu_s, n_embd, n_ff)?;
                    abyss_launch_swiglu_f32(d_ffn_gate, d_ffn_up, d_ffn_swiglu, (n_tokens * n_ff) as i32);
                    projection(fd_t, fd_p, d_ffn_swiglu, d_ffn_out, fd_s, n_ff, n_embd)?;
                }
                abyss_launch_add_f32(d_hidden, d_ffn_out, (n_tokens * n_embd) as i32);
            }
        }

        if !is_tree_mode {
            state.n_past = base_n_past + n_tokens;
            live.n_past = state.n_past;
        }
        live.step_seq += 1;
        state.gpu_epoch = live.epoch;
        state.gpu_step_seq = live.step_seq;

        let (_, _, d_out_norm) = resolve_tensor_dev_ptr(gguf, "output_norm.weight")?;
        let out_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let (out_t, out_s, out_p) = resolve_tensor_dev_ptr(gguf, out_name)?;

        let mut extracted_dflash_features = vec![0.0f32; n_tokens * n_embd_enc];
        let mut logits = vec![0.0f32; logits_rows * cfg.n_vocab];

        unsafe {
            if compute_all_logits || is_tree_mode {
                abyss_launch_rmsnorm_f32(d_hidden, d_out_norm as *const f32, d_normed, n_embd as i32, n_tokens as i32, cfg.rms_eps);
                if fast_verify && out_t == GgmlType::Q8_0 && cfg.n_vocab == 248320 {
                    verify_launch(abyss_dflash2_q8_project_m8(
                        out_p, d_normed, d_q8_1, d_logits, out_s, 5120, 248320,
                    ), "output head")?;
                } else {
                    launch_gemm_dev(out_t, out_p, d_normed, d_q8_1, d_logits, out_s, n_embd, cfg.n_vocab, n_tokens);
                }
            } else {
                let last_ptr = (d_hidden as usize + (n_tokens - 1) * n_embd * 4) as *const f32;
                abyss_launch_rmsnorm_f32(last_ptr, d_out_norm as *const f32, d_normed, n_embd as i32, 1, cfg.rms_eps);
                launch_gemm_dev(out_t, out_p, d_normed, d_q8_1, d_logits, out_s, n_embd, cfg.n_vocab, 1);
            }
            if n_tokens * n_embd_enc > 0 && abyss_hip_memcpy_d2h(
                    extracted_dflash_features.as_mut_ptr() as *mut c_void,
                    d_extracted as *const c_void,
                    extracted_dflash_features.len() * 4,
                ) != 0
            {
                return Err("Target draft-feature GPU readback failed".into());
            }
            if abyss_hip_memcpy_d2h(
                logits.as_mut_ptr() as *mut c_void,
                d_logits as *const c_void,
                logits.len() * 4,
            ) != 0 {
                return Err("Target GPU logits readback failed".into());
            }
        }

        Ok(Some(TargetForwardOutput {
            logits,
            extracted_dflash_features,
        }))
    }

    pub fn gpu_commit_verified_tree_path(
        state: &mut Qwen38RuntimeState,
        _cfg: &Qwen38Config,
        base_n_past: usize,
        accepted_tree_slots: &[usize],
        terminal_slot: usize,
    ) {
        let live_lock = GPU_LIVE_STATE.get_or_init(|| Mutex::new(None));
        let mut guard = live_lock.lock().unwrap();
        if let Some(ref mut live) = *guard {
            if live.epoch == state.gpu_epoch {
                if terminal_slot != 0 {
                    for dn_opt in &live.deltanet_layers {
                        if let Some(dn) = dn_opt {
                            unsafe {
                                abyss_hip_memcpy_d2d(
                                    dn.ssm_bank as *mut c_void,
                                    (dn.ssm_bank as usize + terminal_slot * dn.ssm_slot_bytes) as *const c_void,
                                    dn.ssm_slot_bytes,
                                );
                                abyss_hip_memcpy_d2d(
                                    dn.conv_bank as *mut c_void,
                                    (dn.conv_bank as usize + terminal_slot * dn.conv_slot_bytes) as *const c_void,
                                    dn.conv_slot_bytes,
                                );
                            }
                        }
                    }
                }
                for kv_opt in &live.kv_layers {
                    if let Some(kv) = kv_opt {
                        let rb = kv.row_bytes;
                        for (new_offset, &tree_slot) in accepted_tree_slots.iter().enumerate() {
                            if new_offset != tree_slot {
                                let src = (base_n_past + tree_slot) * rb;
                                let dst = (base_n_past + new_offset) * rb;
                                unsafe {
                                    abyss_hip_memcpy_d2d(
                                        (kv.k_ptr as usize + dst) as *mut c_void,
                                        (kv.k_ptr as usize + src) as *const c_void,
                                        rb,
                                    );
                                    abyss_hip_memcpy_d2d(
                                        (kv.v_ptr as usize + dst) as *mut c_void,
                                        (kv.v_ptr as usize + src) as *const c_void,
                                        rb,
                                    );
                                }
                            }
                        }
                    }
                }
                live.n_past = base_n_past + accepted_tree_slots.len();
                live.step_seq += 1;
                state.gpu_step_seq = live.step_seq;
            }
        }
        state.n_past = base_n_past + accepted_tree_slots.len();
        state.rope_pos += accepted_tree_slots.len() as i32;
    }

    pub fn gpu_sync_to_host(state: &mut Qwen38RuntimeState, _cfg: &Qwen38Config) -> Result<(), String> {
        let live_lock = GPU_LIVE_STATE.get_or_init(|| Mutex::new(None));
        let guard = live_lock.lock().unwrap();
        if let Some(ref live) = *guard {
            if live.epoch == state.gpu_epoch {
                live.download_to_host(state)?;
            }
        }
        Ok(())
    }
}
