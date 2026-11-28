pub(crate) mod best_first_tree;
#[cfg(abyss_rocm)]
mod fast_draft;

use crate::gguf::GgufFile;
use crate::hip::{apply_mrope_in_place, dispatch_gemm, rmsnorm_batch, swiglu_batch};
use crate::quant::dequantize_row_to_f32;
use crate::sampler::{DraftTreeNode, PhiloxRng, SamplingParams, TopPDistribution};
use crate::tokenizer::TOKEN_DFLASH_MASK;
use std::cmp::Ordering;
use std::convert::TryInto;

#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub n_vocab: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub mrope_sections: [usize; 4],
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
}

impl Default for DFlash2Config {
    fn default() -> Self {
        Self {
            n_vocab: 248_320,
            n_layer: 5,
            n_embd: 5120,
            n_ff: 17_408,
            n_head: 32,
            n_head_kv: 8,
            head_dim: 128,
            n_rot: 128,
            mrope_sections: [64, 0, 0, 0],
            rope_freq_base: 10_000_000.0,
            rms_eps: 1e-6,
            sliding_window: 2048,
            block_size: 8,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            selector_top_k: 16,
            target_layers: vec![6, 20, 34, 48, 62],
            mask_token_id: TOKEN_DFLASH_MASK,
        }
    }
}

impl DFlash2Config {
    pub fn from_gguf(gguf: &GgufFile) -> Self {
        let mut cfg = Self::default();
        if let Some(v) = gguf.metadata.get("dflash.block_count").and_then(|v| v.as_u32()) {
            cfg.n_layer = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.embedding_length").and_then(|v| v.as_u32()) {
            cfg.n_embd = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.feed_forward_length").and_then(|v| v.as_u32()) {
            cfg.n_ff = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.attention.head_count").and_then(|v| v.as_u32()) {
            cfg.n_head = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.attention.head_count_kv").and_then(|v| v.as_u32()) {
            cfg.n_head_kv = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.attention.key_length").and_then(|v| v.as_u32()) {
            cfg.head_dim = v as usize;
            cfg.n_rot = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.rope.freq_base").and_then(|v| v.as_f32()) {
            cfg.rope_freq_base = v;
        }
        if let Some(v) = gguf
            .metadata
            .get("dflash.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
        {
            cfg.rms_eps = v;
        }
        if let Some(v) = gguf.metadata.get("dflash.block_size").and_then(|v| v.as_u32()) {
            cfg.block_size = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.conv_kernel_size").and_then(|v| v.as_u32()) {
            cfg.conv_kernel_size = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.conv_group_size").and_then(|v| v.as_u32()) {
            cfg.conv_group_size = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.selector_rank").and_then(|v| v.as_u32()) {
            cfg.selector_rank = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.selector_top_k").and_then(|v| v.as_u32()) {
            cfg.selector_top_k = v as usize;
        }
        if let Some(v) = gguf.metadata.get("dflash.attention.sliding_window").and_then(|v| v.as_u32()) {
            cfg.sliding_window = v as usize;
        }
        if let Some(arr) = gguf.metadata.get("dflash.target_layers").and_then(|v| v.as_i32_vec()) {
            cfg.target_layers = arr.into_iter().map(|x| x.max(0) as usize).collect();
        }
        if let Some(arr) = gguf
            .metadata
            .get("dflash.rope.dimension_sections")
            .and_then(|v| v.as_i32_vec())
        {
            for (i, &val) in arr.iter().take(4).enumerate() {
                cfg.mrope_sections[i] = val.max(0) as usize;
            }
        }
        if let Some(v) = gguf.metadata.get("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u32()) {
            cfg.mask_token_id = v;
        }
        if let Ok((info, _)) = gguf.tensor_bytes("token_embd.weight") {
            if info.dims.len() >= 2 {
                cfg.n_vocab = info.dims[1];
            }
        }
        cfg
    }
}

#[derive(Clone, Debug)]
pub struct DFlash2LayerKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
}

impl DFlash2LayerKvCache {
    pub fn new(kv_dim: usize, cap: usize) -> Self {
        Self {
            k: Vec::with_capacity(cap * kv_dim),
            v: Vec::with_capacity(cap * kv_dim),
            len: 0,
        }
    }

    pub fn push(&mut self, k_row: &[f32], v_row: &[f32], max_window: usize, kv_dim: usize) {
        self.k.extend_from_slice(k_row);
        self.v.extend_from_slice(v_row);
        self.len += 1;
        if self.len > max_window * 2 {
            let drop_n = self.len - max_window;
            self.k.drain(0..drop_n * kv_dim);
            self.v.drain(0..drop_n * kv_dim);
            self.len = max_window;
        }
    }
}

#[derive(Clone, Debug)]
pub struct DFlash2RuntimeState {
    pub kv_layers: Vec<DFlash2LayerKvCache>,
    pub next_inject_pos: i32,
}

impl DFlash2RuntimeState {
    pub fn new(cfg: &DFlash2Config) -> Self {
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let kv_layers = (0..cfg.n_layer)
            .map(|_| DFlash2LayerKvCache::new(kv_dim, cfg.sliding_window * 2))
            .collect();
        Self {
            kv_layers,
            next_inject_pos: 0,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.next_inject_pos.to_le_bytes());
        out.extend_from_slice(&(self.kv_layers.len() as u64).to_le_bytes());
        for l in &self.kv_layers {
            out.extend_from_slice(&(l.len as u64).to_le_bytes());
            out.extend_from_slice(&(l.k.len() as u64).to_le_bytes());
            for &v in &l.k {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&(l.v.len() as u64).to_le_bytes());
            for &v in &l.v {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub fn from_bytes(buf: &[u8], cursor: &mut usize) -> Result<Self, String> {
        let read_u64 = |b: &[u8], c: &mut usize| -> Result<u64, String> {
            if *c + 8 > b.len() {
                return Err("EOF reading DFlash2RuntimeState".into());
            }
            let v = u64::from_le_bytes(b[*c..*c + 8].try_into().unwrap());
            *c += 8;
            Ok(v)
        };
        if *cursor + 4 > buf.len() {
            return Err("EOF reading next_inject_pos".into());
        }
        let next_inject_pos = i32::from_le_bytes(buf[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        let n_layers = read_u64(buf, cursor)? as usize;
        let mut kv_layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let len = read_u64(buf, cursor)? as usize;
            let k_len = read_u64(buf, cursor)? as usize;
            let mut k = Vec::with_capacity(k_len);
            for _ in 0..k_len {
                let f = f32::from_le_bytes(buf[*cursor..*cursor + 4].try_into().unwrap());
                *cursor += 4;
                k.push(f);
            }
            let v_len = read_u64(buf, cursor)? as usize;
            let mut v = Vec::with_capacity(v_len);
            for _ in 0..v_len {
                let f = f32::from_le_bytes(buf[*cursor..*cursor + 4].try_into().unwrap());
                *cursor += 4;
                v.push(f);
            }
            kv_layers.push(DFlash2LayerKvCache { k, v, len });
        }
        Ok(Self {
            kv_layers,
            next_inject_pos,
        })
    }
}

#[derive(Debug, Clone)]
pub struct SelectorLattice {
    pub top_k: usize,
    pub block_size: usize,
    pub candidates: Vec<Vec<u32>>,
    pub transitions: Vec<Vec<f32>>,
}

pub struct DFlash2DraftModel {
    pub cfg: DFlash2Config,
    #[cfg(abyss_rocm)]
    fast_draft: Option<std::sync::Mutex<fast_draft::Scratch>>,
}

impl DFlash2DraftModel {
    pub fn from_gguf(gguf: &GgufFile) -> Self {
        let cfg = DFlash2Config::from_gguf(gguf);
        Self {
            #[cfg(abyss_rocm)]
            fast_draft: fast_draft::Scratch::for_model(&cfg),
            cfg,
        }
    }

    pub fn inject_target_features(
        &self,
        dft_gguf: &GgufFile,
        state: &mut DFlash2RuntimeState,
        extracted_features: &[f32],
        n_tokens: usize,
    ) -> Result<(), String> {
        if n_tokens == 0 {
            return Ok(());
        }
        let n_embd = self.cfg.n_embd;
        let n_embd_enc = self.cfg.target_layers.len() * n_embd;
        assert_eq!(extracted_features.len(), n_tokens * n_embd_enc);

        let (fc_info, fc_raw) = dft_gguf.tensor_bytes("fc.weight")?;
        let fc_scale = dft_gguf.optional_scalar_scale("fc.weight");
        let mut fc_out = vec![0.0f32; n_tokens * n_embd];
        dispatch_gemm(
            fc_raw,
            fc_info.dtype,
            fc_scale,
            None,
            extracted_features,
            &mut fc_out,
            n_embd_enc,
            n_embd,
            n_tokens,
        );

        let enc_norm_w = dft_gguf.tensor_to_f32_vec("enc.output_norm.weight")?;
        let mut inp_g = vec![0.0f32; n_tokens * n_embd];
        rmsnorm_batch(&fc_out, &enc_norm_w, &mut inp_g, n_embd, n_tokens, self.cfg.rms_eps);

        let mut pos_4d = Vec::with_capacity(n_tokens);
        for _ in 0..n_tokens {
            let p = state.next_inject_pos;
            pos_4d.push([p, p, p, 0]);
            state.next_inject_pos += 1;
        }

        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let kv_dim = n_head_kv * head_dim;

        for il in 0..self.cfg.n_layer {
            let wk_name = format!("blk.{}.attn_k.weight", il);
            let (wk_info, wk_raw) = dft_gguf.tensor_bytes(&wk_name)?;
            let wk_s = dft_gguf.optional_scalar_scale(&wk_name);
            let mut k_cur = vec![0.0f32; n_tokens * kv_dim];
            dispatch_gemm(wk_raw, wk_info.dtype, wk_s, None, &inp_g, &mut k_cur, n_embd, kv_dim, n_tokens);

            let wv_name = format!("blk.{}.attn_v.weight", il);
            let (wv_info, wv_raw) = dft_gguf.tensor_bytes(&wv_name)?;
            let wv_s = dft_gguf.optional_scalar_scale(&wv_name);
            let mut v_cur = vec![0.0f32; n_tokens * kv_dim];
            dispatch_gemm(wv_raw, wv_info.dtype, wv_s, None, &inp_g, &mut v_cur, n_embd, kv_dim, n_tokens);

            let k_norm_w = dft_gguf.tensor_to_f32_vec(&format!("blk.{}.attn_k_norm.weight", il))?;
            let mut k_normed = vec![0.0f32; k_cur.len()];
            rmsnorm_batch(&k_cur, &k_norm_w, &mut k_normed, head_dim, n_tokens * n_head_kv, self.cfg.rms_eps);

            apply_mrope_in_place(
                &mut k_normed,
                &pos_4d,
                n_tokens,
                n_head_kv,
                head_dim,
                self.cfg.n_rot,
                self.cfg.mrope_sections,
                self.cfg.rope_freq_base,
            );

            let cache = &mut state.kv_layers[il];
            for t in 0..n_tokens {
                cache.push(
                    &k_normed[t * kv_dim..(t + 1) * kv_dim],
                    &v_cur[t * kv_dim..(t + 1) * kv_dim],
                    self.cfg.sliding_window,
                    kv_dim,
                );
            }
        }

        Ok(())
    }

    pub fn forward_noise_block_lattice(
        &self,
        dft_gguf: &GgufFile,
        tgt_gguf: Option<&GgufFile>,
        state: &DFlash2RuntimeState,
        anchor_token: u32,
        n_draft: usize,
    ) -> Result<SelectorLattice, String> {
        let block_tokens = (n_draft + 1).min(self.cfg.block_size);
        let n_embd = self.cfg.n_embd;

        #[cfg(abyss_rocm)]
        let mut fast = self.fast_draft.as_ref().map(|scratch| scratch.lock())
            .transpose().map_err(|_| "GPU draft workspace lock poisoned")?;

        let mut noise_tokens = vec![self.cfg.mask_token_id; block_tokens];
        noise_tokens[0] = anchor_token;

        let embd_source = if dft_gguf.tensors.contains_key("token_embd.weight") {
            dft_gguf
        } else {
            tgt_gguf.ok_or_else(|| "DFlash2 requires token_embd.weight in draft or target GGUF".to_string())?
        };
        let (emb_info, emb_raw) = embd_source.tensor_bytes("token_embd.weight")?;
        let emb_row_bytes = emb_info.dtype.row_bytes(n_embd);
        let mut inp_l = vec![0.0f32; block_tokens * n_embd];
        for (i, &tok) in noise_tokens.iter().enumerate() {
            let idx = (tok as usize).min(self.cfg.n_vocab - 1);
            let row_slice = &emb_raw[idx * emb_row_bytes..(idx + 1) * emb_row_bytes];
            dequantize_row_to_f32(row_slice, emb_info.dtype, n_embd, 1.0, &mut inp_l[i * n_embd..(i + 1) * n_embd]);
        }

        let base_pos = state.next_inject_pos;
        let mut pos_4d = Vec::with_capacity(block_tokens);
        for i in 0..block_tokens {
            let p = base_pos + (i as i32);
            pos_4d.push([p, p, p, 0]);
        }

        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let n_groups = n_embd / self.cfg.conv_group_size;
        let conv_proj_dim = 2 * self.cfg.conv_kernel_size * n_groups;

        for il in 0..self.cfg.n_layer {
            let attn_norm_w = dft_gguf.tensor_to_f32_vec(&format!("blk.{}.attn_norm.weight", il))?;
            let mut noise_norm = vec![0.0f32; block_tokens * n_embd];
            rmsnorm_batch(&inp_l, &attn_norm_w, &mut noise_norm, n_embd, block_tokens, self.cfg.rms_eps);

            let attn_conv_proj_name = format!("blk.{}.attn_conv_proj.weight", il);
            let attn_conv_base_name = format!("blk.{}.attn_conv_base", il);
            let mut attn_dynamic_opt: Option<(Vec<f32>, Vec<f32>)> = None;

            if dft_gguf.tensors.contains_key(&attn_conv_proj_name) {
                let (cp_info, cp_raw) = dft_gguf.tensor_bytes(&attn_conv_proj_name)?;
                let mut dyn_coeffs = vec![0.0f32; block_tokens * conv_proj_dim];
                dispatch_gemm(
                    cp_raw,
                    cp_info.dtype,
                    1.0,
                    None,
                    &noise_norm,
                    &mut dyn_coeffs,
                    n_embd,
                    conv_proj_dim,
                    block_tokens,
                );
                let conv_base = dft_gguf.tensor_to_f32_vec(&attn_conv_base_name)?;
                noise_norm = dflash2_conv2(
                    &noise_norm,
                    &dyn_coeffs,
                    &conv_base,
                    n_embd,
                    self.cfg.conv_group_size,
                    self.cfg.conv_kernel_size,
                    block_tokens,
                    0,
                );
                attn_dynamic_opt = Some((dyn_coeffs, conv_base));
            }

            let (wq_info, wq_raw) = dft_gguf.tensor_bytes(&format!("blk.{}.attn_q.weight", il))?;
            let (wk_info, wk_raw) = dft_gguf.tensor_bytes(&format!("blk.{}.attn_k.weight", il))?;
            let (wv_info, wv_raw) = dft_gguf.tensor_bytes(&format!("blk.{}.attn_v.weight", il))?;
            let mut q_cur = vec![0.0f32; block_tokens * q_dim];
            let mut k_cur = vec![0.0f32; block_tokens * kv_dim];
            let mut v_cur = vec![0.0f32; block_tokens * kv_dim];
            dispatch_gemm(wq_raw, wq_info.dtype, 1.0, None, &noise_norm, &mut q_cur, n_embd, q_dim, block_tokens);
            dispatch_gemm(wk_raw, wk_info.dtype, 1.0, None, &noise_norm, &mut k_cur, n_embd, kv_dim, block_tokens);
            dispatch_gemm(wv_raw, wv_info.dtype, 1.0, None, &noise_norm, &mut v_cur, n_embd, kv_dim, block_tokens);

            let q_norm_w = dft_gguf.tensor_to_f32_vec(&format!("blk.{}.attn_q_norm.weight", il))?;
            let k_norm_w = dft_gguf.tensor_to_f32_vec(&format!("blk.{}.attn_k_norm.weight", il))?;
            let mut q_normed = vec![0.0f32; q_cur.len()];
            let mut k_normed = vec![0.0f32; k_cur.len()];
            rmsnorm_batch(&q_cur, &q_norm_w, &mut q_normed, head_dim, block_tokens * n_head, self.cfg.rms_eps);
            rmsnorm_batch(&k_cur, &k_norm_w, &mut k_normed, head_dim, block_tokens * n_head_kv, self.cfg.rms_eps);

            apply_mrope_in_place(
                &mut q_normed,
                &pos_4d,
                block_tokens,
                n_head,
                head_dim,
                self.cfg.n_rot,
                self.cfg.mrope_sections,
                self.cfg.rope_freq_base,
            );
            apply_mrope_in_place(
                &mut k_normed,
                &pos_4d,
                block_tokens,
                n_head_kv,
                head_dim,
                self.cfg.n_rot,
                self.cfg.mrope_sections,
                self.cfg.rope_freq_base,
            );

            let sinks = dft_gguf.tensor_to_f32_vec(&format!("blk.{}.attn_sinks.weight", il)).ok();
            #[cfg(abyss_rocm)]
            let gpu_attention = match fast.as_deref_mut() {
                Some(scratch) => scratch.forward(&state.kv_layers[il], self.cfg.sliding_window,
                    &q_normed, &k_normed, &v_cur, sinks.as_deref(), block_tokens)?,
                None => None,
            };
            #[cfg(not(abyss_rocm))]
            let gpu_attention = None;
            let attn_pre = gpu_attention.unwrap_or_else(|| self.non_causal_swa_attention(
                &state.kv_layers[il], &q_normed, &k_normed, &v_cur, sinks.as_deref(), block_tokens,
            ));

            let (wo_info, wo_raw) = dft_gguf.tensor_bytes(&format!("blk.{}.attn_output.weight", il))?;
            let mut cur = vec![0.0f32; block_tokens * n_embd];
            dispatch_gemm(wo_raw, wo_info.dtype, 1.0, None, &attn_pre, &mut cur, q_dim, n_embd, block_tokens);

            if let Some((ref dyn_coeffs, ref conv_base)) = attn_dynamic_opt {
                cur = dflash2_conv2(
                    &cur,
                    dyn_coeffs,
                    conv_base,
                    n_embd,
                    self.cfg.conv_group_size,
                    self.cfg.conv_kernel_size,
                    block_tokens,
                    1,
                );
            }

            let mut ffn_inp = vec![0.0f32; block_tokens * n_embd];
            for i in 0..ffn_inp.len() {
                ffn_inp[i] = cur[i] + inp_l[i];
            }
            let ffn_norm_w = dft_gguf.tensor_to_f32_vec(&format!("blk.{}.ffn_norm.weight", il))?;
            rmsnorm_batch(&ffn_inp, &ffn_norm_w, &mut cur, n_embd, block_tokens, self.cfg.rms_eps);

            let ffn_conv_proj_name = format!("blk.{}.ffn_conv_proj.weight", il);
            let ffn_conv_base_name = format!("blk.{}.ffn_conv_base", il);
            let mut ffn_dynamic_opt: Option<(Vec<f32>, Vec<f32>)> = None;

            if dft_gguf.tensors.contains_key(&ffn_conv_proj_name) {
                let (cp_info, cp_raw) = dft_gguf.tensor_bytes(&ffn_conv_proj_name)?;
                let mut dyn_coeffs = vec![0.0f32; block_tokens * conv_proj_dim];
                dispatch_gemm(
                    cp_raw,
                    cp_info.dtype,
                    1.0,
                    None,
                    &cur,
                    &mut dyn_coeffs,
                    n_embd,
                    conv_proj_dim,
                    block_tokens,
                );
                let conv_base = dft_gguf.tensor_to_f32_vec(&ffn_conv_base_name)?;
                cur = dflash2_conv2(
                    &cur,
                    &dyn_coeffs,
                    &conv_base,
                    n_embd,
                    self.cfg.conv_group_size,
                    self.cfg.conv_kernel_size,
                    block_tokens,
                    0,
                );
                ffn_dynamic_opt = Some((dyn_coeffs, conv_base));
            }

            let n_ff = self.cfg.n_ff;
            let (fg_info, fg_raw) = dft_gguf.tensor_bytes(&format!("blk.{}.ffn_gate.weight", il))?;
            let (fu_info, fu_raw) = dft_gguf.tensor_bytes(&format!("blk.{}.ffn_up.weight", il))?;
            let (fd_info, fd_raw) = dft_gguf.tensor_bytes(&format!("blk.{}.ffn_down.weight", il))?;
            #[cfg(abyss_rocm)]
            let gpu_ffn = match fast.as_deref_mut() {
                Some(scratch) => scratch.forward_q8_ffn(block_tokens, n_embd, n_ff,
                    [(fg_info, fg_raw), (fu_info, fu_raw), (fd_info, fd_raw)], &mut cur)?,
                None => false,
            };
            #[cfg(not(abyss_rocm))]
            let gpu_ffn = false;
            if !gpu_ffn {
                let mut gate_buf = vec![0.0f32; block_tokens * n_ff];
                let mut up_buf = vec![0.0f32; block_tokens * n_ff];
                let mut swiglu_buf = vec![0.0f32; block_tokens * n_ff];
                dispatch_gemm(fg_raw, fg_info.dtype, 1.0, None, &cur, &mut gate_buf, n_embd, n_ff, block_tokens);
                dispatch_gemm(fu_raw, fu_info.dtype, 1.0, None, &cur, &mut up_buf, n_embd, n_ff, block_tokens);
                swiglu_batch(&gate_buf, &up_buf, &mut swiglu_buf);
                dispatch_gemm(fd_raw, fd_info.dtype, 1.0, None, &swiglu_buf, &mut cur, n_ff, n_embd, block_tokens);
            }

            if let Some((ref dyn_coeffs, ref conv_base)) = ffn_dynamic_opt {
                cur = dflash2_conv2(
                    &cur,
                    dyn_coeffs,
                    conv_base,
                    n_embd,
                    self.cfg.conv_group_size,
                    self.cfg.conv_kernel_size,
                    block_tokens,
                    1,
                );
            }

            for i in 0..inp_l.len() {
                inp_l[i] = cur[i] + ffn_inp[i];
            }
        }

        let out_norm_w = dft_gguf.tensor_to_f32_vec("output_norm.weight")?;
        let mut t_embd = vec![0.0f32; block_tokens * n_embd];
        rmsnorm_batch(&inp_l, &out_norm_w, &mut t_embd, n_embd, block_tokens, self.cfg.rms_eps);

        let out_source = if dft_gguf.tensors.contains_key("output.weight") {
            dft_gguf
        } else {
            tgt_gguf.unwrap_or(dft_gguf)
        };
        let (out_info, out_raw) = out_source.tensor_bytes("output.weight")?;
        let out_s = out_source.optional_scalar_scale("output.weight");
        #[cfg(abyss_rocm)]
        if let Some(scratch) = fast.as_deref_mut() {
            if let Some(shards) = scratch.forward_q8_top16(
                block_tokens, self.cfg.selector_top_k, self.cfg.n_vocab, n_embd,
                out_info, out_raw, out_s, &t_embd,
            )? {
                let (candidates, unary) = shards.chunks_exact(fast_draft::TOP16_WORDS_PER_ROW)
                    .map(|row| merge_topk_shards(row, self.cfg.selector_top_k))
                    .unzip();
                return self.selector_transitions(dft_gguf, &t_embd, candidates, unary, anchor_token, block_tokens);
            }
        }
        let mut logits = vec![0.0f32; block_tokens * self.cfg.n_vocab];
        dispatch_gemm(
            out_raw,
            out_info.dtype,
            out_s,
            None,
            &t_embd,
            &mut logits,
            n_embd,
            self.cfg.n_vocab,
            block_tokens,
        );

        self.compute_selector_lattice(dft_gguf, &t_embd, &logits, anchor_token, block_tokens)
    }

    fn non_causal_swa_attention(
        &self,
        kv_cache: &DFlash2LayerKvCache,
        q_block: &[f32],
        k_block: &[f32],
        v_block: &[f32],
        sinks: Option<&[f32]>,
        block_tokens: usize,
    ) -> Vec<f32> {
        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let gqa_ratio = n_head / n_head_kv;
        let q_dim = n_head * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let swa_start = kv_cache.len.saturating_sub(self.cfg.sliding_window);
        let swa_len = kv_cache.len - swa_start;
        let total_kv = swa_len + block_tokens;

        let mut out = vec![0.0f32; block_tokens * q_dim];
        let mut scores = vec![0.0f32; total_kv];

        for t in 0..block_tokens {
            for h in 0..n_head {
                let kv_h = h / gqa_ratio;
                let q_vec = &q_block[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
                let mut max_s = sinks.and_then(|s| s.get(h).copied()).unwrap_or(f32::NEG_INFINITY);

                for idx in 0..swa_len {
                    let kv_idx = swa_start + idx;
                    let k_vec = &kv_cache.k
                        [(kv_idx * n_head_kv + kv_h) * head_dim..(kv_idx * n_head_kv + kv_h + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot = q_vec[d].mul_add(k_vec[d], dot);
                    }
                    let s = dot * scale;
                    scores[idx] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }

                for b_idx in 0..block_tokens {
                    let k_vec = &k_block[(b_idx * n_head_kv + kv_h) * head_dim..(b_idx * n_head_kv + kv_h + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot = q_vec[d].mul_add(k_vec[d], dot);
                    }
                    let s = dot * scale;
                    scores[swa_len + b_idx] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }

                let mut sum_exp = if let Some(sink_val) = sinks.and_then(|s| s.get(h).copied()) {
                    (sink_val - max_s).exp()
                } else {
                    0.0
                };
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-12);

                let out_slice = &mut out[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
                for idx in 0..swa_len {
                    let kv_idx = swa_start + idx;
                    let w = scores[idx] * inv_sum;
                    let v_vec = &kv_cache.v
                        [(kv_idx * n_head_kv + kv_h) * head_dim..(kv_idx * n_head_kv + kv_h + 1) * head_dim];
                    for d in 0..head_dim {
                        out_slice[d] = w.mul_add(v_vec[d], out_slice[d]);
                    }
                }
                for b_idx in 0..block_tokens {
                    let w = scores[swa_len + b_idx] * inv_sum;
                    let v_vec = &v_block[(b_idx * n_head_kv + kv_h) * head_dim..(b_idx * n_head_kv + kv_h + 1) * head_dim];
                    for d in 0..head_dim {
                        out_slice[d] = w.mul_add(v_vec[d], out_slice[d]);
                    }
                }
            }
        }
        out
    }

    pub fn compute_selector_lattice(
        &self,
        dft_gguf: &GgufFile,
        t_embd: &[f32],
        logits: &[f32],
        anchor_token: u32,
        block_tokens: usize,
    ) -> Result<SelectorLattice, String> {
        let (candidates, unary) = logits.chunks_exact(self.cfg.n_vocab).take(block_tokens)
            .map(|row| extract_topk_row(row, self.cfg.selector_top_k))
            .unzip();
        self.selector_transitions(dft_gguf, t_embd, candidates, unary, anchor_token, block_tokens)
    }

    fn selector_transitions(
        &self, dft_gguf: &GgufFile, t_embd: &[f32],
        candidates: Vec<Vec<u32>>, unary: Vec<Vec<f32>>, anchor_token: u32, block_tokens: usize,
    ) -> Result<SelectorLattice, String> {
        let top_k = self.cfg.selector_top_k;
        let rank = self.cfg.selector_rank;
        let n_embd = self.cfg.n_embd;
        let n_vocab = self.cfg.n_vocab;

        let (sh_info, sh_raw) = dft_gguf.tensor_bytes("selector_hidden.weight")?;
        let mut gate = vec![0.0f32; block_tokens * rank];
        dispatch_gemm(sh_raw, sh_info.dtype, 1.0, None, t_embd, &mut gate, n_embd, rank, block_tokens);

        let (prev_info, prev_raw) = dft_gguf.tensor_bytes("selector_predecessor.weight")?;
        let (next_info, next_raw) = dft_gguf.tensor_bytes("selector_successor.weight")?;
        let prev_row_bytes = prev_info.dtype.row_bytes(rank);
        let next_row_bytes = next_info.dtype.row_bytes(rank);

        let mut transitions = vec![vec![0.0f32; top_k * top_k]; block_tokens];
        let mut pred_vec = vec![0.0f32; rank];
        let mut succ_vecs = vec![0.0f32; top_k * rank];

        for pos in 1..block_tokens {
            let gate_pos = &gate[pos * rank..(pos + 1) * rank];
            for v in 0..top_k {
                let succ_id = (candidates[pos][v] as usize).min(n_vocab - 1);
                let raw_slice = &next_raw[succ_id * next_row_bytes..(succ_id + 1) * next_row_bytes];
                dequantize_row_to_f32(raw_slice, next_info.dtype, rank, 1.0, &mut succ_vecs[v * rank..(v + 1) * rank]);
            }

            let n_pred = if pos == 1 { 1 } else { top_k };
            for u in 0..n_pred {
                let pred_id = if pos == 1 {
                    anchor_token as usize
                } else {
                    candidates[pos - 1][u] as usize
                }
                .min(n_vocab - 1);
                let raw_slice = &prev_raw[pred_id * prev_row_bytes..(pred_id + 1) * prev_row_bytes];
                dequantize_row_to_f32(raw_slice, prev_info.dtype, rank, 1.0, &mut pred_vec);

                for v in 0..top_k {
                    let succ = &succ_vecs[v * rank..(v + 1) * rank];
                    let mut dot = 0.0f32;
                    for r in 0..rank {
                        dot = succ[r].mul_add(pred_vec[r] * gate_pos[r], dot);
                    }
                    let s = dot + unary[pos][v];
                    if pos == 1 {
                        for u_rep in 0..top_k {
                            transitions[pos][u_rep * top_k + v] = s;
                        }
                    } else {
                        transitions[pos][u * top_k + v] = s;
                    }
                }
            }
        }

        Ok(SelectorLattice {
            top_k,
            block_size: block_tokens,
            candidates,
            transitions,
        })
    }
}

pub fn build_speculative_tree_from_lattice(
    lattice: &SelectorLattice,
    anchor_token: u32,
    params: &SamplingParams,
    max_tree_nodes: usize,
    _rng: &mut PhiloxRng,
) -> Vec<DraftTreeNode> {
    let max_nodes = max_tree_nodes.max(1);
    let mut tree = Vec::with_capacity(max_nodes);

    tree.push(DraftTreeNode {
        node_idx: 0,
        parent_idx: None,
        token_id: anchor_token,
        depth: 0,
        draft_prob: 1.0,
        sibling_dist: Vec::new(),
        children: Vec::new(),
    });

    if lattice.block_size <= 1 || max_nodes == 1 {
        return tree;
    }

    let top_k = lattice.top_k;
    let mut primary_parent_node = 0usize;
    let mut primary_pred_k = 0usize;

    let mut branch_queue: Vec<(f32, usize, usize, usize, f32, Vec<(u32, f32)>)> = Vec::new();
    let mut primary_cum_prob = 1.0f32;

    let chain_limit = (lattice.block_size - 1).min(max_nodes - 1);
    for pos in 1..=chain_limit {
        let scores = &lattice.transitions[pos][primary_pred_k * top_k..(primary_pred_k + 1) * top_k];
        let local_dist = TopPDistribution::from_logits(scores, params.temperature, params.top_p);

        let sibling_dist: Vec<(u32, f32)> = local_dist
            .items
            .iter()
            .map(|&(k_idx, p)| (lattice.candidates[pos][k_idx as usize], p))
            .collect();

        let (best_k_u32, best_q) = local_dist.items[0];
        let best_k = best_k_u32 as usize;
        let best_tok = lattice.candidates[pos][best_k];

        if params.p_min > 0.0 && best_q < params.p_min {
            break;
        }

        let new_node_idx = tree.len();
        tree.push(DraftTreeNode {
            node_idx: new_node_idx,
            parent_idx: Some(primary_parent_node),
            token_id: best_tok,
            depth: pos,
            draft_prob: best_q,
            sibling_dist: sibling_dist.clone(),
            children: Vec::new(),
        });
        tree[primary_parent_node].children.push(new_node_idx);

        for &(alt_k_u32, alt_q) in local_dist.items.iter().skip(1).take(3) {
            let alt_cum = primary_cum_prob * alt_q;
            if alt_q >= 0.02 {
                branch_queue.push((
                    alt_cum,
                    primary_parent_node,
                    pos,
                    alt_k_u32 as usize,
                    alt_q,
                    sibling_dist.clone(),
                ));
            }
        }

        primary_cum_prob *= best_q;
        primary_parent_node = new_node_idx;
        primary_pred_k = best_k;
    }

    branch_queue.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

    let mut q_idx = 0usize;
    while tree.len() < max_nodes && q_idx < branch_queue.len() {
        let (cum_p, parent_idx, depth, cand_k, q_prob, sib_dist) = branch_queue[q_idx].clone();
        q_idx += 1;

        let tok_id = lattice.candidates[depth][cand_k];
        if tree[parent_idx].children.iter().any(|&c| tree[c].token_id == tok_id) {
            continue;
        }

        let node_idx = tree.len();
        tree.push(DraftTreeNode {
            node_idx,
            parent_idx: Some(parent_idx),
            token_id: tok_id,
            depth,
            draft_prob: q_prob,
            sibling_dist: sib_dist,
            children: Vec::new(),
        });
        tree[parent_idx].children.push(node_idx);

        if depth + 1 < lattice.block_size && tree.len() < max_nodes {
            let next_pos = depth + 1;
            let next_scores = &lattice.transitions[next_pos][cand_k * top_k..(cand_k + 1) * top_k];
            let next_dist = TopPDistribution::from_logits(next_scores, params.temperature, params.top_p);
            let next_sib: Vec<(u32, f32)> = next_dist
                .items
                .iter()
                .map(|&(k_idx, p)| (lattice.candidates[next_pos][k_idx as usize], p))
                .collect();
            let (child_k_u32, child_q) = next_dist.items[0];
            if child_q >= 0.10 {
                branch_queue.push((
                    cum_p * child_q,
                    node_idx,
                    next_pos,
                    child_k_u32 as usize,
                    child_q,
                    next_sib,
                ));
                branch_queue[q_idx..].sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            }
        }
    }

    tree
}

pub fn dflash2_conv2(
    hidden: &[f32],
    dynamic: &[f32],
    base: &[f32],
    hidden_size: usize,
    group_size: usize,
    kernel_size: usize,
    block_tokens: usize,
    side: usize,
) -> Vec<f32> {
    let n_groups = hidden_size / group_size;
    let dyn_stride = 2 * kernel_size * n_groups;
    let side_dyn_offset = side * (kernel_size * n_groups);
    let side_base_offset = side * (kernel_size * hidden_size);

    let mut out = vec![0.0f32; block_tokens * hidden_size];
    for tok in 0..block_tokens {
        let dyn_tok = &dynamic[tok * dyn_stride + side_dyn_offset..tok * dyn_stride + side_dyn_offset + kernel_size * n_groups];
        let out_tok = &mut out[tok * hidden_size..(tok + 1) * hidden_size];

        for tap in 0..kernel_size {
            if tap > tok {
                continue;
            }
            let src_tok = &hidden[(tok - tap) * hidden_size..(tok - tap + 1) * hidden_size];
            let base_tap = &base[side_base_offset + tap * hidden_size..side_base_offset + (tap + 1) * hidden_size];
            let dyn_tap = &dyn_tok[tap * n_groups..(tap + 1) * n_groups];

            for col in 0..hidden_size {
                let grp = col / group_size;
                let w = dyn_tap[grp] + base_tap[col];
                out_tok[col] = w.mul_add(src_tok[col], out_tok[col]);
            }
        }
    }
    out
}

pub fn extract_topk_row(row: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    select_topk(row.iter().enumerate().map(|(i, &score)| (i as u32, score)), k)
}

#[cfg(any(abyss_rocm, test))]
fn merge_topk_shards(shards: &[u64], k: usize) -> (Vec<u32>, Vec<f32>) {
    select_topk(shards.iter().map(|&pair| (pair as u32, f32::from_bits((pair >> 32) as u32))), k)
}

fn select_topk(entries: impl Iterator<Item = (u32, f32)>, k: usize) -> (Vec<u32>, Vec<f32>) {
    let mut vals = vec![f32::NEG_INFINITY; k];
    let mut idxs = vec![0u32; k];

    for (id, v) in entries {
        if v > vals[k - 1] {
            let mut pos = k - 1;
            while pos > 0 && v > vals[pos - 1] {
                vals[pos] = vals[pos - 1];
                idxs[pos] = idxs[pos - 1];
                pos -= 1;
            }
            vals[pos] = v;
            idxs[pos] = id;
        }
    }
    (idxs, vals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_vocab_shard_merge_preserves_top16_ids_and_scores() {
        let mut logits = vec![-1.0; 248_320];
        // Ties across shards, both signed zeros, and a winner in the last partial shard.
        for (i, score) in logits.iter_mut().enumerate().step_by(1024) {
            *score = if i % 2048 == 0 { -0.0 } else { 0.0 };
        }
        *logits.last_mut().unwrap() = 2.0;
        let mut shards = Vec::new();
        for (shard, row) in logits.chunks(1024).enumerate() {
            let (ids, scores) = extract_topk_row(row, 16);
            for (id, score) in ids.into_iter().zip(scores) {
                let token = (shard * 1024) as u32 + id;
                shards.push((u64::from(score.to_bits()) << 32) | u64::from(token));
            }
        }
        let (ids, scores) = merge_topk_shards(&shards, 16);
        let (expected_ids, expected_scores) = extract_topk_row(&logits, 16);
        assert_eq!(ids, expected_ids);
        assert_eq!(scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }

    #[test]
    fn test_dflash2_conv2_tap_math() {
        let hidden = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let dynamic = vec![0.5f32; 2 * (2 * 2 * 2)];
        let base = vec![1.0f32; 2 * 2 * 4];
        let out = dflash2_conv2(&hidden, &dynamic, &base, 4, 2, 2, 2, 0);
        assert_eq!(out[0..4], [1.5, 3.0, 4.5, 6.0]);
        assert_eq!(out[4..8], [9.0, 12.0, 15.0, 18.0]);
    }

    #[test]
    fn test_wmma_16_node_tree_builder() {
        let top_k = 16;
        let block_size = 8;
        let mut candidates = vec![vec![0u32; top_k]; block_size];
        let mut transitions = vec![vec![-10.0f32; top_k * top_k]; block_size];

        for pos in 1..block_size {
            for k in 0..top_k {
                candidates[pos][k] = (pos * 100 + k) as u32;
            }
            for u in 0..top_k {
                transitions[pos][u * top_k + 0] = 4.0;
                transitions[pos][u * top_k + 1] = 3.2;
                transitions[pos][u * top_k + 2] = 2.0;
            }
        }

        let lattice = SelectorLattice {
            top_k,
            block_size,
            candidates,
            transitions,
        };
        let params = SamplingParams::default();
        let mut rng = PhiloxRng::new(99);
        let tree = build_speculative_tree_from_lattice(&lattice, 42, &params, 16, &mut rng);

        assert_eq!(tree.len(), 16);
        assert_eq!(tree[0].token_id, 42);
        for pos in 1..8 {
            assert_eq!(tree[pos].token_id, (pos * 100) as u32);
            assert_eq!(tree[pos].depth, pos);
        }
    }
}
