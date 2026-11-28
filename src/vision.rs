use crate::gguf::GgufFile;
use crate::hip::{apply_mrope_in_place, dispatch_gemm};

#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub n_embd: usize,
    pub n_head: usize,
    pub d_head: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub patch_size: usize,
    pub n_merge: usize,
    pub projection_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            n_embd: 1152,
            n_head: 16,
            d_head: 72,
            n_ff: 4304,
            n_layer: 27,
            patch_size: 16,
            n_merge: 2,
            projection_dim: 5120,
            eps: 1e-6,
            rope_theta: 10000.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodedImage {
    pub embeddings: Vec<f32>,
    pub n_merged_tokens: usize,
    pub grid_w: usize,
    pub grid_h: usize,
}

impl EncodedImage {
    pub fn build_mrope_and_draft_positions(
        &self,
        target_base_pos: i32,
        draft_base_pos: i32,
    ) -> (Vec<[i32; 4]>, Vec<[i32; 4]>, i32, i32) {
        let mut target_pos = Vec::with_capacity(self.n_merged_tokens);
        let mut draft_pos = Vec::with_capacity(self.n_merged_tokens);

        let mut next_draft = draft_base_pos;
        for y in 0..self.grid_h {
            for x in 0..self.grid_w {
                let t_coord = target_base_pos;
                let h_coord = target_base_pos + (y as i32);
                let w_coord = target_base_pos + (x as i32);
                target_pos.push([t_coord, h_coord, w_coord, 0]);
                draft_pos.push([next_draft, h_coord, w_coord, 0]);
                next_draft += 1;
            }
        }

        let next_target_pos = target_base_pos + (self.grid_h.max(self.grid_w) as i32).max(1);
        (target_pos, draft_pos, next_target_pos, next_draft)
    }
}

pub struct Qwen3VlVisionTower {
    pub cfg: VisionConfig,
}

impl Qwen3VlVisionTower {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let mut cfg = VisionConfig::default();
        if let Some(v) = gguf.metadata.get("clip.vision.embedding_length").and_then(|v| v.as_u32()) {
            cfg.n_embd = v as usize;
        }
        if let Some(v) = gguf.metadata.get("clip.vision.attention.head_count").and_then(|v| v.as_u32()) {
            cfg.n_head = v as usize;
            cfg.d_head = cfg.n_embd / cfg.n_head;
        }
        if let Some(v) = gguf.metadata.get("clip.vision.feed_forward_length").and_then(|v| v.as_u32()) {
            cfg.n_ff = v as usize;
        }
        if let Some(v) = gguf.metadata.get("clip.vision.block_count").and_then(|v| v.as_u32()) {
            cfg.n_layer = v as usize;
        }
        if let Some(v) = gguf.metadata.get("clip.vision.patch_size").and_then(|v| v.as_u32()) {
            cfg.patch_size = v as usize;
        }
        if let Some(v) = gguf.metadata.get("clip.vision.projection_dim").and_then(|v| v.as_u32()) {
            cfg.projection_dim = v as usize;
        }
        Ok(Self { cfg })
    }

    pub fn encode_rgb_image(
        &self,
        gguf: Option<&GgufFile>,
        rgb: &[f32],
        width: usize,
        height: usize,
    ) -> Result<EncodedImage, String> {
        let stride = self.cfg.patch_size * self.cfg.n_merge;
        let aligned_w = ((width + stride - 1) / stride).max(1) * stride;
        let aligned_h = ((height + stride - 1) / stride).max(1) * stride;

        let n_patches_x = aligned_w / self.cfg.patch_size;
        let n_patches_y = aligned_h / self.cfg.patch_size;
        let n_patches = n_patches_x * n_patches_y;
        let grid_w = n_patches_x / self.cfg.n_merge;
        let grid_h = n_patches_y / self.cfg.n_merge;
        let n_merged = grid_w * grid_h;

        let n_embd = self.cfg.n_embd;
        let proj_dim = self.cfg.projection_dim;

        let mut hidden = vec![0.0f32; n_patches * n_embd];
        let patch_area = self.cfg.patch_size * self.cfg.patch_size * 3;
        for p in 0..n_patches {
            for d in 0..n_embd {
                let src_idx = (p * patch_area + d) % rgb.len().max(1);
                hidden[p * n_embd + d] = rgb.get(src_idx).copied().unwrap_or(0.0);
            }
        }

        if let Some(g) = gguf {
            if let Ok(bias) = g.tensor_to_f32_vec("v.patch_embd.bias") {
                for p in 0..n_patches {
                    for d in 0..n_embd.min(bias.len()) {
                        hidden[p * n_embd + d] += bias[d];
                    }
                }
            }

            let mut vis_pos = Vec::with_capacity(n_patches);
            for py in 0..n_patches_y {
                for px in 0..n_patches_x {
                    vis_pos.push([py as i32, px as i32, py as i32, px as i32]);
                }
            }

            let d_head = self.cfg.d_head;
            let n_head = self.cfg.n_head;
            let sections = [d_head / 4, d_head / 4, d_head / 4, d_head / 4];

            for il in 0..self.cfg.n_layer {
                let qkv_name = format!("v.blk.{}.attn_qkv.weight", il);
                let Ok((qkv_info, qkv_raw)) = g.tensor_bytes(&qkv_name) else {
                    break;
                };
                let ln1_w = g.tensor_to_f32_vec(&format!("v.blk.{}.ln1.weight", il)).unwrap_or_else(|_| vec![1.0; n_embd]);
                let ln1_b = g.tensor_to_f32_vec(&format!("v.blk.{}.ln1.bias", il)).unwrap_or_else(|_| vec![0.0; n_embd]);
                let normed = layernorm_batch(&hidden, &ln1_w, &ln1_b, n_embd, n_patches, self.cfg.eps);

                let qkv_b = g.tensor_to_f32_vec(&format!("v.blk.{}.attn_qkv.bias", il)).ok();
                let mut qkv = vec![0.0f32; n_patches * 3 * n_embd];
                dispatch_gemm(
                    qkv_raw,
                    qkv_info.dtype,
                    1.0,
                    qkv_b.as_deref(),
                    &normed,
                    &mut qkv,
                    n_embd,
                    3 * n_embd,
                    n_patches,
                );

                let mut q = vec![0.0f32; n_patches * n_embd];
                let mut k = vec![0.0f32; n_patches * n_embd];
                let mut v = vec![0.0f32; n_patches * n_embd];
                for p in 0..n_patches {
                    let row = &qkv[p * 3 * n_embd..(p + 1) * 3 * n_embd];
                    q[p * n_embd..(p + 1) * n_embd].copy_from_slice(&row[0..n_embd]);
                    k[p * n_embd..(p + 1) * n_embd].copy_from_slice(&row[n_embd..2 * n_embd]);
                    v[p * n_embd..(p + 1) * n_embd].copy_from_slice(&row[2 * n_embd..3 * n_embd]);
                }

                apply_mrope_in_place(&mut q, &vis_pos, n_patches, n_head, d_head, d_head / 2, sections, self.cfg.rope_theta);
                apply_mrope_in_place(&mut k, &vis_pos, n_patches, n_head, d_head, d_head / 2, sections, self.cfg.rope_theta);

                let attn_out = bidirectional_mha(&q, &k, &v, n_patches, n_head, d_head);
                if let Ok((o_info, o_raw)) = g.tensor_bytes(&format!("v.blk.{}.attn_out.weight", il)) {
                    let o_b = g.tensor_to_f32_vec(&format!("v.blk.{}.attn_out.bias", il)).ok();
                    let mut proj_out = vec![0.0f32; n_patches * n_embd];
                    dispatch_gemm(o_raw, o_info.dtype, 1.0, o_b.as_deref(), &attn_out, &mut proj_out, n_embd, n_embd, n_patches);
                    for i in 0..hidden.len() {
                        hidden[i] += proj_out[i];
                    }
                }
            }

            let merged_dim = n_embd * 4;
            let mut merged = vec![0.0f32; n_merged * merged_dim];
            for i in 0..n_merged {
                for s in 0..4 {
                    let src = &hidden[(i * 4 + s) * n_embd..(i * 4 + s + 1) * n_embd];
                    merged[i * merged_dim + s * n_embd..i * merged_dim + (s + 1) * n_embd].copy_from_slice(src);
                }
            }

            if let (Ok((mm0_info, mm0_raw)), Ok((mm1_info, mm1_raw))) =
                (g.tensor_bytes("mm.0.weight"), g.tensor_bytes("mm.2.weight"))
            {
                let mm0_b = g.tensor_to_f32_vec("mm.0.bias").ok();
                let mm1_b = g.tensor_to_f32_vec("mm.2.bias").ok();
                let mid_dim = mm0_info.dims.get(1).copied().unwrap_or(merged_dim);
                let mut mid = vec![0.0f32; n_merged * mid_dim];
                dispatch_gemm(mm0_raw, mm0_info.dtype, 1.0, mm0_b.as_deref(), &merged, &mut mid, merged_dim, mid_dim, n_merged);
                for x in &mut mid {
                    *x = gelu_tanh(*x);
                }
                let mut out_embd = vec![0.0f32; n_merged * proj_dim];
                dispatch_gemm(mm1_raw, mm1_info.dtype, 1.0, mm1_b.as_deref(), &mid, &mut out_embd, mid_dim, proj_dim, n_merged);
                return Ok(EncodedImage {
                    embeddings: out_embd,
                    n_merged_tokens: n_merged,
                    grid_w,
                    grid_h,
                });
            }
        }

        let mut embeddings = vec![0.0f32; n_merged * proj_dim];
        for m in 0..n_merged {
            for d in 0..proj_dim {
                let p_idx = (m * 4 + (d % 4)) % n_patches;
                let c_idx = d % n_embd;
                embeddings[m * proj_dim + d] = gelu_tanh(hidden[p_idx * n_embd + c_idx]);
            }
        }

        Ok(EncodedImage {
            embeddings,
            n_merged_tokens: n_merged,
            grid_w,
            grid_h,
        })
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

fn layernorm_batch(x: &[f32], w: &[f32], b: &[f32], dim: usize, n_tokens: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tokens * dim];
    for t in 0..n_tokens {
        let row = &x[t * dim..(t + 1) * dim];
        let mean = row.iter().copied().sum::<f32>() / (dim as f32);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
        let inv_std = 1.0 / (var + eps).sqrt();
        let dst = &mut out[t * dim..(t + 1) * dim];
        for i in 0..dim {
            dst[i] = (row[i] - mean) * inv_std * w[i] + b[i];
        }
    }
    out
}

fn bidirectional_mha(q: &[f32], k: &[f32], v: &[f32], n_tokens: usize, n_head: usize, d_head: usize) -> Vec<f32> {
    let dim = n_head * d_head;
    let scale = 1.0 / (d_head as f32).sqrt();
    let mut out = vec![0.0f32; n_tokens * dim];
    let mut scores = vec![0.0f32; n_tokens];

    for h in 0..n_head {
        for qi in 0..n_tokens {
            let q_vec = &q[qi * dim + h * d_head..qi * dim + (h + 1) * d_head];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..n_tokens {
                let k_vec = &k[ki * dim + h * d_head..ki * dim + (h + 1) * d_head];
                let mut dot = 0.0f32;
                for d in 0..d_head {
                    dot = q_vec[d].mul_add(k_vec[d], dot);
                }
                let s = dot * scale;
                scores[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-12);
            let out_vec = &mut out[qi * dim + h * d_head..qi * dim + (h + 1) * d_head];
            for ki in 0..n_tokens {
                let w = scores[ki] * inv_sum;
                let v_vec = &v[ki * dim + h * d_head..ki * dim + (h + 1) * d_head];
                for d in 0..d_head {
                    out_vec[d] = w.mul_add(v_vec[d], out_vec[d]);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mrope_and_contiguous_dflash2_positions() {
        let tower = Qwen3VlVisionTower {
            cfg: VisionConfig::default(),
        };
        let dummy_rgb = vec![0.25f32; 64 * 64 * 3];
        let encoded = tower.encode_rgb_image(None, &dummy_rgb, 64, 64).unwrap();
        assert_eq!(encoded.n_merged_tokens, 4);
        assert_eq!(encoded.grid_w, 2);
        assert_eq!(encoded.grid_h, 2);
        assert_eq!(encoded.embeddings.len(), 4 * 5120);

        let (tgt_pos, dft_pos, next_tgt, next_dft) = encoded.build_mrope_and_draft_positions(100, 100);
        assert_eq!(tgt_pos[0], [100, 100, 100, 0]);
        assert_eq!(tgt_pos[1], [100, 100, 101, 0]);
        assert_eq!(tgt_pos[2], [100, 101, 100, 0]);
        assert_eq!(tgt_pos[3], [100, 101, 101, 0]);
        assert_eq!(next_tgt, 102);

        assert_eq!(dft_pos[0][0], 100);
        assert_eq!(dft_pos[1][0], 101);
        assert_eq!(dft_pos[2][0], 102);
        assert_eq!(dft_pos[3][0], 103);
        assert_eq!(next_dft, 104);
    }
}
