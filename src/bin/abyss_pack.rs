//! Fast multi-threaded zero-dep Abyss-Native offline packer (`ABYSS_Q4_128Z6` / `ABYSS_Q5_128Z6`
//! + `ABYSS_Q4_G32` / `ABYSS_Q5_G32` with optional `--imatrix` importance-weighted MSE+LS refitting).
//!
//! Converts any single- or multi-shard GGUF (ideally lossless BF16 GGUF from `convert_hf_to_gguf`,
//! or an existing quantized GGUF) into an Abyss-Native multi-shard GGUF v3:
//! - `--format q4` (default Q4-HQ, `--q5-backbone` enabled by default):
//!   * Routed 48L MoE `ffn_{gate,up,down}_exps.weight` -> `ABYSS_Q4_128Z6 (104)` (4.50 bpw, MSE+LS).
//!   * Always-active sensitive backbone (~3.6B params: 4-stream HC `hc_*_{down,up}`, `output_hc_*`,
//!     36L DeltaNet `attn_qkv`/`attn_gate`/`ssm_out`, 12L QSA `attn_q`/`attn_output`, shared expert
//!     `ffn_{gate,up,down}_shexp`, `output.weight`) -> `ABYSS_Q5_128Z6 (105)` / `ABYSS_Q5_G32 (103)`.
//!   * Pass `--uniform-q4` to disable Q5 backbone promotion and pack all dense/HC/shexp tensors at Q4.
//! - `--format q5`: `ABYSS_Q5_128Z6 (105)` (5.50 bpw, MSE+LS) + `ABYSS_Q5_G32 (103)` (`K = 320`).
//! - `--format q4-g32` / `q5-g32`: legacy 32-element group-scale aliases (`102` / `103`).
//! - `--upgrade-edge-layers`: bumps `blk.{0,1,2,N-2,N-1}` MoE/shexp + `output.weight`
//!   (`104 -> 105` for `q4`, `105 -> Q8_0` for `q5`).
//! - `--imatrix <path.gguf>`: loads `llama.cpp` imatrix (`*.in_sum2` / `*.counts`) and applies
//!   per-channel importance-weighted MSE+LS refitting (supporting both 2D `[K]` and 3D MoE `[K, E]`).
//! - Sensitive protection: `*_norm`, `ssm_conv1d`, `ple_conv1d`, `conv_base`, `ssm_{a,dt,alpha,beta}`,
//!   `hc_*_inject`, `ffn_gate_inp_shexp`, `indexer.{q,k}_proj` stay lossless (`F32`/`BF16`),
//!   `ffn_gate_inp` is stored as lossless `BF16`, `ple_{key,value}`/`attn_{k,v}`/`token_embd` stay
//!   `Q8_0`, and `per_layer_token_embd.weight` stays `IQ4_NL` isolated onto its own NVMe-lazy shard.
//!
//! Streaming design: processes tensors in bounded 32 MiB chunks so a 330 GiB BF16 GGUF packs in < 2 GiB RAM.

use abyss::gguf::{BackingStore, GgufFile, GgufValue, MultiGgufFile};
use abyss::openai_json::{parse_json, JsonValue};
use abyss::quant::{
    bf16_to_f32, dequantize_row_to_f32, fp16_to_f32, pack_mxfp8_row_verbatim,
    pack_nvfp4_row_verbatim, quantize_row_from_f32, quantize_row_from_f32_weighted, GgmlType,
};
use std::collections::{BTreeMap, HashMap};
use std::convert::TryInto;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_VERSION: u32 = 3;
const GGUF_ALIGNMENT: usize = 32;
const STREAM_CHUNK_BYTES: usize = 32 * 1024 * 1024; // 32 MiB streaming chunks per tensor

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackFormat {
    /// `ABYSS_Q4_128Z6 (104)` for `K % 128 == 0`, `ABYSS_Q4_G32 (102)` for `K % 32 == 0` (`K=320`).
    Q4,
    /// `ABYSS_Q5_128Z6 (105)` for `K % 128 == 0`, `ABYSS_Q5_G32 (103)` for `K % 32 == 0` (`K=320`).
    Q5,
    /// Legacy `ABYSS_Q4_G32 (102)` everywhere.
    Q4G32,
    /// Legacy `ABYSS_Q5_G32 (103)` everywhere.
    Q5G32,
}

impl PackFormat {
    fn name(self) -> &'static str {
        match self {
            Self::Q4 => "ABYSS_Q4_128Z6",
            Self::Q5 => "ABYSS_Q5_128Z6",
            Self::Q4G32 => "ABYSS_Q4_G32",
            Self::Q5G32 => "ABYSS_Q5_G32",
        }
    }

    #[inline]
    fn primary_dtype(self, n_cols: usize) -> GgmlType {
        match self {
            Self::Q4 => {
                if n_cols % 128 == 0 {
                    GgmlType::AbyssQ4_128Z6
                } else {
                    GgmlType::AbyssQ4G32
                }
            }
            Self::Q5 => {
                if n_cols % 128 == 0 {
                    GgmlType::AbyssQ5_128Z6
                } else {
                    GgmlType::AbyssQ5G32
                }
            }
            Self::Q4G32 => GgmlType::AbyssQ4G32,
            Self::Q5G32 => GgmlType::AbyssQ5G32,
        }
    }

    #[inline]
    fn backbone_dtype(self, n_cols: usize, q5_backbone: bool) -> GgmlType {
        if q5_backbone {
            match self {
                Self::Q4 => {
                    if n_cols % 128 == 0 {
                        GgmlType::AbyssQ5_128Z6
                    } else {
                        GgmlType::AbyssQ5G32
                    }
                }
                Self::Q4G32 => GgmlType::AbyssQ5G32,
                Self::Q5 | Self::Q5G32 => self.primary_dtype(n_cols),
            }
        } else {
            self.primary_dtype(n_cols)
        }
    }

    #[inline]
    fn edge_upgrade_dtype(self, n_cols: usize) -> GgmlType {
        match self {
            Self::Q4 => {
                if n_cols % 128 == 0 {
                    GgmlType::AbyssQ5_128Z6
                } else {
                    GgmlType::AbyssQ5G32
                }
            }
            Self::Q5 => GgmlType::Q8_0,
            Self::Q4G32 => GgmlType::AbyssQ5G32,
            Self::Q5G32 => GgmlType::Q8_0,
        }
    }
}

#[derive(Debug, Clone)]
struct PackConfig {
    input: PathBuf,
    output: PathBuf,
    format: PackFormat,
    q5_backbone: bool,
    upgrade_edge_layers: bool,
    keep_lm_head_q8: bool,
    isolate_ple_shard: bool,
    imatrix: Option<PathBuf>,
    shard_max_bytes: usize,
    threads: usize,
    dry_run: bool,
}

#[derive(Debug, Clone)]
struct TensorPlan {
    name: String,
    dims: Vec<usize>,
    src_dtype: GgmlType,
    dst_dtype: GgmlType,
    src_shard_idx: usize,
    src_data_offset: usize,
    src_nbytes: usize,
    dst_nbytes: usize,
    n_cols: usize,
    n_rows: usize,
    has_imatrix: bool,
}

/// Per-tensor importance weights (`sigma_k = max(in_sum2[k] / count, eps)`) supporting both
/// 2D matrices (`n_slices == 1`) and 3D MoE expert tensors (`n_slices == n_experts`).
struct ImatrixTensor {
    sigma: Vec<f32>,
    n_cols: usize,
    n_slices: usize,
    rows_per_slice: usize,
}

impl ImatrixTensor {
    #[inline]
    fn row_weights(&self, global_row: usize) -> &[f32] {
        let slice_idx = if self.n_slices <= 1 {
            0
        } else {
            (global_row / self.rows_per_slice).min(self.n_slices - 1)
        };
        &self.sigma[slice_idx * self.n_cols..(slice_idx + 1) * self.n_cols]
    }
}

/// Zero-copy mmap loader for `llama.cpp` imatrix GGUF (`*.in_sum2` + `*.counts` / `*.ncall`).
struct ImatrixStore {
    gguf: GgufFile,
}

impl ImatrixStore {
    fn open(path: &Path) -> Result<Self, String> {
        let gguf = GgufFile::open(path)?;
        Ok(Self { gguf })
    }

    fn has_tensor(&self, tensor_name: &str) -> bool {
        self.gguf
            .tensors
            .contains_key(&format!("{}.in_sum2", tensor_name))
    }

    fn load_for_tensor(&self, tensor_name: &str, dims: &[usize]) -> Option<ImatrixTensor> {
        let sum2_key = format!("{}.in_sum2", tensor_name);
        if !self.gguf.tensors.contains_key(&sum2_key) {
            return None;
        }
        let n_cols = *dims.first()?;
        let rows_per_slice = dims.get(1).copied().unwrap_or(1).max(1);
        let n_slices: usize = if dims.len() >= 3 {
            dims[2..].iter().copied().product::<usize>().max(1)
        } else {
            1
        };
        let sum2 = self.gguf.tensor_to_f32_vec(&sum2_key).ok()?;
        let expected_len = n_cols * n_slices;
        if sum2.len() != expected_len {
            // Allow 2D broadcast `[n_cols]` onto 3D tensor if imatrix has only 1 slice.
            if sum2.len() != n_cols {
                eprintln!(
                    "[abyss-pack] WARN: imatrix '{}' len {} != expected {} (or {}); using unweighted",
                    sum2_key,
                    sum2.len(),
                    expected_len,
                    n_cols
                );
                return None;
            }
        }
        let actual_slices = sum2.len() / n_cols;

        let counts_opt = self
            .gguf
            .tensor_to_f32_vec(&format!("{}.counts", tensor_name))
            .or_else(|_| self.gguf.tensor_to_f32_vec(&format!("{}.ncall", tensor_name)))
            .ok();

        let mut sigma = vec![0.0f32; actual_slices * n_cols];
        let mut active_mean = vec![0.0f64; n_cols];
        let mut n_active = 0usize;
        let mut slice_valid = vec![false; actual_slices];

        for s in 0..actual_slices {
            let cnt = counts_opt
                .as_ref()
                .and_then(|c| c.get(s).copied().or_else(|| c.first().copied()))
                .unwrap_or(1.0);
            if cnt.is_finite() && cnt > 0.0 {
                let inv_cnt = 1.0f64 / (cnt as f64);
                let mut sum_pos = 0.0f64;
                for k in 0..n_cols {
                    let v = ((sum2[s * n_cols + k] as f64) * inv_cnt).max(0.0);
                    if v.is_finite() {
                        sigma[s * n_cols + k] = v as f32;
                        sum_pos += v;
                    }
                }
                if sum_pos > 0.0 {
                    slice_valid[s] = true;
                    n_active += 1;
                    for k in 0..n_cols {
                        active_mean[k] += sigma[s * n_cols + k] as f64;
                    }
                    let floor = ((sum_pos / (n_cols as f64)) * 1e-5).max(1e-12) as f32;
                    for k in 0..n_cols {
                        if sigma[s * n_cols + k] < floor {
                            sigma[s * n_cols + k] = floor;
                        }
                    }
                }
            }
        }

        if n_active == 0 {
            return None;
        }

        // Fill any unactivated MoE expert slice with the mean across activated experts.
        if n_active < actual_slices {
            let inv_a = 1.0 / (n_active as f64);
            let mut mean_f32 = vec![1.0f32; n_cols];
            let mut msum = 0.0f64;
            for k in 0..n_cols {
                let v = active_mean[k] * inv_a;
                mean_f32[k] = v as f32;
                msum += v;
            }
            let floor = ((msum / (n_cols as f64)) * 1e-5).max(1e-12) as f32;
            for v in &mut mean_f32 {
                if *v < floor {
                    *v = floor;
                }
            }
            for s in 0..actual_slices {
                if !slice_valid[s] {
                    sigma[s * n_cols..(s + 1) * n_cols].copy_from_slice(&mean_f32);
                }
            }
        }

        Some(ImatrixTensor {
            sigma,
            n_cols,
            n_slices: actual_slices,
            rows_per_slice,
        })
    }
}

#[inline]
const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn parse_block_layer_idx(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse::<usize>().ok()
}

#[inline]
fn is_float_dtype(dt: GgmlType) -> bool {
    matches!(dt, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

/// Decides target `GgmlType` for a tensor, applying Phase 3 `128Z6` + `G32` policy while
/// protecting every sensitive/router/norm/conv/indexer/KV/PLE tensor.
fn select_target_dtype(
    name: &str,
    dims: &[usize],
    src_dtype: GgmlType,
    cfg: &PackConfig,
    n_layers: usize,
) -> GgmlType {
    let n_cols = dims.first().copied().unwrap_or(0);
    let is_2d_or_3d = dims.len() >= 2 && n_cols >= 32 && (n_cols % 32 == 0);

    // 1. NVMe-lazy PLE table (26.82 GiB in IQ4_NL): quantize float -> IQ4_NL, else keep original.
    if name == "per_layer_token_embd.weight" {
        return if is_float_dtype(src_dtype) && is_2d_or_3d {
            GgmlType::IQ4_NL
        } else {
            src_dtype
        };
    }

    // 2. Token embedding: keep Q8_0 (when packing from float) or original for fast lossless CPU lookup.
    if name == "token_embd.weight" {
        return if is_float_dtype(src_dtype) && is_2d_or_3d {
            GgmlType::Q8_0
        } else {
            src_dtype
        };
    }

    // 3. LM head (`output.weight`): supported natively by zero-DRAM-write `qwen4_dflash_lm_head_top16`
    //    and `qwen4_native_lm_head_logits` for ALL 4 native types (102..105)!
    //    With `--upgrade-edge-layers`: bumps Q4 (`104 -> 105`) and Q5 (`105 -> Q8_0`).
    if name == "output.weight" {
        if !is_2d_or_3d {
            return src_dtype;
        }
        if cfg.keep_lm_head_q8 {
            return if is_float_dtype(src_dtype) {
                GgmlType::Q8_0
            } else {
                src_dtype
            };
        }
        return if cfg.upgrade_edge_layers {
            cfg.format.edge_upgrade_dtype(n_cols)
        } else {
            cfg.format.backbone_dtype(n_cols, cfg.q5_backbone)
        };
    }

    if !is_2d_or_3d {
        return src_dtype;
    }

    // 4a. MoE router weights (`blk.*.ffn_gate_inp.weight`, 48L x [2560, 512]):
    //     HF checkpoint is lossless BF16 (120 MiB vs 240 MiB when upcast to F32 by convert_hf_to_gguf.py).
    //     Store as lossless BF16 so `qwen4_moe_router_topk` uses half the memory bandwidth!
    if name.ends_with("ffn_gate_inp.weight") {
        return if is_float_dtype(src_dtype) {
            GgmlType::BF16
        } else {
            src_dtype
        };
    }

    // 4b. Protect ALL norms, biases, conv kernels, DeltaNet scalars & alpha/beta, shared-expert
    //     router (`ffn_gate_inp_shexp`), Lightning Indexer Q/K projections, and HC inject weights
    //     at full source precision (F32/BF16)!
    if name.contains("_norm")
        || name.ends_with(".bias")
        || name.contains("conv1d")
        || name.contains("conv_base")
        || name.contains("ssm_a")
        || name.contains("ssm_dt")
        || name.contains("ssm_alpha")
        || name.contains("ssm_beta")
        || name.contains("ffn_gate_inp")
        || name.contains("indexer.")
        || name.contains("_inject")
    {
        return src_dtype;
    }

    // 5. High-sensitivity projections kept at Q8_0 (when packing from float):
    //    Layer-1 PLE key/value and QSA/DFlash2 K/V projections (tiny footprint, critical KV/PLE fidelity).
    if name.contains("ple_key")
        || name.contains("ple_value")
        || name.ends_with("attn_k.weight")
        || name.ends_with("attn_v.weight")
    {
        return if is_float_dtype(src_dtype) {
            GgmlType::Q8_0
        } else {
            src_dtype
        };
    }

    // 6. Hyper-Connection down (`K = 10240 -> 105/104`) & up (`K = 320 -> 103/102`) projections:
    //    Always-active 4-stream residual backbone (~120 MiB); promoted to Q5 in Q4-HQ (`--q5-backbone`).
    //    Natively accelerated via `qwen4_hc_mix_q8_1` Split-K sudot4 + quarter-wave short-K kernels!
    if name.contains("hc_attn_down")
        || name.contains("hc_attn_up")
        || name.contains("hc_ffn_down")
        || name.contains("hc_ffn_up")
        || name.contains("output_hc_down")
        || name.contains("output_hc_up")
    {
        return cfg.format.backbone_dtype(n_cols, cfg.q5_backbone);
    }

    // 7a. Shared expert matrices (always active every token -> Q5 backbone in Q4-HQ, edge upgrade for Q5)!
    let is_shexp = name.ends_with("ffn_gate_shexp.weight")
        || name.ends_with("ffn_up_shexp.weight")
        || name.ends_with("ffn_down_shexp.weight");
    if is_shexp {
        if cfg.upgrade_edge_layers && n_layers >= 6 {
            if let Some(il) = parse_block_layer_idx(name) {
                if il <= 2 || il + 2 >= n_layers {
                    return cfg.format.edge_upgrade_dtype(n_cols);
                }
            }
        }
        return cfg.format.backbone_dtype(n_cols, cfg.q5_backbone);
    }

    // 7b. 512-expert routed MoE matrices (primary Q4/Q5 format; eligible for `--upgrade-edge-layers` on blk.{0,1,2,N-2,N-1})!
    let is_routed_moe = name.ends_with("ffn_gate_exps.weight")
        || name.ends_with("ffn_up_exps.weight")
        || name.ends_with("ffn_down_exps.weight");
    if is_routed_moe {
        if cfg.upgrade_edge_layers && n_layers >= 6 {
            if let Some(il) = parse_block_layer_idx(name) {
                if il <= 2 || il + 2 >= n_layers {
                    return cfg.format.edge_upgrade_dtype(n_cols);
                }
            }
        }
        return cfg.format.primary_dtype(n_cols);
    }

    // 8. Always-active dense attention & drafter matrices -> Q5 backbone in Q4-HQ (`105`), primary (`104`/`102`) in `--uniform-q4`.
    let is_heavy_dense = name.ends_with("attn_qkv.weight")
        || name.ends_with("attn_gate.weight")
        || name.ends_with("ssm_out.weight")
        || name.ends_with("attn_q.weight")
        || name.ends_with("attn_output.weight")
        || name.ends_with("ffn_gate.weight")
        || name.ends_with("ffn_up.weight")
        || name.ends_with("ffn_down.weight")
        || name == "fc.weight"
        || name == "mtp.fc_embedding.weight"
        || name == "mtp.fc_hidden.weight";
    if is_heavy_dense {
        return cfg.format.backbone_dtype(n_cols, cfg.q5_backbone);
    }

    src_dtype
}

fn plan_tensors(
    multi: &MultiGgufFile,
    cfg: &PackConfig,
    imatrix: Option<&ImatrixStore>,
) -> Result<Vec<TensorPlan>, String> {
    let n_layers = multi
        .metadata()
        .get("qwen4exp.block_count")
        .or_else(|| multi.metadata().get("qwen4moe.block_count"))
        .or_else(|| multi.metadata().get("dflash.block_count"))
        .and_then(|v| v.as_usize())
        .unwrap_or(48);

    // Deterministic ordering: sort by (src_shard_idx, src_data_offset, name) to keep input locality!
    let mut ordered: Vec<(&String, &abyss::gguf::ShardTensorLoc)> = multi.tensors.iter().collect();
    ordered.sort_by(|a, b| {
        a.1.shard_idx
            .cmp(&b.1.shard_idx)
            .then_with(|| a.1.data_offset.cmp(&b.1.data_offset))
            .then_with(|| a.0.cmp(b.0))
    });

    let mut plans = Vec::with_capacity(ordered.len());
    for (name, loc) in ordered {
        let dims = loc.info.dims.clone();
        let n_cols = dims.first().copied().unwrap_or(0);
        let n_rows = if dims.len() <= 1 {
            1usize
        } else {
            dims[1..].iter().copied().product()
        };
        let src_dtype = loc.info.dtype;
        let dst_dtype = select_target_dtype(name, &dims, src_dtype, cfg, n_layers);
        let dst_nbytes = if dst_dtype == src_dtype {
            loc.nbytes
        } else {
            if n_cols % dst_dtype.block_elements() != 0 {
                return Err(format!(
                    "Tensor '{}' ne0={} is not divisible by {} block size {}",
                    name,
                    n_cols,
                    dst_dtype.name(),
                    dst_dtype.block_elements()
                ));
            }
            dst_dtype.row_bytes(n_cols) * n_rows
        };
        let has_imatrix = dst_dtype != src_dtype
            && dst_dtype.is_abyss_native()
            && imatrix.map(|im| im.has_tensor(name)).unwrap_or(false);

        plans.push(TensorPlan {
            name: name.clone(),
            dims,
            src_dtype,
            dst_dtype,
            src_shard_idx: loc.shard_idx,
            src_data_offset: loc.data_offset,
            src_nbytes: loc.nbytes,
            dst_nbytes,
            n_cols,
            n_rows,
            has_imatrix,
        });
    }
    Ok(plans)
}

/// Partitions tensors into output shards respecting `shard_max_bytes` and optionally isolating
/// `per_layer_token_embd.weight` into its own shard for clean NVMe-lazy mapping.
fn assign_shards(plans: &[TensorPlan], cfg: &PackConfig) -> Vec<Vec<usize>> {
    let mut shards: Vec<Vec<usize>> = Vec::new();
    let mut cur_shard: Vec<usize> = Vec::new();
    let mut cur_bytes: usize = 0;

    for (idx, p) in plans.iter().enumerate() {
        let is_ple = cfg.isolate_ple_shard && p.name == "per_layer_token_embd.weight";
        if is_ple {
            if !cur_shard.is_empty() {
                shards.push(std::mem::take(&mut cur_shard));
                cur_bytes = 0;
            }
            shards.push(vec![idx]);
            continue;
        }
        let aligned_add = align_up(p.dst_nbytes, GGUF_ALIGNMENT);
        if !cur_shard.is_empty() && cur_bytes.saturating_add(aligned_add) > cfg.shard_max_bytes {
            shards.push(std::mem::take(&mut cur_shard));
            cur_bytes = 0;
        }
        cur_shard.push(idx);
        cur_bytes = cur_bytes.saturating_add(aligned_add);
    }
    if !cur_shard.is_empty() {
        shards.push(cur_shard);
    }
    if shards.is_empty() {
        shards.push(Vec::new());
    }
    shards
}

fn format_shard_path(output: &Path, shard_idx: usize, total_shards: usize) -> PathBuf {
    if total_shards <= 1 {
        return output.to_path_buf();
    }
    let parent = output.parent().unwrap_or_else(|| Path::new(""));
    let stem = output
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");
    let base = stem.strip_suffix(".gguf").unwrap_or(stem);
    let fname = format!("{}-{:05}-of-{:05}.gguf", base, shard_idx + 1, total_shards);
    if parent.as_os_str().is_empty() {
        PathBuf::from(fname)
    } else {
        parent.join(fname)
    }
}

fn write_kv_entry(out: &mut Vec<u8>, key: &str, val: &GgufValue) {
    out.extend_from_slice(&(key.len() as u64).to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&val.gguf_type_id().to_le_bytes());
    val.write_payload(out);
}

fn build_shard_header(
    primary_meta: &std::collections::HashMap<String, GgufValue>,
    shard_idx: usize,
    total_shards: usize,
    total_tensors: usize,
    shard_tensors: &[&TensorPlan],
    format: PackFormat,
    q5_backbone: bool,
    used_imatrix: bool,
) -> (Vec<u8>, Vec<usize>) {
    let mut kvs: BTreeMap<String, GgufValue> = BTreeMap::new();
    if shard_idx == 0 {
        for (k, v) in primary_meta {
            if k == "split.no" || k == "split.count" || k == "split.tensors.count" {
                continue;
            }
            kvs.insert(k.clone(), v.clone());
        }
        // Repair upstream `convert_hf_to_gguf.py` bug that writes
        // `qwen4exp.attention.compress_ratios = [0; n_layers]` despite active QSA Lightning
        // Indexer (`idx_top_k > 0`), restoring `4` on all QSA layers while keeping DeltaNet `0`.
        let is_qwen4exp = kvs
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .map(|s| s == "qwen4exp")
            .unwrap_or(false);
        let idx_top_k = kvs
            .get("qwen4exp.attention.indexer.top_k")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        if is_qwen4exp && idx_top_k > 0 {
            let full_interval = kvs
                .get("qwen4exp.full_attention_interval")
                .and_then(|v| v.as_usize())
                .unwrap_or(4)
                .max(1);
            let is_recurrent: Vec<bool> = match kvs.get("qwen4exp.attention.head_count_kv") {
                Some(GgufValue::Array(arr)) => arr
                    .iter()
                    .map(|v| v.as_usize().unwrap_or(0) == 0)
                    .collect(),
                _ => Vec::new(),
            };
            if let Some(GgufValue::Array(arr)) = kvs.get_mut("qwen4exp.attention.compress_ratios") {
                if !arr.is_empty() && arr.iter().all(|v| v.as_usize().unwrap_or(0) == 0) {
                    let mut repaired = 0usize;
                    for (il, elem) in arr.iter_mut().enumerate() {
                        let is_qsa = if il < is_recurrent.len() {
                            !is_recurrent[il]
                        } else {
                            (il + 1) % full_interval == 0
                        };
                        if is_qsa {
                            *elem = match elem {
                                GgufValue::U32(_) => GgufValue::U32(4),
                                GgufValue::I64(_) => GgufValue::I64(4),
                                GgufValue::U64(_) => GgufValue::U64(4),
                                _ => GgufValue::I32(4),
                            };
                            repaired += 1;
                        }
                    }
                    if repaired > 0 {
                        eprintln!(
                            "[abyss-pack] repaired zeroed qwen4exp.attention.compress_ratios ({} QSA layers -> 4)",
                            repaired
                        );
                    }
                }
            }
        }

        kvs.insert(
            "abyss.quant_format".to_string(),
            GgufValue::String(format.name().to_string()),
        );
        kvs.insert(
            "abyss.q5_backbone".to_string(),
            GgufValue::Bool(q5_backbone),
        );
        kvs.insert(
            "abyss.imatrix".to_string(),
            GgufValue::Bool(used_imatrix),
        );
        kvs.insert(
            "general.alignment".to_string(),
            GgufValue::U32(GGUF_ALIGNMENT as u32),
        );
    }
    if total_shards > 1 {
        kvs.insert("split.no".to_string(), GgufValue::U16(shard_idx as u16));
        kvs.insert(
            "split.count".to_string(),
            GgufValue::U16(total_shards as u16),
        );
        kvs.insert(
            "split.tensors.count".to_string(),
            GgufValue::I32(total_tensors as i32),
        );
    }

    let mut hdr = Vec::with_capacity(64 * 1024);
    hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(shard_tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for (k, v) in &kvs {
        write_kv_entry(&mut hdr, k, v);
    }

    let mut offsets = Vec::with_capacity(shard_tensors.len());
    let mut cur_off = 0usize;
    for tp in shard_tensors {
        cur_off = align_up(cur_off, GGUF_ALIGNMENT);
        offsets.push(cur_off);
        cur_off += tp.dst_nbytes;
    }

    for (tp, &off) in shard_tensors.iter().zip(offsets.iter()) {
        hdr.extend_from_slice(&(tp.name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(tp.name.as_bytes());
        hdr.extend_from_slice(&(tp.dims.len() as u32).to_le_bytes());
        for &d in &tp.dims {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&(tp.dst_dtype as u32).to_le_bytes());
        hdr.extend_from_slice(&(off as u64).to_le_bytes());
    }

    let aligned_hdr_len = align_up(hdr.len(), GGUF_ALIGNMENT);
    hdr.resize(aligned_hdr_len, 0);
    (hdr, offsets)
}

/// Multi-threaded streaming row conversion of a single tensor directly into `writer` (bounded RAM!).
fn stream_convert_tensor<W: Write>(
    multi: &MultiGgufFile,
    tp: &TensorPlan,
    imatrix: Option<&ImatrixStore>,
    threads: usize,
    writer: &mut W,
) -> Result<(), String> {
    let src_slice = multi.shards[tp.src_shard_idx].store.as_slice();
    let raw_src = &src_slice[tp.src_data_offset..tp.src_data_offset + tp.src_nbytes];

    if tp.dst_dtype == tp.src_dtype {
        let mut pos = 0usize;
        while pos < raw_src.len() {
            let end = (pos + STREAM_CHUNK_BYTES).min(raw_src.len());
            writer
                .write_all(&raw_src[pos..end])
                .map_err(|e| format!("write error on '{}': {}", tp.name, e))?;
            pos = end;
        }
        return Ok(());
    }

    let imat_tensor = if tp.dst_dtype.is_abyss_native() {
        imatrix.and_then(|im| im.load_for_tensor(&tp.name, &tp.dims))
    } else {
        None
    };
    let imat_ref = imat_tensor.as_ref();

    let src_rb = tp.src_dtype.row_bytes(tp.n_cols);
    let dst_rb = tp.dst_dtype.row_bytes(tp.n_cols);
    let rows_per_chunk = (STREAM_CHUNK_BYTES / dst_rb.max(1)).max(1).min(tp.n_rows);
    let n_threads = threads.max(1);

    let mut dst_chunk = vec![0u8; rows_per_chunk * dst_rb];
    let mut row_start = 0usize;
    while row_start < tp.n_rows {
        let chunk_rows = (tp.n_rows - row_start).min(rows_per_chunk);
        let dst_buf = &mut dst_chunk[..chunk_rows * dst_rb];
        let src_chunk = &raw_src[row_start * src_rb..(row_start + chunk_rows) * src_rb];

        if n_threads == 1 || chunk_rows < 16 {
            let mut f32_row = vec![0.0f32; tp.n_cols];
            for r in 0..chunk_rows {
                let global_r = row_start + r;
                dequantize_row_to_f32(
                    &src_chunk[r * src_rb..(r + 1) * src_rb],
                    tp.src_dtype,
                    tp.n_cols,
                    1.0,
                    &mut f32_row,
                );
                let w_opt = imat_ref.map(|im| im.row_weights(global_r));
                quantize_row_from_f32_weighted(
                    &f32_row,
                    w_opt,
                    tp.dst_dtype,
                    &mut dst_buf[r * dst_rb..(r + 1) * dst_rb],
                )?;
            }
        } else {
            let active_threads = n_threads.min(chunk_rows);
            let rows_per_thread = (chunk_rows + active_threads - 1) / active_threads;
            let src_dtype = tp.src_dtype;
            let dst_dtype = tp.dst_dtype;
            let n_cols = tp.n_cols;

            std::thread::scope(|scope| -> Result<(), String> {
                let mut handles = Vec::with_capacity(active_threads);
                for (t_idx, dst_part) in dst_buf.chunks_mut(rows_per_thread * dst_rb).enumerate() {
                    let r0 = t_idx * rows_per_thread;
                    let r_cnt = dst_part.len() / dst_rb;
                    let src_part = &src_chunk[r0 * src_rb..(r0 + r_cnt) * src_rb];
                    let base_global_r = row_start + r0;
                    handles.push(scope.spawn(move || -> Result<(), String> {
                        let mut f32_row = vec![0.0f32; n_cols];
                        for r in 0..r_cnt {
                            dequantize_row_to_f32(
                                &src_part[r * src_rb..(r + 1) * src_rb],
                                src_dtype,
                                n_cols,
                                1.0,
                                &mut f32_row,
                            );
                            let w_opt = imat_ref.map(|im| im.row_weights(base_global_r + r));
                            quantize_row_from_f32_weighted(
                                &f32_row,
                                w_opt,
                                dst_dtype,
                                &mut dst_part[r * dst_rb..(r + 1) * dst_rb],
                            )?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| "worker thread panicked".to_string())??;
                }
                Ok(())
            })?;
        }

        writer
            .write_all(dst_buf)
            .map_err(|e| format!("write error on '{}': {}", tp.name, e))?;
        row_start += chunk_rows;
    }

    Ok(())
}

fn pack_model(cfg: &PackConfig) -> Result<Vec<PathBuf>, String> {
    let t0 = Instant::now();
    let multi = MultiGgufFile::open(&cfg.input)?;
    let imatrix = match cfg.imatrix.as_ref() {
        Some(p) => Some(ImatrixStore::open(p)?),
        None => None,
    };
    let plans = plan_tensors(&multi, cfg, imatrix.as_ref())?;
    let shard_assign = assign_shards(&plans, cfg);
    let total_shards = shard_assign.len();

    let mut by_dtype: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut total_src_bytes = 0usize;
    let mut total_dst_bytes = 0usize;
    let mut converted_tensors = 0usize;
    let mut imatrix_matched = 0usize;
    let mut gpu_resident_bytes = 0usize;
    for p in &plans {
        total_src_bytes += p.src_nbytes;
        total_dst_bytes += p.dst_nbytes;
        if p.name != "per_layer_token_embd.weight" {
            gpu_resident_bytes += p.dst_nbytes;
        }
        if p.dst_dtype != p.src_dtype {
            converted_tensors += 1;
        }
        if p.has_imatrix {
            imatrix_matched += 1;
        }
        let e = by_dtype.entry(p.dst_dtype.name()).or_insert((0, 0));
        e.0 += 1;
        e.1 += p.dst_nbytes;
    }

    eprintln!(
        "[abyss-pack] input={} ({} shards, {} tensors, {:.2} GiB) -> format={} (q5_backbone={}, {} converted, imatrix={}/{}, total={:.2} GiB, gpu_weights={:.2} GiB, shards={}, threads={})",
        cfg.input.display(),
        multi.shard_count(),
        plans.len(),
        total_src_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        cfg.format.name(),
        cfg.q5_backbone,
        converted_tensors,
        imatrix_matched,
        converted_tensors,
        total_dst_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        gpu_resident_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_shards,
        cfg.threads,
    );
    for (name, (cnt, bytes)) in &by_dtype {
        eprintln!(
            "  dtype {:14}: {:4} tensors | {:8.2} MiB ({:6.2} GiB)",
            name,
            cnt,
            *bytes as f64 / (1024.0 * 1024.0),
            *bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    let mut out_paths = Vec::with_capacity(total_shards);
    for (s_idx, t_indices) in shard_assign.iter().enumerate() {
        let p = format_shard_path(&cfg.output, s_idx, total_shards);
        let s_bytes: usize = t_indices.iter().map(|&i| plans[i].dst_nbytes).sum();
        eprintln!(
            "  shard {}/{}: {} ({} tensors, {:.2} GiB)",
            s_idx + 1,
            total_shards,
            p.display(),
            t_indices.len(),
            s_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        out_paths.push(p);
    }

    if cfg.dry_run {
        return Ok(out_paths);
    }

    if let Some(parent) = out_paths[0].parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir {}: {}", parent.display(), e))?;
        }
    }

    let zeros = [0u8; GGUF_ALIGNMENT];
    let mut written_bytes = 0usize;
    let used_imatrix = imatrix_matched > 0;
    for (s_idx, t_indices) in shard_assign.iter().enumerate() {
        let shard_plans: Vec<&TensorPlan> = t_indices.iter().map(|&i| &plans[i]).collect();
        let (hdr, offsets) = build_shard_header(
            multi.metadata(),
            s_idx,
            total_shards,
            plans.len(),
            &shard_plans,
            cfg.format,
            cfg.q5_backbone,
            used_imatrix,
        );
        let out_path = &out_paths[s_idx];
        let file = File::create(out_path)
            .map_err(|e| format!("failed to create {}: {}", out_path.display(), e))?;
        let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);
        writer
            .write_all(&hdr)
            .map_err(|e| format!("header write failed: {}", e))?;

        let mut data_pos = 0usize;
        for (tp, &target_off) in shard_plans.iter().zip(offsets.iter()) {
            if target_off > data_pos {
                let pad = target_off - data_pos;
                writer
                    .write_all(&zeros[..pad])
                    .map_err(|e| format!("padding write failed: {}", e))?;
                data_pos = target_off;
            }
            stream_convert_tensor(&multi, tp, imatrix.as_ref(), cfg.threads, &mut writer)?;
            data_pos += tp.dst_nbytes;
            written_bytes += tp.dst_nbytes;
        }
        writer
            .flush()
            .map_err(|e| format!("flush failed on {}: {}", out_path.display(), e))?;
        eprintln!(
            "[abyss-pack] wrote shard {}/{}: {} ({:.2} GiB total, {:.1}s elapsed)",
            s_idx + 1,
            total_shards,
            out_path.display(),
            written_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );
    }

    eprintln!(
        "[abyss-pack] DONE in {:.2}s ({:.2} GiB/s)",
        t0.elapsed().as_secs_f64(),
        (written_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / t0.elapsed().as_secs_f64().max(1e-6),
    );
    Ok(out_paths)
}

// ============================================================================
// Direct Zero-MoE-Loss Official Safetensors -> Inkling-Native-Q5 / Q8 Packer
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InklingNativeMode {
    /// `Inkling-Native-Q5` (~16.94 GB, 0% MoE loss):
    /// L0..19 NVFP4(106) verbatim, L20..23 MXFP8(107) verbatim,
    /// attn & LM-head -> ABYSS_Q5_128Z6(105), embed -> Q8_0,
    /// controllers/routers/sinks/conv_proj -> lossless BF16, norms/sconv/clips/rel-bias/queries -> F32.
    NativeQ5,
    /// `Inkling-Native-Q5-HQ` (~17.28 GB, 0% MoE loss, near-Q8 PPL):
    /// Same verbatim NVFP4(106) + MXFP8(107) MoE; `output.weight` + `attn_k/v/output` -> `Q8_0`,
    /// `attn_q`/`attn_gate`/`attn_rel` -> `ABYSS_Q5_128Z6(105)`, embed -> `Q8_0`.
    NativeQ5Hq,
    /// `Inkling-Native-Q8` (~17.41 GB, 0% MoE loss):
    /// Same verbatim NVFP4(106) + MXFP8(107) MoE, attn & LM-head & embed -> Q8_0,
    /// controllers/routers/sinks/conv_proj -> lossless BF16, norms/sconv/clips/rel-bias/queries -> F32.
    NativeQ8,
}

impl InklingNativeMode {
    fn format_tag(self) -> &'static str {
        match self {
            Self::NativeQ5 => "INKLING_NATIVE_Q5",
            Self::NativeQ5Hq => "INKLING_NATIVE_Q5_HQ",
            Self::NativeQ8 => "INKLING_NATIVE_Q8",
        }
    }

    fn attn_qgr_dtype(self) -> GgmlType {
        match self {
            Self::NativeQ5 | Self::NativeQ5Hq => GgmlType::AbyssQ5_128Z6,
            Self::NativeQ8 => GgmlType::Q8_0,
        }
    }

    fn attn_kvo_lm_dtype(self) -> GgmlType {
        match self {
            Self::NativeQ5 => GgmlType::AbyssQ5_128Z6,
            Self::NativeQ5Hq | Self::NativeQ8 => GgmlType::Q8_0,
        }
    }
}

#[derive(Debug, Clone)]
struct InklingPackConfig {
    input: PathBuf,
    output: PathBuf,
    mode: InklingNativeMode,
    threads: usize,
    dry_run: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StDtype {
    F32,
    BF16,
    F16,
    U8,
    F8E4M3,
    I64,
}

impl StDtype {
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "U8" => Ok(Self::U8),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "I64" => Ok(Self::I64),
            other => Err(format!("Unsupported safetensors dtype '{}'", other)),
        }
    }

    fn elem_bytes(self) -> usize {
        match self {
            Self::I64 => 8,
            Self::F32 => 4,
            Self::BF16 | Self::F16 => 2,
            Self::U8 | Self::F8E4M3 => 1,
        }
    }

    fn as_ggml_float(self) -> Result<GgmlType, String> {
        match self {
            Self::F32 => Ok(GgmlType::F32),
            Self::BF16 => Ok(GgmlType::BF16),
            Self::F16 => Ok(GgmlType::F16),
            other => Err(format!("Expected float safetensors dtype, got {:?}", other)),
        }
    }
}

#[derive(Debug, Clone)]
struct StTensorEntry {
    dtype: StDtype,
    shape: Vec<usize>,
    data_start: usize,
    data_end: usize,
}

#[cfg(unix)]
fn madvise_dontneed_range(store: &BackingStore, offset: usize, len: usize) {
    const MADV_DONTNEED: i32 = 4;
    const PAGE: usize = 4096;
    let BackingStore::Mmap {
        ptr,
        len: total_len,
        ..
    } = *store
    else {
        return;
    };
    let end = offset.saturating_add(len).min(total_len);
    let page_start = align_up(offset, PAGE);
    let page_end = end & !(PAGE - 1);
    if page_end <= page_start {
        return;
    }
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    unsafe {
        let _ = madvise(
            ptr.add(page_start) as *mut std::ffi::c_void,
            page_end - page_start,
            MADV_DONTNEED,
        );
    }
}

#[cfg(not(unix))]
fn madvise_dontneed_range(_store: &BackingStore, _offset: usize, _len: usize) {}

fn madvise_dontneed_all(store: &BackingStore) {
    madvise_dontneed_range(store, 0, store.byte_len());
}

fn parse_safetensors_header_bytes(
    header_bytes: &[u8],
    data_base: usize,
    file_len: usize,
) -> Result<HashMap<String, StTensorEntry>, String> {
    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|e| format!("Invalid UTF-8 in safetensors header: {}", e))?;
    let root = parse_json(header_str)
        .map_err(|e| format!("Invalid JSON in safetensors header: {}", e))?;
    let entries = root
        .as_object()
        .ok_or_else(|| "Safetensors header must be a JSON object".to_string())?;

    let mut tensors = HashMap::with_capacity(entries.len());
    for (name, val) in entries {
        if name == "__metadata__" {
            continue;
        }
        let dtype_s = val
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("Tensor '{}' missing dtype", name))?;
        let dtype = StDtype::from_str(dtype_s)?;
        let shape_arr = val
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("Tensor '{}' missing shape", name))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(
                d.as_usize()
                    .ok_or_else(|| format!("Tensor '{}' invalid shape dim", name))?,
            );
        }
        let offs = val
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("Tensor '{}' missing data_offsets", name))?;
        if offs.len() != 2 {
            return Err(format!("Tensor '{}' invalid data_offsets", name));
        }
        let rel_start = offs[0]
            .as_usize()
            .ok_or_else(|| format!("Tensor '{}' invalid start offset", name))?;
        let rel_end = offs[1]
            .as_usize()
            .ok_or_else(|| format!("Tensor '{}' invalid end offset", name))?;
        let data_start = data_base + rel_start;
        let data_end = data_base + rel_end;
        if data_end < data_start || data_end > file_len {
            return Err(format!(
                "Tensor '{}' offsets [{}..{}) out of bounds ({})",
                name, data_start, data_end, file_len
            ));
        }
        let n_elems: usize = shape.iter().copied().product();
        if data_end - data_start != n_elems * dtype.elem_bytes() {
            return Err(format!(
                "Tensor '{}' byte size {} != shape {:?} * {}",
                name,
                data_end - data_start,
                shape,
                dtype.elem_bytes()
            ));
        }
        tensors.insert(
            name.clone(),
            StTensorEntry {
                dtype,
                shape,
                data_start,
                data_end,
            },
        );
    }
    Ok(tensors)
}

/// Reads ONLY the JSON header of a safetensors shard without mmap'ing its multi-GiB payload.
fn read_safetensors_header_only(path: &Path) -> Result<HashMap<String, StTensorEntry>, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("Failed to open safetensors shard {}: {}", path.display(), e))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Failed to stat {}: {}", path.display(), e))?
        .len() as usize;
    if file_len < 8 {
        return Err(format!("Truncated safetensors file {}", path.display()));
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("Failed reading header length from {}: {}", path.display(), e))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let data_base = 8usize
        .checked_add(header_len)
        .ok_or_else(|| "Safetensors header length overflow".to_string())?;
    if data_base > file_len {
        return Err(format!(
            "Safetensors header ({} B) exceeds file size ({} B) in {}",
            header_len,
            file_len,
            path.display()
        ));
    }
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|e| format!("Failed reading header from {}: {}", path.display(), e))?;
    parse_safetensors_header_bytes(&header_bytes, data_base, file_len)
}

/// Pure-stdlib zero-copy mmap safetensors reader (`8B u64 hdr_len + JSON + aligned tensor data`).
struct SafetensorsFile {
    store: BackingStore,
    tensors: HashMap<String, StTensorEntry>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> Result<Self, String> {
        let store = BackingStore::from_file(path)
            .map_err(|e| format!("Failed to mmap {}: {}", path.display(), e))?;
        let buf = store.as_slice();
        if buf.len() < 8 {
            return Err(format!("Truncated safetensors file {}", path.display()));
        }
        let header_len = u64::from_le_bytes(buf[0..8].try_into().unwrap()) as usize;
        let data_base = 8usize
            .checked_add(header_len)
            .ok_or_else(|| "Safetensors header length overflow".to_string())?;
        if data_base > buf.len() {
            return Err(format!(
                "Safetensors header ({} B) exceeds file size ({} B)",
                header_len,
                buf.len()
            ));
        }
        let tensors = parse_safetensors_header_bytes(&buf[8..data_base], data_base, buf.len())?;
        Ok(Self { store, tensors })
    }

    fn get(&self, name: &str) -> Result<(&StTensorEntry, &[u8]), String> {
        let e = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{}' in safetensors", name))?;
        Ok((e, &self.store.as_slice()[e.data_start..e.data_end]))
    }

    fn get_any<'a>(&self, candidates: &[&'a str]) -> Result<(&'a str, &StTensorEntry, &[u8]), String> {
        for &c in candidates {
            if let Some(e) = self.tensors.get(c) {
                return Ok((c, e, &self.store.as_slice()[e.data_start..e.data_end]));
            }
        }
        Err(format!(
            "Missing tensor in safetensors; tried: {}",
            candidates.join(", ")
        ))
    }
}

#[derive(Debug, Clone)]
struct MultiStTensorMeta {
    shard_idx: usize,
    entry: StTensorEntry,
}

/// Multi-shard HuggingFace safetensors directory reader (`model.safetensors.index.json` or
/// single-file fallback). Reads only small JSON headers upfront, lazily mmaps shards on demand
/// into a bounded LRU cache, and drops pages via `madvise(MADV_DONTNEED)` after draining tensors
/// and evicting shards so 100+ GiB checkpoints stay well under ~1 GiB RSS.
struct MultiSafetensorsDir {
    shard_paths: Vec<PathBuf>,
    tensors: HashMap<String, MultiStTensorMeta>,
    open_shards: Vec<(usize, BackingStore)>,
    max_open_shards: usize,
}

impl MultiSafetensorsDir {
    fn open(input: &Path) -> Result<Self, String> {
        let (dir, index_path) = if input.is_file()
            && input
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.ends_with(".index.json"))
                .unwrap_or(false)
        {
            let parent = input
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            (parent, input.to_path_buf())
        } else {
            (input, input.join("model.safetensors.index.json"))
        };
        if index_path.is_file() {
            let raw = fs::read_to_string(&index_path)
                .map_err(|e| format!("Failed to read {}: {}", index_path.display(), e))?;
            let root = parse_json(&raw)
                .map_err(|e| format!("Failed to parse {}: {}", index_path.display(), e))?;
            let weight_map = root
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| format!("{} missing 'weight_map' object", index_path.display()))?;

            // Collect unique shard filenames deterministically.
            let mut shard_names: Vec<String> = Vec::new();
            let mut name_to_idx: HashMap<String, usize> = HashMap::new();
            let mut expected_shards: Vec<(String, usize)> = Vec::with_capacity(weight_map.len());
            for (tensor_name, shard_val) in weight_map {
                let shard_fname = shard_val.as_str().ok_or_else(|| {
                    format!(
                        "Non-string shard filename for '{}' in {}",
                        tensor_name,
                        index_path.display()
                    )
                })?;
                let idx = if let Some(&existing) = name_to_idx.get(shard_fname) {
                    existing
                } else {
                    let next = shard_names.len();
                    shard_names.push(shard_fname.to_string());
                    name_to_idx.insert(shard_fname.to_string(), next);
                    next
                };
                expected_shards.push((tensor_name.clone(), idx));
            }
            // Re-sort shard_names lexicographically so shard indices follow shard numbering.
            let mut sorted_names = shard_names.clone();
            sorted_names.sort();
            let mut sorted_map: HashMap<String, usize> = HashMap::with_capacity(sorted_names.len());
            for (new_idx, fname) in sorted_names.iter().enumerate() {
                sorted_map.insert(fname.clone(), new_idx);
            }
            let shard_paths: Vec<PathBuf> = sorted_names.iter().map(|f| dir.join(f)).collect();

            // Read ONLY JSON headers from each shard (0 multi-GiB mmaps at open time!).
            let mut per_shard_headers: Vec<HashMap<String, StTensorEntry>> =
                Vec::with_capacity(shard_paths.len());
            for p in &shard_paths {
                per_shard_headers.push(read_safetensors_header_only(p)?);
            }

            let mut tensors = HashMap::with_capacity(expected_shards.len());
            for (tensor_name, old_idx) in expected_shards {
                let new_idx = sorted_map[&shard_names[old_idx]];
                let entry = per_shard_headers[new_idx]
                    .remove(&tensor_name)
                    .ok_or_else(|| {
                        format!(
                            "Tensor '{}' listed in {} not found in shard '{}'",
                            tensor_name,
                            index_path.display(),
                            sorted_names[new_idx]
                        )
                    })?;
                tensors.insert(
                    tensor_name,
                    MultiStTensorMeta {
                        shard_idx: new_idx,
                        entry,
                    },
                );
            }

            Ok(Self {
                shard_paths,
                tensors,
                open_shards: Vec::new(),
                max_open_shards: 4,
            })
        } else {
            let single = if dir.is_file() {
                dir.to_path_buf()
            } else {
                let p1 = dir.join("model.safetensors");
                if p1.is_file() {
                    p1
                } else {
                    let p2 = dir.join("model-00001-of-00001.safetensors");
                    if p2.is_file() {
                        p2
                    } else {
                        return Err(format!(
                            "No model.safetensors.index.json, model.safetensors, or model-00001-of-00001.safetensors found in {}",
                            dir.display()
                        ));
                    }
                }
            };
            let hdr = read_safetensors_header_only(&single)?;
            let mut tensors = HashMap::with_capacity(hdr.len());
            for (name, entry) in hdr {
                tensors.insert(name, MultiStTensorMeta { shard_idx: 0, entry });
            }
            Ok(Self {
                shard_paths: vec![single],
                tensors,
                open_shards: Vec::new(),
                max_open_shards: 4,
            })
        }
    }

    fn shard_count(&self) -> usize {
        self.shard_paths.len()
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn meta(&self, name: &str) -> Result<&MultiStTensorMeta, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{}' in safetensors directory", name))
    }

    fn ensure_shard_loaded(&mut self, shard_idx: usize) -> Result<&BackingStore, String> {
        if let Some(pos) = self.open_shards.iter().position(|(idx, _)| *idx == shard_idx) {
            let last = self.open_shards.len() - 1;
            if pos != last {
                let entry = self.open_shards.remove(pos);
                self.open_shards.push(entry);
            }
            return Ok(&self.open_shards.last().unwrap().1);
        }
        if self.open_shards.len() >= self.max_open_shards {
            let (_, evicted) = self.open_shards.remove(0);
            madvise_dontneed_all(&evicted);
            drop(evicted);
        }
        let path = &self.shard_paths[shard_idx];
        let store = BackingStore::from_file(path)
            .map_err(|e| format!("Failed to mmap shard {}: {}", path.display(), e))?;
        self.open_shards.push((shard_idx, store));
        Ok(&self.open_shards.last().unwrap().1)
    }

    /// Executes `f(entry, raw_bytes, store)` on the lazily mmap'd tensor bytes.
    /// If `evict_after` is true, issues `madvise(MADV_DONTNEED)` on the tensor's page range immediately after `f`.
    fn with_tensor_bytes<T, F>(
        &mut self,
        name: &str,
        evict_after: bool,
        f: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&StTensorEntry, &[u8], &BackingStore) -> Result<T, String>,
    {
        let meta = self.meta(name)?.clone();
        let store = self.ensure_shard_loaded(meta.shard_idx)?;
        let raw = &store.as_slice()[meta.entry.data_start..meta.entry.data_end];
        let res = f(&meta.entry, raw, store);
        if evict_after {
            madvise_dontneed_range(
                store,
                meta.entry.data_start,
                meta.entry.data_end - meta.entry.data_start,
            );
        }
        res
    }

    fn read_i64_vec(&mut self, name: &str) -> Result<Vec<i64>, String> {
        self.with_tensor_bytes(name, true, |e, raw, _| {
            if e.dtype != StDtype::I64 {
                return Err(format!(
                    "Expected I64 tensor for '{}', got {:?}",
                    name, e.dtype
                ));
            }
            let n: usize = e.shape.iter().copied().product();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let v = i64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
                out.push(v);
            }
            Ok(out)
        })
    }

    fn evict_all_shards(&mut self) {
        for (_, store) in self.open_shards.drain(..) {
            madvise_dontneed_all(&store);
        }
    }
}

impl Drop for MultiSafetensorsDir {
    fn drop(&mut self) {
        self.evict_all_shards();
    }
}

#[derive(Debug, Clone)]
enum InklingTensorOp {
    /// Raw byte copy (e.g. F32 queries/biases or BF16 controllers/routers/sinks).
    CopyVerbatim { src_name: String },
    /// Elementwise cast BF16/F16/F32 -> F32 (e.g. norms, clips, squeezed SWA sconv).
    CastToF32 { src_name: String },
    /// 2D transpose `[rows, cols]` -> `[cols, rows]` + cast to F32 (`rel_logits_proj.proj`).
    TransposeCastF32 {
        src_name: String,
        rows: usize,
        cols: usize,
    },
    /// Flip along axis 0 + transpose `[k_len, channels]` -> `[channels, k_len]` + cast to F32 (`static_w`).
    Flip0TransposeCastF32 {
        src_name: String,
        k_len: usize,
        channels: usize,
    },
    /// Stack `[q[2*i], kv[2*i], kv[2*i+1], q[2*i+1]]` -> F32 `[4, embd]` (GGUF `[embd, 4]`).
    StackLoopMsgQuery {
        q_name: String,
        kv_name: String,
        core_i: usize,
        embd: usize,
    },
    /// Multi-threaded streaming float row quantization (BF16/F16/F32 -> `ABYSS_Q5_128Z6` or `Q8_0`).
    QuantizeFloatRows {
        src_name: String,
        n_cols: usize,
        n_rows: usize,
    },
    /// Bit-exact zero-re-quant `NVFP4 (106)` packing from safetensors `U8` nibbles + `F8_E4M3` scales.
    PackNvFp4Verbatim {
        w_name: String,
        scale_name: String,
        experts: usize,
        rows: usize,
        cols: usize,
        deinterleave_w13: bool,
    },
    /// Exact per-expert `F32[experts]` outer scale = `amax[e] / outer_scale_denominator[0]`.
    ComputeNvFp4OuterScale {
        amax_name: String,
        denom_name: String,
        experts: usize,
    },
    /// Bit-exact zero-re-quant `MXFP8 (107)` packing from safetensors `F8_E4M3` weights + `U8` UE8M0 scales.
    PackMxFp8Verbatim {
        w_name: String,
        scale_name: String,
        experts: usize,
        rows: usize,
        cols: usize,
        deinterleave_w13: bool,
    },
}

#[derive(Debug, Clone)]
struct InklingTensorEmit {
    gguf_name: String,
    gguf_dims: Vec<usize>,
    dst_dtype: GgmlType,
    dst_nbytes: usize,
    op: InklingTensorOp,
}

fn st_elem_to_f32(raw: &[u8], dtype: StDtype, idx: usize) -> f32 {
    match dtype {
        StDtype::F32 => f32::from_le_bytes(raw[idx * 4..idx * 4 + 4].try_into().unwrap()),
        StDtype::BF16 => bf16_to_f32(u16::from_le_bytes(raw[idx * 2..idx * 2 + 2].try_into().unwrap())),
        StDtype::F16 => fp16_to_f32(u16::from_le_bytes(raw[idx * 2..idx * 2 + 2].try_into().unwrap())),
        _ => unreachable!("non-float StDtype in st_elem_to_f32"),
    }
}

fn resolve_inkling_input_paths(input: &Path) -> Result<(PathBuf, PathBuf), String> {
    if input.is_dir() {
        let st = input.join("model-00001-of-00001.safetensors");
        let st = if st.is_file() {
            st
        } else {
            input.join("model.safetensors")
        };
        if !st.is_file() {
            return Err(format!(
                "No model-00001-of-00001.safetensors or model.safetensors found in {}",
                input.display()
            ));
        }
        Ok((input.to_path_buf(), st))
    } else if input.is_file() {
        let dir = input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        Ok((dir, input.to_path_buf()))
    } else {
        Err(format!("Input path does not exist: {}", input.display()))
    }
}

struct InklingParsedConfig {
    arch: String,
    hidden_size: usize,
    n_layers: usize,
    n_head: usize,
    n_head_kv: usize,
    swa_n_head: usize,
    swa_n_head_kv: usize,
    head_dim: usize,
    swa_head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    swa_window: usize,
    is_swa: Vec<bool>,
    sconv_kernel: usize,
    n_experts: usize,
    moe_ff: usize,
    vocab_padded: usize,
    is_looped: bool,
    loop_start: usize,
    loop_end: usize,
    loop_gate_rank: usize,
}

fn parse_inkling_config_and_metadata(
    dir: &Path,
    mode: InklingNativeMode,
) -> Result<(InklingParsedConfig, BTreeMap<String, GgufValue>), String> {
    let cfg_path = dir.join("config.json");
    let cfg_str = fs::read_to_string(&cfg_path)
        .map_err(|e| format!("Failed to read {}: {}", cfg_path.display(), e))?;
    let root = parse_json(&cfg_str)
        .map_err(|e| format!("Failed to parse {}: {}", cfg_path.display(), e))?;
    let tc = root.get("text_config").unwrap_or(&root);

    let req_u = |obj: &JsonValue, key: &str| -> Result<usize, String> {
        obj.get(key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| format!("config.json missing integer '{}'", key))
    };
    let req_f = |obj: &JsonValue, key: &str| -> Result<f32, String> {
        obj.get(key)
            .and_then(|v| v.as_f32())
            .ok_or_else(|| format!("config.json missing float '{}'", key))
    };

    let hidden_size = req_u(tc, "hidden_size")?;
    let n_layers = req_u(tc, "num_hidden_layers")?;
    let context_length = tc
        .get("model_max_length")
        .or_else(|| tc.get("max_position_embeddings"))
        .and_then(|v| v.as_usize())
        .unwrap_or(1_048_576);
    let n_head = req_u(tc, "num_attention_heads")?;
    let n_head_kv = req_u(tc, "num_key_value_heads")?;
    let swa_n_head = tc
        .get("swa_num_attention_heads")
        .and_then(|v| v.as_usize())
        .unwrap_or(n_head);
    let swa_n_head_kv = tc
        .get("swa_num_key_value_heads")
        .and_then(|v| v.as_usize())
        .unwrap_or(n_head_kv);
    let head_dim = req_u(tc, "head_dim")?;
    let swa_head_dim = tc
        .get("swa_head_dim")
        .and_then(|v| v.as_usize())
        .unwrap_or(head_dim);
    let d_rel = req_u(tc, "d_rel")?;
    let rel_extent = req_u(tc, "rel_extent")?;
    let swa_window = req_u(tc, "sliding_window_size")?;
    let sconv_kernel = tc
        .get("sconv_kernel_size")
        .or_else(|| tc.get("conv_kernel_size"))
        .and_then(|v| v.as_usize())
        .ok_or_else(|| "config.json missing sconv_kernel_size".to_string())?;
    let n_experts = req_u(tc, "n_routed_experts")?;
    let n_experts_used = req_u(tc, "num_experts_per_tok")?;
    let moe_ff = tc
        .get("moe_intermediate_size")
        .or_else(|| tc.get("intermediate_size"))
        .and_then(|v| v.as_usize())
        .ok_or_else(|| "config.json missing intermediate_size".to_string())?;
    let vocab_padded = req_u(tc, "vocab_size")?;
    let vocab_unpadded = tc
        .get("unpadded_vocab_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(vocab_padded);
    let rms_norm_eps = req_f(tc, "rms_norm_eps")?;
    let qk_clip = req_f(tc, "qk_l2_clip_threshold")?;
    let rel_clip = req_f(tc, "rel_l2_clip_threshold")?;
    let log_scale_floor = req_u(tc, "log_scaling_n_floor")?;
    let log_scale_alpha = req_f(tc, "log_scaling_alpha")?;
    let attn_res_block_size = req_u(tc, "n_layers_per_attn_res_block")?;
    let route_scale = req_f(tc, "route_scale")?;
    let situ_beta = req_f(tc, "mlp_gate_softcap")?;
    let situ_linear_beta = req_f(tc, "mlp_up_softcap")?;
    let final_logit_softcap = tc
        .get("final_logit_softcapping")
        .and_then(|v| v.as_f32())
        .unwrap_or(0.0);
    let eos_token_id = root
        .get("eos_token_id")
        .or_else(|| tc.get("eos_token_id"))
        .and_then(|v| v.as_u64())
        .unwrap_or(200_006) as u32;

    let is_swa: Vec<bool> = if let Some(lt) = tc.get("layer_types").and_then(|v| v.as_array()) {
        lt.iter()
            .map(|v| v.as_str() == Some("hybrid_sliding"))
            .collect()
    } else if let Some(locals) = tc.get("local_layer_ids").and_then(|v| v.as_array()) {
        let local_set: std::collections::HashSet<usize> =
            locals.iter().filter_map(|v| v.as_usize()).collect();
        (0..n_layers).map(|i| local_set.contains(&i)).collect()
    } else {
        return Err("config.json missing layer_types / local_layer_ids".to_string());
    };
    if is_swa.len() != n_layers {
        return Err(format!(
            "config.json SWA schedule len {} != n_layers {}",
            is_swa.len(),
            n_layers
        ));
    }

    let (is_looped, loop_start, loop_end, num_passes, loop_gate_rank, loop_varying) =
        if let Some(lc) = tc.get("loop_config") {
            (
                true,
                req_u(lc, "core_start")?,
                req_u(lc, "core_end")?,
                req_u(lc, "num_passes")?,
                req_u(lc, "gate_rank")?,
                lc.get("is_varloop").and_then(|v| v.as_bool()).unwrap_or(false),
            )
        } else {
            (false, 0, 0, 1, 0, false)
        };
    let arch = if is_looped {
        "inkling2_loop".to_string()
    } else {
        "inkling2".to_string()
    };

    let mut kvs: BTreeMap<String, GgufValue> = BTreeMap::new();
    kvs.insert("general.architecture".into(), GgufValue::String(arch.clone()));
    kvs.insert("general.type".into(), GgufValue::String("model".into()));
    kvs.insert(
        "general.name".into(),
        GgufValue::String("Inkling-2-Mini".into()),
    );
    kvs.insert(
        "general.alignment".into(),
        GgufValue::U32(GGUF_ALIGNMENT as u32),
    );
    kvs.insert(
        "abyss.quant_format".into(),
        GgufValue::String(mode.format_tag().into()),
    );

    let put = |kvs: &mut BTreeMap<String, GgufValue>, suffix: &str, val: GgufValue| {
        kvs.insert(format!("{}.{}", arch, suffix), val);
    };
    put(&mut kvs, "block_count", GgufValue::U32(n_layers as u32));
    put(
        &mut kvs,
        "context_length",
        GgufValue::U32(context_length as u32),
    );
    put(
        &mut kvs,
        "embedding_length",
        GgufValue::U32(hidden_size as u32),
    );
    put(&mut kvs, "feed_forward_length", GgufValue::U32(moe_ff as u32));
    put(
        &mut kvs,
        "attention.head_count",
        GgufValue::Array(
            is_swa
                .iter()
                .map(|&s| GgufValue::U32((if s { swa_n_head } else { n_head }) as u32))
                .collect(),
        ),
    );
    put(
        &mut kvs,
        "attention.head_count_kv",
        GgufValue::Array(
            is_swa
                .iter()
                .map(|&s| GgufValue::U32((if s { swa_n_head_kv } else { n_head_kv }) as u32))
                .collect(),
        ),
    );
    put(
        &mut kvs,
        "attention.layer_norm_rms_epsilon",
        GgufValue::F32(rms_norm_eps),
    );
    put(&mut kvs, "attention.key_length", GgufValue::U32(head_dim as u32));
    put(
        &mut kvs,
        "attention.value_length",
        GgufValue::U32(head_dim as u32),
    );
    put(
        &mut kvs,
        "attention.key_length_swa",
        GgufValue::U32(swa_head_dim as u32),
    );
    put(
        &mut kvs,
        "attention.value_length_swa",
        GgufValue::U32(swa_head_dim as u32),
    );
    put(&mut kvs, "rope.dimension_count", GgufValue::U32(0));
    put(
        &mut kvs,
        "attention.sliding_window",
        GgufValue::U32(swa_window as u32),
    );
    put(
        &mut kvs,
        "attention.sliding_window_pattern",
        GgufValue::Array(is_swa.iter().map(|&b| GgufValue::Bool(b)).collect()),
    );
    put(
        &mut kvs,
        "shortconv.l_cache",
        GgufValue::U32(sconv_kernel as u32),
    );
    put(&mut kvs, "expert_count", GgufValue::U32(n_experts as u32));
    put(
        &mut kvs,
        "expert_used_count",
        GgufValue::U32(n_experts_used as u32),
    );
    put(
        &mut kvs,
        "expert_feed_forward_length",
        GgufValue::U32(moe_ff as u32),
    );
    put(&mut kvs, "expert_weights_scale", GgufValue::F32(route_scale));
    put(&mut kvs, "activation.situ_beta", GgufValue::F32(situ_beta));
    put(
        &mut kvs,
        "activation.situ_linear_beta",
        GgufValue::F32(situ_linear_beta),
    );
    put(
        &mut kvs,
        "attn_res.block_size",
        GgufValue::U32(attn_res_block_size as u32),
    );
    put(
        &mut kvs,
        "final_logit_softcapping",
        GgufValue::F32(final_logit_softcap),
    );
    put(
        &mut kvs,
        "attention.relative_length",
        GgufValue::U32(d_rel as u32),
    );
    put(
        &mut kvs,
        "attention.relative_extent",
        GgufValue::U32(rel_extent as u32),
    );
    put(&mut kvs, "attention.qk_clip", GgufValue::F32(qk_clip));
    put(
        &mut kvs,
        "attention.relative_clip",
        GgufValue::F32(rel_clip),
    );
    put(
        &mut kvs,
        "attention.log_scale_floor",
        GgufValue::U32(log_scale_floor as u32),
    );
    put(
        &mut kvs,
        "attention.log_scale_alpha",
        GgufValue::F32(log_scale_alpha),
    );
    put(&mut kvs, "vocab_size", GgufValue::U32(vocab_padded as u32));
    put(
        &mut kvs,
        "vocab_size_unpadded",
        GgufValue::U32(vocab_unpadded as u32),
    );
    if is_looped {
        put(&mut kvs, "loop.start", GgufValue::U32(loop_start as u32));
        put(&mut kvs, "loop.end", GgufValue::U32(loop_end as u32));
        put(&mut kvs, "loop.count", GgufValue::U32(num_passes as u32));
        put(
            &mut kvs,
            "loop.gate_rank",
            GgufValue::U32(loop_gate_rank as u32),
        );
        put(&mut kvs, "loop.varying", GgufValue::Bool(loop_varying));
    }

    // Load tokenizer.json -> GGUF `tokenizer.ggml.*` metadata (matching llama.cpp verbatim!)
    let tok_path = dir.join("tokenizer.json");
    if tok_path.is_file() {
        let tok_raw = fs::read_to_string(&tok_path)
            .map_err(|e| format!("Failed to read {}: {}", tok_path.display(), e))?;
        let tok_doc = parse_json(&tok_raw)
            .map_err(|e| format!("Failed to parse {}: {}", tok_path.display(), e))?;
        let model = tok_doc
            .get("model")
            .ok_or_else(|| "tokenizer.json missing 'model'".to_string())?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "tokenizer.json missing 'model.vocab'".to_string())?;
        let added = tok_doc
            .get("added_tokens")
            .and_then(|v| v.as_array())
            .unwrap_or(&[]);

        let mut tokens = vec![String::new(); vocab_unpadded];
        let mut types = vec![1i32; vocab_unpadded];
        for (tok, id_val) in vocab_obj {
            if let Some(id) = id_val.as_usize() {
                if id < vocab_unpadded {
                    tokens[id] = tok.clone();
                    types[id] = 1;
                }
            }
        }
        for item in added {
            let Some(id) = item.get("id").and_then(|v| v.as_usize()) else {
                continue;
            };
            let Some(content) = item.get("content").and_then(|v| v.as_str()) else {
                continue;
            };
            if id < vocab_unpadded {
                tokens[id] = content.to_string();
                let is_sp = item.get("special").and_then(|v| v.as_bool()).unwrap_or(true);
                types[id] = if is_sp { 3 } else { 4 };
            }
        }

        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_array())
            .unwrap_or(&[]);
        let mut merges = Vec::with_capacity(merges_arr.len());
        for entry in merges_arr {
            match entry {
                JsonValue::String(s) => merges.push(GgufValue::String(s.clone())),
                JsonValue::Array(pair) if pair.len() == 2 => {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        merges.push(GgufValue::String(format!("{} {}", a, b)));
                    }
                }
                _ => {}
            }
        }

        kvs.insert(
            "tokenizer.ggml.model".into(),
            GgufValue::String("gpt2".into()),
        );
        kvs.insert(
            "tokenizer.ggml.pre".into(),
            GgufValue::String("inkling2".into()),
        );
        kvs.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
        );
        kvs.insert(
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
        );
        if !merges.is_empty() {
            kvs.insert("tokenizer.ggml.merges".into(), GgufValue::Array(merges));
        }
        kvs.insert(
            "tokenizer.ggml.eos_token_id".into(),
            GgufValue::U32(eos_token_id),
        );
        kvs.insert(
            "tokenizer.ggml.eot_token_id".into(),
            GgufValue::U32(eos_token_id),
        );
        kvs.insert("tokenizer.ggml.padding_token_id".into(), GgufValue::U32(199_999));
        kvs.insert("tokenizer.ggml.mask_token_id".into(), GgufValue::U32(200_056));
        kvs.insert("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(false));
        kvs.insert("tokenizer.ggml.add_eos_token".into(), GgufValue::Bool(false));
        kvs.insert("tokenizer.ggml.clean_spaces".into(), GgufValue::Bool(false));
    }

    let tpl_path = dir.join("chat_template.jinja");
    if tpl_path.is_file() {
        if let Ok(tpl) = fs::read_to_string(&tpl_path) {
            kvs.insert("tokenizer.chat_template".into(), GgufValue::String(tpl));
        }
    }

    let gen_path = dir.join("generation_config.json");
    if gen_path.is_file() {
        if let Ok(gen_raw) = fs::read_to_string(&gen_path) {
            if let Ok(gen_doc) = parse_json(&gen_raw) {
                if let Some(temp) = gen_doc.get("temperature").and_then(|v| v.as_f32()) {
                    kvs.insert("general.sampling.temp".into(), GgufValue::F32(temp));
                }
            }
        }
    }

    Ok((
        InklingParsedConfig {
            arch,
            hidden_size,
            n_layers,
            n_head,
            n_head_kv,
            swa_n_head,
            swa_n_head_kv,
            head_dim,
            swa_head_dim,
            d_rel,
            rel_extent,
            swa_window,
            is_swa,
            sconv_kernel,
            n_experts,
            moe_ff,
            vocab_padded,
            is_looped,
            loop_start,
            loop_end,
            loop_gate_rank,
        },
        kvs,
    ))
}

fn plan_inkling_safetensors(
    st: &SafetensorsFile,
    cfg: &InklingParsedConfig,
    mode: InklingNativeMode,
) -> Result<Vec<InklingTensorEmit>, String> {
    let embd = cfg.hidden_size;
    let n_conv = cfg.sconv_kernel;
    let n_rel = cfg.d_rel;
    let n_exp = cfg.n_experts;
    let moe_ff = cfg.moe_ff;
    let attn_qgr_dt = mode.attn_qgr_dtype();
    let attn_kvo_lm_dt = mode.attn_kvo_lm_dtype();

    // Detect prefix (`model.llm.` vs `model.language_model.` vs `model.`)
    let prefix = if st.tensors.contains_key("model.llm.embed.weight") {
        "model.llm."
    } else if st.tensors.contains_key("model.language_model.embed.weight") {
        "model.language_model."
    } else {
        "model."
    };

    let mut emits: Vec<InklingTensorEmit> = Vec::with_capacity(800);

    let push_quant_2d = |emits: &mut Vec<InklingTensorEmit>,
                         gguf_name: String,
                         src_name: String,
                         expected_rows: usize,
                         expected_cols: usize,
                         dst_dtype: GgmlType|
     -> Result<(), String> {
        let (e, _) = st.get(&src_name)?;
        if e.shape != [expected_rows, expected_cols] {
            return Err(format!(
                "Tensor '{}' shape {:?} != expected [{}, {}]",
                src_name, e.shape, expected_rows, expected_cols
            ));
        }
        let _ = e.dtype.as_ggml_float()?;
        let dst_nbytes = dst_dtype.row_bytes(expected_cols) * expected_rows;
        emits.push(InklingTensorEmit {
            gguf_name,
            gguf_dims: vec![expected_cols, expected_rows],
            dst_dtype,
            dst_nbytes,
            op: InklingTensorOp::QuantizeFloatRows {
                src_name,
                n_cols: expected_cols,
                n_rows: expected_rows,
            },
        });
        Ok(())
    };

    let push_copy_verbatim = |emits: &mut Vec<InklingTensorEmit>,
                              gguf_name: String,
                              src_name: String,
                              expected_shape: &[usize]|
     -> Result<(), String> {
        let (e, raw) = st.get(&src_name)?;
        if e.shape.as_slice() != expected_shape {
            return Err(format!(
                "Tensor '{}' shape {:?} != expected {:?}",
                src_name, e.shape, expected_shape
            ));
        }
        let dt = e.dtype.as_ggml_float()?;
        let mut gguf_dims = e.shape.clone();
        gguf_dims.reverse();
        emits.push(InklingTensorEmit {
            gguf_name,
            gguf_dims,
            dst_dtype: dt,
            dst_nbytes: raw.len(),
            op: InklingTensorOp::CopyVerbatim { src_name },
        });
        Ok(())
    };

    let push_cast_f32 = |emits: &mut Vec<InklingTensorEmit>,
                         gguf_name: String,
                         src_name: String,
                         gguf_dims: Vec<usize>|
     -> Result<(), String> {
        let (e, _) = st.get(&src_name)?;
        let _ = e.dtype.as_ggml_float()?;
        let n_elems: usize = e.shape.iter().copied().product();
        let expected_elems: usize = gguf_dims.iter().copied().product();
        if n_elems != expected_elems {
            return Err(format!(
                "Tensor '{}' elem count {} != expected {} (dims {:?})",
                src_name, n_elems, expected_elems, gguf_dims
            ));
        }
        emits.push(InklingTensorEmit {
            gguf_name,
            gguf_dims,
            dst_dtype: GgmlType::F32,
            dst_nbytes: n_elems * 4,
            op: if e.dtype == StDtype::F32 {
                InklingTensorOp::CopyVerbatim { src_name }
            } else {
                InklingTensorOp::CastToF32 { src_name }
            },
        });
        Ok(())
    };

    // 1. Global tensors: token_embd (Q8_0 for fast lossless host lookup), norms/queries (F32), output (Q5/Q8)
    push_quant_2d(
        &mut emits,
        "token_embd.weight".into(),
        format!("{prefix}embed.weight"),
        cfg.vocab_padded,
        embd,
        GgmlType::Q8_0,
    )?;
    push_cast_f32(
        &mut emits,
        "token_embd_norm.weight".into(),
        format!("{prefix}embed_norm.weight"),
        vec![embd],
    )?;
    push_cast_f32(
        &mut emits,
        "output_norm.weight".into(),
        format!("{prefix}norm.weight"),
        vec![embd],
    )?;
    push_cast_f32(
        &mut emits,
        "output_res_query.weight".into(),
        format!("{prefix}attn_res.output_query"),
        vec![embd],
    )?;
    push_quant_2d(
        &mut emits,
        "output.weight".into(),
        format!("{prefix}unembed.weight"),
        cfg.vocab_padded,
        embd,
        attn_kvo_lm_dt,
    )?;

    // 2. Per-layer tensors (`0..n_layers`)
    for i in 0..cfg.n_layers {
        let is_swa = cfg.is_swa[i];
        let n_head = if is_swa { cfg.swa_n_head } else { cfg.n_head };
        let n_head_kv = if is_swa {
            cfg.swa_n_head_kv
        } else {
            cfg.n_head_kv
        };
        let head_dim = if is_swa {
            cfg.swa_head_dim
        } else {
            cfg.head_dim
        };
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let n_extent = if is_swa { cfg.swa_window } else { cfg.rel_extent };
        let lp = format!("{prefix}layers.{i}.");

        // Block-AttnRes queries (`attn_queries.{i-1}` feeds layer `i`!)
        if i > 0 {
            let q_src = format!("{prefix}attn_res.attn_queries.{}", i - 1);
            let q_dims = if is_swa { vec![embd] } else { vec![embd, 3] };
            push_cast_f32(
                &mut emits,
                format!("blk.{i}.attn_res_query.weight"),
                q_src,
                q_dims,
            )?;
        }
        push_cast_f32(
            &mut emits,
            format!("blk.{i}.ffn_res_query.weight"),
            format!("{prefix}attn_res.mlp_queries.{i}"),
            vec![embd],
        )?;

        // Norms & dynamic Full-attn sconv weights
        if is_swa {
            push_cast_f32(
                &mut emits,
                format!("blk.{i}.attn_norm.weight"),
                format!("{lp}attn_norm.weight"),
                vec![embd],
            )?;
            push_cast_f32(
                &mut emits,
                format!("blk.{i}.attn_k_conv.weight"),
                format!("{lp}attn.k_sconv.weight"),
                vec![n_conv, kv_dim],
            )?;
            push_cast_f32(
                &mut emits,
                format!("blk.{i}.attn_v_conv.weight"),
                format!("{lp}attn.v_sconv.weight"),
                vec![n_conv, kv_dim],
            )?;
        } else {
            push_cast_f32(
                &mut emits,
                format!("blk.{i}.attn_q_inp_norm.weight"),
                format!("{lp}q_input_norm.weight"),
                vec![embd],
            )?;
            push_cast_f32(
                &mut emits,
                format!("blk.{i}.attn_k_inp_norm.weight"),
                format!("{lp}k_input_norm.weight"),
                vec![embd],
            )?;
            push_cast_f32(
                &mut emits,
                format!("blk.{i}.attn_v_inp_norm.weight"),
                format!("{lp}v_input_norm.weight"),
                vec![embd],
            )?;

            // Full-layer `static_w` [n_conv, kv_dim] -> flip(0).T -> [kv_dim, n_conv] F32 (GGUF [n_conv, kv_dim])!
            for (tag, gg_tag) in [("k_sconv", "attn_k_conv"), ("v_sconv", "attn_v_conv")] {
                let sw_name = format!("{lp}attn.{tag}.static_w");
                let (e, _) = st.get(&sw_name)?;
                if e.shape != [n_conv, kv_dim] {
                    return Err(format!(
                        "Expected '{}' shape [{}, {}], got {:?}",
                        sw_name, n_conv, kv_dim, e.shape
                    ));
                }
                emits.push(InklingTensorEmit {
                    gguf_name: format!("blk.{i}.{gg_tag}.weight"),
                    gguf_dims: vec![n_conv, kv_dim],
                    dst_dtype: GgmlType::F32,
                    dst_nbytes: n_conv * kv_dim * 4,
                    op: InklingTensorOp::Flip0TransposeCastF32 {
                        src_name: sw_name,
                        k_len: n_conv,
                        channels: kv_dim,
                    },
                });

                push_copy_verbatim(
                    &mut emits,
                    format!("blk.{i}.{gg_tag}_proj.weight"),
                    format!("{lp}attn.{tag}.weight_proj"),
                    &[n_conv * n_head_kv, embd],
                )?;
            }
        }

        // Attention projections -> Q5 (105) or Q8_0 (8) (Q5-HQ protects K/V/O & LM-head in Q8_0)
        push_quant_2d(
            &mut emits,
            format!("blk.{i}.attn_q.weight"),
            format!("{lp}attn.wq_du.weight"),
            q_dim,
            embd,
            attn_qgr_dt,
        )?;
        push_quant_2d(
            &mut emits,
            format!("blk.{i}.attn_k.weight"),
            format!("{lp}attn.wk_dv.weight"),
            kv_dim,
            embd,
            attn_kvo_lm_dt,
        )?;
        push_quant_2d(
            &mut emits,
            format!("blk.{i}.attn_v.weight"),
            format!("{lp}attn.wv_dv.weight"),
            kv_dim,
            embd,
            attn_kvo_lm_dt,
        )?;
        push_quant_2d(
            &mut emits,
            format!("blk.{i}.attn_output.weight"),
            format!("{lp}attn.wo_ud.weight"),
            embd,
            q_dim,
            attn_kvo_lm_dt,
        )?;
        push_quant_2d(
            &mut emits,
            format!("blk.{i}.attn_gate.weight"),
            format!("{lp}attn.gate_attn.weight"),
            q_dim,
            embd,
            attn_qgr_dt,
        )?;
        push_quant_2d(
            &mut emits,
            format!("blk.{i}.attn_rel.weight"),
            format!("{lp}attn.wr_du.weight"),
            n_rel * n_head,
            embd,
            attn_qgr_dt,
        )?;

        // Lossless small attention tensors: sink_proj (BF16), clips & rel_bias & post_conv (F32)
        push_copy_verbatim(
            &mut emits,
            format!("blk.{i}.attn_sink_proj.weight"),
            format!("{lp}attn.attn_sink_proj.weight"),
            &[n_head, embd],
        )?;
        push_cast_f32(
            &mut emits,
            format!("blk.{i}.attn_q_clip.weight"),
            format!("{lp}attn.q_l2_clip.scale"),
            vec![head_dim, n_head],
        )?;
        push_cast_f32(
            &mut emits,
            format!("blk.{i}.attn_rel_clip.weight"),
            format!("{lp}attn.rel_l2_clip.scale"),
            vec![n_rel, n_head],
        )?;

        // `rel_logits_proj.proj` [d_rel, n_extent] -> transpose `.T` -> [n_extent, d_rel] F32 (GGUF [d_rel, n_extent])
        {
            let rb_name = format!("{lp}attn.rel_logits_proj.proj");
            let (e, _) = st.get(&rb_name)?;
            if e.shape != [n_rel, n_extent] {
                return Err(format!(
                    "Expected '{}' shape [{}, {}], got {:?}",
                    rb_name, n_rel, n_extent, e.shape
                ));
            }
            emits.push(InklingTensorEmit {
                gguf_name: format!("blk.{i}.attn_rel_bias.weight"),
                gguf_dims: vec![n_rel, n_extent],
                dst_dtype: GgmlType::F32,
                dst_nbytes: n_rel * n_extent * 4,
                op: InklingTensorOp::TransposeCastF32 {
                    src_name: rb_name,
                    rows: n_rel,
                    cols: n_extent,
                },
            });
        }

        push_cast_f32(
            &mut emits,
            format!("blk.{i}.attn_post_conv.weight"),
            format!("{lp}attn_sconv.weight"),
            vec![n_conv, embd],
        )?;
        push_cast_f32(
            &mut emits,
            format!("blk.{i}.ffn_post_conv.weight"),
            format!("{lp}mlp_sconv.weight"),
            vec![n_conv, embd],
        )?;

        // FFN norm + router (BF16 weight + F32 bias)
        push_cast_f32(
            &mut emits,
            format!("blk.{i}.ffn_norm.weight"),
            format!("{lp}mlp_norm.weight"),
            vec![embd],
        )?;
        push_copy_verbatim(
            &mut emits,
            format!("blk.{i}.ffn_gate_inp.weight"),
            format!("{lp}mlp.gate.weight"),
            &[n_exp, embd],
        )?;
        let bias_name = format!("{lp}mlp.gate.bias");
        if st.tensors.contains_key(&bias_name) {
            push_cast_f32(
                &mut emits,
                format!("blk.{i}.exp_probs_b.bias"),
                bias_name,
                vec![n_exp],
            )?;
        }

        // MoE Experts: ZERO-LOSS VERBATIM NVFP4 (106) for L0..19 & MXFP8 (107) for L20..23!
        for (st_base, gg_base, rows, cols, deinterleave) in [
            ("w13_weight", "ffn_gate_up_exps", 2 * moe_ff, embd, true),
            ("w2_weight", "ffn_down_exps", embd, moe_ff, false),
        ] {
            let w_name = format!("{lp}mlp.experts.{st_base}");
            let scale_name = format!("{w_name}_scale");
            let amax_name = format!("{w_name}_amax");
            let denom_name = format!("{w_name}_outer_scale_denominator");
            let (we, _) = st.get(&w_name)?;

            match we.dtype {
                StDtype::U8 => {
                    // Official NVFP4: U8 [E, rows, cols/2] + F8_E4M3 [E, rows, cols/16] + F32 amax[E] + denom[1]
                    if we.shape != [n_exp, rows, cols / 2] {
                        return Err(format!(
                            "NVFP4 '{}' shape {:?} != [{}, {}, {}]",
                            w_name,
                            we.shape,
                            n_exp,
                            rows,
                            cols / 2
                        ));
                    }
                    let (se, _) = st.get(&scale_name)?;
                    if se.dtype != StDtype::F8E4M3 || se.shape != [n_exp, rows, cols / 16] {
                        return Err(format!(
                            "NVFP4 '{}' invalid dtype {:?} / shape {:?}",
                            scale_name, se.dtype, se.shape
                        ));
                    }
                    let (ae, _) = st.get(&amax_name)?;
                    let (de, _) = st.get(&denom_name)?;
                    if ae.dtype != StDtype::F32
                        || ae.shape != [n_exp]
                        || de.dtype != StDtype::F32
                        || de.shape != [1]
                    {
                        return Err(format!("NVFP4 '{}' invalid amax/denom companions", w_name));
                    }
                    let dst_nbytes = GgmlType::NvFp4.row_bytes(cols) * rows * n_exp;
                    emits.push(InklingTensorEmit {
                        gguf_name: format!("blk.{i}.{gg_base}.weight"),
                        gguf_dims: vec![cols, rows, n_exp],
                        dst_dtype: GgmlType::NvFp4,
                        dst_nbytes,
                        op: InklingTensorOp::PackNvFp4Verbatim {
                            w_name,
                            scale_name,
                            experts: n_exp,
                            rows,
                            cols,
                            deinterleave_w13: deinterleave,
                        },
                    });
                    emits.push(InklingTensorEmit {
                        gguf_name: format!("blk.{i}.{gg_base}.scale"),
                        gguf_dims: vec![n_exp],
                        dst_dtype: GgmlType::F32,
                        dst_nbytes: n_exp * 4,
                        op: InklingTensorOp::ComputeNvFp4OuterScale {
                            amax_name,
                            denom_name,
                            experts: n_exp,
                        },
                    });
                }
                StDtype::F8E4M3 => {
                    // Official MXFP8: F8_E4M3 [E, rows, cols] + U8 UE8M0 [E, rows, cols/32]
                    if we.shape != [n_exp, rows, cols] {
                        return Err(format!(
                            "MXFP8 '{}' shape {:?} != [{}, {}, {}]",
                            w_name, we.shape, n_exp, rows, cols
                        ));
                    }
                    let (se, _) = st.get(&scale_name)?;
                    if se.dtype != StDtype::U8 || se.shape != [n_exp, rows, cols / 32] {
                        return Err(format!(
                            "MXFP8 '{}' invalid dtype {:?} / shape {:?}",
                            scale_name, se.dtype, se.shape
                        ));
                    }
                    let dst_nbytes = GgmlType::MxFp8.row_bytes(cols) * rows * n_exp;
                    emits.push(InklingTensorEmit {
                        gguf_name: format!("blk.{i}.{gg_base}.weight"),
                        gguf_dims: vec![cols, rows, n_exp],
                        dst_dtype: GgmlType::MxFp8,
                        dst_nbytes,
                        op: InklingTensorOp::PackMxFp8Verbatim {
                            w_name,
                            scale_name,
                            experts: n_exp,
                            rows,
                            cols,
                            deinterleave_w13: deinterleave,
                        },
                    });
                }
                other => {
                    return Err(format!(
                        "Unsupported expert dtype {:?} for '{}' (expected NVFP4 U8 or MXFP8 F8_E4M3)",
                        other, w_name
                    ));
                }
            }
        }

        // Cross-pass loop controllers (`loop_start..loop_end`): msg_query (F32) + rank-64 controllers (lossless BF16)
        if cfg.is_looped && i >= cfg.loop_start && i < cfg.loop_end {
            let core_i = i - cfg.loop_start;
            let rank = cfg.loop_gate_rank;
            let q_cand = [
                format!("{prefix}middle_cycle_cross_pass_queries"),
                format!("{prefix}cross_pass_messages.queries"),
            ];
            let kv_cand = [
                format!("{prefix}middle_cycle_cross_pass_kv_queries"),
                format!("{prefix}cross_pass_messages.kv_queries"),
            ];
            let (q_name, _, _) = st.get_any(&[q_cand[0].as_str(), q_cand[1].as_str()])?;
            let (kv_name, _, _) = st.get_any(&[kv_cand[0].as_str(), kv_cand[1].as_str()])?;
            emits.push(InklingTensorEmit {
                gguf_name: format!("blk.{i}.loop_msg_query.weight"),
                gguf_dims: vec![embd, 4],
                dst_dtype: GgmlType::F32,
                dst_nbytes: embd * 4 * 4,
                op: InklingTensorOp::StackLoopMsgQuery {
                    q_name: q_name.to_string(),
                    kv_name: kv_name.to_string(),
                    core_i,
                    embd,
                },
            });

            for (st_ctrl, gg_ctrl) in [("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")] {
                push_copy_verbatim(
                    &mut emits,
                    format!("blk.{i}.loop_{gg_ctrl}_ctrl_down.weight"),
                    format!("{lp}controllers.{st_ctrl}.down_weight"),
                    &[rank, 2 * embd],
                )?;
                push_copy_verbatim(
                    &mut emits,
                    format!("blk.{i}.loop_{gg_ctrl}_ctrl_gain.weight"),
                    format!("{lp}controllers.{st_ctrl}.gain_weight"),
                    &[embd, rank],
                )?;
                push_copy_verbatim(
                    &mut emits,
                    format!("blk.{i}.loop_{gg_ctrl}_ctrl_forget.weight"),
                    format!("{lp}controllers.{st_ctrl}.forget_weight"),
                    &[embd, rank],
                )?;
            }
        }
    }

    Ok(emits)
}

fn stream_emit_inkling_tensor<W: Write>(
    st: &SafetensorsFile,
    emit: &InklingTensorEmit,
    threads: usize,
    writer: &mut W,
) -> Result<(), String> {
    let w_err = |e: std::io::Error| format!("write error on '{}': {}", emit.gguf_name, e);
    match &emit.op {
        InklingTensorOp::CopyVerbatim { src_name } => {
            let (_, raw) = st.get(src_name)?;
            let mut pos = 0usize;
            while pos < raw.len() {
                let end = (pos + STREAM_CHUNK_BYTES).min(raw.len());
                writer.write_all(&raw[pos..end]).map_err(w_err)?;
                pos = end;
            }
            Ok(())
        }
        InklingTensorOp::CastToF32 { src_name } => {
            let (e, raw) = st.get(src_name)?;
            let n: usize = e.shape.iter().copied().product();
            let mut buf = Vec::with_capacity(n * 4);
            for i in 0..n {
                buf.extend_from_slice(&st_elem_to_f32(raw, e.dtype, i).to_le_bytes());
            }
            writer.write_all(&buf).map_err(w_err)
        }
        InklingTensorOp::TransposeCastF32 {
            src_name,
            rows,
            cols,
        } => {
            let (e, raw) = st.get(src_name)?;
            let mut buf = Vec::with_capacity(rows * cols * 4);
            for c in 0..*cols {
                for r in 0..*rows {
                    let v = st_elem_to_f32(raw, e.dtype, r * cols + c);
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            writer.write_all(&buf).map_err(w_err)
        }
        InklingTensorOp::Flip0TransposeCastF32 {
            src_name,
            k_len,
            channels,
        } => {
            let (e, raw) = st.get(src_name)?;
            let mut buf = Vec::with_capacity(k_len * channels * 4);
            for c in 0..*channels {
                for k in 0..*k_len {
                    let src_k = k_len - 1 - k;
                    let v = st_elem_to_f32(raw, e.dtype, src_k * channels + c);
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            writer.write_all(&buf).map_err(w_err)
        }
        InklingTensorOp::StackLoopMsgQuery {
            q_name,
            kv_name,
            core_i,
            embd,
        } => {
            let (qe, qraw) = st.get(q_name)?;
            let (kve, kvraw) = st.get(kv_name)?;
            let mut buf = Vec::with_capacity(4 * embd * 4);
            let rows_spec = [
                (qe.dtype, qraw, 2 * core_i),
                (kve.dtype, kvraw, 2 * core_i),
                (kve.dtype, kvraw, 2 * core_i + 1),
                (qe.dtype, qraw, 2 * core_i + 1),
            ];
            for (dt, raw, row_idx) in rows_spec {
                let base = row_idx * embd;
                for j in 0..*embd {
                    buf.extend_from_slice(&st_elem_to_f32(raw, dt, base + j).to_le_bytes());
                }
            }
            writer.write_all(&buf).map_err(w_err)
        }
        InklingTensorOp::QuantizeFloatRows {
            src_name,
            n_cols,
            n_rows,
        } => {
            let (e, raw) = st.get(src_name)?;
            let src_dt = e.dtype.as_ggml_float()?;
            let src_rb = src_dt.row_bytes(*n_cols);
            let dst_rb = emit.dst_dtype.row_bytes(*n_cols);
            let dst_dtype = emit.dst_dtype;
            let n_cols = *n_cols;
            let n_rows = *n_rows;
            let rows_per_chunk = (STREAM_CHUNK_BYTES / dst_rb.max(1)).max(1).min(n_rows);
            let n_threads = threads.max(1);

            let mut dst_chunk = vec![0u8; rows_per_chunk * dst_rb];
            let mut row_start = 0usize;
            while row_start < n_rows {
                let chunk_rows = (n_rows - row_start).min(rows_per_chunk);
                let dst_buf = &mut dst_chunk[..chunk_rows * dst_rb];
                let src_chunk = &raw[row_start * src_rb..(row_start + chunk_rows) * src_rb];

                if n_threads == 1 || chunk_rows < 16 {
                    let mut f32_row = vec![0.0f32; n_cols];
                    for r in 0..chunk_rows {
                        dequantize_row_to_f32(
                            &src_chunk[r * src_rb..(r + 1) * src_rb],
                            src_dt,
                            n_cols,
                            1.0,
                            &mut f32_row,
                        );
                        quantize_row_from_f32(
                            &f32_row,
                            dst_dtype,
                            &mut dst_buf[r * dst_rb..(r + 1) * dst_rb],
                        )?;
                    }
                } else {
                    let active_threads = n_threads.min(chunk_rows);
                    let rows_per_thread = (chunk_rows + active_threads - 1) / active_threads;
                    std::thread::scope(|scope| -> Result<(), String> {
                        let mut handles = Vec::with_capacity(active_threads);
                        for (t_idx, dst_part) in
                            dst_buf.chunks_mut(rows_per_thread * dst_rb).enumerate()
                        {
                            let r0 = t_idx * rows_per_thread;
                            let r_cnt = dst_part.len() / dst_rb;
                            let src_part = &src_chunk[r0 * src_rb..(r0 + r_cnt) * src_rb];
                            handles.push(scope.spawn(move || -> Result<(), String> {
                                let mut f32_row = vec![0.0f32; n_cols];
                                for r in 0..r_cnt {
                                    dequantize_row_to_f32(
                                        &src_part[r * src_rb..(r + 1) * src_rb],
                                        src_dt,
                                        n_cols,
                                        1.0,
                                        &mut f32_row,
                                    );
                                    quantize_row_from_f32(
                                        &f32_row,
                                        dst_dtype,
                                        &mut dst_part[r * dst_rb..(r + 1) * dst_rb],
                                    )?;
                                }
                                Ok(())
                            }));
                        }
                        for h in handles {
                            h.join().map_err(|_| "worker thread panicked".to_string())??;
                        }
                        Ok(())
                    })?;
                }
                writer.write_all(dst_buf).map_err(w_err)?;
                row_start += chunk_rows;
            }
            Ok(())
        }
        InklingTensorOp::PackNvFp4Verbatim {
            w_name,
            scale_name,
            experts,
            rows,
            cols,
            deinterleave_w13,
        } => {
            let (_, w_raw) = st.get(w_name)?;
            let (_, s_raw) = st.get(scale_name)?;
            let w_rb = cols / 2;
            let s_rb = cols / 16;
            let dst_rb = GgmlType::NvFp4.row_bytes(*cols);
            let exp_dst_bytes = rows * dst_rb;
            let exps_per_chunk = (STREAM_CHUNK_BYTES / exp_dst_bytes.max(1)).max(1).min(*experts);
            let n_threads = threads.max(1);
            let mut chunk_buf = vec![0u8; exps_per_chunk * exp_dst_bytes];
            let half_rows = rows / 2;

            let mut e_start = 0usize;
            while e_start < *experts {
                let e_cnt = (*experts - e_start).min(exps_per_chunk);
                let out_slice = &mut chunk_buf[..e_cnt * exp_dst_bytes];
                let active = n_threads.min(e_cnt).max(1);
                let exps_per_t = (e_cnt + active - 1) / active;
                std::thread::scope(|scope| {
                    for (t_idx, dst_part) in
                        out_slice.chunks_mut(exps_per_t * exp_dst_bytes).enumerate()
                    {
                        let te0 = e_start + t_idx * exps_per_t;
                        let te_cnt = dst_part.len() / exp_dst_bytes;
                        let rows = *rows;
                        let deinterleave = *deinterleave_w13;
                        scope.spawn(move || {
                            for le in 0..te_cnt {
                                let e = te0 + le;
                                let w_exp = &w_raw[e * rows * w_rb..(e + 1) * rows * w_rb];
                                let s_exp = &s_raw[e * rows * s_rb..(e + 1) * rows * s_rb];
                                let dst_exp =
                                    &mut dst_part[le * exp_dst_bytes..(le + 1) * exp_dst_bytes];
                                for out_r in 0..rows {
                                    let src_r = if deinterleave {
                                        if out_r < half_rows {
                                            2 * out_r
                                        } else {
                                            2 * (out_r - half_rows) + 1
                                        }
                                    } else {
                                        out_r
                                    };
                                    pack_nvfp4_row_verbatim(
                                        &w_exp[src_r * w_rb..(src_r + 1) * w_rb],
                                        &s_exp[src_r * s_rb..(src_r + 1) * s_rb],
                                        &mut dst_exp[out_r * dst_rb..(out_r + 1) * dst_rb],
                                    );
                                }
                            }
                        });
                    }
                });
                writer.write_all(out_slice).map_err(w_err)?;
                e_start += e_cnt;
            }
            Ok(())
        }
        InklingTensorOp::ComputeNvFp4OuterScale {
            amax_name,
            denom_name,
            experts,
        } => {
            let (_, a_raw) = st.get(amax_name)?;
            let (_, d_raw) = st.get(denom_name)?;
            let denom = f32::from_le_bytes(d_raw[0..4].try_into().unwrap());
            if !denom.is_finite() || denom <= 0.0 {
                return Err(format!("Invalid NVFP4 outer scale denominator {}", denom));
            }
            let mut out = Vec::with_capacity(experts * 4);
            for e in 0..*experts {
                let amax = f32::from_le_bytes(a_raw[e * 4..e * 4 + 4].try_into().unwrap());
                if !amax.is_finite() || amax < 0.0 {
                    return Err(format!("Invalid NVFP4 amax[{}] = {}", e, amax));
                }
                let scale = amax / denom;
                out.extend_from_slice(&scale.to_le_bytes());
            }
            writer.write_all(&out).map_err(w_err)
        }
        InklingTensorOp::PackMxFp8Verbatim {
            w_name,
            scale_name,
            experts,
            rows,
            cols,
            deinterleave_w13,
        } => {
            let (_, w_raw) = st.get(w_name)?;
            let (_, s_raw) = st.get(scale_name)?;
            let w_rb = *cols;
            let s_rb = cols / 32;
            let dst_rb = GgmlType::MxFp8.row_bytes(*cols);
            let exp_dst_bytes = rows * dst_rb;
            let exps_per_chunk = (STREAM_CHUNK_BYTES / exp_dst_bytes.max(1)).max(1).min(*experts);
            let n_threads = threads.max(1);
            let mut chunk_buf = vec![0u8; exps_per_chunk * exp_dst_bytes];
            let half_rows = rows / 2;

            let mut e_start = 0usize;
            while e_start < *experts {
                let e_cnt = (*experts - e_start).min(exps_per_chunk);
                let out_slice = &mut chunk_buf[..e_cnt * exp_dst_bytes];
                let active = n_threads.min(e_cnt).max(1);
                let exps_per_t = (e_cnt + active - 1) / active;
                std::thread::scope(|scope| {
                    for (t_idx, dst_part) in
                        out_slice.chunks_mut(exps_per_t * exp_dst_bytes).enumerate()
                    {
                        let te0 = e_start + t_idx * exps_per_t;
                        let te_cnt = dst_part.len() / exp_dst_bytes;
                        let rows = *rows;
                        let deinterleave = *deinterleave_w13;
                        scope.spawn(move || {
                            for le in 0..te_cnt {
                                let e = te0 + le;
                                let w_exp = &w_raw[e * rows * w_rb..(e + 1) * rows * w_rb];
                                let s_exp = &s_raw[e * rows * s_rb..(e + 1) * rows * s_rb];
                                let dst_exp =
                                    &mut dst_part[le * exp_dst_bytes..(le + 1) * exp_dst_bytes];
                                for out_r in 0..rows {
                                    let src_r = if deinterleave {
                                        if out_r < half_rows {
                                            2 * out_r
                                        } else {
                                            2 * (out_r - half_rows) + 1
                                        }
                                    } else {
                                        out_r
                                    };
                                    pack_mxfp8_row_verbatim(
                                        &w_exp[src_r * w_rb..(src_r + 1) * w_rb],
                                        &s_exp[src_r * s_rb..(src_r + 1) * s_rb],
                                        &mut dst_exp[out_r * dst_rb..(out_r + 1) * dst_rb],
                                    );
                                }
                            }
                        });
                    }
                });
                writer.write_all(out_slice).map_err(w_err)?;
                e_start += e_cnt;
            }
            Ok(())
        }
    }
}

fn pack_inkling_safetensors(cfg: &InklingPackConfig) -> Result<PathBuf, String> {
    let t0 = Instant::now();
    let (model_dir, st_path) = resolve_inkling_input_paths(&cfg.input)?;
    let (parsed_cfg, kvs) = parse_inkling_config_and_metadata(&model_dir, cfg.mode)?;
    let st = SafetensorsFile::open(&st_path)?;
    let emits = plan_inkling_safetensors(&st, &parsed_cfg, cfg.mode)?;

    let mut by_dtype: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut total_dst_bytes = 0usize;
    for e in &emits {
        total_dst_bytes += e.dst_nbytes;
        let entry = by_dtype.entry(e.dst_dtype.name()).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += e.dst_nbytes;
    }

    eprintln!(
        "[abyss-pack:inkling] input={} (arch={}, {} tensors) -> {} ({:.2} GiB / {:.2} GB, threads={})",
        st_path.display(),
        parsed_cfg.arch,
        emits.len(),
        cfg.mode.format_tag(),
        total_dst_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_dst_bytes as f64 / 1e9,
        cfg.threads,
    );
    for (name, (cnt, bytes)) in &by_dtype {
        eprintln!(
            "  dtype {:14}: {:4} tensors | {:8.2} MiB ({:6.2} GB)",
            name,
            cnt,
            *bytes as f64 / (1024.0 * 1024.0),
            *bytes as f64 / 1e9
        );
    }

    if cfg.dry_run {
        return Ok(cfg.output.clone());
    }

    if let Some(parent) = cfg.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
        }
    }

    // Build GGUF v3 header
    let mut hdr = Vec::with_capacity(4 * 1024 * 1024);
    hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(emits.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        write_kv_entry(&mut hdr, k, v);
    }
    let mut offsets = Vec::with_capacity(emits.len());
    let mut cur_off = 0usize;
    for e in &emits {
        cur_off = align_up(cur_off, GGUF_ALIGNMENT);
        offsets.push(cur_off);
        cur_off += e.dst_nbytes;
    }
    for (e, &off) in emits.iter().zip(offsets.iter()) {
        hdr.extend_from_slice(&(e.gguf_name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(e.gguf_name.as_bytes());
        hdr.extend_from_slice(&(e.gguf_dims.len() as u32).to_le_bytes());
        for &d in &e.gguf_dims {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&(e.dst_dtype as u32).to_le_bytes());
        hdr.extend_from_slice(&(off as u64).to_le_bytes());
    }
    let aligned_hdr_len = align_up(hdr.len(), GGUF_ALIGNMENT);
    hdr.resize(aligned_hdr_len, 0);

    let file = File::create(&cfg.output)
        .map_err(|e| format!("failed to create {}: {}", cfg.output.display(), e))?;
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);
    writer
        .write_all(&hdr)
        .map_err(|e| format!("header write failed: {}", e))?;

    let zeros = [0u8; GGUF_ALIGNMENT];
    let mut data_pos = 0usize;
    for (e, &target_off) in emits.iter().zip(offsets.iter()) {
        if target_off > data_pos {
            writer
                .write_all(&zeros[..target_off - data_pos])
                .map_err(|err| format!("padding write failed: {}", err))?;
            data_pos = target_off;
        }
        stream_emit_inkling_tensor(&st, e, cfg.threads, &mut writer)?;
        data_pos += e.dst_nbytes;
    }
    writer
        .flush()
        .map_err(|e| format!("flush failed on {}: {}", cfg.output.display(), e))?;

    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "[abyss-pack:inkling] DONE {} in {:.2}s ({:.2} GB/s)",
        cfg.output.display(),
        elapsed,
        (total_dst_bytes as f64 / 1e9) / elapsed.max(1e-6),
    );
    Ok(cfg.output.clone())
}

// ============================================================================
// Direct Official Inkling-2-Mini-DFlash2 Safetensors -> Canonical `dflash` GGUF
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InklingDFlash2Mode {
    /// Full `Q8_0` linear & selector weights + `F32` norms & `conv_base`.
    Q8,
    /// `ABYSS_Q5_128Z6 (105)` primary projections + protected `Q8_0` selector & K/V + `F32` norms/conv_base.
    Q5,
    /// `ABYSS_Q4_128Z6 (104)` primary projections + protected `Q8_0` selector & K/V + `F32` norms/conv_base.
    Q4,
}

impl InklingDFlash2Mode {
    fn format_tag(self) -> &'static str {
        match self {
            Self::Q8 => "INKLING_DFLASH2_Q8_0",
            Self::Q5 => "INKLING_DFLASH2_Q5",
            Self::Q4 => "INKLING_DFLASH2_Q4",
        }
    }

    #[inline]
    fn primary_dtype(self, n_cols: usize) -> GgmlType {
        match self {
            Self::Q8 => GgmlType::Q8_0,
            Self::Q5 => {
                if n_cols % 128 == 0 {
                    GgmlType::AbyssQ5_128Z6
                } else {
                    GgmlType::AbyssQ5G32
                }
            }
            Self::Q4 => {
                if n_cols % 128 == 0 {
                    GgmlType::AbyssQ4_128Z6
                } else {
                    GgmlType::AbyssQ4G32
                }
            }
        }
    }
}

struct InklingDFlash2PackConfig {
    input: PathBuf,
    output: PathBuf,
    mode: InklingDFlash2Mode,
    threads: usize,
    dry_run: bool,
}

struct InklingDFlash2ParsedConfig {
    n_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    vocab_size: usize,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    target_layer_ids: Vec<usize>,
}

fn parse_inkling_dflash2_config_and_metadata(
    dir: &Path,
    mode: InklingDFlash2Mode,
) -> Result<(InklingDFlash2ParsedConfig, BTreeMap<String, GgufValue>), String> {
    let cfg_path = dir.join("config.json");
    let cfg_str = fs::read_to_string(&cfg_path)
        .map_err(|e| format!("Failed to read {}: {}", cfg_path.display(), e))?;
    let root = parse_json(&cfg_str)
        .map_err(|e| format!("Failed to parse {}: {}", cfg_path.display(), e))?;
    let dc = root
        .get("dflash_config")
        .ok_or_else(|| format!("{} missing 'dflash_config' object", cfg_path.display()))?;

    let req_u = |obj: &JsonValue, key: &str| -> Result<usize, String> {
        obj.get(key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| format!("config.json missing integer '{}'", key))
    };
    let req_f = |obj: &JsonValue, key: &str| -> Result<f32, String> {
        obj.get(key)
            .and_then(|v| v.as_f32())
            .ok_or_else(|| format!("config.json missing float '{}'", key))
    };

    let n_layers = req_u(&root, "num_hidden_layers")?;
    let hidden_size = req_u(&root, "hidden_size")?;
    let intermediate_size = req_u(&root, "intermediate_size")?;
    let n_head = req_u(&root, "num_attention_heads")?;
    let n_head_kv = req_u(&root, "num_key_value_heads")?;
    let head_dim = req_u(&root, "head_dim")?;
    let vocab_size = req_u(&root, "vocab_size")?;
    let context_length = root
        .get("max_position_embeddings")
        .and_then(|v| v.as_usize())
        .unwrap_or(1_048_576);
    let sliding_window = root
        .get("sliding_window")
        .and_then(|v| v.as_usize())
        .unwrap_or(2048);
    let rms_norm_eps = req_f(&root, "rms_norm_eps")?;
    let rope_theta = root
        .get("rope_parameters")
        .and_then(|rp| rp.get("rope_theta"))
        .or_else(|| root.get("rope_theta"))
        .and_then(|v| v.as_f32())
        .unwrap_or(10_000.0);
    let num_target_layers = root
        .get("num_target_layers")
        .and_then(|v| v.as_usize())
        .unwrap_or(48);

    let block_size = req_u(dc, "block_size")?;
    let conv_kernel_size = req_u(dc, "conv_kernel_size")?;
    let conv_group_size = req_u(dc, "conv_group_size")?;
    if conv_group_size == 0 || hidden_size % conv_group_size != 0 {
        return Err(format!(
            "Invalid DFlash2 conv_group_size={} for hidden_size={}",
            conv_group_size, hidden_size
        ));
    }
    let selector_rank = req_u(dc, "selector_rank")?;
    let selector_top_k = req_u(dc, "selector_top_k")?;
    let mask_token_id = req_u(dc, "mask_token_id")?;
    let selector_softcap = dc
        .get("final_logit_softcapping")
        .or_else(|| dc.get("selector_softcap"))
        .and_then(|v| v.as_f32())
        .unwrap_or(0.0);
    let selector_softcap_mode = dc
        .get("selector_softcap_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("before_correction")
        .to_string();
    if selector_softcap_mode != "before_correction" && selector_softcap_mode != "after_correction" {
        return Err(format!(
            "Unsupported dflash_config.selector_softcap_mode '{}'",
            selector_softcap_mode
        ));
    }

    // Preserve `dflash_config.target_layer_ids` VERBATIM (no +1 shift!).
    let target_layer_ids: Vec<usize> = dc
        .get("target_layer_ids")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "config.json missing dflash_config.target_layer_ids array".to_string())?
        .iter()
        .map(|v| {
            v.as_usize()
                .ok_or_else(|| "dflash_config.target_layer_ids contains non-integer".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if target_layer_ids.is_empty() {
        return Err("dflash_config.target_layer_ids must be non-empty".to_string());
    }
    for w in target_layer_ids.windows(2) {
        if w[0] >= w[1] {
            return Err(format!(
                "dflash_config.target_layer_ids must be strictly increasing, got {:?}",
                target_layer_ids
            ));
        }
    }

    let mut kvs: BTreeMap<String, GgufValue> = BTreeMap::new();
    kvs.insert("general.architecture".into(), GgufValue::String("dflash".into()));
    kvs.insert("general.type".into(), GgufValue::String("model".into()));
    kvs.insert(
        "general.name".into(),
        GgufValue::String("Inkling-2-Mini-DFlash2".into()),
    );
    kvs.insert(
        "general.alignment".into(),
        GgufValue::U32(GGUF_ALIGNMENT as u32),
    );
    kvs.insert(
        "abyss.quant_format".into(),
        GgufValue::String(mode.format_tag().into()),
    );

    kvs.insert("dflash.block_count".into(), GgufValue::U32(n_layers as u32));
    kvs.insert(
        "dflash.context_length".into(),
        GgufValue::U32(context_length as u32),
    );
    kvs.insert(
        "dflash.embedding_length".into(),
        GgufValue::U32(hidden_size as u32),
    );
    kvs.insert(
        "dflash.feed_forward_length".into(),
        GgufValue::U32(intermediate_size as u32),
    );
    kvs.insert(
        "dflash.attention.head_count".into(),
        GgufValue::U32(n_head as u32),
    );
    kvs.insert(
        "dflash.attention.head_count_kv".into(),
        GgufValue::U32(n_head_kv as u32),
    );
    kvs.insert(
        "dflash.attention.key_length".into(),
        GgufValue::U32(head_dim as u32),
    );
    kvs.insert(
        "dflash.attention.value_length".into(),
        GgufValue::U32(head_dim as u32),
    );
    kvs.insert(
        "dflash.attention.layer_norm_rms_epsilon".into(),
        GgufValue::F32(rms_norm_eps),
    );
    kvs.insert(
        "dflash.attention.sliding_window".into(),
        GgufValue::U32(sliding_window as u32),
    );
    kvs.insert("dflash.rope.freq_base".into(), GgufValue::F32(rope_theta));
    kvs.insert(
        "dflash.rope.dimension_count".into(),
        GgufValue::U32(head_dim as u32),
    );
    kvs.insert("dflash.block_size".into(), GgufValue::U32(block_size as u32));
    kvs.insert(
        "dflash.conv_kernel_size".into(),
        GgufValue::U32(conv_kernel_size as u32),
    );
    kvs.insert(
        "dflash.conv_group_size".into(),
        GgufValue::U32(conv_group_size as u32),
    );
    kvs.insert(
        "dflash.selector_rank".into(),
        GgufValue::U32(selector_rank as u32),
    );
    kvs.insert(
        "dflash.selector_top_k".into(),
        GgufValue::U32(selector_top_k as u32),
    );
    kvs.insert(
        "dflash.selector_softcap".into(),
        GgufValue::F32(selector_softcap),
    );
    kvs.insert(
        "dflash.final_logit_softcapping".into(),
        GgufValue::F32(selector_softcap),
    );
    kvs.insert(
        "dflash.selector_softcap_mode".into(),
        GgufValue::String(selector_softcap_mode),
    );
    kvs.insert(
        "dflash.target_layers".into(),
        GgufValue::Array(
            target_layer_ids
                .iter()
                .map(|&id| GgufValue::U32(id as u32))
                .collect(),
        ),
    );
    kvs.insert(
        "dflash.num_target_layers".into(),
        GgufValue::U32(num_target_layers as u32),
    );
    kvs.insert("dflash.vocab_size".into(), GgufValue::U32(vocab_size as u32));
    kvs.insert(
        "dflash.mask_token_id".into(),
        GgufValue::U32(mask_token_id as u32),
    );
    kvs.insert(
        "tokenizer.ggml.mask_token_id".into(),
        GgufValue::U32(mask_token_id as u32),
    );

    Ok((
        InklingDFlash2ParsedConfig {
            n_layers,
            hidden_size,
            intermediate_size,
            n_head,
            n_head_kv,
            head_dim,
            vocab_size,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            target_layer_ids,
        },
        kvs,
    ))
}

fn plan_inkling_dflash2_safetensors(
    st: &SafetensorsFile,
    cfg: &InklingDFlash2ParsedConfig,
    mode: InklingDFlash2Mode,
) -> Result<Vec<InklingTensorEmit>, String> {
    let embd = cfg.hidden_size;
    let n_ff = cfg.intermediate_size;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let fc_in_dim = cfg.target_layer_ids.len() * embd;
    let conv_k = cfg.conv_kernel_size;
    let conv_proj_dim = 2 * conv_k * (embd / cfg.conv_group_size);
    let sel_rank = cfg.selector_rank;
    let vocab = cfg.vocab_size;

    let prefix = if st.tensors.contains_key("model.fc.weight") {
        "model."
    } else {
        ""
    };

    let mut emits: Vec<InklingTensorEmit> = Vec::with_capacity(6 + 15 * cfg.n_layers);
    let mut consumed: std::collections::HashSet<String> =
        std::collections::HashSet::with_capacity(6 + 15 * cfg.n_layers);

    let push_quant_2d = |emits: &mut Vec<InklingTensorEmit>,
                         consumed: &mut std::collections::HashSet<String>,
                         gguf_name: String,
                         src_name: String,
                         expected_rows: usize,
                         expected_cols: usize,
                         dst_dtype: GgmlType|
     -> Result<(), String> {
        let (e, _) = st.get(&src_name)?;
        if e.shape != [expected_rows, expected_cols] {
            return Err(format!(
                "DFlash2 tensor '{}' shape {:?} != expected [{}, {}]",
                src_name, e.shape, expected_rows, expected_cols
            ));
        }
        let _ = e.dtype.as_ggml_float()?;
        let dst_nbytes = dst_dtype.row_bytes(expected_cols) * expected_rows;
        consumed.insert(src_name.clone());
        emits.push(InklingTensorEmit {
            gguf_name,
            gguf_dims: vec![expected_cols, expected_rows],
            dst_dtype,
            dst_nbytes,
            op: InklingTensorOp::QuantizeFloatRows {
                src_name,
                n_cols: expected_cols,
                n_rows: expected_rows,
            },
        });
        Ok(())
    };

    let push_cast_f32 = |emits: &mut Vec<InklingTensorEmit>,
                         consumed: &mut std::collections::HashSet<String>,
                         gguf_name: String,
                         src_name: String,
                         expected_st_shape: &[usize]|
     -> Result<(), String> {
        let (e, _) = st.get(&src_name)?;
        if e.shape.as_slice() != expected_st_shape {
            return Err(format!(
                "DFlash2 tensor '{}' shape {:?} != expected {:?}",
                src_name, e.shape, expected_st_shape
            ));
        }
        let _ = e.dtype.as_ggml_float()?;
        let n_elems: usize = e.shape.iter().copied().product();
        let mut gguf_dims = e.shape.clone();
        gguf_dims.reverse();
        consumed.insert(src_name.clone());
        emits.push(InklingTensorEmit {
            gguf_name,
            gguf_dims,
            dst_dtype: GgmlType::F32,
            dst_nbytes: n_elems * 4,
            op: if e.dtype == StDtype::F32 {
                InklingTensorOp::CopyVerbatim { src_name }
            } else {
                InklingTensorOp::CastToF32 { src_name }
            },
        });
        Ok(())
    };

    // 1. Global tensors (6 tensors)
    // `fc.weight` [embd, 4*embd] -> primary mode dtype (`Q8_0` / `ABYSS_Q5_128Z6` / `ABYSS_Q4_128Z6`).
    push_quant_2d(
        &mut emits,
        &mut consumed,
        "fc.weight".into(),
        format!("{prefix}fc.weight"),
        embd,
        fc_in_dim,
        mode.primary_dtype(fc_in_dim),
    )?;
    // Norms -> lossless F32
    push_cast_f32(
        &mut emits,
        &mut consumed,
        "enc.output_norm.weight".into(),
        format!("{prefix}hidden_norm.weight"),
        &[embd],
    )?;
    push_cast_f32(
        &mut emits,
        &mut consumed,
        "output_norm.weight".into(),
        format!("{prefix}norm.weight"),
        &[embd],
    )?;
    // Candidate selector hidden projection & rank-256 codebooks -> protected Q8_0 across all modes
    // (only top-16 rows are gathered per draft position -> zero draft bandwidth cost, lossless selection!).
    push_quant_2d(
        &mut emits,
        &mut consumed,
        "selector_hidden.weight".into(),
        format!("{prefix}candidate_selector.hidden_projection.weight"),
        sel_rank,
        embd,
        GgmlType::Q8_0,
    )?;
    push_quant_2d(
        &mut emits,
        &mut consumed,
        "selector_predecessor.weight".into(),
        format!("{prefix}candidate_selector.predecessor_codebook"),
        vocab,
        sel_rank,
        GgmlType::Q8_0,
    )?;
    push_quant_2d(
        &mut emits,
        &mut consumed,
        "selector_successor.weight".into(),
        format!("{prefix}candidate_selector.successor_codebook"),
        vocab,
        sel_rank,
        GgmlType::Q8_0,
    )?;

    // 2. Per-layer tensors (`15 * n_layers` = 75 tensors; total = 81)
    for i in 0..cfg.n_layers {
        let lp = format!("{prefix}layers.{i}.");

        // Norms & dynamic conv base kernels -> lossless F32
        push_cast_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_norm.weight"),
            format!("{lp}input_layernorm.weight"),
            &[embd],
        )?;
        push_cast_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_norm.weight"),
            format!("{lp}post_attention_layernorm.weight"),
            &[embd],
        )?;
        push_cast_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_q_norm.weight"),
            format!("{lp}self_attn.q_norm.weight"),
            &[cfg.head_dim],
        )?;
        push_cast_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_k_norm.weight"),
            format!("{lp}self_attn.k_norm.weight"),
            &[cfg.head_dim],
        )?;
        // Row-major `[2, conv_k, embd]` -> GGUF `[embd, conv_k, 2]` (no transpose; matches `qwen4_dflash_conv2`).
        push_cast_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_conv_base"),
            format!("{lp}attention_conv.base_kernel"),
            &[2, conv_k, embd],
        )?;
        push_cast_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_conv_base"),
            format!("{lp}mlp_conv.base_kernel"),
            &[2, conv_k, embd],
        )?;

        // Dynamic conv projections -> primary dtype
        push_quant_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_conv_proj.weight"),
            format!("{lp}attention_conv.kernel_projection.weight"),
            conv_proj_dim,
            embd,
            mode.primary_dtype(embd),
        )?;
        push_quant_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_conv_proj.weight"),
            format!("{lp}mlp_conv.kernel_projection.weight"),
            conv_proj_dim,
            embd,
            mode.primary_dtype(embd),
        )?;

        // Attention Q/O -> primary dtype; K/V -> protected Q8_0 across all modes
        push_quant_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_q.weight"),
            format!("{lp}self_attn.q_proj.weight"),
            q_dim,
            embd,
            mode.primary_dtype(embd),
        )?;
        push_quant_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_k.weight"),
            format!("{lp}self_attn.k_proj.weight"),
            kv_dim,
            embd,
            GgmlType::Q8_0,
        )?;
        push_quant_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_v.weight"),
            format!("{lp}self_attn.v_proj.weight"),
            kv_dim,
            embd,
            GgmlType::Q8_0,
        )?;
        push_quant_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_output.weight"),
            format!("{lp}self_attn.o_proj.weight"),
            embd,
            q_dim,
            mode.primary_dtype(q_dim),
        )?;

        // SwiGLU MLP -> primary dtype
        push_quant_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_gate.weight"),
            format!("{lp}mlp.gate_proj.weight"),
            n_ff,
            embd,
            mode.primary_dtype(embd),
        )?;
        push_quant_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_up.weight"),
            format!("{lp}mlp.up_proj.weight"),
            n_ff,
            embd,
            mode.primary_dtype(embd),
        )?;
        push_quant_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_down.weight"),
            format!("{lp}mlp.down_proj.weight"),
            embd,
            n_ff,
            mode.primary_dtype(n_ff),
        )?;
    }

    // Strict audit: guarantee 0 unmapped / silently dropped safetensors!
    if consumed.len() != st.tensors.len() {
        let mut unmapped: Vec<&str> = st
            .tensors
            .keys()
            .filter(|k| !consumed.contains(*k))
            .map(|s| s.as_str())
            .collect();
        unmapped.sort_unstable();
        return Err(format!(
            "DFlash2 safetensors has {} unmapped tensor(s): {:?}",
            unmapped.len(),
            unmapped
        ));
    }

    Ok(emits)
}

fn pack_inkling_dflash2_safetensors(cfg: &InklingDFlash2PackConfig) -> Result<PathBuf, String> {
    let t0 = Instant::now();
    let (model_dir, st_path) = resolve_inkling_input_paths(&cfg.input)?;
    let (parsed_cfg, kvs) = parse_inkling_dflash2_config_and_metadata(&model_dir, cfg.mode)?;
    let st = SafetensorsFile::open(&st_path)?;
    let emits = plan_inkling_dflash2_safetensors(&st, &parsed_cfg, cfg.mode)?;

    let mut by_dtype: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut total_dst_bytes = 0usize;
    for e in &emits {
        total_dst_bytes += e.dst_nbytes;
        let entry = by_dtype.entry(e.dst_dtype.name()).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += e.dst_nbytes;
    }

    eprintln!(
        "[abyss-pack:inkling-dflash2] input={} ({} layers, {} tensors, targets={:?}) -> {} ({:.2} MiB / {:.2} MB, threads={})",
        st_path.display(),
        parsed_cfg.n_layers,
        emits.len(),
        parsed_cfg.target_layer_ids,
        cfg.mode.format_tag(),
        total_dst_bytes as f64 / (1024.0 * 1024.0),
        total_dst_bytes as f64 / 1e6,
        cfg.threads,
    );
    for (name, (cnt, bytes)) in &by_dtype {
        eprintln!(
            "  dtype {:14}: {:4} tensors | {:8.2} MiB ({:6.2} MB)",
            name,
            cnt,
            *bytes as f64 / (1024.0 * 1024.0),
            *bytes as f64 / 1e6
        );
    }

    if cfg.dry_run {
        return Ok(cfg.output.clone());
    }

    if let Some(parent) = cfg.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
        }
    }

    // Build GGUF v3 header
    let mut hdr = Vec::with_capacity(64 * 1024);
    hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(emits.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        write_kv_entry(&mut hdr, k, v);
    }
    let mut offsets = Vec::with_capacity(emits.len());
    let mut cur_off = 0usize;
    for e in &emits {
        cur_off = align_up(cur_off, GGUF_ALIGNMENT);
        offsets.push(cur_off);
        cur_off += e.dst_nbytes;
    }
    for (e, &off) in emits.iter().zip(offsets.iter()) {
        hdr.extend_from_slice(&(e.gguf_name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(e.gguf_name.as_bytes());
        hdr.extend_from_slice(&(e.gguf_dims.len() as u32).to_le_bytes());
        for &d in &e.gguf_dims {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&(e.dst_dtype as u32).to_le_bytes());
        hdr.extend_from_slice(&(off as u64).to_le_bytes());
    }
    let aligned_hdr_len = align_up(hdr.len(), GGUF_ALIGNMENT);
    hdr.resize(aligned_hdr_len, 0);

    let file = File::create(&cfg.output)
        .map_err(|e| format!("failed to create {}: {}", cfg.output.display(), e))?;
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);
    writer
        .write_all(&hdr)
        .map_err(|e| format!("header write failed: {}", e))?;

    let zeros = [0u8; GGUF_ALIGNMENT];
    let mut data_pos = 0usize;
    for (e, &target_off) in emits.iter().zip(offsets.iter()) {
        if target_off > data_pos {
            writer
                .write_all(&zeros[..target_off - data_pos])
                .map_err(|err| format!("padding write failed: {}", err))?;
            data_pos = target_off;
        }
        stream_emit_inkling_tensor(&st, e, cfg.threads, &mut writer)?;
        data_pos += e.dst_nbytes;
    }
    writer
        .flush()
        .map_err(|e| format!("flush failed on {}: {}", cfg.output.display(), e))?;

    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "[abyss-pack:inkling-dflash2] DONE {} in {:.2}s ({:.2} GB/s)",
        cfg.output.display(),
        elapsed,
        (total_dst_bytes as f64 / 1e9) / elapsed.max(1e-6),
    );
    Ok(cfg.output.clone())
}

// ============================================================================
// Direct RadixArk/Qwen4-35B-A3B-Dflash2 Safetensors -> Canonical `dflash` GGUF
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen4DFlash2Mode {
    /// Flagship default: `Q8_0` for all 2D projection matrices & selector codebooks,
    /// lossless `F32` for all 1D norms (raw `w`, NEVER `1+w`) & 3D `base_kernel`.
    Q8,
    /// `ABYSS_Q5_128Z6 (105)` for primary 5L `q/o/gate/up/down/fc/conv_proj`,
    /// protected `Q8_0` for `candidate_selector.*` & `k/v_proj`, lossless `F32` for norms & `base_kernel`.
    Q5,
    /// Lossless exact PyTorch parity: all 2D weights `BF16`, all 1D norms (raw `w`) & 3D `base_kernel` `F32`.
    Bf16,
}

impl Qwen4DFlash2Mode {
    fn from_preset_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "q8"
            | "q8_0"
            | "qwen4-dflash2-q8"
            | "qwen4_dflash2_q8"
            | "qwen4-dflash2-q8_0"
            | "qwen4_dflash2_q8_0" => Some(Self::Q8),
            "q5"
            | "q5-128z6"
            | "q5_128z6"
            | "qwen4-dflash2-q5"
            | "qwen4_dflash2_q5" => Some(Self::Q5),
            "bf16" | "qwen4-dflash2-bf16" | "qwen4_dflash2_bf16" => Some(Self::Bf16),
            _ => None,
        }
    }

    fn from_explicit_format_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "qwen4-dflash2-q8"
            | "qwen4_dflash2_q8"
            | "qwen4-dflash2-q8_0"
            | "qwen4_dflash2_q8_0" => Some(Self::Q8),
            "qwen4-dflash2-q5" | "qwen4_dflash2_q5" => Some(Self::Q5),
            "qwen4-dflash2-bf16" | "qwen4_dflash2_bf16" => Some(Self::Bf16),
            _ => None,
        }
    }

    fn format_tag(self) -> &'static str {
        match self {
            Self::Q8 => "QWEN4_DFLASH2_Q8_0",
            Self::Q5 => "QWEN4_DFLASH2_Q5",
            Self::Bf16 => "QWEN4_DFLASH2_BF16",
        }
    }

    #[inline]
    fn primary_dtype(self, n_cols: usize) -> GgmlType {
        match self {
            Self::Q8 => GgmlType::Q8_0,
            Self::Q5 => {
                if n_cols % 128 == 0 {
                    GgmlType::AbyssQ5_128Z6
                } else {
                    GgmlType::AbyssQ5G32
                }
            }
            Self::Bf16 => GgmlType::BF16,
        }
    }

    #[inline]
    fn protected_dtype(self) -> GgmlType {
        match self {
            Self::Q8 | Self::Q5 => GgmlType::Q8_0,
            Self::Bf16 => GgmlType::BF16,
        }
    }
}

struct Qwen4DFlash2PackConfig {
    input: PathBuf,
    output: PathBuf,
    mode: Qwen4DFlash2Mode,
    threads: usize,
    dry_run: bool,
}

struct Qwen4DFlash2ParsedConfig {
    n_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    vocab_size: usize,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    rope_theta: f32,
    is_causal: bool,
    use_gemma_norm: bool,
    target_layer_ids: Vec<usize>,
}

/// Detects whether `path` is a HuggingFace `RadixArk/Qwen4-35B-A3B-Dflash2` directory:
/// `architectures == ["DFlash2DraftModel"]`, `hidden_size == 2048`, and
/// `dflash_config.target_layer_ids == [19, 23, 27, 31, 35]`.
fn is_qwen4_dflash2_hf_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let cfg_path = path.join("config.json");
    let Ok(cfg_str) = fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(root) = parse_json(&cfg_str) else {
        return false;
    };
    let Some(archs) = root.get("architectures").and_then(|v| v.as_array()) else {
        return false;
    };
    if archs.len() != 1 || archs[0].as_str() != Some("DFlash2DraftModel") {
        return false;
    }
    if root.get("hidden_size").and_then(|v| v.as_usize()) != Some(2048) {
        return false;
    }
    let Some(tids) = root
        .get("dflash_config")
        .and_then(|dc| dc.get("target_layer_ids"))
        .and_then(|v| v.as_array())
    else {
        return false;
    };
    let parsed_tids: Option<Vec<usize>> = tids.iter().map(|v| v.as_usize()).collect();
    parsed_tids.as_deref() == Some(&[19, 23, 27, 31, 35])
}

fn resolve_qwen4_dflash2_input_paths(input: &Path) -> Result<(PathBuf, PathBuf), String> {
    if input.is_dir() {
        let primary = input.join("model.safetensors");
        let st = if primary.is_file() {
            primary
        } else {
            input.join("model-00001-of-00001.safetensors")
        };
        if !st.is_file() {
            return Err(format!(
                "No model.safetensors or model-00001-of-00001.safetensors found in {}",
                input.display()
            ));
        }
        Ok((input.to_path_buf(), st))
    } else if input.is_file() {
        let dir = input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        Ok((dir, input.to_path_buf()))
    } else {
        Err(format!("Input path does not exist: {}", input.display()))
    }
}

fn parse_qwen4_dflash2_config_and_metadata(
    dir: &Path,
    mode: Qwen4DFlash2Mode,
) -> Result<(Qwen4DFlash2ParsedConfig, BTreeMap<String, GgufValue>), String> {
    let cfg_path = dir.join("config.json");
    let cfg_str = fs::read_to_string(&cfg_path)
        .map_err(|e| format!("Failed to read {}: {}", cfg_path.display(), e))?;
    let root = parse_json(&cfg_str)
        .map_err(|e| format!("Failed to parse {}: {}", cfg_path.display(), e))?;

    if let Some(archs) = root.get("architectures").and_then(|v| v.as_array()) {
        let has_dflash2 = archs
            .iter()
            .any(|a| a.as_str() == Some("DFlash2DraftModel"));
        if !has_dflash2 {
            return Err(format!(
                "{} architectures {:?} does not include 'DFlash2DraftModel'",
                cfg_path.display(),
                archs
            ));
        }
    }

    let dc = root
        .get("dflash_config")
        .ok_or_else(|| format!("{} missing 'dflash_config' object", cfg_path.display()))?;

    let req_u = |obj: &JsonValue, key: &str| -> Result<usize, String> {
        obj.get(key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| format!("config.json missing integer '{}'", key))
    };
    let req_f = |obj: &JsonValue, key: &str| -> Result<f32, String> {
        obj.get(key)
            .and_then(|v| v.as_f32())
            .ok_or_else(|| format!("config.json missing float '{}'", key))
    };

    let n_layers = req_u(&root, "num_hidden_layers")?;
    let hidden_size = req_u(&root, "hidden_size")?;
    let intermediate_size = req_u(&root, "intermediate_size")?;
    let n_head = req_u(&root, "num_attention_heads")?;
    let n_head_kv = req_u(&root, "num_key_value_heads")?;
    let head_dim = req_u(&root, "head_dim")?;
    let vocab_size = req_u(&root, "vocab_size")?;
    let context_length = root
        .get("max_position_embeddings")
        .and_then(|v| v.as_usize())
        .unwrap_or(1_048_576);
    let sliding_window = root
        .get("sliding_window")
        .and_then(|v| v.as_usize())
        .unwrap_or(2048);
    let rms_norm_eps = req_f(&root, "rms_norm_eps")?;
    let is_causal = root
        .get("is_causal")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let use_gemma_norm = root
        .get("use_gemma_norm")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if use_gemma_norm {
        return Err(
            "Unsupported Qwen4 DFlash2 config: use_gemma_norm=true (expected false, raw RMSNorm weights)"
                .to_string(),
        );
    }

    // CRITICAL: Qwen4-35B-A3B-Dflash2 uses rope_theta=1e7 (NOT 1e4!). Require explicit config value.
    let rope_theta = root
        .get("rope_parameters")
        .and_then(|rp| rp.get("rope_theta"))
        .or_else(|| root.get("rope_scaling").and_then(|rs| rs.get("rope_theta")))
        .or_else(|| root.get("rope_theta"))
        .and_then(|v| v.as_f32())
        .ok_or_else(|| "config.json missing 'rope_theta' (expected 10000000.0)".to_string())?;
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(format!("Invalid rope_theta {}", rope_theta));
    }
    let partial_rotary_factor = root
        .get("rope_parameters")
        .and_then(|rp| rp.get("partial_rotary_factor"))
        .or_else(|| {
            root.get("rope_scaling")
                .and_then(|rs| rs.get("partial_rotary_factor"))
        })
        .or_else(|| root.get("partial_rotary_factor"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1.0);
    let rope_dim = ((head_dim as f32) * partial_rotary_factor).round() as usize;

    let block_size = dc
        .get("block_size")
        .or_else(|| root.get("block_size"))
        .and_then(|v| v.as_usize())
        .ok_or_else(|| "config.json missing integer 'block_size'".to_string())?;
    let conv_kernel_size = req_u(dc, "conv_kernel_size")?;
    let conv_group_size = req_u(dc, "conv_group_size")?;
    if conv_group_size == 0 || hidden_size % conv_group_size != 0 {
        return Err(format!(
            "Invalid Qwen4 DFlash2 conv_group_size={} for hidden_size={}",
            conv_group_size, hidden_size
        ));
    }
    let selector_rank = req_u(dc, "selector_rank")?;
    let selector_top_k = req_u(dc, "selector_top_k")?;
    let mask_token_id = req_u(dc, "mask_token_id")?;
    let output_multiplier = dc
        .get("output_multiplier")
        .and_then(|v| v.as_f32())
        .unwrap_or(1.0);
    let selector_softcap = dc
        .get("final_logit_softcapping")
        .or_else(|| dc.get("selector_softcap"))
        .and_then(|v| v.as_f32())
        .unwrap_or(0.0);

    // Preserve `dflash_config.target_layer_ids` VERBATIM (0-based POST-layer outputs, no shift!).
    let target_layer_ids: Vec<usize> = dc
        .get("target_layer_ids")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "config.json missing dflash_config.target_layer_ids array".to_string())?
        .iter()
        .map(|v| {
            v.as_usize()
                .ok_or_else(|| "dflash_config.target_layer_ids contains non-integer".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if target_layer_ids.is_empty() {
        return Err("dflash_config.target_layer_ids must be non-empty".to_string());
    }
    for w in target_layer_ids.windows(2) {
        if w[0] >= w[1] {
            return Err(format!(
                "dflash_config.target_layer_ids must be strictly increasing, got {:?}",
                target_layer_ids
            ));
        }
    }
    let num_target_layers = dc
        .get("num_target_layers")
        .or_else(|| root.get("num_target_layers"))
        .and_then(|v| v.as_usize())
        .unwrap_or(40);

    let target_layer_vals: Vec<GgufValue> = target_layer_ids
        .iter()
        .map(|&id| GgufValue::U32(id as u32))
        .collect();

    let mut kvs: BTreeMap<String, GgufValue> = BTreeMap::new();
    kvs.insert("general.architecture".into(), GgufValue::String("dflash".into()));
    kvs.insert("general.type".into(), GgufValue::String("model".into()));
    kvs.insert(
        "general.name".into(),
        GgufValue::String("Qwen4-35B-A3B-DFlash2".into()),
    );
    kvs.insert(
        "general.alignment".into(),
        GgufValue::U32(GGUF_ALIGNMENT as u32),
    );
    kvs.insert(
        "abyss.quant_format".into(),
        GgufValue::String(mode.format_tag().into()),
    );

    // Canonical `dflash.*` metadata matching `pack_inkling_dflash2_safetensors` + Qwen4 DFlash2 keys.
    kvs.insert(
        "dflash.target_architecture".into(),
        GgufValue::String("qwen4moe".into()),
    );
    kvs.insert("dflash.block_count".into(), GgufValue::U32(n_layers as u32));
    kvs.insert(
        "dflash.context_length".into(),
        GgufValue::U32(context_length as u32),
    );
    kvs.insert(
        "dflash.embedding_length".into(),
        GgufValue::U32(hidden_size as u32),
    );
    kvs.insert(
        "dflash.feed_forward_length".into(),
        GgufValue::U32(intermediate_size as u32),
    );
    kvs.insert(
        "dflash.attention.head_count".into(),
        GgufValue::U32(n_head as u32),
    );
    kvs.insert(
        "dflash.attention.head_count_kv".into(),
        GgufValue::U32(n_head_kv as u32),
    );
    kvs.insert(
        "dflash.attention.key_length".into(),
        GgufValue::U32(head_dim as u32),
    );
    kvs.insert(
        "dflash.attention.value_length".into(),
        GgufValue::U32(head_dim as u32),
    );
    kvs.insert(
        "dflash.attention.layer_norm_rms_epsilon".into(),
        GgufValue::F32(rms_norm_eps),
    );
    kvs.insert(
        "dflash.attention.sliding_window".into(),
        GgufValue::U32(sliding_window as u32),
    );
    kvs.insert(
        "dflash.sliding_window".into(),
        GgufValue::U32(sliding_window as u32),
    );
    kvs.insert("dflash.rope.freq_base".into(), GgufValue::F32(rope_theta));
    kvs.insert("dflash.rope_theta".into(), GgufValue::F32(rope_theta));
    kvs.insert(
        "dflash.rope.dimension_count".into(),
        GgufValue::U32(rope_dim as u32),
    );
    kvs.insert("dflash.is_causal".into(), GgufValue::Bool(is_causal));
    kvs.insert(
        "dflash.use_gemma_norm".into(),
        GgufValue::Bool(use_gemma_norm),
    );
    kvs.insert("dflash.block_size".into(), GgufValue::U32(block_size as u32));
    kvs.insert(
        "dflash.conv_kernel_size".into(),
        GgufValue::U32(conv_kernel_size as u32),
    );
    kvs.insert(
        "dflash.conv_group_size".into(),
        GgufValue::U32(conv_group_size as u32),
    );
    kvs.insert(
        "dflash.selector_rank".into(),
        GgufValue::U32(selector_rank as u32),
    );
    kvs.insert(
        "dflash.selector_top_k".into(),
        GgufValue::U32(selector_top_k as u32),
    );
    kvs.insert(
        "dflash.output_multiplier".into(),
        GgufValue::F32(output_multiplier),
    );
    kvs.insert(
        "dflash.selector_softcap".into(),
        GgufValue::F32(selector_softcap),
    );
    kvs.insert(
        "dflash.final_logit_softcapping".into(),
        GgufValue::F32(selector_softcap),
    );
    kvs.insert(
        "dflash.target_layers".into(),
        GgufValue::Array(target_layer_vals.clone()),
    );
    kvs.insert(
        "dflash.target_layer_ids".into(),
        GgufValue::Array(target_layer_vals),
    );
    kvs.insert(
        "dflash.num_target_layers".into(),
        GgufValue::U32(num_target_layers as u32),
    );
    kvs.insert("dflash.vocab_size".into(), GgufValue::U32(vocab_size as u32));
    kvs.insert(
        "dflash.mask_token_id".into(),
        GgufValue::U32(mask_token_id as u32),
    );
    kvs.insert(
        "tokenizer.ggml.mask_token_id".into(),
        GgufValue::U32(mask_token_id as u32),
    );

    Ok((
        Qwen4DFlash2ParsedConfig {
            n_layers,
            hidden_size,
            intermediate_size,
            n_head,
            n_head_kv,
            head_dim,
            vocab_size,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            rope_theta,
            is_causal,
            use_gemma_norm,
            target_layer_ids,
        },
        kvs,
    ))
}

fn plan_qwen4_dflash2_safetensors(
    st: &SafetensorsFile,
    cfg: &Qwen4DFlash2ParsedConfig,
    mode: Qwen4DFlash2Mode,
) -> Result<Vec<InklingTensorEmit>, String> {
    let embd = cfg.hidden_size;
    let n_ff = cfg.intermediate_size;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let fc_in_dim = cfg.target_layer_ids.len() * embd;
    let conv_k = cfg.conv_kernel_size;
    let conv_proj_dim = 2 * conv_k * (embd / cfg.conv_group_size);
    let sel_rank = cfg.selector_rank;
    let vocab = cfg.vocab_size;

    let prefix = if st.tensors.contains_key("model.fc.weight") {
        "model."
    } else {
        ""
    };

    let expected_total = 6 + 15 * cfg.n_layers;
    let mut emits: Vec<InklingTensorEmit> = Vec::with_capacity(expected_total);
    let mut consumed: std::collections::HashSet<String> =
        std::collections::HashSet::with_capacity(expected_total);

    let push_2d = |emits: &mut Vec<InklingTensorEmit>,
                   consumed: &mut std::collections::HashSet<String>,
                   gguf_name: String,
                   src_name: String,
                   expected_rows: usize,
                   expected_cols: usize,
                   dst_dtype: GgmlType|
     -> Result<(), String> {
        let (e, _) = st.get(&src_name)?;
        if e.shape != [expected_rows, expected_cols] {
            return Err(format!(
                "Qwen4 DFlash2 tensor '{}' shape {:?} != expected [{}, {}]",
                src_name, e.shape, expected_rows, expected_cols
            ));
        }
        let _ = e.dtype.as_ggml_float()?;
        let dst_nbytes = dst_dtype.row_bytes(expected_cols) * expected_rows;
        consumed.insert(src_name.clone());
        let op = if dst_dtype == GgmlType::BF16 && e.dtype == StDtype::BF16 {
            InklingTensorOp::CopyVerbatim { src_name }
        } else {
            InklingTensorOp::QuantizeFloatRows {
                src_name,
                n_cols: expected_cols,
                n_rows: expected_rows,
            }
        };
        emits.push(InklingTensorEmit {
            gguf_name,
            gguf_dims: vec![expected_cols, expected_rows],
            dst_dtype,
            dst_nbytes,
            op,
        });
        Ok(())
    };

    // Lossless F32 cast preserving RAW `w` (NEVER `1+w`!) for all 1D norms & 3D `base_kernel`.
    let push_raw_f32 = |emits: &mut Vec<InklingTensorEmit>,
                        consumed: &mut std::collections::HashSet<String>,
                        gguf_name: String,
                        src_name: String,
                        expected_st_shape: &[usize]|
     -> Result<(), String> {
        let (e, _) = st.get(&src_name)?;
        if e.shape.as_slice() != expected_st_shape {
            return Err(format!(
                "Qwen4 DFlash2 tensor '{}' shape {:?} != expected {:?}",
                src_name, e.shape, expected_st_shape
            ));
        }
        let _ = e.dtype.as_ggml_float()?;
        let n_elems: usize = e.shape.iter().copied().product();
        let mut gguf_dims = e.shape.clone();
        gguf_dims.reverse();
        consumed.insert(src_name.clone());
        emits.push(InklingTensorEmit {
            gguf_name,
            gguf_dims,
            dst_dtype: GgmlType::F32,
            dst_nbytes: n_elems * 4,
            op: if e.dtype == StDtype::F32 {
                InklingTensorOp::CopyVerbatim { src_name }
            } else {
                InklingTensorOp::CastToF32 { src_name }
            },
        });
        Ok(())
    };

    // 1. Global tensors (6 tensors)
    push_2d(
        &mut emits,
        &mut consumed,
        "fc.weight".into(),
        format!("{prefix}fc.weight"),
        embd,
        fc_in_dim,
        mode.primary_dtype(fc_in_dim),
    )?;
    // Norms -> lossless F32 (RAW `w`, NEVER `1+w`!)
    push_raw_f32(
        &mut emits,
        &mut consumed,
        "enc.output_norm.weight".into(),
        format!("{prefix}hidden_norm.weight"),
        &[embd],
    )?;
    push_raw_f32(
        &mut emits,
        &mut consumed,
        "output_norm.weight".into(),
        format!("{prefix}norm.weight"),
        &[embd],
    )?;
    // Candidate selector hidden projection & rank-256 codebooks -> protected Q8_0 (or BF16 in bf16 preset)
    push_2d(
        &mut emits,
        &mut consumed,
        "selector_hidden.weight".into(),
        format!("{prefix}candidate_selector.hidden_projection.weight"),
        sel_rank,
        embd,
        mode.protected_dtype(),
    )?;
    push_2d(
        &mut emits,
        &mut consumed,
        "selector_predecessor.weight".into(),
        format!("{prefix}candidate_selector.predecessor_codebook"),
        vocab,
        sel_rank,
        mode.protected_dtype(),
    )?;
    push_2d(
        &mut emits,
        &mut consumed,
        "selector_successor.weight".into(),
        format!("{prefix}candidate_selector.successor_codebook"),
        vocab,
        sel_rank,
        mode.protected_dtype(),
    )?;

    // 2. Per-layer tensors (`15 * n_layers` = 75 tensors for 5L; total = 81)
    for i in 0..cfg.n_layers {
        let lp = format!("{prefix}layers.{i}.");

        // Norms (RAW `w`, NEVER `1+w`!) & dynamic conv base kernels -> lossless F32
        push_raw_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_norm.weight"),
            format!("{lp}input_layernorm.weight"),
            &[embd],
        )?;
        push_raw_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_norm.weight"),
            format!("{lp}post_attention_layernorm.weight"),
            &[embd],
        )?;
        push_raw_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_q_norm.weight"),
            format!("{lp}self_attn.q_norm.weight"),
            &[cfg.head_dim],
        )?;
        push_raw_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_k_norm.weight"),
            format!("{lp}self_attn.k_norm.weight"),
            &[cfg.head_dim],
        )?;
        // Row-major `[2, conv_k, embd]` -> GGUF `[embd, conv_k, 2]` (no transpose; matches `qwen4_dflash_conv2`).
        push_raw_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_conv_base"),
            format!("{lp}attention_conv.base_kernel"),
            &[2, conv_k, embd],
        )?;
        push_raw_f32(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_conv_base"),
            format!("{lp}mlp_conv.base_kernel"),
            &[2, conv_k, embd],
        )?;

        // Dynamic conv projections -> primary dtype
        push_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_conv_proj.weight"),
            format!("{lp}attention_conv.kernel_projection.weight"),
            conv_proj_dim,
            embd,
            mode.primary_dtype(embd),
        )?;
        push_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_conv_proj.weight"),
            format!("{lp}mlp_conv.kernel_projection.weight"),
            conv_proj_dim,
            embd,
            mode.primary_dtype(embd),
        )?;

        // Attention Q/O -> primary dtype; small K/V `[256, 2048]` -> protected Q8_0 (or BF16 in bf16 preset)
        push_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_q.weight"),
            format!("{lp}self_attn.q_proj.weight"),
            q_dim,
            embd,
            mode.primary_dtype(embd),
        )?;
        push_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_k.weight"),
            format!("{lp}self_attn.k_proj.weight"),
            kv_dim,
            embd,
            mode.protected_dtype(),
        )?;
        push_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_v.weight"),
            format!("{lp}self_attn.v_proj.weight"),
            kv_dim,
            embd,
            mode.protected_dtype(),
        )?;
        push_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.attn_output.weight"),
            format!("{lp}self_attn.o_proj.weight"),
            embd,
            q_dim,
            mode.primary_dtype(q_dim),
        )?;

        // SwiGLU MLP -> primary dtype
        push_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_gate.weight"),
            format!("{lp}mlp.gate_proj.weight"),
            n_ff,
            embd,
            mode.primary_dtype(embd),
        )?;
        push_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_up.weight"),
            format!("{lp}mlp.up_proj.weight"),
            n_ff,
            embd,
            mode.primary_dtype(embd),
        )?;
        push_2d(
            &mut emits,
            &mut consumed,
            format!("blk.{i}.ffn_down.weight"),
            format!("{lp}mlp.down_proj.weight"),
            embd,
            n_ff,
            mode.primary_dtype(n_ff),
        )?;
    }

    // Strict 81/81 (6 + 15*L) zero-unmapped-tensor audit!
    if emits.len() != expected_total || consumed.len() != expected_total {
        return Err(format!(
            "Qwen4 DFlash2 tensor count mismatch: planned={} consumed={} expected={}",
            emits.len(),
            consumed.len(),
            expected_total
        ));
    }
    if consumed.len() != st.tensors.len() {
        let mut unmapped: Vec<&str> = st
            .tensors
            .keys()
            .filter(|k| !consumed.contains(*k))
            .map(|s| s.as_str())
            .collect();
        unmapped.sort_unstable();
        return Err(format!(
            "Qwen4 DFlash2 safetensors has {} unmapped tensor(s): {:?}",
            unmapped.len(),
            unmapped
        ));
    }

    Ok(emits)
}

fn pack_qwen4_dflash2_safetensors(cfg: &Qwen4DFlash2PackConfig) -> Result<PathBuf, String> {
    let t0 = Instant::now();
    let (model_dir, st_path) = resolve_qwen4_dflash2_input_paths(&cfg.input)?;
    let (parsed_cfg, kvs) = parse_qwen4_dflash2_config_and_metadata(&model_dir, cfg.mode)?;
    let st = SafetensorsFile::open(&st_path)?;
    let emits = plan_qwen4_dflash2_safetensors(&st, &parsed_cfg, cfg.mode)?;

    let mut by_dtype: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut total_dst_bytes = 0usize;
    for e in &emits {
        total_dst_bytes += e.dst_nbytes;
        let entry = by_dtype.entry(e.dst_dtype.name()).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += e.dst_nbytes;
    }

    eprintln!(
        "[abyss-pack:qwen4-dflash2] input={} ({} layers, {}/{} tensors mapped, targets={:?}, rope_theta={}, is_causal={}, gemma_norm={}) -> {} ({:.2} MiB / {:.2} MB, threads={})",
        st_path.display(),
        parsed_cfg.n_layers,
        emits.len(),
        st.tensors.len(),
        parsed_cfg.target_layer_ids,
        parsed_cfg.rope_theta,
        parsed_cfg.is_causal,
        parsed_cfg.use_gemma_norm,
        cfg.mode.format_tag(),
        total_dst_bytes as f64 / (1024.0 * 1024.0),
        total_dst_bytes as f64 / 1e6,
        cfg.threads,
    );
    for (name, (cnt, bytes)) in &by_dtype {
        eprintln!(
            "  dtype {:14}: {:4} tensors | {:8.2} MiB ({:6.2} MB)",
            name,
            cnt,
            *bytes as f64 / (1024.0 * 1024.0),
            *bytes as f64 / 1e6
        );
    }

    if cfg.dry_run {
        return Ok(cfg.output.clone());
    }

    if let Some(parent) = cfg.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
        }
    }

    // Build GGUF v3 header
    let mut hdr = Vec::with_capacity(64 * 1024);
    hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(emits.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        write_kv_entry(&mut hdr, k, v);
    }
    let mut offsets = Vec::with_capacity(emits.len());
    let mut cur_off = 0usize;
    for e in &emits {
        cur_off = align_up(cur_off, GGUF_ALIGNMENT);
        offsets.push(cur_off);
        cur_off += e.dst_nbytes;
    }
    for (e, &off) in emits.iter().zip(offsets.iter()) {
        hdr.extend_from_slice(&(e.gguf_name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(e.gguf_name.as_bytes());
        hdr.extend_from_slice(&(e.gguf_dims.len() as u32).to_le_bytes());
        for &d in &e.gguf_dims {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&(e.dst_dtype as u32).to_le_bytes());
        hdr.extend_from_slice(&(off as u64).to_le_bytes());
    }
    let aligned_hdr_len = align_up(hdr.len(), GGUF_ALIGNMENT);
    hdr.resize(aligned_hdr_len, 0);

    let file = File::create(&cfg.output)
        .map_err(|e| format!("failed to create {}: {}", cfg.output.display(), e))?;
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);
    writer
        .write_all(&hdr)
        .map_err(|e| format!("header write failed: {}", e))?;

    let zeros = [0u8; GGUF_ALIGNMENT];
    let mut data_pos = 0usize;
    for (e, &target_off) in emits.iter().zip(offsets.iter()) {
        if target_off > data_pos {
            writer
                .write_all(&zeros[..target_off - data_pos])
                .map_err(|err| format!("padding write failed: {}", err))?;
            data_pos = target_off;
        }
        stream_emit_inkling_tensor(&st, e, cfg.threads, &mut writer)?;
        data_pos += e.dst_nbytes;
    }
    writer
        .flush()
        .map_err(|e| format!("flush failed on {}: {}", cfg.output.display(), e))?;

    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "[abyss-pack:qwen4-dflash2] DONE {} in {:.2}s ({:.2} GB/s)",
        cfg.output.display(),
        elapsed,
        (total_dst_bytes as f64 / 1e9) / elapsed.max(1e-6),
    );
    Ok(cfg.output.clone())
}

// ============================================================================
// Direct Multi-Shard HuggingFace Safetensors -> Abyss GGUF v3 Packer for
// Qwen4-35B-A3B (`general.architecture = "qwen4moe"`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen4Preset {
    /// Lossless exact PyTorch parity target: all 2D/3D weights BF16, norms/scalars/conv1d F32, default PLE BF16.
    Bf16,
    /// High-precision Q8_0 backbone + MoE + LM head + embed, BF16 router/indexer/inject/alpha/beta, F32 norms/conv1d.
    Q8,
    /// Max-quality Abyss Q5-HQ: MoE `ABYSS_Q5_128Z6 (105)` (edge layers `0,1,2,38,39` -> `Q8_0`),
    /// dense attn/DeltaNet/HC/shexp/LM head/embed `Q8_0`, router/indexer/inject/alpha/beta `BF16`, norms/conv1d `F32`.
    Q5Hq,
    /// Fast high-quality Abyss Q4-HQ: mid MoE (`3..37`) `ABYSS_Q4_128Z6 (104)`, edge MoE (`0,1,2,38,39`) `ABYSS_Q5_128Z6 (105)`,
    /// dense attn/DeltaNet/HC/shexp/LM head `ABYSS_Q5_128Z6 (105)`, protected `attn_k`/`attn_v`/`ple_{key,value}`/`token_embd` `Q8_0`,
    /// router/indexer/inject/`ssm_{alpha,beta}` `BF16`, norms/scalars/conv1d `F32`.
    Q4Hq,
}

impl Qwen4Preset {
    fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "qwen4-bf16" | "qwen4_bf16" => Some(Self::Bf16),
            "qwen4-q8" | "qwen4_q8" | "qwen4-q8_0" | "qwen4_q8_0" => Some(Self::Q8),
            "qwen4-q5-hq" | "qwen4_q5_hq" | "qwen4-q5" | "qwen4_q5" => Some(Self::Q5Hq),
            "qwen4-q4-hq" | "qwen4_q4_hq" | "qwen4-q4" | "qwen4_q4" => Some(Self::Q4Hq),
            _ => None,
        }
    }

    fn from_short_str(s: &str) -> Option<Self> {
        if let Some(p) = Self::from_str(s) {
            return Some(p);
        }
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" => Some(Self::Bf16),
            "q8" | "q8_0" => Some(Self::Q8),
            "q5" | "q5-hq" | "q5_hq" => Some(Self::Q5Hq),
            "q4" | "q4-hq" | "q4_hq" => Some(Self::Q4Hq),
            _ => None,
        }
    }

    fn format_tag(self, q5_backbone: bool) -> &'static str {
        match self {
            Self::Bf16 => "QWEN4_BF16",
            Self::Q8 => "QWEN4_Q8",
            Self::Q5Hq => "QWEN4_Q5_HQ",
            Self::Q4Hq => {
                if q5_backbone {
                    "QWEN4_Q4_HQ"
                } else {
                    "QWEN4_Q4_UNIFORM"
                }
            }
        }
    }

    fn cli_name(self) -> &'static str {
        match self {
            Self::Bf16 => "qwen4-bf16",
            Self::Q8 => "qwen4-q8",
            Self::Q5Hq => "qwen4-q5-hq",
            Self::Q4Hq => "qwen4-q4-hq",
        }
    }

    fn default_ple_type(self) -> Qwen4PleType {
        match self {
            Self::Bf16 => Qwen4PleType::Bf16,
            Self::Q8 => Qwen4PleType::Q8_0,
            Self::Q5Hq | Self::Q4Hq => Qwen4PleType::Iq4Nl,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen4PleType {
    Iq4Nl,
    Q8_0,
    Bf16,
}

impl Qwen4PleType {
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "iq4_nl" | "iq4-nl" | "iq4nl" => Ok(Self::Iq4Nl),
            "q8_0" | "q8-0" | "q8" => Ok(Self::Q8_0),
            "bf16" => Ok(Self::Bf16),
            other => Err(format!(
                "Unsupported --ple-type '{}' (expected iq4_nl, q8_0, or bf16)",
                other
            )),
        }
    }

    fn as_ggml_type(self) -> GgmlType {
        match self {
            Self::Iq4Nl => GgmlType::IQ4_NL,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Bf16 => GgmlType::BF16,
        }
    }
}

#[derive(Debug, Clone)]
struct Qwen4PackConfig {
    input: PathBuf,
    output: PathBuf,
    preset: Qwen4Preset,
    ple_type: Qwen4PleType,
    pack_mtp: bool,
    q5_backbone: bool,
    upgrade_edge_layers: bool,
    keep_lm_head_q8: bool,
    isolate_ple_shard: bool,
    imatrix: Option<PathBuf>,
    shard_max_bytes: usize,
    threads: usize,
    dry_run: bool,
}

impl Qwen4PackConfig {
    #[inline]
    fn is_edge_layer(il: usize, n_layers: usize) -> bool {
        n_layers >= 6 && (il <= 2 || il + 2 >= n_layers)
    }

    #[inline]
    fn native_q4(n_cols: usize) -> GgmlType {
        if n_cols % 128 == 0 {
            GgmlType::AbyssQ4_128Z6
        } else {
            GgmlType::AbyssQ4G32
        }
    }

    #[inline]
    fn native_q5(n_cols: usize) -> GgmlType {
        if n_cols % 128 == 0 {
            GgmlType::AbyssQ5_128Z6
        } else {
            GgmlType::AbyssQ5G32
        }
    }

    #[inline]
    fn moe_dtype(&self, n_cols: usize, layer_idx: Option<usize>, n_layers: usize) -> GgmlType {
        let is_edge = self.upgrade_edge_layers
            && layer_idx
                .map(|il| Self::is_edge_layer(il, n_layers))
                .unwrap_or(false);
        match self.preset {
            Qwen4Preset::Bf16 => GgmlType::BF16,
            Qwen4Preset::Q8 => GgmlType::Q8_0,
            Qwen4Preset::Q5Hq => {
                if is_edge {
                    GgmlType::Q8_0
                } else {
                    Self::native_q5(n_cols)
                }
            }
            Qwen4Preset::Q4Hq => {
                if is_edge {
                    Self::native_q5(n_cols)
                } else {
                    Self::native_q4(n_cols)
                }
            }
        }
    }

    #[inline]
    fn backbone_dense_dtype(&self, n_cols: usize) -> GgmlType {
        match self.preset {
            Qwen4Preset::Bf16 => GgmlType::BF16,
            Qwen4Preset::Q8 | Qwen4Preset::Q5Hq => GgmlType::Q8_0,
            Qwen4Preset::Q4Hq => {
                if self.q5_backbone {
                    Self::native_q5(n_cols)
                } else {
                    Self::native_q4(n_cols)
                }
            }
        }
    }

    #[inline]
    fn lm_head_dtype(&self, n_cols: usize) -> GgmlType {
        match self.preset {
            Qwen4Preset::Bf16 => GgmlType::BF16,
            Qwen4Preset::Q8 | Qwen4Preset::Q5Hq => GgmlType::Q8_0,
            Qwen4Preset::Q4Hq => {
                if self.keep_lm_head_q8 {
                    GgmlType::Q8_0
                } else {
                    self.backbone_dense_dtype(n_cols)
                }
            }
        }
    }

    #[inline]
    fn protected_q8_dtype(&self) -> GgmlType {
        match self.preset {
            Qwen4Preset::Bf16 => GgmlType::BF16,
            Qwen4Preset::Q8 | Qwen4Preset::Q5Hq | Qwen4Preset::Q4Hq => GgmlType::Q8_0,
        }
    }
}

/// Detects whether `path` is a HuggingFace `Qwen4MoeForConditionalGeneration` / `qwen4_moe` checkpoint directory.
fn is_qwen4_hf_dir(path: &Path) -> bool {
    let dir = if path.is_dir() {
        path
    } else if path.is_file()
        && path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.ends_with(".index.json"))
            .unwrap_or(false)
    {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
    } else {
        return false;
    };
    let cfg_path = dir.join("config.json");
    let Ok(cfg_str) = fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(root) = parse_json(&cfg_str) else {
        return false;
    };
    if matches!(
        root.get("model_type").and_then(|v| v.as_str()),
        Some("qwen4_moe" | "qwen4_moe_text")
    ) {
        return true;
    }
    if matches!(
        root.get("text_config")
            .and_then(|tc| tc.get("model_type"))
            .and_then(|v| v.as_str()),
        Some("qwen4_moe_text")
    ) {
        return true;
    }
    if let Some(archs) = root.get("architectures").and_then(|v| v.as_array()) {
        for a in archs {
            if matches!(
                a.as_str(),
                Some("Qwen4MoeForConditionalGeneration" | "Qwen4MoeForCausalLM")
            ) {
                return true;
            }
        }
    }
    false
}

struct Qwen4ParsedConfig {
    lm_prefix: String,
    hidden_size: usize,
    n_layers: usize,
    vocab_size: usize,
    tie_word_embeddings: bool,
    recurrent_layers: Vec<bool>,
    hc_count: usize,
    hc_lowrank: usize,
    dn_k_heads: usize,
    dn_v_heads: usize,
    dn_head_k_dim: usize,
    dn_head_v_dim: usize,
    dn_conv_kernel: usize,
    qsa_q_heads: usize,
    qsa_kv_heads: usize,
    qsa_head_dim: usize,
    idx_n_heads: usize,
    idx_kv_heads: usize,
    idx_head_dim: usize,
    n_experts: usize,
    moe_ff: usize,
    shexp_ff: usize,
    ple_layers: Vec<usize>,
    ple_ngram_size: usize,
    ple_heads_per_ngram: usize,
    ple_head_dim: usize,
    ple_conv_kernel: usize,
    ple_split_parts: usize,
    ple_head_offsets: Vec<u64>,
    ple_head_vocab_sizes: Vec<u64>,
    mtp_layers: usize,
}

fn parse_qwen4_config_and_metadata(
    dir: &Path,
    st_dir: &mut MultiSafetensorsDir,
    cfg: &Qwen4PackConfig,
) -> Result<(Qwen4ParsedConfig, BTreeMap<String, GgufValue>), String> {
    let cfg_path = dir.join("config.json");
    let cfg_str = fs::read_to_string(&cfg_path)
        .map_err(|e| format!("Failed to read {}: {}", cfg_path.display(), e))?;
    let root = parse_json(&cfg_str)
        .map_err(|e| format!("Failed to parse {}: {}", cfg_path.display(), e))?;
    let tc = root.get("text_config").unwrap_or(&root);

    let req_u = |obj: &JsonValue, key: &str| -> Result<usize, String> {
        obj.get(key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| format!("config.json missing integer '{}'", key))
    };

    let lm_prefix = if st_dir.contains("model.language_model.embed_tokens.weight") {
        "model.language_model.".to_string()
    } else if st_dir.contains("model.embed_tokens.weight") {
        "model.".to_string()
    } else {
        return Err(
            "Safetensors missing 'model.language_model.embed_tokens.weight' or 'model.embed_tokens.weight'"
                .to_string(),
        );
    };

    let hidden_size = req_u(tc, "hidden_size")?;
    let n_layers = req_u(tc, "num_hidden_layers")?;
    let vocab_size = req_u(tc, "vocab_size")?;
    let context_length = tc
        .get("max_position_embeddings")
        .and_then(|v| v.as_usize())
        .unwrap_or(1_048_576);
    let full_attention_interval = tc
        .get("full_attention_interval")
        .and_then(|v| v.as_usize())
        .unwrap_or(4);
    let rms_norm_eps = tc
        .get("rms_norm_eps")
        .and_then(|v| v.as_f32())
        .unwrap_or(1e-6);
    let tie_word_embeddings = tc
        .get("tie_word_embeddings")
        .or_else(|| root.get("tie_word_embeddings"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let recurrent_layers: Vec<bool> = if let Some(arr) =
        tc.get("layer_types").and_then(|v| v.as_array())
    {
        if arr.len() != n_layers {
            return Err(format!(
                "config.json layer_types len {} != num_hidden_layers {}",
                arr.len(),
                n_layers
            ));
        }
        arr.iter()
            .map(|v| match v.as_str() {
                Some("linear_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                other => Err(format!("Unsupported layer_type {:?}", other)),
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        (0..n_layers)
            .map(|il| (il + 1) % full_attention_interval != 0)
            .collect()
    };

    let hc_count = tc
        .get("hc_count")
        .and_then(|v| v.as_usize())
        .unwrap_or(4);
    let hc_lowrank = tc
        .get("hc_lowrank")
        .and_then(|v| v.as_usize())
        .unwrap_or(256);

    let dn_k_heads = req_u(tc, "linear_num_key_heads")?;
    let dn_v_heads = req_u(tc, "linear_num_value_heads")?;
    let dn_head_k_dim = req_u(tc, "linear_key_head_dim")?;
    let dn_head_v_dim = tc
        .get("linear_value_head_dim")
        .and_then(|v| v.as_usize())
        .unwrap_or(dn_head_k_dim);
    if dn_head_k_dim != dn_head_v_dim {
        return Err(format!(
            "linear_key_head_dim ({}) != linear_value_head_dim ({})",
            dn_head_k_dim, dn_head_v_dim
        ));
    }
    let dn_conv_kernel = tc
        .get("linear_conv_kernel_dim")
        .and_then(|v| v.as_usize())
        .unwrap_or(4);
    let output_gate_type = tc
        .get("output_gate_type")
        .and_then(|v| v.as_str())
        .unwrap_or("sigmoid")
        .to_string();

    let qsa_q_heads = req_u(tc, "num_attention_heads")?;
    let qsa_kv_heads = req_u(tc, "num_key_value_heads")?;
    let qsa_head_dim = req_u(tc, "head_dim")?;

    let rp = tc.get("rope_parameters");
    let partial_rotary_factor = rp
        .and_then(|r| r.get("partial_rotary_factor"))
        .or_else(|| tc.get("partial_rotary_factor"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.25);
    let qsa_n_rot = ((qsa_head_dim as f64) * partial_rotary_factor).round() as usize;
    let rope_theta = rp
        .and_then(|r| r.get("rope_theta"))
        .or_else(|| tc.get("rope_theta"))
        .and_then(|v| v.as_f32())
        .unwrap_or(10_000_000.0);
    let mut mrope_sections: Vec<i32> = rp
        .and_then(|r| r.get("mrope_section"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_i64().map(|x| x as i32))
                .collect()
        })
        .unwrap_or_else(|| vec![11, 11, 10]);
    while mrope_sections.len() < 4 {
        mrope_sections.push(0);
    }
    mrope_sections.truncate(4);

    let idx_n_heads = tc
        .get("indexer_n_heads")
        .and_then(|v| v.as_usize())
        .unwrap_or(4);
    let idx_kv_heads = tc
        .get("indexer_kv_heads")
        .and_then(|v| v.as_usize())
        .unwrap_or(1);
    let idx_head_dim = tc
        .get("indexer_head_dim")
        .and_then(|v| v.as_usize())
        .unwrap_or(128);
    let idx_compress_ratio = tc
        .get("indexer_compress_ratio")
        .and_then(|v| v.as_usize())
        .unwrap_or(4);
    let idx_budget = tc
        .get("indexer_budget")
        .and_then(|v| v.as_usize())
        .unwrap_or(2048);

    let compress_ratios: Vec<i32> = recurrent_layers
        .iter()
        .map(|&is_lin| if is_lin { 0 } else { idx_compress_ratio as i32 })
        .collect();

    let n_experts = req_u(tc, "num_experts")?;
    let n_experts_used = req_u(tc, "num_experts_per_tok")?;
    let moe_ff = req_u(tc, "moe_intermediate_size")?;
    let shexp_ff = tc
        .get("shared_expert_intermediate_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(moe_ff);

    // PLE: HF `ple_layer_ids` is 1-indexed (`[2]` -> 0-indexed `[1]`)!
    let ple_layers: Vec<usize> = tc
        .get("ple_layer_ids")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|v| {
                    let id1 = v
                        .as_usize()
                        .ok_or_else(|| "ple_layer_ids contains non-integer".to_string())?;
                    if id1 == 0 || id1 > n_layers {
                        return Err(format!(
                            "ple_layer_ids must be 1-indexed in [1, {}], got {}",
                            n_layers, id1
                        ));
                    }
                    Ok(id1 - 1)
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?
        .unwrap_or_default();

    let ple_ngram_size = tc
        .get("ngram_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(3);
    let ple_heads_per_ngram = tc
        .get("heads_per_ngram")
        .and_then(|v| v.as_usize())
        .unwrap_or(8);
    let ple_embed_dim = tc
        .get("ple_embed_dim")
        .and_then(|v| v.as_usize())
        .unwrap_or(hidden_size);
    let ple_conv_kernel = tc
        .get("ple_conv_kernel_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(4);
    let ple_split_parts = tc
        .get("split_ngram_parts")
        .and_then(|v| v.as_usize())
        .unwrap_or(128);
    let ple_eos_token_id = tc
        .get("eos_token_id")
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_array().and_then(|a| a.first()).and_then(|x| x.as_u64()))
        })
        .unwrap_or(248_044) as u32;
    let ple_image_token_id = root
        .get("image_token_id")
        .or_else(|| tc.get("image_token_id"))
        .and_then(|v| v.as_u64())
        .unwrap_or(248_056) as u32;

    let mut ple_head_dim = 0usize;
    let mut ple_layer_multipliers: Vec<u64> = Vec::new();
    let mut ple_head_offsets: Vec<u64> = Vec::new();
    let mut ple_head_vocab_sizes: Vec<u64> = Vec::new();

    if !ple_layers.is_empty() {
        let n_ple_heads = ple_ngram_size
            .saturating_sub(1)
            .checked_mul(ple_heads_per_ngram)
            .filter(|&h| h > 0)
            .ok_or_else(|| "Invalid PLE ngram_size / heads_per_ngram".to_string())?;
        if ple_embed_dim % n_ple_heads != 0 {
            return Err(format!(
                "ple_embed_dim ({}) not divisible by n_ple_heads ({})",
                ple_embed_dim, n_ple_heads
            ));
        }
        ple_head_dim = ple_embed_dim / n_ple_heads;

        // Read exact I64 buffers directly from the checkpoint!
        let ple_il = ple_layers[0];
        let pe = format!("{lm_prefix}layers.{ple_il}.ple.ple_embedding.");
        let to_u64_checked = |name: &str, vals: Vec<i64>| -> Result<Vec<u64>, String> {
            vals.into_iter()
                .map(|x| {
                    if x < 0 {
                        Err(format!("Negative value {} in '{}'", x, name))
                    } else {
                        Ok(x as u64)
                    }
                })
                .collect()
        };
        let mult_name = format!("{pe}layer_multipliers");
        let off_name = format!("{pe}ngram_heads_offsets");
        let vocab_name = format!("{pe}ngram_heads_vocab_sizes");
        ple_layer_multipliers = to_u64_checked(&mult_name, st_dir.read_i64_vec(&mult_name)?)?;
        ple_head_offsets = to_u64_checked(&off_name, st_dir.read_i64_vec(&off_name)?)?;
        ple_head_vocab_sizes = to_u64_checked(&vocab_name, st_dir.read_i64_vec(&vocab_name)?)?;

        if ple_layer_multipliers.len() != ple_ngram_size {
            return Err(format!(
                "'{}' len {} != ngram_size {}",
                mult_name,
                ple_layer_multipliers.len(),
                ple_ngram_size
            ));
        }
        if ple_head_offsets.len() != n_ple_heads || ple_head_vocab_sizes.len() != n_ple_heads {
            return Err(format!(
                "PLE offsets ({}) / vocab_sizes ({}) len != n_ple_heads ({})",
                ple_head_offsets.len(),
                ple_head_vocab_sizes.len(),
                n_ple_heads
            ));
        }
    }

    // MTP detection
    let cfg_mtp_layers = tc
        .get("mtp")
        .and_then(|m| m.get("num_hidden_layers"))
        .or_else(|| tc.get("mtp_num_hidden_layers"))
        .and_then(|v| v.as_usize())
        .unwrap_or(0);
    let mtp_present = st_dir.contains("mtp.pre_fc_norm_hidden.weight");
    let mtp_layers = if cfg.pack_mtp && mtp_present {
        cfg_mtp_layers.max(1)
    } else {
        0
    };
    let mtp_rope_theta = tc
        .get("mtp")
        .and_then(|m| m.get("rope_theta"))
        .and_then(|v| v.as_f32())
        .unwrap_or(rope_theta);

    // Build canonical GGUF metadata map (`general.architecture = "qwen4moe"`)
    let mut kvs: BTreeMap<String, GgufValue> = BTreeMap::new();
    let arch = "qwen4moe";
    let model_name = if n_layers == 40 && hidden_size == 2048 && n_experts == 256 {
        "Qwen4-35B-A3B"
    } else {
        "Qwen4-MoE"
    };
    kvs.insert("general.architecture".into(), GgufValue::String(arch.into()));
    kvs.insert("general.type".into(), GgufValue::String("model".into()));
    kvs.insert("general.name".into(), GgufValue::String(model_name.into()));
    kvs.insert(
        "general.alignment".into(),
        GgufValue::U32(GGUF_ALIGNMENT as u32),
    );
    kvs.insert(
        "abyss.quant_format".into(),
        GgufValue::String(cfg.preset.format_tag(cfg.q5_backbone).into()),
    );
    kvs.insert(
        "abyss.ple_dtype".into(),
        GgufValue::String(cfg.ple_type.as_ggml_type().name().into()),
    );
    kvs.insert(
        "abyss.source_format".into(),
        GgufValue::String("hf_safetensors".into()),
    );

    let put = |kvs: &mut BTreeMap<String, GgufValue>, suffix: &str, val: GgufValue| {
        kvs.insert(format!("{}.{}", arch, suffix), val);
    };

    put(&mut kvs, "block_count", GgufValue::U32(n_layers as u32));
    put(
        &mut kvs,
        "context_length",
        GgufValue::U32(context_length as u32),
    );
    put(
        &mut kvs,
        "embedding_length",
        GgufValue::U32(hidden_size as u32),
    );
    put(&mut kvs, "vocab_size", GgufValue::U32(vocab_size as u32));
    put(
        &mut kvs,
        "full_attention_interval",
        GgufValue::U32(full_attention_interval as u32),
    );
    put(
        &mut kvs,
        "attention.recurrent_layers",
        GgufValue::Array(recurrent_layers.iter().map(|&b| GgufValue::Bool(b)).collect()),
    );
    put(
        &mut kvs,
        "attention.layer_norm_rms_epsilon",
        GgufValue::F32(rms_norm_eps),
    );

    // Hyper-Connections
    put(
        &mut kvs,
        "hyper_connection.count",
        GgufValue::U32(hc_count as u32),
    );
    put(
        &mut kvs,
        "hyper_connection.low_rank",
        GgufValue::U32(hc_lowrank as u32),
    );

    // Gated DeltaNet (SSM) — direct HF `repeat_interleave(2)` layout (`kh = vh >> 1`), NO permutation!
    put(
        &mut kvs,
        "ssm.conv_kernel",
        GgufValue::U32(dn_conv_kernel as u32),
    );
    put(
        &mut kvs,
        "ssm.state_size",
        GgufValue::U32(dn_head_k_dim as u32),
    );
    put(
        &mut kvs,
        "ssm.group_count",
        GgufValue::U32(dn_k_heads as u32),
    );
    put(
        &mut kvs,
        "ssm.time_step_rank",
        GgufValue::U32(dn_v_heads as u32),
    );
    put(
        &mut kvs,
        "ssm.inner_size",
        GgufValue::U32((dn_v_heads * dn_head_v_dim) as u32),
    );
    put(
        &mut kvs,
        "ssm.v_head_layout",
        GgufValue::String("hf_interleaved".into()),
    );
    put(
        &mut kvs,
        "ssm.output_gate_type",
        GgufValue::String(output_gate_type),
    );

    // QSA Full Attention + RoPE + Lightning Indexer
    put(
        &mut kvs,
        "attention.head_count",
        GgufValue::U32(qsa_q_heads as u32),
    );
    put(
        &mut kvs,
        "attention.head_count_kv",
        GgufValue::U32(qsa_kv_heads as u32),
    );
    put(
        &mut kvs,
        "attention.key_length",
        GgufValue::U32(qsa_head_dim as u32),
    );
    put(
        &mut kvs,
        "attention.value_length",
        GgufValue::U32(qsa_head_dim as u32),
    );
    put(
        &mut kvs,
        "rope.dimension_count",
        GgufValue::U32(qsa_n_rot as u32),
    );
    put(&mut kvs, "rope.freq_base", GgufValue::F32(rope_theta));
    put(
        &mut kvs,
        "rope.dimension_sections",
        GgufValue::Array(mrope_sections.iter().map(|&x| GgufValue::I32(x)).collect()),
    );
    put(
        &mut kvs,
        "attention.indexer.head_count",
        GgufValue::U32(idx_n_heads as u32),
    );
    put(
        &mut kvs,
        "attention.indexer.head_count_kv",
        GgufValue::U32(idx_kv_heads as u32),
    );
    put(
        &mut kvs,
        "attention.indexer.key_length",
        GgufValue::U32(idx_head_dim as u32),
    );
    put(
        &mut kvs,
        "attention.indexer.top_k",
        GgufValue::U32(idx_budget as u32),
    );
    let cr_arr = GgufValue::Array(compress_ratios.iter().map(|&r| GgufValue::I32(r)).collect());
    put(&mut kvs, "attention.compress_ratios", cr_arr.clone());
    put(&mut kvs, "qsa.compress_ratios", cr_arr);

    // Sparse MoE + Shared Expert
    put(&mut kvs, "expert_count", GgufValue::U32(n_experts as u32));
    put(
        &mut kvs,
        "expert_used_count",
        GgufValue::U32(n_experts_used as u32),
    );
    put(
        &mut kvs,
        "expert_feed_forward_length",
        GgufValue::U32(moe_ff as u32),
    );
    put(
        &mut kvs,
        "expert_shared_feed_forward_length",
        GgufValue::U32(shexp_ff as u32),
    );

    // Per-Layer Embedding (PLE) metadata (0-indexed layer IDs!)
    if !ple_layers.is_empty() {
        let ple_layers_val =
            GgufValue::Array(ple_layers.iter().map(|&il| GgufValue::U32(il as u32)).collect());
        put(&mut kvs, "ple.layers", ple_layers_val.clone());
        put(&mut kvs, "ple.layer_ids", ple_layers_val);
        put(
            &mut kvs,
            "ple.ngram_size",
            GgufValue::U32(ple_ngram_size as u32),
        );
        put(
            &mut kvs,
            "ple.heads_per_ngram",
            GgufValue::U32(ple_heads_per_ngram as u32),
        );
        put(
            &mut kvs,
            "embedding_length_per_layer_input",
            GgufValue::U32(ple_head_dim as u32),
        );
        put(
            &mut kvs,
            "ple.conv_kernel",
            GgufValue::U32(ple_conv_kernel as u32),
        );
        put(
            &mut kvs,
            "ple.conv_dilation",
            GgufValue::U32(ple_conv_kernel.saturating_sub(1).max(1) as u32),
        );
        put(
            &mut kvs,
            "ple.eos_token_id",
            GgufValue::U32(ple_eos_token_id),
        );
        put(
            &mut kvs,
            "ple.image_token_id",
            GgufValue::U32(ple_image_token_id),
        );
        put(
            &mut kvs,
            "ple.layer_multipliers",
            GgufValue::Array(
                ple_layer_multipliers
                    .iter()
                    .map(|&v| GgufValue::U64(v))
                    .collect(),
            ),
        );
        put(
            &mut kvs,
            "ple.head_offsets",
            GgufValue::Array(
                ple_head_offsets
                    .iter()
                    .map(|&v| GgufValue::U64(v))
                    .collect(),
            ),
        );
        put(
            &mut kvs,
            "ple.head_vocab_sizes",
            GgufValue::Array(
                ple_head_vocab_sizes
                    .iter()
                    .map(|&v| GgufValue::U64(v))
                    .collect(),
            ),
        );
    }

    // Native MTP metadata
    put(
        &mut kvs,
        "mtp.layer_count",
        GgufValue::U32(mtp_layers as u32),
    );
    if mtp_layers > 0 {
        put(&mut kvs, "mtp.rope_theta", GgufValue::F32(mtp_rope_theta));
    }

    // Generation sampling defaults (`generation_config.json`)
    let mut gen_eos_id: u32 = 248_046;
    let mut gen_bos_id: u32 = tc
        .get("bos_token_id")
        .and_then(|v| v.as_u64())
        .unwrap_or(248_044) as u32;
    let gen_path = dir.join("generation_config.json");
    if gen_path.is_file() {
        if let Ok(gen_raw) = fs::read_to_string(&gen_path) {
            if let Ok(gen_doc) = parse_json(&gen_raw) {
                if let Some(temp) = gen_doc.get("temperature").and_then(|v| v.as_f32()) {
                    kvs.insert("general.sampling.temp".into(), GgufValue::F32(temp));
                }
                if let Some(top_p) = gen_doc.get("top_p").and_then(|v| v.as_f32()) {
                    kvs.insert("general.sampling.top_p".into(), GgufValue::F32(top_p));
                }
                if let Some(top_k) = gen_doc.get("top_k").and_then(|v| v.as_i64()) {
                    kvs.insert("general.sampling.top_k".into(), GgufValue::I32(top_k as i32));
                }
                if let Some(eos_v) = gen_doc.get("eos_token_id") {
                    if let Some(id) = eos_v.as_u64() {
                        gen_eos_id = id as u32;
                    } else if let Some(first) = eos_v
                        .as_array()
                        .and_then(|a| a.first())
                        .and_then(|v| v.as_u64())
                    {
                        gen_eos_id = first as u32;
                    }
                }
                if let Some(bos_id) = gen_doc.get("bos_token_id").and_then(|v| v.as_u64()) {
                    gen_bos_id = bos_id as u32;
                }
            }
        }
    }

    // Embed tokenizer from `tokenizer-compat/tokenizer.json` (fallback `tokenizer.json`)
    let tok_path = {
        let compat = dir.join("tokenizer-compat").join("tokenizer.json");
        if compat.is_file() {
            compat
        } else {
            dir.join("tokenizer.json")
        }
    };
    if tok_path.is_file() {
        embed_qwen4_tokenizer_json(&tok_path, vocab_size, gen_eos_id, gen_bos_id, &mut kvs)?;
    }

    // Embed chat template from `tokenizer-compat/chat_template.jinja` (fallback `chat_template.jinja`)
    let tpl_path = {
        let compat = dir.join("tokenizer-compat").join("chat_template.jinja");
        if compat.is_file() {
            compat
        } else {
            dir.join("chat_template.jinja")
        }
    };
    if tpl_path.is_file() {
        let tpl = fs::read_to_string(&tpl_path)
            .map_err(|e| format!("Failed to read {}: {}", tpl_path.display(), e))?;
        kvs.insert("tokenizer.chat_template".into(), GgufValue::String(tpl));
    }

    Ok((
        Qwen4ParsedConfig {
            lm_prefix,
            hidden_size,
            n_layers,
            vocab_size,
            tie_word_embeddings,
            recurrent_layers,
            hc_count,
            hc_lowrank,
            dn_k_heads,
            dn_v_heads,
            dn_head_k_dim,
            dn_head_v_dim,
            dn_conv_kernel,
            qsa_q_heads,
            qsa_kv_heads,
            qsa_head_dim,
            idx_n_heads,
            idx_kv_heads,
            idx_head_dim,
            n_experts,
            moe_ff,
            shexp_ff,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_head_dim,
            ple_conv_kernel,
            ple_split_parts,
            ple_head_offsets,
            ple_head_vocab_sizes,
            mtp_layers,
        },
        kvs,
    ))
}

fn embed_qwen4_tokenizer_json(
    tok_path: &Path,
    vocab_size: usize,
    eos_token_id: u32,
    bos_token_id: u32,
    kvs: &mut BTreeMap<String, GgufValue>,
) -> Result<(), String> {
    let tok_raw = fs::read_to_string(tok_path)
        .map_err(|e| format!("Failed to read {}: {}", tok_path.display(), e))?;
    let tok_doc = parse_json(&tok_raw)
        .map_err(|e| format!("Failed to parse {}: {}", tok_path.display(), e))?;
    let model = tok_doc
        .get("model")
        .ok_or_else(|| format!("{} missing 'model'", tok_path.display()))?;
    let vocab_obj = model
        .get("vocab")
        .and_then(|v| v.as_object())
        .ok_or_else(|| format!("{} missing 'model.vocab'", tok_path.display()))?;
    let added = tok_doc
        .get("added_tokens")
        .and_then(|v| v.as_array())
        .unwrap_or(&[]);

    // Unused padding slots (e.g. 248077..248320) use `token_type = 5` (UNUSED) matching llama.cpp & QwenTokenizer!
    let mut tokens: Vec<String> = (0..vocab_size).map(|id| format!("[PAD{}]", id)).collect();
    let mut types = vec![5i32; vocab_size];

    for (tok, id_val) in vocab_obj {
        if let Some(id) = id_val.as_usize() {
            if id < vocab_size {
                tokens[id] = tok.clone();
                types[id] = 1; // NORMAL
            }
        }
    }
    for item in added {
        let Some(id) = item.get("id").and_then(|v| v.as_usize()) else {
            continue;
        };
        let Some(content) = item.get("content").and_then(|v| v.as_str()) else {
            continue;
        };
        if id < vocab_size {
            tokens[id] = content.to_string();
            let is_sp = item.get("special").and_then(|v| v.as_bool()).unwrap_or(true);
            types[id] = if is_sp { 3 } else { 4 }; // 3 = CONTROL, 4 = USER_DEFINED
        }
    }

    let merges_arr = model
        .get("merges")
        .and_then(|v| v.as_array())
        .unwrap_or(&[]);
    let mut merges = Vec::with_capacity(merges_arr.len());
    for entry in merges_arr {
        match entry {
            JsonValue::String(s) => merges.push(GgufValue::String(s.clone())),
            JsonValue::Array(pair) if pair.len() == 2 => {
                if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                    merges.push(GgufValue::String(format!("{} {}", a, b)));
                }
            }
            _ => {}
        }
    }

    kvs.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kvs.insert(
        "tokenizer.ggml.pre".into(),
        GgufValue::String("qwen35".into()),
    );
    kvs.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
    );
    kvs.insert(
        "tokenizer.ggml.token_type".into(),
        GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
    );
    if !merges.is_empty() {
        kvs.insert("tokenizer.ggml.merges".into(), GgufValue::Array(merges));
    }
    kvs.insert(
        "tokenizer.ggml.eos_token_id".into(),
        GgufValue::U32(eos_token_id),
    );
    kvs.insert(
        "tokenizer.ggml.bos_token_id".into(),
        GgufValue::U32(bos_token_id),
    );
    kvs.insert(
        "tokenizer.ggml.padding_token_id".into(),
        GgufValue::U32(bos_token_id),
    );
    kvs.insert("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(false));
    kvs.insert("tokenizer.ggml.add_eos_token".into(), GgufValue::Bool(false));
    kvs.insert("tokenizer.ggml.clean_spaces".into(), GgufValue::Bool(false));
    Ok(())
}

#[derive(Debug, Clone)]
enum Qwen4TensorOp {
    /// Elementwise cast BF16/F16/F32 -> F32 (e.g. un-folded `ssm_norm`, `ssm_dt.bias`, squeezed `conv1d`, `shexp_gate`).
    CastToF32 { src_name: String },
    /// RMSNorm `(1.0 + w)` folding -> F32 (every Gemma-style norm; NEVER used on `linear_attn.norm.weight`!).
    FoldPlusOneToF32 { src_name: String },
    /// DeltaNet `A_log` -> `-exp(A_log.f32())` -> F32 (`blk.{il}.ssm_a`).
    NegExpToF32 { src_name: String },
    /// Contiguous 2D/3D float rows `[n_rows, n_cols]` -> `dst_dtype` (BF16 fast-copy or threaded streaming quant + imatrix).
    QuantizeRows {
        src_name: String,
        n_cols: usize,
        n_rows: usize,
    },
    /// Contiguous row slice `[row_offset..row_offset + n_rows)` of a 2D tensor `[total_rows, n_cols]`
    /// (splits `indexer.index_qk_proj [640, 2048]` into `q_proj [0..512]` and `k_proj [512..640]`).
    SliceRows {
        src_name: String,
        n_cols: usize,
        row_offset: usize,
        n_rows: usize,
    },
    /// Per-expert half-split of fused 3D `experts.gate_up_proj [E, 2 * half_rows, n_cols]`:
    /// `second_half == false` -> gate (`0..half_rows`), `second_half == true` -> up (`half_rows..2*half_rows`).
    SplitExpertsHalf {
        src_name: String,
        n_experts: usize,
        half_rows: usize,
        n_cols: usize,
        second_half: bool,
    },
    /// Stream-concatenate PLE embedding shards (`shard_{0..N-1}.weight`) directly into `per_layer_token_embd.weight`
    /// with bounded RAM and per-shard `MADV_DONTNEED` eviction.
    StreamConcatPleShards {
        shard_tensor_names: Vec<String>,
        head_dim: usize,
        total_rows: usize,
    },
}

#[derive(Debug, Clone)]
struct Qwen4TensorEmit {
    gguf_name: String,
    gguf_dims: Vec<usize>,
    dst_dtype: GgmlType,
    dst_nbytes: usize,
    has_imatrix: bool,
    op: Qwen4TensorOp,
}

fn plan_qwen4_safetensors(
    st_dir: &MultiSafetensorsDir,
    pcfg: &Qwen4ParsedConfig,
    cfg: &Qwen4PackConfig,
    imatrix: Option<&ImatrixStore>,
) -> Result<Vec<Qwen4TensorEmit>, String> {
    let embd = pcfg.hidden_size;
    let hc_count = pcfg.hc_count;
    let hc_dim = hc_count * embd;
    let hc_lr = pcfg.hc_lowrank;
    let dn_key_dim = pcfg.dn_k_heads * pcfg.dn_head_k_dim;
    let dn_val_dim = pcfg.dn_v_heads * pcfg.dn_head_v_dim;
    let dn_conv_dim = dn_key_dim * 2 + dn_val_dim;
    let qsa_q_dim = pcfg.qsa_q_heads * pcfg.qsa_head_dim;
    let qsa_q_full_dim = qsa_q_dim * 2;
    let qsa_kv_dim = pcfg.qsa_kv_heads * pcfg.qsa_head_dim;
    let idx_q_dim = pcfg.idx_n_heads * pcfg.idx_head_dim;
    let idx_k_dim = pcfg.idx_kv_heads * pcfg.idx_head_dim;
    let idx_qk_dim = idx_q_dim + idx_k_dim;
    let n_exp = pcfg.n_experts;
    let moe_ff = pcfg.moe_ff;
    let shexp_ff = pcfg.shexp_ff;
    let vocab = pcfg.vocab_size;
    let n_layers = pcfg.n_layers;
    let prefix = &pcfg.lm_prefix;

    let mut emits: Vec<Qwen4TensorEmit> = Vec::with_capacity(1100);
    let mut consumed: std::collections::HashSet<String> =
        std::collections::HashSet::with_capacity(1200);

    let push_f32_elemwise = |emits: &mut Vec<Qwen4TensorEmit>,
                             consumed: &mut std::collections::HashSet<String>,
                             gguf_name: String,
                             src_name: String,
                             expected_st_shape: &[usize],
                             gguf_dims: Vec<usize>,
                             op_kind: u8| // 0 = CastToF32, 1 = FoldPlusOneToF32, 2 = NegExpToF32
     -> Result<(), String> {
        let meta = st_dir.meta(&src_name)?;
        if meta.entry.shape.as_slice() != expected_st_shape {
            return Err(format!(
                "Qwen4 tensor '{}' shape {:?} != expected {:?}",
                src_name, meta.entry.shape, expected_st_shape
            ));
        }
        let _ = meta.entry.dtype.as_ggml_float()?;
        let n_elems: usize = meta.entry.shape.iter().copied().product();
        let exp_elems: usize = gguf_dims.iter().copied().product();
        if n_elems != exp_elems {
            return Err(format!(
                "Qwen4 tensor '{}' elem count {} != expected {} (gguf_dims {:?})",
                src_name, n_elems, exp_elems, gguf_dims
            ));
        }
        consumed.insert(src_name.clone());
        let op = match op_kind {
            0 => Qwen4TensorOp::CastToF32 { src_name },
            1 => Qwen4TensorOp::FoldPlusOneToF32 { src_name },
            2 => Qwen4TensorOp::NegExpToF32 { src_name },
            _ => unreachable!(),
        };
        emits.push(Qwen4TensorEmit {
            gguf_name,
            gguf_dims,
            dst_dtype: GgmlType::F32,
            dst_nbytes: n_elems * 4,
            has_imatrix: false,
            op,
        });
        Ok(())
    };

    let push_quant_2d = |emits: &mut Vec<Qwen4TensorEmit>,
                         consumed: &mut std::collections::HashSet<String>,
                         gguf_name: String,
                         src_name: String,
                         expected_rows: usize,
                         expected_cols: usize,
                         dst_dtype: GgmlType|
     -> Result<(), String> {
        let meta = st_dir.meta(&src_name)?;
        if meta.entry.shape != [expected_rows, expected_cols] {
            return Err(format!(
                "Qwen4 tensor '{}' shape {:?} != expected [{}, {}]",
                src_name, meta.entry.shape, expected_rows, expected_cols
            ));
        }
        let _ = meta.entry.dtype.as_ggml_float()?;
        if expected_cols % dst_dtype.block_elements() != 0 {
            return Err(format!(
                "Qwen4 tensor '{}' ne0={} not divisible by {} block size {}",
                gguf_name,
                expected_cols,
                dst_dtype.name(),
                dst_dtype.block_elements()
            ));
        }
        let dst_nbytes = dst_dtype.row_bytes(expected_cols) * expected_rows;
        let has_imatrix = dst_dtype.is_abyss_native()
            && imatrix.map(|im| im.has_tensor(&gguf_name)).unwrap_or(false);
        consumed.insert(src_name.clone());
        emits.push(Qwen4TensorEmit {
            gguf_name,
            gguf_dims: vec![expected_cols, expected_rows],
            dst_dtype,
            dst_nbytes,
            has_imatrix,
            op: Qwen4TensorOp::QuantizeRows {
                src_name,
                n_cols: expected_cols,
                n_rows: expected_rows,
            },
        });
        Ok(())
    };

    // Helper for HC module (global mixer or per-layer attn/ffn HC)
    let push_hc_module = |emits: &mut Vec<Qwen4TensorEmit>,
                          consumed: &mut std::collections::HashSet<String>,
                          src_hc_prefix: &str,
                          gg_hc_prefix: &str,
                          with_inject: bool|
     -> Result<(), String> {
        // hc_norm: FOLD (1 + w) -> F32
        push_f32_elemwise(
            emits,
            consumed,
            format!("{gg_hc_prefix}_norm.weight"),
            format!("{src_hc_prefix}.hc_norm.weight"),
            &[hc_dim],
            vec![hc_dim],
            1,
        )?;
        push_quant_2d(
            emits,
            consumed,
            format!("{gg_hc_prefix}_down.weight"),
            format!("{src_hc_prefix}.input_mix_weight_down.weight"),
            hc_lr,
            hc_dim,
            cfg.backbone_dense_dtype(hc_dim),
        )?;
        push_quant_2d(
            emits,
            consumed,
            format!("{gg_hc_prefix}_up.weight"),
            format!("{src_hc_prefix}.input_mix_weight_up.weight"),
            hc_dim,
            hc_lr,
            cfg.backbone_dense_dtype(hc_lr),
        )?;
        if with_inject {
            // Protected lossless BF16 in all presets (required by fused 1-launch HC inject kernel!)
            push_quant_2d(
                emits,
                consumed,
                format!("{gg_hc_prefix}_inject.weight"),
                format!("{src_hc_prefix}.block_inject_weight.weight"),
                hc_count,
                hc_dim,
                GgmlType::BF16,
            )?;
        }
        Ok(())
    };

    // Helper for QSA attention + Lightning Indexer (shared between main QSA layers & MTP layer 0)
    let push_qsa_block = |emits: &mut Vec<Qwen4TensorEmit>,
                          consumed: &mut std::collections::HashSet<String>,
                          src_attn_prefix: &str,
                          gg_blk_prefix: &str|
     -> Result<(), String> {
        push_quant_2d(
            emits,
            consumed,
            format!("{gg_blk_prefix}.attn_q.weight"),
            format!("{src_attn_prefix}.q_proj.weight"),
            qsa_q_full_dim,
            embd,
            cfg.backbone_dense_dtype(embd),
        )?;
        push_quant_2d(
            emits,
            consumed,
            format!("{gg_blk_prefix}.attn_k.weight"),
            format!("{src_attn_prefix}.k_proj.weight"),
            qsa_kv_dim,
            embd,
            cfg.protected_q8_dtype(),
        )?;
        push_quant_2d(
            emits,
            consumed,
            format!("{gg_blk_prefix}.attn_v.weight"),
            format!("{src_attn_prefix}.v_proj.weight"),
            qsa_kv_dim,
            embd,
            cfg.protected_q8_dtype(),
        )?;
        push_quant_2d(
            emits,
            consumed,
            format!("{gg_blk_prefix}.attn_output.weight"),
            format!("{src_attn_prefix}.o_proj.weight"),
            embd,
            qsa_q_dim,
            cfg.backbone_dense_dtype(qsa_q_dim),
        )?;
        // q_norm, k_norm: FOLD (1 + w) -> F32
        push_f32_elemwise(
            emits,
            consumed,
            format!("{gg_blk_prefix}.attn_q_norm.weight"),
            format!("{src_attn_prefix}.q_norm.weight"),
            &[pcfg.qsa_head_dim],
            vec![pcfg.qsa_head_dim],
            1,
        )?;
        push_f32_elemwise(
            emits,
            consumed,
            format!("{gg_blk_prefix}.attn_k_norm.weight"),
            format!("{src_attn_prefix}.k_norm.weight"),
            &[pcfg.qsa_head_dim],
            vec![pcfg.qsa_head_dim],
            1,
        )?;

        // Split fused `indexer.index_qk_proj.weight [idx_q_dim + idx_k_dim, embd]` -> BF16 q_proj + k_proj!
        let idx_qk_src = format!("{src_attn_prefix}.indexer.index_qk_proj.weight");
        let idx_meta = st_dir.meta(&idx_qk_src)?;
        if idx_meta.entry.shape != [idx_qk_dim, embd] {
            return Err(format!(
                "Qwen4 tensor '{}' shape {:?} != expected [{}, {}]",
                idx_qk_src, idx_meta.entry.shape, idx_qk_dim, embd
            ));
        }
        let _ = idx_meta.entry.dtype.as_ggml_float()?;
        consumed.insert(idx_qk_src.clone());
        emits.push(Qwen4TensorEmit {
            gguf_name: format!("{gg_blk_prefix}.indexer.q_proj.weight"),
            gguf_dims: vec![embd, idx_q_dim],
            dst_dtype: GgmlType::BF16,
            dst_nbytes: GgmlType::BF16.row_bytes(embd) * idx_q_dim,
            has_imatrix: false,
            op: Qwen4TensorOp::SliceRows {
                src_name: idx_qk_src.clone(),
                n_cols: embd,
                row_offset: 0,
                n_rows: idx_q_dim,
            },
        });
        emits.push(Qwen4TensorEmit {
            gguf_name: format!("{gg_blk_prefix}.indexer.k_proj.weight"),
            gguf_dims: vec![embd, idx_k_dim],
            dst_dtype: GgmlType::BF16,
            dst_nbytes: GgmlType::BF16.row_bytes(embd) * idx_k_dim,
            has_imatrix: false,
            op: Qwen4TensorOp::SliceRows {
                src_name: idx_qk_src,
                n_cols: embd,
                row_offset: idx_q_dim,
                n_rows: idx_k_dim,
            },
        });
        // indexer.{q,k}_layernorm: FOLD (1 + w) -> F32
        push_f32_elemwise(
            emits,
            consumed,
            format!("{gg_blk_prefix}.indexer.q_norm.weight"),
            format!("{src_attn_prefix}.indexer.q_layernorm.weight"),
            &[pcfg.idx_head_dim],
            vec![pcfg.idx_head_dim],
            1,
        )?;
        push_f32_elemwise(
            emits,
            consumed,
            format!("{gg_blk_prefix}.indexer.k_norm.weight"),
            format!("{src_attn_prefix}.indexer.k_layernorm.weight"),
            &[pcfg.idx_head_dim],
            vec![pcfg.idx_head_dim],
            1,
        )?;
        Ok(())
    };

    // Helper for MoE + shared expert (shared between main layers & MTP layer 0)
    let push_moe_block = |emits: &mut Vec<Qwen4TensorEmit>,
                          consumed: &mut std::collections::HashSet<String>,
                          src_mlp_prefix: &str,
                          gg_blk_prefix: &str,
                          layer_idx: Option<usize>|
     -> Result<(), String> {
        // Router: lossless BF16 in all presets
        push_quant_2d(
            emits,
            consumed,
            format!("{gg_blk_prefix}.ffn_gate_inp.weight"),
            format!("{src_mlp_prefix}.gate.weight"),
            n_exp,
            embd,
            GgmlType::BF16,
        )?;

        // Split fused `experts.gate_up_proj [E, 2*moe_ff, embd]` -> `ffn_gate_exps` + `ffn_up_exps` (`[embd, moe_ff, E]`)!
        let gu_src = format!("{src_mlp_prefix}.experts.gate_up_proj");
        let gu_meta = st_dir.meta(&gu_src)?;
        if gu_meta.entry.shape != [n_exp, 2 * moe_ff, embd] {
            return Err(format!(
                "Qwen4 tensor '{}' shape {:?} != expected [{}, {}, {}]",
                gu_src,
                gu_meta.entry.shape,
                n_exp,
                2 * moe_ff,
                embd
            ));
        }
        let _ = gu_meta.entry.dtype.as_ggml_float()?;
        let gu_dst_dt = cfg.moe_dtype(embd, layer_idx, n_layers);
        if embd % gu_dst_dt.block_elements() != 0 {
            return Err(format!(
                "Qwen4 MoE embd {} not divisible by {} block size {}",
                embd,
                gu_dst_dt.name(),
                gu_dst_dt.block_elements()
            ));
        }
        consumed.insert(gu_src.clone());
        let gu_half_nbytes = gu_dst_dt.row_bytes(embd) * moe_ff * n_exp;
        for (gg_suffix, second_half) in [
            ("ffn_gate_exps.weight", false),
            ("ffn_up_exps.weight", true),
        ] {
            let gg_name = format!("{gg_blk_prefix}.{gg_suffix}");
            let has_imatrix = gu_dst_dt.is_abyss_native()
                && imatrix.map(|im| im.has_tensor(&gg_name)).unwrap_or(false);
            emits.push(Qwen4TensorEmit {
                gguf_name: gg_name,
                gguf_dims: vec![embd, moe_ff, n_exp],
                dst_dtype: gu_dst_dt,
                dst_nbytes: gu_half_nbytes,
                has_imatrix,
                op: Qwen4TensorOp::SplitExpertsHalf {
                    src_name: gu_src.clone(),
                    n_experts: n_exp,
                    half_rows: moe_ff,
                    n_cols: embd,
                    second_half,
                },
            });
        }

        // `experts.down_proj [E, embd, moe_ff]` -> `ffn_down_exps.weight [moe_ff, embd, E]`
        let down_src = format!("{src_mlp_prefix}.experts.down_proj");
        let down_meta = st_dir.meta(&down_src)?;
        if down_meta.entry.shape != [n_exp, embd, moe_ff] {
            return Err(format!(
                "Qwen4 tensor '{}' shape {:?} != expected [{}, {}, {}]",
                down_src, down_meta.entry.shape, n_exp, embd, moe_ff
            ));
        }
        let _ = down_meta.entry.dtype.as_ggml_float()?;
        let down_dst_dt = cfg.moe_dtype(moe_ff, layer_idx, n_layers);
        if moe_ff % down_dst_dt.block_elements() != 0 {
            return Err(format!(
                "Qwen4 MoE moe_ff {} not divisible by {} block size {}",
                moe_ff,
                down_dst_dt.name(),
                down_dst_dt.block_elements()
            ));
        }
        let down_gg_name = format!("{gg_blk_prefix}.ffn_down_exps.weight");
        let down_imat = down_dst_dt.is_abyss_native()
            && imatrix.map(|im| im.has_tensor(&down_gg_name)).unwrap_or(false);
        consumed.insert(down_src.clone());
        emits.push(Qwen4TensorEmit {
            gguf_name: down_gg_name,
            gguf_dims: vec![moe_ff, embd, n_exp],
            dst_dtype: down_dst_dt,
            dst_nbytes: down_dst_dt.row_bytes(moe_ff) * embd * n_exp,
            has_imatrix: down_imat,
            op: Qwen4TensorOp::QuantizeRows {
                src_name: down_src,
                n_cols: moe_ff,
                n_rows: n_exp * embd,
            },
        });

        // Shared expert gate (`[1, embd]` -> 1D F32 `[embd]`) + projections
        push_f32_elemwise(
            emits,
            consumed,
            format!("{gg_blk_prefix}.ffn_gate_inp_shexp.weight"),
            format!("{src_mlp_prefix}.shared_expert_gate.weight"),
            &[1, embd],
            vec![embd],
            0,
        )?;
        push_quant_2d(
            emits,
            consumed,
            format!("{gg_blk_prefix}.ffn_gate_shexp.weight"),
            format!("{src_mlp_prefix}.shared_expert.gate_proj.weight"),
            shexp_ff,
            embd,
            cfg.backbone_dense_dtype(embd),
        )?;
        push_quant_2d(
            emits,
            consumed,
            format!("{gg_blk_prefix}.ffn_up_shexp.weight"),
            format!("{src_mlp_prefix}.shared_expert.up_proj.weight"),
            shexp_ff,
            embd,
            cfg.backbone_dense_dtype(embd),
        )?;
        push_quant_2d(
            emits,
            consumed,
            format!("{gg_blk_prefix}.ffn_down_shexp.weight"),
            format!("{src_mlp_prefix}.shared_expert.down_proj.weight"),
            embd,
            shexp_ff,
            cfg.backbone_dense_dtype(shexp_ff),
        )?;
        Ok(())
    };

    // 1. Global tensors: token_embd, output_hc_{norm,down,up}, output.weight
    push_quant_2d(
        &mut emits,
        &mut consumed,
        "token_embd.weight".into(),
        format!("{prefix}embed_tokens.weight"),
        vocab,
        embd,
        cfg.protected_q8_dtype(),
    )?;
    push_hc_module(
        &mut emits,
        &mut consumed,
        &format!("{prefix}hyper_connection_mixer"),
        "output_hc",
        false,
    )?;
    if st_dir.contains("lm_head.weight") {
        push_quant_2d(
            &mut emits,
            &mut consumed,
            "output.weight".into(),
            "lm_head.weight".into(),
            vocab,
            embd,
            cfg.lm_head_dtype(embd),
        )?;
    } else if !pcfg.tie_word_embeddings {
        return Err("Missing 'lm_head.weight' while tie_word_embeddings=false".to_string());
    }

    // 2. Per-layer tensors (`0..n_layers`)
    for il in 0..n_layers {
        let lp = format!("{prefix}layers.{il}");
        let gp = format!("blk.{il}");

        // Hyper-connections (attn & ffn)
        push_hc_module(
            &mut emits,
            &mut consumed,
            &format!("{lp}.attn_hyper_connection"),
            &format!("{gp}.hc_attn"),
            true,
        )?;
        push_hc_module(
            &mut emits,
            &mut consumed,
            &format!("{lp}.mlp_hyper_connection"),
            &format!("{gp}.hc_ffn"),
            true,
        )?;

        // Attention or Gated DeltaNet
        if pcfg.recurrent_layers[il] {
            let la = format!("{lp}.linear_attn");
            // Direct HF repeat_interleave(2) V-head ordering (NO permutation!)
            push_quant_2d(
                &mut emits,
                &mut consumed,
                format!("{gp}.attn_qkv.weight"),
                format!("{la}.in_proj_qkv.weight"),
                dn_conv_dim,
                embd,
                cfg.backbone_dense_dtype(embd),
            )?;
            push_quant_2d(
                &mut emits,
                &mut consumed,
                format!("{gp}.attn_gate.weight"),
                format!("{la}.in_proj_z.weight"),
                dn_val_dim,
                embd,
                cfg.backbone_dense_dtype(embd),
            )?;
            // DeltaNet alpha/beta projections: protected Q8_0 (matches Qwen3.8-27B Q8_0 & feeds fused x_q8_1 sdot4!), BF16 in qwen4-bf16
            push_quant_2d(
                &mut emits,
                &mut consumed,
                format!("{gp}.ssm_alpha.weight"),
                format!("{la}.in_proj_a.weight"),
                pcfg.dn_v_heads,
                embd,
                cfg.protected_q8_dtype(),
            )?;
            push_quant_2d(
                &mut emits,
                &mut consumed,
                format!("{gp}.ssm_beta.weight"),
                format!("{la}.in_proj_b.weight"),
                pcfg.dn_v_heads,
                embd,
                cfg.protected_q8_dtype(),
            )?;
            // `conv1d [dn_conv_dim, 1, 4]` -> squeeze dim 1 -> F32 `[4, dn_conv_dim]` (row-major `[C, 4]`)
            push_f32_elemwise(
                &mut emits,
                &mut consumed,
                format!("{gp}.ssm_conv1d.weight"),
                format!("{la}.conv1d.weight"),
                &[dn_conv_dim, 1, pcfg.dn_conv_kernel],
                vec![pcfg.dn_conv_kernel, dn_conv_dim],
                0,
            )?;
            // `A_log [dn_v_heads]` -> `-exp(A_log.f32())` -> F32 `blk.{il}.ssm_a`
            push_f32_elemwise(
                &mut emits,
                &mut consumed,
                format!("{gp}.ssm_a"),
                format!("{la}.A_log"),
                &[pcfg.dn_v_heads],
                vec![pcfg.dn_v_heads],
                2,
            )?;
            // `dt_bias [dn_v_heads]` -> F32 `blk.{il}.ssm_dt.bias`
            push_f32_elemwise(
                &mut emits,
                &mut consumed,
                format!("{gp}.ssm_dt.bias"),
                format!("{la}.dt_bias"),
                &[pcfg.dn_v_heads],
                vec![pcfg.dn_v_heads],
                0,
            )?;
            // CRITICAL: `linear_attn.norm.weight` is 1-centered (`RMSNormGated`) -> RAW F32 `w`, NEVER fold (1+w)!
            push_f32_elemwise(
                &mut emits,
                &mut consumed,
                format!("{gp}.ssm_norm.weight"),
                format!("{la}.norm.weight"),
                &[pcfg.dn_head_v_dim],
                vec![pcfg.dn_head_v_dim],
                0,
            )?;
            push_quant_2d(
                &mut emits,
                &mut consumed,
                format!("{gp}.ssm_out.weight"),
                format!("{la}.out_proj.weight"),
                embd,
                dn_val_dim,
                cfg.backbone_dense_dtype(dn_val_dim),
            )?;
        } else {
            push_qsa_block(&mut emits, &mut consumed, &format!("{lp}.self_attn"), &gp)?;
        }

        // PLE layer projections & norms & conv1d
        if pcfg.ple_layers.contains(&il) {
            let pp = format!("{lp}.ple");
            push_quant_2d(
                &mut emits,
                &mut consumed,
                format!("{gp}.ple_key.weight"),
                format!("{pp}.key_proj.weight"),
                hc_dim,
                embd,
                cfg.protected_q8_dtype(),
            )?;
            push_quant_2d(
                &mut emits,
                &mut consumed,
                format!("{gp}.ple_value.weight"),
                format!("{pp}.value_proj.weight"),
                embd,
                embd,
                cfg.protected_q8_dtype(),
            )?;
            // PLE norms: FOLD (1 + w) -> F32
            push_f32_elemwise(
                &mut emits,
                &mut consumed,
                format!("{gp}.ple_norm_key.weight"),
                format!("{pp}.norm_key.weight"),
                &[hc_dim],
                vec![hc_dim],
                1,
            )?;
            push_f32_elemwise(
                &mut emits,
                &mut consumed,
                format!("{gp}.ple_norm_query.weight"),
                format!("{pp}.norm_query.weight"),
                &[hc_dim],
                vec![hc_dim],
                1,
            )?;
            push_f32_elemwise(
                &mut emits,
                &mut consumed,
                format!("{gp}.ple_norm_conv.weight"),
                format!("{pp}.norm_conv.weight"),
                &[hc_dim],
                vec![hc_dim],
                1,
            )?;
            // `ple.conv1d [hc_dim, 1, 4]` -> squeeze dim 1 -> F32 `[4, hc_dim]`
            push_f32_elemwise(
                &mut emits,
                &mut consumed,
                format!("{gp}.ple_conv1d.weight"),
                format!("{pp}.conv1d.weight"),
                &[hc_dim, 1, pcfg.ple_conv_kernel],
                vec![pcfg.ple_conv_kernel, hc_dim],
                0,
            )?;
        }

        // MoE + shared expert
        push_moe_block(&mut emits, &mut consumed, &format!("{lp}.mlp"), &gp, Some(il))?;
    }

    // 3. Optional Native MTP (`mtp.*`)
    if pcfg.mtp_layers > 0 {
        // Input fusion norms: BOTH fold (1 + w) -> F32!
        // Note: `mtp.pre_fc_norm_hidden` is ungrouped 8192 RMSNorm at runtime; weights still fold (1+w).
        push_f32_elemwise(
            &mut emits,
            &mut consumed,
            "mtp.pre_fc_norm_embedding.weight".into(),
            "mtp.pre_fc_norm_embedding.weight".into(),
            &[embd],
            vec![embd],
            1,
        )?;
        push_f32_elemwise(
            &mut emits,
            &mut consumed,
            "mtp.pre_fc_norm_hidden.weight".into(),
            "mtp.pre_fc_norm_hidden.weight".into(),
            &[hc_dim],
            vec![hc_dim],
            1,
        )?;
        push_quant_2d(
            &mut emits,
            &mut consumed,
            "mtp.fc_embedding.weight".into(),
            "mtp.fc_embedding.weight".into(),
            embd,
            embd,
            cfg.backbone_dense_dtype(embd),
        )?;
        push_quant_2d(
            &mut emits,
            &mut consumed,
            "mtp.fc_hidden.weight".into(),
            "mtp.fc_hidden.weight".into(),
            embd,
            embd,
            cfg.backbone_dense_dtype(embd),
        )?;
        push_hc_module(
            &mut emits,
            &mut consumed,
            "mtp.hyper_connection_mixer",
            "mtp.output_hc",
            false,
        )?;

        for ml in 0..pcfg.mtp_layers {
            let mlp_p = format!("mtp.layers.{ml}");
            let gg_p = format!("mtp.blk.{ml}");
            push_hc_module(
                &mut emits,
                &mut consumed,
                &format!("{mlp_p}.attn_hyper_connection"),
                &format!("{gg_p}.hc_attn"),
                true,
            )?;
            push_hc_module(
                &mut emits,
                &mut consumed,
                &format!("{mlp_p}.mlp_hyper_connection"),
                &format!("{gg_p}.hc_ffn"),
                true,
            )?;
            push_qsa_block(&mut emits, &mut consumed, &format!("{mlp_p}.self_attn"), &gg_p)?;
            push_moe_block(&mut emits, &mut consumed, &format!("{mlp_p}.mlp"), &gg_p, None)?;
        }
    }

    // 4. Stream-concatenated PLE embedding table (`per_layer_token_embd.weight`) placed LAST so
    //    `isolate_ple_shard` puts it cleanly onto its own dedicated FINAL GGUF shard!
    if !pcfg.ple_layers.is_empty() {
        let ple_il = pcfg.ple_layers[0];
        let pe = format!("{prefix}layers.{ple_il}.ple.ple_embedding.");
        // Mark the 3 I64 metadata buffers consumed
        consumed.insert(format!("{pe}layer_multipliers"));
        consumed.insert(format!("{pe}ngram_heads_offsets"));
        consumed.insert(format!("{pe}ngram_heads_vocab_sizes"));

        let single_name = format!("{pe}ngram_embedding.weight");
        let mut shard_tensor_names: Vec<String> = Vec::new();
        let mut total_rows = 0usize;

        if st_dir.contains(&single_name) {
            let meta = st_dir.meta(&single_name)?;
            if meta.entry.shape.len() != 2 || meta.entry.shape[1] != pcfg.ple_head_dim {
                return Err(format!(
                    "PLE tensor '{}' shape {:?} != [rows, {}]",
                    single_name, meta.entry.shape, pcfg.ple_head_dim
                ));
            }
            let _ = meta.entry.dtype.as_ggml_float()?;
            total_rows = meta.entry.shape[0];
            consumed.insert(single_name.clone());
            shard_tensor_names.push(single_name);
        } else {
            // Strictly integer-ordered `shard_0 .. shard_{N-1}` (NEVER lexicographic!)
            for s in 0..pcfg.ple_split_parts {
                let sname = format!("{pe}ngram_embedding.shard_{s}.weight");
                let meta = st_dir.meta(&sname)?;
                if meta.entry.shape.len() != 2 || meta.entry.shape[1] != pcfg.ple_head_dim {
                    return Err(format!(
                        "PLE shard '{}' shape {:?} != [rows, {}]",
                        sname, meta.entry.shape, pcfg.ple_head_dim
                    ));
                }
                let _ = meta.entry.dtype.as_ggml_float()?;
                total_rows = total_rows
                    .checked_add(meta.entry.shape[0])
                    .ok_or_else(|| "PLE total_rows overflow".to_string())?;
                consumed.insert(sname.clone());
                shard_tensor_names.push(sname);
            }
        }

        // Verify all PLE head offset+vocab ranges fit within concatenated `total_rows`
        let n_ple_heads = (pcfg.ple_ngram_size - 1) * pcfg.ple_heads_per_ngram;
        for h in 0..n_ple_heads {
            let end_row = (pcfg.ple_head_offsets[h] as usize)
                .checked_add(pcfg.ple_head_vocab_sizes[h] as usize)
                .ok_or_else(|| format!("PLE head {} range overflow", h))?;
            if end_row > total_rows {
                return Err(format!(
                    "PLE head {} end_row {} exceeds concatenated PLE rows {}",
                    h, end_row, total_rows
                ));
            }
        }

        let ple_dst_dt = cfg.ple_type.as_ggml_type();
        if pcfg.ple_head_dim % ple_dst_dt.block_elements() != 0 {
            return Err(format!(
                "PLE head_dim {} not divisible by {} block size {}",
                pcfg.ple_head_dim,
                ple_dst_dt.name(),
                ple_dst_dt.block_elements()
            ));
        }
        let ple_dst_nbytes = ple_dst_dt
            .row_bytes(pcfg.ple_head_dim)
            .checked_mul(total_rows)
            .ok_or_else(|| "PLE dst byte size overflow".to_string())?;
        emits.push(Qwen4TensorEmit {
            gguf_name: "per_layer_token_embd.weight".into(),
            gguf_dims: vec![pcfg.ple_head_dim, total_rows],
            dst_dtype: ple_dst_dt,
            dst_nbytes: ple_dst_nbytes,
            has_imatrix: false,
            op: Qwen4TensorOp::StreamConcatPleShards {
                shard_tensor_names,
                head_dim: pcfg.ple_head_dim,
                total_rows,
            },
        });
    }

    // Strict zero-unmapped-tensor audit over all non-visual (and non-skipped-MTP) tensors!
    let mut unmapped: Vec<&str> = Vec::new();
    for k in st_dir.tensors.keys() {
        if k.starts_with("model.visual.") || k.starts_with("visual.") {
            continue;
        }
        if pcfg.mtp_layers == 0 && k.starts_with("mtp.") {
            continue;
        }
        if !consumed.contains(k) {
            unmapped.push(k.as_str());
        }
    }
    if !unmapped.is_empty() {
        unmapped.sort_unstable();
        return Err(format!(
            "Qwen4 safetensors has {} unmapped non-visual tensor(s): {:?}",
            unmapped.len(),
            &unmapped[..unmapped.len().min(20)]
        ));
    }

    Ok(emits)
}

/// Partitions Qwen4 tensors into shards (`<= shard_max_bytes`), reserving header headroom on shard 0
/// and isolating `per_layer_token_embd.weight` onto its own dedicated final shard when enabled.
fn assign_qwen4_shards(
    emits: &[Qwen4TensorEmit],
    shard_max_bytes: usize,
    isolate_ple_shard: bool,
) -> Vec<Vec<usize>> {
    let mut shards: Vec<Vec<usize>> = Vec::new();
    let mut cur_shard: Vec<usize> = Vec::new();
    let mut cur_bytes: usize = 0;

    // Reserve 32 MiB on shard 0 for tokenizer + architecture metadata when shard_max_bytes >= 64 MiB.
    let shard0_limit = if shard_max_bytes >= 64 * 1024 * 1024 {
        shard_max_bytes - 32 * 1024 * 1024
    } else {
        shard_max_bytes
    };

    for (idx, e) in emits.iter().enumerate() {
        let is_ple = isolate_ple_shard && e.gguf_name == "per_layer_token_embd.weight";
        if is_ple {
            if !cur_shard.is_empty() {
                shards.push(std::mem::take(&mut cur_shard));
                cur_bytes = 0;
            }
            shards.push(vec![idx]);
            continue;
        }
        let aligned_add = align_up(e.dst_nbytes, GGUF_ALIGNMENT);
        let limit = if shards.is_empty() {
            shard0_limit
        } else {
            shard_max_bytes
        };
        if !cur_shard.is_empty() && cur_bytes.saturating_add(aligned_add) > limit {
            shards.push(std::mem::take(&mut cur_shard));
            cur_bytes = 0;
        }
        cur_shard.push(idx);
        cur_bytes = cur_bytes.saturating_add(aligned_add);
    }
    if !cur_shard.is_empty() {
        shards.push(cur_shard);
    }
    if shards.is_empty() {
        shards.push(Vec::new());
    }
    shards
}

fn build_qwen4_shard_header(
    primary_kvs: &BTreeMap<String, GgufValue>,
    shard_idx: usize,
    total_shards: usize,
    total_tensors: usize,
    shard_emits: &[&Qwen4TensorEmit],
    used_imatrix: bool,
) -> (Vec<u8>, Vec<usize>) {
    let mut kvs: BTreeMap<String, GgufValue> = BTreeMap::new();
    if shard_idx == 0 {
        for (k, v) in primary_kvs {
            kvs.insert(k.clone(), v.clone());
        }
        kvs.insert("abyss.imatrix".into(), GgufValue::Bool(used_imatrix));
    }
    if total_shards > 1 {
        kvs.insert("split.no".into(), GgufValue::U16(shard_idx as u16));
        kvs.insert("split.count".into(), GgufValue::U16(total_shards as u16));
        kvs.insert(
            "split.tensors.count".into(),
            GgufValue::I32(total_tensors as i32),
        );
    }

    let mut hdr = Vec::with_capacity(if shard_idx == 0 { 8 * 1024 * 1024 } else { 64 * 1024 });
    hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(shard_emits.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        write_kv_entry(&mut hdr, k, v);
    }

    let mut offsets = Vec::with_capacity(shard_emits.len());
    let mut cur_off = 0usize;
    for e in shard_emits {
        cur_off = align_up(cur_off, GGUF_ALIGNMENT);
        offsets.push(cur_off);
        cur_off += e.dst_nbytes;
    }
    for (e, &off) in shard_emits.iter().zip(offsets.iter()) {
        hdr.extend_from_slice(&(e.gguf_name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(e.gguf_name.as_bytes());
        hdr.extend_from_slice(&(e.gguf_dims.len() as u32).to_le_bytes());
        for &d in &e.gguf_dims {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&(e.dst_dtype as u32).to_le_bytes());
        hdr.extend_from_slice(&(off as u64).to_le_bytes());
    }
    let aligned_hdr_len = align_up(hdr.len(), GGUF_ALIGNMENT);
    hdr.resize(aligned_hdr_len, 0);
    (hdr, offsets)
}

/// Multi-threaded bounded-RAM row quantizer/copier with incremental `MADV_DONTNEED` eviction.
#[allow(clippy::too_many_arguments)]
fn stream_float_rows_to_writer<W: Write>(
    raw_src: &[u8],
    src_dt: GgmlType,
    dst_dtype: GgmlType,
    n_cols: usize,
    n_rows: usize,
    imat_ref: Option<&ImatrixTensor>,
    global_row_base: usize,
    threads: usize,
    store_evict: Option<(&BackingStore, usize)>,
    writer: &mut W,
    tensor_name: &str,
) -> Result<(), String> {
    let w_err = |e: std::io::Error| format!("write error on '{}': {}", tensor_name, e);

    if dst_dtype == src_dt {
        let mut pos = 0usize;
        while pos < raw_src.len() {
            let end = (pos + STREAM_CHUNK_BYTES).min(raw_src.len());
            writer.write_all(&raw_src[pos..end]).map_err(w_err)?;
            if let Some((store, base_off)) = store_evict {
                madvise_dontneed_range(store, base_off + pos, end - pos);
            }
            pos = end;
        }
        return Ok(());
    }

    let src_rb = src_dt.row_bytes(n_cols);
    let dst_rb = dst_dtype.row_bytes(n_cols);
    let rows_per_chunk = (STREAM_CHUNK_BYTES / dst_rb.max(1)).max(1).min(n_rows);
    let n_threads = threads.max(1);

    let mut dst_chunk = vec![0u8; rows_per_chunk * dst_rb];
    let mut row_start = 0usize;
    while row_start < n_rows {
        let chunk_rows = (n_rows - row_start).min(rows_per_chunk);
        let dst_buf = &mut dst_chunk[..chunk_rows * dst_rb];
        let src_chunk = &raw_src[row_start * src_rb..(row_start + chunk_rows) * src_rb];

        if n_threads == 1 || chunk_rows < 16 {
            let mut f32_row = vec![0.0f32; n_cols];
            for r in 0..chunk_rows {
                dequantize_row_to_f32(
                    &src_chunk[r * src_rb..(r + 1) * src_rb],
                    src_dt,
                    n_cols,
                    1.0,
                    &mut f32_row,
                );
                let w_opt = imat_ref.map(|im| im.row_weights(global_row_base + row_start + r));
                quantize_row_from_f32_weighted(
                    &f32_row,
                    w_opt,
                    dst_dtype,
                    &mut dst_buf[r * dst_rb..(r + 1) * dst_rb],
                )?;
            }
        } else {
            let active_threads = n_threads.min(chunk_rows);
            let rows_per_thread = (chunk_rows + active_threads - 1) / active_threads;
            std::thread::scope(|scope| -> Result<(), String> {
                let mut handles = Vec::with_capacity(active_threads);
                for (t_idx, dst_part) in
                    dst_buf.chunks_mut(rows_per_thread * dst_rb).enumerate()
                {
                    let r0 = t_idx * rows_per_thread;
                    let r_cnt = dst_part.len() / dst_rb;
                    let src_part = &src_chunk[r0 * src_rb..(r0 + r_cnt) * src_rb];
                    let base_global_r = global_row_base + row_start + r0;
                    handles.push(scope.spawn(move || -> Result<(), String> {
                        let mut f32_row = vec![0.0f32; n_cols];
                        for r in 0..r_cnt {
                            dequantize_row_to_f32(
                                &src_part[r * src_rb..(r + 1) * src_rb],
                                src_dt,
                                n_cols,
                                1.0,
                                &mut f32_row,
                            );
                            let w_opt = imat_ref.map(|im| im.row_weights(base_global_r + r));
                            quantize_row_from_f32_weighted(
                                &f32_row,
                                w_opt,
                                dst_dtype,
                                &mut dst_part[r * dst_rb..(r + 1) * dst_rb],
                            )?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| "worker thread panicked".to_string())??;
                }
                Ok(())
            })?;
        }

        writer.write_all(dst_buf).map_err(w_err)?;
        if let Some((store, base_off)) = store_evict {
            madvise_dontneed_range(store, base_off + row_start * src_rb, chunk_rows * src_rb);
        }
        row_start += chunk_rows;
    }
    Ok(())
}

fn stream_emit_qwen4_tensor<W: Write>(
    st_dir: &mut MultiSafetensorsDir,
    emit: &Qwen4TensorEmit,
    imatrix: Option<&ImatrixStore>,
    threads: usize,
    writer: &mut W,
) -> Result<(), String> {
    let w_err = |e: std::io::Error| format!("write error on '{}': {}", emit.gguf_name, e);
    match &emit.op {
        Qwen4TensorOp::CastToF32 { src_name } => st_dir.with_tensor_bytes(src_name, true, |e, raw, _| {
            let n: usize = e.shape.iter().copied().product();
            let mut buf = Vec::with_capacity(n * 4);
            for i in 0..n {
                buf.extend_from_slice(&st_elem_to_f32(raw, e.dtype, i).to_le_bytes());
            }
            writer.write_all(&buf).map_err(w_err)
        }),
        Qwen4TensorOp::FoldPlusOneToF32 { src_name } => {
            st_dir.with_tensor_bytes(src_name, true, |e, raw, _| {
                let n: usize = e.shape.iter().copied().product();
                let mut buf = Vec::with_capacity(n * 4);
                for i in 0..n {
                    let folded = 1.0f32 + st_elem_to_f32(raw, e.dtype, i);
                    buf.extend_from_slice(&folded.to_le_bytes());
                }
                writer.write_all(&buf).map_err(w_err)
            })
        }
        Qwen4TensorOp::NegExpToF32 { src_name } => {
            st_dir.with_tensor_bytes(src_name, true, |e, raw, _| {
                let n: usize = e.shape.iter().copied().product();
                let mut buf = Vec::with_capacity(n * 4);
                for i in 0..n {
                    let a_log = st_elem_to_f32(raw, e.dtype, i);
                    let ssm_a = -(a_log.exp());
                    buf.extend_from_slice(&ssm_a.to_le_bytes());
                }
                writer.write_all(&buf).map_err(w_err)
            })
        }
        Qwen4TensorOp::QuantizeRows {
            src_name,
            n_cols,
            n_rows,
        } => {
            let imat_tensor = if emit.dst_dtype.is_abyss_native() {
                imatrix.and_then(|im| im.load_for_tensor(&emit.gguf_name, &emit.gguf_dims))
            } else {
                None
            };
            st_dir.with_tensor_bytes(src_name, true, |e, raw, store| {
                let src_dt = e.dtype.as_ggml_float()?;
                stream_float_rows_to_writer(
                    raw,
                    src_dt,
                    emit.dst_dtype,
                    *n_cols,
                    *n_rows,
                    imat_tensor.as_ref(),
                    0,
                    threads,
                    Some((store, e.data_start)),
                    writer,
                    &emit.gguf_name,
                )
            })
        }
        Qwen4TensorOp::SliceRows {
            src_name,
            n_cols,
            row_offset,
            n_rows,
        } => {
            let imat_tensor = if emit.dst_dtype.is_abyss_native() {
                imatrix.and_then(|im| im.load_for_tensor(&emit.gguf_name, &emit.gguf_dims))
            } else {
                None
            };
            // Don't evict the whole source tensor until the trailing slice is read; chunk eviction drops just this slice.
            st_dir.with_tensor_bytes(src_name, false, |e, raw, store| {
                let src_dt = e.dtype.as_ggml_float()?;
                let src_rb = src_dt.row_bytes(*n_cols);
                let byte_start = row_offset * src_rb;
                let byte_len = n_rows * src_rb;
                let slice_raw = &raw[byte_start..byte_start + byte_len];
                stream_float_rows_to_writer(
                    slice_raw,
                    src_dt,
                    emit.dst_dtype,
                    *n_cols,
                    *n_rows,
                    imat_tensor.as_ref(),
                    0,
                    threads,
                    Some((store, e.data_start + byte_start)),
                    writer,
                    &emit.gguf_name,
                )
            })
        }
        Qwen4TensorOp::SplitExpertsHalf {
            src_name,
            n_experts,
            half_rows,
            n_cols,
            second_half,
        } => {
            let imat_tensor = if emit.dst_dtype.is_abyss_native() {
                imatrix.and_then(|im| im.load_for_tensor(&emit.gguf_name, &emit.gguf_dims))
            } else {
                None
            };
            let imat_ref = imat_tensor.as_ref();
            // Evict full tensor once the second half (`ffn_up_exps`) drains.
            st_dir.with_tensor_bytes(src_name, *second_half, |e, raw, store| {
                let src_dt = e.dtype.as_ggml_float()?;
                let src_rb = src_dt.row_bytes(*n_cols);
                let dst_rb = emit.dst_dtype.row_bytes(*n_cols);
                let dst_dtype = emit.dst_dtype;
                let n_experts = *n_experts;
                let half_rows = *half_rows;
                let n_cols = *n_cols;
                let exp_src_stride = 2 * half_rows * src_rb;
                let half_src_off = if *second_half { half_rows * src_rb } else { 0 };
                let half_src_bytes = half_rows * src_rb;

                if dst_dtype == src_dt {
                    for ex in 0..n_experts {
                        let off = ex * exp_src_stride + half_src_off;
                        writer
                            .write_all(&raw[off..off + half_src_bytes])
                            .map_err(w_err)?;
                        if *second_half {
                            madvise_dontneed_range(
                                store,
                                e.data_start + ex * exp_src_stride,
                                exp_src_stride,
                            );
                        }
                    }
                    return Ok(());
                }

                let exp_dst_bytes = half_rows * dst_rb;
                let exps_per_chunk = (STREAM_CHUNK_BYTES / exp_dst_bytes.max(1))
                    .max(1)
                    .min(n_experts);
                let n_threads = threads.max(1);
                let mut chunk_buf = vec![0u8; exps_per_chunk * exp_dst_bytes];

                let mut e_start = 0usize;
                while e_start < n_experts {
                    let e_cnt = (n_experts - e_start).min(exps_per_chunk);
                    let total_chunk_rows = e_cnt * half_rows;
                    let dst_buf = &mut chunk_buf[..total_chunk_rows * dst_rb];

                    if n_threads == 1 || total_chunk_rows < 16 {
                        let mut f32_row = vec![0.0f32; n_cols];
                        for le in 0..e_cnt {
                            let ex = e_start + le;
                            let exp_base = ex * exp_src_stride + half_src_off;
                            for r in 0..half_rows {
                                let out_r = le * half_rows + r;
                                let src_off = exp_base + r * src_rb;
                                dequantize_row_to_f32(
                                    &raw[src_off..src_off + src_rb],
                                    src_dt,
                                    n_cols,
                                    1.0,
                                    &mut f32_row,
                                );
                                let w_opt = imat_ref.map(|im| im.row_weights(ex * half_rows + r));
                                quantize_row_from_f32_weighted(
                                    &f32_row,
                                    w_opt,
                                    dst_dtype,
                                    &mut dst_buf[out_r * dst_rb..(out_r + 1) * dst_rb],
                                )?;
                            }
                        }
                    } else {
                        let active_threads = n_threads.min(total_chunk_rows);
                        let rows_per_thread =
                            (total_chunk_rows + active_threads - 1) / active_threads;
                        std::thread::scope(|scope| -> Result<(), String> {
                            let mut handles = Vec::with_capacity(active_threads);
                            for (t_idx, dst_part) in
                                dst_buf.chunks_mut(rows_per_thread * dst_rb).enumerate()
                            {
                                let local_r0 = t_idx * rows_per_thread;
                                let r_cnt = dst_part.len() / dst_rb;
                                handles.push(scope.spawn(move || -> Result<(), String> {
                                    let mut f32_row = vec![0.0f32; n_cols];
                                    for i in 0..r_cnt {
                                        let global_local = local_r0 + i;
                                        let ex = e_start + (global_local / half_rows);
                                        let r = global_local % half_rows;
                                        let src_off =
                                            ex * exp_src_stride + half_src_off + r * src_rb;
                                        dequantize_row_to_f32(
                                            &raw[src_off..src_off + src_rb],
                                            src_dt,
                                            n_cols,
                                            1.0,
                                            &mut f32_row,
                                        );
                                        let w_opt =
                                            imat_ref.map(|im| im.row_weights(ex * half_rows + r));
                                        quantize_row_from_f32_weighted(
                                            &f32_row,
                                            w_opt,
                                            dst_dtype,
                                            &mut dst_part[i * dst_rb..(i + 1) * dst_rb],
                                        )?;
                                    }
                                    Ok(())
                                }));
                            }
                            for h in handles {
                                h.join().map_err(|_| "worker thread panicked".to_string())??;
                            }
                            Ok(())
                        })?;
                    }

                    writer.write_all(dst_buf).map_err(w_err)?;
                    if *second_half {
                        madvise_dontneed_range(
                            store,
                            e.data_start + e_start * exp_src_stride,
                            e_cnt * exp_src_stride,
                        );
                    }
                    e_start += e_cnt;
                }
                Ok(())
            })
        }
        Qwen4TensorOp::StreamConcatPleShards {
            shard_tensor_names,
            head_dim,
            total_rows,
        } => {
            let n_parts = shard_tensor_names.len();
            let mut rows_written = 0usize;
            let ple_t0 = Instant::now();
            for (idx, sname) in shard_tensor_names.iter().enumerate() {
                let part_rows = st_dir.with_tensor_bytes(sname, true, |e, raw, store| {
                    let src_dt = e.dtype.as_ggml_float()?;
                    let part_rows = e.shape[0];
                    stream_float_rows_to_writer(
                        raw,
                        src_dt,
                        emit.dst_dtype,
                        *head_dim,
                        part_rows,
                        None,
                        rows_written,
                        threads,
                        Some((store, e.data_start)),
                        writer,
                        &emit.gguf_name,
                    )?;
                    Ok(part_rows)
                })?;
                rows_written += part_rows;
                if n_parts >= 16 && ((idx + 1) % 16 == 0 || idx + 1 == n_parts) {
                    eprintln!(
                        "  [PLE] streamed {}/{} parts ({}/{} rows, {:.1}s)",
                        idx + 1,
                        n_parts,
                        rows_written,
                        total_rows,
                        ple_t0.elapsed().as_secs_f64()
                    );
                }
            }
            if rows_written != *total_rows {
                return Err(format!(
                    "PLE rows written {} != planned {}",
                    rows_written, total_rows
                ));
            }
            st_dir.evict_all_shards();
            Ok(())
        }
    }
}

fn pack_qwen4_safetensors(cfg: &Qwen4PackConfig) -> Result<Vec<PathBuf>, String> {
    let t0 = Instant::now();
    let model_dir = if cfg.input.is_dir() {
        cfg.input.clone()
    } else if cfg.input.is_file() {
        cfg.input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    } else {
        return Err(format!("Input path does not exist: {}", cfg.input.display()));
    };

    let mut st_dir = MultiSafetensorsDir::open(&cfg.input)?;
    let (pcfg, kvs) = parse_qwen4_config_and_metadata(&model_dir, &mut st_dir, cfg)?;
    let imatrix = match cfg.imatrix.as_ref() {
        Some(p) => Some(ImatrixStore::open(p)?),
        None => None,
    };
    let emits = plan_qwen4_safetensors(&st_dir, &pcfg, cfg, imatrix.as_ref())?;
    let shard_assign = assign_qwen4_shards(&emits, cfg.shard_max_bytes, cfg.isolate_ple_shard);
    let total_shards = shard_assign.len();

    // If `--output` is an existing dir or ends with path separator, place canonical filename inside it.
    let base_output = if cfg.output.is_dir()
        || cfg
            .output
            .to_str()
            .map(|s| s.ends_with('/') || s.ends_with('\\'))
            .unwrap_or(false)
    {
        cfg.output
            .join(format!("qwen4-35b-a3b-{}.gguf", cfg.preset.cli_name()))
    } else {
        cfg.output.clone()
    };

    let mut by_dtype: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut total_dst_bytes = 0usize;
    let mut non_ple_bytes = 0usize;
    let mut imatrix_matched = 0usize;
    for e in &emits {
        total_dst_bytes += e.dst_nbytes;
        if e.gguf_name != "per_layer_token_embd.weight" {
            non_ple_bytes += e.dst_nbytes;
        }
        if e.has_imatrix {
            imatrix_matched += 1;
        }
        let ent = by_dtype.entry(e.dst_dtype.name()).or_insert((0, 0));
        ent.0 += 1;
        ent.1 += e.dst_nbytes;
    }

    eprintln!(
        "[abyss-pack:qwen4] input={} ({} st shards, {}L, mtp={}L, ple={:?}) -> preset={} (ple={}, {} GGUF tensors, total={:.2} GiB, non_ple={:.2} GiB, shards={}, imatrix={}, threads={})",
        cfg.input.display(),
        st_dir.shard_count(),
        pcfg.n_layers,
        pcfg.mtp_layers,
        pcfg.ple_layers,
        cfg.preset.format_tag(cfg.q5_backbone),
        cfg.ple_type.as_ggml_type().name(),
        emits.len(),
        total_dst_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        non_ple_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_shards,
        imatrix_matched,
        cfg.threads,
    );
    for (name, (cnt, bytes)) in &by_dtype {
        eprintln!(
            "  dtype {:14}: {:4} tensors | {:8.2} MiB ({:6.2} GiB)",
            name,
            cnt,
            *bytes as f64 / (1024.0 * 1024.0),
            *bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }

    let mut out_paths = Vec::with_capacity(total_shards);
    for (s_idx, t_indices) in shard_assign.iter().enumerate() {
        let p = format_shard_path(&base_output, s_idx, total_shards);
        let s_bytes: usize = t_indices.iter().map(|&i| emits[i].dst_nbytes).sum();
        eprintln!(
            "  shard {}/{}: {} ({} tensors, {:.2} GiB)",
            s_idx + 1,
            total_shards,
            p.display(),
            t_indices.len(),
            s_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        out_paths.push(p);
    }

    if cfg.dry_run {
        return Ok(out_paths);
    }

    if let Some(parent) = out_paths[0].parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir {}: {}", parent.display(), e))?;
        }
    }

    let zeros = [0u8; GGUF_ALIGNMENT];
    let mut written_bytes = 0usize;
    let used_imatrix = imatrix_matched > 0;
    for (s_idx, t_indices) in shard_assign.iter().enumerate() {
        let shard_emits: Vec<&Qwen4TensorEmit> = t_indices.iter().map(|&i| &emits[i]).collect();
        let (hdr, offsets) = build_qwen4_shard_header(
            &kvs,
            s_idx,
            total_shards,
            emits.len(),
            &shard_emits,
            used_imatrix,
        );
        let out_path = &out_paths[s_idx];
        let file = File::create(out_path)
            .map_err(|e| format!("failed to create {}: {}", out_path.display(), e))?;
        let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);
        writer
            .write_all(&hdr)
            .map_err(|e| format!("header write failed: {}", e))?;

        let mut data_pos = 0usize;
        for (e, &target_off) in shard_emits.iter().zip(offsets.iter()) {
            if target_off > data_pos {
                writer
                    .write_all(&zeros[..target_off - data_pos])
                    .map_err(|err| format!("padding write failed: {}", err))?;
                data_pos = target_off;
            }
            stream_emit_qwen4_tensor(&mut st_dir, e, imatrix.as_ref(), cfg.threads, &mut writer)?;
            data_pos += e.dst_nbytes;
            written_bytes += e.dst_nbytes;
        }
        writer
            .flush()
            .map_err(|e| format!("flush failed on {}: {}", out_path.display(), e))?;
        st_dir.evict_all_shards();
        eprintln!(
            "[abyss-pack:qwen4] wrote shard {}/{}: {} ({:.2} GiB total, {:.1}s elapsed)",
            s_idx + 1,
            total_shards,
            out_path.display(),
            written_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );
    }

    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "[abyss-pack:qwen4] DONE in {:.2}s ({:.2} GiB/s)",
        elapsed,
        (written_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / elapsed.max(1e-6),
    );
    Ok(out_paths)
}

fn print_usage() {
    eprintln!(
        "Usage: abyss_pack [pack-qwen4|--qwen4-dflash2] --input <in.gguf|hf_model_dir|model.safetensors> --output <out.gguf> [OPTIONS]\n\
         Options:\n\
           --qwen4-dflash2          Pack RadixArk/Qwen4-35B-A3B-Dflash2 safetensors -> canonical dflash GGUF\n\
                                    (also auto-detected when --input is a DFlash2DraftModel dir with hidden_size=2048 & targets=[19,23,27,31,35]):\n\
                                      --preset q8         = [FLAGSHIP DEFAULT] Q8_0 all 2D projections & selector + F32 raw norms/base_kernel\n\
                                      --preset q5         = ABYSS_Q5_128Z6(105) 5L q/o/gate/up/down/fc/conv_proj + protected Q8_0 selector/KV + F32 norms\n\
                                      --preset bf16       = Lossless exact PyTorch parity (BF16 all 2D weights + F32 raw norms/base_kernel)\n\
           --preset <name>          Qwen4 / Qwen4-DFlash2 HF safetensors preset (also accepted by --format):\n\
                                      qwen4-q8            = [FLAGSHIP DEFAULT] Pure Q8_0 backbone/MoE/LM-head/embed + Q8_0 PLE + BF16 router/indexer/inject\n\
                                      qwen4-bf16          = Lossless exact PyTorch parity (BF16 weights, F32 norms/conv1d, default BF16 PLE)\n\
                                      qwen4-q5-hq         = Q5_128Z6(105) mid MoE + Q8_0 edge MoE/backbone/LM-head/embed + BF16 router/indexer/inject\n\
                                      qwen4-q4-hq         = Q4_128Z6(104) mid MoE + Q5_128Z6(105) edge MoE/backbone/LM-head + Q8_0 K/V/alpha/beta/PLE-proj/embed\n\
           --ple-type <type>        Qwen4 PLE table dtype: q8_0|iq4_nl|bf16 [default: q8_0 for qwen4-q8, bf16 for qwen4-bf16, iq4_nl for q4/q5]\n\
           --no-mtp                 Skip packing native MTP (mtp.*) layer weights for Qwen4 [default: pack if present]\n\
           --format q4|q5|q4-g32|q5-g32|qwen4-bf16|qwen4-q8|qwen4-q5-hq|qwen4-q4-hq|qwen4-dflash2-q8|qwen4-dflash2-q5|qwen4-dflash2-bf16|inkling-q5|inkling-q5-hq|inkling-q8|inkling-dflash2-q8|inkling-dflash2-q5|inkling-dflash2-q4\n\
                                    Target Abyss-Native format (auto-detects HF qwen4_moe / Qwen4 DFlash2 dir when --input is a directory):\n\
                                      q4                  = Q4-HQ: ABYSS_Q4_128Z6(104) routed MoE + Q5(105/103) always-active backbone [default]\n\
                                      q5                  = ABYSS_Q5_128Z6(105) + ABYSS_Q5_G32(103) for K=320\n\
                                      q4-g32              = ABYSS_Q4_G32(102) legacy alias\n\
                                      q5-g32              = ABYSS_Q5_G32(103) legacy alias\n\
                                      qwen4-dflash2-q8    = RadixArk/Qwen4-35B-A3B-Dflash2 safetensors -> canonical dflash GGUF (Q8_0)\n\
                                      qwen4-dflash2-q5    = RadixArk/Qwen4-35B-A3B-Dflash2 safetensors -> canonical dflash GGUF (ABYSS_Q5_128Z6 + Q8_0 selector/KV)\n\
                                      qwen4-dflash2-bf16  = RadixArk/Qwen4-35B-A3B-Dflash2 safetensors -> canonical dflash GGUF (lossless BF16)\n\
                                      inkling-q5          = Official Inkling-2-Mini safetensors -> zero-MoE-loss NVFP4(106)+MXFP8(107) + Q5(105) attn/LM-head\n\
                                      inkling-q5-hq       = Official Inkling-2-Mini safetensors -> zero-MoE-loss NVFP4(106)+MXFP8(107) + Q5(105) Q/gate/rel + Q8_0 K/V/Wo/LM-head\n\
                                      inkling-q8          = Official Inkling-2-Mini safetensors -> zero-MoE-loss NVFP4(106)+MXFP8(107) + Q8_0 attn/LM-head\n\
                                      inkling-dflash2-q8  = Official Inkling-2-Mini-DFlash2 safetensors -> canonical dflash GGUF (Q8_0)\n\
                                      inkling-dflash2-q5  = Official Inkling-2-Mini-DFlash2 safetensors -> canonical dflash GGUF (ABYSS_Q5_128Z6 + Q8_0 selector/KV)\n\
                                      inkling-dflash2-q4  = Official Inkling-2-Mini-DFlash2 safetensors -> canonical dflash GGUF (ABYSS_Q4_128Z6 + Q8_0 selector/KV)\n\
           --q5-backbone            Promote always-active HC/dense-attn/shexp/output.weight to Q5 (105/103) [default for q4/qwen4-q4-hq]\n\
           --uniform-q4             Disable Q5 backbone promotion and pack all dense/HC/shexp/output.weight at Q4 (104/102)\n\
           --upgrade-edge-layers    Bump blk.{{0,1,2,N-2,N-1}} MoE/shexp + output.weight (default ON for qwen4-q4-hq/qwen4-q5-hq)\n\
           --no-upgrade-edge-layers Disable edge layer promotion for qwen4-q4-hq/qwen4-q5-hq\n\
           --imatrix <path.gguf>    Apply llama.cpp imatrix (*.in_sum2/*.counts) importance-weighted MSE+LS refitting\n\
           --keep-lm-head-q8        Keep output.weight in Q8_0/original instead of packing to native format\n\
           --no-isolate-ple         Do not isolate per_layer_token_embd.weight onto its own dedicated final shard\n\
           --shard-gib <F>          Max shard size in GiB [default: 4.0 for Qwen4, 45.0 for GGUF->GGUF]\n\
           --threads <N>            Worker threads [default: available CPU cores]\n\
           --dry-run                Inspect tensor plan & shard layout without writing\n\
           -h, --help               Show this help message\n\
           -V, --version            Print version"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() <= 1 {
        print_usage();
        return;
    }
    match args[1].as_str() {
        "help" => {
            print_usage();
            return;
        }
        "version" | "-V" | "--version" => {
            println!("abyss_pack {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        _ => {}
    }
    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut format = PackFormat::Q4;
    let mut raw_format_str: Option<String> = None;
    let mut raw_preset_str: Option<String> = None;
    let mut inkling_mode: Option<InklingNativeMode> = None;
    let mut inkling_dflash2_mode: Option<InklingDFlash2Mode> = None;
    let mut qwen4_dflash2_flag = false;
    let mut qwen4_dflash2_mode: Option<Qwen4DFlash2Mode> = None;
    let mut qwen4_subcmd = false;
    let mut qwen4_preset: Option<Qwen4Preset> = None;
    let mut ple_type_override: Option<Qwen4PleType> = None;
    let mut pack_mtp = true;
    let mut q5_backbone_override: Option<bool> = None;
    let mut upgrade_edge_override: Option<bool> = None;
    let mut keep_lm_head_q8 = false;
    let mut isolate_ple_shard = true;
    let mut imatrix: Option<PathBuf> = None;
    let mut shard_gib_override: Option<f64> = None;
    let mut threads = default_threads;
    let mut dry_run = false;

    let mut i = 1usize;
    if args.get(1).map(|s| s.as_str()) == Some("pack-qwen4") {
        qwen4_subcmd = true;
        i = 2;
    }
    while i < args.len() {
        match args[i].as_str() {
            "--qwen4-dflash2" => qwen4_dflash2_flag = true,
            "--input" | "-i" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    input = Some(PathBuf::from(v));
                }
            }
            "--output" | "-o" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    output = Some(PathBuf::from(v));
                }
            }
            "--preset" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    raw_preset_str = Some(v.clone());
                    if let Some(m) = Qwen4DFlash2Mode::from_explicit_format_str(v) {
                        qwen4_dflash2_mode = Some(m);
                        qwen4_preset = None;
                        inkling_mode = None;
                        inkling_dflash2_mode = None;
                    } else if let Some(p) = Qwen4Preset::from_short_str(v) {
                        qwen4_preset = Some(p);
                        qwen4_dflash2_mode = None;
                        inkling_mode = None;
                        inkling_dflash2_mode = None;
                    } else if Qwen4DFlash2Mode::from_preset_str(v).is_some() {
                        qwen4_preset = None;
                        qwen4_dflash2_mode = None;
                        inkling_mode = None;
                        inkling_dflash2_mode = None;
                    } else {
                        eprintln!(
                            "error: unsupported --preset '{}' (expected qwen4-bf16, qwen4-q8, qwen4-q5-hq, qwen4-q4-hq, or for --qwen4-dflash2: q8, q5, bf16)",
                            v
                        );
                        std::process::exit(2);
                    }
                }
            }
            "--ple-type" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    match Qwen4PleType::from_str(v) {
                        Ok(pt) => ple_type_override = Some(pt),
                        Err(e) => {
                            eprintln!("error: {}", e);
                            std::process::exit(2);
                        }
                    }
                }
            }
            "--no-mtp" => pack_mtp = false,
            "--format" | "-f" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    raw_format_str = Some(v.clone());
                    if let Some(m) = Qwen4DFlash2Mode::from_explicit_format_str(v) {
                        qwen4_dflash2_mode = Some(m);
                        qwen4_preset = None;
                        inkling_mode = None;
                        inkling_dflash2_mode = None;
                    } else if let Some(p) = Qwen4Preset::from_str(v) {
                        qwen4_preset = Some(p);
                        qwen4_dflash2_mode = None;
                        inkling_mode = None;
                        inkling_dflash2_mode = None;
                    } else if qwen4_subcmd {
                        if let Some(p) = Qwen4Preset::from_short_str(v) {
                            qwen4_preset = Some(p);
                            qwen4_dflash2_mode = None;
                            inkling_mode = None;
                            inkling_dflash2_mode = None;
                        } else {
                            eprintln!(
                                "error: unsupported --format '{}' for pack-qwen4 (expected qwen4-bf16, qwen4-q8, qwen4-q5-hq, or qwen4-q4-hq)",
                                v
                            );
                            std::process::exit(2);
                        }
                    } else {
                        match v.trim().to_ascii_lowercase().as_str() {
                            "q4" | "q4-128z6" | "q4_128z6" | "abyss_q4_128z6" | "104" => {
                                format = PackFormat::Q4;
                                qwen4_preset = None;
                                qwen4_dflash2_mode = None;
                                inkling_mode = None;
                                inkling_dflash2_mode = None;
                            }
                            "q5" | "q5-128z6" | "q5_128z6" | "abyss_q5_128z6" | "105" => {
                                format = PackFormat::Q5;
                                qwen4_preset = None;
                                qwen4_dflash2_mode = None;
                                inkling_mode = None;
                                inkling_dflash2_mode = None;
                            }
                            "q4-g32" | "q4_g32" | "abyss_q4_g32" | "102" => {
                                format = PackFormat::Q4G32;
                                qwen4_preset = None;
                                qwen4_dflash2_mode = None;
                                inkling_mode = None;
                                inkling_dflash2_mode = None;
                            }
                            "q5-g32" | "q5_g32" | "abyss_q5_g32" | "103" => {
                                format = PackFormat::Q5G32;
                                qwen4_preset = None;
                                qwen4_dflash2_mode = None;
                                inkling_mode = None;
                                inkling_dflash2_mode = None;
                            }
                            "bf16" | "q8" | "q8_0" | "q5-hq" | "q5_hq" | "q4-hq" | "q4_hq" => {
                                qwen4_preset = Qwen4Preset::from_short_str(v);
                                qwen4_dflash2_mode = None;
                                inkling_mode = None;
                                inkling_dflash2_mode = None;
                            }
                            "inkling-q5" | "inkling_q5" | "inkling-native-q5" | "native-q5" => {
                                inkling_mode = Some(InklingNativeMode::NativeQ5);
                                inkling_dflash2_mode = None;
                                qwen4_dflash2_mode = None;
                                qwen4_preset = None;
                            }
                            "inkling-q5-hq"
                            | "inkling_q5_hq"
                            | "inkling-native-q5-hq"
                            | "native-q5-hq" => {
                                inkling_mode = Some(InklingNativeMode::NativeQ5Hq);
                                inkling_dflash2_mode = None;
                                qwen4_dflash2_mode = None;
                                qwen4_preset = None;
                            }
                            "inkling-q8" | "inkling_q8" | "inkling-native-q8" | "native-q8" => {
                                inkling_mode = Some(InklingNativeMode::NativeQ8);
                                inkling_dflash2_mode = None;
                                qwen4_dflash2_mode = None;
                                qwen4_preset = None;
                            }
                            "inkling-dflash2-q8"
                            | "inkling-dflash2-q8_0"
                            | "inkling_dflash2_q8"
                            | "inkling_dflash2_q8_0" => {
                                inkling_dflash2_mode = Some(InklingDFlash2Mode::Q8);
                                inkling_mode = None;
                                qwen4_dflash2_mode = None;
                                qwen4_preset = None;
                            }
                            "inkling-dflash2-q5" | "inkling_dflash2_q5" => {
                                inkling_dflash2_mode = Some(InklingDFlash2Mode::Q5);
                                inkling_mode = None;
                                qwen4_dflash2_mode = None;
                                qwen4_preset = None;
                            }
                            "inkling-dflash2-q4" | "inkling_dflash2_q4" => {
                                inkling_dflash2_mode = Some(InklingDFlash2Mode::Q4);
                                inkling_mode = None;
                                qwen4_dflash2_mode = None;
                                qwen4_preset = None;
                            }
                            other => {
                                eprintln!(
                                    "error: unsupported --format '{}' (expected q4, q5, q4-g32, q5-g32, qwen4-bf16, qwen4-q8, qwen4-q5-hq, qwen4-q4-hq, qwen4-dflash2-q8, qwen4-dflash2-q5, qwen4-dflash2-bf16, inkling-q5, inkling-q5-hq, inkling-q8, inkling-dflash2-q8, inkling-dflash2-q5, or inkling-dflash2-q4)",
                                    other
                                );
                                std::process::exit(2);
                            }
                        }
                    }
                }
            }
            "--q5-backbone" => q5_backbone_override = Some(true),
            "--uniform-q4" => q5_backbone_override = Some(false),
            "--upgrade-edge-layers" => upgrade_edge_override = Some(true),
            "--no-upgrade-edge-layers" => upgrade_edge_override = Some(false),
            "--imatrix" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    imatrix = Some(PathBuf::from(v));
                }
            }
            "--keep-lm-head-q8" => keep_lm_head_q8 = true,
            "--pack-lm-head" => keep_lm_head_q8 = false, // backward-compat alias (default in Phase 3)
            "--no-isolate-ple" => isolate_ple_shard = false,
            "--shard-gib" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if let Ok(parsed) = v.parse::<f64>() {
                        shard_gib_override = Some(parsed);
                    }
                }
            }
            "--threads" | "-t" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    threads = v.parse().unwrap_or(default_threads).max(1);
                }
            }
            "--dry-run" => dry_run = true,
            "--help" | "-h" => {
                print_usage();
                return;
            }
            "--version" | "-V" => {
                println!("abyss_pack {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            other => {
                eprintln!("error: unknown argument '{}'", other);
                print_usage();
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let (Some(input), Some(output)) = (input, output) else {
        print_usage();
        std::process::exit(2);
    };

    if let Some(mode) = inkling_mode {
        let icfg = InklingPackConfig {
            input,
            output,
            mode,
            threads,
            dry_run,
        };
        if let Err(e) = pack_inkling_safetensors(&icfg) {
            eprintln!("[abyss-pack:inkling] ERROR: {}", e);
            std::process::exit(1);
        }
        return;
    }

    if let Some(mode) = inkling_dflash2_mode {
        let dcfg = InklingDFlash2PackConfig {
            input,
            output,
            mode,
            threads,
            dry_run,
        };
        if let Err(e) = pack_inkling_dflash2_safetensors(&dcfg) {
            eprintln!("[abyss-pack:inkling-dflash2] ERROR: {}", e);
            std::process::exit(1);
        }
        return;
    }

    // Dispatch to RadixArk/Qwen4-35B-A3B-Dflash2 packer if explicitly requested
    // (`--qwen4-dflash2` or `--format/--preset qwen4-dflash2-{q8,q5,bf16}`) OR auto-detected
    // when `--input` is a directory with `architectures == ["DFlash2DraftModel"]`,
    // `hidden_size == 2048`, and `target_layer_ids == [19, 23, 27, 31, 35]`.
    let auto_qwen4_dflash2 = !qwen4_subcmd
        && !qwen4_dflash2_flag
        && qwen4_dflash2_mode.is_none()
        && is_qwen4_dflash2_hf_dir(&input);

    if qwen4_dflash2_flag || qwen4_dflash2_mode.is_some() || auto_qwen4_dflash2 {
        let mode = if let Some(m) = qwen4_dflash2_mode {
            m
        } else if let Some(ref ps) = raw_preset_str {
            match Qwen4DFlash2Mode::from_preset_str(ps) {
                Some(m) => m,
                None => {
                    eprintln!(
                        "error: unsupported --preset '{}' for --qwen4-dflash2 (expected q8, q5, or bf16)",
                        ps
                    );
                    std::process::exit(2);
                }
            }
        } else if let Some(ref fs_arg) = raw_format_str {
            match Qwen4DFlash2Mode::from_preset_str(fs_arg) {
                Some(m) => m,
                None => {
                    eprintln!(
                        "error: unsupported --format '{}' for --qwen4-dflash2 (expected q8, q5, bf16, qwen4-dflash2-q8, qwen4-dflash2-q5, or qwen4-dflash2-bf16)",
                        fs_arg
                    );
                    std::process::exit(2);
                }
            }
        } else {
            Qwen4DFlash2Mode::Q8
        };
        let dcfg = Qwen4DFlash2PackConfig {
            input,
            output,
            mode,
            threads,
            dry_run,
        };
        if let Err(e) = pack_qwen4_dflash2_safetensors(&dcfg) {
            eprintln!("[abyss-pack:qwen4-dflash2] ERROR: {}", e);
            std::process::exit(1);
        }
        return;
    }

    if let Some(ref ps) = raw_preset_str {
        if qwen4_preset.is_none() {
            eprintln!(
                "error: unsupported --preset '{}' (expected qwen4-bf16, qwen4-q8, qwen4-q5-hq, or qwen4-q4-hq)",
                ps
            );
            std::process::exit(2);
        }
    }

    // Dispatch to Qwen4 HF safetensors packer if explicitly selected (`pack-qwen4` / `--preset qwen4-*`)
    // OR auto-detected from HuggingFace `config.json` (`Qwen4MoeForConditionalGeneration` / `model_type == "qwen4_moe"`).
    let effective_qwen4_preset = if let Some(p) = qwen4_preset {
        Some(p)
    } else if qwen4_subcmd || is_qwen4_hf_dir(&input) {
        let inferred = raw_format_str
            .as_deref()
            .and_then(Qwen4Preset::from_short_str)
            .unwrap_or(Qwen4Preset::Q8);
        Some(inferred)
    } else {
        None
    };

    if let Some(preset) = effective_qwen4_preset {
        let ple_type = ple_type_override.unwrap_or_else(|| preset.default_ple_type());
        let q5_backbone = match preset {
            Qwen4Preset::Q4Hq => q5_backbone_override.unwrap_or(true),
            _ => false,
        };
        let upgrade_edge_layers = match preset {
            Qwen4Preset::Q4Hq | Qwen4Preset::Q5Hq => upgrade_edge_override.unwrap_or(true),
            Qwen4Preset::Bf16 | Qwen4Preset::Q8 => upgrade_edge_override.unwrap_or(false),
        };
        let shard_gib = shard_gib_override.unwrap_or(4.0);
        let qcfg = Qwen4PackConfig {
            input,
            output,
            preset,
            ple_type,
            pack_mtp,
            q5_backbone,
            upgrade_edge_layers,
            keep_lm_head_q8,
            isolate_ple_shard,
            imatrix,
            shard_max_bytes: ((shard_gib.max(0.01)) * 1024.0 * 1024.0 * 1024.0) as usize,
            threads,
            dry_run,
        };
        if let Err(e) = pack_qwen4_safetensors(&qcfg) {
            eprintln!("[abyss-pack:qwen4] ERROR: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let q5_backbone = match format {
        PackFormat::Q4 | PackFormat::Q4G32 => q5_backbone_override.unwrap_or(true),
        PackFormat::Q5 | PackFormat::Q5G32 => false,
    };
    let shard_gib = shard_gib_override.unwrap_or(45.0);

    let cfg = PackConfig {
        input,
        output,
        format,
        q5_backbone,
        upgrade_edge_layers: upgrade_edge_override.unwrap_or(false),
        keep_lm_head_q8,
        isolate_ple_shard,
        imatrix,
        shard_max_bytes: ((shard_gib.max(0.01)) * 1024.0 * 1024.0 * 1024.0) as usize,
        threads,
        dry_run,
    };

    if let Err(e) = pack_model(&cfg) {
        eprintln!("[abyss-pack] ERROR: {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abyss::gguf::GgufBuilder;

    #[test]
    fn test_abyss_pack_phase3_128z6_edge_and_imatrix_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "abyss_pack_p3_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        let in_path = dir.join("input.gguf");
        let mut b = GgufBuilder::new();
        b.add_str("general.architecture", "qwen4exp");
        b.add_u32("qwen4exp.block_count", 48);
        b.add_u32("qwen4exp.full_attention_interval", 4);
        b.add_u32("qwen4exp.attention.indexer.top_k", 2048);
        b.add_i32_array("qwen4exp.attention.compress_ratios", &[0i32; 48]);

        // 1. Norm (protected F32)
        let norm_f32: Vec<f32> = (0..128).map(|i| 1.0 + (i as f32) * 0.01).collect();
        b.add_tensor(
            "blk.0.hc_attn_norm.weight",
            &[128],
            GgmlType::F32,
            norm_f32.iter().flat_map(|f| f.to_le_bytes()).collect(),
        );

        // 2. Router (protected BF16 -> stays BF16)
        let router_bf16: Vec<u8> = (0..128 * 4)
            .flat_map(|i| abyss::quant::f32_to_bf16_rne(((i as f32) * 0.1).sin()).to_le_bytes())
            .collect();
        b.add_tensor(
            "blk.0.ffn_gate_inp.weight",
            &[128, 4],
            GgmlType::BF16,
            router_bf16,
        );

        // 3. attn_k (protected Q8_0 when packing from BF16)
        let attnk_bf16: Vec<u8> = (0..128 * 4)
            .flat_map(|i| abyss::quant::f32_to_bf16_rne(((i as f32) * 0.13).cos()).to_le_bytes())
            .collect();
        b.add_tensor("blk.3.attn_k.weight", &[128, 4], GgmlType::BF16, attnk_bf16);

        // 4. HC up (K = 320 -> ABYSS_Q5_G32(103) in Q4-HQ/Q5, ABYSS_Q4_G32(102) in --uniform-q4!)
        let hcup_f32: Vec<f32> = (0..320 * 4)
            .map(|i| ((i as f32) * 0.11).sin() * 0.8)
            .collect();
        b.add_tensor(
            "blk.5.hc_attn_up.weight",
            &[320, 4],
            GgmlType::F32,
            hcup_f32.iter().flat_map(|f| f.to_le_bytes()).collect(),
        );

        // 4b. Always-active dense attention & shared expert on mid-layer blk.5
        //     (promoted to 105 in Q4-HQ, stays 104 in --uniform-q4!)
        let dense_f32: Vec<f32> = (0..128 * 4)
            .map(|i| ((i as f32) * 0.15).cos() * 0.6)
            .collect();
        b.add_tensor(
            "blk.5.attn_qkv.weight",
            &[128, 4],
            GgmlType::F32,
            dense_f32.iter().flat_map(|f| f.to_le_bytes()).collect(),
        );
        b.add_tensor(
            "blk.5.ffn_gate_shexp.weight",
            &[128, 4],
            GgmlType::F32,
            dense_f32.iter().flat_map(|f| f.to_le_bytes()).collect(),
        );

        // 5. Edge-layer MoE (blk.0, K=128, N=8, E=2 -> upgraded 104->105 or 105->Q8_0!)
        let edge_moe_f32: Vec<f32> = (0..128 * 8 * 2)
            .map(|i| ((i as f32) * 0.19).cos() * 1.1)
            .collect();
        b.add_tensor(
            "blk.0.ffn_gate_exps.weight",
            &[128, 8, 2],
            GgmlType::F32,
            edge_moe_f32.iter().flat_map(|f| f.to_le_bytes()).collect(),
        );

        // 6. Mid-layer MoE (blk.5, K=128, N=8, E=2 -> 104 / 105, with outliers to test --imatrix!)
        let mut moe_f32 = vec![0.0f32; 128 * 8 * 2];
        for r in 0..16 {
            for k in 0..128 {
                moe_f32[r * 128 + k] = if k % 32 == 0 {
                    7.5 // low-importance outlier
                } else {
                    (((r * 128 + k) as f32) * 0.17).sin() * 0.7
                };
            }
        }
        b.add_tensor(
            "blk.5.ffn_gate_exps.weight",
            &[128, 8, 2],
            GgmlType::F32,
            moe_f32.iter().flat_map(|f| f.to_le_bytes()).collect(),
        );

        // 7. output.weight (K=128, N=8 -> 104/105 or upgraded with --upgrade-edge-layers!)
        let out_f32: Vec<f32> = (0..128 * 8)
            .map(|i| ((i as f32) * 0.21).sin() * 0.9)
            .collect();
        b.add_tensor(
            "output.weight",
            &[128, 8],
            GgmlType::F32,
            out_f32.iter().flat_map(|f| f.to_le_bytes()).collect(),
        );

        // 8. PLE embedding (isolated onto its own shard, BF16 -> IQ4_NL!)
        let ple_bf16: Vec<u8> = (0..32 * 4)
            .flat_map(|i| abyss::quant::f32_to_bf16_rne(((i as f32) * 0.23).cos()).to_le_bytes())
            .collect();
        b.add_tensor(
            "per_layer_token_embd.weight",
            &[32, 4],
            GgmlType::BF16,
            ple_bf16,
        );

        fs::write(&in_path, b.build()).unwrap();

        // Build synthetic imatrix GGUF for blk.5.ffn_gate_exps.weight ([128, 2] + counts [1, 2])
        // with expert 1 having count == 0 to verify mean-fallback handling!
        let imat_path = dir.join("imatrix.gguf");
        let mut im = GgufBuilder::new();
        im.add_str("general.type", "imatrix");
        let mut sum2 = vec![0.0f32; 128 * 2];
        for k in 0..128 {
            sum2[k] = if k % 32 == 0 { 0.1 } else { 1000.0 }; // expert 0 active
            sum2[128 + k] = 0.0; // expert 1 inactive -> falls back to expert 0 mean
        }
        let counts = [10.0f32, 0.0f32];
        im.add_tensor(
            "blk.5.ffn_gate_exps.weight.in_sum2",
            &[128, 2],
            GgmlType::F32,
            sum2.iter().flat_map(|f| f.to_le_bytes()).collect(),
        );
        im.add_tensor(
            "blk.5.ffn_gate_exps.weight.counts",
            &[1, 2],
            GgmlType::F32,
            counts.iter().flat_map(|f| f.to_le_bytes()).collect(),
        );
        fs::write(&imat_path, im.build()).unwrap();

        // Test default Q4-HQ (`q5_backbone = true`) + edge upgrade + imatrix vs unweighted,
        // `--uniform-q4` (`q5_backbone = false`), and Q5 + edge upgrade!
        let cfg_q4_u = PackConfig {
            input: in_path.clone(),
            output: dir.join("packed_q4hq_unweighted.gguf"),
            format: PackFormat::Q4,
            q5_backbone: true,
            upgrade_edge_layers: true,
            keep_lm_head_q8: false,
            isolate_ple_shard: true,
            imatrix: None,
            shard_max_bytes: 1024 * 1024,
            threads: 2,
            dry_run: false,
        };
        let shards_u = pack_model(&cfg_q4_u).unwrap();
        assert_eq!(shards_u.len(), 2, "expected GPU shard + isolated PLE shard");
        let re_u = MultiGgufFile::open(&shards_u[0]).unwrap();
        assert_eq!(re_u.tensor_count(), 10);
        assert!(matches!(
            re_u.metadata().get("abyss.q5_backbone"),
            Some(GgufValue::Bool(true))
        ));
        let repaired_cr = re_u
            .metadata()
            .get("qwen4exp.attention.compress_ratios")
            .and_then(|v| v.as_usize_vec())
            .expect("repaired compress_ratios");
        assert_eq!(repaired_cr.len(), 48);
        for (il, &r) in repaired_cr.iter().enumerate() {
            assert_eq!(r, if (il + 1) % 4 == 0 { 4 } else { 0 });
        }
        assert_eq!(
            re_u.get_tensor("blk.0.hc_attn_norm.weight").unwrap().info.dtype,
            GgmlType::F32
        );
        assert_eq!(
            re_u.get_tensor("blk.0.ffn_gate_inp.weight").unwrap().info.dtype,
            GgmlType::BF16
        );
        assert_eq!(
            re_u.get_tensor("blk.3.attn_k.weight").unwrap().info.dtype,
            GgmlType::Q8_0
        );
        // Q4-HQ: always-active backbone (HC, dense attn, shared expert, output.weight) -> Q5 (105/103)!
        assert_eq!(
            re_u.get_tensor("blk.5.hc_attn_up.weight").unwrap().info.dtype,
            GgmlType::AbyssQ5G32
        );
        assert_eq!(
            re_u.get_tensor("blk.5.attn_qkv.weight").unwrap().info.dtype,
            GgmlType::AbyssQ5_128Z6
        );
        assert_eq!(
            re_u.get_tensor("blk.5.ffn_gate_shexp.weight").unwrap().info.dtype,
            GgmlType::AbyssQ5_128Z6
        );
        // Edge-layer routed MoE -> upgraded to 105; mid-layer routed MoE -> stays 104!
        assert_eq!(
            re_u.get_tensor("blk.0.ffn_gate_exps.weight").unwrap().info.dtype,
            GgmlType::AbyssQ5_128Z6
        );
        assert_eq!(
            re_u.get_tensor("blk.5.ffn_gate_exps.weight").unwrap().info.dtype,
            GgmlType::AbyssQ4_128Z6
        );
        assert_eq!(
            re_u.get_tensor("output.weight").unwrap().info.dtype,
            GgmlType::AbyssQ5_128Z6
        );
        assert_eq!(
            re_u.get_tensor("per_layer_token_embd.weight").unwrap().info.dtype,
            GgmlType::IQ4_NL
        );
        assert_eq!(
            re_u.get_tensor("per_layer_token_embd.weight").unwrap().shard_idx,
            1
        );

        // Verify Q4-HQ keeps output.weight at 105 even when --upgrade-edge-layers is false,
        // while --uniform-q4 (q5_backbone = false) packs HC/dense/shexp/output.weight at Q4 (104/102)!
        let mut cfg_q4_hq_no_edge = cfg_q4_u.clone();
        cfg_q4_hq_no_edge.upgrade_edge_layers = false;
        assert_eq!(
            select_target_dtype("output.weight", &[2560, 248320], GgmlType::BF16, &cfg_q4_hq_no_edge, 48),
            GgmlType::AbyssQ5_128Z6
        );
        let mut cfg_uniform_q4 = cfg_q4_hq_no_edge.clone();
        cfg_uniform_q4.q5_backbone = false;
        assert_eq!(
            select_target_dtype("blk.5.hc_attn_up.weight", &[320, 4], GgmlType::F32, &cfg_uniform_q4, 48),
            GgmlType::AbyssQ4G32
        );
        assert_eq!(
            select_target_dtype("blk.5.attn_qkv.weight", &[2560, 6144], GgmlType::BF16, &cfg_uniform_q4, 48),
            GgmlType::AbyssQ4_128Z6
        );
        assert_eq!(
            select_target_dtype("blk.5.ffn_gate_shexp.weight", &[2560, 640], GgmlType::BF16, &cfg_uniform_q4, 48),
            GgmlType::AbyssQ4_128Z6
        );
        assert_eq!(
            select_target_dtype("output.weight", &[2560, 248320], GgmlType::BF16, &cfg_uniform_q4, 48),
            GgmlType::AbyssQ4_128Z6
        );

        let mut cfg_q4_im = cfg_q4_u.clone();
        cfg_q4_im.output = dir.join("packed_q4_imatrix.gguf");
        cfg_q4_im.imatrix = Some(imat_path.clone());
        let shards_im = pack_model(&cfg_q4_im).unwrap();
        let re_im = MultiGgufFile::open(&shards_im[0]).unwrap();
        let dec_u = re_u.tensor_to_f32_vec("blk.5.ffn_gate_exps.weight").unwrap();
        let dec_im = re_im.tensor_to_f32_vec("blk.5.ffn_gate_exps.weight").unwrap();
        let wmse = |dec: &[f32]| -> f64 {
            let mut s = 0.0f64;
            for r in 0..16 {
                for k in 0..128 {
                    let w = if k % 32 == 0 { 0.01f64 } else { 100.0f64 };
                    let d = (moe_f32[r * 128 + k] - dec[r * 128 + k]) as f64;
                    s += w * d * d;
                }
            }
            s
        };
        assert!(
            wmse(&dec_im) < wmse(&dec_u),
            "imatrix Q4 weighted MSE ({:.4}) should beat unweighted ({:.4})",
            wmse(&dec_im),
            wmse(&dec_u)
        );

        // Test Q5 + edge upgrade (edge blk.0 MoE + output.weight -> Q8_0, mid blk.5 -> 105, K=320 -> 103!)
        let cfg_q5 = PackConfig {
            input: in_path,
            output: dir.join("packed_q5.gguf"),
            format: PackFormat::Q5,
            q5_backbone: false,
            upgrade_edge_layers: true,
            keep_lm_head_q8: false,
            isolate_ple_shard: true,
            imatrix: Some(imat_path),
            shard_max_bytes: 1024 * 1024,
            threads: 2,
            dry_run: false,
        };
        let shards_q5 = pack_model(&cfg_q5).unwrap();
        let re_q5 = MultiGgufFile::open(&shards_q5[0]).unwrap();
        assert_eq!(
            re_q5.get_tensor("blk.5.hc_attn_up.weight").unwrap().info.dtype,
            GgmlType::AbyssQ5G32
        );
        assert_eq!(
            re_q5.get_tensor("blk.0.ffn_gate_exps.weight").unwrap().info.dtype,
            GgmlType::Q8_0
        );
        assert_eq!(
            re_q5.get_tensor("blk.5.ffn_gate_exps.weight").unwrap().info.dtype,
            GgmlType::AbyssQ5_128Z6
        );
        assert_eq!(
            re_q5.get_tensor("output.weight").unwrap().info.dtype,
            GgmlType::Q8_0
        );
        // Verify F32 ffn_gate_inp.weight (from convert_hf_to_gguf.py) is cast cleanly to lossless BF16,
        // while ffn_gate_inp_shexp.weight stays F32.
        assert_eq!(
            select_target_dtype("blk.0.ffn_gate_inp.weight", &[2560, 512], GgmlType::F32, &cfg_q4_u, 48),
            GgmlType::BF16
        );
        assert_eq!(
            select_target_dtype("blk.0.ffn_gate_inp_shexp.weight", &[2560, 1], GgmlType::F32, &cfg_q4_u, 48),
            GgmlType::F32
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_inkling_safetensors_packer_zero_moe_loss_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "abyss_pack_inkling_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        // Tiny synthetic 6-layer Inkling2Loop (L0..3 NVFP4, L4..5 MXFP8; Full at [1, 3, 5]; loop core [2, 4))
        let embd = 128usize;
        let n_layers = 6usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let head_dim = 32usize;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let d_rel = 4usize;
        let rel_extent = 8usize;
        let swa_window = 8usize;
        let n_conv = 4usize;
        let n_exp = 2usize;
        let moe_ff = 128usize;
        let rank = 8usize;
        let vocab_pad = 16usize;
        let vocab_unpad = 14usize;

        let config_json = format!(
            r#"{{
              "model_type": "inkling2_loop",
              "eos_token_id": 12,
              "text_config": {{
                "hidden_size": {embd},
                "num_hidden_layers": {n_layers},
                "vocab_size": {vocab_pad},
                "unpadded_vocab_size": {vocab_unpad},
                "num_attention_heads": {n_head},
                "num_key_value_heads": {n_head_kv},
                "head_dim": {head_dim},
                "d_rel": {d_rel},
                "rel_extent": {rel_extent},
                "sliding_window_size": {swa_window},
                "local_layer_ids": [0, 2, 4],
                "sconv_kernel_size": {n_conv},
                "n_layers_per_attn_res_block": 2,
                "n_routed_experts": {n_exp},
                "num_experts_per_tok": 2,
                "intermediate_size": {moe_ff},
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 22.627417,
                "rel_l2_clip_threshold": 8.0,
                "log_scaling_n_floor": 8192,
                "log_scaling_alpha": 0.1,
                "final_logit_softcapping": 30.0,
                "loop_config": {{
                  "core_start": 2,
                  "core_end": 4,
                  "num_passes": 3,
                  "gate_rank": {rank},
                  "is_varloop": false
                }}
              }}
            }}"#
        );
        fs::write(dir.join("config.json"), config_json).unwrap();

        // Build synthetic safetensors file with known non-trivial values to test de-interleave,
        // flip(0).T, transpose, cross-pass query stacking, and bit-exact NVFP4/MXFP8 copy!
        let mut hdr_entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|v| abyss::quant::f32_to_bf16_rne(*v).to_le_bytes())
                .collect()
        };
        let bf16_pattern = |n: usize, seed: f32| -> Vec<u8> {
            let v: Vec<f32> = (0..n).map(|k| ((k as f32) * 0.07 + seed).sin() * 0.5).collect();
            bf16_bytes(&v)
        };

        hdr_entries.push(("model.llm.embed.weight".into(), "BF16", vec![vocab_pad, embd], bf16_pattern(vocab_pad * embd, 0.1)));
        hdr_entries.push(("model.llm.embed_norm.weight".into(), "BF16", vec![embd], bf16_bytes(&vec![1.0; embd])));
        hdr_entries.push(("model.llm.norm.weight".into(), "BF16", vec![embd], bf16_bytes(&vec![1.0; embd])));
        hdr_entries.push(("model.llm.attn_res.output_query".into(), "F32", vec![embd], f32_bytes(&vec![0.5; embd])));
        hdr_entries.push(("model.llm.unembed.weight".into(), "BF16", vec![vocab_pad, embd], bf16_pattern(vocab_pad * embd, 0.2)));

        // Cross-pass queries: 2 core layers -> shape [4, embd] each with distinct markers!
        let mut cp_q = vec![0.0f32; 4 * embd];
        let mut cp_kv = vec![0.0f32; 4 * embd];
        for r in 0..4 {
            for j in 0..embd {
                cp_q[r * embd + j] = 10.0 + (r as f32);
                cp_kv[r * embd + j] = 20.0 + (r as f32);
            }
        }
        hdr_entries.push(("model.llm.middle_cycle_cross_pass_queries".into(), "F32", vec![4, embd], f32_bytes(&cp_q)));
        hdr_entries.push(("model.llm.middle_cycle_cross_pass_kv_queries".into(), "F32", vec![4, embd], f32_bytes(&cp_kv)));

        for i in 0..n_layers {
            let is_swa = i % 2 == 0;
            if i > 0 {
                let q_shape = if is_swa { vec![embd] } else { vec![3, embd] };
                let q_len: usize = q_shape.iter().product();
                hdr_entries.push((format!("model.llm.attn_res.attn_queries.{}", i - 1), "F32", q_shape, f32_bytes(&vec![0.25; q_len])));
            }
            hdr_entries.push((format!("model.llm.attn_res.mlp_queries.{i}"), "F32", vec![embd], f32_bytes(&vec![0.35; embd])));

            let lp = format!("model.llm.layers.{i}.");
            if is_swa {
                hdr_entries.push((format!("{lp}attn_norm.weight"), "BF16", vec![embd], bf16_bytes(&vec![1.0; embd])));
                hdr_entries.push((format!("{lp}attn.k_sconv.weight"), "BF16", vec![kv_dim, 1, n_conv], bf16_pattern(kv_dim * n_conv, 1.0)));
                hdr_entries.push((format!("{lp}attn.v_sconv.weight"), "BF16", vec![kv_dim, 1, n_conv], bf16_pattern(kv_dim * n_conv, 2.0)));
            } else {
                hdr_entries.push((format!("{lp}q_input_norm.weight"), "BF16", vec![embd], bf16_bytes(&vec![1.0; embd])));
                hdr_entries.push((format!("{lp}k_input_norm.weight"), "BF16", vec![embd], bf16_bytes(&vec![1.0; embd])));
                hdr_entries.push((format!("{lp}v_input_norm.weight"), "BF16", vec![embd], bf16_bytes(&vec![1.0; embd])));
                // `static_w` [4, kv_dim] with distinctive (k, c) values to verify flip(0).T!
                let mut sw = vec![0.0f32; n_conv * kv_dim];
                for k in 0..n_conv {
                    for c in 0..kv_dim {
                        sw[k * kv_dim + c] = (k as f32) * 100.0 + (c as f32);
                    }
                }
                hdr_entries.push((format!("{lp}attn.k_sconv.static_w"), "BF16", vec![n_conv, kv_dim], bf16_bytes(&sw)));
                hdr_entries.push((format!("{lp}attn.v_sconv.static_w"), "BF16", vec![n_conv, kv_dim], bf16_bytes(&sw)));
                hdr_entries.push((format!("{lp}attn.k_sconv.weight_proj"), "BF16", vec![n_conv * n_head_kv, embd], bf16_pattern(n_conv * n_head_kv * embd, 3.0)));
                hdr_entries.push((format!("{lp}attn.v_sconv.weight_proj"), "BF16", vec![n_conv * n_head_kv, embd], bf16_pattern(n_conv * n_head_kv * embd, 4.0)));
            }

            hdr_entries.push((format!("{lp}attn.wq_du.weight"), "BF16", vec![q_dim, embd], bf16_pattern(q_dim * embd, 0.3)));
            hdr_entries.push((format!("{lp}attn.wk_dv.weight"), "BF16", vec![kv_dim, embd], bf16_pattern(kv_dim * embd, 0.4)));
            hdr_entries.push((format!("{lp}attn.wv_dv.weight"), "BF16", vec![kv_dim, embd], bf16_pattern(kv_dim * embd, 0.5)));
            hdr_entries.push((format!("{lp}attn.wo_ud.weight"), "BF16", vec![embd, q_dim], bf16_pattern(embd * q_dim, 0.6)));
            hdr_entries.push((format!("{lp}attn.gate_attn.weight"), "BF16", vec![q_dim, embd], bf16_pattern(q_dim * embd, 0.7)));
            hdr_entries.push((format!("{lp}attn.wr_du.weight"), "BF16", vec![d_rel * n_head, embd], bf16_pattern(d_rel * n_head * embd, 0.8)));
            hdr_entries.push((format!("{lp}attn.attn_sink_proj.weight"), "BF16", vec![n_head, embd], bf16_pattern(n_head * embd, 0.9)));
            hdr_entries.push((format!("{lp}attn.q_l2_clip.scale"), "BF16", vec![n_head, head_dim], bf16_bytes(&vec![1.0; n_head * head_dim])));
            hdr_entries.push((format!("{lp}attn.rel_l2_clip.scale"), "BF16", vec![n_head, d_rel], bf16_bytes(&vec![1.0; n_head * d_rel])));

            // `rel_logits_proj.proj` [d_rel, rel_extent] with marker values to verify .T!
            let mut rb = vec![0.0f32; d_rel * rel_extent];
            for r in 0..d_rel {
                for e in 0..rel_extent {
                    rb[r * rel_extent + e] = (r as f32) * 16.0 + (e as f32);
                }
            }
            hdr_entries.push((format!("{lp}attn.rel_logits_proj.proj"), "BF16", vec![d_rel, rel_extent], bf16_bytes(&rb)));
            hdr_entries.push((format!("{lp}attn_sconv.weight"), "BF16", vec![embd, 1, n_conv], bf16_pattern(embd * n_conv, 1.1)));
            hdr_entries.push((format!("{lp}mlp_sconv.weight"), "BF16", vec![embd, 1, n_conv], bf16_pattern(embd * n_conv, 1.2)));
            hdr_entries.push((format!("{lp}mlp_norm.weight"), "BF16", vec![embd], bf16_bytes(&vec![1.0; embd])));
            hdr_entries.push((format!("{lp}mlp.gate.weight"), "BF16", vec![n_exp, embd], bf16_pattern(n_exp * embd, 1.3)));
            hdr_entries.push((format!("{lp}mlp.gate.bias"), "F32", vec![n_exp], f32_bytes(&vec![0.0; n_exp])));

            if i < 4 {
                // NVFP4: w13 rows interleaved (even rows = 0x22 -> 1.0, odd rows = 0x44 -> 2.0)
                let mut w13 = vec![0u8; n_exp * (2 * moe_ff) * (embd / 2)];
                for e in 0..n_exp {
                    for r in 0..(2 * moe_ff) {
                        let fill = if r % 2 == 0 { 0x22u8 } else { 0x44u8 };
                        let off = (e * 2 * moe_ff + r) * (embd / 2);
                        w13[off..off + embd / 2].fill(fill);
                    }
                }
                let s13 = vec![0x38u8; n_exp * (2 * moe_ff) * (embd / 16)]; // scale = 1.0
                let w2 = vec![0x33u8; n_exp * embd * (moe_ff / 2)]; // 1.5
                let s2 = vec![0x40u8; n_exp * embd * (moe_ff / 32 * 2)]; // 2.0
                hdr_entries.push((format!("{lp}mlp.experts.w13_weight"), "U8", vec![n_exp, 2 * moe_ff, embd / 2], w13));
                hdr_entries.push((format!("{lp}mlp.experts.w13_weight_scale"), "F8_E4M3", vec![n_exp, 2 * moe_ff, embd / 16], s13));
                hdr_entries.push((format!("{lp}mlp.experts.w13_weight_amax"), "F32", vec![n_exp], f32_bytes(&[2688.0, 5376.0])));
                hdr_entries.push((format!("{lp}mlp.experts.w13_weight_outer_scale_denominator"), "F32", vec![1], f32_bytes(&[2688.0])));
                hdr_entries.push((format!("{lp}mlp.experts.w2_weight"), "U8", vec![n_exp, embd, moe_ff / 2], w2));
                hdr_entries.push((format!("{lp}mlp.experts.w2_weight_scale"), "F8_E4M3", vec![n_exp, embd, moe_ff / 16], s2));
                hdr_entries.push((format!("{lp}mlp.experts.w2_weight_amax"), "F32", vec![n_exp], f32_bytes(&[1344.0, 2688.0])));
                hdr_entries.push((format!("{lp}mlp.experts.w2_weight_outer_scale_denominator"), "F32", vec![1], f32_bytes(&[2688.0])));
            } else {
                // MXFP8: w13 even rows = 0x38 (1.0), odd rows = 0x40 (2.0); UE8M0 scale = 127 (1.0)
                let mut w13 = vec![0u8; n_exp * (2 * moe_ff) * embd];
                for e in 0..n_exp {
                    for r in 0..(2 * moe_ff) {
                        let fill = if r % 2 == 0 { 0x38u8 } else { 0x40u8 };
                        let off = (e * 2 * moe_ff + r) * embd;
                        w13[off..off + embd].fill(fill);
                    }
                }
                let s13 = vec![127u8; n_exp * (2 * moe_ff) * (embd / 32)];
                let w2 = vec![0x3Cu8; n_exp * embd * moe_ff]; // 1.5
                let s2 = vec![128u8; n_exp * embd * (moe_ff / 32)]; // 2.0
                hdr_entries.push((format!("{lp}mlp.experts.w13_weight"), "F8_E4M3", vec![n_exp, 2 * moe_ff, embd], w13));
                hdr_entries.push((format!("{lp}mlp.experts.w13_weight_scale"), "U8", vec![n_exp, 2 * moe_ff, embd / 32], s13));
                hdr_entries.push((format!("{lp}mlp.experts.w2_weight"), "F8_E4M3", vec![n_exp, embd, moe_ff], w2));
                hdr_entries.push((format!("{lp}mlp.experts.w2_weight_scale"), "U8", vec![n_exp, embd, moe_ff / 32], s2));
            }

            if (2..4).contains(&i) {
                for tag in ["attn", "k", "v", "mlp"] {
                    hdr_entries.push((format!("{lp}controllers.{tag}.down_weight"), "BF16", vec![rank, 2 * embd], bf16_pattern(rank * 2 * embd, 2.0)));
                    hdr_entries.push((format!("{lp}controllers.{tag}.gain_weight"), "BF16", vec![embd, rank], bf16_pattern(embd * rank, 2.1)));
                    hdr_entries.push((format!("{lp}controllers.{tag}.forget_weight"), "BF16", vec![embd, rank], bf16_pattern(embd * rank, 2.2)));
                }
            }
        }

        // Write synthetic safetensors file
        let mut json_hdr = String::from("{");
        let mut data_blob = Vec::new();
        for (idx, (name, dtype, shape, bytes)) in hdr_entries.iter().enumerate() {
            if idx > 0 {
                json_hdr.push(',');
            }
            let start = data_blob.len();
            data_blob.extend_from_slice(bytes);
            let end = data_blob.len();
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            json_hdr.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                name,
                dtype,
                shape_s.join(","),
                start,
                end
            ));
        }
        json_hdr.push('}');
        let mut st_file = Vec::with_capacity(8 + json_hdr.len() + data_blob.len());
        st_file.extend_from_slice(&(json_hdr.len() as u64).to_le_bytes());
        st_file.extend_from_slice(json_hdr.as_bytes());
        st_file.extend_from_slice(&data_blob);
        fs::write(dir.join("model-00001-of-00001.safetensors"), &st_file).unwrap();

        // Pack BOTH Inkling-Native-Q5 AND Inkling-Native-Q8 and verify 0 missing tensors & bit-exact transforms!
        for (mode, fname, expected_attn_dt) in [
            (InklingNativeMode::NativeQ5, "native_q5.gguf", GgmlType::AbyssQ5_128Z6),
            (InklingNativeMode::NativeQ8, "native_q8.gguf", GgmlType::Q8_0),
        ] {
            let out_path = dir.join(fname);
            pack_inkling_safetensors(&InklingPackConfig {
                input: dir.clone(),
                output: out_path.clone(),
                mode,
                threads: 2,
                dry_run: false,
            })
            .unwrap();

            let multi = MultiGgufFile::open(&out_path).unwrap();
            let audit = abyss::inkling_engine::audit_inkling_tensors(&multi).unwrap();
            assert!(audit.missing_tensors.is_empty(), "missing: {:?}", audit.missing_tensors);
            assert!(audit.unexpected_tensors.is_empty(), "unexpected: {:?}", audit.unexpected_tensors);
            assert!(audit.shape_errors.is_empty(), "shape errors: {:?}", audit.shape_errors);

            assert_eq!(multi.get_tensor("blk.0.attn_q.weight").unwrap().info.dtype, expected_attn_dt);
            assert_eq!(multi.get_tensor("output.weight").unwrap().info.dtype, expected_attn_dt);
            assert_eq!(multi.get_tensor("blk.0.ffn_gate_up_exps.weight").unwrap().info.dtype, GgmlType::NvFp4);
            assert_eq!(multi.get_tensor("blk.4.ffn_gate_up_exps.weight").unwrap().info.dtype, GgmlType::MxFp8);

            // Verify NVFP4 companion scale `[1.0, 2.0]` and bit-exact w13 de-interleave!
            let s0 = multi.tensor_to_f32_vec("blk.0.ffn_gate_up_exps.scale").unwrap();
            assert_eq!(s0, vec![1.0, 2.0]);
            let (_, w13_nv_raw) = multi.tensor_bytes("blk.0.ffn_gate_up_exps.weight").unwrap();
            let rb = GgmlType::NvFp4.row_bytes(embd);
            let mut row = vec![0.0f32; embd];
            // Expert 1, gate row 0 (was even row 0 -> 1.0) * scale[1]=2.0 => 2.0
            let e1_off = (1 * 2 * moe_ff) * rb;
            dequantize_row_to_f32(&w13_nv_raw[e1_off..e1_off + rb], GgmlType::NvFp4, embd, s0[1], &mut row);
            assert!(row.iter().all(|&v| v == 2.0));
            // Expert 1, up row 0 (at row moe_ff, was odd row 1 -> 2.0) * scale[1]=2.0 => 4.0
            let e1_up = (1 * 2 * moe_ff + moe_ff) * rb;
            dequantize_row_to_f32(&w13_nv_raw[e1_up..e1_up + rb], GgmlType::NvFp4, embd, s0[1], &mut row);
            assert!(row.iter().all(|&v| v == 4.0));

            // Verify MXFP8 w13 de-interleave (gate=1.0, up=2.0) and w2 (=1.5 * 2.0 = 3.0)
            let w13_mx = multi.tensor_to_f32_vec("blk.4.ffn_gate_up_exps.weight").unwrap();
            assert_eq!(w13_mx[0], 1.0); // gate row 0
            assert_eq!(w13_mx[moe_ff * embd], 2.0); // up row 0
            let w2_mx = multi.tensor_to_f32_vec("blk.4.ffn_down_exps.weight").unwrap();
            assert!(w2_mx.iter().all(|&v| v == 3.0));

            // Verify Full-layer static_w flip(0).T (`out[c, k] = src[3 - k, c]`)
            let kconv1 = multi.tensor_to_f32_vec("blk.1.attn_k_conv.weight").unwrap();
            assert_eq!(kconv1[0], 300.0); // c=0, k=0 -> src[3, 0] = 300
            assert_eq!(kconv1[3], 0.0);   // c=0, k=3 -> src[0, 0] = 0
            assert_eq!(kconv1[5 * n_conv + 1], 205.0); // c=5, k=1 -> src[2, 5] = 205

            // Verify rel_logits_proj.proj transpose (`out[e, r] = src[r, e]`)
            let rb0 = multi.tensor_to_f32_vec("blk.0.attn_rel_bias.weight").unwrap();
            assert_eq!(rb0[3 * d_rel + 2], 2.0 * 16.0 + 3.0);

            // Verify loop_msg_query stacking `[q[2*i], kv[2*i], kv[2*i+1], q[2*i+1]]`
            let mq3 = multi.tensor_to_f32_vec("blk.3.loop_msg_query.weight").unwrap(); // core_i = 1
            assert_eq!(mq3[0], 12.0);           // q[2]
            assert_eq!(mq3[embd], 22.0);        // kv[2]
            assert_eq!(mq3[2 * embd], 23.0);    // kv[3]
            assert_eq!(mq3[3 * embd], 13.0);    // q[3]

            // Load via InklingWeights host-only resolver -> 0 errors!
            let _weights = abyss::inkling_engine::InklingWeights::from_multi_gguf_host_only(multi).unwrap();
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_inkling_dflash2_safetensors_packer_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "abyss_pack_inkling_dflash2_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        let n_layers = 2usize;
        let embd = 128usize;
        let n_ff = 256usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let head_dim = 32usize;
        let q_dim = n_head * head_dim; // 128
        let kv_dim = n_head_kv * head_dim; // 64
        let conv_k = 2usize;
        let conv_g = 16usize;
        let conv_proj_dim = 2 * conv_k * (embd / conv_g); // 32
        let sel_rank = 32usize;
        let vocab = 64usize;
        let n_targets = 4usize;

        let config_json = format!(
            r#"{{
              "architectures": ["DFlash2DraftModel"],
              "dflash_config": {{
                "block_size": 8,
                "conv_group_size": {conv_g},
                "conv_kernel_size": {conv_k},
                "final_logit_softcapping": 30.0,
                "mask_token_id": 200056,
                "selector_rank": {sel_rank},
                "selector_softcap_mode": "after_correction",
                "selector_top_k": 16,
                "target_layer_ids": [5, 23, 41, 48]
              }},
              "head_dim": {head_dim},
              "hidden_size": {embd},
              "intermediate_size": {n_ff},
              "max_position_embeddings": 1048576,
              "num_attention_heads": {n_head},
              "num_hidden_layers": {n_layers},
              "num_key_value_heads": {n_head_kv},
              "num_target_layers": 48,
              "rms_norm_eps": 1e-06,
              "rope_parameters": {{ "rope_theta": 10000.0, "rope_type": "default" }},
              "sliding_window": 2048,
              "vocab_size": {vocab}
            }}"#
        );
        fs::write(dir.join("config.json"), config_json).unwrap();

        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|v| abyss::quant::f32_to_bf16_rne(*v).to_le_bytes())
                .collect()
        };
        let bf16_pattern = |n: usize, seed: f32| -> Vec<u8> {
            let v: Vec<f32> = (0..n).map(|k| ((k as f32) * 0.09 + seed).sin() * 0.6).collect();
            bf16_bytes(&v)
        };

        let mut hdr_entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        hdr_entries.push(("fc.weight".into(), "BF16", vec![embd, n_targets * embd], bf16_pattern(embd * n_targets * embd, 0.1)));
        hdr_entries.push(("hidden_norm.weight".into(), "BF16", vec![embd], bf16_bytes(&vec![1.25; embd])));
        hdr_entries.push(("norm.weight".into(), "BF16", vec![embd], bf16_bytes(&vec![1.5; embd])));
        hdr_entries.push(("candidate_selector.hidden_projection.weight".into(), "BF16", vec![sel_rank, embd], bf16_pattern(sel_rank * embd, 0.2)));
        hdr_entries.push(("candidate_selector.predecessor_codebook".into(), "BF16", vec![vocab, sel_rank], bf16_pattern(vocab * sel_rank, 0.3)));
        hdr_entries.push(("candidate_selector.successor_codebook".into(), "BF16", vec![vocab, sel_rank], bf16_pattern(vocab * sel_rank, 0.4)));

        let base_vals: Vec<f32> = (0..(2 * conv_k * embd)).map(|k| (k as f32) * 0.125).collect();
        for i in 0..n_layers {
            let lp = format!("layers.{i}.");
            hdr_entries.push((format!("{lp}input_layernorm.weight"), "BF16", vec![embd], bf16_bytes(&vec![1.0; embd])));
            hdr_entries.push((format!("{lp}post_attention_layernorm.weight"), "BF16", vec![embd], bf16_bytes(&vec![1.0; embd])));
            hdr_entries.push((format!("{lp}self_attn.q_norm.weight"), "BF16", vec![head_dim], bf16_bytes(&vec![1.0; head_dim])));
            hdr_entries.push((format!("{lp}self_attn.k_norm.weight"), "BF16", vec![head_dim], bf16_bytes(&vec![1.0; head_dim])));
            hdr_entries.push((format!("{lp}attention_conv.base_kernel"), "BF16", vec![2, conv_k, embd], bf16_bytes(&base_vals)));
            hdr_entries.push((format!("{lp}mlp_conv.base_kernel"), "BF16", vec![2, conv_k, embd], bf16_bytes(&base_vals)));
            hdr_entries.push((format!("{lp}attention_conv.kernel_projection.weight"), "BF16", vec![conv_proj_dim, embd], bf16_pattern(conv_proj_dim * embd, 1.0 + i as f32)));
            hdr_entries.push((format!("{lp}mlp_conv.kernel_projection.weight"), "BF16", vec![conv_proj_dim, embd], bf16_pattern(conv_proj_dim * embd, 2.0 + i as f32)));
            hdr_entries.push((format!("{lp}self_attn.q_proj.weight"), "BF16", vec![q_dim, embd], bf16_pattern(q_dim * embd, 3.0 + i as f32)));
            hdr_entries.push((format!("{lp}self_attn.k_proj.weight"), "BF16", vec![kv_dim, embd], bf16_pattern(kv_dim * embd, 4.0 + i as f32)));
            hdr_entries.push((format!("{lp}self_attn.v_proj.weight"), "BF16", vec![kv_dim, embd], bf16_pattern(kv_dim * embd, 5.0 + i as f32)));
            hdr_entries.push((format!("{lp}self_attn.o_proj.weight"), "BF16", vec![embd, q_dim], bf16_pattern(embd * q_dim, 6.0 + i as f32)));
            hdr_entries.push((format!("{lp}mlp.gate_proj.weight"), "BF16", vec![n_ff, embd], bf16_pattern(n_ff * embd, 7.0 + i as f32)));
            hdr_entries.push((format!("{lp}mlp.up_proj.weight"), "BF16", vec![n_ff, embd], bf16_pattern(n_ff * embd, 8.0 + i as f32)));
            hdr_entries.push((format!("{lp}mlp.down_proj.weight"), "BF16", vec![embd, n_ff], bf16_pattern(embd * n_ff, 9.0 + i as f32)));
        }

        let mut json_hdr = String::from("{");
        let mut data_blob = Vec::new();
        for (idx, (name, dtype, shape, bytes)) in hdr_entries.iter().enumerate() {
            if idx > 0 {
                json_hdr.push(',');
            }
            let start = data_blob.len();
            data_blob.extend_from_slice(bytes);
            let end = data_blob.len();
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            json_hdr.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                name,
                dtype,
                shape_s.join(","),
                start,
                end
            ));
        }
        json_hdr.push('}');
        let mut st_file = Vec::with_capacity(8 + json_hdr.len() + data_blob.len());
        st_file.extend_from_slice(&(json_hdr.len() as u64).to_le_bytes());
        st_file.extend_from_slice(json_hdr.as_bytes());
        st_file.extend_from_slice(&data_blob);
        fs::write(dir.join("model.safetensors"), &st_file).unwrap();

        for (mode, fname, exp_primary) in [
            (InklingDFlash2Mode::Q8, "dflash2_q8.gguf", GgmlType::Q8_0),
            (InklingDFlash2Mode::Q5, "dflash2_q5.gguf", GgmlType::AbyssQ5_128Z6),
            (InklingDFlash2Mode::Q4, "dflash2_q4.gguf", GgmlType::AbyssQ4_128Z6),
        ] {
            let out_path = dir.join(fname);
            pack_inkling_dflash2_safetensors(&InklingDFlash2PackConfig {
                input: dir.clone(),
                output: out_path.clone(),
                mode,
                threads: 2,
                dry_run: false,
            })
            .unwrap();

            let multi = MultiGgufFile::open(&out_path).unwrap();
            assert_eq!(multi.tensor_count(), 6 + 15 * n_layers);
            let meta = multi.metadata();
            assert_eq!(meta.get("general.architecture").and_then(|v| v.as_str()), Some("dflash"));
            assert_eq!(meta.get("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u32()), Some(200_056));
            assert_eq!(meta.get("dflash.mask_token_id").and_then(|v| v.as_u32()), Some(200_056));
            assert_eq!(
                meta.get("dflash.target_layers").and_then(|v| v.as_usize_vec()),
                Some(vec![5, 23, 41, 48])
            );
            assert_eq!(meta.get("dflash.selector_softcap").and_then(|v| v.as_f32()), Some(30.0));
            assert_eq!(meta.get("dflash.selector_softcap_mode").and_then(|v| v.as_str()), Some("after_correction"));
            assert_eq!(meta.get("dflash.block_size").and_then(|v| v.as_usize()), Some(8));
            assert_eq!(meta.get("dflash.conv_kernel_size").and_then(|v| v.as_usize()), Some(2));
            assert_eq!(meta.get("dflash.conv_group_size").and_then(|v| v.as_usize()), Some(16));
            assert_eq!(meta.get("dflash.selector_rank").and_then(|v| v.as_usize()), Some(sel_rank));
            assert_eq!(meta.get("dflash.selector_top_k").and_then(|v| v.as_usize()), Some(16));

            assert_eq!(multi.get_tensor("fc.weight").unwrap().info.dtype, exp_primary);
            assert_eq!(multi.get_tensor("fc.weight").unwrap().info.dims, vec![n_targets * embd, embd]);
            assert_eq!(multi.get_tensor("enc.output_norm.weight").unwrap().info.dtype, GgmlType::F32);
            assert_eq!(multi.get_tensor("output_norm.weight").unwrap().info.dtype, GgmlType::F32);
            assert_eq!(multi.get_tensor("selector_hidden.weight").unwrap().info.dtype, GgmlType::Q8_0);
            assert_eq!(multi.get_tensor("selector_predecessor.weight").unwrap().info.dtype, GgmlType::Q8_0);
            assert_eq!(multi.get_tensor("selector_successor.weight").unwrap().info.dtype, GgmlType::Q8_0);
            assert_eq!(multi.get_tensor("blk.0.attn_conv_base").unwrap().info.dims, vec![embd, conv_k, 2]);
            assert_eq!(multi.get_tensor("blk.0.attn_conv_base").unwrap().info.dtype, GgmlType::F32);
            assert_eq!(multi.get_tensor("blk.0.attn_conv_proj.weight").unwrap().info.dtype, exp_primary);
            assert_eq!(multi.get_tensor("blk.0.attn_q.weight").unwrap().info.dtype, exp_primary);
            assert_eq!(multi.get_tensor("blk.0.attn_k.weight").unwrap().info.dtype, GgmlType::Q8_0);
            assert_eq!(multi.get_tensor("blk.0.attn_v.weight").unwrap().info.dtype, GgmlType::Q8_0);
            assert_eq!(multi.get_tensor("blk.0.attn_output.weight").unwrap().info.dtype, exp_primary);
            assert_eq!(multi.get_tensor("blk.0.ffn_gate.weight").unwrap().info.dtype, exp_primary);
            assert_eq!(multi.get_tensor("blk.0.ffn_up.weight").unwrap().info.dtype, exp_primary);
            assert_eq!(multi.get_tensor("blk.0.ffn_down.weight").unwrap().info.dtype, exp_primary);

            let conv0 = multi.tensor_to_f32_vec("blk.0.attn_conv_base").unwrap();
            assert_eq!(conv0.len(), 2 * conv_k * embd);
            assert_eq!(conv0[0], 0.0);
            assert_eq!(conv0[1], 0.125);
            assert_eq!(conv0[embd], (embd as f32) * 0.125);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_inkling_dflash2_real_packed_ggufs_if_present() {
        let Ok(models_dir) = std::env::var("ABYSS_TEST_MODELS_DIR") else {
            return;
        };
        let base = PathBuf::from(models_dir);
        let cases = [
            (
                "inkling-2-mini/gguf/Inkling-2-Mini-DFlash2-Q8_0.gguf",
                GgmlType::Q8_0,
            ),
            (
                "inkling-2-mini/gguf/Inkling-2-Mini-DFlash2-Q5.gguf",
                GgmlType::AbyssQ5_128Z6,
            ),
            (
                "inkling-2-mini/gguf/Inkling-2-Mini-DFlash2-Q4.gguf",
                GgmlType::AbyssQ4_128Z6,
            ),
        ];
        for (rel_path, exp_primary) in cases {
            let p = base.join(rel_path);
            let path_s = p.display().to_string();
            if !p.is_file() {
                continue;
            }
            let multi = MultiGgufFile::open(&p).unwrap();
            assert_eq!(multi.tensor_count(), 81, "expected 81 tensors in {}", path_s);
            let meta = multi.metadata();
            assert_eq!(meta.get("general.architecture").and_then(|v| v.as_str()), Some("dflash"));
            assert_eq!(meta.get("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u32()), Some(200_056));
            assert_eq!(meta.get("dflash.mask_token_id").and_then(|v| v.as_u32()), Some(200_056));
            assert_eq!(
                meta.get("dflash.target_layers").and_then(|v| v.as_usize_vec()),
                Some(vec![5, 23, 41, 48])
            );
            assert_eq!(meta.get("dflash.selector_softcap").and_then(|v| v.as_f32()), Some(30.0));
            assert_eq!(meta.get("dflash.final_logit_softcapping").and_then(|v| v.as_f32()), Some(30.0));
            assert_eq!(meta.get("dflash.selector_softcap_mode").and_then(|v| v.as_str()), Some("after_correction"));
            assert_eq!(meta.get("dflash.block_size").and_then(|v| v.as_usize()), Some(8));
            assert_eq!(meta.get("dflash.block_count").and_then(|v| v.as_usize()), Some(5));
            assert_eq!(meta.get("dflash.embedding_length").and_then(|v| v.as_usize()), Some(2304));
            assert_eq!(meta.get("dflash.feed_forward_length").and_then(|v| v.as_usize()), Some(6912));
            assert_eq!(meta.get("dflash.attention.head_count").and_then(|v| v.as_usize()), Some(32));
            assert_eq!(meta.get("dflash.attention.head_count_kv").and_then(|v| v.as_usize()), Some(8));
            assert_eq!(meta.get("dflash.attention.key_length").and_then(|v| v.as_usize()), Some(128));
            assert_eq!(meta.get("dflash.conv_kernel_size").and_then(|v| v.as_usize()), Some(2));
            assert_eq!(meta.get("dflash.conv_group_size").and_then(|v| v.as_usize()), Some(16));
            assert_eq!(meta.get("dflash.selector_rank").and_then(|v| v.as_usize()), Some(256));
            assert_eq!(meta.get("dflash.selector_top_k").and_then(|v| v.as_usize()), Some(16));
            assert_eq!(meta.get("dflash.vocab_size").and_then(|v| v.as_usize()), Some(201_024));
            assert_eq!(meta.get("dflash.num_target_layers").and_then(|v| v.as_usize()), Some(48));

            assert_eq!(multi.get_tensor("fc.weight").unwrap().info.dims, vec![9216, 2304]);
            assert_eq!(multi.get_tensor("fc.weight").unwrap().info.dtype, exp_primary);
            assert_eq!(multi.get_tensor("enc.output_norm.weight").unwrap().info.dims, vec![2304]);
            assert_eq!(multi.get_tensor("output_norm.weight").unwrap().info.dims, vec![2304]);
            assert_eq!(multi.get_tensor("selector_hidden.weight").unwrap().info.dims, vec![2304, 256]);
            assert_eq!(multi.get_tensor("selector_predecessor.weight").unwrap().info.dims, vec![256, 201_024]);
            assert_eq!(multi.get_tensor("selector_successor.weight").unwrap().info.dims, vec![256, 201_024]);
            for il in 0..5 {
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_conv_base")).unwrap().info.dims, vec![2304, 2, 2]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_conv_base")).unwrap().info.dims, vec![2304, 2, 2]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_conv_proj.weight")).unwrap().info.dims, vec![2304, 576]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_conv_proj.weight")).unwrap().info.dims, vec![2304, 576]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_q.weight")).unwrap().info.dims, vec![2304, 4096]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_k.weight")).unwrap().info.dims, vec![2304, 1024]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_v.weight")).unwrap().info.dims, vec![2304, 1024]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_output.weight")).unwrap().info.dims, vec![4096, 2304]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_gate.weight")).unwrap().info.dims, vec![2304, 6912]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_up.weight")).unwrap().info.dims, vec![2304, 6912]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_down.weight")).unwrap().info.dims, vec![6912, 2304]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_q.weight")).unwrap().info.dtype, exp_primary);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_k.weight")).unwrap().info.dtype, GgmlType::Q8_0);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_v.weight")).unwrap().info.dtype, GgmlType::Q8_0);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_gate.weight")).unwrap().info.dtype, exp_primary);
            }
        }
    }

    fn write_synthetic_safetensors(
        path: &Path,
        entries: &[(String, &'static str, Vec<usize>, Vec<u8>)],
    ) {
        let mut json_hdr = String::from("{");
        let mut data_blob = Vec::new();
        for (idx, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
            if idx > 0 {
                json_hdr.push(',');
            }
            let start = data_blob.len();
            data_blob.extend_from_slice(bytes);
            let end = data_blob.len();
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            json_hdr.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                name,
                dtype,
                shape_s.join(","),
                start,
                end
            ));
        }
        json_hdr.push('}');
        let mut st_file = Vec::with_capacity(8 + json_hdr.len() + data_blob.len());
        st_file.extend_from_slice(&(json_hdr.len() as u64).to_le_bytes());
        st_file.extend_from_slice(json_hdr.as_bytes());
        st_file.extend_from_slice(&data_blob);
        fs::write(path, &st_file).unwrap();
    }

    #[test]
    fn test_qwen4_multi_shard_packer_transforms_and_presets() {
        let dir = std::env::temp_dir().join(format!(
            "abyss_pack_qwen4_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let hf_dir = dir.join("hf_qwen4");
        let tok_compat = hf_dir.join("tokenizer-compat");
        fs::create_dir_all(&tok_compat).unwrap();

        // Synthetic 8-layer Qwen4-MoE across 5 safetensors shards:
        // Layers 0,1,2,4,5,6 = linear_attention; Layers 3,7 = full_attention (QSA).
        // Edge layers = {0, 1, 2, 6, 7}; Mid layers = {3, 4, 5}.
        // PLE on 1-indexed [2] -> 0-indexed layer 1, split into 12 shards (0..11) to test integer ordering!
        let n_layers = 8usize;
        let embd = 128usize;
        let hc_count = 4usize;
        let hc_dim = hc_count * embd; // 512
        let hc_lr = 128usize;
        let vocab = 32usize;
        let dn_k_heads = 2usize;
        let dn_v_heads = 4usize;
        let dn_head_dim = 32usize;
        let dn_key_dim = dn_k_heads * dn_head_dim; // 64
        let dn_val_dim = dn_v_heads * dn_head_dim; // 128
        let dn_conv_dim = dn_key_dim * 2 + dn_val_dim; // 256
        let dn_conv_kernel = 4usize;
        let qsa_q_heads = 4usize;
        let qsa_kv_heads = 2usize;
        let qsa_head_dim = 32usize;
        let qsa_q_dim = qsa_q_heads * qsa_head_dim; // 128
        let qsa_q_full_dim = qsa_q_dim * 2; // 256
        let qsa_kv_dim = qsa_kv_heads * qsa_head_dim; // 64
        let idx_n_heads = 4usize;
        let idx_kv_heads = 1usize;
        let idx_head_dim = 32usize;
        let idx_q_dim = idx_n_heads * idx_head_dim; // 128
        let idx_k_dim = idx_kv_heads * idx_head_dim; // 32
        let idx_qk_dim = idx_q_dim + idx_k_dim; // 160
        let n_exp = 4usize;
        let moe_ff = 128usize;
        let shexp_ff = 128usize;
        let ple_ngram = 3usize;
        let ple_hpn = 2usize; // 4 heads total
        let ple_head_dim = 32usize;
        let ple_embed_dim = (ple_ngram - 1) * ple_hpn * ple_head_dim; // 128
        let ple_conv_k = 4usize;
        let ple_parts = 12usize;
        let ple_rows_per_part = 8usize; // total 96 rows

        let config_json = format!(
            r#"{{
              "architectures": ["Qwen4MoeForConditionalGeneration"],
              "image_token_id": 248056,
              "model_type": "qwen4_moe",
              "text_config": {{
                "bos_token_id": 248044,
                "eos_token_id": 248044,
                "full_attention_interval": 4,
                "hc_count": {hc_count},
                "hc_lowrank": {hc_lr},
                "head_dim": {qsa_head_dim},
                "heads_per_ngram": {ple_hpn},
                "hidden_size": {embd},
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": {idx_head_dim},
                "indexer_kv_heads": {idx_kv_heads},
                "indexer_n_heads": {idx_n_heads},
                "layer_types": [
                  "linear_attention", "linear_attention", "linear_attention", "full_attention",
                  "linear_attention", "linear_attention", "linear_attention", "full_attention"
                ],
                "linear_conv_kernel_dim": {dn_conv_kernel},
                "linear_key_head_dim": {dn_head_dim},
                "linear_num_key_heads": {dn_k_heads},
                "linear_num_value_heads": {dn_v_heads},
                "linear_value_head_dim": {dn_head_dim},
                "max_position_embeddings": 1048576,
                "model_type": "qwen4_moe_text",
                "moe_intermediate_size": {moe_ff},
                "mtp": {{
                  "hybrid": true,
                  "layer_types": ["full_attention"],
                  "num_hidden_layers": 1,
                  "rope_theta": 10000000
                }},
                "mtp_num_hidden_layers": 1,
                "ngram_size": {ple_ngram},
                "num_attention_heads": {qsa_q_heads},
                "num_experts": {n_exp},
                "num_experts_per_tok": 2,
                "num_hidden_layers": {n_layers},
                "num_key_value_heads": {qsa_kv_heads},
                "output_gate_type": "sigmoid",
                "partial_rotary_factor": 0.25,
                "ple_conv_kernel_size": {ple_conv_k},
                "ple_embed_dim": {ple_embed_dim},
                "ple_layer_ids": [2],
                "rms_norm_eps": 1e-06,
                "rope_parameters": {{
                  "mrope_interleaved": true,
                  "mrope_section": [11, 11, 10],
                  "partial_rotary_factor": 0.25,
                  "rope_theta": 10000000,
                  "rope_type": "default"
                }},
                "shared_expert_intermediate_size": {shexp_ff},
                "split_ngram_parts": {ple_parts},
                "tie_word_embeddings": false,
                "vocab_size": {vocab}
              }},
              "tie_word_embeddings": false
            }}"#
        );
        fs::write(hf_dir.join("config.json"), config_json).unwrap();
        fs::write(
            hf_dir.join("generation_config.json"),
            r#"{"bos_token_id": 248044, "eos_token_id": [248046, 248044], "temperature": 1.0, "top_k": 20, "top_p": 0.95}"#,
        )
        .unwrap();
        // Minimal synthetic tokenizer-compat/tokenizer.json + chat_template.jinja
        fs::write(
            tok_compat.join("tokenizer.json"),
            r#"{
              "added_tokens": [
                {"id": 28, "content": "<|endoftext|>", "special": true},
                {"id": 29, "content": "<|im_start|>", "special": true},
                {"id": 30, "content": "<|im_end|>", "special": true}
              ],
              "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "ab": 2},
                "merges": ["a b"]
              }
            }"#,
        )
        .unwrap();
        fs::write(
            tok_compat.join("chat_template.jinja"),
            "{{ '<|im_start|>system\\nReasoning effort is set to high.<|im_end|>\\n' }}",
        )
        .unwrap();

        assert!(is_qwen4_hf_dir(&hf_dir));

        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|v| abyss::quant::f32_to_bf16_rne(*v).to_le_bytes())
                .collect()
        };
        let f16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|v| abyss::quant::f32_to_fp16_rne(*v).to_le_bytes())
                .collect()
        };
        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let i64_bytes = |vals: &[i64]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let bf16_pat = |n: usize, seed: f32| -> Vec<u8> {
            let v: Vec<f32> = (0..n).map(|k| ((k as f32) * 0.09 + seed).sin() * 0.6).collect();
            bf16_bytes(&v)
        };

        // Distribute tensors across 5 shards:
        // shard 0: PLE shards 0..5
        // shard 1: PLE shards 6..11 + visual dummy
        // shard 2: layers 0..3 MoE + global
        // shard 3: layers 4..7 MoE + all non-MoE layer weights
        // shard 4: MTP + I64 PLE buffers + norms
        let mut shard_bins: Vec<Vec<(String, &'static str, Vec<usize>, Vec<u8>)>> =
            vec![Vec::new(); 5];
        let mut push_t = |shard: usize, name: String, dt: &'static str, shape: Vec<usize>, bytes: Vec<u8>| {
            shard_bins[shard].push((name, dt, shape, bytes));
        };

        let p = "model.language_model.";
        // Dummy vision tensor (must be ignored cleanly!)
        push_t(1, "model.visual.patch_embed.proj.weight".into(), "BF16", vec![16, 16], bf16_pat(256, 9.9));

        // Global tensors (test F16 input on embed_tokens to verify F16 support too!)
        push_t(
            2,
            format!("{p}embed_tokens.weight"),
            "F16",
            vec![vocab, embd],
            f16_bytes(&(0..vocab * embd).map(|k| ((k as f32) * 0.05).sin() * 0.4).collect::<Vec<_>>()),
        );
        push_t(2, "lm_head.weight".into(), "BF16", vec![vocab, embd], bf16_pat(vocab * embd, 0.2));
        // output_hc_norm = -0.25 -> MUST fold (1+w) = 0.75!
        push_t(4, format!("{p}hyper_connection_mixer.hc_norm.weight"), "BF16", vec![hc_dim], bf16_bytes(&vec![-0.25; hc_dim]));
        push_t(2, format!("{p}hyper_connection_mixer.input_mix_weight_down.weight"), "BF16", vec![hc_lr, hc_dim], bf16_pat(hc_lr * hc_dim, 0.3));
        push_t(2, format!("{p}hyper_connection_mixer.input_mix_weight_up.weight"), "BF16", vec![hc_dim, hc_lr], bf16_pat(hc_dim * hc_lr, 0.4));

        // Save blk.4.ffn_gate_exps reference floats with outlier channel to verify --imatrix!
        let mut blk4_gate_ref = vec![0.0f32; n_exp * moe_ff * embd];

        for il in 0..n_layers {
            let lp = format!("{p}layers.{il}.");
            let is_lin = (il + 1) % 4 != 0;
            let moe_shard = if il < 4 { 2 } else { 3 };

            for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
                // hc_norm = +0.5 -> MUST fold (1+w) = 1.5!
                push_t(4, format!("{lp}{hc_name}.hc_norm.weight"), "BF16", vec![hc_dim], bf16_bytes(&vec![0.5; hc_dim]));
                push_t(3, format!("{lp}{hc_name}.input_mix_weight_down.weight"), "BF16", vec![hc_lr, hc_dim], bf16_pat(hc_lr * hc_dim, 1.0 + il as f32));
                push_t(3, format!("{lp}{hc_name}.input_mix_weight_up.weight"), "BF16", vec![hc_dim, hc_lr], bf16_pat(hc_dim * hc_lr, 2.0 + il as f32));
                push_t(3, format!("{lp}{hc_name}.block_inject_weight.weight"), "BF16", vec![hc_count, hc_dim], bf16_pat(hc_count * hc_dim, 3.0 + il as f32));
            }

            if is_lin {
                // Distinct V-head markers in in_proj_qkv V-slice (rows 128..256) to verify ZERO permutation!
                let mut qkv = vec![0.0f32; dn_conv_dim * embd];
                for r in 0..dn_conv_dim {
                    let marker = if r >= 2 * dn_key_dim {
                        let vh = (r - 2 * dn_key_dim) / dn_head_dim;
                        (vh as f32) + 1.0
                    } else {
                        ((r as f32) * 0.03).sin()
                    };
                    for c in 0..embd {
                        qkv[r * embd + c] = marker;
                    }
                }
                push_t(3, format!("{lp}linear_attn.in_proj_qkv.weight"), "BF16", vec![dn_conv_dim, embd], bf16_bytes(&qkv));
                push_t(3, format!("{lp}linear_attn.in_proj_z.weight"), "BF16", vec![dn_val_dim, embd], bf16_pat(dn_val_dim * embd, 4.0));
                push_t(3, format!("{lp}linear_attn.in_proj_a.weight"), "BF16", vec![dn_v_heads, embd], bf16_pat(dn_v_heads * embd, 4.1));
                push_t(3, format!("{lp}linear_attn.in_proj_b.weight"), "BF16", vec![dn_v_heads, embd], bf16_pat(dn_v_heads * embd, 4.2));
                // conv1d [C, 1, 4] with marker c * 0.125 + k * 0.5
                let mut conv = vec![0.0f32; dn_conv_dim * dn_conv_kernel];
                for c in 0..dn_conv_dim {
                    for k in 0..dn_conv_kernel {
                        conv[c * dn_conv_kernel + k] = (c as f32) * 0.125 + (k as f32) * 0.5;
                    }
                }
                push_t(3, format!("{lp}linear_attn.conv1d.weight"), "F32", vec![dn_conv_dim, 1, dn_conv_kernel], f32_bytes(&conv));
                // A_log = [0.0, 1.0, -1.0, 2.0] -> ssm_a = [-1.0, -e, -1/e, -e^2]
                push_t(4, format!("{lp}linear_attn.A_log"), "BF16", vec![dn_v_heads], bf16_bytes(&[0.0, 1.0, -1.0, 2.0]));
                push_t(4, format!("{lp}linear_attn.dt_bias"), "BF16", vec![dn_v_heads], bf16_bytes(&[0.25, 0.5, 0.75, 1.0]));
                // CRITICAL: linear_attn.norm.weight = 0.953125 -> MUST STAY 0.953125 (NEVER 1.953125!)
                push_t(4, format!("{lp}linear_attn.norm.weight"), "BF16", vec![dn_head_dim], bf16_bytes(&vec![0.953125; dn_head_dim]));
                push_t(3, format!("{lp}linear_attn.out_proj.weight"), "BF16", vec![embd, dn_val_dim], bf16_pat(embd * dn_val_dim, 4.5));
            } else {
                push_t(3, format!("{lp}self_attn.q_proj.weight"), "BF16", vec![qsa_q_full_dim, embd], bf16_pat(qsa_q_full_dim * embd, 5.0));
                push_t(3, format!("{lp}self_attn.k_proj.weight"), "BF16", vec![qsa_kv_dim, embd], bf16_pat(qsa_kv_dim * embd, 5.1));
                push_t(3, format!("{lp}self_attn.v_proj.weight"), "BF16", vec![qsa_kv_dim, embd], bf16_pat(qsa_kv_dim * embd, 5.2));
                push_t(3, format!("{lp}self_attn.o_proj.weight"), "BF16", vec![embd, qsa_q_dim], bf16_pat(embd * qsa_q_dim, 5.3));
                push_t(4, format!("{lp}self_attn.q_norm.weight"), "BF16", vec![qsa_head_dim], bf16_bytes(&vec![0.25; qsa_head_dim]));
                push_t(4, format!("{lp}self_attn.k_norm.weight"), "BF16", vec![qsa_head_dim], bf16_bytes(&vec![-0.125; qsa_head_dim]));
                // Fused indexer.index_qk_proj: rows 0..128 = 1.5 (q_proj), rows 128..160 = -2.25 (k_proj)
                let mut iqk = vec![0.0f32; idx_qk_dim * embd];
                for r in 0..idx_qk_dim {
                    let val = if r < idx_q_dim { 1.5 } else { -2.25 };
                    iqk[r * embd..(r + 1) * embd].fill(val);
                }
                push_t(3, format!("{lp}self_attn.indexer.index_qk_proj.weight"), "BF16", vec![idx_qk_dim, embd], bf16_bytes(&iqk));
                push_t(4, format!("{lp}self_attn.indexer.q_layernorm.weight"), "BF16", vec![idx_head_dim], bf16_bytes(&vec![0.125; idx_head_dim]));
                push_t(4, format!("{lp}self_attn.indexer.k_layernorm.weight"), "BF16", vec![idx_head_dim], bf16_bytes(&vec![-0.5; idx_head_dim]));
            }

            // PLE on 0-indexed layer 1
            if il == 1 {
                push_t(3, format!("{lp}ple.key_proj.weight"), "BF16", vec![hc_dim, embd], bf16_pat(hc_dim * embd, 6.0));
                push_t(3, format!("{lp}ple.value_proj.weight"), "BF16", vec![embd, embd], bf16_pat(embd * embd, 6.1));
                push_t(4, format!("{lp}ple.norm_key.weight"), "BF16", vec![hc_dim], bf16_bytes(&vec![0.25; hc_dim]));
                push_t(4, format!("{lp}ple.norm_query.weight"), "BF16", vec![hc_dim], bf16_bytes(&vec![0.5; hc_dim]));
                push_t(4, format!("{lp}ple.norm_conv.weight"), "BF16", vec![hc_dim], bf16_bytes(&vec![-0.5; hc_dim]));
                let mut pconv = vec![0.0f32; hc_dim * ple_conv_k];
                for c in 0..hc_dim {
                    for k in 0..ple_conv_k {
                        pconv[c * ple_conv_k + k] = (c as f32) * 0.0625 + (k as f32) * 0.25;
                    }
                }
                push_t(3, format!("{lp}ple.conv1d.weight"), "BF16", vec![hc_dim, 1, ple_conv_k], bf16_bytes(&pconv));
                // Exact I64 PLE buffers
                push_t(4, format!("{lp}ple.ple_embedding.layer_multipliers"), "I64", vec![3], i64_bytes(&[23703573157769, 20109073645365, 8052911324071]));
                push_t(4, format!("{lp}ple.ple_embedding.ngram_heads_vocab_sizes"), "I64", vec![4], i64_bytes(&[23, 23, 23, 23]));
                push_t(4, format!("{lp}ple.ple_embedding.ngram_heads_offsets"), "I64", vec![4], i64_bytes(&[0, 23, 46, 69]));
                // 12 PLE shards across shards 0 & 1 with unique value per shard index `s`!
                for s in 0..ple_parts {
                    let val = (s as f32) * 0.25 - 1.0;
                    let target_shard = if s < 6 { 0 } else { 1 };
                    push_t(
                        target_shard,
                        format!("{lp}ple.ple_embedding.ngram_embedding.shard_{s}.weight"),
                        "BF16",
                        vec![ple_rows_per_part, ple_head_dim],
                        bf16_bytes(&vec![val; ple_rows_per_part * ple_head_dim]),
                    );
                }
            }

            // MoE + shared expert
            push_t(3, format!("{lp}mlp.gate.weight"), "BF16", vec![n_exp, embd], bf16_pat(n_exp * embd, 7.0));
            // Fused `gate_up_proj [E, 2*moe_ff, embd]`:
            // - For il != 4: gate = +(e+1)*0.25, up = -(e+1)*0.5
            // - For il == 4: gate has low-importance outlier on k%32==0 so --imatrix beats unweighted!
            let mut gu = vec![0.0f32; n_exp * (2 * moe_ff) * embd];
            for e in 0..n_exp {
                for r in 0..moe_ff {
                    let g_base = (e * 2 * moe_ff + r) * embd;
                    let u_base = (e * 2 * moe_ff + moe_ff + r) * embd;
                    for c in 0..embd {
                        let gval = if il == 4 {
                            if c % 32 == 0 {
                                7.5
                            } else {
                                (((e * moe_ff + r) * embd + c) as f32 * 0.17).sin() * 0.7
                            }
                        } else {
                            (e as f32 + 1.0) * 0.25
                        };
                        gu[g_base + c] = gval;
                        gu[u_base + c] = -(e as f32 + 1.0) * 0.5;
                        if il == 4 {
                            blk4_gate_ref[(e * moe_ff + r) * embd + c] = gval;
                        }
                    }
                }
            }
            push_t(moe_shard, format!("{lp}mlp.experts.gate_up_proj"), "BF16", vec![n_exp, 2 * moe_ff, embd], bf16_bytes(&gu));
            push_t(moe_shard, format!("{lp}mlp.experts.down_proj"), "BF16", vec![n_exp, embd, moe_ff], bf16_pat(n_exp * embd * moe_ff, 7.5 + il as f32));
            push_t(3, format!("{lp}mlp.shared_expert_gate.weight"), "BF16", vec![1, embd], bf16_bytes(&vec![0.125; embd]));
            push_t(3, format!("{lp}mlp.shared_expert.gate_proj.weight"), "BF16", vec![shexp_ff, embd], bf16_pat(shexp_ff * embd, 8.0));
            push_t(3, format!("{lp}mlp.shared_expert.up_proj.weight"), "BF16", vec![shexp_ff, embd], bf16_pat(shexp_ff * embd, 8.1));
            push_t(3, format!("{lp}mlp.shared_expert.down_proj.weight"), "BF16", vec![embd, shexp_ff], bf16_pat(embd * shexp_ff, 8.2));
        }

        // MTP (31 tensors, placed in shard 4)
        push_t(4, "mtp.pre_fc_norm_embedding.weight".into(), "BF16", vec![embd], bf16_bytes(&vec![0.25; embd]));
        push_t(4, "mtp.pre_fc_norm_hidden.weight".into(), "BF16", vec![hc_dim], bf16_bytes(&vec![-0.25; hc_dim]));
        push_t(4, "mtp.fc_embedding.weight".into(), "BF16", vec![embd, embd], bf16_pat(embd * embd, 9.0));
        push_t(4, "mtp.fc_hidden.weight".into(), "BF16", vec![embd, embd], bf16_pat(embd * embd, 9.1));
        push_t(4, "mtp.hyper_connection_mixer.hc_norm.weight".into(), "BF16", vec![hc_dim], bf16_bytes(&vec![0.5; hc_dim]));
        push_t(4, "mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(), "BF16", vec![hc_lr, hc_dim], bf16_pat(hc_lr * hc_dim, 9.2));
        push_t(4, "mtp.hyper_connection_mixer.input_mix_weight_up.weight".into(), "BF16", vec![hc_dim, hc_lr], bf16_pat(hc_dim * hc_lr, 9.3));
        for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
            push_t(4, format!("mtp.layers.0.{hc_name}.hc_norm.weight"), "BF16", vec![hc_dim], bf16_bytes(&vec![0.5; hc_dim]));
            push_t(4, format!("mtp.layers.0.{hc_name}.input_mix_weight_down.weight"), "BF16", vec![hc_lr, hc_dim], bf16_pat(hc_lr * hc_dim, 9.4));
            push_t(4, format!("mtp.layers.0.{hc_name}.input_mix_weight_up.weight"), "BF16", vec![hc_dim, hc_lr], bf16_pat(hc_dim * hc_lr, 9.5));
            push_t(4, format!("mtp.layers.0.{hc_name}.block_inject_weight.weight"), "BF16", vec![hc_count, hc_dim], bf16_pat(hc_count * hc_dim, 9.6));
        }
        push_t(4, "mtp.layers.0.self_attn.q_proj.weight".into(), "BF16", vec![qsa_q_full_dim, embd], bf16_pat(qsa_q_full_dim * embd, 10.0));
        push_t(4, "mtp.layers.0.self_attn.k_proj.weight".into(), "BF16", vec![qsa_kv_dim, embd], bf16_pat(qsa_kv_dim * embd, 10.1));
        push_t(4, "mtp.layers.0.self_attn.v_proj.weight".into(), "BF16", vec![qsa_kv_dim, embd], bf16_pat(qsa_kv_dim * embd, 10.2));
        push_t(4, "mtp.layers.0.self_attn.o_proj.weight".into(), "BF16", vec![embd, qsa_q_dim], bf16_pat(embd * qsa_q_dim, 10.3));
        push_t(4, "mtp.layers.0.self_attn.q_norm.weight".into(), "BF16", vec![qsa_head_dim], bf16_bytes(&vec![0.25; qsa_head_dim]));
        push_t(4, "mtp.layers.0.self_attn.k_norm.weight".into(), "BF16", vec![qsa_head_dim], bf16_bytes(&vec![-0.25; qsa_head_dim]));
        let mut mtp_iqk = vec![0.0f32; idx_qk_dim * embd];
        for r in 0..idx_qk_dim {
            mtp_iqk[r * embd..(r + 1) * embd].fill(if r < idx_q_dim { 2.0 } else { -3.0 });
        }
        push_t(4, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight".into(), "BF16", vec![idx_qk_dim, embd], bf16_bytes(&mtp_iqk));
        push_t(4, "mtp.layers.0.self_attn.indexer.q_layernorm.weight".into(), "BF16", vec![idx_head_dim], bf16_bytes(&vec![0.5; idx_head_dim]));
        push_t(4, "mtp.layers.0.self_attn.indexer.k_layernorm.weight".into(), "BF16", vec![idx_head_dim], bf16_bytes(&vec![-0.25; idx_head_dim]));
        push_t(4, "mtp.layers.0.mlp.gate.weight".into(), "BF16", vec![n_exp, embd], bf16_pat(n_exp * embd, 11.0));
        let mut mtp_gu = vec![0.0f32; n_exp * (2 * moe_ff) * embd];
        for e in 0..n_exp {
            for r in 0..moe_ff {
                mtp_gu[(e * 2 * moe_ff + r) * embd..(e * 2 * moe_ff + r + 1) * embd].fill(0.5);
                mtp_gu[(e * 2 * moe_ff + moe_ff + r) * embd..(e * 2 * moe_ff + moe_ff + r + 1) * embd].fill(-1.5);
            }
        }
        push_t(4, "mtp.layers.0.mlp.experts.gate_up_proj".into(), "BF16", vec![n_exp, 2 * moe_ff, embd], bf16_bytes(&mtp_gu));
        push_t(4, "mtp.layers.0.mlp.experts.down_proj".into(), "BF16", vec![n_exp, embd, moe_ff], bf16_pat(n_exp * embd * moe_ff, 11.2));
        push_t(4, "mtp.layers.0.mlp.shared_expert_gate.weight".into(), "BF16", vec![1, embd], bf16_bytes(&vec![0.25; embd]));
        push_t(4, "mtp.layers.0.mlp.shared_expert.gate_proj.weight".into(), "BF16", vec![shexp_ff, embd], bf16_pat(shexp_ff * embd, 11.3));
        push_t(4, "mtp.layers.0.mlp.shared_expert.up_proj.weight".into(), "BF16", vec![shexp_ff, embd], bf16_pat(shexp_ff * embd, 11.4));
        push_t(4, "mtp.layers.0.mlp.shared_expert.down_proj.weight".into(), "BF16", vec![embd, shexp_ff], bf16_pat(embd * shexp_ff, 11.5));

        // Write 5 safetensors shards + `model.safetensors.index.json`
        let mut wm_entries: Vec<String> = Vec::new();
        for (s_idx, bin) in shard_bins.iter().enumerate() {
            let fname = format!("model-{:05}-of-00005.safetensors", s_idx + 1);
            write_synthetic_safetensors(&hf_dir.join(&fname), bin);
            for (tname, _, _, _) in bin {
                wm_entries.push(format!("\"{}\":\"{}\"", tname, fname));
            }
        }
        let index_json = format!(
            "{{\"metadata\":{{\"total_size\":0}},\"weight_map\":{{{}}}}}",
            wm_entries.join(",")
        );
        fs::write(hf_dir.join("model.safetensors.index.json"), index_json).unwrap();
        assert!(is_qwen4_hf_dir(&hf_dir.join("model.safetensors.index.json")));

        // 1. Pack `qwen4-bf16` (default BF16 PLE) -> verify EVERY transform numerically!
        let bf16_shards = pack_qwen4_safetensors(&Qwen4PackConfig {
            input: hf_dir.clone(),
            output: dir.join("qwen4_bf16.gguf"),
            preset: Qwen4Preset::Bf16,
            ple_type: Qwen4Preset::Bf16.default_ple_type(),
            pack_mtp: true,
            q5_backbone: false,
            upgrade_edge_layers: false,
            keep_lm_head_q8: false,
            isolate_ple_shard: true,
            imatrix: None,
            shard_max_bytes: 16 * 1024 * 1024,
            threads: 2,
            dry_run: false,
        })
        .unwrap();
        // Dedicated final PLE shard!
        assert!(bf16_shards.len() >= 2);
        let m_bf16 = MultiGgufFile::open(&bf16_shards[0]).unwrap();
        let meta = m_bf16.metadata();
        assert_eq!(meta.get("general.architecture").and_then(|v| v.as_str()), Some("qwen4moe"));
        assert_eq!(meta.get("qwen4moe.block_count").and_then(|v| v.as_usize()), Some(8));
        assert_eq!(meta.get("qwen4moe.ssm.v_head_layout").and_then(|v| v.as_str()), Some("hf_interleaved"));
        assert_eq!(meta.get("qwen4moe.mtp.layer_count").and_then(|v| v.as_usize()), Some(1));
        assert_eq!(meta.get("qwen4moe.ple.layers").and_then(|v| v.as_usize_vec()), Some(vec![1]));
        assert_eq!(meta.get("qwen4moe.ple.layer_ids").and_then(|v| v.as_usize_vec()), Some(vec![1]));
        assert_eq!(
            meta.get("qwen4moe.attention.compress_ratios").and_then(|v| v.as_usize_vec()),
            Some(vec![0, 0, 0, 4, 0, 0, 0, 4])
        );
        assert_eq!(
            meta.get("qwen4moe.qsa.compress_ratios").and_then(|v| v.as_usize_vec()),
            Some(vec![0, 0, 0, 4, 0, 0, 0, 4])
        );
        assert_eq!(
            meta.get("qwen4moe.ple.layer_multipliers").and_then(|v| v.as_u64_vec()),
            Some(vec![23703573157769, 20109073645365, 8052911324071])
        );
        assert_eq!(
            meta.get("qwen4moe.ple.head_offsets").and_then(|v| v.as_u64_vec()),
            Some(vec![0, 23, 46, 69])
        );
        assert_eq!(
            meta.get("qwen4moe.ple.head_vocab_sizes").and_then(|v| v.as_u64_vec()),
            Some(vec![23, 23, 23, 23])
        );
        assert_eq!(meta.get("tokenizer.ggml.pre").and_then(|v| v.as_str()), Some("qwen35"));
        assert_eq!(meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u32()), Some(248046));
        assert_eq!(meta.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u32()), Some(248044));
        assert!(meta.get("tokenizer.chat_template").and_then(|v| v.as_str()).is_some());

        // Expected GGUF tensor count for 8L (6 lin + 2 qsa + 1 ple + 1 mtp):
        // Global(5) + HC(8*8=64) + Lin(6*9=54) + QSA(2*10=20) + MoE(8*8=64) + PLE(6+1=7) + MTP(33) = 247!
        assert_eq!(m_bf16.tensor_count(), 247);

        // PLE table isolated on dedicated FINAL shard!
        let ple_loc = m_bf16.get_tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(ple_loc.shard_idx, bf16_shards.len() - 1);
        assert_eq!(m_bf16.shards[ple_loc.shard_idx].tensors.len(), 1);
        assert_eq!(ple_loc.info.dtype, GgmlType::BF16);
        assert_eq!(ple_loc.info.dims, vec![ple_head_dim, ple_parts * ple_rows_per_part]);
        let ple_vals = m_bf16.tensor_to_f32_vec("per_layer_token_embd.weight").unwrap();
        for s in 0..ple_parts {
            let expected = (s as f32) * 0.25 - 1.0;
            let base = s * ple_rows_per_part * ple_head_dim;
            assert_eq!(
                ple_vals[base], expected,
                "PLE shard {} out of order (got {}, expected {})",
                s, ple_vals[base], expected
            );
            assert_eq!(ple_vals[base + ple_rows_per_part * ple_head_dim - 1], expected);
        }

        // Verify (1+w) folding on ALL Gemma norms vs UN-FOLDED raw `ssm_norm`!
        assert_eq!(m_bf16.tensor_to_f32_vec("output_hc_norm.weight").unwrap()[0], 0.75);
        assert_eq!(m_bf16.tensor_to_f32_vec("blk.0.hc_attn_norm.weight").unwrap()[0], 1.5);
        assert_eq!(m_bf16.tensor_to_f32_vec("blk.3.attn_q_norm.weight").unwrap()[0], 1.25);
        assert_eq!(m_bf16.tensor_to_f32_vec("blk.3.attn_k_norm.weight").unwrap()[0], 0.875);
        assert_eq!(m_bf16.tensor_to_f32_vec("blk.3.indexer.q_norm.weight").unwrap()[0], 1.125);
        assert_eq!(m_bf16.tensor_to_f32_vec("blk.3.indexer.k_norm.weight").unwrap()[0], 0.5);
        assert_eq!(m_bf16.tensor_to_f32_vec("blk.1.ple_norm_key.weight").unwrap()[0], 1.25);
        assert_eq!(m_bf16.tensor_to_f32_vec("blk.1.ple_norm_query.weight").unwrap()[0], 1.5);
        assert_eq!(m_bf16.tensor_to_f32_vec("blk.1.ple_norm_conv.weight").unwrap()[0], 0.5);
        assert_eq!(m_bf16.tensor_to_f32_vec("mtp.pre_fc_norm_embedding.weight").unwrap()[0], 1.25);
        assert_eq!(m_bf16.tensor_to_f32_vec("mtp.pre_fc_norm_hidden.weight").unwrap()[0], 0.75);
        assert_eq!(m_bf16.tensor_to_f32_vec("mtp.output_hc_norm.weight").unwrap()[0], 1.5);
        assert_eq!(m_bf16.tensor_to_f32_vec("mtp.blk.0.attn_q_norm.weight").unwrap()[0], 1.25);
        assert_eq!(m_bf16.tensor_to_f32_vec("mtp.blk.0.indexer.k_norm.weight").unwrap()[0], 0.75);
        // CRITICAL: ssm_norm MUST NOT fold (1+w)!
        assert_eq!(m_bf16.tensor_to_f32_vec("blk.0.ssm_norm.weight").unwrap()[0], 0.953125);

        // Verify `-exp(A_log)` and `dt_bias`
        let ssm_a0 = m_bf16.tensor_to_f32_vec("blk.0.ssm_a").unwrap();
        let exp_a = [-1.0f32, -(1.0f32.exp()), -((-1.0f32).exp()), -(2.0f32.exp())];
        for k in 0..4 {
            assert!((ssm_a0[k] - exp_a[k]).abs() < 5e-2, "ssm_a[{}]={} vs {}", k, ssm_a0[k], exp_a[k]);
        }
        assert_eq!(m_bf16.tensor_to_f32_vec("blk.0.ssm_dt.bias").unwrap(), vec![0.25, 0.5, 0.75, 1.0]);

        // Verify direct HF DeltaNet V-head ordering (NO permutation!)
        let qkv0 = m_bf16.tensor_to_f32_vec("blk.0.attn_qkv.weight").unwrap();
        for vh in 0..dn_v_heads {
            let row = 2 * dn_key_dim + vh * dn_head_dim;
            assert_eq!(qkv0[row * embd], (vh as f32) + 1.0);
        }

        // Verify conv1d [C, 1, 4] -> [4, C] F32 layout
        assert_eq!(m_bf16.get_tensor("blk.0.ssm_conv1d.weight").unwrap().info.dims, vec![4, dn_conv_dim]);
        let sc0 = m_bf16.tensor_to_f32_vec("blk.0.ssm_conv1d.weight").unwrap();
        assert_eq!(sc0[5 * 4 + 3], 5.0 * 0.125 + 3.0 * 0.5);
        assert_eq!(m_bf16.get_tensor("blk.1.ple_conv1d.weight").unwrap().info.dims, vec![4, hc_dim]);
        let pc1 = m_bf16.tensor_to_f32_vec("blk.1.ple_conv1d.weight").unwrap();
        assert_eq!(pc1[7 * 4 + 2], 7.0 * 0.0625 + 2.0 * 0.25);

        // Verify fused splits (`index_qk_proj` + `gate_up_proj`) in main & MTP layers!
        let iq3 = m_bf16.tensor_to_f32_vec("blk.3.indexer.q_proj.weight").unwrap();
        let ik3 = m_bf16.tensor_to_f32_vec("blk.3.indexer.k_proj.weight").unwrap();
        assert!(iq3.iter().all(|&v| v == 1.5));
        assert!(ik3.iter().all(|&v| v == -2.25));
        assert!(m_bf16.tensor_to_f32_vec("mtp.blk.0.indexer.q_proj.weight").unwrap().iter().all(|&v| v == 2.0));
        assert!(m_bf16.tensor_to_f32_vec("mtp.blk.0.indexer.k_proj.weight").unwrap().iter().all(|&v| v == -3.0));

        let g0 = m_bf16.tensor_to_f32_vec("blk.0.ffn_gate_exps.weight").unwrap();
        let u0 = m_bf16.tensor_to_f32_vec("blk.0.ffn_up_exps.weight").unwrap();
        for e in 0..n_exp {
            assert_eq!(g0[e * moe_ff * embd], (e as f32 + 1.0) * 0.25);
            assert_eq!(u0[e * moe_ff * embd], -(e as f32 + 1.0) * 0.5);
        }
        assert!(m_bf16.tensor_to_f32_vec("mtp.blk.0.ffn_gate_exps.weight").unwrap().iter().all(|&v| v == 0.5));
        assert!(m_bf16.tensor_to_f32_vec("mtp.blk.0.ffn_up_exps.weight").unwrap().iter().all(|&v| v == -1.5));

        // 2. Pack flagship `qwen4-q8` (default Q8_0 PLE!) -> verify pure Q8_0 + BF16 router/indexer/inject + F32 norms!
        let q8_shards = pack_qwen4_safetensors(&Qwen4PackConfig {
            input: hf_dir.clone(),
            output: dir.join("qwen4_q8.gguf"),
            preset: Qwen4Preset::Q8,
            ple_type: Qwen4Preset::Q8.default_ple_type(),
            pack_mtp: true,
            q5_backbone: false,
            upgrade_edge_layers: false,
            keep_lm_head_q8: false,
            isolate_ple_shard: true,
            imatrix: None,
            shard_max_bytes: 16 * 1024 * 1024,
            threads: 2,
            dry_run: false,
        })
        .unwrap();
        let m_q8 = MultiGgufFile::open(&q8_shards[0]).unwrap();
        assert_eq!(m_q8.get_tensor("token_embd.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q8.get_tensor("output.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q8.get_tensor("per_layer_token_embd.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q8.get_tensor("blk.0.attn_qkv.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q8.get_tensor("blk.0.ssm_alpha.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q8.get_tensor("blk.0.ssm_beta.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q8.get_tensor("blk.4.ffn_gate_exps.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q8.get_tensor("blk.0.ffn_gate_inp.weight").unwrap().info.dtype, GgmlType::BF16);
        assert_eq!(m_q8.get_tensor("blk.3.indexer.q_proj.weight").unwrap().info.dtype, GgmlType::BF16);
        assert_eq!(m_q8.get_tensor("blk.0.hc_attn_inject.weight").unwrap().info.dtype, GgmlType::BF16);
        assert_eq!(m_q8.get_tensor("blk.0.ssm_conv1d.weight").unwrap().info.dtype, GgmlType::F32);
        assert_eq!(m_q8.get_tensor("blk.0.ffn_gate_inp_shexp.weight").unwrap().info.dtype, GgmlType::F32);
        assert_eq!(m_q8.get_tensor("mtp.fc_hidden.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q8.get_tensor("mtp.blk.0.ffn_gate_exps.weight").unwrap().info.dtype, GgmlType::Q8_0);
        let q8_ple = m_q8.tensor_to_f32_vec("per_layer_token_embd.weight").unwrap();
        assert!((q8_ple[11 * ple_rows_per_part * ple_head_dim] - 1.75).abs() < 0.03);

        // 3. Pack `qwen4-q5-hq` -> verify mid MoE=105, edge MoE=Q8_0, dense/LM-head=Q8_0, PLE=IQ4_NL!
        let q5_shards = pack_qwen4_safetensors(&Qwen4PackConfig {
            input: hf_dir.clone(),
            output: dir.join("qwen4_q5_hq.gguf"),
            preset: Qwen4Preset::Q5Hq,
            ple_type: Qwen4Preset::Q5Hq.default_ple_type(),
            pack_mtp: true,
            q5_backbone: false,
            upgrade_edge_layers: true,
            keep_lm_head_q8: false,
            isolate_ple_shard: true,
            imatrix: None,
            shard_max_bytes: 16 * 1024 * 1024,
            threads: 2,
            dry_run: false,
        })
        .unwrap();
        let m_q5 = MultiGgufFile::open(&q5_shards[0]).unwrap();
        assert_eq!(m_q5.get_tensor("blk.0.ffn_gate_exps.weight").unwrap().info.dtype, GgmlType::Q8_0); // edge
        assert_eq!(m_q5.get_tensor("blk.7.ffn_down_exps.weight").unwrap().info.dtype, GgmlType::Q8_0); // edge
        assert_eq!(m_q5.get_tensor("blk.4.ffn_gate_exps.weight").unwrap().info.dtype, GgmlType::AbyssQ5_128Z6); // mid
        assert_eq!(m_q5.get_tensor("blk.4.attn_qkv.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q5.get_tensor("output.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q5.get_tensor("per_layer_token_embd.weight").unwrap().info.dtype, GgmlType::IQ4_NL);

        // 4. Pack `qwen4-q4-hq` (unweighted + `--imatrix` + `--no-mtp`) -> verify dtypes, imatrix win, and `--no-mtp`!
        let imat_path = dir.join("qwen4_imatrix.gguf");
        let mut im = GgufBuilder::new();
        im.add_str("general.type", "imatrix");
        let mut sum2 = vec![0.0f32; embd * n_exp];
        for e in 0..n_exp {
            for c in 0..embd {
                sum2[e * embd + c] = if c % 32 == 0 { 0.1 } else { 1000.0 };
            }
        }
        im.add_tensor(
            "blk.4.ffn_gate_exps.weight.in_sum2",
            &[embd, n_exp],
            GgmlType::F32,
            f32_bytes(&sum2),
        );
        im.add_tensor(
            "blk.4.ffn_gate_exps.weight.counts",
            &[1, n_exp],
            GgmlType::F32,
            f32_bytes(&vec![10.0f32; n_exp]),
        );
        fs::write(&imat_path, im.build()).unwrap();

        let q4_u_shards = pack_qwen4_safetensors(&Qwen4PackConfig {
            input: hf_dir.clone(),
            output: dir.join("qwen4_q4_u.gguf"),
            preset: Qwen4Preset::Q4Hq,
            ple_type: Qwen4Preset::Q4Hq.default_ple_type(),
            pack_mtp: false, // test `--no-mtp`!
            q5_backbone: true,
            upgrade_edge_layers: true,
            keep_lm_head_q8: false,
            isolate_ple_shard: true,
            imatrix: None,
            shard_max_bytes: 16 * 1024 * 1024,
            threads: 2,
            dry_run: false,
        })
        .unwrap();
        let m_q4_u = MultiGgufFile::open(&q4_u_shards[0]).unwrap();
        assert_eq!(m_q4_u.tensor_count(), 247 - 33);
        assert_eq!(m_q4_u.metadata().get("qwen4moe.mtp.layer_count").and_then(|v| v.as_usize()), Some(0));
        assert!(m_q4_u.get_tensor("mtp.fc_hidden.weight").is_none());
        assert_eq!(m_q4_u.get_tensor("blk.0.ffn_gate_exps.weight").unwrap().info.dtype, GgmlType::AbyssQ5_128Z6); // edge
        assert_eq!(m_q4_u.get_tensor("blk.6.ffn_up_exps.weight").unwrap().info.dtype, GgmlType::AbyssQ5_128Z6); // edge
        assert_eq!(m_q4_u.get_tensor("blk.4.ffn_gate_exps.weight").unwrap().info.dtype, GgmlType::AbyssQ4_128Z6); // mid
        assert_eq!(m_q4_u.get_tensor("blk.4.attn_qkv.weight").unwrap().info.dtype, GgmlType::AbyssQ5_128Z6);
        assert_eq!(m_q4_u.get_tensor("blk.3.attn_k.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q4_u.get_tensor("blk.3.attn_v.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q4_u.get_tensor("blk.1.ple_key.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q4_u.get_tensor("blk.1.ple_value.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q4_u.get_tensor("blk.0.ssm_alpha.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q4_u.get_tensor("blk.0.ssm_beta.weight").unwrap().info.dtype, GgmlType::Q8_0);
        assert_eq!(m_q4_u.get_tensor("output.weight").unwrap().info.dtype, GgmlType::AbyssQ5_128Z6);
        assert_eq!(m_q4_u.get_tensor("per_layer_token_embd.weight").unwrap().info.dtype, GgmlType::IQ4_NL);

        let q4_im_shards = pack_qwen4_safetensors(&Qwen4PackConfig {
            input: hf_dir.clone(),
            output: dir.join("qwen4_q4_im.gguf"),
            preset: Qwen4Preset::Q4Hq,
            ple_type: Qwen4Preset::Q4Hq.default_ple_type(),
            pack_mtp: false,
            q5_backbone: true,
            upgrade_edge_layers: true,
            keep_lm_head_q8: false,
            isolate_ple_shard: true,
            imatrix: Some(imat_path),
            shard_max_bytes: 16 * 1024 * 1024,
            threads: 2,
            dry_run: false,
        })
        .unwrap();
        let m_q4_im = MultiGgufFile::open(&q4_im_shards[0]).unwrap();
        assert!(matches!(m_q4_im.metadata().get("abyss.imatrix"), Some(GgufValue::Bool(true))));
        let dec_u = m_q4_u.tensor_to_f32_vec("blk.4.ffn_gate_exps.weight").unwrap();
        let dec_im = m_q4_im.tensor_to_f32_vec("blk.4.ffn_gate_exps.weight").unwrap();
        let wmse = |dec: &[f32]| -> f64 {
            let mut acc = 0.0f64;
            for r in 0..(n_exp * moe_ff) {
                for c in 0..embd {
                    let w = if c % 32 == 0 { 0.01f64 } else { 100.0f64 };
                    let d = (blk4_gate_ref[r * embd + c] - dec[r * embd + c]) as f64;
                    acc += w * d * d;
                }
            }
            acc
        };
        assert!(
            wmse(&dec_im) < wmse(&dec_u),
            "Qwen4 SplitExpertsHalf imatrix wMSE ({:.4}) should beat unweighted ({:.4})",
            wmse(&dec_im),
            wmse(&dec_u)
        );

        // 5. Verify strict zero-unmapped-tensor audit rejects any unexpected non-visual tensor!
        let bad_dir = dir.join("hf_qwen4_unmapped");
        fs::create_dir_all(&bad_dir).unwrap();
        fs::copy(hf_dir.join("config.json"), bad_dir.join("config.json")).unwrap();
        for s_idx in 0..5 {
            let fname = format!("model-{:05}-of-00005.safetensors", s_idx + 1);
            if s_idx == 4 {
                let mut extra = shard_bins[4].clone();
                extra.push(("model.language_model.mystery_extra.weight".into(), "BF16", vec![4], bf16_bytes(&[1.0; 4])));
                write_synthetic_safetensors(&bad_dir.join(&fname), &extra);
            } else {
                fs::copy(hf_dir.join(&fname), bad_dir.join(&fname)).unwrap();
            }
        }
        let mut bad_wm = wm_entries.clone();
        bad_wm.push("\"model.language_model.mystery_extra.weight\":\"model-00005-of-00005.safetensors\"".to_string());
        fs::write(
            bad_dir.join("model.safetensors.index.json"),
            format!("{{\"metadata\":{{\"total_size\":0}},\"weight_map\":{{{}}}}}", bad_wm.join(",")),
        )
        .unwrap();
        let err = pack_qwen4_safetensors(&Qwen4PackConfig {
            input: bad_dir,
            output: dir.join("should_fail.gguf"),
            preset: Qwen4Preset::Q8,
            ple_type: Qwen4PleType::Q8_0,
            pack_mtp: true,
            q5_backbone: false,
            upgrade_edge_layers: false,
            keep_lm_head_q8: false,
            isolate_ple_shard: true,
            imatrix: None,
            shard_max_bytes: 16 * 1024 * 1024,
            threads: 2,
            dry_run: true,
        })
        .unwrap_err();
        assert!(
            err.contains("unmapped non-visual tensor") && err.contains("mystery_extra"),
            "expected strict audit error, got: {}",
            err
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_qwen4_real_cached_tokenizer_embed_if_present() {
        let Some(home) = env::var_os("HOME") else {
            return;
        };
        let hub = PathBuf::from(home).join(".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots");
        let Ok(rd) = fs::read_dir(&hub) else {
            return;
        };
        let tok_path = rd
            .flatten()
            .map(|e| e.path().join("tokenizer-compat/tokenizer.json"))
            .find(|p| p.is_file());
        let Some(tok_path) = tok_path else {
            return;
        };

        let mut kvs: BTreeMap<String, GgufValue> = BTreeMap::new();
        embed_qwen4_tokenizer_json(&tok_path, 248_320, 248_046, 248_044, &mut kvs).unwrap();

        let mut b = GgufBuilder::new();
        for (k, v) in &kvs {
            b.add_value(k, v);
        }
        let gguf = GgufFile::from_bytes(b.build()).unwrap();
        let tok = abyss::tokenizer::QwenTokenizer::from_gguf(&gguf).unwrap();
        assert_eq!(tok.id_to_token.len(), 248_320);
        assert_eq!(tok.eos_token_id, 248_046);
        assert_eq!(tok.bos_token_id, 248_044);
        assert_eq!(tok.id_to_token[248_044], "<|endoftext|>");
        assert_eq!(tok.id_to_token[248_045], "<|im_start|>");
        assert_eq!(tok.id_to_token[248_046], "<|im_end|>");
        assert_eq!(tok.id_to_token[248_068], "<think>");
        assert_eq!(tok.id_to_token[248_069], "</think>");
        // Verify unused pad slot 248319 is NOT treated as a special token!
        assert!(!tok.special_tokens.iter().any(|(_, id)| *id == 248_319));
        let ids = tok.encode("Hello, Qwen4-35B-A3B!");
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids, false), "Hello, Qwen4-35B-A3B!");
    }

    #[test]
    fn test_qwen4_dflash2_safetensors_packer_roundtrip_and_audit() {
        let dir = std::env::temp_dir().join(format!(
            "abyss_pack_qwen4_dflash2_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        let n_layers = 5usize;
        let embd = 128usize;
        let n_ff = 256usize;
        let n_head = 16usize;
        let n_head_kv = 2usize;
        let head_dim = 8usize;
        let q_dim = n_head * head_dim; // 128
        let kv_dim = n_head_kv * head_dim; // 16
        let conv_k = 2usize;
        let conv_g = 16usize;
        let conv_proj_dim = 2 * conv_k * (embd / conv_g); // 32
        let sel_rank = 128usize;
        let vocab = 64usize;
        let target_ids = [19usize, 23, 27, 31, 35];
        let n_targets = target_ids.len(); // 5

        let config_json = format!(
            r#"{{
              "architectures": ["DFlash2DraftModel"],
              "block_size": 8,
              "dflash_config": {{
                "attention_mode": "gqa",
                "block_size": 8,
                "conv_group_size": {conv_g},
                "conv_kernel_size": {conv_k},
                "final_logit_softcapping": null,
                "mask_token": "<|MASK|>",
                "mask_token_id": 248077,
                "num_target_layers": null,
                "output_multiplier": 1.0,
                "selector_rank": {sel_rank},
                "selector_top_k": 16,
                "target_layer_ids": [19, 23, 27, 31, 35]
              }},
              "head_dim": {head_dim},
              "hidden_size": {embd},
              "intermediate_size": {n_ff},
              "is_causal": true,
              "max_position_embeddings": 1048576,
              "model_type": "qwen3",
              "num_attention_heads": {n_head},
              "num_hidden_layers": {n_layers},
              "num_key_value_heads": {n_head_kv},
              "num_target_layers": null,
              "partial_rotary_factor": 1.0,
              "rms_norm_eps": 1e-06,
              "rope_parameters": {{
                "partial_rotary_factor": 1.0,
                "rope_theta": 10000000,
                "rope_type": "default",
                "use_fope": false
              }},
              "rope_theta": 10000000,
              "sliding_window": 2048,
              "use_gemma_norm": false,
              "vocab_size": {vocab}
            }}"#
        );
        fs::write(dir.join("config.json"), &config_json).unwrap();

        // Exact BF16-representable non-1.0 norm values to prove RAW `w` (NEVER `1 + w`!)
        let raw_hidden_norm = 0.949_218_75_f32;
        let raw_out_norm = 2.921_875_f32;
        let raw_in_ln = 0.138_671_88_f32;
        let raw_post_ln = 0.851_562_5_f32;
        let raw_q_norm = 1.578_125_f32;
        let raw_k_norm = -0.25_f32;

        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|v| abyss::quant::f32_to_bf16_rne(*v).to_le_bytes())
                .collect()
        };
        let bf16_pattern = |n: usize, seed: f32| -> Vec<u8> {
            let v: Vec<f32> = (0..n)
                .map(|k| ((k as f32) * 0.07 + seed).sin() * 0.5)
                .collect();
            bf16_bytes(&v)
        };

        let fc_bytes = bf16_pattern(embd * n_targets * embd, 0.1);
        let mut entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::with_capacity(81);
        entries.push(("fc.weight".into(), "BF16", vec![embd, n_targets * embd], fc_bytes.clone()));
        entries.push(("hidden_norm.weight".into(), "BF16", vec![embd], bf16_bytes(&vec![raw_hidden_norm; embd])));
        entries.push(("norm.weight".into(), "BF16", vec![embd], bf16_bytes(&vec![raw_out_norm; embd])));
        entries.push(("candidate_selector.hidden_projection.weight".into(), "BF16", vec![sel_rank, embd], bf16_pattern(sel_rank * embd, 0.2)));
        entries.push(("candidate_selector.predecessor_codebook".into(), "BF16", vec![vocab, sel_rank], bf16_pattern(vocab * sel_rank, 0.3)));
        entries.push(("candidate_selector.successor_codebook".into(), "BF16", vec![vocab, sel_rank], bf16_pattern(vocab * sel_rank, 0.4)));

        let base_vals: Vec<f32> = (0..(2 * conv_k * embd)).map(|k| (k as f32) * 0.125 - 1.0).collect();
        for i in 0..n_layers {
            let lp = format!("layers.{i}.");
            entries.push((format!("{lp}input_layernorm.weight"), "BF16", vec![embd], bf16_bytes(&vec![raw_in_ln; embd])));
            entries.push((format!("{lp}post_attention_layernorm.weight"), "BF16", vec![embd], bf16_bytes(&vec![raw_post_ln; embd])));
            entries.push((format!("{lp}self_attn.q_norm.weight"), "BF16", vec![head_dim], bf16_bytes(&vec![raw_q_norm; head_dim])));
            entries.push((format!("{lp}self_attn.k_norm.weight"), "BF16", vec![head_dim], bf16_bytes(&vec![raw_k_norm; head_dim])));
            entries.push((format!("{lp}attention_conv.base_kernel"), "BF16", vec![2, conv_k, embd], bf16_bytes(&base_vals)));
            entries.push((format!("{lp}mlp_conv.base_kernel"), "BF16", vec![2, conv_k, embd], bf16_bytes(&base_vals)));
            entries.push((format!("{lp}attention_conv.kernel_projection.weight"), "BF16", vec![conv_proj_dim, embd], bf16_pattern(conv_proj_dim * embd, 1.0 + i as f32)));
            entries.push((format!("{lp}mlp_conv.kernel_projection.weight"), "BF16", vec![conv_proj_dim, embd], bf16_pattern(conv_proj_dim * embd, 2.0 + i as f32)));
            entries.push((format!("{lp}self_attn.q_proj.weight"), "BF16", vec![q_dim, embd], bf16_pattern(q_dim * embd, 3.0 + i as f32)));
            entries.push((format!("{lp}self_attn.k_proj.weight"), "BF16", vec![kv_dim, embd], bf16_pattern(kv_dim * embd, 4.0 + i as f32)));
            entries.push((format!("{lp}self_attn.v_proj.weight"), "BF16", vec![kv_dim, embd], bf16_pattern(kv_dim * embd, 5.0 + i as f32)));
            entries.push((format!("{lp}self_attn.o_proj.weight"), "BF16", vec![embd, q_dim], bf16_pattern(embd * q_dim, 6.0 + i as f32)));
            entries.push((format!("{lp}mlp.gate_proj.weight"), "BF16", vec![n_ff, embd], bf16_pattern(n_ff * embd, 7.0 + i as f32)));
            entries.push((format!("{lp}mlp.up_proj.weight"), "BF16", vec![n_ff, embd], bf16_pattern(n_ff * embd, 8.0 + i as f32)));
            entries.push((format!("{lp}mlp.down_proj.weight"), "BF16", vec![embd, n_ff], bf16_pattern(embd * n_ff, 9.0 + i as f32)));
        }
        assert_eq!(entries.len(), 81);
        let st_path = dir.join("model.safetensors");
        write_synthetic_safetensors(&st_path, &entries);

        for (mode, input_path, fname, exp_primary, exp_protected, exp_tag) in [
            (
                Qwen4DFlash2Mode::Q8,
                dir.clone(),
                "qwen4_dflash2_q8.gguf",
                GgmlType::Q8_0,
                GgmlType::Q8_0,
                "QWEN4_DFLASH2_Q8_0",
            ),
            (
                Qwen4DFlash2Mode::Q5,
                st_path.clone(),
                "qwen4_dflash2_q5.gguf",
                GgmlType::AbyssQ5_128Z6,
                GgmlType::Q8_0,
                "QWEN4_DFLASH2_Q5",
            ),
            (
                Qwen4DFlash2Mode::Bf16,
                dir.clone(),
                "qwen4_dflash2_bf16.gguf",
                GgmlType::BF16,
                GgmlType::BF16,
                "QWEN4_DFLASH2_BF16",
            ),
        ] {
            let out_path = dir.join(fname);
            pack_qwen4_dflash2_safetensors(&Qwen4DFlash2PackConfig {
                input: input_path,
                output: out_path.clone(),
                mode,
                threads: 2,
                dry_run: false,
            })
            .unwrap();

            let multi = MultiGgufFile::open(&out_path).unwrap();
            assert_eq!(multi.tensor_count(), 81);
            let meta = multi.metadata();

            assert_eq!(meta.get("general.architecture").and_then(|v| v.as_str()), Some("dflash"));
            assert_eq!(meta.get("general.name").and_then(|v| v.as_str()), Some("Qwen4-35B-A3B-DFlash2"));
            assert_eq!(meta.get("abyss.quant_format").and_then(|v| v.as_str()), Some(exp_tag));
            assert_eq!(meta.get("dflash.target_architecture").and_then(|v| v.as_str()), Some("qwen4moe"));
            assert_eq!(meta.get("dflash.block_count").and_then(|v| v.as_usize()), Some(5));
            assert_eq!(meta.get("dflash.embedding_length").and_then(|v| v.as_usize()), Some(embd));
            assert_eq!(meta.get("dflash.feed_forward_length").and_then(|v| v.as_usize()), Some(n_ff));
            assert_eq!(meta.get("dflash.attention.head_count").and_then(|v| v.as_usize()), Some(n_head));
            assert_eq!(meta.get("dflash.attention.head_count_kv").and_then(|v| v.as_usize()), Some(n_head_kv));
            assert_eq!(meta.get("dflash.attention.key_length").and_then(|v| v.as_usize()), Some(head_dim));
            assert_eq!(meta.get("dflash.attention.value_length").and_then(|v| v.as_usize()), Some(head_dim));
            assert_eq!(meta.get("dflash.attention.layer_norm_rms_epsilon").and_then(|v| v.as_f32()), Some(1e-6));
            assert_eq!(meta.get("dflash.attention.sliding_window").and_then(|v| v.as_usize()), Some(2048));
            assert_eq!(meta.get("dflash.sliding_window").and_then(|v| v.as_usize()), Some(2048));
            assert_eq!(meta.get("dflash.rope.freq_base").and_then(|v| v.as_f32()), Some(10_000_000.0));
            assert_eq!(meta.get("dflash.rope_theta").and_then(|v| v.as_f32()), Some(10_000_000.0));
            assert_eq!(meta.get("dflash.rope.dimension_count").and_then(|v| v.as_usize()), Some(head_dim));
            assert_eq!(meta.get("dflash.is_causal").and_then(|v| v.as_bool()), Some(true));
            assert_eq!(meta.get("dflash.use_gemma_norm").and_then(|v| v.as_bool()), Some(false));
            assert_eq!(meta.get("dflash.block_size").and_then(|v| v.as_usize()), Some(8));
            assert_eq!(meta.get("dflash.conv_kernel_size").and_then(|v| v.as_usize()), Some(2));
            assert_eq!(meta.get("dflash.conv_group_size").and_then(|v| v.as_usize()), Some(16));
            assert_eq!(meta.get("dflash.selector_rank").and_then(|v| v.as_usize()), Some(sel_rank));
            assert_eq!(meta.get("dflash.selector_top_k").and_then(|v| v.as_usize()), Some(16));
            assert_eq!(meta.get("dflash.output_multiplier").and_then(|v| v.as_f32()), Some(1.0));
            assert_eq!(meta.get("dflash.selector_softcap").and_then(|v| v.as_f32()), Some(0.0));
            assert_eq!(meta.get("dflash.final_logit_softcapping").and_then(|v| v.as_f32()), Some(0.0));
            assert_eq!(
                meta.get("dflash.target_layers").and_then(|v| v.as_usize_vec()),
                Some(target_ids.to_vec())
            );
            assert_eq!(
                meta.get("dflash.target_layer_ids").and_then(|v| v.as_usize_vec()),
                Some(target_ids.to_vec())
            );
            assert_eq!(meta.get("dflash.num_target_layers").and_then(|v| v.as_usize()), Some(40));
            assert_eq!(meta.get("dflash.vocab_size").and_then(|v| v.as_usize()), Some(vocab));
            assert_eq!(meta.get("dflash.mask_token_id").and_then(|v| v.as_u32()), Some(248_077));
            assert_eq!(meta.get("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u32()), Some(248_077));

            // Global tensor dtypes & shapes
            assert_eq!(multi.get_tensor("fc.weight").unwrap().info.dtype, exp_primary);
            assert_eq!(multi.get_tensor("fc.weight").unwrap().info.dims, vec![n_targets * embd, embd]);
            assert_eq!(multi.get_tensor("enc.output_norm.weight").unwrap().info.dtype, GgmlType::F32);
            assert_eq!(multi.get_tensor("output_norm.weight").unwrap().info.dtype, GgmlType::F32);
            assert_eq!(multi.get_tensor("selector_hidden.weight").unwrap().info.dtype, exp_protected);
            assert_eq!(multi.get_tensor("selector_predecessor.weight").unwrap().info.dtype, exp_protected);
            assert_eq!(multi.get_tensor("selector_successor.weight").unwrap().info.dtype, exp_protected);

            // Verify RAW `w` (NEVER `1+w`!) on global norms
            let hn = multi.tensor_to_f32_vec("enc.output_norm.weight").unwrap();
            assert!((hn[0] - raw_hidden_norm).abs() < 1e-6, "enc.output_norm got {}", hn[0]);
            let on = multi.tensor_to_f32_vec("output_norm.weight").unwrap();
            assert!((on[0] - raw_out_norm).abs() < 1e-6, "output_norm got {}", on[0]);

            // Verify bit-exact BF16 copy in lossless bf16 mode
            if mode == Qwen4DFlash2Mode::Bf16 {
                let (_, raw_bytes) = multi.tensor_bytes("fc.weight").unwrap();
                assert_eq!(raw_bytes, fc_bytes.as_slice());
            }

            // Per-layer dtypes, shapes, raw norms, and un-transposed base_kernel
            for il in 0..n_layers {
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_norm.weight")).unwrap().info.dtype, GgmlType::F32);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_norm.weight")).unwrap().info.dtype, GgmlType::F32);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_q_norm.weight")).unwrap().info.dtype, GgmlType::F32);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_k_norm.weight")).unwrap().info.dtype, GgmlType::F32);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_conv_base")).unwrap().info.dtype, GgmlType::F32);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_conv_base")).unwrap().info.dims, vec![embd, conv_k, 2]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_conv_base")).unwrap().info.dtype, GgmlType::F32);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_conv_base")).unwrap().info.dims, vec![embd, conv_k, 2]);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_conv_proj.weight")).unwrap().info.dtype, exp_primary);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_conv_proj.weight")).unwrap().info.dtype, exp_primary);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_q.weight")).unwrap().info.dtype, exp_primary);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_k.weight")).unwrap().info.dtype, exp_protected);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_v.weight")).unwrap().info.dtype, exp_protected);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.attn_output.weight")).unwrap().info.dtype, exp_primary);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_gate.weight")).unwrap().info.dtype, exp_primary);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_up.weight")).unwrap().info.dtype, exp_primary);
                assert_eq!(multi.get_tensor(&format!("blk.{il}.ffn_down.weight")).unwrap().info.dtype, exp_primary);

                let in_ln = multi.tensor_to_f32_vec(&format!("blk.{il}.attn_norm.weight")).unwrap();
                let post_ln = multi.tensor_to_f32_vec(&format!("blk.{il}.ffn_norm.weight")).unwrap();
                let qn = multi.tensor_to_f32_vec(&format!("blk.{il}.attn_q_norm.weight")).unwrap();
                let kn = multi.tensor_to_f32_vec(&format!("blk.{il}.attn_k_norm.weight")).unwrap();
                assert!((in_ln[0] - raw_in_ln).abs() < 1e-6);
                assert!((post_ln[0] - raw_post_ln).abs() < 1e-6);
                assert!((qn[0] - raw_q_norm).abs() < 1e-6);
                assert!((kn[0] - raw_k_norm).abs() < 1e-6);

                let conv0 = multi.tensor_to_f32_vec(&format!("blk.{il}.attn_conv_base")).unwrap();
                assert_eq!(conv0.len(), 2 * conv_k * embd);
                assert_eq!(conv0[0], -1.0);
                assert_eq!(conv0[1], -0.875);
                assert_eq!(conv0[embd], (embd as f32) * 0.125 - 1.0);
            }
        }

        // Strict 81/81 audit: adding 1 unmapped tensor must fail loudly
        let mut extra_entries = entries.clone();
        extra_entries.push((
            "mystery.unmapped.weight".into(),
            "BF16",
            vec![4],
            bf16_bytes(&[1.0; 4]),
        ));
        let bad_st = dir.join("bad_extra.safetensors");
        write_synthetic_safetensors(&bad_st, &extra_entries);
        let err = pack_qwen4_dflash2_safetensors(&Qwen4DFlash2PackConfig {
            input: bad_st,
            output: dir.join("should_fail.gguf"),
            mode: Qwen4DFlash2Mode::Q8,
            threads: 2,
            dry_run: true,
        })
        .unwrap_err();
        assert!(
            err.contains("unmapped") && err.contains("mystery.unmapped.weight"),
            "unexpected audit error: {}",
            err
        );

        // Guard: use_gemma_norm=true must fail loudly
        let gemma_dir = dir.join("gemma_norm_true");
        fs::create_dir_all(&gemma_dir).unwrap();
        fs::write(
            gemma_dir.join("config.json"),
            config_json.replace("\"use_gemma_norm\": false", "\"use_gemma_norm\": true"),
        )
        .unwrap();
        let gemma_err =
            parse_qwen4_dflash2_config_and_metadata(&gemma_dir, Qwen4DFlash2Mode::Q8).err().unwrap();
        assert!(gemma_err.contains("use_gemma_norm=true"), "got {}", gemma_err);

        // Auto-detection tests: exact match only for DFlash2DraftModel + hidden_size=2048 + targets=[19,23,27,31,35]
        assert!(!is_qwen4_dflash2_hf_dir(&dir), "hidden_size=128 should not auto-detect");
        let auto_ok_dir = dir.join("auto_ok");
        fs::create_dir_all(&auto_ok_dir).unwrap();
        fs::write(
            auto_ok_dir.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"hidden_size":2048,"dflash_config":{"target_layer_ids":[19,23,27,31,35]}}"#,
        )
        .unwrap();
        assert!(is_qwen4_dflash2_hf_dir(&auto_ok_dir));
        assert!(!is_qwen4_hf_dir(&auto_ok_dir));

        let auto_inkling_dir = dir.join("auto_inkling");
        fs::create_dir_all(&auto_inkling_dir).unwrap();
        fs::write(
            auto_inkling_dir.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"hidden_size":2304,"dflash_config":{"target_layer_ids":[5,23,41,48]}}"#,
        )
        .unwrap();
        assert!(!is_qwen4_dflash2_hf_dir(&auto_inkling_dir));

        let auto_flash_next_dir = dir.join("auto_flash_next");
        fs::create_dir_all(&auto_flash_next_dir).unwrap();
        fs::write(
            auto_flash_next_dir.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"hidden_size":2560,"dflash_config":{"target_layer_ids":[6,16,26,36,46]}}"#,
        )
        .unwrap();
        assert!(!is_qwen4_dflash2_hf_dir(&auto_flash_next_dir));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_qwen4_dflash2_real_cached_snapshot_if_present() {
        let Some(home) = env::var_os("HOME") else {
            return;
        };
        let hub = PathBuf::from(home)
            .join(".cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots");
        let Ok(rd) = fs::read_dir(&hub) else {
            return;
        };
        let snap_dir = rd
            .flatten()
            .map(|e| e.path())
            .find(|p| p.join("config.json").is_file() && p.join("model.safetensors").is_file());
        let Some(snap_dir) = snap_dir else {
            return;
        };

        assert!(is_qwen4_dflash2_hf_dir(&snap_dir));
        assert!(!is_qwen4_hf_dir(&snap_dir));

        let (parsed, kvs) =
            parse_qwen4_dflash2_config_and_metadata(&snap_dir, Qwen4DFlash2Mode::Q8).unwrap();
        assert_eq!(parsed.n_layers, 5);
        assert_eq!(parsed.hidden_size, 2048);
        assert_eq!(parsed.intermediate_size, 6144);
        assert_eq!(parsed.n_head, 16);
        assert_eq!(parsed.n_head_kv, 2);
        assert_eq!(parsed.head_dim, 128);
        assert_eq!(parsed.vocab_size, 248_320);
        assert_eq!(parsed.conv_kernel_size, 2);
        assert_eq!(parsed.conv_group_size, 16);
        assert_eq!(parsed.selector_rank, 256);
        assert_eq!(parsed.rope_theta, 10_000_000.0);
        assert!(parsed.is_causal);
        assert!(!parsed.use_gemma_norm);
        assert_eq!(parsed.target_layer_ids, vec![19, 23, 27, 31, 35]);

        assert_eq!(kvs.get("general.architecture").and_then(|v| v.as_str()), Some("dflash"));
        assert_eq!(kvs.get("dflash.target_architecture").and_then(|v| v.as_str()), Some("qwen4moe"));
        assert_eq!(kvs.get("dflash.rope.freq_base").and_then(|v| v.as_f32()), Some(10_000_000.0));
        assert_eq!(kvs.get("dflash.rope_theta").and_then(|v| v.as_f32()), Some(10_000_000.0));
        assert_eq!(kvs.get("dflash.is_causal").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(kvs.get("dflash.use_gemma_norm").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(kvs.get("dflash.mask_token_id").and_then(|v| v.as_u32()), Some(248_077));
        assert_eq!(kvs.get("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u32()), Some(248_077));
        assert_eq!(kvs.get("dflash.block_size").and_then(|v| v.as_usize()), Some(8));
        assert_eq!(kvs.get("dflash.sliding_window").and_then(|v| v.as_usize()), Some(2048));
        assert_eq!(kvs.get("dflash.attention.sliding_window").and_then(|v| v.as_usize()), Some(2048));
        assert_eq!(kvs.get("dflash.conv_kernel_size").and_then(|v| v.as_usize()), Some(2));
        assert_eq!(kvs.get("dflash.conv_group_size").and_then(|v| v.as_usize()), Some(16));
        assert_eq!(kvs.get("dflash.selector_rank").and_then(|v| v.as_usize()), Some(256));
        assert_eq!(kvs.get("dflash.selector_top_k").and_then(|v| v.as_usize()), Some(16));
        assert_eq!(kvs.get("dflash.output_multiplier").and_then(|v| v.as_f32()), Some(1.0));
        assert_eq!(
            kvs.get("dflash.target_layers").and_then(|v| v.as_usize_vec()),
            Some(vec![19, 23, 27, 31, 35])
        );
        assert_eq!(
            kvs.get("dflash.target_layer_ids").and_then(|v| v.as_usize_vec()),
            Some(vec![19, 23, 27, 31, 35])
        );

        let st = SafetensorsFile::open(&snap_dir.join("model.safetensors")).unwrap();
        assert_eq!(st.tensors.len(), 81);

        for (mode, exp_primary_cnt, exp_q8_cnt, exp_bf16_cnt) in [
            (Qwen4DFlash2Mode::Q8, 0usize, 49usize, 0usize),
            (Qwen4DFlash2Mode::Q5, 36usize, 13usize, 0usize),
            (Qwen4DFlash2Mode::Bf16, 0usize, 0usize, 49usize),
        ] {
            let emits = plan_qwen4_dflash2_safetensors(&st, &parsed, mode).unwrap();
            assert_eq!(emits.len(), 81);
            let f32_cnt = emits.iter().filter(|e| e.dst_dtype == GgmlType::F32).count();
            let q5_cnt = emits.iter().filter(|e| e.dst_dtype == GgmlType::AbyssQ5_128Z6).count();
            let q8_cnt = emits.iter().filter(|e| e.dst_dtype == GgmlType::Q8_0).count();
            let bf16_cnt = emits.iter().filter(|e| e.dst_dtype == GgmlType::BF16).count();
            assert_eq!(f32_cnt, 32);
            assert_eq!(q5_cnt, exp_primary_cnt);
            assert_eq!(q8_cnt, exp_q8_cnt);
            assert_eq!(bf16_cnt, exp_bf16_cnt);

            // Also run full dry-run packer path on the real cached snapshot!
            pack_qwen4_dflash2_safetensors(&Qwen4DFlash2PackConfig {
                input: snap_dir.clone(),
                output: PathBuf::from("/tmp/abyss_pack_qwen4_dflash2_dryrun_unused.gguf"),
                mode,
                threads: 2,
                dry_run: true,
            })
            .unwrap();
        }
    }
}
