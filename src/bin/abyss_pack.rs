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
use std::io::{BufWriter, Write};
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
        || name == "fc.weight";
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
}

impl StDtype {
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "U8" => Ok(Self::U8),
            "F8_E4M3" => Ok(Self::F8E4M3),
            other => Err(format!("Unsupported safetensors dtype '{}'", other)),
        }
    }

    fn elem_bytes(self) -> usize {
        match self {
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
        let header_str = std::str::from_utf8(&buf[8..data_base])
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
            if data_end < data_start || data_end > buf.len() {
                return Err(format!(
                    "Tensor '{}' offsets [{}..{}) out of bounds ({})",
                    name,
                    data_start,
                    data_end,
                    buf.len()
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

fn print_usage() {
    eprintln!(
        "Usage: abyss_pack --input <in.gguf|inkling_dir> --output <out.gguf> [OPTIONS]\n\
         Options:\n\
           --format q4|q5|q4-g32|q5-g32|inkling-q5|inkling-q5-hq|inkling-q8|inkling-dflash2-q8|inkling-dflash2-q5|inkling-dflash2-q4\n\
                                    Target Abyss-Native format:\n\
                                      q4                  = Q4-HQ: ABYSS_Q4_128Z6(104) routed MoE + Q5(105/103) always-active backbone [default]\n\
                                      q5                  = ABYSS_Q5_128Z6(105) + ABYSS_Q5_G32(103) for K=320\n\
                                      q4-g32              = ABYSS_Q4_G32(102) legacy alias\n\
                                      q5-g32              = ABYSS_Q5_G32(103) legacy alias\n\
                                      inkling-q5          = Official Inkling-2-Mini safetensors -> zero-MoE-loss NVFP4(106)+MXFP8(107) + Q5(105) attn/LM-head\n\
                                      inkling-q5-hq       = Official Inkling-2-Mini safetensors -> zero-MoE-loss NVFP4(106)+MXFP8(107) + Q5(105) Q/gate/rel + Q8_0 K/V/Wo/LM-head\n\
                                      inkling-q8          = Official Inkling-2-Mini safetensors -> zero-MoE-loss NVFP4(106)+MXFP8(107) + Q8_0 attn/LM-head\n\
                                      inkling-dflash2-q8  = Official Inkling-2-Mini-DFlash2 safetensors -> canonical dflash GGUF (Q8_0)\n\
                                      inkling-dflash2-q5  = Official Inkling-2-Mini-DFlash2 safetensors -> canonical dflash GGUF (ABYSS_Q5_128Z6 + Q8_0 selector/KV)\n\
                                      inkling-dflash2-q4  = Official Inkling-2-Mini-DFlash2 safetensors -> canonical dflash GGUF (ABYSS_Q4_128Z6 + Q8_0 selector/KV)\n\
           --q5-backbone            Promote always-active HC/dense-attn/shexp/output.weight to Q5 (105/103) [default for q4]\n\
           --uniform-q4             Disable Q5 backbone promotion and pack all dense/HC/shexp/output.weight at Q4 (104/102)\n\
           --upgrade-edge-layers    Bump blk.{{0,1,2,N-2,N-1}} MoE/shexp + output.weight (104->105 for q4, 105->Q8_0 for q5)\n\
           --imatrix <path.gguf>    Apply llama.cpp imatrix (*.in_sum2/*.counts) importance-weighted MSE+LS refitting\n\
           --keep-lm-head-q8        Keep output.weight in Q8_0/original instead of packing to native format\n\
           --no-isolate-ple         Do not isolate per_layer_token_embd.weight into its own shard\n\
           --shard-gib <F>          Max shard size in GiB [default: 45.0]\n\
           --threads <N>            Worker threads [default: available CPU cores]\n\
           --dry-run                Inspect tensor plan & shard layout without writing"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut format = PackFormat::Q4;
    let mut inkling_mode: Option<InklingNativeMode> = None;
    let mut inkling_dflash2_mode: Option<InklingDFlash2Mode> = None;
    let mut q5_backbone_override: Option<bool> = None;
    let mut upgrade_edge_layers = false;
    let mut keep_lm_head_q8 = false;
    let mut isolate_ple_shard = true;
    let mut imatrix: Option<PathBuf> = None;
    let mut shard_gib: f64 = 45.0;
    let mut threads = default_threads;
    let mut dry_run = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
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
            "--format" | "-f" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    match v.trim().to_ascii_lowercase().as_str() {
                        "q4" | "q4-128z6" | "q4_128z6" | "abyss_q4_128z6" | "104" => {
                            format = PackFormat::Q4;
                            inkling_mode = None;
                            inkling_dflash2_mode = None;
                        }
                        "q5" | "q5-128z6" | "q5_128z6" | "abyss_q5_128z6" | "105" => {
                            format = PackFormat::Q5;
                            inkling_mode = None;
                            inkling_dflash2_mode = None;
                        }
                        "q4-g32" | "q4_g32" | "abyss_q4_g32" | "102" => {
                            format = PackFormat::Q4G32;
                            inkling_mode = None;
                            inkling_dflash2_mode = None;
                        }
                        "q5-g32" | "q5_g32" | "abyss_q5_g32" | "103" => {
                            format = PackFormat::Q5G32;
                            inkling_mode = None;
                            inkling_dflash2_mode = None;
                        }
                        "inkling-q5" | "inkling_q5" | "inkling-native-q5" | "native-q5" => {
                            inkling_mode = Some(InklingNativeMode::NativeQ5);
                            inkling_dflash2_mode = None;
                        }
                        "inkling-q5-hq"
                        | "inkling_q5_hq"
                        | "inkling-native-q5-hq"
                        | "native-q5-hq" => {
                            inkling_mode = Some(InklingNativeMode::NativeQ5Hq);
                            inkling_dflash2_mode = None;
                        }
                        "inkling-q8" | "inkling_q8" | "inkling-native-q8" | "native-q8" => {
                            inkling_mode = Some(InklingNativeMode::NativeQ8);
                            inkling_dflash2_mode = None;
                        }
                        "inkling-dflash2-q8"
                        | "inkling-dflash2-q8_0"
                        | "inkling_dflash2_q8"
                        | "inkling_dflash2_q8_0" => {
                            inkling_dflash2_mode = Some(InklingDFlash2Mode::Q8);
                            inkling_mode = None;
                        }
                        "inkling-dflash2-q5" | "inkling_dflash2_q5" => {
                            inkling_dflash2_mode = Some(InklingDFlash2Mode::Q5);
                            inkling_mode = None;
                        }
                        "inkling-dflash2-q4" | "inkling_dflash2_q4" => {
                            inkling_dflash2_mode = Some(InklingDFlash2Mode::Q4);
                            inkling_mode = None;
                        }
                        other => {
                            eprintln!(
                                "error: unsupported --format '{}' (expected q4, q5, q4-g32, q5-g32, inkling-q5, inkling-q5-hq, inkling-q8, inkling-dflash2-q8, inkling-dflash2-q5, or inkling-dflash2-q4)",
                                other
                            );
                            std::process::exit(2);
                        }
                    }
                }
            }
            "--q5-backbone" => q5_backbone_override = Some(true),
            "--uniform-q4" => q5_backbone_override = Some(false),
            "--upgrade-edge-layers" => upgrade_edge_layers = true,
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
                    shard_gib = v.parse().unwrap_or(45.0);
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

    let q5_backbone = match format {
        PackFormat::Q4 | PackFormat::Q4G32 => q5_backbone_override.unwrap_or(true),
        PackFormat::Q5 | PackFormat::Q5G32 => false,
    };

    let cfg = PackConfig {
        input,
        output,
        format,
        q5_backbone,
        upgrade_edge_layers,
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
        let cases = [
            (
                "/srv/models/inkling-2-mini/gguf/Inkling-2-Mini-DFlash2-Q8_0.gguf",
                GgmlType::Q8_0,
            ),
            (
                "/srv/models/inkling-2-mini/gguf/Inkling-2-Mini-DFlash2-Q5.gguf",
                GgmlType::AbyssQ5_128Z6,
            ),
            (
                "/srv/models/inkling-2-mini/gguf/Inkling-2-Mini-DFlash2-Q4.gguf",
                GgmlType::AbyssQ4_128Z6,
            ),
        ];
        for (path_s, exp_primary) in cases {
            let p = Path::new(path_s);
            if !p.is_file() {
                continue;
            }
            let multi = MultiGgufFile::open(p).unwrap();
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
}
