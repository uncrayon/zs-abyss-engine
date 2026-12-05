//! Multi-shard zero-copy UMA residency (`mmap` + 32 MiB `hipHostRegister` chunks),
//! mixed-quantization GPU weight tables, and NVMe-backed lazy PLE n-gram hashing/gather
//! for `Qwen3.8-Flash-Next` (`qwen4exp`).
//!
//! Design invariants:
//! 1. Drop safety: `MultiHostRegistrationGuard` drops BEFORE `MultiGgufFile`, ensuring
//!    `hipDeviceSynchronize()` -> reverse-order `hipHostUnregister()` -> `munmap()`.
//! 2. Mixed quantization: every GPU tensor stores `(dev_ptr, GgmlType, dims, nbytes)`
//!    so `UD-IQ4_XS`, `UD-Q4_K_XL`, and custom Q4/Q5/Q8 GGUFs load seamlessly.
//! 3. NVMe-backed lazy PLE (`per_layer_token_embd.weight`, 26.82 GiB): excluded from
//!    `hipHostRegister` and NEVER prefaulted by default; its shard range gets
//!    `madvise(MADV_RANDOM)` and fast CPU row gather into a tiny pinned buffer
//!    (`M * 2560 * f32` = 10 KiB at `M = 1`). Optional `ple_in_ram: true` mode prefaults
//!    into page cache for NVMe-vs-RAM benchmarking.

#![allow(dead_code)]

use crate::flash_next_engine::{
    FlashNextSpec, DEFAULT_FLASH_NEXT_EXTRACT_LAYERS, FLASH_NEXT_IDX_COMPRESS_RATIO,
};
use crate::gguf::{BackingStore, GgufFile, MultiGgufFile, ShardTensorLoc};
use crate::quant::{
    dequantize_iq4_nl_row, dequantize_row_to_f32, fp16_to_f32, GgmlType,
};
use std::collections::{BTreeMap, HashSet};
use std::ffi::c_void;
use std::path::Path;

#[cfg(abyss_rocm)]
use crate::qwen38_engine::ffi::{
    hipDeviceSynchronize, hipGetDeviceCount, hipHostFree, hipHostGetDevicePointer, hipHostMalloc,
    hipHostRegister, hipHostUnregister, HIP_HOST_REGISTER_MAPPED, HIP_HOST_REGISTER_READ_ONLY,
};

pub const PAGE_SIZE: usize = 4096;
pub const REGISTER_CHUNK_BYTES: usize = 32 * 1024 * 1024;
const MIN_MEM_AVAILABLE_HEADROOM_BYTES: usize = 8 * 1024 * 1024 * 1024;
#[cfg(abyss_rocm)]
const HIP_HOST_MALLOC_MAPPED: u32 = 0x2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedShardSpan {
    pub shard_idx: usize,
    pub file_start: usize,
    pub file_end: usize,
    pub host_start: usize,
    pub dev_start: usize,
}

/// Drops BEFORE `MultiGgufFile` in `GpuResidentMultiGguf`, guaranteeing:
/// `hipDeviceSynchronize()` -> reverse-order `hipHostUnregister()` -> `munmap()`.
struct MultiHostRegistrationGuard {
    registered_chunks: Vec<usize>,
    /// Per-shard list of GPU-registered file spans (`spans[shard_idx]`).
    spans: Vec<Vec<MappedShardSpan>>,
    read_only_used: bool,
    total_registered_bytes: usize,
}

impl Drop for MultiHostRegistrationGuard {
    fn drop(&mut self) {
        #[cfg(abyss_rocm)]
        if !self.registered_chunks.is_empty() {
            unsafe {
                let _ = hipDeviceSynchronize();
                while let Some(addr) = self.registered_chunks.pop() {
                    let _ = hipHostUnregister(addr as *mut c_void);
                }
            }
        }
    }
}

/// Multi-shard GGUF file whose selected GPU weight spans are zero-copy registered via
/// 32 MiB `hipHostRegister(Mapped | ReadOnly)` chunks.
pub struct GpuResidentMultiGguf {
    // Field order is load-bearing for Drop safety:
    // 1. `registration` unregisters every HIP host chunk after `hipDeviceSynchronize()`.
    // 2. `multi` subsequently calls `munmap()` on every shard's file mapping.
    registration: MultiHostRegistrationGuard,
    pub multi: MultiGgufFile,
}

unsafe impl Send for GpuResidentMultiGguf {}

impl GpuResidentMultiGguf {
    pub fn open_and_register<P: AsRef<Path>, F>(path: P, include_tensor: F) -> Result<Self, String>
    where
        F: Fn(&str) -> bool,
    {
        let multi = MultiGgufFile::open(path)?;
        Self::from_multi_gguf_and_register(multi, include_tensor)
    }

    pub fn from_multi_gguf_and_register<F>(
        multi: MultiGgufFile,
        include_tensor: F,
    ) -> Result<Self, String>
    where
        F: Fn(&str) -> bool,
    {
        let n_shards = multi.shards.len();
        let mut per_shard_raw: Vec<(usize, usize, Vec<(usize, usize)>)> =
            Vec::with_capacity(n_shards);
        let mut total_spans = 0usize;

        for (shard_idx, shard) in multi.shards.iter().enumerate() {
            let BackingStore::Mmap { ptr, len, .. } = &shard.store else {
                return Err(format!(
                    "GpuResidentMultiGguf requires file-backed mmap GGUFs (shard {} is not mmap)",
                    shard_idx
                ));
            };
            let host_base = *ptr as usize;
            let file_len = *len;
            let mapped_vma_end = align_up(file_len, PAGE_SIZE);
            let spans = compute_shard_page_aligned_spans(shard, mapped_vma_end, &include_tensor);
            total_spans += spans.len();
            per_shard_raw.push((host_base, file_len, spans));
        }

        if total_spans == 0 {
            return Err("No tensors matched GPU residency filter across any GGUF shard".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let mut registration = MultiHostRegistrationGuard {
                registered_chunks: Vec::new(),
                spans: vec![Vec::new(); n_shards],
                read_only_used: false,
                total_registered_bytes: 0,
            };

            let mut try_read_only = true;
            for (shard_idx, (host_base, file_len, raw_spans)) in
                per_shard_raw.into_iter().enumerate()
            {
                for (span_floor, span_ceiling) in raw_spans {
                    let mut span_dev_base = 0usize;
                    let mut off = span_floor;
                    while off < span_ceiling {
                        check_mem_available_guard()?;
                        let chunk_len = (span_ceiling - off).min(REGISTER_CHUNK_BYTES);
                        let host_addr = (host_base + off) as *mut c_void;

                        let mut status = if try_read_only {
                            unsafe {
                                hipHostRegister(
                                    host_addr,
                                    chunk_len,
                                    HIP_HOST_REGISTER_MAPPED | HIP_HOST_REGISTER_READ_ONLY,
                                )
                            }
                        } else {
                            unsafe {
                                hipHostRegister(host_addr, chunk_len, HIP_HOST_REGISTER_MAPPED)
                            }
                        };

                        if status != 0 && try_read_only {
                            try_read_only = false;
                            status = unsafe {
                                hipHostRegister(host_addr, chunk_len, HIP_HOST_REGISTER_MAPPED)
                            };
                        }

                        if status != 0 {
                            return Err(format!(
                                "hipHostRegister failed on shard {} at offset {} (len {}): HIP error {}",
                                shard_idx, off, chunk_len, status
                            ));
                        }

                        registration.registered_chunks.push(host_addr as usize);
                        registration.total_registered_bytes += chunk_len;

                        let mut dev_alias: *mut c_void = std::ptr::null_mut();
                        let ptr_status =
                            unsafe { hipHostGetDevicePointer(&mut dev_alias, host_addr, 0) };
                        if ptr_status != 0 || dev_alias.is_null() {
                            return Err(format!(
                                "hipHostGetDevicePointer failed on shard {} at offset {}: HIP error {}",
                                shard_idx, off, ptr_status
                            ));
                        }

                        let alias_addr = dev_alias as usize;
                        if off == span_floor {
                            span_dev_base = alias_addr;
                        } else {
                            let expected = span_dev_base + (off - span_floor);
                            if alias_addr != expected {
                                return Err(format!(
                                    "Non-affine HIP device alias on shard {} at offset {}: got 0x{:x}, expected 0x{:x}",
                                    shard_idx, off, alias_addr, expected
                                ));
                            }
                        }

                        off += chunk_len;
                    }

                    registration.spans[shard_idx].push(MappedShardSpan {
                        shard_idx,
                        file_start: span_floor,
                        file_end: span_ceiling.min(file_len),
                        host_start: host_base + span_floor,
                        dev_start: span_dev_base,
                    });
                }
            }
            registration.read_only_used = try_read_only;
            Ok(Self {
                registration,
                multi,
            })
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = per_shard_raw;
            Err("ROCm support not compiled in".to_string())
        }
    }

    pub fn shard_spans(&self, shard_idx: usize) -> &[MappedShardSpan] {
        self.registration
            .spans
            .get(shard_idx)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn total_registered_bytes(&self) -> usize {
        self.registration.total_registered_bytes
    }

    pub fn read_only_used(&self) -> bool {
        self.registration.read_only_used
    }

    /// Resolves any GPU-registered tensor by name, validating exact dimensions and accepting
    /// any quantization dtype (or restricting to `required_dtype` when `Some`).
    pub fn resolve_tensor(
        &self,
        name: &str,
        expected_dims: &[usize],
        required_dtype: Option<GgmlType>,
    ) -> Result<GpuTensor, String> {
        let loc = self
            .multi
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{}' in multi-shard GGUF", name))?;
        validate_tensor_shape(name, loc, expected_dims, required_dtype)?;

        let file_start = loc.data_offset;
        let file_end = file_start + loc.nbytes;
        let shard = &self.multi.shards[loc.shard_idx];
        let host_ptr = unsafe { shard.store.base_ptr().add(file_start) };

        for span in self.shard_spans(loc.shard_idx) {
            if file_start >= span.file_start && file_end <= span.file_end {
                let dev_addr = span.dev_start + (file_start - span.file_start);
                let mut dims = [1usize; 4];
                let n_dims = loc.info.dims.len().min(4);
                dims[..n_dims].copy_from_slice(&loc.info.dims[..n_dims]);
                return Ok(GpuTensor {
                    dev_ptr: dev_addr as *const c_void,
                    host_ptr,
                    dtype: loc.info.dtype,
                    dims,
                    n_dims,
                    nbytes: loc.nbytes,
                    shard_idx: loc.shard_idx,
                });
            }
        }
        Err(format!(
            "Tensor '{}' (shard {}, [{}..{})) is not covered by any GPU-registered span",
            name, loc.shard_idx, file_start, file_end
        ))
    }
}

/// Computes merged, page-aligned `[floor_4k, ceil_4k)` file intervals for all tensors in a
/// single shard matching `include_tensor`. Large skipped tensors (e.g., 26.82 GiB
/// `per_layer_token_embd.weight` and 644 MiB `token_embd.weight`) stay split into
/// unregistered gaps so their pages are never pinned to GPU page tables.
pub fn compute_shard_page_aligned_spans<F>(
    shard: &GgufFile,
    mapped_vma_end: usize,
    include_tensor: &F,
) -> Vec<(usize, usize)>
where
    F: Fn(&str) -> bool,
{
    let mut raw: Vec<(usize, usize)> = Vec::with_capacity(shard.tensors.len());
    for (name, info) in &shard.tensors {
        if !include_tensor(name) || info.byte_len == 0 {
            continue;
        }
        let start = shard.data_offset + info.offset;
        let end = start + info.byte_len;
        let page_start = start & !(PAGE_SIZE - 1);
        let page_end = align_up(end, PAGE_SIZE).min(mapped_vma_end);
        if page_end > page_start {
            raw.push((page_start, page_end));
        }
    }
    raw.sort_unstable_by_key(|&(s, e)| (s, e));

    // Merge touching/overlapping intervals (or tiny alignment padding <= 64 KiB).
    const MAX_MERGE_GAP: usize = 64 * 1024;
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in raw {
        if let Some(last) = merged.last_mut() {
            if s <= last.1.saturating_add(MAX_MERGE_GAP) {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

#[inline]
const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

fn check_mem_available_guard() -> Result<(), String> {
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    let avail = kb.saturating_mul(1024);
                    if avail < MIN_MEM_AVAILABLE_HEADROOM_BYTES {
                        return Err(format!(
                            "OOM safety guard tripped: MemAvailable={} MiB < {} MiB headroom",
                            avail / (1024 * 1024),
                            MIN_MEM_AVAILABLE_HEADROOM_BYTES / (1024 * 1024)
                        ));
                    }
                }
                break;
            }
        }
    }
    Ok(())
}

/// Default GPU residency filter for `Qwen3.8-Flash-Next`:
/// - Excludes `per_layer_token_embd.weight` (26.82 GiB NVMe-backed lazy CPU gather table).
/// - Excludes `token_embd.weight` (CPU embedding table lookup from mmap).
/// - Pins all other model weights (attention, DeltaNet, QSA indexer, HC, MoE, LM head).
#[inline]
pub fn include_flash_next_gpu_tensor(name: &str) -> bool {
    name != "token_embd.weight" && name != "per_layer_token_embd.weight"
}

fn strip_trailing_ones(dims: &[usize]) -> &[usize] {
    let mut n = dims.len();
    while n > 1 && dims[n - 1] == 1 {
        n -= 1;
    }
    &dims[..n]
}

fn validate_tensor_shape(
    name: &str,
    loc: &ShardTensorLoc,
    expected_dims: &[usize],
    required_dtype: Option<GgmlType>,
) -> Result<(), String> {
    if let Some(req) = required_dtype {
        if loc.info.dtype != req {
            return Err(format!(
                "Tensor '{}' dtype mismatch: expected {:?}, got {:?}",
                name, req, loc.info.dtype
            ));
        }
    }
    // Accept trailing singleton dimensions (e.g. `convert_hf_to_gguf.py` emits
    // `ffn_gate_inp_shexp.weight` as `[2560, 1]` while `llama-quantize` squeezes it to `[2560]`).
    if strip_trailing_ones(loc.info.dims.as_slice()) != strip_trailing_ones(expected_dims) {
        return Err(format!(
            "Tensor '{}' shape mismatch: expected {:?}, got {:?}",
            name, expected_dims, loc.info.dims
        ));
    }
    if !expected_dims.is_empty() && expected_dims[0] % loc.info.dtype.block_elements() != 0 {
        return Err(format!(
            "Tensor '{}' inner dim {} is not divisible by {:?} block size {}",
            name,
            expected_dims[0],
            loc.info.dtype,
            loc.info.dtype.block_elements()
        ));
    }
    Ok(())
}

/// Copy-able, zero-overhead descriptor for a GPU-resident tensor of any supported `GgmlType`.
#[derive(Debug, Clone, Copy)]
pub struct GpuTensor {
    pub dev_ptr: *const c_void,
    pub host_ptr: *const u8,
    pub dtype: GgmlType,
    pub dims: [usize; 4],
    pub n_dims: usize,
    pub nbytes: usize,
    pub shard_idx: usize,
}

unsafe impl Send for GpuTensor {}
unsafe impl Sync for GpuTensor {}

impl GpuTensor {
    #[inline]
    pub fn dims_slice(&self) -> &[usize] {
        &self.dims[..self.n_dims]
    }

    #[inline]
    pub fn dtype_id(&self) -> i32 {
        self.dtype as i32
    }

    #[inline]
    pub fn num_elements(&self) -> usize {
        self.dims_slice().iter().copied().product()
    }

    #[inline]
    pub fn as_f32_ptr(&self) -> *const f32 {
        debug_assert_eq!(self.dtype, GgmlType::F32);
        self.dev_ptr as *const f32
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HcModuleTensors {
    pub norm: GpuTensor,
    pub down: GpuTensor,
    pub up: GpuTensor,
    /// Present for `hc_attn` and `hc_ffn`; `None` for final `output_hc`.
    pub inject: Option<GpuTensor>,
}

#[derive(Debug, Clone, Copy)]
pub struct FlashNextDeltaNetTensors {
    pub deltanet_idx: usize,
    pub attn_qkv: GpuTensor,
    pub attn_gate: GpuTensor,
    pub ssm_conv1d: GpuTensor,
    pub ssm_dt_bias: GpuTensor,
    pub ssm_a: GpuTensor,
    pub ssm_beta: GpuTensor,
    pub ssm_alpha: GpuTensor,
    pub ssm_norm: GpuTensor,
    pub ssm_out: GpuTensor,
}

#[derive(Debug, Clone, Copy)]
pub struct FlashNextQsaTensors {
    pub qsa_idx: usize,
    pub compress_ratio: usize,
    pub attn_q: GpuTensor,
    pub attn_k: GpuTensor,
    pub attn_v: GpuTensor,
    pub attn_q_norm: GpuTensor,
    pub attn_k_norm: GpuTensor,
    pub attn_output: GpuTensor,
    pub indexer_q_proj: GpuTensor,
    pub indexer_k_proj: GpuTensor,
    pub indexer_q_norm: GpuTensor,
    pub indexer_k_norm: GpuTensor,
}

#[derive(Debug, Clone, Copy)]
pub enum FlashNextAttnKind {
    DeltaNet(FlashNextDeltaNetTensors),
    Qsa(FlashNextQsaTensors),
}

#[derive(Debug, Clone, Copy)]
pub struct FlashNextPleLayerTensors {
    pub ple_key: GpuTensor,
    pub ple_value: GpuTensor,
    pub ple_norm_key: GpuTensor,
    pub ple_norm_query: GpuTensor,
    pub ple_norm_conv: GpuTensor,
    pub ple_conv1d: GpuTensor,
}

#[derive(Debug, Clone, Copy)]
pub struct FlashNextMoeTensors {
    pub ffn_gate_inp: GpuTensor,
    pub ffn_gate_exps: GpuTensor,
    pub ffn_up_exps: GpuTensor,
    pub ffn_down_exps: GpuTensor,
    pub ffn_gate_inp_shexp: GpuTensor,
    pub ffn_gate_shexp: GpuTensor,
    pub ffn_up_shexp: GpuTensor,
    pub ffn_down_shexp: GpuTensor,
}

#[derive(Debug, Clone, Copy)]
pub struct FlashNextLayerWeights {
    pub layer_idx: usize,
    /// `Some(slot)` if this layer is captured for DFlash2 target features (4-stream HC mean).
    pub extract_slot: Option<usize>,
    pub hc_attn: HcModuleTensors,
    pub attn: FlashNextAttnKind,
    pub ple: Option<FlashNextPleLayerTensors>,
    pub hc_ffn: HcModuleTensors,
    pub moe: FlashNextMoeTensors,
}

/// Host mmap'd `token_embd.weight` lookup table (any `GgmlType`).
#[derive(Debug, Clone, Copy)]
pub struct HostEmbeddingTable {
    pub host_ptr: *const u8,
    pub byte_len: usize,
    pub row_bytes: usize,
    pub dtype: GgmlType,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub shard_idx: usize,
}

unsafe impl Send for HostEmbeddingTable {}
unsafe impl Sync for HostEmbeddingTable {}

impl HostEmbeddingTable {
    /// Dequantizes embedding rows for `tokens` into `dst[..tokens.len() * n_embd]`.
    pub fn embed_tokens_into(&self, tokens: &[u32], dst: &mut [f32]) {
        debug_assert!(dst.len() >= tokens.len() * self.n_embd);
        if tokens.len() <= 64 {
            self.embed_tokens_serial(tokens, dst);
            return;
        }
        let n_embd = self.n_embd;
        let n_threads = (tokens.len() / 64).clamp(2, 16);
        let chunk_toks = tokens.len().div_ceil(n_threads);
        let out_slice = &mut dst[..tokens.len() * n_embd];
        std::thread::scope(|s| {
            for (tok_chunk, dst_chunk) in tokens
                .chunks(chunk_toks)
                .zip(out_slice.chunks_mut(chunk_toks * n_embd))
            {
                s.spawn(move || self.embed_tokens_serial(tok_chunk, dst_chunk));
            }
        });
    }

    fn embed_tokens_serial(&self, tokens: &[u32], dst: &mut [f32]) {
        let raw_table = unsafe { std::slice::from_raw_parts(self.host_ptr, self.byte_len) };
        let max_id = self.n_vocab - 1;
        let row_bytes = self.row_bytes;
        let n_embd = self.n_embd;

        match self.dtype {
            GgmlType::Q8_0 => {
                let n_blocks = n_embd / 32;
                for (t, &tok) in tokens.iter().enumerate() {
                    let id = (tok as usize).min(max_id);
                    let row = &raw_table[id * row_bytes..(id + 1) * row_bytes];
                    let out_row = &mut dst[t * n_embd..(t + 1) * n_embd];
                    for b in 0..n_blocks {
                        let blk = &row[b * 34..(b + 1) * 34];
                        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let qs = &blk[2..34];
                        let out = &mut out_row[b * 32..(b + 1) * 32];
                        for j in 0..32 {
                            out[j] = (qs[j] as i8 as f32) * d;
                        }
                    }
                }
            }
            GgmlType::IQ4_NL => {
                for (t, &tok) in tokens.iter().enumerate() {
                    let id = (tok as usize).min(max_id);
                    let row = &raw_table[id * row_bytes..(id + 1) * row_bytes];
                    let out_row = &mut dst[t * n_embd..(t + 1) * n_embd];
                    dequantize_iq4_nl_row(row, out_row);
                }
            }
            other => {
                for (t, &tok) in tokens.iter().enumerate() {
                    let id = (tok as usize).min(max_id);
                    let row = &raw_table[id * row_bytes..(id + 1) * row_bytes];
                    let out_row = &mut dst[t * n_embd..(t + 1) * n_embd];
                    dequantize_row_to_f32(row, other, n_embd, 1.0, out_row);
                }
            }
        }
    }
}

/// Tiny host-pinned (GPU-mapped on ROCm) gather destination buffer for PLE embeddings
/// (`max_tokens * 2560 * f32`; only 10 KiB used for `M = 1`).
pub struct PlePinnedBuffer {
    host_ptr: *mut f32,
    dev_ptr: *mut f32,
    len_f32: usize,
    is_hip_pinned: bool,
    _fallback: Vec<f32>,
}

unsafe impl Send for PlePinnedBuffer {}

impl PlePinnedBuffer {
    /// Allocates a pinned mapped buffer for `max_tokens * ple_total_dim` floats.
    /// Uses `hipHostMalloc(..., hipHostMallocMapped)` when ROCm is active, falling back
    /// cleanly to a host `Vec<f32>` if no ROCm GPU is present.
    pub fn allocate(max_tokens: usize, ple_total_dim: usize) -> Result<Self, String> {
        let len_f32 = max_tokens
            .checked_mul(ple_total_dim)
            .ok_or_else(|| "PlePinnedBuffer size overflow".to_string())?;
        if len_f32 == 0 {
            return Err("PlePinnedBuffer capacity must be > 0".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let mut dev_count = 0i32;
            let has_gpu = unsafe { hipGetDeviceCount(&mut dev_count) == 0 && dev_count > 0 };
            if has_gpu {
                let bytes = len_f32 * std::mem::size_of::<f32>();
                let mut host_raw: *mut c_void = std::ptr::null_mut();
                let rc = unsafe { hipHostMalloc(&mut host_raw, bytes, HIP_HOST_MALLOC_MAPPED) };
                if rc != 0 || host_raw.is_null() {
                    return Err(format!(
                        "hipHostMalloc failed for PlePinnedBuffer ({} B): HIP error {}",
                        bytes, rc
                    ));
                }
                let mut dev_raw: *mut c_void = std::ptr::null_mut();
                let ptr_rc = unsafe { hipHostGetDevicePointer(&mut dev_raw, host_raw, 0) };
                if ptr_rc != 0 || dev_raw.is_null() {
                    unsafe {
                        let _ = hipHostFree(host_raw);
                    }
                    return Err(format!(
                        "hipHostGetDevicePointer failed for PlePinnedBuffer: HIP error {}",
                        ptr_rc
                    ));
                }
                return Ok(Self {
                    host_ptr: host_raw as *mut f32,
                    dev_ptr: dev_raw as *mut f32,
                    len_f32,
                    is_hip_pinned: true,
                    _fallback: Vec::new(),
                });
            }
        }

        let mut fallback = vec![0.0f32; len_f32];
        let ptr = fallback.as_mut_ptr();
        Ok(Self {
            host_ptr: ptr,
            dev_ptr: std::ptr::null_mut(),
            len_f32,
            is_hip_pinned: false,
            _fallback: fallback,
        })
    }

    #[inline]
    pub fn capacity_f32(&self) -> usize {
        self.len_f32
    }

    #[inline]
    pub fn is_hip_pinned(&self) -> bool {
        self.is_hip_pinned
    }

    #[inline]
    pub fn host_ptr(&self) -> *const f32 {
        self.host_ptr as *const f32
    }

    #[inline]
    pub fn dev_ptr(&self) -> *const f32 {
        self.dev_ptr as *const f32
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.host_ptr, self.len_f32) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len_f32) }
    }
}

impl Drop for PlePinnedBuffer {
    fn drop(&mut self) {
        #[cfg(abyss_rocm)]
        if self.is_hip_pinned && !self.host_ptr.is_null() {
            unsafe {
                let _ = hipDeviceSynchronize();
                let _ = hipHostFree(self.host_ptr as *mut c_void);
            }
        }
    }
}

/// NVMe-backed lazy (or optional RAM-prefaulted) PLE n-gram hash table
/// (`per_layer_token_embd.weight`, 26.82 GiB in `IQ4_NL`).
///
/// Never `hipHostRegister`ed: only 16 rows × 160 elems = 1.44 KiB/token are gathered on CPU
/// into a tiny `PlePinnedBuffer` (`M × 2560 × f32`).
#[derive(Debug, Clone)]
pub struct PleTable {
    host_ptr: *const u8,
    byte_len: usize,
    pub dtype: GgmlType,
    pub head_dim: usize,
    pub n_rows: usize,
    pub row_bytes: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub eos_token_id: u32,
    pub image_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u32>,
    pub head_vocab_sizes: Vec<u32>,
    pub ple_in_ram: bool,
    pub shard_idx: usize,
    pub shard_offset: usize,
}

unsafe impl Send for PleTable {}
unsafe impl Sync for PleTable {}

impl PleTable {
    /// Builds a `PleTable` view over `per_layer_token_embd.weight` in `multi`.
    /// When `ple_in_ram == false` (default), applies `madvise(MADV_RANDOM)` and touches
    /// ZERO data pages of the 26.82 GiB table. When `ple_in_ram == true`, prefaults pages
    /// sequentially into host RAM page cache (subject to the 8 GiB `MemAvailable` guard).
    pub fn from_multi_gguf(
        multi: &MultiGgufFile,
        spec: &FlashNextSpec,
        ple_in_ram: bool,
    ) -> Result<Self, String> {
        let name = "per_layer_token_embd.weight";
        let loc = multi
            .get_tensor(name)
            .ok_or_else(|| format!("Missing PLE table tensor '{}'", name))?;
        if loc.info.dims.len() != 2 || loc.info.dims[0] != spec.ple_head_dim {
            return Err(format!(
                "Unexpected '{}' dims {:?}: expected [{}, n_rows]",
                name, loc.info.dims, spec.ple_head_dim
            ));
        }
        let n_rows = loc.info.dims[1];
        let n_heads = spec.ple_n_heads();
        if spec.ple_head_dim % loc.info.dtype.block_elements() != 0 {
            return Err(format!(
                "PLE head_dim {} not divisible by {:?} block size {}",
                spec.ple_head_dim,
                loc.info.dtype,
                loc.info.dtype.block_elements()
            ));
        }
        for h in 0..n_heads {
            let end_row = (spec.ple_head_offsets[h] as usize)
                .checked_add(spec.ple_head_vocab_sizes[h] as usize)
                .ok_or_else(|| format!("PLE head {} row range overflow", h))?;
            if end_row > n_rows {
                return Err(format!(
                    "PLE head {} range [{}..{}) exceeds table rows {}",
                    h, spec.ple_head_offsets[h], end_row, n_rows
                ));
            }
        }

        let shard = &multi.shards[loc.shard_idx];
        let row_bytes = loc.info.dtype.row_bytes(spec.ple_head_dim);
        let expected_bytes = row_bytes
            .checked_mul(n_rows)
            .ok_or_else(|| "PLE byte size overflow".to_string())?;
        if loc.nbytes != expected_bytes {
            return Err(format!(
                "PLE tensor byte length mismatch: header={} expected={}",
                loc.nbytes, expected_bytes
            ));
        }

        let host_ptr = unsafe { shard.store.base_ptr().add(loc.data_offset) };

        if ple_in_ram {
            // Optional benchmark mode: prefault PLE pages into host RAM page cache safely.
            let _ = shard.store.madvise_willneed_range(loc.data_offset, loc.nbytes);
            const PREFAULT_CHECK_STRIDE: usize = 256 * 1024 * 1024;
            let mut off = 0usize;
            let mut acc: u8 = 0;
            while off < loc.nbytes {
                if off % PREFAULT_CHECK_STRIDE == 0 {
                    check_mem_available_guard()?;
                }
                // Volatile byte load forces page residency without compiler elision.
                acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(host_ptr.add(off)) });
                off += PAGE_SIZE;
            }
            std::hint::black_box(acc);
            let _ = shard.store.madvise_random_range(loc.data_offset, loc.nbytes);
        } else {
            // Default NVMe-backed lazy mode: hint MADV_RANDOM and touch ZERO pages!
            let _ = shard.store.madvise_random_range(loc.data_offset, loc.nbytes);
        }

        Ok(Self {
            host_ptr,
            byte_len: loc.nbytes,
            dtype: loc.info.dtype,
            head_dim: spec.ple_head_dim,
            n_rows,
            row_bytes,
            ngram_size: spec.ple_ngram_size,
            heads_per_ngram: spec.ple_heads_per_ngram,
            n_heads,
            eos_token_id: spec.ple_eos_token_id,
            image_token_id: if spec.ple_image_token_id != 0 {
                spec.ple_image_token_id
            } else {
                spec.ple_eos_token_id
            },
            layer_multipliers: spec.ple_layer_multipliers.clone(),
            head_offsets: spec.ple_head_offsets.clone(),
            head_vocab_sizes: spec.ple_head_vocab_sizes.clone(),
            ple_in_ram,
            shard_idx: loc.shard_idx,
            shard_offset: loc.data_offset,
        })
    }

    /// Constructs a standalone `PleTable` over an in-memory buffer (for unit tests).
    pub fn from_raw_slice(
        data: &[u8],
        dtype: GgmlType,
        n_rows: usize,
        spec: &FlashNextSpec,
    ) -> Result<Self, String> {
        let row_bytes = dtype.row_bytes(spec.ple_head_dim);
        if data.len() < row_bytes * n_rows {
            return Err("Buffer too small for PleTable".to_string());
        }
        let n_heads = spec.ple_n_heads();
        for h in 0..n_heads {
            let end_row = (spec.ple_head_offsets[h] as usize) + (spec.ple_head_vocab_sizes[h] as usize);
            if end_row > n_rows {
                return Err(format!(
                    "PLE head {} range exceeds n_rows {}",
                    h, n_rows
                ));
            }
        }
        Ok(Self {
            host_ptr: data.as_ptr(),
            byte_len: row_bytes * n_rows,
            dtype,
            head_dim: spec.ple_head_dim,
            n_rows,
            row_bytes,
            ngram_size: spec.ple_ngram_size,
            heads_per_ngram: spec.ple_heads_per_ngram,
            n_heads,
            eos_token_id: spec.ple_eos_token_id,
            image_token_id: if spec.ple_image_token_id != 0 {
                spec.ple_image_token_id
            } else {
                spec.ple_eos_token_id
            },
            layer_multipliers: spec.ple_layer_multipliers.clone(),
            head_offsets: spec.ple_head_offsets.clone(),
            head_vocab_sizes: spec.ple_head_vocab_sizes.clone(),
            ple_in_ram: true,
            shard_idx: 0,
            shard_offset: 0,
        })
    }

    #[inline]
    pub fn total_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Returns the effective token ID used when hashing multimodal image embedding positions.
    #[inline]
    pub fn resolve_image_token_id(&self) -> u32 {
        if self.image_token_id != 0 {
            self.image_token_id
        } else {
            self.eos_token_id
        }
    }

    /// Computes the `n_heads` (16) table row indices for a single token position, matching
    /// `llama.cpp`'s `qwen4exp.cpp:982-1040` bit-for-bit.
    ///
    /// - `current_token`: token ID at position `p` (for image embeddings pass `None` to
    ///   substitute `image_token_id`, or `Some(tok)`). Note: if `current_token == Some(eos)`,
    ///   it does NOT cut its own context window (per `qwen4exp.cpp:1017`).
    /// - `prev_newest_first`: preceding tokens `[t_{p-1}, t_{p-2}, ...]` where `None` means
    ///   before sequence start / missing cell. Any `None` or `Some(eos_token_id)` cuts the
    ///   window and fills that position and all older positions with `eos_token_id`.
    #[inline]
    pub fn hash_token_rows(
        &self,
        current_token: Option<u32>,
        prev_newest_first: &[Option<u32>],
        out_rows: &mut [u32],
    ) {
        debug_assert_eq!(out_rows.len(), self.n_heads);
        let eos = self.eos_token_id as u64;
        let img = self.resolve_image_token_id() as u64;
        let n_gram = self.ngram_size;
        let per_gram = self.heads_per_ngram;

        // Fast stack array supporting up to 8-grams without heap allocation.
        let mut ctx = [eos; 8];
        debug_assert!(n_gram <= ctx.len());
        ctx[0] = current_token.map(|t| t as u64).unwrap_or(img);

        let mut cut = false;
        for s in 1..n_gram {
            let t = if cut {
                None
            } else {
                prev_newest_first.get(s - 1).copied().flatten()
            };
            match t {
                Some(tok) if tok != self.eos_token_id => {
                    ctx[s] = tok as u64;
                }
                _ => {
                    cut = true;
                    ctx[s] = eos;
                }
            }
        }

        // Exact 64-bit XOR rolling hash:
        // mixed_n = (ctx[0]*m[0]) ^ ... ^ (ctx[n-1]*m[n-1])
        let mut mixed = ctx[0].wrapping_mul(self.layer_multipliers[0]);
        for n in 2..=n_gram {
            mixed ^= ctx[n - 1].wrapping_mul(self.layer_multipliers[n - 1]);
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let vsz = self.head_vocab_sizes[h_i] as u64;
                let off = self.head_offsets[h_i];
                out_rows[h_i] = (mixed % vsz) as u32 + off;
            }
        }
    }

    /// Computes PLE row indices for a contiguous sequence of `tokens` preceded by
    /// `prev_oldest_first` (e.g., last `ngram_size - 1` tokens of previous chunk/step).
    /// Writes `tokens.len() * n_heads` row indices into `out_rows`.
    pub fn hash_sequence_rows(
        &self,
        prev_oldest_first: &[u32],
        tokens: &[u32],
        out_rows: &mut [u32],
    ) {
        let n_heads = self.n_heads;
        let n_prev = self.ngram_size.saturating_sub(1);
        debug_assert_eq!(out_rows.len(), tokens.len() * n_heads);
        let p_len = prev_oldest_first.len();
        let mut prev_buf = [None; 8];

        for (i, &tok) in tokens.iter().enumerate() {
            for s in 1..=n_prev {
                prev_buf[s - 1] = if i >= s {
                    Some(tokens[i - s])
                } else {
                    let back_in_prev = s - i;
                    if back_in_prev <= p_len {
                        Some(prev_oldest_first[p_len - back_in_prev])
                    } else {
                        None
                    }
                };
            }
            self.hash_token_rows(
                Some(tok),
                &prev_buf[..n_prev],
                &mut out_rows[i * n_heads..(i + 1) * n_heads],
            );
        }
    }

    /// Computes PLE row indices for a speculative tree/chain verification batch where
    /// `parent_indices[i]` is the parent node index in `0..i` (or `-1` if root whose
    /// predecessor is the tail of `prev_oldest_first`).
    pub fn hash_tree_rows(
        &self,
        prev_oldest_first: &[u32],
        tokens: &[u32],
        parent_indices: &[i32],
        out_rows: &mut [u32],
    ) {
        let n_heads = self.n_heads;
        let n_prev = self.ngram_size.saturating_sub(1);
        debug_assert_eq!(tokens.len(), parent_indices.len());
        debug_assert_eq!(out_rows.len(), tokens.len() * n_heads);
        let p_len = prev_oldest_first.len();
        let mut prev_buf = [None; 8];

        for i in 0..tokens.len() {
            let mut cur_parent = parent_indices[i];
            let mut prev_back = 0usize;
            for s in 0..n_prev {
                if cur_parent >= 0 {
                    let p_idx = cur_parent as usize;
                    prev_buf[s] = Some(tokens[p_idx]);
                    cur_parent = parent_indices[p_idx];
                } else {
                    prev_back += 1;
                    prev_buf[s] = if prev_back <= p_len {
                        Some(prev_oldest_first[p_len - prev_back])
                    } else {
                        None
                    };
                }
            }
            self.hash_token_rows(
                Some(tokens[i]),
                &prev_buf[..n_prev],
                &mut out_rows[i * n_heads..(i + 1) * n_heads],
            );
        }
    }

    /// Fast CPU gather + dequantize of `row_indices` (`M * n_heads` rows) into
    /// `dst[..row_indices.len() * head_dim]`.
    /// - When PLE is NVMe-backed (`!ple_in_ram`): keeps `B=1` (`16` rows) serial with zero
    ///   thread overhead, and fans out across parallel NVMe fault+dequant threads for
    ///   batched decode `B=2..8` (`32..128` rows) and prefill (`M > 8`, up to QD=32)!
    /// - When PLE is RAM-prefaulted (`ple_in_ram`): keeps `<= 128` rows serial and parallelizes prefill.
    pub fn gather_rows_into(&self, row_indices: &[u32], dst: &mut [f32]) {
        debug_assert!(dst.len() >= row_indices.len() * self.head_dim);
        let serial_thresh = if self.ple_in_ram { 128 } else { self.n_heads.max(16) };
        if row_indices.len() <= serial_thresh {
            self.gather_rows_serial(row_indices, dst);
            return;
        }
        let head_dim = self.head_dim;
        let n_threads = if self.ple_in_ram {
            (row_indices.len() / 256).clamp(2, 32)
        } else {
            (row_indices.len() / self.n_heads.max(16)).clamp(2, 32)
        };
        let chunk_rows = row_indices.len().div_ceil(n_threads);
        let out_slice = &mut dst[..row_indices.len() * head_dim];
        std::thread::scope(|s| {
            for (idx_chunk, dst_chunk) in row_indices
                .chunks(chunk_rows)
                .zip(out_slice.chunks_mut(chunk_rows * head_dim))
            {
                s.spawn(move || self.gather_rows_serial(idx_chunk, dst_chunk));
            }
        });
    }

    fn gather_rows_serial(&self, row_indices: &[u32], dst: &mut [f32]) {
        let head_dim = self.head_dim;
        let row_bytes = self.row_bytes;
        let raw_table = unsafe { std::slice::from_raw_parts(self.host_ptr, self.byte_len) };

        match self.dtype {
            GgmlType::IQ4_NL => {
                for (k, &row_id) in row_indices.iter().enumerate() {
                    let r = row_id as usize;
                    debug_assert!(r < self.n_rows);
                    let src = &raw_table[r * row_bytes..(r + 1) * row_bytes];
                    let out = &mut dst[k * head_dim..(k + 1) * head_dim];
                    dequantize_iq4_nl_row(src, out);
                }
            }
            GgmlType::Q8_0 => {
                let n_blocks = head_dim / 32;
                for (k, &row_id) in row_indices.iter().enumerate() {
                    let r = row_id as usize;
                    debug_assert!(r < self.n_rows);
                    let src = &raw_table[r * row_bytes..(r + 1) * row_bytes];
                    let out = &mut dst[k * head_dim..(k + 1) * head_dim];
                    for b in 0..n_blocks {
                        let blk = &src[b * 34..(b + 1) * 34];
                        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let qs = &blk[2..34];
                        let y = &mut out[b * 32..(b + 1) * 32];
                        for j in 0..32 {
                            y[j] = (qs[j] as i8 as f32) * d;
                        }
                    }
                }
            }
            GgmlType::Q4_0 => {
                let n_blocks = head_dim / 32;
                for (k, &row_id) in row_indices.iter().enumerate() {
                    let r = row_id as usize;
                    debug_assert!(r < self.n_rows);
                    let src = &raw_table[r * row_bytes..(r + 1) * row_bytes];
                    let out = &mut dst[k * head_dim..(k + 1) * head_dim];
                    for b in 0..n_blocks {
                        let blk = &src[b * 18..(b + 1) * 18];
                        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let y = &mut out[b * 32..(b + 1) * 32];
                        for j in 0..16 {
                            let byte = blk[2 + j];
                            y[j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                            y[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                        }
                    }
                }
            }
            other => {
                // Covers IQ3_S, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, IQ4_XS, F16, BF16, F32.
                for (k, &row_id) in row_indices.iter().enumerate() {
                    let r = row_id as usize;
                    debug_assert!(r < self.n_rows);
                    let src = &raw_table[r * row_bytes..(r + 1) * row_bytes];
                    let out = &mut dst[k * head_dim..(k + 1) * head_dim];
                    dequantize_row_to_f32(src, other, head_dim, 1.0, out);
                }
            }
        }
    }

    /// Hashes and gathers a contiguous sequence of `tokens` into `dst[..tokens.len() * total_dim()]`.
    pub fn gather_sequence_into(
        &self,
        prev_oldest_first: &[u32],
        tokens: &[u32],
        dst: &mut [f32],
    ) {
        let mut row_ids = vec![0u32; tokens.len() * self.n_heads];
        self.hash_sequence_rows(prev_oldest_first, tokens, &mut row_ids);
        self.gather_rows_into(&row_ids, dst);
    }

    /// Hashes and gathers a contiguous sequence directly into a `PlePinnedBuffer`.
    /// Returns the number of `f32` elements written (`tokens.len() * total_dim()`).
    pub fn gather_sequence_into_pinned(
        &self,
        prev_oldest_first: &[u32],
        tokens: &[u32],
        buf: &mut PlePinnedBuffer,
    ) -> Result<usize, String> {
        let elems = tokens.len() * self.total_dim();
        if elems > buf.capacity_f32() {
            return Err(format!(
                "PlePinnedBuffer too small: need {} f32, capacity {}",
                elems,
                buf.capacity_f32()
            ));
        }
        self.gather_sequence_into(prev_oldest_first, tokens, &mut buf.as_mut_slice()[..elems]);
        Ok(elems)
    }

    /// Hashes and gathers a speculative tree/chain batch directly into a `PlePinnedBuffer`.
    /// Returns the number of `f32` elements written (`tokens.len() * total_dim()`).
    pub fn gather_tree_into_pinned(
        &self,
        prev_oldest_first: &[u32],
        tokens: &[u32],
        parent_indices: &[i32],
        buf: &mut PlePinnedBuffer,
    ) -> Result<usize, String> {
        let elems = tokens.len() * self.total_dim();
        if elems > buf.capacity_f32() {
            return Err(format!(
                "PlePinnedBuffer too small: need {} f32, capacity {}",
                elems,
                buf.capacity_f32()
            ));
        }
        let mut row_ids = vec![0u32; tokens.len() * self.n_heads];
        self.hash_tree_rows(prev_oldest_first, tokens, parent_indices, &mut row_ids);
        self.gather_rows_into(&row_ids, &mut buf.as_mut_slice()[..elems]);
        Ok(elems)
    }
}

/// Options controlling how `FlashNextWeights` is loaded into unified memory.
#[derive(Debug, Clone)]
pub struct FlashNextLoadOptions {
    /// If `false` (default), `per_layer_token_embd.weight` stays NVMe-backed lazy with
    /// `MADV_RANDOM` (0 pages touched at load). If `true`, prefaults PLE pages into host RAM
    /// page cache for NVMe-vs-RAM benchmarking.
    pub ple_in_ram: bool,
    /// Target layer-entry indices to capture for DFlash2 drafter features
    /// (default `[6, 16, 26, 36, 46]`, matching `dflash.target_layers` in GGUF).
    pub extract_layers: Vec<usize>,
}

impl Default for FlashNextLoadOptions {
    fn default() -> Self {
        Self {
            ple_in_ram: false,
            extract_layers: DEFAULT_FLASH_NEXT_EXTRACT_LAYERS.to_vec(),
        }
    }
}

/// Complete, pre-resolved mixed-quantization weight table for `Qwen3.8-Flash-Next` (`qwen4exp`).
pub struct FlashNextWeights {
    pub spec: FlashNextSpec,
    pub layers: Vec<FlashNextLayerWeights>,
    pub output_hc: HcModuleTensors,
    pub output_weight: GpuTensor,
    pub token_embd: HostEmbeddingTable,
    pub ple_table: Option<PleTable>,
    pub load_options: FlashNextLoadOptions,
    // Owns the HIP host registration guard and underlying shard mmaps; drops cleanly in order.
    pub resident: GpuResidentMultiGguf,
}

unsafe impl Send for FlashNextWeights {}

impl FlashNextWeights {
    pub fn load<P: AsRef<Path>>(path: P, options: FlashNextLoadOptions) -> Result<Self, String> {
        let multi = MultiGgufFile::open(path)?;
        Self::from_multi_gguf(multi, options)
    }

    pub fn from_multi_gguf(
        multi: MultiGgufFile,
        options: FlashNextLoadOptions,
    ) -> Result<Self, String> {
        let spec = FlashNextSpec::from_multi_gguf(&multi)?;
        let tie_output = !multi.tensors.contains_key("output.weight");
        let resident = GpuResidentMultiGguf::from_multi_gguf_and_register(multi, |name| {
            if name == "per_layer_token_embd.weight" {
                return false;
            }
            if name == "token_embd.weight" {
                return tie_output;
            }
            true
        })?;
        Self::from_resident(resident, spec, options)
    }

    pub fn from_resident(
        resident: GpuResidentMultiGguf,
        spec: FlashNextSpec,
        options: FlashNextLoadOptions,
    ) -> Result<Self, String> {
        let multi = &resident.multi;
        let embd = spec.embd;
        let hc_dim = spec.hc_dim();
        let hc_lr = spec.hc_low_rank;
        let hc_count = spec.hc_count;

        // Host embedding table (`token_embd.weight`).
        let embd_loc = multi
            .get_tensor("token_embd.weight")
            .ok_or_else(|| "Missing 'token_embd.weight'".to_string())?;
        validate_tensor_shape("token_embd.weight", embd_loc, &[embd, spec.vocab], None)?;
        let embd_shard = &multi.shards[embd_loc.shard_idx];
        let token_embd = HostEmbeddingTable {
            host_ptr: unsafe { embd_shard.store.base_ptr().add(embd_loc.data_offset) },
            byte_len: embd_loc.nbytes,
            row_bytes: embd_loc.info.dtype.row_bytes(embd),
            dtype: embd_loc.info.dtype,
            n_embd: embd,
            n_vocab: spec.vocab,
            shard_idx: embd_loc.shard_idx,
        };

        // Optional PLE table (`per_layer_token_embd.weight`, NEVER hipHostRegistered).
        let ple_table = if spec.has_ple() {
            Some(PleTable::from_multi_gguf(multi, &spec, options.ple_in_ram)?)
        } else {
            None
        };

        // Output Hyper-Connection mixer + LM head (`output.weight`, or tied `token_embd.weight`).
        let output_hc = HcModuleTensors {
            norm: resident.resolve_tensor("output_hc_norm.weight", &[hc_dim], None)?,
            down: resident.resolve_tensor("output_hc_down.weight", &[hc_dim, hc_lr], None)?,
            up: resident.resolve_tensor("output_hc_up.weight", &[hc_lr, hc_dim], None)?,
            inject: None,
        };
        let output_name = if multi.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output_weight = resident.resolve_tensor(output_name, &[embd, spec.vocab], None)?;

        let mut layers = Vec::with_capacity(spec.n_layers);
        let mut deltanet_idx = 0usize;
        let mut qsa_idx = 0usize;

        for il in 0..spec.n_layers {
            let extract_slot = options.extract_layers.iter().position(|&l| l == il);

            let hc_attn = HcModuleTensors {
                norm: resident.resolve_tensor(
                    &format!("blk.{il}.hc_attn_norm.weight"),
                    &[hc_dim],
                    None,
                )?,
                down: resident.resolve_tensor(
                    &format!("blk.{il}.hc_attn_down.weight"),
                    &[hc_dim, hc_lr],
                    None,
                )?,
                up: resident.resolve_tensor(
                    &format!("blk.{il}.hc_attn_up.weight"),
                    &[hc_lr, hc_dim],
                    None,
                )?,
                inject: Some(resident.resolve_tensor(
                    &format!("blk.{il}.hc_attn_inject.weight"),
                    &[hc_dim, hc_count],
                    None,
                )?),
            };

            let hc_ffn = HcModuleTensors {
                norm: resident.resolve_tensor(
                    &format!("blk.{il}.hc_ffn_norm.weight"),
                    &[hc_dim],
                    None,
                )?,
                down: resident.resolve_tensor(
                    &format!("blk.{il}.hc_ffn_down.weight"),
                    &[hc_dim, hc_lr],
                    None,
                )?,
                up: resident.resolve_tensor(
                    &format!("blk.{il}.hc_ffn_up.weight"),
                    &[hc_lr, hc_dim],
                    None,
                )?,
                inject: Some(resident.resolve_tensor(
                    &format!("blk.{il}.hc_ffn_inject.weight"),
                    &[hc_dim, hc_count],
                    None,
                )?),
            };

            let attn = if spec.is_recurrent_layer(il) {
                let dn = FlashNextDeltaNetTensors {
                    deltanet_idx,
                    attn_qkv: resident.resolve_tensor(
                        &format!("blk.{il}.attn_qkv.weight"),
                        &[embd, spec.dn_conv_dim()],
                        None,
                    )?,
                    attn_gate: resident.resolve_tensor(
                        &format!("blk.{il}.attn_gate.weight"),
                        &[embd, spec.dn_val_dim()],
                        None,
                    )?,
                    ssm_conv1d: resident.resolve_tensor(
                        &format!("blk.{il}.ssm_conv1d.weight"),
                        &[spec.dn_conv_kernel, spec.dn_conv_dim()],
                        None,
                    )?,
                    ssm_dt_bias: resident.resolve_tensor(
                        &format!("blk.{il}.ssm_dt.bias"),
                        &[spec.dn_v_heads],
                        None,
                    )?,
                    ssm_a: resident.resolve_tensor(
                        &format!("blk.{il}.ssm_a"),
                        &[spec.dn_v_heads],
                        None,
                    )?,
                    ssm_beta: resident.resolve_tensor(
                        &format!("blk.{il}.ssm_beta.weight"),
                        &[embd, spec.dn_v_heads],
                        None,
                    )?,
                    ssm_alpha: resident.resolve_tensor(
                        &format!("blk.{il}.ssm_alpha.weight"),
                        &[embd, spec.dn_v_heads],
                        None,
                    )?,
                    ssm_norm: resident.resolve_tensor(
                        &format!("blk.{il}.ssm_norm.weight"),
                        &[spec.dn_head_dim],
                        None,
                    )?,
                    ssm_out: resident.resolve_tensor(
                        &format!("blk.{il}.ssm_out.weight"),
                        &[spec.dn_val_dim(), embd],
                        None,
                    )?,
                };
                deltanet_idx += 1;
                FlashNextAttnKind::DeltaNet(dn)
            } else {
                let indexer_q_proj = resident.resolve_tensor(
                    &format!("blk.{il}.indexer.q_proj.weight"),
                    &[embd, spec.idx_q_dim()],
                    None,
                )?;
                let indexer_k_proj = resident.resolve_tensor(
                    &format!("blk.{il}.indexer.k_proj.weight"),
                    &[embd, spec.idx_head_dim],
                    None,
                )?;
                let mut compress_ratio = spec.idx_compress_ratios.get(il).copied().unwrap_or(0);
                if compress_ratio == 0 && spec.idx_top_k > 0 {
                    eprintln!(
                        "[flash-next] WARNING: blk.{il} has indexer.q_proj.weight + idx_top_k={} \
                         but compress_ratios[{il}]=0; defaulting to {}",
                        spec.idx_top_k, FLASH_NEXT_IDX_COMPRESS_RATIO
                    );
                    compress_ratio = FLASH_NEXT_IDX_COMPRESS_RATIO;
                }
                let qsa = FlashNextQsaTensors {
                    qsa_idx,
                    compress_ratio,
                    attn_q: resident.resolve_tensor(
                        &format!("blk.{il}.attn_q.weight"),
                        &[embd, spec.qsa_q_full_dim()],
                        None,
                    )?,
                    attn_k: resident.resolve_tensor(
                        &format!("blk.{il}.attn_k.weight"),
                        &[embd, spec.qsa_kv_dim()],
                        None,
                    )?,
                    attn_v: resident.resolve_tensor(
                        &format!("blk.{il}.attn_v.weight"),
                        &[embd, spec.qsa_kv_dim()],
                        None,
                    )?,
                    attn_q_norm: resident.resolve_tensor(
                        &format!("blk.{il}.attn_q_norm.weight"),
                        &[spec.qsa_head_dim],
                        None,
                    )?,
                    attn_k_norm: resident.resolve_tensor(
                        &format!("blk.{il}.attn_k_norm.weight"),
                        &[spec.qsa_head_dim],
                        None,
                    )?,
                    attn_output: resident.resolve_tensor(
                        &format!("blk.{il}.attn_output.weight"),
                        &[spec.qsa_q_dim(), embd],
                        None,
                    )?,
                    indexer_q_proj,
                    indexer_k_proj,
                    indexer_q_norm: resident.resolve_tensor(
                        &format!("blk.{il}.indexer.q_norm.weight"),
                        &[spec.idx_head_dim],
                        None,
                    )?,
                    indexer_k_norm: resident.resolve_tensor(
                        &format!("blk.{il}.indexer.k_norm.weight"),
                        &[spec.idx_head_dim],
                        None,
                    )?,
                };
                qsa_idx += 1;
                FlashNextAttnKind::Qsa(qsa)
            };

            let ple = if spec.is_ple_layer(il) {
                Some(FlashNextPleLayerTensors {
                    ple_key: resident.resolve_tensor(
                        &format!("blk.{il}.ple_key.weight"),
                        &[embd, hc_dim],
                        None,
                    )?,
                    ple_value: resident.resolve_tensor(
                        &format!("blk.{il}.ple_value.weight"),
                        &[embd, embd],
                        None,
                    )?,
                    ple_norm_key: resident.resolve_tensor(
                        &format!("blk.{il}.ple_norm_key.weight"),
                        &[hc_dim],
                        None,
                    )?,
                    ple_norm_query: resident.resolve_tensor(
                        &format!("blk.{il}.ple_norm_query.weight"),
                        &[hc_dim],
                        None,
                    )?,
                    ple_norm_conv: resident.resolve_tensor(
                        &format!("blk.{il}.ple_norm_conv.weight"),
                        &[hc_dim],
                        None,
                    )?,
                    ple_conv1d: resident.resolve_tensor(
                        &format!("blk.{il}.ple_conv1d.weight"),
                        &[spec.ple_conv_kernel, hc_dim],
                        None,
                    )?,
                })
            } else {
                None
            };

            let moe = FlashNextMoeTensors {
                ffn_gate_inp: resident.resolve_tensor(
                    &format!("blk.{il}.ffn_gate_inp.weight"),
                    &[embd, spec.n_experts],
                    None,
                )?,
                ffn_gate_exps: resident.resolve_tensor(
                    &format!("blk.{il}.ffn_gate_exps.weight"),
                    &[embd, spec.moe_ff, spec.n_experts],
                    None,
                )?,
                ffn_up_exps: resident.resolve_tensor(
                    &format!("blk.{il}.ffn_up_exps.weight"),
                    &[embd, spec.moe_ff, spec.n_experts],
                    None,
                )?,
                ffn_down_exps: resident.resolve_tensor(
                    &format!("blk.{il}.ffn_down_exps.weight"),
                    &[spec.moe_ff, embd, spec.n_experts],
                    None,
                )?,
                ffn_gate_inp_shexp: resident.resolve_tensor(
                    &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                    &[embd],
                    None,
                )?,
                ffn_gate_shexp: resident.resolve_tensor(
                    &format!("blk.{il}.ffn_gate_shexp.weight"),
                    &[embd, spec.shexp_ff],
                    None,
                )?,
                ffn_up_shexp: resident.resolve_tensor(
                    &format!("blk.{il}.ffn_up_shexp.weight"),
                    &[embd, spec.shexp_ff],
                    None,
                )?,
                ffn_down_shexp: resident.resolve_tensor(
                    &format!("blk.{il}.ffn_down_shexp.weight"),
                    &[spec.shexp_ff, embd],
                    None,
                )?,
            };

            layers.push(FlashNextLayerWeights {
                layer_idx: il,
                extract_slot,
                hc_attn,
                attn,
                ple,
                hc_ffn,
                moe,
            });
        }

        debug_assert_eq!(deltanet_idx, spec.n_recurrent_layers());
        debug_assert_eq!(qsa_idx, spec.n_qsa_layers());

        Ok(Self {
            spec,
            layers,
            output_hc,
            output_weight,
            token_embd,
            ple_table,
            load_options: options,
            resident,
        })
    }
}

/// Summary of header-only tensor validation across all shards of a `qwen4exp` GGUF.
#[derive(Debug, Clone)]
pub struct FlashNextTensorAudit {
    pub spec: FlashNextSpec,
    pub total_expected_tensors: usize,
    pub total_gguf_tensors: usize,
    pub gpu_tensor_count: usize,
    pub host_only_tensor_count: usize,
    pub gpu_tensor_bytes: usize,
    pub gpu_registered_span_bytes: usize,
    pub ple_bytes: usize,
    pub token_embd_bytes: usize,
    pub unmapped_tensors: Vec<String>,
    pub per_shard_gpu_spans: Vec<Vec<(usize, usize)>>,
    pub dtype_counts: BTreeMap<&'static str, usize>,
}

/// Validates EVERY expected tensor name, shape, dtype block alignment, PLE head bounds,
/// and per-shard GPU registration spans on a `MultiGgufFile` WITHOUT calling `hipHostRegister`
/// or touching payload pages. Runs in milliseconds even on 100+ GiB models.
pub fn audit_flash_next_tensors(multi: &MultiGgufFile) -> Result<FlashNextTensorAudit, String> {
    let spec = FlashNextSpec::from_multi_gguf(multi)?;
    let embd = spec.embd;
    let hc_dim = spec.hc_dim();
    let hc_lr = spec.hc_low_rank;
    let hc_count = spec.hc_count;

    let mut seen: HashSet<String> = HashSet::with_capacity(multi.tensor_count());
    let mut gpu_tensor_count = 0usize;
    let mut host_only_tensor_count = 0usize;
    let mut gpu_tensor_bytes = 0usize;
    let mut ple_bytes = 0usize;
    let mut dtype_counts: BTreeMap<&'static str, usize> = BTreeMap::new();

    let mut check = |name: String, expected_dims: &[usize], is_gpu: bool| -> Result<(), String> {
        let loc = multi
            .get_tensor(&name)
            .ok_or_else(|| format!("Missing expected qwen4exp tensor '{}'", name))?;
        validate_tensor_shape(&name, loc, expected_dims, None)?;
        *dtype_counts.entry(loc.info.dtype.name()).or_insert(0) += 1;
        if is_gpu {
            gpu_tensor_count += 1;
            gpu_tensor_bytes += loc.nbytes;
        } else {
            host_only_tensor_count += 1;
        }
        seen.insert(name);
        Ok(())
    };

    // Top-level tensors
    check("token_embd.weight".to_string(), &[embd, spec.vocab], false)?;
    let token_embd_bytes = multi.get_tensor("token_embd.weight").unwrap().nbytes;

    if spec.has_ple() {
        let ple_loc = multi
            .get_tensor("per_layer_token_embd.weight")
            .ok_or_else(|| "Missing 'per_layer_token_embd.weight'".to_string())?;
        if ple_loc.info.dims.len() != 2 || ple_loc.info.dims[0] != spec.ple_head_dim {
            return Err(format!(
                "Unexpected 'per_layer_token_embd.weight' dims {:?}",
                ple_loc.info.dims
            ));
        }
        let n_rows = ple_loc.info.dims[1];
        for h in 0..spec.ple_n_heads() {
            let end_row = (spec.ple_head_offsets[h] as usize) + (spec.ple_head_vocab_sizes[h] as usize);
            if end_row > n_rows {
                return Err(format!(
                    "PLE head {} end_row {} > table rows {}",
                    h, end_row, n_rows
                ));
            }
        }
        check(
            "per_layer_token_embd.weight".to_string(),
            &[spec.ple_head_dim, n_rows],
            false,
        )?;
        ple_bytes = ple_loc.nbytes;
    }

    if multi.tensors.contains_key("output.weight") {
        check("output.weight".to_string(), &[embd, spec.vocab], true)?;
    }
    check("output_hc_norm.weight".to_string(), &[hc_dim], true)?;
    check("output_hc_down.weight".to_string(), &[hc_dim, hc_lr], true)?;
    check("output_hc_up.weight".to_string(), &[hc_lr, hc_dim], true)?;

    for il in 0..spec.n_layers {
        // Hyper-connections
        check(format!("blk.{il}.hc_attn_norm.weight"), &[hc_dim], true)?;
        check(format!("blk.{il}.hc_attn_down.weight"), &[hc_dim, hc_lr], true)?;
        check(format!("blk.{il}.hc_attn_up.weight"), &[hc_lr, hc_dim], true)?;
        check(format!("blk.{il}.hc_attn_inject.weight"), &[hc_dim, hc_count], true)?;
        check(format!("blk.{il}.hc_ffn_norm.weight"), &[hc_dim], true)?;
        check(format!("blk.{il}.hc_ffn_down.weight"), &[hc_dim, hc_lr], true)?;
        check(format!("blk.{il}.hc_ffn_up.weight"), &[hc_lr, hc_dim], true)?;
        check(format!("blk.{il}.hc_ffn_inject.weight"), &[hc_dim, hc_count], true)?;

        // Attention or DeltaNet
        if spec.is_recurrent_layer(il) {
            check(format!("blk.{il}.attn_qkv.weight"), &[embd, spec.dn_conv_dim()], true)?;
            check(format!("blk.{il}.attn_gate.weight"), &[embd, spec.dn_val_dim()], true)?;
            check(
                format!("blk.{il}.ssm_conv1d.weight"),
                &[spec.dn_conv_kernel, spec.dn_conv_dim()],
                true,
            )?;
            check(format!("blk.{il}.ssm_dt.bias"), &[spec.dn_v_heads], true)?;
            check(format!("blk.{il}.ssm_a"), &[spec.dn_v_heads], true)?;
            check(format!("blk.{il}.ssm_beta.weight"), &[embd, spec.dn_v_heads], true)?;
            check(format!("blk.{il}.ssm_alpha.weight"), &[embd, spec.dn_v_heads], true)?;
            check(format!("blk.{il}.ssm_norm.weight"), &[spec.dn_head_dim], true)?;
            check(format!("blk.{il}.ssm_out.weight"), &[spec.dn_val_dim(), embd], true)?;
        } else {
            check(format!("blk.{il}.attn_q.weight"), &[embd, spec.qsa_q_full_dim()], true)?;
            check(format!("blk.{il}.attn_k.weight"), &[embd, spec.qsa_kv_dim()], true)?;
            check(format!("blk.{il}.attn_v.weight"), &[embd, spec.qsa_kv_dim()], true)?;
            check(format!("blk.{il}.attn_q_norm.weight"), &[spec.qsa_head_dim], true)?;
            check(format!("blk.{il}.attn_k_norm.weight"), &[spec.qsa_head_dim], true)?;
            check(format!("blk.{il}.attn_output.weight"), &[spec.qsa_q_dim(), embd], true)?;
            check(format!("blk.{il}.indexer.q_proj.weight"), &[embd, spec.idx_q_dim()], true)?;
            check(format!("blk.{il}.indexer.k_proj.weight"), &[embd, spec.idx_head_dim], true)?;
            check(format!("blk.{il}.indexer.q_norm.weight"), &[spec.idx_head_dim], true)?;
            check(format!("blk.{il}.indexer.k_norm.weight"), &[spec.idx_head_dim], true)?;
        }

        // PLE layer tensors
        if spec.is_ple_layer(il) {
            check(format!("blk.{il}.ple_key.weight"), &[embd, hc_dim], true)?;
            check(format!("blk.{il}.ple_value.weight"), &[embd, embd], true)?;
            check(format!("blk.{il}.ple_norm_key.weight"), &[hc_dim], true)?;
            check(format!("blk.{il}.ple_norm_query.weight"), &[hc_dim], true)?;
            check(format!("blk.{il}.ple_norm_conv.weight"), &[hc_dim], true)?;
            check(
                format!("blk.{il}.ple_conv1d.weight"),
                &[spec.ple_conv_kernel, hc_dim],
                true,
            )?;
        }

        // MoE + shared expert
        check(format!("blk.{il}.ffn_gate_inp.weight"), &[embd, spec.n_experts], true)?;
        check(
            format!("blk.{il}.ffn_gate_exps.weight"),
            &[embd, spec.moe_ff, spec.n_experts],
            true,
        )?;
        check(
            format!("blk.{il}.ffn_up_exps.weight"),
            &[embd, spec.moe_ff, spec.n_experts],
            true,
        )?;
        check(
            format!("blk.{il}.ffn_down_exps.weight"),
            &[spec.moe_ff, embd, spec.n_experts],
            true,
        )?;
        check(format!("blk.{il}.ffn_gate_inp_shexp.weight"), &[embd], true)?;
        check(format!("blk.{il}.ffn_gate_shexp.weight"), &[embd, spec.shexp_ff], true)?;
        check(format!("blk.{il}.ffn_up_shexp.weight"), &[embd, spec.shexp_ff], true)?;
        check(format!("blk.{il}.ffn_down_shexp.weight"), &[spec.shexp_ff, embd], true)?;
    }

    let mut unmapped_tensors: Vec<String> = multi
        .tensors
        .keys()
        .filter(|name| !seen.contains(*name))
        .cloned()
        .collect();
    unmapped_tensors.sort();

    let tie_output = !multi.tensors.contains_key("output.weight");
    let mut per_shard_gpu_spans = Vec::with_capacity(multi.shards.len());
    let mut gpu_registered_span_bytes = 0usize;
    for shard in &multi.shards {
        let vma_end = align_up(shard.store.byte_len(), PAGE_SIZE);
        let spans = compute_shard_page_aligned_spans(shard, vma_end, &|name| {
            if name == "per_layer_token_embd.weight" {
                return false;
            }
            if name == "token_embd.weight" {
                return tie_output;
            }
            true
        });
        for &(s, e) in &spans {
            gpu_registered_span_bytes += e - s;
        }
        per_shard_gpu_spans.push(spans);
    }

    Ok(FlashNextTensorAudit {
        spec,
        total_expected_tensors: seen.len(),
        total_gguf_tensors: multi.tensor_count(),
        gpu_tensor_count,
        host_only_tensor_count,
        gpu_tensor_bytes,
        gpu_registered_span_bytes,
        ple_bytes,
        token_embd_bytes,
        unmapped_tensors,
        per_shard_gpu_spans,
        dtype_counts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next_engine::{
        is_qwen4exp_eligible, FLASH_NEXT_PLE_EOS_TOKEN_ID, FLASH_NEXT_PLE_HEAD_OFFSETS,
        FLASH_NEXT_PLE_HEAD_VOCAB_SIZES, FLASH_NEXT_PLE_IMAGE_TOKEN_ID,
        FLASH_NEXT_PLE_MULTIPLIERS,
    };
    use crate::gguf::GgufBuilder;
    use crate::quant::KVALUES_IQ4NL;

    #[test]
    fn test_audit_local_ud_iq4_xs_and_ud_q4_k_xl_zero_missing_and_lazy_ple_gap() {
        for (label, env_var, expected_shards) in [
            ("UD-IQ4_XS", "ABYSS_TEST_FLASH_NEXT_UD_IQ4_XS", 3usize),
            ("UD-Q4_K_XL", "ABYSS_TEST_FLASH_NEXT_UD_Q4_K_XL", 4usize),
        ] {
            let Ok(path_str) = std::env::var(env_var) else {
                continue;
            };
            let p = Path::new(&path_str);
            if !p.exists() {
                continue;
            }
            assert!(is_qwen4exp_eligible(p), "{} must be eligible", label);

            let multi = MultiGgufFile::open(p).unwrap();
            assert_eq!(multi.shard_count(), expected_shards);
            let audit = audit_flash_next_tensors(&multi).unwrap();

            assert_eq!(audit.total_gguf_tensors, 1224, "{}", label);
            assert_eq!(audit.total_expected_tensors, 1224, "{}", label);
            assert_eq!(audit.gpu_tensor_count, 1222, "{}", label);
            assert_eq!(audit.host_only_tensor_count, 2, "{}", label);
            assert!(
                audit.unmapped_tensors.is_empty(),
                "{} has unmapped tensors: {:?}",
                label,
                audit.unmapped_tensors
            );

            // Verify parsed spec matches exact Qwen3.8-Flash-Next architecture.
            let s = &audit.spec;
            assert_eq!(s.embd, 2560);
            assert_eq!(s.n_layers, 48);
            assert_eq!(s.n_recurrent_layers(), 36);
            assert_eq!(s.n_qsa_layers(), 12);
            assert_eq!(s.hc_count, 4);
            assert_eq!(s.hc_low_rank, 320);
            assert_eq!(s.ple_layers, vec![1]);
            assert_eq!(s.ple_ngram_size, 3);
            assert_eq!(s.ple_heads_per_ngram, 8);
            assert_eq!(s.ple_head_dim, 160);
            assert_eq!(s.ple_conv_kernel, 4);
            assert_eq!(s.ple_eos_token_id, 248_044);
            assert_eq!(s.ple_image_token_id, 248_056);
            assert_eq!(s.ple_layer_multipliers, FLASH_NEXT_PLE_MULTIPLIERS);
            assert_eq!(s.ple_head_offsets, FLASH_NEXT_PLE_HEAD_OFFSETS);
            assert_eq!(s.ple_head_vocab_sizes, FLASH_NEXT_PLE_HEAD_VOCAB_SIZES);
            assert_eq!(s.dn_k_heads, 16);
            assert_eq!(s.dn_v_heads, 48);
            assert_eq!(s.dn_head_dim, 128);
            assert_eq!(s.dn_conv_kernel, 4);
            assert_eq!(s.qsa_q_heads, 24);
            assert_eq!(s.qsa_kv_heads, 2);
            assert_eq!(s.qsa_head_dim, 256);
            assert_eq!(s.qsa_n_rot, 64);
            assert_eq!(s.qsa_freq_base, 1e7);
            assert_eq!(s.qsa_imrope_sections, [11, 11, 10, 0]);
            assert_eq!(s.idx_compress_ratio, 4);
            assert_eq!(s.idx_n_heads, 4);
            assert_eq!(s.idx_head_dim, 128);
            assert_eq!(s.idx_top_k, 2048);
            assert_eq!(s.n_experts, 512);
            assert_eq!(s.n_experts_used, 10);
            assert_eq!(s.moe_ff, 640);
            assert_eq!(s.shexp_ff, 640);
            assert_eq!(s.vocab, 248_320);
            assert!((s.rms_norm_eps - 1e-6).abs() < 1e-9);

            // Verify shard 0 has 0 GPU spans (metadata-only), shard 1 splits into 2 spans
            // around the excluded 26.82 GiB PLE + 644 MiB token_embd gap!
            assert!(audit.per_shard_gpu_spans[0].is_empty(), "{} shard 0", label);
            assert_eq!(
                audit.per_shard_gpu_spans[1].len(),
                2,
                "{} shard 1 must split around PLE+token_embd gap: {:?}",
                label,
                audit.per_shard_gpu_spans[1]
            );
            let ple_loc = multi.get_tensor("per_layer_token_embd.weight").unwrap();
            assert_eq!(ple_loc.shard_idx, 1);
            let gap_start = audit.per_shard_gpu_spans[1][0].1;
            let gap_end = audit.per_shard_gpu_spans[1][1].0;
            assert!(
                gap_end - gap_start >= 27 * 1024 * 1024 * 1024,
                "{} unregistered gap must exclude 26.82 GiB PLE + token_embd (got {} B)",
                label,
                gap_end - gap_start
            );
            assert!(
                audit.gpu_registered_span_bytes < audit.gpu_tensor_bytes + 64 * 1024 * 1024,
                "{} registered spans ({}) must closely match GPU tensor bytes ({})",
                label,
                audit.gpu_registered_span_bytes,
                audit.gpu_tensor_bytes
            );
        }
    }

    #[test]
    fn test_audit_custom_abyss_mix_and_native_models_zero_missing() {
        let Ok(models_dir) = std::env::var("ABYSS_TEST_MODELS_DIR") else {
            return;
        };
        let base = Path::new(&models_dir);
        let models = [
            (
                "Abyss-Mix-Q4",
                "qwen3.8-flash-next-abyss-mix-q4/Qwen3.8-Flash-Next-Abyss-Mix-Q4-00001-of-00007.gguf",
            ),
            (
                "Abyss-Mix-Q5",
                "qwen3.8-flash-next-abyss-mix-q5/Qwen3.8-Flash-Next-Abyss-Mix-Q5-00001-of-00007.gguf",
            ),
            (
                "Abyss-Native-Q4",
                "qwen3.8-flash-next-abyss-native-q4/Qwen3.8-Flash-Next-Abyss-Native-Q4-00001-of-00004.gguf",
            ),
            (
                "Abyss-Native-Q5",
                "qwen3.8-flash-next-abyss-native-q5/Qwen3.8-Flash-Next-Abyss-Native-Q5-00001-of-00004.gguf",
            ),
        ];
        for (label, rel_path) in models {
            let p = base.join(rel_path);
            if !p.exists() {
                continue;
            }
            let multi = MultiGgufFile::open(&p).unwrap_or_else(|e| panic!("open {}: {}", label, e));
            let audit =
                audit_flash_next_tensors(&multi).unwrap_or_else(|e| panic!("audit {}: {}", label, e));
            assert_eq!(audit.total_expected_tensors, 1224, "{}", label);
            assert_eq!(audit.total_gguf_tensors, 1224, "{}", label);
            assert!(
                audit.unmapped_tensors.is_empty(),
                "{} unmapped: {:?}",
                label,
                audit.unmapped_tensors
            );
            // Isolated PLE shard must have ZERO GPU-registered spans!
            let ple_loc = multi.get_tensor("per_layer_token_embd.weight").unwrap();
            assert!(
                audit.per_shard_gpu_spans[ple_loc.shard_idx].is_empty(),
                "{} isolated PLE shard {} must have 0 GPU spans, got {:?}",
                label,
                ple_loc.shard_idx,
                audit.per_shard_gpu_spans[ple_loc.shard_idx]
            );
            assert!(
                audit.gpu_registered_span_bytes < audit.gpu_tensor_bytes + 64 * 1024 * 1024,
                "{} registered spans ({}) must closely match GPU tensor bytes ({})",
                label,
                audit.gpu_registered_span_bytes,
                audit.gpu_tensor_bytes
            );
        }
    }

    #[test]
    fn test_ple_hash_determinism_eos_reset_image_and_tree() {
        let spec = FlashNextSpec::default();
        // Reference direct formula from qwen4exp.cpp:1014-1039.
        let ref_hash = |c0: u64, c1: u64, c2: u64| -> [u32; 16] {
            let m = FLASH_NEXT_PLE_MULTIPLIERS;
            let m2 = c0.wrapping_mul(m[0]) ^ c1.wrapping_mul(m[1]);
            let m3 = m2 ^ c2.wrapping_mul(m[2]);
            let mut out = [0u32; 16];
            for g in 0..8 {
                out[g] = (m2 % FLASH_NEXT_PLE_HEAD_VOCAB_SIZES[g] as u64) as u32
                    + FLASH_NEXT_PLE_HEAD_OFFSETS[g];
            }
            for g in 0..8 {
                out[8 + g] = (m3 % FLASH_NEXT_PLE_HEAD_VOCAB_SIZES[8 + g] as u64) as u32
                    + FLASH_NEXT_PLE_HEAD_OFFSETS[8 + g];
            }
            out
        };

        // Dummy minimal PleTable using tiny buffer with small synthetic offsets for gather test,
        // plus real 16-prime offsets for pure hash test.
        let dummy = vec![0u8; 90];
        let mut table = PleTable {
            host_ptr: dummy.as_ptr(),
            byte_len: dummy.len(),
            dtype: GgmlType::IQ4_NL,
            head_dim: 160,
            n_rows: 320_001_536,
            row_bytes: 90,
            ngram_size: 3,
            heads_per_ngram: 8,
            n_heads: 16,
            eos_token_id: FLASH_NEXT_PLE_EOS_TOKEN_ID,
            image_token_id: FLASH_NEXT_PLE_IMAGE_TOKEN_ID,
            layer_multipliers: FLASH_NEXT_PLE_MULTIPLIERS.to_vec(),
            head_offsets: FLASH_NEXT_PLE_HEAD_OFFSETS.to_vec(),
            head_vocab_sizes: FLASH_NEXT_PLE_HEAD_VOCAB_SIZES.to_vec(),
            ple_in_ram: false,
            shard_idx: 0,
            shard_offset: 0,
        };

        let eos = FLASH_NEXT_PLE_EOS_TOKEN_ID as u64;
        let img = FLASH_NEXT_PLE_IMAGE_TOKEN_ID as u64;

        // 1. Sequence start (no predecessors -> both ctx[1], ctx[2] = EOS).
        let mut r = [0u32; 16];
        table.hash_token_rows(Some(42), &[], &mut r);
        assert_eq!(r, ref_hash(42, eos, eos));

        // 2. EOS resets window for subsequent tokens, NOT for the EOS token itself.
        let seq = [10u32, 20, FLASH_NEXT_PLE_EOS_TOKEN_ID, 30, 40];
        let mut seq_rows = vec![0u32; seq.len() * 16];
        table.hash_sequence_rows(&[], &seq, &mut seq_rows);
        assert_eq!(&seq_rows[0..16], &ref_hash(10, eos, eos));
        assert_eq!(&seq_rows[16..32], &ref_hash(20, 10, eos));
        // Token 2 is EOS itself: context [EOS, 20, 10] (EOS does NOT cut its own context).
        assert_eq!(&seq_rows[32..48], &ref_hash(eos, 20, 10));
        // Token 3 (30) follows EOS: ctx[1]=EOS cuts ctx[2]=EOS as well!
        assert_eq!(&seq_rows[48..64], &ref_hash(30, eos, eos));
        // Token 4 (40) has prev 30, then EOS -> [40, 30, EOS].
        assert_eq!(&seq_rows[64..80], &ref_hash(40, 30, eos));

        // 3. Chunked sequence with `prev_oldest_first` matches single-shot sequence bit-for-bit!
        let mut chunk1 = vec![0u32; 2 * 16];
        let mut chunk2 = vec![0u32; 3 * 16];
        table.hash_sequence_rows(&[], &seq[..2], &mut chunk1);
        table.hash_sequence_rows(&seq[..2], &seq[2..], &mut chunk2);
        assert_eq!(&chunk1[..], &seq_rows[..32]);
        assert_eq!(&chunk2[..], &seq_rows[32..]);

        // 4. Image token substitution when current_token is None.
        table.hash_token_rows(None, &[Some(77), Some(88)], &mut r);
        assert_eq!(r, ref_hash(img, 77, 88));
        // Fallback to EOS if ple_image_token_id == 0.
        table.image_token_id = 0;
        table.hash_token_rows(None, &[Some(77), Some(88)], &mut r);
        assert_eq!(r, ref_hash(eos, 77, 88));
        table.image_token_id = FLASH_NEXT_PLE_IMAGE_TOKEN_ID;

        // 5. Tree verification hashing (branching tree matches exact parent chain).
        // History: [100, 200]; Tree nodes: 0(tok=300, parent=-1), 1(tok=400, parent=0), 2(tok=500, parent=0)
        let mut tree_rows = vec![0u32; 3 * 16];
        table.hash_tree_rows(&[100, 200], &[300, 400, 500], &[-1, 0, 0], &mut tree_rows);
        assert_eq!(&tree_rows[0..16], &ref_hash(300, 200, 100));
        assert_eq!(&tree_rows[16..32], &ref_hash(400, 300, 200));
        assert_eq!(&tree_rows[32..48], &ref_hash(500, 300, 200));

        // Verify all produced indices lie within their bucket ranges.
        for h in 0..16 {
            let idx = tree_rows[h];
            assert!(idx >= spec.ple_head_offsets[h]);
            assert!(idx < spec.ple_head_offsets[h] + spec.ple_head_vocab_sizes[h]);
        }
    }

    #[test]
    fn test_ple_gather_pinned_and_local_real_iq4_nl_sanity() {
        // Synthetic small PLE table in IQ4_NL (16 heads * 3 rows = 48 rows, head_dim=160).
        let mut spec = FlashNextSpec::default();
        spec.ple_head_vocab_sizes = vec![3; 16];
        spec.ple_head_offsets = (0..16).map(|h| (h * 3) as u32).collect();
        let n_rows = 48usize;
        let row_bytes = GgmlType::IQ4_NL.row_bytes(160); // 5 * 18 = 90 bytes
        let mut raw = vec![0u8; n_rows * row_bytes];
        for r in 0..n_rows {
            // Encode each row with distinct d = 0.25 and nibble pattern based on r.
            for b in 0..5 {
                let blk = &mut raw[r * row_bytes + b * 18..r * row_bytes + (b + 1) * 18];
                blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes()); // 0.25
                let lo = ((r + b) & 0x0F) as u8;
                let hi = ((r + b + 3) & 0x0F) as u8;
                for j in 0..16 {
                    blk[2 + j] = lo | (hi << 4);
                }
            }
        }
        let table = PleTable::from_raw_slice(&raw, GgmlType::IQ4_NL, n_rows, &spec).unwrap();
        let mut pinned = PlePinnedBuffer::allocate(2, table.total_dim()).unwrap();
        let written = table
            .gather_sequence_into_pinned(&[], &[1234, 5678], &mut pinned)
            .unwrap();
        assert_eq!(written, 2 * 2560);

        let mut row_ids = vec![0u32; 2 * 16];
        table.hash_sequence_rows(&[], &[1234, 5678], &mut row_ids);
        let out = pinned.as_slice();
        for tok_i in 0..2 {
            for h in 0..16 {
                let r = row_ids[tok_i * 16 + h] as usize;
                let expected_0 = 0.25f32 * (KVALUES_IQ4NL[r & 0x0F] as f32);
                let expected_16 = 0.25f32 * (KVALUES_IQ4NL[(r + 3) & 0x0F] as f32);
                let base = tok_i * 2560 + h * 160;
                assert_eq!(out[base].to_bits(), expected_0.to_bits());
                assert_eq!(out[base + 16].to_bits(), expected_16.to_bits());
            }
        }

        // Also sanity-check gathering 1 token (16 rows = 1.44 KiB!) from a real local
        // 26.82 GiB NVMe-backed lazy PLE table without prefaulting when configured!
        if let Ok(real_env) = std::env::var("ABYSS_TEST_FLASH_NEXT_UD_IQ4_XS") {
            let real_path = Path::new(&real_env);
            if real_path.exists() {
                let multi = MultiGgufFile::open(real_path).unwrap();
                let real_spec = FlashNextSpec::from_multi_gguf(&multi).unwrap();
                let real_ple = PleTable::from_multi_gguf(&multi, &real_spec, false).unwrap();
                assert!(!real_ple.ple_in_ram);
                assert_eq!(real_ple.dtype, GgmlType::IQ4_NL);
                assert_eq!(real_ple.row_bytes, 90);
                let mut buf = PlePinnedBuffer::allocate(1, real_ple.total_dim()).unwrap();
                let n = real_ple
                    .gather_sequence_into_pinned(&[151644, 872], &[9707], &mut buf)
                    .unwrap();
                assert_eq!(n, 2560);
                let slice = &buf.as_slice()[..2560];
                assert!(slice.iter().all(|v| v.is_finite()));
                assert!(
                    slice.iter().any(|&v| v.abs() > 1e-6),
                    "real PLE gather returned all zeros"
                );
            }
        }
    }

    #[test]
    fn test_ple_gather_multiple_quant_types_q4_0_q8_0_q4_k_iq3_s() {
        for (dtype, head_dim) in [
            (GgmlType::Q4_0, 160usize),
            (GgmlType::Q8_0, 160usize),
            (GgmlType::Q4_K, 256usize),
            (GgmlType::IQ3_S, 256usize),
        ] {
            let mut spec = FlashNextSpec::default();
            spec.ple_head_dim = head_dim;
            spec.ple_head_vocab_sizes = vec![2; 16];
            spec.ple_head_offsets = (0..16).map(|h| (h * 2) as u32).collect();
            let n_rows = 32usize;
            let row_bytes = dtype.row_bytes(head_dim);
            let mut raw = vec![0u8; n_rows * row_bytes];
            for (i, b) in raw.iter_mut().enumerate() {
                *b = ((i * 37 + 13) & 0xFF) as u8;
            }
            // Write valid finite fp16 scales at the start of every block.
            let n_blocks = head_dim / dtype.block_elements();
            let blk_bytes = dtype.block_bytes();
            for r in 0..n_rows {
                for b in 0..n_blocks {
                    let off = r * row_bytes + b * blk_bytes;
                    raw[off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes()); // d = 0.25
                    if dtype == GgmlType::Q4_K {
                        raw[off + 2..off + 4].copy_from_slice(&0x2C00u16.to_le_bytes());
                    }
                }
            }
            let table = PleTable::from_raw_slice(&raw, dtype, n_rows, &spec).unwrap();
            let mut row_ids = vec![0u32; 16];
            table.hash_sequence_rows(&[], &[99], &mut row_ids);
            let mut gathered = vec![0.0f32; table.total_dim()];
            table.gather_rows_into(&row_ids, &mut gathered);
            // Verify bit-exact parity with direct dequantize_row_to_f32 per head.
            let mut ref_row = vec![0.0f32; head_dim];
            for h in 0..16 {
                let r = row_ids[h] as usize;
                dequantize_row_to_f32(
                    &raw[r * row_bytes..(r + 1) * row_bytes],
                    dtype,
                    head_dim,
                    1.0,
                    &mut ref_row,
                );
                for j in 0..head_dim {
                    assert_eq!(
                        gathered[h * head_dim + j].to_bits(),
                        ref_row[j].to_bits(),
                        "dtype={:?} head={} j={}",
                        dtype,
                        h,
                        j
                    );
                }
            }
        }
    }

    #[test]
    fn test_gpu_resident_multi_gguf_synthetic_registration_and_drop() {
        // Exercises real multi-shard mmap + hipHostRegister + hipHostGetDevicePointer +
        // drop-safe unregister-before-munmap on a tiny synthetic 2-shard GGUF.
        let dir = std::env::temp_dir().join(format!(
            "abyss_flash_residency_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("Mini-00001-of-00002.gguf");
        let p2 = dir.join("Mini-00002-of-00002.gguf");

        let mut b1 = GgufBuilder::new();
        b1.add_str("general.architecture", "qwen4exp");
        b1.add_u16("split.count", 2);
        b1.add_u16("split.no", 0);
        b1.add_i32("split.tensors.count", 3);
        std::fs::write(&p1, b1.build()).unwrap();

        let mut b2 = GgufBuilder::new();
        b2.add_u16("split.count", 2);
        b2.add_u16("split.no", 1);
        b2.add_i32("split.tensors.count", 3);
        b2.add_tensor("output_hc_norm.weight", &[256], GgmlType::F32, vec![0u8; 256 * 4]);
        // 512 KiB excluded PLE gap
        b2.add_tensor(
            "per_layer_token_embd.weight",
            &[32, 32768],
            GgmlType::IQ4_NL,
            vec![0u8; 32768 * 18],
        );
        b2.add_tensor("blk.0.ffn_gate_exps.weight", &[256, 2], GgmlType::Q4_K, vec![0u8; 2 * 144]);
        std::fs::write(&p2, b2.build()).unwrap();

        #[cfg(abyss_rocm)]
        {
            let mut dev_count = 0i32;
            if unsafe { hipGetDeviceCount(&mut dev_count) == 0 && dev_count > 0 } {
                let resident = GpuResidentMultiGguf::open_and_register(
                    &p1,
                    include_flash_next_gpu_tensor,
                )
                .unwrap();
                assert!(resident.shard_spans(0).is_empty());
                assert_eq!(resident.shard_spans(1).len(), 2);
                let t_norm = resident
                    .resolve_tensor("output_hc_norm.weight", &[256], Some(GgmlType::F32))
                    .unwrap();
                assert!(!t_norm.dev_ptr.is_null());
                let t_moe = resident
                    .resolve_tensor("blk.0.ffn_gate_exps.weight", &[256, 2], None)
                    .unwrap();
                assert!(!t_moe.dev_ptr.is_null());
                assert_eq!(t_moe.dtype, GgmlType::Q4_K);
                // PLE tensor must NOT be GPU-registered!
                assert!(resident
                    .resolve_tensor("per_layer_token_embd.weight", &[32, 32768], None)
                    .is_err());
                drop(resident);
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
