//! Zero-copy UMA residency (`mmap` + 32 MiB `hipHostRegister` chunks) and flat
//! pre-resolved GPU device pointer tables for Qwen3.8-27B and DFlash2.
//!
//! ZERO `format!()`, ZERO `HashMap`, and ZERO `Mutex` in the hot loop: every
//! tensor device pointer is resolved and validated ONCE at model load time.

#![allow(dead_code)]

use crate::gguf::{BackingStore, GgufFile};
use crate::quant::{dequantize_row_to_f32, fp16_to_f32, GgmlType};
use std::ffi::c_void;
use std::path::Path;

#[cfg(abyss_rocm)]
use crate::qwen38_engine::ffi::{
    hipDeviceSynchronize, hipHostGetDevicePointer, hipHostRegister, hipHostUnregister,
    HIP_HOST_REGISTER_MAPPED, HIP_HOST_REGISTER_READ_ONLY,
};

pub const PAGE_SIZE: usize = 4096;
pub const REGISTER_CHUNK_BYTES: usize = 32 * 1024 * 1024;
const MIN_MEM_AVAILABLE_HEADROOM_BYTES: usize = 8 * 1024 * 1024 * 1024;

// Qwen3.8-27B architectural constants
pub const TARGET_N_LAYERS: usize = 64;
pub const TARGET_N_EMBD: usize = 5120;
pub const TARGET_N_FF: usize = 17408;
pub const TARGET_N_VOCAB: usize = 248320;
pub const TARGET_FULL_ATTN_INTERVAL: usize = 4;
pub const TARGET_N_FULL_ATTN_LAYERS: usize = 16;
pub const TARGET_N_DELTANET_LAYERS: usize = 48;

pub const TARGET_ATTN_N_HEAD: usize = 24;
pub const TARGET_ATTN_N_HEAD_KV: usize = 4;
pub const TARGET_ATTN_HEAD_DIM: usize = 256;
pub const TARGET_ATTN_Q_DIM: usize = TARGET_ATTN_N_HEAD * TARGET_ATTN_HEAD_DIM; // 6144
pub const TARGET_ATTN_Q_FULL_DIM: usize = TARGET_ATTN_Q_DIM * 2; // 12288
pub const TARGET_ATTN_KV_DIM: usize = TARGET_ATTN_N_HEAD_KV * TARGET_ATTN_HEAD_DIM; // 1024
pub const TARGET_ATTN_N_ROT: usize = 64;
pub const TARGET_ATTN_SECTIONS: [i32; 4] = [11, 11, 10, 0];

pub const TARGET_SSM_CONV_DIM: usize = 10240;
pub const TARGET_SSM_D_CONV: usize = 4;
pub const TARGET_SSM_HIST_STEPS: usize = 3;
pub const TARGET_SSM_K_HEADS: usize = 16;
pub const TARGET_SSM_V_HEADS: usize = 48;
pub const TARGET_SSM_D_STATE: usize = 128;
pub const TARGET_SSM_Z_DIM: usize = TARGET_SSM_V_HEADS * TARGET_SSM_D_STATE; // 6144

// DFlash2 architectural constants
pub const DRAFT_N_LAYERS: usize = 5;
pub const DRAFT_N_EMBD: usize = 5120;
pub const DRAFT_N_FF: usize = 17408;
pub const DRAFT_N_HEAD: usize = 32;
pub const DRAFT_N_HEAD_KV: usize = 8;
pub const DRAFT_HEAD_DIM: usize = 128;
pub const DRAFT_Q_DIM: usize = DRAFT_N_HEAD * DRAFT_HEAD_DIM; // 4096
pub const DRAFT_KV_DIM: usize = DRAFT_N_HEAD_KV * DRAFT_HEAD_DIM; // 1024
pub const DRAFT_CONV_PROJ_DIM: usize = 1280;
pub const DRAFT_BLOCK_SIZE: usize = 8;
pub const DRAFT_SWA_WINDOW: usize = 2048;
pub const DRAFT_SELECTOR_RANK: usize = 256;
pub const DRAFT_SELECTOR_TOP_K: usize = 16;
pub const DRAFT_FC_IN_DIM: usize = 25600;
pub const DEFAULT_EXTRACT_LAYERS: [usize; 5] = [6, 20, 34, 48, 62];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedSpan {
    pub file_start: usize,
    pub file_end: usize,
    pub host_start: usize,
    pub dev_start: usize,
}

/// Drops BEFORE `GgufFile` in `GpuResidentGguf`, guaranteeing:
/// `hipDeviceSynchronize()` -> reverse-order `hipHostUnregister()` -> `munmap()`.
struct HostRegistrationGuard {
    registered_chunks: Vec<usize>,
    spans: Vec<MappedSpan>,
    read_only_used: bool,
    total_registered_bytes: usize,
}

impl Drop for HostRegistrationGuard {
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

pub struct GpuResidentGguf {
    // Field order is load-bearing for Drop safety:
    // 1. `registration` unregisters every HIP host chunk after `hipDeviceSynchronize()`.
    // 2. `gguf` subsequently calls `munmap()` on the underlying file mapping.
    registration: HostRegistrationGuard,
    pub gguf: GgufFile,
}

unsafe impl Send for GpuResidentGguf {}

impl GpuResidentGguf {
    pub fn open_and_register<P: AsRef<Path>, F>(path: P, include_tensor: F) -> Result<Self, String>
    where
        F: Fn(&str) -> bool,
    {
        let gguf = GgufFile::open(path)?;
        Self::from_gguf_and_register(gguf, include_tensor)
    }

    pub fn from_gguf_and_register<F>(gguf: GgufFile, include_tensor: F) -> Result<Self, String>
    where
        F: Fn(&str) -> bool,
    {
        let BackingStore::Mmap { ptr, len, .. } = &gguf.store else {
            return Err("GpuResidentGguf requires a file-backed mmap GGUF".to_string());
        };
        let host_base = *ptr as usize;
        let file_len = *len;
        let mapped_vma_end = align_up(file_len, PAGE_SIZE);

        let raw_spans = compute_page_aligned_spans(&gguf, mapped_vma_end, &include_tensor);
        if raw_spans.is_empty() {
            return Err("No tensors matched GPU residency filter".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            let mut registration = HostRegistrationGuard {
                registered_chunks: Vec::new(),
                spans: Vec::with_capacity(raw_spans.len()),
                read_only_used: false,
                total_registered_bytes: 0,
            };

            let mut try_read_only = true;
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
                        unsafe { hipHostRegister(host_addr, chunk_len, HIP_HOST_REGISTER_MAPPED) }
                    };

                    if status != 0 && try_read_only {
                        // Fall back cleanly if ROCm rejects ReadOnly on this mapping.
                        try_read_only = false;
                        status = unsafe {
                            hipHostRegister(host_addr, chunk_len, HIP_HOST_REGISTER_MAPPED)
                        };
                    }

                    if status != 0 {
                        return Err(format!(
                            "hipHostRegister failed at offset {} (len {}): HIP error {}",
                            off, chunk_len, status
                        ));
                    }

                    registration.registered_chunks.push(host_addr as usize);
                    registration.total_registered_bytes += chunk_len;

                    let mut dev_alias: *mut c_void = std::ptr::null_mut();
                    let ptr_status =
                        unsafe { hipHostGetDevicePointer(&mut dev_alias, host_addr, 0) };
                    if ptr_status != 0 || dev_alias.is_null() {
                        return Err(format!(
                            "hipHostGetDevicePointer failed at offset {}: HIP error {}",
                            off, ptr_status
                        ));
                    }

                    let alias_addr = dev_alias as usize;
                    if off == span_floor {
                        span_dev_base = alias_addr;
                    } else {
                        let expected = span_dev_base + (off - span_floor);
                        if alias_addr != expected {
                            return Err(format!(
                                "Non-affine HIP device alias at offset {}: got 0x{:x}, expected 0x{:x}",
                                off, alias_addr, expected
                            ));
                        }
                    }

                    off += chunk_len;
                }

                registration.spans.push(MappedSpan {
                    file_start: span_floor,
                    file_end: span_ceiling.min(file_len),
                    host_start: host_base + span_floor,
                    dev_start: span_dev_base,
                });
            }
            registration.read_only_used = try_read_only;
            Ok(Self { registration, gguf })
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (host_base, raw_spans);
            Err("ROCm support not compiled in".to_string())
        }
    }

    pub fn spans(&self) -> &[MappedSpan] {
        &self.registration.spans
    }

    pub fn total_registered_bytes(&self) -> usize {
        self.registration.total_registered_bytes
    }

    pub fn read_only_used(&self) -> bool {
        self.registration.read_only_used
    }

    pub fn resolve_tensor_ptr(
        &self,
        name: &str,
        expected_dtype: GgmlType,
        expected_elems: Option<usize>,
    ) -> Result<*const c_void, String> {
        let info = self
            .gguf
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{}' in GGUF", name))?;
        if info.dtype != expected_dtype {
            return Err(format!(
                "Tensor '{}' dtype mismatch: expected {:?}, got {:?}",
                name, expected_dtype, info.dtype
            ));
        }
        if let Some(elems) = expected_elems {
            let actual = info.num_elements();
            if actual != elems {
                return Err(format!(
                    "Tensor '{}' element count mismatch: expected {}, got {} (dims {:?})",
                    name, elems, actual, info.dims
                ));
            }
        }
        let file_start = self.gguf.data_offset + info.offset;
        let file_end = file_start + info.byte_len;
        for span in &self.registration.spans {
            if file_start >= span.file_start && file_end <= span.file_end {
                let dev_addr = span.dev_start + (file_start - span.file_start);
                return Ok(dev_addr as *const c_void);
            }
        }
        Err(format!(
            "Tensor '{}' [{}..{}) is not covered by any GPU-registered span",
            name, file_start, file_end
        ))
    }

    #[inline]
    pub fn resolve_f32_ptr(
        &self,
        name: &str,
        expected_elems: usize,
    ) -> Result<*const f32, String> {
        let ptr = self.resolve_tensor_ptr(name, GgmlType::F32, Some(expected_elems))?;
        Ok(ptr as *const f32)
    }

    #[inline]
    pub fn resolve_q8_0_ptr(
        &self,
        name: &str,
        expected_k: usize,
        expected_n: usize,
    ) -> Result<*const c_void, String> {
        let info = self
            .gguf
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{}' in GGUF", name))?;
        if info.dims.len() < 2 || info.dims[0] != expected_k || info.dims[1] != expected_n {
            return Err(format!(
                "Tensor '{}' shape mismatch: expected [{}, {}], got {:?}",
                name, expected_k, expected_n, info.dims
            ));
        }
        self.resolve_tensor_ptr(name, GgmlType::Q8_0, Some(expected_k * expected_n))
    }
}

/// Computes merged, page-aligned `[floor_4k, ceil_4k)` file intervals for all tensors
/// matching `include_tensor`. Keeps large gaps (such as the 1.35 GB `token_embd.weight`)
/// split into separate spans so skipped tensors are never pinned to GPU page tables.
pub fn compute_page_aligned_spans<F>(
    gguf: &GgufFile,
    mapped_vma_end: usize,
    include_tensor: &F,
) -> Vec<(usize, usize)>
where
    F: Fn(&str) -> bool,
{
    let mut raw: Vec<(usize, usize)> = Vec::with_capacity(gguf.tensors.len());
    for (name, info) in &gguf.tensors {
        if !include_tensor(name) || info.byte_len == 0 {
            continue;
        }
        let start = gguf.data_offset + info.offset;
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

#[cfg(abyss_rocm)]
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
                            "OOM safety guard tripped during hipHostRegister: MemAvailable={} MiB < {} MiB headroom",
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

/// Returns true for tensors in `Qwen3.8-27B-Q8_0.gguf` that should be pinned to GPU.
/// Skips `token_embd.weight` (CPU lookup) and `blk.64.*` (unused MTP layer).
#[inline]
pub fn include_target_tensor(name: &str) -> bool {
    if name == "token_embd.weight" || name.starts_with("blk.64.") {
        return false;
    }
    true
}

/// Returns true for tensors in `Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf` that should be pinned to GPU.
#[inline]
pub fn include_draft_tensor(name: &str) -> bool {
    name != "token_embd.weight"
}

#[derive(Debug, Clone, Copy)]
pub struct TargetSpec {
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layers: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub rope_sections: [i32; 4],
    pub extract_layers: [usize; 5],
}

impl Default for TargetSpec {
    fn default() -> Self {
        Self {
            n_vocab: TARGET_N_VOCAB,
            n_embd: TARGET_N_EMBD,
            n_ff: TARGET_N_FF,
            n_layers: TARGET_N_LAYERS,
            rms_eps: 1e-6,
            rope_freq_base: 1e7,
            rope_sections: TARGET_ATTN_SECTIONS,
            extract_layers: DEFAULT_EXTRACT_LAYERS,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DeltaNetLayerPtrs {
    pub deltanet_idx: usize,
    pub attn_qkv: *const c_void,
    pub attn_gate: *const c_void,
    pub ssm_alpha: *const c_void,
    pub ssm_beta: *const c_void,
    pub ssm_conv1d: *const f32,
    pub ssm_dt_bias: *const f32,
    pub ssm_a: *const f32,
    pub ssm_norm: *const f32,
    pub ssm_out: *const c_void,
}

#[derive(Debug, Clone, Copy)]
pub struct FullAttnLayerPtrs {
    pub attn_idx: usize,
    pub attn_q: *const c_void,
    pub attn_k: *const c_void,
    pub attn_v: *const c_void,
    pub attn_q_norm: *const f32,
    pub attn_k_norm: *const f32,
    pub attn_output: *const c_void,
}

#[derive(Debug, Clone, Copy)]
pub enum TargetLayerKind {
    DeltaNet(DeltaNetLayerPtrs),
    FullAttn(FullAttnLayerPtrs),
}

#[derive(Debug, Clone, Copy)]
pub struct TargetLayerPtrs {
    pub layer_idx: usize,
    /// `Some(slot)` (`0..5`) if this layer is a DFlash2 feature capture layer (captured at layer entry).
    pub extract_slot: Option<usize>,
    pub attn_norm: *const f32,
    pub post_attn_norm: *const f32,
    pub ffn_gate: *const c_void,
    pub ffn_up: *const c_void,
    pub ffn_down: *const c_void,
    pub kind: TargetLayerKind,
}

pub struct TargetWeights {
    pub layers: Box<[TargetLayerPtrs; TARGET_N_LAYERS]>,
    pub output_norm: *const f32,
    pub output_weight: *const c_void,
    pub token_embd_host: *const u8,
    pub token_embd_bytes: usize,
    pub token_embd_row_bytes: usize,
    pub token_embd_dtype: GgmlType,
    pub spec: TargetSpec,
    // Owns the GPU host registration and backing mmap; drops cleanly in reverse order.
    pub resident: GpuResidentGguf,
}

unsafe impl Send for TargetWeights {}

impl TargetWeights {
    pub fn load<P: AsRef<Path>>(path: P, extract_layers: [usize; 5]) -> Result<Self, String> {
        let resident = GpuResidentGguf::open_and_register(path, include_target_tensor)?;
        Self::from_resident(resident, extract_layers)
    }

    pub fn from_resident(
        resident: GpuResidentGguf,
        extract_layers: [usize; 5],
    ) -> Result<Self, String> {
        let gguf = &resident.gguf;
        let rms_eps = gguf
            .metadata
            .get("qwen35.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-6);
        let rope_freq_base = gguf
            .metadata
            .get("qwen35.rope.freq_base")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e7);
        let rope_sections = gguf
            .metadata
            .get("qwen35.rope.dimension_sections")
            .and_then(|v| v.as_i32_vec())
            .filter(|v| v.len() == 4)
            .map(|v| [v[0], v[1], v[2], v[3]])
            .unwrap_or(TARGET_ATTN_SECTIONS);

        let (embd_info, embd_bytes) = gguf.tensor_bytes("token_embd.weight")?;
        if embd_info.dims.len() < 2
            || embd_info.dims[0] != TARGET_N_EMBD
            || embd_info.dims[1] != TARGET_N_VOCAB
        {
            return Err(format!(
                "Unexpected token_embd.weight dims: {:?}",
                embd_info.dims
            ));
        }
        let token_embd_host = embd_bytes.as_ptr();
        let token_embd_bytes = embd_bytes.len();
        let token_embd_dtype = embd_info.dtype;
        let token_embd_row_bytes = token_embd_dtype.row_bytes(TARGET_N_EMBD);

        let output_norm = resident.resolve_f32_ptr("output_norm.weight", TARGET_N_EMBD)?;
        let output_weight =
            resident.resolve_q8_0_ptr("output.weight", TARGET_N_EMBD, TARGET_N_VOCAB)?;

        let mut layers_vec = Vec::with_capacity(TARGET_N_LAYERS);
        let mut deltanet_idx = 0usize;
        let mut attn_idx = 0usize;

        for il in 0..TARGET_N_LAYERS {
            let extract_slot = extract_layers.iter().position(|&l| l == il);
            let attn_norm =
                resident.resolve_f32_ptr(&format!("blk.{il}.attn_norm.weight"), TARGET_N_EMBD)?;
            let post_attn_norm = resident.resolve_f32_ptr(
                &format!("blk.{il}.post_attention_norm.weight"),
                TARGET_N_EMBD,
            )?;
            let ffn_gate = resident.resolve_q8_0_ptr(
                &format!("blk.{il}.ffn_gate.weight"),
                TARGET_N_EMBD,
                TARGET_N_FF,
            )?;
            let ffn_up = resident.resolve_q8_0_ptr(
                &format!("blk.{il}.ffn_up.weight"),
                TARGET_N_EMBD,
                TARGET_N_FF,
            )?;
            let ffn_down = resident.resolve_q8_0_ptr(
                &format!("blk.{il}.ffn_down.weight"),
                TARGET_N_FF,
                TARGET_N_EMBD,
            )?;

            let is_full_attn = (il + 1) % TARGET_FULL_ATTN_INTERVAL == 0;
            let kind = if is_full_attn {
                let ptrs = FullAttnLayerPtrs {
                    attn_idx,
                    attn_q: resident.resolve_q8_0_ptr(
                        &format!("blk.{il}.attn_q.weight"),
                        TARGET_N_EMBD,
                        TARGET_ATTN_Q_FULL_DIM,
                    )?,
                    attn_k: resident.resolve_q8_0_ptr(
                        &format!("blk.{il}.attn_k.weight"),
                        TARGET_N_EMBD,
                        TARGET_ATTN_KV_DIM,
                    )?,
                    attn_v: resident.resolve_q8_0_ptr(
                        &format!("blk.{il}.attn_v.weight"),
                        TARGET_N_EMBD,
                        TARGET_ATTN_KV_DIM,
                    )?,
                    attn_q_norm: resident.resolve_f32_ptr(
                        &format!("blk.{il}.attn_q_norm.weight"),
                        TARGET_ATTN_HEAD_DIM,
                    )?,
                    attn_k_norm: resident.resolve_f32_ptr(
                        &format!("blk.{il}.attn_k_norm.weight"),
                        TARGET_ATTN_HEAD_DIM,
                    )?,
                    attn_output: resident.resolve_q8_0_ptr(
                        &format!("blk.{il}.attn_output.weight"),
                        TARGET_ATTN_Q_DIM,
                        TARGET_N_EMBD,
                    )?,
                };
                attn_idx += 1;
                TargetLayerKind::FullAttn(ptrs)
            } else {
                let ptrs = DeltaNetLayerPtrs {
                    deltanet_idx,
                    attn_qkv: resident.resolve_q8_0_ptr(
                        &format!("blk.{il}.attn_qkv.weight"),
                        TARGET_N_EMBD,
                        TARGET_SSM_CONV_DIM,
                    )?,
                    attn_gate: resident.resolve_q8_0_ptr(
                        &format!("blk.{il}.attn_gate.weight"),
                        TARGET_N_EMBD,
                        TARGET_SSM_Z_DIM,
                    )?,
                    ssm_alpha: resident.resolve_q8_0_ptr(
                        &format!("blk.{il}.ssm_alpha.weight"),
                        TARGET_N_EMBD,
                        TARGET_SSM_V_HEADS,
                    )?,
                    ssm_beta: resident.resolve_q8_0_ptr(
                        &format!("blk.{il}.ssm_beta.weight"),
                        TARGET_N_EMBD,
                        TARGET_SSM_V_HEADS,
                    )?,
                    ssm_conv1d: resident.resolve_f32_ptr(
                        &format!("blk.{il}.ssm_conv1d.weight"),
                        TARGET_SSM_D_CONV * TARGET_SSM_CONV_DIM,
                    )?,
                    ssm_dt_bias: resident.resolve_f32_ptr(
                        &format!("blk.{il}.ssm_dt.bias"),
                        TARGET_SSM_V_HEADS,
                    )?,
                    ssm_a: resident
                        .resolve_f32_ptr(&format!("blk.{il}.ssm_a"), TARGET_SSM_V_HEADS)?,
                    ssm_norm: resident.resolve_f32_ptr(
                        &format!("blk.{il}.ssm_norm.weight"),
                        TARGET_SSM_D_STATE,
                    )?,
                    ssm_out: resident.resolve_q8_0_ptr(
                        &format!("blk.{il}.ssm_out.weight"),
                        TARGET_SSM_Z_DIM,
                        TARGET_N_EMBD,
                    )?,
                };
                deltanet_idx += 1;
                TargetLayerKind::DeltaNet(ptrs)
            };

            layers_vec.push(TargetLayerPtrs {
                layer_idx: il,
                extract_slot,
                attn_norm,
                post_attn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                kind,
            });
        }

        assert_eq!(deltanet_idx, TARGET_N_DELTANET_LAYERS);
        assert_eq!(attn_idx, TARGET_N_FULL_ATTN_LAYERS);
        let layers: Box<[TargetLayerPtrs; TARGET_N_LAYERS]> = layers_vec
            .into_boxed_slice()
            .try_into()
            .map_err(|_| "Unexpected target layer count".to_string())?;

        Ok(Self {
            layers,
            output_norm,
            output_weight,
            token_embd_host,
            token_embd_bytes,
            token_embd_row_bytes,
            token_embd_dtype,
            spec: TargetSpec {
                n_vocab: TARGET_N_VOCAB,
                n_embd: TARGET_N_EMBD,
                n_ff: TARGET_N_FF,
                n_layers: TARGET_N_LAYERS,
                rms_eps,
                rope_freq_base,
                rope_sections,
                extract_layers,
            },
            resident,
        })
    }

    /// Fast CPU lookup + dequantization of `token_embd.weight` from the mmap'd GGUF file.
    /// Zero allocations; writes directly into `dst[..tokens.len() * TARGET_N_EMBD]`.
    pub fn embed_tokens_into(&self, tokens: &[u32], dst: &mut [f32]) {
        debug_assert!(dst.len() >= tokens.len() * TARGET_N_EMBD);
        let raw_table =
            unsafe { std::slice::from_raw_parts(self.token_embd_host, self.token_embd_bytes) };
        let row_bytes = self.token_embd_row_bytes;
        let max_id = self.spec.n_vocab - 1;

        if self.token_embd_dtype == GgmlType::Q8_0 {
            const N_BLOCKS: usize = TARGET_N_EMBD / 32;
            for (t, &tok) in tokens.iter().enumerate() {
                let id = (tok as usize).min(max_id);
                let row = &raw_table[id * row_bytes..(id + 1) * row_bytes];
                let out_row = &mut dst[t * TARGET_N_EMBD..(t + 1) * TARGET_N_EMBD];
                dequantize_q8_0_row_fast::<N_BLOCKS>(row, out_row);
            }
        } else {
            for (t, &tok) in tokens.iter().enumerate() {
                let id = (tok as usize).min(max_id);
                let row = &raw_table[id * row_bytes..(id + 1) * row_bytes];
                let out_row = &mut dst[t * TARGET_N_EMBD..(t + 1) * TARGET_N_EMBD];
                dequantize_row_to_f32(row, self.token_embd_dtype, TARGET_N_EMBD, 1.0, out_row);
            }
        }
    }
}

#[inline]
pub fn dequantize_q8_0_row_fast<const N_BLOCKS: usize>(raw_row: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(raw_row.len(), N_BLOCKS * 34);
    debug_assert_eq!(dst.len(), N_BLOCKS * 32);
    for b in 0..N_BLOCKS {
        let blk = &raw_row[b * 34..(b + 1) * 34];
        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..32 {
            out[j] = (qs[j] as i8 as f32) * d;
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DraftSpec {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub swa_window: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub target_layers: [usize; 5],
}

impl Default for DraftSpec {
    fn default() -> Self {
        Self {
            n_layers: DRAFT_N_LAYERS,
            n_embd: DRAFT_N_EMBD,
            n_ff: DRAFT_N_FF,
            n_head: DRAFT_N_HEAD,
            n_head_kv: DRAFT_N_HEAD_KV,
            head_dim: DRAFT_HEAD_DIM,
            block_size: DRAFT_BLOCK_SIZE,
            swa_window: DRAFT_SWA_WINDOW,
            selector_rank: DRAFT_SELECTOR_RANK,
            selector_top_k: DRAFT_SELECTOR_TOP_K,
            rms_eps: 1e-6,
            rope_freq_base: 1e7,
            target_layers: DEFAULT_EXTRACT_LAYERS,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DraftLayerPtrs {
    pub layer_idx: usize,
    pub attn_norm: *const f32,
    pub attn_conv_proj: *const c_void,
    pub attn_conv_base: *const f32,
    pub attn_q: *const c_void,
    pub attn_k: *const c_void,
    pub attn_v: *const c_void,
    pub attn_q_norm: *const f32,
    pub attn_k_norm: *const f32,
    pub attn_output: *const c_void,
    pub ffn_norm: *const f32,
    pub ffn_conv_proj: *const c_void,
    pub ffn_conv_base: *const f32,
    pub ffn_gate: *const c_void,
    pub ffn_up: *const c_void,
    pub ffn_down: *const c_void,
}

pub struct DraftWeights {
    pub layers: Box<[DraftLayerPtrs; DRAFT_N_LAYERS]>,
    pub fc: *const c_void,
    pub enc_output_norm: *const f32,
    pub output_norm: *const f32,
    pub selector_hidden: *const c_void,
    pub selector_predecessor: *const c_void,
    pub selector_successor: *const c_void,
    pub spec: DraftSpec,
    // Owns GPU host registration and backing mmap; drops cleanly in reverse order.
    pub resident: GpuResidentGguf,
}

unsafe impl Send for DraftWeights {}

impl DraftWeights {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let resident = GpuResidentGguf::open_and_register(path, include_draft_tensor)?;
        Self::from_resident(resident)
    }

    pub fn from_resident(resident: GpuResidentGguf) -> Result<Self, String> {
        let gguf = &resident.gguf;
        let rms_eps = gguf
            .metadata
            .get("dflash.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-6);
        let rope_freq_base = gguf
            .metadata
            .get("dflash.rope.freq_base")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e7);
        let swa_window = gguf
            .metadata
            .get("dflash.attention.sliding_window")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize)
            .unwrap_or(DRAFT_SWA_WINDOW);
        let target_layers = gguf
            .metadata
            .get("dflash.target_layers")
            .and_then(|v| v.as_i32_vec())
            .filter(|v| v.len() == 5)
            .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize, v[4] as usize])
            .unwrap_or(DEFAULT_EXTRACT_LAYERS);

        let fc = resident.resolve_q8_0_ptr("fc.weight", DRAFT_FC_IN_DIM, DRAFT_N_EMBD)?;
        let enc_output_norm = resident.resolve_f32_ptr("enc.output_norm.weight", DRAFT_N_EMBD)?;
        let output_norm = resident.resolve_f32_ptr("output_norm.weight", DRAFT_N_EMBD)?;
        let selector_hidden = resident.resolve_q8_0_ptr(
            "selector_hidden.weight",
            DRAFT_N_EMBD,
            DRAFT_SELECTOR_RANK,
        )?;
        let selector_predecessor = resident.resolve_q8_0_ptr(
            "selector_predecessor.weight",
            DRAFT_SELECTOR_RANK,
            TARGET_N_VOCAB,
        )?;
        let selector_successor = resident.resolve_q8_0_ptr(
            "selector_successor.weight",
            DRAFT_SELECTOR_RANK,
            TARGET_N_VOCAB,
        )?;

        let mut layers_vec = Vec::with_capacity(DRAFT_N_LAYERS);
        for il in 0..DRAFT_N_LAYERS {
            layers_vec.push(DraftLayerPtrs {
                layer_idx: il,
                attn_norm: resident
                    .resolve_f32_ptr(&format!("blk.{il}.attn_norm.weight"), DRAFT_N_EMBD)?,
                attn_conv_proj: resident.resolve_q8_0_ptr(
                    &format!("blk.{il}.attn_conv_proj.weight"),
                    DRAFT_N_EMBD,
                    DRAFT_CONV_PROJ_DIM,
                )?,
                attn_conv_base: resident
                    .resolve_f32_ptr(&format!("blk.{il}.attn_conv_base"), DRAFT_N_EMBD * 4)?,
                attn_q: resident.resolve_q8_0_ptr(
                    &format!("blk.{il}.attn_q.weight"),
                    DRAFT_N_EMBD,
                    DRAFT_Q_DIM,
                )?,
                attn_k: resident.resolve_q8_0_ptr(
                    &format!("blk.{il}.attn_k.weight"),
                    DRAFT_N_EMBD,
                    DRAFT_KV_DIM,
                )?,
                attn_v: resident.resolve_q8_0_ptr(
                    &format!("blk.{il}.attn_v.weight"),
                    DRAFT_N_EMBD,
                    DRAFT_KV_DIM,
                )?,
                attn_q_norm: resident
                    .resolve_f32_ptr(&format!("blk.{il}.attn_q_norm.weight"), DRAFT_HEAD_DIM)?,
                attn_k_norm: resident
                    .resolve_f32_ptr(&format!("blk.{il}.attn_k_norm.weight"), DRAFT_HEAD_DIM)?,
                attn_output: resident.resolve_q8_0_ptr(
                    &format!("blk.{il}.attn_output.weight"),
                    DRAFT_Q_DIM,
                    DRAFT_N_EMBD,
                )?,
                ffn_norm: resident
                    .resolve_f32_ptr(&format!("blk.{il}.ffn_norm.weight"), DRAFT_N_EMBD)?,
                ffn_conv_proj: resident.resolve_q8_0_ptr(
                    &format!("blk.{il}.ffn_conv_proj.weight"),
                    DRAFT_N_EMBD,
                    DRAFT_CONV_PROJ_DIM,
                )?,
                ffn_conv_base: resident
                    .resolve_f32_ptr(&format!("blk.{il}.ffn_conv_base"), DRAFT_N_EMBD * 4)?,
                ffn_gate: resident.resolve_q8_0_ptr(
                    &format!("blk.{il}.ffn_gate.weight"),
                    DRAFT_N_EMBD,
                    DRAFT_N_FF,
                )?,
                ffn_up: resident.resolve_q8_0_ptr(
                    &format!("blk.{il}.ffn_up.weight"),
                    DRAFT_N_EMBD,
                    DRAFT_N_FF,
                )?,
                ffn_down: resident.resolve_q8_0_ptr(
                    &format!("blk.{il}.ffn_down.weight"),
                    DRAFT_N_FF,
                    DRAFT_N_EMBD,
                )?,
            });
        }

        let layers: Box<[DraftLayerPtrs; DRAFT_N_LAYERS]> = layers_vec
            .into_boxed_slice()
            .try_into()
            .map_err(|_| "Unexpected draft layer count".to_string())?;

        Ok(Self {
            layers,
            fc,
            enc_output_norm,
            output_norm,
            selector_hidden,
            selector_predecessor,
            selector_successor,
            spec: DraftSpec {
                n_layers: DRAFT_N_LAYERS,
                n_embd: DRAFT_N_EMBD,
                n_ff: DRAFT_N_FF,
                n_head: DRAFT_N_HEAD,
                n_head_kv: DRAFT_N_HEAD_KV,
                head_dim: DRAFT_HEAD_DIM,
                block_size: DRAFT_BLOCK_SIZE,
                swa_window,
                selector_rank: DRAFT_SELECTOR_RANK,
                selector_top_k: DRAFT_SELECTOR_TOP_K,
                rms_eps,
                rope_freq_base,
                target_layers,
            },
            resident,
        })
    }
}

/// Checks GGUF header metadata to determine whether the pair is a Qwen3.8-27B Q8_0 model
/// (with optional DFlash2 Q8_0 drafter) eligible for the clean-slate GPU engine.
pub fn is_qwen38_q8_eligible(target: &GgufFile, draft: Option<&GgufFile>) -> bool {
    let block_count = target
        .metadata
        .get("qwen35.block_count")
        .and_then(|v| v.as_u32())
        .unwrap_or(0) as usize;
    let n_embd = target
        .metadata
        .get("qwen35.embedding_length")
        .and_then(|v| v.as_u32())
        .unwrap_or(0) as usize;
    let n_ff = target
        .metadata
        .get("qwen35.feed_forward_length")
        .and_then(|v| v.as_u32())
        .unwrap_or(0) as usize;
    let n_head = target
        .metadata
        .get("qwen35.attention.head_count")
        .and_then(|v| v.as_u32())
        .unwrap_or(0) as usize;
    let n_head_kv = target
        .metadata
        .get("qwen35.attention.head_count_kv")
        .and_then(|v| v.as_u32())
        .unwrap_or(0) as usize;
    let head_dim = target
        .metadata
        .get("qwen35.attention.key_length")
        .and_then(|v| v.as_u32())
        .unwrap_or(0) as usize;
    let full_interval = target
        .metadata
        .get("qwen35.full_attention_interval")
        .and_then(|v| v.as_u32())
        .unwrap_or(0) as usize;

    let target_ok = block_count >= TARGET_N_LAYERS
        && n_embd == TARGET_N_EMBD
        && n_ff == TARGET_N_FF
        && n_head == TARGET_ATTN_N_HEAD
        && n_head_kv == TARGET_ATTN_N_HEAD_KV
        && head_dim == TARGET_ATTN_HEAD_DIM
        && full_interval == TARGET_FULL_ATTN_INTERVAL
        && target
            .tensors
            .get("output.weight")
            .map(|t| t.dtype == GgmlType::Q8_0)
            .unwrap_or(false)
        && target
            .tensors
            .get("blk.0.ffn_gate.weight")
            .map(|t| t.dtype == GgmlType::Q8_0)
            .unwrap_or(false);

    if !target_ok {
        return false;
    }

    if let Some(dft) = draft {
        let d_blocks = dft
            .metadata
            .get("dflash.block_count")
            .and_then(|v| v.as_u32())
            .unwrap_or(0) as usize;
        let d_embd = dft
            .metadata
            .get("dflash.embedding_length")
            .and_then(|v| v.as_u32())
            .unwrap_or(0) as usize;
        let d_ff = dft
            .metadata
            .get("dflash.feed_forward_length")
            .and_then(|v| v.as_u32())
            .unwrap_or(0) as usize;
        let d_ok = d_blocks == DRAFT_N_LAYERS
            && d_embd == DRAFT_N_EMBD
            && d_ff == DRAFT_N_FF
            && dft
                .tensors
                .get("fc.weight")
                .map(|t| t.dtype == GgmlType::Q8_0)
                .unwrap_or(false);
        if !d_ok {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufBuilder;
    use crate::quant::quantize_f32_to_q8_0;

    #[test]
    fn test_compute_spans_skips_token_embd_and_blk64() {
        let mut b = GgufBuilder::new();
        b.add_str("general.architecture", "qwen35");
        // Put output.weight first, then a large token_embd gap (> 64 KiB), then blk.0, then blk.64
        b.add_tensor("output.weight", &[32, 128], GgmlType::F32, vec![0u8; 32 * 128 * 4]);
        b.add_tensor(
            "token_embd.weight",
            &[32, 4096],
            GgmlType::F32,
            vec![0u8; 32 * 4096 * 4], // 512 KiB skipped gap
        );
        b.add_tensor("blk.0.attn_norm.weight", &[32, 128], GgmlType::F32, vec![0u8; 32 * 128 * 4]);
        b.add_tensor(
            "blk.64.attn_norm.weight",
            &[32, 4096],
            GgmlType::F32,
            vec![0u8; 32 * 4096 * 4], // skipped tail
        );

        let gguf = GgufFile::from_bytes(b.build()).unwrap();
        let vma_end = align_up(gguf.store.as_slice().len(), PAGE_SIZE);
        let spans = compute_page_aligned_spans(&gguf, vma_end, &include_target_tensor);

        assert_eq!(spans.len(), 2, "expected 2 spans around skipped token_embd gap: {:?}", spans);
        assert_eq!(spans[0].0 % PAGE_SIZE, 0);
        assert_eq!(spans[0].1 % PAGE_SIZE, 0);
        assert_eq!(spans[1].0 % PAGE_SIZE, 0);
        assert_eq!(spans[1].1 % PAGE_SIZE, 0);
        assert!(spans[1].0 > spans[0].1 + 256 * 1024);

        let blk64 = gguf.tensors.get("blk.64.attn_norm.weight").unwrap();
        let blk64_start = gguf.data_offset + blk64.offset;
        assert!(spans[1].1 <= align_up(blk64_start, PAGE_SIZE));
    }

    #[test]
    fn test_dequantize_q8_0_row_fast_matches_reference() {
        let src: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.17).sin() * 3.0).collect();
        let q8 = quantize_f32_to_q8_0(&src);
        let mut fast = vec![0.0f32; 128];
        let mut ref_out = vec![0.0f32; 128];
        dequantize_q8_0_row_fast::<4>(&q8, &mut fast);
        dequantize_row_to_f32(&q8, GgmlType::Q8_0, 128, 1.0, &mut ref_out);
        for i in 0..128 {
            assert_eq!(fast[i].to_bits(), ref_out[i].to_bits());
        }
    }
}
