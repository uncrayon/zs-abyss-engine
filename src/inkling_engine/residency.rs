//! Device-local coalesced `hipMalloc` slab residency (default) + zero-copy UMA fallback
//! (`ABYSS_INKLING_ZERO_COPY=1`: `mmap` + 32 MiB `hipHostRegister` chunks) and
//! mixed-quantization weight tables for `Inkling-2-Mini` (`inkling2_loop` / `inkling2`).
//!
//! Design invariants:
//! 1. **100% Isolated**: Zero dependency on `qwen38_engine` or `flash_next_engine`.
//! 2. **Drop Safety**: `GpuResidencyGuard` drops BEFORE `MultiGgufFile`,
//!    guaranteeing `hipDeviceSynchronize()` -> `hipFree()` / reverse `hipHostUnregister()` -> `munmap()`.
//! 3. **No Doubled RSS**: After copying GPU weights into 256B-aligned `hipMalloc` slabs, evicts
//!    copied GPU-only file pages via `madvise(MADV_DONTNEED)` while preserving `token_embd.weight`
//!    and GGUF metadata untouched.
//! 4. **Universal Quantization Support**: Every GPU tensor stores `(dev_ptr, GgmlType, dims, nbytes)`
//!    so standard GGUFs (`UD-Q4_K_XL.gguf`, `Q8_0.gguf`, `IQ4_NL.gguf`, `BF16.gguf`) AND our
//!    zero-MoE-loss packed native GGUFs (`Inkling-Native-Q5`, `Q5-HQ`, `Q8`) load with 0 missing tensors!
//! 5. **NVFP4 Outer Scale**: For `GgmlType::NvFp4` MoE expert tensors, automatically resolves the
//!    companion per-expert F32 `[n_experts]` outer scale (`*.nvfp4_scale`, falling back to `*.scale`).

#![allow(dead_code)]

use crate::gguf::{BackingStore, GgufFile, MultiGgufFile, ShardTensorLoc};
use crate::inkling_engine::{InklingSpec, LOOP_CTRL_COUNT};
use crate::quant::{dequantize_iq4_nl_row, dequantize_row_to_f32, fp16_to_f32, GgmlType};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::path::Path;

pub const PAGE_SIZE: usize = 4096;
pub const REGISTER_CHUNK_BYTES: usize = 32 * 1024 * 1024;
pub const SLAB_TENSOR_ALIGN: usize = 256;
pub const MAX_DEVICE_SLAB_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GiB max per hipMalloc slab
#[cfg(abyss_rocm)]
const H2D_STAGE_BYTES: usize = 32 * 1024 * 1024; // 32 MiB double-buffered pinned H2D stage
const MIN_MEM_AVAILABLE_HEADROOM_BYTES: usize = 4 * 1024 * 1024 * 1024;

#[cfg(all(abyss_rocm, target_os = "linux"))]
const MADV_DONTNEED: i32 = 4;

#[cfg(all(abyss_rocm, target_os = "linux"))]
extern "C" {
    fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
}

/// Returns `true` when `ABYSS_INKLING_ZERO_COPY=1` requests the legacy `mmap + hipHostRegister`
/// fallback path instead of default device-local `hipMalloc` slab residency.
pub fn resolve_inkling_zero_copy() -> bool {
    std::env::var("ABYSS_INKLING_ZERO_COPY")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

#[cfg(abyss_rocm)]
const HIP_HOST_REGISTER_MAPPED: u32 = 0x2;
#[cfg(abyss_rocm)]
const HIP_HOST_REGISTER_READ_ONLY: u32 = 0x8;
#[cfg(abyss_rocm)]
const HIP_MEMCPY_H2D: i32 = 1;

#[cfg(abyss_rocm)]
extern "C" {
    fn hipDeviceSynchronize() -> i32;
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
    fn hipFree(ptr: *mut c_void) -> i32;
    fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    fn hipHostRegister(host_ptr: *mut c_void, size: usize, flags: u32) -> i32;
    fn hipHostUnregister(host_ptr: *mut c_void) -> i32;
    fn hipHostGetDevicePointer(
        dev_ptr: *mut *mut c_void,
        host_ptr: *mut c_void,
        flags: u32,
    ) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedShardSpan {
    pub shard_idx: usize,
    pub file_start: usize,
    pub file_end: usize,
    pub host_start: usize,
    pub dev_start: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceSlabEntry {
    pub name: String,
    pub shard_idx: usize,
    pub file_offset: usize,
    pub nbytes: usize,
    pub slab_offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceSlabPlan {
    pub total_bytes: usize,
    pub entries: Vec<DeviceSlabEntry>,
}

/// Packs all included GPU tensors (sorted sequentially by `(shard_idx, data_offset)`) into
/// 256B-aligned device slabs of at most `max_slab_bytes` bytes each.
pub fn plan_device_slabs<F>(
    multi: &MultiGgufFile,
    max_slab_bytes: usize,
    include_tensor: &F,
) -> Vec<DeviceSlabPlan>
where
    F: Fn(&str) -> bool,
{
    let mut items: Vec<(&str, usize, usize, usize)> = Vec::with_capacity(multi.tensors.len());
    for (name, loc) in &multi.tensors {
        if !include_tensor(name) || loc.nbytes == 0 {
            continue;
        }
        items.push((name.as_str(), loc.shard_idx, loc.data_offset, loc.nbytes));
    }
    items.sort_unstable_by_key(|&(_, s, off, _)| (s, off));

    let mut slabs: Vec<DeviceSlabPlan> = Vec::new();
    let mut cur_entries: Vec<DeviceSlabEntry> = Vec::new();
    let mut cur_bytes = 0usize;

    for (name, shard_idx, file_offset, nbytes) in items {
        let aligned_off = align_up(cur_bytes, SLAB_TENSOR_ALIGN);
        if cur_bytes > 0 && aligned_off.saturating_add(nbytes) > max_slab_bytes {
            slabs.push(DeviceSlabPlan {
                total_bytes: align_up(cur_bytes, SLAB_TENSOR_ALIGN),
                entries: std::mem::take(&mut cur_entries),
            });
            cur_bytes = 0;
        }
        let slab_offset = align_up(cur_bytes, SLAB_TENSOR_ALIGN);
        cur_entries.push(DeviceSlabEntry {
            name: name.to_string(),
            shard_idx,
            file_offset,
            nbytes,
            slab_offset,
        });
        cur_bytes = slab_offset + nbytes;
    }
    if !cur_entries.is_empty() {
        slabs.push(DeviceSlabPlan {
            total_bytes: align_up(cur_bytes, SLAB_TENSOR_ALIGN),
            entries: cur_entries,
        });
    }
    slabs
}

/// Computes strictly safe 4 KiB page ranges `[start, end)` inside `shard` that belong ONLY to
/// copied GPU tensors (guaranteed disjoint from header and every excluded host tensor such as
/// `token_embd.weight`) so `madvise(MADV_DONTNEED)` drops file-backed RSS safely.
pub fn compute_evictable_mmap_ranges<F>(
    shard: &GgufFile,
    include_tensor: &F,
) -> Vec<(usize, usize)>
where
    F: Fn(&str) -> bool,
{
    let file_len = shard.store.byte_len();
    let mut forbidden: Vec<(usize, usize)> = Vec::new();
    // Protect GGUF header pages
    let hdr_end = align_up(shard.data_offset, PAGE_SIZE).min(file_len);
    if hdr_end > 0 {
        forbidden.push((0, hdr_end));
    }
    // Protect every excluded tensor's touched pages (e.g. token_embd.weight)
    let mut gpu_ranges: Vec<(usize, usize)> = Vec::new();
    for (name, info) in &shard.tensors {
        if info.byte_len == 0 {
            continue;
        }
        let s = shard.data_offset + info.offset;
        let e = (s + info.byte_len).min(file_len);
        if include_tensor(name) {
            let ps = align_up(s, PAGE_SIZE);
            let pe = e & !(PAGE_SIZE - 1);
            if pe > ps {
                gpu_ranges.push((ps, pe));
            }
        } else {
            let ps = s & !(PAGE_SIZE - 1);
            let pe = align_up(e, PAGE_SIZE).min(file_len);
            if pe > ps {
                forbidden.push((ps, pe));
            }
        }
    }
    if gpu_ranges.is_empty() {
        return Vec::new();
    }
    gpu_ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in gpu_ranges {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    // Subtract all forbidden intervals cleanly
    let mut safe = merged;
    for (fs, fe) in forbidden {
        let mut next = Vec::with_capacity(safe.len());
        for (s, e) in safe {
            if fe <= s || fs >= e {
                next.push((s, e));
            } else {
                if fs > s {
                    next.push((s, fs));
                }
                if fe < e {
                    next.push((fe, e));
                }
            }
        }
        safe = next;
    }
    safe
}

/// Drops BEFORE `MultiGgufFile` in `GpuResidentMultiGguf`, guaranteeing:
/// `hipDeviceSynchronize()` -> `hipFree()` / reverse-order `hipHostUnregister()` -> `munmap()`.
struct GpuResidencyGuard {
    registered_chunks: Vec<usize>,
    spans: Vec<Vec<MappedShardSpan>>,
    device_slabs: Vec<*mut c_void>,
    tensor_dev_ptrs: HashMap<String, usize>,
    is_device_local: bool,
    read_only_used: bool,
    total_registered_bytes: usize,
}

impl Drop for GpuResidencyGuard {
    fn drop(&mut self) {
        #[cfg(abyss_rocm)]
        unsafe {
            if !self.device_slabs.is_empty() || !self.registered_chunks.is_empty() {
                let _ = hipDeviceSynchronize();
            }
            while let Some(ptr) = self.device_slabs.pop() {
                let _ = hipFree(ptr);
            }
            while let Some(addr) = self.registered_chunks.pop() {
                let _ = hipHostUnregister(addr as *mut c_void);
            }
        }
    }
}

/// Multi-shard GGUF file whose selected GPU weights live in coalesced 256B-aligned device-local
/// `hipMalloc` slabs (default, eliminating GTT page-snoop tax) OR zero-copy `mmap + hipHostRegister`
/// when `ABYSS_INKLING_ZERO_COPY=1`.
pub struct GpuResidentMultiGguf {
    // Field order is load-bearing for Drop safety:
    // 1. `registration` frees `hipMalloc` slabs / unregisters HIP chunks after `hipDeviceSynchronize()`.
    // 2. `multi` subsequently calls `munmap()` on every shard's file mapping.
    registration: GpuResidencyGuard,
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

    /// Loads selected GPU tensors into device-local `hipMalloc` slabs by default, or falls back to
    /// `mmap + hipHostRegister(RO=true)` when `ABYSS_INKLING_ZERO_COPY=1`.
    pub fn from_multi_gguf_and_register<F>(
        multi: MultiGgufFile,
        include_tensor: F,
    ) -> Result<Self, String>
    where
        F: Fn(&str) -> bool,
    {
        if resolve_inkling_zero_copy() {
            Self::from_multi_gguf_zero_copy(multi, include_tensor)
        } else {
            Self::from_multi_gguf_device_local(multi, include_tensor)
        }
    }

    /// Coalesced 256B-aligned `hipMalloc` slab loader with double-buffered 32 MiB pinned async H2D
    /// staging and post-copy `madvise(MADV_DONTNEED)` RSS eviction on GPU-only pages.
    pub fn from_multi_gguf_device_local<F>(
        multi: MultiGgufFile,
        include_tensor: F,
    ) -> Result<Self, String>
    where
        F: Fn(&str) -> bool,
    {
        let slabs = plan_device_slabs(&multi, MAX_DEVICE_SLAB_BYTES, &include_tensor);
        if slabs.is_empty() {
            return Err("No tensors matched GPU residency filter across any GGUF shard".to_string());
        }

        #[cfg(abyss_rocm)]
        {
            use crate::inkling_engine::ffi::{hip_check, HipEvent, HipStream, PinnedBuf};

            let stream = HipStream::new()?;
            let ev = [HipEvent::new()?, HipEvent::new()?];
            let mut recorded = [false, false];
            let mut stage = [
                PinnedBuf::<u8>::alloc(H2D_STAGE_BYTES)?,
                PinnedBuf::<u8>::alloc(H2D_STAGE_BYTES)?,
            ];
            let mut slot = 0usize;

            let mut guard = GpuResidencyGuard {
                registered_chunks: Vec::new(),
                spans: vec![Vec::new(); multi.shards.len()],
                device_slabs: Vec::with_capacity(slabs.len()),
                tensor_dev_ptrs: HashMap::with_capacity(multi.tensors.len()),
                is_device_local: true,
                read_only_used: false,
                total_registered_bytes: 0,
            };

            for (slab_idx, slab) in slabs.iter().enumerate() {
                check_mem_available_guard()?;
                let mut raw_dev: *mut c_void = std::ptr::null_mut();
                let rc = unsafe { hipMalloc(&mut raw_dev, slab.total_bytes) };
                if rc != 0 || raw_dev.is_null() {
                    return Err(format!(
                        "hipMalloc failed for Inkling weight slab {} ({} MiB): HIP error {}",
                        slab_idx,
                        slab.total_bytes / (1024 * 1024),
                        rc
                    ));
                }
                guard.device_slabs.push(raw_dev);
                guard.total_registered_bytes += slab.total_bytes;

                let slab_dev_base = raw_dev as usize;
                for entry in &slab.entries {
                    let tensor_dev_addr = slab_dev_base + entry.slab_offset;
                    guard
                        .tensor_dev_ptrs
                        .insert(entry.name.clone(), tensor_dev_addr);

                    let shard_bytes = multi.shards[entry.shard_idx].store.as_slice();
                    let src_all = &shard_bytes[entry.file_offset..entry.file_offset + entry.nbytes];

                    let mut off = 0usize;
                    while off < entry.nbytes {
                        let chunk = (entry.nbytes - off).min(H2D_STAGE_BYTES);
                        if recorded[slot] {
                            ev[slot].sync()?;
                        }
                        let dst_stage = &mut stage[slot].as_mut_slice()[..chunk];
                        let src_chunk = &src_all[off..off + chunk];
                        if chunk >= 4 * 1024 * 1024 {
                            let n_threads = 4usize;
                            let per_t = (chunk + n_threads - 1) / n_threads;
                            std::thread::scope(|s| {
                                for (dst_p, src_p) in
                                    dst_stage.chunks_mut(per_t).zip(src_chunk.chunks(per_t))
                                {
                                    s.spawn(move || dst_p.copy_from_slice(src_p));
                                }
                            });
                        } else {
                            dst_stage.copy_from_slice(src_chunk);
                        }
                        hip_check(
                            unsafe {
                                hipMemcpyAsync(
                                    (tensor_dev_addr + off) as *mut c_void,
                                    stage[slot].as_slice().as_ptr() as *const c_void,
                                    chunk,
                                    HIP_MEMCPY_H2D,
                                    stream.raw(),
                                )
                            },
                            "inkling weight slab H2D",
                        )?;
                        ev[slot].record(&stream)?;
                        recorded[slot] = true;
                        slot ^= 1;
                        off += chunk;
                    }
                    // Immediately drop strictly-interior file pages of this GPU-only tensor
                    // once copied into pinned stage so peak VmHWM never doubles during load!
                    #[cfg(target_os = "linux")]
                    if entry.nbytes >= 256 * 1024 {
                        if let BackingStore::Mmap { ptr, .. } = &multi.shards[entry.shard_idx].store
                        {
                            let ps = align_up(entry.file_offset, PAGE_SIZE);
                            let pe = (entry.file_offset + entry.nbytes) & !(PAGE_SIZE - 1);
                            if pe > ps {
                                unsafe {
                                    let _ = madvise(
                                        (*ptr as usize + ps) as *mut c_void,
                                        pe - ps,
                                        MADV_DONTNEED,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            stream.sync()?;

            // Release file-backed RSS for copied GPU-only pages (preserving header + token_embd).
            #[cfg(target_os = "linux")]
            for shard in &multi.shards {
                if let BackingStore::Mmap { ptr, .. } = &shard.store {
                    let base = *ptr as usize;
                    for (ps, pe) in compute_evictable_mmap_ranges(shard, &include_tensor) {
                        unsafe {
                            let _ = madvise((base + ps) as *mut c_void, pe - ps, MADV_DONTNEED);
                        }
                    }
                }
            }

            Ok(Self {
                registration: guard,
                multi,
            })
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = slabs;
            Err("ROCm support not compiled in".to_string())
        }
    }

    /// Legacy zero-copy UMA residency (`mmap` + 32 MiB `hipHostRegister(Mapped | ReadOnly)` chunks).
    pub fn from_multi_gguf_zero_copy<F>(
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
            let mut registration = GpuResidencyGuard {
                registered_chunks: Vec::new(),
                spans: vec![Vec::new(); n_shards],
                device_slabs: Vec::new(),
                tensor_dev_ptrs: HashMap::new(),
                is_device_local: false,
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

    /// Host-only mock residency (no HIP registration; sets `dev_ptr = host_ptr`) for unit testing
    /// tensor resolution and CPU verification without requiring GPU memory pinning.
    pub fn from_multi_gguf_host_only<F>(
        multi: MultiGgufFile,
        include_tensor: F,
    ) -> Result<Self, String>
    where
        F: Fn(&str) -> bool,
    {
        let n_shards = multi.shards.len();
        let mut spans = vec![Vec::new(); n_shards];
        let mut total_registered_bytes = 0usize;
        for (shard_idx, shard) in multi.shards.iter().enumerate() {
            let host_base = shard.store.base_ptr() as usize;
            let file_len = shard.store.byte_len();
            let raw_spans = compute_shard_page_aligned_spans(shard, align_up(file_len, PAGE_SIZE), &include_tensor);
            for (span_floor, span_ceiling) in raw_spans {
                let clamped_end = span_ceiling.min(file_len);
                total_registered_bytes += clamped_end.saturating_sub(span_floor);
                spans[shard_idx].push(MappedShardSpan {
                    shard_idx,
                    file_start: span_floor,
                    file_end: clamped_end,
                    host_start: host_base + span_floor,
                    dev_start: host_base + span_floor,
                });
            }
        }
        Ok(Self {
            registration: GpuResidencyGuard {
                registered_chunks: Vec::new(),
                spans,
                device_slabs: Vec::new(),
                tensor_dev_ptrs: HashMap::new(),
                is_device_local: false,
                read_only_used: true,
                total_registered_bytes,
            },
            multi,
        })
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

    pub fn is_device_local(&self) -> bool {
        self.registration.is_device_local
    }

    pub fn device_slab_count(&self) -> usize {
        self.registration.device_slabs.len()
    }

    pub fn residency_mode_label(&self) -> String {
        if self.registration.is_device_local {
            format!("hipMalloc(slabs={})", self.registration.device_slabs.len())
        } else {
            format!(
                "mmap+hipHostRegister(RO={})",
                self.registration.read_only_used
            )
        }
    }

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
            .ok_or_else(|| format!("Missing tensor '{}' in Inkling GGUF", name))?;
        validate_tensor_shape(name, loc, expected_dims, required_dtype)?;

        let file_start = loc.data_offset;
        let file_end = file_start + loc.nbytes;
        let shard = &self.multi.shards[loc.shard_idx];
        let host_ptr = unsafe { shard.store.base_ptr().add(file_start) };

        let mut dims = [1usize; 4];
        let n_dims = loc.info.dims.len().min(4);
        dims[..n_dims].copy_from_slice(&loc.info.dims[..n_dims]);

        if self.registration.is_device_local {
            let Some(&dev_addr) = self.registration.tensor_dev_ptrs.get(name) else {
                return Err(format!(
                    "Tensor '{}' (shard {}, [{}..{})) was not copied into any device-local slab",
                    name, loc.shard_idx, file_start, file_end
                ));
            };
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

        for span in self.shard_spans(loc.shard_idx) {
            if file_start >= span.file_start && file_end <= span.file_end {
                let dev_addr = span.dev_start + (file_start - span.file_start);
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

    pub fn resolve_optional_tensor(
        &self,
        name: &str,
        expected_dims: &[usize],
        required_dtype: Option<GgmlType>,
    ) -> Result<Option<GpuTensor>, String> {
        if !self.multi.tensors.contains_key(name) {
            return Ok(None);
        }
        self.resolve_tensor(name, expected_dims, required_dtype).map(Some)
    }
}

/// Computes merged, page-aligned `[floor_4k, ceil_4k)` file intervals for all tensors in a
/// shard matching `include_tensor`.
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

/// Default GPU residency filter for `Inkling-2-Mini`:
/// Excludes `token_embd.weight` (fast host mmap lookup; untied from `output.weight`)
/// and registers every other weight tensor (attention, sconv, rel-bias, Block-AttnRes,
/// loop controllers, 128-expert NVFP4/MXFP8/GGUF MoE, companion NVFP4 scales, and LM head).
#[inline]
pub fn include_inkling_gpu_tensor(name: &str) -> bool {
    name != "token_embd.weight"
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

/// Zero-overhead descriptor for a GPU-resident tensor of any supported `GgmlType`.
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

/// Host mmap'd `token_embd.weight` lookup table (any `GgmlType`: `Q8_0`, `BF16`, `Q4_K`, `IQ4_NL`, etc.).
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

/// Attention input RMSNorm weights: SWA layers share 1 norm; Full layers have separate Q/K/V norms.
#[derive(Debug, Clone, Copy)]
pub enum InklingAttnNorm {
    Swa {
        norm: GpuTensor,
    },
    Full {
        q_norm: GpuTensor,
        k_norm: GpuTensor,
        v_norm: GpuTensor,
    },
}

/// Rank-64 cross-pass message mixer and gated controllers for one looped core physical layer (`L6..17`).
#[derive(Debug, Clone, Copy)]
pub struct InklingLoopLayerWeights {
    /// `blk.{i}.loop_msg_query.weight`, shape `[hidden, 4]` (rows: Q, K, V, FFN).
    pub msg_query: GpuTensor,
    /// `blk.{i}.loop_{q,k,v,ffn}_ctrl_down.weight`, shape `[2*hidden, gate_rank]`.
    pub ctrl_down: [GpuTensor; LOOP_CTRL_COUNT],
    /// `blk.{i}.loop_{q,k,v,ffn}_ctrl_gain.weight`, shape `[gate_rank, hidden]`.
    pub ctrl_gain: [GpuTensor; LOOP_CTRL_COUNT],
    /// `blk.{i}.loop_{q,k,v,ffn}_ctrl_forget.weight`, shape `[gate_rank, hidden]`.
    pub ctrl_forget: [GpuTensor; LOOP_CTRL_COUNT],
}

/// Complete physical-layer GPU weight table for one Inkling-2 layer (`0..24`).
#[derive(Debug, Clone, Copy)]
pub struct InklingLayerWeights {
    pub layer_idx: usize,
    pub is_swa: bool,

    // Block Attention Residuals query before attention (`None` at layer 0; `[H,1]` SWA, `[H,3]` Full)
    pub attn_res_query: Option<GpuTensor>,
    pub attn_norm: InklingAttnNorm,

    // Self-Attention projections (NO RoPE!)
    pub wq: GpuTensor,
    pub wk: GpuTensor,
    pub wv: GpuTensor,
    pub wo: GpuTensor,
    pub wqkv_gate: GpuTensor,
    pub attn_q_clip: GpuTensor,
    pub attn_sink_proj: GpuTensor,

    // Relative-position bias
    pub attn_rel: GpuTensor,
    pub attn_rel_bias: GpuTensor,
    pub attn_rel_clip: GpuTensor,

    // 4 Short Causal Convolutions (`k=4`) + dynamic input-dependent taps on Full layers
    pub attn_k_conv: GpuTensor,
    pub attn_v_conv: GpuTensor,
    pub attn_k_conv_proj: Option<GpuTensor>,
    pub attn_v_conv_proj: Option<GpuTensor>,
    pub attn_post_conv: GpuTensor,
    pub ffn_post_conv: GpuTensor,

    // Block Attention Residuals query before MoE + 128×top-8 SITU MoE
    pub ffn_res_query: GpuTensor,
    pub ffn_norm: GpuTensor,
    pub ffn_gate_inp: GpuTensor,
    pub ffn_exp_probs_b: Option<GpuTensor>,
    pub ffn_gate_up_exps: GpuTensor,
    /// Per-expert F32 `[n_experts]` outer scale (`amax[e] / denom`) when `ffn_gate_up_exps.dtype == NvFp4`.
    pub ffn_gate_up_exps_nvfp4_scale: Option<GpuTensor>,
    pub ffn_down_exps: GpuTensor,
    /// Per-expert F32 `[n_experts]` outer scale (`amax[e] / denom`) when `ffn_down_exps.dtype == NvFp4`.
    pub ffn_down_exps_nvfp4_scale: Option<GpuTensor>,

    // Optional cross-pass loop controllers (`Some` for `loop_start..loop_end`)
    pub loop_ctrl: Option<InklingLoopLayerWeights>,
}

/// Complete, pre-resolved mixed-quantization weight table for `Inkling-2-Mini`.
pub struct InklingWeights {
    pub spec: InklingSpec,
    pub token_embd: HostEmbeddingTable,
    pub token_embd_norm: GpuTensor,
    pub output_res_query: GpuTensor,
    pub output_norm: GpuTensor,
    pub output_weight: GpuTensor,
    pub layers: Vec<InklingLayerWeights>,
    // Owns the HIP host registration guard and underlying shard mmaps; drops cleanly in order.
    pub resident: GpuResidentMultiGguf,
}

unsafe impl Send for InklingWeights {}

impl InklingWeights {
    /// Opens a single- or multi-shard Inkling GGUF, zero-copy pins all GPU weights via
    /// `hipHostRegister`, and resolves 100% of tensors with exact shape validation.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let multi = MultiGgufFile::open(path)?;
        Self::from_multi_gguf(multi)
    }

    pub fn from_multi_gguf(multi: MultiGgufFile) -> Result<Self, String> {
        let spec = InklingSpec::from_multi_gguf(&multi)?;
        let resident =
            GpuResidentMultiGguf::from_multi_gguf_and_register(multi, include_inkling_gpu_tensor)?;
        Self::from_resident(resident, spec)
    }

    /// Host-only loader (no HIP calls) for offline verification and unit tests.
    pub fn from_multi_gguf_host_only(multi: MultiGgufFile) -> Result<Self, String> {
        let spec = InklingSpec::from_multi_gguf(&multi)?;
        let resident =
            GpuResidentMultiGguf::from_multi_gguf_host_only(multi, include_inkling_gpu_tensor)?;
        Self::from_resident(resident, spec)
    }

    pub fn from_resident(resident: GpuResidentMultiGguf, spec: InklingSpec) -> Result<Self, String> {
        let multi = &resident.multi;
        let embd = spec.hidden_size;
        let n_conv = spec.sconv_kernel;
        let n_rel = spec.d_rel;
        let n_exp = spec.n_experts;

        // 1. Host mmap'd `token_embd.weight` (`[hidden, vocab_padded]`)
        let embd_loc = multi
            .get_tensor("token_embd.weight")
            .ok_or_else(|| "Missing 'token_embd.weight' in Inkling GGUF".to_string())?;
        validate_tensor_shape(
            "token_embd.weight",
            embd_loc,
            &[embd, spec.vocab_padded],
            None,
        )?;
        let embd_shard = &multi.shards[embd_loc.shard_idx];
        let token_embd = HostEmbeddingTable {
            host_ptr: unsafe { embd_shard.store.base_ptr().add(embd_loc.data_offset) },
            byte_len: embd_loc.nbytes,
            row_bytes: embd_loc.info.dtype.row_bytes(embd),
            dtype: embd_loc.info.dtype,
            n_embd: embd,
            n_vocab: spec.vocab_padded,
            shard_idx: embd_loc.shard_idx,
        };

        // 2. Global norms, final Block-AttnRes query, and untied LM head
        let token_embd_norm = resident.resolve_tensor("token_embd_norm.weight", &[embd], None)?;
        let output_res_query = resident.resolve_tensor("output_res_query.weight", &[embd], None)?;
        let output_norm = resident.resolve_tensor("output_norm.weight", &[embd], None)?;
        let output_weight =
            resident.resolve_tensor("output.weight", &[embd, spec.vocab_padded], None)?;

        // 3. Per-physical-layer weights (`0..spec.n_layers`)
        let mut layers = Vec::with_capacity(spec.n_layers);
        for i in 0..spec.n_layers {
            let is_swa = spec.is_swa_layer(i);
            let n_head = spec.n_head_layer(i);
            let n_head_kv = spec.n_head_kv_layer(i);
            let head_dim = spec.head_dim_layer(i);
            let q_dim = n_head * head_dim;
            let kv_dim = n_head_kv * head_dim;
            let n_ff_exp = spec.moe_ff_layer(i);
            let n_extent = spec.rel_extent_layer(i);

            let attn_res_query = if i > 0 {
                let n_q = if is_swa { 1 } else { 3 };
                Some(resident.resolve_tensor(
                    &format!("blk.{i}.attn_res_query.weight"),
                    &[embd, n_q],
                    None,
                )?)
            } else {
                None
            };

            let (attn_norm, attn_k_conv_proj, attn_v_conv_proj) = if is_swa {
                let norm =
                    resident.resolve_tensor(&format!("blk.{i}.attn_norm.weight"), &[embd], None)?;
                (InklingAttnNorm::Swa { norm }, None, None)
            } else {
                let q_norm = resident.resolve_tensor(
                    &format!("blk.{i}.attn_q_inp_norm.weight"),
                    &[embd],
                    None,
                )?;
                let k_norm = resident.resolve_tensor(
                    &format!("blk.{i}.attn_k_inp_norm.weight"),
                    &[embd],
                    None,
                )?;
                let v_norm = resident.resolve_tensor(
                    &format!("blk.{i}.attn_v_inp_norm.weight"),
                    &[embd],
                    None,
                )?;
                let k_proj = resident.resolve_tensor(
                    &format!("blk.{i}.attn_k_conv_proj.weight"),
                    &[embd, n_conv * n_head_kv],
                    None,
                )?;
                let v_proj = resident.resolve_tensor(
                    &format!("blk.{i}.attn_v_conv_proj.weight"),
                    &[embd, n_conv * n_head_kv],
                    None,
                )?;
                (
                    InklingAttnNorm::Full {
                        q_norm,
                        k_norm,
                        v_norm,
                    },
                    Some(k_proj),
                    Some(v_proj),
                )
            };

            let wq =
                resident.resolve_tensor(&format!("blk.{i}.attn_q.weight"), &[embd, q_dim], None)?;
            let wk =
                resident.resolve_tensor(&format!("blk.{i}.attn_k.weight"), &[embd, kv_dim], None)?;
            let wv =
                resident.resolve_tensor(&format!("blk.{i}.attn_v.weight"), &[embd, kv_dim], None)?;
            let wo = resident.resolve_tensor(
                &format!("blk.{i}.attn_output.weight"),
                &[q_dim, embd],
                None,
            )?;
            let wqkv_gate = resident.resolve_tensor(
                &format!("blk.{i}.attn_gate.weight"),
                &[embd, q_dim],
                None,
            )?;
            let attn_q_clip = resident.resolve_tensor(
                &format!("blk.{i}.attn_q_clip.weight"),
                &[head_dim, n_head],
                None,
            )?;
            let attn_sink_proj = resident.resolve_tensor(
                &format!("blk.{i}.attn_sink_proj.weight"),
                &[embd, n_head],
                None,
            )?;

            let attn_rel = resident.resolve_tensor(
                &format!("blk.{i}.attn_rel.weight"),
                &[embd, n_rel * n_head],
                None,
            )?;
            let attn_rel_bias = resident.resolve_tensor(
                &format!("blk.{i}.attn_rel_bias.weight"),
                &[n_rel, n_extent],
                None,
            )?;
            let attn_rel_clip = resident.resolve_tensor(
                &format!("blk.{i}.attn_rel_clip.weight"),
                &[n_rel, n_head],
                None,
            )?;

            let attn_k_conv = resident.resolve_tensor(
                &format!("blk.{i}.attn_k_conv.weight"),
                &[n_conv, kv_dim],
                None,
            )?;
            let attn_v_conv = resident.resolve_tensor(
                &format!("blk.{i}.attn_v_conv.weight"),
                &[n_conv, kv_dim],
                None,
            )?;
            let attn_post_conv = resident.resolve_tensor(
                &format!("blk.{i}.attn_post_conv.weight"),
                &[n_conv, embd],
                None,
            )?;
            let ffn_post_conv = resident.resolve_tensor(
                &format!("blk.{i}.ffn_post_conv.weight"),
                &[n_conv, embd],
                None,
            )?;

            let ffn_res_query =
                resident.resolve_tensor(&format!("blk.{i}.ffn_res_query.weight"), &[embd], None)?;
            let ffn_norm =
                resident.resolve_tensor(&format!("blk.{i}.ffn_norm.weight"), &[embd], None)?;
            let ffn_gate_inp = resident.resolve_tensor(
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &[embd, n_exp],
                None,
            )?;
            let ffn_exp_probs_b = resident.resolve_optional_tensor(
                &format!("blk.{i}.exp_probs_b.bias"),
                &[n_exp],
                None,
            )?;

            let ffn_gate_up_exps = resident.resolve_tensor(
                &format!("blk.{i}.ffn_gate_up_exps.weight"),
                &[embd, 2 * n_ff_exp, n_exp],
                None,
            )?;
            let ffn_gate_up_exps_nvfp4_scale = resolve_nvfp4_outer_scale(
                &resident,
                &format!("blk.{i}.ffn_gate_up_exps"),
                ffn_gate_up_exps.dtype,
                n_exp,
            )?;

            let ffn_down_exps = resident.resolve_tensor(
                &format!("blk.{i}.ffn_down_exps.weight"),
                &[n_ff_exp, embd, n_exp],
                None,
            )?;
            let ffn_down_exps_nvfp4_scale = resolve_nvfp4_outer_scale(
                &resident,
                &format!("blk.{i}.ffn_down_exps"),
                ffn_down_exps.dtype,
                n_exp,
            )?;

            let loop_ctrl = if spec.is_core_layer(i) {
                let rank = spec.loop_gate_rank;
                let msg_query = resident.resolve_tensor(
                    &format!("blk.{i}.loop_msg_query.weight"),
                    &[embd, LOOP_CTRL_COUNT],
                    None,
                )?;
                let prefixes = ["q", "k", "v", "ffn"];
                let mut ctrl_down = [msg_query; LOOP_CTRL_COUNT];
                let mut ctrl_gain = [msg_query; LOOP_CTRL_COUNT];
                let mut ctrl_forget = [msg_query; LOOP_CTRL_COUNT];
                for (c, tag) in prefixes.iter().enumerate() {
                    ctrl_down[c] = resident.resolve_tensor(
                        &format!("blk.{i}.loop_{tag}_ctrl_down.weight"),
                        &[2 * embd, rank],
                        None,
                    )?;
                    ctrl_gain[c] = resident.resolve_tensor(
                        &format!("blk.{i}.loop_{tag}_ctrl_gain.weight"),
                        &[rank, embd],
                        None,
                    )?;
                    ctrl_forget[c] = resident.resolve_tensor(
                        &format!("blk.{i}.loop_{tag}_ctrl_forget.weight"),
                        &[rank, embd],
                        None,
                    )?;
                }
                Some(InklingLoopLayerWeights {
                    msg_query,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                })
            } else {
                None
            };

            layers.push(InklingLayerWeights {
                layer_idx: i,
                is_swa,
                attn_res_query,
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                wqkv_gate,
                attn_q_clip,
                attn_sink_proj,
                attn_rel,
                attn_rel_bias,
                attn_rel_clip,
                attn_k_conv,
                attn_v_conv,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_post_conv,
                ffn_post_conv,
                ffn_res_query,
                ffn_norm,
                ffn_gate_inp,
                ffn_exp_probs_b,
                ffn_gate_up_exps,
                ffn_gate_up_exps_nvfp4_scale,
                ffn_down_exps,
                ffn_down_exps_nvfp4_scale,
                loop_ctrl,
            });
        }

        Ok(Self {
            spec,
            token_embd,
            token_embd_norm,
            output_res_query,
            output_norm,
            output_weight,
            layers,
            resident,
        })
    }
}

fn resolve_nvfp4_outer_scale(
    resident: &GpuResidentMultiGguf,
    base: &str,
    weight_dtype: GgmlType,
    n_experts: usize,
) -> Result<Option<GpuTensor>, String> {
    let primary = format!("{base}.scale");
    let alias = format!("{base}.nvfp4_scale");
    if let Some(t) =
        resident.resolve_optional_tensor(&primary, &[n_experts], Some(GgmlType::F32))?
    {
        return Ok(Some(t));
    }
    if let Some(t) =
        resident.resolve_optional_tensor(&alias, &[n_experts], Some(GgmlType::F32))?
    {
        return Ok(Some(t));
    }
    if matches!(weight_dtype, GgmlType::NvFp4 | GgmlType::GgmlNvFp4) {
        return Err(format!(
            "NVFP4 tensor '{base}.weight' is missing required companion F32[{n_experts}] scale '{primary}'"
        ));
    }
    Ok(None)
}

/// Complete offline tensor inventory audit for an Inkling-2 GGUF (requires no GPU).
#[derive(Debug, Clone)]
pub struct InklingTensorAudit {
    pub spec: InklingSpec,
    pub expected_count: usize,
    pub present_count: usize,
    pub missing_tensors: Vec<String>,
    pub unexpected_tensors: Vec<String>,
    pub shape_errors: Vec<String>,
    pub gpu_bytes: usize,
    pub host_embed_bytes: usize,
    pub dtype_breakdown: BTreeMap<&'static str, (usize, usize)>,
}

/// Audits a `MultiGgufFile` against every required tensor in `inkling2.cpp` + `inkling2-loop.cpp`.
pub fn audit_inkling_tensors(multi: &MultiGgufFile) -> Result<InklingTensorAudit, String> {
    let spec = InklingSpec::from_multi_gguf(multi)?;
    let embd = spec.hidden_size;
    let n_conv = spec.sconv_kernel;
    let n_rel = spec.d_rel;
    let n_exp = spec.n_experts;

    let mut expected: Vec<(String, Vec<usize>, bool)> = Vec::new();
    expected.push(("token_embd.weight".into(), vec![embd, spec.vocab_padded], true));
    expected.push(("token_embd_norm.weight".into(), vec![embd], true));
    expected.push(("output_res_query.weight".into(), vec![embd], true));
    expected.push(("output_norm.weight".into(), vec![embd], true));
    expected.push(("output.weight".into(), vec![embd, spec.vocab_padded], true));

    for i in 0..spec.n_layers {
        let is_swa = spec.is_swa_layer(i);
        let n_head = spec.n_head_layer(i);
        let n_head_kv = spec.n_head_kv_layer(i);
        let head_dim = spec.head_dim_layer(i);
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let n_ff_exp = spec.moe_ff_layer(i);
        let n_extent = spec.rel_extent_layer(i);

        if i > 0 {
            expected.push((
                format!("blk.{i}.attn_res_query.weight"),
                vec![embd, if is_swa { 1 } else { 3 }],
                true,
            ));
        }
        if is_swa {
            expected.push((format!("blk.{i}.attn_norm.weight"), vec![embd], true));
        } else {
            expected.push((format!("blk.{i}.attn_q_inp_norm.weight"), vec![embd], true));
            expected.push((format!("blk.{i}.attn_k_inp_norm.weight"), vec![embd], true));
            expected.push((format!("blk.{i}.attn_v_inp_norm.weight"), vec![embd], true));
            expected.push((
                format!("blk.{i}.attn_k_conv_proj.weight"),
                vec![embd, n_conv * n_head_kv],
                true,
            ));
            expected.push((
                format!("blk.{i}.attn_v_conv_proj.weight"),
                vec![embd, n_conv * n_head_kv],
                true,
            ));
        }

        expected.push((format!("blk.{i}.attn_q.weight"), vec![embd, q_dim], true));
        expected.push((format!("blk.{i}.attn_k.weight"), vec![embd, kv_dim], true));
        expected.push((format!("blk.{i}.attn_v.weight"), vec![embd, kv_dim], true));
        expected.push((format!("blk.{i}.attn_output.weight"), vec![q_dim, embd], true));
        expected.push((format!("blk.{i}.attn_gate.weight"), vec![embd, q_dim], true));
        expected.push((
            format!("blk.{i}.attn_q_clip.weight"),
            vec![head_dim, n_head],
            true,
        ));
        expected.push((
            format!("blk.{i}.attn_sink_proj.weight"),
            vec![embd, n_head],
            true,
        ));
        expected.push((
            format!("blk.{i}.attn_rel.weight"),
            vec![embd, n_rel * n_head],
            true,
        ));
        expected.push((
            format!("blk.{i}.attn_rel_bias.weight"),
            vec![n_rel, n_extent],
            true,
        ));
        expected.push((
            format!("blk.{i}.attn_rel_clip.weight"),
            vec![n_rel, n_head],
            true,
        ));
        expected.push((
            format!("blk.{i}.attn_k_conv.weight"),
            vec![n_conv, kv_dim],
            true,
        ));
        expected.push((
            format!("blk.{i}.attn_v_conv.weight"),
            vec![n_conv, kv_dim],
            true,
        ));
        expected.push((
            format!("blk.{i}.attn_post_conv.weight"),
            vec![n_conv, embd],
            true,
        ));
        expected.push((
            format!("blk.{i}.ffn_post_conv.weight"),
            vec![n_conv, embd],
            true,
        ));
        expected.push((format!("blk.{i}.ffn_res_query.weight"), vec![embd], true));
        expected.push((format!("blk.{i}.ffn_norm.weight"), vec![embd], true));
        expected.push((
            format!("blk.{i}.ffn_gate_inp.weight"),
            vec![embd, n_exp],
            true,
        ));
        expected.push((format!("blk.{i}.exp_probs_b.bias"), vec![n_exp], false));
        expected.push((
            format!("blk.{i}.ffn_gate_up_exps.weight"),
            vec![embd, 2 * n_ff_exp, n_exp],
            true,
        ));
        expected.push((
            format!("blk.{i}.ffn_down_exps.weight"),
            vec![n_ff_exp, embd, n_exp],
            true,
        ));

        // Optional / required NVFP4 companion scales (`*.scale` mainline + `*.nvfp4_scale` alias)
        let w13_nvfp4 = multi
            .get_tensor(&format!("blk.{i}.ffn_gate_up_exps.weight"))
            .map(|t| matches!(t.info.dtype, GgmlType::NvFp4 | GgmlType::GgmlNvFp4))
            .unwrap_or(false);
        let w2_nvfp4 = multi
            .get_tensor(&format!("blk.{i}.ffn_down_exps.weight"))
            .map(|t| matches!(t.info.dtype, GgmlType::NvFp4 | GgmlType::GgmlNvFp4))
            .unwrap_or(false);
        let has_w13_alias = multi
            .tensors
            .contains_key(&format!("blk.{i}.ffn_gate_up_exps.nvfp4_scale"));
        let has_w2_alias = multi
            .tensors
            .contains_key(&format!("blk.{i}.ffn_down_exps.nvfp4_scale"));
        expected.push((
            format!("blk.{i}.ffn_gate_up_exps.scale"),
            vec![n_exp],
            w13_nvfp4 && !has_w13_alias,
        ));
        expected.push((
            format!("blk.{i}.ffn_down_exps.scale"),
            vec![n_exp],
            w2_nvfp4 && !has_w2_alias,
        ));
        if has_w13_alias {
            expected.push((
                format!("blk.{i}.ffn_gate_up_exps.nvfp4_scale"),
                vec![n_exp],
                false,
            ));
        }
        if has_w2_alias {
            expected.push((
                format!("blk.{i}.ffn_down_exps.nvfp4_scale"),
                vec![n_exp],
                false,
            ));
        }

        if spec.is_core_layer(i) {
            let rank = spec.loop_gate_rank;
            expected.push((
                format!("blk.{i}.loop_msg_query.weight"),
                vec![embd, LOOP_CTRL_COUNT],
                true,
            ));
            for tag in ["q", "k", "v", "ffn"] {
                expected.push((
                    format!("blk.{i}.loop_{tag}_ctrl_down.weight"),
                    vec![2 * embd, rank],
                    true,
                ));
                expected.push((
                    format!("blk.{i}.loop_{tag}_ctrl_gain.weight"),
                    vec![rank, embd],
                    true,
                ));
                expected.push((
                    format!("blk.{i}.loop_{tag}_ctrl_forget.weight"),
                    vec![rank, embd],
                    true,
                ));
            }
        }
    }

    let mut known_names: HashSet<String> = HashSet::with_capacity(expected.len());
    let mut missing_tensors = Vec::new();
    let mut shape_errors = Vec::new();
    let mut expected_required = 0usize;
    let mut present_count = 0usize;

    for (name, dims, required) in &expected {
        known_names.insert(name.clone());
        if *required {
            expected_required += 1;
        }
        if let Some(loc) = multi.get_tensor(name) {
            present_count += 1;
            if let Err(e) = validate_tensor_shape(name, loc, dims, None) {
                shape_errors.push(e);
            }
        } else if *required {
            missing_tensors.push(name.clone());
        }
    }

    let mut unexpected_tensors: Vec<String> = multi
        .tensors
        .keys()
        .filter(|k| !known_names.contains(*k))
        .cloned()
        .collect();
    unexpected_tensors.sort();

    let mut gpu_bytes = 0usize;
    let mut host_embed_bytes = 0usize;
    let mut dtype_breakdown: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    for (name, loc) in &multi.tensors {
        if include_inkling_gpu_tensor(name) {
            gpu_bytes += loc.nbytes;
        } else {
            host_embed_bytes += loc.nbytes;
        }
        let e = dtype_breakdown.entry(loc.info.dtype.name()).or_insert((0, 0));
        e.0 += 1;
        e.1 += loc.nbytes;
    }

    Ok(InklingTensorAudit {
        spec,
        expected_count: expected_required,
        present_count,
        missing_tensors,
        unexpected_tensors,
        shape_errors,
        gpu_bytes,
        host_embed_bytes,
        dtype_breakdown,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufBuilder, GgufValue};
    use crate::inkling_engine::INKLING_LOOP_ARCH;
    use std::path::PathBuf;

    /// Builds a tiny synthetic `inkling2_loop` GGUF exercising ALL tensor types
    /// (SWA + Full layers, looped core L2..4, NVFP4 + MXFP8 + ABYSS_Q5_128Z6 + Q8_0 + BF16 + F32).
    fn build_mini_inkling_gguf() -> MultiGgufFile {
        // 6 physical layers, block_size=2, loop_start=2, loop_end=4, num_passes=3,
        // full layers at [1, 3, 5] (Wait: 0,2,4 SWA; 1,3,5 Full!), hidden=128, 4Q/2KV/D=32,
        // d_rel=4, rel_extent=8, swa_window=8, sconv=4, 4 experts top-2, moe_ff=128, vocab=16/14, rank=8.
        let embd = 128usize;
        let n_layers = 6usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let head_dim = 32usize;
        let q_dim = n_head * head_dim; // 128
        let kv_dim = n_head_kv * head_dim; // 64
        let d_rel = 4usize;
        let rel_extent = 8usize;
        let swa_window = 8usize;
        let n_conv = 4usize;
        let n_exp = 4usize;
        let moe_ff = 128usize;
        let rank = 8usize;
        let vocab_pad = 16usize;
        let vocab_unpad = 14usize;

        let mut b = GgufBuilder::new();
        b.add_str("general.architecture", INKLING_LOOP_ARCH);
        b.add_u32("inkling2_loop.embedding_length", embd as u32);
        b.add_u32("inkling2_loop.block_count", n_layers as u32);
        b.add_u32("inkling2_loop.context_length", 1024);
        b.add_u32_array("inkling2_loop.attention.head_count", &[n_head as u32; 6]);
        b.add_u32_array("inkling2_loop.attention.head_count_kv", &[n_head_kv as u32; 6]);
        b.add_u32("inkling2_loop.attention.key_length", head_dim as u32);
        b.add_u32("inkling2_loop.attention.value_length", head_dim as u32);
        b.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6);
        b.add_f32("inkling2_loop.attention.qk_clip", 22.627417);
        b.add_u32("inkling2_loop.attention.relative_length", d_rel as u32);
        b.add_u32("inkling2_loop.attention.relative_extent", rel_extent as u32);
        b.add_f32("inkling2_loop.attention.relative_clip", 8.0);
        b.add_u32("inkling2_loop.attention.log_scale_floor", 8192);
        b.add_f32("inkling2_loop.attention.log_scale_alpha", 0.1);
        b.add_u32("inkling2_loop.attention.sliding_window", swa_window as u32);
        let swa_pat: Vec<GgufValue> = (0..n_layers).map(|i| GgufValue::Bool(i % 2 == 0)).collect();
        b.add_value(
            "inkling2_loop.attention.sliding_window_pattern",
            &GgufValue::Array(swa_pat),
        );
        b.add_u32("inkling2_loop.attn_res.block_size", 2);
        b.add_u32("inkling2_loop.shortconv.l_cache", n_conv as u32);
        b.add_u32("inkling2_loop.expert_count", n_exp as u32);
        b.add_u32("inkling2_loop.expert_used_count", 2);
        b.add_u32("inkling2_loop.expert_feed_forward_length", moe_ff as u32);
        b.add_f32("inkling2_loop.expert_weights_scale", 8.0);
        b.add_f32("inkling2_loop.activation.situ_beta", 4.0);
        b.add_f32("inkling2_loop.activation.situ_linear_beta", 25.0);
        b.add_f32("inkling2_loop.final_logit_softcapping", 30.0);
        b.add_u32("inkling2_loop.vocab_size", vocab_pad as u32);
        b.add_u32("inkling2_loop.vocab_size_unpadded", vocab_unpad as u32);
        b.add_u32("inkling2_loop.loop.start", 2);
        b.add_u32("inkling2_loop.loop.end", 4);
        b.add_u32("inkling2_loop.loop.count", 3);
        b.add_u32("inkling2_loop.loop.gate_rank", rank as u32);
        b.add_value("inkling2_loop.loop.varying", &GgufValue::Bool(false));

        let add_zeros = |b: &mut GgufBuilder, name: &str, dims: &[usize], dt: GgmlType| {
            let n_rows: usize = if dims.len() <= 1 {
                1
            } else {
                dims[1..].iter().copied().product()
            };
            let nbytes = dt.row_bytes(dims[0]) * n_rows;
            b.add_tensor(name, dims, dt, vec![0u8; nbytes]);
        };

        add_zeros(&mut b, "token_embd.weight", &[embd, vocab_pad], GgmlType::Q8_0);
        add_zeros(&mut b, "token_embd_norm.weight", &[embd], GgmlType::F32);
        add_zeros(&mut b, "output_res_query.weight", &[embd], GgmlType::F32);
        add_zeros(&mut b, "output_norm.weight", &[embd], GgmlType::F32);
        add_zeros(&mut b, "output.weight", &[embd, vocab_pad], GgmlType::AbyssQ5_128Z6);

        for i in 0..n_layers {
            let is_swa = i % 2 == 0;
            if i > 0 {
                add_zeros(
                    &mut b,
                    &format!("blk.{i}.attn_res_query.weight"),
                    &[embd, if is_swa { 1 } else { 3 }],
                    GgmlType::F32,
                );
            }
            if is_swa {
                add_zeros(&mut b, &format!("blk.{i}.attn_norm.weight"), &[embd], GgmlType::F32);
            } else {
                add_zeros(&mut b, &format!("blk.{i}.attn_q_inp_norm.weight"), &[embd], GgmlType::F32);
                add_zeros(&mut b, &format!("blk.{i}.attn_k_inp_norm.weight"), &[embd], GgmlType::F32);
                add_zeros(&mut b, &format!("blk.{i}.attn_v_inp_norm.weight"), &[embd], GgmlType::F32);
                add_zeros(&mut b, &format!("blk.{i}.attn_k_conv_proj.weight"), &[embd, n_conv * n_head_kv], GgmlType::BF16);
                add_zeros(&mut b, &format!("blk.{i}.attn_v_conv_proj.weight"), &[embd, n_conv * n_head_kv], GgmlType::BF16);
            }
            add_zeros(&mut b, &format!("blk.{i}.attn_q.weight"), &[embd, q_dim], GgmlType::AbyssQ5_128Z6);
            add_zeros(&mut b, &format!("blk.{i}.attn_k.weight"), &[embd, kv_dim], GgmlType::Q8_0);
            add_zeros(&mut b, &format!("blk.{i}.attn_v.weight"), &[embd, kv_dim], GgmlType::Q8_0);
            add_zeros(&mut b, &format!("blk.{i}.attn_output.weight"), &[q_dim, embd], GgmlType::AbyssQ5_128Z6);
            add_zeros(&mut b, &format!("blk.{i}.attn_gate.weight"), &[embd, q_dim], GgmlType::AbyssQ5_128Z6);
            add_zeros(&mut b, &format!("blk.{i}.attn_q_clip.weight"), &[head_dim, n_head], GgmlType::F32);
            add_zeros(&mut b, &format!("blk.{i}.attn_sink_proj.weight"), &[embd, n_head], GgmlType::BF16);
            add_zeros(&mut b, &format!("blk.{i}.attn_rel.weight"), &[embd, d_rel * n_head], GgmlType::BF16);
            add_zeros(&mut b, &format!("blk.{i}.attn_rel_bias.weight"), &[d_rel, rel_extent], GgmlType::F32);
            add_zeros(&mut b, &format!("blk.{i}.attn_rel_clip.weight"), &[d_rel, n_head], GgmlType::F32);
            add_zeros(&mut b, &format!("blk.{i}.attn_k_conv.weight"), &[n_conv, kv_dim], GgmlType::F32);
            add_zeros(&mut b, &format!("blk.{i}.attn_v_conv.weight"), &[n_conv, kv_dim], GgmlType::F32);
            add_zeros(&mut b, &format!("blk.{i}.attn_post_conv.weight"), &[n_conv, embd], GgmlType::F32);
            add_zeros(&mut b, &format!("blk.{i}.ffn_post_conv.weight"), &[n_conv, embd], GgmlType::F32);
            add_zeros(&mut b, &format!("blk.{i}.ffn_res_query.weight"), &[embd], GgmlType::F32);
            add_zeros(&mut b, &format!("blk.{i}.ffn_norm.weight"), &[embd], GgmlType::F32);
            add_zeros(&mut b, &format!("blk.{i}.ffn_gate_inp.weight"), &[embd, n_exp], GgmlType::BF16);
            add_zeros(&mut b, &format!("blk.{i}.exp_probs_b.bias"), &[n_exp], GgmlType::F32);

            // L0..3 NVFP4 + companion F32 scale, L4..5 MXFP8!
            let moe_dt = if i < 4 { GgmlType::NvFp4 } else { GgmlType::MxFp8 };
            add_zeros(&mut b, &format!("blk.{i}.ffn_gate_up_exps.weight"), &[embd, 2 * moe_ff, n_exp], moe_dt);
            add_zeros(&mut b, &format!("blk.{i}.ffn_down_exps.weight"), &[moe_ff, embd, n_exp], moe_dt);
            if moe_dt == GgmlType::NvFp4 {
                add_zeros(&mut b, &format!("blk.{i}.ffn_gate_up_exps.nvfp4_scale"), &[n_exp], GgmlType::F32);
                add_zeros(&mut b, &format!("blk.{i}.ffn_down_exps.nvfp4_scale"), &[n_exp], GgmlType::F32);
            }

            if (2..4).contains(&i) {
                add_zeros(&mut b, &format!("blk.{i}.loop_msg_query.weight"), &[embd, 4], GgmlType::F32);
                for tag in ["q", "k", "v", "ffn"] {
                    add_zeros(&mut b, &format!("blk.{i}.loop_{tag}_ctrl_down.weight"), &[2 * embd, rank], GgmlType::BF16);
                    add_zeros(&mut b, &format!("blk.{i}.loop_{tag}_ctrl_gain.weight"), &[rank, embd], GgmlType::BF16);
                    add_zeros(&mut b, &format!("blk.{i}.loop_{tag}_ctrl_forget.weight"), &[rank, embd], GgmlType::BF16);
                }
            }
        }

        let gguf = GgufFile::from_bytes(b.build()).unwrap();
        MultiGgufFile::from_shards(vec![gguf], vec![PathBuf::from("mini_inkling.gguf")]).unwrap()
    }

    #[test]
    fn test_inkling_audit_and_host_residency_zero_missing() {
        let multi = build_mini_inkling_gguf();
        let audit = audit_inkling_tensors(&multi).unwrap();
        assert!(audit.missing_tensors.is_empty(), "missing: {:?}", audit.missing_tensors);
        assert!(audit.unexpected_tensors.is_empty(), "unexpected: {:?}", audit.unexpected_tensors);
        assert!(audit.shape_errors.is_empty(), "shape errors: {:?}", audit.shape_errors);
        assert!(audit.dtype_breakdown.contains_key("NVFP4"));
        assert!(audit.dtype_breakdown.contains_key("MXFP8"));
        assert!(audit.dtype_breakdown.contains_key("ABYSS_Q5_128Z6"));

        let weights = InklingWeights::from_multi_gguf_host_only(multi).unwrap();
        assert_eq!(weights.layers.len(), 6);
        assert!(weights.layers[0].attn_res_query.is_none());
        assert!(weights.layers[1].attn_res_query.is_some());
        assert!(weights.layers[0].ffn_gate_up_exps_nvfp4_scale.is_some());
        assert!(weights.layers[4].ffn_gate_up_exps_nvfp4_scale.is_none());
        assert!(weights.layers[1].loop_ctrl.is_none());
        assert!(weights.layers[2].loop_ctrl.is_some());
        assert!(weights.layers[3].loop_ctrl.is_some());
        assert!(weights.layers[4].loop_ctrl.is_none());
        assert_eq!(weights.layers[0].ffn_gate_up_exps.dtype, GgmlType::NvFp4);
        assert_eq!(weights.layers[4].ffn_gate_up_exps.dtype, GgmlType::MxFp8);
    }

    #[test]
    fn test_inkling_audit_real_ud_q4_k_xl_gguf_if_present() {
        let Ok(models_dir) = std::env::var("ABYSS_TEST_MODELS_DIR") else {
            return;
        };
        let path = Path::new(&models_dir).join("inkling-2-mini/gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf");
        if !path.is_file() {
            return;
        }
        let multi = MultiGgufFile::open(&path).unwrap();
        let audit = audit_inkling_tensors(&multi).unwrap();
        assert!(
            audit.missing_tensors.is_empty(),
            "UD-Q4_K_XL missing tensors: {:?}",
            audit.missing_tensors
        );
        assert!(
            audit.unexpected_tensors.is_empty(),
            "UD-Q4_K_XL unexpected tensors: {:?}",
            audit.unexpected_tensors
        );
        assert!(
            audit.shape_errors.is_empty(),
            "UD-Q4_K_XL shape errors: {:?}",
            audit.shape_errors
        );
        assert_eq!(audit.spec.n_layers, 24);
        assert_eq!(audit.spec.n_logical_layers(), 48);
        let weights = InklingWeights::from_multi_gguf_host_only(multi).unwrap();
        assert_eq!(weights.layers.len(), 24);
        assert!(weights.layers[0].ffn_gate_up_exps_nvfp4_scale.is_some());
        assert!(weights.layers[20].ffn_gate_up_exps_nvfp4_scale.is_none());
    }

    #[test]
    fn test_inkling_packed_native_q5_and_q8_gguf_if_present() {
        let Ok(models_dir) = std::env::var("ABYSS_TEST_MODELS_DIR") else {
            return;
        };
        let base = Path::new(&models_dir);
        let oracle_cases = std::env::var("ABYSS_TEST_INKLING_TOKENIZE_ORACLE")
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .map(|oracle_path| {
                let raw = std::fs::read_to_string(oracle_path).unwrap();
                crate::openai_json::parse_json(&raw).unwrap()
            });

        for (rel_path, expected_attn_dt) in [
            (
                "inkling-2-mini/gguf/Inkling-2-Mini-Native-Q5.gguf",
                GgmlType::AbyssQ5_128Z6,
            ),
            (
                "inkling-2-mini/gguf/Inkling-2-Mini-Native-Q8.gguf",
                GgmlType::Q8_0,
            ),
        ] {
            let path = base.join(rel_path);
            let file_path = path.display().to_string();
            if !path.is_file() {
                continue;
            }
            let multi = MultiGgufFile::open(&path).unwrap();
            let audit = audit_inkling_tensors(&multi).unwrap();
            assert!(
                audit.missing_tensors.is_empty(),
                "{} missing: {:?}",
                file_path,
                audit.missing_tensors
            );
            assert!(
                audit.unexpected_tensors.is_empty(),
                "{} unexpected: {:?}",
                file_path,
                audit.unexpected_tensors
            );
            assert!(
                audit.shape_errors.is_empty(),
                "{} shape errors: {:?}",
                file_path,
                audit.shape_errors
            );
            assert_eq!(audit.spec.n_layers, 24);
            assert_eq!(audit.spec.n_logical_layers(), 48);

            // Verify tokenizer embedded in our packed GGUF matches llama.cpp /tokenize oracle 100%!
            let tok = crate::inkling_engine::InklingTokenizer::from_gguf(multi.primary()).unwrap();
            assert_eq!(tok.vocab_size(), 200_058);
            assert_eq!(tok.eos_token_id, 200_006);
            assert_eq!(tok.pad_token_id, 199_999);
            assert_eq!(tok.mask_token_id, 200_056);
            if let Some(ref doc) = oracle_cases {
                for case in doc.get("cases").and_then(|v| v.as_array()).unwrap() {
                    let label = case.get("label").and_then(|v| v.as_str()).unwrap_or("?");
                    let text = case.get("text").and_then(|v| v.as_str()).unwrap();
                    let expected: Vec<u32> = case
                        .get("tokens")
                        .and_then(|v| v.as_array())
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap() as u32)
                        .collect();
                    assert_eq!(
                        tok.encode(text),
                        expected,
                        "{}: GGUF tokenizer mismatch on '{}'",
                        file_path,
                        label
                    );
                }
            }

            let weights = InklingWeights::from_multi_gguf_host_only(multi).unwrap();
            assert_eq!(weights.output_weight.dtype, expected_attn_dt);
            assert_eq!(weights.layers[0].wq.dtype, expected_attn_dt);
            for il in 0..20 {
                assert_eq!(weights.layers[il].ffn_gate_up_exps.dtype, GgmlType::NvFp4);
                assert_eq!(weights.layers[il].ffn_down_exps.dtype, GgmlType::NvFp4);
                assert!(weights.layers[il].ffn_gate_up_exps_nvfp4_scale.is_some());
                assert!(weights.layers[il].ffn_down_exps_nvfp4_scale.is_some());
            }
            for il in 20..24 {
                assert_eq!(weights.layers[il].ffn_gate_up_exps.dtype, GgmlType::MxFp8);
                assert_eq!(weights.layers[il].ffn_down_exps.dtype, GgmlType::MxFp8);
                assert!(weights.layers[il].ffn_gate_up_exps_nvfp4_scale.is_none());
                assert!(weights.layers[il].ffn_down_exps_nvfp4_scale.is_none());
            }
        }
    }

    #[test]
    fn test_inkling_device_slab_plan_alignment_and_eviction() {
        let multi = build_mini_inkling_gguf();
        // Force multi-slab splitting with a small 64 KiB cap to verify alignment & completeness.
        let slabs = plan_device_slabs(&multi, 64 * 1024, &include_inkling_gpu_tensor);
        assert!(slabs.len() >= 2, "expected multiple slabs under 64 KiB cap");
        let mut seen = HashSet::new();
        for slab in &slabs {
            assert_eq!(slab.total_bytes % SLAB_TENSOR_ALIGN, 0);
            let mut prev_end = 0usize;
            for e in &slab.entries {
                assert_eq!(e.slab_offset % SLAB_TENSOR_ALIGN, 0);
                assert!(e.slab_offset >= prev_end);
                assert!(e.slab_offset + e.nbytes <= slab.total_bytes);
                assert_ne!(e.name, "token_embd.weight");
                assert!(seen.insert(e.name.clone()));
                prev_end = e.slab_offset + e.nbytes;
            }
        }
        let expected_gpu_count = multi
            .tensors
            .keys()
            .filter(|k| include_inkling_gpu_tensor(k))
            .count();
        assert_eq!(seen.len(), expected_gpu_count);

        // Verify evictable mmap ranges NEVER overlap token_embd.weight or GGUF header!
        let shard = &multi.shards[0];
        let embd = shard.tensors.get("token_embd.weight").unwrap();
        let embd_s = shard.data_offset + embd.offset;
        let embd_e = embd_s + embd.byte_len;
        let evictable = compute_evictable_mmap_ranges(shard, &include_inkling_gpu_tensor);
        for (ps, pe) in evictable {
            assert_eq!(ps % PAGE_SIZE, 0);
            assert_eq!(pe % PAGE_SIZE, 0);
            assert!(ps >= shard.data_offset);
            assert!(
                pe <= embd_s || ps >= embd_e,
                "evictable range [{}..{}) overlapped token_embd [{}..{})",
                ps, pe, embd_s, embd_e
            );
        }
    }
}
