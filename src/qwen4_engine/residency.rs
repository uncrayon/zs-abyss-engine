//! Weight residency, zero-copy UMA registration / optional `hipMalloc` slab loader,
//! GPU-resident token & PLE tables (plus NVMe-lazy host `PleTable` fallback), and flat
//! pre-resolved tensor tables for `Qwen4-35B-A3B` (`qwen4moe`).
//!
//! Design invariants:
//! 1. **100% Isolated**: Zero edits to `qwen38_engine`, `flash_next_engine`, or `inkling_engine`.
//! 2. **Strict Drop Order**: `GpuResidencyGuard` is declared ABOVE `MultiGgufFile` inside
//!    `GpuResidentMultiGguf`, guaranteeing `hipDeviceSynchronize()` -> `hipFree()` /
//!    reverse-order `hipHostUnregister()` -> `munmap()`.
//! 3. **Zero-Copy Default + Single-HIP-Graph GPU PLE**: By default, `mmap(RO)` shards are
//!    registered in 32 MiB `hipHostRegister(Mapped | ReadOnly)` chunks, including BOTH
//!    `token_embd.weight` AND `per_layer_token_embd.weight` when UMA RAM headroom allows
//!    (>= 8 GiB `MemAvailable`), enabling ONE single full-40L replayable HIP Graph with
//!    zero mid-pass host syncs.
//! 4. **Optional `ABYSS_QWEN4_SLABS=1`**: Packs GPU tensors into `<= 4 GiB` 256B-aligned
//!    `hipMalloc` slabs via 32 MiB double-buffered pinned H2D staging and evicts copied
//!    GPU-only mmap pages via `madvise(MADV_DONTNEED)`.
//! 5. **Optional `ABYSS_QWEN4_PLE_NVME=1`**: Excludes `per_layer_token_embd.weight` from
//!    GPU registration/slabs, applies `MADV_RANDOM`, and serves PLE lookups lazily on CPU.

#![allow(dead_code)]

#[cfg(abyss_rocm)]
use crate::gguf::BackingStore;
use crate::gguf::{GgufFile, MultiGgufFile, ShardTensorLoc};
use crate::qwen4_engine::Qwen4Spec;
use crate::quant::{dequantize_iq4_nl_row, dequantize_row_to_f32, fp16_to_f32, GgmlType};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::path::Path;

pub const PAGE_SIZE: usize = 4096;
pub const REGISTER_CHUNK_BYTES: usize = 32 * 1024 * 1024;
pub const SLAB_TENSOR_ALIGN: usize = 256;
pub const MAX_DEVICE_SLAB_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GiB max per hipMalloc slab
#[cfg(abyss_rocm)]
const H2D_STAGE_BYTES: usize = 32 * 1024 * 1024;
const MIN_MEM_AVAILABLE_HEADROOM_BYTES: usize = 8 * 1024 * 1024 * 1024; // 8 GiB safety margin

#[cfg(all(abyss_rocm, target_os = "linux"))]
const MADV_DONTNEED: i32 = 4;

#[cfg(all(abyss_rocm, target_os = "linux"))]
extern "C" {
    fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
}

#[cfg(abyss_rocm)]
use crate::qwen4_engine::ffi::{
    hipDeviceSynchronize, hipFree, hipHostGetDevicePointer, hipHostRegister, hipHostUnregister,
    hipMalloc, hipMemcpyAsync, HipEvent, HipStream, PinnedBuf, HIP_HOST_REGISTER_MAPPED,
    HIP_HOST_REGISTER_READ_ONLY, HIP_MEMCPY_HOST_TO_DEVICE,
};

#[inline]
pub fn align_up(v: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (v + align - 1) & !(align - 1)
}

#[inline]
pub fn align_down(v: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    v & !(align - 1)
}

/// Reads Linux `/proc/meminfo` `MemAvailable` in bytes (returns `None` on non-Linux).
pub fn read_mem_available_bytes() -> Option<usize> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

fn check_mem_available_guard() -> Result<(), String> {
    if let Some(avail) = read_mem_available_bytes() {
        if avail < MIN_MEM_AVAILABLE_HEADROOM_BYTES {
            return Err(format!(
                "Host MemAvailable ({:.2} GiB) dropped below {:.2} GiB safety guard",
                avail as f64 / (1024.0 * 1024.0 * 1024.0),
                MIN_MEM_AVAILABLE_HEADROOM_BYTES as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
    }
    Ok(())
}

/// Environment/CLI overrides for Qwen4 weight residency.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4ResidencyOptions {
    /// Use `<= 4 GiB` `hipMalloc` slabs + `MADV_DONTNEED` instead of default zero-copy `hipHostRegister`.
    pub use_slabs: bool,
    /// Keep `per_layer_token_embd.weight` NVMe-lazy on host instead of GPU-resident (2-part HIP Graph).
    pub ple_nvme: bool,
    /// When `ple_nvme == true`, optionally prefault PLE pages into host RAM page cache.
    pub ple_in_ram: bool,
}

impl Default for Qwen4ResidencyOptions {
    fn default() -> Self {
        Self::from_env()
    }
}

impl Qwen4ResidencyOptions {
    pub fn from_env() -> Self {
        let env_bool = |k: &str| {
            std::env::var(k)
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
        };
        Self {
            use_slabs: env_bool("ABYSS_QWEN4_SLABS"),
            ple_nvme: env_bool("ABYSS_QWEN4_PLE_NVME"),
            ple_in_ram: env_bool("ABYSS_QWEN4_PLE_IN_RAM"),
        }
    }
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

/// Plans page-aligned contiguous GPU-registered byte ranges per shard for all included tensors,
/// while strictly excluding every byte belonging to excluded tensors (e.g. NVMe-lazy PLE).
pub fn plan_gpu_spans<F>(
    multi: &MultiGgufFile,
    include_tensor: &F,
) -> Vec<Vec<(usize, usize)>>
where
    F: Fn(&str) -> bool,
{
    let mut per_shard: Vec<Vec<(usize, usize)>> = vec![Vec::new(); multi.shards.len()];
    for (shard_idx, shard) in multi.shards.iter().enumerate() {
        let file_len = shard.store.byte_len();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (name, info) in &shard.tensors {
            if info.byte_len == 0 || !include_tensor(name) {
                continue;
            }
            let s = align_down(shard.data_offset + info.offset, PAGE_SIZE);
            let e = align_up(shard.data_offset + info.offset + info.byte_len, PAGE_SIZE)
                .min(file_len);
            if e > s {
                ranges.push((s, e));
            }
        }
        if ranges.is_empty() {
            continue;
        }
        ranges.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (s, e) in ranges {
            if let Some(last) = merged.last_mut() {
                // Merge touching or overlapping ranges (or tiny <= 64 KiB alignment gaps)
                if s <= last.1.saturating_add(64 * 1024) {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        // Carve out any excluded tensor pages if they accidentally fell into a merged gap
        let mut excluded: Vec<(usize, usize)> = Vec::new();
        for (name, info) in &shard.tensors {
            if info.byte_len == 0 || include_tensor(name) {
                continue;
            }
            let s = align_down(shard.data_offset + info.offset, PAGE_SIZE);
            let e = align_up(shard.data_offset + info.offset + info.byte_len, PAGE_SIZE)
                .min(file_len);
            if e > s {
                excluded.push((s, e));
            }
        }
        if !excluded.is_empty() {
            let mut safe = merged;
            for (xs, xe) in excluded {
                let mut next = Vec::with_capacity(safe.len());
                for (s, e) in safe {
                    if xe <= s || xs >= e {
                        next.push((s, e));
                    } else {
                        if xs > s {
                            next.push((s, xs));
                        }
                        if xe < e {
                            next.push((xe, e));
                        }
                    }
                }
                safe = next;
            }
            merged = safe;
        }
        per_shard[shard_idx] = merged;
    }
    per_shard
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

/// Computes strictly safe 4 KiB page ranges `[start, end)` inside `shard` belonging ONLY to
/// copied GPU tensors so `madvise(MADV_DONTNEED)` drops file-backed RSS safely after H2D copy.
pub fn compute_evictable_mmap_ranges<F>(
    shard: &GgufFile,
    include_tensor: &F,
) -> Vec<(usize, usize)>
where
    F: Fn(&str) -> bool,
{
    let file_len = shard.store.byte_len();
    let mut forbidden: Vec<(usize, usize)> = Vec::new();
    let hdr_end = align_up(shard.data_offset, PAGE_SIZE).min(file_len);
    if hdr_end > 0 {
        forbidden.push((0, hdr_end));
    }
    let mut gpu_ranges: Vec<(usize, usize)> = Vec::new();
    for (name, info) in &shard.tensors {
        if info.byte_len == 0 {
            continue;
        }
        let s = shard.data_offset + info.offset;
        let e = (s + info.byte_len).min(file_len);
        if include_tensor(name) {
            let ps = align_up(s, PAGE_SIZE);
            let pe = align_down(e, PAGE_SIZE);
            if pe > ps {
                gpu_ranges.push((ps, pe));
            }
        } else {
            let ps = align_down(s, PAGE_SIZE);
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
    gpu_token_embd: bool,
    gpu_ple: bool,
}

unsafe impl Send for GpuResidencyGuard {}
unsafe impl Sync for GpuResidencyGuard {}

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

#[derive(Debug, Clone)]
pub struct Qwen4ResidencySummary {
    pub total_gpu_bytes: usize,
    pub total_host_only_bytes: usize,
    pub is_device_local_slabs: bool,
    pub slab_count: usize,
    pub registered_chunk_count: usize,
    pub read_only_flag_used: bool,
    pub gpu_token_embd: bool,
    pub gpu_ple: bool,
    pub has_mtp: bool,
}

pub struct GpuResidentMultiGguf {
    // CRITICAL DROP ORDER: `guard` MUST remain declared ABOVE `multi`!
    // Rust drops struct fields in declaration order, ensuring all GPU handles/registrations
    // are synchronized and released BEFORE `MultiGgufFile` unmaps the underlying files.
    guard: GpuResidencyGuard,
    multi: MultiGgufFile,
}

impl GpuResidentMultiGguf {
    /// Opens a single or sharded GGUF and registers/loads GPU weights according to `opts`.
    pub fn open_with_options(
        path: &Path,
        spec: &Qwen4Spec,
        mut opts: Qwen4ResidencyOptions,
    ) -> Result<Self, String> {
        let multi = MultiGgufFile::open(path)?;

        // Check UMA RAM headroom before GPU-registering the large PLE table (~12–27 GiB)
        let ple_bytes = multi
            .get_tensor("per_layer_token_embd.weight")
            .map(|loc| loc.nbytes)
            .unwrap_or(0);
        let non_ple_bytes: usize = multi
            .tensors
            .iter()
            .filter(|(name, _)| name.as_str() != "per_layer_token_embd.weight")
            .map(|(_, loc)| loc.nbytes)
            .sum();

        if spec.has_ple() && !opts.ple_nvme && ple_bytes > 0 {
            if let Some(avail) = read_mem_available_bytes() {
                let needed = non_ple_bytes
                    .saturating_add(ple_bytes)
                    .saturating_add(MIN_MEM_AVAILABLE_HEADROOM_BYTES);
                if needed > avail {
                    eprintln!(
                        "[qwen4] MemAvailable {:.1} GiB < {:.1} GiB needed for GPU PLE; auto-falling back to ABYSS_QWEN4_PLE_NVME=1",
                        avail as f64 / (1024.0 * 1024.0 * 1024.0),
                        needed as f64 / (1024.0 * 1024.0 * 1024.0),
                    );
                    opts.ple_nvme = true;
                }
            }
        }

        let gpu_ple = spec.has_ple() && !opts.ple_nvme && ple_bytes > 0;
        let gpu_token_embd = true;

        let include_tensor = |name: &str| -> bool {
            if name == "per_layer_token_embd.weight" {
                return gpu_ple;
            }
            if name == "token_embd.weight" {
                return gpu_token_embd;
            }
            true
        };

        #[cfg(abyss_rocm)]
        {
            let guard = if opts.use_slabs {
                Self::load_device_slabs(&multi, &include_tensor, gpu_token_embd, gpu_ple)?
            } else {
                Self::register_zero_copy(&multi, &include_tensor, gpu_token_embd, gpu_ple)?
            };
            Ok(Self { guard, multi })
        }

        #[cfg(not(abyss_rocm))]
        {
            let _ = (&include_tensor, opts);
            let guard = GpuResidencyGuard {
                registered_chunks: Vec::new(),
                spans: vec![Vec::new(); multi.shards.len()],
                device_slabs: Vec::new(),
                tensor_dev_ptrs: HashMap::new(),
                is_device_local: false,
                read_only_used: false,
                total_registered_bytes: 0,
                gpu_token_embd: false,
                gpu_ple: false,
            };
            Ok(Self { guard, multi })
        }
    }

    /// Opens a standalone GGUF (e.g. DFlash2 drafter) and zero-copy registers all matching tensors.
    pub fn open_and_register<P, F>(path: P, include_tensor: F) -> Result<Self, String>
    where
        P: AsRef<Path>,
        F: Fn(&str) -> bool,
    {
        let multi = MultiGgufFile::open(path.as_ref())?;
        #[cfg(abyss_rocm)]
        {
            let guard = Self::register_zero_copy(&multi, &include_tensor, false, false)?;
            Ok(Self { guard, multi })
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = include_tensor;
            let guard = GpuResidencyGuard {
                registered_chunks: Vec::new(),
                spans: vec![Vec::new(); multi.shards.len()],
                device_slabs: Vec::new(),
                tensor_dev_ptrs: HashMap::new(),
                is_device_local: false,
                read_only_used: false,
                total_registered_bytes: 0,
                gpu_token_embd: false,
                gpu_ple: false,
            };
            Ok(Self { guard, multi })
        }
    }

    /// Host-only opener for CPU unit tests (zero HIP calls).
    pub fn open_host_only(path: &Path) -> Result<Self, String> {
        let multi = MultiGgufFile::open(path)?;
        let guard = GpuResidencyGuard {
            registered_chunks: Vec::new(),
            spans: vec![Vec::new(); multi.shards.len()],
            device_slabs: Vec::new(),
            tensor_dev_ptrs: HashMap::new(),
            is_device_local: false,
            read_only_used: false,
            total_registered_bytes: 0,
            gpu_token_embd: false,
            gpu_ple: false,
        };
        Ok(Self { guard, multi })
    }

    #[cfg(abyss_rocm)]
    fn register_zero_copy<F>(
        multi: &MultiGgufFile,
        include_tensor: &F,
        gpu_token_embd: bool,
        gpu_ple: bool,
    ) -> Result<GpuResidencyGuard, String>
    where
        F: Fn(&str) -> bool,
    {
        let span_plans = plan_gpu_spans(multi, include_tensor);
        let mut guard = GpuResidencyGuard {
            registered_chunks: Vec::new(),
            spans: vec![Vec::new(); multi.shards.len()],
            device_slabs: Vec::new(),
            tensor_dev_ptrs: HashMap::new(),
            is_device_local: false,
            read_only_used: true,
            total_registered_bytes: 0,
            gpu_token_embd,
            gpu_ple,
        };

        let mut try_ro = true;
        for (shard_idx, ranges) in span_plans.into_iter().enumerate() {
            let shard = &multi.shards[shard_idx];
            if !matches!(shard.store, BackingStore::Mmap { .. }) {
                return Err(format!(
                    "Shard {} is not mmap-backed; zero-copy registration requires mmap",
                    shard_idx
                ));
            }
            let base_ptr = shard.store.base_ptr() as usize;
            for (span_start, span_end) in ranges {
                let mut cur = span_start;
                while cur < span_end {
                    let chunk_end = (cur + REGISTER_CHUNK_BYTES).min(span_end);
                    let chunk_len = chunk_end - cur;
                    let host_addr = base_ptr + cur;
                    let mut flags = HIP_HOST_REGISTER_MAPPED
                        | if try_ro { HIP_HOST_REGISTER_READ_ONLY } else { 0 };
                    let mut rc = unsafe {
                        hipHostRegister(host_addr as *mut c_void, chunk_len, flags)
                    };
                    if rc != 0 && try_ro {
                        try_ro = false;
                        guard.read_only_used = false;
                        flags = HIP_HOST_REGISTER_MAPPED;
                        rc = unsafe {
                            hipHostRegister(host_addr as *mut c_void, chunk_len, flags)
                        };
                    }
                    if rc != 0 {
                        return Err(format!(
                            "hipHostRegister failed on shard {} [{:#x}..{:#x}] ({} B): HIP error {}",
                            shard_idx, cur, chunk_end, chunk_len, rc
                        ));
                    }
                    guard.registered_chunks.push(host_addr);
                    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
                    let ptr_rc = unsafe {
                        hipHostGetDevicePointer(&mut dev_ptr, host_addr as *mut c_void, 0)
                    };
                    if ptr_rc != 0 || dev_ptr.is_null() {
                        return Err(format!(
                            "hipHostGetDevicePointer failed on shard {} offset {:#x}: HIP error {}",
                            shard_idx, cur, ptr_rc
                        ));
                    }
                    guard.spans[shard_idx].push(MappedShardSpan {
                        shard_idx,
                        file_start: cur,
                        file_end: chunk_end,
                        host_start: host_addr,
                        dev_start: dev_ptr as usize,
                    });
                    guard.total_registered_bytes += chunk_len;
                    cur = chunk_end;
                }
            }
        }
        Ok(guard)
    }

    #[cfg(abyss_rocm)]
    fn load_device_slabs<F>(
        multi: &MultiGgufFile,
        include_tensor: &F,
        gpu_token_embd: bool,
        gpu_ple: bool,
    ) -> Result<GpuResidencyGuard, String>
    where
        F: Fn(&str) -> bool,
    {
        let plans = plan_device_slabs(multi, MAX_DEVICE_SLAB_BYTES, include_tensor);
        let mut guard = GpuResidencyGuard {
            registered_chunks: Vec::new(),
            spans: vec![Vec::new(); multi.shards.len()],
            device_slabs: Vec::with_capacity(plans.len()),
            tensor_dev_ptrs: HashMap::with_capacity(multi.tensors.len()),
            is_device_local: true,
            read_only_used: false,
            total_registered_bytes: 0,
            gpu_token_embd,
            gpu_ple,
        };

        let stream = HipStream::new()?;
        let mut stage = [
            PinnedBuf::<u8>::alloc(H2D_STAGE_BYTES)?,
            PinnedBuf::<u8>::alloc(H2D_STAGE_BYTES)?,
        ];
        let ev = [HipEvent::new()?, HipEvent::new()?];
        let mut ev_recorded = [false, false];
        let mut slot = 0usize;

        for plan in &plans {
            let mut raw_ptr: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { hipMalloc(&mut raw_ptr, plan.total_bytes) };
            if rc != 0 || raw_ptr.is_null() {
                return Err(format!(
                    "hipMalloc failed for Qwen4 slab ({:.2} GiB): HIP error {}",
                    plan.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    rc
                ));
            }
            guard.device_slabs.push(raw_ptr);
            guard.total_registered_bytes += plan.total_bytes;

            let slab_base = raw_ptr as usize;
            for entry in &plan.entries {
                let shard = &multi.shards[entry.shard_idx];
                let src_base = unsafe { shard.store.base_ptr().add(entry.file_offset) };
                let dst_base = slab_base + entry.slab_offset;
                guard.tensor_dev_ptrs.insert(entry.name.clone(), dst_base);

                let mut off = 0usize;
                while off < entry.nbytes {
                    let chunk = (entry.nbytes - off).min(H2D_STAGE_BYTES);
                    if ev_recorded[slot] {
                        ev[slot].sync()?;
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_base.add(off),
                            stage[slot].as_mut_slice().as_mut_ptr(),
                            chunk,
                        );
                        let copy_rc = hipMemcpyAsync(
                            (dst_base + off) as *mut c_void,
                            stage[slot].as_slice().as_ptr() as *const c_void,
                            chunk,
                            HIP_MEMCPY_HOST_TO_DEVICE,
                            stream.raw(),
                        );
                        if copy_rc != 0 {
                            return Err(format!(
                                "hipMemcpyAsync failed copying '{}' ({} B): HIP error {}",
                                entry.name, chunk, copy_rc
                            ));
                        }
                    }
                    ev[slot].record(&stream)?;
                    ev_recorded[slot] = true;
                    slot ^= 1;
                    off += chunk;
                }
            }
        }
        stream.sync()?;

        // Evict strictly GPU-only copied mmap pages so host RSS does not double
        #[cfg(target_os = "linux")]
        for shard in &multi.shards {
            if !matches!(shard.store, BackingStore::Mmap { .. }) {
                continue;
            }
            let base = shard.store.base_ptr();
            for (s, e) in compute_evictable_mmap_ranges(shard, include_tensor) {
                unsafe {
                    let _ = madvise(base.add(s) as *mut c_void, e - s, MADV_DONTNEED);
                }
            }
        }

        Ok(guard)
    }

    pub fn multi(&self) -> &MultiGgufFile {
        &self.multi
    }

    pub fn gpu_token_embd(&self) -> bool {
        self.guard.gpu_token_embd
    }

    pub fn gpu_ple(&self) -> bool {
        self.guard.gpu_ple
    }

    pub fn is_device_local(&self) -> bool {
        self.guard.is_device_local
    }

    pub fn summary(&self, has_mtp: bool) -> Qwen4ResidencySummary {
        let total_model_bytes: usize = self.multi.tensors.values().map(|l| l.nbytes).sum();
        let total_host_only_bytes =
            total_model_bytes.saturating_sub(self.guard.total_registered_bytes);
        Qwen4ResidencySummary {
            total_gpu_bytes: self.guard.total_registered_bytes,
            total_host_only_bytes,
            is_device_local_slabs: self.guard.is_device_local,
            slab_count: self.guard.device_slabs.len(),
            registered_chunk_count: self.guard.registered_chunks.len(),
            read_only_flag_used: self.guard.read_only_used,
            gpu_token_embd: self.guard.gpu_token_embd,
            gpu_ple: self.guard.gpu_ple,
            has_mtp,
        }
    }

    /// Resolves a GPU-resident tensor pointer (zero allocations in hot loop).
    pub fn resolve_gpu_tensor(&self, name: &str) -> Result<GpuTensor, String> {
        let loc = self
            .multi
            .get_tensor(name)
            .ok_or_else(|| format!("Missing required Qwen4 tensor '{}'", name))?;
        self.resolve_gpu_tensor_loc(name, loc)
    }

    /// Resolves a GPU-resident tensor pointer with strict dimension & optional dtype validation.
    pub fn resolve_tensor(
        &self,
        name: &str,
        expected_dims: &[usize],
        expected_dtype: Option<GgmlType>,
    ) -> Result<GpuTensor, String> {
        let t = self.resolve_gpu_tensor(name)?;
        if t.dims_slice() != expected_dims {
            return Err(format!(
                "Tensor '{}' dims {:?} != expected {:?}",
                name,
                t.dims_slice(),
                expected_dims
            ));
        }
        if let Some(dt) = expected_dtype {
            if t.dtype != dt {
                return Err(format!(
                    "Tensor '{}' expected dtype {:?}, got {:?}",
                    name, dt, t.dtype
                ));
            }
        }
        Ok(t)
    }

    /// Resolves the first matching tensor name from `candidates` (supports naming aliases).
    pub fn resolve_gpu_tensor_any(&self, candidates: &[String]) -> Result<GpuTensor, String> {
        for name in candidates {
            if let Some(loc) = self.multi.get_tensor(name) {
                return self.resolve_gpu_tensor_loc(name, loc);
            }
        }
        Err(format!(
            "Missing required Qwen4 tensor (tried {:?})",
            candidates
        ))
    }

    fn resolve_gpu_tensor_loc(&self, name: &str, loc: &ShardTensorLoc) -> Result<GpuTensor, String> {
        let shard = &self.multi.shards[loc.shard_idx];
        let host_ptr = unsafe { shard.store.base_ptr().add(loc.data_offset) };
        let dev_ptr: *const c_void = if self.guard.is_device_local {
            match self.guard.tensor_dev_ptrs.get(name) {
                Some(&addr) => addr as *const c_void,
                None => {
                    return Err(format!(
                        "Tensor '{}' was not copied into any Qwen4 device slab",
                        name
                    ));
                }
            }
        } else if !self.guard.spans[loc.shard_idx].is_empty() {
            let start = loc.data_offset;
            let end = start + loc.nbytes;
            let spans = &self.guard.spans[loc.shard_idx];
            // A tensor can straddle 32 MiB hipHostRegister chunks; the virtual device address
            // space on Strix Halo UMA is contiguous across adjacent registered chunks, so we
            // verify full coverage and compute `dev_start + (start - file_start)` from the first
            // covering span.
            let mut first_dev: Option<usize> = None;
            let mut covered_until = start;
            for sp in spans {
                if sp.file_end <= covered_until {
                    continue;
                }
                if sp.file_start > covered_until {
                    break;
                }
                if first_dev.is_none() {
                    first_dev = Some(sp.dev_start + (start - sp.file_start));
                }
                covered_until = sp.file_end.min(end);
                if covered_until >= end {
                    break;
                }
            }
            if covered_until < end || first_dev.is_none() {
                return Err(format!(
                    "Tensor '{}' [shard {} {:#x}..{:#x}] not fully covered by GPU spans",
                    name, loc.shard_idx, start, end
                ));
            }
            first_dev.unwrap() as *const c_void
        } else {
            // Host-only mode (CPU unit tests)
            host_ptr as *const c_void
        };

        let mut dims = [0usize; 4];
        let n_dims = loc.info.dims.len().min(4);
        for i in 0..n_dims {
            dims[i] = loc.info.dims[i];
        }

        Ok(GpuTensor {
            dev_ptr,
            host_ptr,
            dtype: loc.info.dtype,
            dims,
            n_dims,
            nbytes: loc.nbytes,
            shard_idx: loc.shard_idx,
        })
    }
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
    /// Present for `hc_attn` and `hc_ffn`; `None` for final `output_hc` / `mtp.output_hc`.
    pub inject: Option<GpuTensor>,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4DeltaNetTensors {
    pub deltanet_idx: usize,
    pub attn_qkv: GpuTensor,
    pub attn_gate: GpuTensor,
    pub ssm_conv1d: GpuTensor,
    pub ssm_dt_bias: GpuTensor,
    pub ssm_a: GpuTensor,
    pub ssm_beta: GpuTensor,
    pub ssm_alpha: GpuTensor,
    /// RAW 1-centered `RMSNormGated` gamma (NEVER pre-folded 1+w!).
    pub ssm_norm: GpuTensor,
    pub ssm_out: GpuTensor,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4QsaTensors {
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
pub enum Qwen4AttnKind {
    DeltaNet(Qwen4DeltaNetTensors),
    Qsa(Qwen4QsaTensors),
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4PleLayerTensors {
    pub ple_key: GpuTensor,
    pub ple_value: GpuTensor,
    pub ple_norm_key: GpuTensor,
    pub ple_norm_query: GpuTensor,
    pub ple_norm_conv: GpuTensor,
    pub ple_conv1d: GpuTensor,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4MoeTensors {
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
pub struct Qwen4LayerWeights {
    pub layer_idx: usize,
    pub hc_attn: HcModuleTensors,
    pub attn: Qwen4AttnKind,
    pub ple: Option<Qwen4PleLayerTensors>,
    pub hc_ffn: HcModuleTensors,
    pub moe: Qwen4MoeTensors,
}

/// All 31 tensors for Native 1-Layer Multi-Token Prediction (`mtp.*`).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MtpWeights {
    pub pre_fc_norm_embedding: GpuTensor, // [embd] F32 (pre-folded 1+w)
    pub pre_fc_norm_hidden: GpuTensor,    // [hc_dim] F32 (pre-folded 1+w, ungrouped 8192 norm!)
    pub fc_embedding: GpuTensor,          // [embd, embd]
    pub fc_hidden: GpuTensor,             // [embd, embd]
    pub hc_attn: HcModuleTensors,
    pub qsa: Qwen4QsaTensors,
    pub hc_ffn: HcModuleTensors,
    pub moe: Qwen4MoeTensors,
    pub output_hc: HcModuleTensors,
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
    pub fn from_multi_gguf(multi: &MultiGgufFile, spec: &Qwen4Spec) -> Result<Self, String> {
        let loc = multi
            .get_tensor("token_embd.weight")
            .ok_or_else(|| "Missing 'token_embd.weight'".to_string())?;
        if loc.info.dims.len() != 2 || loc.info.dims[0] != spec.embd {
            return Err(format!(
                "Unexpected 'token_embd.weight' dims {:?}: expected [{}, vocab]",
                loc.info.dims, spec.embd
            ));
        }
        let n_vocab = loc.info.dims[1];
        let row_bytes = loc.info.dtype.row_bytes(spec.embd);
        let expected_bytes = row_bytes
            .checked_mul(n_vocab)
            .ok_or_else(|| "token_embd byte size overflow".to_string())?;
        if loc.nbytes != expected_bytes {
            return Err(format!(
                "token_embd.weight byte length mismatch: header={} expected={}",
                loc.nbytes, expected_bytes
            ));
        }
        let shard = &multi.shards[loc.shard_idx];
        let host_ptr = unsafe { shard.store.base_ptr().add(loc.data_offset) };
        Ok(Self {
            host_ptr,
            byte_len: loc.nbytes,
            row_bytes,
            dtype: loc.info.dtype,
            n_embd: spec.embd,
            n_vocab,
            shard_idx: loc.shard_idx,
        })
    }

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

/// Host NVMe-backed lazy (or optional RAM-prefaulted) PLE N-gram table fallback
/// used when `ABYSS_QWEN4_PLE_NVME=1` (or auto-fallback on low-RAM hosts).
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
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub ple_in_ram: bool,
}

unsafe impl Send for PleTable {}
unsafe impl Sync for PleTable {}

impl PleTable {
    pub fn from_multi_gguf(
        multi: &MultiGgufFile,
        spec: &Qwen4Spec,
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
            let _ = shard.store.madvise_willneed_range(loc.data_offset, loc.nbytes);
            const PREFAULT_CHECK_STRIDE: usize = 256 * 1024 * 1024;
            let mut off = 0usize;
            let mut acc: u8 = 0;
            while off < loc.nbytes {
                if off % PREFAULT_CHECK_STRIDE == 0 {
                    check_mem_available_guard()?;
                }
                acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(host_ptr.add(off)) });
                off += PAGE_SIZE;
            }
            std::hint::black_box(acc);
            let _ = shard.store.madvise_random_range(loc.data_offset, loc.nbytes);
        } else {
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
        })
    }

    #[inline]
    pub fn total_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Exact match to `ple_compute_row_id` in `kernels/qwen4_ops.hip` and HF `modeling_qwen4_moe.py:839`.
    #[inline]
    pub fn hash_token_rows(
        &self,
        t0: u32,
        prev_newest_first: &[Option<u32>],
        out_rows: &mut [u64],
    ) {
        debug_assert_eq!(out_rows.len(), self.n_heads);
        let eos = self.eos_token_id as u64;
        let n_gram = self.ngram_size;
        let per_gram = self.heads_per_ngram;

        let mut ctx = [eos; 8];
        ctx[0] = t0 as u64;
        let mut cut = false;
        for s in 1..n_gram {
            let t = if cut {
                None
            } else {
                prev_newest_first.get(s - 1).copied().flatten()
            };
            match t {
                Some(tok) if tok != self.eos_token_id => ctx[s] = tok as u64,
                _ => {
                    cut = true;
                    ctx[s] = eos;
                }
            }
        }

        let mut mixed = ctx[0].wrapping_mul(self.layer_multipliers[0]);
        for n in 2..=n_gram {
            mixed ^= ctx[n - 1].wrapping_mul(self.layer_multipliers[n - 1]);
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h = base + g;
                let vsz = self.head_vocab_sizes[h];
                let off = self.head_offsets[h];
                out_rows[h] = if vsz > 0 { (mixed % vsz) + off } else { off };
            }
        }
    }

    /// Gathers PLE embeddings for a contiguous token sequence preceded by `prev_oldest_first`
    /// (`[t_{-2}, t_{-1}]`) directly into `dst [tokens.len() * total_dim]`.
    pub fn gather_sequence_into(
        &self,
        prev_oldest_first: &[u32],
        tokens: &[u32],
        dst: &mut [f32],
    ) {
        let total_dim = self.total_dim();
        debug_assert!(dst.len() >= tokens.len() * total_dim);
        let raw_table = unsafe { std::slice::from_raw_parts(self.host_ptr, self.byte_len) };
        let n_prev = self.ngram_size.saturating_sub(1);
        let p_len = prev_oldest_first.len();
        let mut prev_buf = [None; 8];
        let mut row_ids = vec![0u64; self.n_heads];

        for (i, &tok) in tokens.iter().enumerate() {
            for s in 1..=n_prev {
                prev_buf[s - 1] = if i >= s {
                    Some(tokens[i - s])
                } else {
                    let back = s - i;
                    if back <= p_len {
                        Some(prev_oldest_first[p_len - back])
                    } else {
                        None
                    }
                };
            }
            self.hash_token_rows(tok, &prev_buf[..n_prev], &mut row_ids);
            let tok_dst = &mut dst[i * total_dim..(i + 1) * total_dim];
            self.decode_rows_into(raw_table, &row_ids, tok_dst);
        }
    }

    /// Gathers PLE embeddings for a single token given its `prev_oldest_first` history.
    pub fn gather_single_into(&self, prev_oldest_first: &[u32], tok: u32, dst: &mut [f32]) {
        self.gather_sequence_into(prev_oldest_first, &[tok], dst);
    }

    fn decode_rows_into(&self, raw_table: &[u8], row_ids: &[u64], dst: &mut [f32]) {
        let hd = self.head_dim;
        let rb = self.row_bytes;
        let max_row = self.n_rows - 1;
        for (h, &rid) in row_ids.iter().enumerate() {
            let r = (rid as usize).min(max_row);
            let src = &raw_table[r * rb..(r + 1) * rb];
            let out = &mut dst[h * hd..(h + 1) * hd];
            match self.dtype {
                GgmlType::IQ4_NL => dequantize_iq4_nl_row(src, out),
                GgmlType::Q8_0 => {
                    let n_blocks = hd / 32;
                    for b in 0..n_blocks {
                        let blk = &src[b * 34..(b + 1) * 34];
                        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let qs = &blk[2..34];
                        let o = &mut out[b * 32..(b + 1) * 32];
                        for j in 0..32 {
                            o[j] = (qs[j] as i8 as f32) * d;
                        }
                    }
                }
                other => dequantize_row_to_f32(src, other, hd, 1.0, out),
            }
        }
    }
}

/// Complete pre-resolved flat weight table for `Qwen4-35B-A3B` (0 `HashMap` lookups in hot loop).
pub struct Qwen4Weights {
    pub spec: Qwen4Spec,
    pub layers: Vec<Qwen4LayerWeights>,
    pub output_hc: HcModuleTensors,
    pub output_weight: GpuTensor,
    pub token_embd_gpu: Option<GpuTensor>,
    pub token_embd_host: HostEmbeddingTable,
    pub ple_gpu: Option<GpuTensor>,
    pub ple_table_host: Option<PleTable>,
    pub mtp: Option<Qwen4MtpWeights>,
    pub resident: GpuResidentMultiGguf,
}

impl Qwen4Weights {
    pub fn load(
        path: &Path,
        spec: Qwen4Spec,
        opts: Qwen4ResidencyOptions,
    ) -> Result<Self, String> {
        let resident = GpuResidentMultiGguf::open_with_options(path, &spec, opts)?;
        Self::from_resident(resident, spec, opts)
    }

    pub fn load_host_only(path: &Path, spec: Qwen4Spec) -> Result<Self, String> {
        let resident = GpuResidentMultiGguf::open_host_only(path)?;
        let opts = Qwen4ResidencyOptions {
            use_slabs: false,
            ple_nvme: true,
            ple_in_ram: false,
        };
        Self::from_resident(resident, spec, opts)
    }

    fn from_resident(
        resident: GpuResidentMultiGguf,
        spec: Qwen4Spec,
        opts: Qwen4ResidencyOptions,
    ) -> Result<Self, String> {
        let multi = resident.multi();
        let token_embd_host = HostEmbeddingTable::from_multi_gguf(multi, &spec)?;
        let token_embd_gpu = if resident.gpu_token_embd() {
            Some(resident.resolve_gpu_tensor("token_embd.weight")?)
        } else {
            None
        };

        let ple_gpu = if spec.has_ple() && resident.gpu_ple() {
            Some(resident.resolve_gpu_tensor("per_layer_token_embd.weight")?)
        } else {
            None
        };
        let ple_table_host = if spec.has_ple() && ple_gpu.is_none() {
            Some(PleTable::from_multi_gguf(multi, &spec, opts.ple_in_ram)?)
        } else {
            None
        };

        let output_hc = resolve_hc(&resident, "output_hc", false, &spec)?;
        let output_weight = if multi.get_tensor("output.weight").is_some() {
            resident.resolve_gpu_tensor("output.weight")?
        } else {
            resident.resolve_gpu_tensor("token_embd.weight")?
        };
        check_dims("output.weight", &output_weight, &[spec.embd, spec.vocab])?;

        let mut layers = Vec::with_capacity(spec.n_layers);
        let mut dn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for il in 0..spec.n_layers {
            let blk = format!("blk.{il}");
            let hc_attn = resolve_hc(&resident, &format!("{blk}.hc_attn"), true, &spec)?;
            let hc_ffn = resolve_hc(&resident, &format!("{blk}.hc_ffn"), true, &spec)?;

            let attn = if spec.is_qsa_layer(il) {
                let cr = spec.compress_ratios.get(il).copied().unwrap_or(4).max(1) as usize;
                let qsa = resolve_qsa(&resident, &blk, qsa_idx, cr, &spec)?;
                qsa_idx += 1;
                Qwen4AttnKind::Qsa(qsa)
            } else {
                let dn = resolve_deltanet(&resident, &blk, dn_idx, &spec)?;
                dn_idx += 1;
                Qwen4AttnKind::DeltaNet(dn)
            };

            let ple = if spec.ple_layers.contains(&il) {
                Some(resolve_ple_layer(&resident, &blk, &spec)?)
            } else {
                None
            };

            let moe = resolve_moe(&resident, &blk, &spec)?;

            layers.push(Qwen4LayerWeights {
                layer_idx: il,
                hc_attn,
                attn,
                ple,
                hc_ffn,
                moe,
            });
        }

        let mtp = if spec.mtp_layer_count > 0
            && multi.get_tensor("mtp.pre_fc_norm_embedding.weight").is_some()
        {
            Some(resolve_mtp(&resident, &spec)?)
        } else {
            None
        };

        Ok(Self {
            spec,
            layers,
            output_hc,
            output_weight,
            token_embd_gpu,
            token_embd_host,
            ple_gpu,
            ple_table_host,
            mtp,
            resident,
        })
    }

    pub fn residency_summary(&self) -> Qwen4ResidencySummary {
        self.resident.summary(self.mtp.is_some())
    }
}

fn check_dims(name: &str, t: &GpuTensor, expected: &[usize]) -> Result<(), String> {
    if t.dims_slice() != expected {
        return Err(format!(
            "Qwen4 tensor '{}' dims {:?} != expected {:?}",
            name,
            t.dims_slice(),
            expected
        ));
    }
    Ok(())
}

fn check_f32(name: &str, t: &GpuTensor) -> Result<(), String> {
    if t.dtype != GgmlType::F32 {
        return Err(format!(
            "Qwen4 tensor '{}' expected F32, got {:?}",
            name, t.dtype
        ));
    }
    Ok(())
}

fn resolve_hc(
    res: &GpuResidentMultiGguf,
    prefix: &str,
    with_inject: bool,
    spec: &Qwen4Spec,
) -> Result<HcModuleTensors, String> {
    let hc_dim = spec.hc_dim();
    let norm_name = format!("{prefix}_norm.weight");
    let down_name = format!("{prefix}_down.weight");
    let up_name = format!("{prefix}_up.weight");
    let norm = res.resolve_gpu_tensor(&norm_name)?;
    check_f32(&norm_name, &norm)?;
    check_dims(&norm_name, &norm, &[hc_dim])?;
    let down = res.resolve_gpu_tensor(&down_name)?;
    check_dims(&down_name, &down, &[hc_dim, spec.hc_low_rank])?;
    let up = res.resolve_gpu_tensor(&up_name)?;
    check_dims(&up_name, &up, &[spec.hc_low_rank, hc_dim])?;
    let inject = if with_inject {
        let inj_name = format!("{prefix}_inject.weight");
        let t = res.resolve_gpu_tensor(&inj_name)?;
        check_dims(&inj_name, &t, &[hc_dim, spec.hc_count])?;
        Some(t)
    } else {
        None
    };
    Ok(HcModuleTensors {
        norm,
        down,
        up,
        inject,
    })
}

fn resolve_deltanet(
    res: &GpuResidentMultiGguf,
    blk: &str,
    deltanet_idx: usize,
    spec: &Qwen4Spec,
) -> Result<Qwen4DeltaNetTensors, String> {
    let attn_qkv = res.resolve_gpu_tensor(&format!("{blk}.attn_qkv.weight"))?;
    check_dims(
        &format!("{blk}.attn_qkv.weight"),
        &attn_qkv,
        &[spec.embd, spec.dn_conv_dim()],
    )?;
    let attn_gate = res.resolve_gpu_tensor(&format!("{blk}.attn_gate.weight"))?;
    check_dims(
        &format!("{blk}.attn_gate.weight"),
        &attn_gate,
        &[spec.embd, spec.dn_val_dim],
    )?;
    let ssm_conv1d = res.resolve_gpu_tensor(&format!("{blk}.ssm_conv1d.weight"))?;
    check_f32(&format!("{blk}.ssm_conv1d.weight"), &ssm_conv1d)?;
    check_dims(
        &format!("{blk}.ssm_conv1d.weight"),
        &ssm_conv1d,
        &[spec.dn_conv_kernel, spec.dn_conv_dim()],
    )?;
    let ssm_dt_bias = res.resolve_gpu_tensor(&format!("{blk}.ssm_dt.bias"))?;
    check_f32(&format!("{blk}.ssm_dt.bias"), &ssm_dt_bias)?;
    check_dims(&format!("{blk}.ssm_dt.bias"), &ssm_dt_bias, &[spec.dn_v_heads])?;
    let ssm_a = res.resolve_gpu_tensor(&format!("{blk}.ssm_a"))?;
    check_f32(&format!("{blk}.ssm_a"), &ssm_a)?;
    check_dims(&format!("{blk}.ssm_a"), &ssm_a, &[spec.dn_v_heads])?;
    let ssm_beta = res.resolve_gpu_tensor(&format!("{blk}.ssm_beta.weight"))?;
    check_dims(
        &format!("{blk}.ssm_beta.weight"),
        &ssm_beta,
        &[spec.embd, spec.dn_v_heads],
    )?;
    let ssm_alpha = res.resolve_gpu_tensor(&format!("{blk}.ssm_alpha.weight"))?;
    check_dims(
        &format!("{blk}.ssm_alpha.weight"),
        &ssm_alpha,
        &[spec.embd, spec.dn_v_heads],
    )?;
    let ssm_norm = res.resolve_gpu_tensor(&format!("{blk}.ssm_norm.weight"))?;
    check_f32(&format!("{blk}.ssm_norm.weight"), &ssm_norm)?;
    check_dims(&format!("{blk}.ssm_norm.weight"), &ssm_norm, &[spec.dn_head_dim])?;
    let ssm_out = res.resolve_gpu_tensor(&format!("{blk}.ssm_out.weight"))?;
    check_dims(
        &format!("{blk}.ssm_out.weight"),
        &ssm_out,
        &[spec.dn_val_dim, spec.embd],
    )?;

    Ok(Qwen4DeltaNetTensors {
        deltanet_idx,
        attn_qkv,
        attn_gate,
        ssm_conv1d,
        ssm_dt_bias,
        ssm_a,
        ssm_beta,
        ssm_alpha,
        ssm_norm,
        ssm_out,
    })
}

fn resolve_qsa(
    res: &GpuResidentMultiGguf,
    blk: &str,
    qsa_idx: usize,
    compress_ratio: usize,
    spec: &Qwen4Spec,
) -> Result<Qwen4QsaTensors, String> {
    let attn_q = res.resolve_gpu_tensor(&format!("{blk}.attn_q.weight"))?;
    check_dims(
        &format!("{blk}.attn_q.weight"),
        &attn_q,
        &[spec.embd, spec.qsa_q_full_dim()],
    )?;
    let attn_k = res.resolve_gpu_tensor(&format!("{blk}.attn_k.weight"))?;
    check_dims(
        &format!("{blk}.attn_k.weight"),
        &attn_k,
        &[spec.embd, spec.qsa_kv_dim()],
    )?;
    let attn_v = res.resolve_gpu_tensor(&format!("{blk}.attn_v.weight"))?;
    check_dims(
        &format!("{blk}.attn_v.weight"),
        &attn_v,
        &[spec.embd, spec.qsa_kv_dim()],
    )?;
    let attn_q_norm = res.resolve_gpu_tensor(&format!("{blk}.attn_q_norm.weight"))?;
    check_f32(&format!("{blk}.attn_q_norm.weight"), &attn_q_norm)?;
    check_dims(
        &format!("{blk}.attn_q_norm.weight"),
        &attn_q_norm,
        &[spec.qsa_head_dim],
    )?;
    let attn_k_norm = res.resolve_gpu_tensor(&format!("{blk}.attn_k_norm.weight"))?;
    check_f32(&format!("{blk}.attn_k_norm.weight"), &attn_k_norm)?;
    check_dims(
        &format!("{blk}.attn_k_norm.weight"),
        &attn_k_norm,
        &[spec.qsa_head_dim],
    )?;
    let attn_output = res.resolve_gpu_tensor(&format!("{blk}.attn_output.weight"))?;
    check_dims(
        &format!("{blk}.attn_output.weight"),
        &attn_output,
        &[spec.qsa_q_dim(), spec.embd],
    )?;

    // Canonical names (`indexer.*`) plus upstream alias fallback (`attn_indexer_*`)
    let indexer_q_proj = res.resolve_gpu_tensor_any(&[
        format!("{blk}.indexer.q_proj.weight"),
        format!("{blk}.attn_indexer_q_proj.weight"),
    ])?;
    check_dims(
        &format!("{blk}.indexer.q_proj.weight"),
        &indexer_q_proj,
        &[spec.embd, spec.idx_q_dim()],
    )?;
    let indexer_k_proj = res.resolve_gpu_tensor_any(&[
        format!("{blk}.indexer.k_proj.weight"),
        format!("{blk}.attn_indexer_k_proj.weight"),
    ])?;
    check_dims(
        &format!("{blk}.indexer.k_proj.weight"),
        &indexer_k_proj,
        &[spec.embd, spec.idx_head_dim],
    )?;
    let indexer_q_norm = res.resolve_gpu_tensor_any(&[
        format!("{blk}.indexer.q_norm.weight"),
        format!("{blk}.attn_indexer_q_norm.weight"),
    ])?;
    check_f32(&format!("{blk}.indexer.q_norm.weight"), &indexer_q_norm)?;
    check_dims(
        &format!("{blk}.indexer.q_norm.weight"),
        &indexer_q_norm,
        &[spec.idx_head_dim],
    )?;
    let indexer_k_norm = res.resolve_gpu_tensor_any(&[
        format!("{blk}.indexer.k_norm.weight"),
        format!("{blk}.attn_indexer_k_norm.weight"),
    ])?;
    check_f32(&format!("{blk}.indexer.k_norm.weight"), &indexer_k_norm)?;
    check_dims(
        &format!("{blk}.indexer.k_norm.weight"),
        &indexer_k_norm,
        &[spec.idx_head_dim],
    )?;

    Ok(Qwen4QsaTensors {
        qsa_idx,
        compress_ratio,
        attn_q,
        attn_k,
        attn_v,
        attn_q_norm,
        attn_k_norm,
        attn_output,
        indexer_q_proj,
        indexer_k_proj,
        indexer_q_norm,
        indexer_k_norm,
    })
}

fn resolve_ple_layer(
    res: &GpuResidentMultiGguf,
    blk: &str,
    spec: &Qwen4Spec,
) -> Result<Qwen4PleLayerTensors, String> {
    let hc_dim = spec.hc_dim();
    let ple_key = res.resolve_gpu_tensor(&format!("{blk}.ple_key.weight"))?;
    check_dims(&format!("{blk}.ple_key.weight"), &ple_key, &[spec.embd, hc_dim])?;
    let ple_value = res.resolve_gpu_tensor(&format!("{blk}.ple_value.weight"))?;
    check_dims(
        &format!("{blk}.ple_value.weight"),
        &ple_value,
        &[spec.embd, spec.embd],
    )?;
    let ple_norm_key = res.resolve_gpu_tensor(&format!("{blk}.ple_norm_key.weight"))?;
    check_f32(&format!("{blk}.ple_norm_key.weight"), &ple_norm_key)?;
    check_dims(&format!("{blk}.ple_norm_key.weight"), &ple_norm_key, &[hc_dim])?;
    let ple_norm_query = res.resolve_gpu_tensor(&format!("{blk}.ple_norm_query.weight"))?;
    check_f32(&format!("{blk}.ple_norm_query.weight"), &ple_norm_query)?;
    check_dims(
        &format!("{blk}.ple_norm_query.weight"),
        &ple_norm_query,
        &[hc_dim],
    )?;
    let ple_norm_conv = res.resolve_gpu_tensor(&format!("{blk}.ple_norm_conv.weight"))?;
    check_f32(&format!("{blk}.ple_norm_conv.weight"), &ple_norm_conv)?;
    check_dims(
        &format!("{blk}.ple_norm_conv.weight"),
        &ple_norm_conv,
        &[hc_dim],
    )?;
    let ple_conv1d = res.resolve_gpu_tensor(&format!("{blk}.ple_conv1d.weight"))?;
    check_dims(
        &format!("{blk}.ple_conv1d.weight"),
        &ple_conv1d,
        &[spec.ple_conv_kernel, hc_dim],
    )?;

    Ok(Qwen4PleLayerTensors {
        ple_key,
        ple_value,
        ple_norm_key,
        ple_norm_query,
        ple_norm_conv,
        ple_conv1d,
    })
}

fn resolve_moe(
    res: &GpuResidentMultiGguf,
    blk: &str,
    spec: &Qwen4Spec,
) -> Result<Qwen4MoeTensors, String> {
    let ffn_gate_inp = res.resolve_gpu_tensor(&format!("{blk}.ffn_gate_inp.weight"))?;
    check_dims(
        &format!("{blk}.ffn_gate_inp.weight"),
        &ffn_gate_inp,
        &[spec.embd, spec.n_experts],
    )?;
    let ffn_gate_exps = res.resolve_gpu_tensor(&format!("{blk}.ffn_gate_exps.weight"))?;
    check_dims(
        &format!("{blk}.ffn_gate_exps.weight"),
        &ffn_gate_exps,
        &[spec.embd, spec.moe_ff, spec.n_experts],
    )?;
    let ffn_up_exps = res.resolve_gpu_tensor(&format!("{blk}.ffn_up_exps.weight"))?;
    check_dims(
        &format!("{blk}.ffn_up_exps.weight"),
        &ffn_up_exps,
        &[spec.embd, spec.moe_ff, spec.n_experts],
    )?;
    let ffn_down_exps = res.resolve_gpu_tensor(&format!("{blk}.ffn_down_exps.weight"))?;
    check_dims(
        &format!("{blk}.ffn_down_exps.weight"),
        &ffn_down_exps,
        &[spec.moe_ff, spec.embd, spec.n_experts],
    )?;
    let ffn_gate_inp_shexp = res.resolve_gpu_tensor(&format!("{blk}.ffn_gate_inp_shexp.weight"))?;
    if ffn_gate_inp_shexp.num_elements() != spec.embd {
        return Err(format!(
            "Qwen4 tensor '{blk}.ffn_gate_inp_shexp.weight' elem count {} != {}",
            ffn_gate_inp_shexp.num_elements(),
            spec.embd
        ));
    }
    let ffn_gate_shexp = res.resolve_gpu_tensor(&format!("{blk}.ffn_gate_shexp.weight"))?;
    check_dims(
        &format!("{blk}.ffn_gate_shexp.weight"),
        &ffn_gate_shexp,
        &[spec.embd, spec.shexp_ff],
    )?;
    let ffn_up_shexp = res.resolve_gpu_tensor(&format!("{blk}.ffn_up_shexp.weight"))?;
    check_dims(
        &format!("{blk}.ffn_up_shexp.weight"),
        &ffn_up_shexp,
        &[spec.embd, spec.shexp_ff],
    )?;
    let ffn_down_shexp = res.resolve_gpu_tensor(&format!("{blk}.ffn_down_shexp.weight"))?;
    check_dims(
        &format!("{blk}.ffn_down_shexp.weight"),
        &ffn_down_shexp,
        &[spec.shexp_ff, spec.embd],
    )?;

    Ok(Qwen4MoeTensors {
        ffn_gate_inp,
        ffn_gate_exps,
        ffn_up_exps,
        ffn_down_exps,
        ffn_gate_inp_shexp,
        ffn_gate_shexp,
        ffn_up_shexp,
        ffn_down_shexp,
    })
}

fn resolve_mtp(res: &GpuResidentMultiGguf, spec: &Qwen4Spec) -> Result<Qwen4MtpWeights, String> {
    let pre_fc_norm_embedding = res.resolve_gpu_tensor("mtp.pre_fc_norm_embedding.weight")?;
    check_f32("mtp.pre_fc_norm_embedding.weight", &pre_fc_norm_embedding)?;
    check_dims(
        "mtp.pre_fc_norm_embedding.weight",
        &pre_fc_norm_embedding,
        &[spec.embd],
    )?;

    let pre_fc_norm_hidden = res.resolve_gpu_tensor("mtp.pre_fc_norm_hidden.weight")?;
    check_f32("mtp.pre_fc_norm_hidden.weight", &pre_fc_norm_hidden)?;
    check_dims(
        "mtp.pre_fc_norm_hidden.weight",
        &pre_fc_norm_hidden,
        &[spec.hc_dim()],
    )?;

    let fc_embedding = res.resolve_gpu_tensor("mtp.fc_embedding.weight")?;
    check_dims("mtp.fc_embedding.weight", &fc_embedding, &[spec.embd, spec.embd])?;

    let fc_hidden = res.resolve_gpu_tensor("mtp.fc_hidden.weight")?;
    check_dims("mtp.fc_hidden.weight", &fc_hidden, &[spec.embd, spec.embd])?;

    let hc_attn = resolve_hc(res, "mtp.blk.0.hc_attn", true, spec)?;
    let qsa = resolve_qsa(res, "mtp.blk.0", 0, 4, spec)?;
    let hc_ffn = resolve_hc(res, "mtp.blk.0.hc_ffn", true, spec)?;
    let moe = resolve_moe(res, "mtp.blk.0", spec)?;
    let output_hc = resolve_hc(res, "mtp.output_hc", false, spec)?;

    Ok(Qwen4MtpWeights {
        pre_fc_norm_embedding,
        pre_fc_norm_hidden,
        fc_embedding,
        fc_hidden,
        hc_attn,
        qsa,
        hc_ffn,
        moe,
        output_hc,
    })
}

#[derive(Debug, Clone)]
pub struct Qwen4TensorAudit {
    pub total_tensors: usize,
    pub total_bytes: usize,
    pub dtype_histogram: BTreeMap<String, (usize, usize)>,
    pub has_mtp: bool,
    pub has_ple: bool,
    pub extra_tensors: Vec<String>,
}

pub fn audit_qwen4_tensors(multi: &MultiGgufFile, spec: &Qwen4Spec) -> Qwen4TensorAudit {
    let mut dtype_histogram: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_bytes = 0usize;
    let mut expected: HashSet<String> = HashSet::new();
    expected.insert("token_embd.weight".into());
    expected.insert("output.weight".into());
    for s in ["output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"] {
        expected.insert(s.into());
    }
    if spec.has_ple() {
        expected.insert("per_layer_token_embd.weight".into());
    }
    for (_name, loc) in &multi.tensors {
        total_bytes += loc.nbytes;
        let e = dtype_histogram
            .entry(loc.info.dtype.name().to_string())
            .or_insert((0, 0));
        e.0 += 1;
        e.1 += loc.nbytes;
    }
    let has_mtp = multi.get_tensor("mtp.pre_fc_norm_embedding.weight").is_some();
    let has_ple = multi.get_tensor("per_layer_token_embd.weight").is_some();
    let mut extra_tensors: Vec<String> = multi
        .tensors
        .keys()
        .filter(|k| {
            !expected.contains(k.as_str())
                && !k.starts_with("blk.")
                && !k.starts_with("mtp.")
        })
        .cloned()
        .collect();
    extra_tensors.sort();
    Qwen4TensorAudit {
        total_tensors: multi.tensors.len(),
        total_bytes,
        dtype_histogram,
        has_mtp,
        has_ple,
        extra_tensors,
    }
}
