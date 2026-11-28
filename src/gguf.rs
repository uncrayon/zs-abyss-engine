use crate::quant::{bf16_to_f32, fp16_to_f32, GgmlType};
use std::collections::HashMap;
use std::convert::TryInto;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

const GGUF_MAGIC: u32 = 0x4655_4747;
const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U8(v) => Some(v as u32),
            Self::I8(v) if v >= 0 => Some(v as u32),
            Self::U16(v) => Some(v as u32),
            Self::I16(v) if v >= 0 => Some(v as u32),
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) if v <= u32::MAX as u64 => Some(v as u32),
            Self::I64(v) if v >= 0 && v <= u32::MAX as i64 => Some(v as u32),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::U8(v) => Some(v as i32),
            Self::I8(v) => Some(v as i32),
            Self::U16(v) => Some(v as i32),
            Self::I16(v) => Some(v as i32),
            Self::I32(v) => Some(v),
            Self::U32(v) => Some(v as i32),
            Self::I64(v) => Some(v as i32),
            Self::U64(v) => Some(v as i32),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::Array(arr) => arr.iter().map(|v| v.as_i32()).collect(),
            _ => None,
        }
    }

    pub fn as_u32_vec(&self) -> Option<Vec<u32>> {
        match self {
            Self::Array(arr) => arr.iter().map(|v| v.as_u32()).collect(),
            _ => None,
        }
    }

    pub fn as_u64_vec(&self) -> Option<Vec<u64>> {
        match self {
            Self::Array(arr) => arr.iter().map(|v| v.as_u64()).collect(),
            _ => None,
        }
    }

    pub fn as_usize_vec(&self) -> Option<Vec<usize>> {
        match self {
            Self::Array(arr) => arr.iter().map(|v| v.as_usize()).collect(),
            _ => None,
        }
    }

    pub fn as_str_vec(&self) -> Option<Vec<String>> {
        match self {
            Self::Array(arr) => arr
                .iter()
                .map(|v| v.as_str().map(|s| s.to_string()))
                .collect(),
            _ => None,
        }
    }

    /// GGUF v3 scalar/array type tag.
    pub fn gguf_type_id(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array(_) => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }

    /// Serializes the value payload (without the leading type id) in GGUF v3 little-endian format.
    pub fn write_payload(&self, out: &mut Vec<u8>) {
        match self {
            Self::U8(v) => out.push(*v),
            Self::I8(v) => out.push(*v as u8),
            Self::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::F32(v) => out.extend_from_slice(&v.to_bits().to_le_bytes()),
            Self::Bool(v) => out.push(if *v { 1 } else { 0 }),
            Self::String(s) => {
                out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            Self::Array(arr) => {
                let elem_type = arr.first().map(|v| v.gguf_type_id()).unwrap_or(4);
                out.extend_from_slice(&elem_type.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for item in arr {
                    item.write_payload(out);
                }
            }
            Self::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::F64(v) => out.extend_from_slice(&v.to_bits().to_le_bytes()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: GgmlType,
    pub offset: usize,
    pub byte_len: usize,
}

impl TensorInfo {
    pub fn num_elements(&self) -> usize {
        self.dims.iter().copied().product()
    }
}

pub enum BackingStore {
    Mmap { ptr: *const u8, len: usize, _file: File },
    Owned(Vec<u8>),
}

unsafe impl Send for BackingStore {}
unsafe impl Sync for BackingStore {}

impl BackingStore {
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Empty GGUF file"));
        }
        #[cfg(unix)]
        unsafe {
            let ptr = libc_mmap(len, &file)?;
            Ok(Self::Mmap { ptr, len, _file: file })
        }
        #[cfg(not(unix))]
        {
            use std::io::Read;
            let mut f = file;
            let mut buf = Vec::with_capacity(len);
            f.read_to_end(&mut buf)?;
            Ok(Self::Owned(buf))
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap { ptr, len, .. } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
            Self::Owned(v) => v.as_slice(),
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Mmap { len, .. } => *len,
            Self::Owned(v) => v.len(),
        }
    }

    #[inline]
    pub fn base_ptr(&self) -> *const u8 {
        match self {
            Self::Mmap { ptr, .. } => *ptr,
            Self::Owned(v) => v.as_ptr(),
        }
    }

    /// Advises the kernel that `[offset .. offset + len)` will be accessed randomly
    /// (`MADV_RANDOM`), avoiding wasteful sequential readahead on huge tables like PLE.
    /// Operates only on strictly interior 4 KiB pages so neighboring tensors are untouched.
    pub fn madvise_random_range(&self, offset: usize, len: usize) -> io::Result<()> {
        #[cfg(unix)]
        {
            const MADV_RANDOM: i32 = 1;
            self.madvise_interior(offset, len, MADV_RANDOM)
        }
        #[cfg(not(unix))]
        {
            let _ = (offset, len);
            Ok(())
        }
    }

    /// Advises the kernel to prefetch `[offset .. offset + len)` into page cache (`MADV_WILLNEED`).
    pub fn madvise_willneed_range(&self, offset: usize, len: usize) -> io::Result<()> {
        #[cfg(unix)]
        {
            const MADV_WILLNEED: i32 = 3;
            self.madvise_interior(offset, len, MADV_WILLNEED)
        }
        #[cfg(not(unix))]
        {
            let _ = (offset, len);
            Ok(())
        }
    }

    #[cfg(unix)]
    fn madvise_interior(&self, offset: usize, len: usize, advice: i32) -> io::Result<()> {
        let Self::Mmap { ptr, len: total_len, .. } = *self else {
            return Ok(());
        };
        const PAGE: usize = 4096;
        let end = offset.saturating_add(len).min(total_len);
        let page_start = align_up(offset, PAGE);
        let page_end = end & !(PAGE - 1);
        if page_end <= page_start {
            return Ok(());
        }
        unsafe {
            libc_madvise(ptr.add(page_start), page_end - page_start, advice)
        }
    }
}

impl Drop for BackingStore {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Self::Mmap { ptr, len, .. } = *self {
            unsafe {
                libc_munmap(ptr, len);
            }
        }
    }
}

#[cfg(unix)]
unsafe fn libc_mmap(len: usize, file: &File) -> io::Result<*const u8> {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn mmap(
            addr: *mut std::ffi::c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut std::ffi::c_void;
    }
    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    let res = mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0);
    if res == usize::MAX as *mut std::ffi::c_void {
        return Err(io::Error::last_os_error());
    }
    Ok(res as *const u8)
}

#[cfg(unix)]
unsafe fn libc_munmap(ptr: *const u8, len: usize) {
    extern "C" {
        fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
    }
    let _ = munmap(ptr as *mut std::ffi::c_void, len);
}

#[cfg(unix)]
unsafe fn libc_madvise(ptr: *const u8, len: usize, advice: i32) -> io::Result<()> {
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    if madvise(ptr as *mut std::ffi::c_void, len, advice) != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub store: BackingStore,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let store = BackingStore::from_file(path.as_ref())
            .map_err(|e| format!("Failed to open {}: {}", path.as_ref().display(), e))?;
        Self::from_store(store)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        Self::from_store(BackingStore::Owned(bytes))
    }

    pub fn from_store(store: BackingStore) -> Result<Self, String> {
        let buf = store.as_slice();
        let mut cursor = 0usize;

        let magic = read_u32(buf, &mut cursor)?;
        if magic != GGUF_MAGIC {
            return Err(format!("Invalid GGUF magic: 0x{:08x}", magic));
        }

        let version = read_u32(buf, &mut cursor)?;
        if version < 2 || version > 3 {
            return Err(format!("Unsupported GGUF version: {}", version));
        }

        let n_tensors = read_u64(buf, &mut cursor)? as usize;
        let n_kv = read_u64(buf, &mut cursor)? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = read_string(buf, &mut cursor)?;
            let val_type = read_u32(buf, &mut cursor)?;
            let val = read_value(buf, &mut cursor, val_type)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_ALIGNMENT);

        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_string(buf, &mut cursor)?;
            let n_dims = read_u32(buf, &mut cursor)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(buf, &mut cursor)? as usize);
            }
            let dtype_u32 = read_u32(buf, &mut cursor)?;
            let dtype = GgmlType::from_u32(dtype_u32)?;
            let offset = read_u64(buf, &mut cursor)? as usize;

            let n_elems: usize = dims.iter().copied().product();
            let byte_len = (n_elems / dtype.block_elements()) * dtype.block_bytes();
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    dtype,
                    offset,
                    byte_len,
                },
            );
        }

        let data_offset = align_up(cursor, alignment);
        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            store,
        })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{}' in GGUF", name))?;
        let start = self.data_offset + info.offset;
        let end = start + info.byte_len;
        let slice = self.store.as_slice();
        if end > slice.len() {
            return Err(format!(
                "Tensor '{}' out of bounds ({}..{} > {})",
                name,
                start,
                end,
                slice.len()
            ));
        }
        Ok((info, &slice[start..end]))
    }

    pub fn tensor_to_f32_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let (info, raw) = self.tensor_bytes(name)?;
        let n = info.num_elements();
        let mut out = vec![0.0f32; n];
        match info.dtype {
            GgmlType::F32 => {
                for (i, chunk) in raw.chunks_exact(4).enumerate() {
                    out[i] = f32::from_le_bytes(chunk.try_into().unwrap());
                }
            }
            GgmlType::F16 => {
                for (i, chunk) in raw.chunks_exact(2).enumerate() {
                    out[i] = fp16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            GgmlType::BF16 => {
                for (i, chunk) in raw.chunks_exact(2).enumerate() {
                    out[i] = bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            other => {
                crate::quant::dequantize_row_to_f32(raw, other, n, 1.0, &mut out);
            }
        }
        Ok(out)
    }

    pub fn optional_scalar_scale(&self, base_tensor_name: &str) -> f32 {
        let scale_name = if let Some(prefix) = base_tensor_name.strip_suffix(".weight") {
            format!("{}.scale", prefix)
        } else {
            format!("{}.scale", base_tensor_name)
        };
        if let Ok(v) = self.tensor_to_f32_vec(&scale_name) {
            if let Some(&s) = v.first() {
                if s != 0.0 {
                    return s;
                }
            }
        }
        1.0
    }
}

/// Unified location of a tensor inside a single- or multi-shard GGUF model.
#[derive(Debug, Clone)]
pub struct ShardTensorLoc {
    pub shard_idx: usize,
    pub info: TensorInfo,
    /// Absolute byte offset within shard `shard_idx`'s file/buffer:
    /// `shards[shard_idx].data_offset + info.offset`.
    pub data_offset: usize,
    pub nbytes: usize,
}

/// Parses split GGUF naming `<prefix>-<NNNNN>-of-<MMMMM>.gguf` (preserving digit width).
/// Returns `(parent_dir, prefix, shard_1based, shard_total, digit_width)` if matched.
fn parse_split_gguf_path(path: &Path) -> Option<(PathBuf, String, usize, usize, usize)> {
    let fname = path.file_name()?.to_str()?;
    let stem = fname
        .strip_suffix(".gguf")
        .or_else(|| fname.strip_suffix(".GGUF"))?;
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    if total_str.is_empty() || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, shard_str) = before_of.rsplit_once('-')?;
    if prefix.is_empty()
        || shard_str.is_empty()
        || !shard_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let shard_num: usize = shard_str.parse().ok()?;
    let shard_total: usize = total_str.parse().ok()?;
    if shard_total < 2 || shard_num == 0 || shard_num > shard_total {
        return None;
    }
    let width = total_str.len();
    let dir = path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(PathBuf::new);
    Some((dir, prefix.to_string(), shard_num, shard_total, width))
}

/// Auto-discovers all sibling shard paths `00001..=0000N` when `path` follows the
/// standard split GGUF naming (`*-00001-of-0000N.gguf`, or any shard `k` of `N`).
/// For a single non-split GGUF file, returns `vec![path.to_path_buf()]`.
pub fn discover_gguf_shards<P: AsRef<Path>>(path: P) -> Result<Vec<PathBuf>, String> {
    let path = path.as_ref();
    if let Some((dir, prefix, _shard_num, total, width)) = parse_split_gguf_path(path) {
        let mut shards = Vec::with_capacity(total);
        for idx in 1..=total {
            let name = format!(
                "{}-{:0width$}-of-{:0width$}.gguf",
                prefix,
                idx,
                total,
                width = width
            );
            let candidate = if dir.as_os_str().is_empty() {
                PathBuf::from(name)
            } else {
                dir.join(name)
            };
            if !candidate.exists() {
                return Err(format!(
                    "Missing GGUF shard {}/{}: {}",
                    idx,
                    total,
                    candidate.display()
                ));
            }
            shards.push(candidate);
        }
        return Ok(shards);
    }

    if !path.exists() {
        return Err(format!("GGUF file does not exist: {}", path.display()));
    }
    Ok(vec![path.to_path_buf()])
}

/// Multi-shard GGUF reader (also works seamlessly on single-shard GGUF files).
///
/// Metadata is read from shard 0 (primary shard); tensors across all shards are
/// indexed in a single unified map `name -> ShardTensorLoc`.
pub struct MultiGgufFile {
    pub paths: Vec<PathBuf>,
    pub shards: Vec<GgufFile>,
    pub tensors: HashMap<String, ShardTensorLoc>,
}

impl MultiGgufFile {
    /// Opens a single- or multi-shard GGUF model, auto-discovering sibling shards
    /// `00001..=0000N` when given a split filename.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let shard_paths = discover_gguf_shards(path)?;
        Self::open_shards(&shard_paths)
    }

    /// Opens an explicit ordered list of GGUF shard files (`00001`, `00002`, ...).
    pub fn open_shards<P: AsRef<Path>>(paths: &[P]) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("MultiGgufFile::open_shards requires at least one path".to_string());
        }
        let mut owned_paths = Vec::with_capacity(paths.len());
        let mut shards = Vec::with_capacity(paths.len());
        for p in paths {
            let pb = p.as_ref().to_path_buf();
            let gguf = GgufFile::open(&pb)?;
            owned_paths.push(pb);
            shards.push(gguf);
        }
        Self::from_shards(shards, owned_paths)
    }

    /// Builds a unified `MultiGgufFile` from already-opened shards (shard 0 carries metadata).
    pub fn from_shards(shards: Vec<GgufFile>, paths: Vec<PathBuf>) -> Result<Self, String> {
        if shards.is_empty() {
            return Err("MultiGgufFile requires at least one shard".to_string());
        }
        if shards.len() != paths.len() {
            return Err(format!(
                "Shard count ({}) does not match path count ({})",
                shards.len(),
                paths.len()
            ));
        }

        // Validate split metadata consistency when present.
        if let Some(split_count) = shards[0]
            .metadata
            .get("split.count")
            .and_then(|v| v.as_usize())
        {
            if split_count > 1 && split_count != shards.len() {
                return Err(format!(
                    "GGUF split.count={} but opened {} shard(s)",
                    split_count,
                    shards.len()
                ));
            }
        }

        let total_expected_tensors: usize = shards.iter().map(|s| s.tensors.len()).sum();
        let mut tensors = HashMap::with_capacity(total_expected_tensors);

        for (shard_idx, shard) in shards.iter().enumerate() {
            if let Some(split_no) = shard.metadata.get("split.no").and_then(|v| v.as_usize()) {
                if split_no != shard_idx {
                    return Err(format!(
                        "GGUF shard {} ({}) reports split.no={}, expected {}",
                        shard_idx,
                        paths[shard_idx].display(),
                        split_no,
                        shard_idx
                    ));
                }
            }
            let shard_len = shard.store.byte_len();
            for (name, info) in &shard.tensors {
                let data_offset = shard
                    .data_offset
                    .checked_add(info.offset)
                    .ok_or_else(|| format!("Tensor '{}' offset overflow in shard {}", name, shard_idx))?;
                let end = data_offset
                    .checked_add(info.byte_len)
                    .ok_or_else(|| format!("Tensor '{}' length overflow in shard {}", name, shard_idx))?;
                if end > shard_len {
                    return Err(format!(
                        "Tensor '{}' out of bounds in shard {} ({}..{} > {})",
                        name, shard_idx, data_offset, end, shard_len
                    ));
                }
                if tensors.contains_key(name) {
                    return Err(format!(
                        "Duplicate tensor '{}' found in shard {}",
                        name, shard_idx
                    ));
                }
                tensors.insert(
                    name.clone(),
                    ShardTensorLoc {
                        shard_idx,
                        info: info.clone(),
                        data_offset,
                        nbytes: info.byte_len,
                    },
                );
            }
        }

        if let Some(expected_total) = shards[0]
            .metadata
            .get("split.tensors.count")
            .and_then(|v| v.as_usize())
        {
            if expected_total != tensors.len() {
                return Err(format!(
                    "GGUF split.tensors.count={} but found {} tensors across {} shards",
                    expected_total,
                    tensors.len(),
                    shards.len()
                ));
            }
        }

        Ok(Self {
            paths,
            shards,
            tensors,
        })
    }

    #[inline]
    pub fn primary(&self) -> &GgufFile {
        &self.shards[0]
    }

    #[inline]
    pub fn metadata(&self) -> &HashMap<String, GgufValue> {
        &self.shards[0].metadata
    }

    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    #[inline]
    pub fn get_tensor(&self, name: &str) -> Option<&ShardTensorLoc> {
        self.tensors.get(name)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&ShardTensorLoc, &[u8]), String> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{}' in multi-shard GGUF", name))?;
        let slice = self.shards[loc.shard_idx].store.as_slice();
        let end = loc.data_offset + loc.nbytes;
        if end > slice.len() {
            return Err(format!(
                "Tensor '{}' out of bounds in shard {} ({}..{} > {})",
                name,
                loc.shard_idx,
                loc.data_offset,
                end,
                slice.len()
            ));
        }
        Ok((loc, &slice[loc.data_offset..end]))
    }

    pub fn tensor_to_f32_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let (loc, raw) = self.tensor_bytes(name)?;
        let n = loc.info.num_elements();
        let mut out = vec![0.0f32; n];
        crate::quant::dequantize_row_to_f32(raw, loc.info.dtype, n, 1.0, &mut out);
        Ok(out)
    }

    pub fn optional_scalar_scale(&self, base_tensor_name: &str) -> f32 {
        let scale_name = if let Some(prefix) = base_tensor_name.strip_suffix(".weight") {
            format!("{}.scale", prefix)
        } else {
            format!("{}.scale", base_tensor_name)
        };
        if let Ok(v) = self.tensor_to_f32_vec(&scale_name) {
            if let Some(&s) = v.first() {
                if s != 0.0 {
                    return s;
                }
            }
        }
        1.0
    }

    pub fn total_file_bytes(&self) -> usize {
        self.shards.iter().map(|s| s.store.byte_len()).sum()
    }

    pub fn total_tensor_bytes(&self) -> usize {
        self.tensors.values().map(|t| t.nbytes).sum()
    }
}

#[inline]
const fn align_up(offset: usize, alignment: usize) -> usize {
    (offset + alignment - 1) & !(alignment - 1)
}

fn read_u8(buf: &[u8], cursor: &mut usize) -> Result<u8, String> {
    if *cursor + 1 > buf.len() {
        return Err("Unexpected EOF reading u8".into());
    }
    let v = buf[*cursor];
    *cursor += 1;
    Ok(v)
}

fn read_u16(buf: &[u8], cursor: &mut usize) -> Result<u16, String> {
    if *cursor + 2 > buf.len() {
        return Err("Unexpected EOF reading u16".into());
    }
    let v = u16::from_le_bytes(buf[*cursor..*cursor + 2].try_into().unwrap());
    *cursor += 2;
    Ok(v)
}

fn read_u32(buf: &[u8], cursor: &mut usize) -> Result<u32, String> {
    if *cursor + 4 > buf.len() {
        return Err("Unexpected EOF reading u32".into());
    }
    let v = u32::from_le_bytes(buf[*cursor..*cursor + 4].try_into().unwrap());
    *cursor += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], cursor: &mut usize) -> Result<u64, String> {
    if *cursor + 8 > buf.len() {
        return Err("Unexpected EOF reading u64".into());
    }
    let v = u64::from_le_bytes(buf[*cursor..*cursor + 8].try_into().unwrap());
    *cursor += 8;
    Ok(v)
}

fn read_string(buf: &[u8], cursor: &mut usize) -> Result<String, String> {
    let len = read_u64(buf, cursor)? as usize;
    if *cursor + len > buf.len() {
        return Err("Unexpected EOF reading GGUF string".into());
    }
    let s = String::from_utf8_lossy(&buf[*cursor..*cursor + len]).into_owned();
    *cursor += len;
    Ok(s)
}

fn read_value(buf: &[u8], cursor: &mut usize, val_type: u32) -> Result<GgufValue, String> {
    match val_type {
        0 => Ok(GgufValue::U8(read_u8(buf, cursor)?)),
        1 => Ok(GgufValue::I8(read_u8(buf, cursor)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(buf, cursor)?)),
        3 => Ok(GgufValue::I16(read_u16(buf, cursor)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(buf, cursor)?)),
        5 => Ok(GgufValue::I32(read_u32(buf, cursor)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(buf, cursor)?))),
        7 => Ok(GgufValue::Bool(read_u8(buf, cursor)? != 0)),
        8 => Ok(GgufValue::String(read_string(buf, cursor)?)),
        9 => {
            let elem_type = read_u32(buf, cursor)?;
            let len = read_u64(buf, cursor)? as usize;
            let mut arr = Vec::with_capacity(len);
            for _ in 0..len {
                arr.push(read_value(buf, cursor, elem_type)?);
            }
            Ok(GgufValue::Array(arr))
        }
        10 => Ok(GgufValue::U64(read_u64(buf, cursor)?)),
        11 => Ok(GgufValue::I64(read_u64(buf, cursor)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(buf, cursor)?))),
        other => Err(format!("Unknown GGUF metadata value type: {}", other)),
    }
}

pub struct GgufBuilder {
    kv: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self {
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn add_str(&mut self, key: &str, val: &str) {
        let mut b = Vec::new();
        b.extend_from_slice(&(val.len() as u64).to_le_bytes());
        b.extend_from_slice(val.as_bytes());
        self.kv.push((key.to_string(), 8, b));
    }

    pub fn add_u16(&mut self, key: &str, val: u16) {
        self.kv.push((key.to_string(), 2, val.to_le_bytes().to_vec()));
    }

    pub fn add_u32(&mut self, key: &str, val: u32) {
        self.kv.push((key.to_string(), 4, val.to_le_bytes().to_vec()));
    }

    pub fn add_i32(&mut self, key: &str, val: i32) {
        self.kv.push((key.to_string(), 5, val.to_le_bytes().to_vec()));
    }

    pub fn add_u64(&mut self, key: &str, val: u64) {
        self.kv.push((key.to_string(), 10, val.to_le_bytes().to_vec()));
    }

    pub fn add_f32(&mut self, key: &str, val: f32) {
        self.kv.push((key.to_string(), 6, val.to_bits().to_le_bytes().to_vec()));
    }

    pub fn add_i32_array(&mut self, key: &str, vals: &[i32]) {
        let mut b = Vec::new();
        b.extend_from_slice(&5u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.kv.push((key.to_string(), 9, b));
    }

    pub fn add_u32_array(&mut self, key: &str, vals: &[u32]) {
        let mut b = Vec::new();
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.kv.push((key.to_string(), 9, b));
    }

    pub fn add_u64_array(&mut self, key: &str, vals: &[u64]) {
        let mut b = Vec::new();
        b.extend_from_slice(&10u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.kv.push((key.to_string(), 9, b));
    }

    pub fn add_str_array(&mut self, key: &str, vals: &[&str]) {
        let mut b = Vec::new();
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &s in vals {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        self.kv.push((key.to_string(), 9, b));
    }

    pub fn add_value(&mut self, key: &str, val: &GgufValue) {
        let mut b = Vec::new();
        val.write_payload(&mut b);
        self.kv.push((key.to_string(), val.gguf_type_id(), b));
    }

    pub fn add_tensor(&mut self, name: &str, dims: &[usize], dtype: GgmlType, data: Vec<u8>) {
        self.tensors.push((name.to_string(), dims.to_vec(), dtype, data));
    }

    pub fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());

        for (k, t, v) in &self.kv {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&t.to_le_bytes());
            out.extend_from_slice(v);
        }

        let mut curr_offset = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (_, _, _, data) in &self.tensors {
            curr_offset = align_up(curr_offset, DEFAULT_ALIGNMENT);
            offsets.push(curr_offset);
            curr_offset += data.len();
        }

        for ((name, dims, dtype, _), &offset) in self.tensors.iter().zip(offsets.iter()) {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&(*dtype as u32).to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
        }

        let header_end = align_up(out.len(), DEFAULT_ALIGNMENT);
        out.resize(header_end, 0);

        for ((_, _, _, data), &offset) in self.tensors.iter().zip(offsets.iter()) {
            let target_pos = header_end + offset;
            if out.len() < target_pos {
                out.resize(target_pos, 0);
            }
            out.extend_from_slice(data);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gguf_v3_parse_and_zero_copy() {
        let mut builder = GgufBuilder::new();
        builder.add_str("general.architecture", "qwen35");
        builder.add_u32("qwen35.block_count", 65);
        builder.add_i32_array("dflash.target_layers", &[6, 20, 34, 48, 62]);
        let payload: Vec<u8> = [1.5f32, -2.5f32, 3.25f32, 4.0f32]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        builder.add_tensor("output_norm.weight", &[4], GgmlType::F32, payload);

        let gguf = GgufFile::from_bytes(builder.build()).unwrap();
        assert_eq!(gguf.metadata.get("general.architecture").unwrap().as_str(), Some("qwen35"));
        assert_eq!(gguf.metadata.get("qwen35.block_count").unwrap().as_u32(), Some(65));
        assert_eq!(
            gguf.metadata.get("dflash.target_layers").unwrap().as_i32_vec(),
            Some(vec![6, 20, 34, 48, 62])
        );
        let vals = gguf.tensor_to_f32_vec("output_norm.weight").unwrap();
        assert_eq!(vals, vec![1.5, -2.5, 3.25, 4.0]);
    }

    #[test]
    fn test_multi_gguf_auto_discovery_and_unified_map() {
        let dir = std::env::temp_dir().join(format!(
            "abyss_multi_gguf_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let p1 = dir.join("Synthetic-Model-00001-of-00003.gguf");
        let p2 = dir.join("Synthetic-Model-00002-of-00003.gguf");
        let p3 = dir.join("Synthetic-Model-00003-of-00003.gguf");

        // Shard 1: metadata-only (0 tensors), matching Unsloth Flash-Next layout.
        let mut b1 = GgufBuilder::new();
        b1.add_str("general.architecture", "qwen4exp");
        b1.add_u16("split.count", 3);
        b1.add_u16("split.no", 0);
        b1.add_i32("split.tensors.count", 3);
        b1.add_u64_array("qwen4exp.ple.layer_multipliers", &[23703573157769, 20109073645365, 8052911324071]);
        std::fs::write(&p1, b1.build()).unwrap();

        // Shard 2: 2 tensors (F32 + IQ4_NL)
        let mut b2 = GgufBuilder::new();
        b2.add_u16("split.count", 3);
        b2.add_u16("split.no", 1);
        b2.add_i32("split.tensors.count", 3);
        let t0: Vec<u8> = [1.0f32, -2.0, 3.5, 4.25]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        b2.add_tensor("output_hc_norm.weight", &[4], GgmlType::F32, t0);
        let mut iq4_blk = vec![0u8; 18];
        iq4_blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        iq4_blk[2] = 0x80; // lo=0 (-127), hi=8 (1)
        b2.add_tensor("per_layer_token_embd.weight", &[32, 1], GgmlType::IQ4_NL, iq4_blk);
        std::fs::write(&p2, b2.build()).unwrap();

        // Shard 3: 1 tensor (Q4_K)
        let mut b3 = GgufBuilder::new();
        b3.add_u16("split.count", 3);
        b3.add_u16("split.no", 2);
        b3.add_i32("split.tensors.count", 3);
        let q4k_blk = vec![0u8; 144];
        b3.add_tensor("blk.0.ffn_gate_exps.weight", &[256, 1], GgmlType::Q4_K, q4k_blk);
        std::fs::write(&p3, b3.build()).unwrap();

        // Auto-discover from shard 1 and from shard 2.
        let m_from_1 = MultiGgufFile::open(&p1).unwrap();
        let m_from_2 = MultiGgufFile::open(&p2).unwrap();
        assert_eq!(m_from_1.shard_count(), 3);
        assert_eq!(m_from_2.shard_count(), 3);
        assert_eq!(m_from_1.tensor_count(), 3);
        assert_eq!(
            m_from_1.metadata().get("general.architecture").and_then(|v| v.as_str()),
            Some("qwen4exp")
        );
        assert_eq!(
            m_from_1.metadata().get("qwen4exp.ple.layer_multipliers").and_then(|v| v.as_u64_vec()),
            Some(vec![23703573157769, 20109073645365, 8052911324071])
        );

        let loc0 = m_from_1.get_tensor("output_hc_norm.weight").unwrap();
        assert_eq!(loc0.shard_idx, 1);
        assert_eq!(m_from_1.tensor_to_f32_vec("output_hc_norm.weight").unwrap(), vec![1.0, -2.0, 3.5, 4.25]);

        let loc_ple = m_from_1.get_tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(loc_ple.shard_idx, 1);
        assert_eq!(loc_ple.info.dtype, GgmlType::IQ4_NL);
        let ple_vals = m_from_1.tensor_to_f32_vec("per_layer_token_embd.weight").unwrap();
        assert_eq!(ple_vals[0], -127.0);
        assert_eq!(ple_vals[16], 1.0);

        let loc_q4k = m_from_1.get_tensor("blk.0.ffn_gate_exps.weight").unwrap();
        assert_eq!(loc_q4k.shard_idx, 2);
        assert_eq!(loc_q4k.nbytes, 144);

        // Missing sibling shard produces an error.
        std::fs::remove_file(&p3).unwrap();
        assert!(MultiGgufFile::open(&p1).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_multi_gguf_open_local_flash_next_models() {
        let models = [
            (
                "ABYSS_TEST_FLASH_NEXT_UD_IQ4_XS",
                3usize,
                GgmlType::Q6_K,
                GgmlType::IQ3_S,
            ),
            (
                "ABYSS_TEST_FLASH_NEXT_UD_Q4_K_XL",
                4usize,
                GgmlType::Q8_0,
                GgmlType::Q4_K,
            ),
        ];
        for (env_var, expected_shards, expected_out_ty, expected_moe_ty) in models {
            let Ok(path_str) = std::env::var(env_var) else {
                continue;
            };
            let p = Path::new(&path_str);
            if !p.exists() {
                continue;
            }
            let multi = MultiGgufFile::open(p).unwrap();
            assert_eq!(multi.shard_count(), expected_shards);
            assert_eq!(multi.tensor_count(), 1224);
            assert_eq!(
                multi.metadata().get("general.architecture").and_then(|v| v.as_str()),
                Some("qwen4exp")
            );
            let out_loc = multi.get_tensor("output.weight").unwrap();
            assert_eq!(out_loc.info.dtype, expected_out_ty);
            assert_eq!(out_loc.info.dims, vec![2560, 248320]);

            let moe_loc = multi.get_tensor("blk.0.ffn_gate_exps.weight").unwrap();
            assert_eq!(moe_loc.info.dtype, expected_moe_ty);
            assert_eq!(moe_loc.info.dims, vec![2560, 640, 512]);

            let ple_loc = multi.get_tensor("per_layer_token_embd.weight").unwrap();
            assert_eq!(ple_loc.info.dtype, GgmlType::IQ4_NL);
            assert_eq!(ple_loc.info.dims, vec![160, 320_001_536]);
            assert_eq!(ple_loc.nbytes, 90 * 320_001_536);
        }
    }
}
