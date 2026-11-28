use super::{DFlash2Config, DFlash2LayerKvCache};
use crate::hip::{
    abyss_hip_device_count, abyss_hip_free, abyss_hip_malloc, abyss_hip_memcpy_d2h,
    abyss_hip_memcpy_h2d, abyss_launch_swiglu_f32, resolve_gpu_ptr,
};
use crate::quant::{BlockQ8_1, GgmlType};
use std::{ffi::c_void, mem::{size_of, size_of_val}, ptr, sync::Mutex};

extern "C" {
    fn abyss_launch_q8_dflash_swa_f32(
        query: *const f32, suffix_k: *const f32, suffix_v: *const f32,
        noise_k: *const f32, noise_v: *const f32, sinks: *const f32,
        output: *mut f32, workspace: *mut f32, workspace_bytes: usize, swa_len: i32, rows: i32,
    ) -> i32;
    fn abyss_launch_q8_draft_top16(logits: *const f32, candidates: *mut u64) -> i32;
    fn abyss_dflash2_fast_verify_available() -> i32;
    fn abyss_dflash2_q8_project_m8(
        weights: *const c_void, input: *const f32, quant: *mut c_void, out: *mut f32,
        scale: f32, k: i32, n: i32,
    ) -> i32;
    fn hipGetLastError() -> i32;
}

const QUERY_HEADS: usize = 32;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const QUERY_DIM: usize = QUERY_HEADS * HEAD_DIM;
const KV_DIM: usize = KV_HEADS * HEAD_DIM;
const MAX_ROWS: usize = 8;
const MAX_CONTEXT: usize = 2048;
const F32_BYTES: usize = size_of::<f32>();

// Device regions, indexed in floats. Align the native workspace to 256 bytes.
const QUERY: usize = 0;
const SUFFIX_K: usize = QUERY + MAX_ROWS * QUERY_DIM;
const SUFFIX_V: usize = SUFFIX_K + MAX_CONTEXT * KV_DIM;
const NOISE_K: usize = SUFFIX_V + MAX_CONTEXT * KV_DIM;
const NOISE_V: usize = NOISE_K + MAX_ROWS * KV_DIM;
const OUTPUT: usize = NOISE_V + MAX_ROWS * KV_DIM;
const SINKS: usize = OUTPUT + MAX_ROWS * QUERY_DIM;
const WORKSPACE: usize = (SINKS + QUERY_HEADS).next_multiple_of(256 / F32_BYTES);
const WORKSPACE_BYTES: usize =
    (MAX_CONTEXT + MAX_ROWS).next_multiple_of(32) * (KV_DIM + MAX_ROWS * QUERY_HEADS) * F32_BYTES;
const TOTAL_BYTES: usize = WORKSPACE * F32_BYTES + WORKSPACE_BYTES;

const _: () = assert!(WORKSPACE_BYTES == 10_649_600);

const TOP16_VOCAB: usize = 248320;
pub(super) const TOP16_WORDS_PER_ROW: usize = TOP16_VOCAB.div_ceil(1024) * 16;

pub(super) struct Scratch(usize);

impl Drop for Scratch {
    fn drop(&mut self) {
        unsafe { abyss_hip_free(self.0 as *mut c_void) }
    }
}

impl Scratch {
    pub(super) fn for_model(cfg: &DFlash2Config) -> Option<Mutex<Self>> {
        if std::env::var("ABYSS_FAST_DFLASH_DRAFT").as_deref() != Ok("1")
            || std::env::var_os("ABYSS_FORCE_CPU").is_some()
            || cfg.n_head != QUERY_HEADS || cfg.n_head_kv != KV_HEADS || cfg.head_dim != HEAD_DIM
            || unsafe { abyss_hip_device_count() } <= 0 || unsafe { abyss_dflash2_fast_verify_available() } == 0
        {
            return None;
        }
        let ptr = unsafe { abyss_hip_malloc(TOTAL_BYTES) };
        (!ptr.is_null()).then(|| Mutex::new(Self(ptr as usize)))
    }

    fn check(status: i32, operation: &str) -> Result<(), String> {
        if status == 0 { Ok(()) }
        else { Err(format!("GPU draft {operation} failed: HIP status {status}")) }
    }

    pub(super) fn forward(
        &mut self,
        cache: &DFlash2LayerKvCache,
        sliding_window: usize,
        q: &[f32],
        noise_k: &[f32],
        noise_v: &[f32],
        sinks: Option<&[f32]>,
        rows: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        let swa_len = cache.len.min(sliding_window);
        if !(1..=MAX_ROWS).contains(&rows) || swa_len > MAX_CONTEXT
            || q.len() != rows * QUERY_DIM || noise_k.len() != rows * KV_DIM
            || noise_v.len() != rows * KV_DIM || sinks.is_some_and(|s| s.len() < QUERY_HEADS)
        {
            return Ok(None);
        }
        let range = (cache.len - swa_len) * KV_DIM..cache.len * KV_DIM;
        let (Some(suffix_k), Some(suffix_v)) = (cache.k.get(range.clone()), cache.v.get(range)) else {
            return Ok(None);
        };
        let base = ptr::with_exposed_provenance_mut::<f32>(self.0);
        let device = |offset| base.wrapping_add(offset);
        let upload = |offset, src: &[f32], operation| {
            if src.is_empty() { return Ok(()); }
            Self::check(unsafe {
                abyss_hip_memcpy_h2d(device(offset).cast(), src.as_ptr().cast(), size_of_val(src))
            }, operation)
        };

        upload(QUERY, q, "SWA query upload")?;
        upload(SUFFIX_K, suffix_k, "SWA suffix K upload")?;
        upload(SUFFIX_V, suffix_v, "SWA suffix V upload")?;
        upload(NOISE_K, noise_k, "SWA noise K upload")?;
        upload(NOISE_V, noise_v, "SWA noise V upload")?;
        let device_sinks = if let Some(sinks) = sinks {
            upload(SINKS, &sinks[..QUERY_HEADS], "SWA sink upload")?;
            device(SINKS) as *const f32
        } else {
            ptr::null()
        };

        Self::check(unsafe {
            abyss_launch_q8_dflash_swa_f32(
                device(QUERY), device(SUFFIX_K), device(SUFFIX_V),
                device(NOISE_K), device(NOISE_V), device_sinks, device(OUTPUT),
                device(WORKSPACE), WORKSPACE_BYTES, swa_len as i32, rows as i32,
            )
        }, "SWA launch")?;

        let mut out = vec![0.0f32; q.len()];
        Self::check(unsafe {
            abyss_hip_memcpy_d2h(out.as_mut_ptr().cast(), device(OUTPUT).cast(), size_of_val(out.as_slice()))
        }, "SWA output readback")?;
        Ok(Some(out))
    }
}

impl Scratch {
    /// The workspace is retired by the final layer's blocking SWA readback.
    pub(super) fn forward_q8_top16(
        &mut self,
        rows: usize,
        top_k: usize,
        vocab: usize,
        embedding: usize,
        info: &crate::gguf::TensorInfo,
        weights: &[u8],
        scale: f32,
        input: &[f32],
    ) -> Result<Option<Vec<u64>>, String> {

        const EMBEDDING: usize = 5120;
        const INPUT_BYTES: usize = MAX_ROWS * EMBEDDING * F32_BYTES;
        const QUANT_BYTES: usize = MAX_ROWS * (EMBEDDING / 32) * size_of::<BlockQ8_1>();
        const LOGITS_BYTES: usize = MAX_ROWS * TOP16_VOCAB * F32_BYTES;
        const CANDIDATES: usize = MAX_ROWS * TOP16_WORDS_PER_ROW;
        const QUANT: usize = INPUT_BYTES;
        const LOGITS: usize = QUANT + QUANT_BYTES;
        const SHARDS: usize = LOGITS + LOGITS_BYTES;
        const _: () = {
            assert!(SHARDS + CANDIDATES * size_of::<u64>() <= WORKSPACE_BYTES);
            assert!(QUANT % 256 == 0 && LOGITS % 256 == 0 && SHARDS % 256 == 0);
        };

        if rows != MAX_ROWS || top_k != 16 || vocab != TOP16_VOCAB || embedding != EMBEDDING
            || size_of_val(input) != INPUT_BYTES || info.dtype != GgmlType::Q8_0
            || info.dims.as_slice() != [EMBEDDING, TOP16_VOCAB]
        {
            return Ok(None);
        }
        let Some(weights) = resolve_gpu_ptr(weights) else { return Ok(None) };
        let base = ptr::with_exposed_provenance_mut::<f32>(self.0).wrapping_add(WORKSPACE);
        let device = |offset| base.cast::<u8>().wrapping_add(offset);
        Self::check(unsafe {
            abyss_hip_memcpy_h2d(base.cast(), input.as_ptr().cast(), INPUT_BYTES)
        }, "top16 input upload")?;
        Self::check(unsafe {
            abyss_dflash2_q8_project_m8(
                ptr::with_exposed_provenance(weights), base, device(QUANT).cast(),
                device(LOGITS).cast(), scale, EMBEDDING as i32, TOP16_VOCAB as i32,
            )
        }, "top16 vocabulary projection")?;
        Self::check(unsafe {
            abyss_launch_q8_draft_top16(device(LOGITS).cast(), device(SHARDS).cast())
        }, "top16 shard selection")?;
        let mut compact = vec![u64::MAX; CANDIDATES];
        Self::check(unsafe {
            abyss_hip_memcpy_d2h(
                compact.as_mut_ptr().cast(), device(SHARDS).cast(), size_of_val(compact.as_slice()),
            )
        }, "top16 shard readback")?;
        // The radix kernel marks a shard containing a non-finite score. Preserve
        // the ordinary selector's behavior on such input via its dense path.
        if compact.iter().any(|&v| (v as u32) as usize >= TOP16_VOCAB) {
            return Ok(None);
        }
        Ok(Some(compact))
    }
}

impl Scratch {
    /// Reuse the suffix K region after this layer's blocking SWA readback.
    pub(super) fn forward_q8_ffn(
        &mut self,
        rows: usize,
        embedding: usize,
        width: usize,
        weights: [(&crate::gguf::TensorInfo, &[u8]); 3],
        cur: &mut [f32],
    ) -> Result<bool, String> {

        const EMBEDDING: usize = 5120;
        const WIDTH: usize = 17408;
        const INPUT_WORDS: usize = MAX_ROWS * EMBEDDING;
        const HIDDEN_WORDS: usize = MAX_ROWS * WIDTH;
        const INPUT: usize = SUFFIX_K;
        const GATE: usize = INPUT + INPUT_WORDS;
        const UP: usize = GATE + HIDDEN_WORDS;
        const SWIGLU: usize = UP + HIDDEN_WORDS;
        const DOWN: usize = SWIGLU + HIDDEN_WORDS;
        const QUANT: usize = DOWN + INPUT_WORDS;
        const QUANT_BYTES: usize = MAX_ROWS * (WIDTH / 32) * size_of::<BlockQ8_1>();
        const _: () = {
            assert!(QUANT * F32_BYTES + QUANT_BYTES <= SUFFIX_V * F32_BYTES);
            assert!(INPUT_WORDS * F32_BYTES % 256 == 0 && HIDDEN_WORDS * F32_BYTES % 256 == 0);
        };

        if rows != MAX_ROWS || embedding != EMBEDDING || width != WIDTH || cur.len() != INPUT_WORDS
            || weights.iter().any(|(info, _)| info.dtype != GgmlType::Q8_0)
            || weights[0].0.dims.as_slice() != [EMBEDDING, WIDTH]
            || weights[1].0.dims.as_slice() != [EMBEDDING, WIDTH]
            || weights[2].0.dims.as_slice() != [WIDTH, EMBEDDING]
        {
            return Ok(false);
        }
        let [Some(gate), Some(up), Some(down)] = weights.map(|(_, raw)| resolve_gpu_ptr(raw)) else {
            return Ok(false);
        };
        let base = ptr::with_exposed_provenance_mut::<f32>(self.0);
        let device = |offset| base.wrapping_add(offset);
        let project = |weight, input, out, k: usize, n: usize, operation| {
            Self::check(unsafe {
                abyss_dflash2_q8_project_m8(
                    ptr::with_exposed_provenance(weight), device(input), device(QUANT).cast(),
                    device(out), 1.0, k as i32, n as i32,
                )
            }, operation)
        };

        Self::check(unsafe {
            abyss_hip_memcpy_h2d(device(INPUT).cast(), cur.as_ptr().cast(), size_of_val(cur))
        }, "FFN input upload")?;
        project(gate, INPUT, GATE, EMBEDDING, WIDTH, "FFN gate launch")?;
        project(up, INPUT, UP, EMBEDDING, WIDTH, "FFN up launch")?;
        unsafe { abyss_launch_swiglu_f32(device(GATE), device(UP), device(SWIGLU), HIDDEN_WORDS as i32) };
        Self::check(unsafe { hipGetLastError() }, "FFN SwiGLU launch")?;
        project(down, SWIGLU, DOWN, WIDTH, EMBEDDING, "FFN down launch")?;
        Self::check(unsafe {
            abyss_hip_memcpy_d2h(cur.as_mut_ptr().cast(), device(DOWN).cast(), size_of_val(cur))
        }, "FFN output readback")?;
        Ok(true)
    }
}
