use crate::gguf::GgufFile;
use crate::quant::{gemm_quant_f32, quantize_row_q8_1_blocks, BlockQ8_1, GgmlType, KvCacheType};
use std::sync::{Mutex, OnceLock};

#[cfg(abyss_rocm)]
use std::ffi::c_void;

#[cfg(abyss_rocm)]
extern "C" {
    pub fn abyss_hip_device_count() -> i32;
    pub fn abyss_hip_init(
        device_id: i32,
        name_buf: *mut u8,
        name_buf_len: i32,
        free_mem: *mut usize,
        total_mem: *mut usize,
    ) -> i32;
    pub fn abyss_hip_malloc(bytes: usize) -> *mut c_void;
    pub fn abyss_hip_free(ptr: *mut c_void);
    pub fn abyss_hip_memset(dst: *mut c_void, val: i32, bytes: usize) -> i32;
    pub fn abyss_hip_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn abyss_hip_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn abyss_hip_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn abyss_hip_synchronize() -> i32;
    pub fn abyss_launch_rmsnorm_f32(
        d_x: *const f32,
        d_weight: *const f32,
        d_out: *mut f32,
        dim: i32,
        n_tokens: i32,
        eps: f32,
    );
    pub fn abyss_launch_swiglu_f32(
        d_gate: *const f32,
        d_up: *const f32,
        d_out: *mut f32,
        total_elements: i32,
    );
    pub fn abyss_launch_add_f32(d_dst: *mut f32, d_src: *const f32, total_elements: i32);
    pub fn abyss_launch_gemm_q8_0(
        d_weights_q8_0: *const c_void,
        d_acts_f32: *const f32,
        d_acts_q8_1_scratch: *mut c_void,
        d_bias: *const f32,
        d_out: *mut f32,
        weight_scale: f32,
        n_cols: i32,
        n_rows: i32,
        m_tokens: i32,
    );
    pub(crate) fn abyss_exact_q8_prefill_workspace_bytes(k: usize, n: usize, m: usize) -> usize;
    pub(crate) fn abyss_launch_exact_prefill_extract_features(
        hidden: *const f32,
        features: *mut f32,
        tokens: usize,
        width: usize,
        feature_stride: usize,
    ) -> i32;
    pub(crate) fn abyss_launch_exact_q8_prefill(
        weights: *const c_void,
        acts: *const f32,
        q8: *mut c_void,
        workspace: *mut c_void,
        out: *mut f32,
        k: i32,
        n: i32,
        m: i32,
    ) -> i32;
    pub(crate) fn abyss_launch_dflash2_tree_attention(
        query: *const f32,
        gate: *const f32,
        keys: *const c_void,
        values: *const c_void,
        mask: *const u16,
        output: *mut f32,
        workspace: *mut f32,
        past: i32,
        q8: i32,
    ) -> i32;
    pub fn abyss_launch_gemm_rocmfp4_fast(
        d_weights_fp4: *const c_void,
        d_acts_f32: *const f32,
        d_bias: *const f32,
        d_out: *mut f32,
        weight_scale: f32,
        n_cols: i32,
        n_rows: i32,
        m_tokens: i32,
    );
    pub fn abyss_launch_gemm_f16(
        d_weights_f16: *const c_void,
        d_acts_f32: *const f32,
        d_bias: *const f32,
        d_out: *mut f32,
        weight_scale: f32,
        n_cols: i32,
        n_rows: i32,
        m_tokens: i32,
    );
    pub fn abyss_launch_gemm_f32(
        d_weights_f32: *const c_void,
        d_acts_f32: *const f32,
        d_bias: *const f32,
        d_out: *mut f32,
        weight_scale: f32,
        n_cols: i32,
        n_rows: i32,
        m_tokens: i32,
    );
    pub fn abyss_launch_deltanet_conv1d_silu(
        d_qkv_mixed: *const f32,
        d_conv_w: *const f32,
        d_conv_hist_bank: *mut f32,
        d_conv_out: *mut f32,
        d_parent_slot: *const i32,
        d_out_slot: *const i32,
        conv_dim: i32,
        d_conv: i32,
        m_tokens: i32,
    );
    pub fn abyss_launch_gated_deltanet_tree_step(
        d_qkv_conv_silu: *const f32,
        d_z_gate: *const f32,
        d_alpha_raw: *const f32,
        d_beta_raw: *const f32,
        d_ssm_dt_bias: *const f32,
        d_ssm_a: *const f32,
        d_ssm_norm_w: *const f32,
        d_state_bank: *mut f32,
        d_parent_slot: *const i32,
        d_out_slot: *const i32,
        d_attn_out: *mut f32,
        m_tokens: i32,
        eps: f32,
    );
    pub fn abyss_launch_tree_flash_decoding_gqa_f16(
        d_q_normed: *const f32,
        d_gate: *const f32,
        d_k_cache_f16: *const u16,
        d_v_cache_f16: *const u16,
        d_tree_mask: *const u16,
        d_attn_out: *mut f32,
        n_tokens: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        base_n_past: i32,
    );
    pub fn abyss_launch_tree_flash_decoding_gqa_q8_0(
        d_q_normed: *const f32,
        d_gate: *const f32,
        d_k_cache_q8: *const c_void,
        d_v_cache_q8: *const c_void,
        d_tree_mask: *const u16,
        d_attn_out: *mut f32,
        n_tokens: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        base_n_past: i32,
    );
    pub fn abyss_launch_fused_residual_rmsnorm_q8_1(
        d_hidden_inout: *mut f32,
        d_residual: *const f32,
        d_norm_weight: *const f32,
        d_normed_out: *mut f32,
        d_q8_1_out: *mut c_void,
        dim: i32,
        n_tokens: i32,
        eps: f32,
    );
    pub fn abyss_launch_fused_qkv_gate_imrope_kv_append(
        d_q_full: *const f32,
        d_k_in: *const f32,
        d_v_in: *const f32,
        d_q_norm_w: *const f32,
        d_k_norm_w: *const f32,
        d_pos_4d: *const i32,
        d_q_out: *mut f32,
        d_gate_out: *mut f32,
        d_k_cache_f16: *mut u16,
        d_v_cache_f16: *mut u16,
        d_k_cache_q8: *mut c_void,
        d_v_cache_q8: *mut c_void,
        n_tokens: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        n_rot: i32,
        s0: i32,
        s1: i32,
        s2: i32,
        is_imrope: i32,
        freq_base: f32,
        eps: f32,
        base_n_past: i32,
    );
    pub(crate) fn abyss_launch_qkv_imrope_prepare(
        q_full: *const f32, k_in: *const f32,
        q_norm_w: *const f32, k_norm_w: *const f32, pos_4d: *const i32,
        q_out: *mut f32, gate_out: *mut f32, k_prepared: *mut f32,
        n_tokens: i32, n_head: i32, n_head_kv: i32, head_dim: i32, n_rot: i32,
        s0: i32, s1: i32, s2: i32, is_imrope: i32, freq_base: f32, eps: f32,
    ) -> i32;
    pub(crate) fn abyss_launch_turboquant_append(
        k: *const f32, v: *const f32, kcache: *mut c_void, vcache: *mut c_void,
        params: *const f32, n_tokens: i32, n_head_kv: i32, base_n_past: i32,
    ) -> i32;
    pub(crate) fn abyss_launch_turboquant_attention(
        q: *const f32, gate: *const f32, kcache: *const c_void, vcache: *const c_void,
        masks: *const u16, out: *mut f32, params: *const f32,
        n_tokens: i32, n_head: i32, n_head_kv: i32, base_n_past: i32,
    ) -> i32;
}

#[derive(Debug, Clone)]
struct GpuMappedRegion {
    host_start: usize,
    host_end: usize,
    dev_ptr: usize,
}

static GPU_REGIONS: OnceLock<Mutex<Vec<GpuMappedRegion>>> = OnceLock::new();

#[cfg(abyss_rocm)]
#[derive(Default)]
struct GpuScratch {
    acts_ptr: usize,
    acts_cap: usize,
    q8_1_ptr: usize,
    q8_1_cap: usize,
    out_ptr: usize,
    out_cap: usize,
    bias_ptr: usize,
    bias_cap: usize,
    tmp_w_ptr: usize,
    tmp_w_cap: usize,
}

#[cfg(abyss_rocm)]
static GPU_SCRATCH: OnceLock<Mutex<GpuScratch>> = OnceLock::new();

#[cfg(abyss_rocm)]
fn ensure_scratch_buf(ptr: &mut usize, cap: &mut usize, needed: usize) -> Option<*mut c_void> {
    if needed == 0 {
        return Some(std::ptr::null_mut());
    }
    if *cap >= needed && *ptr != 0 {
        return Some(*ptr as *mut c_void);
    }
    unsafe {
        if *ptr != 0 {
            abyss_hip_free(*ptr as *mut c_void);
            *ptr = 0;
            *cap = 0;
        }
        let alloc_bytes = needed.next_power_of_two().max(4096);
        let p = abyss_hip_malloc(alloc_bytes);
        if p.is_null() {
            return None;
        }
        *ptr = p as usize;
        *cap = alloc_bytes;
        Some(p)
    }
}

#[cfg(abyss_rocm)]
fn check_host_mem_available_guard(needed_bytes: usize) -> Result<(), String> {
    const MIN_FREE_HEADROOM_BYTES: usize = 24 * 1024 * 1024 * 1024;
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: usize = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let avail = kb.saturating_mul(1024);
                if avail < needed_bytes.saturating_add(MIN_FREE_HEADROOM_BYTES) {
                    return Err(format!(
                        "OOM guard tripped: MemAvailable={} MiB < needed {} MiB + 24576 MiB headroom",
                        avail / (1024 * 1024),
                        needed_bytes / (1024 * 1024),
                    ));
                }
            }
        }
    }
    Ok(())
}

pub fn register_gguf_on_gpu(gguf: &GgufFile) -> Result<bool, String> {
    #[cfg(abyss_rocm)]
    {
        if unsafe { abyss_hip_device_count() } <= 0 {
            return Ok(false);
        }
        let slice = gguf.store.as_slice();
        if gguf.data_offset >= slice.len() {
            return Ok(true);
        }
        let data = &slice[gguf.data_offset..];
        let host_start = data.as_ptr() as usize;
        let host_end = host_start + data.len();

        let regions_lock = GPU_REGIONS.get_or_init(|| Mutex::new(Vec::new()));
        let mut regions = regions_lock.lock().unwrap();
        if regions
            .iter()
            .any(|r| host_start >= r.host_start && host_end <= r.host_end)
        {
            return Ok(true);
        }

        check_host_mem_available_guard(data.len())?;

        let dev_ptr = unsafe { abyss_hip_malloc(data.len()) };
        if dev_ptr.is_null() {
            return Ok(false);
        }
        let chunk_size = 128 * 1024 * 1024;
        let mut off = 0usize;
        while off < data.len() {
            let cur = (data.len() - off).min(chunk_size);
            let rc = unsafe {
                abyss_hip_memcpy_h2d(
                    (dev_ptr as usize + off) as *mut c_void,
                    data[off..off + cur].as_ptr() as *const c_void,
                    cur,
                )
            };
            if rc != 0 {
                unsafe { abyss_hip_free(dev_ptr) };
                return Err("hipMemcpyHostToDevice failed uploading GGUF weights".to_string());
            }
            off += cur;
        }
        regions.push(GpuMappedRegion {
            host_start,
            host_end,
            dev_ptr: dev_ptr as usize,
        });
        return Ok(true);
    }
    #[cfg(not(abyss_rocm))]
    {
        let _ = gguf;
        let _ = &GPU_REGIONS;
        Ok(false)
    }
}

pub fn resolve_gpu_ptr(bytes: &[u8]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    let addr = bytes.as_ptr() as usize;
    let end = addr + bytes.len();
    let regions_lock = GPU_REGIONS.get_or_init(|| Mutex::new(Vec::new()));
    let regions = regions_lock.lock().unwrap();
    for r in regions.iter() {
        if addr >= r.host_start && end <= r.host_end {
            return Some(r.dev_ptr + (addr - r.host_start));
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub backend_name: String,
    pub device_name: String,
    pub free_mib: usize,
    pub total_mib: usize,
    pub is_rocm_gfx1151: bool,
}

impl DeviceInfo {
    pub fn detect(device_id: i32) -> Self {
        #[cfg(abyss_rocm)]
        unsafe {
            if abyss_hip_device_count() > device_id {
                let mut name_buf = [0u8; 128];
                let mut free_mem = 0usize;
                let mut total_mem = 0usize;
                if abyss_hip_init(
                    device_id,
                    name_buf.as_mut_ptr(),
                    name_buf.len() as i32,
                    &mut free_mem,
                    &mut total_mem,
                ) == 0
                {
                    let len = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
                    let dev_name = String::from_utf8_lossy(&name_buf[..len]).into_owned();
                    return Self {
                        backend_name: format!("ROCm/HIP (ROCm{})", device_id),
                        device_name: dev_name,
                        free_mib: free_mem / (1024 * 1024),
                        total_mib: total_mem / (1024 * 1024),
                        is_rocm_gfx1151: true,
                    };
                }
            }
        }
        let _ = device_id;
        Self {
            backend_name: "CPU Reference / Unified Memory".to_string(),
            device_name: "Host CPU (Fallback / Local Test)".to_string(),
            free_mib: 120_832,
            total_mib: 126_423,
            is_rocm_gfx1151: false,
        }
    }
}

#[derive(Debug)]
pub struct HipResidentArena {
    pub act_a_ptr: usize,
    pub act_b_ptr: usize,
    pub q8_1_scratch_ptr: usize,
    pub kv_arena_bytes: usize,
    pub state_bank_bytes: usize,
    pub total_allocated_bytes: usize,
    pub is_device_resident: bool,
}

impl HipResidentArena {
    pub fn allocate(
        n_embd: usize,
        n_ff: usize,
        max_batch_tokens: usize,
        ctx_size: usize,
        n_full_attn_layers: usize,
        kv_dim: usize,
        kv_type: KvCacheType,
        n_recurrent_layers: usize,
        max_tree_slots: usize,
        ssm_state_elems: usize,
    ) -> Self {
        let act_bytes = max_batch_tokens * n_ff.max(n_embd) * 4;
        let q8_1_bytes = max_batch_tokens * (n_ff.max(n_embd) / 32).max(1) * 36;
        let kv_arena_bytes = n_full_attn_layers * ctx_size * 2 * kv_type.row_bytes(kv_dim.max(32));
        let state_bank_bytes = n_recurrent_layers * max_tree_slots * ssm_state_elems * 4;

        #[cfg(abyss_rocm)]
        unsafe {
            let p_a = abyss_hip_malloc(act_bytes);
            let p_b = abyss_hip_malloc(act_bytes);
            let p_q = abyss_hip_malloc(q8_1_bytes);
            if !p_a.is_null() && !p_b.is_null() && !p_q.is_null() {
                return Self {
                    act_a_ptr: p_a as usize,
                    act_b_ptr: p_b as usize,
                    q8_1_scratch_ptr: p_q as usize,
                    kv_arena_bytes,
                    state_bank_bytes,
                    total_allocated_bytes: act_bytes * 2 + q8_1_bytes,
                    is_device_resident: true,
                };
            }
            if !p_a.is_null() {
                abyss_hip_free(p_a);
            }
            if !p_b.is_null() {
                abyss_hip_free(p_b);
            }
            if !p_q.is_null() {
                abyss_hip_free(p_q);
            }
        }

        Self {
            act_a_ptr: 0,
            act_b_ptr: 0,
            q8_1_scratch_ptr: 0,
            kv_arena_bytes,
            state_bank_bytes,
            total_allocated_bytes: act_bytes * 2 + q8_1_bytes,
            is_device_resident: false,
        }
    }
}

impl Drop for HipResidentArena {
    fn drop(&mut self) {
        #[cfg(abyss_rocm)]
        if self.is_device_resident {
            unsafe {
                if self.act_a_ptr != 0 {
                    abyss_hip_free(self.act_a_ptr as *mut c_void);
                }
                if self.act_b_ptr != 0 {
                    abyss_hip_free(self.act_b_ptr as *mut c_void);
                }
                if self.q8_1_scratch_ptr != 0 {
                    abyss_hip_free(self.q8_1_scratch_ptr as *mut c_void);
                }
            }
        }
    }
}

pub fn rmsnorm_batch(x: &[f32], weight: &[f32], out: &mut [f32], dim: usize, n_tokens: usize, eps: f32) {
    debug_assert_eq!(x.len(), n_tokens * dim);
    debug_assert_eq!(out.len(), n_tokens * dim);
    debug_assert_eq!(weight.len(), dim);

    for t in 0..n_tokens {
        let x_row = &x[t * dim..(t + 1) * dim];
        let out_row = &mut out[t * dim..(t + 1) * dim];
        let mut sum_sq = 0.0f32;
        for &v in x_row {
            sum_sq = v.mul_add(v, sum_sq);
        }
        let inv_rms = 1.0 / (sum_sq / (dim as f32) + eps).sqrt();
        for i in 0..dim {
            out_row[i] = x_row[i] * inv_rms * weight[i];
        }
    }
}

pub fn fused_residual_rmsnorm_q8_1(
    hidden: &mut [f32],
    residual: Option<&[f32]>,
    weight: &[f32],
    normed_out: &mut [f32],
    mut q8_1_out: Option<&mut [BlockQ8_1]>,
    dim: usize,
    n_tokens: usize,
    eps: f32,
) {
    if let Some(res) = residual {
        for i in 0..hidden.len() {
            hidden[i] += res[i];
        }
    }
    rmsnorm_batch(hidden, weight, normed_out, dim, n_tokens, eps);
    if let Some(ref mut q8_buf) = q8_1_out {
        if dim % 32 == 0 {
            quantize_row_q8_1_blocks(normed_out, q8_buf);
        }
    }
}

pub fn swiglu_batch(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    for i in 0..gate.len() {
        let g = gate[i];
        let silu = g / (1.0 + (-g).exp());
        out[i] = silu * up[i];
    }
}

pub fn apply_mrope_in_place_mode(
    tensor: &mut [f32],
    pos_4d: &[[i32; 4]],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    n_rot: usize,
    sections: [usize; 4],
    is_imrope: bool,
    freq_base: f32,
) {
    debug_assert_eq!(tensor.len(), n_tokens * n_heads * head_dim);
    debug_assert_eq!(pos_4d.len(), n_tokens);
    let half_rot = n_rot / 2;
    let sec0_end = sections[0];
    let sec1_end = sec0_end + sections[1];
    let sec2_end = sec1_end + sections[2];

    for tok in 0..n_tokens {
        let coords = pos_4d[tok];
        for h in 0..n_heads {
            let head_slice = &mut tensor[(tok * n_heads + h) * head_dim..(tok * n_heads + h + 1) * head_dim];
            for pair_idx in 0..half_rot {
                let sec = if is_imrope {
                    if pair_idx < 3 * sections[1] && (pair_idx % 3) == 1 {
                        1
                    } else if pair_idx < 3 * sections[2] && (pair_idx % 3) == 2 {
                        2
                    } else if pair_idx < 3 * sections[0] && (pair_idx % 3) == 0 {
                        0
                    } else {
                        3
                    }
                } else if pair_idx < sec0_end {
                    0
                } else if pair_idx < sec1_end {
                    1
                } else if pair_idx < sec2_end {
                    2
                } else {
                    3
                };
                let p = coords[sec] as f32;
                let freq_exp = (2 * pair_idx) as f32 / (n_rot as f32);
                let theta = p * freq_base.powf(-freq_exp);
                let (sin_t, cos_t) = theta.sin_cos();

                let x0 = head_slice[pair_idx];
                let x1 = head_slice[pair_idx + half_rot];
                head_slice[pair_idx] = x0 * cos_t - x1 * sin_t;
                head_slice[pair_idx + half_rot] = x0 * sin_t + x1 * cos_t;
            }
        }
    }
}

pub fn apply_mrope_in_place(
    tensor: &mut [f32],
    pos_4d: &[[i32; 4]],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    n_rot: usize,
    sections: [usize; 4],
    freq_base: f32,
) {
    apply_mrope_in_place_mode(
        tensor, pos_4d, n_tokens, n_heads, head_dim, n_rot, sections, false, freq_base,
    );
}

pub fn fused_qkv_gate_imrope_kv_prep(
    q_full: &[f32],
    k_cur: &[f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    pos_4d: &[[i32; 4]],
    n_tokens: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    sections: [usize; 4],
    freq_base: f32,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let q_full_dim = n_head * head_dim * 2;
    let q_dim = n_head * head_dim;
    let mut q_cur = vec![0.0f32; n_tokens * q_dim];
    let mut gate = vec![0.0f32; n_tokens * q_dim];
    for t in 0..n_tokens {
        for h in 0..n_head {
            let src_base = t * q_full_dim + h * (2 * head_dim);
            let dst_base = t * q_dim + h * head_dim;
            q_cur[dst_base..dst_base + head_dim].copy_from_slice(&q_full[src_base..src_base + head_dim]);
            gate[dst_base..dst_base + head_dim].copy_from_slice(&q_full[src_base + head_dim..src_base + 2 * head_dim]);
        }
    }
    let mut q_normed = vec![0.0f32; q_cur.len()];
    let mut k_normed = vec![0.0f32; k_cur.len()];
    rmsnorm_batch(&q_cur, q_norm_w, &mut q_normed, head_dim, n_tokens * n_head, eps);
    rmsnorm_batch(k_cur, k_norm_w, &mut k_normed, head_dim, n_tokens * n_head_kv, eps);
    apply_mrope_in_place_mode(
        &mut q_normed, pos_4d, n_tokens, n_head, head_dim, n_rot, sections, true, freq_base,
    );
    apply_mrope_in_place_mode(
        &mut k_normed, pos_4d, n_tokens, n_head_kv, head_dim, n_rot, sections, true, freq_base,
    );
    (q_normed, k_normed, gate)
}

#[cfg(abyss_rocm)]
fn try_dispatch_gemm_gpu(
    weights_raw: &[u8],
    dtype: GgmlType,
    weight_scale: f32,
    bias: Option<&[f32]>,
    acts: &[f32],
    out: &mut [f32],
    n_cols: usize,
    n_rows: usize,
    m_tokens: usize,
) -> bool {
    if m_tokens == 0 || n_rows == 0 || n_cols == 0 {
        return true;
    }
    if !matches!(
        dtype,
        GgmlType::Q8_0 | GgmlType::Q4_0RocmFp4Fast | GgmlType::F16 | GgmlType::F32
    ) {
        return false;
    }
    if matches!(dtype, GgmlType::Q8_0 | GgmlType::Q4_0RocmFp4Fast) && n_cols % 32 != 0 {
        return false;
    }
    if unsafe { abyss_hip_device_count() } <= 0 {
        return false;
    }

    let mapped_w = resolve_gpu_ptr(weights_raw);
    let scratch_lock = GPU_SCRATCH.get_or_init(|| Mutex::new(GpuScratch::default()));
    let mut sc_guard = scratch_lock.lock().unwrap();
    let sc = &mut *sc_guard;

    let d_w = if let Some(ptr) = mapped_w {
        ptr as *const c_void
    } else {
        let Some(tmp_w) = ensure_scratch_buf(&mut sc.tmp_w_ptr, &mut sc.tmp_w_cap, weights_raw.len()) else {
            return false;
        };
        if unsafe { abyss_hip_memcpy_h2d(tmp_w, weights_raw.as_ptr() as *const c_void, weights_raw.len()) } != 0 {
            return false;
        }
        tmp_w as *const c_void
    };

    let acts_bytes = acts.len() * 4;
    let out_bytes = out.len() * 4;
    let q8_bytes = m_tokens * (n_cols / 32).max(1) * 36;

    let Some(d_acts) = ensure_scratch_buf(&mut sc.acts_ptr, &mut sc.acts_cap, acts_bytes) else {
        return false;
    };
    let Some(d_out) = ensure_scratch_buf(&mut sc.out_ptr, &mut sc.out_cap, out_bytes) else {
        return false;
    };
    let Some(d_q8) = ensure_scratch_buf(&mut sc.q8_1_ptr, &mut sc.q8_1_cap, q8_bytes) else {
        return false;
    };

    let d_bias = if let Some(b) = bias {
        let Some(bp) = ensure_scratch_buf(&mut sc.bias_ptr, &mut sc.bias_cap, b.len() * 4) else {
            return false;
        };
        if unsafe { abyss_hip_memcpy_h2d(bp, b.as_ptr() as *const c_void, b.len() * 4) } != 0 {
            return false;
        }
        bp as *const f32
    } else {
        std::ptr::null()
    };

    if unsafe { abyss_hip_memcpy_h2d(d_acts, acts.as_ptr() as *const c_void, acts_bytes) } != 0 {
        return false;
    }

    unsafe {
        match dtype {
            GgmlType::Q8_0 => abyss_launch_gemm_q8_0(
                d_w,
                d_acts as *const f32,
                d_q8,
                d_bias,
                d_out as *mut f32,
                weight_scale,
                n_cols as i32,
                n_rows as i32,
                m_tokens as i32,
            ),
            GgmlType::Q4_0RocmFp4Fast => abyss_launch_gemm_rocmfp4_fast(
                d_w,
                d_acts as *const f32,
                d_bias,
                d_out as *mut f32,
                weight_scale,
                n_cols as i32,
                n_rows as i32,
                m_tokens as i32,
            ),
            GgmlType::F16 => abyss_launch_gemm_f16(
                d_w,
                d_acts as *const f32,
                d_bias,
                d_out as *mut f32,
                weight_scale,
                n_cols as i32,
                n_rows as i32,
                m_tokens as i32,
            ),
            GgmlType::F32 => abyss_launch_gemm_f32(
                d_w,
                d_acts as *const f32,
                d_bias,
                d_out as *mut f32,
                weight_scale,
                n_cols as i32,
                n_rows as i32,
                m_tokens as i32,
            ),
            _ => unreachable!(),
        }
        abyss_hip_memcpy_d2h(out.as_mut_ptr() as *mut c_void, d_out, out_bytes) == 0
    }
}

pub fn dispatch_gemm(
    weights_raw: &[u8],
    dtype: GgmlType,
    weight_scale: f32,
    bias: Option<&[f32]>,
    acts: &[f32],
    out: &mut [f32],
    n_cols: usize,
    n_rows: usize,
    m_tokens: usize,
) {
    #[cfg(abyss_rocm)]
    if try_dispatch_gemm_gpu(
        weights_raw,
        dtype,
        weight_scale,
        bias,
        acts,
        out,
        n_cols,
        n_rows,
        m_tokens,
    ) {
        return;
    }

    gemm_quant_f32(
        weights_raw,
        dtype,
        weight_scale,
        bias,
        acts,
        out,
        n_cols,
        n_rows,
        m_tokens,
    );
}

#[cfg(all(test, abyss_rocm))]
#[path = "hip_recurrence_tests.rs"]
mod hip_recurrence_tests;

#[cfg(all(test, abyss_rocm))]
mod rocm_tests {
    use super::*;
    use crate::quant::{quantize_f32_to_q8_0, quantize_f32_to_rocmfp4_fast};

    #[test]
    fn test_hip_q8_0_and_rocmfp4_gemm_parity() {
        if unsafe { abyss_hip_device_count() } <= 0 {
            return;
        }
        let n_cols = 256usize;
        let n_rows = 64usize;
        let w_f32: Vec<f32> = (0..n_rows * n_cols)
            .map(|i| ((i as f32) * 0.037).sin() * 1.8)
            .collect();
        let w_q8 = quantize_f32_to_q8_0(&w_f32);
        let w_fp4 = quantize_f32_to_rocmfp4_fast(&w_f32);

        for &m_tokens in &[1usize, 4, 16] {
            let acts: Vec<f32> = (0..m_tokens * n_cols)
                .map(|i| ((i as f32) * 0.053).cos() * 0.9)
                .collect();

            let mut cpu_q8 = vec![0.0f32; m_tokens * n_rows];
            let mut gpu_q8 = vec![0.0f32; m_tokens * n_rows];
            gemm_quant_f32(&w_q8, GgmlType::Q8_0, 1.0, None, &acts, &mut cpu_q8, n_cols, n_rows, m_tokens);
            assert!(try_dispatch_gemm_gpu(&w_q8, GgmlType::Q8_0, 1.0, None, &acts, &mut gpu_q8, n_cols, n_rows, m_tokens));
            for i in 0..cpu_q8.len() {
                assert!(
                    (cpu_q8[i] - gpu_q8[i]).abs() < 0.25,
                    "q8 mismatch m={} i={}: cpu={} gpu={}",
                    m_tokens,
                    i,
                    cpu_q8[i],
                    gpu_q8[i]
                );
            }

            let mut cpu_fp4 = vec![0.0f32; m_tokens * n_rows];
            let mut gpu_fp4 = vec![0.0f32; m_tokens * n_rows];
            gemm_quant_f32(&w_fp4, GgmlType::Q4_0RocmFp4Fast, 1.0, None, &acts, &mut cpu_fp4, n_cols, n_rows, m_tokens);
            assert!(try_dispatch_gemm_gpu(&w_fp4, GgmlType::Q4_0RocmFp4Fast, 1.0, None, &acts, &mut gpu_fp4, n_cols, n_rows, m_tokens));
            for i in 0..cpu_fp4.len() {
                assert!(
                    (cpu_fp4[i] - gpu_fp4[i]).abs() < 1e-2,
                    "fp4 mismatch m={} i={}: cpu={} gpu={}",
                    m_tokens,
                    i,
                    cpu_fp4[i],
                    gpu_fp4[i]
                );
            }
        }
    }
}
