//! Safe Rust FFI bindings to HIP runtime, `kernels/qwen38_gemm.h`, and `kernels/qwen38_ops.h`.

#![allow(dead_code)]

use std::ffi::c_void;
use std::marker::PhantomData;

pub type Qwen38Stream = *mut c_void;
pub type HipEventHandle = *mut c_void;
pub type HipGraphHandle = *mut c_void;
pub type HipGraphExecHandle = *mut c_void;

pub const HIP_STREAM_NON_BLOCKING: u32 = 0x1;
pub const HIP_HOST_REGISTER_MAPPED: u32 = 0x2;
pub const HIP_HOST_REGISTER_READ_ONLY: u32 = 0x8;
pub const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
pub const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;

// Constants from kernels/qwen38_ops.h and kernels/qwen38_turbo4.h
pub const QWEN38_KV_F16: i32 = 0;
pub const QWEN38_KV_Q8_0: i32 = 1;
pub const QWEN38_KV_TURBO4: i32 = 2;
pub const QWEN38_MAX_TREE_NODES: usize = 32;
pub const QWEN38_DFLASH_SWA_WINDOW: usize = 2048;
pub const QWEN38_TURBO4_HEAD_DIM: usize = 256;
pub const QWEN38_TURBO4_HEAD_BYTES: usize = 136;
pub const QWEN38_TURBO4_PARAM_COUNT: usize = 66094;
pub const QWEN38_TURBO4_MAX_SPLITS: usize = 64;

#[cfg(abyss_rocm)]
extern "C" {
    // ---- HIP runtime API (libamdhip64) ----
    pub fn hipGetDeviceCount(count: *mut i32) -> i32;
    pub fn hipSetDevice(device_id: i32) -> i32;
    pub fn hipDeviceSynchronize() -> i32;
    pub fn hipGetErrorString(err: i32) -> *const std::os::raw::c_char;

    pub fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
    pub fn hipFree(ptr: *mut c_void) -> i32;
    pub fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    pub fn hipHostFree(ptr: *mut c_void) -> i32;
    pub fn hipHostRegister(host_ptr: *mut c_void, size: usize, flags: u32) -> i32;
    pub fn hipHostUnregister(host_ptr: *mut c_void) -> i32;
    pub fn hipHostGetDevicePointer(
        dev_ptr: *mut *mut c_void,
        host_ptr: *mut c_void,
        flags: u32,
    ) -> i32;

    pub fn hipStreamCreateWithFlags(stream: *mut Qwen38Stream, flags: u32) -> i32;
    pub fn hipStreamDestroy(stream: Qwen38Stream) -> i32;
    pub fn hipStreamSynchronize(stream: Qwen38Stream) -> i32;

    pub fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        kind: i32,
        stream: Qwen38Stream,
    ) -> i32;
    pub fn hipMemsetAsync(
        dst: *mut c_void,
        value: i32,
        size_bytes: usize,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn hipEventCreate(event: *mut HipEventHandle) -> i32;
    pub fn hipEventDestroy(event: HipEventHandle) -> i32;
    pub fn hipEventRecord(event: HipEventHandle, stream: Qwen38Stream) -> i32;
    pub fn hipEventSynchronize(event: HipEventHandle) -> i32;
    pub fn hipEventElapsedTime(
        ms: *mut f32,
        start: HipEventHandle,
        stop: HipEventHandle,
    ) -> i32;

    pub fn hipStreamBeginCapture(stream: Qwen38Stream, mode: i32) -> i32;
    pub fn hipStreamEndCapture(stream: Qwen38Stream, graph: *mut HipGraphHandle) -> i32;
    pub fn hipGraphDestroy(graph: HipGraphHandle) -> i32;
    pub fn hipGraphInstantiate(
        graph_exec: *mut HipGraphExecHandle,
        graph: HipGraphHandle,
        error_node: *mut *mut c_void,
        log_buf: *mut std::os::raw::c_char,
        buf_size: usize,
    ) -> i32;
    pub fn hipGraphLaunch(graph_exec: HipGraphExecHandle, stream: Qwen38Stream) -> i32;
    pub fn hipGraphExecDestroy(graph_exec: HipGraphExecHandle) -> i32;

    // ---- kernels/qwen38_gemm.h ----
    pub fn qwen38_q8_1_row_bytes(k: i32) -> usize;
    pub fn qwen38_q8_1_decode_bytes(m: i32, k: i32) -> usize;
    pub fn qwen38_q8_1_prefill_bytes(m: i32, k: i32) -> usize;
    pub fn qwen38_lm_head_argmax_workspace_bytes(m: i32, v: i32) -> usize;
    pub fn qwen38_draft_lm_head_top16_workspace_bytes(m: i32, v: i32) -> usize;

    pub fn qwen38_rmsnorm_f32(
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        m: i32,
        k: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_quantize_q8_1(
        x: *const f32,
        out_q8_1: *mut c_void,
        m: i32,
        k: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_rmsnorm_to_q8_1(
        x: *const f32,
        w: *const f32,
        out_q8_1: *mut c_void,
        m: i32,
        k: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_residual_rmsnorm_to_q8_1(
        hidden: *mut f32,
        residual_add: *const f32,
        w: *const f32,
        out_q8_1: *mut c_void,
        m: i32,
        k: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_swiglu_to_q8_1_prefill(
        gate_f32: *const f32,
        up_f32: *const f32,
        out_q8_1: *mut c_void,
        m: i32,
        n: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_gemm_q8_prefill(
        w_q8_0: *const c_void,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_gemm_q8_decode(
        w_q8_0: *const c_void,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_gemm_q8_multi_decode(
        n_mats: i32,
        w_ptrs: *const *const c_void,
        out_ptrs: *const *mut f32,
        n_rows: *const i32,
        x_q8_1: *const c_void,
        m: i32,
        k: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_ffn_gate_up_swiglu_q8_decode(
        w_gate_q8_0: *const c_void,
        w_up_q8_0: *const c_void,
        x_q8_1: *const c_void,
        out_q8_1: *mut c_void,
        m: i32,
        n_ff: i32,
        k: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_lm_head_argmax_q8(
        w_output_q8_0: *const c_void,
        x_q8_1: *const c_void,
        out_argmax_ids: *mut u32,
        out_logits_opt: *mut f32,
        workspace: *mut c_void,
        m: i32,
        v: i32,
        k: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_draft_lm_head_top16_q8(
        w_output_q8_0: *const c_void,
        x_q8_1: *const c_void,
        out_top16_ids: *mut u32,
        out_top16_vals: *mut f32,
        workspace: *mut c_void,
        m: i32,
        v: i32,
        k: i32,
        stream: Qwen38Stream,
    ) -> i32;

    // ---- kernels/qwen38_ops.h ----
    pub fn qwen38_kv_slot_bytes(kv_type: i32, n_head_kv: i32, head_dim: i32) -> usize;
    pub fn qwen38_flash_tree_attn_workspace_bytes(max_m: i32, n_head: i32, head_dim: i32) -> usize;
    pub fn qwen38_dflash_swa_workspace_bytes(max_m: i32, n_head: i32, head_dim: i32) -> usize;

    pub fn qwen38_deltanet_conv1d_prefill(
        qkv_mixed: *const f32,
        conv_w: *const f32,
        conv_hist: *mut f32,
        conv_out: *mut f32,
        conv_dim: i32,
        t: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_deltanet_conv1d_tree(
        qkv_mixed: *const f32,
        conv_w: *const f32,
        conv_hist: *const f32,
        parent: *const i32,
        conv_out: *mut f32,
        conv_dim: i32,
        m: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_deltanet_conv1d_commit(
        conv_hist: *mut f32,
        qkv_mixed: *const f32,
        accepted_nodes: *const i32,
        conv_dim: i32,
        l: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_deltanet_conv1d_commit_batched(
        conv_hist_all: *mut f32,
        qkv_mixed_all: *const f32,
        accepted_nodes: *const i32,
        n_layers: i32,
        conv_dim: i32,
        hist_layer_stride: usize,
        qkv_layer_stride: usize,
        l: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_deltanet_prefill(
        conv_out: *const f32,
        z_gate: *const f32,
        alpha_raw: *const f32,
        beta_raw: *const f32,
        ssm_dt_bias: *const f32,
        ssm_a: *const f32,
        ssm_norm_w: *const f32,
        state: *mut f32,
        core_out: *mut f32,
        t: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_deltanet_tree_verify(
        conv_out: *const f32,
        z_gate: *const f32,
        alpha_raw: *const f32,
        beta_raw: *const f32,
        ssm_dt_bias: *const f32,
        ssm_a: *const f32,
        ssm_norm_w: *const f32,
        state: *const f32,
        parent: *const i32,
        core_out: *mut f32,
        m: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_deltanet_tree_commit(
        conv_out: *const f32,
        alpha_raw: *const f32,
        beta_raw: *const f32,
        ssm_dt_bias: *const f32,
        ssm_a: *const f32,
        state: *mut f32,
        accepted_nodes: *const i32,
        l: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_deltanet_tree_commit_batched(
        conv_out_all: *const f32,
        alpha_raw_all: *const f32,
        beta_raw_all: *const f32,
        ssm_dt_ptrs: *const *const f32,
        ssm_a_ptrs: *const *const f32,
        states_all: *mut f32,
        accepted_nodes: *const i32,
        n_layers: i32,
        conv_out_layer_stride: usize,
        ab_layer_stride: usize,
        state_layer_stride: usize,
        l: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_attn_prep_prefill(
        q_full: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        pos_4d: *const i32,
        q_rot_out: *mut f32,
        gate_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        kv_type: i32,
        t: i32,
        base_pos: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_attn_prep_tree(
        q_full: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        pos_4d: *const i32,
        q_rot_out: *mut f32,
        gate_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        kv_type: i32,
        m: i32,
        base_pos: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_kv_tree_commit(
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        accepted_nodes: *const i32,
        kv_type: i32,
        base_pos: i32,
        l: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_kv_tree_commit_batched(
        k_cache_all: *mut c_void,
        v_cache_all: *mut c_void,
        accepted_nodes: *const i32,
        n_layers: i32,
        kv_type: i32,
        kv_layer_stride_bytes: usize,
        base_pos: i32,
        l: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_flash_attn_prefill(
        q_rot: *const f32,
        gate: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        attn_out: *mut f32,
        kv_type: i32,
        t: i32,
        base_pos: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_flash_tree_attn_decode(
        q_rot: *const f32,
        gate: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        tree_mask: *const u32,
        attn_out: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        kv_type: i32,
        m: i32,
        base_pos: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_capture_feature(
        hidden: *const f32,
        features: *mut f32,
        m: i32,
        hidden_dim: i32,
        n_capture_layers: i32,
        feat_slot: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_compact_features(
        features: *const f32,
        accepted_nodes: *const i32,
        inject_features: *mut f32,
        l: i32,
        feat_dim: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_dflash_conv2(
        x: *const f32,
        dynamic: *const f32,
        base: *const f32,
        residual: *const f32,
        out: *mut f32,
        hidden_size: i32,
        group_size: i32,
        block_size: i32,
        n_tokens: i32,
        side: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_dflash_qk_rope_and_cache(
        q_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        pos_4d: *const i32,
        q_out: *mut f32,
        k_out: *mut f32,
        k_ring: *mut c_void,
        v_ring: *mut c_void,
        kv_is_f16: i32,
        n_tokens: i32,
        base_pos: i32,
        ring_write_pos: i32,
        ring_cap: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_dflash_swa_attn(
        q_rot: *const f32,
        k_ring: *const c_void,
        v_ring: *const c_void,
        k_noise: *const f32,
        v_noise: *const f32,
        attn_out: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        kv_is_f16: i32,
        swa_len: i32,
        m: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_dflash_selector_transitions(
        gate: *const f32,
        top16_ids: *const u32,
        top16_vals: *const f32,
        selector_pred_q8_0: *const c_void,
        selector_succ_q8_0: *const c_void,
        anchor_token: u32,
        transitions_out: *mut f32,
        n_draft: i32,
        vocab_size: i32,
        gate_has_row0: i32,
        stream: Qwen38Stream,
    ) -> i32;
}

#[cfg(abyss_rocm)]
extern "C" {
    // ---- kernels/qwen38_turbo4.h ----
    pub fn qwen38_turbo4_kv_slot_bytes(n_head_kv: i32) -> usize;
    pub fn qwen38_turbo4_tree_attn_workspace_bytes(
        max_m: i32,
        n_head: i32,
        head_dim: i32,
    ) -> usize;

    pub fn qwen38_attn_prep_prefill_turbo4(
        q_full: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        pos_4d: *const i32,
        tq_params: *const f32,
        q_rot_out: *mut f32,
        q_proj_out: *mut f32,
        gate_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        t: i32,
        base_pos: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_attn_prep_tree_turbo4(
        q_full: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        pos_4d: *const i32,
        tq_params: *const f32,
        q_rot_out: *mut f32,
        q_proj_out: *mut f32,
        gate_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        m: i32,
        base_pos: i32,
        eps: f32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_turbo4_rotate_q(
        q_in: *const f32,
        tq_params: *const f32,
        q_rot_out: *mut f32,
        q_proj_out: *mut f32,
        n_tokens: i32,
        n_head: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_kv_tree_commit_turbo4(
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        accepted_nodes: *const i32,
        base_pos: i32,
        l: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_kv_tree_commit_batched_turbo4(
        k_cache_all: *mut c_void,
        v_cache_all: *mut c_void,
        accepted_nodes: *const i32,
        n_layers: i32,
        kv_layer_stride_bytes: usize,
        base_pos: i32,
        l: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_flash_attn_prefill_turbo4(
        q_rot: *const f32,
        q_proj: *const f32,
        gate: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        tq_params: *const f32,
        attn_out: *mut f32,
        t: i32,
        base_pos: i32,
        stream: Qwen38Stream,
    ) -> i32;

    pub fn qwen38_flash_tree_attn_decode_turbo4(
        q_rot: *const f32,
        q_proj: *const f32,
        gate: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        tree_mask: *const u32,
        tq_params: *const f32,
        attn_out: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        m: i32,
        base_pos: i32,
        stream: Qwen38Stream,
    ) -> i32;
}

#[inline]
pub fn hip_error_string(code: i32) -> String {
    #[cfg(abyss_rocm)]
    unsafe {
        let ptr = hipGetErrorString(code);
        if !ptr.is_null() {
            if let Ok(s) = std::ffi::CStr::from_ptr(ptr).to_str() {
                return format!("HIP error {} ({})", code, s);
            }
        }
    }
    format!("HIP error {}", code)
}

#[inline]
pub fn hip_check(code: i32, context: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{}: {}", context, hip_error_string(code)))
    }
}

pub fn rocm_device_available(device_id: i32) -> bool {
    #[cfg(abyss_rocm)]
    unsafe {
        let mut count = 0i32;
        if hipGetDeviceCount(&mut count) == 0 && count > device_id {
            return true;
        }
    }
    let _ = device_id;
    false
}

pub fn set_device(device_id: i32) -> Result<(), String> {
    #[cfg(abyss_rocm)]
    {
        hip_check(unsafe { hipSetDevice(device_id) }, "hipSetDevice")
    }
    #[cfg(not(abyss_rocm))]
    {
        let _ = device_id;
        Err("ROCm support not compiled in".to_string())
    }
}

pub fn device_synchronize() -> Result<(), String> {
    #[cfg(abyss_rocm)]
    {
        hip_check(unsafe { hipDeviceSynchronize() }, "hipDeviceSynchronize")
    }
    #[cfg(not(abyss_rocm))]
    {
        Ok(())
    }
}

/// Pure host fallback matching `qwen38_q8_1_row_bytes(K)` = `((K + 127) / 128) * 144`.
#[inline]
pub fn q8_1_row_bytes(k: usize) -> usize {
    #[cfg(abyss_rocm)]
    {
        unsafe { qwen38_q8_1_row_bytes(k as i32) }
    }
    #[cfg(not(abyss_rocm))]
    {
        ((k + 127) / 128) * 144
    }
}

#[inline]
pub fn q8_1_bytes(m: usize, k: usize) -> usize {
    m * q8_1_row_bytes(k)
}

pub struct HipStream {
    raw: Qwen38Stream,
}

unsafe impl Send for HipStream {}

impl HipStream {
    pub fn new() -> Result<Self, String> {
        #[cfg(abyss_rocm)]
        {
            let mut raw: Qwen38Stream = std::ptr::null_mut();
            hip_check(
                unsafe { hipStreamCreateWithFlags(&mut raw, HIP_STREAM_NON_BLOCKING) },
                "hipStreamCreateWithFlags",
            )?;
            Ok(Self { raw })
        }
        #[cfg(not(abyss_rocm))]
        {
            Err("ROCm support not compiled in".to_string())
        }
    }

    #[inline]
    pub fn raw(&self) -> Qwen38Stream {
        self.raw
    }

    pub fn sync(&self) -> Result<(), String> {
        #[cfg(abyss_rocm)]
        {
            hip_check(unsafe { hipStreamSynchronize(self.raw) }, "hipStreamSynchronize")
        }
        #[cfg(not(abyss_rocm))]
        {
            Ok(())
        }
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        #[cfg(abyss_rocm)]
        if !self.raw.is_null() {
            unsafe {
                let _ = hipStreamSynchronize(self.raw);
                let _ = hipStreamDestroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

pub struct HipEvent {
    raw: HipEventHandle,
}

unsafe impl Send for HipEvent {}

impl HipEvent {
    pub fn new() -> Result<Self, String> {
        #[cfg(abyss_rocm)]
        {
            let mut raw: HipEventHandle = std::ptr::null_mut();
            hip_check(unsafe { hipEventCreate(&mut raw) }, "hipEventCreate")?;
            Ok(Self { raw })
        }
        #[cfg(not(abyss_rocm))]
        {
            Err("ROCm support not compiled in".to_string())
        }
    }

    pub fn record(&self, stream: &HipStream) -> Result<(), String> {
        #[cfg(abyss_rocm)]
        {
            hip_check(unsafe { hipEventRecord(self.raw, stream.raw()) }, "hipEventRecord")
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = stream;
            Ok(())
        }
    }

    pub fn sync(&self) -> Result<(), String> {
        #[cfg(abyss_rocm)]
        {
            hip_check(unsafe { hipEventSynchronize(self.raw) }, "hipEventSynchronize")
        }
        #[cfg(not(abyss_rocm))]
        {
            Ok(())
        }
    }

    pub fn elapsed_ms(start: &HipEvent, end: &HipEvent) -> Result<f32, String> {
        #[cfg(abyss_rocm)]
        {
            let mut ms = 0.0f32;
            hip_check(
                unsafe { hipEventElapsedTime(&mut ms, start.raw, end.raw) },
                "hipEventElapsedTime",
            )?;
            Ok(ms)
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (start, end);
            Ok(0.0)
        }
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        #[cfg(abyss_rocm)]
        if !self.raw.is_null() {
            unsafe {
                let _ = hipEventDestroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

pub struct DeviceBuf<T> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send> Send for DeviceBuf<T> {}

impl<T> DeviceBuf<T> {
    pub fn alloc(len: usize) -> Result<Self, String> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                _marker: PhantomData,
            });
        }
        #[cfg(abyss_rocm)]
        {
            let bytes = len
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| "DeviceBuf allocation byte overflow".to_string())?;
            let mut raw: *mut c_void = std::ptr::null_mut();
            hip_check(unsafe { hipMalloc(&mut raw, bytes) }, "hipMalloc")?;
            if raw.is_null() {
                return Err(format!("hipMalloc returned null for {} bytes", bytes));
            }
            Ok(Self {
                ptr: raw as *mut T,
                len,
                _marker: PhantomData,
            })
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = len;
            Err("ROCm support not compiled in".to_string())
        }
    }

    pub fn alloc_zeroed(len: usize, stream: &HipStream) -> Result<Self, String> {
        let buf = Self::alloc(len)?;
        if len > 0 {
            buf.zero_async(stream)?;
        }
        Ok(buf)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    #[inline]
    pub fn as_void_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    #[inline]
    pub fn as_mut_void_ptr(&mut self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    pub fn zero_async(&self, stream: &HipStream) -> Result<(), String> {
        #[cfg(abyss_rocm)]
        {
            if self.len == 0 {
                return Ok(());
            }
            hip_check(
                unsafe { hipMemsetAsync(self.ptr as *mut c_void, 0, self.byte_len(), stream.raw()) },
                "hipMemsetAsync",
            )
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = stream;
            Ok(())
        }
    }

    pub fn zero_range_async(
        &self,
        elem_offset: usize,
        elem_count: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if elem_count == 0 {
            return Ok(());
        }
        let end = elem_offset
            .checked_add(elem_count)
            .ok_or_else(|| "zero_range_async overflow".to_string())?;
        if end > self.len {
            return Err(format!(
                "zero_range_async out of bounds: {}..{} > {}",
                elem_offset, end, self.len
            ));
        }
        #[cfg(abyss_rocm)]
        {
            let bytes = elem_count * std::mem::size_of::<T>();
            hip_check(
                unsafe {
                    hipMemsetAsync(
                        self.ptr.add(elem_offset) as *mut c_void,
                        0,
                        bytes,
                        stream.raw(),
                    )
                },
                "hipMemsetAsync(range)",
            )
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = stream;
            Ok(())
        }
    }

    pub fn copy_from_host_async_at(
        &mut self,
        elem_offset: usize,
        src: &[T],
        stream: &HipStream,
    ) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        let end = elem_offset
            .checked_add(src.len())
            .ok_or_else(|| "H2D copy_at overflow".to_string())?;
        if end > self.len {
            return Err(format!(
                "H2D copy_at overflow: {}..{} > {}",
                elem_offset, end, self.len
            ));
        }
        #[cfg(abyss_rocm)]
        {
            let bytes = src.len() * std::mem::size_of::<T>();
            hip_check(
                unsafe {
                    hipMemcpyAsync(
                        self.ptr.add(elem_offset) as *mut c_void,
                        src.as_ptr() as *const c_void,
                        bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        stream.raw(),
                    )
                },
                "hipMemcpyAsync(H2D at)",
            )
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (src, stream);
            Err("ROCm support not compiled in".to_string())
        }
    }

    pub fn copy_to_host_async_at(
        &self,
        elem_offset: usize,
        dst: &mut [T],
        stream: &HipStream,
    ) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = elem_offset
            .checked_add(dst.len())
            .ok_or_else(|| "D2H copy_at overflow".to_string())?;
        if end > self.len {
            return Err(format!(
                "D2H copy_at overflow: {}..{} > {}",
                elem_offset, end, self.len
            ));
        }
        #[cfg(abyss_rocm)]
        {
            let bytes = dst.len() * std::mem::size_of::<T>();
            hip_check(
                unsafe {
                    hipMemcpyAsync(
                        dst.as_mut_ptr() as *mut c_void,
                        self.ptr.add(elem_offset) as *const c_void,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        stream.raw(),
                    )
                },
                "hipMemcpyAsync(D2H at)",
            )
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (dst, stream);
            Err("ROCm support not compiled in".to_string())
        }
    }

    pub fn copy_from_host_async(&mut self, src: &[T], stream: &HipStream) -> Result<(), String> {
        if src.len() > self.len {
            return Err(format!(
                "H2D copy overflow: src len {} > dst len {}",
                src.len(),
                self.len
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        #[cfg(abyss_rocm)]
        {
            let bytes = src.len() * std::mem::size_of::<T>();
            hip_check(
                unsafe {
                    hipMemcpyAsync(
                        self.ptr as *mut c_void,
                        src.as_ptr() as *const c_void,
                        bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        stream.raw(),
                    )
                },
                "hipMemcpyAsync(H2D)",
            )
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (src, stream);
            Err("ROCm support not compiled in".to_string())
        }
    }

    pub fn copy_to_host_async(&self, dst: &mut [T], stream: &HipStream) -> Result<(), String> {
        if dst.len() > self.len {
            return Err(format!(
                "D2H copy overflow: dst len {} > src len {}",
                dst.len(),
                self.len
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }
        #[cfg(abyss_rocm)]
        {
            let bytes = dst.len() * std::mem::size_of::<T>();
            hip_check(
                unsafe {
                    hipMemcpyAsync(
                        dst.as_mut_ptr() as *mut c_void,
                        self.ptr as *const c_void,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        stream.raw(),
                    )
                },
                "hipMemcpyAsync(D2H)",
            )
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (dst, stream);
            Err("ROCm support not compiled in".to_string())
        }
    }

    pub fn copy_from_device_async(
        &mut self,
        src: *const T,
        count: usize,
        stream: &HipStream,
    ) -> Result<(), String> {
        if count > self.len {
            return Err(format!(
                "D2D copy overflow: count {} > dst len {}",
                count, self.len
            ));
        }
        if count == 0 {
            return Ok(());
        }
        #[cfg(abyss_rocm)]
        {
            let bytes = count * std::mem::size_of::<T>();
            hip_check(
                unsafe {
                    hipMemcpyAsync(
                        self.ptr as *mut c_void,
                        src as *const c_void,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream.raw(),
                    )
                },
                "hipMemcpyAsync(D2D)",
            )
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (src, count, stream);
            Err("ROCm support not compiled in".to_string())
        }
    }
}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        #[cfg(abyss_rocm)]
        if !self.ptr.is_null() {
            unsafe {
                let _ = hipFree(self.ptr as *mut c_void);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Pinned host memory buffer (`hipHostMalloc`) for fast async DMA transfers.
pub struct PinnedBuf<T> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send> Send for PinnedBuf<T> {}

impl<T: Copy + Default> PinnedBuf<T> {
    pub fn alloc(len: usize) -> Result<Self, String> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                _marker: PhantomData,
            });
        }
        #[cfg(abyss_rocm)]
        {
            let bytes = len
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| "PinnedBuf allocation overflow".to_string())?;
            let mut raw: *mut c_void = std::ptr::null_mut();
            hip_check(unsafe { hipHostMalloc(&mut raw, bytes, 0) }, "hipHostMalloc")?;
            if raw.is_null() {
                return Err(format!("hipHostMalloc returned null for {} bytes", bytes));
            }
            let ptr = raw as *mut T;
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
            slice.fill(T::default());
            Ok(Self {
                ptr,
                len,
                _marker: PhantomData,
            })
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = len;
            Err("ROCm support not compiled in".to_string())
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl<T> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        #[cfg(abyss_rocm)]
        if !self.ptr.is_null() {
            unsafe {
                let _ = hipHostFree(self.ptr as *mut c_void);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct HipGraphExec {
    exec: HipGraphExecHandle,
}

unsafe impl Send for HipGraphExec {}

impl HipGraphExec {
    pub fn capture<F>(stream: &HipStream, record_fn: F) -> Result<Self, String>
    where
        F: FnOnce() -> Result<(), String>,
    {
        #[cfg(abyss_rocm)]
        {
            hip_check(
                unsafe { hipStreamBeginCapture(stream.raw(), HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
                "hipStreamBeginCapture",
            )?;
            let res = record_fn();
            let mut graph: HipGraphHandle = std::ptr::null_mut();
            let end_status = unsafe { hipStreamEndCapture(stream.raw(), &mut graph) };
            res?;
            hip_check(end_status, "hipStreamEndCapture")?;
            let mut exec: HipGraphExecHandle = std::ptr::null_mut();
            let inst_status = unsafe {
                hipGraphInstantiate(
                    &mut exec,
                    graph,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                )
            };
            unsafe {
                let _ = hipGraphDestroy(graph);
            }
            hip_check(inst_status, "hipGraphInstantiate")?;
            Ok(Self { exec })
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = (stream, record_fn);
            Err("ROCm support not compiled in".to_string())
        }
    }

    pub fn launch(&self, stream: &HipStream) -> Result<(), String> {
        #[cfg(abyss_rocm)]
        {
            hip_check(unsafe { hipGraphLaunch(self.exec, stream.raw()) }, "hipGraphLaunch")
        }
        #[cfg(not(abyss_rocm))]
        {
            let _ = stream;
            Err("ROCm support not compiled in".to_string())
        }
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        #[cfg(abyss_rocm)]
        if !self.exec.is_null() {
            unsafe {
                let _ = hipGraphExecDestroy(self.exec);
            }
            self.exec = std::ptr::null_mut();
        }
    }
}
