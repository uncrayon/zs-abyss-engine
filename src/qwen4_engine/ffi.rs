//! Safe Rust FFI bindings for the `Qwen4-35B-A3B` (`qwen4moe`) ROCm/gfx1151 engine:
//! - All 49 `qwen4m_*` symbols from `kernels/qwen4_ops.h`
//! - All 12 `qwen4m_turbo4_*` symbols from `kernels/qwen4_turbo4.h`
//! - Flagship `Q8_0` dense / multi-decode / INT8 WMMA prefill / SwiGLU / LM-head symbols from
//!   `kernels/qwen38_gemm.h`
//! - Generic multi-quant / BF16 / Abyss-Native `102..105` / MoE / GPU Top-256 sampler symbols from
//!   `kernels/qwen4exp_quant.h`, `kernels/qwen4exp_native_quant.h`, and `kernels/qwen4exp_ops.h`
//! - Re-exported HIP RAII wrappers (`HipStream`, `HipEvent`, `DeviceBuf`, `PinnedBuf`, `HipGraphExec`)
//!   from `crate::qwen38_engine::ffi`.

#![allow(dead_code)]

#[cfg(abyss_rocm)]
use std::ffi::c_void;

pub use crate::qwen38_engine::ffi::{
    hip_check, rocm_device_available, set_device, DeviceBuf, HipEvent, HipGraphExec, HipStream,
    PinnedBuf, Qwen38Stream as Qwen4mStream, HIP_HOST_REGISTER_MAPPED,
    HIP_HOST_REGISTER_READ_ONLY, HIP_MEMCPY_DEVICE_TO_DEVICE, HIP_MEMCPY_DEVICE_TO_HOST,
    HIP_MEMCPY_HOST_TO_DEVICE,
};

#[cfg(abyss_rocm)]
pub use crate::qwen38_engine::ffi::{
    hipDeviceSynchronize, hipFree, hipGetDeviceCount, hipHostFree, hipHostGetDevicePointer,
    hipHostMalloc, hipHostRegister, hipHostUnregister, hipMalloc, hipMemcpyAsync,
};

// Constants from kernels/qwen4_ops.h & kernels/qwen4_turbo4.h
pub const QWEN4M_KV_F16: i32 = 0;
pub const QWEN4M_KV_Q8_0: i32 = 1;
pub const QWEN4M_KV_TURBO4: i32 = 2;

pub const QWEN4M_DN_STATE_F32: i32 = 0;
pub const QWEN4M_DN_STATE_F16: i32 = 1;

pub const QWEN4M_Q8_FMT_GROUP128: i32 = 0;
pub const QWEN4M_Q8_FMT_FAST32: i32 = 1;

pub const QWEN4M_HIDDEN_SIZE: usize = 2048;
pub const QWEN4M_HC_COUNT: usize = 4;
pub const QWEN4M_HC_LOWRANK: usize = 256;

pub const QWEN4M_DN_K_HEADS: usize = 16;
pub const QWEN4M_DN_V_HEADS: usize = 32;
pub const QWEN4M_DN_HEAD_DIM: usize = 128;
pub const QWEN4M_DN_QKV_DIM: usize = 8192;
pub const QWEN4M_DN_VAL_DIM: usize = 4096;

pub const QWEN4M_QSA_Q_HEADS: usize = 16;
pub const QWEN4M_QSA_KV_HEADS: usize = 2;
pub const QWEN4M_QSA_HEAD_DIM: usize = 256;
pub const QWEN4M_QSA_IDX_HEADS: usize = 4;
pub const QWEN4M_QSA_IDX_DIM: usize = 128;
pub const QWEN4M_QSA_COMPRESS: usize = 4;
pub const QWEN4M_QSA_TOP_K_BLOCKS: usize = 512;

pub const QWEN4M_PLE_NGRAM_SIZE: usize = 3;
pub const QWEN4M_PLE_NGRAM_HEADS: usize = 16;
pub const QWEN4M_PLE_HEAD_DIM: usize = 128;
pub const QWEN4M_PLE_EMBED_DIM: usize = 2048;
pub const QWEN4M_PLE_CONV_KERN: usize = 4;
pub const QWEN4M_PLE_CONV_DIL: usize = 3;
pub const QWEN4M_PLE_CONV_HIST: usize = 9;

pub const QWEN4M_TURBO4_HEAD_BYTES: usize = 136;
pub const QWEN4M_TURBO4_PARAM_COUNT: usize = 66094;
pub const QWEN4M_TURBO4_MAX_SPLITS: usize = 32;

// Constants from kernels/qwen4_dflash2.h (RadixArk/Qwen4-35B-A3B-Dflash2)
pub const QWEN4M_DFLASH_LAYERS: usize = 5;
pub const QWEN4M_DFLASH_HIDDEN: usize = 2048;
pub const QWEN4M_DFLASH_INTER: usize = 6144;
pub const QWEN4M_DFLASH_Q_HEADS: usize = 16;
pub const QWEN4M_DFLASH_KV_HEADS: usize = 2;
pub const QWEN4M_DFLASH_GQA_RATIO: usize = 8;
pub const QWEN4M_DFLASH_HEAD_DIM: usize = 128;
pub const QWEN4M_DFLASH_Q_DIM: usize = 2048;
pub const QWEN4M_DFLASH_KV_DIM: usize = 256;
pub const QWEN4M_DFLASH_BLOCK_SIZE: usize = 8;
pub const QWEN4M_DFLASH_DRAFT_POS: usize = 7;
pub const QWEN4M_DFLASH_SWA_WINDOW: usize = 2048;
pub const QWEN4M_DFLASH_CONV_KERNEL: usize = 2;
pub const QWEN4M_DFLASH_CONV_GROUP: usize = 16;
pub const QWEN4M_DFLASH_CONV_GROUPS: usize = 128;
pub const QWEN4M_DFLASH_CONV_PROJ_DIM: usize = 512;
pub const QWEN4M_DFLASH_SEL_RANK: usize = 256;
pub const QWEN4M_DFLASH_SEL_TOPK: usize = 16;
pub const QWEN4M_DFLASH_TARGET_TAPS: usize = 5;
pub const QWEN4M_DFLASH_FC_IN_DIM: usize = 10240;
pub const QWEN4M_DFLASH_VOCAB_SIZE: usize = 248320;
pub const QWEN4M_DFLASH_MASK_TOKEN_ID: u32 = 248077;
pub const QWEN4M_DFLASH_ROPE_THETA: f32 = 10_000_000.0;
pub const QWEN4M_DFLASH_RMS_EPS: f32 = 1e-6;
pub const QWEN4M_DFLASH_MAX_SPLITS: usize = 32;

/// 16-byte device-side metadata header for single-replay DFlash2 HIP Graph execution.
/// Matches `qwen4m_dflash_graph_meta_t` in `kernels/qwen4_dflash2.h` verbatim.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen4DFlashGraphMeta {
    pub base_pos: i32,
    pub swa_len: i32,
    pub ring_write_pos: i32,
    pub anchor_token: u32,
}

#[cfg(abyss_rocm)]
extern "C" {
    // ========================================================================
    // kernels/qwen4_ops.h (49 symbols)
    // ========================================================================
    pub fn qwen4m_q8_group_row_bytes(k: i32) -> usize;
    pub fn qwen4m_hc_mix_workspace_bytes(m: i32, hc: i32, n_embd: i32, hc_lr: i32) -> usize;
    pub fn qwen4m_ple_workspace_bytes(m: i32, hc: i32, n_embd: i32) -> usize;
    pub fn qwen4m_deltanet_state_bytes(state_is_f16: i32) -> usize;
    pub fn qwen4m_qsa_kv_slot_bytes(kv_type: i32) -> usize;
    pub fn qwen4m_qsa_idx_block_bytes(idx_kv_type: i32) -> usize;
    pub fn qwen4m_qsa_indexer_workspace_bytes(m: i32, max_blocks: i32) -> usize;
    pub fn qwen4m_qsa_attn_workspace_bytes(max_m: i32) -> usize;

    // 1. 4-Stream Hyper-Connections
    pub fn qwen4m_hc_init_from_embd(
        embd: *const f32,
        res_hc: *mut f32,
        m: i32,
        hc: i32,
        n_embd: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_hc_mean_streams(
        res_hc: *const f32,
        out_mean: *mut f32,
        m: i32,
        hc: i32,
        n_embd: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_hc_mix_q8_1(
        res_hc: *const f32,
        w_norm: *const f32,
        w_down: *const c_void,
        down_type: i32,
        w_up: *const c_void,
        up_type: i32,
        w_inject_opt: *const c_void,
        inject_type: i32,
        mixed_out: *mut f32,
        mixed_q8_out: *mut c_void,
        q8_out_fmt: i32,
        inject_w_out_opt: *mut f32,
        workspace: *mut c_void,
        m: i32,
        hc: i32,
        n_embd: i32,
        hc_lr: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_hc_mix_f32(
        res_hc: *const f32,
        w_norm: *const f32,
        w_down: *const c_void,
        down_type: i32,
        w_up: *const c_void,
        up_type: i32,
        w_inject_opt: *const c_void,
        inject_type: i32,
        mixed_out: *mut f32,
        inject_w_out_opt: *mut f32,
        workspace: *mut c_void,
        m: i32,
        hc: i32,
        n_embd: i32,
        hc_lr: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_hc_combine(
        res_hc: *mut f32,
        block_out: *const f32,
        inject_w: *const f32,
        m: i32,
        hc: i32,
        n_embd: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_output_hc_mix(
        res_hc: *const f32,
        w_norm: *const f32,
        w_down: *const c_void,
        down_type: i32,
        w_up: *const c_void,
        up_type: i32,
        out_embd: *mut f32,
        out_q8_opt: *mut c_void,
        q8_out_fmt: i32,
        workspace: *mut c_void,
        m: i32,
        hc: i32,
        n_embd: i32,
        hc_lr: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_hc_combine_and_mix_q8_1(
        res_hc: *mut f32,
        prev_block_out_opt: *const f32,
        prev_inject_w_opt: *const f32,
        w_norm: *const f32,
        w_down: *const c_void,
        down_type: i32,
        w_up: *const c_void,
        up_type: i32,
        w_inject_opt: *const c_void,
        inject_type: i32,
        mixed_out: *mut f32,
        mixed_q8_out: *mut c_void,
        q8_out_fmt: i32,
        inject_w_out_opt: *mut f32,
        workspace: *mut c_void,
        m: i32,
        hc: i32,
        n_embd: i32,
        hc_lr: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_hc_combine_and_output_mix(
        res_hc: *mut f32,
        prev_block_out_opt: *const f32,
        prev_inject_w_opt: *const f32,
        w_norm: *const f32,
        w_down: *const c_void,
        down_type: i32,
        w_up: *const c_void,
        up_type: i32,
        out_embd: *mut f32,
        out_q8_opt: *mut c_void,
        q8_out_fmt: i32,
        workspace: *mut c_void,
        m: i32,
        hc: i32,
        n_embd: i32,
        hc_lr: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    // 2. GPU-Resident Token Embedding Gather + GPU PLE Hash/Gather + Layer-1 PLE Forward
    pub fn qwen4m_token_embd_gather(
        tok_embd: *const c_void,
        embd_type: i32,
        token_ids: *const u32,
        out_hc_opt: *mut f32,
        out_flat_opt: *mut f32,
        m: i32,
        hc: i32,
        n_embd: i32,
        vocab_size: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_ple_ngram_gather(
        ple_table: *const c_void,
        ple_table_type: i32,
        d_multipliers: *const i64,
        d_vocab_sizes: *const i64,
        d_offsets: *const i64,
        d_tokens: *const u32,
        d_hist: *mut u32,
        out_ple: *mut f32,
        m: i32,
        eos_token_id: u32,
        update_hist: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_ple_ngram_gather_batched(
        ple_table: *const c_void,
        ple_table_type: i32,
        d_multipliers: *const i64,
        d_vocab_sizes: *const i64,
        d_offsets: *const i64,
        d_tokens: *const u32,
        d_hist_pool: *mut u32,
        d_slot_ids: *const i32,
        out_ple: *mut f32,
        b: i32,
        eos_token_id: u32,
        update_hist: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_ple_hist_commit(
        d_hist: *mut u32,
        d_tokens: *const u32,
        l: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_ple_forward(
        hidden: *const f32,
        ple_emb: *const f32,
        w_ple_key: *const c_void,
        key_type: i32,
        w_ple_value: *const c_void,
        val_type: i32,
        w_norm_key: *const f32,
        w_norm_query: *const f32,
        w_norm_conv: *const f32,
        w_conv1d: *const c_void,
        conv_w_type: i32,
        conv_hist: *mut f32,
        out_hc: *mut f32,
        norm_out_save_opt: *mut f32,
        workspace: *mut c_void,
        m: i32,
        hc: i32,
        n_embd: i32,
        kern: i32,
        dilation: i32,
        eps: f32,
        update_hist: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_ple_conv_commit(
        conv_hist: *mut f32,
        norm_out: *const f32,
        hc_dim: i32,
        hist_len: i32,
        l: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_ple_forward_batched(
        hidden: *const f32,
        ple_emb: *const f32,
        w_ple_key: *const c_void,
        key_type: i32,
        w_ple_value: *const c_void,
        val_type: i32,
        w_norm_key: *const f32,
        w_norm_query: *const f32,
        w_norm_conv: *const f32,
        w_conv1d: *const c_void,
        conv_w_type: i32,
        conv_hist_pool: *mut f32,
        hist_slot_stride_floats: usize,
        d_slot_ids: *const i32,
        out_hc: *mut f32,
        workspace: *mut c_void,
        b: i32,
        hc: i32,
        n_embd: i32,
        kern: i32,
        dilation: i32,
        eps: f32,
        update_hist: i32,
        stream: Qwen4mStream,
    ) -> i32;

    // 3. 30L Gated DeltaNet (16K/32V/D=128, kh = vh >> 1, raw norm, sigmoid(z))
    pub fn qwen4m_deltanet_conv1d_prefill(
        qkv_mixed: *const f32,
        conv_w: *const f32,
        conv_hist: *mut f32,
        conv_out: *mut f32,
        conv_dim: i32,
        t: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_deltanet_conv1d_decode(
        qkv_mixed: *const f32,
        conv_w: *const f32,
        conv_hist: *mut f32,
        conv_out: *mut f32,
        conv_dim: i32,
        m: i32,
        update_hist: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_deltanet_conv1d_commit_batched(
        conv_hist_all: *mut f32,
        qkv_mixed_all: *const f32,
        n_layers: i32,
        conv_dim: i32,
        hist_layer_stride: usize,
        qkv_layer_stride: usize,
        l: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_deltanet_conv1d_batched(
        qkv_mixed: *const f32,
        conv_w: *const f32,
        conv_hist_pool: *mut f32,
        hist_slot_stride_floats: usize,
        hist_layer_off_floats: usize,
        d_slot_ids: *const i32,
        conv_out: *mut f32,
        conv_dim: i32,
        b: i32,
        update_hist: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_deltanet_prefill(
        conv_out: *const f32,
        z_gate: *const f32,
        alpha_raw: *const f32,
        beta_raw: *const f32,
        ssm_dt_bias: *const f32,
        ssm_a: *const f32,
        ssm_norm_w: *const f32,
        state: *mut c_void,
        state_is_f16: i32,
        core_out: *mut f32,
        t: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_deltanet_decode(
        conv_out: *const f32,
        z_gate: *const f32,
        alpha_raw: *const f32,
        beta_raw: *const f32,
        ssm_dt_bias: *const f32,
        ssm_a: *const f32,
        ssm_norm_w: *const f32,
        state: *mut c_void,
        state_is_f16: i32,
        core_out: *mut f32,
        m: i32,
        eps: f32,
        update_state: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_deltanet_decode_pingpong(
        conv_out: *const f32,
        z_gate: *const f32,
        alpha_raw: *const f32,
        beta_raw: *const f32,
        ssm_dt_bias: *const f32,
        ssm_a: *const f32,
        ssm_norm_w: *const f32,
        state_in: *const c_void,
        state_out: *mut c_void,
        state_is_f16: i32,
        core_out: *mut f32,
        m: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_deltanet_decode_batched(
        conv_out: *const f32,
        z_gate: *const f32,
        alpha_raw: *const f32,
        beta_raw: *const f32,
        ssm_dt_bias: *const f32,
        ssm_a: *const f32,
        ssm_norm_w: *const f32,
        state_pool: *mut c_void,
        state_slot_stride_bytes: usize,
        state_layer_off_bytes: usize,
        d_slot_ids: *const i32,
        state_is_f16: i32,
        core_out: *mut f32,
        b: i32,
        eps: f32,
        update_state: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_deltanet_state_commit_batched(
        conv_out_all: *const f32,
        alpha_raw_all: *const f32,
        beta_raw_all: *const f32,
        ssm_dt_ptrs: *const *const f32,
        ssm_a_ptrs: *const *const f32,
        states_all: *mut c_void,
        state_is_f16: i32,
        n_layers: i32,
        conv_out_layer_stride: usize,
        ab_layer_stride: usize,
        state_layer_stride_elems: usize,
        l: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_deltanet_state_copy(
        dst_states: *mut c_void,
        src_states: *const c_void,
        n_layers: i32,
        state_is_f16: i32,
        stream: Qwen4mStream,
    ) -> i32;

    // 4. 10L QSA Lightning Indexer + Sparse GQA (16Q/2KV/GQA=8/D=256)
    pub fn qwen4m_qsa_prep_and_store(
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
        q_idx_in: *const f32,
        k_idx_raw_in: *const f32,
        idx_q_norm_w: *const f32,
        idx_k_norm_w: *const f32,
        q_idx_rot_out: *mut f32,
        k_idx_pooled_cache: *mut c_void,
        k_idx_tail: *mut f32,
        kv_type: i32,
        idx_kv_type: i32,
        m: i32,
        base_pos: i32,
        eps: f32,
        update_tail: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_idx_tail_commit(
        k_idx_tail: *mut f32,
        k_idx_raw_in: *const f32,
        base_pos: i32,
        accepted_len: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_idx_tail_commit_graph(
        k_idx_tail: *mut f32,
        k_idx_raw_in: *const f32,
        d_pos: *const i32,
        accepted_len: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_indexer_topk(
        q_idx_rot: *const f32,
        k_idx_pooled_cache: *const c_void,
        out_selected_blocks: *mut i32,
        out_n_selected: *mut i32,
        workspace: *mut c_void,
        idx_kv_type: i32,
        m: i32,
        base_pos: i32,
        top_k_blocks: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_sparse_attn(
        q_rot: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        selected_blocks_opt: *const i32,
        n_selected_opt: *const i32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_type: i32,
        m: i32,
        base_pos: i32,
        top_k_blocks: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_prep_and_store_graph(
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
        q_idx_in: *const f32,
        k_idx_raw_in: *const f32,
        idx_q_norm_w: *const f32,
        idx_k_norm_w: *const f32,
        q_idx_rot_out: *mut f32,
        k_idx_pooled_cache: *mut c_void,
        k_idx_tail: *mut f32,
        kv_type: i32,
        idx_kv_type: i32,
        d_pos: *const i32,
        eps: f32,
        update_tail: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_indexer_topk_graph(
        q_idx_rot: *const f32,
        k_idx_pooled_cache: *const c_void,
        out_selected_blocks: *mut i32,
        out_n_selected: *mut i32,
        workspace: *mut c_void,
        idx_kv_type: i32,
        d_pos: *const i32,
        top_k_blocks: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_sparse_attn_graph(
        q_rot: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        selected_blocks_opt: *const i32,
        n_selected_opt: *const i32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_type: i32,
        d_pos: *const i32,
        top_k_blocks: i32,
        use_sparse: i32,
        fixed_n_splits: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_prep_and_store_verify_graph(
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
        q_idx_in: *const f32,
        k_idx_raw_in: *const f32,
        idx_q_norm_w: *const f32,
        idx_k_norm_w: *const f32,
        q_idx_rot_out: *mut f32,
        k_idx_pooled_cache: *mut c_void,
        k_idx_tail: *mut f32,
        kv_type: i32,
        idx_kv_type: i32,
        m: i32,
        d_pos: *const i32,
        eps: f32,
        update_tail: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_indexer_topk_verify_graph(
        q_idx_rot: *const f32,
        k_idx_pooled_cache: *const c_void,
        out_selected_blocks: *mut i32,
        out_n_selected: *mut i32,
        workspace: *mut c_void,
        idx_kv_type: i32,
        m: i32,
        d_pos: *const i32,
        top_k_blocks: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_sparse_attn_verify_graph(
        q_rot: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        selected_blocks_opt: *const i32,
        n_selected_opt: *const i32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_type: i32,
        m: i32,
        d_pos: *const i32,
        top_k_blocks: i32,
        use_sparse: i32,
        fixed_n_splits: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_prep_and_store_paged(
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
        d_block_table: *const i32,
        q_idx_in: *const f32,
        k_idx_raw_in: *const f32,
        idx_q_norm_w: *const f32,
        idx_k_norm_w: *const f32,
        q_idx_rot_out: *mut f32,
        k_idx_pooled_cache: *mut c_void,
        k_idx_tail: *mut f32,
        kv_type: i32,
        idx_kv_type: i32,
        m: i32,
        base_pos: i32,
        eps: f32,
        update_tail: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_prep_and_store_batched(
        q_full: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        q_rot_out: *mut f32,
        gate_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        d_block_tables: *const i32,
        max_pages_per_seq: i32,
        d_pos: *const i32,
        d_slot_ids: *const i32,
        q_idx_in: *const f32,
        k_idx_raw_in: *const f32,
        idx_q_norm_w: *const f32,
        idx_k_norm_w: *const f32,
        q_idx_rot_out: *mut f32,
        k_idx_pooled_cache: *mut c_void,
        k_idx_tail_pool: *mut f32,
        tail_slot_stride_floats: usize,
        tail_layer_off_floats: usize,
        kv_type: i32,
        idx_kv_type: i32,
        b: i32,
        eps: f32,
        update_tail: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_indexer_topk_paged(
        q_idx_rot: *const f32,
        k_idx_pooled_cache: *const c_void,
        d_block_table: *const i32,
        out_selected_blocks: *mut i32,
        out_n_selected: *mut i32,
        workspace: *mut c_void,
        idx_kv_type: i32,
        m: i32,
        base_pos: i32,
        top_k_blocks: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_indexer_topk_batched(
        q_idx_rot: *const f32,
        k_idx_pooled_cache: *const c_void,
        d_block_tables: *const i32,
        max_pages_per_seq: i32,
        d_pos: *const i32,
        out_selected_blocks: *mut i32,
        out_n_selected: *mut i32,
        workspace: *mut c_void,
        score_row_stride: i32,
        idx_kv_type: i32,
        b: i32,
        top_k_blocks: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_sparse_attn_paged(
        q_rot: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        d_block_table: *const i32,
        selected_blocks_opt: *const i32,
        n_selected_opt: *const i32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_type: i32,
        m: i32,
        base_pos: i32,
        top_k_blocks: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_qsa_sparse_attn_batched(
        q_rot: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        d_block_tables: *const i32,
        max_pages_per_seq: i32,
        d_pos: *const i32,
        selected_blocks_opt: *const i32,
        n_selected_opt: *const i32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_type: i32,
        b: i32,
        top_k_blocks: i32,
        use_sparse: i32,
        fixed_n_splits: i32,
        stream: Qwen4mStream,
    ) -> i32;

    // 5. Native 1-Layer MTP Helpers
    pub fn qwen4m_rmsnorm_f32(
        x: *const f32,
        w_opt: *const f32,
        out: *mut f32,
        m: i32,
        dim: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_mtp_pre_fc_norm(
        embd: *const f32,
        w_norm_embd: *const f32,
        hidden_hc: *const f32,
        w_norm_hid: *const f32,
        embd_norm_out: *mut f32,
        embd_q8_opt: *mut c_void,
        hid_norm_out: *mut f32,
        hid_q8_opt: *mut c_void,
        q8_out_fmt: i32,
        m: i32,
        hc: i32,
        n_embd: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_hc_broadcast_add(
        h_proj: *const f32,
        e_proj: *const f32,
        out_hc: *mut f32,
        m: i32,
        hc: i32,
        n_embd: i32,
        stream: Qwen4mStream,
    ) -> i32;

    // 6. Single-Graph & Speculative Glue Helpers
    pub fn qwen4m_argmax_token(
        d_logits: *const f32,
        d_out_tokens: *mut u32,
        d_out_vals_opt: *mut f32,
        b: i32,
        v: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_copy_sampled_to_next_token(
        d_sampled_tokens: *const u32,
        d_next_tokens: *mut u32,
        d_pos_opt: *mut i32,
        b: i32,
        pos_delta: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_copy_top256_argmax_to_next_token(
        d_top256_packed: *const u32,
        d_next_tokens: *mut u32,
        d_pos_opt: *mut i32,
        b: i32,
        pos_delta: i32,
        stream: Qwen4mStream,
    ) -> i32;

    // 7. High-BW BF16 GEMV/WMMA (Indexer + Router) & Fused Wave32 BF16 MoE Router
    pub fn qwen4m_gemm_bf16(
        w_bf16: *const c_void,
        x_f32: *const f32,
        out_f32: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_moe_router_topk_bf16(
        x: *const f32,
        gate_inp_bf16: *const c_void,
        out_expert_ids: *mut i32,
        out_expert_weights: *mut f32,
        out_unique_experts: *mut i32,
        out_offsets: *mut i32,
        out_pair_tokens: *mut i32,
        out_pair_slots: *mut i32,
        out_n_unique: *mut i32,
        workspace: *mut c_void,
        m: i32,
        k: i32,
        n_experts: i32,
        top_k: i32,
        norm_topk_prob: i32,
        weights_scale: f32,
        stream: Qwen4mStream,
    ) -> i32;

    // ========================================================================
    // kernels/qwen4_turbo4.h (12 symbols)
    // ========================================================================
    pub fn qwen4m_turbo4_kv_slot_bytes() -> usize;
    pub fn qwen4m_turbo4_attn_workspace_bytes(max_m: i32) -> usize;

    pub fn qwen4m_turbo4_qsa_prep_and_store(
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
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_rotate_q(
        q_in: *const f32,
        tq_params: *const f32,
        q_rot_out: *mut f32,
        q_proj_out: *mut f32,
        n_tokens: i32,
        n_head: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_kv_commit_batched(
        k_cache_all: *mut c_void,
        v_cache_all: *mut c_void,
        accepted_nodes: *const i32,
        n_layers: i32,
        kv_layer_stride_bytes: usize,
        base_pos: i32,
        l: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_qsa_sparse_attn(
        q_rot: *const f32,
        q_proj: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        selected_blocks_opt: *const i32,
        n_selected_opt: *const i32,
        tq_params: *const f32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        m: i32,
        base_pos: i32,
        top_k_blocks: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_qsa_prep_and_store_graph(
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
        d_pos: *const i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_qsa_sparse_attn_graph(
        q_rot: *const f32,
        q_proj: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        selected_blocks_opt: *const i32,
        n_selected_opt: *const i32,
        tq_params: *const f32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        d_pos: *const i32,
        top_k_blocks: i32,
        use_sparse: i32,
        fixed_n_splits: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_qsa_prep_and_store_verify_graph(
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
        d_pos: *const i32,
        m: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_qsa_sparse_attn_verify_graph(
        q_rot: *const f32,
        q_proj: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        selected_blocks_opt: *const i32,
        n_selected_opt: *const i32,
        tq_params: *const f32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        d_pos: *const i32,
        m: i32,
        top_k_blocks: i32,
        use_sparse: i32,
        fixed_n_splits: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_qsa_prep_and_store_paged(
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
        d_block_table: *const i32,
        m: i32,
        base_pos: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_qsa_prep_and_store_batched(
        q_full: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        tq_params: *const f32,
        q_rot_out: *mut f32,
        q_proj_out: *mut f32,
        gate_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        d_block_tables: *const i32,
        max_pages_per_seq: i32,
        d_pos: *const i32,
        b: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_qsa_sparse_attn_paged(
        q_rot: *const f32,
        q_proj: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        d_block_table: *const i32,
        selected_blocks_opt: *const i32,
        n_selected_opt: *const i32,
        tq_params: *const f32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        m: i32,
        base_pos: i32,
        top_k_blocks: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_turbo4_qsa_sparse_attn_batched(
        q_rot: *const f32,
        q_proj: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        d_block_tables: *const i32,
        max_pages_per_seq: i32,
        d_pos: *const i32,
        selected_blocks_opt: *const i32,
        n_selected_opt: *const i32,
        tq_params: *const f32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        b: i32,
        top_k_blocks: i32,
        use_sparse: i32,
        fixed_n_splits: i32,
        stream: Qwen4mStream,
    ) -> i32;

    // ========================================================================
    // kernels/qwen4_q8_moe.h (10 symbols — Flagship Q8_0 MoE / k512 / LM head)
    // ========================================================================
    pub fn qwen4m_q8_1_group_row_bytes(k: i32) -> usize;
    pub fn qwen4m_moe_h_q8_group_bytes(m: i32, n_ff: i32, top_k: i32) -> usize;
    pub fn qwen4m_moe_down_workspace_bytes(m: i32, n_out: i32, top_k: i32) -> usize;

    pub fn qwen4m_moe_build_schedule(
        topk_ids: *const i32,
        out_unique_experts: *mut i32,
        out_offsets: *mut i32,
        out_pair_tokens: *mut i32,
        out_pair_slots: *mut i32,
        out_n_unique: *mut i32,
        m: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_moe_gate_up_swiglu_q8_0(
        w_gate_exps: *const c_void,
        w_up_exps: *const c_void,
        x_q8_group: *const c_void,
        unique_experts_opt: *const i32,
        offsets_opt: *const i32,
        pair_tokens_opt: *const i32,
        pair_slots_opt: *const i32,
        n_unique_opt: *const i32,
        topk_ids_opt: *const i32,
        h_q8_group_out: *mut c_void,
        h_f32_out_opt: *mut f32,
        m: i32,
        n_ff: i32,
        k: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_moe_down_accum_q8_0(
        w_down_exps: *const c_void,
        h_q8_group_in: *const c_void,
        topk_w: *const f32,
        unique_experts_opt: *const i32,
        offsets_opt: *const i32,
        pair_tokens_opt: *const i32,
        pair_slots_opt: *const i32,
        n_unique_opt: *const i32,
        topk_ids_opt: *const i32,
        x_opt: *const f32,
        w_shexp_gate_opt: *const c_void,
        shexp_gate_type: i32,
        shexp_out_opt: *const f32,
        out: *mut f32,
        workspace_opt: *mut c_void,
        accum: i32,
        m: i32,
        n_out: i32,
        n_ff: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_gemm_q8_k512_decode(
        w_q8_0: *const c_void,
        x_q8_group: *const c_void,
        out_f32: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_moe_gate_up_swiglu_q8_0_prefill(
        w_gate_exps: *const c_void,
        w_up_exps: *const c_void,
        x_q8_group: *const c_void,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        h_q8_group_out: *mut c_void,
        h_f32_out_opt: *mut f32,
        m: i32,
        n_ff: i32,
        k: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_moe_down_accum_q8_0_prefill(
        w_down_exps: *const c_void,
        h_q8_group_in: *const c_void,
        topk_w: *const f32,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        x_opt: *const f32,
        w_shexp_gate_opt: *const c_void,
        shexp_gate_type: i32,
        shexp_out_opt: *const f32,
        out: *mut f32,
        workspace_opt: *mut c_void,
        accum: i32,
        m: i32,
        n_out: i32,
        n_ff: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_lm_head_logits_q8_0(
        w_output_q8_0: *const c_void,
        x_q8_group: *const c_void,
        out_logits: *mut f32,
        m: i32,
        v: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_q4_0_matrix_bytes(n: i32, k: i32) -> usize;
    pub fn qwen4m_lm_head_argmax_q4_workspace_bytes(m: i32) -> usize;

    pub fn qwen4m_shexp_gate_up_swiglu_q8_decode(
        w_gate_q8_0: *const c_void,
        w_up_q8_0: *const c_void,
        x_q8_group: *const c_void,
        tmp_gate_f32: *mut f32,
        tmp_up_f32: *mut f32,
        out_q8_group: *mut c_void,
        m: i32,
        n_ff: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_moe_down_shexp_m1_fused_q8_0(
        w_down_exps: *const c_void,
        h_q8_group_in: *const c_void,
        topk_w: *const f32,
        topk_ids: *const i32,
        x_opt: *const f32,
        w_shexp_gate_opt: *const c_void,
        shexp_gate_type: i32,
        w_down_shexp_q8_0_opt: *const c_void,
        shexp_h_q8_group_opt: *const c_void,
        out: *mut f32,
        accum: i32,
        n_out: i32,
        n_ff: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_requant_q8_0_to_q4_0(
        w_q8_0: *const c_void,
        w_q4_0_out: *mut c_void,
        n: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_lm_head_argmax_q4_0(
        w_output_q4_0: *const c_void,
        x_q8_group: *const c_void,
        out_argmax_ids: *mut u32,
        workspace: *mut c_void,
        m: i32,
        v: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    // ========================================================================
    // Generic Flagship Q8_0 GEMM Symbols (kernels/qwen38_gemm.h)
    // ========================================================================
    pub fn qwen38_q8_1_row_bytes(k: i32) -> usize;
    pub fn qwen38_lm_head_argmax_workspace_bytes(m: i32, v: i32) -> usize;

    pub fn qwen38_quantize_q8_1(
        x: *const f32,
        out_q8_1: *mut c_void,
        m: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen38_swiglu_to_q8_1_prefill(
        gate_f32: *const f32,
        up_f32: *const f32,
        out_q8_1: *mut c_void,
        m: i32,
        n: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen38_gemm_q8_prefill(
        w_q8_0: *const c_void,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen38_gemm_q8_decode(
        w_q8_0: *const c_void,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen38_gemm_q8_multi_decode(
        n_mats: i32,
        w_ptrs: *const *const c_void,
        out_ptrs: *const *mut f32,
        n_rows: *const i32,
        x_q8_1: *const c_void,
        m: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen38_ffn_gate_up_swiglu_q8_decode(
        w_gate_q8_0: *const c_void,
        w_up_q8_0: *const c_void,
        x_q8_1: *const c_void,
        out_q8_1: *mut c_void,
        m: i32,
        n_ff: i32,
        k: i32,
        stream: Qwen4mStream,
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
        stream: Qwen4mStream,
    ) -> i32;

    // ========================================================================
    // Generic Multi-Quant / BF16 / Abyss-Native 102..105 / MoE / Top-256 Symbols
    // (kernels/qwen4exp_quant.h, kernels/qwen4exp_native_quant.h, kernels/qwen4exp_ops.h)
    // ========================================================================
    pub fn qwen4_lm_head_workspace_bytes(m: i32, v: i32) -> usize;
    pub fn qwen4_moe_router_workspace_bytes(m: i32, n_experts: i32) -> usize;
    pub fn qwen4_moe_down_workspace_bytes(m: i32, n_out: i32, top_k: i32) -> usize;
    pub fn qwen4_q8_1_row_bytes(k: i32) -> usize;
    pub fn qwen4_moe_h_q8_1_bytes(m: i32, n_ff: i32, top_k: i32) -> usize;

    pub fn qwen4_gemm_f32(
        w: *const c_void,
        weight_type: i32,
        x: *const f32,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_quantize_x_q8_1(
        x_f32: *const f32,
        x_q8_1: *mut c_void,
        m: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_gemm_q8_1(
        w: *const c_void,
        weight_type: i32,
        x_q8_1: *const c_void,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_lm_head_logits(
        w_output: *const c_void,
        weight_type: i32,
        x: *const f32,
        out_logits_opt: *mut f32,
        out_argmax_ids_opt: *mut u32,
        out_argmax_vals_opt: *mut f32,
        workspace: *mut c_void,
        m: i32,
        v: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_moe_router_topk(
        x: *const f32,
        gate_inp: *const c_void,
        gate_type: i32,
        out_expert_ids: *mut i32,
        out_expert_weights: *mut f32,
        out_unique_experts: *mut i32,
        out_offsets: *mut i32,
        out_pair_tokens: *mut i32,
        out_pair_slots: *mut i32,
        out_n_unique: *mut i32,
        workspace: *mut c_void,
        m: i32,
        k: i32,
        n_experts: i32,
        top_k: i32,
        norm_topk_prob: i32,
        weights_scale: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_moe_gate_up_swiglu(
        w_gate_exps: *const c_void,
        gate_type: i32,
        w_up_exps: *const c_void,
        up_type: i32,
        x: *const f32,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        h_out: *mut f32,
        m: i32,
        n_ff: i32,
        k: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_moe_down_accum(
        w_down_exps: *const c_void,
        down_type: i32,
        h_in: *const f32,
        expert_weights: *const f32,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        x_opt: *const f32,
        w_shexp_gate_opt: *const c_void,
        shexp_gate_type: i32,
        shexp_out_opt: *const f32,
        out: *mut f32,
        workspace_opt: *mut c_void,
        m: i32,
        n_out: i32,
        n_ff: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_moe_gate_up_swiglu_to_q8_1(
        w_gate_exps: *const c_void,
        gate_type: i32,
        w_up_exps: *const c_void,
        up_type: i32,
        x: *const f32,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        h_q8_1_out: *mut c_void,
        m: i32,
        n_ff: i32,
        k: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_moe_down_accum_q8_1(
        w_down_exps: *const c_void,
        down_type: i32,
        h_q8_1_in: *const c_void,
        expert_weights: *const f32,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        x_opt: *const f32,
        w_shexp_gate_opt: *const c_void,
        shexp_gate_type: i32,
        shexp_out_opt: *const f32,
        out: *mut f32,
        workspace_opt: *mut c_void,
        m: i32,
        n_out: i32,
        n_ff: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_native_lm_head_workspace_bytes(m: i32, v: i32) -> usize;
    pub fn qwen4_native_moe_down_workspace_bytes(m: i32, n_out: i32, top_k: i32) -> usize;
    pub fn qwen4_native_moe_h_q8_1_bytes(m: i32, n_ff: i32, top_k: i32) -> usize;

    pub fn qwen4_native_gemm_f32(
        w: *const c_void,
        weight_type: i32,
        x: *const f32,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_native_gemm_q8_1(
        w: *const c_void,
        weight_type: i32,
        x_q8_1: *const c_void,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_native_shexp_gate_up_swiglu_q8_1(
        w_gate: *const c_void,
        gate_type: i32,
        w_up: *const c_void,
        up_type: i32,
        x_q8_1: *const c_void,
        h_q8_1_out: *mut c_void,
        h_f32_out_opt: *mut f32,
        m: i32,
        n_ff: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_native_lm_head_logits(
        w_output: *const c_void,
        weight_type: i32,
        x: *const f32,
        out_logits_opt: *mut f32,
        out_argmax_ids_opt: *mut u32,
        out_argmax_vals_opt: *mut f32,
        workspace: *mut c_void,
        m: i32,
        v: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_native_moe_gate_up_swiglu(
        w_gate_exps: *const c_void,
        gate_type: i32,
        w_up_exps: *const c_void,
        up_type: i32,
        x: *const f32,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        h_out: *mut f32,
        m: i32,
        n_ff: i32,
        k: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_native_moe_gate_up_swiglu_q8_1(
        w_gate_exps: *const c_void,
        gate_type: i32,
        w_up_exps: *const c_void,
        up_type: i32,
        x_q8_1: *const c_void,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        h_out: *mut f32,
        m: i32,
        n_ff: i32,
        k: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_native_moe_gate_up_swiglu_to_q8_1(
        w_gate_exps: *const c_void,
        gate_type: i32,
        w_up_exps: *const c_void,
        up_type: i32,
        x_any: *const c_void,
        x_is_q8_1: i32,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        h_q8_1_out: *mut c_void,
        m: i32,
        n_ff: i32,
        k: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_native_moe_down_accum(
        w_down_exps: *const c_void,
        down_type: i32,
        h_in: *const f32,
        expert_weights: *const f32,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        x_opt: *const f32,
        w_shexp_gate_opt: *const c_void,
        shexp_gate_type: i32,
        shexp_out_opt: *const f32,
        out: *mut f32,
        workspace_opt: *mut c_void,
        m: i32,
        n_out: i32,
        n_ff: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_native_moe_down_accum_q8_1(
        w_down_exps: *const c_void,
        down_type: i32,
        h_q8_1_in: *const c_void,
        expert_weights: *const f32,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        x_opt: *const f32,
        w_shexp_gate_opt: *const c_void,
        shexp_gate_type: i32,
        shexp_out_opt: *const f32,
        out: *mut f32,
        workspace_opt: *mut c_void,
        m: i32,
        n_out: i32,
        n_ff: i32,
        n_experts: i32,
        top_k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4_logits_sample_top256_batched(
        d_logits: *const f32,
        d_sample_params: *const f32,
        d_part_max: *mut f32,
        d_part_argmax: *mut u32,
        d_out_packed: *mut u32,
        b: i32,
        v: i32,
        stream: Qwen4mStream,
    ) -> i32;

    // ========================================================================
    // kernels/qwen4_dflash2.h (24 qwen4m_dflash_* symbols)
    // ========================================================================
    pub fn qwen4m_dflash_q8_1_group_row_bytes(k: i32) -> usize;
    pub fn qwen4m_dflash_swa_workspace_bytes(max_m: i32, n_head: i32, head_dim: i32) -> usize;
    pub fn qwen4m_dflash_lm_head_top16_workspace_bytes(m: i32, v: i32, k: i32) -> usize;

    pub fn qwen4m_dflash_capture_hc_mean(
        res_hc: *const f32,
        features: *mut f32,
        m: i32,
        hc: i32,
        hidden_dim: i32,
        n_capture_layers: i32,
        feat_slot: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_compact_features(
        features: *const f32,
        accepted_nodes: *const i32,
        inject_features: *mut f32,
        l: i32,
        feat_dim: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_fc_norm(
        w_fc: *const c_void,
        fc_type: i32,
        hidden_norm_w: *const f32,
        features: *const f32,
        tmp_x_q8_1_opt: *mut c_void,
        h_ctx_out: *mut f32,
        h_ctx_q8_1_out_opt: *mut c_void,
        m: i32,
        hidden_size: i32,
        fc_in_dim: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_k_norm_rope_and_store_swa(
        k_in: *const f32,
        v_in: *const f32,
        k_norm_w: *const f32,
        pos_opt: *const i32,
        k_ring: *mut c_void,
        v_ring: *mut c_void,
        kv_is_f16: i32,
        m: i32,
        inject_pos: i32,
        ring_write_pos: i32,
        ring_cap: i32,
        rope_theta: f32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_embed_noise_block(
        tok_embd: *const c_void,
        embd_type: i32,
        anchor_token: u32,
        mask_token_id: u32,
        out: *mut f32,
        block_size: i32,
        hidden_size: i32,
        vocab_size: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_embed_noise_block_graph(
        tok_embd: *const c_void,
        embd_type: i32,
        d_meta: *const Qwen4DFlashGraphMeta,
        mask_token_id: u32,
        out: *mut f32,
        block_size: i32,
        hidden_size: i32,
        vocab_size: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_quantize_q8_1(
        x: *const f32,
        out_q8_1: *mut c_void,
        m: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_rmsnorm(
        x: *const f32,
        w: *const f32,
        out_f32_opt: *mut f32,
        out_q8_1_opt: *mut c_void,
        m: i32,
        hidden_size: i32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_conv2(
        x: *const f32,
        dynamic: *const f32,
        base: *const f32,
        residual_opt: *const f32,
        out_f32_opt: *mut f32,
        out_q8_1_opt: *mut c_void,
        hidden_size: i32,
        group_size: i32,
        block_size: i32,
        n_tokens: i32,
        side: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_add_inplace(
        dst: *mut f32,
        src: *const f32,
        n_elems: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_gemm(
        w: *const c_void,
        weight_type: i32,
        x_q8_1_opt: *const c_void,
        x_f32_opt: *const f32,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_gemm_multi(
        n_mats: i32,
        w_ptrs: *const *const c_void,
        weight_types: *const i32,
        out_ptrs: *const *mut f32,
        n_rows: *const i32,
        x_q8_1_opt: *const c_void,
        x_f32_opt: *const f32,
        m: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_ffn_gate_up_swiglu(
        w_gate: *const c_void,
        w_up: *const c_void,
        weight_type: i32,
        x_q8_1_opt: *const c_void,
        x_f32_opt: *const f32,
        out_q8_1_opt: *mut c_void,
        out_f32_opt: *mut f32,
        m: i32,
        n_ff: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_qk_norm_rope_noise(
        q_in: *const f32,
        k_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        q_out: *mut f32,
        k_out: *mut f32,
        m: i32,
        base_pos: i32,
        rope_theta: f32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_qk_norm_rope_noise_graph(
        q_in: *const f32,
        k_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        q_out: *mut f32,
        k_out: *mut f32,
        d_meta: *const Qwen4DFlashGraphMeta,
        m: i32,
        rope_theta: f32,
        eps: f32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_swa_attn(
        q_rot: *const f32,
        k_ring: *const c_void,
        v_ring: *const c_void,
        k_noise: *const f32,
        v_noise: *const f32,
        attn_out: *mut f32,
        attn_out_q8_opt: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        kv_is_f16: i32,
        swa_len: i32,
        ring_write_pos: i32,
        ring_cap: i32,
        m: i32,
        is_causal: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_swa_attn_graph(
        q_rot: *const f32,
        k_ring: *const c_void,
        v_ring: *const c_void,
        k_noise: *const f32,
        v_noise: *const f32,
        attn_out: *mut f32,
        attn_out_q8_opt: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        kv_is_f16: i32,
        d_meta: *const Qwen4DFlashGraphMeta,
        ring_cap: i32,
        m: i32,
        fixed_n_splits: i32,
        is_causal: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_lm_head_top16(
        w_output: *const c_void,
        weight_type: i32,
        x_q8_1_opt: *const c_void,
        x_f32_opt: *const f32,
        out_top16_ids: *mut u32,
        out_top16_vals: *mut f32,
        workspace: *mut c_void,
        m: i32,
        v: i32,
        k: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_selector_transitions(
        gate: *const f32,
        top16_ids: *const u32,
        top16_vals: *const f32,
        selector_pred: *const c_void,
        pred_type: i32,
        selector_succ: *const c_void,
        succ_type: i32,
        anchor_token: u32,
        transitions_out: *mut f32,
        n_draft: i32,
        vocab_size: i32,
        gate_has_row0: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_selector_transitions_graph(
        gate: *const f32,
        top16_ids: *const u32,
        top16_vals: *const f32,
        selector_pred: *const c_void,
        pred_type: i32,
        selector_succ: *const c_void,
        succ_type: i32,
        d_meta: *const Qwen4DFlashGraphMeta,
        transitions_out: *mut f32,
        n_draft: i32,
        vocab_size: i32,
        gate_has_row0: i32,
        stream: Qwen4mStream,
    ) -> i32;

    pub fn qwen4m_dflash_selector_full_graph(
        h_q8_1_opt: *const c_void,
        h_f32_opt: *const f32,
        w_sel_hidden: *const c_void,
        sel_hidden_type: i32,
        gate_scratch: *mut f32,
        top16_ids: *const u32,
        top16_vals: *const f32,
        selector_pred: *const c_void,
        pred_type: i32,
        selector_succ: *const c_void,
        succ_type: i32,
        d_meta: *const Qwen4DFlashGraphMeta,
        transitions_out: *mut f32,
        n_draft: i32,
        hidden_size: i32,
        vocab_size: i32,
        stream: Qwen4mStream,
    ) -> i32;
}
