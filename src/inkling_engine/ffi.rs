//! Safe Rust FFI bindings to `kernels/inkling_quant.h`, `kernels/inkling_ops.h`,
//! `kernels/inkling_dflash2.h`, and `kernels/inkling_turbo4.h`, reusing shared HIP
//! runtime primitives (`HipStream`, `HipEvent`, `DeviceBuf`, `PinnedBuf`,
//! `HipGraphExec`) from `crate::qwen38_engine::ffi`.

#![allow(dead_code)]

use std::ffi::c_void;

pub use crate::qwen38_engine::ffi::{
    hip_check, rocm_device_available, set_device, DeviceBuf, HipEvent, HipGraphExec, HipStream,
    PinnedBuf, HIP_MEMCPY_DEVICE_TO_DEVICE,
};

pub type InklingStream = *mut c_void;

// Constants from kernels/inkling_ops.h
pub const INKLING_KV_F16: i32 = 0;
pub const INKLING_KV_Q8_0: i32 = 1;
pub const INKLING_KV_TURBO4: i32 = 2;

pub const INKLING_Q_HEADS: usize = 24;
pub const INKLING_KV_HEADS: usize = 8;
pub const INKLING_HEAD_DIM: usize = 128;
pub const INKLING_D_REL: usize = 16;
pub const INKLING_REL_EXTENT: usize = 1024;
pub const INKLING_SWA_WINDOW: usize = 1024;
pub const INKLING_SCONV_K: usize = 4;
pub const INKLING_SCONV_HIST: usize = 3;
pub const INKLING_ATTN_MAX_SPLITS: usize = 32;

// Constants from kernels/inkling_turbo4.h
pub const INKLING_TURBO4_HEAD_BYTES: usize = 72;
pub const INKLING_TURBO4_PARAM_COUNT: usize = 16_686;
pub const INKLING_TURBO4_MAX_SPLITS: usize = 64;

// Constants from kernels/inkling_dflash2.h
pub const INKLING_DFLASH_LAYERS: usize = 5;
pub const INKLING_DFLASH_HIDDEN: usize = 2304;
pub const INKLING_DFLASH_INTER: usize = 6912;
pub const INKLING_DFLASH_Q_HEADS: usize = 32;
pub const INKLING_DFLASH_KV_HEADS: usize = 8;
pub const INKLING_DFLASH_HEAD_DIM: usize = 128;
pub const INKLING_DFLASH_BLOCK_SIZE: usize = 8;
pub const INKLING_DFLASH_SWA_WINDOW: usize = 2048;
pub const INKLING_DFLASH_CONV_KERNEL: usize = 2;
pub const INKLING_DFLASH_CONV_GROUP: usize = 16;
pub const INKLING_DFLASH_CONV_GROUPS: usize = 144;
pub const INKLING_DFLASH_CONV_PROJ_DIM: usize = 576;
pub const INKLING_DFLASH_SEL_RANK: usize = 256;
pub const INKLING_DFLASH_SEL_TOPK: usize = 16;
pub const INKLING_DFLASH_TARGET_TAPS: usize = 4;
pub const INKLING_DFLASH_FC_IN_DIM: usize = 9216;
pub const INKLING_DFLASH_VOCAB_PADDED: usize = 201_024;
pub const INKLING_DFLASH_VALID_VOCAB: usize = 200_058;
pub const INKLING_DFLASH_MASK_TOKEN_ID: u32 = 200_056;
pub const INKLING_DFLASH_ROPE_THETA: f32 = 10_000.0;
pub const INKLING_DFLASH_RMS_EPS: f32 = 1e-6;
pub const INKLING_DFLASH_LOGIT_SOFTCAP: f32 = 30.0;

#[cfg(abyss_rocm)]
extern "C" {
    // ---- Additional HIP runtime API (2D strided async D2D for DFlash2 feature packing) ----
    pub fn hipMemcpy2DAsync(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
        stream: InklingStream,
    ) -> i32;

    // ---- kernels/inkling_quant.h ----
    pub fn inkling_type_is_supported(weight_type: i32) -> i32;
    pub fn inkling_type_block_size(weight_type: i32) -> i32;
    pub fn inkling_type_block_bytes(weight_type: i32) -> usize;
    pub fn inkling_row_bytes(weight_type: i32, k: i32) -> usize;
    pub fn inkling_q8_1_row_bytes(k: i32) -> usize;
    pub fn inkling_lm_head_workspace_bytes(m: i32, v: i32) -> usize;
    pub fn inkling_moe_router_workspace_bytes(m: i32, n_experts: i32) -> usize;
    pub fn inkling_moe_down_workspace_bytes(m: i32, n_out: i32, top_k: i32) -> usize;

    pub fn inkling_quantize_x_q8_1(
        x_f32: *const f32,
        x_q8_1: *mut c_void,
        m: i32,
        k: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dequantize_weights_f32(
        src: *const c_void,
        weight_type: i32,
        tensor_scale: f32,
        dst_f32: *mut f32,
        n: i32,
        k: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_gemm_f32(
        w: *const c_void,
        weight_type: i32,
        x: *const f32,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_gemm_f32_scaled(
        w: *const c_void,
        weight_type: i32,
        tensor_scale: f32,
        x: *const f32,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_gemm_q8_1(
        w: *const c_void,
        weight_type: i32,
        x_q8_1: *const c_void,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_lm_head_logits(
        w_output: *const c_void,
        weight_type: i32,
        x: *const f32,
        logit_softcap: f32,
        out_logits_opt: *mut f32,
        out_argmax_ids_opt: *mut u32,
        out_argmax_vals_opt: *mut f32,
        workspace: *mut c_void,
        m: i32,
        v: i32,
        k: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_moe_router_topk(
        x: *const f32,
        gate_inp: *const c_void,
        gate_type: i32,
        exp_probs_b_opt: *const f32,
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
        route_scale: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_moe_w13_situ(
        w13_exps: *const c_void,
        w13_type: i32,
        expert_scales_opt: *const f32,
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
        situ_beta: f32,
        situ_linear_beta: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_moe_w2_accum(
        w2_exps: *const c_void,
        w2_type: i32,
        expert_scales_opt: *const f32,
        h_in: *const f32,
        expert_weights: *const f32,
        unique_experts: *const i32,
        offsets: *const i32,
        pair_tokens: *const i32,
        pair_slots: *const i32,
        n_unique: *const i32,
        out: *mut f32,
        workspace: *mut c_void,
        m: i32,
        n_out: i32,
        n_ff: i32,
        n_experts: i32,
        top_k: i32,
        stream: InklingStream,
    ) -> i32;

    // ---- kernels/inkling_ops.h ----
    pub fn inkling_kv_slot_bytes(kv_type: i32) -> usize;
    pub fn inkling_flash_attn_workspace_bytes(max_m: i32) -> usize;
    pub fn inkling_loop_ctrl_workspace_bytes(m: i32, h: i32) -> usize;

    pub fn inkling_embed_rmsnorm(
        tok_embd: *const c_void,
        embd_type: i32,
        token_ids: *const i32,
        tok_norm_w_opt: *const c_void,
        norm_w_type: i32,
        out: *mut f32,
        m: i32,
        h: i32,
        eps: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_rmsnorm_f32(
        x: *const f32,
        w_opt: *const c_void,
        w_type: i32,
        out: *mut f32,
        m: i32,
        h: i32,
        eps: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_push_block_f32(
        cur: *const f32,
        blocks_buf: *mut f32,
        block_idx: i32,
        block_stride_floats: usize,
        m: i32,
        h: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_add_f32(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        n: usize,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_attn_res_mix(
        blocks_buf_opt: *const f32,
        block_stride_floats: usize,
        n_blocks: i32,
        cur: *const f32,
        queries: *const f32,
        n_queries: i32,
        w_norm_0_opt: *const c_void,
        w_norm_1_opt: *const c_void,
        w_norm_2_opt: *const c_void,
        norm_w_type: i32,
        out: *mut f32,
        m: i32,
        h: i32,
        eps: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_loop_ctrl_norm_concat(
        cur: *const f32,
        msg: *const f32,
        concat_norm_out: *mut f32,
        m: i32,
        h: i32,
        eps: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_loop_ctrl_norm_down(
        cur: *const f32,
        msg: *const f32,
        w_down: *const c_void,
        down_type: i32,
        gate_out: *mut f32,
        m: i32,
        h: i32,
        rank: i32,
        eps: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_loop_ctrl_fused(
        cur: *const f32,
        msg: *const f32,
        w_down: *const c_void,
        w_gain: *const c_void,
        w_forget: *const c_void,
        w_type: i32,
        w_norm_opt: *const c_void,
        norm_w_type: i32,
        out: *mut f32,
        m: i32,
        h: i32,
        rank: i32,
        eps: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_loop_ctrl_apply_norm(
        cur: *const f32,
        msg: *const f32,
        gate: *const f32,
        w_gain: *const c_void,
        w_forget: *const c_void,
        gf_type: i32,
        w_norm_opt: *const c_void,
        norm_w_type: i32,
        out: *mut f32,
        workspace_opt: *mut c_void,
        m: i32,
        h: i32,
        rank: i32,
        eps: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_sconv_residual(
        cur_in: *const f32,
        w_static: *const c_void,
        w_type: i32,
        dyn_taps_opt: *const f32,
        add_res_opt: *const f32,
        conv_hist: *mut f32,
        out: *mut f32,
        m: i32,
        channels: i32,
        n_heads_dyn: i32,
        update_hist: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_sconv_commit_batched(
        hist_all: *mut f32,
        raw_in_all: *const f32,
        n_streams: i32,
        channels: i32,
        hist_stride_floats: usize,
        raw_stride_floats: usize,
        l: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_attn_prep_and_store(
        q_in: *const f32,
        k_raw_in: *const f32,
        v_raw_in: *const f32,
        r_in: *const f32,
        q_clip_scale: *const f32,
        r_clip_scale: *const f32,
        k_conv_w: *const c_void,
        v_conv_w: *const c_void,
        conv_w_type: i32,
        k_dyn_taps_opt: *const f32,
        v_dyn_taps_opt: *const f32,
        k_conv_hist: *mut f32,
        v_conv_hist: *mut f32,
        q_out: *mut f32,
        r_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        kv_type: i32,
        kv_cap: i32,
        is_swa: i32,
        m: i32,
        base_pos: i32,
        qk_clip: f32,
        rel_clip: f32,
        log_scale_floor: i32,
        log_scale_alpha: f32,
        rms_eps: f32,
        update_conv_hist: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_attn_prep_and_store_graph(
        q_in: *const f32,
        k_raw_in: *const f32,
        v_raw_in: *const f32,
        r_in: *const f32,
        q_clip_scale: *const f32,
        r_clip_scale: *const f32,
        k_conv_w: *const c_void,
        v_conv_w: *const c_void,
        conv_w_type: i32,
        k_dyn_taps_opt: *const f32,
        v_dyn_taps_opt: *const f32,
        k_conv_hist: *mut f32,
        v_conv_hist: *mut f32,
        q_out: *mut f32,
        r_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        kv_type: i32,
        kv_cap: i32,
        is_swa: i32,
        m: i32,
        d_pos: *const i32,
        qk_clip: f32,
        rel_clip: f32,
        log_scale_floor: i32,
        log_scale_alpha: f32,
        rms_eps: f32,
        update_conv_hist: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_flash_attn(
        q: *const f32,
        r: *const f32,
        rel_bias: *const f32,
        sinks: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_type: i32,
        kv_cap: i32,
        is_swa: i32,
        swa_window: i32,
        n_extent: i32,
        m: i32,
        base_pos: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_flash_attn_graph(
        q: *const f32,
        r: *const f32,
        rel_bias: *const f32,
        sinks: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_type: i32,
        kv_cap: i32,
        is_swa: i32,
        swa_window: i32,
        n_extent: i32,
        m: i32,
        d_pos: *const i32,
        fixed_n_splits: i32,
        stream: InklingStream,
    ) -> i32;

    // ---- kernels/inkling_dflash2.h ----
    pub fn inkling_dflash_swa_workspace_bytes(max_m: i32, n_head: i32, head_dim: i32) -> usize;
    pub fn inkling_dflash_lm_head_top16_workspace_bytes(m: i32, v: i32) -> usize;

    pub fn inkling_dflash_capture_hidden(
        hidden: *const f32,
        features: *mut f32,
        m: i32,
        hidden_dim: i32,
        n_capture_layers: i32,
        feat_slot: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_compact_features(
        features: *const f32,
        accepted_nodes: *const i32,
        inject_features: *mut f32,
        l: i32,
        feat_dim: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_quantize_x_q8_1(
        x_f32: *const f32,
        x_q8_1: *mut c_void,
        m: i32,
        k: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_gemm_q8_1(
        w: *const c_void,
        weight_type: i32,
        x_q8_1: *const c_void,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        add_residual: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_gate_up_swiglu_q8_1(
        w_gate: *const c_void,
        w_up: *const c_void,
        weight_type: i32,
        x_q8_1: *const c_void,
        out: *mut f32,
        m: i32,
        n_ff: i32,
        k: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_rmsnorm(
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        m: i32,
        hidden_size: i32,
        eps: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_swiglu(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n_elems: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_add_inplace(
        dst: *mut f32,
        src: *const f32,
        n_elems: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_conv2(
        x: *const f32,
        dynamic: *const f32,
        base: *const f32,
        residual_opt: *const f32,
        out: *mut f32,
        hidden_size: i32,
        group_size: i32,
        block_size: i32,
        n_tokens: i32,
        side: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_qk_rope_and_cache(
        q_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        pos_opt: *const i32,
        q_out: *mut f32,
        k_out: *mut f32,
        k_ring: *mut c_void,
        v_ring: *mut c_void,
        kv_is_f16: i32,
        n_tokens: i32,
        base_pos: i32,
        ring_write_pos: i32,
        ring_cap: i32,
        rope_theta: f32,
        eps: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_swa_attn(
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
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_lm_head_top16(
        w_output: *const c_void,
        weight_type: i32,
        x: *const f32,
        unary_softcap: f32,
        out_top16_ids: *mut u32,
        out_top16_vals: *mut f32,
        workspace: *mut c_void,
        m: i32,
        v: i32,
        k: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_selector_transitions(
        gate: *const f32,
        top16_ids: *const u32,
        top16_vals: *const f32,
        selector_pred: *const c_void,
        pred_type: i32,
        selector_succ: *const c_void,
        succ_type: i32,
        anchor_token: u32,
        post_softcap: f32,
        transitions_out: *mut f32,
        n_draft: i32,
        vocab_size: i32,
        gate_has_row0: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_qk_rope_and_cache_graph(
        q_in: *const f32,
        k_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        q_out: *mut f32,
        k_out: *mut f32,
        kv_is_f16: i32,
        n_tokens: i32,
        d_base_pos: *const i32,
        rope_theta: f32,
        eps: f32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_swa_attn_graph(
        q_rot: *const f32,
        k_ring: *const c_void,
        v_ring: *const c_void,
        k_noise: *const f32,
        v_noise: *const f32,
        attn_out: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        kv_is_f16: i32,
        d_swa_len: *const i32,
        m: i32,
        fixed_n_splits: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_dflash_selector_transitions_graph(
        gate: *const f32,
        top16_ids: *const u32,
        top16_vals: *const f32,
        selector_pred: *const c_void,
        pred_type: i32,
        selector_succ: *const c_void,
        succ_type: i32,
        d_anchor_token: *const u32,
        post_softcap: f32,
        transitions_out: *mut f32,
        n_draft: i32,
        vocab_size: i32,
        gate_has_row0: i32,
        stream: InklingStream,
    ) -> i32;

    // ---- kernels/inkling_turbo4.h ----
    pub fn inkling_turbo4_kv_slot_bytes() -> usize;
    pub fn inkling_turbo4_attn_workspace_bytes(max_m: i32) -> usize;
    pub fn inkling_turbo4_build_params(out_params: *mut f32);

    pub fn inkling_attn_prep_and_store_turbo4(
        q_in: *const f32,
        k_raw_in: *const f32,
        v_raw_in: *const f32,
        r_in: *const f32,
        q_clip_scale: *const f32,
        r_clip_scale: *const f32,
        k_conv_w: *const c_void,
        v_conv_w: *const c_void,
        conv_w_type: i32,
        k_dyn_taps_opt: *const f32,
        v_dyn_taps_opt: *const f32,
        tq_params: *const f32,
        k_conv_hist: *mut f32,
        v_conv_hist: *mut f32,
        q_rot_out: *mut f32,
        q_proj_out: *mut f32,
        r_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        kv_cap: i32,
        is_swa: i32,
        m: i32,
        base_pos: i32,
        qk_clip: f32,
        rel_clip: f32,
        log_scale_floor: i32,
        log_scale_alpha: f32,
        rms_eps: f32,
        update_conv_hist: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_attn_prep_and_store_turbo4_graph(
        q_in: *const f32,
        k_raw_in: *const f32,
        v_raw_in: *const f32,
        r_in: *const f32,
        q_clip_scale: *const f32,
        r_clip_scale: *const f32,
        k_conv_w: *const c_void,
        v_conv_w: *const c_void,
        conv_w_type: i32,
        k_dyn_taps_opt: *const f32,
        v_dyn_taps_opt: *const f32,
        tq_params: *const f32,
        k_conv_hist: *mut f32,
        v_conv_hist: *mut f32,
        q_rot_out: *mut f32,
        q_proj_out: *mut f32,
        r_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        kv_cap: i32,
        is_swa: i32,
        m: i32,
        d_pos: *const i32,
        qk_clip: f32,
        rel_clip: f32,
        log_scale_floor: i32,
        log_scale_alpha: f32,
        rms_eps: f32,
        update_conv_hist: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_turbo4_rotate_q(
        q_in: *const f32,
        tq_params: *const f32,
        q_rot_out: *mut f32,
        q_proj_out: *mut f32,
        n_tokens: i32,
        n_head: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_turbo4_kv_commit_batched(
        k_cache_all: *mut c_void,
        v_cache_all: *mut c_void,
        accepted_nodes: *const i32,
        n_layers: i32,
        kv_layer_stride_bytes: usize,
        kv_cap: i32,
        base_pos: i32,
        l: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_flash_attn_turbo4(
        q_rot: *const f32,
        q_proj: *const f32,
        r: *const f32,
        rel_bias: *const f32,
        sinks: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        tq_params: *const f32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_cap: i32,
        is_swa: i32,
        swa_window: i32,
        n_extent: i32,
        m: i32,
        base_pos: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_flash_attn_turbo4_graph(
        q_rot: *const f32,
        q_proj: *const f32,
        r: *const f32,
        rel_bias: *const f32,
        sinks: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        tq_params: *const f32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_cap: i32,
        is_swa: i32,
        swa_window: i32,
        n_extent: i32,
        m: i32,
        d_pos: *const i32,
        fixed_n_splits: i32,
        stream: InklingStream,
    ) -> i32;

    // ---- Continuous Batching: Paged Full KV & Batched B <= 8 Entry Points ----
    pub fn inkling_sconv_residual_batched(
        cur_in: *const f32,
        w_static: *const c_void,
        w_type: i32,
        dyn_taps_opt: *const f32,
        add_res_opt: *const f32,
        conv_hist_pool: *mut f32,
        hist_slot_stride_floats: usize,
        hist_layer_offset_floats: usize,
        d_slot_ids: *const i32,
        out: *mut f32,
        b: i32,
        channels: i32,
        n_heads_dyn: i32,
        update_hist: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_attn_prep_and_store_paged(
        q_in: *const f32,
        k_raw_in: *const f32,
        v_raw_in: *const f32,
        r_in: *const f32,
        q_clip_scale: *const f32,
        r_clip_scale: *const f32,
        k_conv_w: *const c_void,
        v_conv_w: *const c_void,
        conv_w_type: i32,
        k_dyn_taps_opt: *const f32,
        v_dyn_taps_opt: *const f32,
        k_conv_hist: *mut f32,
        v_conv_hist: *mut f32,
        q_out: *mut f32,
        r_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        d_block_table_opt: *const i32,
        kv_type: i32,
        kv_cap: i32,
        is_swa: i32,
        m: i32,
        base_pos: i32,
        qk_clip: f32,
        rel_clip: f32,
        log_scale_floor: i32,
        log_scale_alpha: f32,
        rms_eps: f32,
        update_conv_hist: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_attn_prep_and_store_batched(
        q_in: *const f32,
        k_raw_in: *const f32,
        v_raw_in: *const f32,
        r_in: *const f32,
        q_clip_scale: *const f32,
        r_clip_scale: *const f32,
        k_conv_w: *const c_void,
        v_conv_w: *const c_void,
        conv_w_type: i32,
        k_dyn_taps_opt: *const f32,
        v_dyn_taps_opt: *const f32,
        kv_conv_hist_pool: *mut f32,
        kv_hist_slot_stride_floats: usize,
        k_hist_layer_off_floats: usize,
        v_hist_layer_off_floats: usize,
        q_out: *mut f32,
        r_out: *mut f32,
        k_cache_base: *mut c_void,
        v_cache_base: *mut c_void,
        cache_slot_stride_bytes: usize,
        d_block_tables_opt: *const i32,
        max_pages_per_seq: i32,
        d_pos: *const i32,
        d_slot_ids: *const i32,
        kv_type: i32,
        kv_cap: i32,
        is_swa: i32,
        b: i32,
        qk_clip: f32,
        rel_clip: f32,
        log_scale_floor: i32,
        log_scale_alpha: f32,
        rms_eps: f32,
        update_conv_hist: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_flash_attn_paged(
        q: *const f32,
        r: *const f32,
        rel_bias: *const f32,
        sinks: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        d_block_table_opt: *const i32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_type: i32,
        kv_cap: i32,
        is_swa: i32,
        swa_window: i32,
        n_extent: i32,
        m: i32,
        base_pos: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_flash_attn_batched(
        q: *const f32,
        r: *const f32,
        rel_bias: *const f32,
        sinks: *const f32,
        gate_opt: *const f32,
        k_cache_base: *const c_void,
        v_cache_base: *const c_void,
        cache_slot_stride_bytes: usize,
        d_block_tables_opt: *const i32,
        max_pages_per_seq: i32,
        d_pos: *const i32,
        d_slot_ids: *const i32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_type: i32,
        kv_cap: i32,
        is_swa: i32,
        swa_window: i32,
        n_extent: i32,
        b: i32,
        fixed_n_splits: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_attn_prep_and_store_turbo4_paged(
        q_in: *const f32,
        k_raw_in: *const f32,
        v_raw_in: *const f32,
        r_in: *const f32,
        q_clip_scale: *const f32,
        r_clip_scale: *const f32,
        k_conv_w: *const c_void,
        v_conv_w: *const c_void,
        conv_w_type: i32,
        k_dyn_taps_opt: *const f32,
        v_dyn_taps_opt: *const f32,
        tq_params: *const f32,
        k_conv_hist: *mut f32,
        v_conv_hist: *mut f32,
        q_rot_out: *mut f32,
        q_proj_out: *mut f32,
        r_out: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        d_block_table_opt: *const i32,
        kv_cap: i32,
        is_swa: i32,
        m: i32,
        base_pos: i32,
        qk_clip: f32,
        rel_clip: f32,
        log_scale_floor: i32,
        log_scale_alpha: f32,
        rms_eps: f32,
        update_conv_hist: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_attn_prep_and_store_turbo4_batched(
        q_in: *const f32,
        k_raw_in: *const f32,
        v_raw_in: *const f32,
        r_in: *const f32,
        q_clip_scale: *const f32,
        r_clip_scale: *const f32,
        k_conv_w: *const c_void,
        v_conv_w: *const c_void,
        conv_w_type: i32,
        k_dyn_taps_opt: *const f32,
        v_dyn_taps_opt: *const f32,
        tq_params: *const f32,
        kv_conv_hist_pool: *mut f32,
        kv_hist_slot_stride_floats: usize,
        k_hist_layer_off_floats: usize,
        v_hist_layer_off_floats: usize,
        q_rot_out: *mut f32,
        q_proj_out: *mut f32,
        r_out: *mut f32,
        k_cache_base: *mut c_void,
        v_cache_base: *mut c_void,
        cache_slot_stride_bytes: usize,
        d_block_tables_opt: *const i32,
        max_pages_per_seq: i32,
        d_pos: *const i32,
        d_slot_ids: *const i32,
        kv_cap: i32,
        is_swa: i32,
        b: i32,
        qk_clip: f32,
        rel_clip: f32,
        log_scale_floor: i32,
        log_scale_alpha: f32,
        rms_eps: f32,
        update_conv_hist: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_flash_attn_turbo4_paged(
        q_rot: *const f32,
        q_proj: *const f32,
        r: *const f32,
        rel_bias: *const f32,
        sinks: *const f32,
        gate_opt: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        d_block_table_opt: *const i32,
        tq_params: *const f32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_cap: i32,
        is_swa: i32,
        swa_window: i32,
        n_extent: i32,
        m: i32,
        base_pos: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_flash_attn_turbo4_batched(
        q_rot: *const f32,
        q_proj: *const f32,
        r: *const f32,
        rel_bias: *const f32,
        sinks: *const f32,
        gate_opt: *const f32,
        k_cache_base: *const c_void,
        v_cache_base: *const c_void,
        cache_slot_stride_bytes: usize,
        d_block_tables_opt: *const i32,
        max_pages_per_seq: i32,
        d_pos: *const i32,
        d_slot_ids: *const i32,
        tq_params: *const f32,
        attn_out: *mut f32,
        workspace_opt: *mut c_void,
        workspace_bytes: usize,
        kv_cap: i32,
        is_swa: i32,
        swa_window: i32,
        n_extent: i32,
        b: i32,
        fixed_n_splits: i32,
        stream: InklingStream,
    ) -> i32;

    pub fn inkling_logits_sample_top256_batched(
        d_logits: *const f32,
        d_sample_params: *const f32,
        d_part_max: *mut f32,
        d_part_argmax: *mut u32,
        d_out_packed: *mut u32,
        b: i32,
        v: i32,
        stream: InklingStream,
    ) -> i32;
}
