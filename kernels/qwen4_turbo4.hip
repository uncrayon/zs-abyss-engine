#include "qwen4_turbo4.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int WAVE_SIZE     = 32;
constexpr int TQ_DIM        = QWEN4M_TURBO4_HEAD_DIM;       // 256
constexpr int TQ_HEAD_BYTES = QWEN4M_TURBO4_HEAD_BYTES;     // 136
constexpr int TQ_HEAD_U32   = TQ_HEAD_BYTES / 4;            // 34
constexpr int TQ_Q_HEADS    = QWEN4M_TURBO4_Q_HEADS;        // 16
constexpr int TQ_KV_HEADS   = QWEN4M_TURBO4_KV_HEADS;       // 2
constexpr int TQ_GQA_RATIO  = TQ_Q_HEADS / TQ_KV_HEADS;     // 8
constexpr int TQ_MAX_SPLITS = QWEN4M_TURBO4_MAX_SPLITS;     // 32
constexpr int TQ_MAX_TREE   = QWEN4M_TURBO4_MAX_TREE_NODES; // 32

constexpr int TQ_PARAM_K_LEVELS = 0;                        // [0..8)
constexpr int TQ_PARAM_K_CUTS   = 8;                        // [8..15)
constexpr int TQ_PARAM_V_LEVELS = 15;                       // [15..31)
constexpr int TQ_PARAM_V_CUTS   = 31;                       // [31..46)
constexpr int TQ_PARAM_D1       = 46;                       // [46..302)
constexpr int TQ_PARAM_D2       = TQ_PARAM_D1 + TQ_DIM;     // [302..558)
constexpr int TQ_PARAM_S        = TQ_PARAM_D2 + TQ_DIM;     // [558..66094)

constexpr float TQ_INV_SQRT_DIM = 0.0625f;                  // 1 / sqrt(256)
constexpr float TQ_QJL_SCALE    = 1.2533141373155003f / 256.0f;
constexpr float TQ_ATTN_SCALE   = 0.0625f;                  // 1 / sqrt(256)
constexpr float NEG_MASK_SCORE  = -1e30f;
constexpr float NEG_MASK_THRESH = -1e29f;

static_assert(TQ_PARAM_S + TQ_DIM * TQ_DIM == QWEN4M_TURBO4_PARAM_COUNT, "param count");
static_assert(TQ_HEAD_BYTES == 136 && TQ_HEAD_U32 == 34, "packet size");
static_assert(TQ_Q_HEADS == 16 && TQ_KV_HEADS == 2 && TQ_GQA_RATIO == 8, "16Q/2KV GQA=8");

using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

__device__ __forceinline__ float halfwave16_max(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, WAVE_SIZE));
    }
    return v;
}

__device__ __forceinline__ float halfwave16_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, WAVE_SIZE);
    }
    return v;
}

// Exact FP64 IMRoPE frequencies: 1e7^(-2*d/64) for d = 0..31 (< 1e-7 rad error past 262K ctx).
__device__ __constant__ double Q4M_IMROPE_FREQ_F64[32] = {
    1.00000000000000000e+00, 6.04296390238132784e-01, 3.65174127254837705e-01, 2.20673406908459039e-01,
    1.33352143216332402e-01, 8.05842187761481951e-02, 4.86967525165863109e-02, 2.94272717620928208e-02,
    1.77827941003892294e-02, 1.07460782832131757e-02, 6.49381631576211258e-03, 3.92418975848453596e-03,
    2.37137370566165543e-03, 1.43301257023696281e-03, 8.65964323360065355e-04, 5.23299114681494649e-04,
    3.16227766016837939e-04, 1.91095297497044068e-04, 1.15478198468945826e-04, 6.97830584859866467e-05,
    4.21696503428582257e-05, 2.54829674797934663e-05, 1.53992652605949203e-05, 9.30572040929699081e-06,
    5.62341325190349123e-06, 3.39820832894255890e-06, 2.05352502645714612e-06, 1.24093776075171955e-06,
    7.49894209332455851e-07, 4.53158363760081800e-07, 2.73841963426436120e-07, 1.65481709994318151e-07
};

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Hardware RDNA3 (gfx1151) Wave32 butterfly primitives (1-cycle VALU, zero LDS/lgkmcnt!)
__device__ __forceinline__ float lane_xor1_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
}
__device__ __forceinline__ float lane_xor2_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
}
__device__ __forceinline__ float lane_xor4_f32(float v) {
    const int x = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(x, x, 0x32107654u, 0xBA98FEDCu, true, false));
}
__device__ __forceinline__ float lane_xor8_f32(float v) {
    const int x = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(x, x, 0xFEDCBA98u, 0x76543210u, true, false));
}
__device__ __forceinline__ float lane_xor16_f32(float v) {
    const int x = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, true, false));
}

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma clang fp reassociate(off)
    v += lane_xor16_f32(v);
    v += lane_xor8_f32(v);
    v += lane_xor4_f32(v);
    v += lane_xor2_f32(v);
    v += lane_xor1_f32(v);
    return v;
}

__device__ __forceinline__ double wave32_sum_f64(double v) {
    #pragma clang fp reassociate(off)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t u[2];
        __builtin_memcpy(u, &v, sizeof(double));
        u[0] = __shfl_xor(u[0], off, WAVE_SIZE);
        u[1] = __shfl_xor(u[1], off, WAVE_SIZE);
        double peer;
        __builtin_memcpy(&peer, u, sizeof(double));
        v += peer;
    }
    return v;
}

__device__ __forceinline__ int select_imrope_axis(int pair_idx) {
    // sections = [11, 11, 10, 0], is_imrope = true
    if (pair_idx < 33 && (pair_idx % 3) == 1) return 1;
    if (pair_idx < 30 && (pair_idx % 3) == 2) return 2;
    if (pair_idx < 33 && (pair_idx % 3) == 0) return 0;
    return 3;
}

template <int NumCuts>
__device__ __forceinline__ uint32_t tq_quantize(float x, const float* cuts) {
    uint32_t code = 0u;
    #pragma unroll
    for (int i = 0; i < NumCuts; ++i) {
        code += (x > cuts[i]) ? 1u : 0u;
    }
    return code;
}

// ============================================================================
// Register-Only Wave32 Walsh-Hadamard Transform (D=256, 8 dims/lane, 0 LDS)
// ============================================================================
__device__ __forceinline__ void hadamard256_wave32_8(float4& lo, float4& hi, int lane) {
    #pragma clang fp reassociate(off)
    float v[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };

    {
        float a, b;
        a = v[0] + v[1]; b = v[0] - v[1]; v[0] = a; v[1] = b;
        a = v[2] + v[3]; b = v[2] - v[3]; v[2] = a; v[3] = b;
        a = v[4] + v[5]; b = v[4] - v[5]; v[4] = a; v[5] = b;
        a = v[6] + v[7]; b = v[6] - v[7]; v[6] = a; v[7] = b;
    }
    {
        float a, b;
        a = v[0] + v[2]; b = v[0] - v[2]; v[0] = a; v[2] = b;
        a = v[1] + v[3]; b = v[1] - v[3]; v[1] = a; v[3] = b;
        a = v[4] + v[6]; b = v[4] - v[6]; v[4] = a; v[6] = b;
        a = v[5] + v[7]; b = v[5] - v[7]; v[5] = a; v[7] = b;
    }
    {
        float a, b;
        a = v[0] + v[4]; b = v[0] - v[4]; v[0] = a; v[4] = b;
        a = v[1] + v[5]; b = v[1] - v[5]; v[1] = a; v[5] = b;
        a = v[2] + v[6]; b = v[2] - v[6]; v[2] = a; v[6] = b;
        a = v[3] + v[7]; b = v[3] - v[7]; v[3] = a; v[7] = b;
    }
    {
        const bool hi1 = (lane & 1) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = lane_xor1_f32(v[i]);
            v[i] = hi1 ? (peer - v[i]) : (v[i] + peer);
        }
    }
    {
        const bool hi2 = (lane & 2) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = lane_xor2_f32(v[i]);
            v[i] = hi2 ? (peer - v[i]) : (v[i] + peer);
        }
    }
    {
        const bool hi4 = (lane & 4) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = lane_xor4_f32(v[i]);
            v[i] = hi4 ? (peer - v[i]) : (v[i] + peer);
        }
    }
    {
        const bool hi8 = (lane & 8) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = lane_xor8_f32(v[i]);
            v[i] = hi8 ? (peer - v[i]) : (v[i] + peer);
        }
    }
    {
        const bool hi16 = (lane & 16) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = lane_xor16_f32(v[i]);
            v[i] = hi16 ? (peer - v[i]) : (v[i] + peer);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= TQ_INV_SQRT_DIM;

    lo = { v[0], v[1], v[2], v[3] };
    hi = { v[4], v[5], v[6], v[7] };
}

__device__ __forceinline__ void rotate256_wave32_8(
    float4& lo, float4& hi,
    float4 d1_lo, float4 d1_hi,
    float4 d2_lo, float4 d2_hi,
    int lane
) {
    lo.x *= d1_lo.x; lo.y *= d1_lo.y; lo.z *= d1_lo.z; lo.w *= d1_lo.w;
    hi.x *= d1_hi.x; hi.y *= d1_hi.y; hi.z *= d1_hi.z; hi.w *= d1_hi.w;
    hadamard256_wave32_8(lo, hi, lane);
    lo.x *= d2_lo.x; lo.y *= d2_lo.y; lo.z *= d2_lo.z; lo.w *= d2_lo.w;
    hi.x *= d2_hi.x; hi.y *= d2_hi.y; hi.z *= d2_hi.z; hi.w *= d2_hi.w;
    hadamard256_wave32_8(lo, hi, lane);
}

__device__ __forceinline__ void inverse_rotate256_wave32_8(
    float4& lo, float4& hi,
    float4 d1_lo, float4 d1_hi,
    float4 d2_lo, float4 d2_hi,
    int lane
) {
    hadamard256_wave32_8(lo, hi, lane);
    lo.x *= d2_lo.x; lo.y *= d2_lo.y; lo.z *= d2_lo.z; lo.w *= d2_lo.w;
    hi.x *= d2_hi.x; hi.y *= d2_hi.y; hi.z *= d2_hi.z; hi.w *= d2_hi.w;
    hadamard256_wave32_8(lo, hi, lane);
    lo.x *= d1_lo.x; lo.y *= d1_lo.y; lo.z *= d1_lo.z; lo.w *= d1_lo.w;
    hi.x *= d1_hi.x; hi.y *= d1_hi.y; hi.z *= d1_hi.z; hi.w *= d1_hi.w;
}

__device__ __forceinline__ void apply_imrope_wave32_8(
    float4& lo,
    float4& hi,
    const int32_t* pos_4d,
    int tok,
    int base_pos,
    int lane
) {
    const float p_lo_x = lane_xor4_f32(lo.x);
    const float p_lo_y = lane_xor4_f32(lo.y);
    const float p_lo_z = lane_xor4_f32(lo.z);
    const float p_lo_w = lane_xor4_f32(lo.w);
    const float p_hi_x = lane_xor4_f32(hi.x);
    const float p_hi_y = lane_xor4_f32(hi.y);
    const float p_hi_z = lane_xor4_f32(hi.z);
    const float p_hi_w = lane_xor4_f32(hi.w);

    if (lane < 8) {
        constexpr double TWO_PI     = 6.283185307179586476925286766559;
        constexpr double INV_TWO_PI = 0.15915494309189533576888376337251;

        const bool is_second = (lane >= 4);
        const int  base_pair = (lane & 3) * 8;
        float vals[8]  = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
        float peers[8] = { p_lo_x, p_lo_y, p_lo_z, p_lo_w, p_hi_x, p_hi_y, p_hi_z, p_hi_w };

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int pair_idx = base_pair + i;
            const int sec      = select_imrope_axis(pair_idx);
            const double p = (pos_4d != nullptr)
                ? double(pos_4d[size_t(tok) * 4 + sec])
                : ((sec < 3) ? double(base_pos + tok) : 0.0);
            const double raw = p * Q4M_IMROPE_FREQ_F64[pair_idx];
            const double red = raw - floor(raw * INV_TWO_PI) * TWO_PI;
            float s, c;
            sincosf(float(red), &s, &c);
            const float x0 = is_second ? peers[i] : vals[i];
            const float x1 = is_second ? vals[i]  : peers[i];
            vals[i] = is_second ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
        }

        lo = { vals[0], vals[1], vals[2], vals[3] };
        hi = { vals[4], vals[5], vals[6], vals[7] };
    }
}

__device__ __forceinline__ uint32_t warp_unpack_k_group24(uint32_t kw, int lane) {
    const int byte_off = 3 * lane;
    const int widx0    = byte_off >> 2;
    const int widx1    = (widx0 < 23) ? (widx0 + 1) : 23;
    const uint32_t bsh = static_cast<uint32_t>((byte_off & 3) * 8);
    const uint32_t w0  = __shfl(kw, widx0, WAVE_SIZE);
    const uint32_t w1  = __shfl(kw, widx1, WAVE_SIZE);
    return __builtin_amdgcn_alignbit(w1, w0, bsh);
}

// ============================================================================
// 1. Prep, Q Rotation/Projection & 2-KV-Head TurboQuant4 Packet Encoding
// ============================================================================

__device__ __forceinline__ size_t q4m_tq_paged_kv_slot(
    const int32_t* __restrict__ bt,
    int logical_pos
) {
    return (size_t(bt[logical_pos >> 6]) << 6) + size_t(logical_pos & 63);
}

template <bool IS_BATCHED = false>
__global__ __launch_bounds__(128)
void k_q4m_q_prep_rot_turbo4(
    const float* __restrict__ q_full,
    const float* __restrict__ q_norm_w,
    const int32_t* __restrict__ pos_4d,
    const float* __restrict__ tq_params,
    float* __restrict__ q_rot_out,
    float* __restrict__ gate_out,
    int n_tokens,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    float eps
) {
    const int tok  = blockIdx.x;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh   = blockIdx.y * 4 + wave;
    if (tok >= n_tokens || qh >= TQ_Q_HEADS) return;

    const int base_pos = IS_BATCHED
        ? (d_pos_opt[tok] - tok)
        : ((d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val);

    const int d0 = lane * 8;
    const size_t src_base = (size_t(tok) * TQ_Q_HEADS + qh) * (2 * TQ_DIM);
    const size_t dst_base = (size_t(tok) * TQ_Q_HEADS + qh) * TQ_DIM;

    float4 lo = *reinterpret_cast<const float4*>(&q_full[src_base + d0]);
    float4 hi = *reinterpret_cast<const float4*>(&q_full[src_base + d0 + 4]);
    *reinterpret_cast<float4*>(&gate_out[dst_base + d0])     = *reinterpret_cast<const float4*>(&q_full[src_base + TQ_DIM + d0]);
    *reinterpret_cast<float4*>(&gate_out[dst_base + d0 + 4]) = *reinterpret_cast<const float4*>(&q_full[src_base + TQ_DIM + d0 + 4]);

    float sq;
    {
        #pragma clang fp reassociate(off)
        const float s0 = (lo.x * lo.x + lo.y * lo.y) + (lo.z * lo.z + lo.w * lo.w);
        const float s1 = (hi.x * hi.x + hi.y * hi.y) + (hi.z * hi.z + hi.w * hi.w);
        sq = wave32_sum(s0 + s1);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
    const float4 w_lo = *reinterpret_cast<const float4*>(&q_norm_w[d0]);
    const float4 w_hi = *reinterpret_cast<const float4*>(&q_norm_w[d0 + 4]);
    lo = { lo.x * inv_rms * w_lo.x, lo.y * inv_rms * w_lo.y, lo.z * inv_rms * w_lo.z, lo.w * inv_rms * w_lo.w };
    hi = { hi.x * inv_rms * w_hi.x, hi.y * inv_rms * w_hi.y, hi.z * inv_rms * w_hi.z, hi.w * inv_rms * w_hi.w };

    apply_imrope_wave32_8(lo, hi, pos_4d, tok, base_pos, lane);

    const float4 d1_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0]);
    const float4 d1_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0 + 4]);
    const float4 d2_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0]);
    const float4 d2_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0 + 4]);
    rotate256_wave32_8(lo, hi, d1_lo, d1_hi, d2_lo, d2_hi, lane);

    *reinterpret_cast<float4*>(&q_rot_out[dst_base + d0])     = lo;
    *reinterpret_cast<float4*>(&q_rot_out[dst_base + d0 + 4]) = hi;
}

__global__ __launch_bounds__(128)
void k_q4m_turbo4_rotate_only(
    const float* __restrict__ q_in,
    const float* __restrict__ tq_params,
    float* __restrict__ q_rot_out,
    size_t n_rows
) {
    const int wave   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const size_t row = size_t(blockIdx.x) * 4 + wave;
    if (row >= n_rows) return;

    const int d0 = lane * 8;
    const size_t base = row * TQ_DIM + d0;
    float4 lo = *reinterpret_cast<const float4*>(&q_in[base]);
    float4 hi = *reinterpret_cast<const float4*>(&q_in[base + 4]);
    const float4 d1_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0]);
    const float4 d1_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0 + 4]);
    const float4 d2_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0]);
    const float4 d2_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0 + 4]);
    rotate256_wave32_8(lo, hi, d1_lo, d1_hi, d2_lo, d2_hi, lane);

    *reinterpret_cast<float4*>(&q_rot_out[base])     = lo;
    *reinterpret_cast<float4*>(&q_rot_out[base + 4]) = hi;
}

template <int BM>
__global__ __launch_bounds__(256, 4)
void k_q4m_turbo4_project_s(
    const float* __restrict__ x_in,
    const float* __restrict__ s_mat,
    float* __restrict__ y_out,
    size_t n_rows
) {
    constexpr int ROWS_PER_THREAD = BM / 8;
    const int tid    = threadIdx.x;
    const int ty     = tid >> 5;
    const int tx     = tid & 31;
    const size_t r0  = size_t(blockIdx.x) * BM;
    const int c0     = blockIdx.y * 32;

    __shared__ alignas(16) float s_X[BM][33];
    __shared__ alignas(16) float s_S[32][33];

    float acc[ROWS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) acc[i] = 0.0f;

    const int load_r  = tid >> 3;
    const int load_k4 = (tid & 7) * 4;

    for (int k0 = 0; k0 < TQ_DIM; k0 += 32) {
        {
            const float4 sv = *reinterpret_cast<const float4*>(&s_mat[size_t(c0 + load_r) * TQ_DIM + k0 + load_k4]);
            s_S[load_r][load_k4 + 0] = sv.x;
            s_S[load_r][load_k4 + 1] = sv.y;
            s_S[load_r][load_k4 + 2] = sv.z;
            s_S[load_r][load_k4 + 3] = sv.w;
        }
        if (load_r < BM) {
            const size_t gr = r0 + load_r;
            if (gr < n_rows) {
                const float4 xv = *reinterpret_cast<const float4*>(&x_in[gr * TQ_DIM + k0 + load_k4]);
                s_X[load_r][load_k4 + 0] = xv.x;
                s_X[load_r][load_k4 + 1] = xv.y;
                s_X[load_r][load_k4 + 2] = xv.z;
                s_X[load_r][load_k4 + 3] = xv.w;
            } else {
                s_X[load_r][load_k4 + 0] = 0.0f;
                s_X[load_r][load_k4 + 1] = 0.0f;
                s_X[load_r][load_k4 + 2] = 0.0f;
                s_X[load_r][load_k4 + 3] = 0.0f;
            }
        }
        __syncthreads();

        {
            #pragma clang fp reassociate(off)
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                const float sv = s_S[tx][k];
                #pragma unroll
                for (int i = 0; i < ROWS_PER_THREAD; ++i) {
                    acc[i] = acc[i] + (s_X[ty + i * 8][k] * sv);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) {
        const size_t gr = r0 + ty + i * 8;
        if (gr < n_rows) y_out[gr * TQ_DIM + c0 + tx] = acc[i];
    }
}

// Fast 64x64 FP16 WMMA S-projection for prefill (M > 8 -> n_rows > 128):
// y_out[n_rows, 256] = x_in[n_rows, 256] @ s_mat[256, 256]^T (18.0 KiB LDS, 0 spills!)
// grid((n_rows + 63) / 64, 4), block(128) = 4 waves (2x2 -> 32x32/wave)
__global__ __launch_bounds__(128, 3)
void k_q4m_turbo4_project_s_wmma(
    const float* __restrict__ x_in,
    const float* __restrict__ s_mat,
    float* __restrict__ y_out,
    size_t n_rows
) {
    const size_t r0   = size_t(blockIdx.x) * 64;
    const int c0      = static_cast<int>(blockIdx.y) * 64;
    const int tid     = threadIdx.x; // 0..127
    const int wave    = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 1;   // 0..1 -> 32 rows/wave
    const int wn      = wave & 1;    // 0..1 -> 32 cols/wave

    __shared__ alignas(16) _Float16 s_X[64][72];
    __shared__ alignas(16) _Float16 s_S[64][72];

    Float8 acc00 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 acc10 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 acc11 = {0, 0, 0, 0, 0, 0, 0, 0};

    #pragma unroll 1
    for (int k0 = 0; k0 < TQ_DIM; k0 += 64) {
        #pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            const int idx = it * 128 + tid;
            const int r   = idx >> 4;       // 0..63
            const int c4  = (idx & 15) * 4; // 0..60
            const float4 sv = *reinterpret_cast<const float4*>(&s_mat[size_t(c0 + r) * TQ_DIM + k0 + c4]);
            _Float16* sd = &s_S[r][c4];
            sd[0] = static_cast<_Float16>(sv.x);
            sd[1] = static_cast<_Float16>(sv.y);
            sd[2] = static_cast<_Float16>(sv.z);
            sd[3] = static_cast<_Float16>(sv.w);

            const size_t gr = r0 + r;
            _Float16* xd = &s_X[r][c4];
            if (gr < n_rows) {
                const float4 xv = *reinterpret_cast<const float4*>(&x_in[gr * TQ_DIM + k0 + c4]);
                xd[0] = static_cast<_Float16>(xv.x);
                xd[1] = static_cast<_Float16>(xv.y);
                xd[2] = static_cast<_Float16>(xv.z);
                xd[3] = static_cast<_Float16>(xv.w);
            } else {
                xd[0] = 0; xd[1] = 0; xd[2] = 0; xd[3] = 0;
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const Half16 a0 = load_half16_lds(&s_X[wm * 32 +  0 + lane16][ko]);
            const Half16 a1 = load_half16_lds(&s_X[wm * 32 + 16 + lane16][ko]);
            const Half16 b0 = load_half16_lds(&s_S[wn * 32 +  0 + lane16][ko]);
            const Half16 b1 = load_half16_lds(&s_S[wn * 32 + 16 + lane16][ko]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc11);
        }
        __syncthreads();
    }

    const int gc0 = c0 + wn * 32 + lane16;
    const int gc1 = gc0 + 16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const size_t gr0 = r0 + wm * 32 + 2 * j + lane_hi;
        if (gr0 < n_rows) {
            y_out[gr0 * TQ_DIM + gc0] = acc00[j];
            y_out[gr0 * TQ_DIM + gc1] = acc01[j];
        }
        const size_t gr1 = gr0 + 16;
        if (gr1 < n_rows) {
            y_out[gr1 * TQ_DIM + gc0] = acc10[j];
            y_out[gr1 * TQ_DIM + gc1] = acc11[j];
        }
    }
}

// 2 KV heads -> block(64) = 2 waves (1 wave per KV head!)
template <bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(64, 4)
void k_q4m_kv_encode_turbo4(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_4d,
    const float* __restrict__ tq_params,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int n_tokens,
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    float eps,
    const int32_t* __restrict__ d_block_tables_opt = nullptr,
    int max_pages_per_seq = 0
) {
    const int tok = blockIdx.x;
    if (tok >= n_tokens) return;

    const int q_pos = IS_BATCHED
        ? d_pos_opt[tok]
        : (((d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val) + tok);
    const int base_pos = IS_BATCHED
        ? (q_pos - tok)
        : ((d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val);

    const int tid  = threadIdx.x; // 0..63
    const int kv_h = tid >> 5;    // 0..1
    const int lane = tid & 31;
    const int d0   = lane * 8;

    __shared__ alignas(16) float s_res[TQ_KV_HEADS][TQ_DIM];
    __shared__ alignas(16) float s_S[32][33];
    __shared__ float s_kl[8];
    __shared__ float s_kc[7];
    __shared__ float s_vc[15];

    if (tid < 8)  s_kl[tid] = tq_params[TQ_PARAM_K_LEVELS + tid];
    if (tid < 7)  s_kc[tid] = tq_params[TQ_PARAM_K_CUTS + tid];
    if (tid < 15) s_vc[tid] = tq_params[TQ_PARAM_V_CUTS + tid];
    __syncthreads();

    const int32_t* bt = IS_PAGED
        ? (IS_BATCHED ? (d_block_tables_opt + size_t(tok) * max_pages_per_seq) : d_block_tables_opt)
        : nullptr;
    const size_t src_base     = (size_t(tok) * TQ_KV_HEADS + kv_h) * TQ_DIM;
    const size_t slot         = IS_PAGED ? q4m_tq_paged_kv_slot(bt, q_pos) : size_t(q_pos);
    const size_t pkt_byte_off = (slot * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
    uint8_t*  target_k   = k_cache + pkt_byte_off;
    uint8_t*  target_v   = v_cache + pkt_byte_off;
    uint32_t* target_k32 = reinterpret_cast<uint32_t*>(target_k);
    uint32_t* target_v32 = reinterpret_cast<uint32_t*>(target_v);

    const float4 d1_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0]);
    const float4 d1_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0 + 4]);
    const float4 d2_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0]);
    const float4 d2_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0 + 4]);

    // 1. Key: RMSNorm -> IMRoPE -> Unit-normalize -> WHT -> 3-bit quant -> residual
    float4 lo = *reinterpret_cast<const float4*>(&k_in[src_base + d0]);
    float4 hi = *reinterpret_cast<const float4*>(&k_in[src_base + d0 + 4]);

    float sq_f32;
    {
        #pragma clang fp reassociate(off)
        const float s0 = (lo.x * lo.x + lo.y * lo.y) + (lo.z * lo.z + lo.w * lo.w);
        const float s1 = (hi.x * hi.x + hi.y * hi.y) + (hi.z * hi.z + hi.w * hi.w);
        sq_f32 = wave32_sum(s0 + s1);
    }
    const float inv_rms = rsqrtf(sq_f32 * (1.0f / 256.0f) + eps);
    const float4 kw_lo = *reinterpret_cast<const float4*>(&k_norm_w[d0]);
    const float4 kw_hi = *reinterpret_cast<const float4*>(&k_norm_w[d0 + 4]);
    lo = { lo.x * inv_rms * kw_lo.x, lo.y * inv_rms * kw_lo.y, lo.z * inv_rms * kw_lo.z, lo.w * inv_rms * kw_lo.w };
    hi = { hi.x * inv_rms * kw_hi.x, hi.y * inv_rms * kw_hi.y, hi.z * inv_rms * kw_hi.z, hi.w * inv_rms * kw_hi.w };

    apply_imrope_wave32_8(lo, hi, pos_4d, tok, base_pos, lane);

    double k_sq_f64;
    {
        #pragma clang fp reassociate(off)
        const double d_lo = (double(lo.x) * double(lo.x) + double(lo.y) * double(lo.y))
                          + (double(lo.z) * double(lo.z) + double(lo.w) * double(lo.w));
        const double d_hi = (double(hi.x) * double(hi.x) + double(hi.y) * double(hi.y))
                          + (double(hi.z) * double(hi.z) + double(hi.w) * double(hi.w));
        k_sq_f64 = wave32_sum_f64(d_lo + d_hi);
    }
    const float key_norm  = static_cast<float>(sqrt(k_sq_f64));
    const bool  k_nonzero = (key_norm != 0.0f);

    if (!k_nonzero) {
        target_k32[lane] = 0u;
        if (lane < 2) target_k32[32 + lane] = 0u;
        *reinterpret_cast<float4*>(&s_res[kv_h][d0])     = { 0.0f, 0.0f, 0.0f, 0.0f };
        *reinterpret_cast<float4*>(&s_res[kv_h][d0 + 4]) = { 0.0f, 0.0f, 0.0f, 0.0f };
    } else {
        lo = { lo.x / key_norm, lo.y / key_norm, lo.z / key_norm, lo.w / key_norm };
        hi = { hi.x / key_norm, hi.y / key_norm, hi.z / key_norm, hi.w / key_norm };
        rotate256_wave32_8(lo, hi, d1_lo, d1_hi, d2_lo, d2_hi, lane);

        float rvals[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
        uint32_t packed24 = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t code = tq_quantize<7>(rvals[i] * 16.0f, s_kc);
            packed24 |= (code << (3 * i));
            rvals[i] = rvals[i] - s_kl[code] * TQ_INV_SQRT_DIM;
        }
        uint8_t* grp = target_k + 8 + lane * 3;
        grp[0] = static_cast<uint8_t>(packed24);
        grp[1] = static_cast<uint8_t>(packed24 >> 8);
        grp[2] = static_cast<uint8_t>(packed24 >> 16);

        double r_sq_f64;
        {
            #pragma clang fp reassociate(off)
            const double d0_sq = (double(rvals[0]) * double(rvals[0]) + double(rvals[1]) * double(rvals[1]))
                               + (double(rvals[2]) * double(rvals[2]) + double(rvals[3]) * double(rvals[3]));
            const double d1_sq = (double(rvals[4]) * double(rvals[4]) + double(rvals[5]) * double(rvals[5]))
                               + (double(rvals[6]) * double(rvals[6]) + double(rvals[7]) * double(rvals[7]));
            r_sq_f64 = wave32_sum_f64(d0_sq + d1_sq);
        }
        if (lane == 0) {
            const float res_norm = static_cast<float>(sqrt(r_sq_f64)) * key_norm;
            target_k32[0] = __float_as_uint(key_norm);
            target_k32[1] = __float_as_uint(res_norm);
        }
        *reinterpret_cast<float4*>(&s_res[kv_h][d0])     = { rvals[0], rvals[1], rvals[2], rvals[3] };
        *reinterpret_cast<float4*>(&s_res[kv_h][d0 + 4]) = { rvals[4], rvals[5], rvals[6], rvals[7] };
    }
    __syncthreads();

    // 2. QJL 1-bit sign sketch: sign(S @ residual >= 0)
    const float* s_mat = tq_params + TQ_PARAM_S;
    const int s_r_base = tid >> 3;      // 0..7
    const int s_k4     = (tid & 7) * 4; // 0..28

    for (int r0 = 0; r0 < TQ_DIM; r0 += 32) {
        float acc = 0.0f;
        for (int k0 = 0; k0 < TQ_DIM; k0 += 32) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int sr = s_r_base + it * 8;
                const float4 sv = *reinterpret_cast<const float4*>(&s_mat[size_t(r0 + sr) * TQ_DIM + k0 + s_k4]);
                s_S[sr][s_k4 + 0] = sv.x;
                s_S[sr][s_k4 + 1] = sv.y;
                s_S[sr][s_k4 + 2] = sv.z;
                s_S[sr][s_k4 + 3] = sv.w;
            }
            __syncthreads();

            {
                #pragma clang fp reassociate(off)
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    acc = acc + (s_S[lane][k] * s_res[kv_h][k0 + k]);
                }
            }
            __syncthreads();
        }
        const uint32_t sign_word = static_cast<uint32_t>(__ballot(acc >= 0.0f));
        if (k_nonzero && lane == 0) {
            target_k32[26 + (r0 >> 5)] = sign_word;
        }
    }

    // 3. Value: Unit-normalize -> WHT -> 4-bit quant
    float4 vlo = *reinterpret_cast<const float4*>(&v_in[src_base + d0]);
    float4 vhi = *reinterpret_cast<const float4*>(&v_in[src_base + d0 + 4]);

    double v_sq_f64;
    {
        #pragma clang fp reassociate(off)
        const double d_lo = (double(vlo.x) * double(vlo.x) + double(vlo.y) * double(vlo.y))
                          + (double(vlo.z) * double(vlo.z) + double(vlo.w) * double(vlo.w));
        const double d_hi = (double(vhi.x) * double(vhi.x) + double(vhi.y) * double(vhi.y))
                          + (double(vhi.z) * double(vhi.z) + double(vhi.w) * double(vhi.w));
        v_sq_f64 = wave32_sum_f64(d_lo + d_hi);
    }
    const float value_norm = static_cast<float>(sqrt(v_sq_f64));
    if (value_norm == 0.0f) {
        target_v32[lane] = 0u;
        if (lane < 2) target_v32[32 + lane] = 0u;
    } else {
        vlo = { vlo.x / value_norm, vlo.y / value_norm, vlo.z / value_norm, vlo.w / value_norm };
        vhi = { vhi.x / value_norm, vhi.y / value_norm, vhi.z / value_norm, vhi.w / value_norm };
        rotate256_wave32_8(vlo, vhi, d1_lo, d1_hi, d2_lo, d2_hi, lane);

        const uint32_t c0 = tq_quantize<15>(vlo.x * 16.0f, s_vc);
        const uint32_t c1 = tq_quantize<15>(vlo.y * 16.0f, s_vc);
        const uint32_t c2 = tq_quantize<15>(vlo.z * 16.0f, s_vc);
        const uint32_t c3 = tq_quantize<15>(vlo.w * 16.0f, s_vc);
        const uint32_t c4 = tq_quantize<15>(vhi.x * 16.0f, s_vc);
        const uint32_t c5 = tq_quantize<15>(vhi.y * 16.0f, s_vc);
        const uint32_t c6 = tq_quantize<15>(vhi.z * 16.0f, s_vc);
        const uint32_t c7 = tq_quantize<15>(vhi.w * 16.0f, s_vc);

        const uint32_t packed32 = c0 | (c1 << 4) | (c2 << 8) | (c3 << 12)
                                | (c4 << 16) | (c5 << 20) | (c6 << 24) | (c7 << 28);
        if (lane == 0) {
            target_v32[0] = __float_as_uint(value_norm);
            target_v32[1] = 0u;
        }
        target_v32[2 + lane] = packed32;
    }
}

// ============================================================================
// 2. Race-Free 1-Launch Batched TurboQuant4 KV Commit (2 KV heads)
// ============================================================================

__global__ __launch_bounds__(64)
void k_q4m_kv_commit_batched_turbo4(
    void* __restrict__ k_cache_all,
    void* __restrict__ v_cache_all,
    const int32_t* __restrict__ accepted_nodes,
    size_t kv_layer_stride_bytes,
    int base_pos,
    int L
) {
    const int kv_h  = blockIdx.x;
    const int layer = blockIdx.y;
    const int tid   = threadIdx.x;

    __shared__ int32_t  s_acc[TQ_MAX_TREE];
    __shared__ uint32_t s_kt[TQ_MAX_TREE][TQ_HEAD_U32];
    __shared__ uint32_t s_vt[TQ_MAX_TREE][TQ_HEAD_U32];

    if (tid < L) s_acc[tid] = accepted_nodes[tid];
    __syncthreads();

    uint32_t* kc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(k_cache_all) + size_t(layer) * kv_layer_stride_bytes);
    uint32_t* vc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(v_cache_all) + size_t(layer) * kv_layer_stride_bytes);

    if (tid < TQ_HEAD_U32) {
        for (int k = 0; k < L; ++k) {
            const size_t src = (size_t(base_pos + s_acc[k]) * TQ_KV_HEADS + kv_h) * TQ_HEAD_U32 + tid;
            s_kt[k][tid] = kc[src];
            s_vt[k][tid] = vc[src];
        }
    }
    __syncthreads();

    if (tid < TQ_HEAD_U32) {
        for (int k = 0; k < L; ++k) {
            if (s_acc[k] != k) {
                const size_t dst = (size_t(base_pos + k) * TQ_KV_HEADS + kv_h) * TQ_HEAD_U32 + tid;
                kc[dst] = s_kt[k][tid];
                vc[dst] = s_vt[k][tid];
            }
        }
    }
}

// ============================================================================
// 3. 8-Head-Shared 4-Token-Block Split-K TurboQuant4 QSA Attention (16Q / 2KV)
//    Handles BOTH Sparse Block-Indexed (top-512 blocks + partial tail = <=2051 tok)
//    AND Dense Causal (0..q_pos) with 100% pure-FP32 rotated-space parity!
//    grid(2 kv_heads, M, n_splits), block(256) = 8 waves (1 wave per Q head!
//    Waves 0..3 unpack 4 K packets, Waves 4..7 unpack 4 V packets in parallel -> 0 idle waves!)
// ============================================================================

template <bool SPARSE, bool SPLIT_K, bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(256, 3)
void k_q4m_qsa_turbo4_attn(
    const float* __restrict__ q_rot,              // [M, 16, 256]
    const float* __restrict__ q_proj,             // [M, 16, 256]
    const float* __restrict__ gate_opt,           // optional [M, 16, 256]
    const uint8_t* __restrict__ k_cache,          // [max_ctx, 2, 136]
    const uint8_t* __restrict__ v_cache,          // [max_ctx, 2, 136]
    const int32_t* __restrict__ selected_blocks,  // [M, top_k_blocks] (SPARSE only)
    const int32_t* __restrict__ n_selected,       // [M] (SPARSE only)
    const float* __restrict__ tq_params,          // [66094]
    float* __restrict__ attn_out,                 // [M, 16, 256] (!SPLIT_K)
    float* __restrict__ partial_o,                // [M, 16, n_splits, 256] (SPLIT_K)
    float2* __restrict__ partial_ml,              // [M, 16, n_splits] (SPLIT_K)
    int base_pos_val,
    const int32_t* __restrict__ d_pos_opt,
    int top_k_blocks,
    int n_splits,
    const int32_t* __restrict__ d_block_tables_opt = nullptr,
    int max_pages_per_seq = 0
) {
    const int kv_h     = blockIdx.x; // 0..1
    const int m        = blockIdx.y; // 0..M-1
    const int split_id = blockIdx.z; // 0..n_splits-1

    const int tid  = threadIdx.x; // 0..255
    const int wave = tid >> 5;    // 0..7 (8 GQA Q heads sharing 1 KV head!)
    const int lane = tid & 31;
    const int d0   = lane * 8;
    const int q_h  = kv_h * TQ_GQA_RATIO + wave;

    const int q_pos      = IS_BATCHED
        ? d_pos_opt[m]
        : (((d_pos_opt != nullptr) ? *d_pos_opt : base_pos_val) + m);
    const int n_complete = (q_pos + 1) >> 2;
    const int n_tail     = (q_pos + 1) & 3;
    const int tail_start = n_complete << 2;

    const int n_blks     = SPARSE ? n_selected[m] : n_complete;
    const int total_grp  = n_blks + ((n_tail > 0) ? 1 : 0);

    const int grp_per_split = (total_grp + n_splits - 1) / n_splits;
    const int g_begin = SPLIT_K ? (split_id * grp_per_split) : 0;
    const int g_end   = SPLIT_K ? min(total_grp, g_begin + grp_per_split) : total_grp;

    // Total LDS = ~8.5 KiB (zero bank conflicts, 3 WGs/CU!)
    __shared__ float    s_kl[8];
    __shared__ float    s_vl[16];
    __shared__ alignas(16) float s_k_deq[4][TQ_DIM];
    __shared__ alignas(16) float s_v_deq[4][TQ_DIM];
    __shared__ uint32_t s_k_sign[4][8];
    __shared__ float    s_k_res[4];
    __shared__ int      s_valid[4];

    if (tid < 8)  s_kl[tid] = tq_params[TQ_PARAM_K_LEVELS + tid];
    if (tid < 16) s_vl[tid] = tq_params[TQ_PARAM_V_LEVELS + tid];

    const size_t q_base = (size_t(m) * TQ_Q_HEADS + q_h) * TQ_DIM + d0;
    const float4 qr_lo = *reinterpret_cast<const float4*>(&q_rot[q_base]);
    const float4 qr_hi = *reinterpret_cast<const float4*>(&q_rot[q_base + 4]);
    const float4 qp_lo = *reinterpret_cast<const float4*>(&q_proj[q_base]);
    const float4 qp_hi = *reinterpret_cast<const float4*>(&q_proj[q_base + 4]);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_i = NEG_MASK_SCORE;
    float l_i = 0.0f;

    __syncthreads();

    const int32_t* sel_row = SPARSE ? (selected_blocks + size_t(m) * top_k_blocks) : nullptr;
    const int32_t* bt = IS_PAGED
        ? (IS_BATCHED ? (d_block_tables_opt + size_t(m) * max_pages_per_seq) : d_block_tables_opt)
        : nullptr;
    const int sign_widx = lane >> 2;
    const int sign_bsh  = (lane & 3) * 8;

    for (int g = g_begin; g < g_end; ++g) {
        const bool is_tail = (g >= n_blks);
        int blk_tok_base = 0;
        int grp_count    = 4;
        if (is_tail) {
            blk_tok_base = tail_start;
            grp_count    = n_tail;
        } else {
            const int b  = SPARSE ? sel_row[g] : g;
            blk_tok_base = b << 2;
        }
        const size_t phys_blk_base = IS_PAGED
            ? q4m_tq_paged_kv_slot(bt, blk_tok_base)
            : size_t(blk_tok_base);

        if (tid < 4) s_valid[tid] = (tid < grp_count) ? 1 : 0;

        // Waves 0..3 unpack 4 K packets; Waves 4..7 unpack 4 V packets concurrently!
        if (wave < 4) {
            const int tk = wave;
            if (tk < grp_count) {
                const size_t phys_pos = phys_blk_base + size_t(tk);
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(
                    k_cache + (phys_pos * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
                );
                const float key_norm = __uint_as_float(kp[0]);
                const float res_norm = __uint_as_float(kp[1]);
                const uint32_t kw    = kp[2 + lane];

                if (lane == 0)  s_k_res[tk] = res_norm * TQ_QJL_SCALE;
                if (lane >= 24) s_k_sign[tk][lane - 24] = kw;

                const float k_sc = key_norm * TQ_INV_SQRT_DIM;
                const uint32_t g24 = warp_unpack_k_group24(kw, lane);
                float4 kd0, kd1;
                kd0.x = k_sc * s_kl[(g24 >>  0) & 7u];
                kd0.y = k_sc * s_kl[(g24 >>  3) & 7u];
                kd0.z = k_sc * s_kl[(g24 >>  6) & 7u];
                kd0.w = k_sc * s_kl[(g24 >>  9) & 7u];
                kd1.x = k_sc * s_kl[(g24 >> 12) & 7u];
                kd1.y = k_sc * s_kl[(g24 >> 15) & 7u];
                kd1.z = k_sc * s_kl[(g24 >> 18) & 7u];
                kd1.w = k_sc * s_kl[(g24 >> 21) & 7u];
                *reinterpret_cast<float4*>(&s_k_deq[tk][d0])     = kd0;
                *reinterpret_cast<float4*>(&s_k_deq[tk][d0 + 4]) = kd1;
            }
        } else {
            const int tk = wave - 4;
            if (tk < grp_count) {
                const size_t phys_pos = phys_blk_base + size_t(tk);
                const uint32_t* vp = reinterpret_cast<const uint32_t*>(
                    v_cache + (phys_pos * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
                );
                const float val_norm = __uint_as_float(vp[0]);
                const uint32_t p32   = vp[2 + lane];
                const float v_sc     = val_norm * TQ_INV_SQRT_DIM;

                float4 vd0, vd1;
                vd0.x = v_sc * s_vl[(p32 >>  0) & 15u];
                vd0.y = v_sc * s_vl[(p32 >>  4) & 15u];
                vd0.z = v_sc * s_vl[(p32 >>  8) & 15u];
                vd0.w = v_sc * s_vl[(p32 >> 12) & 15u];
                vd1.x = v_sc * s_vl[(p32 >> 16) & 15u];
                vd1.y = v_sc * s_vl[(p32 >> 20) & 15u];
                vd1.z = v_sc * s_vl[(p32 >> 24) & 15u];
                vd1.w = v_sc * s_vl[(p32 >> 28) & 15u];
                *reinterpret_cast<float4*>(&s_v_deq[tk][d0])     = vd0;
                *reinterpret_cast<float4*>(&s_v_deq[tk][d0 + 4]) = vd1;
            }
        }
        __syncthreads();

        // All 8 waves (8 GQA Q heads!) consume the 4 unpacked K & V tokens from LDS!
        #pragma unroll
        for (int tk = 0; tk < 4; ++tk) {
            if (!s_valid[tk]) break;

            const float4 k0 = *reinterpret_cast<const float4*>(&s_k_deq[tk][d0]);
            const float4 k1 = *reinterpret_cast<const float4*>(&s_k_deq[tk][d0 + 4]);
            float approx = fmaf(qr_lo.x, k0.x, fmaf(qr_lo.y, k0.y, fmaf(qr_lo.z, k0.z, qr_lo.w * k0.w)));
            approx       = fmaf(qr_hi.x, k1.x, fmaf(qr_hi.y, k1.y, fmaf(qr_hi.z, k1.z, fmaf(qr_hi.w, k1.w, approx))));

            const uint32_t sb = (s_k_sign[tk][sign_widx] >> sign_bsh) & 0xFFu;
            float qjl = 0.0f;
            qjl += (sb & 0x01u) ? qp_lo.x : -qp_lo.x;
            qjl += (sb & 0x02u) ? qp_lo.y : -qp_lo.y;
            qjl += (sb & 0x04u) ? qp_lo.z : -qp_lo.z;
            qjl += (sb & 0x08u) ? qp_lo.w : -qp_lo.w;
            qjl += (sb & 0x10u) ? qp_hi.x : -qp_hi.x;
            qjl += (sb & 0x20u) ? qp_hi.y : -qp_hi.y;
            qjl += (sb & 0x40u) ? qp_hi.z : -qp_hi.z;
            qjl += (sb & 0x80u) ? qp_hi.w : -qp_hi.w;

            const float dot   = wave32_sum(fmaf(s_k_res[tk], qjl, approx));
            const float score = dot * TQ_ATTN_SCALE;

            const float m_new = (l_i > 0.0f) ? fmaxf(m_i, score) : score;
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float p     = expf(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            const float4 v0 = *reinterpret_cast<const float4*>(&s_v_deq[tk][d0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&s_v_deq[tk][d0 + 4]);
            o0 = fmaf(o0, alpha, p * v0.x);
            o1 = fmaf(o1, alpha, p * v0.y);
            o2 = fmaf(o2, alpha, p * v0.z);
            o3 = fmaf(o3, alpha, p * v0.w);
            o4 = fmaf(o4, alpha, p * v1.x);
            o5 = fmaf(o5, alpha, p * v1.y);
            o6 = fmaf(o6, alpha, p * v1.z);
            o7 = fmaf(o7, alpha, p * v1.w);
        }
        __syncthreads();
    }

    if constexpr (SPLIT_K) {
        const size_t mh   = size_t(m) * TQ_Q_HEADS + q_h;
        const size_t slot = mh * n_splits + split_id;
        if (lane == 0) partial_ml[slot] = make_float2(m_i, l_i);
        *reinterpret_cast<float4*>(&partial_o[slot * TQ_DIM + d0])     = make_float4(o0, o1, o2, o3);
        *reinterpret_cast<float4*>(&partial_o[slot * TQ_DIM + d0 + 4]) = make_float4(o4, o5, o6, o7);
    } else {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float4 o_lo = { o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l };
        float4 o_hi = { o4 * inv_l, o5 * inv_l, o6 * inv_l, o7 * inv_l };

        const float4 d1_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0]);
        const float4 d1_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0 + 4]);
        const float4 d2_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0]);
        const float4 d2_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0 + 4]);
        inverse_rotate256_wave32_8(o_lo, o_hi, d1_lo, d1_hi, d2_lo, d2_hi, lane);

        if (gate_opt != nullptr) {
            const float4 g_lo = *reinterpret_cast<const float4*>(&gate_opt[q_base]);
            const float4 g_hi = *reinterpret_cast<const float4*>(&gate_opt[q_base + 4]);
            o_lo.x *= sigmoid_f32(g_lo.x); o_lo.y *= sigmoid_f32(g_lo.y);
            o_lo.z *= sigmoid_f32(g_lo.z); o_lo.w *= sigmoid_f32(g_lo.w);
            o_hi.x *= sigmoid_f32(g_hi.x); o_hi.y *= sigmoid_f32(g_hi.y);
            o_hi.z *= sigmoid_f32(g_hi.z); o_hi.w *= sigmoid_f32(g_hi.w);
        }
        *reinterpret_cast<float4*>(&attn_out[q_base])     = o_lo;
        *reinterpret_cast<float4*>(&attn_out[q_base + 4]) = o_hi;
    }
}

// Split-K Reduce + Single Register-Only Inverse WHT + Fused * sigmoid(gate)
// grid(16 q_heads, M), block(32) = 1 Wave32 per (m, q_head)!
__global__ __launch_bounds__(32)
void k_q4m_qsa_turbo4_splitk_reduce(
    const float* __restrict__ partial_o,  // [M, 16, n_splits, 256]
    const float2* __restrict__ partial_ml,// [M, 16, n_splits]
    const float* __restrict__ gate_opt,   // optional [M, 16, 256]
    const float* __restrict__ tq_params,  // [66094]
    float* __restrict__ attn_out,         // [M, 16, 256]
    int n_splits
) {
    const int q_h  = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int d0   = lane * 8;

    const size_t mh = size_t(m) * TQ_Q_HEADS + q_h;
    const float2* ml_row = partial_ml + mh * n_splits;

    float g_m = NEG_MASK_SCORE;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = ml_row[s];
        if (ml.y > 0.0f) g_m = fmaxf(g_m, ml.x);
    }

    float g_l = 0.0f;
    float4 acc_lo = { 0.0f, 0.0f, 0.0f, 0.0f };
    float4 acc_hi = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (g_m > NEG_MASK_THRESH) {
        for (int s = 0; s < n_splits; ++s) {
            const float2 ml = ml_row[s];
            if (ml.y > 0.0f) {
                const float w = expf(ml.x - g_m);
                g_l = fmaf(w, ml.y, g_l);
                const size_t p_base = (mh * n_splits + s) * TQ_DIM + d0;
                const float4 po0 = *reinterpret_cast<const float4*>(&partial_o[p_base]);
                const float4 po1 = *reinterpret_cast<const float4*>(&partial_o[p_base + 4]);
                acc_lo.x = fmaf(po0.x, w, acc_lo.x);
                acc_lo.y = fmaf(po0.y, w, acc_lo.y);
                acc_lo.z = fmaf(po0.z, w, acc_lo.z);
                acc_lo.w = fmaf(po0.w, w, acc_lo.w);
                acc_hi.x = fmaf(po1.x, w, acc_hi.x);
                acc_hi.y = fmaf(po1.y, w, acc_hi.y);
                acc_hi.z = fmaf(po1.z, w, acc_hi.z);
                acc_hi.w = fmaf(po1.w, w, acc_hi.w);
            }
        }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    acc_lo = { acc_lo.x * inv_l, acc_lo.y * inv_l, acc_lo.z * inv_l, acc_lo.w * inv_l };
    acc_hi = { acc_hi.x * inv_l, acc_hi.y * inv_l, acc_hi.z * inv_l, acc_hi.w * inv_l };

    const float4 d1_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0]);
    const float4 d1_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0 + 4]);
    const float4 d2_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0]);
    const float4 d2_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0 + 4]);
    inverse_rotate256_wave32_8(acc_lo, acc_hi, d1_lo, d1_hi, d2_lo, d2_hi, lane);

    const size_t out_base = mh * TQ_DIM + d0;
    if (gate_opt != nullptr) {
        const float4 g_lo = *reinterpret_cast<const float4*>(&gate_opt[out_base]);
        const float4 g_hi = *reinterpret_cast<const float4*>(&gate_opt[out_base + 4]);
        acc_lo.x *= sigmoid_f32(g_lo.x); acc_lo.y *= sigmoid_f32(g_lo.y);
        acc_lo.z *= sigmoid_f32(g_lo.z); acc_lo.w *= sigmoid_f32(g_lo.w);
        acc_hi.x *= sigmoid_f32(g_hi.x); acc_hi.y *= sigmoid_f32(g_hi.y);
        acc_hi.z *= sigmoid_f32(g_hi.z); acc_hi.w *= sigmoid_f32(g_hi.w);
    }
    *reinterpret_cast<float4*>(&attn_out[out_base])     = acc_lo;
    *reinterpret_cast<float4*>(&attn_out[out_base + 4]) = acc_hi;
}

// ============================================================================
// 4. Prefill (M > 8) GQA-8 FP16 WMMA TurboQuant4 Attention (Dense 2-tok x 8H = 16x16
//    AND Sparse 1-tok x 8H!)
//    - Dense (!SPARSE): packs 2 adjacent tokens x 8 GQA heads = 16 exact rows -> 100% WMMA
//      utilization and 2x fewer TurboQuant4 K/V unpacks! grid((M + 1) / 2, 2 kv_heads).
//    - Sparse (SPARSE): 1 token x 8 GQA heads -> rows 0..7 of 16x256 tile. grid(M, 2 kv_heads).
//    block(128) = 4 waves (64 dims/wave), <= 23.1 KiB LDS, 0 spills!
// ============================================================================
template <bool SPARSE, bool IS_PAGED = false>
__global__ __launch_bounds__(128, 2)
void k_q4m_qsa_turbo4_prefill_wmma(
    const float* __restrict__ q_rot,              // [M, 16, 256]
    const float* __restrict__ q_proj,             // [M, 16, 256]
    const float* __restrict__ gate_opt,           // optional [M, 16, 256]
    const uint8_t* __restrict__ k_cache,          // [max_ctx, 2, 136]
    const uint8_t* __restrict__ v_cache,          // [max_ctx, 2, 136]
    const int32_t* __restrict__ selected_blocks,  // [M, top_k_blocks] (SPARSE only)
    const int32_t* __restrict__ n_selected,       // [M] (SPARSE only)
    const float* __restrict__ tq_params,          // [66094]
    float* __restrict__ attn_out,                 // [M, 16, 256]
    int M,
    int base_pos,
    int top_k_blocks,
    const int32_t* __restrict__ d_block_table_opt = nullptr
) {
    constexpr int N_ROWS = SPARSE ? 8 : 16;
    constexpr int N_J    = N_ROWS / 2; // 4 for SPARSE, 8 for DENSE

    const int m0     = SPARSE ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) * 2);
    const int kv_h   = static_cast<int>(blockIdx.y); // 0..1
    const bool has_m1 = (!SPARSE) && (m0 + 1 < M);

    const int tid     = threadIdx.x; // 0..127
    const int wave    = tid >> 5;    // 0..3 -> 64 dims/wave
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int d_base  = wave * 64;

    __shared__ alignas(16) _Float16 s_kv[32][264];
    __shared__ union {
        alignas(16) uint32_t sign_bits[32][8];    // 1,024 B
        alignas(16) float    part[3][N_ROWS][32]; // 3,072 B (SPARSE) or 6,144 B (DENSE)
        alignas(16) _Float16 probs[16][40];       // 1,280 B
    } s_sp;
    __shared__ alignas(16) int32_t  s_pos[32];
    __shared__ alignas(16) float    s_k_sc[32];
    __shared__ alignas(16) float    s_k_res[32];
    __shared__ alignas(16) float    s_alpha[16];
    __shared__ alignas(16) _Float16 s_kl_h[8];
    __shared__ alignas(16) float    s_vl[16];

    if (tid < 8)  s_kl_h[tid] = static_cast<_Float16>(tq_params[TQ_PARAM_K_LEVELS + tid]);
    if (tid < 16) s_vl[tid]   = tq_params[TQ_PARAM_V_LEVELS + tid];

    auto load_q_rows = [&](const float* q_src) {
        if constexpr (SPARSE) {
            #pragma unroll 1
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = iter * 128 + tid; // 0..511 -> 8 heads x 64 float4
                const int r   = idx >> 6;         // 0..7
                const int d4  = (idx & 63) * 4;
                const int q_h = kv_h * TQ_GQA_RATIO + r;
                const float4 qv = *reinterpret_cast<const float4*>(
                    q_src + (size_t(m0) * TQ_Q_HEADS + q_h) * TQ_DIM + d4);
                _Float16* dst = &s_kv[r][d4];
                dst[0] = static_cast<_Float16>(qv.x);
                dst[1] = static_cast<_Float16>(qv.y);
                dst[2] = static_cast<_Float16>(qv.z);
                dst[3] = static_cast<_Float16>(qv.w);
            }
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                *reinterpret_cast<Half8*>(&s_kv[8 + rep * 4 + (tid >> 5)][(tid & 31) * 8]) = z;
            }
        } else {
            #pragma unroll 1
            for (int iter = 0; iter < 8; ++iter) {
                const int idx = iter * 128 + tid; // 0..1023 -> 16 rows x 64 float4
                const int r   = idx >> 6;         // 0..15
                const int d4  = (idx & 63) * 4;
                const int mt  = m0 + (r >> 3);
                const int q_h = kv_h * TQ_GQA_RATIO + (r & 7);
                _Float16* dst = &s_kv[r][d4];
                if (mt < M) {
                    const float4 qv = *reinterpret_cast<const float4*>(
                        q_src + (size_t(mt) * TQ_Q_HEADS + q_h) * TQ_DIM + d4);
                    dst[0] = static_cast<_Float16>(qv.x);
                    dst[1] = static_cast<_Float16>(qv.y);
                    dst[2] = static_cast<_Float16>(qv.z);
                    dst[3] = static_cast<_Float16>(qv.w);
                } else {
                    dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
                }
            }
        }
    };

    // 1. Load Q_rot -> Qr0..Qr3
    load_q_rows(q_rot);
    __syncthreads();

    const Half16 Qr0 = load_half16_lds(&s_kv[lane16][d_base +  0]);
    const Half16 Qr1 = load_half16_lds(&s_kv[lane16][d_base + 16]);
    const Half16 Qr2 = load_half16_lds(&s_kv[lane16][d_base + 32]);
    const Half16 Qr3 = load_half16_lds(&s_kv[lane16][d_base + 48]);
    __syncthreads();

    // 2. Load Q_proj -> Qp0..Qp3
    load_q_rows(q_proj);
    __syncthreads();

    const Half16 Qp0 = load_half16_lds(&s_kv[lane16][d_base +  0]);
    const Half16 Qp1 = load_half16_lds(&s_kv[lane16][d_base + 16]);
    const Half16 Qp2 = load_half16_lds(&s_kv[lane16][d_base + 32]);
    const Half16 Qp3 = load_half16_lds(&s_kv[lane16][d_base + 48]);
    __syncthreads();

    Float8 O0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 O1 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 O2 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 O3 = {0, 0, 0, 0, 0, 0, 0, 0};

    float m_i[N_J], l_i[N_J];
    #pragma unroll
    for (int j = 0; j < N_J; ++j) { m_i[j] = NEG_MASK_SCORE; l_i[j] = 0.0f; }

    const int q_pos0      = base_pos + m0;
    const int q_pos_max   = has_m1 ? (q_pos0 + 1) : q_pos0;
    const int n_comp_all  = (q_pos0 + 1) >> 2;
    const int tail_start  = n_comp_all * 4;
    const int tail_len    = (q_pos0 + 1) & 3;
    const int n_blks      = SPARSE ? n_selected[m0] : n_comp_all;
    const int total_items = SPARSE ? (n_blks * 4 + tail_len) : (q_pos_max + 1);
    const int32_t* sel_row = SPARSE ? (selected_blocks + size_t(m0) * top_k_blocks) : nullptr;

    auto sign_bit_to_h = [](uint32_t b) -> _Float16 {
        union { uint16_t u; _Float16 f; } cvt = { static_cast<uint16_t>(0x3C00u | ((b ^ 1u) << 15)) };
        return cvt.f;
    };

    for (int it0 = 0; it0 < total_items; it0 += 32) {
        const int n_cur = min(32, total_items - it0);
        if (tid < 32) {
            if (tid < n_cur) {
                const int it = it0 + tid;
                int tp;
                if constexpr (SPARSE) {
                    tp = (it < n_blks * 4)
                        ? (sel_row[it >> 2] * 4 + (it & 3))
                        : (tail_start + (it - n_blks * 4));
                } else {
                    tp = it;
                }
                if constexpr (IS_PAGED) {
                    tp = (d_block_table_opt[tp >> 6] << 6) + (tp & 63);
                }
                s_pos[tid] = tp;
            } else {
                s_pos[tid] = 0;
            }
        }
        __syncthreads();

        // Phase A1: Cooperatively unpack 32 K packets (4 waves x 8 tokens/wave)
        #pragma unroll 1
        for (int rep = 0; rep < 8; ++rep) {
            const int r = rep * 4 + wave;
            if (r < n_cur) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(
                    k_cache + (size_t(s_pos[r]) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES);
                if (lane == 0) {
                    s_k_sc[r]  = __uint_as_float(kp[0]) * TQ_INV_SQRT_DIM;
                    s_k_res[r] = __uint_as_float(kp[1]) * TQ_QJL_SCALE;
                }
                const uint32_t kw = kp[2 + lane];
                if (lane >= 24) s_sp.sign_bits[r][lane - 24] = kw;
                const uint32_t g24 = warp_unpack_k_group24(kw, lane);
                const Half8 kh = {
                    s_kl_h[(g24 >>  0) & 7u], s_kl_h[(g24 >>  3) & 7u],
                    s_kl_h[(g24 >>  6) & 7u], s_kl_h[(g24 >>  9) & 7u],
                    s_kl_h[(g24 >> 12) & 7u], s_kl_h[(g24 >> 15) & 7u],
                    s_kl_h[(g24 >> 18) & 7u], s_kl_h[(g24 >> 21) & 7u]
                };
                *reinterpret_cast<Half8*>(&s_kv[r][lane * 8]) = kh;
            } else {
                if (lane == 0)  { s_k_sc[r] = 0.0f; s_k_res[r] = 0.0f; }
                if (lane >= 24) s_sp.sign_bits[r][lane - 24] = 0u;
                *reinterpret_cast<Half8*>(&s_kv[r][lane * 8]) = Half8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        __syncthreads();

        // Phase A2: WMMA Q_rot @ K_code^T
        Float8 a0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 a1 = {0, 0, 0, 0, 0, 0, 0, 0};
        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr0, load_half16_lds(&s_kv[     lane16][d_base +  0]), a0);
        a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr0, load_half16_lds(&s_kv[16 + lane16][d_base +  0]), a1);
        __builtin_amdgcn_sched_barrier(0);
        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr1, load_half16_lds(&s_kv[     lane16][d_base + 16]), a0);
        a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr1, load_half16_lds(&s_kv[16 + lane16][d_base + 16]), a1);
        __builtin_amdgcn_sched_barrier(0);
        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr2, load_half16_lds(&s_kv[     lane16][d_base + 32]), a0);
        a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr2, load_half16_lds(&s_kv[16 + lane16][d_base + 32]), a1);
        __builtin_amdgcn_sched_barrier(0);
        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr3, load_half16_lds(&s_kv[     lane16][d_base + 48]), a0);
        a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr3, load_half16_lds(&s_kv[16 + lane16][d_base + 48]), a1);
        __syncthreads();

        // Phase B1: Unpack saved QJL 1-bit signs into exact ±1.0h in s_kv (0 DRAM reads!)
        const int sign_widx = lane >> 2;
        const int sign_bsh  = (lane & 3) * 8;
        #pragma unroll 1
        for (int rep = 0; rep < 8; ++rep) {
            const int r = rep * 4 + wave;
            const uint32_t sb = (s_sp.sign_bits[r][sign_widx] >> sign_bsh) & 0xFFu;
            const Half8 sh = {
                sign_bit_to_h((sb >> 0) & 1u), sign_bit_to_h((sb >> 1) & 1u),
                sign_bit_to_h((sb >> 2) & 1u), sign_bit_to_h((sb >> 3) & 1u),
                sign_bit_to_h((sb >> 4) & 1u), sign_bit_to_h((sb >> 5) & 1u),
                sign_bit_to_h((sb >> 6) & 1u), sign_bit_to_h((sb >> 7) & 1u)
            };
            *reinterpret_cast<Half8*>(&s_kv[r][lane * 8]) = sh;
        }
        __syncthreads();

        // Phase B2: WMMA Q_proj @ K_sign^T
        Float8 q0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 q1 = {0, 0, 0, 0, 0, 0, 0, 0};
        q0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp0, load_half16_lds(&s_kv[     lane16][d_base +  0]), q0);
        q1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp0, load_half16_lds(&s_kv[16 + lane16][d_base +  0]), q1);
        __builtin_amdgcn_sched_barrier(0);
        q0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp1, load_half16_lds(&s_kv[     lane16][d_base + 16]), q0);
        q1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp1, load_half16_lds(&s_kv[16 + lane16][d_base + 16]), q1);
        __builtin_amdgcn_sched_barrier(0);
        q0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp2, load_half16_lds(&s_kv[     lane16][d_base + 32]), q0);
        q1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp2, load_half16_lds(&s_kv[16 + lane16][d_base + 32]), q1);
        __builtin_amdgcn_sched_barrier(0);
        q0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp3, load_half16_lds(&s_kv[     lane16][d_base + 48]), q0);
        q1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp3, load_half16_lds(&s_kv[16 + lane16][d_base + 48]), q1);

        // Phase B3: Scale in FP32 and combine across 4 waves via s_sp.part
        const float ksc0 = s_k_sc[lane16];
        const float krs0 = s_k_res[lane16];
        const float ksc1 = s_k_sc[16 + lane16];
        const float krs1 = s_k_res[16 + lane16];
        #pragma unroll
        for (int j = 0; j < N_J; ++j) {
            a0[j] = fmaf(q0[j], krs0, a0[j] * ksc0);
            a1[j] = fmaf(q1[j], krs1, a1[j] * ksc1);
            if (wave > 0) {
                const int r = 2 * j + lane_hi;
                s_sp.part[wave - 1][r][lane16]      = a0[j];
                s_sp.part[wave - 1][r][16 + lane16] = a1[j];
            }
        }
        __syncthreads();

        // Phase C1: Wave 0 reduces scores & runs online softmax
        if (wave == 0) {
            float sc0[N_J], sc1[N_J];
            #pragma unroll
            for (int j = 0; j < N_J; ++j) {
                const int r = 2 * j + lane_hi;
                const float tot0 = (a0[j] + s_sp.part[0][r][lane16])
                                 + (s_sp.part[1][r][lane16] + s_sp.part[2][r][lane16]);
                const float tot1 = (a1[j] + s_sp.part[0][r][16 + lane16])
                                 + (s_sp.part[1][r][16 + lane16] + s_sp.part[2][r][16 + lane16]);
                bool v0 = (lane16 < n_cur);
                bool v1 = (16 + lane16 < n_cur);
                if constexpr (!SPARSE) {
                    if (j < 4) {
                        v0 = v0 && (it0 + lane16 <= q_pos0);
                        v1 = v1 && (it0 + 16 + lane16 <= q_pos0);
                    } else {
                        v0 = v0 && has_m1 && (it0 + lane16 <= q_pos_max);
                        v1 = v1 && has_m1 && (it0 + 16 + lane16 <= q_pos_max);
                    }
                }
                sc0[j] = v0 ? (tot0 * TQ_ATTN_SCALE) : NEG_MASK_SCORE;
                sc1[j] = v1 ? (tot1 * TQ_ATTN_SCALE) : NEG_MASK_SCORE;
            }
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int j = 0; j < N_J; ++j) {
                const int r = 2 * j + lane_hi;
                const float tmax = halfwave16_max(fmaxf(sc0[j], sc1[j]));
                float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f;
                if (tmax > NEG_MASK_THRESH) {
                    const float m_new = (l_i[j] > 0.0f) ? fmaxf(m_i[j], tmax) : tmax;
                    alpha = (l_i[j] > 0.0f) ? expf(m_i[j] - m_new) : 0.0f;
                    p0 = (sc0[j] > NEG_MASK_THRESH) ? expf(sc0[j] - m_new) : 0.0f;
                    p1 = (sc1[j] > NEG_MASK_THRESH) ? expf(sc1[j] - m_new) : 0.0f;
                    l_i[j] = l_i[j] * alpha + halfwave16_sum(p0 + p1);
                    m_i[j] = m_new;
                }
                s_sp.probs[r][lane16]      = static_cast<_Float16>(p0);
                s_sp.probs[r][16 + lane16] = static_cast<_Float16>(p1);
                if (lane16 == 0) s_alpha[r] = alpha;
                O0[j] *= alpha; O1[j] *= alpha; O2[j] *= alpha; O3[j] *= alpha;
            }
            if constexpr (SPARSE) {
                #pragma unroll
                for (int r = 8 + lane_hi; r < 16; r += 2) {
                    s_sp.probs[r][lane16]      = 0;
                    s_sp.probs[r][16 + lane16] = 0;
                }
            }
        }

        // Phase C2: All 4 waves unpack 32 V packets into s_kv (overlaps waves 1..3 with softmax!)
        #pragma unroll 1
        for (int rep = 0; rep < 8; ++rep) {
            const int r = rep * 4 + wave;
            if (r < n_cur) {
                const uint32_t* vp = reinterpret_cast<const uint32_t*>(
                    v_cache + (size_t(s_pos[r]) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES);
                const float v_sc   = __uint_as_float(vp[0]) * TQ_INV_SQRT_DIM;
                const uint32_t p32 = vp[2 + lane];
                const Half8 vh = {
                    static_cast<_Float16>(v_sc * s_vl[(p32 >>  0) & 15u]),
                    static_cast<_Float16>(v_sc * s_vl[(p32 >>  4) & 15u]),
                    static_cast<_Float16>(v_sc * s_vl[(p32 >>  8) & 15u]),
                    static_cast<_Float16>(v_sc * s_vl[(p32 >> 12) & 15u]),
                    static_cast<_Float16>(v_sc * s_vl[(p32 >> 16) & 15u]),
                    static_cast<_Float16>(v_sc * s_vl[(p32 >> 20) & 15u]),
                    static_cast<_Float16>(v_sc * s_vl[(p32 >> 24) & 15u]),
                    static_cast<_Float16>(v_sc * s_vl[(p32 >> 28) & 15u])
                };
                *reinterpret_cast<Half8*>(&s_kv[r][lane * 8]) = vh;
            } else {
                *reinterpret_cast<Half8*>(&s_kv[r][lane * 8]) = Half8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        __syncthreads();

        if (wave > 0) {
            #pragma unroll
            for (int j = 0; j < N_J; ++j) {
                const float alpha = s_alpha[2 * j + lane_hi];
                O0[j] *= alpha; O1[j] *= alpha; O2[j] *= alpha; O3[j] *= alpha;
            }
        }

        // Phase C3: WMMA P @ V
        const Half16 p0_frag = load_half16_lds(&s_sp.probs[lane16][0]);
        const Half16 p1_frag = load_half16_lds(&s_sp.probs[lane16][16]);
        auto pv_tile = [&](Float8& oreg, int doff) {
            const int d = d_base + doff + lane16;
            Half16 vf;
            #pragma unroll
            for (int k = 0; k < 16; ++k) vf[k] = s_kv[k][d];
            oreg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_frag, vf, oreg);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int k = 0; k < 16; ++k) vf[k] = s_kv[16 + k][d];
            oreg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_frag, vf, oreg);
            __builtin_amdgcn_sched_barrier(0);
        };
        pv_tile(O0,  0);
        pv_tile(O1, 16);
        pv_tile(O2, 32);
        pv_tile(O3, 48);
        __syncthreads();
    }

    // Epilogue: normalize by l_i, stage N_ROWS x 256 FP32 into s_kv (<= 16,384 B <= 16,896 B),
    // run register-only Wave32 inverse_rotate256_wave32_8 + * sigmoid(gate_opt)!
    if (wave == 0 && lane16 == 0) {
        #pragma unroll
        for (int j = 0; j < N_J; ++j) {
            s_alpha[2 * j + lane_hi] = (l_i[j] > 0.0f) ? (1.0f / l_i[j]) : 0.0f;
        }
    }
    __syncthreads();

    float (*s_out)[TQ_DIM] = reinterpret_cast<float (*)[TQ_DIM]>(s_kv);
    #pragma unroll
    for (int j = 0; j < N_J; ++j) {
        const int r = 2 * j + lane_hi;
        const float inv_l = s_alpha[r];
        s_out[r][d_base +  0 + lane16] = O0[j] * inv_l;
        s_out[r][d_base + 16 + lane16] = O1[j] * inv_l;
        s_out[r][d_base + 32 + lane16] = O2[j] * inv_l;
        s_out[r][d_base + 48 + lane16] = O3[j] * inv_l;
    }
    __syncthreads();

    const int d0 = lane * 8;
    const float4 d1_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0]);
    const float4 d1_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0 + 4]);
    const float4 d2_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0]);
    const float4 d2_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0 + 4]);

    constexpr int N_REPS = N_ROWS / 4; // 2 for SPARSE, 4 for DENSE
    #pragma unroll 1
    for (int rep = 0; rep < N_REPS; ++rep) {
        const int r = rep * 4 + wave;
        const int mt = SPARSE ? m0 : (m0 + (r >> 3));
        if (mt >= M) continue;
        const int q_loc = r & 7;
        float4 o_lo = *reinterpret_cast<const float4*>(&s_out[r][d0]);
        float4 o_hi = *reinterpret_cast<const float4*>(&s_out[r][d0 + 4]);
        inverse_rotate256_wave32_8(o_lo, o_hi, d1_lo, d1_hi, d2_lo, d2_hi, lane);

        const size_t out_base = (size_t(mt) * TQ_Q_HEADS + kv_h * TQ_GQA_RATIO + q_loc) * TQ_DIM + d0;
        if (gate_opt != nullptr) {
            const float4 g_lo = *reinterpret_cast<const float4*>(&gate_opt[out_base]);
            const float4 g_hi = *reinterpret_cast<const float4*>(&gate_opt[out_base + 4]);
            o_lo.x *= sigmoid_f32(g_lo.x); o_lo.y *= sigmoid_f32(g_lo.y);
            o_lo.z *= sigmoid_f32(g_lo.z); o_lo.w *= sigmoid_f32(g_lo.w);
            o_hi.x *= sigmoid_f32(g_hi.x); o_hi.y *= sigmoid_f32(g_hi.y);
            o_hi.z *= sigmoid_f32(g_hi.z); o_hi.w *= sigmoid_f32(g_hi.w);
        }
        *reinterpret_cast<float4*>(&attn_out[out_base])     = o_lo;
        *reinterpret_cast<float4*>(&attn_out[out_base + 4]) = o_hi;
    }
}

} // namespace

// ============================================================================
// Extern "C" Public ABI Implementation (`qwen4m_turbo4_*`)
// ============================================================================
extern "C" {

size_t qwen4m_turbo4_kv_slot_bytes(void) {
    return size_t(TQ_KV_HEADS) * TQ_HEAD_BYTES; // 2 * 136 = 272 bytes
}

size_t qwen4m_turbo4_attn_workspace_bytes(int max_m) {
    if (max_m <= 0) return 0;
    const size_t o_bytes  = align_up_256(size_t(max_m) * TQ_Q_HEADS * TQ_MAX_SPLITS * TQ_DIM * sizeof(float));
    const size_t ml_bytes = align_up_256(size_t(max_m) * TQ_Q_HEADS * TQ_MAX_SPLITS * sizeof(float2));
    return o_bytes + ml_bytes;
}

int qwen4m_turbo4_qsa_prep_and_store(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* pos_4d,
    const float* tq_params,
    float* q_rot_out,
    float* q_proj_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    int M,
    int base_pos,
    float eps,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || base_pos < 0 || !q_full || !k_in || !v_in || !q_norm_w || !k_norm_w ||
        !tq_params || !q_rot_out || !q_proj_out || !gate_out || !k_cache || !v_cache) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    // 1. Deinterleave [Q|gate], Q-norm, IMRoPE, WHT rotate -> q_rot_out & gate_out
    hipLaunchKernelGGL((k_q4m_q_prep_rot_turbo4<false>),
        dim3(M, TQ_Q_HEADS / 4), dim3(128), 0, st,
        q_full, q_norm_w, pos_4d, tq_params, q_rot_out, gate_out, M, base_pos, nullptr, eps);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 2. QJL projection S @ q_rot_out -> q_proj_out (WMMA for prefill M > 8!)
    const size_t n_q_rows = size_t(M) * TQ_Q_HEADS;
    if (M > 8) {
        hipLaunchKernelGGL(k_q4m_turbo4_project_s_wmma,
            dim3(static_cast<unsigned int>((n_q_rows + 63) / 64), TQ_DIM / 64), dim3(128), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else if (n_q_rows <= 64) {
        hipLaunchKernelGGL((k_q4m_turbo4_project_s<8>),
            dim3(static_cast<unsigned int>((n_q_rows + 7) / 8), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else {
        hipLaunchKernelGGL((k_q4m_turbo4_project_s<32>),
            dim3(static_cast<unsigned int>((n_q_rows + 31) / 32), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    }
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 3. Encode K (3-bit + QJL) & V (4-bit) packets for 2 KV heads
    hipLaunchKernelGGL((k_q4m_kv_encode_turbo4<false, false>),
        dim3(M), dim3(64), 0, st,
        k_in, v_in, k_norm_w, pos_4d, tq_params,
        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
        M, base_pos, nullptr, eps);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_turbo4_rotate_q(
    const float* q_in,
    const float* tq_params,
    float* q_rot_out,
    float* q_proj_out,
    int n_tokens,
    int n_head,
    qwen4m_stream_t stream
) {
    if (n_tokens == 0) return 0;
    if (n_tokens < 0 || n_head <= 0 || !q_in || !tq_params || !q_rot_out || !q_proj_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const size_t n_rows = size_t(n_tokens) * n_head;

    hipLaunchKernelGGL(k_q4m_turbo4_rotate_only,
        dim3(static_cast<unsigned int>((n_rows + 3) / 4)), dim3(128), 0, st,
        q_in, tq_params, q_rot_out, n_rows);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    if (n_rows <= 64) {
        hipLaunchKernelGGL((k_q4m_turbo4_project_s<8>),
            dim3(static_cast<unsigned int>((n_rows + 7) / 8), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_rows);
    } else {
        hipLaunchKernelGGL((k_q4m_turbo4_project_s<32>),
            dim3(static_cast<unsigned int>((n_rows + 31) / 32), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_rows);
    }
    return static_cast<int>(hipGetLastError());
}

int qwen4m_turbo4_kv_commit_batched(
    void* k_cache_all,
    void* v_cache_all,
    const int32_t* accepted_nodes,
    int n_layers,
    size_t kv_layer_stride_bytes,
    int base_pos,
    int L,
    qwen4m_stream_t stream
) {
    if (L == 0 || n_layers == 0) return 0;
    if (L < 0 || L > TQ_MAX_TREE || n_layers < 0 || base_pos < 0 ||
        !k_cache_all || !v_cache_all || !accepted_nodes) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(k_q4m_kv_commit_batched_turbo4,
        dim3(TQ_KV_HEADS, n_layers), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
        k_cache_all, v_cache_all, accepted_nodes, kv_layer_stride_bytes, base_pos, L);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_turbo4_qsa_sparse_attn(
    const float* q_rot,
    const float* q_proj,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int M,
    int base_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || base_pos < 0 || top_k_blocks <= 0 ||
        !q_rot || !q_proj || !k_cache || !v_cache || !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);

    const int max_kv_len = base_pos + M;
    const bool use_sparse = (selected_blocks_opt != nullptr && n_selected_opt != nullptr &&
                             max_kv_len > top_k_blocks * 4 + 3);

    // Fast GQA-8 FP16 WMMA Prefill Path for M > 8 (both Dense 2-tok & Sparse 1-tok!)
    if (M > 8) {
        if (use_sparse) {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_prefill_wmma<true, false>),
                dim3(M, TQ_KV_HEADS), dim3(128), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
                tq_params, attn_out, M, base_pos, top_k_blocks);
        } else {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_prefill_wmma<false, false>),
                dim3((M + 1) / 2, TQ_KV_HEADS), dim3(128), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
                tq_params, attn_out, M, base_pos, top_k_blocks);
        }
        return static_cast<int>(hipGetLastError());
    }

    // Deterministic M-independent Split-K policy: guarantees 128/128 bit-exact M=1 == MTP K=1..4!
    const size_t req_ws = qwen4m_turbo4_attn_workspace_bytes(M);
    const bool has_ws   = (workspace_opt != nullptr && workspace_bytes >= req_ws);
    const int n_splits  = has_ws ? 16 : 1;

    if (n_splits <= 1) {
        if (use_sparse) {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<true, false>),
                dim3(TQ_KV_HEADS, M, 1), dim3(256), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
                tq_params, attn_out, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1);
        } else {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<false, false>),
                dim3(TQ_KV_HEADS, M, 1), dim3(256), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
                tq_params, attn_out, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1);
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t part_o_bytes = align_up_256(size_t(M) * TQ_Q_HEADS * n_splits * TQ_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace_opt);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace_opt) + part_o_bytes);

    if (use_sparse) {
        hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<true, true>),
            dim3(TQ_KV_HEADS, M, n_splits), dim3(256), 0, st,
            q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
            tq_params, nullptr, part_o, part_ml, base_pos, nullptr, top_k_blocks, n_splits);
    } else {
        hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<false, true>),
            dim3(TQ_KV_HEADS, M, n_splits), dim3(256), 0, st,
            q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
            tq_params, nullptr, part_o, part_ml, base_pos, nullptr, top_k_blocks, n_splits);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_q4m_qsa_turbo4_splitk_reduce,
        dim3(TQ_Q_HEADS, M), dim3(32), 0, st,
        part_o, part_ml, gate_opt, tq_params, attn_out, n_splits);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_turbo4_qsa_prep_and_store_graph(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* pos_4d,
    const float* tq_params,
    float* q_rot_out,
    float* q_proj_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const int32_t* d_pos,
    float eps,
    qwen4m_stream_t stream
) {
    if (!d_pos || !q_full || !k_in || !v_in || !q_norm_w || !k_norm_w ||
        !tq_params || !q_rot_out || !q_proj_out || !gate_out || !k_cache || !v_cache) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    // 1. Deinterleave [Q|gate], Q-norm, IMRoPE, WHT rotate (M=1 fixed)
    hipLaunchKernelGGL((k_q4m_q_prep_rot_turbo4<false>),
        dim3(1, TQ_Q_HEADS / 4), dim3(128), 0, st,
        q_full, q_norm_w, pos_4d, tq_params, q_rot_out, gate_out, 1, 0, d_pos, eps);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 2. QJL projection S @ q_rot_out -> q_proj_out (n_q_rows = 16 <= 64)
    const size_t n_q_rows = size_t(TQ_Q_HEADS);
    hipLaunchKernelGGL((k_q4m_turbo4_project_s<8>),
        dim3(static_cast<unsigned int>((n_q_rows + 7) / 8), TQ_DIM / 32), dim3(256), 0, st,
        q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 3. Encode K (3-bit + QJL) & V (4-bit) packets for 2 KV heads (M=1 fixed)
    hipLaunchKernelGGL((k_q4m_kv_encode_turbo4<false, false>),
        dim3(1), dim3(64), 0, st,
        k_in, v_in, k_norm_w, pos_4d, tq_params,
        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
        1, 0, d_pos, eps);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_turbo4_qsa_sparse_attn_graph(
    const float* q_rot,
    const float* q_proj,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    const int32_t* d_pos,
    int top_k_blocks,
    int use_sparse,
    int fixed_n_splits,
    qwen4m_stream_t stream
) {
    if (!d_pos || top_k_blocks <= 0 || fixed_n_splits <= 0 || fixed_n_splits > TQ_MAX_SPLITS ||
        !q_rot || !q_proj || !k_cache || !v_cache || !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool sparse = (use_sparse != 0);
    if (sparse && (!selected_blocks_opt || !n_selected_opt)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);

    if (fixed_n_splits <= 1) {
        if (sparse) {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<true, false>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(256), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
                tq_params, attn_out, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
        } else {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<false, false>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(256), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
                tq_params, attn_out, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t req_ws = qwen4m_turbo4_attn_workspace_bytes(1);
    if (!workspace_opt || workspace_bytes < req_ws) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t part_o_bytes = align_up_256(size_t(TQ_Q_HEADS) * fixed_n_splits * TQ_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace_opt);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace_opt) + part_o_bytes);

    if (sparse) {
        hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<true, true>),
            dim3(TQ_KV_HEADS, 1, fixed_n_splits), dim3(256), 0, st,
            q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
            tq_params, nullptr, part_o, part_ml, 0, d_pos, top_k_blocks, fixed_n_splits);
    } else {
        hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<false, true>),
            dim3(TQ_KV_HEADS, 1, fixed_n_splits), dim3(256), 0, st,
            q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
            tq_params, nullptr, part_o, part_ml, 0, d_pos, top_k_blocks, fixed_n_splits);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_q4m_qsa_turbo4_splitk_reduce,
        dim3(TQ_Q_HEADS, 1), dim3(32), 0, st,
        part_o, part_ml, gate_opt, tq_params, attn_out, fixed_n_splits);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_turbo4_qsa_prep_and_store_verify_graph(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* pos_4d,
    const float* tq_params,
    float* q_rot_out,
    float* q_proj_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const int32_t* d_pos,
    int M,
    float eps,
    qwen4m_stream_t stream
) {
    if (!d_pos || M <= 0 || M > 8 || !q_full || !k_in || !v_in || !q_norm_w || !k_norm_w ||
        !tq_params || !q_rot_out || !q_proj_out || !gate_out || !k_cache || !v_cache) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    // 1. Deinterleave [Q|gate], Q-norm, IMRoPE, WHT rotate (reads *d_pos + m)
    hipLaunchKernelGGL((k_q4m_q_prep_rot_turbo4<false>),
        dim3(M, TQ_Q_HEADS / 4), dim3(128), 0, st,
        q_full, q_norm_w, pos_4d, tq_params, q_rot_out, gate_out, M, 0, d_pos, eps);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 2. QJL projection S @ q_rot_out -> q_proj_out (n_q_rows = M * 16)
    const size_t n_q_rows = size_t(M) * TQ_Q_HEADS;
    if (n_q_rows <= 64) {
        hipLaunchKernelGGL((k_q4m_turbo4_project_s<8>),
            dim3(static_cast<unsigned int>((n_q_rows + 7) / 8), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else {
        hipLaunchKernelGGL((k_q4m_turbo4_project_s<16>),
            dim3(static_cast<unsigned int>((n_q_rows + 15) / 16), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    }
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 3. Encode K (3-bit + QJL) & V (4-bit) packets for 2 KV heads (reads *d_pos + m)
    hipLaunchKernelGGL((k_q4m_kv_encode_turbo4<false, false>),
        dim3(M), dim3(64), 0, st,
        k_in, v_in, k_norm_w, pos_4d, tq_params,
        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
        M, 0, d_pos, eps);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_turbo4_qsa_sparse_attn_verify_graph(
    const float* q_rot,
    const float* q_proj,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    const int32_t* d_pos,
    int M,
    int top_k_blocks,
    int use_sparse,
    int fixed_n_splits,
    qwen4m_stream_t stream
) {
    if (!d_pos || M <= 0 || M > 8 || top_k_blocks <= 0 || fixed_n_splits <= 0 ||
        fixed_n_splits > TQ_MAX_SPLITS || !q_rot || !q_proj || !k_cache || !v_cache ||
        !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool sparse = (use_sparse != 0);
    if (sparse && (!selected_blocks_opt || !n_selected_opt)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);

    if (fixed_n_splits <= 1) {
        if (sparse) {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<true, false>),
                dim3(TQ_KV_HEADS, M, 1), dim3(256), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
                tq_params, attn_out, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
        } else {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<false, false>),
                dim3(TQ_KV_HEADS, M, 1), dim3(256), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
                tq_params, attn_out, nullptr, nullptr, 0, d_pos, top_k_blocks, 1);
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t req_ws = qwen4m_turbo4_attn_workspace_bytes(M);
    if (!workspace_opt || workspace_bytes < req_ws) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t part_o_bytes = align_up_256(size_t(M) * TQ_Q_HEADS * fixed_n_splits * TQ_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace_opt);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace_opt) + part_o_bytes);

    if (sparse) {
        hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<true, true>),
            dim3(TQ_KV_HEADS, M, fixed_n_splits), dim3(256), 0, st,
            q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
            tq_params, nullptr, part_o, part_ml, 0, d_pos, top_k_blocks, fixed_n_splits);
    } else {
        hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<false, true>),
            dim3(TQ_KV_HEADS, M, fixed_n_splits), dim3(256), 0, st,
            q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
            tq_params, nullptr, part_o, part_ml, 0, d_pos, top_k_blocks, fixed_n_splits);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_q4m_qsa_turbo4_splitk_reduce,
        dim3(TQ_Q_HEADS, M), dim3(32), 0, st,
        part_o, part_ml, gate_opt, tq_params, attn_out, fixed_n_splits);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 5. Paged KV (page_size=64) & Batched B=1..8 TurboQuant4 QSA C ABIs
// ============================================================================

int qwen4m_turbo4_qsa_prep_and_store_paged(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* pos_4d,
    const float* tq_params,
    float* q_rot_out,
    float* q_proj_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const int32_t* d_block_table,
    int M,
    int base_pos,
    float eps,
    qwen4m_stream_t stream
) {
    if (!d_block_table) {
        return qwen4m_turbo4_qsa_prep_and_store(
            q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, tq_params,
            q_rot_out, q_proj_out, gate_out, k_cache, v_cache, M, base_pos, eps, stream);
    }
    if (M == 0) return 0;
    if (M < 0 || base_pos < 0 || !q_full || !k_in || !v_in || !q_norm_w || !k_norm_w ||
        !tq_params || !q_rot_out || !q_proj_out || !gate_out || !k_cache || !v_cache) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    hipLaunchKernelGGL((k_q4m_q_prep_rot_turbo4<false>),
        dim3(M, TQ_Q_HEADS / 4), dim3(128), 0, st,
        q_full, q_norm_w, pos_4d, tq_params, q_rot_out, gate_out, M, base_pos, nullptr, eps);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    const size_t n_q_rows = size_t(M) * TQ_Q_HEADS;
    if (M > 8) {
        hipLaunchKernelGGL(k_q4m_turbo4_project_s_wmma,
            dim3(static_cast<unsigned int>((n_q_rows + 63) / 64), TQ_DIM / 64), dim3(128), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else if (n_q_rows <= 64) {
        hipLaunchKernelGGL((k_q4m_turbo4_project_s<8>),
            dim3(static_cast<unsigned int>((n_q_rows + 7) / 8), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else {
        hipLaunchKernelGGL((k_q4m_turbo4_project_s<32>),
            dim3(static_cast<unsigned int>((n_q_rows + 31) / 32), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    }
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL((k_q4m_kv_encode_turbo4<true, false>),
        dim3(M), dim3(64), 0, st,
        k_in, v_in, k_norm_w, pos_4d, tq_params,
        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
        M, base_pos, nullptr, eps, d_block_table, 0);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_turbo4_qsa_prep_and_store_batched(
    const float* q_full,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const float* tq_params,
    float* q_rot_out,
    float* q_proj_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    const int32_t* d_block_tables,
    int max_pages_per_seq,
    const int32_t* d_pos,
    int B,
    float eps,
    qwen4m_stream_t stream
) {
    if (B <= 0 || B > 8 || max_pages_per_seq <= 0 || !d_block_tables || !d_pos ||
        !q_full || !k_in || !v_in || !q_norm_w || !k_norm_w || !tq_params ||
        !q_rot_out || !q_proj_out || !gate_out || !k_cache || !v_cache) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    hipLaunchKernelGGL((k_q4m_q_prep_rot_turbo4<true>),
        dim3(B, TQ_Q_HEADS / 4), dim3(128), 0, st,
        q_full, q_norm_w, nullptr, tq_params, q_rot_out, gate_out, B, 0, d_pos, eps);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    const size_t n_q_rows = size_t(B) * TQ_Q_HEADS;
    if (n_q_rows <= 64) {
        hipLaunchKernelGGL((k_q4m_turbo4_project_s<8>),
            dim3(static_cast<unsigned int>((n_q_rows + 7) / 8), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else {
        hipLaunchKernelGGL((k_q4m_turbo4_project_s<32>),
            dim3(static_cast<unsigned int>((n_q_rows + 31) / 32), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    }
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL((k_q4m_kv_encode_turbo4<true, true>),
        dim3(B), dim3(64), 0, st,
        k_in, v_in, k_norm_w, nullptr, tq_params,
        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
        B, 0, d_pos, eps, d_block_tables, max_pages_per_seq);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_turbo4_qsa_sparse_attn_paged(
    const float* q_rot,
    const float* q_proj,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* d_block_table,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int M,
    int base_pos,
    int top_k_blocks,
    qwen4m_stream_t stream
) {
    if (!d_block_table) {
        return qwen4m_turbo4_qsa_sparse_attn(
            q_rot, q_proj, gate_opt, k_cache, v_cache, selected_blocks_opt, n_selected_opt,
            tq_params, attn_out, workspace_opt, workspace_bytes, M, base_pos, top_k_blocks, stream);
    }
    if (M == 0) return 0;
    if (M < 0 || base_pos < 0 || top_k_blocks <= 0 ||
        !q_rot || !q_proj || !k_cache || !v_cache || !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);

    const int max_kv_len = base_pos + M;
    const bool use_sparse = (selected_blocks_opt != nullptr && n_selected_opt != nullptr &&
                             max_kv_len > top_k_blocks * 4 + 3);

    if (M > 8) {
        if (use_sparse) {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_prefill_wmma<true, true>),
                dim3(M, TQ_KV_HEADS), dim3(128), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
                tq_params, attn_out, M, base_pos, top_k_blocks, d_block_table);
        } else {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_prefill_wmma<false, true>),
                dim3((M + 1) / 2, TQ_KV_HEADS), dim3(128), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
                tq_params, attn_out, M, base_pos, top_k_blocks, d_block_table);
        }
        return static_cast<int>(hipGetLastError());
    }

    // Deterministic M-independent Split-K policy: guarantees bit-exact M=1 == M=2..8!
    const size_t req_ws = qwen4m_turbo4_attn_workspace_bytes(M);
    const bool has_ws   = (workspace_opt != nullptr && workspace_bytes >= req_ws);
    const int n_splits  = has_ws ? 16 : 1;

    if (n_splits <= 1) {
        if (use_sparse) {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<true, false, true, false>),
                dim3(TQ_KV_HEADS, M, 1), dim3(256), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
                tq_params, attn_out, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1, d_block_table, 0);
        } else {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<false, false, true, false>),
                dim3(TQ_KV_HEADS, M, 1), dim3(256), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
                tq_params, attn_out, nullptr, nullptr, base_pos, nullptr, top_k_blocks, 1, d_block_table, 0);
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t part_o_bytes = align_up_256(size_t(M) * TQ_Q_HEADS * n_splits * TQ_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace_opt);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace_opt) + part_o_bytes);

    if (use_sparse) {
        hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<true, true, true, false>),
            dim3(TQ_KV_HEADS, M, n_splits), dim3(256), 0, st,
            q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
            tq_params, nullptr, part_o, part_ml, base_pos, nullptr, top_k_blocks, n_splits, d_block_table, 0);
    } else {
        hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<false, true, true, false>),
            dim3(TQ_KV_HEADS, M, n_splits), dim3(256), 0, st,
            q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
            tq_params, nullptr, part_o, part_ml, base_pos, nullptr, top_k_blocks, n_splits, d_block_table, 0);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_q4m_qsa_turbo4_splitk_reduce,
        dim3(TQ_Q_HEADS, M), dim3(32), 0, st,
        part_o, part_ml, gate_opt, tq_params, attn_out, n_splits);
    return static_cast<int>(hipGetLastError());
}

int qwen4m_turbo4_qsa_sparse_attn_batched(
    const float* q_rot,
    const float* q_proj,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const int32_t* d_block_tables,
    int max_pages_per_seq,
    const int32_t* d_pos,
    const int32_t* selected_blocks_opt,
    const int32_t* n_selected_opt,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int B,
    int top_k_blocks,
    int use_sparse,
    int fixed_n_splits,
    qwen4m_stream_t stream
) {
    if (B <= 0 || B > 8 || max_pages_per_seq <= 0 || !d_block_tables || !d_pos ||
        top_k_blocks <= 0 || fixed_n_splits <= 0 || fixed_n_splits > TQ_MAX_SPLITS ||
        !q_rot || !q_proj || !k_cache || !v_cache || !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool sparse = (use_sparse != 0);
    if (sparse && (!selected_blocks_opt || !n_selected_opt)) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);

    if (fixed_n_splits <= 1) {
        if (sparse) {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<true, false, true, true>),
                dim3(TQ_KV_HEADS, B, 1), dim3(256), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
                tq_params, attn_out, nullptr, nullptr, 0, d_pos, top_k_blocks, 1,
                d_block_tables, max_pages_per_seq);
        } else {
            hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<false, false, true, true>),
                dim3(TQ_KV_HEADS, B, 1), dim3(256), 0, st,
                q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
                tq_params, attn_out, nullptr, nullptr, 0, d_pos, top_k_blocks, 1,
                d_block_tables, max_pages_per_seq);
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t req_ws = qwen4m_turbo4_attn_workspace_bytes(B);
    if (!workspace_opt || workspace_bytes < req_ws) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t part_o_bytes = align_up_256(size_t(B) * TQ_Q_HEADS * fixed_n_splits * TQ_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace_opt);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace_opt) + part_o_bytes);

    if (sparse) {
        hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<true, true, true, true>),
            dim3(TQ_KV_HEADS, B, fixed_n_splits), dim3(256), 0, st,
            q_rot, q_proj, gate_opt, kc, vc, selected_blocks_opt, n_selected_opt,
            tq_params, nullptr, part_o, part_ml, 0, d_pos, top_k_blocks, fixed_n_splits,
            d_block_tables, max_pages_per_seq);
    } else {
        hipLaunchKernelGGL((k_q4m_qsa_turbo4_attn<false, true, true, true>),
            dim3(TQ_KV_HEADS, B, fixed_n_splits), dim3(256), 0, st,
            q_rot, q_proj, gate_opt, kc, vc, nullptr, nullptr,
            tq_params, nullptr, part_o, part_ml, 0, d_pos, top_k_blocks, fixed_n_splits,
            d_block_tables, max_pages_per_seq);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_q4m_qsa_turbo4_splitk_reduce,
        dim3(TQ_Q_HEADS, B), dim3(32), 0, st,
        part_o, part_ml, gate_opt, tq_params, attn_out, fixed_n_splits);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
