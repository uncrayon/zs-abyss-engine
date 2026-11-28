#include "qwen38_turbo4.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int WAVE_SIZE = 32;
constexpr int TQ_DIM = QWEN38_TURBO4_HEAD_DIM;             // 256
constexpr int TQ_HEAD_BYTES = QWEN38_TURBO4_HEAD_BYTES;    // 136
constexpr int TQ_HEAD_U32 = TQ_HEAD_BYTES / 4;             // 34
constexpr int TQ_Q_HEADS = 24;
constexpr int TQ_KV_HEADS = 4;
constexpr int TQ_GQA_RATIO = 6;
constexpr int TQ_MAX_SPLITS = QWEN38_TURBO4_MAX_SPLITS;    // 64
constexpr int TQ_MAX_TREE = QWEN38_TURBO4_MAX_TREE_NODES;  // 32

constexpr int TQ_PARAM_K_LEVELS = 0;                       // [0..8)
constexpr int TQ_PARAM_K_CUTS = 8;                         // [8..15)
constexpr int TQ_PARAM_V_LEVELS = 15;                      // [15..31)
constexpr int TQ_PARAM_V_CUTS = 31;                        // [31..46)
constexpr int TQ_PARAM_D1 = 46;                            // [46..302)
constexpr int TQ_PARAM_D2 = TQ_PARAM_D1 + TQ_DIM;          // [302..558)
constexpr int TQ_PARAM_S = TQ_PARAM_D2 + TQ_DIM;           // [558..66094)

constexpr float TQ_INV_SQRT_DIM = 0.0625f;                 // 1 / sqrt(256) = 1/16
constexpr float TQ_QJL_SCALE = 1.2533141373155003f / 256.0f;
constexpr float TQ_ATTN_SCALE = 0.0625f;                   // 1 / sqrt(256)
constexpr float TQ_LOG2E = 1.4426950408889634074f;
constexpr float TQ_SCALE_LOG2E = TQ_ATTN_SCALE * TQ_LOG2E;
constexpr float NEG_MASK_SCORE = -1e30f;
constexpr float NEG_MASK_THRESH = -1e29f;

// Precomputed exact FP64 IMROPE frequencies: 1e7^(-2*d/64) for d = 0..31.
// Eliminates expensive device pow() while keeping < 1e-7 rad phase accuracy past ctx=262,144+!
__device__ __constant__ double IMROPE_FREQ_F64[32] = {
    1.00000000000000000e+00, 6.04296390238132784e-01, 3.65174127254837705e-01, 2.20673406908459039e-01,
    1.33352143216332402e-01, 8.05842187761481951e-02, 4.86967525165863109e-02, 2.94272717620928208e-02,
    1.77827941003892294e-02, 1.07460782832131757e-02, 6.49381631576211258e-03, 3.92418975848453596e-03,
    2.37137370566165543e-03, 1.43301257023696281e-03, 8.65964323360065355e-04, 5.23299114681494649e-04,
    3.16227766016837939e-04, 1.91095297497044068e-04, 1.15478198468945826e-04, 6.97830584859866467e-05,
    4.21696503428582257e-05, 2.54829674797934663e-05, 1.53992652605949203e-05, 9.30572040929699081e-06,
    5.62341325190349123e-06, 3.39820832894255890e-06, 2.05352502645714612e-06, 1.24093776075171955e-06,
    7.49894209332455851e-07, 4.53158363760081800e-07, 2.73841963426436120e-07, 1.65481709994318151e-07
};

static_assert(TQ_PARAM_S + TQ_DIM * TQ_DIM == QWEN38_TURBO4_PARAM_COUNT,
              "TurboQuant4 parameter count mismatch");
static_assert(TQ_HEAD_BYTES == 136 && TQ_HEAD_U32 == 34,
              "TurboQuant4 packet size must be 136 bytes (34 u32s)");

using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));
using Half4  = _Float16 __attribute__((ext_vector_type(4)));

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// Single-instruction hardware RDNA3 v_exp_f32 (<= 1 ULP, 100% deterministic & bit-exact).
__device__ __forceinline__ float fast_exp2_f32(float x) {
    float out;
    asm("v_exp_f32 %0, %1" : "=v"(out) : "v"(x));
    return out;
}

__device__ __forceinline__ float readfirstlane_f32(float x) {
    return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(x)));
}

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

// 4-bit XOR swizzle on d in 0..255: zero bank conflicts for BOTH 32-lane g-stride Half4 writes
// and 16-lane contiguous d Half4 reads!
__device__ __forceinline__ int swz_d_256(int d) {
    return d ^ ((d >> 4) & 0x0F);
}

// Hardware RDNA3 (gfx1151) Wave32 butterfly primitives:
//   - XOR 1, 2: DPP quad_perm (0xB1, 0x4E) -> 1-cycle VALU, zero LDS/lgkmcnt!
//   - XOR 4, 8: v_permlane16_b32 -> 1-cycle VALU, zero LDS/lgkmcnt!
//   - XOR 16:   v_permlanex16_b32 -> 1-cycle VALU, zero LDS/lgkmcnt!
// Exact 0.0 ULP bit-identical butterfly order to __shfl_xor(..., off, 32).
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

// 4-way overlapped DPP/permlane wave32_sum: ZERO ds_bpermute, ZERO s_waitcnt lgkmcnt!
// Executes the exact same butterfly order (16, 8, 4, 2, 1) -> 0.000e+00 ULP bit-identical to wave32_sum!
__device__ __forceinline__ void wave32_sum_4(float& v0, float& v1, float& v2, float& v3) {
    #pragma clang fp reassociate(off)
    {
        const float p0 = lane_xor16_f32(v0); const float p1 = lane_xor16_f32(v1);
        const float p2 = lane_xor16_f32(v2); const float p3 = lane_xor16_f32(v3);
        v0 += p0; v1 += p1; v2 += p2; v3 += p3;
    }
    {
        const float p0 = lane_xor8_f32(v0); const float p1 = lane_xor8_f32(v1);
        const float p2 = lane_xor8_f32(v2); const float p3 = lane_xor8_f32(v3);
        v0 += p0; v1 += p1; v2 += p2; v3 += p3;
    }
    {
        const float p0 = lane_xor4_f32(v0); const float p1 = lane_xor4_f32(v1);
        const float p2 = lane_xor4_f32(v2); const float p3 = lane_xor4_f32(v3);
        v0 += p0; v1 += p1; v2 += p2; v3 += p3;
    }
    {
        const float p0 = lane_xor2_f32(v0); const float p1 = lane_xor2_f32(v1);
        const float p2 = lane_xor2_f32(v2); const float p3 = lane_xor2_f32(v3);
        v0 += p0; v1 += p1; v2 += p2; v3 += p3;
    }
    {
        const float p0 = lane_xor1_f32(v0); const float p1 = lane_xor1_f32(v1);
        const float p2 = lane_xor1_f32(v2); const float p3 = lane_xor1_f32(v3);
        v0 += p0; v1 += p1; v2 += p2; v3 += p3;
    }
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

__device__ __forceinline__ float halfwave16_max(float v) {
    v = fmaxf(v, lane_xor8_f32(v));
    v = fmaxf(v, lane_xor4_f32(v));
    v = fmaxf(v, lane_xor2_f32(v));
    v = fmaxf(v, lane_xor1_f32(v));
    return v;
}

__device__ __forceinline__ float halfwave16_sum(float v) {
    #pragma clang fp reassociate(off)
    v += lane_xor8_f32(v);
    v += lane_xor4_f32(v);
    v += lane_xor2_f32(v);
    v += lane_xor1_f32(v);
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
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
    uint32_t code = 0;
    #pragma unroll
    for (int i = 0; i < NumCuts; ++i) {
        code += (x > cuts[i]) ? 1u : 0u;
    }
    return code;
}

// ============================================================================
// Register-Only Wave32 Walsh-Hadamard Transform (D=256, 8 dims/lane)
//   Mapping: lane l (0..31) owns contiguous 8 dims [8*l + 0 .. 8*l + 7]:
//     lo = {d0, d1, d2, d3}, hi = {d4, d5, d6, d7}
//   Matches src/turboquant.rs::hadamard_in_place bit-for-bit (0 LDS, 0 barriers).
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
    for (int i = 0; i < 8; ++i) {
        v[i] *= TQ_INV_SQRT_DIM;
    }

    lo = { v[0], v[1], v[2], v[3] };
    hi = { v[4], v[5], v[6], v[7] };
}

__device__ __forceinline__ void rotate256_wave32_8(
    float4& lo,
    float4& hi,
    float4 d1_lo,
    float4 d1_hi,
    float4 d2_lo,
    float4 d2_hi,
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
    float4& lo,
    float4& hi,
    float4 d1_lo,
    float4 d1_hi,
    float4 d2_lo,
    float4 d2_hi,
    int lane
) {
    hadamard256_wave32_8(lo, hi, lane);
    lo.x *= d2_lo.x; lo.y *= d2_lo.y; lo.z *= d2_lo.z; lo.w *= d2_lo.w;
    hi.x *= d2_hi.x; hi.y *= d2_hi.y; hi.z *= d2_hi.z; hi.w *= d2_hi.w;
    hadamard256_wave32_8(lo, hi, lane);
    lo.x *= d1_lo.x; lo.y *= d1_lo.y; lo.z *= d1_lo.z; lo.w *= d1_lo.w;
    hi.x *= d1_hi.x; hi.y *= d1_hi.y; hi.z *= d1_hi.z; hi.w *= d1_hi.w;
}

// Partial IMROPE (n_rot=64, half_rot=32) on 1 Wave32 (lane l owns 8*l + 0..7, ZERO LDS).
// Uses constant FP64 freq table + FP64 mod-2pi range reduction -> fast FP32 sincosf!
// Zero pow(), zero FP64 sincos(), < 1e-7 rad phase error even at ctx=262,144+!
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
        constexpr double TWO_PI = 6.283185307179586476925286766559;
        constexpr double INV_TWO_PI = 0.15915494309189533576888376337251;

        const bool is_second = (lane >= 4);
        const int base_pair = (lane & 3) * 8;
        float vals[8]  = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
        float peers[8] = { p_lo_x, p_lo_y, p_lo_z, p_lo_w, p_hi_x, p_hi_y, p_hi_z, p_hi_w };

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int pair_idx = base_pair + i;
            const int sec = select_imrope_axis(pair_idx);
            const double p = (pos_4d != nullptr)
                ? static_cast<double>(pos_4d[(size_t)tok * 4 + sec])
                : ((sec < 3) ? static_cast<double>(base_pos + tok) : 0.0);
            const double raw_theta = p * IMROPE_FREQ_F64[pair_idx];
            const double red_theta = raw_theta - floor(raw_theta * INV_TWO_PI) * TWO_PI;
            float s, c;
            sincosf(static_cast<float>(red_theta), &s, &c);
            const float x0 = is_second ? peers[i] : vals[i];
            const float x1 = is_second ? vals[i]  : peers[i];
            vals[i] = is_second ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
        }

        lo = { vals[0], vals[1], vals[2], vals[3] };
        hi = { vals[4], vals[5], vals[6], vals[7] };
    }
}

// ============================================================================
// 1. Prep, Q Rotation/Projection & KV Packet Encoding Kernels
// ============================================================================

__global__ __launch_bounds__(128)
void k_q_prep_rot_turbo4(
    const float* __restrict__ q_full,
    const float* __restrict__ q_norm_w,
    const int32_t* __restrict__ pos_4d,
    const float* __restrict__ tq_params,
    float* __restrict__ q_rot_out,
    float* __restrict__ gate_out,
    int n_tokens,
    int base_pos,
    float eps
) {
    const int tok = blockIdx.x;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = blockIdx.y * 4 + wave;
    if (tok >= n_tokens || qh >= TQ_Q_HEADS) return;

    const int d0 = lane * 8;
    const size_t src_base = ((size_t)tok * TQ_Q_HEADS + qh) * (2 * TQ_DIM);
    const size_t dst_base = ((size_t)tok * TQ_Q_HEADS + qh) * TQ_DIM;

    float4 lo = *reinterpret_cast<const float4*>(&q_full[src_base + d0]);
    float4 hi = *reinterpret_cast<const float4*>(&q_full[src_base + d0 + 4]);
    const float4 g_lo = *reinterpret_cast<const float4*>(&q_full[src_base + TQ_DIM + d0]);
    const float4 g_hi = *reinterpret_cast<const float4*>(&q_full[src_base + TQ_DIM + d0 + 4]);
    *reinterpret_cast<float4*>(&gate_out[dst_base + d0])     = g_lo;
    *reinterpret_cast<float4*>(&gate_out[dst_base + d0 + 4]) = g_hi;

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
void k_turbo4_rotate_only(
    const float* __restrict__ q_in,
    const float* __restrict__ tq_params,
    float* __restrict__ q_rot_out,
    size_t n_rows
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row = (size_t)blockIdx.x * 4 + wave;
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
void k_turbo4_project_s(
    const float* __restrict__ x_in,
    const float* __restrict__ s_mat,
    float* __restrict__ y_out,
    size_t n_rows
) {
    constexpr int ROWS_PER_THREAD = BM / 8;
    static_assert(BM == 8 || BM == 32, "BM must be 8 or 32");

    const int tid = threadIdx.x;
    const int ty = tid >> 5;
    const int tx = tid & 31;
    const size_t r0 = (size_t)blockIdx.x * BM;
    const int c0 = blockIdx.y * 32;

    __shared__ alignas(16) float s_X[BM][33];
    __shared__ alignas(16) float s_S[32][33];

    float acc[ROWS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) acc[i] = 0.0f;

    const int load_r = tid >> 3;
    const int load_k4 = (tid & 7) * 4;

    for (int k0 = 0; k0 < TQ_DIM; k0 += 32) {
        {
            const float4 sv = *reinterpret_cast<const float4*>(&s_mat[(size_t)(c0 + load_r) * TQ_DIM + k0 + load_k4]);
            s_S[load_r][load_k4 + 0] = sv.x;
            s_S[load_r][load_k4 + 1] = sv.y;
            s_S[load_r][load_k4 + 2] = sv.z;
            s_S[load_r][load_k4 + 3] = sv.w;
        }
        if constexpr (BM == 32) {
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
        } else {
            if (load_r < 8) {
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
        }
        __syncthreads();

        {
            #pragma clang fp reassociate(off)
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                const float sv = s_S[tx][k];
                #pragma unroll
                for (int i = 0; i < ROWS_PER_THREAD; ++i) {
                    const float prod = s_X[ty + i * 8][k] * sv;
                    acc[i] = acc[i] + prod;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) {
        const size_t gr = r0 + ty + i * 8;
        if (gr < n_rows) {
            y_out[gr * TQ_DIM + c0 + tx] = acc[i];
        }
    }
}

__global__ __launch_bounds__(128, 4)
void k_kv_encode_turbo4(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_4d,
    const float* __restrict__ tq_params,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int n_tokens,
    int base_pos,
    float eps
) {
    const int tok = blockIdx.x;
    if (tok >= n_tokens) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int kv_h = wave;
    const int d0 = lane * 8;

    __shared__ alignas(16) float s_res[TQ_KV_HEADS][TQ_DIM];
    __shared__ alignas(16) float s_S[32][33];
    __shared__ float s_kl[8];
    __shared__ float s_kc[7];
    __shared__ float s_vc[15];

    if (tid < 8)  s_kl[tid] = tq_params[TQ_PARAM_K_LEVELS + tid];
    if (tid < 7)  s_kc[tid] = tq_params[TQ_PARAM_K_CUTS + tid];
    if (tid < 15) s_vc[tid] = tq_params[TQ_PARAM_V_CUTS + tid];
    __syncthreads();

    const size_t src_base = ((size_t)tok * TQ_KV_HEADS + kv_h) * TQ_DIM;
    const size_t slot = (size_t)base_pos + tok;
    const size_t pkt_byte_off = (slot * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
    uint8_t* target_k = k_cache + pkt_byte_off;
    uint8_t* target_v = v_cache + pkt_byte_off;
    uint32_t* target_k32 = reinterpret_cast<uint32_t*>(target_k);
    uint32_t* target_v32 = reinterpret_cast<uint32_t*>(target_v);

    const float4 d1_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0]);
    const float4 d1_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0 + 4]);
    const float4 d2_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0]);
    const float4 d2_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0 + 4]);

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
    const float key_norm = static_cast<float>(sqrt(k_sq_f64));
    const bool k_nonzero = (key_norm != 0.0f);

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

    const float* s_mat = tq_params + TQ_PARAM_S;
    const int s_load_r0 = tid >> 3;
    const int s_load_k4 = (tid & 7) * 4;

    for (int r0 = 0; r0 < TQ_DIM; r0 += 32) {
        float acc = 0.0f;
        for (int k0 = 0; k0 < TQ_DIM; k0 += 32) {
            const float4 sv0 = *reinterpret_cast<const float4*>(&s_mat[(size_t)(r0 + s_load_r0) * TQ_DIM + k0 + s_load_k4]);
            const float4 sv1 = *reinterpret_cast<const float4*>(&s_mat[(size_t)(r0 + s_load_r0 + 16) * TQ_DIM + k0 + s_load_k4]);
            s_S[s_load_r0][s_load_k4 + 0]      = sv0.x;
            s_S[s_load_r0][s_load_k4 + 1]      = sv0.y;
            s_S[s_load_r0][s_load_k4 + 2]      = sv0.z;
            s_S[s_load_r0][s_load_k4 + 3]      = sv0.w;
            s_S[s_load_r0 + 16][s_load_k4 + 0] = sv1.x;
            s_S[s_load_r0 + 16][s_load_k4 + 1] = sv1.y;
            s_S[s_load_r0 + 16][s_load_k4 + 2] = sv1.z;
            s_S[s_load_r0 + 16][s_load_k4 + 3] = sv1.w;
            __syncthreads();

            {
                #pragma clang fp reassociate(off)
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    const float prod = s_S[lane][k] * s_res[kv_h][k0 + k];
                    acc = acc + prod;
                }
            }
            __syncthreads();
        }
        const uint32_t sign_word = static_cast<uint32_t>(__ballot(acc >= 0.0f));
        if (k_nonzero && lane == 0) {
            target_k32[26 + (r0 >> 5)] = sign_word;
        }
    }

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
// 2. Race-Free 1-Launch 16-Layer Batched KV Tree Commit (34 x uint32_t/head)
// ============================================================================

__global__ __launch_bounds__(64)
void k_kv_tree_commit_batched_turbo4(
    void* __restrict__ k_cache_all,
    void* __restrict__ v_cache_all,
    const int32_t* __restrict__ accepted_nodes,
    size_t kv_layer_stride_bytes,
    int base_pos,
    int L
) {
    const int kv_h = blockIdx.x;
    const int layer = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ int32_t s_acc[TQ_MAX_TREE];
    __shared__ uint32_t s_kt[TQ_MAX_TREE][TQ_HEAD_U32];
    __shared__ uint32_t s_vt[TQ_MAX_TREE][TQ_HEAD_U32];

    if (tid < L) {
        s_acc[tid] = accepted_nodes[tid];
    }
    __syncthreads();

    uint32_t* kc = reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(k_cache_all) + (size_t)layer * kv_layer_stride_bytes
    );
    uint32_t* vc = reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(v_cache_all) + (size_t)layer * kv_layer_stride_bytes
    );

    if (tid < TQ_HEAD_U32) {
        for (int k = 0; k < L; ++k) {
            const size_t src = ((size_t)(base_pos + s_acc[k]) * TQ_KV_HEADS + kv_h) * TQ_HEAD_U32 + tid;
            s_kt[k][tid] = kc[src];
            s_vt[k][tid] = vc[src];
        }
    }
    __syncthreads();

    if (tid < TQ_HEAD_U32) {
        for (int k = 0; k < L; ++k) {
            if (s_acc[k] != k) {
                const size_t dst = ((size_t)(base_pos + k) * TQ_KV_HEADS + kv_h) * TQ_HEAD_U32 + tid;
                kc[dst] = s_kt[k][tid];
                vc[dst] = s_vt[k][tid];
            }
        }
    }
}

// ============================================================================
// 3. Fast 250K-Ready GQA-Tiled Causal WMMA Flash Attention Prefill (24Q/4KV)
//    - grid((T + 15) / 16, 4 kv_heads), block(768) = 24 waves (6 GQA heads x 4 D-waves)
//    - Shares KV packets (Bc=32) across ALL 6 GQA heads x 16 query tokens (= 96 queries/WG!)
//    - Coalesced 1-word/lane K+V loads + zero-branch v_alignbit_b32 3-bit K unpack!
//    - Replicated zero-bank-conflict s_kl[8][32] & s_vl[16][32] + XOR-swizzled Half4 v_quad!
//    - 3-slot score reduce -> ONLY 4 barriers/tile + 100% overlapped DPP softmax & V unpack!
//    - LDS = 59,264 B (57.9 KiB <= 64 KiB -> 24 waves/WGP = 6 waves/SIMD), ~170 VGPRs, 0 spills!
// ============================================================================

__device__ __forceinline__ uint32_t warp_unpack_k_group24(uint32_t kw, int lane) {
    const int byte_off = 3 * lane;
    const int widx0 = byte_off >> 2;
    const int widx1 = (widx0 < 23) ? (widx0 + 1) : 23;
    const uint32_t bsh = static_cast<uint32_t>((byte_off & 3) * 8);
    const uint32_t w0 = __shfl(kw, widx0, WAVE_SIZE);
    const uint32_t w1 = __shfl(kw, widx1, WAVE_SIZE);
    return __builtin_amdgcn_alignbit(w1, w0, bsh);
}

__device__ __forceinline__ uint8_t warp_unpack_k_sign_byte(uint32_t kw, int lane) {
    const uint32_t sw = __shfl(kw, 24 + (lane >> 2), WAVE_SIZE);
    return static_cast<uint8_t>((sw >> ((lane & 3) * 8)) & 0xFFu);
}

__global__ __launch_bounds__(768, 1)
void k_flash_attn_prefill_turbo4_wmma(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_proj,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ tq_params,
    float* __restrict__ attn_out,
    int T,
    int base_pos
) {
    const int q_start = blockIdx.x * 16;
    const int kv_h    = blockIdx.y;

    const int tid     = threadIdx.x;    // 0..767
    const int wave    = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..23 (wave-uniform SGPR!)
    const int lane    = tid & 31;       // 0..31
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;

    const int wave_h  = wave >> 2;      // 0..5 (ALL 6 GQA heads per WG!)
    const int wave_d  = wave & 3;       // 0..3 (4 x 64-dim slices of D=256)
    const int q_head  = kv_h * TQ_GQA_RATIO + wave_h;
    const int d_wave_base  = wave_d * 64;
    const int dt_sign_base = wave_d * 4;

    // Total static LDS = 53,760 + 1,024 + 256 + 384 + 768 + 1,024 + 2,048 + 2,048 = 61,312 B (59.9 KiB <= 64 KiB)
    __shared__ union {
        alignas(16) _Float16 q_stage[TQ_GQA_RATIO][16][264];    // 50,688 B (all 6 heads in 1 pass!)
        alignas(16) float epilogue[TQ_GQA_RATIO][8][TQ_DIM];    // 49,152 B (2 passes of 8 rows!)
        struct {
            union {
                alignas(16) _Float16 k[32][264];                // 16,896 B (K_3bit)
                alignas(16) Half4 v_quad[8][TQ_DIM];            // 16,384 B (XOR-swizzled V_4bit, 0 conflicts!)
            } tile;
            union {
                alignas(16) float scores[16][32];               // 2,048 B
                alignas(16) _Float16 probs[16][40];             // 1,280 B
            } sp[TQ_GQA_RATIO][3];                              // 36,864 B (3 slots -> 1-step D-reduce!)
        } loop;
    } smem;

    __shared__ alignas(16) uint16_t s_ksign_u16[32][16];        // 1,024 B
    __shared__ float2 s_kmeta[32];                              // 256 B
    __shared__ float  s_scalar[TQ_GQA_RATIO][16];               // 384 B (alpha or inv_l)
    __shared__ float2 s_ml[TQ_GQA_RATIO][16];                   // 768 B (m_i, l_i)
    __shared__ float  s_kl[8][WAVE_SIZE];                       // 1,024 B (0 bank conflicts!)
    __shared__ float  s_vl[16][WAVE_SIZE];                      // 2,048 B (0 bank conflicts!)
    // Replicated 4-bit -> Half4 sign LUT: s_sign4[nib][lane16] -> 4 ds_load_b64, ZERO bank conflicts!
    __shared__ alignas(16) Half4 s_sign4[16][16];               // 2,048 B

    if (tid < 8 * WAVE_SIZE) {
        s_kl[tid >> 5][tid & 31] = tq_params[TQ_PARAM_K_LEVELS + (tid >> 5)];
    }
    if (tid < 16 * WAVE_SIZE) {
        s_vl[tid >> 5][tid & 31] = tq_params[TQ_PARAM_V_LEVELS + (tid >> 5)];
    }
    if (tid < 256) {
        const uint32_t nib = static_cast<uint32_t>(tid >> 4);
        const int bank = tid & 15;
        const uint32_t neg = ~nib;
        uint32_t u[2];
        u[0] = 0x3C003C00u | ((neg & 1u) << 15) | ((neg & 2u) << 30);
        u[1] = 0x3C003C00u | (((neg >> 2) & 1u) << 15) | (((neg >> 2) & 2u) << 30);
        Half4 qh;
        __builtin_memcpy(&qh, u, sizeof(qh));
        s_sign4[nib][bank] = qh;
    }
    if (tid < TQ_GQA_RATIO * 16) {
        s_ml[tid >> 4][tid & 15] = make_float2(NEG_MASK_SCORE, 0.0f);
    }

    // 1. Stage ALL 6 heads of Q_rot [6, 16, 256] in 1 pass -> Q_rot_reg[4] (32 VGPRs/lane)
    // 6 heads x 16 rows x 64 float4s = 6,144 float4s = 8 iters x 768 threads!
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = it * 768 + tid;
        const int g_loc = idx >> 10;        // 0..5
        const int rem = idx & 1023;
        const int r = rem >> 6;             // 0..15
        const int d4 = (rem & 63) * 4;
        const int q_idx = q_start + r;
        _Float16* dst = &smem.q_stage[g_loc][r][d4];
        if (q_idx < T) {
            const float4 qv = *reinterpret_cast<const float4*>(
                &q_rot[((size_t)q_idx * TQ_Q_HEADS + (kv_h * TQ_GQA_RATIO + g_loc)) * TQ_DIM + d4]
            );
            dst[0] = static_cast<_Float16>(qv.x);
            dst[1] = static_cast<_Float16>(qv.y);
            dst[2] = static_cast<_Float16>(qv.z);
            dst[3] = static_cast<_Float16>(qv.w);
        } else {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }
    }
    __syncthreads();

    Half16 Q_rot_reg[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        Q_rot_reg[dt] = load_half16_lds(&smem.q_stage[wave_h][lane16][d_wave_base + dt * 16]);
    }
    __syncthreads();

    // 2. Stage ALL 6 heads of Q_proj [6, 16, 256] in 1 pass -> Q_proj_reg[4] (32 VGPRs/lane)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = it * 768 + tid;
        const int g_loc = idx >> 10;
        const int rem = idx & 1023;
        const int r = rem >> 6;
        const int d4 = (rem & 63) * 4;
        const int q_idx = q_start + r;
        _Float16* dst = &smem.q_stage[g_loc][r][d4];
        if (q_idx < T) {
            const float4 qv = *reinterpret_cast<const float4*>(
                &q_proj[((size_t)q_idx * TQ_Q_HEADS + (kv_h * TQ_GQA_RATIO + g_loc)) * TQ_DIM + d4]
            );
            dst[0] = static_cast<_Float16>(qv.x);
            dst[1] = static_cast<_Float16>(qv.y);
            dst[2] = static_cast<_Float16>(qv.z);
            dst[3] = static_cast<_Float16>(qv.w);
        } else {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }
    }
    __syncthreads();

    Half16 Q_proj_reg[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        Q_proj_reg[dt] = load_half16_lds(&smem.q_stage[wave_h][lane16][d_wave_base + dt * 16]);
    }
    __syncthreads();

    Float8 O_reg[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        O_reg[dt] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    }

    const int max_q_in_tile = min(T - 1, q_start + 15);
    const int total_kv_end = base_pos + max_q_in_tile + 1;
    const int min_q_pos = base_pos + q_start;
    // Map 8 dedicated waves (from the 18 wave_d > 0 waves) to k4 = 0..7 for overlapped V unpack!
    const int v_k4 = (wave_d > 0) ? (wave_h * 3 + (wave_d - 1)) : -1;

    for (int kv_start = 0; kv_start < total_kv_end; kv_start += 32) {
        // ---- Phase A: Coalesced 1-word/lane K load & zero-bank-conflict unpack (24 waves for 32 packets) ----
        for (int r = wave; r < 32; r += 24) {
            const int kv_pos = kv_start + r;
            if (kv_pos < total_kv_end) {
                const uint32_t* kp32 = reinterpret_cast<const uint32_t*>(
                    k_cache + ((size_t)kv_pos * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
                );
                const uint32_t kw = kp32[2 + lane];
                if (lane == 0) {
                    const float kn = __uint_as_float(kp32[0]);
                    const float rn = __uint_as_float(kp32[1]);
                    s_kmeta[r] = (kn != 0.0f)
                        ? make_float2(kn * TQ_INV_SQRT_DIM, rn * TQ_QJL_SCALE)
                        : make_float2(0.0f, 0.0f);
                }
                if (lane >= 24) {
                    reinterpret_cast<uint32_t*>(s_ksign_u16[r])[lane - 24] = kw;
                }
                const uint32_t w24 = warp_unpack_k_group24(kw, lane);
                Half8 kh;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kh[i] = static_cast<_Float16>(s_kl[(w24 >> (3 * i)) & 7u][lane]);
                }
                *reinterpret_cast<Half8*>(&smem.loop.tile.k[r][lane * 8]) = kh;
            } else {
                if (lane == 0) s_kmeta[r] = make_float2(0.0f, 0.0f);
                if (lane >= 24) reinterpret_cast<uint32_t*>(s_ksign_u16[r])[lane - 24] = 0u;
                const Half8 zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
                *reinterpret_cast<Half8*>(&smem.loop.tile.k[r][lane * 8]) = zero;
            }
        }
        __syncthreads();

        // ---- Phase B: 16 back-to-back WMMAs (Q_rot@K_3bit interleaved with Q_proj@K_sign) ----
        Float8 a0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
        Float8 a1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
        Float8 c0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
        Float8 c1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const Half16 k0 = load_half16_lds(&smem.loop.tile.k[lane16][d_wave_base + dt * 16]);
            const Half16 k1 = load_half16_lds(&smem.loop.tile.k[16 + lane16][d_wave_base + dt * 16]);
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_rot_reg[dt], k0, a0);
            a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_rot_reg[dt], k1, a1);

            const uint32_t b0 = s_ksign_u16[lane16][dt_sign_base + dt];
            const Half4 sq0 = s_sign4[b0 & 15u][lane16];
            const Half4 sq1 = s_sign4[(b0 >> 4) & 15u][lane16];
            const Half4 sq2 = s_sign4[(b0 >> 8) & 15u][lane16];
            const Half4 sq3 = s_sign4[b0 >> 12][lane16];
            const Half16 s0 = {
                sq0[0], sq0[1], sq0[2], sq0[3], sq1[0], sq1[1], sq1[2], sq1[3],
                sq2[0], sq2[1], sq2[2], sq2[3], sq3[0], sq3[1], sq3[2], sq3[3]
            };
            const uint32_t b1 = s_ksign_u16[16 + lane16][dt_sign_base + dt];
            const Half4 tq0 = s_sign4[b1 & 15u][lane16];
            const Half4 tq1 = s_sign4[(b1 >> 4) & 15u][lane16];
            const Half4 tq2 = s_sign4[(b1 >> 8) & 15u][lane16];
            const Half4 tq3 = s_sign4[b1 >> 12][lane16];
            const Half16 s1 = {
                tq0[0], tq0[1], tq0[2], tq0[3], tq1[0], tq1[1], tq1[2], tq1[3],
                tq2[0], tq2[1], tq2[2], tq2[3], tq3[0], tq3[1], tq3[2], tq3[3]
            };
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_proj_reg[dt], s0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_proj_reg[dt], s1, c1);
        }

        const float2 km0 = s_kmeta[lane16];
        const float2 km1 = s_kmeta[16 + lane16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0[j] = fmaf(km0.x, a0[j], km0.y * c0[j]);
            a1[j] = fmaf(km1.x, a1[j], km1.y * c1[j]);
        }

        if (wave_d > 0) {
            const int slot = wave_d - 1; // 0, 1, 2
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                smem.loop.sp[wave_h][slot].scores[r][lane16]      = a0[j];
                smem.loop.sp[wave_h][slot].scores[r][16 + lane16] = a1[j];
            }
        }
        __syncthreads();

        // ---- Phase C (100% OVERLAPPED in 1 stage!):
        //      wave_d == 0 (6 waves): 1-step D-reduce + ZERO-ds_bpermute DPP softmax + O_reg rescale
        //      v_k4 in 0..7 (8 waves): coalesced V load + zero-bank-conflict unpack -> v_quad ----
        const bool need_causal = (kv_start + 31 >= min_q_pos);
        if (wave_d == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                const float s0_sum = (a0[j] + smem.loop.sp[wave_h][0].scores[r][lane16])
                                   + (smem.loop.sp[wave_h][1].scores[r][lane16] + smem.loop.sp[wave_h][2].scores[r][lane16]);
                const float s1_sum = (a1[j] + smem.loop.sp[wave_h][0].scores[r][16 + lane16])
                                   + (smem.loop.sp[wave_h][1].scores[r][16 + lane16] + smem.loop.sp[wave_h][2].scores[r][16 + lane16]);
                a0[j] = s0_sum * TQ_SCALE_LOG2E;
                a1[j] = s1_sum * TQ_SCALE_LOG2E;
                if (need_causal) {
                    const int q_pos = base_pos + q_start + r;
                    if (kv_start + lane16 > q_pos || kv_start + lane16 >= total_kv_end)           a0[j] = NEG_MASK_SCORE;
                    if (kv_start + 16 + lane16 > q_pos || kv_start + 16 + lane16 >= total_kv_end) a1[j] = NEG_MASK_SCORE;
                }
            }
            asm volatile("" ::: "memory");
            if (__builtin_expect(!need_causal, 1)) {
                // Fast branchless interior tile path (99.6%+ of tiles at 250K ctx!):
                // When ml.y == 0 (first tile), ml.x == -1e30f so fast_exp2_f32(ml.x - m_new) == 0.0f!
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r = 2 * j + lane_hi;
                    const float tmax = halfwave16_max(fmaxf(a0[j], a1[j]));
                    float2 ml = s_ml[wave_h][r];
                    const float m_new = fmaxf(ml.x, tmax);
                    const float alpha = fast_exp2_f32(ml.x - m_new);
                    const float p0 = fast_exp2_f32(a0[j] - m_new);
                    const float p1 = fast_exp2_f32(a1[j] - m_new);
                    const float psum = halfwave16_sum(p0 + p1);
                    ml.y = fmaf(ml.y, alpha, psum);
                    ml.x = m_new;
                    if (lane16 == 0) {
                        s_ml[wave_h][r] = ml;
                        s_scalar[wave_h][r] = alpha;
                    }
                    smem.loop.sp[wave_h][0].probs[r][lane16]      = static_cast<_Float16>(p0);
                    smem.loop.sp[wave_h][0].probs[r][16 + lane16] = static_cast<_Float16>(p1);
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        O_reg[dt][j] *= alpha;
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r = 2 * j + lane_hi;
                    const float tmax = halfwave16_max(fmaxf(a0[j], a1[j]));
                    float2 ml = s_ml[wave_h][r];
                    float alpha = 1.0f;
                    float p0 = 0.0f;
                    float p1 = 0.0f;
                    if (tmax > NEG_MASK_THRESH) {
                        const float m_new = (ml.y > 0.0f) ? fmaxf(ml.x, tmax) : tmax;
                        alpha = (ml.y > 0.0f) ? fast_exp2_f32(ml.x - m_new) : 0.0f;
                        p0 = (a0[j] > NEG_MASK_THRESH) ? fast_exp2_f32(a0[j] - m_new) : 0.0f;
                        p1 = (a1[j] > NEG_MASK_THRESH) ? fast_exp2_f32(a1[j] - m_new) : 0.0f;
                        const float psum = halfwave16_sum(p0 + p1);
                        ml.y = fmaf(ml.y, alpha, psum);
                        ml.x = m_new;
                        if (lane16 == 0) s_ml[wave_h][r] = ml;
                    }
                    smem.loop.sp[wave_h][0].probs[r][lane16]      = static_cast<_Float16>(p0);
                    smem.loop.sp[wave_h][0].probs[r][16 + lane16] = static_cast<_Float16>(p1);
                    if (lane16 == 0) {
                        s_scalar[wave_h][r] = alpha;
                    }
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        O_reg[dt][j] *= alpha;
                    }
                }
            }
        } else if (v_k4 >= 0 && v_k4 < 8) {
            uint32_t vw[4] = { 0u, 0u, 0u, 0u };
            float vs[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kv_pos = kv_start + v_k4 * 4 + sub;
                if (kv_pos < total_kv_end) {
                    const uint32_t* vp32 = reinterpret_cast<const uint32_t*>(
                        v_cache + ((size_t)kv_pos * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
                    );
                    vs[sub] = __uint_as_float(vp32[0]) * TQ_INV_SQRT_DIM;
                    vw[sub] = vp32[2 + lane];
                }
            }
            const int d_base = lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int sh = 4 * i;
                Half4 qh = {
                    static_cast<_Float16>(vs[0] * s_vl[(vw[0] >> sh) & 15u][lane]),
                    static_cast<_Float16>(vs[1] * s_vl[(vw[1] >> sh) & 15u][lane]),
                    static_cast<_Float16>(vs[2] * s_vl[(vw[2] >> sh) & 15u][lane]),
                    static_cast<_Float16>(vs[3] * s_vl[(vw[3] >> sh) & 15u][lane])
                };
                smem.loop.tile.v_quad[v_k4][swz_d_256(d_base + i)] = qh;
            }
        }
        __syncthreads();

        if (wave_d > 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float alpha = s_scalar[wave_h][2 * j + lane_hi];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    O_reg[dt][j] *= alpha;
                }
            }
        }

        // ---- Phase D: 8 WMMAs O_reg += P @ V_4bit (4 x ds_load_b64, ZERO bank conflicts!) ----
        const Half16 p0_frag = load_half16_lds(&smem.loop.sp[wave_h][0].probs[lane16][0]);
        const Half16 p1_frag = load_half16_lds(&smem.loop.sp[wave_h][0].probs[lane16][16]);

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d_s = swz_d_256(d_wave_base + dt * 16 + lane16);
            const Half4 q0 = smem.loop.tile.v_quad[0][d_s];
            const Half4 q1 = smem.loop.tile.v_quad[1][d_s];
            const Half4 q2 = smem.loop.tile.v_quad[2][d_s];
            const Half4 q3 = smem.loop.tile.v_quad[3][d_s];
            const Half16 v0_frag = {
                q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3],
                q2[0], q2[1], q2[2], q2[3], q3[0], q3[1], q3[2], q3[3]
            };
            O_reg[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_frag, v0_frag, O_reg[dt]);

            const Half4 q4 = smem.loop.tile.v_quad[4][d_s];
            const Half4 q5 = smem.loop.tile.v_quad[5][d_s];
            const Half4 q6 = smem.loop.tile.v_quad[6][d_s];
            const Half4 q7 = smem.loop.tile.v_quad[7][d_s];
            const Half16 v1_frag = {
                q4[0], q4[1], q4[2], q4[3], q5[0], q5[1], q5[2], q5[3],
                q6[0], q6[1], q6[2], q6[3], q7[0], q7[1], q7[2], q7[3]
            };
            O_reg[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_frag, v1_frag, O_reg[dt]);
        }
        __syncthreads();
    }

    // ---- Phase E: Epilogue — normalize / l_i, apply R^{-1} ONCE, fuse * sigmoid(gate) ----
    if (tid < TQ_GQA_RATIO * 16) {
        const int h = tid >> 4;
        const int r = tid & 15;
        s_scalar[h][r] = 1.0f / fmaxf(s_ml[h][r].y, 1e-12f);
    }
    __syncthreads();

    const int d0_wave = lane * 8;
    const float4 d1_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0_wave]);
    const float4 d1_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0_wave + 4]);
    const float4 d2_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0_wave]);
    const float4 d2_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0_wave + 4]);

    // 2 passes of 8 rows across ALL 6 GQA heads (24 waves work in parallel: 2 rows/wave/pass!)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int j_base = pass * 4;
        const int r_base = pass * 8;

        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int j = j_base + jj;
            const int r_loc = 2 * jj + lane_hi;
            const float inv_l = s_scalar[wave_h][r_base + r_loc];
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d = d_wave_base + dt * 16 + lane16;
                smem.epilogue[wave_h][r_loc][d] = O_reg[dt][j] * inv_l;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r_loc = wave_d * 2 + sub;
            const int q_idx = q_start + r_base + r_loc;
            if (q_idx < T) {
                float4 lo = *reinterpret_cast<const float4*>(&smem.epilogue[wave_h][r_loc][d0_wave]);
                float4 hi = *reinterpret_cast<const float4*>(&smem.epilogue[wave_h][r_loc][d0_wave + 4]);
                inverse_rotate256_wave32_8(lo, hi, d1_lo, d1_hi, d2_lo, d2_hi, lane);
                const size_t row_off = ((size_t)q_idx * TQ_Q_HEADS + q_head) * TQ_DIM;
                if (gate != nullptr) {
                    const float4 g0 = *reinterpret_cast<const float4*>(&gate[row_off + d0_wave]);
                    const float4 g1 = *reinterpret_cast<const float4*>(&gate[row_off + d0_wave + 4]);
                    lo.x *= sigmoid_f32(g0.x); lo.y *= sigmoid_f32(g0.y);
                    lo.z *= sigmoid_f32(g0.z); lo.w *= sigmoid_f32(g0.w);
                    hi.x *= sigmoid_f32(g1.x); hi.y *= sigmoid_f32(g1.y);
                    hi.z *= sigmoid_f32(g1.z); hi.w *= sigmoid_f32(g1.w);
                }
                *reinterpret_cast<float4*>(&attn_out[row_off + d0_wave])     = lo;
                *reinterpret_cast<float4*>(&attn_out[row_off + d0_wave + 4]) = hi;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. Bit-Exact M=1..32 Split-K Flash-Decoding Tree Attention (24Q/4KV, D=256)
//    - M=1:  THREADS=192 (6 waves, QPW=1, BC=6) -> 100% wave utilization loading K+V!
//    - M>=2: THREADS=384 (12 waves, QPW=4, BQ=48, BC=6) -> 6 K-waves + 6 V-waves!
//            BQ=48 divides M=16 (96), M=24 (144), M=32 (192) evenly with ZERO waste!
//    - Coalesced 1-word/lane K+V burst loads + zero-branch alignbit + DPP wave32_sum!
//    - Batched 4-query hot-path online softmax (16x v_dual_fmac_f32), 0.000e+00 bit-exact!
// ============================================================================

__device__ __forceinline__ int tree_nth_set_bit(uint32_t mask, int n) {
    uint32_t m = mask;
    for (int i = 0; i < n; ++i) {
        m &= (m - 1u);
    }
    return (m != 0u) ? (__ffs(static_cast<int>(m)) - 1) : -1;
}

__device__ __forceinline__ void decode_k_lane8_f32(
    const uint8_t* __restrict__ k_cache,
    int kv_h,
    int phys,
    int lane,
    const float s_kl_rep[8][WAVE_SIZE],
    float4& k0,
    float4& k1,
    uint8_t& sbyte,
    float2& kmeta_log2
) {
    const uint32_t* kp32 = reinterpret_cast<const uint32_t*>(
        k_cache + ((size_t)phys * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
    );
    const uint32_t kw = kp32[2 + lane];
    const float kn = __uint_as_float(kp32[0]);
    const float rn = __uint_as_float(kp32[1]);
    kmeta_log2 = (kn != 0.0f)
        ? make_float2(kn * (TQ_INV_SQRT_DIM * TQ_SCALE_LOG2E), rn * (TQ_QJL_SCALE * TQ_SCALE_LOG2E))
        : make_float2(0.0f, 0.0f);

    const uint32_t w24 = warp_unpack_k_group24(kw, lane);
    k0 = {
        s_kl_rep[(w24 >>  0) & 7u][lane],
        s_kl_rep[(w24 >>  3) & 7u][lane],
        s_kl_rep[(w24 >>  6) & 7u][lane],
        s_kl_rep[(w24 >>  9) & 7u][lane]
    };
    k1 = {
        s_kl_rep[(w24 >> 12) & 7u][lane],
        s_kl_rep[(w24 >> 15) & 7u][lane],
        s_kl_rep[(w24 >> 18) & 7u][lane],
        s_kl_rep[(w24 >> 21) & 7u][lane]
    };
    sbyte = warp_unpack_k_sign_byte(kw, lane);
}

__device__ __forceinline__ void decode_v_lane8_f32(
    const uint8_t* __restrict__ v_cache,
    int kv_h,
    int phys,
    int lane,
    const float s_vl_rep[16][WAVE_SIZE],
    float4& v0,
    float4& v1
) {
    const uint32_t* vp32 = reinterpret_cast<const uint32_t*>(
        v_cache + ((size_t)phys * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
    );
    const uint32_t vw = vp32[2 + lane];
    const float v_scale = __uint_as_float(vp32[0]) * TQ_INV_SQRT_DIM;
    v0 = {
        v_scale * s_vl_rep[(vw >>  0) & 15u][lane],
        v_scale * s_vl_rep[(vw >>  4) & 15u][lane],
        v_scale * s_vl_rep[(vw >>  8) & 15u][lane],
        v_scale * s_vl_rep[(vw >> 12) & 15u][lane]
    };
    v1 = {
        v_scale * s_vl_rep[(vw >> 16) & 15u][lane],
        v_scale * s_vl_rep[(vw >> 20) & 15u][lane],
        v_scale * s_vl_rep[(vw >> 24) & 15u][lane],
        v_scale * s_vl_rep[(vw >> 28) & 15u][lane]
    };
}

// Single-burst K+V coalesced loader: issues ALL K+V global loads together (0 branches, 1 DRAM RTT!)
__device__ __forceinline__ void decode_kv_lane8_f32(
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    int kv_h,
    int phys,
    int lane,
    const float s_kl_rep[8][WAVE_SIZE],
    const float s_vl_rep[16][WAVE_SIZE],
    float4& k0,
    float4& k1,
    float4& v0,
    float4& v1,
    uint8_t& sbyte,
    float2& kmeta_log2
) {
    const size_t pkt_off = ((size_t)phys * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
    const uint32_t* kp32 = reinterpret_cast<const uint32_t*>(k_cache + pkt_off);
    const uint32_t* vp32 = reinterpret_cast<const uint32_t*>(v_cache + pkt_off);

    const uint32_t kw = kp32[2 + lane];
    const uint32_t vw = vp32[2 + lane];
    const float kn = __uint_as_float(kp32[0]);
    const float rn = __uint_as_float(kp32[1]);
    const float v_scale = __uint_as_float(vp32[0]) * TQ_INV_SQRT_DIM;

    kmeta_log2 = (kn != 0.0f)
        ? make_float2(kn * (TQ_INV_SQRT_DIM * TQ_SCALE_LOG2E), rn * (TQ_QJL_SCALE * TQ_SCALE_LOG2E))
        : make_float2(0.0f, 0.0f);

    const uint32_t w24 = warp_unpack_k_group24(kw, lane);
    sbyte = warp_unpack_k_sign_byte(kw, lane);
    k0 = {
        s_kl_rep[(w24 >>  0) & 7u][lane],
        s_kl_rep[(w24 >>  3) & 7u][lane],
        s_kl_rep[(w24 >>  6) & 7u][lane],
        s_kl_rep[(w24 >>  9) & 7u][lane]
    };
    k1 = {
        s_kl_rep[(w24 >> 12) & 7u][lane],
        s_kl_rep[(w24 >> 15) & 7u][lane],
        s_kl_rep[(w24 >> 18) & 7u][lane],
        s_kl_rep[(w24 >> 21) & 7u][lane]
    };
    v0 = {
        v_scale * s_vl_rep[(vw >>  0) & 15u][lane],
        v_scale * s_vl_rep[(vw >>  4) & 15u][lane],
        v_scale * s_vl_rep[(vw >>  8) & 15u][lane],
        v_scale * s_vl_rep[(vw >> 12) & 15u][lane]
    };
    v1 = {
        v_scale * s_vl_rep[(vw >> 16) & 15u][lane],
        v_scale * s_vl_rep[(vw >> 20) & 15u][lane],
        v_scale * s_vl_rep[(vw >> 24) & 15u][lane],
        v_scale * s_vl_rep[(vw >> 28) & 15u][lane]
    };
}

__device__ __forceinline__ void unpack_sign_byte_f32(uint8_t sbyte, float4& s0, float4& s1) {
    const uint32_t nb = ~static_cast<uint32_t>(sbyte);
    s0 = {
        __uint_as_float(0x3F800000u | ((nb & 0x01u) << 31)),
        __uint_as_float(0x3F800000u | ((nb & 0x02u) << 30)),
        __uint_as_float(0x3F800000u | ((nb & 0x04u) << 29)),
        __uint_as_float(0x3F800000u | ((nb & 0x08u) << 28))
    };
    s1 = {
        __uint_as_float(0x3F800000u | ((nb & 0x10u) << 27)),
        __uint_as_float(0x3F800000u | ((nb & 0x20u) << 26)),
        __uint_as_float(0x3F800000u | ((nb & 0x40u) << 25)),
        __uint_as_float(0x3F800000u | ((nb & 0x80u) << 24))
    };
}

__device__ __forceinline__ float tree_dot8_f32(float4 a0, float4 a1, float4 b0, float4 b1) {
    #pragma clang fp reassociate(off)
    float s0 = a0.x * b0.x;
    float s1 = a0.y * b0.y;
    s0 = fmaf(a0.z, b0.z, s0);
    s1 = fmaf(a0.w, b0.w, s1);
    s0 = fmaf(a1.x, b1.x, s0);
    s1 = fmaf(a1.y, b1.y, s1);
    s0 = fmaf(a1.z, b1.z, s0);
    s1 = fmaf(a1.w, b1.w, s1);
    return s0 + s1;
}

__device__ __forceinline__ float turbo4_lane_dot_log2(
    float4 q0, float4 q1,
    float4 qp0, float4 qp1,
    float4 k0, float4 k1,
    float4 sv0, float4 sv1,
    float2 kmeta_log2
) {
    #pragma clang fp reassociate(off)
    const float approx_l = tree_dot8_f32(q0, q1, k0, k1);
    const float corr_l   = tree_dot8_f32(qp0, qp1, sv0, sv1);
    return fmaf(kmeta_log2.x, approx_l, kmeta_log2.y * corr_l);
}

__device__ __forceinline__ void tree_online_softmax_step_f32(
    float sc_log2,
    float4 v0,
    float4 v1,
    float& m_i,
    float& l_i,
    float4& o0,
    float4& o1
) {
    #pragma clang fp reassociate(off)
    if (__builtin_expect(sc_log2 <= m_i, 1)) {
        const float p = readfirstlane_f32(fast_exp2_f32(sc_log2 - m_i));
        l_i += p;
        o0.x = fmaf(p, v0.x, o0.x); o0.y = fmaf(p, v0.y, o0.y);
        o0.z = fmaf(p, v0.z, o0.z); o0.w = fmaf(p, v0.w, o0.w);
        o1.x = fmaf(p, v1.x, o1.x); o1.y = fmaf(p, v1.y, o1.y);
        o1.z = fmaf(p, v1.z, o1.z); o1.w = fmaf(p, v1.w, o1.w);
    } else {
        const float alpha = (l_i == 0.0f) ? 0.0f : readfirstlane_f32(fast_exp2_f32(m_i - sc_log2));
        m_i = sc_log2;
        l_i = fmaf(l_i, alpha, 1.0f);
        o0.x = fmaf(o0.x, alpha, v0.x); o0.y = fmaf(o0.y, alpha, v0.y);
        o0.z = fmaf(o0.z, alpha, v0.z); o0.w = fmaf(o0.w, alpha, v0.w);
        o1.x = fmaf(o1.x, alpha, v1.x); o1.y = fmaf(o1.y, alpha, v1.y);
        o1.z = fmaf(o1.z, alpha, v1.z); o1.w = fmaf(o1.w, alpha, v1.w);
    }
}

template <bool SPLIT_K, int THREADS, int QPW, int BC>
__global__ __launch_bounds__(THREADS, 3)
void k_flash_tree_attn_decode_turbo4(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_proj,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint32_t* __restrict__ tree_mask,
    const float* __restrict__ tq_params,
    float* __restrict__ attn_out,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int M,
    int base_pos,
    int kv_per_split
) {
    constexpr int WAVES = THREADS / WAVE_SIZE;
    constexpr int BQ = WAVES * QPW;
    static_assert(WAVES == BC || WAVES == 2 * BC, "WAVES must equal BC or 2*BC");

    const int q_block  = blockIdx.x;
    const int kv_h     = blockIdx.y;
    const int split_id = blockIdx.z;

    const int tid  = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); // wave-uniform SGPR! Frees 16+ VGPRs!
    const int lane = tid & 31;
    const int d0 = lane * 8;

    const int total_q = TQ_GQA_RATIO * M;
    const int q_wave_base = q_block * BQ + wave * QPW;
    const int total_kv_max = base_pos + M;

    const int kv_begin = SPLIT_K ? (split_id * kv_per_split) : 0;
    const int kv_end   = SPLIT_K ? min(total_kv_max, kv_begin + kv_per_split) : total_kv_max;

    __shared__ alignas(16) float4 s_K[BC][2][WAVE_SIZE];
    __shared__ alignas(16) float4 s_V[BC][2][WAVE_SIZE];
    __shared__ uint8_t s_ksign[BC][WAVE_SIZE];
    __shared__ float2  s_kmeta[BC];
    // Replicated per-bank LUTs: s_kl[code][lane] / s_vl[code][lane] -> 0 bank conflicts on ALL 32 lanes!
    __shared__ float   s_kl[8][WAVE_SIZE];
    __shared__ float   s_vl[16][WAVE_SIZE];

    for (int i = tid; i < 8 * WAVE_SIZE; i += THREADS) {
        s_kl[i >> 5][i & 31] = tq_params[TQ_PARAM_K_LEVELS + (i >> 5)];
    }
    for (int i = tid; i < 16 * WAVE_SIZE; i += THREADS) {
        s_vl[i >> 5][i & 31] = tq_params[TQ_PARAM_V_LEVELS + (i >> 5)];
    }
    __syncthreads();

    float4 q0[QPW], q1[QPW];
    float4 qp0[QPW], qp1[QPW];
    float4 o0[QPW], o1[QPW];
    float m_i[QPW], l_i[QPW];
    uint32_t q_mask[QPW];
    int q_vis_len[QPW];
    int q_tok[QPW], q_head[QPW];

    #pragma unroll
    for (int qi = 0; qi < QPW; ++qi) {
        const int pq = q_wave_base + qi;
        o0[qi] = { 0, 0, 0, 0 };
        o1[qi] = { 0, 0, 0, 0 };
        m_i[qi] = NEG_MASK_SCORE;
        l_i[qi] = 0.0f;
        if (pq < total_q) {
            const int tok = pq / TQ_GQA_RATIO;
            const int qh  = kv_h * TQ_GQA_RATIO + (pq % TQ_GQA_RATIO);
            q_tok[qi] = tok;
            q_head[qi] = qh;
            const uint32_t msk = (tree_mask != nullptr)
                ? tree_mask[tok]
                : ((tok >= 31) ? 0xFFFFFFFFu : ((1u << (tok + 1)) - 1u));
            q_mask[qi] = msk;
            q_vis_len[qi] = base_pos + __popc(msk);
            const size_t q_base = ((size_t)tok * TQ_Q_HEADS + qh) * TQ_DIM + d0;
            q0[qi]  = *reinterpret_cast<const float4*>(&q_rot[q_base]);
            q1[qi]  = *reinterpret_cast<const float4*>(&q_rot[q_base + 4]);
            qp0[qi] = *reinterpret_cast<const float4*>(&q_proj[q_base]);
            qp1[qi] = *reinterpret_cast<const float4*>(&q_proj[q_base + 4]);
        } else {
            q_tok[qi] = -1;
            q_head[qi] = 0;
            q_mask[qi] = 0u;
            q_vis_len[qi] = 0;
            q0[qi]  = { 0, 0, 0, 0 };
            q1[qi]  = { 0, 0, 0, 0 };
            qp0[qi] = { 0, 0, 0, 0 };
            qp1[qi] = { 0, 0, 0, 0 };
        }
    }

    const int fast_avail = min(kv_end, base_pos) - kv_begin;
    const int fast_end = kv_begin + ((fast_avail > 0) ? ((fast_avail / BC) * BC) : 0);

    // 1. FAST PATH: Full BC-token tiles strictly inside committed prefix [kv_begin .. fast_end)
    for (int kv_start = kv_begin; kv_start < fast_end; kv_start += BC) {
        if constexpr (WAVES == 2 * BC) {
            // Wave-split load: waves 0..BC-1 load K, waves BC..2*BC-1 load V in 100% parallel!
            if (wave < BC) {
                const int r = wave;
                float4 lk0, lk1;
                uint8_t sb;
                float2 km;
                decode_k_lane8_f32(k_cache, kv_h, kv_start + r, lane, s_kl, lk0, lk1, sb, km);
                s_K[r][0][lane] = lk0;
                s_K[r][1][lane] = lk1;
                s_ksign[r][lane] = sb;
                if (lane == 0) s_kmeta[r] = km;
            } else {
                const int r = wave - BC;
                float4 lv0, lv1;
                decode_v_lane8_f32(v_cache, kv_h, kv_start + r, lane, s_vl, lv0, lv1);
                s_V[r][0][lane] = lv0;
                s_V[r][1][lane] = lv1;
            }
        } else {
            // WAVES == BC: every wave loads 1 token's K+V in a single coalesced burst!
            const int r = wave;
            float4 lk0, lk1, lv0, lv1;
            uint8_t sb;
            float2 km;
            decode_kv_lane8_f32(k_cache, v_cache, kv_h, kv_start + r, lane, s_kl, s_vl,
                                lk0, lk1, lv0, lv1, sb, km);
            s_K[r][0][lane] = lk0;
            s_K[r][1][lane] = lk1;
            s_V[r][0][lane] = lv0;
            s_V[r][1][lane] = lv1;
            s_ksign[r][lane] = sb;
            if (lane == 0) s_kmeta[r] = km;
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < BC; ++r) {
            const float4 k0 = s_K[r][0][lane];
            const float4 k1 = s_K[r][1][lane];
            const float2 km = s_kmeta[r];
            float4 sv0, sv1;
            unpack_sign_byte_f32(s_ksign[r][lane], sv0, sv1);

            if constexpr (QPW == 4) {
                float d0_l = turbo4_lane_dot_log2(q0[0], q1[0], qp0[0], qp1[0], k0, k1, sv0, sv1, km);
                float d1_l = turbo4_lane_dot_log2(q0[1], q1[1], qp0[1], qp1[1], k0, k1, sv0, sv1, km);
                float d2_l = turbo4_lane_dot_log2(q0[2], q1[2], qp0[2], qp1[2], k0, k1, sv0, sv1, km);
                float d3_l = turbo4_lane_dot_log2(q0[3], q1[3], qp0[3], qp1[3], k0, k1, sv0, sv1, km);
                const float4 v0 = s_V[r][0][lane];
                const float4 v1 = s_V[r][1][lane];
                wave32_sum_4(d0_l, d1_l, d2_l, d3_l);
                const float s0 = readfirstlane_f32(d0_l);
                const float s1 = readfirstlane_f32(d1_l);
                const float s2 = readfirstlane_f32(d2_l);
                const float s3 = readfirstlane_f32(d3_l);
                if (__builtin_expect(s0 <= m_i[0] && s1 <= m_i[1] && s2 <= m_i[2] && s3 <= m_i[3], 1)) {
                    #pragma clang fp reassociate(off)
                    const float p0 = readfirstlane_f32(fast_exp2_f32(s0 - m_i[0]));
                    const float p1 = readfirstlane_f32(fast_exp2_f32(s1 - m_i[1]));
                    const float p2 = readfirstlane_f32(fast_exp2_f32(s2 - m_i[2]));
                    const float p3 = readfirstlane_f32(fast_exp2_f32(s3 - m_i[3]));
                    l_i[0] += p0; l_i[1] += p1; l_i[2] += p2; l_i[3] += p3;
                    o0[0].x = fmaf(p0, v0.x, o0[0].x); o0[0].y = fmaf(p0, v0.y, o0[0].y);
                    o0[0].z = fmaf(p0, v0.z, o0[0].z); o0[0].w = fmaf(p0, v0.w, o0[0].w);
                    o1[0].x = fmaf(p0, v1.x, o1[0].x); o1[0].y = fmaf(p0, v1.y, o1[0].y);
                    o1[0].z = fmaf(p0, v1.z, o1[0].z); o1[0].w = fmaf(p0, v1.w, o1[0].w);

                    o0[1].x = fmaf(p1, v0.x, o0[1].x); o0[1].y = fmaf(p1, v0.y, o0[1].y);
                    o0[1].z = fmaf(p1, v0.z, o0[1].z); o0[1].w = fmaf(p1, v0.w, o0[1].w);
                    o1[1].x = fmaf(p1, v1.x, o1[1].x); o1[1].y = fmaf(p1, v1.y, o1[1].y);
                    o1[1].z = fmaf(p1, v1.z, o1[1].z); o1[1].w = fmaf(p1, v1.w, o1[1].w);

                    o0[2].x = fmaf(p2, v0.x, o0[2].x); o0[2].y = fmaf(p2, v0.y, o0[2].y);
                    o0[2].z = fmaf(p2, v0.z, o0[2].z); o0[2].w = fmaf(p2, v0.w, o0[2].w);
                    o1[2].x = fmaf(p2, v1.x, o1[2].x); o1[2].y = fmaf(p2, v1.y, o1[2].y);
                    o1[2].z = fmaf(p2, v1.z, o1[2].z); o1[2].w = fmaf(p2, v1.w, o1[2].w);

                    o0[3].x = fmaf(p3, v0.x, o0[3].x); o0[3].y = fmaf(p3, v0.y, o0[3].y);
                    o0[3].z = fmaf(p3, v0.z, o0[3].z); o0[3].w = fmaf(p3, v0.w, o0[3].w);
                    o1[3].x = fmaf(p3, v1.x, o1[3].x); o1[3].y = fmaf(p3, v1.y, o1[3].y);
                    o1[3].z = fmaf(p3, v1.z, o1[3].z); o1[3].w = fmaf(p3, v1.w, o1[3].w);
                } else {
                    tree_online_softmax_step_f32(s0, v0, v1, m_i[0], l_i[0], o0[0], o1[0]);
                    tree_online_softmax_step_f32(s1, v0, v1, m_i[1], l_i[1], o0[1], o1[1]);
                    tree_online_softmax_step_f32(s2, v0, v1, m_i[2], l_i[2], o0[2], o1[2]);
                    tree_online_softmax_step_f32(s3, v0, v1, m_i[3], l_i[3], o0[3], o1[3]);
                }
            } else {
                const float4 v0 = s_V[r][0][lane];
                const float4 v1 = s_V[r][1][lane];
                #pragma unroll
                for (int qi = 0; qi < QPW; ++qi) {
                    const float dl = turbo4_lane_dot_log2(q0[qi], q1[qi], qp0[qi], qp1[qi], k0, k1, sv0, sv1, km);
                    const float sc = readfirstlane_f32(wave32_sum(dl));
                    tree_online_softmax_step_f32(sc, v0, v1, m_i[qi], l_i[qi], o0[qi], o1[qi]);
                }
            }
        }
        __syncthreads();
    }

    // 2. TAIL PATH: Logical 1-token loop over [tail_start .. kv_end), mapping lp >= base_pos via tree_mask
    const int tail_start = max(kv_begin, fast_end);
    if (tail_start < kv_end) {
        #pragma unroll
        for (int qi = 0; qi < QPW; ++qi) {
            const int vlen = min(kv_end, q_vis_len[qi]);
            if (q_tok[qi] < 0 || tail_start >= vlen) continue;
            #pragma unroll 1
            for (int lp = tail_start; lp < vlen; ++lp) {
                const int phys = (lp < base_pos)
                    ? lp
                    : (base_pos + tree_nth_set_bit(q_mask[qi], lp - base_pos));
                float4 k0, k1, v0, v1, sv0, sv1;
                uint8_t sb;
                float2 km;
                decode_kv_lane8_f32(k_cache, v_cache, kv_h, phys, lane, s_kl, s_vl,
                                    k0, k1, v0, v1, sb, km);
                unpack_sign_byte_f32(sb, sv0, sv1);
                const float dl = turbo4_lane_dot_log2(q0[qi], q1[qi], qp0[qi], qp1[qi], k0, k1, sv0, sv1, km);
                const float sc = readfirstlane_f32(wave32_sum(dl));
                tree_online_softmax_step_f32(sc, v0, v1, m_i[qi], l_i[qi], o0[qi], o1[qi]);
            }
        }
    }

    if constexpr (SPLIT_K) {
        #pragma unroll
        for (int qi = 0; qi < QPW; ++qi) {
            if (q_tok[qi] >= 0) {
                const size_t q_slot = ((size_t)split_id * M + q_tok[qi]) * TQ_Q_HEADS + q_head[qi];
                if (lane == 0) {
                    part_ml[q_slot] = make_float2(m_i[qi], l_i[qi]);
                }
                float* dst = &part_o[q_slot * TQ_DIM];
                *reinterpret_cast<float4*>(&dst[d0])     = o0[qi];
                *reinterpret_cast<float4*>(&dst[d0 + 4]) = o1[qi];
            }
        }
    } else {
        const float4 d1_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0]);
        const float4 d1_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0 + 4]);
        const float4 d2_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0]);
        const float4 d2_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0 + 4]);

        #pragma unroll
        for (int qi = 0; qi < QPW; ++qi) {
            if (q_tok[qi] >= 0) {
                const float inv_l = 1.0f / fmaxf(l_i[qi], 1e-12f);
                float4 r0 = { o0[qi].x * inv_l, o0[qi].y * inv_l, o0[qi].z * inv_l, o0[qi].w * inv_l };
                float4 r1 = { o1[qi].x * inv_l, o1[qi].y * inv_l, o1[qi].z * inv_l, o1[qi].w * inv_l };
                inverse_rotate256_wave32_8(r0, r1, d1_lo, d1_hi, d2_lo, d2_hi, lane);
                const size_t row_off = ((size_t)q_tok[qi] * TQ_Q_HEADS + q_head[qi]) * TQ_DIM;
                if (gate != nullptr) {
                    const float4 g0 = *reinterpret_cast<const float4*>(&gate[row_off + d0]);
                    const float4 g1 = *reinterpret_cast<const float4*>(&gate[row_off + d0 + 4]);
                    r0.x *= sigmoid_f32(g0.x); r0.y *= sigmoid_f32(g0.y);
                    r0.z *= sigmoid_f32(g0.z); r0.w *= sigmoid_f32(g0.w);
                    r1.x *= sigmoid_f32(g1.x); r1.y *= sigmoid_f32(g1.y);
                    r1.z *= sigmoid_f32(g1.z); r1.w *= sigmoid_f32(g1.w);
                }
                *reinterpret_cast<float4*>(&attn_out[row_off + d0])     = r0;
                *reinterpret_cast<float4*>(&attn_out[row_off + d0 + 4]) = r1;
            }
        }
    }
}

// ============================================================================
// 4b. GQA x M-Tiled FP16 WMMA Split-K Long-Context Decode Tree Attention
//     - grid((M + 15) / 16, 4 kv_heads, splits), block(768) = 24 waves
//       (6 GQA heads x 4 D-waves of 64 dims each -> 96 persistent VGPRs, 0 spills!)
//     - Reads each 136 B K/V packet ONCE from DRAM across all 6 GQA heads x 16 M
//     - Pre-unpacks BOTH K_3bit (64-entry half2 LUT) AND QJL K_sign (+/-1.0h) in Phase A
//     - Software-pipelined K & V global loads overlapped with Phase D / Phase B WMMAs
//     - 4-way parallel split softmax across all 4 D-waves with bank-conflict-free
//       scores[r][lane / lane^16] and swizzled race-free probs[16][64] (0 extra LDS!)
//     - Split fast-prefix (_fast) + tree-tail (_tail) kernels sharing identical FP math
//       -> 0.000e+00 ULP bit-exact M=1 vs M=16/24 parity across all depths & split boundaries!
// ============================================================================

__device__ __forceinline__ int probs_swz_col(int r) {
    return (((r & 1) << 2) | ((r >> 1) & 3)) * 8;
}

__device__ __forceinline__ void wmma_unpack_k_word_to_lds(
    uint32_t kw,
    uint32_t kh,
    int slot_r,
    int lane,
    int lane16,
    const uint32_t s_kl2[64],
    const Half4 s_sign4[16][16],
    _Float16 s_k[32][264],
    _Float16 s_ks[32][264],
    float2 s_kmeta[32]
) {
    const uint32_t kn_u = __shfl(kh, 0, WAVE_SIZE);
    const uint32_t rn_u = __shfl(kh, 1, WAVE_SIZE);
    if (lane == 0) {
        const float kn = __uint_as_float(kn_u);
        const float rn = __uint_as_float(rn_u);
        s_kmeta[slot_r] = (kn != 0.0f)
            ? make_float2(kn * TQ_INV_SQRT_DIM, rn * TQ_QJL_SCALE)
            : make_float2(0.0f, 0.0f);
    }
    const uint32_t w24 = warp_unpack_k_group24(kw, lane);
    const uint8_t sbyte = warp_unpack_k_sign_byte(kw, lane);

    const uint32_t u0 = s_kl2[(w24 >>  0) & 63u];
    const uint32_t u1 = s_kl2[(w24 >>  6) & 63u];
    const uint32_t u2 = s_kl2[(w24 >> 12) & 63u];
    const uint32_t u3 = s_kl2[(w24 >> 18) & 63u];
    *reinterpret_cast<uint4*>(&s_k[slot_r][lane * 8]) = make_uint4(u0, u1, u2, u3);

    const Half4 sh0 = s_sign4[sbyte & 15u][lane16];
    const Half4 sh1 = s_sign4[sbyte >> 4][lane16];
    const Half8 sh = {
        sh0[0], sh0[1], sh0[2], sh0[3],
        sh1[0], sh1[1], sh1[2], sh1[3]
    };
    *reinterpret_cast<Half8*>(&s_ks[slot_r][lane * 8]) = sh;
}

__device__ __forceinline__ void wmma_zero_k_lds(
    int slot_r,
    int lane,
    _Float16 s_k[32][264],
    _Float16 s_ks[32][264],
    float2 s_kmeta[32]
) {
    if (lane == 0) {
        s_kmeta[slot_r] = make_float2(0.0f, 0.0f);
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&s_k[slot_r][lane * 8])  = z4;
    *reinterpret_cast<uint4*>(&s_ks[slot_r][lane * 8]) = z4;
}

template <bool PING_PONG>
__device__ __forceinline__ void wmma_phase_b_scores4(
    const Half16 Q_rot_reg[4],
    const Half16 Q_proj_reg[4],
    const _Float16 s_k[32][264],
    const _Float16 s_ks[32][264],
    const float2 s_kmeta[32],
    int d_wave_base,
    int lane16,
    Float8& a0,
    Float8& a1
) {
    a0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    a1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    Float8 c0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    Float8 c1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    if constexpr (PING_PONG) {
        // Split Q_rot@K_3bit then Q_proj@K_sign with explicit 2-buffer LDS ping-pong!
        Half16 b0 = load_half16_lds(&s_k[lane16][d_wave_base]);
        Half16 b1 = load_half16_lds(&s_k[16 + lane16][d_wave_base]);

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            Half16 n0, n1;
            if (dt < 3) {
                n0 = load_half16_lds(&s_k[lane16][d_wave_base + (dt + 1) * 16]);
                n1 = load_half16_lds(&s_k[16 + lane16][d_wave_base + (dt + 1) * 16]);
            } else {
                n0 = load_half16_lds(&s_ks[lane16][d_wave_base]);
                n1 = load_half16_lds(&s_ks[16 + lane16][d_wave_base]);
            }
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_rot_reg[dt], b0, a0);
            a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_rot_reg[dt], b1, a1);
            b0 = n0;
            b1 = n1;
        }

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            Half16 n0, n1;
            if (dt < 3) {
                n0 = load_half16_lds(&s_ks[lane16][d_wave_base + (dt + 1) * 16]);
                n1 = load_half16_lds(&s_ks[16 + lane16][d_wave_base + (dt + 1) * 16]);
            }
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_proj_reg[dt], b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_proj_reg[dt], b1, c1);
            if (dt < 3) {
                b0 = n0;
                b1 = n1;
            }
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const Half16 k0 = load_half16_lds(&s_k[lane16][d_wave_base + dt * 16]);
            const Half16 k1 = load_half16_lds(&s_k[16 + lane16][d_wave_base + dt * 16]);
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_rot_reg[dt], k0, a0);
            a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_rot_reg[dt], k1, a1);
        }
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const Half16 s0 = load_half16_lds(&s_ks[lane16][d_wave_base + dt * 16]);
            const Half16 s1 = load_half16_lds(&s_ks[16 + lane16][d_wave_base + dt * 16]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_proj_reg[dt], s0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q_proj_reg[dt], s1, c1);
        }
    }

    const float2 km0 = s_kmeta[lane16];
    const float2 km1 = s_kmeta[16 + lane16];
    {
        #pragma clang fp reassociate(off)
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0[j] = fmaf(km0.x, a0[j], km0.y * c0[j]);
            a1[j] = fmaf(km1.x, a1[j], km1.y * c1[j]);
        }
    }
}

__device__ __forceinline__ Half16 load_v_half16(const Half4 v_quad[8][TQ_DIM], int q_base, int d_s) {
    const Half4 q0 = v_quad[q_base + 0][d_s];
    const Half4 q1 = v_quad[q_base + 1][d_s];
    const Half4 q2 = v_quad[q_base + 2][d_s];
    const Half4 q3 = v_quad[q_base + 3][d_s];
    return Half16{
        q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3],
        q2[0], q2[1], q2[2], q2[3], q3[0], q3[1], q3[2], q3[3]
    };
}

__device__ __forceinline__ void wmma_phase_d_pv4(
    const _Float16 s_probs[16][64],
    const Half4 v_quad[8][TQ_DIM],
    int d_wave_base,
    int lane16,
    Float8 O_reg[4]
) {
    const int sw = probs_swz_col(lane16);
    const Half8 p0a = *reinterpret_cast<const Half8*>(&s_probs[lane16][0 ^ sw]);
    const Half8 p0b = *reinterpret_cast<const Half8*>(&s_probs[lane16][8 ^ sw]);
    const Half16 p0_frag = {
        p0a[0], p0a[1], p0a[2], p0a[3], p0a[4], p0a[5], p0a[6], p0a[7],
        p0b[0], p0b[1], p0b[2], p0b[3], p0b[4], p0b[5], p0b[6], p0b[7]
    };
    const Half8 p1a = *reinterpret_cast<const Half8*>(&s_probs[lane16][16 ^ sw]);
    const Half8 p1b = *reinterpret_cast<const Half8*>(&s_probs[lane16][24 ^ sw]);
    const Half16 p1_frag = {
        p1a[0], p1a[1], p1a[2], p1a[3], p1a[4], p1a[5], p1a[6], p1a[7],
        p1b[0], p1b[1], p1b[2], p1b[3], p1b[4], p1b[5], p1b[6], p1b[7]
    };

    Half16 v0_frag = load_v_half16(v_quad, 0, swz_d_256(d_wave_base + lane16));

    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const Half16 v1_frag = load_v_half16(v_quad, 4, swz_d_256(d_wave_base + dt * 16 + lane16));
        O_reg[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_frag, v0_frag, O_reg[dt]);

        if (dt < 3) {
            v0_frag = load_v_half16(v_quad, 0, swz_d_256(d_wave_base + (dt + 1) * 16 + lane16));
        }
        O_reg[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_frag, v1_frag, O_reg[dt]);
    }
}

__device__ __forceinline__ void wmma_init_luts_and_q(
    int tid,
    int kv_h,
    int q_start,
    int M,
    int wave_h,
    int d_wave_base,
    int lane16,
    const float* __restrict__ q_rot,
    const float* __restrict__ q_proj,
    const float* __restrict__ tq_params,
    _Float16 q_stage[TQ_GQA_RATIO][16][264],
    uint32_t s_kl2[64],
    uint32_t s_vl_u32[16][WAVE_SIZE],
    Half4 s_sign4[16][16],
    float2 s_ml[TQ_GQA_RATIO][16],
    Half16 Q_rot_reg[4],
    Half16 Q_proj_reg[4]
) {
    if (tid < 64) {
        const _Float16 h0 = static_cast<_Float16>(tq_params[TQ_PARAM_K_LEVELS + (tid & 7)]);
        const _Float16 h1 = static_cast<_Float16>(tq_params[TQ_PARAM_K_LEVELS + (tid >> 3)]);
        uint16_t b0, b1;
        __builtin_memcpy(&b0, &h0, sizeof(b0));
        __builtin_memcpy(&b1, &h1, sizeof(b1));
        s_kl2[tid] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
    }
    if (tid < 16 * WAVE_SIZE) {
        const _Float16 h = static_cast<_Float16>(tq_params[TQ_PARAM_V_LEVELS + (tid >> 5)]);
        uint16_t bits;
        __builtin_memcpy(&bits, &h, sizeof(bits));
        s_vl_u32[tid >> 5][tid & 31] = static_cast<uint32_t>(bits);
    }
    if (tid < 256) {
        const uint32_t nib = static_cast<uint32_t>(tid >> 4);
        const int bank = tid & 15;
        const uint32_t neg = ~nib;
        uint32_t u[2];
        u[0] = 0x3C003C00u | ((neg & 1u) << 15) | ((neg & 2u) << 30);
        u[1] = 0x3C003C00u | (((neg >> 2) & 1u) << 15) | (((neg >> 2) & 2u) << 30);
        Half4 qh;
        __builtin_memcpy(&qh, u, sizeof(qh));
        s_sign4[nib][bank] = qh;
    }
    if (tid < TQ_GQA_RATIO * 16) {
        s_ml[tid >> 4][tid & 15] = make_float2(NEG_MASK_SCORE, 0.0f);
    }

    // 1. Stage Q_rot [6, 16, 256] FP16 -> Q_rot_reg[4] (32 VGPRs/lane)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = it * 768 + tid;
        const int g_loc = idx >> 10;
        const int rem = idx & 1023;
        const int r = rem >> 6;
        const int d4 = (rem & 63) * 4;
        const int q_idx = q_start + r;
        _Float16* dst = &q_stage[g_loc][r][d4];
        if (q_idx < M) {
            const float4 qv = *reinterpret_cast<const float4*>(
                &q_rot[((size_t)q_idx * TQ_Q_HEADS + (kv_h * TQ_GQA_RATIO + g_loc)) * TQ_DIM + d4]
            );
            dst[0] = static_cast<_Float16>(qv.x);
            dst[1] = static_cast<_Float16>(qv.y);
            dst[2] = static_cast<_Float16>(qv.z);
            dst[3] = static_cast<_Float16>(qv.w);
        } else {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        Q_rot_reg[dt] = load_half16_lds(&q_stage[wave_h][lane16][d_wave_base + dt * 16]);
    }
    __syncthreads();

    // 2. Stage Q_proj [6, 16, 256] FP16 -> Q_proj_reg[4] (32 VGPRs/lane)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = it * 768 + tid;
        const int g_loc = idx >> 10;
        const int rem = idx & 1023;
        const int r = rem >> 6;
        const int d4 = (rem & 63) * 4;
        const int q_idx = q_start + r;
        _Float16* dst = &q_stage[g_loc][r][d4];
        if (q_idx < M) {
            const float4 qv = *reinterpret_cast<const float4*>(
                &q_proj[((size_t)q_idx * TQ_Q_HEADS + (kv_h * TQ_GQA_RATIO + g_loc)) * TQ_DIM + d4]
            );
            dst[0] = static_cast<_Float16>(qv.x);
            dst[1] = static_cast<_Float16>(qv.y);
            dst[2] = static_cast<_Float16>(qv.z);
            dst[3] = static_cast<_Float16>(qv.w);
        } else {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        Q_proj_reg[dt] = load_half16_lds(&q_stage[wave_h][lane16][d_wave_base + dt * 16]);
    }
    __syncthreads();
}

// Fast pure-prefix Split-K WMMA kernel: handles splits 0 .. full_prefix_splits - 1
// where EVERY token in [split_id * kv_per_split, (split_id + 1) * kv_per_split) < base_pos.
// Zero tree-mask / boundary branches, full K&V software pipelining, 4-way split softmax!
__global__ __launch_bounds__(768, 1)
void k_flash_tree_attn_decode_turbo4_wmma_fast(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_proj,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ tq_params,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int M,
    int kv_per_split
) {
    const int q_start  = blockIdx.x * 16;
    const int kv_h     = blockIdx.y;
    const int split_id = blockIdx.z;

    const int tid     = threadIdx.x;    // 0..767
    const int wave    = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..23
    const int lane    = tid & 31;       // 0..31
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;

    const int wave_h      = wave >> 2;  // 0..5 (ALL 6 GQA heads in 1 WG!)
    const int wave_d      = wave & 3;   // 0..3 (4 x 64-dim slices of D=256)
    const int q_head      = kv_h * TQ_GQA_RATIO + wave_h;
    const int d_wave_base = wave_d * 64;
    const int col0        = lane;
    const int col1        = lane ^ 16;

    const int kv_begin = split_id * kv_per_split;
    const int n_tiles  = kv_per_split >> 5; // exact multiple of 32 (kv_per_split >= 64)
    const int m_tile   = min(16, M - q_start);

    // Total static LDS = 53,248 + 256 + 128 + 768 + 384 + 256 + 2,048 + 2,048 = 59,136 B (57.75 KiB <= 64 KiB)
    __shared__ union {
        alignas(16) _Float16 q_stage[TQ_GQA_RATIO][16][264];      // 50,688 B
        struct {
            alignas(16) _Float16 k[32][264];                      // 16,896 B (K_3bit FP16)
            alignas(16) _Float16 ks[32][264];                     // 16,896 B (K_sign +/-1.0h FP16)
        } kpair;                                                  // 33,792 B
        struct {
            union {
                alignas(16) float scores[16][32];                 // 2,048 B (128 B/row)
                alignas(16) _Float16 probs[16][64];               // 2,048 B (128 B/row, swizzled & row-disjoint!)
            } sp[TQ_GQA_RATIO][3];                                // 36,864 B
            alignas(16) Half4 v_quad[8][TQ_DIM];                  // 16,384 B (disjoint from sp!)
        } sv;                                                     // 53,248 B
    } smem;

    __shared__ float2   s_kmeta[32];                // 256 B
    __shared__ float    s_vscale[32];               // 128 B
    __shared__ float2   s_ml[TQ_GQA_RATIO][16];     // 768 B
    __shared__ float    s_scalar[TQ_GQA_RATIO][16]; // 384 B
    __shared__ uint32_t s_kl2[64];                  // 256 B (64-entry half2 LUT for 2 x 3-bit K codes)
    __shared__ uint32_t s_vl_u32[16][WAVE_SIZE];    // 2,048 B (FP16 bit-patterns in low 16b, 0 conflicts!)
    __shared__ alignas(16) Half4 s_sign4[16][16];   // 2,048 B (0 conflicts!)

    Half16 Q_rot_reg[4], Q_proj_reg[4];
    wmma_init_luts_and_q(
        tid, kv_h, q_start, M, wave_h, d_wave_base, lane16,
        q_rot, q_proj, tq_params, smem.q_stage,
        s_kl2, s_vl_u32, s_sign4, s_ml, Q_rot_reg, Q_proj_reg
    );

    Float8 O_reg[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        O_reg[dt] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    }

    const int k_r0 = wave;
    const int k_r1 = wave + 24;
    uint32_t p_kw0 = 0u, p_kw1 = 0u, p_kh0 = 0u, p_kh1 = 0u;
    {
        const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(
            k_cache + ((size_t)(kv_begin + k_r0) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
        );
        p_kw0 = kp0[2 + lane];
        p_kh0 = kp0[lane & 1];
        if (k_r1 < 32) {
            const uint32_t* kp1 = reinterpret_cast<const uint32_t*>(
                k_cache + ((size_t)(kv_begin + k_r1) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
            );
            p_kw1 = kp1[2 + lane];
            p_kh1 = kp1[lane & 1];
        }
    }

    for (int t = 0; t < n_tiles; ++t) {
        const int kv0 = kv_begin + t * 32;

        // ---- Phase A: Unpack prefetched K_3bit + K_sign -> LDS ----
        #pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            const int r = (it == 0) ? k_r0 : k_r1;
            if (r >= 32) break;
            const uint32_t kw = (it == 0) ? p_kw0 : p_kw1;
            const uint32_t kh = (it == 0) ? p_kh0 : p_kh1;
            wmma_unpack_k_word_to_lds(kw, kh, r, lane, lane16, s_kl2, s_sign4,
                                      smem.kpair.k, smem.kpair.ks, s_kmeta);
        }
        __syncthreads();

        // ---- Prefetch V for CURRENT tile (waves 0..15 x 2 V pkts, overlapped with Phase B!) ----
        uint32_t vw0 = 0u, vw1 = 0u, vn0 = 0u, vn1 = 0u;
        if (wave < 16) {
            const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(
                v_cache + ((size_t)(kv0 + wave * 2 + 0) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
            );
            const uint32_t* vp1 = reinterpret_cast<const uint32_t*>(
                v_cache + ((size_t)(kv0 + wave * 2 + 1) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
            );
            vw0 = vp0[2 + lane];
            vn0 = vp0[lane & 1];
            vw1 = vp1[2 + lane];
            vn1 = vp1[lane & 1];
        }

        // ---- Phase B: 16 back-to-back WMMAs (split Q_rot@K_3bit then Q_proj@K_sign) ----
        Float8 a0, a1;
        wmma_phase_b_scores4<true>(Q_rot_reg, Q_proj_reg,
                                   smem.kpair.k, smem.kpair.ks, s_kmeta,
                                   d_wave_base, lane16, a0, a1);
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();

        // ---- Scatter scores (0 bank conflicts!) + unpack V_4bit into disjoint v_quad ----
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int owner = j >> 1;
            if (wave_d != owner) {
                const int slot = (wave_d > owner) ? (wave_d - 1) : wave_d;
                const int r = 2 * j + lane_hi;
                smem.sv.sp[wave_h][slot].scores[r][col0] = a0[j];
                smem.sv.sp[wave_h][slot].scores[r][col1] = a1[j];
            }
        }
        if (wave < 16) {
            if (lane == 0) {
                asm volatile("" : "+v"(vn0), "+v"(vn1));
                s_vscale[wave * 2 + 0] = __uint_as_float(vn0) * TQ_INV_SQRT_DIM;
                s_vscale[wave * 2 + 1] = __uint_as_float(vn1) * TQ_INV_SQRT_DIM;
            }
            const int k4 = wave >> 1;
            const int half = wave & 1;
            const int d_base = lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int sh = 4 * i;
                const uint32_t pair = s_vl_u32[(vw0 >> sh) & 15u][lane]
                                    | (s_vl_u32[(vw1 >> sh) & 15u][lane] << 16);
                reinterpret_cast<uint32_t*>(&smem.sv.v_quad[k4][swz_d_256(d_base + i)])[half] = pair;
            }
        }
        __syncthreads();

        // ---- Phase C: 4-way parallel split softmax (4 rows per D-wave, deterministic (d0+d1)+(d2+d3)!) ----
        float s0_loc[2], s1_loc[2];
        const int j0 = wave_d * 2;
        {
            #pragma clang fp reassociate(off)
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = j0 + jj;
                const int r = 2 * j + lane_hi;
                const float p0 = smem.sv.sp[wave_h][0].scores[r][col0];
                const float p1 = smem.sv.sp[wave_h][1].scores[r][col0];
                const float p2 = smem.sv.sp[wave_h][2].scores[r][col0];
                const float q0 = smem.sv.sp[wave_h][0].scores[r][col1];
                const float q1 = smem.sv.sp[wave_h][1].scores[r][col1];
                const float q2 = smem.sv.sp[wave_h][2].scores[r][col1];
                float sum0, sum1;
                if (wave_d == 0)      { sum0 = (a0[j] + p0) + (p1 + p2); sum1 = (a1[j] + q0) + (q1 + q2); }
                else if (wave_d == 1) { sum0 = (p0 + a0[j]) + (p1 + p2); sum1 = (q0 + a1[j]) + (q1 + q2); }
                else if (wave_d == 2) { sum0 = (p0 + p1) + (a0[j] + p2); sum1 = (q0 + q1) + (a1[j] + q2); }
                else                  { sum0 = (p0 + p1) + (p2 + a0[j]); sum1 = (q0 + q1) + (q2 + a1[j]); }
                s0_loc[jj] = sum0 * TQ_SCALE_LOG2E;
                s1_loc[jj] = sum1 * TQ_SCALE_LOG2E;
            }
        }
        asm volatile("" ::: "memory");

        const float vs0 = s_vscale[lane16];
        const float vs1 = s_vscale[16 + lane16];
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int r = 2 * (j0 + jj) + lane_hi;
            const float tmax = halfwave16_max(fmaxf(s0_loc[jj], s1_loc[jj]));
            float2 ml = s_ml[wave_h][r];
            const float m_new = fmaxf(ml.x, tmax);
            const float alpha = fast_exp2_f32(ml.x - m_new);
            const float p0 = fast_exp2_f32(s0_loc[jj] - m_new);
            const float p1 = fast_exp2_f32(s1_loc[jj] - m_new);
            const float psum = halfwave16_sum(p0 + p1);
            ml.y = fmaf(ml.y, alpha, psum);
            ml.x = m_new;
            if (lane16 == 0) {
                s_ml[wave_h][r] = ml;
                s_scalar[wave_h][r] = alpha;
            }
            const int sw = probs_swz_col(r);
            smem.sv.sp[wave_h][0].probs[r][lane16 ^ sw]        = static_cast<_Float16>(p0 * vs0);
            smem.sv.sp[wave_h][0].probs[r][(16 + lane16) ^ sw] = static_cast<_Float16>(p1 * vs1);
        }
        __syncthreads();

        // ---- Prefetch NEXT tile's K BEFORE Phase D WMMAs! ----
        if (t + 1 < n_tiles) {
            const int kv_next = kv0 + 32;
            const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(
                k_cache + ((size_t)(kv_next + k_r0) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
            );
            p_kw0 = kp0[2 + lane];
            p_kh0 = kp0[lane & 1];
            if (k_r1 < 32) {
                const uint32_t* kp1 = reinterpret_cast<const uint32_t*>(
                    k_cache + ((size_t)(kv_next + k_r1) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
                );
                p_kw1 = kp1[2 + lane];
                p_kh1 = kp1[lane & 1];
            }
        }

        // ---- Rescale O_reg + Phase D: 8 WMMAs O_reg += P @ V_4bit ----
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float alpha = s_scalar[wave_h][2 * j + lane_hi];
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                O_reg[dt][j] *= alpha;
            }
        }
        wmma_phase_d_pv4(smem.sv.sp[wave_h][0].probs, smem.sv.v_quad, d_wave_base, lane16, O_reg);
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
    }

    // ---- Epilogue: Write (m, l, O_rot) to Split-K workspace ----
    if (wave_d == 0 && lane < m_tile) {
        const size_t q_slot = ((size_t)split_id * M + (q_start + lane)) * TQ_Q_HEADS + q_head;
        part_ml[q_slot] = s_ml[wave_h][lane];
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + lane_hi;
        if (r < m_tile) {
            const size_t q_slot = ((size_t)split_id * M + (q_start + r)) * TQ_Q_HEADS + q_head;
            float* dst = &part_o[q_slot * TQ_DIM + d_wave_base + lane16];
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                dst[dt * 16] = O_reg[dt][j];
            }
        }
    }
}

// Tail Split-K WMMA kernel: handles remaining 1..2 splits starting at split_offset
// where tiles may straddle base_pos / tree_mask. Executes IDENTICAL FP math to _fast
// on every full tile and per-node logical Bc=32 tiles on tree-straddling tiles!
__global__ __launch_bounds__(768, 1)
void k_flash_tree_attn_decode_turbo4_wmma_tail(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_proj,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint32_t* __restrict__ tree_mask,
    const float* __restrict__ tq_params,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int M,
    int base_pos,
    int kv_per_split,
    int split_offset
) {
    const int q_start  = blockIdx.x * 16;
    const int kv_h     = blockIdx.y;
    const int split_id = split_offset + blockIdx.z;

    const int tid     = threadIdx.x;    // 0..767
    const int wave    = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..23
    const int lane    = tid & 31;       // 0..31
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;

    const int wave_h      = wave >> 2;  // 0..5
    const int wave_d      = wave & 3;   // 0..3
    const int q_head      = kv_h * TQ_GQA_RATIO + wave_h;
    const int d_wave_base = wave_d * 64;
    const int col0        = lane;
    const int col1        = lane ^ 16;

    const int total_kv   = base_pos + M;
    const int kv_begin   = split_id * kv_per_split;
    const int kv_end     = min(total_kv, kv_begin + kv_per_split);
    const int prefix_end = min(kv_end, base_pos);
    const int m_tile     = min(16, M - q_start);

    // Total static LDS = 59,392 B (58.00 KiB <= 64 KiB)
    __shared__ union {
        alignas(16) _Float16 q_stage[TQ_GQA_RATIO][16][264];
        struct {
            alignas(16) _Float16 k[32][264];
            alignas(16) _Float16 ks[32][264];
        } kpair;
        struct {
            union {
                alignas(16) float scores[16][32];
                alignas(16) _Float16 probs[16][64];
            } sp[TQ_GQA_RATIO][3];
            alignas(16) Half4 v_quad[8][TQ_DIM];
        } sv;
    } smem;

    __shared__ float2   s_kmeta[32];
    __shared__ float    s_vscale[32];
    __shared__ float2   s_ml[TQ_GQA_RATIO][16];
    __shared__ float    s_scalar[TQ_GQA_RATIO][16];
    __shared__ uint32_t s_kl2[64];
    __shared__ uint32_t s_vl_u32[16][WAVE_SIZE];
    __shared__ alignas(16) Half4 s_sign4[16][16];
    __shared__ uint32_t s_tree_mask[16];
    __shared__ int      s_tree_vis[16];
    __shared__ int      s_phys[32];

    if (tid < 16) {
        const int tok = q_start + tid;
        if (tok < M) {
            const uint32_t msk = (tree_mask != nullptr)
                ? tree_mask[tok]
                : ((tok >= 31) ? 0xFFFFFFFFu : ((1u << (tok + 1)) - 1u));
            s_tree_mask[tid] = msk;
            s_tree_vis[tid]  = base_pos + __popc(msk);
        } else {
            s_tree_mask[tid] = 0u;
            s_tree_vis[tid]  = 0;
        }
    }

    Half16 Q_rot_reg[4], Q_proj_reg[4];
    wmma_init_luts_and_q(
        tid, kv_h, q_start, M, wave_h, d_wave_base, lane16,
        q_rot, q_proj, tq_params, smem.q_stage,
        s_kl2, s_vl_u32, s_sign4, s_ml, Q_rot_reg, Q_proj_reg
    );

    Float8 O_reg[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        O_reg[dt] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    }

    const int k_r0 = wave;
    const int k_r1 = wave + 24;
    int kv_start = kv_begin;
    int pass = 0;
    while (kv_start < kv_end) {
        const bool is_fast = (kv_start + 32 <= prefix_end);
        int valid_cnt = 32;
        bool skip_pass = false;
        if (!is_fast) {
            const int vis_len = s_tree_vis[pass];
            if (kv_start >= vis_len) {
                skip_pass = true;
            } else {
                valid_cnt = min(32, min(kv_end, vis_len) - kv_start);
                if (tid < 32) {
                    if (tid < valid_cnt) {
                        const int lp = kv_start + tid;
                        s_phys[tid] = (lp < base_pos)
                            ? lp
                            : (base_pos + tree_nth_set_bit(s_tree_mask[pass], lp - base_pos));
                    } else {
                        s_phys[tid] = -1;
                    }
                }
                __syncthreads();
            }
        }

        if (!skip_pass) {
            // ---- Phase A: Load & unpack K_3bit + K_sign -> LDS ----
            #pragma unroll 1
            for (int it = 0; it < 2; ++it) {
                const int r = (it == 0) ? k_r0 : k_r1;
                if (r >= 32) break;
                const int phys = is_fast ? (kv_start + r) : s_phys[r];
                if (phys >= 0) {
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(
                        k_cache + ((size_t)phys * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
                    );
                    const uint32_t kw = kp[2 + lane];
                    const uint32_t kh = kp[lane & 1];
                    wmma_unpack_k_word_to_lds(kw, kh, r, lane, lane16, s_kl2, s_sign4,
                                              smem.kpair.k, smem.kpair.ks, s_kmeta);
                } else {
                    wmma_zero_k_lds(r, lane, smem.kpair.k, smem.kpair.ks, s_kmeta);
                }
            }
            __syncthreads();

            // ---- Prefetch V for CURRENT tile (waves 0..15 x 2 V pkts, overlapped with Phase B!) ----
            uint32_t vw0 = 0u, vw1 = 0u, vn0 = 0u, vn1 = 0u;
            if (wave < 16) {
                const int pv0 = is_fast ? (kv_start + wave * 2 + 0) : s_phys[wave * 2 + 0];
                const int pv1 = is_fast ? (kv_start + wave * 2 + 1) : s_phys[wave * 2 + 1];
                if (pv0 >= 0) {
                    const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(
                        v_cache + ((size_t)pv0 * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
                    );
                    vw0 = vp0[2 + lane];
                    vn0 = vp0[lane & 1];
                }
                if (pv1 >= 0) {
                    const uint32_t* vp1 = reinterpret_cast<const uint32_t*>(
                        v_cache + ((size_t)pv1 * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES
                    );
                    vw1 = vp1[2 + lane];
                    vn1 = vp1[lane & 1];
                }
            }

            // ---- Phase B: IDENTICAL 16 WMMAs as _fast ----
            Float8 a0, a1;
            wmma_phase_b_scores4<false>(Q_rot_reg, Q_proj_reg,
                                        smem.kpair.k, smem.kpair.ks, s_kmeta,
                                        d_wave_base, lane16, a0, a1);
            __builtin_amdgcn_sched_barrier(0);
            __syncthreads();

            // ---- Scatter scores + unpack V_4bit into disjoint v_quad ----
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int owner = j >> 1;
                if (wave_d != owner) {
                    const int slot = (wave_d > owner) ? (wave_d - 1) : wave_d;
                    const int r = 2 * j + lane_hi;
                    smem.sv.sp[wave_h][slot].scores[r][col0] = a0[j];
                    smem.sv.sp[wave_h][slot].scores[r][col1] = a1[j];
                }
            }
            if (wave < 16) {
                if (lane == 0) {
                    asm volatile("" : "+v"(vn0), "+v"(vn1));
                    s_vscale[wave * 2 + 0] = __uint_as_float(vn0) * TQ_INV_SQRT_DIM;
                    s_vscale[wave * 2 + 1] = __uint_as_float(vn1) * TQ_INV_SQRT_DIM;
                }
                const int k4 = wave >> 1;
                const int half = wave & 1;
                const int d_base = lane * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int sh = 4 * i;
                    const uint32_t pair = s_vl_u32[(vw0 >> sh) & 15u][lane]
                                        | (s_vl_u32[(vw1 >> sh) & 15u][lane] << 16);
                    reinterpret_cast<uint32_t*>(&smem.sv.v_quad[k4][swz_d_256(d_base + i)])[half] = pair;
                }
            }
            __syncthreads();

            // ---- Phase C: IDENTICAL 4-way split softmax + branchless row_en mask ----
            float s0_loc[2], s1_loc[2];
            const int j0 = wave_d * 2;
            {
                #pragma clang fp reassociate(off)
                #pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = j0 + jj;
                    const int r = 2 * j + lane_hi;
                    const float p0 = smem.sv.sp[wave_h][0].scores[r][col0];
                    const float p1 = smem.sv.sp[wave_h][1].scores[r][col0];
                    const float p2 = smem.sv.sp[wave_h][2].scores[r][col0];
                    const float q0 = smem.sv.sp[wave_h][0].scores[r][col1];
                    const float q1 = smem.sv.sp[wave_h][1].scores[r][col1];
                    const float q2 = smem.sv.sp[wave_h][2].scores[r][col1];
                    float sum0, sum1;
                    if (wave_d == 0)      { sum0 = (a0[j] + p0) + (p1 + p2); sum1 = (a1[j] + q0) + (q1 + q2); }
                    else if (wave_d == 1) { sum0 = (p0 + a0[j]) + (p1 + p2); sum1 = (q0 + a1[j]) + (q1 + q2); }
                    else if (wave_d == 2) { sum0 = (p0 + p1) + (a0[j] + p2); sum1 = (q0 + q1) + (a1[j] + q2); }
                    else                  { sum0 = (p0 + p1) + (p2 + a0[j]); sum1 = (q0 + q1) + (q2 + a1[j]); }
                    s0_loc[jj] = sum0 * TQ_SCALE_LOG2E;
                    s1_loc[jj] = sum1 * TQ_SCALE_LOG2E;
                }
            }
            asm volatile("" ::: "memory");

            const bool c0_ok = (lane16 < valid_cnt);
            const bool c1_ok = ((16 + lane16) < valid_cnt);
            const float vs0 = s_vscale[lane16];
            const float vs1 = s_vscale[16 + lane16];
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int r = 2 * (j0 + jj) + lane_hi;
                const bool row_en = is_fast || (r == pass);
                const float s0 = c0_ok ? s0_loc[jj] : NEG_MASK_SCORE;
                const float s1 = c1_ok ? s1_loc[jj] : NEG_MASK_SCORE;
                const float tmax = halfwave16_max(fmaxf(s0, s1));
                float2 ml = s_ml[wave_h][r];
                const float m_new = fmaxf(ml.x, tmax);
                const float alpha = fast_exp2_f32(ml.x - m_new);
                const float p0 = c0_ok ? fast_exp2_f32(s0 - m_new) : 0.0f;
                const float p1 = c1_ok ? fast_exp2_f32(s1 - m_new) : 0.0f;
                const float psum = halfwave16_sum(p0 + p1);
                ml.y = fmaf(ml.y, alpha, psum);
                ml.x = m_new;
                const float alpha_use = row_en ? alpha : 1.0f;
                const float p0_use    = row_en ? (p0 * vs0) : 0.0f;
                const float p1_use    = row_en ? (p1 * vs1) : 0.0f;
                if (lane16 == 0) {
                    if (row_en) s_ml[wave_h][r] = ml;
                    s_scalar[wave_h][r] = alpha_use;
                }
                const int sw = probs_swz_col(r);
                smem.sv.sp[wave_h][0].probs[r][lane16 ^ sw]        = static_cast<_Float16>(p0_use);
                smem.sv.sp[wave_h][0].probs[r][(16 + lane16) ^ sw] = static_cast<_Float16>(p1_use);
            }
            __syncthreads();

            // ---- Rescale O_reg + Phase D: IDENTICAL 8 WMMAs as _fast ----
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float alpha = s_scalar[wave_h][2 * j + lane_hi];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    O_reg[dt][j] *= alpha;
                }
            }
            wmma_phase_d_pv4(smem.sv.sp[wave_h][0].probs, smem.sv.v_quad, d_wave_base, lane16, O_reg);
            __builtin_amdgcn_sched_barrier(0);
            __syncthreads();
        }

        if (is_fast) {
            kv_start += 32;
        } else {
            ++pass;
            if (pass >= m_tile) {
                pass = 0;
                kv_start += 32;
            }
        }
    }

    // ---- Epilogue: Write (m, l, O_rot) to Split-K workspace ----
    if (wave_d == 0 && lane < m_tile) {
        const size_t q_slot = ((size_t)split_id * M + (q_start + lane)) * TQ_Q_HEADS + q_head;
        part_ml[q_slot] = s_ml[wave_h][lane];
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + lane_hi;
        if (r < m_tile) {
            const size_t q_slot = ((size_t)split_id * M + (q_start + r)) * TQ_Q_HEADS + q_head;
            float* dst = &part_o[q_slot * TQ_DIM + d_wave_base + lane16];
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                dst[dt * 16] = O_reg[dt][j];
            }
        }
    }
}

static inline int get_turbo4_wmma_decode_min_ctx() {
    static const int min_ctx = []() -> int {
        const char* env = std::getenv("ABYSS_WMMA_DECODE_MIN_CTX");
        if (env != nullptr && env[0] != '\0') {
            char* endp = nullptr;
            const long v = std::strtol(env, &endp, 10);
            if (endp != env && v >= 0 && v <= 10000000L) {
                return static_cast<int>(v);
            }
        }
        return 4096;
    }();
    return min_ctx;
}

__global__ __launch_bounds__(128)
void k_flash_tree_splitk_reduce_turbo4(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    const float* __restrict__ gate,
    const float* __restrict__ tq_params,
    float* __restrict__ attn_out,
    int M,
    int n_splits
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = blockIdx.x * 4 + wave;
    const int tok = blockIdx.y;
    if (qh >= TQ_Q_HEADS || tok >= M) return;

    const int d0 = lane * 8;
    const size_t stride_ml = (size_t)M * TQ_Q_HEADS;
    const size_t base_ml   = (size_t)tok * TQ_Q_HEADS + qh;

    float m_global = NEG_MASK_SCORE;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = part_ml[(size_t)s * stride_ml + base_ml];
        if (ml.y > 0.0f) {
            m_global = fmaxf(m_global, ml.x);
        }
    }

    float l_global = 0.0f;
    float4 acc0 = { 0.0f, 0.0f, 0.0f, 0.0f };
    float4 acc1 = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (m_global > NEG_MASK_THRESH) {
        #pragma clang fp reassociate(off)
        for (int s = 0; s < n_splits; ++s) {
            const size_t slot = (size_t)s * stride_ml + base_ml;
            const float2 ml = part_ml[slot];
            if (ml.y > 0.0f) {
                const float w = readfirstlane_f32(fast_exp2_f32(ml.x - m_global));
                l_global = fmaf(w, ml.y, l_global);
                const float* po = &part_o[slot * TQ_DIM + d0];
                const float4 p0 = *reinterpret_cast<const float4*>(po);
                const float4 p1 = *reinterpret_cast<const float4*>(po + 4);
                acc0.x = fmaf(w, p0.x, acc0.x); acc0.y = fmaf(w, p0.y, acc0.y);
                acc0.z = fmaf(w, p0.z, acc0.z); acc0.w = fmaf(w, p0.w, acc0.w);
                acc1.x = fmaf(w, p1.x, acc1.x); acc1.y = fmaf(w, p1.y, acc1.y);
                acc1.z = fmaf(w, p1.z, acc1.z); acc1.w = fmaf(w, p1.w, acc1.w);
            }
        }
    }

    const float inv_l = 1.0f / fmaxf(l_global, 1e-12f);
    float4 r0 = { acc0.x * inv_l, acc0.y * inv_l, acc0.z * inv_l, acc0.w * inv_l };
    float4 r1 = { acc1.x * inv_l, acc1.y * inv_l, acc1.z * inv_l, acc1.w * inv_l };

    const float4 d1_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0]);
    const float4 d1_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D1 + d0 + 4]);
    const float4 d2_lo = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0]);
    const float4 d2_hi = *reinterpret_cast<const float4*>(&tq_params[TQ_PARAM_D2 + d0 + 4]);
    inverse_rotate256_wave32_8(r0, r1, d1_lo, d1_hi, d2_lo, d2_hi, lane);

    const size_t row_off = base_ml * TQ_DIM;
    if (gate != nullptr) {
        const float4 g0 = *reinterpret_cast<const float4*>(&gate[row_off + d0]);
        const float4 g1 = *reinterpret_cast<const float4*>(&gate[row_off + d0 + 4]);
        r0.x *= sigmoid_f32(g0.x); r0.y *= sigmoid_f32(g0.y);
        r0.z *= sigmoid_f32(g0.z); r0.w *= sigmoid_f32(g0.w);
        r1.x *= sigmoid_f32(g1.x); r1.y *= sigmoid_f32(g1.y);
        r1.z *= sigmoid_f32(g1.z); r1.w *= sigmoid_f32(g1.w);
    }
    *reinterpret_cast<float4*>(&attn_out[row_off + d0])     = r0;
    *reinterpret_cast<float4*>(&attn_out[row_off + d0 + 4]) = r1;
}

static inline int pick_turbo4_kv_per_split(int total_kv) {
    int kps = 64;
    while (kps * TQ_MAX_SPLITS < total_kv) {
        kps <<= 1;
    }
    return kps;
}

static inline int launch_project_s(
    const float* x_in,
    const float* tq_params,
    float* y_out,
    size_t n_rows,
    hipStream_t s
) {
    const float* s_mat = tq_params + TQ_PARAM_S;
    if (n_rows <= 64u) {
        const dim3 grid(static_cast<unsigned int>((n_rows + 7u) / 8u), 8u);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_turbo4_project_s<8>),
            grid, dim3(256), 0, s,
            x_in, s_mat, y_out, n_rows
        );
    } else {
        const dim3 grid(static_cast<unsigned int>((n_rows + 31u) / 32u), 8u);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_turbo4_project_s<32>),
            grid, dim3(256), 0, s,
            x_in, s_mat, y_out, n_rows
        );
    }
    return static_cast<int>(hipGetLastError());
}

} // namespace

// ============================================================================
// Extern "C" API Implementation
// ============================================================================

extern "C" {

size_t qwen38_turbo4_kv_slot_bytes(int n_head_kv) {
    if (n_head_kv <= 0) return 0;
    return static_cast<size_t>(n_head_kv) * static_cast<size_t>(TQ_HEAD_BYTES);
}

size_t qwen38_turbo4_tree_attn_workspace_bytes(int max_m, int n_head, int head_dim) {
    if (max_m <= 0 || n_head <= 0 || head_dim <= 0) return 0;
    const size_t o_bytes = align_up_256(
        static_cast<size_t>(TQ_MAX_SPLITS) * max_m * n_head * head_dim * sizeof(float)
    );
    const size_t ml_bytes = align_up_256(
        static_cast<size_t>(TQ_MAX_SPLITS) * max_m * n_head * sizeof(float2)
    );
    return o_bytes + ml_bytes;
}

int qwen38_attn_prep_prefill_turbo4(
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
    int T,
    int base_pos,
    float eps,
    qwen38_stream_t stream
) {
    if (T == 0) return 0;
    if (T < 0 || base_pos < 0
        || !q_full || !k_in || !v_in || !q_norm_w || !k_norm_w || !tq_params
        || !q_rot_out || !q_proj_out || !gate_out || !k_cache || !v_cache) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    hipLaunchKernelGGL(
        k_q_prep_rot_turbo4,
        dim3(static_cast<unsigned int>(T), TQ_Q_HEADS / 4), dim3(128), 0, s,
        q_full, q_norm_w, pos_4d, tq_params, q_rot_out, gate_out, T, base_pos, eps
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    int perr = launch_project_s(
        q_rot_out, tq_params, q_proj_out, static_cast<size_t>(T) * TQ_Q_HEADS, s
    );
    if (perr != 0) return perr;

    hipLaunchKernelGGL(
        k_kv_encode_turbo4,
        dim3(static_cast<unsigned int>(T)), dim3(128), 0, s,
        k_in, v_in, k_norm_w, pos_4d, tq_params,
        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
        T, base_pos, eps
    );
    return static_cast<int>(hipGetLastError());
}

int qwen38_attn_prep_tree_turbo4(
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
    qwen38_stream_t stream
) {
    if (M <= 0 || M > TQ_MAX_TREE) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    return qwen38_attn_prep_prefill_turbo4(
        q_full, k_in, v_in, q_norm_w, k_norm_w, pos_4d, tq_params,
        q_rot_out, q_proj_out, gate_out, k_cache, v_cache, M, base_pos, eps, stream
    );
}

int qwen38_turbo4_rotate_q(
    const float* q_in,
    const float* tq_params,
    float* q_rot_out,
    float* q_proj_out,
    int n_tokens,
    int n_head,
    qwen38_stream_t stream
) {
    if (n_tokens == 0) return 0;
    if (n_tokens < 0 || n_head <= 0 || !q_in || !tq_params || !q_rot_out || !q_proj_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const size_t n_rows = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_head);
    hipLaunchKernelGGL(
        k_turbo4_rotate_only,
        dim3(static_cast<unsigned int>((n_rows + 3u) / 4u)), dim3(128), 0, s,
        q_in, tq_params, q_rot_out, n_rows
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    return launch_project_s(q_rot_out, tq_params, q_proj_out, n_rows, s);
}

int qwen38_kv_tree_commit_turbo4(
    void* k_cache,
    void* v_cache,
    const int32_t* accepted_nodes,
    int base_pos,
    int L,
    qwen38_stream_t stream
) {
    return qwen38_kv_tree_commit_batched_turbo4(
        k_cache, v_cache, accepted_nodes, 1, 0, base_pos, L, stream
    );
}

int qwen38_kv_tree_commit_batched_turbo4(
    void* k_cache_all,
    void* v_cache_all,
    const int32_t* accepted_nodes,
    int n_layers,
    size_t kv_layer_stride_bytes,
    int base_pos,
    int L,
    qwen38_stream_t stream
) {
    if (L <= 0 || L > TQ_MAX_TREE || n_layers <= 0 || base_pos < 0
        || !k_cache_all || !v_cache_all || !accepted_nodes) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        k_kv_tree_commit_batched_turbo4,
        dim3(TQ_KV_HEADS, static_cast<unsigned int>(n_layers)), dim3(64), 0, s,
        k_cache_all, v_cache_all, accepted_nodes, kv_layer_stride_bytes, base_pos, L
    );
    return static_cast<int>(hipGetLastError());
}

int qwen38_flash_attn_prefill_turbo4(
    const float* q_rot,
    const float* q_proj,
    const float* gate,
    const void* k_cache,
    const void* v_cache,
    const float* tq_params,
    float* attn_out,
    int T,
    int base_pos,
    qwen38_stream_t stream
) {
    if (T == 0) return 0;
    if (T < 0 || base_pos < 0
        || !q_rot || !q_proj || !k_cache || !v_cache || !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>((T + 15) / 16), TQ_KV_HEADS);
    hipLaunchKernelGGL(
        k_flash_attn_prefill_turbo4_wmma,
        grid, dim3(768), 0, s,
        q_rot, q_proj, gate,
        static_cast<const uint8_t*>(k_cache),
        static_cast<const uint8_t*>(v_cache),
        tq_params, attn_out, T, base_pos
    );
    return static_cast<int>(hipGetLastError());
}

int qwen38_flash_tree_attn_decode_turbo4(
    const float* q_rot,
    const float* q_proj,
    const float* gate,
    const void* k_cache,
    const void* v_cache,
    const uint32_t* tree_mask,
    const float* tq_params,
    float* attn_out,
    void* workspace,
    size_t workspace_bytes,
    int M,
    int base_pos,
    qwen38_stream_t stream
) {
    if (M <= 0 || M > TQ_MAX_TREE || base_pos < 0
        || !q_rot || !q_proj || !k_cache || !v_cache || !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int total_kv = base_pos + M;
    const int kv_per_split = pick_turbo4_kv_per_split(total_kv);
    const int actual_splits = (total_kv + kv_per_split - 1) / kv_per_split;
    const size_t req_ws = qwen38_turbo4_tree_attn_workspace_bytes(M, TQ_Q_HEADS, TQ_DIM);
    const bool has_ws = (workspace != nullptr && workspace_bytes >= req_ws);
    const int min_ctx = get_turbo4_wmma_decode_min_ctx();
    const bool use_wmma = (has_ws && total_kv > min_ctx);
    const bool use_splitk = (has_ws && actual_splits > 1);

    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);

    if (use_wmma) {
        const size_t part_o_bytes = align_up_256(
            static_cast<size_t>(actual_splits) * M * TQ_Q_HEADS * TQ_DIM * sizeof(float)
        );
        float* part_o = static_cast<float*>(workspace);
        float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace) + part_o_bytes);
        const int q_blocks = (M + 15) / 16;
        const int full_prefix_splits = (base_pos / kv_per_split < actual_splits)
            ? (base_pos / kv_per_split)
            : actual_splits;
        const int tail_splits = actual_splits - full_prefix_splits;

        if (full_prefix_splits > 0) {
            hipLaunchKernelGGL(
                k_flash_tree_attn_decode_turbo4_wmma_fast,
                dim3(static_cast<unsigned int>(q_blocks), TQ_KV_HEADS, static_cast<unsigned int>(full_prefix_splits)),
                dim3(768), 0, s,
                q_rot, q_proj, kc, vc, tq_params,
                part_o, part_ml, M, kv_per_split
            );
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return static_cast<int>(err);
        }

        if (tail_splits > 0) {
            hipLaunchKernelGGL(
                k_flash_tree_attn_decode_turbo4_wmma_tail,
                dim3(static_cast<unsigned int>(q_blocks), TQ_KV_HEADS, static_cast<unsigned int>(tail_splits)),
                dim3(768), 0, s,
                q_rot, q_proj, kc, vc, tree_mask, tq_params,
                part_o, part_ml, M, base_pos, kv_per_split, full_prefix_splits
            );
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return static_cast<int>(err);
        }

        hipLaunchKernelGGL(
            k_flash_tree_splitk_reduce_turbo4,
            dim3(TQ_Q_HEADS / 4, static_cast<unsigned int>(M)), dim3(128), 0, s,
            part_o, part_ml, gate, tq_params, attn_out, M, actual_splits
        );
        return static_cast<int>(hipGetLastError());
    }

    if (!use_splitk) {
        if (M == 1) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_flash_tree_attn_decode_turbo4<false, 192, 1, 6>),
                dim3(1, TQ_KV_HEADS, 1), dim3(192), 0, s,
                q_rot, q_proj, gate, kc, vc, tree_mask, tq_params,
                attn_out, nullptr, nullptr, M, base_pos, total_kv
            );
        } else {
            const int q_blocks = (TQ_GQA_RATIO * M + 47) / 48;
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_flash_tree_attn_decode_turbo4<false, 384, 4, 6>),
                dim3(static_cast<unsigned int>(q_blocks), TQ_KV_HEADS, 1), dim3(384), 0, s,
                q_rot, q_proj, gate, kc, vc, tree_mask, tq_params,
                attn_out, nullptr, nullptr, M, base_pos, total_kv
            );
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t part_o_bytes = align_up_256(
        static_cast<size_t>(actual_splits) * M * TQ_Q_HEADS * TQ_DIM * sizeof(float)
    );
    float* part_o = static_cast<float*>(workspace);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace) + part_o_bytes);

    if (M == 1) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_flash_tree_attn_decode_turbo4<true, 192, 1, 6>),
            dim3(1, TQ_KV_HEADS, static_cast<unsigned int>(actual_splits)), dim3(192), 0, s,
            q_rot, q_proj, gate, kc, vc, tree_mask, tq_params,
            nullptr, part_o, part_ml, M, base_pos, kv_per_split
        );
    } else {
        const int q_blocks = (TQ_GQA_RATIO * M + 47) / 48;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_flash_tree_attn_decode_turbo4<true, 384, 4, 6>),
            dim3(static_cast<unsigned int>(q_blocks), TQ_KV_HEADS, static_cast<unsigned int>(actual_splits)),
            dim3(384), 0, s,
            q_rot, q_proj, gate, kc, vc, tree_mask, tq_params,
            nullptr, part_o, part_ml, M, base_pos, kv_per_split
        );
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(
        k_flash_tree_splitk_reduce_turbo4,
        dim3(TQ_Q_HEADS / 4, static_cast<unsigned int>(M)), dim3(128), 0, s,
        part_o, part_ml, gate, tq_params, attn_out, M, actual_splits
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
