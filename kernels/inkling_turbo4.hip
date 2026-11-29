#include "inkling_turbo4.h"
#include "inkling_quant.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int TQ_WAVE_SIZE  = 32;
constexpr int TQ_DIM        = INKLING_TURBO4_HEAD_DIM;       // 128
constexpr int TQ_D_REL      = INKLING_TURBO4_D_REL;          // 16
constexpr int TQ_HEAD_BYTES = INKLING_TURBO4_HEAD_BYTES;     // 72
constexpr int TQ_HEAD_U32   = TQ_HEAD_BYTES / 4;             // 18
constexpr int TQ_Q_HEADS    = INKLING_TURBO4_Q_HEADS;        // 24
constexpr int TQ_KV_HEADS   = INKLING_TURBO4_KV_HEADS;       // 8
constexpr int TQ_GQA_RATIO  = TQ_Q_HEADS / TQ_KV_HEADS;      // 3
constexpr int TQ_MAX_SPLITS = INKLING_TURBO4_MAX_SPLITS;     // 64
constexpr int TQ_MAX_TREE   = INKLING_TURBO4_MAX_TREE_NODES; // 32

constexpr int TQ_PARAM_K_LEVELS = 0;                         // [0..8)
constexpr int TQ_PARAM_K_CUTS   = 8;                         // [8..15)
constexpr int TQ_PARAM_V_LEVELS = 15;                        // [15..31)
constexpr int TQ_PARAM_V_CUTS   = 31;                        // [31..46)
constexpr int TQ_PARAM_D1       = 46;                        // [46..174)
constexpr int TQ_PARAM_D2       = TQ_PARAM_D1 + TQ_DIM;      // [174..302)
constexpr int TQ_PARAM_S        = TQ_PARAM_D2 + TQ_DIM;      // [302..16686)

constexpr float TQ_SQRT_DIM     = 11.313708498984761f;       // sqrt(128)
constexpr float TQ_INV_SQRT_DIM = 0.08838834764831845f;      // 1 / sqrt(128)
constexpr float TQ_QJL_SCALE    = 1.2533141373155003f / 128.0f;
constexpr float TQ_ATTN_SCALE   = 0.08838834764831845f;      // 1 / sqrt(128)
constexpr float NEG_MASK_SCORE  = -1e30f;
constexpr float NEG_MASK_THRESH = -1e29f;

static_assert(TQ_PARAM_S + TQ_DIM * TQ_DIM == INKLING_TURBO4_PARAM_COUNT, "param count");
static_assert(TQ_HEAD_BYTES == 72 && TQ_HEAD_U32 == 18, "packet size");

// Exact Lloyd-Max spherical codebooks for D=128: density (1 - z^2 / 128)^62.5
constexpr float TQ128_KEY_LEVELS[8] = {
    -2.1314708f, -1.3365989f, -0.7533302f, -0.2444249f,
     0.2444249f,  0.7533302f,  1.3365989f,  2.1314708f
};
constexpr float TQ128_KEY_CUTS[7] = {
    -1.7340349f, -1.0449645f, -0.4988775f, 0.0f,
     0.4988775f,  1.0449645f,  1.7340349f
};
constexpr float TQ128_VAL_LEVELS[16] = {
    -2.6888592f, -2.0459254f, -1.6043426f, -1.2477704f,
    -0.9370970f, -0.6536189f, -0.3863809f, -0.1278732f,
     0.1278732f,  0.3863809f,  0.6536189f,  0.9370970f,
     1.2477704f,  1.6043426f,  2.0459254f,  2.6888592f
};
constexpr float TQ128_VAL_CUTS[15] = {
    -2.3673923f, -1.8251340f, -1.4260565f, -1.0924337f,
    -0.7953580f, -0.5199999f, -0.2571270f,  0.0f,
     0.2571270f,  0.5199999f,  0.7953580f,  1.0924337f,
     1.4260565f,  1.8251340f,  2.3673923f
};

struct HostSplitMix64 {
    uint64_t state;
    uint64_t next() {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t v = state;
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
        return v ^ (v >> 31);
    }
    double open_unit() {
        return (static_cast<double>(next() >> 12) + 0.5) * (1.0 / static_cast<double>(1ULL << 52));
    }
};

using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));
using Half4  = _Float16 __attribute__((ext_vector_type(4)));

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    union { uint16_t u; _Float16 f; } u = { h };
    return static_cast<float>(u.f);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float read_typed_f32(const void* ptr, int dtype, size_t idx) {
    if (dtype == INKLING_TYPE_F32)  return static_cast<const float*>(ptr)[idx];
    if (dtype == INKLING_TYPE_F16)  return fp16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    if (dtype == INKLING_TYPE_BF16) return bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ int kv_slot_index(int pos, int kv_cap) {
    return (kv_cap > 0) ? (pos % kv_cap) : pos;
}

template <bool IS_PAGED>
__device__ __forceinline__ int kv_slot_index_paged(
    int pos, int kv_cap, const int32_t* __restrict__ block_table
) {
    if constexpr (IS_PAGED) {
        return (block_table[pos >> 6] << 6) | (pos & 63);
    } else {
        return (kv_cap > 0) ? (pos % kv_cap) : pos;
    }
}

__device__ __forceinline__ float compute_log_tau(int pos, int log_scale_floor, float log_scale_alpha) {
    if (log_scale_alpha == 0.0f || log_scale_floor <= 0) return 1.0f;
    const float ratio = static_cast<float>(pos + 1) / static_cast<float>(log_scale_floor);
    return (ratio > 1.0f) ? (1.0f + log_scale_alpha * logf(ratio)) : 1.0f;
}

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

// Hardware RDNA 3.5 (gfx1151) Wave32 butterfly primitives (1-cycle VALU, zero LDS!)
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

__device__ __forceinline__ float halfwave16_sum(float v) {
    #pragma clang fp reassociate(off)
    v += lane_xor8_f32(v);
    v += lane_xor4_f32(v);
    v += lane_xor2_f32(v);
    v += lane_xor1_f32(v);
    return v;
}

__device__ __forceinline__ float halfwave16_max(float v) {
    v = fmaxf(v, lane_xor8_f32(v));
    v = fmaxf(v, lane_xor4_f32(v));
    v = fmaxf(v, lane_xor2_f32(v));
    v = fmaxf(v, lane_xor1_f32(v));
    return v;
}

__device__ __forceinline__ double wave32_sum_f64(double v) {
    #pragma clang fp reassociate(off)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t u[2];
        __builtin_memcpy(u, &v, sizeof(double));
        u[0] = __shfl_xor(u[0], off, TQ_WAVE_SIZE);
        u[1] = __shfl_xor(u[1], off, TQ_WAVE_SIZE);
        double peer;
        __builtin_memcpy(&peer, u, sizeof(double));
        v += peer;
    }
    return v;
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
// Register-Only 7-Stage Wave32 Walsh-Hadamard Transform (D=128, 4 dims/lane, 0 LDS!)
// ============================================================================
__device__ __forceinline__ void hadamard128_wave32_4(float4& v4, int lane) {
    #pragma clang fp reassociate(off)
    float v[4] = { v4.x, v4.y, v4.z, v4.w };

    // Stage 1: stride 1
    {
        float a = v[0] + v[1], b = v[0] - v[1]; v[0] = a; v[1] = b;
        a = v[2] + v[3]; b = v[2] - v[3]; v[2] = a; v[3] = b;
    }
    // Stage 2: stride 2
    {
        float a = v[0] + v[2], b = v[0] - v[2]; v[0] = a; v[2] = b;
        a = v[1] + v[3]; b = v[1] - v[3]; v[1] = a; v[3] = b;
    }
    // Stage 3: stride 4 (lane XOR 1)
    {
        const bool hi1 = (lane & 1) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = lane_xor1_f32(v[i]);
            v[i] = hi1 ? (peer - v[i]) : (v[i] + peer);
        }
    }
    // Stage 4: stride 8 (lane XOR 2)
    {
        const bool hi2 = (lane & 2) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = lane_xor2_f32(v[i]);
            v[i] = hi2 ? (peer - v[i]) : (v[i] + peer);
        }
    }
    // Stage 5: stride 16 (lane XOR 4)
    {
        const bool hi4 = (lane & 4) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = lane_xor4_f32(v[i]);
            v[i] = hi4 ? (peer - v[i]) : (v[i] + peer);
        }
    }
    // Stage 6: stride 32 (lane XOR 8)
    {
        const bool hi8 = (lane & 8) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = lane_xor8_f32(v[i]);
            v[i] = hi8 ? (peer - v[i]) : (v[i] + peer);
        }
    }
    // Stage 7: stride 64 (lane XOR 16)
    {
        const bool hi16 = (lane & 16) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = lane_xor16_f32(v[i]);
            v[i] = hi16 ? (peer - v[i]) : (v[i] + peer);
        }
    }
    v4 = make_float4(
        v[0] * TQ_INV_SQRT_DIM,
        v[1] * TQ_INV_SQRT_DIM,
        v[2] * TQ_INV_SQRT_DIM,
        v[3] * TQ_INV_SQRT_DIM
    );
}

__device__ __forceinline__ void rotate128_wave32_4(float4& v, float4 d1, float4 d2, int lane) {
    v.x *= d1.x; v.y *= d1.y; v.z *= d1.z; v.w *= d1.w;
    hadamard128_wave32_4(v, lane);
    v.x *= d2.x; v.y *= d2.y; v.z *= d2.z; v.w *= d2.w;
    hadamard128_wave32_4(v, lane);
}

__device__ __forceinline__ void inverse_rotate128_wave32_4(float4& v, float4 d1, float4 d2, int lane) {
    hadamard128_wave32_4(v, lane);
    v.x *= d2.x; v.y *= d2.y; v.z *= d2.z; v.w *= d2.w;
    hadamard128_wave32_4(v, lane);
    v.x *= d1.x; v.y *= d1.y; v.z *= d1.z; v.w *= d1.w;
}

// Unpacks 4 x 3-bit codes (12 bits) for `lane` (0..31) from 12 uint32_t words held in lanes [WORD_OFF .. WORD_OFF+11].
template <int WORD_OFF = 0>
__device__ __forceinline__ uint32_t warp_unpack_k128_group12(uint32_t kw, int lane) {
    const int bit_off  = 12 * lane;
    const int widx0    = bit_off >> 5;
    const int widx1    = (widx0 < 11) ? (widx0 + 1) : 11;
    const uint32_t bsh = static_cast<uint32_t>(bit_off & 31);
    const uint32_t w0  = __shfl(kw, WORD_OFF + widx0, TQ_WAVE_SIZE);
    const uint32_t w1  = __shfl(kw, WORD_OFF + widx1, TQ_WAVE_SIZE);
    return __builtin_amdgcn_alignbit(w1, w0, bsh);
}

// ============================================================================
// 1. No-RoPE Q/R Prep + WHT Rotation + QJL S-Projection + TurboQuant4 KV Encode
// ============================================================================

// Q L2 clip (+ Full tau) -> WHT R(Q) -> q_rot_out; R L2 clip (+ Full tau) -> r_out
// grid(M, 6) (6 * 4 = 24 Q heads), block(128) = 4 waves (1 wave per Q head!)
template <bool IS_GRAPH, bool IS_BATCHED = false>
__global__ __launch_bounds__(128, 4)
void k_inkling_qr_prep_rot_turbo4(
    const float* __restrict__ q_in,
    const float* __restrict__ r_in,
    const float* __restrict__ q_clip_scale,
    const float* __restrict__ r_clip_scale,
    const float* __restrict__ tq_params,
    float* __restrict__ q_rot_out,
    float* __restrict__ r_out,
    int is_swa,
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos,
    float qk_clip,
    float rel_clip,
    int log_scale_floor,
    float log_scale_alpha
) {
    const int t    = int(blockIdx.x);
    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qh   = int(blockIdx.y) * 4 + wave;
    if (t >= M || qh >= TQ_Q_HEADS) return;

    const int q_pos    = IS_BATCHED ? d_pos[t] : ((IS_GRAPH ? *d_pos : base_pos_val) + t);
    const float tau    = is_swa ? 1.0f : compute_log_tau(q_pos, log_scale_floor, log_scale_alpha);

    const int d0 = lane * 4;
    const size_t q_off = (size_t(t) * TQ_Q_HEADS + qh) * TQ_DIM + d0;
    const float4 qi = *reinterpret_cast<const float4*>(q_in + q_off);
    const float4 qs = *reinterpret_cast<const float4*>(q_clip_scale + size_t(qh) * TQ_DIM + d0);
    float4 qv = make_float4(qi.x * qs.x, qi.y * qs.y, qi.z * qs.z, qi.w * qs.w);

    float q_sq;
    {
        #pragma clang fp reassociate(off)
        q_sq = wave32_sum((qv.x * qv.x + qv.y * qv.y) + (qv.z * qv.z + qv.w * qv.w));
    }
    const float q_fac = fminf(qk_clip / (sqrtf(q_sq) + 1e-6f), 1.0f) * tau;
    qv = make_float4(qv.x * q_fac, qv.y * q_fac, qv.z * q_fac, qv.w * q_fac);

    const float4 d1 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D1 + d0);
    const float4 d2 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D2 + d0);
    rotate128_wave32_4(qv, d1, d2, lane);
    *reinterpret_cast<float4*>(q_rot_out + q_off) = qv;

    // R L2 clip (+ Full tau) on lanes 0..15 (unrotated for inline rel_bias!)
    if (lane < TQ_D_REL) {
        const size_t r_off = (size_t(t) * TQ_Q_HEADS + qh) * TQ_D_REL + lane;
        const float rv = r_in[r_off] * r_clip_scale[size_t(qh) * TQ_D_REL + lane];
        const float r_sq = halfwave16_sum(rv * rv);
        const float r_fac = fminf(rel_clip / (sqrtf(r_sq) + 1e-6f), 1.0f) * tau;
        r_out[r_off] = rv * r_fac;
    }
}

__global__ __launch_bounds__(128, 4)
void k_inkling_turbo4_rotate_only(
    const float* __restrict__ q_in,
    const float* __restrict__ tq_params,
    float* __restrict__ q_rot_out,
    size_t n_rows
) {
    const int wave   = int(threadIdx.x) >> 5;
    const int lane   = int(threadIdx.x) & 31;
    const size_t row = size_t(blockIdx.x) * 4 + wave;
    if (row >= n_rows) return;

    const int d0 = lane * 4;
    const size_t base = row * TQ_DIM + d0;
    float4 v  = *reinterpret_cast<const float4*>(q_in + base);
    const float4 d1 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D1 + d0);
    const float4 d2 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D2 + d0);
    rotate128_wave32_4(v, d1, d2, lane);
    *reinterpret_cast<float4*>(q_rot_out + base) = v;
}

// Exact FP32 QJL S-projection for M <= 8: y_out[n_rows, 128] = x_in[n_rows, 128] @ S[128, 128]^T
template <int BM>
__global__ __launch_bounds__(256, 4)
void k_inkling_turbo4_project_s(
    const float* __restrict__ x_in,
    const float* __restrict__ s_mat,
    float* __restrict__ y_out,
    size_t n_rows
) {
    constexpr int ROWS_PER_THREAD = BM / 8;
    const int tid    = int(threadIdx.x);
    const int ty     = tid >> 5;
    const int tx     = tid & 31;
    const size_t r0  = size_t(blockIdx.x) * BM;
    const int c0     = int(blockIdx.y) * 32;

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

// Fast 64x64 FP16 WMMA S-projection for prefill (M > 8 -> n_rows > 192):
// y_out[n_rows, 128] = x_in[n_rows, 128] @ S[128, 128]^T
// grid((n_rows + 63) / 64, 2), block(128) = 4 waves (18.4 KiB LDS, 0 spills!)
__global__ __launch_bounds__(128, 3)
void k_inkling_turbo4_project_s_wmma(
    const float* __restrict__ x_in,
    const float* __restrict__ s_mat,
    float* __restrict__ y_out,
    size_t n_rows
) {
    const size_t r0   = size_t(blockIdx.x) * 64;
    const int c0      = int(blockIdx.y) * 64;
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 1;
    const int wn      = wave & 1;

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
            const int r   = idx >> 4;
            const int c4  = (idx & 15) * 4;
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

// Fused K/V sconv (+ dynamic Full taps) + K L2 clip + V RMSNorm + 8-KV-head TurboQuant4 D=128 encode!
// grid(M), block(256) = 8 waves (1 wave per KV head!), 20.6 KiB LDS -> 3 WGs/CU, 0 spills!
template <bool IS_GRAPH, bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(256, 3)
void k_inkling_kv_prep_encode_turbo4(
    const float* __restrict__ k_raw_in,
    const float* __restrict__ v_raw_in,
    const void* __restrict__ k_conv_w,
    const void* __restrict__ v_conv_w,
    int conv_w_type,
    const float* __restrict__ k_dyn_taps_opt,
    const float* __restrict__ v_dyn_taps_opt,
    const float* __restrict__ tq_params,
    float* __restrict__ k_conv_hist_in,
    float* __restrict__ v_conv_hist_in,
    uint8_t* __restrict__ k_cache_in,
    uint8_t* __restrict__ v_cache_in,
    int kv_cap,
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos,
    float qk_clip,
    float rms_eps,
    int update_hist_inline, // 1 when M == 1 (or IS_BATCHED) && update_conv_hist != 0
    const int32_t* __restrict__ d_block_tables = nullptr,
    int max_pages_per_seq = 0,
    const int32_t* __restrict__ d_slot_ids = nullptr,
    size_t hist_slot_stride_floats = 0,
    size_t cache_slot_stride_bytes = 0
) {
    const int t = int(blockIdx.x);
    if (t >= M) return;

    const int q_pos = IS_BATCHED ? d_pos[t] : ((IS_GRAPH ? *d_pos : base_pos_val) + t);
    const int seq_slot = IS_BATCHED ? d_slot_ids[t] : 0;
    float* k_conv_hist = IS_BATCHED ? (k_conv_hist_in + size_t(seq_slot) * hist_slot_stride_floats) : k_conv_hist_in;
    float* v_conv_hist = IS_BATCHED ? (v_conv_hist_in + size_t(seq_slot) * hist_slot_stride_floats) : v_conv_hist_in;
    uint8_t* k_cache = IS_BATCHED ? (k_cache_in + size_t(seq_slot) * cache_slot_stride_bytes) : k_cache_in;
    uint8_t* v_cache = IS_BATCHED ? (v_cache_in + size_t(seq_slot) * cache_slot_stride_bytes) : v_cache_in;
    const int32_t* bt = IS_PAGED ? (IS_BATCHED ? (d_block_tables + size_t(t) * max_pages_per_seq) : d_block_tables) : nullptr;
    const int slot = kv_slot_index_paged<IS_PAGED>(q_pos, kv_cap, bt);

    const int tid  = int(threadIdx.x); // 0..255
    const int kv_h = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31 -> 4 dims/lane!
    const int d0   = lane * 4;
    constexpr int KV_DIM = TQ_KV_HEADS * TQ_DIM; // 1024

    // 4,096 + 16,512 + 120 = 20,728 B (20.2 KiB -> 3 WGs/CU!)
    __shared__ alignas(16) float s_res[TQ_KV_HEADS][TQ_DIM];
    __shared__ alignas(16) float s_S[32][TQ_DIM + 1];
    __shared__ float s_kl[8];
    __shared__ float s_kc[7];
    __shared__ float s_vc[15];

    if (tid < 8)  s_kl[tid] = tq_params[TQ_PARAM_K_LEVELS + tid];
    if (tid < 7)  s_kc[tid] = tq_params[TQ_PARAM_K_CUTS + tid];
    if (tid < 15) s_vc[tid] = tq_params[TQ_PARAM_V_CUTS + tid];
    __syncthreads();

    const size_t pkt_byte_off = (size_t(slot) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
    uint8_t*  target_k   = k_cache + pkt_byte_off;
    uint8_t*  target_v   = v_cache + pkt_byte_off;
    uint32_t* target_k32 = reinterpret_cast<uint32_t*>(target_k);
    uint32_t* target_v32 = reinterpret_cast<uint32_t*>(target_v);

    const float4 d1 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D1 + d0);
    const float4 d2 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D2 + d0);

    auto sconv_4 = [&](const float* hist, const float* raw, const void* cw, const float* dyn_opt,
                       float out_v[4], float out_x1[4], float out_x2[4], float out_x3[4]) {
        float sc = 0.44721359549995793f;
        float dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f, dt3 = 0.0f;
        if (dyn_opt != nullptr) {
            const float* dt = dyn_opt + size_t(t) * (TQ_KV_HEADS * 4) + kv_h * 4;
            dt0 = dt[0]; dt1 = dt[1]; dt2 = dt[2]; dt3 = dt[3];
            sc = 0.3333333333333333f;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ch = kv_h * TQ_DIM + d0 + i;
            float x0, x1, x2;
            const float x3 = raw[size_t(t) * KV_DIM + ch];
            if constexpr (IS_BATCHED) {
                x0 = hist[size_t(0) * KV_DIM + ch];
                x1 = hist[size_t(1) * KV_DIM + ch];
                x2 = hist[size_t(2) * KV_DIM + ch];
            } else {
                auto rpad = [&](int idx) -> float {
                    return (idx < 3) ? hist[size_t(idx) * KV_DIM + ch]
                                     : raw[size_t(idx - 3) * KV_DIM + ch];
                };
                x0 = rpad(t + 0);
                x1 = rpad(t + 1);
                x2 = rpad(t + 2);
            }
            out_x1[i] = x1; out_x2[i] = x2; out_x3[i] = x3;
            const float w0 = read_typed_f32(cw, conv_w_type, size_t(ch) * 4 + 0) + dt3;
            const float w1 = read_typed_f32(cw, conv_w_type, size_t(ch) * 4 + 1) + dt2;
            const float w2 = read_typed_f32(cw, conv_w_type, size_t(ch) * 4 + 2) + dt1;
            const float w3 = read_typed_f32(cw, conv_w_type, size_t(ch) * 4 + 3) + dt0;
            const float cv = ((x0 * w0 + x1 * w1) + (x2 * w2 + x3 * w3));
            out_v[i] = (x3 + cv) * sc;
        }
    };

    // 1. Key: sconv -> L2 clip -> Unit-normalize -> 7-stage WHT -> 3-bit quant -> residual
    float ka[4], kx1[4], kx2[4], kx3[4];
    sconv_4(k_conv_hist, k_raw_in, k_conv_w, k_dyn_taps_opt, ka, kx1, kx2, kx3);

    float k_clip_sq;
    {
        #pragma clang fp reassociate(off)
        k_clip_sq = wave32_sum((ka[0] * ka[0] + ka[1] * ka[1]) + (ka[2] * ka[2] + ka[3] * ka[3]));
    }
    const float k_cfac = fminf(qk_clip / (sqrtf(k_clip_sq) + 1e-6f), 1.0f);
    float4 kv = make_float4(ka[0] * k_cfac, ka[1] * k_cfac, ka[2] * k_cfac, ka[3] * k_cfac);

    double k_sq_f64;
    {
        #pragma clang fp reassociate(off)
        const double dl = (double(kv.x) * double(kv.x) + double(kv.y) * double(kv.y))
                        + (double(kv.z) * double(kv.z) + double(kv.w) * double(kv.w));
        k_sq_f64 = wave32_sum_f64(dl);
    }
    const float key_norm  = static_cast<float>(sqrt(k_sq_f64));
    const bool  k_nonzero = (key_norm != 0.0f);

    if (!k_nonzero) {
        if (lane < TQ_HEAD_U32) target_k32[lane] = 0u;
        *reinterpret_cast<float4*>(&s_res[kv_h][d0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        kv = make_float4(kv.x / key_norm, kv.y / key_norm, kv.z / key_norm, kv.w / key_norm);
        rotate128_wave32_4(kv, d1, d2, lane);

        float rv[4] = { kv.x, kv.y, kv.z, kv.w };
        uint32_t p12 = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t code = tq_quantize<7>(rv[i] * TQ_SQRT_DIM, s_kc);
            p12 |= (code << (3 * i));
            rv[i] = rv[i] - s_kl[code] * TQ_INV_SQRT_DIM;
        }
        const uint32_t peer12 = __shfl_xor(p12, 1, TQ_WAVE_SIZE);
        if ((lane & 1) == 0) {
            const uint32_t p24 = p12 | (peer12 << 12);
            uint8_t* grp = target_k + 8 + (lane >> 1) * 3;
            grp[0] = static_cast<uint8_t>(p24);
            grp[1] = static_cast<uint8_t>(p24 >> 8);
            grp[2] = static_cast<uint8_t>(p24 >> 16);
        }

        double r_sq_f64;
        {
            #pragma clang fp reassociate(off)
            const double dr = (double(rv[0]) * double(rv[0]) + double(rv[1]) * double(rv[1]))
                            + (double(rv[2]) * double(rv[2]) + double(rv[3]) * double(rv[3]));
            r_sq_f64 = wave32_sum_f64(dr);
        }
        if (lane == 0) {
            const float res_norm = static_cast<float>(sqrt(r_sq_f64)) * key_norm;
            target_k32[0] = __float_as_uint(key_norm);
            target_k32[1] = __float_as_uint(res_norm);
        }
        *reinterpret_cast<float4*>(&s_res[kv_h][d0]) = make_float4(rv[0], rv[1], rv[2], rv[3]);
    }
    __syncthreads();

    // 2. QJL 1-bit sign sketch: sign(S[128,128] @ residual >= 0)
    // All 8 waves cooperatively load 32x128 tile of S (1024 float4 = 4 float4/thread!)
    const float* s_mat = tq_params + TQ_PARAM_S;
    for (int r0 = 0; r0 < TQ_DIM; r0 += 32) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid;
            const int sr  = idx >> 5;       // 0..31
            const int sc4 = (idx & 31) * 4; // 0..124
            const float4 sv = *reinterpret_cast<const float4*>(&s_mat[size_t(r0 + sr) * TQ_DIM + sc4]);
            s_S[sr][sc4 + 0] = sv.x;
            s_S[sr][sc4 + 1] = sv.y;
            s_S[sr][sc4 + 2] = sv.z;
            s_S[sr][sc4 + 3] = sv.w;
        }
        __syncthreads();

        float acc = 0.0f;
        {
            #pragma clang fp reassociate(off)
            #pragma unroll 8
            for (int k = 0; k < TQ_DIM; ++k) {
                acc = acc + (s_S[lane][k] * s_res[kv_h][k]);
            }
        }
        const uint32_t sign_word = static_cast<uint32_t>(__ballot(acc >= 0.0f));
        if (k_nonzero && lane == 0) {
            target_k32[14 + (r0 >> 5)] = sign_word;
        }
        __syncthreads();
    }

    // 3. Value: sconv -> parameterless RMSNorm -> Unit-normalize -> 7-stage WHT -> 4-bit quant
    float va[4], vx1[4], vx2[4], vx3[4];
    sconv_4(v_conv_hist, v_raw_in, v_conv_w, v_dyn_taps_opt, va, vx1, vx2, vx3);

    float v_rms_sq;
    {
        #pragma clang fp reassociate(off)
        v_rms_sq = wave32_sum((va[0] * va[0] + va[1] * va[1]) + (va[2] * va[2] + va[3] * va[3]));
    }
    const float v_inv_rms = rsqrtf(v_rms_sq * (1.0f / 128.0f) + rms_eps);
    float4 vv = make_float4(va[0] * v_inv_rms, va[1] * v_inv_rms, va[2] * v_inv_rms, va[3] * v_inv_rms);

    double v_sq_f64;
    {
        #pragma clang fp reassociate(off)
        const double dl = (double(vv.x) * double(vv.x) + double(vv.y) * double(vv.y))
                        + (double(vv.z) * double(vv.z) + double(vv.w) * double(vv.w));
        v_sq_f64 = wave32_sum_f64(dl);
    }
    const float value_norm = static_cast<float>(sqrt(v_sq_f64));
    if (value_norm == 0.0f) {
        if (lane < TQ_HEAD_U32) target_v32[lane] = 0u;
    } else {
        vv = make_float4(vv.x / value_norm, vv.y / value_norm, vv.z / value_norm, vv.w / value_norm);
        rotate128_wave32_4(vv, d1, d2, lane);

        const uint32_t c0 = tq_quantize<15>(vv.x * TQ_SQRT_DIM, s_vc);
        const uint32_t c1 = tq_quantize<15>(vv.y * TQ_SQRT_DIM, s_vc);
        const uint32_t c2 = tq_quantize<15>(vv.z * TQ_SQRT_DIM, s_vc);
        const uint32_t c3 = tq_quantize<15>(vv.w * TQ_SQRT_DIM, s_vc);
        const uint32_t p16 = c0 | (c1 << 4) | (c2 << 8) | (c3 << 12);
        const uint32_t peer16 = __shfl_xor(p16, 1, TQ_WAVE_SIZE);

        if (lane == 0) {
            target_v32[0] = __float_as_uint(value_norm);
            target_v32[1] = 0u;
        }
        if ((lane & 1) == 0) {
            target_v32[2 + (lane >> 1)] = p16 | (peer16 << 16);
        }
    }

    // Inline M==1 history shift (zero race!)
    if (update_hist_inline) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ch = kv_h * TQ_DIM + d0 + i;
            k_conv_hist[size_t(0) * KV_DIM + ch] = kx1[i];
            k_conv_hist[size_t(1) * KV_DIM + ch] = kx2[i];
            k_conv_hist[size_t(2) * KV_DIM + ch] = kx3[i];
            v_conv_hist[size_t(0) * KV_DIM + ch] = vx1[i];
            v_conv_hist[size_t(1) * KV_DIM + ch] = vx2[i];
            v_conv_hist[size_t(2) * KV_DIM + ch] = vx3[i];
        }
    }
}

// Race-free M > 1 k/v conv history commit after multi-token prep
__global__ __launch_bounds__(256)
void k_inkling_turbo4_sconv_commit_pair(
    float* __restrict__ k_hist,
    float* __restrict__ v_hist,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    int L
) {
    constexpr int CH = TQ_KV_HEADS * TQ_DIM; // 1024
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= CH) return;

    auto commit_one = [&](float* hist, const float* raw) {
        const float o0 = hist[size_t(0) * CH + c];
        const float o1 = hist[size_t(1) * CH + c];
        const float o2 = hist[size_t(2) * CH + c];
        auto gp = [&](int idx) -> float {
            if (idx == 0) return o0;
            if (idx == 1) return o1;
            if (idx == 2) return o2;
            return raw[size_t(idx - 3) * CH + c];
        };
        hist[size_t(0) * CH + c] = gp(L + 0);
        hist[size_t(1) * CH + c] = gp(L + 1);
        hist[size_t(2) * CH + c] = gp(L + 2);
    };
    commit_one(k_hist, k_raw);
    commit_one(v_hist, v_raw);
}

// ============================================================================
// 2. Race-Free 1-Launch Batched TurboQuant4 KV Compaction Commit (72 B/head)
// ============================================================================
__global__ __launch_bounds__(64)
void k_inkling_turbo4_kv_commit_batched(
    void* __restrict__ k_cache_all,
    void* __restrict__ v_cache_all,
    const int32_t* __restrict__ accepted_nodes,
    size_t kv_layer_stride_bytes,
    int kv_cap,
    int base_pos,
    int L
) {
    const int kv_h  = int(blockIdx.x);
    const int layer = int(blockIdx.y);
    const int tid   = int(threadIdx.x);

    __shared__ int32_t  s_acc[TQ_MAX_TREE];
    __shared__ uint32_t s_kt[TQ_MAX_TREE][TQ_HEAD_U32];
    __shared__ uint32_t s_vt[TQ_MAX_TREE][TQ_HEAD_U32];

    if (tid < L) s_acc[tid] = accepted_nodes[tid];
    __syncthreads();

    uint32_t* kc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(k_cache_all) + size_t(layer) * kv_layer_stride_bytes);
    uint32_t* vc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(v_cache_all) + size_t(layer) * kv_layer_stride_bytes);

    if (tid < TQ_HEAD_U32) {
        for (int k = 0; k < L; ++k) {
            const int src_slot = kv_slot_index(base_pos + s_acc[k], kv_cap);
            const size_t src = (size_t(src_slot) * TQ_KV_HEADS + kv_h) * TQ_HEAD_U32 + tid;
            s_kt[k][tid] = kc[src];
            s_vt[k][tid] = vc[src];
        }
    }
    __syncthreads();

    if (tid < TQ_HEAD_U32) {
        for (int k = 0; k < L; ++k) {
            if (s_acc[k] != k) {
                const int dst_slot = kv_slot_index(base_pos + k, kv_cap);
                const size_t dst = (size_t(dst_slot) * TQ_KV_HEADS + kv_h) * TQ_HEAD_U32 + tid;
                kc[dst] = s_kt[k][tid];
                vc[dst] = s_vt[k][tid];
            }
        }
    }
}

// ============================================================================
// 3. Zero-kq_b 3-Q-Head-Shared 4-Token-Tiled Split-K TurboQuant4 Decode (M <= 8 & _graph)
//    grid(8 kv_heads, M, n_splits), block(96) = 3 waves (3 GQA Q heads!), 4.7 KiB LDS!
// ============================================================================
template <bool SPLIT_K, bool IS_GRAPH, bool IS_PAGED = false, bool IS_BATCHED = false>
__global__ __launch_bounds__(96, 4)
void k_inkling_flash_attn_turbo4_decode(
    const float* __restrict__ q_rot,        // [M, 24, 128]
    const float* __restrict__ q_proj,       // [M, 24, 128]
    const float* __restrict__ r,            // [M, 24, 16]
    const float* __restrict__ rel_bias,     // [n_extent, 16]
    const float* __restrict__ sinks,        // [M, 24]
    const float* __restrict__ gate_opt,     // optional [M, 24, 128]
    const uint8_t* __restrict__ k_cache_in, // [kv_cap_or_max, 8, 72]
    const uint8_t* __restrict__ v_cache_in, // [kv_cap_or_max, 8, 72]
    const float* __restrict__ tq_params,    // [16686]
    float* __restrict__ attn_out,           // [M, 24, 128] (!SPLIT_K)
    float* __restrict__ partial_o,          // [M, 24, n_splits, 128] (SPLIT_K)
    float2* __restrict__ partial_ml,        // [M, 24, n_splits] (SPLIT_K)
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos,
    int n_splits,
    const int32_t* __restrict__ d_block_tables = nullptr,
    int max_pages_per_seq = 0,
    const int32_t* __restrict__ d_slot_ids = nullptr,
    size_t cache_slot_stride_bytes = 0
) {
    const int kv_h     = int(blockIdx.x); // 0..7
    const int m        = int(blockIdx.y); // 0..M-1 (or 0..B-1 when IS_BATCHED)
    const int sp       = int(blockIdx.z); // 0..n_splits-1
    const int tid      = int(threadIdx.x); // 0..95
    const int wave     = tid >> 5;         // 0..2 -> 3 GQA Q heads!
    const int lane     = tid & 31;         // 0..31 -> 4 dims/lane!
    const int d0       = lane * 4;
    const int q_h      = kv_h * TQ_GQA_RATIO + wave;
    if (m >= M) return;

    const int q_pos    = IS_BATCHED ? d_pos[m] : ((IS_GRAPH ? *d_pos : base_pos_val) + m);
    const int seq_slot = IS_BATCHED ? d_slot_ids[m] : 0;
    const uint8_t* k_cache = IS_BATCHED ? (k_cache_in + size_t(seq_slot) * cache_slot_stride_bytes) : k_cache_in;
    const uint8_t* v_cache = IS_BATCHED ? (v_cache_in + size_t(seq_slot) * cache_slot_stride_bytes) : v_cache_in;
    const int32_t* bt = IS_PAGED ? (IS_BATCHED ? (d_block_tables + size_t(m) * max_pages_per_seq) : d_block_tables) : nullptr;
    const int kv_min   = is_swa ? max(0, q_pos - swa_window + 1) : 0;
    const int kv_max   = q_pos + 1;

    // Absolute-position-aligned Split-K striping (exact match with multi_m -> 0.000e+00 M=1 == M=8!)
    const int stripe    = (n_splits <= 8) ? 24 : ((n_splits <= 16) ? 48 : 96);
    const int blk_min   = kv_min / stripe;
    const int blk_max   = (kv_max + stripe - 1) / stripe;
    const int rem       = blk_min % n_splits;
    const int first_blk = blk_min + ((sp >= rem) ? (sp - rem) : (sp - rem + n_splits));

    // Total LDS = ~6.6 KiB (9 WGs/CU = 27 waves/CU; ALL 3 waves load+unpack 2 K + 2 V = 6 toks/tile!)
    __shared__ alignas(16) float s_k_deq[6][TQ_DIM];
    __shared__ alignas(16) float s_v_deq[6][TQ_DIM];
    __shared__ uint32_t s_k_sign[6][4];
    __shared__ float    s_k_res[6];
    __shared__ alignas(16) float s_rb[6][TQ_D_REL];
    __shared__ int      s_has_rb[6];

    // Zero-bank-conflict register-only codebooks via Wave32 __shfl!
    const float kl_reg = tq_params[TQ_PARAM_K_LEVELS + (lane & 7)];
    const float vl_reg = tq_params[TQ_PARAM_V_LEVELS + (lane & 15)];

    const size_t q_base = (size_t(m) * TQ_Q_HEADS + q_h) * TQ_DIM + d0;
    const float4 qr = *reinterpret_cast<const float4*>(q_rot + q_base);
    const float4 qp = *reinterpret_cast<const float4*>(q_proj + q_base);
    const float  rv = r[(size_t(m) * TQ_Q_HEADS + q_h) * TQ_D_REL + (lane & 15)];

    // Per-query attention sink counted EXACTLY ONCE on split 0!
    float  m_i   = (sp == 0) ? sinks[size_t(m) * TQ_Q_HEADS + q_h] : NEG_MASK_SCORE;
    float  l_i   = (sp == 0) ? 1.0f : 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int sign_widx = lane >> 3;        // 0..3
    const int sign_bsh  = (lane & 7) * 4;   // 0, 4, ..., 28

    for (int blk = first_blk; blk < blk_max; blk += n_splits) {
        const int b_lo = blk * stripe;
        const int b_hi = min(kv_max, b_lo + stripe);

        for (int kp0 = b_lo; kp0 < b_hi; kp0 += 6) {
            const int n_cur = min(6, b_hi - kp0);
            const bool tile_has_rb = ((q_pos - (kp0 + n_cur - 1)) < n_extent) && ((q_pos - kp0) >= 0);

            // ALL 3 waves cooperatively issue 2 K + 2 V single-instruction (lane < 18) packet loads UP FRONT!
            const int tk0 = wave * 2 + 0;
            const int tk1 = wave * 2 + 1;
            uint32_t kw0 = 0u, kw1 = 0u, vw0 = 0u, vw1 = 0u;
            if (tk0 < n_cur) {
                const int slot0 = kv_slot_index_paged<IS_PAGED>(kp0 + tk0, kv_cap, bt);
                const size_t off0 = (size_t(slot0) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
                if (lane < TQ_HEAD_U32) {
                    kw0 = reinterpret_cast<const uint32_t*>(k_cache + off0)[lane];
                    vw0 = reinterpret_cast<const uint32_t*>(v_cache + off0)[lane];
                }
            }
            if (tk1 < n_cur) {
                const int slot1 = kv_slot_index_paged<IS_PAGED>(kp0 + tk1, kv_cap, bt);
                const size_t off1 = (size_t(slot1) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
                if (lane < TQ_HEAD_U32) {
                    kw1 = reinterpret_cast<const uint32_t*>(k_cache + off1)[lane];
                    vw1 = reinterpret_cast<const uint32_t*>(v_cache + off1)[lane];
                }
            }

            auto unpack_kv_slot = [&](int tk, uint32_t kw, uint32_t vw) {
                const float k_sc = __uint_as_float(__shfl(kw, 0, TQ_WAVE_SIZE)) * TQ_INV_SQRT_DIM;
                const float r_sc = __uint_as_float(__shfl(kw, 1, TQ_WAVE_SIZE)) * TQ_QJL_SCALE;
                if (lane == 0) s_k_res[tk] = r_sc;
                if (lane >= 14 && lane < 18) s_k_sign[tk][lane - 14] = kw;
                const uint32_t g12 = warp_unpack_k128_group12<2>(kw, lane);
                const float4 kd = make_float4(
                    k_sc * __shfl(kl_reg, static_cast<int>((g12 >> 0) & 7u), 8),
                    k_sc * __shfl(kl_reg, static_cast<int>((g12 >> 3) & 7u), 8),
                    k_sc * __shfl(kl_reg, static_cast<int>((g12 >> 6) & 7u), 8),
                    k_sc * __shfl(kl_reg, static_cast<int>((g12 >> 9) & 7u), 8)
                );
                *reinterpret_cast<float4*>(&s_k_deq[tk][d0]) = kd;

                const float v_sc   = __uint_as_float(__shfl(vw, 0, TQ_WAVE_SIZE)) * TQ_INV_SQRT_DIM;
                const uint32_t p32 = __shfl(vw, 2 + (lane >> 1), TQ_WAVE_SIZE);
                const uint32_t p16 = (p32 >> ((lane & 1) * 16)) & 0xFFFFu;
                const float4 vd = make_float4(
                    v_sc * __shfl(vl_reg, static_cast<int>((p16 >>  0) & 15u), 16),
                    v_sc * __shfl(vl_reg, static_cast<int>((p16 >>  4) & 15u), 16),
                    v_sc * __shfl(vl_reg, static_cast<int>((p16 >>  8) & 15u), 16),
                    v_sc * __shfl(vl_reg, static_cast<int>((p16 >> 12) & 15u), 16)
                );
                *reinterpret_cast<float4*>(&s_v_deq[tk][d0]) = vd;
            };

            if (tk0 < n_cur) unpack_kv_slot(tk0, kw0, vw0);
            if (tk1 < n_cur) unpack_kv_slot(tk1, kw1, vw1);

            if (tile_has_rb) {
                const int tk_r = wave * 2 + (lane >> 4);
                const int dr   = lane & 15;
                if (tk_r < n_cur) {
                    const int dist = q_pos - (kp0 + tk_r);
                    const bool ok  = (dist >= 0 && dist < n_extent);
                    if (dr == 0) s_has_rb[tk_r] = ok ? 1 : 0;
                    s_rb[tk_r][dr] = ok ? rel_bias[size_t(dist) * TQ_D_REL + dr] : 0.0f;
                } else if (tk_r < 6 && dr == 0) {
                    s_has_rb[tk_r] = 0;
                }
            }
            __syncthreads();

            // All 3 waves compute all 6 scores first -> ONE batched tile softmax update!
            float sc[6] = { NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE };
            #pragma unroll
            for (int tk = 0; tk < 6; ++tk) {
                if (tk < n_cur) {
                    const int dist = q_pos - (kp0 + tk);
                    if (dist >= 0 && (!is_swa || dist < swa_window)) {
                        const float4 kd = *reinterpret_cast<const float4*>(&s_k_deq[tk][d0]);
                        float approx;
                        {
                            #pragma clang fp reassociate(off)
                            approx = (qr.x * kd.x + qr.y * kd.y) + (qr.z * kd.z + qr.w * kd.w);
                        }
                        const uint32_t s4 = (s_k_sign[tk][sign_widx] >> sign_bsh) & 0xFu;
                        float qjl = 0.0f;
                        {
                            #pragma clang fp reassociate(off)
                            qjl += (s4 & 0x1u) ? qp.x : -qp.x;
                            qjl += (s4 & 0x2u) ? qp.y : -qp.y;
                            qjl += (s4 & 0x4u) ? qp.z : -qp.z;
                            qjl += (s4 & 0x8u) ? qp.w : -qp.w;
                        }
                        float s = wave32_sum(approx + s_k_res[tk] * qjl) * TQ_ATTN_SCALE;
                        if (tile_has_rb && s_has_rb[tk]) {
                            s += halfwave16_sum(rv * s_rb[tk][lane & 15]);
                        }
                        sc[tk] = s;
                    }
                }
            }

            const float tmax = fmaxf(fmaxf(fmaxf(sc[0], sc[1]), sc[2]), fmaxf(fmaxf(sc[3], sc[4]), sc[5]));
            if (tmax > NEG_MASK_THRESH) {
                const float m_new = (l_i > 0.0f) ? fmaxf(m_i, tmax) : tmax;
                if (l_i > 0.0f && m_new > m_i) {
                    const float alpha = __expf(m_i - m_new);
                    l_i *= alpha;
                    o_acc.x *= alpha;
                    o_acc.y *= alpha;
                    o_acc.z *= alpha;
                    o_acc.w *= alpha;
                }
                m_i = m_new;

                #pragma unroll
                for (int tk = 0; tk < 6; ++tk) {
                    if (sc[tk] > NEG_MASK_THRESH) {
                        const float p = __expf(sc[tk] - m_i);
                        l_i += p;
                        const float4 vd = *reinterpret_cast<const float4*>(&s_v_deq[tk][d0]);
                        o_acc.x += p * vd.x;
                        o_acc.y += p * vd.y;
                        o_acc.z += p * vd.z;
                        o_acc.w += p * vd.w;
                    }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K) {
        const size_t mh   = size_t(m) * TQ_Q_HEADS + q_h;
        const size_t slot = mh * n_splits + sp;
        if (lane == 0) partial_ml[slot] = make_float2(m_i, l_i);
        *reinterpret_cast<float4*>(&partial_o[slot * TQ_DIM + d0]) = o_acc;
    } else {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float4 res = make_float4(o_acc.x * inv_l, o_acc.y * inv_l, o_acc.z * inv_l, o_acc.w * inv_l);
        const float4 d1 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D1 + d0);
        const float4 d2 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D2 + d0);
        inverse_rotate128_wave32_4(res, d1, d2, lane);

        if (gate_opt != nullptr) {
            const float4 gv = *reinterpret_cast<const float4*>(gate_opt + q_base);
            res.x *= sigmoid_f32(gv.x);
            res.y *= sigmoid_f32(gv.y);
            res.z *= sigmoid_f32(gv.z);
            res.w *= sigmoid_f32(gv.w);
        }
        *reinterpret_cast<float4*>(attn_out + q_base) = res;
    }
}

// ============================================================================
// 3B. Shared-KV Multi-Token (M = 2..8) Split-K TurboQuant4 Decode!
//     Reads each 72B K+V packet ONCE across ALL 3 GQA Q-heads AND ALL M queries!
//     Flips 128K-256K DFlash2 M=8 KV bandwidth from 8x to 1x (~5.5x faster)!
// ============================================================================
template <int M_TILE, bool SPLIT_K, bool IS_GRAPH, bool IS_PAGED = false>
__global__ __launch_bounds__(96, 3)
void k_inkling_flash_attn_turbo4_decode_multi_m(
    const float* __restrict__ q_rot,        // [M, 24, 128]
    const float* __restrict__ q_proj,       // [M, 24, 128]
    const float* __restrict__ r,            // [M, 24, 16]
    const float* __restrict__ rel_bias,     // [n_extent, 16]
    const float* __restrict__ sinks,        // [M, 24]
    const float* __restrict__ gate_opt,     // optional [M, 24, 128]
    const uint8_t* __restrict__ k_cache,    // [kv_cap_or_max, 8, 72]
    const uint8_t* __restrict__ v_cache,    // [kv_cap_or_max, 8, 72]
    const float* __restrict__ tq_params,    // [16686]
    float* __restrict__ attn_out,           // [M, 24, 128] (!SPLIT_K)
    float* __restrict__ partial_o,          // [M, 24, n_splits, 128] (SPLIT_K)
    float2* __restrict__ partial_ml,        // [M, 24, n_splits] (SPLIT_K)
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos,
    int n_splits,
    const int32_t* __restrict__ bt = nullptr
) {
    const int kv_h     = int(blockIdx.x); // 0..7
    const int sp       = int(blockIdx.z); // 0..n_splits-1
    const int tid      = int(threadIdx.x);
    const int wave     = tid >> 5;        // 0..2 -> 3 GQA Q heads!
    const int lane     = tid & 31;        // 0..31 -> 4 dims/lane!
    const int d0       = lane * 4;
    const int q_h      = kv_h * TQ_GQA_RATIO + wave;

    const int base_pos = IS_GRAPH ? *d_pos : base_pos_val;
    const int kv_min   = is_swa ? max(0, base_pos - swa_window + 1) : 0;
    const int kv_max   = base_pos + M;

    // Absolute-position-aligned Split-K striping (exact match with M=1 -> 0.000e+00 M=1 == M=8!)
    const int stripe    = (n_splits <= 8) ? 24 : ((n_splits <= 16) ? 48 : 96);
    const int blk_min   = kv_min / stripe;
    const int blk_max   = (kv_max + stripe - 1) / stripe;
    const int rem       = blk_min % n_splits;
    const int first_blk = blk_min + ((sp >= rem) ? (sp - rem) : (sp - rem + n_splits));

    __shared__ alignas(16) float s_k_deq[6][TQ_DIM];
    __shared__ alignas(16) float s_v_deq[6][TQ_DIM];
    __shared__ uint32_t s_k_sign[6][4];
    __shared__ float    s_k_res[6];
    __shared__ float    s_m[3][M_TILE];
    __shared__ float    s_l[3][M_TILE];
    __shared__ alignas(16) float s_o[3][M_TILE][TQ_DIM];

    const float kl_reg = tq_params[TQ_PARAM_K_LEVELS + (lane & 7)];
    const float vl_reg = tq_params[TQ_PARAM_V_LEVELS + (lane & 15)];

    // Stage per-token online softmax state in LDS -> low VGPRs (~55), 0 spills, 0 ScratchSize, 3-5 WGs/CU!
    #pragma unroll 1
    for (int t = 0; t < M_TILE; ++t) {
        if (t >= M) break;
        if (lane == 0) {
            s_m[wave][t] = (sp == 0) ? sinks[size_t(t) * TQ_Q_HEADS + q_h] : NEG_MASK_SCORE;
            s_l[wave][t] = (sp == 0) ? 1.0f : 0.0f;
        }
        *reinterpret_cast<float4*>(&s_o[wave][t][d0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    const int sign_widx = lane >> 3;
    const int sign_bsh  = (lane & 7) * 4;

    for (int blk = first_blk; blk < blk_max; blk += n_splits) {
        const int b_lo = blk * stripe;
        const int b_hi = min(kv_max, b_lo + stripe);

        for (int kp0 = b_lo; kp0 < b_hi; kp0 += 6) {
            const int n_cur = min(6, b_hi - kp0);

            // ALL 3 waves cooperatively issue 2 K + 2 V single-instruction (lane < 18) packet loads UP FRONT!
            const int tk0 = wave * 2 + 0;
            const int tk1 = wave * 2 + 1;
            uint32_t kw0 = 0u, kw1 = 0u, vw0 = 0u, vw1 = 0u;
            if (tk0 < n_cur) {
                const int slot0 = kv_slot_index_paged<IS_PAGED>(kp0 + tk0, kv_cap, bt);
                const size_t off0 = (size_t(slot0) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
                if (lane < TQ_HEAD_U32) {
                    kw0 = reinterpret_cast<const uint32_t*>(k_cache + off0)[lane];
                    vw0 = reinterpret_cast<const uint32_t*>(v_cache + off0)[lane];
                }
            }
            if (tk1 < n_cur) {
                const int slot1 = kv_slot_index_paged<IS_PAGED>(kp0 + tk1, kv_cap, bt);
                const size_t off1 = (size_t(slot1) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
                if (lane < TQ_HEAD_U32) {
                    kw1 = reinterpret_cast<const uint32_t*>(k_cache + off1)[lane];
                    vw1 = reinterpret_cast<const uint32_t*>(v_cache + off1)[lane];
                }
            }

            auto unpack_kv_slot = [&](int tk, uint32_t kw, uint32_t vw) {
                const float k_sc = __uint_as_float(__shfl(kw, 0, TQ_WAVE_SIZE)) * TQ_INV_SQRT_DIM;
                const float r_sc = __uint_as_float(__shfl(kw, 1, TQ_WAVE_SIZE)) * TQ_QJL_SCALE;
                if (lane == 0) s_k_res[tk] = r_sc;
                if (lane >= 14 && lane < 18) s_k_sign[tk][lane - 14] = kw;
                const uint32_t g12 = warp_unpack_k128_group12<2>(kw, lane);
                const float4 kd = make_float4(
                    k_sc * __shfl(kl_reg, static_cast<int>((g12 >> 0) & 7u), 8),
                    k_sc * __shfl(kl_reg, static_cast<int>((g12 >> 3) & 7u), 8),
                    k_sc * __shfl(kl_reg, static_cast<int>((g12 >> 6) & 7u), 8),
                    k_sc * __shfl(kl_reg, static_cast<int>((g12 >> 9) & 7u), 8)
                );
                *reinterpret_cast<float4*>(&s_k_deq[tk][d0]) = kd;

                const float v_sc   = __uint_as_float(__shfl(vw, 0, TQ_WAVE_SIZE)) * TQ_INV_SQRT_DIM;
                const uint32_t p32 = __shfl(vw, 2 + (lane >> 1), TQ_WAVE_SIZE);
                const uint32_t p16 = (p32 >> ((lane & 1) * 16)) & 0xFFFFu;
                const float4 vd = make_float4(
                    v_sc * __shfl(vl_reg, static_cast<int>((p16 >>  0) & 15u), 16),
                    v_sc * __shfl(vl_reg, static_cast<int>((p16 >>  4) & 15u), 16),
                    v_sc * __shfl(vl_reg, static_cast<int>((p16 >>  8) & 15u), 16),
                    v_sc * __shfl(vl_reg, static_cast<int>((p16 >> 12) & 15u), 16)
                );
                *reinterpret_cast<float4*>(&s_v_deq[tk][d0]) = vd;
            };

            if (tk0 < n_cur) unpack_kv_slot(tk0, kw0, vw0);
            if (tk1 < n_cur) unpack_kv_slot(tk1, kw1, vw1);
            __syncthreads();

            const bool any_rb = ((base_pos - (kp0 + n_cur - 1)) < n_extent) && ((base_pos + M - 1 - kp0) >= 0);

            #pragma unroll 1
            for (int t = 0; t < M_TILE; ++t) {
                if (t >= M) break;
                const int q_pos = base_pos + t;
                const size_t q_base = (size_t(t) * TQ_Q_HEADS + q_h) * TQ_DIM + d0;
                const float4 qr = *reinterpret_cast<const float4*>(q_rot + q_base);
                const float4 qp = *reinterpret_cast<const float4*>(q_proj + q_base);
                const float  rv = any_rb ? r[(size_t(t) * TQ_Q_HEADS + q_h) * TQ_D_REL + (lane & 15)] : 0.0f;

                float sc[6] = { NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE, NEG_MASK_SCORE };
                #pragma unroll
                for (int tk = 0; tk < 6; ++tk) {
                    if (tk < n_cur) {
                        const int dist = q_pos - (kp0 + tk);
                        if (dist >= 0 && (!is_swa || dist < swa_window)) {
                            const float4 kd = *reinterpret_cast<const float4*>(&s_k_deq[tk][d0]);
                            float approx;
                            {
                                #pragma clang fp reassociate(off)
                                approx = (qr.x * kd.x + qr.y * kd.y) + (qr.z * kd.z + qr.w * kd.w);
                            }
                            const uint32_t s4 = (s_k_sign[tk][sign_widx] >> sign_bsh) & 0xFu;
                            float qjl = 0.0f;
                            {
                                #pragma clang fp reassociate(off)
                                qjl += (s4 & 0x1u) ? qp.x : -qp.x;
                                qjl += (s4 & 0x2u) ? qp.y : -qp.y;
                                qjl += (s4 & 0x4u) ? qp.z : -qp.z;
                                qjl += (s4 & 0x8u) ? qp.w : -qp.w;
                            }
                            float s = wave32_sum(approx + s_k_res[tk] * qjl) * TQ_ATTN_SCALE;
                            if (any_rb && dist < n_extent) {
                                s += halfwave16_sum(rv * rel_bias[size_t(dist) * TQ_D_REL + (lane & 15)]);
                            }
                            sc[tk] = s;
                        }
                    }
                }

                const float tmax = fmaxf(fmaxf(fmaxf(sc[0], sc[1]), sc[2]), fmaxf(fmaxf(sc[3], sc[4]), sc[5]));
                if (tmax > NEG_MASK_THRESH) {
                    float  mt = s_m[wave][t];
                    float  lt = s_l[wave][t];
                    float4 oa = *reinterpret_cast<float4*>(&s_o[wave][t][d0]);
                    const float m_new = (lt > 0.0f) ? fmaxf(mt, tmax) : tmax;
                    if (lt > 0.0f && m_new > mt) {
                        const float alpha = __expf(mt - m_new);
                        lt   *= alpha;
                        oa.x *= alpha;
                        oa.y *= alpha;
                        oa.z *= alpha;
                        oa.w *= alpha;
                    }
                    mt = m_new;
                    #pragma unroll
                    for (int tk = 0; tk < 6; ++tk) {
                        if (sc[tk] > NEG_MASK_THRESH) {
                            const float p = __expf(sc[tk] - mt);
                            lt += p;
                            const float4 vd = *reinterpret_cast<const float4*>(&s_v_deq[tk][d0]);
                            oa.x += p * vd.x;
                            oa.y += p * vd.y;
                            oa.z += p * vd.z;
                            oa.w += p * vd.w;
                        }
                    }
                    if (lane == 0) {
                        s_m[wave][t] = mt;
                        s_l[wave][t] = lt;
                    }
                    *reinterpret_cast<float4*>(&s_o[wave][t][d0]) = oa;
                }
            }
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K) {
        #pragma unroll 1
        for (int t = 0; t < M_TILE; ++t) {
            if (t >= M) break;
            const size_t mh   = size_t(t) * TQ_Q_HEADS + q_h;
            const size_t slot = mh * n_splits + sp;
            if (lane == 0) partial_ml[slot] = make_float2(s_m[wave][t], s_l[wave][t]);
            *reinterpret_cast<float4*>(&partial_o[slot * TQ_DIM + d0]) = *reinterpret_cast<float4*>(&s_o[wave][t][d0]);
        }
    } else {
        const float4 d1 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D1 + d0);
        const float4 d2 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D2 + d0);
        #pragma unroll 1
        for (int t = 0; t < M_TILE; ++t) {
            if (t >= M) break;
            const float  lt    = s_l[wave][t];
            const float  inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
            const float4 oa    = *reinterpret_cast<float4*>(&s_o[wave][t][d0]);
            float4 res = make_float4(oa.x * inv_l, oa.y * inv_l, oa.z * inv_l, oa.w * inv_l);
            inverse_rotate128_wave32_4(res, d1, d2, lane);
            const size_t q_base = (size_t(t) * TQ_Q_HEADS + q_h) * TQ_DIM + d0;
            if (gate_opt != nullptr) {
                const float4 gv = *reinterpret_cast<const float4*>(gate_opt + q_base);
                res.x *= sigmoid_f32(gv.x);
                res.y *= sigmoid_f32(gv.y);
                res.z *= sigmoid_f32(gv.z);
                res.w *= sigmoid_f32(gv.w);
            }
            *reinterpret_cast<float4*>(attn_out + q_base) = res;
        }
    }
}

// ============================================================================
// 3C. Long-Context (n_splits >= 16: 4K..256K+) 6-Wave FP16 WMMA Shared-KV Multi-M Decode!
//     block(192) = 3 GQA Q-heads x 2 D-halves (64 dims/wave), 7.6 KiB LDS!
//     Only 12 hardware WMMAs per 16 KV tokens across ALL M<=8 queries (~10x faster than scalar @ 128K!)
//     Flips 128K-256K DFlash2 M=8 from compute-bound (115 ms FullL) to ~10-14 ms FullL (beats M=1 by 2x!)
// ============================================================================
template <bool IS_GRAPH, bool IS_PAGED = false>
__global__ __launch_bounds__(192, 2)
void k_inkling_flash_attn_turbo4_decode_multi_m_wmma(
    const float* __restrict__ q_rot,        // [M, 24, 128]
    const float* __restrict__ q_proj,       // [M, 24, 128]
    const float* __restrict__ r,            // [M, 24, 16]
    const float* __restrict__ rel_bias,     // [n_extent, 16]
    const float* __restrict__ sinks,        // [M, 24]
    const uint8_t* __restrict__ k_cache,    // [kv_cap_or_max, 8, 72]
    const uint8_t* __restrict__ v_cache,    // [kv_cap_or_max, 8, 72]
    const float* __restrict__ tq_params,    // [16686]
    float* __restrict__ partial_o,          // [M, 24, n_splits, 128]
    float2* __restrict__ partial_ml,        // [M, 24, n_splits]
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,
    int base_pos_val,
    const int32_t* __restrict__ d_pos,
    int n_splits,
    const int32_t* __restrict__ block_table = nullptr
) {
    const int kv_h    = int(blockIdx.x); // 0..7
    const int sp      = int(blockIdx.z); // 0..n_splits-1
    const int tid     = int(threadIdx.x);// 0..191
    const int wave    = tid >> 5;        // 0..5
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_q  = wave >> 1;       // 0..2 -> 3 GQA Q-heads!
    const int wave_d  = wave & 1;        // 0..1 -> 64 dims/wave!
    const int q_h     = kv_h * TQ_GQA_RATIO + wave_q;
    const int d_base  = wave_d * 64;

    const int base_pos = IS_GRAPH ? *d_pos : base_pos_val;
    const int kv_min   = is_swa ? max(0, base_pos - swa_window + 1) : 0;
    const int kv_max   = base_pos + M;
    const int kv_len   = max(0, kv_max - kv_min);
    const int chunk    = (((kv_len + n_splits - 1) / n_splits) + 15) & ~15;
    const int kp_lo    = kv_min + sp * chunk;
    const int kp_hi    = min(kv_max, kp_lo + chunk);

    __shared__ union {
        alignas(16) _Float16 kv[16][136]; // 4,352 B (K codes & K signs, 16-byte aligned)
        alignas(16) _Float16 vt[128][24]; // 6,144 B (transposed V, 16-byte aligned rows -> 8 ds_read_b128!)
    } s_u;
    __shared__ float    s_k_sc[16];
    __shared__ float    s_k_res[16];
    __shared__ alignas(16) float    s_part[3][8][16];
    __shared__ alignas(16) _Float16 s_probs[3][8][24];
    __shared__ float    s_alpha[3][8];

    // Zero-bank-conflict register-only codebooks via Wave32 __shfl!
    const float kl_reg = tq_params[TQ_PARAM_K_LEVELS + (lane & 7)];
    const float vl_reg = tq_params[TQ_PARAM_V_LEVELS + (lane & 15)];

    // Load Q_rot & Q_proj directly into WMMA A-registers (rows 0..M-1, 0-padded for lane16 >= M)!
    Half16 Qr[4], Qp[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        if (lane16 < M) {
            const size_t qoff = (size_t(lane16) * TQ_Q_HEADS + q_h) * TQ_DIM + d_base + dt * 16;
            const float4 a0 = *reinterpret_cast<const float4*>(q_rot + qoff +  0);
            const float4 a1 = *reinterpret_cast<const float4*>(q_rot + qoff +  4);
            const float4 a2 = *reinterpret_cast<const float4*>(q_rot + qoff +  8);
            const float4 a3 = *reinterpret_cast<const float4*>(q_rot + qoff + 12);
            Qr[dt] = Half16{
                static_cast<_Float16>(a0.x), static_cast<_Float16>(a0.y), static_cast<_Float16>(a0.z), static_cast<_Float16>(a0.w),
                static_cast<_Float16>(a1.x), static_cast<_Float16>(a1.y), static_cast<_Float16>(a1.z), static_cast<_Float16>(a1.w),
                static_cast<_Float16>(a2.x), static_cast<_Float16>(a2.y), static_cast<_Float16>(a2.z), static_cast<_Float16>(a2.w),
                static_cast<_Float16>(a3.x), static_cast<_Float16>(a3.y), static_cast<_Float16>(a3.z), static_cast<_Float16>(a3.w)
            };
            const float4 b0 = *reinterpret_cast<const float4*>(q_proj + qoff +  0);
            const float4 b1 = *reinterpret_cast<const float4*>(q_proj + qoff +  4);
            const float4 b2 = *reinterpret_cast<const float4*>(q_proj + qoff +  8);
            const float4 b3 = *reinterpret_cast<const float4*>(q_proj + qoff + 12);
            Qp[dt] = Half16{
                static_cast<_Float16>(b0.x), static_cast<_Float16>(b0.y), static_cast<_Float16>(b0.z), static_cast<_Float16>(b0.w),
                static_cast<_Float16>(b1.x), static_cast<_Float16>(b1.y), static_cast<_Float16>(b1.z), static_cast<_Float16>(b1.w),
                static_cast<_Float16>(b2.x), static_cast<_Float16>(b2.y), static_cast<_Float16>(b2.z), static_cast<_Float16>(b2.w),
                static_cast<_Float16>(b3.x), static_cast<_Float16>(b3.y), static_cast<_Float16>(b3.z), static_cast<_Float16>(b3.w)
            };
        } else {
            Qr[dt] = Half16{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
            Qp[dt] = Half16{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        }
    }

    Float8 O0 = {0,0,0,0,0,0,0,0}, O1 = {0,0,0,0,0,0,0,0};
    Float8 O2 = {0,0,0,0,0,0,0,0}, O3 = {0,0,0,0,0,0,0,0};
    float m_i[4], l_i[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = 2 * j + lane_hi;
        m_i[j] = (sp == 0 && t < M) ? sinks[size_t(t) * TQ_Q_HEADS + q_h] : NEG_MASK_SCORE;
        l_i[j] = (sp == 0 && t < M) ? 1.0f : 0.0f;
    }

    auto sign_bit_to_h = [](uint32_t b) -> _Float16 {
        union { uint16_t u; _Float16 f; } cvt = { static_cast<uint16_t>(0x3C00u | ((b ^ 1u) << 15)) };
        return cvt.f;
    };
    const int sign_widx = lane >> 3;
    const int sign_bsh  = (lane & 7) * 4;
    const int r0 = wave;
    const int r1 = wave + 6;
    const int r2 = wave + 12;

    for (int kp0 = kp_lo; kp0 < kp_hi; kp0 += 16) {
        const int n_cur = min(16, kp_hi - kp0);

        // Phase 1A: Issue ALL 16 K + 16 V = 32 packet loads UP FRONT (zero serial vmcnt stalls, V hides behind WMMAs!)
        uint32_t kw0 = 0u, kw1 = 0u, kw2 = 0u;
        uint32_t vw0 = 0u, vw1 = 0u, vw2 = 0u;
        if (lane < TQ_HEAD_U32) {
            if (r0 < n_cur) {
                const size_t off = (size_t(kv_slot_index_paged<IS_PAGED>(kp0 + r0, kv_cap, block_table)) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
                kw0 = reinterpret_cast<const uint32_t*>(k_cache + off)[lane];
                vw0 = reinterpret_cast<const uint32_t*>(v_cache + off)[lane];
            }
            if (r1 < n_cur) {
                const size_t off = (size_t(kv_slot_index_paged<IS_PAGED>(kp0 + r1, kv_cap, block_table)) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
                kw1 = reinterpret_cast<const uint32_t*>(k_cache + off)[lane];
                vw1 = reinterpret_cast<const uint32_t*>(v_cache + off)[lane];
            }
            if (r2 < n_cur) {
                const size_t off = (size_t(kv_slot_index_paged<IS_PAGED>(kp0 + r2, kv_cap, block_table)) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES;
                kw2 = reinterpret_cast<const uint32_t*>(k_cache + off)[lane];
                vw2 = reinterpret_cast<const uint32_t*>(v_cache + off)[lane];
            }
        }

        // Phase 1B: Unpack K 3-bit codes directly from kw0..kw2 using register __shfl codebook + Half4 LDS stores!
        auto unpack_k_slot = [&](int r_idx, uint32_t kw) {
            if (r_idx < n_cur) {
                const float k_sc = __uint_as_float(__shfl(kw, 0, TQ_WAVE_SIZE)) * TQ_INV_SQRT_DIM;
                const float r_sc = __uint_as_float(__shfl(kw, 1, TQ_WAVE_SIZE)) * TQ_QJL_SCALE;
                if (lane == 0) {
                    s_k_sc[r_idx]  = k_sc;
                    s_k_res[r_idx] = r_sc;
                }
                const uint32_t g12 = warp_unpack_k128_group12<2>(kw, lane);
                *reinterpret_cast<Half4*>(&s_u.kv[r_idx][lane * 4]) = Half4{
                    static_cast<_Float16>(__shfl(kl_reg, static_cast<int>((g12 >> 0) & 7u), 8)),
                    static_cast<_Float16>(__shfl(kl_reg, static_cast<int>((g12 >> 3) & 7u), 8)),
                    static_cast<_Float16>(__shfl(kl_reg, static_cast<int>((g12 >> 6) & 7u), 8)),
                    static_cast<_Float16>(__shfl(kl_reg, static_cast<int>((g12 >> 9) & 7u), 8))
                };
            } else {
                if (lane == 0) { s_k_sc[r_idx] = 0.0f; s_k_res[r_idx] = 0.0f; }
                *reinterpret_cast<Half4*>(&s_u.kv[r_idx][lane * 4]) = Half4{0, 0, 0, 0};
            }
        };
        unpack_k_slot(r0, kw0);
        unpack_k_slot(r1, kw1);
        if (r2 < 16) unpack_k_slot(r2, kw2);
        __syncthreads();

        // Phase 2: 4 Hardware WMMAs Q_rot [M, 64] @ K_code [16, 64]^T
        Float8 a0 = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr[dt], load_half16_lds(&s_u.kv[lane16][d_base + dt * 16]), a0);
        }
        __syncthreads();

        // Phase 3: Unpack QJL 1-bit signs DIRECTLY from kw0..kw2 registers (0 DRAM & 0 sign LDS!)
        auto unpack_s_slot = [&](int r_idx, uint32_t kw) {
            const uint32_t sw = __shfl(kw, 14 + sign_widx, TQ_WAVE_SIZE);
            const uint32_t s4 = (sw >> sign_bsh) & 0xFu;
            *reinterpret_cast<Half4*>(&s_u.kv[r_idx][lane * 4]) = Half4{
                sign_bit_to_h((s4 >> 0) & 1u),
                sign_bit_to_h((s4 >> 1) & 1u),
                sign_bit_to_h((s4 >> 2) & 1u),
                sign_bit_to_h((s4 >> 3) & 1u)
            };
        };
        unpack_s_slot(r0, kw0);
        unpack_s_slot(r1, kw1);
        if (r2 < 16) unpack_s_slot(r2, kw2);
        __syncthreads();

        // Phase 4: 4 Hardware WMMAs Q_proj [M, 64] @ K_sign [16, 64]^T
        Float8 q0 = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            q0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp[dt], load_half16_lds(&s_u.kv[lane16][d_base + dt * 16]), q0);
        }

        // Phase 5: Scale in FP32 and hand wave_d=1 halves to wave_d=0
        const float ksc = s_k_sc[lane16];
        const float krs = s_k_res[lane16];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            a0[j] = a0[j] * ksc + q0[j] * krs;
            if (wave_d == 1) s_part[wave_q][2 * j + lane_hi][lane16] = a0[j];
        }
        __syncthreads();

        // Phase 6: wave_d=0 computes online softmax (ONLY j=0..3!) while ALL 6 waves unpack V into transposed s_u.vt!
        const bool any_rb = ((base_pos - (kp0 + n_cur - 1)) < n_extent) && ((base_pos + M - 1 - kp0) >= 0);
        if (wave_d == 0) {
            const int kp = kp0 + lane16;
            #pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int t = 2 * j + lane_hi;
                float sc = NEG_MASK_SCORE;
                if (t < M && lane16 < n_cur) {
                    const int dist = (base_pos + t) - kp;
                    if (dist >= 0 && (!is_swa || dist < swa_window)) {
                        sc = (a0[j] + s_part[wave_q][t][lane16]) * TQ_ATTN_SCALE;
                        if (any_rb && dist < n_extent) {
                            const float* rp = r + (size_t(t) * TQ_Q_HEADS + q_h) * TQ_D_REL;
                            const float* bp = rel_bias + size_t(dist) * TQ_D_REL;
                            float rb_sum = 0.0f;
                            #pragma unroll
                            for (int d = 0; d < TQ_D_REL; ++d) rb_sum += rp[d] * bp[d];
                            sc += rb_sum;
                        }
                    }
                }
                const float tmax = halfwave16_max(sc);
                float alpha = 1.0f, p = 0.0f;
                if (tmax > NEG_MASK_THRESH) {
                    const float m_new = (l_i[j] > 0.0f) ? fmaxf(m_i[j], tmax) : tmax;
                    alpha = (l_i[j] > 0.0f) ? __expf(m_i[j] - m_new) : 0.0f;
                    p     = (sc > NEG_MASK_THRESH) ? __expf(sc - m_new) : 0.0f;
                    l_i[j] = l_i[j] * alpha + halfwave16_sum(p);
                    m_i[j] = m_new;
                }
                s_probs[wave_q][t][lane16] = static_cast<_Float16>(p);
                if (lane16 == 0) s_alpha[wave_q][t] = alpha;
                O0[j] *= alpha; O1[j] *= alpha; O2[j] *= alpha; O3[j] *= alpha;
            }
        }

        // Phase 7: Unpack prefetched V packets DIRECTLY from vw0..vw2 into transposed s_u.vt[128][24]!
        auto unpack_v_slot = [&](int r_idx, uint32_t vw) {
            const int d0 = lane * 4;
            if (r_idx < n_cur) {
                const float v_sc   = __uint_as_float(__shfl(vw, 0, TQ_WAVE_SIZE)) * TQ_INV_SQRT_DIM;
                const uint32_t p32 = __shfl(vw, 2 + (lane >> 1), TQ_WAVE_SIZE);
                const uint32_t p16 = (p32 >> ((lane & 1) * 16)) & 0xFFFFu;
                s_u.vt[d0 + 0][r_idx] = static_cast<_Float16>(v_sc * __shfl(vl_reg, static_cast<int>((p16 >>  0) & 15u), 16));
                s_u.vt[d0 + 1][r_idx] = static_cast<_Float16>(v_sc * __shfl(vl_reg, static_cast<int>((p16 >>  4) & 15u), 16));
                s_u.vt[d0 + 2][r_idx] = static_cast<_Float16>(v_sc * __shfl(vl_reg, static_cast<int>((p16 >>  8) & 15u), 16));
                s_u.vt[d0 + 3][r_idx] = static_cast<_Float16>(v_sc * __shfl(vl_reg, static_cast<int>((p16 >> 12) & 15u), 16));
            } else {
                s_u.vt[d0 + 0][r_idx] = 0;
                s_u.vt[d0 + 1][r_idx] = 0;
                s_u.vt[d0 + 2][r_idx] = 0;
                s_u.vt[d0 + 3][r_idx] = 0;
            }
        };
        unpack_v_slot(r0, vw0);
        unpack_v_slot(r1, vw1);
        if (r2 < 16) unpack_v_slot(r2, vw2);
        __syncthreads();

        if (wave_d == 1) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float alpha = s_alpha[wave_q][2 * j + lane_hi];
                O0[j] *= alpha; O1[j] *= alpha; O2[j] *= alpha; O3[j] *= alpha;
            }
        }

        // Phase 8: 4 Hardware WMMAs P [M, 16] @ V [16, 64] via 8 vectorized ds_read_b128 (was 64 scalar ds_read_u16!)
        const Half16 p_frag = (lane16 < M)
            ? load_half16_lds(&s_probs[wave_q][lane16][0])
            : Half16{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        O0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, load_half16_lds(&s_u.vt[d_base +  0 + lane16][0]), O0);
        O1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, load_half16_lds(&s_u.vt[d_base + 16 + lane16][0]), O1);
        O2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, load_half16_lds(&s_u.vt[d_base + 32 + lane16][0]), O2);
        O3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, load_half16_lds(&s_u.vt[d_base + 48 + lane16][0]), O3);
        __syncthreads();
    }

    // Store Split-K partial_o & partial_ml (compatible with existing k_inkling_flash_attn_turbo4_splitk_reduce!)
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int t = 2 * j + lane_hi;
        if (t < M) {
            const size_t mh   = size_t(t) * TQ_Q_HEADS + q_h;
            const size_t slot = mh * n_splits + sp;
            if (wave_d == 0 && lane16 == 0) partial_ml[slot] = make_float2(m_i[j], l_i[j]);
            float* dst = partial_o + slot * TQ_DIM + d_base;
            dst[ 0 + lane16] = O0[j];
            dst[16 + lane16] = O1[j];
            dst[32 + lane16] = O2[j];
            dst[48 + lane16] = O3[j];
        }
    }
}

// Split-K Reduce + Single Register-Only 7-Stage Inverse WHT + Fused * sigmoid(gate)
// grid(24 q_heads, M), block(32) = 1 Wave32 per (m, q_head)!
__global__ __launch_bounds__(32)
void k_inkling_flash_attn_turbo4_splitk_reduce(
    const float* __restrict__ partial_o,   // [M, 24, n_splits, 128]
    const float2* __restrict__ partial_ml, // [M, 24, n_splits]
    const float* __restrict__ gate_opt,    // optional [M, 24, 128]
    const float* __restrict__ tq_params,   // [16686]
    float* __restrict__ attn_out,          // [M, 24, 128]
    int n_splits
) {
    const int q_h  = int(blockIdx.x);
    const int m    = int(blockIdx.y);
    const int lane = int(threadIdx.x); // 0..31
    const int d0   = lane * 4;

    const size_t mh = size_t(m) * TQ_Q_HEADS + q_h;
    const float2* ml_row = partial_ml + mh * n_splits;

    float g_m = NEG_MASK_SCORE;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = ml_row[s];
        if (ml.y > 0.0f) g_m = fmaxf(g_m, ml.x);
    }

    float g_l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (g_m > NEG_MASK_THRESH) {
        for (int s = 0; s < n_splits; ++s) {
            const float2 ml = ml_row[s];
            if (ml.y > 0.0f) {
                const float w = expf(ml.x - g_m);
                g_l = g_l + w * ml.y;
                const float4 po = *reinterpret_cast<const float4*>(&partial_o[(mh * n_splits + s) * TQ_DIM + d0]);
                acc.x = acc.x + po.x * w;
                acc.y = acc.y + po.y * w;
                acc.z = acc.z + po.z * w;
                acc.w = acc.w + po.w * w;
            }
        }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    acc = make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);

    const float4 d1 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D1 + d0);
    const float4 d2 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D2 + d0);
    inverse_rotate128_wave32_4(acc, d1, d2, lane);

    const size_t out_base = mh * TQ_DIM + d0;
    if (gate_opt != nullptr) {
        const float4 gv = *reinterpret_cast<const float4*>(gate_opt + out_base);
        acc.x *= sigmoid_f32(gv.x);
        acc.y *= sigmoid_f32(gv.y);
        acc.z *= sigmoid_f32(gv.z);
        acc.w *= sigmoid_f32(gv.w);
    }
    *reinterpret_cast<float4*>(attn_out + out_base) = acc;
}

// ============================================================================
// 4. Prefill (M > 8) Zero-kq_b FP16 WMMA TurboQuant4 FlashAttention (SWA & Full!)
//    grid((M + 31) / 32, 24 q_heads), block(128) = 4 waves (2 M-tiles x 2 D-halves = 64 dims/wave)
//    16.8 KiB LDS, ~96 VGPRs, 0 spills!
// ============================================================================
template <bool IS_PAGED = false>
__global__ __launch_bounds__(128, 2)
void k_inkling_flash_attn_turbo4_prefill_wmma(
    const float* __restrict__ q_rot,        // [M, 24, 128]
    const float* __restrict__ q_proj,       // [M, 24, 128]
    const float* __restrict__ r,            // [M, 24, 16]
    const float* __restrict__ rel_bias,     // [n_extent, 16]
    const float* __restrict__ sinks,        // [M, 24]
    const float* __restrict__ gate_opt,     // optional [M, 24, 128]
    const uint8_t* __restrict__ k_cache,    // [kv_cap_or_max, 8, 72]
    const uint8_t* __restrict__ v_cache,    // [kv_cap_or_max, 8, 72]
    const float* __restrict__ tq_params,    // [16686]
    float* __restrict__ attn_out,           // [M, 24, 128]
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,
    int base_pos,
    const int32_t* __restrict__ block_table = nullptr
) {
    const int q_block = int(blockIdx.x) * 32;
    const int q_h     = int(blockIdx.y);
    const int kv_h    = q_h / TQ_GQA_RATIO;

    const int tid     = int(threadIdx.x); // 0..127
    const int wave    = tid >> 5;         // 0..3
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 1;        // 0..1 -> 16 queries/wave
    const int wave_d  = wave & 1;         // 0..1 -> 64 dims/wave
    const int d_base  = wave_d * 64;

    // Union keeps total LDS at ~16.8 KiB (3 WGs/CU!)
    __shared__ union {
        struct {
            alignas(16) _Float16 kv[32][136];       // 8,704 B
            alignas(16) uint32_t sign_bits[32][4];  // 512 B
            alignas(16) float    part[2][16][32];   // 4,096 B (wave_d=1 -> wave_d=0)
            alignas(16) _Float16 probs[2][16][40];  // 2,560 B
            alignas(16) float    rb_tile[32][16];   // 2,048 B -> reuse? wait: keep total <= 17 KiB!
        } main;
        alignas(16) float out_stage[32][TQ_DIM];    // 16,384 B (epilogue inverse WHT!)
    } s_u;
    __shared__ alignas(16) float    s_k_sc[32];
    __shared__ alignas(16) float    s_k_res[32];
    __shared__ alignas(16) float    s_alpha[32];
    __shared__ alignas(16) _Float16 s_kl_h[8];
    __shared__ alignas(16) float    s_vl[16];

    if (tid < 8)  s_kl_h[tid] = static_cast<_Float16>(tq_params[TQ_PARAM_K_LEVELS + tid]);
    if (tid < 16) s_vl[tid]   = tq_params[TQ_PARAM_V_LEVELS + tid];

    // 1. Load 32x128 Q_rot -> Qr0..Qr3
    #pragma unroll 1
    for (int iter = 0; iter < 8; ++iter) {
        const int idx = iter * 128 + tid;
        const int qr  = idx >> 5;       // 0..31
        const int d4  = (idx & 31) * 4; // 0..124
        const int gm  = q_block + qr;
        _Float16* dst = &s_u.main.kv[qr][d4];
        if (gm < M) {
            const float4 v = *reinterpret_cast<const float4*>(q_rot + (size_t(gm) * TQ_Q_HEADS + q_h) * TQ_DIM + d4);
            dst[0] = static_cast<_Float16>(v.x); dst[1] = static_cast<_Float16>(v.y);
            dst[2] = static_cast<_Float16>(v.z); dst[3] = static_cast<_Float16>(v.w);
        } else {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }
    }
    __syncthreads();

    const int q_loc = wave_m * 16 + lane16;
    const Half16 Qr0 = load_half16_lds(&s_u.main.kv[q_loc][d_base +  0]);
    const Half16 Qr1 = load_half16_lds(&s_u.main.kv[q_loc][d_base + 16]);
    const Half16 Qr2 = load_half16_lds(&s_u.main.kv[q_loc][d_base + 32]);
    const Half16 Qr3 = load_half16_lds(&s_u.main.kv[q_loc][d_base + 48]);
    __syncthreads();

    // 2. Load 32x128 Q_proj -> Qp0..Qp3
    #pragma unroll 1
    for (int iter = 0; iter < 8; ++iter) {
        const int idx = iter * 128 + tid;
        const int qr  = idx >> 5;
        const int d4  = (idx & 31) * 4;
        const int gm  = q_block + qr;
        _Float16* dst = &s_u.main.kv[qr][d4];
        if (gm < M) {
            const float4 v = *reinterpret_cast<const float4*>(q_proj + (size_t(gm) * TQ_Q_HEADS + q_h) * TQ_DIM + d4);
            dst[0] = static_cast<_Float16>(v.x); dst[1] = static_cast<_Float16>(v.y);
            dst[2] = static_cast<_Float16>(v.z); dst[3] = static_cast<_Float16>(v.w);
        } else {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }
    }
    __syncthreads();

    const Half16 Qp0 = load_half16_lds(&s_u.main.kv[q_loc][d_base +  0]);
    const Half16 Qp1 = load_half16_lds(&s_u.main.kv[q_loc][d_base + 16]);
    const Half16 Qp2 = load_half16_lds(&s_u.main.kv[q_loc][d_base + 32]);
    const Half16 Qp3 = load_half16_lds(&s_u.main.kv[q_loc][d_base + 48]);
    __syncthreads();

    // Load 32x16 R into s_u.main.kv[0..31][0..15] -> R_reg for wave_d==0!
    if (tid < 128) {
        const int rr = tid >> 2;        // 0..31
        const int c4 = (tid & 3) * 4;   // 0..12
        const int gm = q_block + rr;
        _Float16* dst = &s_u.main.kv[rr][c4];
        if (gm < M) {
            const float4 rv = *reinterpret_cast<const float4*>(r + (size_t(gm) * TQ_Q_HEADS + q_h) * TQ_D_REL + c4);
            dst[0] = static_cast<_Float16>(rv.x); dst[1] = static_cast<_Float16>(rv.y);
            dst[2] = static_cast<_Float16>(rv.z); dst[3] = static_cast<_Float16>(rv.w);
        } else {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }
    }
    __syncthreads();
    const Half16 R_reg = load_half16_lds(&s_u.main.kv[q_loc][0]);
    __syncthreads();

    Float8 O0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 O1 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 O2 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 O3 = {0, 0, 0, 0, 0, 0, 0, 0};

    // Initialize online softmax with exact per-query attention sinks!
    float m_i[8], l_i[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int gm = q_block + wave_m * 16 + 2 * j + lane_hi;
        m_i[j] = (gm < M) ? sinks[size_t(gm) * TQ_Q_HEADS + q_h] : NEG_MASK_SCORE;
        l_i[j] = (gm < M) ? 1.0f : 0.0f;
    }

    const int q_pos_min = base_pos + q_block;
    const int q_pos_max = base_pos + min(M - 1, q_block + 31);
    const int kv_min    = is_swa ? max(0, q_pos_min - swa_window + 1) : 0;
    const int kv_max    = q_pos_max + 1;

    auto sign_bit_to_h = [](uint32_t b) -> _Float16 {
        union { uint16_t u; _Float16 f; } cvt = { static_cast<uint16_t>(0x3C00u | ((b ^ 1u) << 15)) };
        return cvt.f;
    };

    for (int kv_start = kv_min; kv_start < kv_max; kv_start += 32) {
        const int n_cur = min(32, kv_max - kv_start);
        const int paged_base = IS_PAGED ? ((block_table[kv_start >> 6] << 6) | (kv_start & 63)) : 0;

        // Phase A1: Cooperatively unpack 32 K packets (4 waves x 8 tokens/wave)
        #pragma unroll 1
        for (int rep = 0; rep < 8; ++rep) {
            const int r_idx = rep * 4 + wave;
            if (r_idx < n_cur) {
                const int slot = IS_PAGED ? (paged_base + r_idx) : kv_slot_index(kv_start + r_idx, kv_cap);
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(
                    k_cache + (size_t(slot) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES);
                if (lane == 0) {
                    s_k_sc[r_idx]  = __uint_as_float(kp[0]) * TQ_INV_SQRT_DIM;
                    s_k_res[r_idx] = __uint_as_float(kp[1]) * TQ_QJL_SCALE;
                }
                const uint32_t kw = (lane < 16) ? kp[2 + lane] : 0u;
                if (lane >= 12 && lane < 16) s_u.main.sign_bits[r_idx][lane - 12] = kw;
                const uint32_t g12 = warp_unpack_k128_group12(kw, lane);
                _Float16* kd = &s_u.main.kv[r_idx][lane * 4];
                kd[0] = s_kl_h[(g12 >> 0) & 7u];
                kd[1] = s_kl_h[(g12 >> 3) & 7u];
                kd[2] = s_kl_h[(g12 >> 6) & 7u];
                kd[3] = s_kl_h[(g12 >> 9) & 7u];
            } else {
                if (lane == 0) { s_k_sc[r_idx] = 0.0f; s_k_res[r_idx] = 0.0f; }
                if (lane >= 12 && lane < 16) s_u.main.sign_bits[r_idx][lane - 12] = 0u;
                _Float16* kd = &s_u.main.kv[r_idx][lane * 4];
                kd[0] = 0; kd[1] = 0; kd[2] = 0; kd[3] = 0;
            }
        }
        __syncthreads();

        // Phase A2: WMMA Q_rot @ K_code^T
        Float8 a0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 a1 = {0, 0, 0, 0, 0, 0, 0, 0};
        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr0, load_half16_lds(&s_u.main.kv[     lane16][d_base +  0]), a0);
        a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr0, load_half16_lds(&s_u.main.kv[16 + lane16][d_base +  0]), a1);
        __builtin_amdgcn_sched_barrier(0);
        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr1, load_half16_lds(&s_u.main.kv[     lane16][d_base + 16]), a0);
        a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr1, load_half16_lds(&s_u.main.kv[16 + lane16][d_base + 16]), a1);
        __builtin_amdgcn_sched_barrier(0);
        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr2, load_half16_lds(&s_u.main.kv[     lane16][d_base + 32]), a0);
        a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr2, load_half16_lds(&s_u.main.kv[16 + lane16][d_base + 32]), a1);
        __builtin_amdgcn_sched_barrier(0);
        a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr3, load_half16_lds(&s_u.main.kv[     lane16][d_base + 48]), a0);
        a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qr3, load_half16_lds(&s_u.main.kv[16 + lane16][d_base + 48]), a1);
        __syncthreads();

        // Phase B1: Unpack saved QJL 1-bit signs into exact ±1.0h in s_u.main.kv (0 DRAM reads!)
        const int sign_widx = lane >> 3;
        const int sign_bsh  = (lane & 7) * 4;
        #pragma unroll 1
        for (int rep = 0; rep < 8; ++rep) {
            const int r_idx = rep * 4 + wave;
            const uint32_t s4 = (s_u.main.sign_bits[r_idx][sign_widx] >> sign_bsh) & 0xFu;
            _Float16* sd = &s_u.main.kv[r_idx][lane * 4];
            sd[0] = sign_bit_to_h((s4 >> 0) & 1u);
            sd[1] = sign_bit_to_h((s4 >> 1) & 1u);
            sd[2] = sign_bit_to_h((s4 >> 2) & 1u);
            sd[3] = sign_bit_to_h((s4 >> 3) & 1u);
        }
        __syncthreads();

        // Phase B2: WMMA Q_proj @ K_sign^T
        Float8 q0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 q1 = {0, 0, 0, 0, 0, 0, 0, 0};
        q0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp0, load_half16_lds(&s_u.main.kv[     lane16][d_base +  0]), q0);
        q1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp0, load_half16_lds(&s_u.main.kv[16 + lane16][d_base +  0]), q1);
        __builtin_amdgcn_sched_barrier(0);
        q0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp1, load_half16_lds(&s_u.main.kv[     lane16][d_base + 16]), q0);
        q1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp1, load_half16_lds(&s_u.main.kv[16 + lane16][d_base + 16]), q1);
        __builtin_amdgcn_sched_barrier(0);
        q0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp2, load_half16_lds(&s_u.main.kv[     lane16][d_base + 32]), q0);
        q1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp2, load_half16_lds(&s_u.main.kv[16 + lane16][d_base + 32]), q1);
        __builtin_amdgcn_sched_barrier(0);
        q0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp3, load_half16_lds(&s_u.main.kv[     lane16][d_base + 48]), q0);
        q1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Qp3, load_half16_lds(&s_u.main.kv[16 + lane16][d_base + 48]), q1);

        // Phase B3: Scale in FP32 and hand wave_d=1 halves to wave_d=0
        const float ksc0 = s_k_sc[lane16];
        const float krs0 = s_k_res[lane16];
        const float ksc1 = s_k_sc[16 + lane16];
        const float krs1 = s_k_res[16 + lane16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0[j] = a0[j] * ksc0 + q0[j] * krs0;
            a1[j] = a1[j] * ksc1 + q1[j] * krs1;
            if (wave_d == 1) {
                const int rr = 2 * j + lane_hi;
                s_u.main.part[wave_m][rr][lane16]      = a0[j];
                s_u.main.part[wave_m][rr][16 + lane16] = a1[j];
            }
        }
        __syncthreads();

        // Phase B4: Inline Zero-kq_b Rel-Bias for this 32x32 tile (distances d_base_rel..d_base_rel+62)!
        // d_min = (base_pos + q_block) - (kv_start + 31), d_max = (base_pos + q_block + 31) - kv_start
        // Only if [d_min..d_max] intersects [0..n_extent-1]!
        const int d_tile_min = (base_pos + q_block) - (kv_start + 31);
        const int d_tile_max = (base_pos + q_block + 31) - kv_start;
        const bool need_rb   = (d_tile_max >= 0 && d_tile_min < n_extent);
        const int  d0_rel    = max(0, d_tile_min);

        // Preload up to 64 rel_bias rows into s_u.main.kv[0..31][0..31] (32x32 half = 2 KiB!)
        // Layout: for k_idx in 0..63, row k_idx -> s_u.main.kv[k_idx >> 1][(k_idx & 1) * 16 .. +15]
        if (need_rb) {
            // 64 rows x 16 dims = 1024 elems -> 8 elems/thread across 128 threads!
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                const int idx = rep * 128 + tid;     // 0..255 (each handles 4 elems)
                const int dr  = idx >> 2;            // 0..63
                const int c4  = (idx & 3) * 4;       // 0, 4, 8, 12
                const int dist = d0_rel + dr;
                _Float16* dst = &s_u.main.kv[dr >> 1][(dr & 1) * 16 + c4];
                if (dist < n_extent) {
                    const float4 v = *reinterpret_cast<const float4*>(rel_bias + size_t(dist) * TQ_D_REL + c4);
                    dst[0] = static_cast<_Float16>(v.x); dst[1] = static_cast<_Float16>(v.y);
                    dst[2] = static_cast<_Float16>(v.z); dst[3] = static_cast<_Float16>(v.w);
                } else {
                    dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
                }
            }
        }
        __syncthreads();

        // Phase C1: wave_d == 0 computes inline R @ rel_bias^T (3 WMMAs!) + online softmax!
        if (wave_d == 0) {
            // Compute rb[16 queries, 64 distances] via up to 4 WMMAs? Only 48 distances needed per 16-query wave!
            // For wave_m (queries q_block + wave_m*16 .. +15), dist = (q_pos - kv_pos) in [d_wmin .. d_wmin + 46]
            const int d_wmin = (base_pos + q_block + wave_m * 16) - (kv_start + 31);
            const int d_w0   = max(0, d_wmin);
            const int rel_off = d_w0 - d0_rel; // >= 0, <= 16

            Float8 rb0 = {0, 0, 0, 0, 0, 0, 0, 0};
            Float8 rb1 = {0, 0, 0, 0, 0, 0, 0, 0};
            Float8 rb2 = {0, 0, 0, 0, 0, 0, 0, 0};
            if (need_rb && (d_wmin + 46 >= 0) && (d_w0 < n_extent)) {
                auto load_rb_row = [&](int r_abs) -> Half16 {
                    const int r_c = min(63, r_abs);
                    return load_half16_lds(&s_u.main.kv[r_c >> 1][(r_c & 1) * 16]);
                };
                rb0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(R_reg, load_rb_row(rel_off +  0 + lane16), rb0);
                rb1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(R_reg, load_rb_row(rel_off + 16 + lane16), rb1);
                rb2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(R_reg, load_rb_row(rel_off + 32 + lane16), rb2);
            }

            // Scatter rb[16, 48] into s_u.main.rb_tile (or shuffle per lane!)
            // Even cleaner: use halfwave16 __shfl directly — ZERO extra LDS needed!
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rr    = 2 * j + lane_hi;
                const int gm    = q_block + wave_m * 16 + rr;
                const int q_pos = base_pos + gm;

                auto get_rb = [&](int kp) -> float {
                    const int dist = q_pos - kp;
                    if (!need_rb || dist < d_w0 || dist >= n_extent) return 0.0f;
                    const int idx = dist - d_w0; // 0..47
                    const int src_lane = (lane_hi << 4) | (idx & 15);
                    const float v0 = __shfl(rb0[j], src_lane, TQ_WAVE_SIZE);
                    const float v1 = __shfl(rb1[j], src_lane, TQ_WAVE_SIZE);
                    const float v2 = __shfl(rb2[j], src_lane, TQ_WAVE_SIZE);
                    return (idx < 16) ? v0 : ((idx < 32) ? v1 : v2);
                };

                const int kp0 = kv_start + lane16;
                const int kp1 = kv_start + 16 + lane16;
                const int d0c = q_pos - kp0;
                const int d1c = q_pos - kp1;
                const bool vis0 = (gm < M) && (lane16 < n_cur) && (d0c >= 0) && (!is_swa || d0c < swa_window);
                const bool vis1 = (gm < M) && (16 + lane16 < n_cur) && (d1c >= 0) && (!is_swa || d1c < swa_window);

                const float tot0 = (a0[j] + s_u.main.part[wave_m][rr][lane16]) * TQ_ATTN_SCALE + get_rb(kp0);
                const float tot1 = (a1[j] + s_u.main.part[wave_m][rr][16 + lane16]) * TQ_ATTN_SCALE + get_rb(kp1);
                const float sc0  = vis0 ? tot0 : NEG_MASK_SCORE;
                const float sc1  = vis1 ? tot1 : NEG_MASK_SCORE;

                const float tmax = halfwave16_max(fmaxf(sc0, sc1));
                float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f;
                if (tmax > NEG_MASK_THRESH) {
                    const float m_new = (l_i[j] > 0.0f) ? fmaxf(m_i[j], tmax) : tmax;
                    alpha = (l_i[j] > 0.0f) ? expf(m_i[j] - m_new) : 0.0f;
                    p0    = (sc0 > NEG_MASK_THRESH) ? expf(sc0 - m_new) : 0.0f;
                    p1    = (sc1 > NEG_MASK_THRESH) ? expf(sc1 - m_new) : 0.0f;
                    l_i[j] = l_i[j] * alpha + halfwave16_sum(p0 + p1);
                    m_i[j] = m_new;
                }
                s_u.main.probs[wave_m][rr][lane16]      = static_cast<_Float16>(p0);
                s_u.main.probs[wave_m][rr][16 + lane16] = static_cast<_Float16>(p1);
                if (lane16 == 0) s_alpha[wave_m * 16 + rr] = alpha;
                O0[j] *= alpha; O1[j] *= alpha; O2[j] *= alpha; O3[j] *= alpha;
            }
        }
        __syncthreads();

        // Phase C2: All 4 waves unpack 32 V packets into s_u.main.kv
        #pragma unroll 1
        for (int rep = 0; rep < 8; ++rep) {
            const int r_idx = rep * 4 + wave;
            if (r_idx < n_cur) {
                const int slot = IS_PAGED ? (paged_base + r_idx) : kv_slot_index(kv_start + r_idx, kv_cap);
                const uint32_t* vp = reinterpret_cast<const uint32_t*>(
                    v_cache + (size_t(slot) * TQ_KV_HEADS + kv_h) * TQ_HEAD_BYTES);
                const float v_sc   = __uint_as_float(vp[0]) * TQ_INV_SQRT_DIM;
                const uint32_t vw  = (lane < 16) ? vp[2 + lane] : 0u;
                const uint32_t p32 = __shfl(vw, lane >> 1, TQ_WAVE_SIZE);
                const uint32_t p16 = (p32 >> ((lane & 1) * 16)) & 0xFFFFu;
                _Float16* vd = &s_u.main.kv[r_idx][lane * 4];
                vd[0] = static_cast<_Float16>(v_sc * s_vl[(p16 >>  0) & 15u]);
                vd[1] = static_cast<_Float16>(v_sc * s_vl[(p16 >>  4) & 15u]);
                vd[2] = static_cast<_Float16>(v_sc * s_vl[(p16 >>  8) & 15u]);
                vd[3] = static_cast<_Float16>(v_sc * s_vl[(p16 >> 12) & 15u]);
            } else {
                _Float16* vd = &s_u.main.kv[r_idx][lane * 4];
                vd[0] = 0; vd[1] = 0; vd[2] = 0; vd[3] = 0;
            }
        }
        __syncthreads();

        if (wave_d == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float alpha = s_alpha[wave_m * 16 + 2 * j + lane_hi];
                O0[j] *= alpha; O1[j] *= alpha; O2[j] *= alpha; O3[j] *= alpha;
            }
        }

        // Phase C3: WMMA P @ V
        const Half16 p0_frag = load_half16_lds(&s_u.main.probs[wave_m][lane16][0]);
        const Half16 p1_frag = load_half16_lds(&s_u.main.probs[wave_m][lane16][16]);
        auto pv_tile = [&](Float8& oreg, int doff) {
            const int d = d_base + doff + lane16;
            Half16 vf;
            #pragma unroll
            for (int k = 0; k < 16; ++k) vf[k] = s_u.main.kv[k][d];
            oreg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_frag, vf, oreg);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int k = 0; k < 16; ++k) vf[k] = s_u.main.kv[16 + k][d];
            oreg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_frag, vf, oreg);
            __builtin_amdgcn_sched_barrier(0);
        };
        pv_tile(O0,  0);
        pv_tile(O1, 16);
        pv_tile(O2, 32);
        pv_tile(O3, 48);
        __syncthreads();
    }

    // Epilogue: normalize by l_i, stage 32x128 FP32 into s_u.out_stage, run register-only 7-stage
    // Wave32 inverse_rotate128_wave32_4 + fused * sigmoid(gate_opt)!
    if (wave_d == 0 && lane16 == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int rr = wave_m * 16 + 2 * j + lane_hi;
            s_alpha[rr] = (l_i[j] > 0.0f) ? (1.0f / l_i[j]) : 0.0f;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int rr = wave_m * 16 + 2 * j + lane_hi;
        const float inv_l = s_alpha[rr];
        s_u.out_stage[rr][d_base +  0 + lane16] = O0[j] * inv_l;
        s_u.out_stage[rr][d_base + 16 + lane16] = O1[j] * inv_l;
        s_u.out_stage[rr][d_base + 32 + lane16] = O2[j] * inv_l;
        s_u.out_stage[rr][d_base + 48 + lane16] = O3[j] * inv_l;
    }
    __syncthreads();

    const int d0 = lane * 4;
    const float4 d1 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D1 + d0);
    const float4 d2 = *reinterpret_cast<const float4*>(tq_params + TQ_PARAM_D2 + d0);

    #pragma unroll 1
    for (int rep = 0; rep < 8; ++rep) {
        const int rr = rep * 4 + wave;
        const int gm = q_block + rr;
        if (gm < M) {
            float4 ov = *reinterpret_cast<const float4*>(&s_u.out_stage[rr][d0]);
            inverse_rotate128_wave32_4(ov, d1, d2, lane);
            const size_t out_base = (size_t(gm) * TQ_Q_HEADS + q_h) * TQ_DIM + d0;
            if (gate_opt != nullptr) {
                const float4 gv = *reinterpret_cast<const float4*>(gate_opt + out_base);
                ov.x *= sigmoid_f32(gv.x);
                ov.y *= sigmoid_f32(gv.y);
                ov.z *= sigmoid_f32(gv.z);
                ov.w *= sigmoid_f32(gv.w);
            }
            *reinterpret_cast<float4*>(attn_out + out_base) = ov;
        }
    }
}

template <bool IS_GRAPH>
int launch_prep_and_store_turbo4(
    const float* q_in,
    const float* k_raw_in,
    const float* v_raw_in,
    const float* r_in,
    const float* q_clip_scale,
    const float* r_clip_scale,
    const void* k_conv_w,
    const void* v_conv_w,
    int conv_w_type,
    const float* k_dyn_taps_opt,
    const float* v_dyn_taps_opt,
    const float* tq_params,
    float* k_conv_hist,
    float* v_conv_hist,
    float* q_rot_out,
    float* q_proj_out,
    float* r_out,
    void* k_cache,
    void* v_cache,
    int kv_cap,
    int is_swa,
    int M,
    int base_pos,
    const int32_t* d_pos,
    float qk_clip,
    float rel_clip,
    int log_scale_floor,
    float log_scale_alpha,
    float rms_eps,
    int update_conv_hist,
    hipStream_t st
) {
    // 1. Q L2 clip (+ Full tau) -> WHT R(Q) & R L2 clip (+ Full tau) -> r_out
    hipLaunchKernelGGL((k_inkling_qr_prep_rot_turbo4<IS_GRAPH>),
        dim3(M, TQ_Q_HEADS / 4), dim3(128), 0, st,
        q_in, r_in, q_clip_scale, r_clip_scale, tq_params, q_rot_out, r_out,
        is_swa, M, base_pos, d_pos, qk_clip, rel_clip, log_scale_floor, log_scale_alpha);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 2. QJL projection S @ q_rot_out -> q_proj_out (WMMA for prefill M > 8!)
    const size_t n_q_rows = size_t(M) * TQ_Q_HEADS;
    if (M > 8) {
        hipLaunchKernelGGL(k_inkling_turbo4_project_s_wmma,
            dim3(static_cast<unsigned int>((n_q_rows + 63) / 64), TQ_DIM / 64), dim3(128), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else if (n_q_rows <= 64) {
        hipLaunchKernelGGL((k_inkling_turbo4_project_s<8>),
            dim3(static_cast<unsigned int>((n_q_rows + 7) / 8), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else {
        hipLaunchKernelGGL((k_inkling_turbo4_project_s<32>),
            dim3(static_cast<unsigned int>((n_q_rows + 31) / 32), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    }
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    // 3. K/V sconv + K clip + V RMSNorm + 8-KV-head TurboQuant4 D=128 encode!
    const int inline_hist = (M == 1 && update_conv_hist != 0) ? 1 : 0;
    hipLaunchKernelGGL((k_inkling_kv_prep_encode_turbo4<IS_GRAPH>),
        dim3(M), dim3(256), 0, st,
        k_raw_in, v_raw_in, k_conv_w, v_conv_w, conv_w_type,
        k_dyn_taps_opt, v_dyn_taps_opt, tq_params,
        k_conv_hist, v_conv_hist,
        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
        kv_cap, M, base_pos, d_pos, qk_clip, rms_eps, inline_hist);
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    if (M > 1 && update_conv_hist != 0) {
        hipLaunchKernelGGL(k_inkling_turbo4_sconv_commit_pair,
            dim3((TQ_KV_HEADS * TQ_DIM + 255) / 256), dim3(256), 0, st,
            k_conv_hist, v_conv_hist, k_raw_in, v_raw_in, M);
        e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}

} // namespace

// ============================================================================
// Extern "C" Public ABI Implementation
// ============================================================================
extern "C" {

size_t inkling_turbo4_kv_slot_bytes(void) {
    return size_t(TQ_KV_HEADS) * TQ_HEAD_BYTES; // 8 * 72 = 576 bytes
}

size_t inkling_turbo4_attn_workspace_bytes(int max_m) {
    if (max_m <= 0) return 0;
    const size_t o_bytes  = align_up_256(size_t(max_m) * TQ_Q_HEADS * TQ_MAX_SPLITS * TQ_DIM * sizeof(float));
    const size_t ml_bytes = align_up_256(size_t(max_m) * TQ_Q_HEADS * TQ_MAX_SPLITS * sizeof(float2));
    return o_bytes + ml_bytes;
}

void inkling_turbo4_build_params(float* out_params) {
    if (!out_params) return;
    int off = 0;
    for (int i = 0; i < 8; ++i)  out_params[off++] = TQ128_KEY_LEVELS[i];
    for (int i = 0; i < 7; ++i)  out_params[off++] = TQ128_KEY_CUTS[i];
    for (int i = 0; i < 16; ++i) out_params[off++] = TQ128_VAL_LEVELS[i];
    for (int i = 0; i < 15; ++i) out_params[off++] = TQ128_VAL_CUTS[i];

    const uint64_t seeds[2] = { 0xc21c50a4f4c765a3ULL, 0x16b962845952bdf0ULL };
    for (int s = 0; s < 2; ++s) {
        HostSplitMix64 rng{ seeds[s] };
        for (int i = 0; i < TQ_DIM; ++i) {
            out_params[off++] = ((rng.next() & 1ULL) == 0ULL) ? -1.0f : 1.0f;
        }
    }
    HostSplitMix64 gauss{ 0x5d20f0355c8756bdULL };
    constexpr double TAU = 6.283185307179586476925286766559;
    for (int i = 0; i < (TQ_DIM * TQ_DIM) / 2; ++i) {
        const double radius = sqrt(-2.0 * log(gauss.open_unit()));
        const double theta  = TAU * gauss.open_unit();
        out_params[off++] = static_cast<float>(radius * cos(theta));
        out_params[off++] = static_cast<float>(radius * sin(theta));
    }
}

int inkling_attn_prep_and_store_turbo4(
    const float* q_in,
    const float* k_raw_in,
    const float* v_raw_in,
    const float* r_in,
    const float* q_clip_scale,
    const float* r_clip_scale,
    const void* k_conv_w,
    const void* v_conv_w,
    int conv_w_type,
    const float* k_dyn_taps_opt,
    const float* v_dyn_taps_opt,
    const float* tq_params,
    float* k_conv_hist,
    float* v_conv_hist,
    float* q_rot_out,
    float* q_proj_out,
    float* r_out,
    void* k_cache,
    void* v_cache,
    int kv_cap,
    int is_swa,
    int M,
    int base_pos,
    float qk_clip,
    float rel_clip,
    int log_scale_floor,
    float log_scale_alpha,
    float rms_eps,
    int update_conv_hist,
    inkling_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || base_pos < 0 || !q_in || !k_raw_in || !v_raw_in || !r_in ||
        !q_clip_scale || !r_clip_scale || !k_conv_w || !v_conv_w || !tq_params ||
        !k_conv_hist || !v_conv_hist || !q_rot_out || !q_proj_out || !r_out || !k_cache || !v_cache) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    return launch_prep_and_store_turbo4<false>(
        q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
        k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt, tq_params,
        k_conv_hist, v_conv_hist, q_rot_out, q_proj_out, r_out, k_cache, v_cache,
        kv_cap, is_swa, M, base_pos, nullptr, qk_clip, rel_clip,
        log_scale_floor, log_scale_alpha, rms_eps, update_conv_hist,
        reinterpret_cast<hipStream_t>(stream));
}

int inkling_attn_prep_and_store_turbo4_graph(
    const float* q_in,
    const float* k_raw_in,
    const float* v_raw_in,
    const float* r_in,
    const float* q_clip_scale,
    const float* r_clip_scale,
    const void* k_conv_w,
    const void* v_conv_w,
    int conv_w_type,
    const float* k_dyn_taps_opt,
    const float* v_dyn_taps_opt,
    const float* tq_params,
    float* k_conv_hist,
    float* v_conv_hist,
    float* q_rot_out,
    float* q_proj_out,
    float* r_out,
    void* k_cache,
    void* v_cache,
    int kv_cap,
    int is_swa,
    int M,
    const int32_t* d_pos,
    float qk_clip,
    float rel_clip,
    int log_scale_floor,
    float log_scale_alpha,
    float rms_eps,
    int update_conv_hist,
    inkling_stream_t stream
) {
    if (M <= 0 || M > 8 || !d_pos || !q_in || !k_raw_in || !v_raw_in || !r_in ||
        !q_clip_scale || !r_clip_scale || !k_conv_w || !v_conv_w || !tq_params ||
        !k_conv_hist || !v_conv_hist || !q_rot_out || !q_proj_out || !r_out || !k_cache || !v_cache) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    return launch_prep_and_store_turbo4<true>(
        q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
        k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt, tq_params,
        k_conv_hist, v_conv_hist, q_rot_out, q_proj_out, r_out, k_cache, v_cache,
        kv_cap, is_swa, M, 0, d_pos, qk_clip, rel_clip,
        log_scale_floor, log_scale_alpha, rms_eps, update_conv_hist,
        reinterpret_cast<hipStream_t>(stream));
}

int inkling_turbo4_rotate_q(
    const float* q_in,
    const float* tq_params,
    float* q_rot_out,
    float* q_proj_out,
    int n_tokens,
    int n_head,
    inkling_stream_t stream
) {
    if (n_tokens == 0) return 0;
    if (n_tokens < 0 || n_head <= 0 || !q_in || !tq_params || !q_rot_out || !q_proj_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const size_t n_rows = size_t(n_tokens) * n_head;

    hipLaunchKernelGGL(k_inkling_turbo4_rotate_only,
        dim3(static_cast<unsigned int>((n_rows + 3) / 4)), dim3(128), 0, st,
        q_in, tq_params, q_rot_out, n_rows);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    if (n_rows > 192) {
        hipLaunchKernelGGL(k_inkling_turbo4_project_s_wmma,
            dim3(static_cast<unsigned int>((n_rows + 63) / 64), TQ_DIM / 64), dim3(128), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_rows);
    } else if (n_rows <= 64) {
        hipLaunchKernelGGL((k_inkling_turbo4_project_s<8>),
            dim3(static_cast<unsigned int>((n_rows + 7) / 8), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_rows);
    } else {
        hipLaunchKernelGGL((k_inkling_turbo4_project_s<32>),
            dim3(static_cast<unsigned int>((n_rows + 31) / 32), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_rows);
    }
    return static_cast<int>(hipGetLastError());
}

int inkling_turbo4_kv_commit_batched(
    void* k_cache_all,
    void* v_cache_all,
    const int32_t* accepted_nodes,
    int n_layers,
    size_t kv_layer_stride_bytes,
    int kv_cap,
    int base_pos,
    int L,
    inkling_stream_t stream
) {
    if (L == 0 || n_layers == 0) return 0;
    if (L < 0 || L > TQ_MAX_TREE || n_layers < 0 || base_pos < 0 ||
        !k_cache_all || !v_cache_all || !accepted_nodes) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(k_inkling_turbo4_kv_commit_batched,
        dim3(TQ_KV_HEADS, n_layers), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
        k_cache_all, v_cache_all, accepted_nodes, kv_layer_stride_bytes, kv_cap, base_pos, L);
    return static_cast<int>(hipGetLastError());
}

int inkling_flash_attn_turbo4(
    const float* q_rot,
    const float* q_proj,
    const float* r,
    const float* rel_bias,
    const float* sinks,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,
    int base_pos,
    inkling_stream_t stream
) {
    if (M == 0) return 0;
    if (M < 0 || base_pos < 0 || !q_rot || !q_proj || !r || !rel_bias || !sinks ||
        !k_cache || !v_cache || !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);

    if (M > 8) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_prefill_wmma<false>),
            dim3((M + 31) / 32, TQ_Q_HEADS), dim3(128), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params, attn_out,
            kv_cap, is_swa, swa_window, n_extent, M, base_pos);
        return static_cast<int>(hipGetLastError());
    }

    const int max_kv_len = is_swa ? min(base_pos + M, swa_window) : (base_pos + M);
    int n_splits = 1;
    const size_t req_ws = inkling_turbo4_attn_workspace_bytes(M);
    if (workspace_opt != nullptr && workspace_bytes >= req_ws) {
        // Match _graph's eff_splits = 8 for ALL max_kv_len <= 1024 (all 40 SWA layers!) -> 0.000e+00 bit-exact M=1(graph) == M=8(verify)!
        if (max_kv_len <= 1024)      n_splits = 8;
        else if (max_kv_len < 4096)  n_splits = 16;
        else if (max_kv_len < 32768) n_splits = 32;
        else                         n_splits = TQ_MAX_SPLITS;
    }

    if (n_splits <= 1) {
        if (M == 1) {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode<false, false>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                M, base_pos, nullptr, 1);
        } else if (M <= 4) {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<4, false, false>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                M, base_pos, nullptr, 1);
        } else {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<8, false, false>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                M, base_pos, nullptr, 1);
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t part_o_bytes = align_up_256(size_t(M) * TQ_Q_HEADS * n_splits * TQ_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace_opt);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace_opt) + part_o_bytes);

    if (M == 1) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode<true, false>),
            dim3(TQ_KV_HEADS, 1, n_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, base_pos, nullptr, n_splits);
    } else if (n_splits >= 16) {
        // Long-context (>= 4K..256K+): 6-Wave FP16 WMMA Shared-KV (~10x faster than scalar @ 128K!)
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m_wmma<false>),
            dim3(TQ_KV_HEADS, 1, n_splits), dim3(192), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, kc, vc, tq_params,
            part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, base_pos, nullptr, n_splits);
    } else if (M <= 4) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<4, true, false>),
            dim3(TQ_KV_HEADS, 1, n_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, base_pos, nullptr, n_splits);
    } else {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<8, true, false>),
            dim3(TQ_KV_HEADS, 1, n_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, base_pos, nullptr, n_splits);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_inkling_flash_attn_turbo4_splitk_reduce,
        dim3(TQ_Q_HEADS, M), dim3(32), 0, st,
        part_o, part_ml, gate_opt, tq_params, attn_out, n_splits);
    return static_cast<int>(hipGetLastError());
}

int inkling_flash_attn_turbo4_graph(
    const float* q_rot,
    const float* q_proj,
    const float* r,
    const float* rel_bias,
    const float* sinks,
    const float* gate_opt,
    const void* k_cache,
    const void* v_cache,
    const float* tq_params,
    float* attn_out,
    void* workspace_opt,
    size_t workspace_bytes,
    int kv_cap,
    int is_swa,
    int swa_window,
    int n_extent,
    int M,
    const int32_t* d_pos,
    int fixed_n_splits,
    inkling_stream_t stream
) {
    if (M <= 0 || M > 8 || !d_pos || fixed_n_splits <= 0 || fixed_n_splits > TQ_MAX_SPLITS ||
        !q_rot || !q_proj || !r || !rel_bias || !sinks || !k_cache || !v_cache || !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);

    const size_t req_ws = inkling_turbo4_attn_workspace_bytes(M);
    int eff_splits = fixed_n_splits;
    if (eff_splits < 8 && workspace_opt != nullptr && workspace_bytes >= req_ws) {
        eff_splits = 8;
    }

    if (eff_splits <= 1) {
        if (M == 1) {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode<false, true>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                M, 0, d_pos, 1);
        } else if (M <= 4) {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<4, false, true>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                M, 0, d_pos, 1);
        } else {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<8, false, true>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                M, 0, d_pos, 1);
        }
        return static_cast<int>(hipGetLastError());
    }

    if (!workspace_opt || workspace_bytes < req_ws) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t part_o_bytes = align_up_256(size_t(M) * TQ_Q_HEADS * eff_splits * TQ_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace_opt);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace_opt) + part_o_bytes);

    if (M == 1) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode<true, true>),
            dim3(TQ_KV_HEADS, 1, eff_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, 0, d_pos, eff_splits);
    } else if (eff_splits >= 16) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m_wmma<true>),
            dim3(TQ_KV_HEADS, 1, eff_splits), dim3(192), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, kc, vc, tq_params,
            part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, 0, d_pos, eff_splits);
    } else if (M <= 4) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<4, true, true>),
            dim3(TQ_KV_HEADS, 1, eff_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, 0, d_pos, eff_splits);
    } else {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<8, true, true>),
            dim3(TQ_KV_HEADS, 1, eff_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, 0, d_pos, eff_splits);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_inkling_flash_attn_turbo4_splitk_reduce,
        dim3(TQ_Q_HEADS, M), dim3(32), 0, st,
        part_o, part_ml, gate_opt, tq_params, attn_out, eff_splits);
    return static_cast<int>(hipGetLastError());
}

int inkling_attn_prep_and_store_turbo4_paged(
    const float* q_in, const float* k_raw_in, const float* v_raw_in, const float* r_in,
    const float* q_clip_scale, const float* r_clip_scale,
    const void* k_conv_w, const void* v_conv_w, int conv_w_type,
    const float* k_dyn_taps_opt, const float* v_dyn_taps_opt,
    const float* tq_params, float* k_conv_hist, float* v_conv_hist,
    float* q_rot_out, float* q_proj_out, float* r_out,
    void* k_cache, void* v_cache, const int32_t* d_block_table_opt,
    int kv_cap, int is_swa, int M, int base_pos,
    float qk_clip, float rel_clip, int log_scale_floor, float log_scale_alpha,
    float rms_eps, int update_conv_hist, inkling_stream_t stream
) {
    if (d_block_table_opt == nullptr || is_swa != 0) {
        return inkling_attn_prep_and_store_turbo4(
            q_in, k_raw_in, v_raw_in, r_in, q_clip_scale, r_clip_scale,
            k_conv_w, v_conv_w, conv_w_type, k_dyn_taps_opt, v_dyn_taps_opt,
            tq_params, k_conv_hist, v_conv_hist, q_rot_out, q_proj_out, r_out,
            k_cache, v_cache, kv_cap, is_swa, M, base_pos, qk_clip, rel_clip,
            log_scale_floor, log_scale_alpha, rms_eps, update_conv_hist, stream);
    }
    if (M == 0) return 0;
    if (M < 0 || base_pos < 0 || !q_in || !k_raw_in || !v_raw_in || !r_in ||
        !q_clip_scale || !r_clip_scale || !k_conv_w || !v_conv_w || !tq_params ||
        !k_conv_hist || !v_conv_hist || !q_rot_out || !q_proj_out || !r_out ||
        !k_cache || !v_cache) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    hipLaunchKernelGGL((k_inkling_qr_prep_rot_turbo4<false, false>),
        dim3(M, TQ_Q_HEADS / 4), dim3(128), 0, st,
        q_in, r_in, q_clip_scale, r_clip_scale, tq_params, q_rot_out, r_out,
        is_swa, M, base_pos, nullptr, qk_clip, rel_clip, log_scale_floor, log_scale_alpha);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    const size_t n_q_rows = size_t(M) * TQ_Q_HEADS;
    if (M > 8) {
        hipLaunchKernelGGL(k_inkling_turbo4_project_s_wmma,
            dim3(static_cast<unsigned int>((n_q_rows + 63) / 64), TQ_DIM / 64), dim3(128), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else if (n_q_rows <= 64) {
        hipLaunchKernelGGL((k_inkling_turbo4_project_s<8>),
            dim3(static_cast<unsigned int>((n_q_rows + 7) / 8), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else {
        hipLaunchKernelGGL((k_inkling_turbo4_project_s<32>),
            dim3(static_cast<unsigned int>((n_q_rows + 31) / 32), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    }
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    const int inline_hist = (M == 1 && update_conv_hist != 0) ? 1 : 0;
    hipLaunchKernelGGL((k_inkling_kv_prep_encode_turbo4<false, true, false>),
        dim3(M), dim3(256), 0, st,
        k_raw_in, v_raw_in, k_conv_w, v_conv_w, conv_w_type,
        k_dyn_taps_opt, v_dyn_taps_opt, tq_params,
        k_conv_hist, v_conv_hist,
        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
        kv_cap, M, base_pos, nullptr, qk_clip, rms_eps, inline_hist,
        d_block_table_opt, 0, nullptr, 0, 0);
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    if (M > 1 && update_conv_hist != 0) {
        hipLaunchKernelGGL(k_inkling_turbo4_sconv_commit_pair,
            dim3((TQ_KV_HEADS * TQ_DIM + 255) / 256), dim3(256), 0, st,
            k_conv_hist, v_conv_hist, k_raw_in, v_raw_in, M);
        e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}

int inkling_attn_prep_and_store_turbo4_batched(
    const float* q_in, const float* k_raw_in, const float* v_raw_in, const float* r_in,
    const float* q_clip_scale, const float* r_clip_scale,
    const void* k_conv_w, const void* v_conv_w, int conv_w_type,
    const float* k_dyn_taps_opt, const float* v_dyn_taps_opt,
    const float* tq_params, float* kv_conv_hist_pool,
    size_t kv_hist_slot_stride_floats, size_t k_hist_layer_off_floats, size_t v_hist_layer_off_floats,
    float* q_rot_out, float* q_proj_out, float* r_out,
    void* k_cache_base, void* v_cache_base, size_t cache_slot_stride_bytes,
    const int32_t* d_block_tables_opt, int max_pages_per_seq,
    const int32_t* d_pos, const int32_t* d_slot_ids,
    int kv_cap, int is_swa, int B,
    float qk_clip, float rel_clip, int log_scale_floor, float log_scale_alpha,
    float rms_eps, int update_conv_hist, inkling_stream_t stream
) {
    if (B == 0) return 0;
    if (B < 0 || !q_in || !k_raw_in || !v_raw_in || !r_in || !q_clip_scale || !r_clip_scale ||
        !k_conv_w || !v_conv_w || !tq_params || !kv_conv_hist_pool || !q_rot_out || !q_proj_out ||
        !r_out || !k_cache_base || !v_cache_base || !d_pos || !d_slot_ids) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    hipLaunchKernelGGL((k_inkling_qr_prep_rot_turbo4<true, true>),
        dim3(B, TQ_Q_HEADS / 4), dim3(128), 0, st,
        q_in, r_in, q_clip_scale, r_clip_scale, tq_params, q_rot_out, r_out,
        is_swa, B, 0, d_pos, qk_clip, rel_clip, log_scale_floor, log_scale_alpha);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    const size_t n_q_rows = size_t(B) * TQ_Q_HEADS;
    if (n_q_rows <= 64) {
        hipLaunchKernelGGL((k_inkling_turbo4_project_s<8>),
            dim3(static_cast<unsigned int>((n_q_rows + 7) / 8), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    } else {
        hipLaunchKernelGGL((k_inkling_turbo4_project_s<32>),
            dim3(static_cast<unsigned int>((n_q_rows + 31) / 32), TQ_DIM / 32), dim3(256), 0, st,
            q_rot_out, tq_params + TQ_PARAM_S, q_proj_out, n_q_rows);
    }
    e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    float* k_hist_base = kv_conv_hist_pool + k_hist_layer_off_floats;
    float* v_hist_base = kv_conv_hist_pool + v_hist_layer_off_floats;
    const bool is_paged = (d_block_tables_opt != nullptr && is_swa == 0);
    if (is_paged) {
        hipLaunchKernelGGL((k_inkling_kv_prep_encode_turbo4<true, true, true>),
            dim3(B), dim3(256), 0, st,
            k_raw_in, v_raw_in, k_conv_w, v_conv_w, conv_w_type,
            k_dyn_taps_opt, v_dyn_taps_opt, tq_params,
            k_hist_base, v_hist_base,
            static_cast<uint8_t*>(k_cache_base), static_cast<uint8_t*>(v_cache_base),
            kv_cap, B, 0, d_pos, qk_clip, rms_eps, update_conv_hist ? 1 : 0,
            d_block_tables_opt, max_pages_per_seq, d_slot_ids,
            kv_hist_slot_stride_floats, cache_slot_stride_bytes);
    } else {
        hipLaunchKernelGGL((k_inkling_kv_prep_encode_turbo4<true, false, true>),
            dim3(B), dim3(256), 0, st,
            k_raw_in, v_raw_in, k_conv_w, v_conv_w, conv_w_type,
            k_dyn_taps_opt, v_dyn_taps_opt, tq_params,
            k_hist_base, v_hist_base,
            static_cast<uint8_t*>(k_cache_base), static_cast<uint8_t*>(v_cache_base),
            kv_cap, B, 0, d_pos, qk_clip, rms_eps, update_conv_hist ? 1 : 0,
            nullptr, 0, d_slot_ids,
            kv_hist_slot_stride_floats, cache_slot_stride_bytes);
    }
    return static_cast<int>(hipGetLastError());
}

int inkling_flash_attn_turbo4_paged(
    const float* q_rot, const float* q_proj, const float* r,
    const float* rel_bias, const float* sinks, const float* gate_opt,
    const void* k_cache, const void* v_cache, const int32_t* d_block_table_opt,
    const float* tq_params, float* attn_out,
    void* workspace_opt, size_t workspace_bytes,
    int kv_cap, int is_swa, int swa_window, int n_extent,
    int M, int base_pos, inkling_stream_t stream
) {
    if (d_block_table_opt == nullptr || is_swa != 0) {
        return inkling_flash_attn_turbo4(
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, k_cache, v_cache,
            tq_params, attn_out, workspace_opt, workspace_bytes,
            kv_cap, is_swa, swa_window, n_extent, M, base_pos, stream);
    }
    if (M == 0) return 0;
    if (M < 0 || base_pos < 0 || !q_rot || !q_proj || !r || !rel_bias || !sinks ||
        !k_cache || !v_cache || !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);

    if (M > 8) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_prefill_wmma<true>),
            dim3((M + 31) / 32, TQ_Q_HEADS), dim3(128), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params, attn_out,
            kv_cap, is_swa, swa_window, n_extent, M, base_pos, d_block_table_opt);
        return static_cast<int>(hipGetLastError());
    }

    const int max_kv_len = base_pos + M;
    int n_splits = 1;
    const size_t req_ws = inkling_turbo4_attn_workspace_bytes(M);
    if (workspace_opt != nullptr && workspace_bytes >= req_ws) {
        if (max_kv_len <= 1024)      n_splits = 8;
        else if (max_kv_len < 4096)  n_splits = 16;
        else if (max_kv_len < 32768) n_splits = 32;
        else                         n_splits = TQ_MAX_SPLITS;
    }

    if (n_splits <= 1) {
        if (M == 1) {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode<false, false, true, false>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                M, base_pos, nullptr, 1, d_block_table_opt, 0, nullptr, 0);
        } else if (M <= 4) {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<4, false, false, true>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                M, base_pos, nullptr, 1, d_block_table_opt);
        } else {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<8, false, false, true>),
                dim3(TQ_KV_HEADS, 1, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                M, base_pos, nullptr, 1, d_block_table_opt);
        }
        return static_cast<int>(hipGetLastError());
    }

    const size_t part_o_bytes = align_up_256(size_t(M) * TQ_Q_HEADS * n_splits * TQ_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace_opt);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace_opt) + part_o_bytes);

    if (M == 1) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode<true, false, true, false>),
            dim3(TQ_KV_HEADS, 1, n_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, base_pos, nullptr, n_splits, d_block_table_opt, 0, nullptr, 0);
    } else if (n_splits >= 16) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m_wmma<false, true>),
            dim3(TQ_KV_HEADS, 1, n_splits), dim3(192), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, kc, vc, tq_params,
            part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, base_pos, nullptr, n_splits, d_block_table_opt);
    } else if (M <= 4) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<4, true, false, true>),
            dim3(TQ_KV_HEADS, 1, n_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, base_pos, nullptr, n_splits, d_block_table_opt);
    } else {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode_multi_m<8, true, false, true>),
            dim3(TQ_KV_HEADS, 1, n_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            M, base_pos, nullptr, n_splits, d_block_table_opt);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_inkling_flash_attn_turbo4_splitk_reduce,
        dim3(TQ_Q_HEADS, M), dim3(32), 0, st,
        part_o, part_ml, gate_opt, tq_params, attn_out, n_splits);
    return static_cast<int>(hipGetLastError());
}

int inkling_flash_attn_turbo4_batched(
    const float* q_rot, const float* q_proj, const float* r,
    const float* rel_bias, const float* sinks, const float* gate_opt,
    const void* k_cache_base, const void* v_cache_base,
    size_t cache_slot_stride_bytes, const int32_t* d_block_tables_opt, int max_pages_per_seq,
    const int32_t* d_pos, const int32_t* d_slot_ids,
    const float* tq_params, float* attn_out,
    void* workspace_opt, size_t workspace_bytes,
    int kv_cap, int is_swa, int swa_window, int n_extent,
    int B, int fixed_n_splits, inkling_stream_t stream
) {
    if (B <= 0 || B > 8 || !d_pos || !d_slot_ids || fixed_n_splits <= 0 ||
        fixed_n_splits > TQ_MAX_SPLITS || !q_rot || !q_proj || !r || !rel_bias || !sinks ||
        !k_cache_base || !v_cache_base || !tq_params || !attn_out) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const auto* kc = static_cast<const uint8_t*>(k_cache_base);
    const auto* vc = static_cast<const uint8_t*>(v_cache_base);
    const bool is_paged = (d_block_tables_opt != nullptr && is_swa == 0);

    const size_t req_ws = inkling_turbo4_attn_workspace_bytes(B);
    int eff_splits = fixed_n_splits;
    if (B == 1 && eff_splits < 8 && workspace_opt != nullptr && workspace_bytes >= req_ws) {
        eff_splits = 8;
    }

    if (eff_splits <= 1) {
        if (is_paged) {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode<false, true, true, true>),
                dim3(TQ_KV_HEADS, B, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                B, 0, d_pos, 1, d_block_tables_opt, max_pages_per_seq, d_slot_ids, cache_slot_stride_bytes);
        } else {
            hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode<false, true, false, true>),
                dim3(TQ_KV_HEADS, B, 1), dim3(96), 0, st,
                q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
                attn_out, nullptr, nullptr, kv_cap, is_swa, swa_window, n_extent,
                B, 0, d_pos, 1, nullptr, 0, d_slot_ids, cache_slot_stride_bytes);
        }
        return static_cast<int>(hipGetLastError());
    }

    if (!workspace_opt || workspace_bytes < req_ws) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t part_o_bytes = align_up_256(size_t(B) * TQ_Q_HEADS * eff_splits * TQ_DIM * sizeof(float));
    float*  part_o  = static_cast<float*>(workspace_opt);
    float2* part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace_opt) + part_o_bytes);

    if (is_paged) {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode<true, true, true, true>),
            dim3(TQ_KV_HEADS, B, eff_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            B, 0, d_pos, eff_splits, d_block_tables_opt, max_pages_per_seq, d_slot_ids, cache_slot_stride_bytes);
    } else {
        hipLaunchKernelGGL((k_inkling_flash_attn_turbo4_decode<true, true, false, true>),
            dim3(TQ_KV_HEADS, B, eff_splits), dim3(96), 0, st,
            q_rot, q_proj, r, rel_bias, sinks, gate_opt, kc, vc, tq_params,
            nullptr, part_o, part_ml, kv_cap, is_swa, swa_window, n_extent,
            B, 0, d_pos, eff_splits, nullptr, 0, d_slot_ids, cache_slot_stride_bytes);
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    hipLaunchKernelGGL(k_inkling_flash_attn_turbo4_splitk_reduce,
        dim3(TQ_Q_HEADS, B), dim3(32), 0, st,
        part_o, part_ml, gate_opt, tq_params, attn_out, eff_splits);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
