#include "inkling_quant.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int   LM_PERSISTENT_WGS  = 160; // 4 WGs/CU x 40 CUs on gfx1151
constexpr int   LM_Q8_MAX_BLKS     = 96;  // Up to K=3072 in inline-LDS Q8_1 sudot4 LM-head!
constexpr float NEG_INF_SAFE       = -3.402823466e+38f;
constexpr float INKLING_MOE_EPS    = 1e-20f; // inkling2.cpp:57

static_assert(sizeof(inkling_block_abyss_q4_g32_t) == 20, "ABYSS_Q4_G32 must be 20 bytes");
static_assert(sizeof(inkling_block_abyss_q5_g32_t) == 24, "ABYSS_Q5_G32 must be 24 bytes");
static_assert(sizeof(inkling_block_abyss_q4_128z6_t) == 72, "ABYSS_Q4_128Z6 must be 72 bytes");
static_assert(sizeof(inkling_block_abyss_q5_128z6_t) == 88, "ABYSS_Q5_128Z6 must be 88 bytes");
static_assert(sizeof(inkling_block_nvfp4_t) == 72, "NVFP4 must be 72 bytes");
static_assert(sizeof(inkling_block_mxfp8_t) == 132, "MXFP8 must be 132 bytes");
static_assert(sizeof(inkling_block_q8_1_t) == 40, "Q8_1 must be 40 bytes");

// ============================================================================
// Standard Packed GGUF Block Structs (exact match to ggml-common.h)
// ============================================================================
struct __attribute__((packed)) block_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

struct __attribute__((packed)) block_q5_0 {
    uint16_t d;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
static_assert(sizeof(block_q5_0) == 22, "block_q5_0 must be 22 bytes");

struct __attribute__((packed)) block_q5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
static_assert(sizeof(block_q5_1) == 24, "block_q5_1 must be 24 bytes");

struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

struct __attribute__((packed)) block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

struct __attribute__((packed)) block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");

struct __attribute__((packed)) block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");

struct __attribute__((packed)) block_iq4_nl {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl must be 18 bytes");

struct __attribute__((packed)) block_iq3_s {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s must be 110 bytes");

struct __attribute__((packed)) block_iq4_xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs must be 136 bytes");

// GGML_TYPE_NVFP4 (40): QK_NVFP4=64, 36 bytes/block (ggml-common.h:221)
struct __attribute__((packed)) block_ggml_nvfp4 {
    uint8_t d[4];   // 4 x UE4M3 scales (one per 16-elem sub-block)
    uint8_t qs[32]; // 4 x 8B split-half E2M1 nibbles (lo=0..7, hi=8..15)
};
static_assert(sizeof(block_ggml_nvfp4) == 36, "block_ggml_nvfp4 must be 36 bytes");

// Verbatim iq3s_grid from llama.cpp ggml-common.h
__constant__ uint32_t c_iq3s_grid[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

using Float8 = float __attribute__((ext_vector_type(8)));
using Half2  = _Float16 __attribute__((ext_vector_type(2)));
using Half4  = _Float16 __attribute__((ext_vector_type(4)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));

struct alignas(8) ArgmaxPair {
    float    val;
    uint32_t id;
};
static_assert(sizeof(ArgmaxPair) == 8, "ArgmaxPair must be 8 bytes");

// ============================================================================
// Low-Level Device Primitives (Zero-Spill gfx1151 Wave32)
// ============================================================================
__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    union { uint16_t u; _Float16 f; } u = { h };
    return static_cast<float>(u.f);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    const uint32_t u = __float_as_uint(x);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ Half2 u32_to_half2(uint32_t v) {
    union { uint32_t u; Half2 h; } u = { v };
    return u.h;
}

__device__ __forceinline__ uint16_t load_u16_unaligned(const void* ptr) {
    uint16_t v;
    __builtin_memcpy(&v, ptr, 2);
    return v;
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const void* ptr) {
    uint32_t v;
    __builtin_memcpy(&v, ptr, 4);
    return v;
}

__device__ __forceinline__ float fdot2_f16(Half2 a, Half2 b, float c) {
#if defined(__gfx1151__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(float(a[0]), float(b[0]), fmaf(float(a[1]), float(b[1]), c));
#endif
}

__device__ __forceinline__ int32_t dot4_i8(uint32_t w_u4, uint32_t x_i4, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w_u4), true, static_cast<int32_t>(x_i4), acc, false);
}

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float quarterwave8_sum(float v) {
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
    const float e = exp2f(-2.8853900817779268f * fabsf(x));
    return copysignf((1.0f - e) / (1.0f + e), x);
}

// Exact Inkling-2-Mini SITU activation (llama-graph.cpp:2605-2616):
//   situ(g, u) = (beta * tanh(g / beta) * sigmoid(g)) * (lin_beta > 0 ? lin_beta * tanh(u / lin_beta) : u)
__device__ __forceinline__ float situ_f32(float g, float u, float beta, float lin_beta) {
    const float act = beta * tanhf(g / beta) * sigmoid_f32(g);
    const float lin = (lin_beta > 0.0f) ? (lin_beta * tanhf(u / lin_beta)) : u;
    return act * lin;
}

__device__ __forceinline__ float softcap_f32(float x, float cap) {
    return (cap > 0.0f) ? (cap * tanhf(x / cap)) : x;
}

__device__ __forceinline__ bool better_pair(float v, uint32_t id, float bv, uint32_t bi) {
    return (v > bv) || (v == bv && id < bi);
}

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

__device__ __forceinline__ float4 unpack_i8x4_f32(uint32_t v) {
    return make_float4(
        float(int32_t(v << 24) >> 24),
        float(int32_t(v << 16) >> 24),
        float(int32_t(v <<  8) >> 24),
        float(int32_t(v)       >> 24)
    );
}

__device__ __forceinline__ float sum4_f32(float4 a) {
    return (a.x + a.y) + (a.z + a.w);
}

// Register-only 16-entry kvalues_iq4nl LUT using v_perm_b32
__device__ __forceinline__ uint2 iq4nl_lookup8(uint32_t q4) {
    constexpr uint32_t T0 = 0xBFAD9881u;
    constexpr uint32_t T1 = 0xF6EADDCFu;
    constexpr uint32_t T2 = 0x26190D01u;
    constexpr uint32_t T3 = 0x71594535u;
    const uint32_t q_lo = q4;
    const uint32_t q_hi = q4 >> 4;
    const uint32_t vl0 = __builtin_amdgcn_perm(T1, T0, q_lo & 0x07070707u);
    const uint32_t vh0 = __builtin_amdgcn_perm(T3, T2, q_lo & 0x07070707u);
    const uint32_t r0  = __builtin_amdgcn_perm(vh0, vl0, 0x03020100u | ((q_lo & 0x08080808u) >> 1));
    const uint32_t vl1 = __builtin_amdgcn_perm(T1, T0, q_hi & 0x07070707u);
    const uint32_t vh1 = __builtin_amdgcn_perm(T3, T2, q_hi & 0x07070707u);
    const uint32_t r1  = __builtin_amdgcn_perm(vh1, vl1, 0x03020100u | ((q_hi & 0x08080808u) >> 1));
    return make_uint2(r0, r1);
}

// ============================================================================
// Ultra-Fast Bit-Exact Register Unpackers for NVFP4 (106) & MXFP8 (107)
// ============================================================================

// Unpacks 8 adjacent-pair E2M1 nibbles (uint32_t q4 = 4 bytes = 8 elems) directly
// into 4 exact FP16 Half2 pairs {w0,w1}, {w2,w3}, {w4,w5}, {w6,w7} using 10 VALU ops!
// Every E2M1 value has low FP16 byte == 0x00 and exact FP16 representation.
__device__ __forceinline__ void nvfp4_unpack8_half2(
    uint32_t q4, Half2& h01, Half2& h23, Half2& h45, Half2& h67
) {
    constexpr uint32_t HI0 = 0x3E3C3800u; // {0.0, 0.5, 1.0, 1.5} high FP16 bytes
    constexpr uint32_t HI1 = 0x46444240u; // {2.0, 3.0, 4.0, 6.0} high FP16 bytes
    const uint32_t lo_hi = __builtin_amdgcn_perm(HI1, HI0, q4 & 0x07070707u)
                         | ((q4 & 0x08080808u) << 4);
    const uint32_t hi_hi = __builtin_amdgcn_perm(HI1, HI0, (q4 >> 4) & 0x07070707u)
                         | (q4 & 0x80808080u);
    h01 = u32_to_half2(__builtin_amdgcn_perm(hi_hi, lo_hi, 0x040C000Cu));
    h23 = u32_to_half2(__builtin_amdgcn_perm(hi_hi, lo_hi, 0x050C010Cu));
    h45 = u32_to_half2(__builtin_amdgcn_perm(hi_hi, lo_hi, 0x060C020Cu));
    h67 = u32_to_half2(__builtin_amdgcn_perm(hi_hi, lo_hi, 0x070C030Cu));
}

// Branchless bit-exact OCP FP8 E4M3FN (bias=7, max=448.0) -> FP16 bit pattern.
// Every non-NaN E4M3FN value (including all subnormals 1..7 * 2^-9) is a NORMAL exact FP16!
__device__ __forceinline__ uint32_t e4m3fn_u8_to_f16_bits(uint32_t c) {
    constexpr uint32_t SUB0 = 0x1E1C1800u; // m=0..3 high FP16 bytes
    constexpr uint32_t SUB1 = 0x23222120u; // m=4..7 high FP16 bytes
    const uint32_t sign = (c & 0x80u) << 8;
    const uint32_t mag  = c & 0x7Fu;
    const uint32_t norm = (mag + 0x40u) << 7;
    const uint32_t sub  = (__builtin_amdgcn_perm(SUB1, SUB0, mag & 7u) & 0xFFu) << 8;
    return sign | (((mag & 0x78u) != 0u) ? norm : sub);
}

__device__ __forceinline__ float e4m3fn_u8_to_f32(uint32_t c) {
    return fp16_to_f32(static_cast<uint16_t>(e4m3fn_u8_to_f16_bits(c)));
}

// SIMD 2-at-a-time bit-exact OCP FP8 E4M3FN -> FP16 unpacker (~2x fewer VALU ops than 4x scalar!)
__device__ __forceinline__ void e4m3fn_u32_to_half2_pair(uint32_t u4, Half2& h01, Half2& h23) {
    constexpr uint32_t SUB0 = 0x1E1C1800u; // m=0..3 high FP16 bytes
    constexpr uint32_t SUB1 = 0x23222120u; // m=4..7 high FP16 bytes
    const uint32_t sub_b = __builtin_amdgcn_perm(SUB1, SUB0, u4 & 0x07070707u);

    auto unpack_pair = [&](uint32_t p, uint32_t sub) -> Half2 {
        const uint32_t sgn  = (p & 0x00800080u) << 8;
        const uint32_t mag  = p & 0x007F007Fu;
        const uint32_t norm = (mag + 0x00400040u) << 7;
        const uint32_t z    = (0x00800080u - (mag & 0x00780078u)) & 0x00800080u;
        const uint32_t sm   = (z << 8) - (z >> 7); // 0x7FFF in subnormal lane, 0x0000 in normal lane
        return u32_to_half2(sgn | (sub & sm) | (norm & ~sm));
    };

    const uint32_t p01   = __builtin_amdgcn_perm(0u, u4,    0x0C010C00u);
    const uint32_t sub01 = __builtin_amdgcn_perm(0u, sub_b, 0x010C000Cu);
    h01 = unpack_pair(p01, sub01);

    const uint32_t p23   = __builtin_amdgcn_perm(0u, u4,    0x0C030C02u);
    const uint32_t sub23 = __builtin_amdgcn_perm(0u, sub_b, 0x030C020Cu);
    h23 = unpack_pair(p23, sub23);
}

// Unpacks 8 split-half E2M1 nibbles from uint32_t q4 (4 bytes, GGML_TYPE_NVFP4 = 40):
//   lo01 = {E2M1[b0&F], E2M1[b1&F]}, lo23 = {E2M1[b2&F], E2M1[b3&F]} (elems 0..3)
//   hi01 = {E2M1[b0>>4], E2M1[b1>>4]}, hi23 = {E2M1[b2>>4], E2M1[b3>>4]} (elems 8..11)
__device__ __forceinline__ void ggml_nvfp4_unpack8_half2(
    uint32_t q4, Half2& lo01, Half2& lo23, Half2& hi01, Half2& hi23
) {
    constexpr uint32_t HI0 = 0x3E3C3800u;
    constexpr uint32_t HI1 = 0x46444240u;
    const uint32_t lo_hi = __builtin_amdgcn_perm(HI1, HI0, q4 & 0x07070707u)
                         | ((q4 & 0x08080808u) << 4);
    const uint32_t hi_hi = __builtin_amdgcn_perm(HI1, HI0, (q4 >> 4) & 0x07070707u)
                         | (q4 & 0x80808080u);
    lo01 = u32_to_half2(__builtin_amdgcn_perm(lo_hi, lo_hi, 0x010C000Cu));
    lo23 = u32_to_half2(__builtin_amdgcn_perm(lo_hi, lo_hi, 0x030C020Cu));
    hi01 = u32_to_half2(__builtin_amdgcn_perm(hi_hi, hi_hi, 0x010C000Cu));
    hi23 = u32_to_half2(__builtin_amdgcn_perm(hi_hi, hi_hi, 0x030C020Cu));
}

// Exact GGML UE4M3 scale matching ggml_ue4m3_to_fp32(x) * 2.0f (since E2M1 is un-doubled!):
//   x == 0 || x == 0x7F -> 0.0f; else unsigned E4M3FN(x & 0x7F) (bias 7).
__device__ __forceinline__ float ggml_ue4m3_raw_to_f32(uint32_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    return e4m3fn_u8_to_f32(x & 0x7Fu);
}

// Bit-exact OCP UE8M0 -> FP32 scale = ldexp(1.0f, e - 127) (e == 0 -> 2^-127).
__device__ __forceinline__ float ue8m0_u8_to_f32(uint32_t e) {
    return __uint_as_float((e == 0u) ? 0x00400000u : (e << 23));
}

// ============================================================================
// Abyss-Native (102..105) Sub32 Weight Loader (for hardware sudot4)
// ============================================================================
struct NativeSub32W {
    uint4 qlo;
    uint4 qhi;
    float d;
    float m;
};

template <int QTYPE>
__device__ __forceinline__ NativeSub32W load_native_sub32(const uint8_t* __restrict__ row_ptr, int kb) {
    NativeSub32W w;
    if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_G32) {
        const auto* blk = reinterpret_cast<const inkling_block_abyss_q4_g32_t*>(row_ptr) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        w.d = fp16_to_f32(uint16_t(dm));
        w.m = fp16_to_f32(uint16_t(dm >> 16));
        const uint32_t q0 = blk->qs[0], q1 = blk->qs[1], q2 = blk->qs[2], q3 = blk->qs[3];
        w.qlo = make_uint4(q0 & 0x0F0F0F0Fu, q1 & 0x0F0F0F0Fu, q2 & 0x0F0F0F0Fu, q3 & 0x0F0F0F0Fu);
        w.qhi = make_uint4((q0 >> 4) & 0x0F0F0F0Fu, (q1 >> 4) & 0x0F0F0F0Fu, (q2 >> 4) & 0x0F0F0F0Fu, (q3 >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q5_G32) {
        const auto* blk = reinterpret_cast<const inkling_block_abyss_q5_g32_t*>(row_ptr) + kb;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
        const uint32_t qh = blk->qh;
        w.d = fp16_to_f32(uint16_t(dm));
        w.m = fp16_to_f32(uint16_t(dm >> 16));
        const uint32_t q0 = blk->qs[0], q1 = blk->qs[1], q2 = blk->qs[2], q3 = blk->qs[3];
        w.qlo = make_uint4(
            (q0 & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u),
            (q1 & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u),
            (q2 & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u),
            (q3 & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u));
        w.qhi = make_uint4(
            ((q0 >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u),
            ((q1 >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u),
            ((q2 >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u),
            ((q3 >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u));
    } else if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6) {
        const auto* blk = reinterpret_cast<const inkling_block_abyss_q4_128z6_t*>(row_ptr) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float d = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        w.d = d;
        w.m = -d * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        w.qlo = make_uint4(qa.x & 0x0F0F0F0Fu, qa.y & 0x0F0F0F0Fu, qb.x & 0x0F0F0F0Fu, qb.y & 0x0F0F0F0Fu);
        w.qhi = make_uint4((qa.x >> 4) & 0x0F0F0F0Fu, (qa.y >> 4) & 0x0F0F0F0Fu, (qb.x >> 4) & 0x0F0F0F0Fu, (qb.y >> 4) & 0x0F0F0F0Fu);
    } else { // INKLING_TYPE_ABYSS_Q5_128Z6
        const auto* blk = reinterpret_cast<const inkling_block_abyss_q5_128z6_t*>(row_ptr) + (kb >> 2);
        const int sb = kb & 3;
        const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
        const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
        const float d = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
        w.d = d;
        w.m = -d * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
        const uint32_t qh = blk->qh[sb];
        const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
        const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        w.qlo = make_uint4(
            (qa.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u),
            (qa.y & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u),
            (qb.x & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u),
            (qb.y & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u));
        w.qhi = make_uint4(
            ((qa.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x10101010u),
            ((qa.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u),
            ((qb.x >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u),
            ((qb.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u));
    }
    return w;
}

__device__ __forceinline__ float dot_native_sub32_q8_1(
    const NativeSub32W& w, uint4 xlo, uint4 xhi, float2 xds, float acc
) {
    int32_t id = dot4_i8(w.qlo.x, xlo.x, 0);
    id         = dot4_i8(w.qlo.y, xlo.y, id);
    id         = dot4_i8(w.qlo.z, xlo.z, id);
    id         = dot4_i8(w.qlo.w, xlo.w, id);
    id         = dot4_i8(w.qhi.x, xhi.x, id);
    id         = dot4_i8(w.qhi.y, xhi.y, id);
    id         = dot4_i8(w.qhi.z, xhi.z, id);
    id         = dot4_i8(w.qhi.w, xhi.w, id);
    return fmaf(w.d * xds.x, static_cast<float>(id), fmaf(w.m, xds.y, acc));
}

__device__ __forceinline__ float dot_native_sub32_f32(
    const NativeSub32W& w, const float* __restrict__ xf, float acc
) {
    const uint32_t ql[4] = { w.qlo.x, w.qlo.y, w.qlo.z, w.qlo.w };
    const uint32_t qh[4] = { w.qhi.x, w.qhi.y, w.qhi.z, w.qhi.w };
    float dot = 0.0f;
    float sx  = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 x0 = *reinterpret_cast<const float4*>(xf + j * 4);
        const float4 x1 = *reinterpret_cast<const float4*>(xf + 16 + j * 4);
        sx += (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
        const uint32_t a = ql[j];
        const uint32_t b = qh[j];
        dot = fmaf(float((a >>  0) & 0x1Fu), x0.x,
              fmaf(float((a >>  8) & 0x1Fu), x0.y,
              fmaf(float((a >> 16) & 0x1Fu), x0.z,
              fmaf(float((a >> 24) & 0x1Fu), x0.w,
              fmaf(float((b >>  0) & 0x1Fu), x1.x,
              fmaf(float((b >>  8) & 0x1Fu), x1.y,
              fmaf(float((b >> 16) & 0x1Fu), x1.z,
              fmaf(float((b >> 24) & 0x1Fu), x1.w, dot))))))));
    }
    return fmaf(w.d, dot, fmaf(w.m, sx, acc));
}

// ============================================================================
// Unified Per-Lane 8-Element Weight Loader for Standard GGUF (256-elem tile)
// Handles K % 256 != 0 cleanly (e.g. K=1152 for Q8_0/Q4_0/Q5_0/Q5_1/IQ4_NL/BF16/F16/F32)
// ============================================================================
struct LaneWeights8 {
    float4 w0;
    float4 w1;
    float  m0;
    float  m1;
    int    off0;
    int    off1;
};

template <int QTYPE>
__device__ __forceinline__ LaneWeights8 load_gguf_lane_256(
    const uint8_t* __restrict__ row_ptr, int tile, int K, int lane
) {
    LaneWeights8 lw;
    lw.w0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    lw.w1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    lw.m0 = 0.0f;
    lw.m1 = 0.0f;

    if constexpr (QTYPE == INKLING_TYPE_Q4_K) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row_ptr) + tile;
        const int pair = lane >> 3;
        const int j    = (lane & 7) * 4;
        lw.off0 = pair * 64 + j;
        lw.off1 = lw.off0 + 32;
        uint4 hdr;
        __builtin_memcpy(&hdr, blk, 16);
        const uint32_t q4 = load_u32_unaligned(blk->qs + lane * 4);
        const float d    = fp16_to_f32(uint16_t(hdr.x));
        const float dmin = fp16_to_f32(uint16_t(hdr.x >> 16));
        const int sh = (pair & 1) * 16;
        uint32_t sc_pair, mn_pair;
        if (pair < 2) {
            sc_pair = (hdr.y >> sh) & 0x3F3Fu;
            mn_pair = (hdr.z >> sh) & 0x3F3Fu;
        } else {
            const uint32_t w16 = (hdr.w >> sh) & 0xFFFFu;
            sc_pair = (w16 & 0x0F0Fu)        | (((hdr.y >> sh) & 0xC0C0u) >> 2);
            mn_pair = ((w16 >> 4) & 0x0F0Fu) | (((hdr.z >> sh) & 0xC0C0u) >> 2);
        }
        const float d0 = d * float(sc_pair & 0xFFu);
        const float d1 = d * float(sc_pair >> 8);
        lw.m0 = -dmin * float(mn_pair & 0xFFu);
        lw.m1 = -dmin * float(mn_pair >> 8);
        lw.w0 = make_float4(d0 * float((q4 >> 0) & 0xFu), d0 * float((q4 >> 8) & 0xFu),
                            d0 * float((q4 >> 16) & 0xFu), d0 * float((q4 >> 24) & 0xFu));
        lw.w1 = make_float4(d1 * float((q4 >> 4) & 0xFu), d1 * float((q4 >> 12) & 0xFu),
                            d1 * float((q4 >> 20) & 0xFu), d1 * float((q4 >> 28) & 0xFu));
    } else if constexpr (QTYPE == INKLING_TYPE_Q5_K) {
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row_ptr) + tile;
        const int pair = lane >> 3;
        const int j    = (lane & 7) * 4;
        lw.off0 = pair * 64 + j;
        lw.off1 = lw.off0 + 32;
        uint4 hdr;
        __builtin_memcpy(&hdr, blk, 16);
        const uint32_t ql = load_u32_unaligned(blk->qs + lane * 4);
        const uint32_t qh = load_u32_unaligned(blk->qh + j);
        const float d    = fp16_to_f32(uint16_t(hdr.x));
        const float dmin = fp16_to_f32(uint16_t(hdr.x >> 16));
        const int sh = (pair & 1) * 16;
        uint32_t sc_pair, mn_pair;
        if (pair < 2) {
            sc_pair = (hdr.y >> sh) & 0x3F3Fu;
            mn_pair = (hdr.z >> sh) & 0x3F3Fu;
        } else {
            const uint32_t w16 = (hdr.w >> sh) & 0xFFFFu;
            sc_pair = (w16 & 0x0F0Fu)        | (((hdr.y >> sh) & 0xC0C0u) >> 2);
            mn_pair = ((w16 >> 4) & 0x0F0Fu) | (((hdr.z >> sh) & 0xC0C0u) >> 2);
        }
        const float d0 = d * float(sc_pair & 0xFFu);
        const float d1 = d * float(sc_pair >> 8);
        lw.m0 = -dmin * float(mn_pair & 0xFFu);
        lw.m1 = -dmin * float(mn_pair >> 8);
        const int sh0 = pair * 2;
        const int sh1 = pair * 2 + 1;
        lw.w0 = make_float4(
            d0 * float(((ql >>  0) & 0xFu) | ((((qh >>  0) >> sh0) & 1u) << 4)),
            d0 * float(((ql >>  8) & 0xFu) | ((((qh >>  8) >> sh0) & 1u) << 4)),
            d0 * float(((ql >> 16) & 0xFu) | ((((qh >> 16) >> sh0) & 1u) << 4)),
            d0 * float(((ql >> 24) & 0xFu) | ((((qh >> 24) >> sh0) & 1u) << 4)));
        lw.w1 = make_float4(
            d1 * float(((ql >>  4) & 0xFu) | ((((qh >>  0) >> sh1) & 1u) << 4)),
            d1 * float(((ql >> 12) & 0xFu) | ((((qh >>  8) >> sh1) & 1u) << 4)),
            d1 * float(((ql >> 20) & 0xFu) | ((((qh >> 16) >> sh1) & 1u) << 4)),
            d1 * float(((ql >> 28) & 0xFu) | ((((qh >> 24) >> sh1) & 1u) << 4)));
    } else if constexpr (QTYPE == INKLING_TYPE_Q6_K) {
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row_ptr) + tile;
        const int half = lane >> 4;
        const int qset = (lane >> 3) & 1;
        const int l    = (lane & 7) * 4;
        lw.off0 = half * 128 + qset * 32 + l;
        lw.off1 = lw.off0 + 64;
        const uint32_t ql = load_u32_unaligned(blk->ql + lane * 4);
        const uint32_t qh = load_u32_unaligned(blk->qh + half * 32 + l);
        const int is = l >> 4;
        const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
        const float d0 = d * float(blk->scales[half * 8 + is + qset * 2]);
        const float d1 = d * float(blk->scales[half * 8 + is + qset * 2 + 4]);
        const int sh0 = qset * 2;
        const int sh1 = qset * 2 + 4;
        lw.w0 = make_float4(
            d0 * float(int(((ql >>  0) & 0xFu) | ((((qh >>  0) >> sh0) & 3u) << 4)) - 32),
            d0 * float(int(((ql >>  8) & 0xFu) | ((((qh >>  8) >> sh0) & 3u) << 4)) - 32),
            d0 * float(int(((ql >> 16) & 0xFu) | ((((qh >> 16) >> sh0) & 3u) << 4)) - 32),
            d0 * float(int(((ql >> 24) & 0xFu) | ((((qh >> 24) >> sh0) & 3u) << 4)) - 32));
        lw.w1 = make_float4(
            d1 * float(int(((ql >>  4) & 0xFu) | ((((qh >>  0) >> sh1) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 12) & 0xFu) | ((((qh >>  8) >> sh1) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 20) & 0xFu) | ((((qh >> 16) >> sh1) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 28) & 0xFu) | ((((qh >> 24) >> sh1) & 3u) << 4)) - 32));
    } else if constexpr (QTYPE == INKLING_TYPE_IQ4_XS) {
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_ptr) + tile;
        const int ib = lane >> 2;
        const int j  = (lane & 3) * 4;
        lw.off0 = ib * 32 + j;
        lw.off1 = lw.off0 + 16;
        const uint32_t q4 = load_u32_unaligned(blk->qs + lane * 4);
        const uint2 lut = iq4nl_lookup8(q4);
        const uint16_t sh = load_u16_unaligned(&blk->scales_h);
        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                     | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = fp16_to_f32(load_u16_unaligned(&blk->d)) * float(ls - 32);
        const float4 v0 = unpack_i8x4_f32(lut.x);
        const float4 v1 = unpack_i8x4_f32(lut.y);
        lw.w0 = make_float4(dl * v0.x, dl * v0.y, dl * v0.z, dl * v0.w);
        lw.w1 = make_float4(dl * v1.x, dl * v1.y, dl * v1.z, dl * v1.w);
    } else if constexpr (QTYPE == INKLING_TYPE_IQ3_S) {
        const block_iq3_s* blk = reinterpret_cast<const block_iq3_s*>(row_ptr) + tile;
        const int ib32 = lane >> 2;
        const int l    = lane & 3;
        lw.off0 = lane * 8;
        lw.off1 = lw.off0 + 4;
        const uint16_t qs2 = load_u16_unaligned(blk->qs + lane * 2);
        const uint32_t qh_b = blk->qh[ib32];
        const uint32_t idx1 = (qs2 & 0xFFu) | ((qh_b << (8 - 2 * l)) & 256u);
        const uint32_t idx2 = (qs2 >> 8)    | ((qh_b << (7 - 2 * l)) & 256u);
        const uint32_t g1 = c_iq3s_grid[idx1];
        const uint32_t g2 = c_iq3s_grid[idx2];
        const uint8_t  sb = blk->signs[lane];
        const uint8_t  sc_b = blk->scales[ib32 >> 1];
        const int sc_nib = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 0x0F);
        const float db = fp16_to_f32(load_u16_unaligned(&blk->d)) * float(1 + 2 * sc_nib);
        lw.w0 = make_float4(
            ((sb & 0x01u) ? -db : db) * float((g1 >>  0) & 0xFFu),
            ((sb & 0x02u) ? -db : db) * float((g1 >>  8) & 0xFFu),
            ((sb & 0x04u) ? -db : db) * float((g1 >> 16) & 0xFFu),
            ((sb & 0x08u) ? -db : db) * float((g1 >> 24) & 0xFFu));
        lw.w1 = make_float4(
            ((sb & 0x10u) ? -db : db) * float((g2 >>  0) & 0xFFu),
            ((sb & 0x20u) ? -db : db) * float((g2 >>  8) & 0xFFu),
            ((sb & 0x40u) ? -db : db) * float((g2 >> 16) & 0xFFu),
            ((sb & 0x80u) ? -db : db) * float((g2 >> 24) & 0xFFu));
    } else if constexpr (QTYPE == INKLING_TYPE_Q4_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(row_ptr) + kb;
            const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
            const uint32_t q4 = load_u32_unaligned(blk->qs + j);
            lw.w0 = make_float4(d * float(int((q4 >> 0) & 0xFu) - 8), d * float(int((q4 >> 8) & 0xFu) - 8),
                                d * float(int((q4 >> 16) & 0xFu) - 8), d * float(int((q4 >> 24) & 0xFu) - 8));
            lw.w1 = make_float4(d * float(int((q4 >> 4) & 0xFu) - 8), d * float(int((q4 >> 12) & 0xFu) - 8),
                                d * float(int((q4 >> 20) & 0xFu) - 8), d * float(int((q4 >> 28) & 0xFu) - 8));
        }
    } else if constexpr (QTYPE == INKLING_TYPE_IQ4_NL) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(row_ptr) + kb;
            const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
            const uint32_t q4 = load_u32_unaligned(blk->qs + j);
            const uint2 lut = iq4nl_lookup8(q4);
            const float4 v0 = unpack_i8x4_f32(lut.x);
            const float4 v1 = unpack_i8x4_f32(lut.y);
            lw.w0 = make_float4(d * v0.x, d * v0.y, d * v0.z, d * v0.w);
            lw.w1 = make_float4(d * v1.x, d * v1.y, d * v1.z, d * v1.w);
        }
    } else if constexpr (QTYPE == INKLING_TYPE_Q5_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const block_q5_0* blk = reinterpret_cast<const block_q5_0*>(row_ptr) + kb;
            const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
            const uint32_t ql = load_u32_unaligned(blk->qs + j);
            const uint32_t qh = load_u32_unaligned(blk->qh);
            lw.w0 = make_float4(
                d * float(int(((ql >>  0) & 0xFu) | (((qh >> (j + 0)) & 1u) << 4)) - 16),
                d * float(int(((ql >>  8) & 0xFu) | (((qh >> (j + 1)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 16) & 0xFu) | (((qh >> (j + 2)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 24) & 0xFu) | (((qh >> (j + 3)) & 1u) << 4)) - 16));
            lw.w1 = make_float4(
                d * float(int(((ql >>  4) & 0xFu) | (((qh >> (j + 16)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 12) & 0xFu) | (((qh >> (j + 17)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 20) & 0xFu) | (((qh >> (j + 18)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 28) & 0xFu) | (((qh >> (j + 19)) & 1u) << 4)) - 16));
        }
    } else if constexpr (QTYPE == INKLING_TYPE_Q5_1) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const block_q5_1* blk = reinterpret_cast<const block_q5_1*>(row_ptr) + kb;
            const float d = fp16_to_f32(blk->d);
            const float m = fp16_to_f32(blk->m);
            const uint32_t ql = load_u32_unaligned(blk->qs + j);
            const uint32_t qh = load_u32_unaligned(blk->qh);
            lw.m0 = m;
            lw.m1 = m;
            lw.w0 = make_float4(
                d * float(((ql >>  0) & 0xFu) | (((qh >> (j + 0)) & 1u) << 4)),
                d * float(((ql >>  8) & 0xFu) | (((qh >> (j + 1)) & 1u) << 4)),
                d * float(((ql >> 16) & 0xFu) | (((qh >> (j + 2)) & 1u) << 4)),
                d * float(((ql >> 24) & 0xFu) | (((qh >> (j + 3)) & 1u) << 4)));
            lw.w1 = make_float4(
                d * float(((ql >>  4) & 0xFu) | (((qh >> (j + 16)) & 1u) << 4)),
                d * float(((ql >> 12) & 0xFu) | (((qh >> (j + 17)) & 1u) << 4)),
                d * float(((ql >> 20) & 0xFu) | (((qh >> (j + 18)) & 1u) << 4)),
                d * float(((ql >> 28) & 0xFu) | (((qh >> (j + 19)) & 1u) << 4)));
        }
    } else if constexpr (QTYPE == INKLING_TYPE_Q8_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 8;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 4;
        if (kb * 32 < K) {
            const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + kb;
            const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
            const float4 v0 = unpack_i8x4_f32(load_u32_unaligned(blk->qs + j));
            const float4 v1 = unpack_i8x4_f32(load_u32_unaligned(blk->qs + j + 4));
            lw.w0 = make_float4(d * v0.x, d * v0.y, d * v0.z, d * v0.w);
            lw.w1 = make_float4(d * v1.x, d * v1.y, d * v1.z, d * v1.w);
        }
    } else if constexpr (QTYPE == INKLING_TYPE_F32) {
        lw.off0 = lane * 8;
        lw.off1 = lane * 8 + 4;
        const int gk0 = tile * 256 + lw.off0;
        const float* fp = reinterpret_cast<const float*>(row_ptr);
        if (gk0 + 7 < K) {
            lw.w0 = *reinterpret_cast<const float4*>(fp + gk0);
            lw.w1 = *reinterpret_cast<const float4*>(fp + gk0 + 4);
        } else {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 8; ++i) if (gk0 + i < K) tmp[i] = fp[gk0 + i];
            lw.w0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            lw.w1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
    } else if constexpr (QTYPE == INKLING_TYPE_F16) {
        lw.off0 = lane * 8;
        lw.off1 = lane * 8 + 4;
        const int gk0 = tile * 256 + lw.off0;
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(row_ptr);
        if (gk0 + 7 < K) {
            const uint4 raw = *reinterpret_cast<const uint4*>(hp + gk0);
            lw.w0 = make_float4(fp16_to_f32(uint16_t(raw.x)), fp16_to_f32(uint16_t(raw.x >> 16)),
                                fp16_to_f32(uint16_t(raw.y)), fp16_to_f32(uint16_t(raw.y >> 16)));
            lw.w1 = make_float4(fp16_to_f32(uint16_t(raw.z)), fp16_to_f32(uint16_t(raw.z >> 16)),
                                fp16_to_f32(uint16_t(raw.w)), fp16_to_f32(uint16_t(raw.w >> 16)));
        } else {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 8; ++i) if (gk0 + i < K) tmp[i] = fp16_to_f32(hp[gk0 + i]);
            lw.w0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            lw.w1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
    } else if constexpr (QTYPE == INKLING_TYPE_BF16) {
        lw.off0 = lane * 8;
        lw.off1 = lane * 8 + 4;
        const int gk0 = tile * 256 + lw.off0;
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_ptr);
        if (gk0 + 7 < K) {
            const uint4 raw = *reinterpret_cast<const uint4*>(bp + gk0);
            lw.w0 = make_float4(bf16_to_f32(uint16_t(raw.x)), bf16_to_f32(uint16_t(raw.x >> 16)),
                                bf16_to_f32(uint16_t(raw.y)), bf16_to_f32(uint16_t(raw.y >> 16)));
            lw.w1 = make_float4(bf16_to_f32(uint16_t(raw.z)), bf16_to_f32(uint16_t(raw.z >> 16)),
                                bf16_to_f32(uint16_t(raw.w)), bf16_to_f32(uint16_t(raw.w >> 16)));
        } else {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 8; ++i) if (gk0 + i < K) tmp[i] = bf16_to_f32(bp[gk0 + i]);
            lw.w0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            lw.w1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
    } else if constexpr (QTYPE == INKLING_TYPE_GGML_NVFP4) {
        const int g_loc = lane >> 1; // 0..15 (16 groups of 16 = 256 elems)
        const int half8 = lane & 1;  // 0: elems 0..7 (lo), 1: elems 8..15 (hi)
        const int g_abs = tile * 16 + g_loc;
        lw.off0 = g_loc * 16 + half8 * 8;
        lw.off1 = lw.off0 + 4;
        if (g_abs * 16 < K) {
            const auto* blk = reinterpret_cast<const block_ggml_nvfp4*>(row_ptr) + (g_abs >> 2);
            const int sub = g_abs & 3;
            const float sc = ggml_ue4m3_raw_to_f32(blk->d[sub]);
            const uint32_t q0 = load_u32_unaligned(blk->qs + sub * 8 + 0);
            const uint32_t q1 = load_u32_unaligned(blk->qs + sub * 8 + 4);
            Half2 lo01, lo23, hi01, hi23, lo45, lo67, hi45, hi67;
            ggml_nvfp4_unpack8_half2(q0, lo01, lo23, hi01, hi23);
            ggml_nvfp4_unpack8_half2(q1, lo45, lo67, hi45, hi67);
            const Half2 a0 = half8 ? hi01 : lo01;
            const Half2 a1 = half8 ? hi23 : lo23;
            const Half2 a2 = half8 ? hi45 : lo45;
            const Half2 a3 = half8 ? hi67 : lo67;
            lw.w0 = make_float4(float(a0[0]) * sc, float(a0[1]) * sc, float(a1[0]) * sc, float(a1[1]) * sc);
            lw.w1 = make_float4(float(a2[0]) * sc, float(a2[1]) * sc, float(a3[0]) * sc, float(a3[1]) * sc);
        }
    } else if constexpr (QTYPE == INKLING_TYPE_NVFP4) {
        // Fallback lane loader for LM-head / generic callers
        const int g_loc = lane >> 1; // 0..15 (16 groups of 16 = 256 elems)
        const int h8    = lane & 1;  // 0..1 (8 elems)
        const int g_abs = tile * 16 + g_loc;
        lw.off0 = g_loc * 16 + h8 * 8;
        lw.off1 = lw.off0 + 4;
        if (g_abs * 16 < K) {
            const auto* blk = reinterpret_cast<const inkling_block_nvfp4_t*>(row_ptr) + (g_abs >> 3);
            const int gg = g_abs & 7;
            const uint32_t sc_byte = (blk->e4m3_scales[gg >> 2] >> ((gg & 3) * 8)) & 0xFFu;
            const float sc = e4m3fn_u8_to_f32(sc_byte);
            Half2 h01, h23, h45, h67;
            nvfp4_unpack8_half2(blk->qs[gg * 2 + h8], h01, h23, h45, h67);
            lw.w0 = make_float4(float(h01[0]) * sc, float(h01[1]) * sc, float(h23[0]) * sc, float(h23[1]) * sc);
            lw.w1 = make_float4(float(h45[0]) * sc, float(h45[1]) * sc, float(h67[0]) * sc, float(h67[1]) * sc);
        }
    } else if constexpr (QTYPE == INKLING_TYPE_MXFP8) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 8;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 4;
        if (kb * 32 < K) {
            const auto* blk = reinterpret_cast<const inkling_block_mxfp8_t*>(row_ptr) + (kb >> 2);
            const int sb = kb & 3;
            const float sc = ue8m0_u8_to_f32((blk->ue8m0_4 >> (sb * 8)) & 0xFFu);
            Half2 h01, h23, h45, h67;
            e4m3fn_u32_to_half2_pair(blk->fp8[sb * 8 + (j >> 2) + 0], h01, h23);
            e4m3fn_u32_to_half2_pair(blk->fp8[sb * 8 + (j >> 2) + 1], h45, h67);
            lw.w0 = make_float4(float(h01[0]) * sc, float(h01[1]) * sc, float(h23[0]) * sc, float(h23[1]) * sc);
            lw.w1 = make_float4(float(h45[0]) * sc, float(h45[1]) * sc, float(h67[0]) * sc, float(h67[1]) * sc);
        }
    } else { // ABYSS_102..105 generic fallback
        const int b_loc = lane >> 2;
        const int j     = lane & 3;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j * 4;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const NativeSub32W nw = load_native_sub32<QTYPE>(row_ptr, kb);
            const uint32_t ql = (j == 0) ? nw.qlo.x : ((j == 1) ? nw.qlo.y : ((j == 2) ? nw.qlo.z : nw.qlo.w));
            const uint32_t qh = (j == 0) ? nw.qhi.x : ((j == 1) ? nw.qhi.y : ((j == 2) ? nw.qhi.z : nw.qhi.w));
            lw.m0 = nw.m;
            lw.m1 = nw.m;
            lw.w0 = make_float4(nw.d * float((ql >> 0) & 0x1Fu), nw.d * float((ql >> 8) & 0x1Fu),
                                nw.d * float((ql >> 16) & 0x1Fu), nw.d * float((ql >> 24) & 0x1Fu));
            lw.w1 = make_float4(nw.d * float((qh >> 0) & 0x1Fu), nw.d * float((qh >> 8) & 0x1Fu),
                                nw.d * float((qh >> 16) & 0x1Fu), nw.d * float((qh >> 24) & 0x1Fu));
        }
    }
    return lw;
}

// ============================================================================
// Unified 16-Element Dequant-to-FP16-LDS Helper (ALL 19 formats -> WMMA!)
// Dequantizes elements [kb*32 + half16*16 .. +15] into dst[0..15].
// ============================================================================
template <int QTYPE>
__device__ __forceinline__ void dequant_q16_to_lds(
    const uint8_t* __restrict__ row_ptr, int kb, int half16, int K, _Float16* __restrict__ dst
) {
    const int k0 = kb * 32 + half16 * 16;
    if (k0 >= K) {
        const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
        *reinterpret_cast<Half8*>(dst + 0) = z;
        *reinterpret_cast<Half8*>(dst + 8) = z;
        return;
    }

    if constexpr (QTYPE == INKLING_TYPE_GGML_NVFP4) {
        const int g_abs = kb * 2 + half16;
        const auto* blk = reinterpret_cast<const block_ggml_nvfp4*>(row_ptr) + (g_abs >> 2);
        const int sub = g_abs & 3;
        const _Float16 sc_h = static_cast<_Float16>(ggml_ue4m3_raw_to_f32(blk->d[sub]));
        const Half2 sc2 = { sc_h, sc_h };
        const uint32_t q0 = load_u32_unaligned(blk->qs + sub * 8 + 0);
        const uint32_t q1 = load_u32_unaligned(blk->qs + sub * 8 + 4);
        Half2 lo01, lo23, hi01, hi23, lo45, lo67, hi45, hi67;
        ggml_nvfp4_unpack8_half2(q0, lo01, lo23, hi01, hi23);
        ggml_nvfp4_unpack8_half2(q1, lo45, lo67, hi45, hi67);
        lo01 *= sc2; lo23 *= sc2; lo45 *= sc2; lo67 *= sc2;
        hi01 *= sc2; hi23 *= sc2; hi45 *= sc2; hi67 *= sc2;
        *reinterpret_cast<Half8*>(dst + 0) = Half8{ lo01[0], lo01[1], lo23[0], lo23[1], lo45[0], lo45[1], lo67[0], lo67[1] };
        *reinterpret_cast<Half8*>(dst + 8) = Half8{ hi01[0], hi01[1], hi23[0], hi23[1], hi45[0], hi45[1], hi67[0], hi67[1] };
    } else if constexpr (QTYPE == INKLING_TYPE_NVFP4) {
        const auto* blk = reinterpret_cast<const inkling_block_nvfp4_t*>(row_ptr) + (kb >> 2);
        const int g = (kb & 3) * 2 + half16;
        const uint32_t sc_byte = (blk->e4m3_scales[g >> 2] >> ((g & 3) * 8)) & 0xFFu;
        const uint16_t sc_bits = static_cast<uint16_t>(e4m3fn_u8_to_f16_bits(sc_byte));
        _Float16 sc_h;
        __builtin_memcpy(&sc_h, &sc_bits, 2);
        const Half2 sc2 = { sc_h, sc_h };
        const uint2 q = *reinterpret_cast<const uint2*>(&blk->qs[g * 2]);
        Half2 h01, h23, h45, h67, h89, hab, hcd, hef;
        nvfp4_unpack8_half2(q.x, h01, h23, h45, h67);
        nvfp4_unpack8_half2(q.y, h89, hab, hcd, hef);
        h01 *= sc2; h23 *= sc2; h45 *= sc2; h67 *= sc2;
        h89 *= sc2; hab *= sc2; hcd *= sc2; hef *= sc2;
        *reinterpret_cast<Half8*>(dst + 0) = Half8{ h01[0], h01[1], h23[0], h23[1], h45[0], h45[1], h67[0], h67[1] };
        *reinterpret_cast<Half8*>(dst + 8) = Half8{ h89[0], h89[1], hab[0], hab[1], hcd[0], hcd[1], hef[0], hef[1] };
    } else if constexpr (QTYPE == INKLING_TYPE_MXFP8) {
        const auto* blk = reinterpret_cast<const inkling_block_mxfp8_t*>(row_ptr) + (kb >> 2);
        const int sb = kb & 3;
        const uint32_t e = (blk->ue8m0_4 >> (sb * 8)) & 0xFFu;
        const uint4 raw = *reinterpret_cast<const uint4*>(&blk->fp8[sb * 8 + half16 * 4]);
        Half2 h01, h23, h45, h67, h89, hab, hcd, hef;
        e4m3fn_u32_to_half2_pair(raw.x, h01, h23);
        e4m3fn_u32_to_half2_pair(raw.y, h45, h67);
        e4m3fn_u32_to_half2_pair(raw.z, h89, hab);
        e4m3fn_u32_to_half2_pair(raw.w, hcd, hef);
        if (e >= 113u && e <= 142u) {
            const uint16_t hbits = static_cast<uint16_t>((e - 112u) << 10);
            _Float16 sc_h;
            __builtin_memcpy(&sc_h, &hbits, 2);
            const Half2 sc2 = { sc_h, sc_h };
            h01 *= sc2; h23 *= sc2; h45 *= sc2; h67 *= sc2;
            h89 *= sc2; hab *= sc2; hcd *= sc2; hef *= sc2;
            *reinterpret_cast<Half8*>(dst + 0) = Half8{ h01[0], h01[1], h23[0], h23[1], h45[0], h45[1], h67[0], h67[1] };
            *reinterpret_cast<Half8*>(dst + 8) = Half8{ h89[0], h89[1], hab[0], hab[1], hcd[0], hcd[1], hef[0], hef[1] };
        } else {
            const float sc = ue8m0_u8_to_f32(e);
            *reinterpret_cast<Half8*>(dst + 0) = Half8{
                static_cast<_Float16>(float(h01[0]) * sc), static_cast<_Float16>(float(h01[1]) * sc),
                static_cast<_Float16>(float(h23[0]) * sc), static_cast<_Float16>(float(h23[1]) * sc),
                static_cast<_Float16>(float(h45[0]) * sc), static_cast<_Float16>(float(h45[1]) * sc),
                static_cast<_Float16>(float(h67[0]) * sc), static_cast<_Float16>(float(h67[1]) * sc)
            };
            *reinterpret_cast<Half8*>(dst + 8) = Half8{
                static_cast<_Float16>(float(h89[0]) * sc), static_cast<_Float16>(float(h89[1]) * sc),
                static_cast<_Float16>(float(hab[0]) * sc), static_cast<_Float16>(float(hab[1]) * sc),
                static_cast<_Float16>(float(hcd[0]) * sc), static_cast<_Float16>(float(hcd[1]) * sc),
                static_cast<_Float16>(float(hef[0]) * sc), static_cast<_Float16>(float(hef[1]) * sc)
            };
        }
    } else if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_G32 || QTYPE == INKLING_TYPE_ABYSS_Q5_G32 ||
                         QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6 || QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6) {
        // Half-only unpack (saves 2x bit-ops!) + 2x ds_write_b128 (saves 8x LDS writes!)
        float d, m;
        uint32_t w0, w1, w2, w3;
        const int nsh = half16 * 4;
        if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_G32) {
            const auto* blk = reinterpret_cast<const inkling_block_abyss_q4_g32_t*>(row_ptr) + kb;
            const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
            d = fp16_to_f32(uint16_t(dm));
            m = fp16_to_f32(uint16_t(dm >> 16));
            w0 = (blk->qs[0] >> nsh) & 0x0F0F0F0Fu;
            w1 = (blk->qs[1] >> nsh) & 0x0F0F0F0Fu;
            w2 = (blk->qs[2] >> nsh) & 0x0F0F0F0Fu;
            w3 = (blk->qs[3] >> nsh) & 0x0F0F0F0Fu;
        } else if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q5_G32) {
            const auto* blk = reinterpret_cast<const inkling_block_abyss_q5_g32_t*>(row_ptr) + kb;
            const uint32_t dm = *reinterpret_cast<const uint32_t*>(&blk->d);
            const uint32_t qh = blk->qh;
            d = fp16_to_f32(uint16_t(dm));
            m = fp16_to_f32(uint16_t(dm >> 16));
            const uint32_t b0 = half16 ? ((qh >> 0) & 0x10101010u) : ((qh << 4) & 0x10101010u);
            const uint32_t b1 = half16 ? ((qh >> 1) & 0x10101010u) : ((qh << 3) & 0x10101010u);
            const uint32_t b2 = half16 ? ((qh >> 2) & 0x10101010u) : ((qh << 2) & 0x10101010u);
            const uint32_t b3 = half16 ? ((qh >> 3) & 0x10101010u) : ((qh << 1) & 0x10101010u);
            w0 = ((blk->qs[0] >> nsh) & 0x0F0F0F0Fu) | b0;
            w1 = ((blk->qs[1] >> nsh) & 0x0F0F0F0Fu) | b1;
            w2 = ((blk->qs[2] >> nsh) & 0x0F0F0F0Fu) | b2;
            w3 = ((blk->qs[3] >> nsh) & 0x0F0F0F0Fu) | b3;
        } else if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6) {
            const auto* blk = reinterpret_cast<const inkling_block_abyss_q4_128z6_t*>(row_ptr) + (kb >> 2);
            const int sb = kb & 3;
            const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
            const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
            d = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
            m = -d * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.25f);
            const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
            const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
            w0 = (qa.x >> nsh) & 0x0F0F0F0Fu;
            w1 = (qa.y >> nsh) & 0x0F0F0F0Fu;
            w2 = (qb.x >> nsh) & 0x0F0F0F0Fu;
            w3 = (qb.y >> nsh) & 0x0F0F0F0Fu;
        } else { // INKLING_TYPE_ABYSS_Q5_128Z6
            const auto* blk = reinterpret_cast<const inkling_block_abyss_q5_128z6_t*>(row_ptr) + (kb >> 2);
            const int sb = kb & 3;
            const uint2 meta = *reinterpret_cast<const uint2*>(&blk->meta0);
            const float d_sup = fp16_to_f32(static_cast<uint16_t>((meta.x >> 24) | ((meta.y >> 16) & 0xFF00u)));
            d = d_sup * static_cast<float>((meta.x >> (sb * 6)) & 0x3Fu);
            m = -d * (static_cast<float>((meta.y >> (sb * 6)) & 0x3Fu) * 0.5f);
            const uint32_t qh = blk->qh[sb];
            const uint2 qa = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
            const uint2 qb = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
            const uint32_t b0 = half16 ? ((qh >> 0) & 0x10101010u) : ((qh << 4) & 0x10101010u);
            const uint32_t b1 = half16 ? ((qh >> 1) & 0x10101010u) : ((qh << 3) & 0x10101010u);
            const uint32_t b2 = half16 ? ((qh >> 2) & 0x10101010u) : ((qh << 2) & 0x10101010u);
            const uint32_t b3 = half16 ? ((qh >> 3) & 0x10101010u) : ((qh << 1) & 0x10101010u);
            w0 = ((qa.x >> nsh) & 0x0F0F0F0Fu) | b0;
            w1 = ((qa.y >> nsh) & 0x0F0F0F0Fu) | b1;
            w2 = ((qb.x >> nsh) & 0x0F0F0F0Fu) | b2;
            w3 = ((qb.y >> nsh) & 0x0F0F0F0Fu) | b3;
        }
        // Magic 0x6400 FP16 integer unpack (1024 + q, exact for q in 0..31!) + v_pk_fma_f16 -> 2.3x fewer VALU ops!
        const Half2 d2 = { static_cast<_Float16>(d), static_cast<_Float16>(d) };
        const Half2 m2 = { static_cast<_Float16>(m), static_cast<_Float16>(m) };
        const Half2 bias = { static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f) };
        auto unpack4_h2 = [&](uint32_t w, Half2& p01, Half2& p23) {
            p01 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, w, 0x05010500u)) + bias) * d2 + m2;
            p23 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, w, 0x05030502u)) + bias) * d2 + m2;
        };
        Half2 p0, p1, p2, p3;
        unpack4_h2(w0, p0, p1);
        unpack4_h2(w1, p2, p3);
        *reinterpret_cast<Half8*>(dst + 0) = Half8{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
        unpack4_h2(w2, p0, p1);
        unpack4_h2(w3, p2, p3);
        *reinterpret_cast<Half8*>(dst + 8) = Half8{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
    } else if constexpr (QTYPE == INKLING_TYPE_Q8_0) {
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + kb;
        const uint16_t dh_bits = load_u16_unaligned(&blk->d);
        _Float16 dh;
        __builtin_memcpy(&dh, &dh_bits, 2);
        const Half2 d2 = { dh, dh };
        const Half2 bias = { static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f) };
        auto unpack_i8x4 = [&](uint32_t raw, Half2& p01, Half2& p23) {
            const uint32_t u = raw ^ 0x80808080u; // int8[-128..127] -> uint8[0..255] -> 1024+u = 1152+q (exact FP16!)
            p01 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u, 0x05010500u)) + bias) * d2;
            p23 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u, 0x05030502u)) + bias) * d2;
        };
        Half2 p0, p1, p2, p3;
        unpack_i8x4(load_u32_unaligned(blk->qs + half16 * 16 +  0), p0, p1);
        unpack_i8x4(load_u32_unaligned(blk->qs + half16 * 16 +  4), p2, p3);
        *reinterpret_cast<Half8*>(dst + 0) = Half8{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
        unpack_i8x4(load_u32_unaligned(blk->qs + half16 * 16 +  8), p0, p1);
        unpack_i8x4(load_u32_unaligned(blk->qs + half16 * 16 + 12), p2, p3);
        *reinterpret_cast<Half8*>(dst + 8) = Half8{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
    } else if constexpr (QTYPE == INKLING_TYPE_Q4_0) {
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(row_ptr) + kb;
        const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
        const int sh = half16 * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q4 = load_u32_unaligned(blk->qs + j * 4) >> sh;
            dst[j * 4 + 0] = static_cast<_Float16>(d * float(int((q4 >>  0) & 0xFu) - 8));
            dst[j * 4 + 1] = static_cast<_Float16>(d * float(int((q4 >>  8) & 0xFu) - 8));
            dst[j * 4 + 2] = static_cast<_Float16>(d * float(int((q4 >> 16) & 0xFu) - 8));
            dst[j * 4 + 3] = static_cast<_Float16>(d * float(int((q4 >> 24) & 0xFu) - 8));
        }
    } else if constexpr (QTYPE == INKLING_TYPE_IQ4_NL) {
        const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(row_ptr) + kb;
        const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 lut = iq4nl_lookup8(load_u32_unaligned(blk->qs + j * 4));
            const float4 v = unpack_i8x4_f32(half16 ? lut.y : lut.x);
            dst[j * 4 + 0] = static_cast<_Float16>(d * v.x);
            dst[j * 4 + 1] = static_cast<_Float16>(d * v.y);
            dst[j * 4 + 2] = static_cast<_Float16>(d * v.z);
            dst[j * 4 + 3] = static_cast<_Float16>(d * v.w);
        }
    } else if constexpr (QTYPE == INKLING_TYPE_Q5_0) {
        const block_q5_0* blk = reinterpret_cast<const block_q5_0*>(row_ptr) + kb;
        const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
        const uint32_t qh = load_u32_unaligned(blk->qh) >> (half16 * 16);
        const int sh = half16 * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t ql = load_u32_unaligned(blk->qs + j * 4) >> sh;
            dst[j * 4 + 0] = static_cast<_Float16>(d * float(int(((ql >>  0) & 0xFu) | (((qh >> (j * 4 + 0)) & 1u) << 4)) - 16));
            dst[j * 4 + 1] = static_cast<_Float16>(d * float(int(((ql >>  8) & 0xFu) | (((qh >> (j * 4 + 1)) & 1u) << 4)) - 16));
            dst[j * 4 + 2] = static_cast<_Float16>(d * float(int(((ql >> 16) & 0xFu) | (((qh >> (j * 4 + 2)) & 1u) << 4)) - 16));
            dst[j * 4 + 3] = static_cast<_Float16>(d * float(int(((ql >> 24) & 0xFu) | (((qh >> (j * 4 + 3)) & 1u) << 4)) - 16));
        }
    } else if constexpr (QTYPE == INKLING_TYPE_Q5_1) {
        const block_q5_1* blk = reinterpret_cast<const block_q5_1*>(row_ptr) + kb;
        const float d = fp16_to_f32(blk->d);
        const float m = fp16_to_f32(blk->m);
        const uint32_t qh = load_u32_unaligned(blk->qh) >> (half16 * 16);
        const int sh = half16 * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t ql = load_u32_unaligned(blk->qs + j * 4) >> sh;
            dst[j * 4 + 0] = static_cast<_Float16>(fmaf(d, float(((ql >>  0) & 0xFu) | (((qh >> (j * 4 + 0)) & 1u) << 4)), m));
            dst[j * 4 + 1] = static_cast<_Float16>(fmaf(d, float(((ql >>  8) & 0xFu) | (((qh >> (j * 4 + 1)) & 1u) << 4)), m));
            dst[j * 4 + 2] = static_cast<_Float16>(fmaf(d, float(((ql >> 16) & 0xFu) | (((qh >> (j * 4 + 2)) & 1u) << 4)), m));
            dst[j * 4 + 3] = static_cast<_Float16>(fmaf(d, float(((ql >> 24) & 0xFu) | (((qh >> (j * 4 + 3)) & 1u) << 4)), m));
        }
    } else if constexpr (QTYPE == INKLING_TYPE_Q4_K) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row_ptr) + (kb >> 3);
        const int sub32 = kb & 7;
        const int pair  = sub32 >> 1;
        const int hi    = sub32 & 1;
        uint4 hdr;
        __builtin_memcpy(&hdr, blk, 16);
        const float d    = fp16_to_f32(uint16_t(hdr.x));
        const float dmin = fp16_to_f32(uint16_t(hdr.x >> 16));
        const int sh = (pair & 1) * 16;
        uint32_t sc_pair, mn_pair;
        if (pair < 2) {
            sc_pair = (hdr.y >> sh) & 0x3F3Fu;
            mn_pair = (hdr.z >> sh) & 0x3F3Fu;
        } else {
            const uint32_t w16 = (hdr.w >> sh) & 0xFFFFu;
            sc_pair = (w16 & 0x0F0Fu)        | (((hdr.y >> sh) & 0xC0C0u) >> 2);
            mn_pair = ((w16 >> 4) & 0x0F0Fu) | (((hdr.z >> sh) & 0xC0C0u) >> 2);
        }
        const float ds = d * float(hi ? (sc_pair >> 8) : (sc_pair & 0xFFu));
        const float dm = -dmin * float(hi ? (mn_pair >> 8) : (mn_pair & 0xFFu));
        const int nsh = hi * 4;
        const uint8_t* qp = blk->qs + pair * 32 + half16 * 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q4 = load_u32_unaligned(qp + j * 4) >> nsh;
            dst[j * 4 + 0] = static_cast<_Float16>(fmaf(ds, float((q4 >>  0) & 0xFu), dm));
            dst[j * 4 + 1] = static_cast<_Float16>(fmaf(ds, float((q4 >>  8) & 0xFu), dm));
            dst[j * 4 + 2] = static_cast<_Float16>(fmaf(ds, float((q4 >> 16) & 0xFu), dm));
            dst[j * 4 + 3] = static_cast<_Float16>(fmaf(ds, float((q4 >> 24) & 0xFu), dm));
        }
    } else if constexpr (QTYPE == INKLING_TYPE_Q5_K) {
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row_ptr) + (kb >> 3);
        const int sub32 = kb & 7;
        const int pair  = sub32 >> 1;
        const int hi    = sub32 & 1;
        uint4 hdr;
        __builtin_memcpy(&hdr, blk, 16);
        const float d    = fp16_to_f32(uint16_t(hdr.x));
        const float dmin = fp16_to_f32(uint16_t(hdr.x >> 16));
        const int sh = (pair & 1) * 16;
        uint32_t sc_pair, mn_pair;
        if (pair < 2) {
            sc_pair = (hdr.y >> sh) & 0x3F3Fu;
            mn_pair = (hdr.z >> sh) & 0x3F3Fu;
        } else {
            const uint32_t w16 = (hdr.w >> sh) & 0xFFFFu;
            sc_pair = (w16 & 0x0F0Fu)        | (((hdr.y >> sh) & 0xC0C0u) >> 2);
            mn_pair = ((w16 >> 4) & 0x0F0Fu) | (((hdr.z >> sh) & 0xC0C0u) >> 2);
        }
        const float ds = d * float(hi ? (sc_pair >> 8) : (sc_pair & 0xFFu));
        const float dm = -dmin * float(hi ? (mn_pair >> 8) : (mn_pair & 0xFFu));
        const int nsh = hi * 4;
        const int hsh = pair * 2 + hi;
        const uint8_t* qp = blk->qs + pair * 32 + half16 * 16;
        const uint8_t* hp = blk->qh + half16 * 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t ql = load_u32_unaligned(qp + j * 4) >> nsh;
            const uint32_t qh = load_u32_unaligned(hp + j * 4);
            dst[j * 4 + 0] = static_cast<_Float16>(fmaf(ds, float(((ql >>  0) & 0xFu) | ((((qh >>  0) >> hsh) & 1u) << 4)), dm));
            dst[j * 4 + 1] = static_cast<_Float16>(fmaf(ds, float(((ql >>  8) & 0xFu) | ((((qh >>  8) >> hsh) & 1u) << 4)), dm));
            dst[j * 4 + 2] = static_cast<_Float16>(fmaf(ds, float(((ql >> 16) & 0xFu) | ((((qh >> 16) >> hsh) & 1u) << 4)), dm));
            dst[j * 4 + 3] = static_cast<_Float16>(fmaf(ds, float(((ql >> 24) & 0xFu) | ((((qh >> 24) >> hsh) & 1u) << 4)), dm));
        }
    } else if constexpr (QTYPE == INKLING_TYPE_Q6_K) {
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row_ptr) + (kb >> 3);
        const int sub32 = kb & 7;
        const int half  = sub32 >> 2;
        const int q4s   = sub32 & 3; // 0:0..31, 1:32..63, 2:64..95, 3:96..127
        const int qset  = q4s & 1;
        const int hi    = q4s >> 1;
        const int l0    = half16 * 16;
        const float d   = fp16_to_f32(load_u16_unaligned(&blk->d));
        const float ds  = d * float(blk->scales[half * 8 + half16 + qset * 2 + hi * 4]);
        const int nsh   = hi * 4;
        const int hsh   = qset * 2 + hi * 4;
        const uint8_t* qp = blk->ql + half * 64 + qset * 32 + l0;
        const uint8_t* hp = blk->qh + half * 32 + l0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t ql = load_u32_unaligned(qp + j * 4) >> nsh;
            const uint32_t qh = load_u32_unaligned(hp + j * 4);
            dst[j * 4 + 0] = static_cast<_Float16>(ds * float(int(((ql >>  0) & 0xFu) | ((((qh >>  0) >> hsh) & 3u) << 4)) - 32));
            dst[j * 4 + 1] = static_cast<_Float16>(ds * float(int(((ql >>  8) & 0xFu) | ((((qh >>  8) >> hsh) & 3u) << 4)) - 32));
            dst[j * 4 + 2] = static_cast<_Float16>(ds * float(int(((ql >> 16) & 0xFu) | ((((qh >> 16) >> hsh) & 3u) << 4)) - 32));
            dst[j * 4 + 3] = static_cast<_Float16>(ds * float(int(((ql >> 24) & 0xFu) | ((((qh >> 24) >> hsh) & 3u) << 4)) - 32));
        }
    } else if constexpr (QTYPE == INKLING_TYPE_IQ4_XS) {
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_ptr) + (kb >> 3);
        const int ib = kb & 7;
        const uint16_t sh = load_u16_unaligned(&blk->scales_h);
        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                     | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = fp16_to_f32(load_u16_unaligned(&blk->d)) * float(ls - 32);
        const uint8_t* qp = blk->qs + ib * 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 lut = iq4nl_lookup8(load_u32_unaligned(qp + j * 4));
            const float4 v = unpack_i8x4_f32(half16 ? lut.y : lut.x);
            dst[j * 4 + 0] = static_cast<_Float16>(dl * v.x);
            dst[j * 4 + 1] = static_cast<_Float16>(dl * v.y);
            dst[j * 4 + 2] = static_cast<_Float16>(dl * v.z);
            dst[j * 4 + 3] = static_cast<_Float16>(dl * v.w);
        }
    } else if constexpr (QTYPE == INKLING_TYPE_IQ3_S) {
        const block_iq3_s* blk = reinterpret_cast<const block_iq3_s*>(row_ptr) + (kb >> 3);
        const int ib32 = kb & 7;
        const uint8_t sc_b = blk->scales[ib32 >> 1];
        const int sc_nib = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 0x0F);
        const float db = fp16_to_f32(load_u16_unaligned(&blk->d)) * float(1 + 2 * sc_nib);
        const uint32_t qh_b = blk->qh[ib32];
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = half16 * 2 + ll;
            const int lane_i = ib32 * 4 + l;
            const uint16_t qs2 = load_u16_unaligned(blk->qs + lane_i * 2);
            const uint32_t g1 = c_iq3s_grid[(qs2 & 0xFFu) | ((qh_b << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = c_iq3s_grid[(qs2 >> 8)    | ((qh_b << (7 - 2 * l)) & 256u)];
            const uint8_t  sb = blk->signs[lane_i];
            dst[ll * 8 + 0] = static_cast<_Float16>(((sb & 0x01u) ? -db : db) * float((g1 >>  0) & 0xFFu));
            dst[ll * 8 + 1] = static_cast<_Float16>(((sb & 0x02u) ? -db : db) * float((g1 >>  8) & 0xFFu));
            dst[ll * 8 + 2] = static_cast<_Float16>(((sb & 0x04u) ? -db : db) * float((g1 >> 16) & 0xFFu));
            dst[ll * 8 + 3] = static_cast<_Float16>(((sb & 0x08u) ? -db : db) * float((g1 >> 24) & 0xFFu));
            dst[ll * 8 + 4] = static_cast<_Float16>(((sb & 0x10u) ? -db : db) * float((g2 >>  0) & 0xFFu));
            dst[ll * 8 + 5] = static_cast<_Float16>(((sb & 0x20u) ? -db : db) * float((g2 >>  8) & 0xFFu));
            dst[ll * 8 + 6] = static_cast<_Float16>(((sb & 0x40u) ? -db : db) * float((g2 >> 16) & 0xFFu));
            dst[ll * 8 + 7] = static_cast<_Float16>(((sb & 0x80u) ? -db : db) * float((g2 >> 24) & 0xFFu));
        }
    } else if constexpr (QTYPE == INKLING_TYPE_F16) {
        const _Float16* hp = reinterpret_cast<const _Float16*>(row_ptr) + k0;
        if (k0 + 15 < K) {
            *reinterpret_cast<Half8*>(dst + 0) = *reinterpret_cast<const Half8*>(hp + 0);
            *reinterpret_cast<Half8*>(dst + 8) = *reinterpret_cast<const Half8*>(hp + 8);
        } else {
            for (int i = 0; i < 16; ++i) dst[i] = (k0 + i < K) ? hp[i] : static_cast<_Float16>(0.0f);
        }
    } else if constexpr (QTYPE == INKLING_TYPE_BF16) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_ptr) + k0;
        if (k0 + 15 < K) {
            const uint4 r0 = *reinterpret_cast<const uint4*>(bp + 0);
            const uint4 r1 = *reinterpret_cast<const uint4*>(bp + 8);
            *reinterpret_cast<Half8*>(dst + 0) = Half8{
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.x))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.x >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.y))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.y >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.z))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.z >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.w))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.w >> 16)))
            };
            *reinterpret_cast<Half8*>(dst + 8) = Half8{
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.x))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.x >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.y))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.y >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.z))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.z >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.w))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.w >> 16)))
            };
        } else {
            for (int i = 0; i < 16; ++i) dst[i] = (k0 + i < K) ? static_cast<_Float16>(bf16_to_f32(bp[i])) : static_cast<_Float16>(0.0f);
        }
    } else { // F32
        const float* fp = reinterpret_cast<const float*>(row_ptr) + k0;
        if (k0 + 15 < K) {
            const float4 v0 = *reinterpret_cast<const float4*>(fp +  0);
            const float4 v1 = *reinterpret_cast<const float4*>(fp +  4);
            const float4 v2 = *reinterpret_cast<const float4*>(fp +  8);
            const float4 v3 = *reinterpret_cast<const float4*>(fp + 12);
            *reinterpret_cast<Half8*>(dst + 0) = Half8{
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
            };
            *reinterpret_cast<Half8*>(dst + 8) = Half8{
                static_cast<_Float16>(v2.x), static_cast<_Float16>(v2.y),
                static_cast<_Float16>(v2.z), static_cast<_Float16>(v2.w),
                static_cast<_Float16>(v3.x), static_cast<_Float16>(v3.y),
                static_cast<_Float16>(v3.z), static_cast<_Float16>(v3.w)
            };
        } else {
            for (int i = 0; i < 16; ++i) dst[i] = (k0 + i < K) ? static_cast<_Float16>(fp[i]) : static_cast<_Float16>(0.0f);
        }
    }
}

// ============================================================================
// Unified 32-Element Dequant-to-FP16-LDS Helper (Single-Header Load, BK=64!)
// Eliminates 2x duplicate scale/meta/payload loads on NVFP4/MXFP8/ABYSS/Q8_0!
// ============================================================================
template <int QTYPE>
__device__ __forceinline__ void dequant_q32_to_lds(
    const uint8_t* __restrict__ row_ptr, int kb, int K, _Float16* __restrict__ dst
) {
    const int k0 = kb * 32;
    if (k0 >= K) {
        const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
        *reinterpret_cast<Half8*>(dst +  0) = z;
        *reinterpret_cast<Half8*>(dst +  8) = z;
        *reinterpret_cast<Half8*>(dst + 16) = z;
        *reinterpret_cast<Half8*>(dst + 24) = z;
        return;
    }

    if constexpr (QTYPE == INKLING_TYPE_NVFP4) {
        const auto* blk = reinterpret_cast<const inkling_block_nvfp4_t*>(row_ptr) + (kb >> 2);
        const int sb = kb & 3;
        const uint32_t sw = blk->e4m3_scales[sb >> 1];
        const int sh = (sb & 1) * 16;
        const uint16_t b0 = static_cast<uint16_t>(e4m3fn_u8_to_f16_bits((sw >> (sh + 0)) & 0xFFu));
        const uint16_t b1 = static_cast<uint16_t>(e4m3fn_u8_to_f16_bits((sw >> (sh + 8)) & 0xFFu));
        _Float16 sc0_h, sc1_h;
        __builtin_memcpy(&sc0_h, &b0, 2);
        __builtin_memcpy(&sc1_h, &b1, 2);
        const Half2 sc0 = { sc0_h, sc0_h };
        const Half2 sc1 = { sc1_h, sc1_h };
        const uint4 q = *reinterpret_cast<const uint4*>(&blk->qs[sb * 4]);
        Half2 h01, h23, h45, h67, h89, hab, hcd, hef;
        nvfp4_unpack8_half2(q.x, h01, h23, h45, h67);
        nvfp4_unpack8_half2(q.y, h89, hab, hcd, hef);
        h01 *= sc0; h23 *= sc0; h45 *= sc0; h67 *= sc0;
        h89 *= sc0; hab *= sc0; hcd *= sc0; hef *= sc0;
        *reinterpret_cast<Half8*>(dst +  0) = Half8{ h01[0], h01[1], h23[0], h23[1], h45[0], h45[1], h67[0], h67[1] };
        *reinterpret_cast<Half8*>(dst +  8) = Half8{ h89[0], h89[1], hab[0], hab[1], hcd[0], hcd[1], hef[0], hef[1] };
        nvfp4_unpack8_half2(q.z, h01, h23, h45, h67);
        nvfp4_unpack8_half2(q.w, h89, hab, hcd, hef);
        h01 *= sc1; h23 *= sc1; h45 *= sc1; h67 *= sc1;
        h89 *= sc1; hab *= sc1; hcd *= sc1; hef *= sc1;
        *reinterpret_cast<Half8*>(dst + 16) = Half8{ h01[0], h01[1], h23[0], h23[1], h45[0], h45[1], h67[0], h67[1] };
        *reinterpret_cast<Half8*>(dst + 24) = Half8{ h89[0], h89[1], hab[0], hab[1], hcd[0], hcd[1], hef[0], hef[1] };
    } else if constexpr (QTYPE == INKLING_TYPE_MXFP8) {
        const auto* blk = reinterpret_cast<const inkling_block_mxfp8_t*>(row_ptr) + (kb >> 2);
        const int sb = kb & 3;
        const uint32_t e = (blk->ue8m0_4 >> (sb * 8)) & 0xFFu;
        const bool fast_h = (e >= 113u && e <= 142u);
        _Float16 sc_h = static_cast<_Float16>(0.0f);
        float sc_f = 0.0f;
        if (fast_h) {
            const uint16_t hbits = static_cast<uint16_t>((e - 112u) << 10);
            __builtin_memcpy(&sc_h, &hbits, 2);
        } else {
            sc_f = ue8m0_u8_to_f32(e);
        }
        const Half2 sc2 = { sc_h, sc_h };
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 raw = *reinterpret_cast<const uint4*>(&blk->fp8[sb * 8 + h * 4]);
            Half2 h01, h23, h45, h67, h89, hab, hcd, hef;
            e4m3fn_u32_to_half2_pair(raw.x, h01, h23); e4m3fn_u32_to_half2_pair(raw.y, h45, h67);
            e4m3fn_u32_to_half2_pair(raw.z, h89, hab); e4m3fn_u32_to_half2_pair(raw.w, hcd, hef);
            if (fast_h) {
                h01 *= sc2; h23 *= sc2; h45 *= sc2; h67 *= sc2;
                h89 *= sc2; hab *= sc2; hcd *= sc2; hef *= sc2;
                *reinterpret_cast<Half8*>(dst + h * 16 + 0) = Half8{ h01[0], h01[1], h23[0], h23[1], h45[0], h45[1], h67[0], h67[1] };
                *reinterpret_cast<Half8*>(dst + h * 16 + 8) = Half8{ h89[0], h89[1], hab[0], hab[1], hcd[0], hcd[1], hef[0], hef[1] };
            } else {
                *reinterpret_cast<Half8*>(dst + h * 16 + 0) = Half8{
                    static_cast<_Float16>(float(h01[0]) * sc_f), static_cast<_Float16>(float(h01[1]) * sc_f),
                    static_cast<_Float16>(float(h23[0]) * sc_f), static_cast<_Float16>(float(h23[1]) * sc_f),
                    static_cast<_Float16>(float(h45[0]) * sc_f), static_cast<_Float16>(float(h45[1]) * sc_f),
                    static_cast<_Float16>(float(h67[0]) * sc_f), static_cast<_Float16>(float(h67[1]) * sc_f)
                };
                *reinterpret_cast<Half8*>(dst + h * 16 + 8) = Half8{
                    static_cast<_Float16>(float(h89[0]) * sc_f), static_cast<_Float16>(float(h89[1]) * sc_f),
                    static_cast<_Float16>(float(hab[0]) * sc_f), static_cast<_Float16>(float(hab[1]) * sc_f),
                    static_cast<_Float16>(float(hcd[0]) * sc_f), static_cast<_Float16>(float(hcd[1]) * sc_f),
                    static_cast<_Float16>(float(hef[0]) * sc_f), static_cast<_Float16>(float(hef[1]) * sc_f)
                };
            }
        }
    } else if constexpr (QTYPE == INKLING_TYPE_GGML_NVFP4) {
        const auto* blk = reinterpret_cast<const block_ggml_nvfp4*>(row_ptr) + (kb >> 1);
        const int sub0 = (kb & 1) * 2;
        const _Float16 sc0_h = static_cast<_Float16>(ggml_ue4m3_raw_to_f32(blk->d[sub0 + 0]));
        const _Float16 sc1_h = static_cast<_Float16>(ggml_ue4m3_raw_to_f32(blk->d[sub0 + 1]));
        const Half2 sc0 = { sc0_h, sc0_h };
        const Half2 sc1 = { sc1_h, sc1_h };
        Half2 lo01, lo23, hi01, hi23, lo45, lo67, hi45, hi67;
        ggml_nvfp4_unpack8_half2(load_u32_unaligned(blk->qs + (sub0 + 0) * 8 + 0), lo01, lo23, hi01, hi23);
        ggml_nvfp4_unpack8_half2(load_u32_unaligned(blk->qs + (sub0 + 0) * 8 + 4), lo45, lo67, hi45, hi67);
        lo01 *= sc0; lo23 *= sc0; lo45 *= sc0; lo67 *= sc0;
        hi01 *= sc0; hi23 *= sc0; hi45 *= sc0; hi67 *= sc0;
        *reinterpret_cast<Half8*>(dst +  0) = Half8{ lo01[0], lo01[1], lo23[0], lo23[1], lo45[0], lo45[1], lo67[0], lo67[1] };
        *reinterpret_cast<Half8*>(dst +  8) = Half8{ hi01[0], hi01[1], hi23[0], hi23[1], hi45[0], hi45[1], hi67[0], hi67[1] };
        ggml_nvfp4_unpack8_half2(load_u32_unaligned(blk->qs + (sub0 + 1) * 8 + 0), lo01, lo23, hi01, hi23);
        ggml_nvfp4_unpack8_half2(load_u32_unaligned(blk->qs + (sub0 + 1) * 8 + 4), lo45, lo67, hi45, hi67);
        lo01 *= sc1; lo23 *= sc1; lo45 *= sc1; lo67 *= sc1;
        hi01 *= sc1; hi23 *= sc1; hi45 *= sc1; hi67 *= sc1;
        *reinterpret_cast<Half8*>(dst + 16) = Half8{ lo01[0], lo01[1], lo23[0], lo23[1], lo45[0], lo45[1], lo67[0], lo67[1] };
        *reinterpret_cast<Half8*>(dst + 24) = Half8{ hi01[0], hi01[1], hi23[0], hi23[1], hi45[0], hi45[1], hi67[0], hi67[1] };
    } else if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_G32 || QTYPE == INKLING_TYPE_ABYSS_Q5_G32 ||
                         QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6 || QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6) {
        const NativeSub32W nw = load_native_sub32<QTYPE>(row_ptr, kb);
        const Half2 d2   = { static_cast<_Float16>(nw.d), static_cast<_Float16>(nw.d) };
        const Half2 m2   = { static_cast<_Float16>(nw.m), static_cast<_Float16>(nw.m) };
        const Half2 bias = { static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f) };
        auto write_q8 = [&](uint32_t a, uint32_t b, _Float16* out8) {
            const Half2 p0 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, a, 0x05010500u)) + bias) * d2 + m2;
            const Half2 p1 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, a, 0x05030502u)) + bias) * d2 + m2;
            const Half2 p2 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, b, 0x05010500u)) + bias) * d2 + m2;
            const Half2 p3 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, b, 0x05030502u)) + bias) * d2 + m2;
            *reinterpret_cast<Half8*>(out8) = Half8{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
        };
        write_q8(nw.qlo.x, nw.qlo.y, dst +  0);
        write_q8(nw.qlo.z, nw.qlo.w, dst +  8);
        write_q8(nw.qhi.x, nw.qhi.y, dst + 16);
        write_q8(nw.qhi.z, nw.qhi.w, dst + 24);
    } else if constexpr (QTYPE == INKLING_TYPE_Q8_0) {
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + kb;
        const uint16_t dh_bits = load_u16_unaligned(&blk->d);
        _Float16 dh;
        __builtin_memcpy(&dh, &dh_bits, 2);
        const Half2 d2   = { dh, dh };
        const Half2 bias = { static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f) };
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t u0 = load_u32_unaligned(blk->qs + g * 8 + 0) ^ 0x80808080u;
            const uint32_t u1 = load_u32_unaligned(blk->qs + g * 8 + 4) ^ 0x80808080u;
            const Half2 p0 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u)) + bias) * d2;
            const Half2 p1 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u)) + bias) * d2;
            const Half2 p2 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u)) + bias) * d2;
            const Half2 p3 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u)) + bias) * d2;
            *reinterpret_cast<Half8*>(dst + g * 8) = Half8{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
        }
    } else if constexpr (QTYPE == INKLING_TYPE_BF16) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_ptr) + k0;
        if (k0 + 31 < K) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 r = *reinterpret_cast<const uint4*>(bp + g * 8);
                *reinterpret_cast<Half8*>(dst + g * 8) = Half8{
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.x))),
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.x >> 16))),
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.y))),
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.y >> 16))),
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.z))),
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.z >> 16))),
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.w))),
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.w >> 16)))
                };
            }
        } else {
            for (int i = 0; i < 32; ++i) dst[i] = (k0 + i < K) ? static_cast<_Float16>(bf16_to_f32(bp[i])) : static_cast<_Float16>(0.0f);
        }
    } else {
        dequant_q16_to_lds<QTYPE>(row_ptr, kb, 0, K, dst +  0);
        dequant_q16_to_lds<QTYPE>(row_ptr, kb, 1, K, dst + 16);
    }
}

// ============================================================================
// 1. Utility Kernels: Activation Q8_1 Quantizer & Weight Dequantizer
// ============================================================================
__global__ __launch_bounds__(256)
void k_inkling_quantize_x_q8_1(
    const float* __restrict__ x_f32,
    inkling_block_q8_1_t* __restrict__ x_q8_1,
    int M,
    int K
) {
    const int n_blks = K >> 5;
    const int total  = M * n_blks;
    const int bid    = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane   = int(threadIdx.x) & 31;
    if (bid >= total) return;

    const int m  = bid / n_blks;
    const int kb = bid - m * n_blks;
    const float v = x_f32[size_t(m) * K + kb * 32 + lane];
    const float amax = wave32_max(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, static_cast<int32_t>(rintf(v * inv_d))));
    const float qsum = wave32_sum(static_cast<float>(q));

    inkling_block_q8_1_t* dst = x_q8_1 + bid;
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst->d = d;
        dst->s = d * qsum;
    }
}

template <int QTYPE>
__global__ __launch_bounds__(256)
void k_inkling_dequant_f32(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    float tensor_scale,
    int N,
    int K,
    size_t row_bytes
) {
    const int row  = int(blockIdx.y);
    const int tile = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int n_tiles = (K + 255) >> 8;
    if (row >= N || tile >= n_tiles) return;

    const uint8_t* rp = src + size_t(row) * row_bytes;
    const LaneWeights8 lw = load_gguf_lane_256<QTYPE>(rp, tile, K, lane);
    const int base = tile * 256;
    const float sc = tensor_scale;
    float* dp = dst + size_t(row) * K;
    const int k0 = base + lw.off0;
    const int k1 = base + lw.off1;
    if (k0 + 0 < K) dp[k0 + 0] = (lw.w0.x + lw.m0) * sc;
    if (k0 + 1 < K) dp[k0 + 1] = (lw.w0.y + lw.m0) * sc;
    if (k0 + 2 < K) dp[k0 + 2] = (lw.w0.z + lw.m0) * sc;
    if (k0 + 3 < K) dp[k0 + 3] = (lw.w0.w + lw.m0) * sc;
    if (k1 + 0 < K) dp[k1 + 0] = (lw.w1.x + lw.m1) * sc;
    if (k1 + 1 < K) dp[k1 + 1] = (lw.w1.y + lw.m1) * sc;
    if (k1 + 2 < K) dp[k1 + 2] = (lw.w1.z + lw.m1) * sc;
    if (k1 + 3 < K) dp[k1 + 3] = (lw.w1.w + lw.m1) * sc;
}

// ============================================================================
// 2A. Ultra-Fast Quarter-Wave fdot2 Decode Kernels for NVFP4 (106) & MXFP8 (107)
//     128 threads = 16 rows/WG (8 lanes/row = 1 exact 128-elem superblock/step!)
//     100% coalesced 64B (NVFP4) / 128B (MXFP8) loads, 100% lane util on K=1152/2304!
// ============================================================================
template <int M_TILE>
__global__ __launch_bounds__(128, 4)
void k_nvfp4_dense_decode(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int tid    = int(threadIdx.x);
    const int row_id = int(blockIdx.x) * 16 + (tid >> 3);
    const int g      = tid & 7; // 0..7 -> group of 16 elems inside 128-elem superblock!

    const int n_sup = K >> 7;
    const auto* row_blks = (row_id < N)
        ? reinterpret_cast<const inkling_block_nvfp4_t*>(w_raw + size_t(row_id) * row_bytes)
        : nullptr;

    if constexpr (M_TILE == 1) {
        if (row_blks == nullptr) return;
        float acc = 0.0f;
        const float* x_base = x + g * 16;
        for (int sup = 0; sup < n_sup; ++sup) {
            const inkling_block_nvfp4_t* blk = row_blks + sup;
            const uint32_t sc_byte = (blk->e4m3_scales[g >> 2] >> ((g & 3) * 8)) & 0xFFu;
            const float sc = e4m3fn_u8_to_f32(sc_byte);
            const uint2 q = *reinterpret_cast<const uint2*>(&blk->qs[g * 2]);
            Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
            nvfp4_unpack8_half2(q.x, w01, w23, w45, w67);
            nvfp4_unpack8_half2(q.y, w89, wab, wcd, wef);

            const float* xp = x_base + (sup << 7);
            const float4 x0 = *reinterpret_cast<const float4*>(xp +  0);
            const float4 x1 = *reinterpret_cast<const float4*>(xp +  4);
            const float4 x2 = *reinterpret_cast<const float4*>(xp +  8);
            const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
            float dg = fdot2_f16(w01, Half2{static_cast<_Float16>(x0.x), static_cast<_Float16>(x0.y)}, 0.0f);
            dg       = fdot2_f16(w23, Half2{static_cast<_Float16>(x0.z), static_cast<_Float16>(x0.w)}, dg);
            dg       = fdot2_f16(w45, Half2{static_cast<_Float16>(x1.x), static_cast<_Float16>(x1.y)}, dg);
            dg       = fdot2_f16(w67, Half2{static_cast<_Float16>(x1.z), static_cast<_Float16>(x1.w)}, dg);
            dg       = fdot2_f16(w89, Half2{static_cast<_Float16>(x2.x), static_cast<_Float16>(x2.y)}, dg);
            dg       = fdot2_f16(wab, Half2{static_cast<_Float16>(x2.z), static_cast<_Float16>(x2.w)}, dg);
            dg       = fdot2_f16(wcd, Half2{static_cast<_Float16>(x3.x), static_cast<_Float16>(x3.y)}, dg);
            dg       = fdot2_f16(wef, Half2{static_cast<_Float16>(x3.z), static_cast<_Float16>(x3.w)}, dg);
            acc      = fmaf(sc, dg, acc);
        }
        const float s = quarterwave8_sum(acc) * tensor_scale;
        if (g == 0) {
            if (add_residual) out[row_id] += s; else out[row_id] = s;
        }
        return;
    }

    __shared__ alignas(16) _Float16 s_X[M_TILE][128];

    float acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) acc[t] = 0.0f;

    for (int sup = 0; sup < n_sup; ++sup) {
        const int k0 = sup << 7;
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            s_X[t][tid] = (t < M) ? static_cast<_Float16>(x[size_t(t) * K + k0 + tid]) : static_cast<_Float16>(0.0f);
        }
        __syncthreads();

        if (row_blks != nullptr) {
            const inkling_block_nvfp4_t* blk = row_blks + sup;
            const uint32_t sc_byte = (blk->e4m3_scales[g >> 2] >> ((g & 3) * 8)) & 0xFFu;
            const float sc = e4m3fn_u8_to_f32(sc_byte);
            const uint2 q = *reinterpret_cast<const uint2*>(&blk->qs[g * 2]);
            Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
            nvfp4_unpack8_half2(q.x, w01, w23, w45, w67);
            nvfp4_unpack8_half2(q.y, w89, wab, wcd, wef);

            const int xoff = g * 16;
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                const Half2* xp = reinterpret_cast<const Half2*>(&s_X[t][xoff]);
                float dg = fdot2_f16(w01, xp[0], 0.0f);
                dg       = fdot2_f16(w23, xp[1], dg);
                dg       = fdot2_f16(w45, xp[2], dg);
                dg       = fdot2_f16(w67, xp[3], dg);
                dg       = fdot2_f16(w89, xp[4], dg);
                dg       = fdot2_f16(wab, xp[5], dg);
                dg       = fdot2_f16(wcd, xp[6], dg);
                dg       = fdot2_f16(wef, xp[7], dg);
                acc[t]   = fmaf(sc, dg, acc[t]);
            }
        }
        __syncthreads();
    }

    if (row_id < N) {
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            const float s = quarterwave8_sum(acc[t]) * tensor_scale;
            if (g == 0 && t < M) {
                const size_t idx = size_t(t) * N + row_id;
                if (add_residual) out[idx] += s; else out[idx] = s;
            }
        }
    }
}

template <int M_TILE>
__global__ __launch_bounds__(128, 4)
void k_mxfp8_dense_decode(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int tid    = int(threadIdx.x);
    const int row_id = int(blockIdx.x) * 16 + (tid >> 3);
    const int g      = tid & 7; // 0..7 -> 16 elems/lane inside 128-elem superblock!

    const int n_sup = K >> 7;
    const auto* row_blks = (row_id < N)
        ? reinterpret_cast<const inkling_block_mxfp8_t*>(w_raw + size_t(row_id) * row_bytes)
        : nullptr;

    if constexpr (M_TILE == 1) {
        if (row_blks == nullptr) return;
        float acc = 0.0f;
        const int sb = g >> 1;
        const float* x_base = x + g * 16;
        for (int sup = 0; sup < n_sup; ++sup) {
            const inkling_block_mxfp8_t* blk = row_blks + sup;
            const float sc = ue8m0_u8_to_f32((blk->ue8m0_4 >> (sb * 8)) & 0xFFu);
            const uint4 raw = *reinterpret_cast<const uint4*>(&blk->fp8[g * 4]);
            Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
            e4m3fn_u32_to_half2_pair(raw.x, w01, w23);
            e4m3fn_u32_to_half2_pair(raw.y, w45, w67);
            e4m3fn_u32_to_half2_pair(raw.z, w89, wab);
            e4m3fn_u32_to_half2_pair(raw.w, wcd, wef);

            const float* xp = x_base + (sup << 7);
            const float4 x0 = *reinterpret_cast<const float4*>(xp +  0);
            const float4 x1 = *reinterpret_cast<const float4*>(xp +  4);
            const float4 x2 = *reinterpret_cast<const float4*>(xp +  8);
            const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
            float dg = fdot2_f16(w01, Half2{static_cast<_Float16>(x0.x), static_cast<_Float16>(x0.y)}, 0.0f);
            dg       = fdot2_f16(w23, Half2{static_cast<_Float16>(x0.z), static_cast<_Float16>(x0.w)}, dg);
            dg       = fdot2_f16(w45, Half2{static_cast<_Float16>(x1.x), static_cast<_Float16>(x1.y)}, dg);
            dg       = fdot2_f16(w67, Half2{static_cast<_Float16>(x1.z), static_cast<_Float16>(x1.w)}, dg);
            dg       = fdot2_f16(w89, Half2{static_cast<_Float16>(x2.x), static_cast<_Float16>(x2.y)}, dg);
            dg       = fdot2_f16(wab, Half2{static_cast<_Float16>(x2.z), static_cast<_Float16>(x2.w)}, dg);
            dg       = fdot2_f16(wcd, Half2{static_cast<_Float16>(x3.x), static_cast<_Float16>(x3.y)}, dg);
            dg       = fdot2_f16(wef, Half2{static_cast<_Float16>(x3.z), static_cast<_Float16>(x3.w)}, dg);
            acc      = fmaf(sc, dg, acc);
        }
        const float s = quarterwave8_sum(acc) * tensor_scale;
        if (g == 0) {
            if (add_residual) out[row_id] += s; else out[row_id] = s;
        }
        return;
    }

    __shared__ alignas(16) _Float16 s_X[M_TILE][128];

    float acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) acc[t] = 0.0f;

    for (int sup = 0; sup < n_sup; ++sup) {
        const int k0 = sup << 7;
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            s_X[t][tid] = (t < M) ? static_cast<_Float16>(x[size_t(t) * K + k0 + tid]) : static_cast<_Float16>(0.0f);
        }
        __syncthreads();

        if (row_blks != nullptr) {
            const inkling_block_mxfp8_t* blk = row_blks + sup;
            const int sb = g >> 1;
            const float sc = ue8m0_u8_to_f32((blk->ue8m0_4 >> (sb * 8)) & 0xFFu);
            const uint4 raw = *reinterpret_cast<const uint4*>(&blk->fp8[g * 4]);
            Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
            e4m3fn_u32_to_half2_pair(raw.x, w01, w23);
            e4m3fn_u32_to_half2_pair(raw.y, w45, w67);
            e4m3fn_u32_to_half2_pair(raw.z, w89, wab);
            e4m3fn_u32_to_half2_pair(raw.w, wcd, wef);

            const int xoff = g * 16;
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                const Half2* xp = reinterpret_cast<const Half2*>(&s_X[t][xoff]);
                float dg = fdot2_f16(w01, xp[0], 0.0f);
                dg       = fdot2_f16(w23, xp[1], dg);
                dg       = fdot2_f16(w45, xp[2], dg);
                dg       = fdot2_f16(w67, xp[3], dg);
                dg       = fdot2_f16(w89, xp[4], dg);
                dg       = fdot2_f16(wab, xp[5], dg);
                dg       = fdot2_f16(wcd, xp[6], dg);
                dg       = fdot2_f16(wef, xp[7], dg);
                acc[t]   = fmaf(sc, dg, acc[t]);
            }
        }
        __syncthreads();
    }

    if (row_id < N) {
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            const float s = quarterwave8_sum(acc[t]) * tensor_scale;
            if (g == 0 && t < M) {
                const size_t idx = size_t(t) * N + row_id;
                if (add_residual) out[idx] += s; else out[idx] = s;
            }
        }
    }
}

template <int M_TILE>
__global__ __launch_bounds__(128, 4)
void k_ggml_nvfp4_dense_decode(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int tid    = int(threadIdx.x);
    const int row_id = int(blockIdx.x) * 16 + (tid >> 3);
    const int g      = tid & 7; // 0..7 -> 2 x block_ggml_nvfp4 (128 elems/step!)

    const int n_sup = (K + 127) >> 7;
    const auto* row_blks = (row_id < N)
        ? reinterpret_cast<const block_ggml_nvfp4*>(w_raw + size_t(row_id) * row_bytes)
        : nullptr;

    if constexpr (M_TILE == 1) {
        if (row_blks == nullptr) return;
        float acc = 0.0f;
        const int sub = g & 3;
        const float* x_base = x + g * 16;
        for (int sup = 0; sup < n_sup; ++sup) {
            const int blk_idx = (sup << 1) + (g >> 2);
            if (blk_idx * 64 < K) {
                const block_ggml_nvfp4* blk = row_blks + blk_idx;
                const float sc = ggml_ue4m3_raw_to_f32(blk->d[sub]);
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk->qs + sub * 8);
                Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
                ggml_nvfp4_unpack8_half2(qp[0], w01, w23, w89, wab);
                ggml_nvfp4_unpack8_half2(qp[1], w45, w67, wcd, wef);

                const float* xp = x_base + (sup << 7);
                const float4 x0 = *reinterpret_cast<const float4*>(xp +  0);
                const float4 x1 = *reinterpret_cast<const float4*>(xp +  4);
                const float4 x2 = *reinterpret_cast<const float4*>(xp +  8);
                const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
                float dg = fdot2_f16(w01, Half2{static_cast<_Float16>(x0.x), static_cast<_Float16>(x0.y)}, 0.0f);
                dg       = fdot2_f16(w23, Half2{static_cast<_Float16>(x0.z), static_cast<_Float16>(x0.w)}, dg);
                dg       = fdot2_f16(w45, Half2{static_cast<_Float16>(x1.x), static_cast<_Float16>(x1.y)}, dg);
                dg       = fdot2_f16(w67, Half2{static_cast<_Float16>(x1.z), static_cast<_Float16>(x1.w)}, dg);
                dg       = fdot2_f16(w89, Half2{static_cast<_Float16>(x2.x), static_cast<_Float16>(x2.y)}, dg);
                dg       = fdot2_f16(wab, Half2{static_cast<_Float16>(x2.z), static_cast<_Float16>(x2.w)}, dg);
                dg       = fdot2_f16(wcd, Half2{static_cast<_Float16>(x3.x), static_cast<_Float16>(x3.y)}, dg);
                dg       = fdot2_f16(wef, Half2{static_cast<_Float16>(x3.z), static_cast<_Float16>(x3.w)}, dg);
                acc      = fmaf(sc, dg, acc);
            }
        }
        const float s = quarterwave8_sum(acc) * tensor_scale;
        if (g == 0) {
            if (add_residual) out[row_id] += s; else out[row_id] = s;
        }
        return;
    }

    __shared__ alignas(16) _Float16 s_X[M_TILE][128];

    float acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) acc[t] = 0.0f;

    for (int sup = 0; sup < n_sup; ++sup) {
        const int k0 = sup << 7;
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            s_X[t][tid] = (t < M && k0 + tid < K)
                ? static_cast<_Float16>(x[size_t(t) * K + k0 + tid])
                : static_cast<_Float16>(0.0f);
        }
        __syncthreads();

        const int blk_idx = (sup << 1) + (g >> 2);
        if (row_blks != nullptr && blk_idx * 64 < K) {
            const block_ggml_nvfp4* blk = row_blks + blk_idx;
            const int sub = g & 3;
            const float sc = ggml_ue4m3_raw_to_f32(blk->d[sub]);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk->qs + sub * 8);
            Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
            ggml_nvfp4_unpack8_half2(qp[0], w01, w23, w89, wab);
            ggml_nvfp4_unpack8_half2(qp[1], w45, w67, wcd, wef);

            const int xoff = g * 16;
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                const Half2* xp = reinterpret_cast<const Half2*>(&s_X[t][xoff]);
                float dg = fdot2_f16(w01, xp[0], 0.0f);
                dg       = fdot2_f16(w23, xp[1], dg);
                dg       = fdot2_f16(w45, xp[2], dg);
                dg       = fdot2_f16(w67, xp[3], dg);
                dg       = fdot2_f16(w89, xp[4], dg);
                dg       = fdot2_f16(wab, xp[5], dg);
                dg       = fdot2_f16(wcd, xp[6], dg);
                dg       = fdot2_f16(wef, xp[7], dg);
                acc[t]   = fmaf(sc, dg, acc[t]);
            }
        }
        __syncthreads();
    }

    if (row_id < N) {
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            const float s = quarterwave8_sum(acc[t]) * tensor_scale;
            if (g == 0 && t < M) {
                const size_t idx = size_t(t) * N + row_id;
                if (add_residual) out[idx] += s; else out[idx] = s;
            }
        }
    }
}

// ============================================================================
// 2B. High-BW Abyss-Native (102..105) Decode (M=1..8, F32 & Q8_1 sudot4)
// ============================================================================
template <int QTYPE, int M_TILE>
__global__ __launch_bounds__(256)
void k_native_dense_decode_f32(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int wave   = int(threadIdx.x) >> 5;
    const int lane   = int(threadIdx.x) & 31;
    const int row_id = int(blockIdx.x) * 8 + wave;
    if (row_id >= N) return;

    const uint8_t* rp = w_raw + size_t(row_id) * row_bytes;
    const int n_blks  = K >> 5;
    float acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) acc[t] = 0.0f;

    for (int kb = lane; kb < n_blks; kb += 32) {
        const NativeSub32W nw = load_native_sub32<QTYPE>(rp, kb);
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            if (t < M) acc[t] = dot_native_sub32_f32(nw, x + size_t(t) * K + kb * 32, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        const float s = wave32_sum(acc[t]) * tensor_scale;
        if (lane == 0 && t < M) {
            const size_t idx = size_t(t) * N + row_id;
            if (add_residual) out[idx] += s; else out[idx] = s;
        }
    }
}

template <int QTYPE, int M_TILE>
__global__ __launch_bounds__(256)
void k_native_dense_decode_q8_1(
    const uint8_t* __restrict__ w_raw,
    const inkling_block_q8_1_t* __restrict__ x_q8_1,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int wave   = int(threadIdx.x) >> 5;
    const int lane   = int(threadIdx.x) & 31;
    const int row_id = int(blockIdx.x) * 8 + wave;
    if (row_id >= N) return;

    const uint8_t* rp = w_raw + size_t(row_id) * row_bytes;
    const int n_blks  = K >> 5;
    float acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) acc[t] = 0.0f;

    for (int kb = lane; kb < n_blks; kb += 32) {
        const NativeSub32W nw = load_native_sub32<QTYPE>(rp, kb);
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            if (t < M) {
                const auto* xb = x_q8_1 + size_t(t) * n_blks + kb;
                const uint4 xlo = *reinterpret_cast<const uint4*>(&xb->qs[0]);
                const uint4 xhi = *reinterpret_cast<const uint4*>(&xb->qs[16]);
                const float2 xds = make_float2(xb->d, xb->s);
                acc[t] = dot_native_sub32_q8_1(nw, xlo, xhi, xds, acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        const float s = wave32_sum(acc[t]);
        if (lane == 0 && t < M) {
            const size_t idx = size_t(t) * N + row_id;
            if (add_residual) out[idx] += s; else out[idx] = s;
        }
    }
}

// ============================================================================
// 2C. Standard GGUF & Float Wave32 Decode GEMV (M = 1..8)
// ============================================================================
template <int QTYPE, int M_TILE>
__global__ __launch_bounds__(256)
void k_gguf_dense_decode(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int wave   = int(threadIdx.x) >> 5;
    const int lane   = int(threadIdx.x) & 31;
    const int row_id = int(blockIdx.x) * 8 + wave;
    if (row_id >= N) return;

    const uint8_t* rp = w_raw + size_t(row_id) * row_bytes;
    const int n_tiles = (K + 255) >> 8;

    float acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) acc[t] = 0.0f;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const LaneWeights8 lw = load_gguf_lane_256<QTYPE>(rp, tile, K, lane);
        const int base = tile * 256;
        const int k0   = base + lw.off0;
        const int k1   = base + lw.off1;
        if (k0 + 3 < K && k1 + 3 < K) {
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                if (t < M) {
                    const float* xt = x + size_t(t) * K;
                    const float4 x0 = *reinterpret_cast<const float4*>(xt + k0);
                    const float4 x1 = *reinterpret_cast<const float4*>(xt + k1);
                    float a = acc[t];
                    a = fmaf(lw.w0.x, x0.x, fmaf(lw.w0.y, x0.y, fmaf(lw.w0.z, x0.z, fmaf(lw.w0.w, x0.w, a))));
                    a = fmaf(lw.w1.x, x1.x, fmaf(lw.w1.y, x1.y, fmaf(lw.w1.z, x1.z, fmaf(lw.w1.w, x1.w, a))));
                    if constexpr (QTYPE == INKLING_TYPE_Q4_K || QTYPE == INKLING_TYPE_Q5_K || QTYPE == INKLING_TYPE_Q5_1) {
                        a = fmaf(lw.m0, sum4_f32(x0), fmaf(lw.m1, sum4_f32(x1), a));
                    }
                    acc[t] = a;
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                if (t < M) {
                    const float* xt = x + size_t(t) * K;
                    const float w0a[4] = { lw.w0.x, lw.w0.y, lw.w0.z, lw.w0.w };
                    const float w1a[4] = { lw.w1.x, lw.w1.y, lw.w1.z, lw.w1.w };
                    float a = acc[t];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (k0 + i < K) a = fmaf(w0a[i] + lw.m0, xt[k0 + i], a);
                        if (k1 + i < K) a = fmaf(w1a[i] + lw.m1, xt[k1 + i], a);
                    }
                    acc[t] = a;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        const float s = wave32_sum(acc[t]) * tensor_scale;
        if (lane == 0 && t < M) {
            const size_t idx = size_t(t) * N + row_id;
            if (add_residual) out[idx] += s; else out[idx] = s;
        }
    }
}

// Fast Q8_0 sudot4 Q8_1 decode GEMV (for Inkling-Native-Q8 attn/LM-head)
template <int M_TILE>
__global__ __launch_bounds__(256)
void k_q8_0_dense_decode_q8_1(
    const uint8_t* __restrict__ w_raw,
    const inkling_block_q8_1_t* __restrict__ x_q8_1,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int wave   = int(threadIdx.x) >> 5;
    const int lane   = int(threadIdx.x) & 31;
    const int row_id = int(blockIdx.x) * 8 + wave;
    if (row_id >= N) return;

    const auto* rp = reinterpret_cast<const block_q8_0*>(w_raw + size_t(row_id) * row_bytes);
    const int n_blks = K >> 5;
    float acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) acc[t] = 0.0f;

    for (int kb = lane; kb < n_blks; kb += 32) {
        const block_q8_0* blk = rp + kb;
        const float dw = fp16_to_f32(load_u16_unaligned(&blk->d));
        uint32_t wq[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wq[j] = load_u32_unaligned(blk->qs + j * 4);
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            if (t < M) {
                const auto* xb = x_q8_1 + size_t(t) * n_blks + kb;
                const uint32_t* xq = reinterpret_cast<const uint32_t*>(xb->qs);
                int32_t id = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) id = dot4_i8(wq[j], xq[j], id);
                acc[t] = fmaf(dw * xb->d, static_cast<float>(id), acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        const float s = wave32_sum(acc[t]);
        if (lane == 0 && t < M) {
            const size_t idx = size_t(t) * N + row_id;
            if (add_residual) out[idx] += s; else out[idx] = s;
        }
    }
}

// ============================================================================
// 2C-2. Multi-CU Wide-K Decode GEMV for Small-N Float Weights (ctrl_down N=64,
//       moe_router N=128, M=1..8): 1 WG per output row -> 64..128 WGs across all 40 CUs!
// ============================================================================
template <int QTYPE, int M_TILE>
__global__ __launch_bounds__(256, 4)
void k_float_dense_decode_wide_k(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int row_id = int(blockIdx.x);
    if (row_id >= N) return;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* rp = w_raw + size_t(row_id) * row_bytes;
    float acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) acc[t] = 0.0f;

    if ((K & 3) == 0) {
        const int K4 = K >> 2;
        for (int i = tid; i < K4; i += 256) {
            float4 wv;
            if constexpr (QTYPE == INKLING_TYPE_F32) {
                wv = reinterpret_cast<const float4*>(rp)[i];
            } else if constexpr (QTYPE == INKLING_TYPE_BF16) {
                const uint2 raw = reinterpret_cast<const uint2*>(rp)[i];
                wv = make_float4(
                    bf16_to_f32(uint16_t(raw.x)),
                    bf16_to_f32(uint16_t(raw.x >> 16)),
                    bf16_to_f32(uint16_t(raw.y)),
                    bf16_to_f32(uint16_t(raw.y >> 16)));
            } else {
                const uint2 raw = reinterpret_cast<const uint2*>(rp)[i];
                wv = make_float4(
                    fp16_to_f32(uint16_t(raw.x)),
                    fp16_to_f32(uint16_t(raw.x >> 16)),
                    fp16_to_f32(uint16_t(raw.y)),
                    fp16_to_f32(uint16_t(raw.y >> 16)));
            }
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                if (t < M) {
                    const float4 xv = reinterpret_cast<const float4*>(x + size_t(t) * K)[i];
                    acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                }
            }
        }
    } else {
        for (int k = tid; k < K; k += 256) {
            float wv;
            if constexpr (QTYPE == INKLING_TYPE_F32)       wv = reinterpret_cast<const float*>(rp)[k];
            else if constexpr (QTYPE == INKLING_TYPE_BF16) wv = bf16_to_f32(reinterpret_cast<const uint16_t*>(rp)[k]);
            else                                           wv = fp16_to_f32(reinterpret_cast<const uint16_t*>(rp)[k]);
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                if (t < M) acc[t] = fmaf(wv, x[size_t(t) * K + k], acc[t]);
            }
        }
    }

    __shared__ float s_w[M_TILE][8];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        const float ws = wave32_sum(acc[t]);
        if (lane == 0) s_w[t][wave] = ws;
    }
    __syncthreads();

    if (wave == 0 && lane < 8) {
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            if (t < M) {
                float v = s_w[t][lane];
                v += __shfl_xor(v, 4, 8);
                v += __shfl_xor(v, 2, 8);
                v += __shfl_xor(v, 1, 8);
                if (lane == 0) {
                    const size_t idx = size_t(t) * N + row_id;
                    const float sv = v * tensor_scale;
                    if (add_residual) out[idx] += sv; else out[idx] = sv;
                }
            }
        }
    }
}

// ============================================================================
// 2D. High-Throughput Prefill WMMA Dense GEMM (M > 8) — ALL Formats!
//     - 128x128 BK=32 (8 waves, 20.5 KiB LDS, ~35+ TFLOPS on gfx1151, 0 spills!)
//     -  64x64  BK=64 (4 waves, 18.4 KiB LDS, handles all medium shapes, 0 spills!)
//     -  32x64  BK=64 (4 waves, 13.8 KiB LDS, 4x-8x higher CU occupancy for N<=128!)
//     - Exact FP32 64x64 BK=16 register-tiled GEMM for F32 weights
// ============================================================================
// Narrow-N High-CU-Occupancy Prefill WMMA (N <= 64, M >= 256: ctrl_down N=64 K=4608, sink N=24, dyn_taps N=32!)
// BM=16, BN=64, BK=64, 4 waves (128t), 11.5 KiB LDS (5 WGs/CU!), 128 WGs @ M=2048 (zero 64-WG tail!)
template <int QTYPE>
__global__ __launch_bounds__(128, 5)
void k_inkling_prefill_wmma_16x64_bk64(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int bm      = int(blockIdx.x) * 16;
    const int bn      = int(blockIdx.y) * 64;
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 5;   // 0..3 -> 16 N/wave
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;

    __shared__ alignas(16) _Float16 s_A[16][72];
    __shared__ alignas(16) _Float16 s_B[64][72];

    Float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};

    // 8 threads per row of s_A -> 8 * 8 = 64 floats = 256B coalesced per row!
    const int a_row   = tid >> 3;        // 0..15
    const int a_col8  = (tid & 7) * 8;   // 0, 8, ..., 56
    const int b_row   = tid >> 1;        // 0..63
    const int b_h     = tid & 1;         // 0..1 -> 32 elems/t
    const int gm_load = bm + a_row;
    const int gn_load = bn + b_row;
    const float* xp_base = (gm_load < M) ? (x + size_t(gm_load) * K + a_col8) : nullptr;
    const uint8_t* rp    = (gn_load < N) ? (w_raw + size_t(gn_load) * row_bytes) : nullptr;

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int kb = (k0 >> 5) + b_h;
        _Float16* adst = &s_A[a_row][a_col8];
        if (xp_base != nullptr && k0 + a_col8 + 7 < K) {
            const float* xp = xp_base + k0;
            const float4 v0 = *reinterpret_cast<const float4*>(xp + 0);
            const float4 v1 = *reinterpret_cast<const float4*>(xp + 4);
            *reinterpret_cast<Half8*>(adst) = Half8{
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
            };
        } else if (xp_base != nullptr) {
            for (int q = 0; q < 8; ++q) {
                const int gk = k0 + a_col8 + q;
                adst[q] = (gk < K) ? static_cast<_Float16>(x[size_t(gm_load) * K + gk]) : static_cast<_Float16>(0.0f);
            }
        } else {
            *reinterpret_cast<Half8*>(adst) = Half8{0, 0, 0, 0, 0, 0, 0, 0};
        }

        if (rp != nullptr) {
            dequant_q32_to_lds<QTYPE>(rp, kb, K, &s_B[b_row][b_h * 32]);
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_B[b_row][b_h * 32 + q * 8]) = z;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const Half16 a = load_half16_lds(&s_A[lane16][ko]);
            const Half16 b = load_half16_lds(&s_B[wave * 16 + lane16][ko]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c0);
        }
        __syncthreads();
    }

    const int gn = bn + wave * 16 + lane16;
    if (gn < N) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gm = bm + (2 * j + lane_hi);
            if (gm < M) {
                const size_t off = size_t(gm) * N + gn;
                const float v = c0[j] * tensor_scale;
                if (add_residual) out[off] += v; else out[off] = v;
            }
        }
    }
}

template <int QTYPE>
__global__ __launch_bounds__(128, 4)
void k_inkling_prefill_wmma_32x64_bk64(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int bm      = int(blockIdx.x) * 32;
    const int bn      = int(blockIdx.y) * 64;
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 1; // 0..1 -> 16 M/wave
    const int wave_n  = wave & 1;  // 0..1 -> 32 N/wave (2 tiles!)

    __shared__ alignas(16) _Float16 s_A[32][72];
    __shared__ alignas(16) _Float16 s_B[64][72];

    Float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int a_row   = tid >> 2;         // 0..31
    const int a_q     = (tid & 3) * 16;   // 0, 16, 32, 48
    const int b_row   = tid >> 1;         // 0..63
    const int b_h     = tid & 1;          // 0..1 -> 32 elems/thread
    const int gm_load = bm + a_row;
    const int gn_load = bn + b_row;
    const float* xp_base = (gm_load < M) ? (x + size_t(gm_load) * K + a_q) : nullptr;
    const uint8_t* rp    = (gn_load < N) ? (w_raw + size_t(gn_load) * row_bytes) : nullptr;

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int kb = (k0 >> 5) + b_h;
        _Float16* adst = &s_A[a_row][a_q];
        if (xp_base != nullptr && k0 + a_q + 15 < K) {
            const float* xp = xp_base + k0;
            const float4 v0 = *reinterpret_cast<const float4*>(xp +  0);
            const float4 v1 = *reinterpret_cast<const float4*>(xp +  4);
            const float4 v2 = *reinterpret_cast<const float4*>(xp +  8);
            const float4 v3 = *reinterpret_cast<const float4*>(xp + 12);
            *reinterpret_cast<Half8*>(adst + 0) = Half8{
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
            };
            *reinterpret_cast<Half8*>(adst + 8) = Half8{
                static_cast<_Float16>(v2.x), static_cast<_Float16>(v2.y),
                static_cast<_Float16>(v2.z), static_cast<_Float16>(v2.w),
                static_cast<_Float16>(v3.x), static_cast<_Float16>(v3.y),
                static_cast<_Float16>(v3.z), static_cast<_Float16>(v3.w)
            };
        } else if (xp_base != nullptr) {
            for (int q = 0; q < 16; ++q) {
                const int gk = k0 + a_q + q;
                adst[q] = (gk < K) ? static_cast<_Float16>(x[size_t(gm_load) * K + gk]) : static_cast<_Float16>(0.0f);
            }
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            *reinterpret_cast<Half8*>(adst + 0) = z;
            *reinterpret_cast<Half8*>(adst + 8) = z;
        }

        if (rp != nullptr) {
            dequant_q32_to_lds<QTYPE>(rp, kb, K, &s_B[b_row][b_h * 32]);
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_B[b_row][b_h * 32 + q * 8]) = z;
        }
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const Half16 a  = load_half16_lds(&s_A[wave_m * 16 + lane16][ko]);
            const Half16 b0 = load_half16_lds(&s_B[wave_n * 32 +  0 + lane16][ko]);
            const Half16 b1 = load_half16_lds(&s_B[wave_n * 32 + 16 + lane16][ko]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, c1);
        }
        __syncthreads();
    }

    const int gn0 = bn + wave_n * 32 + lane16;
    const int gn1 = gn0 + 16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int gm = bm + wave_m * 16 + (2 * j + lane_hi);
        if (gm < M) {
            if (gn0 < N) {
                const size_t off = size_t(gm) * N + gn0;
                const float v = c0[j] * tensor_scale;
                if (add_residual) out[off] += v; else out[off] = v;
            }
            if (gn1 < N) {
                const size_t off = size_t(gm) * N + gn1;
                const float v = c1[j] * tensor_scale;
                if (add_residual) out[off] += v; else out[off] = v;
            }
        }
    }
}

template <int QTYPE>
__global__ __launch_bounds__(128, 4)
void k_inkling_prefill_wmma_64x64_bk64(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    // 2D MALL tile swizzle: group 8 M-tiles (512 rows = ~4.5-6 MiB X) across N so BOTH X-slice & W stay hot in 32 MiB MALL!
    const int tile_id   = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);
    const int grp_m     = 8;
    const int num_n     = int(gridDim.y);
    const int grp_size  = grp_m * num_n;
    const int grp_id    = tile_id / grp_size;
    const int first_m   = grp_id * grp_m;
    const int cur_grp_m = min(grp_m, int(gridDim.x) - first_m);
    const int in_grp    = tile_id - grp_id * grp_size;
    const int bn        = (in_grp / cur_grp_m) * 64;
    const int bm        = (first_m + (in_grp % cur_grp_m)) * 64;

    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 1;
    const int wave_n  = wave & 1;

    __shared__ alignas(16) _Float16 s_A[64][72];
    __shared__ alignas(16) _Float16 s_B[64][72];

    Float8 c00 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c01 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c10 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c11 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int r_load  = tid >> 1; // 0..63 (for s_B)
    const int h_load  = tid & 1;  // 0..1 -> 32 elems/thread (for s_B)
    const int a_row0  = tid >> 3;       // 0..15 (8 threads/row -> 256B coalesced reads on s_A!)
    const int a_col8  = (tid & 7) * 8;  // 0, 8, ..., 56
    const int gn_load = bn + r_load;
    const uint8_t* rp = (gn_load < N) ? (w_raw + size_t(gn_load) * row_bytes) : nullptr;

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int kb = (k0 >> 5) + h_load;
        #pragma unroll
        for (int ir = 0; ir < 4; ++ir) {
            const int r_a = ir * 16 + a_row0;
            const int gm  = bm + r_a;
            _Float16* adst = &s_A[r_a][a_col8];
            if (gm < M && k0 + a_col8 + 7 < K) {
                const float* xp = x + size_t(gm) * K + k0 + a_col8;
                const float4 v0 = *reinterpret_cast<const float4*>(xp + 0);
                const float4 v1 = *reinterpret_cast<const float4*>(xp + 4);
                *reinterpret_cast<Half8*>(adst) = Half8{
                    static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                    static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                    static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                    static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
                };
            } else if (gm < M) {
                for (int q = 0; q < 8; ++q) {
                    const int gk = k0 + a_col8 + q;
                    adst[q] = (gk < K) ? static_cast<_Float16>(x[size_t(gm) * K + gk]) : static_cast<_Float16>(0.0f);
                }
            } else {
                *reinterpret_cast<Half8*>(adst) = Half8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        if (rp != nullptr) {
            dequant_q32_to_lds<QTYPE>(rp, kb, K, &s_B[r_load][h_load * 32]);
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_B[r_load][h_load * 32 + q * 8]) = z;
        }
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const Half16 a0 = load_half16_lds(&s_A[wave_m * 32 +  0 + lane16][ko]);
            const Half16 a1 = load_half16_lds(&s_A[wave_m * 32 + 16 + lane16][ko]);
            const Half16 b0 = load_half16_lds(&s_B[wave_n * 32 +  0 + lane16][ko]);
            const Half16 b1 = load_half16_lds(&s_B[wave_n * 32 + 16 + lane16][ko]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }
        __syncthreads();
    }

    const int gn0 = bn + wave_n * 32 + lane16;
    const int gn1 = gn0 + 16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int gm0 = bm + wave_m * 32 + (2 * j + lane_hi);
        const int gm1 = gm0 + 16;
        if (gm0 < M) {
            if (gn0 < N) {
                const size_t off = size_t(gm0) * N + gn0;
                const float v = c00[j] * tensor_scale;
                if (add_residual) out[off] += v; else out[off] = v;
            }
            if (gn1 < N) {
                const size_t off = size_t(gm0) * N + gn1;
                const float v = c01[j] * tensor_scale;
                if (add_residual) out[off] += v; else out[off] = v;
            }
        }
        if (gm1 < M) {
            if (gn0 < N) {
                const size_t off = size_t(gm1) * N + gn0;
                const float v = c10[j] * tensor_scale;
                if (add_residual) out[off] += v; else out[off] = v;
            }
            if (gn1 < N) {
                const size_t off = size_t(gm1) * N + gn1;
                const float v = c11[j] * tensor_scale;
                if (add_residual) out[off] += v; else out[off] = v;
            }
        }
    }
}

template <int QTYPE>
__global__ __launch_bounds__(256, 2)
void k_inkling_prefill_wmma_128x128_bk32(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    // 2D MALL tile swizzle: group 4 M-tiles (512 rows = ~4.5-6 MiB X) across N so BOTH X-slice & W stay hot in 32 MiB MALL!
    const int tile_id   = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);
    const int grp_m     = 4;
    const int num_n     = int(gridDim.y);
    const int grp_size  = grp_m * num_n;
    const int grp_id    = tile_id / grp_size;
    const int first_m   = grp_id * grp_m;
    const int cur_grp_m = min(grp_m, int(gridDim.x) - first_m);
    const int in_grp    = tile_id - grp_id * grp_size;
    const int bn        = (in_grp / cur_grp_m) * 128;
    const int bm        = (first_m + (in_grp % cur_grp_m)) * 128;

    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 2;
    const int wave_n  = wave & 3;

    __shared__ alignas(16) _Float16 s_A[128][40];
    __shared__ alignas(16) _Float16 s_B[128][40];

    Float8 a00 = {0,0,0,0,0,0,0,0}, a01 = {0,0,0,0,0,0,0,0};
    Float8 a10 = {0,0,0,0,0,0,0,0}, a11 = {0,0,0,0,0,0,0,0};
    Float8 a20 = {0,0,0,0,0,0,0,0}, a21 = {0,0,0,0,0,0,0,0};
    Float8 a30 = {0,0,0,0,0,0,0,0}, a31 = {0,0,0,0,0,0,0,0};

    // Hybrid s_A coalescing: 2 threads/row (64B/t contiguous, 32.5 TFLOPS!) when K is not a 1024-multiple (K=2304),
    // 8 threads/row (128B coalesced) when K is a 1024-multiple (K=3072 wo, avoids 12-KiB L1D set aliasing)!
    const int b_row   = tid >> 1;        // 0..127
    const int b_h     = tid & 1;         // 0..1 -> 16 elems/thread
    const int gn_load = bn + b_row;
    const uint8_t* rp = (gn_load < N) ? (w_raw + size_t(gn_load) * row_bytes) : nullptr;
    _Float16* bdst    = &s_B[b_row][b_h * 16];
    const int n_blks  = K >> 5;
    const bool wide_k_alias = ((K & 1023) == 0);

    const int gm_2t    = bm + b_row;
    const float* xp_2t = (gm_2t < M) ? (x + size_t(gm_2t) * K + b_h * 16) : nullptr;
    const int a_row0   = tid >> 3;
    const int a_col4   = (tid & 7) * 4;

    for (int kb = 0; kb < n_blks; ++kb) {
        if (!wide_k_alias) {
            _Float16* adst = &s_A[b_row][b_h * 16];
            if (xp_2t != nullptr) {
                const float* xp = xp_2t + (kb << 5);
                const float4 v0 = *reinterpret_cast<const float4*>(xp +  0);
                const float4 v1 = *reinterpret_cast<const float4*>(xp +  4);
                const float4 v2 = *reinterpret_cast<const float4*>(xp +  8);
                const float4 v3 = *reinterpret_cast<const float4*>(xp + 12);
                *reinterpret_cast<Half8*>(adst + 0) = Half8{
                    static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                    static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                    static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                    static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
                };
                *reinterpret_cast<Half8*>(adst + 8) = Half8{
                    static_cast<_Float16>(v2.x), static_cast<_Float16>(v2.y),
                    static_cast<_Float16>(v2.z), static_cast<_Float16>(v2.w),
                    static_cast<_Float16>(v3.x), static_cast<_Float16>(v3.y),
                    static_cast<_Float16>(v3.z), static_cast<_Float16>(v3.w)
                };
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<Half8*>(adst + 0) = z;
                *reinterpret_cast<Half8*>(adst + 8) = z;
            }
        } else {
            const int k_off = (kb << 5) + a_col4;
            #pragma unroll
            for (int ir = 0; ir < 4; ++ir) {
                const int r_a = ir * 32 + a_row0;
                const int gm  = bm + r_a;
                Half4* adst   = reinterpret_cast<Half4*>(&s_A[r_a][a_col4]);
                if (gm < M) {
                    const float4 v = *reinterpret_cast<const float4*>(x + size_t(gm) * K + k_off);
                    *adst = Half4{
                        static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
                        static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)
                    };
                } else {
                    *adst = Half4{0, 0, 0, 0};
                }
            }
        }
        if (rp != nullptr) {
            dequant_q16_to_lds<QTYPE>(rp, kb, b_h, K, bdst);
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            *reinterpret_cast<Half8*>(bdst + 0) = z;
            *reinterpret_cast<Half8*>(bdst + 8) = z;
        }
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16;
            const Half16 b0 = load_half16_lds(&s_B[wave_n * 32 +  0 + lane16][ko]);
            const Half16 b1 = load_half16_lds(&s_B[wave_n * 32 + 16 + lane16][ko]);
            const Half16 f0 = load_half16_lds(&s_A[wave_m * 64 +  0 + lane16][ko]);
            const Half16 f1 = load_half16_lds(&s_A[wave_m * 64 + 16 + lane16][ko]);
            a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b0, a00);
            a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b1, a01);
            const Half16 f2 = load_half16_lds(&s_A[wave_m * 64 + 32 + lane16][ko]);
            a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f1, b0, a10);
            a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f1, b1, a11);
            const Half16 f3 = load_half16_lds(&s_A[wave_m * 64 + 48 + lane16][ko]);
            a20 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f2, b0, a20);
            a21 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f2, b1, a21);
            a30 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f3, b0, a30);
            a31 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f3, b1, a31);
        }
        __syncthreads();
    }

    const int gn0 = bn + wave_n * 32 + lane16;
    const int gn1 = gn0 + 16;
    auto store2 = [&](int im, Float8 c0, Float8 c1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gm = bm + wave_m * 64 + im * 16 + (2 * j + lane_hi);
            if (gm < M) {
                if (gn0 < N) {
                    const size_t off = size_t(gm) * N + gn0;
                    const float v = c0[j] * tensor_scale;
                    if (add_residual) out[off] += v; else out[off] = v;
                }
                if (gn1 < N) {
                    const size_t off = size_t(gm) * N + gn1;
                    const float v = c1[j] * tensor_scale;
                    if (add_residual) out[off] += v; else out[off] = v;
                }
            }
        }
    };
    store2(0, a00, a01);
    store2(1, a10, a11);
    store2(2, a20, a21);
    store2(3, a30, a31);
}

// 32.0 KiB EXACT XOR-Swizzled 256t 128x128 BK=64 Dense Prefill WMMA (2 WGs/CU = 16 waves/CU, 0 spills!)
// Fits s_A[128][64] (16 KiB) + s_B[128][64] (16 KiB) = 32,768 B EXACT with zero padding -> 2x fewer barriers &
// single-header 32-elem dequant for ABYSS_Q5/Q4_128Z6, Q8_0, BF16, F16 on K % 1024 != 0 (wq/wgate/wk/wv/wrel)!
__device__ __forceinline__ Half16 load_half16_xor64(const _Float16 (&smem)[128][64], int row, int ks) {
    const int sw = row & 7;
    const Half8 a = *reinterpret_cast<const Half8*>(&smem[row][((ks * 2 + 0) ^ sw) * 8]);
    const Half8 b = *reinterpret_cast<const Half8*>(&smem[row][((ks * 2 + 1) ^ sw) * 8]);
    return Half16{ a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                   b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7] };
}

template <int QTYPE>
__global__ __launch_bounds__(256, 2)
void k_inkling_prefill_wmma_128x128_bk64_xor(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    size_t row_bytes,
    int add_residual
) {
    const int tile_id   = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);
    const int grp_m     = 4;
    const int num_n     = int(gridDim.y);
    const int grp_size  = grp_m * num_n;
    const int grp_id    = tile_id / grp_size;
    const int first_m   = grp_id * grp_m;
    const int cur_grp_m = min(grp_m, int(gridDim.x) - first_m);
    const int in_grp    = tile_id - grp_id * grp_size;
    const int bn        = (in_grp / cur_grp_m) * 128;
    const int bm        = (first_m + (in_grp % cur_grp_m)) * 128;

    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 2;
    const int wave_n  = wave & 3;

    __shared__ alignas(16) _Float16 s_A[128][64]; // 16,384 B
    __shared__ alignas(16) _Float16 s_B[128][64]; // 16,384 B -> 32,768 B EXACT = 2 WGs/CU!

    Float8 a00 = {0,0,0,0,0,0,0,0}, a01 = {0,0,0,0,0,0,0,0};
    Float8 a10 = {0,0,0,0,0,0,0,0}, a11 = {0,0,0,0,0,0,0,0};
    Float8 a20 = {0,0,0,0,0,0,0,0}, a21 = {0,0,0,0,0,0,0,0};
    Float8 a30 = {0,0,0,0,0,0,0,0}, a31 = {0,0,0,0,0,0,0,0};

    const int row     = tid >> 1;  // 0..127
    const int h       = tid & 1;   // 0..1 -> 32 elems/t
    const int sw      = row & 7;
    const int gm_load = bm + row;
    const int gn_cl   = min(bn + row, N - 1);
    const bool w_ok   = (bn + row < N);
    const float* xp_base = (gm_load < M) ? (x + size_t(gm_load) * K + h * 32) : nullptr;
    const uint8_t* rp    = w_raw + size_t(gn_cl) * row_bytes;
    const bool wide_k_alias = ((K & 1023) == 0);
    const int a8_r0 = tid >> 3; // 0..31 (8 threads/row x 8 floats = 256B coalesced for K % 1024 == 0!)
    const int a8_c8 = tid & 7;  // 0..7

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int kb = (k0 >> 5) + h;

        // 1. Issue branchless W global loads FIRST so W & s_A DRAM/MALL latencies overlap in flight!
        uint2  q5_meta = {0, 0};
        uint2  q5_qa = {0, 0}, q5_qb = {0, 0};
        uint32_t q5_qh = 0;
        uint16_t q8_dh = 0;
        uint32_t q8_u[8];
        uint4  bf_r[4];
        Half8  f16_h[4];
        if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6) {
            const auto* blk = reinterpret_cast<const inkling_block_abyss_q5_128z6_t*>(rp) + (kb >> 2);
            const int sb = kb & 3;
            q5_meta = *reinterpret_cast<const uint2*>(&blk->meta0);
            q5_qa   = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
            q5_qb   = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
            q5_qh   = blk->qh[sb];
        } else if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6) {
            const auto* blk = reinterpret_cast<const inkling_block_abyss_q4_128z6_t*>(rp) + (kb >> 2);
            const int sb = kb & 3;
            q5_meta = *reinterpret_cast<const uint2*>(&blk->meta0);
            q5_qa   = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 0]);
            q5_qb   = *reinterpret_cast<const uint2*>(&blk->qs[sb * 4 + 2]);
        } else if constexpr (QTYPE == INKLING_TYPE_Q8_0) {
            const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(rp) + kb;
            q8_dh = load_u16_unaligned(&blk->d);
            #pragma unroll
            for (int q = 0; q < 8; ++q) q8_u[q] = load_u32_unaligned(blk->qs + q * 4);
        } else if constexpr (QTYPE == INKLING_TYPE_BF16) {
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(rp) + kb * 32;
            #pragma unroll
            for (int q = 0; q < 4; ++q) bf_r[q] = *reinterpret_cast<const uint4*>(bp + q * 8);
        } else { // F16
            const _Float16* hp = reinterpret_cast<const _Float16*>(rp) + kb * 32;
            #pragma unroll
            for (int q = 0; q < 4; ++q) f16_h[q] = *reinterpret_cast<const Half8*>(hp + q * 8);
        }

        // 2. Load & store s_A while W global loads are in flight!
        if (!wide_k_alias) {
            if (xp_base != nullptr) {
                const float* xp = xp_base + k0;
                const float4 v0 = *reinterpret_cast<const float4*>(xp +  0);
                const float4 v1 = *reinterpret_cast<const float4*>(xp +  4);
                const float4 v2 = *reinterpret_cast<const float4*>(xp +  8);
                const float4 v3 = *reinterpret_cast<const float4*>(xp + 12);
                const float4 v4 = *reinterpret_cast<const float4*>(xp + 16);
                const float4 v5 = *reinterpret_cast<const float4*>(xp + 20);
                const float4 v6 = *reinterpret_cast<const float4*>(xp + 24);
                const float4 v7 = *reinterpret_cast<const float4*>(xp + 28);
                *reinterpret_cast<Half8*>(&s_A[row][((h * 4 + 0) ^ sw) * 8]) = Half8{
                    static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y), static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                    static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y), static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)};
                *reinterpret_cast<Half8*>(&s_A[row][((h * 4 + 1) ^ sw) * 8]) = Half8{
                    static_cast<_Float16>(v2.x), static_cast<_Float16>(v2.y), static_cast<_Float16>(v2.z), static_cast<_Float16>(v2.w),
                    static_cast<_Float16>(v3.x), static_cast<_Float16>(v3.y), static_cast<_Float16>(v3.z), static_cast<_Float16>(v3.w)};
                *reinterpret_cast<Half8*>(&s_A[row][((h * 4 + 2) ^ sw) * 8]) = Half8{
                    static_cast<_Float16>(v4.x), static_cast<_Float16>(v4.y), static_cast<_Float16>(v4.z), static_cast<_Float16>(v4.w),
                    static_cast<_Float16>(v5.x), static_cast<_Float16>(v5.y), static_cast<_Float16>(v5.z), static_cast<_Float16>(v5.w)};
                *reinterpret_cast<Half8*>(&s_A[row][((h * 4 + 3) ^ sw) * 8]) = Half8{
                    static_cast<_Float16>(v6.x), static_cast<_Float16>(v6.y), static_cast<_Float16>(v6.z), static_cast<_Float16>(v6.w),
                    static_cast<_Float16>(v7.x), static_cast<_Float16>(v7.y), static_cast<_Float16>(v7.z), static_cast<_Float16>(v7.w)};
            } else {
                const Half8 z = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_A[row][((h * 4 + q) ^ sw) * 8]) = z;
            }
        } else {
            #pragma unroll
            for (int ir = 0; ir < 4; ++ir) {
                const int r_a = ir * 32 + a8_r0;
                const int gm  = bm + r_a;
                Half8* adst   = reinterpret_cast<Half8*>(&s_A[r_a][(a8_c8 ^ (r_a & 7)) * 8]);
                if (gm < M) {
                    const float* xp = x + size_t(gm) * K + k0 + a8_c8 * 8;
                    const float4 v0 = *reinterpret_cast<const float4*>(xp + 0);
                    const float4 v1 = *reinterpret_cast<const float4*>(xp + 4);
                    *adst = Half8{
                        static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y), static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                        static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y), static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)};
                } else {
                    *adst = Half8{0,0,0,0,0,0,0,0};
                }
            }
        }

        // 3. Branchless dequant W -> XOR-swizzled s_B!
        if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6 || QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6) {
            const int sb = kb & 3;
            const float d_sup = w_ok ? fp16_to_f32(static_cast<uint16_t>((q5_meta.x >> 24) | ((q5_meta.y >> 16) & 0xFF00u))) : 0.0f;
            const float d = d_sup * static_cast<float>((q5_meta.x >> (sb * 6)) & 0x3Fu);
            const float m = -d * (static_cast<float>((q5_meta.y >> (sb * 6)) & 0x3Fu) * ((QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6) ? 0.5f : 0.25f));
            const Half2 d2   = { static_cast<_Float16>(d), static_cast<_Float16>(d) };
            const Half2 m2   = { static_cast<_Float16>(m), static_cast<_Float16>(m) };
            const Half2 bias = { static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f) };
            auto write_q8 = [&](uint32_t a, uint32_t b, int q) {
                const Half2 p0 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, a, 0x05010500u)) + bias) * d2 + m2;
                const Half2 p1 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, a, 0x05030502u)) + bias) * d2 + m2;
                const Half2 p2 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, b, 0x05010500u)) + bias) * d2 + m2;
                const Half2 p3 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, b, 0x05030502u)) + bias) * d2 + m2;
                *reinterpret_cast<Half8*>(&s_B[row][((h * 4 + q) ^ sw) * 8]) =
                    Half8{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
            };
            if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6) {
                write_q8((q5_qa.x & 0x0F0F0F0Fu) | ((q5_qh << 4) & 0x10101010u),
                         (q5_qa.y & 0x0F0F0F0Fu) | ((q5_qh << 3) & 0x10101010u), 0);
                write_q8((q5_qb.x & 0x0F0F0F0Fu) | ((q5_qh << 2) & 0x10101010u),
                         (q5_qb.y & 0x0F0F0F0Fu) | ((q5_qh << 1) & 0x10101010u), 1);
                write_q8(((q5_qa.x >> 4) & 0x0F0F0F0Fu) | ((q5_qh >> 0) & 0x10101010u),
                         ((q5_qa.y >> 4) & 0x0F0F0F0Fu) | ((q5_qh >> 1) & 0x10101010u), 2);
                write_q8(((q5_qb.x >> 4) & 0x0F0F0F0Fu) | ((q5_qh >> 2) & 0x10101010u),
                         ((q5_qb.y >> 4) & 0x0F0F0F0Fu) | ((q5_qh >> 3) & 0x10101010u), 3);
            } else {
                write_q8(q5_qa.x & 0x0F0F0F0Fu, q5_qa.y & 0x0F0F0F0Fu, 0);
                write_q8(q5_qb.x & 0x0F0F0F0Fu, q5_qb.y & 0x0F0F0F0Fu, 1);
                write_q8((q5_qa.x >> 4) & 0x0F0F0F0Fu, (q5_qa.y >> 4) & 0x0F0F0F0Fu, 2);
                write_q8((q5_qb.x >> 4) & 0x0F0F0F0Fu, (q5_qb.y >> 4) & 0x0F0F0F0Fu, 3);
            }
        } else if constexpr (QTYPE == INKLING_TYPE_Q8_0) {
            const uint16_t dh_masked = w_ok ? q8_dh : uint16_t(0);
            _Float16 dh; __builtin_memcpy(&dh, &dh_masked, 2);
            const Half2 d2   = { dh, dh };
            const Half2 bias = { static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f) };
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t u0 = q8_u[q * 2 + 0] ^ 0x80808080u;
                const uint32_t u1 = q8_u[q * 2 + 1] ^ 0x80808080u;
                const Half2 p0 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u)) + bias) * d2;
                const Half2 p1 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u)) + bias) * d2;
                const Half2 p2 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u)) + bias) * d2;
                const Half2 p3 = (u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u)) + bias) * d2;
                *reinterpret_cast<Half8*>(&s_B[row][((h * 4 + q) ^ sw) * 8]) =
                    Half8{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
            }
        } else if constexpr (QTYPE == INKLING_TYPE_BF16) {
            const Half8 z = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 r = bf_r[q];
                *reinterpret_cast<Half8*>(&s_B[row][((h * 4 + q) ^ sw) * 8]) = w_ok ? Half8{
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.x))), static_cast<_Float16>(bf16_to_f32(uint16_t(r.x >> 16))),
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.y))), static_cast<_Float16>(bf16_to_f32(uint16_t(r.y >> 16))),
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.z))), static_cast<_Float16>(bf16_to_f32(uint16_t(r.z >> 16))),
                    static_cast<_Float16>(bf16_to_f32(uint16_t(r.w))), static_cast<_Float16>(bf16_to_f32(uint16_t(r.w >> 16)))} : z;
            }
        } else { // F16
            const Half8 z = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_B[row][((h * 4 + q) ^ sw) * 8]) = w_ok ? f16_h[q] : z;
        }
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const Half16 b0 = load_half16_xor64(s_B, wave_n * 32 +  0 + lane16, ks);
            const Half16 b1 = load_half16_xor64(s_B, wave_n * 32 + 16 + lane16, ks);
            const Half16 f0 = load_half16_xor64(s_A, wave_m * 64 +  0 + lane16, ks);
            const Half16 f1 = load_half16_xor64(s_A, wave_m * 64 + 16 + lane16, ks);
            a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b0, a00);
            a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b1, a01);
            const Half16 f2 = load_half16_xor64(s_A, wave_m * 64 + 32 + lane16, ks);
            a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f1, b0, a10);
            a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f1, b1, a11);
            const Half16 f3 = load_half16_xor64(s_A, wave_m * 64 + 48 + lane16, ks);
            a20 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f2, b0, a20);
            a21 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f2, b1, a21);
            a30 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f3, b0, a30);
            a31 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f3, b1, a31);
        }
        __syncthreads();
    }

    const int gn0 = bn + wave_n * 32 + lane16;
    const int gn1 = gn0 + 16;
    auto store2 = [&](int im, Float8 c0, Float8 c1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gm = bm + wave_m * 64 + im * 16 + (2 * j + lane_hi);
            if (gm < M) {
                if (gn0 < N) {
                    const size_t off = size_t(gm) * N + gn0;
                    const float v = c0[j] * tensor_scale;
                    if (add_residual) out[off] += v; else out[off] = v;
                }
                if (gn1 < N) {
                    const size_t off = size_t(gm) * N + gn1;
                    const float v = c1[j] * tensor_scale;
                    if (add_residual) out[off] += v; else out[off] = v;
                }
            }
        }
    };
    store2(0, a00, a01);
    store2(1, a10, a11);
    store2(2, a20, a21);
    store2(3, a30, a31);
}

// Fast 64x64 BK=16 Exact FP32 Register-Tiled GEMM (4x4 outputs/thread = 2x arithmetic intensity, 8.7 KiB LDS!)
__global__ __launch_bounds__(256, 3)
void k_inkling_prefill_f32_tiled(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    float tensor_scale,
    int M,
    int N,
    int K,
    int add_residual
) {
    const int bm  = int(blockIdx.x) * 64;
    const int bn  = int(blockIdx.y) * 64;
    const int tid = int(threadIdx.x);
    const int tx  = tid & 15; // 0..15 -> 4 N cols/thread
    const int ty  = tid >> 4; // 0..15 -> 4 M rows/thread

    __shared__ float sA[64][17];
    __shared__ float sB[64][17];

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int ld_r = tid >> 2;        // 0..63
    const int ld_c = (tid & 3) * 4;   // 0, 4, 8, 12

    for (int k0 = 0; k0 < K; k0 += 16) {
        const int gm = bm + ld_r;
        const int gn = bn + ld_r;
        if (gm < M && k0 + ld_c + 3 < K) {
            const float4 va = *reinterpret_cast<const float4*>(x + size_t(gm) * K + k0 + ld_c);
            sA[ld_r][ld_c + 0] = va.x; sA[ld_r][ld_c + 1] = va.y;
            sA[ld_r][ld_c + 2] = va.z; sA[ld_r][ld_c + 3] = va.w;
        } else {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int gk = k0 + ld_c + q;
                sA[ld_r][ld_c + q] = (gm < M && gk < K) ? x[size_t(gm) * K + gk] : 0.0f;
            }
        }
        if (gn < N && k0 + ld_c + 3 < K) {
            const float4 vb = *reinterpret_cast<const float4*>(w + size_t(gn) * K + k0 + ld_c);
            sB[ld_r][ld_c + 0] = vb.x; sB[ld_r][ld_c + 1] = vb.y;
            sB[ld_r][ld_c + 2] = vb.z; sB[ld_r][ld_c + 3] = vb.w;
        } else {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int gk = k0 + ld_c + q;
                sB[ld_r][ld_c + q] = (gn < N && gk < K) ? w[size_t(gn) * K + gk] : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = sA[ty +  0][k], a1 = sA[ty + 16][k], a2 = sA[ty + 32][k], a3 = sA[ty + 48][k];
            const float b0 = sB[tx +  0][k], b1 = sB[tx + 16][k], b2 = sB[tx + 32][k], b3 = sB[tx + 48][k];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = bm + ty + i * 16;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = bn + tx + j * 16;
                if (gn < N) {
                    const size_t idx = size_t(gm) * N + gn;
                    const float sv = acc[i][j] * tensor_scale;
                    if (add_residual) out[idx] += sv; else out[idx] = sv;
                }
            }
        }
    }
}

// ============================================================================
// 3. LM-Head Logits + 30.0 * tanh(x / 30.0) Softcapping + Zero-Write Argmax
// ============================================================================
template <int QTYPE, int M_TILE>
__global__ __launch_bounds__(256)
void k_inkling_lm_head_argmax_persistent(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    ArgmaxPair* __restrict__ partials, // [M, gridDim.x]
    int M,
    int V,
    int K,
    size_t row_bytes
) {
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int n_tiles = (K + 255) >> 8;

    float best_v[M_TILE];
    uint32_t best_id[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        best_v[t]  = NEG_INF_SAFE;
        best_id[t] = 0xFFFFFFFFu;
    }

    const int stride = int(gridDim.x) * 8;
    for (int row = int(blockIdx.x) * 8 + wave; row < V; row += stride) {
        const uint8_t* rp = w_raw + size_t(row) * row_bytes;
        float acc[M_TILE];
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) acc[t] = 0.0f;

        if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_G32 || QTYPE == INKLING_TYPE_ABYSS_Q5_G32 ||
                      QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6 || QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6) {
            const int n_blks = K >> 5;
            for (int kb = lane; kb < n_blks; kb += 32) {
                const NativeSub32W nw = load_native_sub32<QTYPE>(rp, kb);
                #pragma unroll
                for (int t = 0; t < M_TILE; ++t) {
                    if (t < M) acc[t] = dot_native_sub32_f32(nw, x + size_t(t) * K + kb * 32, acc[t]);
                }
            }
        } else {
            for (int tile = 0; tile < n_tiles; ++tile) {
                const LaneWeights8 lw = load_gguf_lane_256<QTYPE>(rp, tile, K, lane);
                const int k0 = tile * 256 + lw.off0;
                const int k1 = tile * 256 + lw.off1;
                if (k0 + 3 < K && k1 + 3 < K) {
                    #pragma unroll
                    for (int t = 0; t < M_TILE; ++t) {
                        if (t < M) {
                            const float* xt = x + size_t(t) * K;
                            const float4 x0 = *reinterpret_cast<const float4*>(xt + k0);
                            const float4 x1 = *reinterpret_cast<const float4*>(xt + k1);
                            float a = acc[t];
                            a = fmaf(lw.w0.x, x0.x, fmaf(lw.w0.y, x0.y, fmaf(lw.w0.z, x0.z, fmaf(lw.w0.w, x0.w, a))));
                            a = fmaf(lw.w1.x, x1.x, fmaf(lw.w1.y, x1.y, fmaf(lw.w1.z, x1.z, fmaf(lw.w1.w, x1.w, a))));
                            if constexpr (QTYPE == INKLING_TYPE_Q4_K || QTYPE == INKLING_TYPE_Q5_K || QTYPE == INKLING_TYPE_Q5_1) {
                                a = fmaf(lw.m0, sum4_f32(x0), fmaf(lw.m1, sum4_f32(x1), a));
                            }
                            acc[t] = a;
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            const float s = wave32_sum(acc[t]);
            if (lane == 0 && t < M && better_pair(s, static_cast<uint32_t>(row), best_v[t], best_id[t])) {
                best_v[t]  = s;
                best_id[t] = static_cast<uint32_t>(row);
            }
        }
    }

    __shared__ float    s_val[M_TILE][8];
    __shared__ uint32_t s_id[M_TILE][8];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            s_val[t][wave] = best_v[t];
            s_id[t][wave]  = best_id[t];
        }
    }
    __syncthreads();

    if (tid < M_TILE && tid < M) {
        float bv = s_val[tid][0];
        uint32_t bi = s_id[tid][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (better_pair(s_val[tid][w], s_id[tid][w], bv, bi)) {
                bv = s_val[tid][w];
                bi = s_id[tid][w];
            }
        }
        partials[size_t(tid) * gridDim.x + blockIdx.x] = ArgmaxPair{ bv, bi };
    }
}

// Inline-LDS Q8_1 hardware sudot4 Persistent LM-Head Argmax (M=1..8, ABYSS 102..105 & Q8_0!)
// Quantizes x[0..M-1] ONCE into 16B-aligned LDS (< 2 us), then runs pure v_dot4_i32_i8 across V!
// Identical math for M=1, M<=4, and M<=8 -> 100% bit-exact M=1 == M=8 greedy parity!
template <int QTYPE, int M_TILE>
__global__ __launch_bounds__(256, 2)
void k_inkling_lm_head_argmax_persistent_q8_1(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    ArgmaxPair* __restrict__ partials, // [M, gridDim.x]
    int M,
    int V,
    int K,
    size_t row_bytes
) {
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int n_blks = K >> 5;

    __shared__ alignas(16) uint4  s_x[M_TILE][LM_Q8_MAX_BLKS][2];
    __shared__ alignas(8)  float2 s_ds[M_TILE][LM_Q8_MAX_BLKS];
    __shared__ float    s_val[M_TILE][8];
    __shared__ uint32_t s_id[M_TILE][8];

    // Cooperatively quantize x[0..M-1] into LDS Q8_1 blocks (16B aligned, 0 extra launch/workspace!)
    const int total_blks = M * n_blks;
    for (int bid = wave; bid < total_blks; bid += 8) {
        const int t  = bid / n_blks;
        const int kb = bid - t * n_blks;
        const float v = x[size_t(t) * K + kb * 32 + lane];
        const float amax = wave32_max(fabsf(v));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q = max(-127, min(127, static_cast<int32_t>(rintf(v * inv_d))));
        const float qsum = wave32_sum(static_cast<float>(q));
        reinterpret_cast<int8_t*>(&s_x[t][kb][0])[lane] = static_cast<int8_t>(q);
        if (lane == 0) s_ds[t][kb] = make_float2(d, d * qsum);
    }
    __syncthreads();

    float best_v[M_TILE];
    uint32_t best_id[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        best_v[t]  = NEG_INF_SAFE;
        best_id[t] = 0xFFFFFFFFu;
    }

    const int stride = int(gridDim.x) * 8;
    for (int row = int(blockIdx.x) * 8 + wave; row < V; row += stride) {
        const uint8_t* rp = w_raw + size_t(row) * row_bytes;
        float acc[M_TILE];
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) acc[t] = 0.0f;

        if constexpr (QTYPE == INKLING_TYPE_Q8_0) {
            const auto* rp_q8 = reinterpret_cast<const block_q8_0*>(rp);
            for (int kb = lane; kb < n_blks; kb += 32) {
                const block_q8_0* blk = rp_q8 + kb;
                const float dw = fp16_to_f32(load_u16_unaligned(&blk->d));
                const uint32_t w0 = load_u32_unaligned(blk->qs +  0);
                const uint32_t w1 = load_u32_unaligned(blk->qs +  4);
                const uint32_t w2 = load_u32_unaligned(blk->qs +  8);
                const uint32_t w3 = load_u32_unaligned(blk->qs + 12);
                const uint32_t w4 = load_u32_unaligned(blk->qs + 16);
                const uint32_t w5 = load_u32_unaligned(blk->qs + 20);
                const uint32_t w6 = load_u32_unaligned(blk->qs + 24);
                const uint32_t w7 = load_u32_unaligned(blk->qs + 28);
                #pragma unroll
                for (int t = 0; t < M_TILE; ++t) {
                    if (t < M) {
                        const uint4 xlo = s_x[t][kb][0];
                        const uint4 xhi = s_x[t][kb][1];
                        int32_t id = dot4_i8(w0, xlo.x, 0);
                        id = dot4_i8(w1, xlo.y, id);
                        id = dot4_i8(w2, xlo.z, id);
                        id = dot4_i8(w3, xlo.w, id);
                        id = dot4_i8(w4, xhi.x, id);
                        id = dot4_i8(w5, xhi.y, id);
                        id = dot4_i8(w6, xhi.z, id);
                        id = dot4_i8(w7, xhi.w, id);
                        acc[t] = fmaf(dw * s_ds[t][kb].x, static_cast<float>(id), acc[t]);
                    }
                }
            }
        } else {
            for (int kb = lane; kb < n_blks; kb += 32) {
                const NativeSub32W nw = load_native_sub32<QTYPE>(rp, kb);
                #pragma unroll
                for (int t = 0; t < M_TILE; ++t) {
                    if (t < M) {
                        acc[t] = dot_native_sub32_q8_1(nw, s_x[t][kb][0], s_x[t][kb][1], s_ds[t][kb], acc[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            const float s = wave32_sum(acc[t]);
            if (lane == 0 && t < M && better_pair(s, static_cast<uint32_t>(row), best_v[t], best_id[t])) {
                best_v[t]  = s;
                best_id[t] = static_cast<uint32_t>(row);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            s_val[t][wave] = best_v[t];
            s_id[t][wave]  = best_id[t];
        }
    }
    __syncthreads();

    if (tid < M_TILE && tid < M) {
        float bv = s_val[tid][0];
        uint32_t bi = s_id[tid][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (better_pair(s_val[tid][w], s_id[tid][w], bv, bi)) {
                bv = s_val[tid][w];
                bi = s_id[tid][w];
            }
        }
        partials[size_t(tid) * gridDim.x + blockIdx.x] = ArgmaxPair{ bv, bi };
    }
}

__global__ __launch_bounds__(256)
void k_inkling_argmax_finalize(
    const ArgmaxPair* __restrict__ partials,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals_opt,
    float logit_softcap,
    int n_parts
) {
    const int m   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    float bv = NEG_INF_SAFE;
    uint32_t bi = 0xFFFFFFFFu;
    const ArgmaxPair* row = partials + size_t(m) * n_parts;
    for (int i = tid; i < n_parts; i += 256) {
        const ArgmaxPair p = row[i];
        if (better_pair(p.val, p.id, bv, bi)) {
            bv = p.val;
            bi = p.id;
        }
    }

    __shared__ float    s_v[256];
    __shared__ uint32_t s_i[256];
    s_v[tid] = bv;
    s_i[tid] = bi;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && better_pair(s_v[tid + stride], s_i[tid + stride], s_v[tid], s_i[tid])) {
            s_v[tid] = s_v[tid + stride];
            s_i[tid] = s_i[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_ids[m] = s_i[0];
        if (out_vals_opt != nullptr) out_vals_opt[m] = softcap_f32(s_v[0], logit_softcap);
    }
}

__global__ __launch_bounds__(256)
void k_inkling_softcap_and_argmax(
    float* __restrict__ logits, // [M, V]
    float logit_softcap,
    ArgmaxPair* __restrict__ partials_opt, // [M, gridDim.x]
    int M,
    int V
) {
    const int m   = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (m >= M) return;
    float* row = logits + size_t(m) * V;
    const int stride = int(gridDim.x) * 256;
    float bv = NEG_INF_SAFE;
    uint32_t bi = 0xFFFFFFFFu;
    for (int i = int(blockIdx.x) * 256 + tid; i < V; i += stride) {
        float v = row[i];
        if (logit_softcap > 0.0f) {
            v = logit_softcap * tanhf(v / logit_softcap);
            row[i] = v;
        }
        if (partials_opt != nullptr && better_pair(v, static_cast<uint32_t>(i), bv, bi)) {
            bv = v;
            bi = static_cast<uint32_t>(i);
        }
    }
    if (partials_opt == nullptr) return;
    __shared__ float    s_v[256];
    __shared__ uint32_t s_i[256];
    s_v[tid] = bv;
    s_i[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && better_pair(s_v[tid + s], s_i[tid + s], s_v[tid], s_i[tid])) {
            s_v[tid] = s_v[tid + s];
            s_i[tid] = s_i[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        partials_opt[size_t(m) * gridDim.x + blockIdx.x] = ArgmaxPair{ s_v[0], s_i[0] };
    }
}

// ============================================================================
// 4. 128xTop-8 Sigmoid Router + Compact CSR Unique-Expert Schedule
// ============================================================================

// Single-launch M=1 fused router + top-k + CSR builder (supports F32/F16/BF16 gate_inp)!
template <int GATE_TYPE>
__global__ __launch_bounds__(256)
void k_inkling_moe_router_m1_fused(
    const float* __restrict__ x,              // [K]
    const uint8_t* __restrict__ gate_inp,     // [n_experts, K]
    const float* __restrict__ exp_probs_b,    // optional [n_experts]
    int32_t* __restrict__ out_expert_ids,     // [top_k]
    float* __restrict__ out_expert_weights,   // [top_k]
    int32_t* __restrict__ out_unique_experts, // [n_experts]
    int32_t* __restrict__ out_offsets,        // [n_experts + 1]
    int32_t* __restrict__ out_pair_tokens,    // [top_k]
    int32_t* __restrict__ out_pair_slots,     // [top_k]
    int32_t* __restrict__ out_n_unique,       // [1]
    int K,
    size_t gate_row_bytes,
    int n_experts,
    int top_k,
    int norm_topk_prob,
    float route_scale
) {
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_probs[256];
    __shared__ float s_scores[256];

    // 8 waves compute 128 expert dots (16 iterations/wave = super fast, x hot in L1!)
    for (int e = wave; e < n_experts; e += 8) {
        const uint8_t* rp = gate_inp + size_t(e) * gate_row_bytes;
        float acc = 0.0f;
        if constexpr (GATE_TYPE == INKLING_TYPE_F32) {
            const float* wp = reinterpret_cast<const float*>(rp);
            for (int k = lane; k < K; k += 32) acc = fmaf(wp[k], x[k], acc);
        } else if constexpr (GATE_TYPE == INKLING_TYPE_BF16) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(rp);
            for (int k = lane; k < K; k += 32) acc = fmaf(bf16_to_f32(wp[k]), x[k], acc);
        } else if constexpr (GATE_TYPE == INKLING_TYPE_F16) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(rp);
            for (int k = lane; k < K; k += 32) acc = fmaf(fp16_to_f32(wp[k]), x[k], acc);
        }
        const float logit = wave32_sum(acc);
        if (lane == 0) {
            const float p = sigmoid_f32(logit);
            s_probs[e]  = p;
            s_scores[e] = p + (exp_probs_b != nullptr ? exp_probs_b[e] : 0.0f);
        }
    }
    __syncthreads();

    if (tid == 0) {
        float wsum = 0.0f;
        float sel_w[16];
        int32_t sel_id[16];
        for (int k = 0; k < top_k; ++k) {
            float bv = NEG_INF_SAFE;
            int32_t bi = 0;
            for (int e = 0; e < n_experts; ++e) {
                const float sc = s_scores[e];
                if (sc > bv) {
                    bv = sc;
                    bi = e;
                }
            }
            s_scores[bi] = NEG_INF_SAFE;
            sel_id[k] = bi;
            sel_w[k]  = s_probs[bi];
            wsum     += sel_w[k];
        }
        const float inv_s = norm_topk_prob ? (1.0f / (wsum + INKLING_MOE_EPS)) : 1.0f;
        const float mul   = (route_scale != 0.0f) ? (inv_s * route_scale) : inv_s;

        // Write top-k ids, weights, and exact 1-token CSR schedule (sorted by slot)
        for (int k = 0; k < top_k; ++k) {
            out_expert_ids[k]     = sel_id[k];
            out_expert_weights[k] = sel_w[k] * mul;
            out_unique_experts[k] = sel_id[k];
            out_offsets[k]        = k;
            out_pair_tokens[k]    = 0;
            out_pair_slots[k]     = k;
        }
        out_offsets[top_k] = top_k;
        *out_n_unique = top_k;
    }
}

// Multi-token (any M) Wave32-parallel sigmoid + bias top-k selection (4 tokens/WG, 32x faster than serial!)
__global__ __launch_bounds__(128)
void k_inkling_moe_sigmoid_topk(
    const float* __restrict__ logits,       // [M, n_experts]
    const float* __restrict__ exp_probs_b,  // optional [n_experts]
    int32_t* __restrict__ out_expert_ids,   // [M, top_k]
    float* __restrict__ out_expert_weights, // [M, top_k]
    int M,
    int n_experts,
    int top_k,
    int norm_topk_prob,
    float route_scale
) {
    const int wave = int(threadIdx.x) >> 5; // 0..3 -> 4 tokens/WG!
    const int lane = int(threadIdx.x) & 31;
    const int m    = int(blockIdx.x) * 4 + wave;
    if (m >= M) return;

    const float* lrow = logits + size_t(m) * n_experts;
    float p_reg[8];
    float sc_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        if (e < n_experts) {
            const float p = sigmoid_f32(lrow[e]);
            p_reg[i]  = p;
            sc_reg[i] = p + (exp_probs_b != nullptr ? exp_probs_b[e] : 0.0f);
        } else {
            p_reg[i]  = 0.0f;
            sc_reg[i] = NEG_INF_SAFE;
        }
    }

    int32_t* ids = out_expert_ids + size_t(m) * top_k;
    float*   wts = out_expert_weights + size_t(m) * top_k;
    float sel_w[16];
    float wsum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float bv   = NEG_INF_SAFE;
        int   bi   = 0x7FFFFFFF;
        float bp   = 0.0f;
        int   b_i  = -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            if (e < n_experts && sc_reg[i] > bv) {
                bv  = sc_reg[i];
                bi  = e;
                bp  = p_reg[i];
                b_i = i;
            }
        }
        // Wave32 deterministic argmax (exact tie-break: smaller expert id wins!)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int   oi = __shfl_xor(bi, off, 32);
            const float op = __shfl_xor(bp, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        if (b_i >= 0 && (lane + b_i * 32) == bi) {
            sc_reg[b_i] = NEG_INF_SAFE;
        }
        if (lane == 0) {
            ids[k]   = bi;
            sel_w[k] = bp;
            wsum    += bp;
        }
    }

    if (lane == 0) {
        const float inv_s = norm_topk_prob ? (1.0f / (wsum + INKLING_MOE_EPS)) : 1.0f;
        const float mul   = (route_scale != 0.0f) ? (inv_s * route_scale) : inv_s;
        for (int k = 0; k < top_k; ++k) wts[k] = sel_w[k] * mul;
    }
}

// 3-Pass Multi-CU Parallel Deterministic GPU CSR Schedule Builder (M > 64, 64 WGs across 40 CUs!)
// Exact bit-identical increasing (token, slot) ordering, reuses router logits workspace (0 extra memory!).
__global__ __launch_bounds__(256)
void k_inkling_moe_csr_hist_chunks(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ chunk_hist, // [n_chunks, n_experts]
    int total,
    int chunk_sz,
    int n_experts
) {
    const int c   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[256];
    if (tid < 256) s_cnt[tid] = 0;
    __syncthreads();

    const int lo = c * chunk_sz;
    const int hi = min(total, lo + chunk_sz);
    for (int i = lo + tid; i < hi; i += 256) {
        const int32_t e = expert_ids[i];
        if (e >= 0 && e < n_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid < n_experts) {
        chunk_hist[c * n_experts + tid] = s_cnt[tid];
    }
}

__global__ __launch_bounds__(256)
void k_inkling_moe_csr_prefix(
    int32_t* __restrict__ chunk_hist,         // [n_chunks, n_experts] -> overwritten with write cursors!
    int32_t* __restrict__ out_unique_experts, // [n_experts]
    int32_t* __restrict__ out_offsets,        // [n_experts + 1]
    int32_t* __restrict__ out_n_unique,       // [1]
    int n_chunks,
    int n_experts
) {
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_tot[256];
    __shared__ int32_t s_base[256];

    if (tid < n_experts) {
        int32_t sum = 0;
        for (int c = 0; c < n_chunks; ++c) {
            const int idx = c * n_experts + tid;
            const int32_t v = chunk_hist[idx];
            chunk_hist[idx] = sum;
            sum += v;
        }
        s_tot[tid] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t u = 0;
        int32_t running = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int32_t c = s_tot[e];
            if (c > 0) {
                out_unique_experts[u] = e;
                out_offsets[u]        = running;
                s_base[e]             = running;
                running += c;
                ++u;
            } else {
                s_base[e] = 0;
            }
        }
        out_offsets[u] = running;
        *out_n_unique  = u;
    }
    __syncthreads();

    if (tid < n_experts) {
        const int32_t base = s_base[tid];
        for (int c = 0; c < n_chunks; ++c) {
            chunk_hist[c * n_experts + tid] += base;
        }
    }
}

__global__ __launch_bounds__(256)
void k_inkling_moe_csr_scatter_chunks(
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ chunk_hist, // [n_chunks, n_experts] starting cursors
    int32_t* __restrict__ out_pair_tokens,
    int32_t* __restrict__ out_pair_slots,
    int total,
    int chunk_sz,
    int n_experts,
    int top_k
) {
    const int c   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lo  = c * chunk_sz;
    const int hi  = min(total, lo + chunk_sz);
    const int n_cur = hi - lo;

    __shared__ int32_t s_ids[512];
    int32_t cursor = (tid < n_experts) ? chunk_hist[c * n_experts + tid] : 0;

    for (int off = 0; off < n_cur; off += 512) {
        const int cnt = min(512, n_cur - off);
        for (int j = tid; j < cnt; j += 256) s_ids[j] = expert_ids[lo + off + j];
        __syncthreads();
        if (tid < n_experts) {
            for (int j = 0; j < cnt; ++j) {
                if (s_ids[j] == tid) {
                    const int i = lo + off + j;
                    out_pair_tokens[cursor] = i / top_k;
                    out_pair_slots[cursor]  = i % top_k;
                    ++cursor;
                }
            }
        }
        __syncthreads();
    }
}

// Fast M=1 top-k + 1-token CSR builder from precomputed router logits [n_experts] (reads 512 B hot in L2!)
__global__ __launch_bounds__(128)
void k_inkling_moe_topk_csr_m1(
    const float* __restrict__ logits,         // [n_experts]
    const float* __restrict__ exp_probs_b,    // optional [n_experts]
    int32_t* __restrict__ out_expert_ids,     // [top_k]
    float* __restrict__ out_expert_weights,   // [top_k]
    int32_t* __restrict__ out_unique_experts, // [n_experts]
    int32_t* __restrict__ out_offsets,        // [n_experts + 1]
    int32_t* __restrict__ out_pair_tokens,    // [top_k]
    int32_t* __restrict__ out_pair_slots,     // [top_k]
    int32_t* __restrict__ out_n_unique,       // [1]
    int n_experts,
    int top_k,
    int norm_topk_prob,
    float route_scale
) {
    const int tid = int(threadIdx.x);
    __shared__ float s_probs[256];
    __shared__ float s_scores[256];

    for (int e = tid; e < n_experts; e += 128) {
        const float p = sigmoid_f32(logits[e]);
        s_probs[e]  = p;
        s_scores[e] = p + (exp_probs_b != nullptr ? exp_probs_b[e] : 0.0f);
    }
    __syncthreads();

    if (tid == 0) {
        float wsum = 0.0f;
        float sel_w[16];
        int32_t sel_id[16];
        for (int k = 0; k < top_k; ++k) {
            float bv = NEG_INF_SAFE;
            int32_t bi = 0;
            for (int e = 0; e < n_experts; ++e) {
                const float sc = s_scores[e];
                if (sc > bv) {
                    bv = sc;
                    bi = e;
                }
            }
            s_scores[bi] = NEG_INF_SAFE;
            sel_id[k] = bi;
            sel_w[k]  = s_probs[bi];
            wsum     += sel_w[k];
        }
        const float inv_s = norm_topk_prob ? (1.0f / (wsum + INKLING_MOE_EPS)) : 1.0f;
        const float mul   = (route_scale != 0.0f) ? (inv_s * route_scale) : inv_s;

        for (int k = 0; k < top_k; ++k) {
            out_expert_ids[k]     = sel_id[k];
            out_expert_weights[k] = sel_w[k] * mul;
            out_unique_experts[k] = sel_id[k];
            out_offsets[k]        = k;
            out_pair_tokens[k]    = 0;
            out_pair_slots[k]     = k;
        }
        out_offsets[top_k] = top_k;
        *out_n_unique = top_k;
    }
}

// Single-WG LDS-tiled deterministic GPU CSR unique-expert schedule builder (up to 256 experts, any M!)
__global__ __launch_bounds__(256)
void k_inkling_moe_build_csr(
    const int32_t* __restrict__ expert_ids,   // [M, top_k]
    int32_t* __restrict__ out_unique_experts, // [n_experts]
    int32_t* __restrict__ out_offsets,        // [n_experts + 1]
    int32_t* __restrict__ out_pair_tokens,    // [M * top_k]
    int32_t* __restrict__ out_pair_slots,     // [M * top_k]
    int32_t* __restrict__ out_n_unique,       // [1]
    int M,
    int n_experts,
    int top_k
) {
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_u_idx[256];
    __shared__ int32_t s_ids[1024];

    if (tid < 256) s_cnt[tid] = 0;
    __syncthreads();

    const int total = M * top_k;
    for (int i = tid; i < total; i += 256) {
        const int32_t e = expert_ids[i];
        if (e >= 0 && e < n_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t u = 0;
        int32_t running = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int32_t c = s_cnt[e];
            if (c > 0) {
                out_unique_experts[u] = e;
                out_offsets[u]        = running;
                s_off[e]              = running;
                s_u_idx[e]            = u;
                running += c;
                ++u;
            } else {
                s_off[e]   = 0;
                s_u_idx[e] = -1;
            }
        }
        out_offsets[u] = running;
        *out_n_unique  = u;
    }
    __syncthreads();

    // Deterministic LDS-tiled scatter (coalesced DRAM loads into s_ids[1024], 10x faster on M=2048!)
    int32_t cursor = (tid < n_experts && s_u_idx[tid] >= 0) ? s_off[tid] : -1;
    for (int base = 0; base < total; base += 1024) {
        const int n_cur = min(1024, total - base);
        for (int j = tid; j < n_cur; j += 256) s_ids[j] = expert_ids[base + j];
        __syncthreads();
        if (cursor >= 0) {
            for (int j = 0; j < n_cur; ++j) {
                if (s_ids[j] == tid) {
                    const int i = base + j;
                    out_pair_tokens[cursor] = i / top_k;
                    out_pair_slots[cursor]  = i % top_k;
                    ++cursor;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Fused Merged w13 ([E, 2*N_ff, K] split-half gate+up) + SITU MoE Kernels
// ============================================================================

// 5A. NVFP4 (106) & MXFP8 (107) Ultra-Fast Quarter-Wave fdot2 MoE w13 + SITU (M <= 8)
template <int QTYPE, int MAX_C>
__global__ __launch_bounds__(128, 4)
void k_fp_moe_w13_situ_decode(
    const uint8_t* __restrict__ w13_exps,
    const float* __restrict__ expert_scales_opt,
    const float* __restrict__ x,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ h_out,
    int N_ff,
    int K,
    int top_k,
    float situ_beta,
    float situ_lin_beta,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = int(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int tid    = int(threadIdx.x);
    const int row_id = int(blockIdx.x) * 16 + (tid >> 3);
    const int g      = tid & 7; // 0..7 -> 16 elems/lane inside 128-elem superblock

    __shared__ alignas(16) _Float16 s_X[MAX_C][128];
    __shared__ int32_t s_tok[MAX_C];
    __shared__ int32_t s_slot[MAX_C];

    const uint8_t* exp_base = w13_exps + size_t(eid) * exp_bytes;
    const uint8_t* gate_rp  = (row_id < N_ff) ? (exp_base + size_t(row_id) * row_bytes) : nullptr;
    const uint8_t* up_rp    = (row_id < N_ff) ? (exp_base + size_t(N_ff + row_id) * row_bytes) : nullptr;
    const float outer_sc    = (expert_scales_opt != nullptr) ? expert_scales_opt[eid] : 1.0f;
    const int n_sup         = (K + 127) >> 7;

    for (int c0 = 0; c0 < cnt; c0 += MAX_C) {
        const int cur_c = min(MAX_C, cnt - c0);
        if (tid < cur_c) {
            const int p = p_start + c0 + tid;
            const int t = pair_tokens[p];
            s_tok[tid]  = t;
            s_slot[tid] = t * top_k + pair_slots[p];
        }
        __syncthreads();

        float acc_g[MAX_C];
        float acc_u[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }

        for (int sup = 0; sup < n_sup; ++sup) {
            const int k0 = sup << 7;
            for (int c = 0; c < cur_c; ++c) {
                s_X[c][tid] = (k0 + tid < K)
                    ? static_cast<_Float16>(x[size_t(s_tok[c]) * K + k0 + tid])
                    : static_cast<_Float16>(0.0f);
            }
            __syncthreads();

            if (gate_rp != nullptr) {
                const int xoff = g * 16;
                if constexpr (QTYPE == INKLING_TYPE_GGML_NVFP4) {
                    const int blk_idx = (sup << 1) + (g >> 2);
                    if (blk_idx * 64 < K) {
                        const int sub = g & 3;
                        const auto* gblk = reinterpret_cast<const block_ggml_nvfp4*>(gate_rp) + blk_idx;
                        const float gsc  = ggml_ue4m3_raw_to_f32(gblk->d[sub]);
                        Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
                        ggml_nvfp4_unpack8_half2(load_u32_unaligned(gblk->qs + sub * 8 + 0), w01, w23, w89, wab);
                        ggml_nvfp4_unpack8_half2(load_u32_unaligned(gblk->qs + sub * 8 + 4), w45, w67, wcd, wef);
                        for (int c = 0; c < cur_c; ++c) {
                            const Half2* xp = reinterpret_cast<const Half2*>(&s_X[c][xoff]);
                            float d = fdot2_f16(w01, xp[0], 0.0f);
                            d = fdot2_f16(w23, xp[1], d); d = fdot2_f16(w45, xp[2], d); d = fdot2_f16(w67, xp[3], d);
                            d = fdot2_f16(w89, xp[4], d); d = fdot2_f16(wab, xp[5], d); d = fdot2_f16(wcd, xp[6], d);
                            d = fdot2_f16(wef, xp[7], d);
                            acc_g[c] = fmaf(gsc, d, acc_g[c]);
                        }
                        const auto* ublk = reinterpret_cast<const block_ggml_nvfp4*>(up_rp) + blk_idx;
                        const float usc  = ggml_ue4m3_raw_to_f32(ublk->d[sub]);
                        ggml_nvfp4_unpack8_half2(load_u32_unaligned(ublk->qs + sub * 8 + 0), w01, w23, w89, wab);
                        ggml_nvfp4_unpack8_half2(load_u32_unaligned(ublk->qs + sub * 8 + 4), w45, w67, wcd, wef);
                        for (int c = 0; c < cur_c; ++c) {
                            const Half2* xp = reinterpret_cast<const Half2*>(&s_X[c][xoff]);
                            float d = fdot2_f16(w01, xp[0], 0.0f);
                            d = fdot2_f16(w23, xp[1], d); d = fdot2_f16(w45, xp[2], d); d = fdot2_f16(w67, xp[3], d);
                            d = fdot2_f16(w89, xp[4], d); d = fdot2_f16(wab, xp[5], d); d = fdot2_f16(wcd, xp[6], d);
                            d = fdot2_f16(wef, xp[7], d);
                            acc_u[c] = fmaf(usc, d, acc_u[c]);
                        }
                    }
                } else if constexpr (QTYPE == INKLING_TYPE_NVFP4) {
                    // Gate half
                    const auto* gblk = reinterpret_cast<const inkling_block_nvfp4_t*>(gate_rp) + sup;
                    const float gsc  = e4m3fn_u8_to_f32((gblk->e4m3_scales[g >> 2] >> ((g & 3) * 8)) & 0xFFu);
                    const uint2 gq   = *reinterpret_cast<const uint2*>(&gblk->qs[g * 2]);
                    Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
                    nvfp4_unpack8_half2(gq.x, w01, w23, w45, w67);
                    nvfp4_unpack8_half2(gq.y, w89, wab, wcd, wef);
                    for (int c = 0; c < cur_c; ++c) {
                        const Half2* xp = reinterpret_cast<const Half2*>(&s_X[c][xoff]);
                        float d = fdot2_f16(w01, xp[0], 0.0f);
                        d = fdot2_f16(w23, xp[1], d); d = fdot2_f16(w45, xp[2], d); d = fdot2_f16(w67, xp[3], d);
                        d = fdot2_f16(w89, xp[4], d); d = fdot2_f16(wab, xp[5], d); d = fdot2_f16(wcd, xp[6], d);
                        d = fdot2_f16(wef, xp[7], d);
                        acc_g[c] = fmaf(gsc, d, acc_g[c]);
                    }
                    // Up half
                    const auto* ublk = reinterpret_cast<const inkling_block_nvfp4_t*>(up_rp) + sup;
                    const float usc  = e4m3fn_u8_to_f32((ublk->e4m3_scales[g >> 2] >> ((g & 3) * 8)) & 0xFFu);
                    const uint2 uq   = *reinterpret_cast<const uint2*>(&ublk->qs[g * 2]);
                    nvfp4_unpack8_half2(uq.x, w01, w23, w45, w67);
                    nvfp4_unpack8_half2(uq.y, w89, wab, wcd, wef);
                    for (int c = 0; c < cur_c; ++c) {
                        const Half2* xp = reinterpret_cast<const Half2*>(&s_X[c][xoff]);
                        float d = fdot2_f16(w01, xp[0], 0.0f);
                        d = fdot2_f16(w23, xp[1], d); d = fdot2_f16(w45, xp[2], d); d = fdot2_f16(w67, xp[3], d);
                        d = fdot2_f16(w89, xp[4], d); d = fdot2_f16(wab, xp[5], d); d = fdot2_f16(wcd, xp[6], d);
                        d = fdot2_f16(wef, xp[7], d);
                        acc_u[c] = fmaf(usc, d, acc_u[c]);
                    }
                } else { // MXFP8
                    const int sb = g >> 1;
                    // Gate half
                    const auto* gblk = reinterpret_cast<const inkling_block_mxfp8_t*>(gate_rp) + sup;
                    const float gsc  = ue8m0_u8_to_f32((gblk->ue8m0_4 >> (sb * 8)) & 0xFFu);
                    const uint4 gr   = *reinterpret_cast<const uint4*>(&gblk->fp8[g * 4]);
                    Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
                    e4m3fn_u32_to_half2_pair(gr.x, w01, w23); e4m3fn_u32_to_half2_pair(gr.y, w45, w67);
                    e4m3fn_u32_to_half2_pair(gr.z, w89, wab); e4m3fn_u32_to_half2_pair(gr.w, wcd, wef);
                    for (int c = 0; c < cur_c; ++c) {
                        const Half2* xp = reinterpret_cast<const Half2*>(&s_X[c][xoff]);
                        float d = fdot2_f16(w01, xp[0], 0.0f);
                        d = fdot2_f16(w23, xp[1], d); d = fdot2_f16(w45, xp[2], d); d = fdot2_f16(w67, xp[3], d);
                        d = fdot2_f16(w89, xp[4], d); d = fdot2_f16(wab, xp[5], d); d = fdot2_f16(wcd, xp[6], d);
                        d = fdot2_f16(wef, xp[7], d);
                        acc_g[c] = fmaf(gsc, d, acc_g[c]);
                    }
                    // Up half
                    const auto* ublk = reinterpret_cast<const inkling_block_mxfp8_t*>(up_rp) + sup;
                    const float usc  = ue8m0_u8_to_f32((ublk->ue8m0_4 >> (sb * 8)) & 0xFFu);
                    const uint4 ur   = *reinterpret_cast<const uint4*>(&ublk->fp8[g * 4]);
                    e4m3fn_u32_to_half2_pair(ur.x, w01, w23); e4m3fn_u32_to_half2_pair(ur.y, w45, w67);
                    e4m3fn_u32_to_half2_pair(ur.z, w89, wab); e4m3fn_u32_to_half2_pair(ur.w, wcd, wef);
                    for (int c = 0; c < cur_c; ++c) {
                        const Half2* xp = reinterpret_cast<const Half2*>(&s_X[c][xoff]);
                        float d = fdot2_f16(w01, xp[0], 0.0f);
                        d = fdot2_f16(w23, xp[1], d); d = fdot2_f16(w45, xp[2], d); d = fdot2_f16(w67, xp[3], d);
                        d = fdot2_f16(w89, xp[4], d); d = fdot2_f16(wab, xp[5], d); d = fdot2_f16(wcd, xp[6], d);
                        d = fdot2_f16(wef, xp[7], d);
                        acc_u[c] = fmaf(usc, d, acc_u[c]);
                    }
                }
            }
            __syncthreads();
        }

        if (row_id < N_ff) {
            for (int c = 0; c < cur_c; ++c) {
                const float gv = quarterwave8_sum(acc_g[c]) * outer_sc;
                const float uv = quarterwave8_sum(acc_u[c]) * outer_sc;
                if (g == 0) {
                    h_out[size_t(s_slot[c]) * N_ff + row_id] = situ_f32(gv, uv, situ_beta, situ_lin_beta);
                }
            }
        }
        __syncthreads();
    }
}

// 5B. Generic (GGUF + ABYSS_102..105) Coalesced MoE w13 + SITU Decode (M <= 8)
template <int QTYPE, int MAX_C>
__global__ __launch_bounds__(256)
void k_gguf_moe_w13_situ_decode(
    const uint8_t* __restrict__ w13_exps,
    const float* __restrict__ expert_scales_opt,
    const float* __restrict__ x,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ h_out,
    int N_ff,
    int K,
    int top_k,
    float situ_beta,
    float situ_lin_beta,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = int(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int wave   = int(threadIdx.x) >> 5;
    const int lane   = int(threadIdx.x) & 31;
    const int row_id = int(blockIdx.x) * 8 + wave;
    if (row_id >= N_ff) return;

    const uint8_t* exp_base = w13_exps + size_t(eid) * exp_bytes;
    const uint8_t* gate_rp  = exp_base + size_t(row_id) * row_bytes;
    const uint8_t* up_rp    = exp_base + size_t(N_ff + row_id) * row_bytes;
    const float outer_sc    = (expert_scales_opt != nullptr) ? expert_scales_opt[eid] : 1.0f;
    const int n_tiles       = (K + 255) >> 8;

    for (int c0 = 0; c0 < cnt; c0 += MAX_C) {
        const int cur_c = min(MAX_C, cnt - c0);
        int32_t tok[MAX_C];
        int32_t slot[MAX_C];
        float acc_g[MAX_C];
        float acc_u[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < cur_c) {
                const int p = p_start + c0 + c;
                tok[c]  = pair_tokens[p];
                slot[c] = tok[c] * top_k + pair_slots[p];
            }
            acc_g[c] = 0.0f;
            acc_u[c] = 0.0f;
        }

        if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_G32 || QTYPE == INKLING_TYPE_ABYSS_Q5_G32 ||
                      QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6 || QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6) {
            const int n_blks = K >> 5;
            for (int kb = lane; kb < n_blks; kb += 32) {
                const NativeSub32W gw = load_native_sub32<QTYPE>(gate_rp, kb);
                const NativeSub32W uw = load_native_sub32<QTYPE>(up_rp, kb);
                for (int c = 0; c < cur_c; ++c) {
                    const float* xf = x + size_t(tok[c]) * K + kb * 32;
                    acc_g[c] = dot_native_sub32_f32(gw, xf, acc_g[c]);
                    acc_u[c] = dot_native_sub32_f32(uw, xf, acc_u[c]);
                }
            }
        } else {
            for (int tile = 0; tile < n_tiles; ++tile) {
                const LaneWeights8 gw = load_gguf_lane_256<QTYPE>(gate_rp, tile, K, lane);
                const LaneWeights8 uw = load_gguf_lane_256<QTYPE>(up_rp, tile, K, lane);
                const int k0 = tile * 256 + gw.off0;
                const int k1 = tile * 256 + gw.off1;
                if (k0 + 3 < K && k1 + 3 < K) {
                    for (int c = 0; c < cur_c; ++c) {
                        const float* xt = x + size_t(tok[c]) * K;
                        const float4 x0 = *reinterpret_cast<const float4*>(xt + k0);
                        const float4 x1 = *reinterpret_cast<const float4*>(xt + k1);
                        float ag = acc_g[c];
                        ag = fmaf(gw.w0.x, x0.x, fmaf(gw.w0.y, x0.y, fmaf(gw.w0.z, x0.z, fmaf(gw.w0.w, x0.w, ag))));
                        ag = fmaf(gw.w1.x, x1.x, fmaf(gw.w1.y, x1.y, fmaf(gw.w1.z, x1.z, fmaf(gw.w1.w, x1.w, ag))));
                        float au = acc_u[c];
                        au = fmaf(uw.w0.x, x0.x, fmaf(uw.w0.y, x0.y, fmaf(uw.w0.z, x0.z, fmaf(uw.w0.w, x0.w, au))));
                        au = fmaf(uw.w1.x, x1.x, fmaf(uw.w1.y, x1.y, fmaf(uw.w1.z, x1.z, fmaf(uw.w1.w, x1.w, au))));
                        if constexpr (QTYPE == INKLING_TYPE_Q4_K || QTYPE == INKLING_TYPE_Q5_K || QTYPE == INKLING_TYPE_Q5_1) {
                            const float sx0 = sum4_f32(x0);
                            const float sx1 = sum4_f32(x1);
                            ag = fmaf(gw.m0, sx0, fmaf(gw.m1, sx1, ag));
                            au = fmaf(uw.m0, sx0, fmaf(uw.m1, sx1, au));
                        }
                        acc_g[c] = ag;
                        acc_u[c] = au;
                    }
                }
            }
        }

        for (int c = 0; c < cur_c; ++c) {
            const float gv = wave32_sum(acc_g[c]) * outer_sc;
            const float uv = wave32_sum(acc_u[c]) * outer_sc;
            if (lane == 0) {
                h_out[size_t(slot[c]) * N_ff + row_id] = situ_f32(gv, uv, situ_beta, situ_lin_beta);
            }
        }
    }
}

// 5C-0. 128-Expert MoE w13 + SITU Prefill WMMA (M <= 768): BM=32, BN=64, BK=64, 4 waves (128t), 14.1 KiB LDS!
// Zero idle waves when avg tokens/expert = 32 (M=512), 4 WGs/CU occupancy!
template <int QTYPE>
__global__ __launch_bounds__(128, 4)
void k_inkling_moe_w13_wmma_m32_4w(
    const uint8_t* __restrict__ w13_exps,
    const float* __restrict__ expert_scales_opt,
    const float* __restrict__ x,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ h_out,
    int N_ff,
    int K,
    int top_k,
    float situ_beta,
    float situ_lin_beta,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = int(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int n_base  = int(blockIdx.x) * 64;
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 5; // 0..3 -> 16 N/wave
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;

    __shared__ alignas(16) _Float16 s_A[32][72];
    __shared__ alignas(16) _Float16 s_W[64][72];
    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_slot[32];

    const int r_load  = tid >> 1; // 0..63 (64 weight rows)
    const int h_load  = tid & 1;  // 0..1 (32 elems/thread)
    const int a_row   = tid >> 2; // 0..31 (32 M rows)
    const int a_q     = (tid & 3) * 16;
    const int gn_load = n_base + r_load;
    const uint8_t* exp_base = w13_exps + size_t(eid) * exp_bytes;
    const uint8_t* gp = (gn_load < N_ff) ? (exp_base + size_t(gn_load) * row_bytes) : nullptr;
    const uint8_t* up = (gn_load < N_ff) ? (exp_base + size_t(N_ff + gn_load) * row_bytes) : nullptr;
    const float outer_sc = (expert_scales_opt != nullptr) ? expert_scales_opt[eid] : 1.0f;

    for (int c0 = 0; c0 < cnt; c0 += 32) {
        const int cur_c   = min(32, cnt - c0);
        const int cur_c16 = (cur_c + 15) & ~15;
        if (tid < cur_c) {
            const int p = p_start + c0 + tid;
            const int t = pair_tokens[p];
            s_tok[tid]  = t;
            s_slot[tid] = t * top_k + pair_slots[p];
        }
        __syncthreads();

        Float8 g0 = {0,0,0,0,0,0,0,0}, g1 = {0,0,0,0,0,0,0,0};
        Float8 u0 = {0,0,0,0,0,0,0,0}, u1 = {0,0,0,0,0,0,0,0};
        const bool has1 = (cur_c > 16);

        for (int k0 = 0; k0 < K; k0 += 64) {
            const int kb = (k0 >> 5) + h_load;

            _Float16* adst = &s_A[a_row][a_q];
            if (a_row < cur_c && k0 + a_q + 15 < K) {
                const float* xp = x + size_t(s_tok[a_row]) * K + k0 + a_q;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 v = *reinterpret_cast<const float4*>(xp + q * 4);
                    adst[q * 4 + 0] = static_cast<_Float16>(v.x);
                    adst[q * 4 + 1] = static_cast<_Float16>(v.y);
                    adst[q * 4 + 2] = static_cast<_Float16>(v.z);
                    adst[q * 4 + 3] = static_cast<_Float16>(v.w);
                }
            } else if (a_row < cur_c16) {
                const Half8 z = {0,0,0,0,0,0,0,0};
                *reinterpret_cast<Half8*>(adst + 0) = z;
                *reinterpret_cast<Half8*>(adst + 8) = z;
            }

            if (gp != nullptr) {
                dequant_q32_to_lds<QTYPE>(gp, kb, K, &s_W[r_load][h_load * 32]);
            } else {
                const Half8 z = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_W[r_load][h_load * 32 + q * 8]) = z;
            }
            __syncthreads();

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const Half16 b = load_half16_lds(&s_W[wave * 16 + lane16][ko]);
                g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[lane16][ko]), b, g0);
                if (has1) g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[16 + lane16][ko]), b, g1);
            }
            __syncthreads();

            if (up != nullptr) {
                dequant_q32_to_lds<QTYPE>(up, kb, K, &s_W[r_load][h_load * 32]);
            } else {
                const Half8 z = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_W[r_load][h_load * 32 + q * 8]) = z;
            }
            __syncthreads();

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const Half16 b = load_half16_lds(&s_W[wave * 16 + lane16][ko]);
                u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[lane16][ko]), b, u0);
                if (has1) u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[16 + lane16][ko]), b, u1);
            }
            __syncthreads();
        }

        const int gn = n_base + wave * 16 + lane16;
        if (gn < N_ff) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                if (r < cur_c) {
                    h_out[size_t(s_slot[r]) * N_ff + gn] =
                        situ_f32(g0[j] * outer_sc, u0[j] * outer_sc, situ_beta, situ_lin_beta);
                }
            }
            if (has1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r = 16 + 2 * j + lane_hi;
                    if (r < cur_c) {
                        h_out[size_t(s_slot[r]) * N_ff + gn] =
                            situ_f32(g1[j] * outer_sc, u1[j] * outer_sc, situ_beta, situ_lin_beta);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 5C. 128-Expert MoE w13 + SITU Prefill WMMA (M > 128, n_experts <= 256, K % 64 == 0):
// BM=128, BN=128 (128 gate + 128 up -> ONLY 9 N-tiles = 2x LESS scattered x traffic!), BK=64 (36 K-steps = 2x FEWER barriers!),
// 16 waves (512t), 55.0 KiB LDS, 256B coalesced s_A, single-header 32-elem dequant, dynamic prefix-scan!
template <int QTYPE>
__global__ __launch_bounds__(512, 1)
void k_inkling_moe_w13_wmma(
    const uint8_t* __restrict__ w13_exps,
    const float* __restrict__ expert_scales_opt,
    const float* __restrict__ x,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ h_out,
    int N_ff,
    int K,
    int top_k,
    float situ_beta,
    float situ_lin_beta,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int n_u = *n_unique_ptr;
    if (n_u <= 0) return;

    const int tid     = int(threadIdx.x); // 0..511
    const int wave    = tid >> 5;         // 0..15
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 2;        // 0..3 -> m0 = wave_m*16, m1 = m0+64
    const int wave_n  = wave & 3;         // 0..3 -> 32 gate + 32 up cols/wave (128+128 total)

    // Total LDS = 18,432 + 18,432 + 18,432 + 1,024 = 56,320 B (55.0 KiB <= 64 KiB!)
    __shared__ union {
        struct {
            int32_t pref[257];
            int32_t wtot[8];
        } scan;
        alignas(16) _Float16 a[128][72];  // 18,432 B
    } s_au;
    __shared__ alignas(16) _Float16 s_Wg[128][72]; // 18,432 B
    __shared__ alignas(16) _Float16 s_Wu[128][72]; // 18,432 B
    __shared__ int32_t s_tok[128];
    __shared__ int32_t s_slot[128];

    // 1. Dynamic 256-element Wave32 prefix scan of BM=128 tiles per active expert (barrier-safe for all 512t)
    int my_nt = 0;
    if (tid < n_u) {
        const int c = offsets[tid + 1] - offsets[tid];
        my_nt = (c + 127) >> 7;
    }
    int w_val = my_nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up(w_val, off, 32);
        if (lane >= off) w_val += up;
    }
    if (lane == 31 && wave < 8) s_au.scan.wtot[wave] = w_val;
    __syncthreads();
    if (wave == 0 && lane < 8) {
        int v = s_au.scan.wtot[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int up = __shfl_up(v, off, 8);
            if (lane >= off) v += up;
        }
        s_au.scan.wtot[lane] = v;
    }
    __syncthreads();
    if (tid < 256) {
        const int incl = ((wave > 0) ? s_au.scan.wtot[wave - 1] : 0) + w_val;
        s_au.scan.pref[tid] = incl - my_nt;
        if (tid == n_u - 1) s_au.scan.pref[n_u] = incl;
    }
    __syncthreads();

    const int tile_m = int(blockIdx.y);
    if (tile_m >= s_au.scan.pref[n_u]) return;

    int lo = 0, hi = n_u;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int mid = (lo + hi) >> 1;
        if (s_au.scan.pref[mid] <= tile_m) lo = mid; else hi = mid;
    }
    const int u  = lo;
    const int mt = tile_m - s_au.scan.pref[u];
    __syncthreads();

    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    const int c0      = mt << 7;
    const int cur_c   = min(128, cnt - c0);

    if (tid < cur_c) {
        const int p = p_start + c0 + tid;
        const int t = pair_tokens[p];
        s_tok[tid]  = t;
        s_slot[tid] = t * top_k + pair_slots[p];
    }
    __syncthreads();

    const int n_base   = int(blockIdx.x) * 128;
    // All 512 threads: 256B coalesced s_A (4 threads/row x 64B, ZERO loop!) + 32-elem/t dequant s_Wg+s_Wu!
    const int a_row    = tid >> 2;          // 0..127
    const int a_col16  = (tid & 3) * 16;    // 0, 16, 32, 48
    const int tok_a    = (a_row < cur_c) ? s_tok[a_row] : -1;
    _Float16* adst     = &s_au.a[a_row][a_col16];
    if (tok_a < 0) {
        const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
        *reinterpret_cast<Half8*>(adst + 0) = z;
        *reinterpret_cast<Half8*>(adst + 8) = z;
    }

    const int w_is_up  = tid >> 8;          // 0 -> gate (0..127), 1 -> up (0..127)
    const int r_w      = (tid >> 1) & 127;  // 0..127
    const int h_w      = tid & 1;           // 0..1 -> 32 elems/thread
    const int gn_w     = n_base + r_w;
    const uint8_t* exp_base = w13_exps + size_t(eid) * exp_bytes;
    const uint8_t* wp  = (gn_w < N_ff)
        ? (exp_base + size_t(w_is_up ? (N_ff + gn_w) : gn_w) * row_bytes)
        : nullptr;
    _Float16* wdst     = (w_is_up ? &s_Wu[r_w][0] : &s_Wg[r_w][0]) + h_w * 32;
    const float outer_sc = (expert_scales_opt != nullptr) ? expert_scales_opt[eid] : 1.0f;

    const int m0    = wave_m * 16;
    const int m1    = m0 + 64;
    const bool has0 = (m0 < cur_c);
    const bool has1 = (m1 < cur_c);

    Float8 g00 = {0,0,0,0,0,0,0,0}, g01 = {0,0,0,0,0,0,0,0};
    Float8 u00 = {0,0,0,0,0,0,0,0}, u01 = {0,0,0,0,0,0,0,0};
    Float8 g10 = {0,0,0,0,0,0,0,0}, g11 = {0,0,0,0,0,0,0,0};
    Float8 u10 = {0,0,0,0,0,0,0,0}, u11 = {0,0,0,0,0,0,0,0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (tok_a >= 0) {
            const float* xp = x + size_t(tok_a) * K + k0 + a_col16;
            const float4 v0 = *reinterpret_cast<const float4*>(xp +  0);
            const float4 v1 = *reinterpret_cast<const float4*>(xp +  4);
            const float4 v2 = *reinterpret_cast<const float4*>(xp +  8);
            const float4 v3 = *reinterpret_cast<const float4*>(xp + 12);
            *reinterpret_cast<Half8*>(adst + 0) = Half8{
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
            };
            *reinterpret_cast<Half8*>(adst + 8) = Half8{
                static_cast<_Float16>(v2.x), static_cast<_Float16>(v2.y),
                static_cast<_Float16>(v2.z), static_cast<_Float16>(v2.w),
                static_cast<_Float16>(v3.x), static_cast<_Float16>(v3.y),
                static_cast<_Float16>(v3.z), static_cast<_Float16>(v3.w)
            };
        }
        if (wp != nullptr) {
            dequant_q32_to_lds<QTYPE>(wp, (k0 >> 5) + h_w, K, wdst);
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(wdst + q * 8) = z;
        }
        __syncthreads();

        if (has1) {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const Half16 a0 = load_half16_lds(&s_au.a[m0 + lane16][ko]);
                const Half16 a1 = load_half16_lds(&s_au.a[m1 + lane16][ko]);
                const Half16 bg0 = load_half16_lds(&s_Wg[wave_n * 32 +  0 + lane16][ko]);
                g00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, g00);
                g10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg0, g10);
                const Half16 bg1 = load_half16_lds(&s_Wg[wave_n * 32 + 16 + lane16][ko]);
                g01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg1, g01);
                g11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, g11);
                const Half16 bu0 = load_half16_lds(&s_Wu[wave_n * 32 +  0 + lane16][ko]);
                u00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, u00);
                u10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu0, u10);
                const Half16 bu1 = load_half16_lds(&s_Wu[wave_n * 32 + 16 + lane16][ko]);
                u01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu1, u01);
                u11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu1, u11);
            }
        } else if (has0) {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const Half16 a0  = load_half16_lds(&s_au.a[m0 + lane16][ko]);
                const Half16 bg0 = load_half16_lds(&s_Wg[wave_n * 32 +  0 + lane16][ko]);
                g00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, g00);
                const Half16 bg1 = load_half16_lds(&s_Wg[wave_n * 32 + 16 + lane16][ko]);
                g01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg1, g01);
                const Half16 bu0 = load_half16_lds(&s_Wu[wave_n * 32 +  0 + lane16][ko]);
                u00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, u00);
                const Half16 bu1 = load_half16_lds(&s_Wu[wave_n * 32 + 16 + lane16][ko]);
                u01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu1, u01);
            }
        }
        __syncthreads();
    }

    const int gn0 = n_base + wave_n * 32 + lane16;
    const int gn1 = gn0 + 16;
    const float inv_beta = 1.0f / situ_beta;
    const float inv_lbeta = (situ_lin_beta > 0.0f) ? (1.0f / situ_lin_beta) : 0.0f;
    auto fast_situ = [&](float gv, float uv) -> float {
        const float g = gv * outer_sc;
        const float u = uv * outer_sc;
        const float sig = 1.0f / (1.0f + exp2f(-1.4426950408889634f * g));
        const float act = situ_beta * fast_tanh_f32(g * inv_beta) * sig;
        const float lin = (situ_lin_beta > 0.0f) ? (situ_lin_beta * fast_tanh_f32(u * inv_lbeta)) : u;
        return act * lin;
    };
    auto write_situ2 = [&](int m_base, Float8 gv0, Float8 uv0, Float8 gv1, Float8 uv1) {
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const int r = m_base + 2 * j + lane_hi;
            if (r < cur_c) {
                const size_t ro = size_t(s_slot[r]) * N_ff;
                if (gn0 < N_ff) h_out[ro + gn0] = fast_situ(gv0[j], uv0[j]);
                if (gn1 < N_ff) h_out[ro + gn1] = fast_situ(gv1[j], uv1[j]);
            }
        }
    };
    if (has0) {
        write_situ2(m0, g00, u00, g01, u01);
        if (has1) write_situ2(m1, g10, u10, g11, u11);
    }
}

// ============================================================================
// 6. Deterministic (Zero-atomicAdd!) MoE w2 Down Projection + Fixed-Order Reduce
// ============================================================================

// 6A. NVFP4 (106) & MXFP8 (107) Ultra-Fast Quarter-Wave fdot2 MoE w2 Decode (M <= 8)
template <int QTYPE, int MAX_C>
__global__ __launch_bounds__(128, 4)
void k_fp_moe_w2_decode(
    const uint8_t* __restrict__ w2_exps,
    const float* __restrict__ expert_scales_opt,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ tmp_out, // [M * top_k, N_out]
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = int(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int tid    = int(threadIdx.x);
    const int row_id = int(blockIdx.x) * 16 + (tid >> 3);
    const int g      = tid & 7;

    __shared__ alignas(16) _Float16 s_H[MAX_C][128];
    __shared__ int32_t s_slot[MAX_C];
    __shared__ float   s_wt[MAX_C];

    const uint8_t* rp    = (row_id < N_out)
        ? (w2_exps + size_t(eid) * exp_bytes + size_t(row_id) * row_bytes)
        : nullptr;
    const float outer_sc = (expert_scales_opt != nullptr) ? expert_scales_opt[eid] : 1.0f;
    const int n_sup      = (N_ff + 127) >> 7;

    for (int c0 = 0; c0 < cnt; c0 += MAX_C) {
        const int cur_c = min(MAX_C, cnt - c0);
        if (tid < cur_c) {
            const int p    = p_start + c0 + tid;
            const int flat = pair_tokens[p] * top_k + pair_slots[p];
            s_slot[tid] = flat;
            s_wt[tid]   = expert_weights[flat] * outer_sc;
        }
        __syncthreads();

        float acc[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) acc[c] = 0.0f;

        for (int sup = 0; sup < n_sup; ++sup) {
            const int k0 = sup << 7;
            for (int c = 0; c < cur_c; ++c) {
                s_H[c][tid] = (k0 + tid < N_ff)
                    ? static_cast<_Float16>(h_in[size_t(s_slot[c]) * N_ff + k0 + tid])
                    : static_cast<_Float16>(0.0f);
            }
            __syncthreads();

            if (rp != nullptr) {
                const int xoff = g * 16;
                if constexpr (QTYPE == INKLING_TYPE_GGML_NVFP4) {
                    const int blk_idx = (sup << 1) + (g >> 2);
                    if (blk_idx * 64 < N_ff) {
                        const int sub = g & 3;
                        const auto* blk = reinterpret_cast<const block_ggml_nvfp4*>(rp) + blk_idx;
                        const float sc  = ggml_ue4m3_raw_to_f32(blk->d[sub]);
                        Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
                        ggml_nvfp4_unpack8_half2(load_u32_unaligned(blk->qs + sub * 8 + 0), w01, w23, w89, wab);
                        ggml_nvfp4_unpack8_half2(load_u32_unaligned(blk->qs + sub * 8 + 4), w45, w67, wcd, wef);
                        for (int c = 0; c < cur_c; ++c) {
                            const Half2* xp = reinterpret_cast<const Half2*>(&s_H[c][xoff]);
                            float d = fdot2_f16(w01, xp[0], 0.0f);
                            d = fdot2_f16(w23, xp[1], d); d = fdot2_f16(w45, xp[2], d); d = fdot2_f16(w67, xp[3], d);
                            d = fdot2_f16(w89, xp[4], d); d = fdot2_f16(wab, xp[5], d); d = fdot2_f16(wcd, xp[6], d);
                            d = fdot2_f16(wef, xp[7], d);
                            acc[c] = fmaf(sc, d, acc[c]);
                        }
                    }
                } else if constexpr (QTYPE == INKLING_TYPE_NVFP4) {
                    const auto* blk = reinterpret_cast<const inkling_block_nvfp4_t*>(rp) + sup;
                    const float sc  = e4m3fn_u8_to_f32((blk->e4m3_scales[g >> 2] >> ((g & 3) * 8)) & 0xFFu);
                    const uint2 q   = *reinterpret_cast<const uint2*>(&blk->qs[g * 2]);
                    Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
                    nvfp4_unpack8_half2(q.x, w01, w23, w45, w67);
                    nvfp4_unpack8_half2(q.y, w89, wab, wcd, wef);
                    for (int c = 0; c < cur_c; ++c) {
                        const Half2* xp = reinterpret_cast<const Half2*>(&s_H[c][xoff]);
                        float d = fdot2_f16(w01, xp[0], 0.0f);
                        d = fdot2_f16(w23, xp[1], d); d = fdot2_f16(w45, xp[2], d); d = fdot2_f16(w67, xp[3], d);
                        d = fdot2_f16(w89, xp[4], d); d = fdot2_f16(wab, xp[5], d); d = fdot2_f16(wcd, xp[6], d);
                        d = fdot2_f16(wef, xp[7], d);
                        acc[c] = fmaf(sc, d, acc[c]);
                    }
                } else { // MXFP8
                    const int sb    = g >> 1;
                    const auto* blk = reinterpret_cast<const inkling_block_mxfp8_t*>(rp) + sup;
                    const float sc  = ue8m0_u8_to_f32((blk->ue8m0_4 >> (sb * 8)) & 0xFFu);
                    const uint4 raw = *reinterpret_cast<const uint4*>(&blk->fp8[g * 4]);
                    Half2 w01, w23, w45, w67, w89, wab, wcd, wef;
                    e4m3fn_u32_to_half2_pair(raw.x, w01, w23); e4m3fn_u32_to_half2_pair(raw.y, w45, w67);
                    e4m3fn_u32_to_half2_pair(raw.z, w89, wab); e4m3fn_u32_to_half2_pair(raw.w, wcd, wef);
                    for (int c = 0; c < cur_c; ++c) {
                        const Half2* xp = reinterpret_cast<const Half2*>(&s_H[c][xoff]);
                        float d = fdot2_f16(w01, xp[0], 0.0f);
                        d = fdot2_f16(w23, xp[1], d); d = fdot2_f16(w45, xp[2], d); d = fdot2_f16(w67, xp[3], d);
                        d = fdot2_f16(w89, xp[4], d); d = fdot2_f16(wab, xp[5], d); d = fdot2_f16(wcd, xp[6], d);
                        d = fdot2_f16(wef, xp[7], d);
                        acc[c] = fmaf(sc, d, acc[c]);
                    }
                }
            }
            __syncthreads();
        }

        if (row_id < N_out) {
            for (int c = 0; c < cur_c; ++c) {
                const float v = quarterwave8_sum(acc[c]) * s_wt[c];
                if (g == 0) tmp_out[size_t(s_slot[c]) * N_out + row_id] = v;
            }
        }
        __syncthreads();
    }
}

// 6B. Generic (GGUF + ABYSS_102..105) MoE w2 Decode (M <= 8, zero atomicAdd!)
template <int QTYPE, int MAX_C>
__global__ __launch_bounds__(256)
void k_gguf_moe_w2_decode(
    const uint8_t* __restrict__ w2_exps,
    const float* __restrict__ expert_scales_opt,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ tmp_out,
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = int(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int wave   = int(threadIdx.x) >> 5;
    const int lane   = int(threadIdx.x) & 31;
    const int row_id = int(blockIdx.x) * 8 + wave;
    if (row_id >= N_out) return;

    const uint8_t* rp    = w2_exps + size_t(eid) * exp_bytes + size_t(row_id) * row_bytes;
    const float outer_sc = (expert_scales_opt != nullptr) ? expert_scales_opt[eid] : 1.0f;
    const int n_tiles    = (N_ff + 255) >> 8;

    for (int c0 = 0; c0 < cnt; c0 += MAX_C) {
        const int cur_c = min(MAX_C, cnt - c0);
        int32_t slot[MAX_C];
        float wt[MAX_C];
        float acc[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < cur_c) {
                const int p = p_start + c0 + c;
                slot[c] = pair_tokens[p] * top_k + pair_slots[p];
                wt[c]   = expert_weights[slot[c]] * outer_sc;
            }
            acc[c] = 0.0f;
        }

        if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_G32 || QTYPE == INKLING_TYPE_ABYSS_Q5_G32 ||
                      QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6 || QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6) {
            const int n_blks = N_ff >> 5;
            for (int kb = lane; kb < n_blks; kb += 32) {
                const NativeSub32W nw = load_native_sub32<QTYPE>(rp, kb);
                for (int c = 0; c < cur_c; ++c) {
                    acc[c] = dot_native_sub32_f32(nw, h_in + size_t(slot[c]) * N_ff + kb * 32, acc[c]);
                }
            }
        } else {
            for (int tile = 0; tile < n_tiles; ++tile) {
                const LaneWeights8 lw = load_gguf_lane_256<QTYPE>(rp, tile, N_ff, lane);
                const int k0 = tile * 256 + lw.off0;
                const int k1 = tile * 256 + lw.off1;
                if (k0 + 3 < N_ff && k1 + 3 < N_ff) {
                    for (int c = 0; c < cur_c; ++c) {
                        const float* ht = h_in + size_t(slot[c]) * N_ff;
                        const float4 h0 = *reinterpret_cast<const float4*>(ht + k0);
                        const float4 h1 = *reinterpret_cast<const float4*>(ht + k1);
                        float a = acc[c];
                        a = fmaf(lw.w0.x, h0.x, fmaf(lw.w0.y, h0.y, fmaf(lw.w0.z, h0.z, fmaf(lw.w0.w, h0.w, a))));
                        a = fmaf(lw.w1.x, h1.x, fmaf(lw.w1.y, h1.y, fmaf(lw.w1.z, h1.z, fmaf(lw.w1.w, h1.w, a))));
                        if constexpr (QTYPE == INKLING_TYPE_Q4_K || QTYPE == INKLING_TYPE_Q5_K || QTYPE == INKLING_TYPE_Q5_1) {
                            a = fmaf(lw.m0, sum4_f32(h0), fmaf(lw.m1, sum4_f32(h1), a));
                        }
                        acc[c] = a;
                    }
                } else {
                    for (int c = 0; c < cur_c; ++c) {
                        const float* ht = h_in + size_t(slot[c]) * N_ff;
                        const float w0a[4] = { lw.w0.x, lw.w0.y, lw.w0.z, lw.w0.w };
                        const float w1a[4] = { lw.w1.x, lw.w1.y, lw.w1.z, lw.w1.w };
                        float a = acc[c];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (k0 + i < N_ff) a = fmaf(w0a[i] + lw.m0, ht[k0 + i], a);
                            if (k1 + i < N_ff) a = fmaf(w1a[i] + lw.m1, ht[k1 + i], a);
                        }
                        acc[c] = a;
                    }
                }
            }
        }

        for (int c = 0; c < cur_c; ++c) {
            const float v = wave32_sum(acc[c]) * wt[c];
            if (lane == 0) tmp_out[size_t(slot[c]) * N_out + row_id] = v;
        }
    }
}

// 6C-0. 128-Expert MoE w2 Prefill WMMA (M <= 768): BM=32, BN=64, BK=64, 4 waves (128t), 14.1 KiB LDS!
template <int QTYPE>
__global__ __launch_bounds__(128, 4)
void k_inkling_moe_w2_wmma_m32_4w(
    const uint8_t* __restrict__ w2_exps,
    const float* __restrict__ expert_scales_opt,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    uint16_t* __restrict__ tmp_out_bf16,
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = int(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int n_base  = int(blockIdx.x) * 64;
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;

    __shared__ alignas(16) _Float16 s_A[32][72];
    __shared__ alignas(16) _Float16 s_W[64][72];
    __shared__ int32_t s_slot[32];
    __shared__ float   s_wt[32];

    const int r_load  = tid >> 1;
    const int h_load  = tid & 1;
    const int a_row   = tid >> 2;
    const int a_q     = (tid & 3) * 16;
    const int gn_load = n_base + r_load;
    const uint8_t* dp = (gn_load < N_out)
        ? (w2_exps + size_t(eid) * exp_bytes + size_t(gn_load) * row_bytes)
        : nullptr;
    const float outer_sc = (expert_scales_opt != nullptr) ? expert_scales_opt[eid] : 1.0f;

    for (int c0 = 0; c0 < cnt; c0 += 32) {
        const int cur_c   = min(32, cnt - c0);
        const int cur_c16 = (cur_c + 15) & ~15;
        if (tid < cur_c) {
            const int p    = p_start + c0 + tid;
            const int flat = pair_tokens[p] * top_k + pair_slots[p];
            s_slot[tid] = flat;
            s_wt[tid]   = expert_weights[flat] * outer_sc;
        }
        __syncthreads();

        Float8 a0 = {0,0,0,0,0,0,0,0}, a1 = {0,0,0,0,0,0,0,0};
        const bool has1 = (cur_c > 16);

        for (int k0 = 0; k0 < N_ff; k0 += 64) {
            const int kb = (k0 >> 5) + h_load;

            _Float16* adst = &s_A[a_row][a_q];
            if (a_row < cur_c && k0 + a_q + 15 < N_ff) {
                const float* hp = h_in + size_t(s_slot[a_row]) * N_ff + k0 + a_q;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 v = *reinterpret_cast<const float4*>(hp + q * 4);
                    adst[q * 4 + 0] = static_cast<_Float16>(v.x);
                    adst[q * 4 + 1] = static_cast<_Float16>(v.y);
                    adst[q * 4 + 2] = static_cast<_Float16>(v.z);
                    adst[q * 4 + 3] = static_cast<_Float16>(v.w);
                }
            } else if (a_row < cur_c16) {
                const Half8 z = {0,0,0,0,0,0,0,0};
                *reinterpret_cast<Half8*>(adst + 0) = z;
                *reinterpret_cast<Half8*>(adst + 8) = z;
            }

            if (dp != nullptr) {
                dequant_q32_to_lds<QTYPE>(dp, kb, N_ff, &s_W[r_load][h_load * 32]);
            } else {
                const Half8 z = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(&s_W[r_load][h_load * 32 + q * 8]) = z;
            }
            __syncthreads();

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const Half16 b = load_half16_lds(&s_W[wave * 16 + lane16][ko]);
                a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[lane16][ko]), b, a0);
                if (has1) a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_lds(&s_A[16 + lane16][ko]), b, a1);
            }
            __syncthreads();
        }

        const int gn = n_base + wave * 16 + lane16;
        if (gn < N_out) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + lane_hi;
                if (r < cur_c) tmp_out_bf16[size_t(s_slot[r]) * N_out + gn] = f32_to_bf16_rn(a0[j] * s_wt[r]);
            }
            if (has1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r = 16 + 2 * j + lane_hi;
                    if (r < cur_c) tmp_out_bf16[size_t(s_slot[r]) * N_out + gn] = f32_to_bf16_rn(a1[j] * s_wt[r]);
                }
            }
        }
        __syncthreads();
    }
}

// 6C. 128-Expert MoE w2 Down Prefill WMMA (M > 128, n_experts <= 256, N_ff % 64 == 0):
// BM=128, BN=256 (ONLY 9 N-tiles = 2x LESS scattered h_in traffic!), BK=64 (ONLY 18 K-steps = 2x FEWER barriers!),
// 16 waves (512t), 55.0 KiB LDS, 256B coalesced s_A, single-header 32-elem dequant, dynamic prefix-scan + BF16 tmp_out!
template <int QTYPE>
__global__ __launch_bounds__(512, 1)
void k_inkling_moe_w2_wmma(
    const uint8_t* __restrict__ w2_exps,
    const float* __restrict__ expert_scales_opt,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    uint16_t* __restrict__ tmp_out_bf16,
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int n_u = *n_unique_ptr;
    if (n_u <= 0) return;

    const int tid     = int(threadIdx.x); // 0..511
    const int wave    = tid >> 5;         // 0..15
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 2;        // 0..3 -> m0 = wave_m*16, m1 = m0+64
    const int wave_n  = wave & 3;         // 0..3 -> 64 N/wave (256 total!)

    // Total LDS = 18,432 + 36,864 + 1,024 = 56,320 B (55.0 KiB <= 64 KiB!)
    __shared__ union {
        struct {
            int32_t pref[257];
            int32_t wtot[8];
        } scan;
        alignas(16) _Float16 a[128][72]; // 18,432 B
    } s_au;
    __shared__ alignas(16) _Float16 s_W[256][72]; // 36,864 B
    __shared__ int32_t s_slot[128];
    __shared__ float   s_wt[128];

    // 1. Dynamic 256-element Wave32 prefix scan of BM=128 tiles per active expert (barrier-safe for all 512t)
    int my_nt = 0;
    if (tid < n_u) {
        const int c = offsets[tid + 1] - offsets[tid];
        my_nt = (c + 127) >> 7;
    }
    int w_val = my_nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up(w_val, off, 32);
        if (lane >= off) w_val += up;
    }
    if (lane == 31 && wave < 8) s_au.scan.wtot[wave] = w_val;
    __syncthreads();
    if (wave == 0 && lane < 8) {
        int v = s_au.scan.wtot[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int up = __shfl_up(v, off, 8);
            if (lane >= off) v += up;
        }
        s_au.scan.wtot[lane] = v;
    }
    __syncthreads();
    if (tid < 256) {
        const int incl = ((wave > 0) ? s_au.scan.wtot[wave - 1] : 0) + w_val;
        s_au.scan.pref[tid] = incl - my_nt;
        if (tid == n_u - 1) s_au.scan.pref[n_u] = incl;
    }
    __syncthreads();

    const int tile_m = int(blockIdx.y);
    if (tile_m >= s_au.scan.pref[n_u]) return;

    int lo = 0, hi = n_u;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int mid = (lo + hi) >> 1;
        if (s_au.scan.pref[mid] <= tile_m) lo = mid; else hi = mid;
    }
    const int u  = lo;
    const int mt = tile_m - s_au.scan.pref[u];
    __syncthreads();

    const int eid      = unique_experts[u];
    const int p_start  = offsets[u];
    const int cnt      = offsets[u + 1] - p_start;
    const int c0       = mt << 7;
    const int cur_c    = min(128, cnt - c0);
    const float outer_sc = (expert_scales_opt != nullptr) ? expert_scales_opt[eid] : 1.0f;

    if (tid < cur_c) {
        const int p    = p_start + c0 + tid;
        const int flat = pair_tokens[p] * top_k + pair_slots[p];
        s_slot[tid] = flat;
        s_wt[tid]   = expert_weights[flat] * outer_sc;
    }
    __syncthreads();

    const int n_base  = int(blockIdx.x) * 256;
    // All 512 threads: 256B coalesced s_A (4 threads/row x 64B, ZERO loop!) + 32-elem/t dequant s_W!
    const int a_row   = tid >> 2;        // 0..127
    const int a_col16 = (tid & 3) * 16;  // 0, 16, 32, 48
    const int slot_a  = (a_row < cur_c) ? s_slot[a_row] : -1;
    _Float16* adst    = &s_au.a[a_row][a_col16];
    if (slot_a < 0) {
        const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
        *reinterpret_cast<Half8*>(adst + 0) = z;
        *reinterpret_cast<Half8*>(adst + 8) = z;
    }

    const int r_w    = tid >> 1;        // 0..255
    const int h_w    = tid & 1;         // 0..1 -> 32 elems/thread
    const int gn_w   = n_base + r_w;
    const uint8_t* dp = (gn_w < N_out)
        ? (w2_exps + size_t(eid) * exp_bytes + size_t(gn_w) * row_bytes)
        : nullptr;
    _Float16* wdst   = &s_W[r_w][h_w * 32];

    const int m0    = wave_m * 16;
    const int m1    = m0 + 64;
    const bool has0 = (m0 < cur_c);
    const bool has1 = (m1 < cur_c);

    Float8 a00 = {0,0,0,0,0,0,0,0}, a01 = {0,0,0,0,0,0,0,0};
    Float8 a02 = {0,0,0,0,0,0,0,0}, a03 = {0,0,0,0,0,0,0,0};
    Float8 a10 = {0,0,0,0,0,0,0,0}, a11 = {0,0,0,0,0,0,0,0};
    Float8 a12 = {0,0,0,0,0,0,0,0}, a13 = {0,0,0,0,0,0,0,0};

    for (int k0 = 0; k0 < N_ff; k0 += 64) {
        if (slot_a >= 0) {
            const float* hp = h_in + size_t(slot_a) * N_ff + k0 + a_col16;
            const float4 v0 = *reinterpret_cast<const float4*>(hp +  0);
            const float4 v1 = *reinterpret_cast<const float4*>(hp +  4);
            const float4 v2 = *reinterpret_cast<const float4*>(hp +  8);
            const float4 v3 = *reinterpret_cast<const float4*>(hp + 12);
            *reinterpret_cast<Half8*>(adst + 0) = Half8{
                static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
                static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
                static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
                static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)
            };
            *reinterpret_cast<Half8*>(adst + 8) = Half8{
                static_cast<_Float16>(v2.x), static_cast<_Float16>(v2.y),
                static_cast<_Float16>(v2.z), static_cast<_Float16>(v2.w),
                static_cast<_Float16>(v3.x), static_cast<_Float16>(v3.y),
                static_cast<_Float16>(v3.z), static_cast<_Float16>(v3.w)
            };
        }
        if (dp != nullptr) {
            dequant_q32_to_lds<QTYPE>(dp, (k0 >> 5) + h_w, N_ff, wdst);
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<Half8*>(wdst + q * 8) = z;
        }
        __syncthreads();

        if (has1) {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const Half16 f0 = load_half16_lds(&s_au.a[m0 + lane16][ko]);
                const Half16 f1 = load_half16_lds(&s_au.a[m1 + lane16][ko]);
                const Half16 b0 = load_half16_lds(&s_W[wave_n * 64 +  0 + lane16][ko]);
                a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b0, a00);
                a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f1, b0, a10);
                const Half16 b1 = load_half16_lds(&s_W[wave_n * 64 + 16 + lane16][ko]);
                a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b1, a01);
                a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f1, b1, a11);
                const Half16 b2 = load_half16_lds(&s_W[wave_n * 64 + 32 + lane16][ko]);
                a02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b2, a02);
                a12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f1, b2, a12);
                const Half16 b3 = load_half16_lds(&s_W[wave_n * 64 + 48 + lane16][ko]);
                a03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b3, a03);
                a13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f1, b3, a13);
            }
        } else if (has0) {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const Half16 f0 = load_half16_lds(&s_au.a[m0 + lane16][ko]);
                const Half16 b0 = load_half16_lds(&s_W[wave_n * 64 +  0 + lane16][ko]);
                a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b0, a00);
                const Half16 b1 = load_half16_lds(&s_W[wave_n * 64 + 16 + lane16][ko]);
                a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b1, a01);
                const Half16 b2 = load_half16_lds(&s_W[wave_n * 64 + 32 + lane16][ko]);
                a02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b2, a02);
                const Half16 b3 = load_half16_lds(&s_W[wave_n * 64 + 48 + lane16][ko]);
                a03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f0, b3, a03);
            }
        }
        __syncthreads();
    }

    const int gn0 = n_base + wave_n * 64 + lane16;
    const int gn1 = gn0 + 16;
    const int gn2 = gn0 + 32;
    const int gn3 = gn0 + 48;
    auto write_quad = [&](int m_base, Float8 c0, Float8 c1, Float8 c2, Float8 c3) {
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const int r = m_base + 2 * j + lane_hi;
            if (r < cur_c) {
                const size_t ro = size_t(s_slot[r]) * N_out;
                const float wt  = s_wt[r];
                if (gn0 < N_out) tmp_out_bf16[ro + gn0] = f32_to_bf16_rn(c0[j] * wt);
                if (gn1 < N_out) tmp_out_bf16[ro + gn1] = f32_to_bf16_rn(c1[j] * wt);
                if (gn2 < N_out) tmp_out_bf16[ro + gn2] = f32_to_bf16_rn(c2[j] * wt);
                if (gn3 < N_out) tmp_out_bf16[ro + gn3] = f32_to_bf16_rn(c3[j] * wt);
            }
        }
    };
    if (has0) {
        write_quad(m0, a00, a01, a02, a03);
        if (has1) write_quad(m1, a10, a11, a12, a13);
    }
}

// Half-bandwidth BF16 deterministic fixed-slot-order reduction for prefill (M > 8)!
// Deterministic fixed-slot-order BF16 reduction (16B uint4 = 8x BF16 vectorized, 1 WG/token -> 0 idle tail WGs!)
__global__ __launch_bounds__(256)
void k_inkling_moe_deterministic_reduce_bf16(
    const uint16_t* __restrict__ tmp_out_bf16,
    float* __restrict__ out,
    int M,
    int N_out,
    int top_k
) {
    const int t = int(blockIdx.y);
    if (t >= M) return;

    if ((N_out & 7) == 0) {
        const int N8 = N_out >> 3;
        const uint4* t8 = reinterpret_cast<const uint4*>(tmp_out_bf16 + size_t(t) * top_k * N_out);
        float4* out4    = reinterpret_cast<float4*>(out + size_t(t) * N_out);
        for (int d8 = int(threadIdx.x); d8 < N8; d8 += 256) {
            float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < top_k; ++k) {
                const uint4 raw = t8[size_t(k) * N8 + d8];
                s0.x += bf16_to_f32(uint16_t(raw.x));
                s0.y += bf16_to_f32(uint16_t(raw.x >> 16));
                s0.z += bf16_to_f32(uint16_t(raw.y));
                s0.w += bf16_to_f32(uint16_t(raw.y >> 16));
                s1.x += bf16_to_f32(uint16_t(raw.z));
                s1.y += bf16_to_f32(uint16_t(raw.z >> 16));
                s1.z += bf16_to_f32(uint16_t(raw.w));
                s1.w += bf16_to_f32(uint16_t(raw.w >> 16));
            }
            out4[d8 * 2 + 0] = s0;
            out4[d8 * 2 + 1] = s1;
        }
    } else if ((N_out & 3) == 0) {
        const int N4 = N_out >> 2;
        const int d4 = int(blockIdx.x) * 256 + int(threadIdx.x);
        if (d4 >= N4) return;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const uint2* t4 = reinterpret_cast<const uint2*>(tmp_out_bf16 + size_t(t) * top_k * N_out);
        for (int k = 0; k < top_k; ++k) {
            const uint2 raw = t4[size_t(k) * N4 + d4];
            sum.x += bf16_to_f32(uint16_t(raw.x));
            sum.y += bf16_to_f32(uint16_t(raw.x >> 16));
            sum.z += bf16_to_f32(uint16_t(raw.y));
            sum.w += bf16_to_f32(uint16_t(raw.y >> 16));
        }
        reinterpret_cast<float4*>(out + size_t(t) * N_out)[d4] = sum;
    } else {
        const int d = int(blockIdx.x) * 256 + int(threadIdx.x);
        if (d >= N_out) return;
        float sum = 0.0f;
        const size_t base = size_t(t) * top_k * N_out + d;
        for (int k = 0; k < top_k; ++k) sum += bf16_to_f32(tmp_out_bf16[base + size_t(k) * N_out]);
        out[size_t(t) * N_out + d] = sum;
    }
}

// Deterministic fixed-slot-order reduction: out[t, d] = sum_{k=0..top_k-1} tmp[t*top_k + k, d] (float4 vectorized!)
__global__ __launch_bounds__(256)
void k_inkling_moe_deterministic_reduce(
    const float* __restrict__ tmp_out,
    float* __restrict__ out,
    int M,
    int N_out,
    int top_k
) {
    const int t = int(blockIdx.y);
    if (t >= M) return;

    if ((N_out & 3) == 0) {
        const int N4 = N_out >> 2;
        const int d4 = int(blockIdx.x) * 256 + int(threadIdx.x);
        if (d4 >= N4) return;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* t4 = reinterpret_cast<const float4*>(tmp_out + size_t(t) * top_k * N_out);
        for (int k = 0; k < top_k; ++k) {
            const float4 v = t4[size_t(k) * N4 + d4];
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        reinterpret_cast<float4*>(out + size_t(t) * N_out)[d4] = sum;
    } else {
        const int d = int(blockIdx.x) * 256 + int(threadIdx.x);
        if (d >= N_out) return;
        float sum = 0.0f;
        const size_t base = size_t(t) * top_k * N_out + d;
        for (int k = 0; k < top_k; ++k) sum += tmp_out[base + size_t(k) * N_out];
        out[size_t(t) * N_out + d] = sum;
    }
}

// ============================================================================
// Internal Template Dispatch Helpers
// ============================================================================
#define INKLING_DISPATCH_ALL_TYPES(WT, CALL)                                       \
    switch (WT) {                                                                  \
        case INKLING_TYPE_NVFP4:         CALL(INKLING_TYPE_NVFP4); break;          \
        case INKLING_TYPE_MXFP8:         CALL(INKLING_TYPE_MXFP8); break;          \
        case INKLING_TYPE_GGML_NVFP4:    CALL(INKLING_TYPE_GGML_NVFP4); break;     \
        case INKLING_TYPE_ABYSS_Q5_128Z6: CALL(INKLING_TYPE_ABYSS_Q5_128Z6); break;\
        case INKLING_TYPE_ABYSS_Q4_128Z6: CALL(INKLING_TYPE_ABYSS_Q4_128Z6); break;\
        case INKLING_TYPE_ABYSS_Q5_G32:  CALL(INKLING_TYPE_ABYSS_Q5_G32); break;   \
        case INKLING_TYPE_ABYSS_Q4_G32:  CALL(INKLING_TYPE_ABYSS_Q4_G32); break;   \
        case INKLING_TYPE_Q8_0:          CALL(INKLING_TYPE_Q8_0); break;           \
        case INKLING_TYPE_Q4_K:          CALL(INKLING_TYPE_Q4_K); break;           \
        case INKLING_TYPE_Q5_K:          CALL(INKLING_TYPE_Q5_K); break;           \
        case INKLING_TYPE_Q6_K:          CALL(INKLING_TYPE_Q6_K); break;           \
        case INKLING_TYPE_IQ4_NL:        CALL(INKLING_TYPE_IQ4_NL); break;         \
        case INKLING_TYPE_IQ4_XS:        CALL(INKLING_TYPE_IQ4_XS); break;         \
        case INKLING_TYPE_IQ3_S:         CALL(INKLING_TYPE_IQ3_S); break;          \
        case INKLING_TYPE_Q4_0:          CALL(INKLING_TYPE_Q4_0); break;           \
        case INKLING_TYPE_Q5_0:          CALL(INKLING_TYPE_Q5_0); break;           \
        case INKLING_TYPE_Q5_1:          CALL(INKLING_TYPE_Q5_1); break;           \
        case INKLING_TYPE_BF16:          CALL(INKLING_TYPE_BF16); break;           \
        case INKLING_TYPE_F16:           CALL(INKLING_TYPE_F16); break;            \
        case INKLING_TYPE_F32:           CALL(INKLING_TYPE_F32); break;            \
        default: return -1;                                                        \
    }

template <int QTYPE>
int launch_dense_gemm_t(
    const void* w, float tensor_scale, const float* x, float* out,
    int M, int N, int K, int add_residual, hipStream_t st
) {
    const size_t rb = inkling_row_bytes(QTYPE, K);
    const auto* wb  = static_cast<const uint8_t*>(w);

    if (M <= 8 || N <= 16) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int cm = (M - m0 < 8) ? (M - m0) : 8;
            const float* xm = x + size_t(m0) * K;
            float* om = out + size_t(m0) * N;
            if constexpr (QTYPE == INKLING_TYPE_GGML_NVFP4) {
                const dim3 grid((N + 15) / 16);
                if (cm == 1)      hipLaunchKernelGGL((k_ggml_nvfp4_dense_decode<1>), grid, dim3(128), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                else if (cm <= 4) hipLaunchKernelGGL((k_ggml_nvfp4_dense_decode<4>), grid, dim3(128), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                else              hipLaunchKernelGGL((k_ggml_nvfp4_dense_decode<8>), grid, dim3(128), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
            } else if constexpr (QTYPE == INKLING_TYPE_NVFP4) {
                const dim3 grid((N + 15) / 16);
                if (cm == 1)      hipLaunchKernelGGL((k_nvfp4_dense_decode<1>), grid, dim3(128), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                else if (cm <= 4) hipLaunchKernelGGL((k_nvfp4_dense_decode<4>), grid, dim3(128), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                else              hipLaunchKernelGGL((k_nvfp4_dense_decode<8>), grid, dim3(128), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
            } else if constexpr (QTYPE == INKLING_TYPE_MXFP8) {
                const dim3 grid((N + 15) / 16);
                if (cm == 1)      hipLaunchKernelGGL((k_mxfp8_dense_decode<1>), grid, dim3(128), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                else if (cm <= 4) hipLaunchKernelGGL((k_mxfp8_dense_decode<4>), grid, dim3(128), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                else              hipLaunchKernelGGL((k_mxfp8_dense_decode<8>), grid, dim3(128), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
            } else if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_G32 || QTYPE == INKLING_TYPE_ABYSS_Q5_G32 ||
                                 QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6 || QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6) {
                const dim3 grid((N + 7) / 8);
                if (cm == 1)      hipLaunchKernelGGL((k_native_dense_decode_f32<QTYPE, 1>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                else if (cm <= 4) hipLaunchKernelGGL((k_native_dense_decode_f32<QTYPE, 4>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                else              hipLaunchKernelGGL((k_native_dense_decode_f32<QTYPE, 8>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
            } else if constexpr (QTYPE == INKLING_TYPE_F32 || QTYPE == INKLING_TYPE_BF16 || QTYPE == INKLING_TYPE_F16) {
                if (N <= 256 && K >= 1024) {
                    const dim3 grid(N);
                    if (cm == 1)      hipLaunchKernelGGL((k_float_dense_decode_wide_k<QTYPE, 1>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                    else if (cm <= 4) hipLaunchKernelGGL((k_float_dense_decode_wide_k<QTYPE, 4>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                    else              hipLaunchKernelGGL((k_float_dense_decode_wide_k<QTYPE, 8>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                } else {
                    const dim3 grid((N + 7) / 8);
                    if (cm == 1)      hipLaunchKernelGGL((k_gguf_dense_decode<QTYPE, 1>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                    else if (cm <= 4) hipLaunchKernelGGL((k_gguf_dense_decode<QTYPE, 4>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                    else              hipLaunchKernelGGL((k_gguf_dense_decode<QTYPE, 8>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                }
            } else {
                const dim3 grid((N + 7) / 8);
                if (cm == 1)      hipLaunchKernelGGL((k_gguf_dense_decode<QTYPE, 1>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                else if (cm <= 4) hipLaunchKernelGGL((k_gguf_dense_decode<QTYPE, 4>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
                else              hipLaunchKernelGGL((k_gguf_dense_decode<QTYPE, 8>), grid, dim3(256), 0, st, wb, xm, om, tensor_scale, cm, N, K, rb, add_residual);
            }
        }
        return (hipGetLastError() == hipSuccess) ? 0 : -2;
    }

    if constexpr (QTYPE == INKLING_TYPE_F32) {
        const dim3 grid((M + 63) / 64, (N + 63) / 64);
        hipLaunchKernelGGL(k_inkling_prefill_f32_tiled, grid, dim3(256), 0, st,
                           static_cast<const float*>(w), x, out, tensor_scale, M, N, K, add_residual);
        return (hipGetLastError() == hipSuccess) ? 0 : -2;
    } else {
        if (N <= 64 && M >= 256) {
            const dim3 grid((M + 15) / 16, (N + 63) / 64);
            hipLaunchKernelGGL((k_inkling_prefill_wmma_16x64_bk64<QTYPE>), grid, dim3(128), 0, st,
                               wb, x, out, tensor_scale, M, N, K, rb, add_residual);
        } else if (N <= 128) {
            const dim3 grid((M + 31) / 32, (N + 63) / 64);
            hipLaunchKernelGGL((k_inkling_prefill_wmma_32x64_bk64<QTYPE>), grid, dim3(128), 0, st,
                               wb, x, out, tensor_scale, M, N, K, rb, add_residual);
        } else if (M >= 64 && N >= 128 && (K % 128) == 0) {
            const dim3 grid((M + 127) / 128, (N + 127) / 128);
            if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6 || QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6 ||
                          QTYPE == INKLING_TYPE_Q8_0 || QTYPE == INKLING_TYPE_BF16 || QTYPE == INKLING_TYPE_F16) {
                if (M >= 128 && N >= 256) {
                    hipLaunchKernelGGL((k_inkling_prefill_wmma_128x128_bk64_xor<QTYPE>), grid, dim3(256), 0, st,
                                       wb, x, out, tensor_scale, M, N, K, rb, add_residual);
                } else {
                    hipLaunchKernelGGL((k_inkling_prefill_wmma_128x128_bk32<QTYPE>), grid, dim3(256), 0, st,
                                       wb, x, out, tensor_scale, M, N, K, rb, add_residual);
                }
            } else {
                hipLaunchKernelGGL((k_inkling_prefill_wmma_128x128_bk32<QTYPE>), grid, dim3(256), 0, st,
                                   wb, x, out, tensor_scale, M, N, K, rb, add_residual);
            }
        } else {
            const dim3 grid((M + 63) / 64, (N + 63) / 64);
            hipLaunchKernelGGL((k_inkling_prefill_wmma_64x64_bk64<QTYPE>), grid, dim3(128), 0, st,
                               wb, x, out, tensor_scale, M, N, K, rb, add_residual);
        }
        return (hipGetLastError() == hipSuccess) ? 0 : -2;
    }
}

template <int QTYPE>
int launch_moe_w13_t(
    const void* w13_exps, const float* expert_scales_opt, const float* x,
    const int32_t* unique_experts, const int32_t* offsets,
    const int32_t* pair_tokens, const int32_t* pair_slots, const int32_t* n_unique,
    float* h_out, int M, int N_ff, int K, int n_experts, int top_k,
    float situ_beta, float situ_lin_beta, hipStream_t st
) {
    const size_t rb = inkling_row_bytes(QTYPE, K);
    const size_t eb = size_t(2 * N_ff) * rb;
    const auto* wb  = static_cast<const uint8_t*>(w13_exps);

    if (M <= 8) {
        if constexpr (QTYPE == INKLING_TYPE_NVFP4 || QTYPE == INKLING_TYPE_MXFP8 || QTYPE == INKLING_TYPE_GGML_NVFP4) {
            const dim3 grid((N_ff + 15) / 16, n_experts);
            if (M == 1)      hipLaunchKernelGGL((k_fp_moe_w13_situ_decode<QTYPE, 1>), grid, dim3(128), 0, st,
                                 wb, expert_scales_opt, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                                 h_out, N_ff, K, top_k, situ_beta, situ_lin_beta, rb, eb);
            else if (M <= 4) hipLaunchKernelGGL((k_fp_moe_w13_situ_decode<QTYPE, 4>), grid, dim3(128), 0, st,
                                 wb, expert_scales_opt, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                                 h_out, N_ff, K, top_k, situ_beta, situ_lin_beta, rb, eb);
            else             hipLaunchKernelGGL((k_fp_moe_w13_situ_decode<QTYPE, 8>), grid, dim3(128), 0, st,
                                 wb, expert_scales_opt, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                                 h_out, N_ff, K, top_k, situ_beta, situ_lin_beta, rb, eb);
        } else {
            const dim3 grid((N_ff + 7) / 8, n_experts);
            if (M == 1)      hipLaunchKernelGGL((k_gguf_moe_w13_situ_decode<QTYPE, 1>), grid, dim3(256), 0, st,
                                 wb, expert_scales_opt, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                                 h_out, N_ff, K, top_k, situ_beta, situ_lin_beta, rb, eb);
            else if (M <= 4) hipLaunchKernelGGL((k_gguf_moe_w13_situ_decode<QTYPE, 4>), grid, dim3(256), 0, st,
                                 wb, expert_scales_opt, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                                 h_out, N_ff, K, top_k, situ_beta, situ_lin_beta, rb, eb);
            else             hipLaunchKernelGGL((k_gguf_moe_w13_situ_decode<QTYPE, 8>), grid, dim3(256), 0, st,
                                 wb, expert_scales_opt, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                                 h_out, N_ff, K, top_k, situ_beta, situ_lin_beta, rb, eb);
        }
    } else {
        if (M <= 128 || n_experts > 256 || (K & 63) != 0) {
            const dim3 grid((N_ff + 63) / 64, n_experts);
            hipLaunchKernelGGL((k_inkling_moe_w13_wmma_m32_4w<QTYPE>), grid, dim3(128), 0, st,
                wb, expert_scales_opt, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                h_out, N_ff, K, top_k, situ_beta, situ_lin_beta, rb, eb);
        } else {
            const int max_m_tiles = (M * top_k) / 128 + n_experts;
            const dim3 grid((N_ff + 127) / 128, max_m_tiles);
            hipLaunchKernelGGL((k_inkling_moe_w13_wmma<QTYPE>), grid, dim3(512), 0, st,
                wb, expert_scales_opt, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
                h_out, N_ff, K, top_k, situ_beta, situ_lin_beta, rb, eb);
        }
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

template <int QTYPE>
int launch_moe_w2_t(
    const void* w2_exps, const float* expert_scales_opt, const float* h_in,
    const float* expert_weights, const int32_t* unique_experts, const int32_t* offsets,
    const int32_t* pair_tokens, const int32_t* pair_slots, const int32_t* n_unique,
    float* out, float* tmp_out, int M, int N_out, int N_ff, int n_experts, int top_k,
    hipStream_t st
) {
    const size_t rb = inkling_row_bytes(QTYPE, N_ff);
    const size_t eb = size_t(N_out) * rb;
    const auto* wb  = static_cast<const uint8_t*>(w2_exps);

    if (M <= 8) {
        if constexpr (QTYPE == INKLING_TYPE_NVFP4 || QTYPE == INKLING_TYPE_MXFP8 || QTYPE == INKLING_TYPE_GGML_NVFP4) {
            const dim3 grid((N_out + 15) / 16, n_experts);
            if (M == 1)      hipLaunchKernelGGL((k_fp_moe_w2_decode<QTYPE, 1>), grid, dim3(128), 0, st,
                                 wb, expert_scales_opt, h_in, expert_weights, unique_experts, offsets,
                                 pair_tokens, pair_slots, n_unique, tmp_out, N_out, N_ff, top_k, rb, eb);
            else if (M <= 4) hipLaunchKernelGGL((k_fp_moe_w2_decode<QTYPE, 4>), grid, dim3(128), 0, st,
                                 wb, expert_scales_opt, h_in, expert_weights, unique_experts, offsets,
                                 pair_tokens, pair_slots, n_unique, tmp_out, N_out, N_ff, top_k, rb, eb);
            else             hipLaunchKernelGGL((k_fp_moe_w2_decode<QTYPE, 8>), grid, dim3(128), 0, st,
                                 wb, expert_scales_opt, h_in, expert_weights, unique_experts, offsets,
                                 pair_tokens, pair_slots, n_unique, tmp_out, N_out, N_ff, top_k, rb, eb);
        } else {
            const dim3 grid((N_out + 7) / 8, n_experts);
            if (M == 1)      hipLaunchKernelGGL((k_gguf_moe_w2_decode<QTYPE, 1>), grid, dim3(256), 0, st,
                                 wb, expert_scales_opt, h_in, expert_weights, unique_experts, offsets,
                                 pair_tokens, pair_slots, n_unique, tmp_out, N_out, N_ff, top_k, rb, eb);
            else if (M <= 4) hipLaunchKernelGGL((k_gguf_moe_w2_decode<QTYPE, 4>), grid, dim3(256), 0, st,
                                 wb, expert_scales_opt, h_in, expert_weights, unique_experts, offsets,
                                 pair_tokens, pair_slots, n_unique, tmp_out, N_out, N_ff, top_k, rb, eb);
            else             hipLaunchKernelGGL((k_gguf_moe_w2_decode<QTYPE, 8>), grid, dim3(256), 0, st,
                                 wb, expert_scales_opt, h_in, expert_weights, unique_experts, offsets,
                                 pair_tokens, pair_slots, n_unique, tmp_out, N_out, N_ff, top_k, rb, eb);
        }
    } else {
        auto* tmp_bf16 = reinterpret_cast<uint16_t*>(tmp_out);
        if (M <= 128 || n_experts > 256 || (N_ff & 63) != 0) {
            const dim3 grid((N_out + 63) / 64, n_experts);
            hipLaunchKernelGGL((k_inkling_moe_w2_wmma_m32_4w<QTYPE>), grid, dim3(128), 0, st,
                wb, expert_scales_opt, h_in, expert_weights, unique_experts, offsets,
                pair_tokens, pair_slots, n_unique, tmp_bf16, N_out, N_ff, top_k, rb, eb);
        } else {
            const int max_m_tiles = (M * top_k) / 128 + n_experts;
            const dim3 grid((N_out + 255) / 256, max_m_tiles);
            hipLaunchKernelGGL((k_inkling_moe_w2_wmma<QTYPE>), grid, dim3(512), 0, st,
                wb, expert_scales_opt, h_in, expert_weights, unique_experts, offsets,
                pair_tokens, pair_slots, n_unique, tmp_bf16, N_out, N_ff, top_k, rb, eb);
        }
        const dim3 rgrid(((N_out & 7) == 0) ? 1 : ((((N_out & 3) == 0) ? (N_out >> 2) : N_out) + 255) / 256, M);
        hipLaunchKernelGGL(k_inkling_moe_deterministic_reduce_bf16, rgrid, dim3(256), 0, st,
                           tmp_bf16, out, M, N_out, top_k);
        return (hipGetLastError() == hipSuccess) ? 0 : -2;
    }

    const int n_red_elems = ((N_out & 3) == 0) ? (N_out >> 2) : N_out;
    const dim3 rgrid((n_red_elems + 255) / 256, M);
    hipLaunchKernelGGL(k_inkling_moe_deterministic_reduce, rgrid, dim3(256), 0, st,
                       tmp_out, out, M, N_out, top_k);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

template <int QTYPE>
int launch_lm_head_persistent_t(
    const void* w_output, const float* x, float logit_softcap,
    uint32_t* out_ids, float* out_vals_opt, void* workspace,
    int M, int V, int K, hipStream_t st
) {
    const size_t rb = inkling_row_bytes(QTYPE, K);
    const auto* wb  = static_cast<const uint8_t*>(w_output);
    auto* parts     = static_cast<ArgmaxPair*>(workspace);
    const int n_wg  = LM_PERSISTENT_WGS;

    if constexpr (QTYPE == INKLING_TYPE_ABYSS_Q4_G32 || QTYPE == INKLING_TYPE_ABYSS_Q5_G32 ||
                  QTYPE == INKLING_TYPE_ABYSS_Q4_128Z6 || QTYPE == INKLING_TYPE_ABYSS_Q5_128Z6 ||
                  QTYPE == INKLING_TYPE_Q8_0) {
        if ((K & 31) == 0 && (K >> 5) <= LM_Q8_MAX_BLKS) {
            if (M == 1)      hipLaunchKernelGGL((k_inkling_lm_head_argmax_persistent_q8_1<QTYPE, 1>), dim3(n_wg), dim3(256), 0, st, wb, x, parts, M, V, K, rb);
            else if (M <= 4) hipLaunchKernelGGL((k_inkling_lm_head_argmax_persistent_q8_1<QTYPE, 4>), dim3(n_wg), dim3(256), 0, st, wb, x, parts, M, V, K, rb);
            else             hipLaunchKernelGGL((k_inkling_lm_head_argmax_persistent_q8_1<QTYPE, 8>), dim3(n_wg), dim3(256), 0, st, wb, x, parts, M, V, K, rb);
            hipLaunchKernelGGL(k_inkling_argmax_finalize, dim3(M), dim3(256), 0, st,
                               parts, out_ids, out_vals_opt, logit_softcap, n_wg);
            return (hipGetLastError() == hipSuccess) ? 0 : -2;
        }
    }

    if (M == 1)      hipLaunchKernelGGL((k_inkling_lm_head_argmax_persistent<QTYPE, 1>), dim3(n_wg), dim3(256), 0, st, wb, x, parts, M, V, K, rb);
    else if (M <= 4) hipLaunchKernelGGL((k_inkling_lm_head_argmax_persistent<QTYPE, 4>), dim3(n_wg), dim3(256), 0, st, wb, x, parts, M, V, K, rb);
    else             hipLaunchKernelGGL((k_inkling_lm_head_argmax_persistent<QTYPE, 8>), dim3(n_wg), dim3(256), 0, st, wb, x, parts, M, V, K, rb);

    hipLaunchKernelGGL(k_inkling_argmax_finalize, dim3(M), dim3(256), 0, st,
                       parts, out_ids, out_vals_opt, logit_softcap, n_wg);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

} // namespace

// ============================================================================
// Extern "C" Public API Implementation
// ============================================================================
extern "C" {

int inkling_type_is_supported(int weight_type) {
    return inkling_type_block_size(weight_type) > 0 ? 1 : 0;
}

int inkling_type_block_size(int weight_type) {
    switch (weight_type) {
        case INKLING_TYPE_F32:
        case INKLING_TYPE_F16:
        case INKLING_TYPE_BF16:            return 1;
        case INKLING_TYPE_Q4_0:
        case INKLING_TYPE_Q5_0:
        case INKLING_TYPE_Q5_1:
        case INKLING_TYPE_Q8_0:
        case INKLING_TYPE_IQ4_NL:
        case INKLING_TYPE_ABYSS_Q4_G32:
        case INKLING_TYPE_ABYSS_Q5_G32:    return 32;
        case INKLING_TYPE_GGML_NVFP4:      return 64;
        case INKLING_TYPE_ABYSS_Q4_128Z6:
        case INKLING_TYPE_ABYSS_Q5_128Z6:
        case INKLING_TYPE_NVFP4:
        case INKLING_TYPE_MXFP8:           return 128;
        case INKLING_TYPE_Q4_K:
        case INKLING_TYPE_Q5_K:
        case INKLING_TYPE_Q6_K:
        case INKLING_TYPE_IQ3_S:
        case INKLING_TYPE_IQ4_XS:          return 256;
        default:                           return 0;
    }
}

size_t inkling_type_block_bytes(int weight_type) {
    switch (weight_type) {
        case INKLING_TYPE_F32:             return 4;
        case INKLING_TYPE_F16:
        case INKLING_TYPE_BF16:            return 2;
        case INKLING_TYPE_Q4_0:            return sizeof(block_q4_0);
        case INKLING_TYPE_Q5_0:            return sizeof(block_q5_0);
        case INKLING_TYPE_Q5_1:            return sizeof(block_q5_1);
        case INKLING_TYPE_Q8_0:            return sizeof(block_q8_0);
        case INKLING_TYPE_Q4_K:            return sizeof(block_q4_K);
        case INKLING_TYPE_Q5_K:            return sizeof(block_q5_K);
        case INKLING_TYPE_Q6_K:            return sizeof(block_q6_K);
        case INKLING_TYPE_IQ4_NL:          return sizeof(block_iq4_nl);
        case INKLING_TYPE_IQ3_S:           return sizeof(block_iq3_s);
        case INKLING_TYPE_IQ4_XS:          return sizeof(block_iq4_xs);
        case INKLING_TYPE_GGML_NVFP4:      return sizeof(block_ggml_nvfp4);
        case INKLING_TYPE_ABYSS_Q4_G32:    return sizeof(inkling_block_abyss_q4_g32_t);
        case INKLING_TYPE_ABYSS_Q5_G32:    return sizeof(inkling_block_abyss_q5_g32_t);
        case INKLING_TYPE_ABYSS_Q4_128Z6:  return sizeof(inkling_block_abyss_q4_128z6_t);
        case INKLING_TYPE_ABYSS_Q5_128Z6:  return sizeof(inkling_block_abyss_q5_128z6_t);
        case INKLING_TYPE_NVFP4:           return sizeof(inkling_block_nvfp4_t);
        case INKLING_TYPE_MXFP8:           return sizeof(inkling_block_mxfp8_t);
        default:                           return 0;
    }
}

size_t inkling_row_bytes(int weight_type, int K) {
    const int bs = inkling_type_block_size(weight_type);
    if (bs <= 0 || K <= 0 || (K % bs) != 0) return 0;
    return size_t(K / bs) * inkling_type_block_bytes(weight_type);
}

size_t inkling_q8_1_row_bytes(int K) {
    if (K <= 0 || (K % 32) != 0) return 0;
    return size_t(K / 32) * sizeof(inkling_block_q8_1_t);
}

size_t inkling_lm_head_workspace_bytes(int M, int V) {
    if (M <= 0 || V <= 0) return 0;
    const int n_parts = (LM_PERSISTENT_WGS > ((V + 255) / 256)) ? LM_PERSISTENT_WGS : ((V + 255) / 256);
    return size_t(M) * size_t(n_parts) * sizeof(ArgmaxPair);
}

size_t inkling_moe_router_workspace_bytes(int M, int n_experts) {
    if (M <= 0 || n_experts <= 0) return 0;
    return size_t(M) * size_t(n_experts) * sizeof(float);
}

size_t inkling_moe_down_workspace_bytes(int M, int N_out, int top_k) {
    if (M <= 0 || N_out <= 0 || top_k <= 0) return 0;
    return size_t(M) * size_t(top_k) * size_t(N_out) * sizeof(float);
}

int inkling_quantize_x_q8_1(
    const float* x_f32, void* x_q8_1, int M, int K, inkling_stream_t stream
) {
    if (!x_f32 || !x_q8_1 || M <= 0 || K <= 0 || (K % 32) != 0) return -1;
    const int total = M * (K / 32);
    hipLaunchKernelGGL(k_inkling_quantize_x_q8_1, dim3((total + 7) / 8), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       x_f32, static_cast<inkling_block_q8_1_t*>(x_q8_1), M, K);
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_dequantize_weights_f32(
    const void* src, int weight_type, float tensor_scale, float* dst_f32,
    int N, int K, inkling_stream_t stream
) {
    const int bs = inkling_type_block_size(weight_type);
    if (!src || !dst_f32 || bs <= 0 || N <= 0 || K <= 0 || (K % bs) != 0) return -1;
    const size_t rb = inkling_row_bytes(weight_type, K);
    const int n_tiles = (K + 255) / 256;
    const dim3 grid((n_tiles + 7) / 8, N);
    auto st = reinterpret_cast<hipStream_t>(stream);
    const auto* sb = static_cast<const uint8_t*>(src);

#define DO_DEQ(QT) hipLaunchKernelGGL((k_inkling_dequant_f32<QT>), grid, dim3(256), 0, st, sb, dst_f32, tensor_scale, N, K, rb)
    INKLING_DISPATCH_ALL_TYPES(weight_type, DO_DEQ)
#undef DO_DEQ
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_gemm_f32_scaled(
    const void* w, int weight_type, float tensor_scale, const float* x, float* out,
    int M, int N, int K, int add_residual, inkling_stream_t stream
) {
    const int bs = inkling_type_block_size(weight_type);
    if (!w || !x || !out || bs <= 0 || M <= 0 || N <= 0 || K <= 0 || (K % bs) != 0) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);
#define DO_GEMM(QT) return launch_dense_gemm_t<QT>(w, tensor_scale, x, out, M, N, K, add_residual, st)
    INKLING_DISPATCH_ALL_TYPES(weight_type, DO_GEMM)
#undef DO_GEMM
}

int inkling_gemm_f32(
    const void* w, int weight_type, const float* x, float* out,
    int M, int N, int K, int add_residual, inkling_stream_t stream
) {
    return inkling_gemm_f32_scaled(w, weight_type, 1.0f, x, out, M, N, K, add_residual, stream);
}

int inkling_gemm_q8_1(
    const void* w, int weight_type, const void* x_q8_1, float* out,
    int M, int N, int K, int add_residual, inkling_stream_t stream
) {
    const int bs = inkling_type_block_size(weight_type);
    if (!w || !x_q8_1 || !out || bs <= 0 || M <= 0 || N <= 0 || K <= 0 || (K % bs) != 0 || (K % 32) != 0) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);
    const size_t rb = inkling_row_bytes(weight_type, K);
    const auto* wb  = static_cast<const uint8_t*>(w);
    const auto* xb  = static_cast<const inkling_block_q8_1_t*>(x_q8_1);
    const int n_blks = K / 32;
    const dim3 grid((N + 7) / 8);

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int cm = (M - m0 < 8) ? (M - m0) : 8;
        const auto* xm = xb + size_t(m0) * n_blks;
        float* om = out + size_t(m0) * N;
        switch (weight_type) {
            case INKLING_TYPE_ABYSS_Q4_G32:
                if (cm == 1)      hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q4_G32, 1>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                else if (cm <= 4) hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q4_G32, 4>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                else              hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q4_G32, 8>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                break;
            case INKLING_TYPE_ABYSS_Q5_G32:
                if (cm == 1)      hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q5_G32, 1>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                else if (cm <= 4) hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q5_G32, 4>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                else              hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q5_G32, 8>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                break;
            case INKLING_TYPE_ABYSS_Q4_128Z6:
                if (cm == 1)      hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q4_128Z6, 1>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                else if (cm <= 4) hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q4_128Z6, 4>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                else              hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q4_128Z6, 8>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                break;
            case INKLING_TYPE_ABYSS_Q5_128Z6:
                if (cm == 1)      hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q5_128Z6, 1>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                else if (cm <= 4) hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q5_128Z6, 4>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                else              hipLaunchKernelGGL((k_native_dense_decode_q8_1<INKLING_TYPE_ABYSS_Q5_128Z6, 8>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                break;
            case INKLING_TYPE_Q8_0:
                if (cm == 1)      hipLaunchKernelGGL((k_q8_0_dense_decode_q8_1<1>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                else if (cm <= 4) hipLaunchKernelGGL((k_q8_0_dense_decode_q8_1<4>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                else              hipLaunchKernelGGL((k_q8_0_dense_decode_q8_1<8>), grid, dim3(256), 0, st, wb, xm, om, cm, N, K, rb, add_residual);
                break;
            default:
                return -1;
        }
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_lm_head_logits(
    const void* w_output, int weight_type, const float* x, float logit_softcap,
    float* out_logits_opt, uint32_t* out_argmax_ids_opt, float* out_argmax_vals_opt,
    void* workspace, int M, int V, int K, inkling_stream_t stream
) {
    const int bs = inkling_type_block_size(weight_type);
    if (!w_output || !x || bs <= 0 || M <= 0 || V <= 0 || K <= 0 || (K % bs) != 0) return -1;
    if (!out_logits_opt && !out_argmax_ids_opt) return 0;
    if (out_argmax_ids_opt && !workspace) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);

    // Zero-DRAM-write fused persistent argmax for greedy M <= 8!
    if (!out_logits_opt && M <= 8) {
#define DO_LM_PERSIST(QT) return launch_lm_head_persistent_t<QT>(w_output, x, logit_softcap, out_argmax_ids_opt, out_argmax_vals_opt, workspace, M, V, K, st)
        INKLING_DISPATCH_ALL_TYPES(weight_type, DO_LM_PERSIST)
#undef DO_LM_PERSIST
    }

    if (!out_logits_opt) {
        // Chunk >8 greedy into slices of 8
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int cm = (M - m0 < 8) ? (M - m0) : 8;
            const int rc = inkling_lm_head_logits(
                w_output, weight_type, x + size_t(m0) * K, logit_softcap, nullptr,
                out_argmax_ids_opt + m0, out_argmax_vals_opt ? (out_argmax_vals_opt + m0) : nullptr,
                workspace, cm, V, K, stream);
            if (rc != 0) return rc;
        }
        return 0;
    }

    const int rc = inkling_gemm_f32(w_output, weight_type, x, out_logits_opt, M, V, K, 0, stream);
    if (rc != 0) return rc;

    if (logit_softcap > 0.0f || out_argmax_ids_opt != nullptr) {
        const int n_wg = (out_argmax_ids_opt != nullptr) ? LM_PERSISTENT_WGS : ((V + 255) / 256);
        const dim3 grid(n_wg, M);
        auto* parts = out_argmax_ids_opt ? static_cast<ArgmaxPair*>(workspace) : nullptr;
        hipLaunchKernelGGL(k_inkling_softcap_and_argmax, grid, dim3(256), 0, st,
                           out_logits_opt, logit_softcap, parts, M, V);
        if (out_argmax_ids_opt != nullptr) {
            // Logits already softcapped in-place, so pass 0.0f to finalize!
            hipLaunchKernelGGL(k_inkling_argmax_finalize, dim3(M), dim3(256), 0, st,
                               parts, out_argmax_ids_opt, out_argmax_vals_opt, 0.0f, n_wg);
        }
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_moe_router_topk(
    const float* x, const void* gate_inp, int gate_type, const float* exp_probs_b_opt,
    int32_t* out_expert_ids, float* out_expert_weights,
    int32_t* out_unique_experts, int32_t* out_offsets,
    int32_t* out_pair_tokens, int32_t* out_pair_slots, int32_t* out_n_unique,
    void* workspace, int M, int K, int n_experts, int top_k,
    int norm_topk_prob, float route_scale, inkling_stream_t stream
) {
    if (!x || !gate_inp || !out_expert_ids || !out_expert_weights ||
        !out_unique_experts || !out_offsets || !out_pair_tokens || !out_pair_slots || !out_n_unique) return -1;
    if (M <= 0 || K <= 0 || n_experts <= 0 || n_experts > 256 || top_k <= 0 || top_k > 16 || top_k > n_experts) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);

    // Ultra-fast Multi-CU M=1 router (128 WGs across all 40 CUs!) + 1-WG top-k/CSR!
    if (M == 1 && (gate_type == INKLING_TYPE_F32 || gate_type == INKLING_TYPE_BF16 || gate_type == INKLING_TYPE_F16)) {
        const size_t rb = inkling_row_bytes(gate_type, K);
        const auto* gb  = static_cast<const uint8_t*>(gate_inp);
        if (workspace != nullptr) {
            auto* logits = static_cast<float*>(workspace);
            const dim3 rgrid(n_experts);
            if (gate_type == INKLING_TYPE_F32) {
                hipLaunchKernelGGL((k_float_dense_decode_wide_k<INKLING_TYPE_F32, 1>), rgrid, dim3(256), 0, st,
                    gb, x, logits, 1.0f, 1, n_experts, K, rb, 0);
            } else if (gate_type == INKLING_TYPE_BF16) {
                hipLaunchKernelGGL((k_float_dense_decode_wide_k<INKLING_TYPE_BF16, 1>), rgrid, dim3(256), 0, st,
                    gb, x, logits, 1.0f, 1, n_experts, K, rb, 0);
            } else {
                hipLaunchKernelGGL((k_float_dense_decode_wide_k<INKLING_TYPE_F16, 1>), rgrid, dim3(256), 0, st,
                    gb, x, logits, 1.0f, 1, n_experts, K, rb, 0);
            }
            hipLaunchKernelGGL(k_inkling_moe_topk_csr_m1, dim3(1), dim3(128), 0, st,
                logits, exp_probs_b_opt, out_expert_ids, out_expert_weights,
                out_unique_experts, out_offsets, out_pair_tokens, out_pair_slots, out_n_unique,
                n_experts, top_k, norm_topk_prob, route_scale);
            return (hipGetLastError() == hipSuccess) ? 0 : -2;
        }
        // Fallback when workspace == nullptr
        if (gate_type == INKLING_TYPE_F32) {
            hipLaunchKernelGGL((k_inkling_moe_router_m1_fused<INKLING_TYPE_F32>), dim3(1), dim3(256), 0, st,
                x, gb, exp_probs_b_opt, out_expert_ids, out_expert_weights,
                out_unique_experts, out_offsets, out_pair_tokens, out_pair_slots, out_n_unique,
                K, rb, n_experts, top_k, norm_topk_prob, route_scale);
        } else if (gate_type == INKLING_TYPE_BF16) {
            hipLaunchKernelGGL((k_inkling_moe_router_m1_fused<INKLING_TYPE_BF16>), dim3(1), dim3(256), 0, st,
                x, gb, exp_probs_b_opt, out_expert_ids, out_expert_weights,
                out_unique_experts, out_offsets, out_pair_tokens, out_pair_slots, out_n_unique,
                K, rb, n_experts, top_k, norm_topk_prob, route_scale);
        } else {
            hipLaunchKernelGGL((k_inkling_moe_router_m1_fused<INKLING_TYPE_F16>), dim3(1), dim3(256), 0, st,
                x, gb, exp_probs_b_opt, out_expert_ids, out_expert_weights,
                out_unique_experts, out_offsets, out_pair_tokens, out_pair_slots, out_n_unique,
                K, rb, n_experts, top_k, norm_topk_prob, route_scale);
        }
        return (hipGetLastError() == hipSuccess) ? 0 : -2;
    }

    if (!workspace) return -1;
    auto* logits = static_cast<float*>(workspace);
    const int rc = inkling_gemm_f32(gate_inp, gate_type, x, logits, M, n_experts, K, 0, stream);
    if (rc != 0) return rc;

    hipLaunchKernelGGL(k_inkling_moe_sigmoid_topk, dim3((M + 3) / 4), dim3(128), 0, st,
        logits, exp_probs_b_opt, out_expert_ids, out_expert_weights,
        M, n_experts, top_k, norm_topk_prob, route_scale);

    const int total = M * top_k;
    if (M > 64 && total > 512) {
        const int n_chunks = min(M, min(64, (total + 255) / 256));
        const int chunk_sz = (total + n_chunks - 1) / n_chunks;
        auto* chunk_hist   = static_cast<int32_t*>(workspace);
        hipLaunchKernelGGL(k_inkling_moe_csr_hist_chunks, dim3(n_chunks), dim3(256), 0, st,
            out_expert_ids, chunk_hist, total, chunk_sz, n_experts);
        hipLaunchKernelGGL(k_inkling_moe_csr_prefix, dim3(1), dim3(256), 0, st,
            chunk_hist, out_unique_experts, out_offsets, out_n_unique, n_chunks, n_experts);
        hipLaunchKernelGGL(k_inkling_moe_csr_scatter_chunks, dim3(n_chunks), dim3(256), 0, st,
            out_expert_ids, chunk_hist, out_pair_tokens, out_pair_slots, total, chunk_sz, n_experts, top_k);
    } else {
        hipLaunchKernelGGL(k_inkling_moe_build_csr, dim3(1), dim3(256), 0, st,
            out_expert_ids, out_unique_experts, out_offsets, out_pair_tokens, out_pair_slots, out_n_unique,
            M, n_experts, top_k);
    }

    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int inkling_moe_w13_situ(
    const void* w13_exps, int w13_type, const float* expert_scales_opt,
    const float* x, const int32_t* unique_experts, const int32_t* offsets,
    const int32_t* pair_tokens, const int32_t* pair_slots, const int32_t* n_unique,
    float* h_out, int M, int N_ff, int K, int n_experts, int top_k,
    float situ_beta, float situ_linear_beta, inkling_stream_t stream
) {
    const int bs = inkling_type_block_size(w13_type);
    if (!w13_exps || !x || !unique_experts || !offsets || !pair_tokens || !pair_slots || !n_unique || !h_out) return -1;
    if (bs <= 0 || M <= 0 || N_ff <= 0 || K <= 0 || (K % bs) != 0 || n_experts <= 0 || top_k <= 0) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);
#define DO_W13(QT) return launch_moe_w13_t<QT>(w13_exps, expert_scales_opt, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique, h_out, M, N_ff, K, n_experts, top_k, situ_beta, situ_linear_beta, st)
    INKLING_DISPATCH_ALL_TYPES(w13_type, DO_W13)
#undef DO_W13
}

int inkling_moe_w2_accum(
    const void* w2_exps, int w2_type, const float* expert_scales_opt,
    const float* h_in, const float* expert_weights,
    const int32_t* unique_experts, const int32_t* offsets,
    const int32_t* pair_tokens, const int32_t* pair_slots, const int32_t* n_unique,
    float* out, void* workspace, int M, int N_out, int N_ff, int n_experts, int top_k,
    inkling_stream_t stream
) {
    const int bs = inkling_type_block_size(w2_type);
    if (!w2_exps || !h_in || !expert_weights || !unique_experts || !offsets ||
        !pair_tokens || !pair_slots || !n_unique || !out || !workspace) return -1;
    if (bs <= 0 || M <= 0 || N_out <= 0 || N_ff <= 0 || (N_ff % bs) != 0 || n_experts <= 0 || top_k <= 0) return -1;
    auto st = reinterpret_cast<hipStream_t>(stream);
    auto* tmp = static_cast<float*>(workspace);
#define DO_W2(QT) return launch_moe_w2_t<QT>(w2_exps, expert_scales_opt, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, out, tmp, M, N_out, N_ff, n_experts, top_k, st)
    INKLING_DISPATCH_ALL_TYPES(w2_type, DO_W2)
#undef DO_W2
}

} // extern "C"
