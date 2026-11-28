#include "qwen4exp_quant.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

// ============================================================================
// Packed GGUF Quantization Block Structs (exact match to ggml-common.h)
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

// ============================================================================
// Constant Lookup Tables (verbatim from llama.cpp ggml-common.h)
// ============================================================================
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

constexpr int    LM_PERSISTENT_WGS = 160;
constexpr float  NEG_INF_SAFE      = -3.402823466e+38f;
constexpr float  MOE_NORM_CLAMP    = 6.103515625e-5f; // 2^-14, exact match to llama-graph.cpp

struct ArgmaxPair {
    float    val;
    uint32_t id;
};
static_assert(sizeof(ArgmaxPair) == 8, "ArgmaxPair must be 8 bytes");

using Float8 = float __attribute__((ext_vector_type(8)));
using Half2  = _Float16 __attribute__((ext_vector_type(2)));
using Half4  = _Float16 __attribute__((ext_vector_type(4)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ float fdot2_f16(Half2 a, Half2 b, float c) {
#if defined(__gfx1151__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(float(a[0]), float(b[0]), fmaf(float(a[1]), float(b[1]), c));
#endif
}

// Bank-conflict-free bijection on 64 Half4 slots (0..63) for Wave32 ds_read_b64
__device__ __forceinline__ int swz64(int idx4) {
    return idx4 ^ (((idx4 >> 4) & 1) << 3);
}

// ============================================================================
// Device Primitives
// ============================================================================
__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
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

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ bool better_pair(float v, uint32_t id, float bv, uint32_t bi) {
    return (v > bv) || (v == bv && id < bi);
}

__device__ __forceinline__ void get_scale_min_k4(
    int j, const uint8_t* __restrict__ q, uint8_t& d, uint8_t& m
) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

// Register-only 16-entry kvalues_iq4nl LUT using v_perm_b32 (zero LDS/mem reads!)
// Table: {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
__device__ __forceinline__ uint2 iq4nl_lookup8(uint32_t q4) {
    constexpr uint32_t T0 = 0xBFAD9881u;
    constexpr uint32_t T1 = 0xF6EADDCFu;
    constexpr uint32_t T2 = 0x26190D01u;
    constexpr uint32_t T3 = 0x71594535u;

    const uint32_t q_lo = q4;
    const uint32_t q_hi = q4 >> 4;

    const uint32_t vl0 = __builtin_amdgcn_perm(T1, T0, q_lo & 0x07070707u);
    const uint32_t vh0 = __builtin_amdgcn_perm(T3, T2, q_lo & 0x07070707u);
    const uint32_t m0  = 0x03020100u | ((q_lo & 0x08080808u) >> 1);
    const uint32_t r0  = __builtin_amdgcn_perm(vh0, vl0, m0);

    const uint32_t vl1 = __builtin_amdgcn_perm(T1, T0, q_hi & 0x07070707u);
    const uint32_t vh1 = __builtin_amdgcn_perm(T3, T2, q_hi & 0x07070707u);
    const uint32_t m1  = 0x03020100u | ((q_hi & 0x08080808u) >> 1);
    const uint32_t r1  = __builtin_amdgcn_perm(vh1, vl1, m1);

    return make_uint2(r0, r1);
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

__device__ __forceinline__ Half16 load_half16_lds(const _Float16* ptr) {
    const Half8 a = *reinterpret_cast<const Half8*>(ptr);
    const Half8 b = *reinterpret_cast<const Half8*>(ptr + 8);
    return Half16{
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    };
}

// ============================================================================
// Unified Per-Lane 8-Element Quantized Weight Loader (for 256-elem Wave32 Tile)
// ============================================================================
// Given row pointer `row_ptr`, tile index `tile = k0 / 256`, total `K`, and `lane` (0..31),
// loads 8 dequantized weights (w0[0..3] at x-offset k_off0, w1[0..3] at x-offset k_off1,
// plus optional additive offset terms m0, m1 factored cleanly into FP32):
//   contribution(t) = dot(w0, x[t][k_off0]) + m0 * sum(x[t][k_off0])
//                   + dot(w1, x[t][k_off1]) + m1 * sum(x[t][k_off1])
// Notice:
//   - All 10 quantized formats + F32/F16/BF16 share ONE uniform 256-element tile!
//   - Weight unpack happens ONCE per K-tile and is amortized over ALL M_TILE tokens!
struct LaneWeights8 {
    float4 w0;
    float4 w1;
    float  m0;
    float  m1;
    int    off0; // element offset inside [0..255], always multiple of 4
    int    off1; // element offset inside [0..255], always multiple of 4
};

template <int QTYPE>
__device__ __forceinline__ LaneWeights8 load_lane_weights_256(
    const uint8_t* __restrict__ row_ptr,
    int tile,
    int K,
    int lane
) {
    LaneWeights8 lw;
    lw.w0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    lw.w1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    lw.m0 = 0.0f;
    lw.m1 = 0.0f;

    if constexpr (QTYPE == QWEN4_TYPE_Q4_K) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row_ptr) + tile;
        const int pair = lane >> 3;      // 0..3
        const int j    = (lane & 7) * 4; // 0..28
        lw.off0 = pair * 64 + j;
        lw.off1 = lw.off0 + 32;

        // Single 128-bit header load {d, dmin, scales[0..11]} + 100%-coalesced qs load!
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
        lw.w0 = make_float4(
            d0 * float((q4 >>  0) & 0xFu),
            d0 * float((q4 >>  8) & 0xFu),
            d0 * float((q4 >> 16) & 0xFu),
            d0 * float((q4 >> 24) & 0xFu)
        );
        lw.w1 = make_float4(
            d1 * float((q4 >>  4) & 0xFu),
            d1 * float((q4 >> 12) & 0xFu),
            d1 * float((q4 >> 20) & 0xFu),
            d1 * float((q4 >> 28) & 0xFu)
        );
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_K) {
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
            d0 * float(((ql >> 24) & 0xFu) | ((((qh >> 24) >> sh0) & 1u) << 4))
        );
        lw.w1 = make_float4(
            d1 * float(((ql >>  4) & 0xFu) | ((((qh >>  0) >> sh1) & 1u) << 4)),
            d1 * float(((ql >> 12) & 0xFu) | ((((qh >>  8) >> sh1) & 1u) << 4)),
            d1 * float(((ql >> 20) & 0xFu) | ((((qh >> 16) >> sh1) & 1u) << 4)),
            d1 * float(((ql >> 28) & 0xFu) | ((((qh >> 24) >> sh1) & 1u) << 4))
        );
    } else if constexpr (QTYPE == QWEN4_TYPE_Q6_K) {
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
            d0 * float(int(((ql >> 24) & 0xFu) | ((((qh >> 24) >> sh0) & 3u) << 4)) - 32)
        );
        lw.w1 = make_float4(
            d1 * float(int(((ql >>  4) & 0xFu) | ((((qh >>  0) >> sh1) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 12) & 0xFu) | ((((qh >>  8) >> sh1) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 20) & 0xFu) | ((((qh >> 16) >> sh1) & 3u) << 4)) - 32),
            d1 * float(int(((ql >> 28) & 0xFu) | ((((qh >> 24) >> sh1) & 3u) << 4)) - 32)
        );
    } else if constexpr (QTYPE == QWEN4_TYPE_IQ4_XS) {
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
    } else if constexpr (QTYPE == QWEN4_TYPE_IQ3_S) {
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
            ((sb & 0x08u) ? -db : db) * float((g1 >> 24) & 0xFFu)
        );
        lw.w1 = make_float4(
            ((sb & 0x10u) ? -db : db) * float((g2 >>  0) & 0xFFu),
            ((sb & 0x20u) ? -db : db) * float((g2 >>  8) & 0xFFu),
            ((sb & 0x40u) ? -db : db) * float((g2 >> 16) & 0xFFu),
            ((sb & 0x80u) ? -db : db) * float((g2 >> 24) & 0xFFu)
        );
    } else if constexpr (QTYPE == QWEN4_TYPE_Q4_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 4;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 16;
        if (kb * 32 < K) {
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(row_ptr) + kb;
            const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
            const uint32_t q4 = load_u32_unaligned(blk->qs + j);
            lw.w0 = make_float4(
                d * float(int((q4 >>  0) & 0xFu) - 8),
                d * float(int((q4 >>  8) & 0xFu) - 8),
                d * float(int((q4 >> 16) & 0xFu) - 8),
                d * float(int((q4 >> 24) & 0xFu) - 8)
            );
            lw.w1 = make_float4(
                d * float(int((q4 >>  4) & 0xFu) - 8),
                d * float(int((q4 >> 12) & 0xFu) - 8),
                d * float(int((q4 >> 20) & 0xFu) - 8),
                d * float(int((q4 >> 28) & 0xFu) - 8)
            );
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_IQ4_NL) {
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
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_0) {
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
                d * float(int(((ql >> 24) & 0xFu) | (((qh >> (j + 3)) & 1u) << 4)) - 16)
            );
            lw.w1 = make_float4(
                d * float(int(((ql >>  4) & 0xFu) | (((qh >> (j + 16)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 12) & 0xFu) | (((qh >> (j + 17)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 20) & 0xFu) | (((qh >> (j + 18)) & 1u) << 4)) - 16),
                d * float(int(((ql >> 28) & 0xFu) | (((qh >> (j + 19)) & 1u) << 4)) - 16)
            );
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_1) {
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
                d * float(((ql >> 24) & 0xFu) | (((qh >> (j + 3)) & 1u) << 4))
            );
            lw.w1 = make_float4(
                d * float(((ql >>  4) & 0xFu) | (((qh >> (j + 16)) & 1u) << 4)),
                d * float(((ql >> 12) & 0xFu) | (((qh >> (j + 17)) & 1u) << 4)),
                d * float(((ql >> 20) & 0xFu) | (((qh >> (j + 18)) & 1u) << 4)),
                d * float(((ql >> 28) & 0xFu) | (((qh >> (j + 19)) & 1u) << 4))
            );
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
        const int b_loc = lane >> 2;
        const int j     = (lane & 3) * 8;
        const int kb    = tile * 8 + b_loc;
        lw.off0 = b_loc * 32 + j;
        lw.off1 = lw.off0 + 4;
        if (kb * 32 < K) {
            const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + kb;
            const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
            const uint32_t q0 = load_u32_unaligned(blk->qs + j);
            const uint32_t q1 = load_u32_unaligned(blk->qs + j + 4);
            const float4 v0 = unpack_i8x4_f32(q0);
            const float4 v1 = unpack_i8x4_f32(q1);
            lw.w0 = make_float4(d * v0.x, d * v0.y, d * v0.z, d * v0.w);
            lw.w1 = make_float4(d * v1.x, d * v1.y, d * v1.z, d * v1.w);
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_F32) {
        lw.off0 = lane * 8;
        lw.off1 = lane * 8 + 4;
        const int gk0 = tile * 256 + lw.off0;
        const float* fp = reinterpret_cast<const float*>(row_ptr);
        if (gk0 + 7 < K) {
            lw.w0 = *reinterpret_cast<const float4*>(fp + gk0);
            lw.w1 = *reinterpret_cast<const float4*>(fp + gk0 + 4);
        } else {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 8; ++i) {
                if (gk0 + i < K) tmp[i] = fp[gk0 + i];
            }
            lw.w0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            lw.w1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_F16) {
        lw.off0 = lane * 8;
        lw.off1 = lane * 8 + 4;
        const int gk0 = tile * 256 + lw.off0;
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(row_ptr);
        if (gk0 + 7 < K) {
            const uint4 raw = *reinterpret_cast<const uint4*>(hp + gk0);
            lw.w0 = make_float4(
                fp16_to_f32(uint16_t(raw.x)), fp16_to_f32(uint16_t(raw.x >> 16)),
                fp16_to_f32(uint16_t(raw.y)), fp16_to_f32(uint16_t(raw.y >> 16))
            );
            lw.w1 = make_float4(
                fp16_to_f32(uint16_t(raw.z)), fp16_to_f32(uint16_t(raw.z >> 16)),
                fp16_to_f32(uint16_t(raw.w)), fp16_to_f32(uint16_t(raw.w >> 16))
            );
        } else {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 8; ++i) {
                if (gk0 + i < K) tmp[i] = fp16_to_f32(hp[gk0 + i]);
            }
            lw.w0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            lw.w1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_BF16) {
        lw.off0 = lane * 8;
        lw.off1 = lane * 8 + 4;
        const int gk0 = tile * 256 + lw.off0;
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_ptr);
        if (gk0 + 7 < K) {
            const uint4 raw = *reinterpret_cast<const uint4*>(bp + gk0);
            lw.w0 = make_float4(
                bf16_to_f32(uint16_t(raw.x)), bf16_to_f32(uint16_t(raw.x >> 16)),
                bf16_to_f32(uint16_t(raw.y)), bf16_to_f32(uint16_t(raw.y >> 16))
            );
            lw.w1 = make_float4(
                bf16_to_f32(uint16_t(raw.z)), bf16_to_f32(uint16_t(raw.z >> 16)),
                bf16_to_f32(uint16_t(raw.w)), bf16_to_f32(uint16_t(raw.w >> 16))
            );
        } else {
            float tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < 8; ++i) {
                if (gk0 + i < K) tmp[i] = bf16_to_f32(bp[gk0 + i]);
            }
            lw.w0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            lw.w1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
    }

    return lw;
}

template <int QTYPE>
__device__ __forceinline__ float accum_lane_weights_8(
    const LaneWeights8& lw,
    const float* __restrict__ x_tile,
    float acc
) {
    const float4 x0 = *reinterpret_cast<const float4*>(x_tile + lw.off0);
    const float4 x1 = *reinterpret_cast<const float4*>(x_tile + lw.off1);
    acc = fmaf(lw.w0.x, x0.x, fmaf(lw.w0.y, x0.y, fmaf(lw.w0.z, x0.z, fmaf(lw.w0.w, x0.w, acc))));
    acc = fmaf(lw.w1.x, x1.x, fmaf(lw.w1.y, x1.y, fmaf(lw.w1.z, x1.z, fmaf(lw.w1.w, x1.w, acc))));
    if constexpr (QTYPE == QWEN4_TYPE_Q4_K || QTYPE == QWEN4_TYPE_Q5_K || QTYPE == QWEN4_TYPE_Q5_1) {
        acc = fmaf(lw.m0, sum4_f32(x0), fmaf(lw.m1, sum4_f32(x1), acc));
    }
    return acc;
}

// ============================================================================
// 1A-0. Pass 5 High-BW Coalesced Deterministic F32 / F16 / BF16 Decode GEMV
//       128-bit coalesced wave loads (float4 for F32, uint4=8x for F16/BF16),
//       ZERO Split-K, ZERO atomicAdd, ZERO hipMemsetAsync, 100% bit-exact M1==M8!
//       - N <= 192 (ssm_alpha/beta N=48, idx_k N=128): 1 row/WG, block(256)
//       - N >  192 (moe_router N=512 -> 128 WGs!):     4 rows/WG, block(128)
// ============================================================================
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_dense_vec_gemv_1row(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    int add_residual
) {
    const int row  = blockIdx.x;
    if (row >= N) return;
    const int tid  = threadIdx.x; // 0..255 = 8 waves
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float acc[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) acc[t] = 0.0f;

    if constexpr (QTYPE == QWEN4_TYPE_F32) {
        const float* wr = reinterpret_cast<const float*>(w_raw) + size_t(row) * K;
        if ((K & 3) == 0) {
            const int K4 = K >> 2;
            const float4* w4 = reinterpret_cast<const float4*>(wr);
            for (int i4 = tid; i4 < K4; i4 += 256) {
                const float4 wv = w4[i4];
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float4 xv = reinterpret_cast<const float4*>(x + size_t(t) * K)[i4];
                        acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                    }
                }
            }
        } else {
            for (int k = tid; k < K; k += 256) {
                const float wv = wr[k];
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) acc[t] = fmaf(wv, x[size_t(t) * K + k], acc[t]);
                }
            }
        }
    } else { // QWEN4_TYPE_F16 or QWEN4_TYPE_BF16
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_raw) + size_t(row) * K;
        if ((K & 7) == 0) {
            const int K8 = K >> 3;
            const uint4* w8 = reinterpret_cast<const uint4*>(wr);
            for (int i8 = tid; i8 < K8; i8 += 256) {
                const uint4 raw = w8[i8];
                float4 w0, w1;
                if constexpr (QTYPE == QWEN4_TYPE_F16) {
                    w0 = make_float4(fp16_to_f32(uint16_t(raw.x)), fp16_to_f32(uint16_t(raw.x >> 16)),
                                     fp16_to_f32(uint16_t(raw.y)), fp16_to_f32(uint16_t(raw.y >> 16)));
                    w1 = make_float4(fp16_to_f32(uint16_t(raw.z)), fp16_to_f32(uint16_t(raw.z >> 16)),
                                     fp16_to_f32(uint16_t(raw.w)), fp16_to_f32(uint16_t(raw.w >> 16)));
                } else {
                    w0 = make_float4(bf16_to_f32(uint16_t(raw.x)), bf16_to_f32(uint16_t(raw.x >> 16)),
                                     bf16_to_f32(uint16_t(raw.y)), bf16_to_f32(uint16_t(raw.y >> 16)));
                    w1 = make_float4(bf16_to_f32(uint16_t(raw.z)), bf16_to_f32(uint16_t(raw.z >> 16)),
                                     bf16_to_f32(uint16_t(raw.w)), bf16_to_f32(uint16_t(raw.w >> 16)));
                }
                const int i4 = i8 << 1;
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(t) * K);
                        const float4 x0  = x4[i4 + 0];
                        const float4 x1  = x4[i4 + 1];
                        float a = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, fmaf(w0.w, x0.w, acc[t]))));
                        acc[t]  = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, a))));
                    }
                }
            }
        } else {
            for (int k = tid; k < K; k += 256) {
                const float wv = (QTYPE == QWEN4_TYPE_F16) ? fp16_to_f32(wr[k]) : bf16_to_f32(wr[k]);
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) acc[t] = fmaf(wv, x[size_t(t) * K + k], acc[t]);
                }
            }
        }
    }

    __shared__ float s_red[M_MAX][8];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float v = wave32_sum(acc[t]);
            if (lane == 0) s_red[t][wave] = v;
        }
    }
    __syncthreads();

    if (tid < M) {
        const float val = ((s_red[tid][0] + s_red[tid][1]) + (s_red[tid][2] + s_red[tid][3]))
                        + ((s_red[tid][4] + s_red[tid][5]) + (s_red[tid][6] + s_red[tid][7]));
        const size_t off = size_t(tid) * N + row;
        if (add_residual) out[off] += val;
        else              out[off]  = val;
    }
}

template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(128)
void k_dense_vec_gemv_4row(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    int add_residual
) {
    const int tid  = threadIdx.x; // 0..127 = 4 waves = 4 rows/WG
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 4 + wave;
    if (row >= N) return;

    float acc[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) acc[t] = 0.0f;

    if constexpr (QTYPE == QWEN4_TYPE_F32) {
        const float* wr = reinterpret_cast<const float*>(w_raw) + size_t(row) * K;
        if ((K & 3) == 0) {
            const int K4 = K >> 2;
            const float4* w4 = reinterpret_cast<const float4*>(wr);
            for (int i4 = lane; i4 < K4; i4 += 32) {
                const float4 wv = w4[i4];
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float4 xv = reinterpret_cast<const float4*>(x + size_t(t) * K)[i4];
                        acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                    }
                }
            }
        } else {
            for (int k = lane; k < K; k += 32) {
                const float wv = wr[k];
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) acc[t] = fmaf(wv, x[size_t(t) * K + k], acc[t]);
                }
            }
        }
    } else { // QWEN4_TYPE_F16 or QWEN4_TYPE_BF16
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_raw) + size_t(row) * K;
        if ((K & 7) == 0) {
            const int K8 = K >> 3;
            const uint4* w8 = reinterpret_cast<const uint4*>(wr);
            for (int i8 = lane; i8 < K8; i8 += 32) {
                const uint4 raw = w8[i8];
                float4 w0, w1;
                if constexpr (QTYPE == QWEN4_TYPE_F16) {
                    w0 = make_float4(fp16_to_f32(uint16_t(raw.x)), fp16_to_f32(uint16_t(raw.x >> 16)),
                                     fp16_to_f32(uint16_t(raw.y)), fp16_to_f32(uint16_t(raw.y >> 16)));
                    w1 = make_float4(fp16_to_f32(uint16_t(raw.z)), fp16_to_f32(uint16_t(raw.z >> 16)),
                                     fp16_to_f32(uint16_t(raw.w)), fp16_to_f32(uint16_t(raw.w >> 16)));
                } else {
                    w0 = make_float4(bf16_to_f32(uint16_t(raw.x)), bf16_to_f32(uint16_t(raw.x >> 16)),
                                     bf16_to_f32(uint16_t(raw.y)), bf16_to_f32(uint16_t(raw.y >> 16)));
                    w1 = make_float4(bf16_to_f32(uint16_t(raw.z)), bf16_to_f32(uint16_t(raw.z >> 16)),
                                     bf16_to_f32(uint16_t(raw.w)), bf16_to_f32(uint16_t(raw.w >> 16)));
                }
                const int i4 = i8 << 1;
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(t) * K);
                        const float4 x0  = x4[i4 + 0];
                        const float4 x1  = x4[i4 + 1];
                        float a = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, fmaf(w0.w, x0.w, acc[t]))));
                        acc[t]  = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, a))));
                    }
                }
            }
        } else {
            for (int k = lane; k < K; k += 32) {
                const float wv = (QTYPE == QWEN4_TYPE_F16) ? fp16_to_f32(wr[k]) : bf16_to_f32(wr[k]);
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) acc[t] = fmaf(wv, x[size_t(t) * K + k], acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float val = wave32_sum(acc[t]);
            if (lane == 0) {
                const size_t off = size_t(t) * N + row;
                if (add_residual) out[off] += val;
                else              out[off]  = val;
            }
        }
    }
}

// ============================================================================
// 1A. High-BW Coalesced Deterministic Decode GEMV (0 Split-K, 0 atomicAdd!)
//     - M == 1: ZERO LDS, ZERO __syncthreads()! RPW=1 (small N) / RPW=2 (large N)
//     - M = 2..8: Swizzled Half4 LDS (zero bank conflicts) + v_dot2_f32_f16!
// ============================================================================
template <int QTYPE, int RPW>
__global__ __launch_bounds__(256)
void k_decode_gemv_m1(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wave) * RPW;
    if (row0 >= N) return;
    const bool has1 = (RPW == 2) && (row0 + 1 < N);

    const uint8_t* ptr0 = w_raw + size_t(row0) * row_stride_bytes;
    const uint8_t* ptr1 = has1 ? (ptr0 + row_stride_bytes) : ptr0;
    const int n_tiles = (K + 255) >> 8;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const LaneWeights8 lw0 = load_lane_weights_256<QTYPE>(ptr0, tile, K, lane);
        const LaneWeights8 lw1 = has1 ? load_lane_weights_256<QTYPE>(ptr1, tile, K, lane) : lw0;
        const int gk0 = tile * 256 + lw0.off0;
        const int gk1 = tile * 256 + lw0.off1;
        float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gk0 + 3 < K) {
            x0 = *reinterpret_cast<const float4*>(x + gk0);
        } else {
            if (gk0 + 0 < K) x0.x = x[gk0 + 0];
            if (gk0 + 1 < K) x0.y = x[gk0 + 1];
            if (gk0 + 2 < K) x0.z = x[gk0 + 2];
        }
        if (gk1 + 3 < K) {
            x1 = *reinterpret_cast<const float4*>(x + gk1);
        } else {
            if (gk1 + 0 < K) x1.x = x[gk1 + 0];
            if (gk1 + 1 < K) x1.y = x[gk1 + 1];
            if (gk1 + 2 < K) x1.z = x[gk1 + 2];
        }
        sum0 = fmaf(lw0.w0.x, x0.x, fmaf(lw0.w0.y, x0.y, fmaf(lw0.w0.z, x0.z, fmaf(lw0.w0.w, x0.w, sum0))));
        sum0 = fmaf(lw0.w1.x, x1.x, fmaf(lw0.w1.y, x1.y, fmaf(lw0.w1.z, x1.z, fmaf(lw0.w1.w, x1.w, sum0))));
        if constexpr (RPW == 2) {
            sum1 = fmaf(lw1.w0.x, x0.x, fmaf(lw1.w0.y, x0.y, fmaf(lw1.w0.z, x0.z, fmaf(lw1.w0.w, x0.w, sum1))));
            sum1 = fmaf(lw1.w1.x, x1.x, fmaf(lw1.w1.y, x1.y, fmaf(lw1.w1.z, x1.z, fmaf(lw1.w1.w, x1.w, sum1))));
        }
        if constexpr (QTYPE == QWEN4_TYPE_Q4_K || QTYPE == QWEN4_TYPE_Q5_K || QTYPE == QWEN4_TYPE_Q5_1) {
            const float sx0 = sum4_f32(x0);
            const float sx1 = sum4_f32(x1);
            sum0 = fmaf(lw0.m0, sx0, fmaf(lw0.m1, sx1, sum0));
            if constexpr (RPW == 2) sum1 = fmaf(lw1.m0, sx0, fmaf(lw1.m1, sx1, sum1));
        }
    }

    const float v0 = wave32_sum(sum0);
    const float v1 = (RPW == 2) ? wave32_sum(sum1) : 0.0f;
    if (lane == 0) {
        if (add_residual) out[row0] += v0;
        else              out[row0]  = v0;
        if constexpr (RPW == 2) {
            if (has1) {
                if (add_residual) out[row0 + 1] += v1;
                else              out[row0 + 1]  = v1;
            }
        }
    }
}

template <int QTYPE, int M_MAX, int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void k_decode_gemv_quant(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 8 + wave) * ROWS_PER_WAVE;

    if constexpr (QTYPE == QWEN4_TYPE_F32) {
        // Exact FP32 path for F32 weights
        __shared__ alignas(16) float s_x[M_MAX][256];
        float sum[ROWS_PER_WAVE][M_MAX];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r)
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) sum[r][t] = 0.0f;

        const int n_tiles = (K + 255) >> 8;

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int k_base = tile * 256;
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                const int gk = k_base + tid;
                s_x[t][tid] = (t < M && gk < K) ? x[size_t(t) * K + gk] : 0.0f;
            }
            LaneWeights8 lw[ROWS_PER_WAVE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                const int gr = row0 + r;
                if (gr < N) lw[r] = load_lane_weights_256<QTYPE>(w_raw + size_t(gr) * row_stride_bytes, tile, K, lane);
                else { lw[r].w0 = make_float4(0,0,0,0); lw[r].w1 = make_float4(0,0,0,0); lw[r].m0 = 0; lw[r].m1 = 0; lw[r].off0 = 0; lw[r].off1 = 0; }
            }
            __syncthreads();
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t)
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r)
                    sum[r][t] = accum_lane_weights_8<QTYPE>(lw[r], s_x[t], sum[r][t]);
            __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int gr = row0 + r;
            if (gr < N) {
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float val = wave32_sum(sum[r][t]);
                        if (lane == 0) {
                            const size_t off = size_t(t) * N + gr;
                            if (add_residual) out[off] += val;
                            else              out[off]  = val;
                        }
                    }
                }
            }
        }
    } else {
        // High-BW packed Half4 swizzled LDS + v_dot2_f32_f16 (zero bank conflicts, 4 ops/tok!)
        __shared__ alignas(8) Half4 s_xh[M_MAX][64];

        float sum[ROWS_PER_WAVE][M_MAX];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r)
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) sum[r][t] = 0.0f;

        const int n_tiles = (K + 255) >> 8;

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int k_base = tile * 256;
            // 256 threads load M_MAX x 64 Half4s (each thread loads 1 Half4 every 4 tokens -> super coalesced!)
            for (int idx = tid; idx < M_MAX * 64; idx += 256) {
                const int t    = idx >> 6;
                const int idx4 = idx & 63;
                const int gk   = k_base + idx4 * 4;
                Half4 hv = {0, 0, 0, 0};
                if (t < M && gk < K) {
                    const float* xp = x + size_t(t) * K + gk;
                    if (gk + 3 < K) {
                        const float4 v = *reinterpret_cast<const float4*>(xp);
                        hv = {static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
                              static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
                    } else {
                        for (int i = 0; i < 4; ++i) {
                            if (gk + i < K) hv[i] = static_cast<_Float16>(xp[i]);
                        }
                    }
                }
                s_xh[t][swz64(idx4)] = hv;
            }

            // Overlap global weight loads + FP16 packing with barrier!
            Half2 w00[ROWS_PER_WAVE], w01[ROWS_PER_WAVE], w10[ROWS_PER_WAVE], w11[ROWS_PER_WAVE];
            int sw0 = 0, sw1 = 0;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                const int gr = row0 + r;
                if (gr < N) {
                    const LaneWeights8 lw = load_lane_weights_256<QTYPE>(w_raw + size_t(gr) * row_stride_bytes, tile, K, lane);
                    sw0 = swz64(lw.off0 >> 2);
                    sw1 = swz64(lw.off1 >> 2);
                    w00[r] = {static_cast<_Float16>(lw.w0.x + lw.m0), static_cast<_Float16>(lw.w0.y + lw.m0)};
                    w01[r] = {static_cast<_Float16>(lw.w0.z + lw.m0), static_cast<_Float16>(lw.w0.w + lw.m0)};
                    w10[r] = {static_cast<_Float16>(lw.w1.x + lw.m1), static_cast<_Float16>(lw.w1.y + lw.m1)};
                    w11[r] = {static_cast<_Float16>(lw.w1.z + lw.m1), static_cast<_Float16>(lw.w1.w + lw.m1)};
                } else {
                    w00[r] = {0, 0}; w01[r] = {0, 0}; w10[r] = {0, 0}; w11[r] = {0, 0};
                }
            }
            __syncthreads();

            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                const Half4 x0 = s_xh[t][sw0];
                const Half4 x1 = s_xh[t][sw1];
                const Half2 x00 = {x0[0], x0[1]};
                const Half2 x01 = {x0[2], x0[3]};
                const Half2 x10 = {x1[0], x1[1]};
                const Half2 x11 = {x1[2], x1[3]};
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                    float a = sum[r][t];
                    a = fdot2_f16(w00[r], x00, a);
                    a = fdot2_f16(w01[r], x01, a);
                    a = fdot2_f16(w10[r], x10, a);
                    a = fdot2_f16(w11[r], x11, a);
                    sum[r][t] = a;
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int gr = row0 + r;
            if (gr < N) {
                #pragma unroll
                for (int t = 0; t < M_MAX; ++t) {
                    if (t < M) {
                        const float val = wave32_sum(sum[r][t]);
                        if (lane == 0) {
                            const size_t off = size_t(t) * N + gr;
                            if (add_residual) out[off] += val;
                            else              out[off]  = val;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 1B. Vectorized Sub-Block 32-Element Dequantizer to FP16 LDS (Prefill WMMA ONLY!)
// ============================================================================
__device__ __forceinline__ Half2 fma_h2_q(Half2 a, Half2 b, Half2 c) {
    return a * b + c;
}

__device__ __forceinline__ void unpack4_q_to_h4_quant(
    uint32_t qw, Half2 d_h, Half2 m_h, Half2& out01, Half2& out23
) {
    constexpr uint32_t FP16_1024_PACKED = 0x64006400u;
    const Half2 neg_1024 = Half2{ static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f) };
    const uint32_t p01 = __builtin_amdgcn_perm(FP16_1024_PACKED, qw, 0x05010500u);
    const uint32_t p23 = __builtin_amdgcn_perm(FP16_1024_PACKED, qw, 0x05030502u);
    Half2 h01, h23;
    __builtin_memcpy(&h01, &p01, 4);
    __builtin_memcpy(&h23, &p23, 4);
    out01 = fma_h2_q(h01 + neg_1024, d_h, m_h);
    out23 = fma_h2_q(h23 + neg_1024, d_h, m_h);
}

__device__ __forceinline__ void unpack4_i8_to_h4_quant(
    uint32_t qw, Half2 d_h, Half2& out01, Half2& out23
) {
    constexpr uint32_t FP16_1024_PACKED = 0x64006400u;
    const Half2 neg_1152 = Half2{ static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f) };
    const uint32_t uw = qw ^ 0x80808080u;
    const uint32_t p01 = __builtin_amdgcn_perm(FP16_1024_PACKED, uw, 0x05010500u);
    const uint32_t p23 = __builtin_amdgcn_perm(FP16_1024_PACKED, uw, 0x05030502u);
    Half2 h01, h23;
    __builtin_memcpy(&h01, &p01, 4);
    __builtin_memcpy(&h23, &p23, 4);
    out01 = (h01 + neg_1152) * d_h;
    out23 = (h23 + neg_1152) * d_h;
}

// Two threads per row (`half_t = 0` or `1`) each write 16 elements of [k0..k0+31]
// into `dst[0..31]` (`k0` is a multiple of 32).
template <int QTYPE>
__device__ __forceinline__ void dequant_16_to_f16(
    const uint8_t* __restrict__ row_ptr,
    int k0,
    int K,
    int half_t, // 0 -> elems 0..15, 1 -> elems 16..31
    _Float16* __restrict__ dst
) {
    if (k0 >= K) {
        const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 0) = z;
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 8) = z;
        return;
    }

    if constexpr (QTYPE == QWEN4_TYPE_Q4_K) {
        const int sb = k0 >> 8;
        const int ib = (k0 >> 5) & 7; // 0..7
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row_ptr) + sb;
        const int pair = ib >> 1;
        const int hi   = ib & 1;
        uint8_t sc, min_q;
        get_scale_min_k4(ib, blk->scales, sc, min_q);
        const _Float16 d = static_cast<_Float16>(fp16_to_f32(blk->d) * float(sc));
        const _Float16 m = static_cast<_Float16>(-(fp16_to_f32(blk->dmin) * float(min_q)));
        const Half2 d_h = { d, d };
        const Half2 m_h = { m, m };
        uint32_t q[4];
        __builtin_memcpy(q, blk->qs + pair * 32 + half_t * 16, 16);
        uint32_t q0, q1, q2, q3;
        if (hi) {
            q0 = (q[0] >> 4) & 0x0F0F0F0Fu; q1 = (q[1] >> 4) & 0x0F0F0F0Fu;
            q2 = (q[2] >> 4) & 0x0F0F0F0Fu; q3 = (q[3] >> 4) & 0x0F0F0F0Fu;
        } else {
            q0 = q[0] & 0x0F0F0F0Fu; q1 = q[1] & 0x0F0F0F0Fu;
            q2 = q[2] & 0x0F0F0F0Fu; q3 = q[3] & 0x0F0F0F0Fu;
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_quant(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_quant(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_quant(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_quant(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_K) {
        const int sb = k0 >> 8;
        const int ib = (k0 >> 5) & 7;
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row_ptr) + sb;
        const int pair = ib >> 1;
        const int hi   = ib & 1;
        uint8_t sc, min_q;
        get_scale_min_k4(ib, blk->scales, sc, min_q);
        const _Float16 d = static_cast<_Float16>(fp16_to_f32(blk->d) * float(sc));
        const _Float16 m = static_cast<_Float16>(-(fp16_to_f32(blk->dmin) * float(min_q)));
        const Half2 d_h = { d, d };
        const Half2 m_h = { m, m };
        uint32_t q[4], hp[4];
        __builtin_memcpy(q,  blk->qs + pair * 32 + half_t * 16, 16);
        __builtin_memcpy(hp, blk->qh + half_t * 16, 16);
        const int bit_sh = pair * 2 + hi;
        uint32_t q0, q1, q2, q3;
        if (hi) {
            q0 = ((q[0] >> 4) & 0x0F0F0F0Fu) | (((hp[0] >> bit_sh) & 0x01010101u) << 4);
            q1 = ((q[1] >> 4) & 0x0F0F0F0Fu) | (((hp[1] >> bit_sh) & 0x01010101u) << 4);
            q2 = ((q[2] >> 4) & 0x0F0F0F0Fu) | (((hp[2] >> bit_sh) & 0x01010101u) << 4);
            q3 = ((q[3] >> 4) & 0x0F0F0F0Fu) | (((hp[3] >> bit_sh) & 0x01010101u) << 4);
        } else {
            q0 = (q[0] & 0x0F0F0F0Fu) | (((hp[0] >> bit_sh) & 0x01010101u) << 4);
            q1 = (q[1] & 0x0F0F0F0Fu) | (((hp[1] >> bit_sh) & 0x01010101u) << 4);
            q2 = (q[2] & 0x0F0F0F0Fu) | (((hp[2] >> bit_sh) & 0x01010101u) << 4);
            q3 = (q[3] & 0x0F0F0F0Fu) | (((hp[3] >> bit_sh) & 0x01010101u) << 4);
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_quant(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_quant(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_quant(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_quant(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (QTYPE == QWEN4_TYPE_Q6_K) {
        const int sb = k0 >> 8;
        const int ib = (k0 >> 5) & 7;
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row_ptr) + sb;
        const int half   = ib >> 2;
        const int sub    = ib & 3;
        const int qset   = sub & 1;
        const int hi_nib = sub >> 1;
        const int qh_sh  = sub * 2;
        const float d    = fp16_to_f32(load_u16_unaligned(&blk->d));
        const float sc   = d * float(blk->scales[half * 8 + half_t + sub * 2]);
        const _Float16 sch = static_cast<_Float16>(sc);
        const _Float16 mh  = static_cast<_Float16>(-32.0f * sc);
        const Half2 d_h = { sch, sch };
        const Half2 m_h = { mh, mh };
        uint32_t ql[4], qh[4];
        __builtin_memcpy(ql, blk->ql + half * 64 + qset * 32 + half_t * 16, 16);
        __builtin_memcpy(qh, blk->qh + half * 32 + half_t * 16, 16);
        uint32_t q0, q1, q2, q3;
        if (hi_nib) {
            q0 = ((ql[0] >> 4) & 0x0F0F0F0Fu) | (((qh[0] >> qh_sh) & 0x03030303u) << 4);
            q1 = ((ql[1] >> 4) & 0x0F0F0F0Fu) | (((qh[1] >> qh_sh) & 0x03030303u) << 4);
            q2 = ((ql[2] >> 4) & 0x0F0F0F0Fu) | (((qh[2] >> qh_sh) & 0x03030303u) << 4);
            q3 = ((ql[3] >> 4) & 0x0F0F0F0Fu) | (((qh[3] >> qh_sh) & 0x03030303u) << 4);
        } else {
            q0 = (ql[0] & 0x0F0F0F0Fu) | (((qh[0] >> qh_sh) & 0x03030303u) << 4);
            q1 = (ql[1] & 0x0F0F0F0Fu) | (((qh[1] >> qh_sh) & 0x03030303u) << 4);
            q2 = (ql[2] & 0x0F0F0F0Fu) | (((qh[2] >> qh_sh) & 0x03030303u) << 4);
            q3 = (ql[3] & 0x0F0F0F0Fu) | (((qh[3] >> qh_sh) & 0x03030303u) << 4);
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_quant(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_quant(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_quant(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_quant(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (QTYPE == QWEN4_TYPE_IQ4_XS) {
        const int sb = k0 >> 8;
        const int ib = (k0 >> 5) & 7;
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_ptr) + sb;
        const uint16_t sh = load_u16_unaligned(&blk->scales_h);
        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                     | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = fp16_to_f32(load_u16_unaligned(&blk->d)) * float(ls - 32);
        const uint8_t* qp = blk->qs + ib * 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q4 = load_u32_unaligned(qp + j * 4);
            const uint2 lut = iq4nl_lookup8(q4);
            const float4 v = unpack_i8x4_f32(half_t ? lut.y : lut.x);
            dst[half_t * 16 + j * 4 + 0] = static_cast<_Float16>(dl * v.x);
            dst[half_t * 16 + j * 4 + 1] = static_cast<_Float16>(dl * v.y);
            dst[half_t * 16 + j * 4 + 2] = static_cast<_Float16>(dl * v.z);
            dst[half_t * 16 + j * 4 + 3] = static_cast<_Float16>(dl * v.w);
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_IQ3_S) {
        const int sb = k0 >> 8;
        const int ib = (k0 >> 5) & 7;
        const block_iq3_s* blk = reinterpret_cast<const block_iq3_s*>(row_ptr) + sb;
        const uint8_t sc_b = blk->scales[ib >> 1];
        const int sc_nib = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0F);
        const float db = fp16_to_f32(load_u16_unaligned(&blk->d)) * float(1 + 2 * sc_nib);
        const uint32_t qh_b = blk->qh[ib];
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = half_t * 2 + ll;
            const uint16_t qs2 = load_u16_unaligned(blk->qs + ib * 8 + l * 2);
            const uint32_t g1 = c_iq3s_grid[(qs2 & 0xFFu) | ((qh_b << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = c_iq3s_grid[(qs2 >> 8)    | ((qh_b << (7 - 2 * l)) & 256u)];
            const uint8_t sgn = blk->signs[ib * 4 + l];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = ((sgn & (1u << j))       ? -db : db) * float((g1 >> (8 * j)) & 0xFFu);
                const float v2 = ((sgn & (1u << (j + 4))) ? -db : db) * float((g2 >> (8 * j)) & 0xFFu);
                dst[l * 8 + j + 0] = static_cast<_Float16>(v1);
                dst[l * 8 + j + 4] = static_cast<_Float16>(v2);
            }
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q4_0) {
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(row_ptr) + (k0 >> 5);
        const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
        const _Float16 dh = static_cast<_Float16>(d);
        const _Float16 mh = static_cast<_Float16>(-8.0f * d);
        const Half2 d_h = { dh, dh };
        const Half2 m_h = { mh, mh };
        uint32_t q[4];
        __builtin_memcpy(q, blk->qs, 16);
        uint32_t q0, q1, q2, q3;
        if (half_t) {
            q0 = (q[0] >> 4) & 0x0F0F0F0Fu; q1 = (q[1] >> 4) & 0x0F0F0F0Fu;
            q2 = (q[2] >> 4) & 0x0F0F0F0Fu; q3 = (q[3] >> 4) & 0x0F0F0F0Fu;
        } else {
            q0 = q[0] & 0x0F0F0F0Fu; q1 = q[1] & 0x0F0F0F0Fu;
            q2 = q[2] & 0x0F0F0F0Fu; q3 = q[3] & 0x0F0F0F0Fu;
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_quant(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_quant(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_quant(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_quant(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (QTYPE == QWEN4_TYPE_IQ4_NL) {
        const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(row_ptr) + (k0 >> 5);
        const float d = fp16_to_f32(load_u16_unaligned(&blk->d));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q4 = load_u32_unaligned(blk->qs + j * 4);
            const uint2 lut = iq4nl_lookup8(q4);
            const float4 v = unpack_i8x4_f32(half_t ? lut.y : lut.x);
            dst[half_t * 16 + j * 4 + 0] = static_cast<_Float16>(d * v.x);
            dst[half_t * 16 + j * 4 + 1] = static_cast<_Float16>(d * v.y);
            dst[half_t * 16 + j * 4 + 2] = static_cast<_Float16>(d * v.z);
            dst[half_t * 16 + j * 4 + 3] = static_cast<_Float16>(d * v.w);
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_0 || QTYPE == QWEN4_TYPE_Q5_1) {
        float d, m;
        uint32_t q[4];
        uint32_t qh_all;
        if constexpr (QTYPE == QWEN4_TYPE_Q5_0) {
            const block_q5_0* blk = reinterpret_cast<const block_q5_0*>(row_ptr) + (k0 >> 5);
            d = fp16_to_f32(load_u16_unaligned(&blk->d));
            m = -16.0f * d;
            __builtin_memcpy(q, blk->qs, 16);
            qh_all = load_u32_unaligned(blk->qh) >> (half_t * 16);
        } else {
            const block_q5_1* blk = reinterpret_cast<const block_q5_1*>(row_ptr) + (k0 >> 5);
            d = fp16_to_f32(blk->d);
            m = fp16_to_f32(blk->m);
            __builtin_memcpy(q, blk->qs, 16);
            qh_all = load_u32_unaligned(blk->qh) >> (half_t * 16);
        }
        const _Float16 dh = static_cast<_Float16>(d);
        const _Float16 mh = static_cast<_Float16>(m);
        const Half2 d_h = { dh, dh };
        const Half2 m_h = { mh, mh };
        auto expand_hb = [](uint32_t hb4) -> uint32_t {
            return ((hb4 & 1u) << 4) | ((hb4 & 2u) << 11) | ((hb4 & 4u) << 18) | ((hb4 & 8u) << 25);
        };
        const uint32_t hb0 = expand_hb((qh_all >>  0) & 0xFu);
        const uint32_t hb1 = expand_hb((qh_all >>  4) & 0xFu);
        const uint32_t hb2 = expand_hb((qh_all >>  8) & 0xFu);
        const uint32_t hb3 = expand_hb((qh_all >> 12) & 0xFu);
        uint32_t q0, q1, q2, q3;
        if (half_t) {
            q0 = ((q[0] >> 4) & 0x0F0F0F0Fu) | hb0; q1 = ((q[1] >> 4) & 0x0F0F0F0Fu) | hb1;
            q2 = ((q[2] >> 4) & 0x0F0F0F0Fu) | hb2; q3 = ((q[3] >> 4) & 0x0F0F0F0Fu) | hb3;
        } else {
            q0 = (q[0] & 0x0F0F0F0Fu) | hb0; q1 = (q[1] & 0x0F0F0F0Fu) | hb1;
            q2 = (q[2] & 0x0F0F0F0Fu) | hb2; q3 = (q[3] & 0x0F0F0F0Fu) | hb3;
        }
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_q_to_h4_quant(q0, d_h, m_h, h0, h1);
        unpack4_q_to_h4_quant(q1, d_h, m_h, h2, h3);
        unpack4_q_to_h4_quant(q2, d_h, m_h, h4, h5);
        unpack4_q_to_h4_quant(q3, d_h, m_h, h6, h7);
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + (k0 >> 5);
        const _Float16 dh = static_cast<_Float16>(fp16_to_f32(load_u16_unaligned(&blk->d)));
        const Half2 d_h = { dh, dh };
        uint4 rq;
        __builtin_memcpy(&rq, blk->qs + half_t * 16, 16);
        Half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack4_i8_to_h4_quant(rq.x, d_h, h0, h1);
        unpack4_i8_to_h4_quant(rq.y, d_h, h2, h3);
        unpack4_i8_to_h4_quant(rq.z, d_h, h4, h5);
        unpack4_i8_to_h4_quant(rq.w, d_h, h6, h7);
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 0) = Half8{ h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1] };
        *reinterpret_cast<Half8*>(dst + half_t * 16 + 8) = Half8{ h4[0], h4[1], h5[0], h5[1], h6[0], h6[1], h7[0], h7[1] };
    } else if constexpr (QTYPE == QWEN4_TYPE_F16) {
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(row_ptr);
        const int base = half_t * 16;
        if (k0 + base + 15 < K) {
            *reinterpret_cast<Half8*>(dst + base + 0) = *reinterpret_cast<const Half8*>(hp + k0 + base + 0);
            *reinterpret_cast<Half8*>(dst + base + 8) = *reinterpret_cast<const Half8*>(hp + k0 + base + 8);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int gk = k0 + base + i;
                dst[base + i] = (gk < K) ? static_cast<_Float16>(fp16_to_f32(hp[gk])) : static_cast<_Float16>(0.0f);
            }
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_BF16) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_ptr);
        const int base = half_t * 16;
        if (k0 + base + 15 < K) {
            const uint4 r0 = *reinterpret_cast<const uint4*>(bp + k0 + base + 0);
            const uint4 r1 = *reinterpret_cast<const uint4*>(bp + k0 + base + 8);
            *reinterpret_cast<Half8*>(dst + base + 0) = Half8{
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.x))), static_cast<_Float16>(bf16_to_f32(uint16_t(r0.x >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.y))), static_cast<_Float16>(bf16_to_f32(uint16_t(r0.y >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.z))), static_cast<_Float16>(bf16_to_f32(uint16_t(r0.z >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r0.w))), static_cast<_Float16>(bf16_to_f32(uint16_t(r0.w >> 16)))
            };
            *reinterpret_cast<Half8*>(dst + base + 8) = Half8{
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.x))), static_cast<_Float16>(bf16_to_f32(uint16_t(r1.x >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.y))), static_cast<_Float16>(bf16_to_f32(uint16_t(r1.y >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.z))), static_cast<_Float16>(bf16_to_f32(uint16_t(r1.z >> 16))),
                static_cast<_Float16>(bf16_to_f32(uint16_t(r1.w))), static_cast<_Float16>(bf16_to_f32(uint16_t(r1.w >> 16)))
            };
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int gk = k0 + base + i;
                dst[base + i] = (gk < K) ? static_cast<_Float16>(bf16_to_f32(bp[gk])) : static_cast<_Float16>(0.0f);
            }
        }
    } else if constexpr (QTYPE == QWEN4_TYPE_F32) {
        const float* fp = reinterpret_cast<const float*>(row_ptr);
        const int base = half_t * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int gk = k0 + base + i;
            dst[base + i] = (gk < K) ? static_cast<_Float16>(fp[gk]) : static_cast<_Float16>(0.0f);
        }
    }
}

// ============================================================================
// 1C. Prefill Tiled FP16 WMMA GEMM (BM=64, BN=64, BK=64, 4 waves, 2D MALL Swizzle!)
// ============================================================================
template <int QTYPE>
__global__ __launch_bounds__(128, 3)
void k_prefill_wmma_quant(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride_bytes,
    int add_residual
) {
    // 2D MALL swizzle (groups 4 M-tiles together so W stays hot in 32 MiB MALL!)
    const int tiles_m = static_cast<int>(gridDim.x);
    const int tiles_n = static_cast<int>(gridDim.y);
    constexpr int SWZ_G = 4;
    const int flat     = static_cast<int>(blockIdx.y) * tiles_m + static_cast<int>(blockIdx.x);
    const int group_id = flat / (SWZ_G * tiles_n);
    const int first_m  = group_id * SWZ_G;
    const int gm_size  = min(SWZ_G, tiles_m - first_m);
    const int in_group = flat - first_m * tiles_n;
    const int m_base   = (first_m + (in_group % gm_size)) * 64;
    const int n_base   = (in_group / gm_size) * 64;

    const int tid     = threadIdx.x; // 0..127
    const int wave    = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wave_m  = wave >> 1;   // 0..1 -> 32 M rows/wave
    const int wave_n  = wave & 1;    // 0..1 -> 32 N rows/wave

    // 18,432 B total LDS (18.0 KiB -> 3 WGs/CU = 12 waves/CU!), bank-conflict-free stride 72
    __shared__ alignas(16) _Float16 s_a[64][72];
    __shared__ alignas(16) _Float16 s_w[64][72];

    Float8 a00 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 a01 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 a10 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 a11 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int w_row_idx = tid >> 1; // 0..63
    const int w_half    = tid & 1;  // 0..1 (16 elems per sub32)
    const int gn_load   = n_base + w_row_idx;
    const uint8_t* w_rp = (gn_load < N) ? (w_raw + size_t(gn_load) * row_stride_bytes) : nullptr;

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
        // 1. Load A tile (64 x 64): 128 threads x 8 float4 = 32 elems/thread
        #pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            const int idx = it * 128 + tid;
            const int r   = idx >> 4;       // 0..63
            const int c4  = (idx & 15) * 4; // 0..60
            const int gm  = m_base + r;
            const int gk  = k0 + c4;
            _Float16* adst = &s_a[r][c4];
            if (gm < M && gk + 3 < K) {
                const float4 v = *reinterpret_cast<const float4*>(x + size_t(gm) * K + gk);
                adst[0] = static_cast<_Float16>(v.x);
                adst[1] = static_cast<_Float16>(v.y);
                adst[2] = static_cast<_Float16>(v.z);
                adst[3] = static_cast<_Float16>(v.w);
            } else if (gm < M && gk < K) {
                const float* xp = x + size_t(gm) * K + gk;
                #pragma unroll
                for (int i = 0; i < 4; ++i) adst[i] = (gk + i < K) ? static_cast<_Float16>(xp[i]) : static_cast<_Float16>(0.0f);
            } else {
                adst[0] = 0; adst[1] = 0; adst[2] = 0; adst[3] = 0;
            }
        }

        // 2. Dequantize W tile (64 x 64 = two 32-elem sub-blocks per row) into FP16 LDS
        if (w_rp != nullptr) {
            dequant_16_to_f16<QTYPE>(w_rp, k0,      K, w_half, &s_w[w_row_idx][0]);
            dequant_16_to_f16<QTYPE>(w_rp, k0 + 32, K, w_half, &s_w[w_row_idx][32]);
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            *reinterpret_cast<Half8*>(&s_w[w_row_idx][w_half * 16 +  0]) = z;
            *reinterpret_cast<Half8*>(&s_w[w_row_idx][w_half * 16 +  8]) = z;
            *reinterpret_cast<Half8*>(&s_w[w_row_idx][w_half * 16 + 32]) = z;
            *reinterpret_cast<Half8*>(&s_w[w_row_idx][w_half * 16 + 40]) = z;
        }
        __syncthreads();

        // 3. 4 K-steps of 16x16x16 FP16 WMMA with FP32 accumulation
        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 16;
            const Half16 fa0 = load_half16_lds(&s_a[wave_m * 32 +  0 + lane16][k_off]);
            const Half16 fa1 = load_half16_lds(&s_a[wave_m * 32 + 16 + lane16][k_off]);
            const Half16 fb0 = load_half16_lds(&s_w[wave_n * 32 +  0 + lane16][k_off]);
            const Half16 fb1 = load_half16_lds(&s_w[wave_n * 32 + 16 + lane16][k_off]);

            a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb0, a00);
            a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb1, a01);
            a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb0, a10);
            a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb1, a11);
        }
        __syncthreads();
    }

    // 4. Write FP32 output
    const int gn0 = n_base + wave_n * 32 + lane16;
    const int gn1 = gn0 + 16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int gm0 = m_base + wave_m * 32 + 2 * j + lane_hi;
        const int gm1 = gm0 + 16;
        if (gm0 < M) {
            if (gn0 < N) {
                const size_t off = size_t(gm0) * N + gn0;
                if (add_residual) out[off] += a00[j]; else out[off] = a00[j];
            }
            if (gn1 < N) {
                const size_t off = size_t(gm0) * N + gn1;
                if (add_residual) out[off] += a01[j]; else out[off] = a01[j];
            }
        }
        if (gm1 < M) {
            if (gn0 < N) {
                const size_t off = size_t(gm1) * N + gn0;
                if (add_residual) out[off] += a10[j]; else out[off] = a10[j];
            }
            if (gn1 < N) {
                const size_t off = size_t(gm1) * N + gn1;
                if (add_residual) out[off] += a11[j]; else out[off] = a11[j];
            }
        }
    }
}

// ============================================================================
// 1D. Exact FP32 Tiled GEMM for F32 Weights when M > 8 (router, alpha/beta, etc.)
//     BM=32, BN=32, BK=16, 128 threads (2x2 regs/thread -> 4x2 = 8 accumulators)
// ============================================================================
__global__ __launch_bounds__(256)
void k_prefill_f32_exact(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    int add_residual
) {
    // 16x16 thread grid = 256 threads; each thread computes 2x2 output block -> 32x32 tile
    const int tx = threadIdx.x & 15; // N local (0..15)
    const int ty = threadIdx.x >> 4; // M local (0..15)
    const int m_base = blockIdx.x * 32;
    const int n_base = blockIdx.y * 32;

    __shared__ float s_a[32][17];
    __shared__ float s_w[32][17];

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        // 256 threads load 32x16 = 512 elements (2 each)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + threadIdx.x;
            const int r = idx >> 4;
            const int c = idx & 15;
            const int gm = m_base + r;
            const int gn = n_base + r;
            const int gk = k0 + c;
            s_a[r][c] = (gm < M && gk < K) ? x[size_t(gm) * K + gk] : 0.0f;
            s_w[r][c] = (gn < N && gk < K) ? w[size_t(gn) * K + gk] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = s_a[ty * 2 + 0][k];
            const float a1 = s_a[ty * 2 + 1][k];
            const float b0 = s_w[tx * 2 + 0][k];
            const float b1 = s_w[tx * 2 + 1][k];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }

    const int gm0 = m_base + ty * 2;
    const int gn0 = n_base + tx * 2;
    auto write_val = [&](int gm, int gn, float v) {
        if (gm < M && gn < N) {
            const size_t off = size_t(gm) * N + gn;
            if (add_residual) out[off] += v;
            else              out[off]  = v;
        }
    };
    write_val(gm0 + 0, gn0 + 0, c00);
    write_val(gm0 + 0, gn0 + 1, c01);
    write_val(gm0 + 1, gn0 + 0, c10);
    write_val(gm0 + 1, gn0 + 1, c11);
}

// ============================================================================
// 2. LM-Head Fused Persistent Argmax (M <= 8, ZERO [M, V] Logits Write) + 2-Stage Argmax
// ============================================================================
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_lm_head_argmax_stage1_quant(
    const uint8_t* __restrict__ w_out,
    const float* __restrict__ x,
    ArgmaxPair* __restrict__ partials, // [M][gridDim.x]
    int M,
    int V,
    int K,
    size_t row_stride_bytes
) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wg   = blockIdx.x;

    __shared__ alignas(16) float s_x[M_MAX][256];
    __shared__ float    s_v[M_MAX][8];
    __shared__ uint32_t s_id[M_MAX][8];

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            s_v[t][wave]  = NEG_INF_SAFE;
            s_id[t][wave] = 0xFFFFFFFFu;
        }
    }

    const int n_tiles     = (K + 255) >> 8;
    const int stride_rows = gridDim.x * 8;
    for (int row_base = wg * 8; row_base < V; row_base += stride_rows) {
        const int row = row_base + wave;
        const bool has = (row < V);

        float sum[M_MAX];
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int k_base = tile * 256;
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                const int gk = k_base + tid;
                s_x[t][tid] = (t < M && gk < K) ? x[size_t(t) * K + gk] : 0.0f;
            }
            LaneWeights8 lw;
            if (has) {
                lw = load_lane_weights_256<QTYPE>(w_out + size_t(row) * row_stride_bytes, tile, K, lane);
            } else {
                lw.w0 = make_float4(0, 0, 0, 0); lw.w1 = make_float4(0, 0, 0, 0);
                lw.m0 = 0.0f; lw.m1 = 0.0f; lw.off0 = 0; lw.off1 = 0;
            }
            __syncthreads();

            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                sum[t] = accum_lane_weights_8<QTYPE>(lw, s_x[t], sum[t]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float v = wave32_sum(sum[t]);
                if (lane == 0 && has) {
                    if (better_pair(v, uint32_t(row), s_v[t][wave], s_id[t][wave])) {
                        s_v[t][wave]  = v;
                        s_id[t][wave] = uint32_t(row);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (wave == 0) {
        for (int t = lane; t < M; t += 32) {
            float bv = NEG_INF_SAFE;
            uint32_t bi = 0xFFFFFFFFu;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (better_pair(s_v[t][w], s_id[t][w], bv, bi)) {
                    bv = s_v[t][w];
                    bi = s_id[t][w];
                }
            }
            partials[size_t(t) * gridDim.x + wg] = {bv, bi};
        }
    }
}

// Generic argmax over already-computed FP32 logits [M, V]: Stage 1 (grid(LM_PERSISTENT_WGS, M))
__global__ __launch_bounds__(256)
void k_logits_argmax_stage1(
    const float* __restrict__ logits,
    ArgmaxPair* __restrict__ partials,
    int V
) {
    const int wg   = blockIdx.x;
    const int m    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* row = logits + size_t(m) * V;
    float bv = NEG_INF_SAFE;
    uint32_t bi = 0xFFFFFFFFu;

    const int stride = gridDim.x * 256;
    for (int i = wg * 256 + tid; i < V; i += stride) {
        const float v = row[i];
        if (better_pair(v, uint32_t(i), bv, bi)) {
            bv = v;
            bi = uint32_t(i);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const uint32_t oi = __shfl_xor(bi, off, 32);
        if (better_pair(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ uint32_t s_id[8];
    if (lane == 0) {
        s_v[wave]  = bv;
        s_id[wave] = bi;
    }
    __syncthreads();

    if (tid == 0) {
        float fbv = NEG_INF_SAFE;
        uint32_t fbi = 0xFFFFFFFFu;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (better_pair(s_v[w], s_id[w], fbv, fbi)) {
                fbv = s_v[w];
                fbi = s_id[w];
            }
        }
        partials[size_t(m) * gridDim.x + wg] = {fbv, fbi};
    }
}

__global__ __launch_bounds__(32)
void k_argmax_stage2(
    const ArgmaxPair* __restrict__ partials,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int n_partials
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x;
    const ArgmaxPair* row = partials + size_t(m) * n_partials;

    float bv = NEG_INF_SAFE;
    uint32_t bi = 0xFFFFFFFFu;
    for (int i = lane; i < n_partials; i += 32) {
        const ArgmaxPair p = row[i];
        if (better_pair(p.val, p.id, bv, bi)) {
            bv = p.val;
            bi = p.id;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const uint32_t oi = __shfl_xor(bi, off, 32);
        if (better_pair(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        if (out_ids != nullptr)  out_ids[m]  = bi;
        if (out_vals != nullptr) out_vals[m] = bv;
    }
}

// ============================================================================
// 3. 512xTop-10 MoE Router Softmax + Top-K + Compact Unique-Expert Scheduler
// ============================================================================
// 1 WG (256 threads) per token m: handles n_experts <= 512 (2 experts/thread).
// When M == 1 and out_unique_experts != nullptr, ALSO builds the exact ascending-ID
// CSR schedule in-place (saving 48 k_moe_build_schedule launches + 48 graph nodes!).
__global__ __launch_bounds__(256)
void k_moe_softmax_topk(
    const float* __restrict__ router_logits, // [M, n_experts]
    int32_t* __restrict__ out_expert_ids,    // [M, top_k]
    float* __restrict__ out_expert_weights,  // [M, top_k]
    int32_t* __restrict__ out_unique_experts_m1_opt,
    int32_t* __restrict__ out_offsets_m1_opt,
    int32_t* __restrict__ out_pair_tokens_m1_opt,
    int32_t* __restrict__ out_pair_slots_m1_opt,
    int32_t* __restrict__ out_n_unique_m1_opt,
    int n_experts,
    int top_k,
    int norm_topk_prob,
    float weights_scale
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* logits = router_logits + size_t(m) * n_experts;

    __shared__ float s_prob[512];
    __shared__ float s_red[8];
    __shared__ int32_t s_best_id[8];
    __shared__ float s_topk_w[16];
    __shared__ int32_t s_topk_id[16];
    __shared__ int32_t s_sched_e[16];
    __shared__ int32_t s_sched_s[16];

    // 1. Find max logit
    float lmax = NEG_INF_SAFE;
    for (int e = tid; e < n_experts; e += 256) {
        lmax = fmaxf(lmax, logits[e]);
    }
    lmax = wave32_max(lmax);
    if (lane == 0) s_red[wave] = lmax;
    __syncthreads();
    if (wave == 0) {
        float m0 = (lane < 8) ? s_red[lane] : NEG_INF_SAFE;
        m0 = wave32_max(m0);
        if (lane == 0) s_red[0] = m0;
    }
    __syncthreads();
    const float max_v = s_red[0];

    // 2. Softmax numerator & sum
    float lsum = 0.0f;
    for (int e = tid; e < n_experts; e += 256) {
        const float ev = expf(logits[e] - max_v);
        s_prob[e] = ev;
        lsum += ev;
    }
    lsum = wave32_sum(lsum);
    if (lane == 0) s_red[wave] = lsum;
    __syncthreads();
    if (wave == 0) {
        float s0 = (lane < 8) ? s_red[lane] : 0.0f;
        s0 = wave32_sum(s0);
        if (lane == 0) s_red[0] = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = s_red[0];

    for (int e = tid; e < n_experts; e += 256) {
        s_prob[e] *= inv_sum;
    }
    __syncthreads();

    // 3. Exact iterative top-K selection (tie-break: smaller expert ID)
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int32_t bi = 0x7FFFFFFF;
        for (int e = tid; e < n_experts; e += 256) {
            const float v = s_prob[e];
            if ((v > bv) || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if ((ov > bv) || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_red[wave]     = bv;
            s_best_id[wave] = bi;
        }
        __syncthreads();

        if (tid == 0) {
            float fbv = -1.0f;
            int32_t fbi = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if ((s_red[w] > fbv) || (s_red[w] == fbv && s_best_id[w] < fbi)) {
                    fbv = s_red[w];
                    fbi = s_best_id[w];
                }
            }
            s_topk_w[k]   = fbv;
            s_topk_id[k]  = fbi;
            s_prob[fbi]   = -2.0f; // mask out selected expert
        }
        __syncthreads();
    }

    // 4. Normalize top-K probabilities & write output (+ fused ascending CSR schedule for M == 1!)
    if (tid < top_k) {
        float w = s_topk_w[tid];
        if (norm_topk_prob) {
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) wsum += s_topk_w[k];
            w /= fmaxf(wsum, MOE_NORM_CLAMP);
        }
        if (weights_scale != 0.0f && weights_scale != 1.0f) {
            w *= weights_scale;
        }
        out_expert_ids[size_t(m) * top_k + tid]     = s_topk_id[tid];
        out_expert_weights[size_t(m) * top_k + tid] = w;
    }

    if (out_unique_experts_m1_opt != nullptr && m == 0) {
        if (tid == 0) {
            // Exact ascending expert-ID sort (top_k <= 16, all IDs strictly distinct!)
            for (int k = 0; k < top_k; ++k) {
                const int32_t eid = s_topk_id[k];
                int pos = k;
                while (pos > 0 && s_sched_e[pos - 1] > eid) {
                    s_sched_e[pos] = s_sched_e[pos - 1];
                    s_sched_s[pos] = s_sched_s[pos - 1];
                    --pos;
                }
                s_sched_e[pos] = eid;
                s_sched_s[pos] = k;
            }
        }
        __syncthreads();
        if (tid < top_k) {
            out_unique_experts_m1_opt[tid] = s_sched_e[tid];
            out_offsets_m1_opt[tid]        = tid;
            out_pair_tokens_m1_opt[tid]    = 0;
            out_pair_slots_m1_opt[tid]     = s_sched_s[tid];
        }
        if (tid == 0) {
            out_offsets_m1_opt[top_k] = top_k;
            *out_n_unique_m1_opt      = top_k;
        }
    }
}

// Single-WG GPU schedule builder (grid(1), block(512)): builds compact CSR schedule
// over active unique experts so each activated expert's weights are loaded ONCE!
// Deterministic ascending (token, slot) order within each expert bucket!
__global__ __launch_bounds__(512)
void k_moe_build_schedule(
    const int32_t* __restrict__ expert_ids,    // [M * top_k]
    int32_t* __restrict__ out_unique_experts,  // [n_experts]
    int32_t* __restrict__ out_offsets,         // [n_experts + 1]
    int32_t* __restrict__ out_pair_tokens,     // [M * top_k]
    int32_t* __restrict__ out_pair_slots,      // [M * top_k]
    int32_t* __restrict__ out_n_unique,        // [1]
    int M,
    int n_experts,
    int top_k
) {
    const int tid   = threadIdx.x; // 0..511 (1 thread per expert!)
    const int wave  = tid >> 5;    // 0..15
    const int lane  = tid & 31;
    const int total = M * top_k;

    __shared__ int32_t s_count[512];
    __shared__ int32_t s_cursor[512];
    __shared__ int32_t s_wsum_cnt[16];
    __shared__ int32_t s_wsum_act[16];

    s_count[tid] = 0;
    __syncthreads();

    // 1. Histogram expert counts in LDS
    for (int p = tid; p < total; p += 512) {
        const int eid = expert_ids[p];
        if (eid >= 0 && eid < n_experts) {
            atomicAdd(&s_count[eid], 1);
        }
    }
    __syncthreads();

    // 2. Exclusive prefix sums for active-unique index & CSR byte offsets
    const int cnt = (tid < n_experts) ? s_count[tid] : 0;
    const int act = (cnt > 0) ? 1 : 0;

    int inc_cnt = cnt;
    int inc_act = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int pc = __shfl_up(inc_cnt, off, 32);
        const int pa = __shfl_up(inc_act, off, 32);
        if (lane >= off) {
            inc_cnt += pc;
            inc_act += pa;
        }
    }
    if (lane == 31) {
        s_wsum_cnt[wave] = inc_cnt;
        s_wsum_act[wave] = inc_act;
    }
    __syncthreads();

    if (wave == 0 && lane < 16) {
        int wc = s_wsum_cnt[lane];
        int wa = s_wsum_act[lane];
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int pc = __shfl_up(wc, off, 32);
            const int pa = __shfl_up(wa, off, 32);
            if (lane >= off) {
                wc += pc;
                wa += pa;
            }
        }
        s_wsum_cnt[lane] = wc;
        s_wsum_act[lane] = wa;
    }
    __syncthreads();

    const int base_cnt = (wave > 0) ? s_wsum_cnt[wave - 1] : 0;
    const int base_act = (wave > 0) ? s_wsum_act[wave - 1] : 0;
    const int excl_cnt = base_cnt + inc_cnt - cnt;
    const int excl_act = base_act + inc_act - act;

    s_cursor[tid] = excl_cnt;
    if (tid < n_experts && act != 0) {
        out_unique_experts[excl_act] = tid;
        out_offsets[excl_act]        = excl_cnt;
    }
    if (tid == 0) {
        const int total_u = s_wsum_act[15];
        out_offsets[total_u] = total;
        *out_n_unique        = total_u;
    }
    __syncthreads();

    // 3. Scatter (token, slot) pairs into CSR order
    for (int p = tid; p < total; p += 512) {
        const int eid = expert_ids[p];
        if (eid >= 0 && eid < n_experts) {
            const int pos = atomicAdd(&s_cursor[eid], 1);
            out_pair_tokens[pos] = p / top_k;
            out_pair_slots[pos]  = p % top_k;
        }
    }
}

// ============================================================================
// 4. Grouped Coalesced MoE Gate + Up + SwiGLU
//    grid(ceil(N_ff / 8), max_unique), block(256) = 8 waves (1 row/wave)
// ============================================================================
template <int GATE_TYPE, int UP_TYPE, int C_TILE>
__global__ __launch_bounds__(256)
void k_moe_gate_up_swiglu(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ x,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ h_out, // [M * top_k, N_ff]
    int N_ff,
    int K,
    int top_k,
    size_t gate_row_bytes,
    size_t gate_exp_bytes,
    size_t up_row_bytes,
    size_t up_exp_bytes
) {
    const int u = blockIdx.y;
    if (u >= *n_unique_ptr) return;

    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int p_end   = offsets[u + 1];
    const int cnt     = p_end - p_start;
    if (cnt <= 0) return;

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + wave;
    const bool has = (row < N_ff);

    const uint8_t* g_row = w_gate_exps + size_t(eid) * gate_exp_bytes + size_t(row) * gate_row_bytes;
    const uint8_t* u_row = w_up_exps   + size_t(eid) * up_exp_bytes   + size_t(row) * up_row_bytes;

    __shared__ alignas(16) float s_x[C_TILE][256];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_out_slot[C_TILE];

    const int n_tiles = (K + 255) >> 8;

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);
        if (tid < cur_c) {
            const int p = p_start + c0 + tid;
            const int t = pair_tokens[p];
            const int s = pair_slots[p];
            s_tok[tid]      = t;
            s_out_slot[tid] = t * top_k + s;
        }
        __syncthreads();

        float g_acc[C_TILE];
        float u_acc[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
        }

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int k_base = tile * 256;
            const int gk = k_base + tid;
            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                s_x[c][tid] = (c < cur_c && gk < K) ? x[size_t(s_tok[c]) * K + gk] : 0.0f;
            }

            LaneWeights8 lwg, lwu;
            if (has) {
                lwg = load_lane_weights_256<GATE_TYPE>(g_row, tile, K, lane);
                lwu = load_lane_weights_256<UP_TYPE>(u_row, tile, K, lane);
            } else {
                lwg.w0 = make_float4(0, 0, 0, 0); lwg.w1 = make_float4(0, 0, 0, 0);
                lwg.m0 = 0.0f; lwg.m1 = 0.0f; lwg.off0 = 0; lwg.off1 = 0;
                lwu = lwg;
            }
            __syncthreads();

            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                g_acc[c] = accum_lane_weights_8<GATE_TYPE>(lwg, s_x[c], g_acc[c]);
                u_acc[c] = accum_lane_weights_8<UP_TYPE>(lwu, s_x[c], u_acc[c]);
            }
            __syncthreads();
        }

        if (has) {
            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c) {
                    const float gv = wave32_sum(g_acc[c]);
                    const float uv = wave32_sum(u_acc[c]);
                    if (lane == 0) {
                        h_out[size_t(s_out_slot[c]) * N_ff + row] = silu_f32(gv) * uv;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Grouped Coalesced MoE Down Projection + Deterministic / Atomic Accum + Shared Expert
// ============================================================================
template <int DOWN_TYPE, int C_TILE, bool USE_TMP>
__global__ __launch_bounds__(256)
void k_moe_down_proj(
    const uint8_t* __restrict__ w_down_exps,
    const float* __restrict__ h_in,           // [M * top_k, N_ff]
    const float* __restrict__ expert_weights, // [M * top_k]
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ out_or_tmp, // USE_TMP ? [M * top_k, N_out] : [M, N_out]
    int N_out,
    int N_ff,
    int top_k,
    size_t down_row_bytes,
    size_t down_exp_bytes
) {
    const int u = blockIdx.y;
    if (u >= *n_unique_ptr) return;

    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int p_end   = offsets[u + 1];
    const int cnt     = p_end - p_start;
    if (cnt <= 0) return;

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + wave;
    const bool has = (row < N_out);

    const uint8_t* d_row = w_down_exps + size_t(eid) * down_exp_bytes + size_t(row) * down_row_bytes;

    __shared__ alignas(16) float s_h[C_TILE][256];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];
    __shared__ float   s_wt[C_TILE];

    const int n_tiles = (N_ff + 255) >> 8;

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);
        if (tid < cur_c) {
            const int p = p_start + c0 + tid;
            const int t = pair_tokens[p];
            const int s = pair_slots[p];
            const int flat = t * top_k + s;
            s_tok[tid]  = t;
            s_slot[tid] = flat;
            s_wt[tid]   = expert_weights[flat];
        }
        __syncthreads();

        float acc[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) acc[c] = 0.0f;

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int k_base = tile * 256;
            const int gk = k_base + tid;
            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                s_h[c][tid] = (c < cur_c && gk < N_ff) ? h_in[size_t(s_slot[c]) * N_ff + gk] : 0.0f;
            }

            LaneWeights8 lw;
            if (has) {
                lw = load_lane_weights_256<DOWN_TYPE>(d_row, tile, N_ff, lane);
            } else {
                lw.w0 = make_float4(0, 0, 0, 0); lw.w1 = make_float4(0, 0, 0, 0);
                lw.m0 = 0.0f; lw.m1 = 0.0f; lw.off0 = 0; lw.off1 = 0;
            }
            __syncthreads();

            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                acc[c] = accum_lane_weights_8<DOWN_TYPE>(lw, s_h[c], acc[c]);
            }
            __syncthreads();
        }

        if (has) {
            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c) {
                    const float val = wave32_sum(acc[c]) * s_wt[c];
                    if (lane == 0) {
                        if constexpr (USE_TMP) {
                            out_or_tmp[size_t(s_slot[c]) * N_out + row] = val;
                        } else {
                            atomicAdd(&out_or_tmp[size_t(s_tok[c]) * N_out + row], val);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5B. Register-Only Zero-LDS / Zero-Barrier Grouped MoE (2 rows/wave, 16 rows/WG)
//     x / h rows are read straight from L1 (all 8 waves of a WG share them), weights
//     are loaded ONCE per K-tile and reused across C_TILE (token, slot) pairs in VGPRs.
// ============================================================================
__device__ __forceinline__ void moe_load_x8(
    const float* __restrict__ xr, int tile, int K, int off0, int off1, float4& x0, float4& x1
) {
    const int gk0 = tile * 256 + off0;
    const int gk1 = tile * 256 + off1;
    x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (gk0 + 3 < K) {
        x0 = *reinterpret_cast<const float4*>(xr + gk0);
    } else {
        if (gk0 + 0 < K) x0.x = xr[gk0 + 0];
        if (gk0 + 1 < K) x0.y = xr[gk0 + 1];
        if (gk0 + 2 < K) x0.z = xr[gk0 + 2];
    }
    if (gk1 + 3 < K) {
        x1 = *reinterpret_cast<const float4*>(xr + gk1);
    } else {
        if (gk1 + 0 < K) x1.x = xr[gk1 + 0];
        if (gk1 + 1 < K) x1.y = xr[gk1 + 1];
        if (gk1 + 2 < K) x1.z = xr[gk1 + 2];
    }
}

template <int QTYPE>
__device__ __forceinline__ float moe_lw_dot(const LaneWeights8& lw, float4 x0, float4 x1, float acc) {
    acc = fmaf(lw.w0.x, x0.x, fmaf(lw.w0.y, x0.y, fmaf(lw.w0.z, x0.z, fmaf(lw.w0.w, x0.w, acc))));
    acc = fmaf(lw.w1.x, x1.x, fmaf(lw.w1.y, x1.y, fmaf(lw.w1.z, x1.z, fmaf(lw.w1.w, x1.w, acc))));
    if constexpr (QTYPE == QWEN4_TYPE_Q4_K || QTYPE == QWEN4_TYPE_Q5_K || QTYPE == QWEN4_TYPE_Q5_1) {
        acc = fmaf(lw.m0, sum4_f32(x0), fmaf(lw.m1, sum4_f32(x1), acc));
    }
    return acc;
}

template <int QTYPE, int C_TILE>
__global__ __launch_bounds__(256)
void k_moe_gate_up_reg(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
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
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = blockIdx.y;
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wave) * 2;
    if (row0 >= N_ff) return; // zero barriers -> safe early exit
    const bool has1 = (row0 + 1 < N_ff);

    const uint8_t* g0 = w_gate_exps + size_t(eid) * exp_bytes + size_t(row0) * row_bytes;
    const uint8_t* u0 = w_up_exps   + size_t(eid) * exp_bytes + size_t(row0) * row_bytes;
    const uint8_t* g1 = has1 ? (g0 + row_bytes) : g0;
    const uint8_t* u1 = has1 ? (u0 + row_bytes) : u0;
    const int n_tiles = (K + 255) >> 8;

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);
        const float* xr[C_TILE];
        int slot[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const int p = p_start + c0 + c;
                const int t = pair_tokens[p];
                xr[c]   = x + size_t(t) * K;
                slot[c] = t * top_k + pair_slots[p];
            } else {
                xr[c]   = x;
                slot[c] = -1;
            }
        }

        float ga0[C_TILE], ga1[C_TILE], ua0[C_TILE], ua1[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) { ga0[c] = 0.0f; ga1[c] = 0.0f; ua0[c] = 0.0f; ua1[c] = 0.0f; }

        for (int tile = 0; tile < n_tiles; ++tile) {
            const LaneWeights8 wg0 = load_lane_weights_256<QTYPE>(g0, tile, K, lane);
            const LaneWeights8 wu0 = load_lane_weights_256<QTYPE>(u0, tile, K, lane);
            const LaneWeights8 wg1 = load_lane_weights_256<QTYPE>(g1, tile, K, lane);
            const LaneWeights8 wu1 = load_lane_weights_256<QTYPE>(u1, tile, K, lane);
            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c) {
                    float4 x0, x1;
                    moe_load_x8(xr[c], tile, K, wg0.off0, wg0.off1, x0, x1);
                    ga0[c] = moe_lw_dot<QTYPE>(wg0, x0, x1, ga0[c]);
                    ua0[c] = moe_lw_dot<QTYPE>(wu0, x0, x1, ua0[c]);
                    ga1[c] = moe_lw_dot<QTYPE>(wg1, x0, x1, ga1[c]);
                    ua1[c] = moe_lw_dot<QTYPE>(wu1, x0, x1, ua1[c]);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const float gv0 = wave32_sum(ga0[c]);
                const float uv0 = wave32_sum(ua0[c]);
                const float gv1 = wave32_sum(ga1[c]);
                const float uv1 = wave32_sum(ua1[c]);
                if (lane == 0) {
                    float* hrow = h_out + size_t(slot[c]) * N_ff;
                    hrow[row0] = silu_f32(gv0) * uv0;
                    if (has1) hrow[row0 + 1] = silu_f32(gv1) * uv1;
                }
            }
        }
    }
}

template <int QTYPE, int C_TILE, bool USE_TMP>
__global__ __launch_bounds__(256)
void k_moe_down_reg(
    const uint8_t* __restrict__ w_down_exps,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ out_or_tmp,
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = blockIdx.y;
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wave) * 2;
    if (row0 >= N_out) return;
    const bool has1 = (row0 + 1 < N_out);

    const uint8_t* d0 = w_down_exps + size_t(eid) * exp_bytes + size_t(row0) * row_bytes;
    const uint8_t* d1 = has1 ? (d0 + row_bytes) : d0;
    const int n_tiles = (N_ff + 255) >> 8;

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);
        const float* hr[C_TILE];
        int   slot[C_TILE];
        int   tok[C_TILE];
        float wt[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const int p = p_start + c0 + c;
                const int t = pair_tokens[p];
                const int f = t * top_k + pair_slots[p];
                hr[c] = h_in + size_t(f) * N_ff;
                slot[c] = f;
                tok[c]  = t;
                wt[c]   = expert_weights[f];
            } else {
                hr[c] = h_in; slot[c] = -1; tok[c] = 0; wt[c] = 0.0f;
            }
        }

        float a0[C_TILE], a1[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }

        for (int tile = 0; tile < n_tiles; ++tile) {
            const LaneWeights8 w0 = load_lane_weights_256<QTYPE>(d0, tile, N_ff, lane);
            const LaneWeights8 w1 = load_lane_weights_256<QTYPE>(d1, tile, N_ff, lane);
            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c) {
                    float4 x0, x1;
                    moe_load_x8(hr[c], tile, N_ff, w0.off0, w0.off1, x0, x1);
                    a0[c] = moe_lw_dot<QTYPE>(w0, x0, x1, a0[c]);
                    a1[c] = moe_lw_dot<QTYPE>(w1, x0, x1, a1[c]);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const float v0 = wave32_sum(a0[c]) * wt[c];
                const float v1 = wave32_sum(a1[c]) * wt[c];
                if (lane == 0) {
                    if constexpr (USE_TMP) {
                        float* dst = out_or_tmp + size_t(slot[c]) * N_out;
                        dst[row0] = v0;
                        if (has1) dst[row0 + 1] = v1;
                    } else {
                        float* dst = out_or_tmp + size_t(tok[c]) * N_out;
                        atomicAdd(&dst[row0], v0);
                        if (has1) atomicAdd(&dst[row0 + 1], v1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 5C. MoE Prefill Tiled FP16 WMMA (M >= 32): BM=16, BN=64, BK=32, 4 Waves!
// ============================================================================
// 5C. High-Throughput Prefill (M > 8) MoE & Shared-Expert WMMA Kernels
//     - k_shexp_gate_up_wmma: 64x64 BK=64 8-wave dense WMMA for shared expert (10x more WGs!)
//     - k_moe_gate_up_wmma_m64_8w: 64x64 BK=64 8-wave MoE WMMA with dynamic skip!
//     - k_moe_down_wmma_m32_4w / m64_8w: BK=64 MoE Down WMMA (3-4x faster!)
// ============================================================================
template <int QTYPE>
__global__ __launch_bounds__(256, 2)
void k_shexp_gate_up_wmma(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ h_out,
    int M,
    int N_ff,
    int K,
    size_t row_bytes
) {
    const int tiles_m = static_cast<int>(gridDim.x);
    const int tiles_n = static_cast<int>(gridDim.y);
    constexpr int SWZ_G = 4;
    const int flat     = static_cast<int>(blockIdx.y) * tiles_m + static_cast<int>(blockIdx.x);
    const int group_id = flat / (SWZ_G * tiles_n);
    const int first_m  = group_id * SWZ_G;
    const int gm_size  = min(SWZ_G, tiles_m - first_m);
    const int in_group = flat - first_m * tiles_n;
    const int m_base   = (first_m + (in_group % gm_size)) * 64;
    const int n_base   = (in_group / gm_size) * 64;

    const int tid     = threadIdx.x; // 0..255
    const int wave    = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 1;   // 0..3 -> 4 x 16 = 64 M rows
    const int wn      = wave & 1;    // 0..1 -> 2 x 32 = 64 N cols

    __shared__ alignas(16) _Float16 s_a[64][72];
    __shared__ alignas(16) _Float16 s_w[64][72];

    Float8 g0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 g1 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 u0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 u1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int w_row  = tid >> 2; // 0..63
    const int w_q    = tid & 3;  // 0..3
    const int kb_off = w_q >> 1; // 0..1
    const int half_t = w_q & 1;  // 0..1
    const int gn_ld  = n_base + w_row;
    const uint8_t* g_rp = (gn_ld < N_ff) ? (w_gate + size_t(gn_ld) * row_bytes) : nullptr;
    const uint8_t* u_rp = (gn_ld < N_ff) ? (w_up   + size_t(gn_ld) * row_bytes) : nullptr;

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
        // 64 x 64 floats = 1024 float4 -> 4 iters x 256 threads
        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid;
            const int r   = idx >> 4;
            const int c4  = (idx & 15) * 4;
            const int gm  = m_base + r;
            const int gk  = k0 + c4;
            _Float16* adst = &s_a[r][c4];
            if (gm < M && gk + 3 < K) {
                const float4 xv = *reinterpret_cast<const float4*>(x + size_t(gm) * K + gk);
                adst[0] = static_cast<_Float16>(xv.x);
                adst[1] = static_cast<_Float16>(xv.y);
                adst[2] = static_cast<_Float16>(xv.z);
                adst[3] = static_cast<_Float16>(xv.w);
            } else if (gm < M && gk < K) {
                const float* xp = x + size_t(gm) * K + gk;
                #pragma unroll
                for (int i = 0; i < 4; ++i) adst[i] = (gk + i < K) ? static_cast<_Float16>(xp[i]) : static_cast<_Float16>(0.0f);
            } else {
                adst[0] = 0; adst[1] = 0; adst[2] = 0; adst[3] = 0;
            }
        }

        // Gate W [64, 64]
        if (g_rp != nullptr) {
            dequant_16_to_f16<QTYPE>(g_rp, k0 + kb_off * 32, K, half_t, &s_w[w_row][kb_off * 32]);
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            *reinterpret_cast<Half8*>(&s_w[w_row][kb_off * 32 + half_t * 16 + 0]) = z;
            *reinterpret_cast<Half8*>(&s_w[w_row][kb_off * 32 + half_t * 16 + 8]) = z;
        }
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const Half16 a  = load_half16_lds(&s_a[wm * 16 + lane16][ko]);
            const Half16 b0 = load_half16_lds(&s_w[wn * 32 +  0 + lane16][ko]);
            const Half16 b1 = load_half16_lds(&s_w[wn * 32 + 16 + lane16][ko]);
            g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, g0);
            g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, g1);
        }
        __syncthreads();

        // Up W [64, 64] (reusing s_a!)
        if (u_rp != nullptr) {
            dequant_16_to_f16<QTYPE>(u_rp, k0 + kb_off * 32, K, half_t, &s_w[w_row][kb_off * 32]);
        } else {
            const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
            *reinterpret_cast<Half8*>(&s_w[w_row][kb_off * 32 + half_t * 16 + 0]) = z;
            *reinterpret_cast<Half8*>(&s_w[w_row][kb_off * 32 + half_t * 16 + 8]) = z;
        }
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const Half16 a  = load_half16_lds(&s_a[wm * 16 + lane16][ko]);
            const Half16 b0 = load_half16_lds(&s_w[wn * 32 +  0 + lane16][ko]);
            const Half16 b1 = load_half16_lds(&s_w[wn * 32 + 16 + lane16][ko]);
            u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, u0);
            u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, u1);
        }
        __syncthreads();
    }

    const int gn0 = n_base + wn * 32 + lane16;
    const int gn1 = gn0 + 16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int gm = m_base + wm * 16 + 2 * j + lane_hi;
        if (gm < M) {
            if (gn0 < N_ff) h_out[size_t(gm) * N_ff + gn0] = silu_f32(g0[j]) * u0[j];
            if (gn1 < N_ff) h_out[size_t(gm) * N_ff + gn1] = silu_f32(g1[j]) * u1[j];
        }
    }
}

template <int QTYPE>
__global__ __launch_bounds__(256, 2)
void k_moe_gate_up_wmma_m64_8w(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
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
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int n_base  = static_cast<int>(blockIdx.x) * 64;
    const int tid     = threadIdx.x; // 0..255
    const int wave    = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 1;   // 0..3 -> 4 x 16 = 64 M rows
    const int wn      = wave & 1;    // 0..1 -> 2 x 32 = 64 N cols

    __shared__ alignas(16) _Float16 s_a[64][72];
    __shared__ alignas(16) _Float16 s_w[64][72];
    __shared__ int32_t s_tok[64];
    __shared__ int32_t s_slot[64];

    const uint8_t* g_exp = w_gate_exps + size_t(eid) * exp_bytes;
    const uint8_t* u_exp = w_up_exps   + size_t(eid) * exp_bytes;
    const int w_row  = tid >> 2;
    const int w_q    = tid & 3;
    const int kb_off = w_q >> 1;
    const int half_t = w_q & 1;
    const int gn_ld  = n_base + w_row;
    const uint8_t* g_rp = (gn_ld < N_ff) ? (g_exp + size_t(gn_ld) * row_bytes) : nullptr;
    const uint8_t* u_rp = (gn_ld < N_ff) ? (u_exp + size_t(gn_ld) * row_bytes) : nullptr;

    for (int c0 = 0; c0 < cnt; c0 += 64) {
        const int cur_c = min(64, cnt - c0);
        if (tid < cur_c) {
            const int p = p_start + c0 + tid;
            const int t = pair_tokens[p];
            s_tok[tid]  = t;
            s_slot[tid] = t * top_k + pair_slots[p];
        }
        __syncthreads();

        const bool w_has = (wm * 16 < cur_c);
        Float8 g0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 g1 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 u0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 u1 = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 64) {
            // Load up to cur_c scattered x rows x 64 elems
            #pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int r   = idx >> 4;
                const int c4  = (idx & 15) * 4;
                const int gk  = k0 + c4;
                _Float16* adst = &s_a[r][c4];
                if (r < cur_c && gk + 3 < K) {
                    const float4 xv = *reinterpret_cast<const float4*>(x + size_t(s_tok[r]) * K + gk);
                    adst[0] = static_cast<_Float16>(xv.x);
                    adst[1] = static_cast<_Float16>(xv.y);
                    adst[2] = static_cast<_Float16>(xv.z);
                    adst[3] = static_cast<_Float16>(xv.w);
                } else if (r < cur_c && gk < K) {
                    const float* xp = x + size_t(s_tok[r]) * K + gk;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) adst[i] = (gk + i < K) ? static_cast<_Float16>(xp[i]) : static_cast<_Float16>(0.0f);
                } else {
                    adst[0] = 0; adst[1] = 0; adst[2] = 0; adst[3] = 0;
                }
            }

            if (g_rp != nullptr) {
                dequant_16_to_f16<QTYPE>(g_rp, k0 + kb_off * 32, K, half_t, &s_w[w_row][kb_off * 32]);
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<Half8*>(&s_w[w_row][kb_off * 32 + half_t * 16 + 0]) = z;
                *reinterpret_cast<Half8*>(&s_w[w_row][kb_off * 32 + half_t * 16 + 8]) = z;
            }
            __syncthreads();

            if (w_has) {
                #pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 16;
                    const Half16 a  = load_half16_lds(&s_a[wm * 16 + lane16][ko]);
                    const Half16 b0 = load_half16_lds(&s_w[wn * 32 +  0 + lane16][ko]);
                    const Half16 b1 = load_half16_lds(&s_w[wn * 32 + 16 + lane16][ko]);
                    g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, g0);
                    g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, g1);
                }
            }
            __syncthreads();

            if (u_rp != nullptr) {
                dequant_16_to_f16<QTYPE>(u_rp, k0 + kb_off * 32, K, half_t, &s_w[w_row][kb_off * 32]);
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<Half8*>(&s_w[w_row][kb_off * 32 + half_t * 16 + 0]) = z;
                *reinterpret_cast<Half8*>(&s_w[w_row][kb_off * 32 + half_t * 16 + 8]) = z;
            }
            __syncthreads();

            if (w_has) {
                #pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 16;
                    const Half16 a  = load_half16_lds(&s_a[wm * 16 + lane16][ko]);
                    const Half16 b0 = load_half16_lds(&s_w[wn * 32 +  0 + lane16][ko]);
                    const Half16 b1 = load_half16_lds(&s_w[wn * 32 + 16 + lane16][ko]);
                    u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, u0);
                    u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, u1);
                }
            }
            __syncthreads();
        }

        if (w_has) {
            const int gn0 = n_base + wn * 32 + lane16;
            const int gn1 = gn0 + 16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = wm * 16 + 2 * j + lane_hi;
                if (r < cur_c) {
                    const size_t base = size_t(s_slot[r]) * N_ff;
                    if (gn0 < N_ff) h_out[base + gn0] = silu_f32(g0[j]) * u0[j];
                    if (gn1 < N_ff) h_out[base + gn1] = silu_f32(g1[j]) * u1[j];
                }
            }
        }
        __syncthreads();
    }
}

template <int QTYPE, bool USE_TMP>
__global__ __launch_bounds__(128, 3)
void k_moe_down_wmma_m32_4w(
    const uint8_t* __restrict__ w_down_exps,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ out_or_tmp,
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int n_base  = static_cast<int>(blockIdx.x) * 64;
    const int tid     = threadIdx.x; // 0..127
    const int wave    = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 1;   // 0..1 -> 2 x 16 = 32 M rows
    const int wn      = wave & 1;    // 0..1 -> 2 x 32 = 64 N cols

    __shared__ alignas(16) _Float16 s_a[32][72];
    __shared__ alignas(16) _Float16 s_w[64][72];
    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_slot[32];
    __shared__ float   s_wt[32];

    const uint8_t* d_exp = w_down_exps + size_t(eid) * exp_bytes;
    const int w_row = tid >> 1; // 0..63
    const int w_h   = tid & 1;  // 0..1
    const int gn_ld = n_base + w_row;
    const uint8_t* d_rp = (gn_ld < N_out) ? (d_exp + size_t(gn_ld) * row_bytes) : nullptr;

    for (int c0 = 0; c0 < cnt; c0 += 32) {
        const int cur_c = min(32, cnt - c0);
        if (tid < cur_c) {
            const int p    = p_start + c0 + tid;
            const int t    = pair_tokens[p];
            const int flat = t * top_k + pair_slots[p];
            s_tok[tid]  = t;
            s_slot[tid] = flat;
            s_wt[tid]   = expert_weights[flat];
        }
        __syncthreads();

        const bool w_has = (wm * 16 < cur_c);
        Float8 a0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 a1 = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll 1
        for (int k0 = 0; k0 < N_ff; k0 += 64) {
            // 32 x 64 floats = 512 float4 -> 4 iters x 128 threads
            #pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 128 + tid;
                const int r   = idx >> 4;
                const int c4  = (idx & 15) * 4;
                const int gk  = k0 + c4;
                _Float16* adst = &s_a[r][c4];
                if (r < cur_c && gk + 3 < N_ff) {
                    const float4 hv = *reinterpret_cast<const float4*>(h_in + size_t(s_slot[r]) * N_ff + gk);
                    adst[0] = static_cast<_Float16>(hv.x);
                    adst[1] = static_cast<_Float16>(hv.y);
                    adst[2] = static_cast<_Float16>(hv.z);
                    adst[3] = static_cast<_Float16>(hv.w);
                } else if (r < cur_c && gk < N_ff) {
                    const float* hp = h_in + size_t(s_slot[r]) * N_ff + gk;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) adst[i] = (gk + i < N_ff) ? static_cast<_Float16>(hp[i]) : static_cast<_Float16>(0.0f);
                } else {
                    adst[0] = 0; adst[1] = 0; adst[2] = 0; adst[3] = 0;
                }
            }

            if (d_rp != nullptr) {
                dequant_16_to_f16<QTYPE>(d_rp, k0,      N_ff, w_h, &s_w[w_row][0]);
                dequant_16_to_f16<QTYPE>(d_rp, k0 + 32, N_ff, w_h, &s_w[w_row][32]);
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<Half8*>(&s_w[w_row][w_h * 16 +  0]) = z;
                *reinterpret_cast<Half8*>(&s_w[w_row][w_h * 16 +  8]) = z;
                *reinterpret_cast<Half8*>(&s_w[w_row][w_h * 16 + 32]) = z;
                *reinterpret_cast<Half8*>(&s_w[w_row][w_h * 16 + 40]) = z;
            }
            __syncthreads();

            if (w_has) {
                #pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 16;
                    const Half16 fa = load_half16_lds(&s_a[wm * 16 + lane16][ko]);
                    const Half16 b0 = load_half16_lds(&s_w[wn * 32 +  0 + lane16][ko]);
                    const Half16 b1 = load_half16_lds(&s_w[wn * 32 + 16 + lane16][ko]);
                    a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, b0, a0);
                    a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, b1, a1);
                }
            }
            __syncthreads();
        }

        if (w_has) {
            const int gn0 = n_base + wn * 32 + lane16;
            const int gn1 = gn0 + 16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = wm * 16 + 2 * j + lane_hi;
                if (r < cur_c) {
                    const float wt = s_wt[r];
                    if (gn0 < N_out) {
                        const float val = a0[j] * wt;
                        if constexpr (USE_TMP) out_or_tmp[size_t(s_slot[r]) * N_out + gn0] = val;
                        else                   atomicAdd(&out_or_tmp[size_t(s_tok[r]) * N_out + gn0], val);
                    }
                    if (gn1 < N_out) {
                        const float val = a1[j] * wt;
                        if constexpr (USE_TMP) out_or_tmp[size_t(s_slot[r]) * N_out + gn1] = val;
                        else                   atomicAdd(&out_or_tmp[size_t(s_tok[r]) * N_out + gn1], val);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int QTYPE, bool USE_TMP>
__global__ __launch_bounds__(256, 2)
void k_moe_down_wmma_m64_8w(
    const uint8_t* __restrict__ w_down_exps,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ out_or_tmp,
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int n_base  = static_cast<int>(blockIdx.x) * 64;
    const int tid     = threadIdx.x; // 0..255
    const int wave    = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int lane_hi = lane >> 4;
    const int wm      = wave >> 1;   // 0..3 -> 64 M rows
    const int wn      = wave & 1;    // 0..1 -> 64 N cols

    __shared__ alignas(16) _Float16 s_a[64][72];
    __shared__ alignas(16) _Float16 s_w[64][72];
    __shared__ int32_t s_tok[64];
    __shared__ int32_t s_slot[64];
    __shared__ float   s_wt[64];

    const uint8_t* d_exp = w_down_exps + size_t(eid) * exp_bytes;
    const int w_row  = tid >> 2;
    const int w_q    = tid & 3;
    const int kb_off = w_q >> 1;
    const int half_t = w_q & 1;
    const int gn_ld  = n_base + w_row;
    const uint8_t* d_rp = (gn_ld < N_out) ? (d_exp + size_t(gn_ld) * row_bytes) : nullptr;

    for (int c0 = 0; c0 < cnt; c0 += 64) {
        const int cur_c = min(64, cnt - c0);
        if (tid < cur_c) {
            const int p    = p_start + c0 + tid;
            const int t    = pair_tokens[p];
            const int flat = t * top_k + pair_slots[p];
            s_tok[tid]  = t;
            s_slot[tid] = flat;
            s_wt[tid]   = expert_weights[flat];
        }
        __syncthreads();

        const bool w_has = (wm * 16 < cur_c);
        Float8 a0 = {0, 0, 0, 0, 0, 0, 0, 0};
        Float8 a1 = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll 1
        for (int k0 = 0; k0 < N_ff; k0 += 64) {
            #pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int r   = idx >> 4;
                const int c4  = (idx & 15) * 4;
                const int gk  = k0 + c4;
                _Float16* adst = &s_a[r][c4];
                if (r < cur_c && gk + 3 < N_ff) {
                    const float4 hv = *reinterpret_cast<const float4*>(h_in + size_t(s_slot[r]) * N_ff + gk);
                    adst[0] = static_cast<_Float16>(hv.x);
                    adst[1] = static_cast<_Float16>(hv.y);
                    adst[2] = static_cast<_Float16>(hv.z);
                    adst[3] = static_cast<_Float16>(hv.w);
                } else if (r < cur_c && gk < N_ff) {
                    const float* hp = h_in + size_t(s_slot[r]) * N_ff + gk;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) adst[i] = (gk + i < N_ff) ? static_cast<_Float16>(hp[i]) : static_cast<_Float16>(0.0f);
                } else {
                    adst[0] = 0; adst[1] = 0; adst[2] = 0; adst[3] = 0;
                }
            }

            if (d_rp != nullptr) {
                dequant_16_to_f16<QTYPE>(d_rp, k0 + kb_off * 32, N_ff, half_t, &s_w[w_row][kb_off * 32]);
            } else {
                const Half8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<Half8*>(&s_w[w_row][kb_off * 32 + half_t * 16 + 0]) = z;
                *reinterpret_cast<Half8*>(&s_w[w_row][kb_off * 32 + half_t * 16 + 8]) = z;
            }
            __syncthreads();

            if (w_has) {
                #pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 16;
                    const Half16 fa = load_half16_lds(&s_a[wm * 16 + lane16][ko]);
                    const Half16 b0 = load_half16_lds(&s_w[wn * 32 +  0 + lane16][ko]);
                    const Half16 b1 = load_half16_lds(&s_w[wn * 32 + 16 + lane16][ko]);
                    a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, b0, a0);
                    a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, b1, a1);
                }
            }
            __syncthreads();
        }

        if (w_has) {
            const int gn0 = n_base + wn * 32 + lane16;
            const int gn1 = gn0 + 16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = wm * 16 + 2 * j + lane_hi;
                if (r < cur_c) {
                    const float wt = s_wt[r];
                    if (gn0 < N_out) {
                        const float val = a0[j] * wt;
                        if constexpr (USE_TMP) out_or_tmp[size_t(s_slot[r]) * N_out + gn0] = val;
                        else                   atomicAdd(&out_or_tmp[size_t(s_tok[r]) * N_out + gn0], val);
                    }
                    if (gn1 < N_out) {
                        const float val = a1[j] * wt;
                        if constexpr (USE_TMP) out_or_tmp[size_t(s_slot[r]) * N_out + gn1] = val;
                        else                   atomicAdd(&out_or_tmp[size_t(s_tok[r]) * N_out + gn1], val);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5D. Pre-Quantized Q8_1 + Hardware sudot4 Fast Decode Kernels (M = 1..8)
//     Lifts IQ4_XS/IQ4_NL/Q4_0/Q5_0/Q5_1/Q8_0 M=8 BW by +40-65%!
// ============================================================================
struct alignas(4) block_q8_1_fast {
    float  d;
    float  s; // matched d * sum(qs)
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1_fast) == 40, "block_q8_1_fast");

__device__ __forceinline__ int32_t q4_sudot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), c, false);
}

__device__ __forceinline__ float wave32_max_abs(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__global__ __launch_bounds__(256)
void k_q4_quantize_x_q8_1(
    const float* __restrict__ x_f32,
    block_q8_1_fast* __restrict__ x_q8_1,
    int M,
    int K
) {
    const int n_blks_row = K >> 5;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t blk_idx = size_t(blockIdx.x) * 8 + wave;
    if (blk_idx >= size_t(M) * n_blks_row) return;

    const float xv   = x_f32[blk_idx * 32 + lane];
    const float amax = wave32_max_abs(fabsf(xv));
    const float dx   = amax * (1.0f / 127.0f);
    const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t qv = max(-127, min(127, static_cast<int32_t>(rintf(xv * invd))));
    const float sx   = dx * wave32_sum(static_cast<float>(qv));

    block_q8_1_fast& dst = x_q8_1[blk_idx];
    if (lane == 0) { dst.d = dx; dst.s = sx; }
    dst.qs[lane] = static_cast<int8_t>(qv);
}

template <int QTYPE, int M_MAX, int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void k_q4_gemm_q8_1_sudot4(
    const uint8_t* __restrict__ w_raw,
    const block_q8_1_fast* __restrict__ xq_all,
    float* __restrict__ out,
    int M, int N, int K, size_t row_stride, int add_residual
) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 8 + wave) * ROWS_PER_WAVE;

    __shared__ alignas(8) uint2  s_xq[M_MAX][32];
    __shared__ alignas(8) float2 s_xds[M_MAX][8];

    float sum[ROWS_PER_WAVE][M_MAX];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r)
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) sum[r][t] = 0.0f;

    const int n_tiles    = (K + 255) >> 8;
    const int n_blks_row = K >> 5;

    for (int tile = 0; tile < n_tiles; ++tile) {
        if (wave < M) {
            const block_q8_1_fast* xr = xq_all + size_t(wave) * n_blks_row + tile * 8;
            if constexpr (QTYPE == QWEN4_TYPE_Q4_K || QTYPE == QWEN4_TYPE_Q5_K) {
                const int pair = lane >> 3;
                const int j8   = lane & 7;
                const uint32_t* q0 = reinterpret_cast<const uint32_t*>(xr[2 * pair + 0].qs);
                const uint32_t* q1 = reinterpret_cast<const uint32_t*>(xr[2 * pair + 1].qs);
                s_xq[wave][lane] = make_uint2(q0[j8], q1[j8]);
                if (j8 == 0) {
                    s_xds[wave][2 * pair + 0] = make_float2(xr[2 * pair + 0].d, xr[2 * pair + 0].s);
                    s_xds[wave][2 * pair + 1] = make_float2(xr[2 * pair + 1].d, xr[2 * pair + 1].s);
                }
            } else {
                const int b = lane >> 2;
                const int j = lane & 3;
                const int kb = tile * 8 + b;
                if (kb < n_blks_row) {
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(xr[b].qs);
                    if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
                        s_xq[wave][lane] = make_uint2(q32[2 * j], q32[2 * j + 1]);
                    } else {
                        s_xq[wave][lane] = make_uint2(q32[j], q32[4 + j]);
                    }
                    if (j == 0) s_xds[wave][b] = make_float2(xr[b].d, xr[b].s);
                } else {
                    s_xq[wave][lane] = make_uint2(0u, 0u);
                    if (j == 0) s_xds[wave][b] = make_float2(0.0f, 0.0f);
                }
            }
        }

        uint32_t q_lo[ROWS_PER_WAVE], q_hi[ROWS_PER_WAVE];
        float d0[ROWS_PER_WAVE], d1[ROWS_PER_WAVE], m0[ROWS_PER_WAVE], m1[ROWS_PER_WAVE];

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int gr = row0 + r;
            q_lo[r] = 0u; q_hi[r] = 0u; d0[r] = 0; d1[r] = 0; m0[r] = 0; m1[r] = 0;
            if (gr < N) {
                const uint8_t* rp = w_raw + size_t(gr) * row_stride;
                const int b_loc = lane >> 2;
                const int j     = lane & 3;
                const int kb    = tile * 8 + b_loc;

                if constexpr (QTYPE == QWEN4_TYPE_IQ4_XS) {
                    const auto* blk = reinterpret_cast<const block_iq4_xs*>(rp) + tile;
                    const float dd = fp16_to_f32(load_u16_unaligned(&blk->d));
                    const uint16_t sh = load_u16_unaligned(&blk->scales_h);
                    const int ls = ((blk->scales_l[b_loc >> 1] >> (4 * (b_loc & 1))) & 0xF) | (((sh >> (2 * b_loc)) & 3) << 4);
                    d0[r] = dd * float(ls - 32);
                    const uint2 lut = iq4nl_lookup8(load_u32_unaligned(blk->qs + lane * 4));
                    q_lo[r] = lut.x; q_hi[r] = lut.y;
                } else if constexpr (QTYPE == QWEN4_TYPE_IQ4_NL) {
                    if (kb < n_blks_row) {
                        const auto* blk = reinterpret_cast<const block_iq4_nl*>(rp) + kb;
                        d0[r] = fp16_to_f32(load_u16_unaligned(&blk->d));
                        const uint2 lut = iq4nl_lookup8(load_u32_unaligned(blk->qs + j * 4));
                        q_lo[r] = lut.x; q_hi[r] = lut.y;
                    }
                } else if constexpr (QTYPE == QWEN4_TYPE_Q4_0) {
                    if (kb < n_blks_row) {
                        const auto* blk = reinterpret_cast<const block_q4_0*>(rp) + kb;
                        const float dd = fp16_to_f32(load_u16_unaligned(&blk->d));
                        const uint32_t q4 = load_u32_unaligned(blk->qs + j * 4);
                        d0[r] = dd;
                        m0[r] = -8.0f * dd;
                        q_lo[r] = q4 & 0x0F0F0F0Fu;
                        q_hi[r] = (q4 >> 4) & 0x0F0F0F0Fu;
                    }
                } else if constexpr (QTYPE == QWEN4_TYPE_Q5_0 || QTYPE == QWEN4_TYPE_Q5_1) {
                    if (kb < n_blks_row) {
                        uint32_t ql, qh;
                        float dd, mm;
                        if constexpr (QTYPE == QWEN4_TYPE_Q5_0) {
                            const auto* blk = reinterpret_cast<const block_q5_0*>(rp) + kb;
                            dd = fp16_to_f32(load_u16_unaligned(&blk->d));
                            mm = -16.0f * dd;
                            qh = load_u32_unaligned(blk->qh);
                            ql = load_u32_unaligned(blk->qs + j * 4);
                        } else {
                            const auto* blk = reinterpret_cast<const block_q5_1*>(rp) + kb;
                            dd = fp16_to_f32(blk->d);
                            mm = fp16_to_f32(blk->m);
                            qh = load_u32_unaligned(blk->qh);
                            ql = load_u32_unaligned(blk->qs + j * 4);
                        }
                        d0[r] = dd; m0[r] = mm;
                        const int j4 = j * 4;
                        const uint32_t h0 = ((qh >> (j4 + 0)) & 1u) << 4  | ((qh >> (j4 + 1)) & 1u) << 12 |
                                            ((qh >> (j4 + 2)) & 1u) << 20 | ((qh >> (j4 + 3)) & 1u) << 28;
                        const uint32_t h1 = ((qh >> (j4 + 16)) & 1u) << 4  | ((qh >> (j4 + 17)) & 1u) << 12 |
                                            ((qh >> (j4 + 18)) & 1u) << 20 | ((qh >> (j4 + 19)) & 1u) << 28;
                        q_lo[r] = (ql & 0x0F0F0F0Fu) | h0;
                        q_hi[r] = ((ql >> 4) & 0x0F0F0F0Fu) | h1;
                    }
                } else if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
                    if (kb < n_blks_row) {
                        const auto* blk = reinterpret_cast<const block_q8_0*>(rp) + kb;
                        d0[r]   = fp16_to_f32(load_u16_unaligned(&blk->d));
                        q_lo[r] = load_u32_unaligned(blk->qs + j * 8);
                        q_hi[r] = load_u32_unaligned(blk->qs + j * 8 + 4);
                    }
                } else if constexpr (QTYPE == QWEN4_TYPE_Q4_K || QTYPE == QWEN4_TYPE_Q5_K) {
                    const int pair = lane >> 3;
                    const int sh   = (pair & 1) * 16;
                    uint4 hdr;
                    uint32_t ql;
                    if constexpr (QTYPE == QWEN4_TYPE_Q4_K) {
                        const auto* blk = reinterpret_cast<const block_q4_K*>(rp) + tile;
                        __builtin_memcpy(&hdr, blk, 16);
                        ql = load_u32_unaligned(blk->qs + lane * 4);
                    } else {
                        const auto* blk = reinterpret_cast<const block_q5_K*>(rp) + tile;
                        __builtin_memcpy(&hdr, blk, 16);
                        ql = load_u32_unaligned(blk->qs + lane * 4);
                    }
                    uint32_t sc_p, mn_p;
                    if (pair < 2) { sc_p = (hdr.y >> sh) & 0x3F3Fu; mn_p = (hdr.z >> sh) & 0x3F3Fu; }
                    else {
                        const uint32_t w16 = (hdr.w >> sh) & 0xFFFFu;
                        sc_p = (w16 & 0x0F0Fu) | (((hdr.y >> sh) & 0xC0C0u) >> 2);
                        mn_p = ((w16 >> 4) & 0x0F0Fu) | (((hdr.z >> sh) & 0xC0C0u) >> 2);
                    }
                    const float dd = fp16_to_f32(uint16_t(hdr.x));
                    const float dm = fp16_to_f32(uint16_t(hdr.x >> 16));
                    d0[r] = dd * float(sc_p & 0xFFu); d1[r] = dd * float((sc_p >> 8) & 0xFFu);
                    m0[r] = -dm * float(mn_p & 0xFFu); m1[r] = -dm * float((mn_p >> 8) & 0xFFu);
                    if constexpr (QTYPE == QWEN4_TYPE_Q4_K) {
                        q_lo[r] = ql & 0x0F0F0F0Fu;
                        q_hi[r] = (ql >> 4) & 0x0F0F0F0Fu;
                    } else {
                        const auto* blk = reinterpret_cast<const block_q5_K*>(rp) + tile;
                        const uint32_t qh = load_u32_unaligned(blk->qh + (lane & 7) * 4);
                        const uint32_t s0 = uint32_t(pair * 2);
                        const uint32_t s1 = s0 + 1u;
                        const uint32_t hb0 = (s0 <= 4u) ? ((qh << (4u - s0)) & 0x10101010u) : ((qh >> (s0 - 4u)) & 0x10101010u);
                        const uint32_t hb1 = (s1 <= 4u) ? ((qh << (4u - s1)) & 0x10101010u) : ((qh >> (s1 - 4u)) & 0x10101010u);
                        q_lo[r] = (ql & 0x0F0F0F0Fu) | hb0;
                        q_hi[r] = ((ql >> 4) & 0x0F0F0F0Fu) | hb1;
                    }
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const uint2 xq = s_xq[t][lane];
                if constexpr (QTYPE == QWEN4_TYPE_Q4_K || QTYPE == QWEN4_TYPE_Q5_K) {
                    const int pair = lane >> 3;
                    const float2 xds0 = s_xds[t][2 * pair + 0];
                    const float2 xds1 = s_xds[t][2 * pair + 1];
                    const bool is_first = ((lane & 7) == 0);
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                        const int32_t id0 = q4_sudot4(q_lo[r], xq.x, 0);
                        const int32_t id1 = q4_sudot4(q_hi[r], xq.y, 0);
                        float a = fmaf(d0[r] * xds0.x, float(id0), sum[r][t]);
                        a       = fmaf(d1[r] * xds1.x, float(id1), a);
                        if (is_first) a = fmaf(m0[r], xds0.y, fmaf(m1[r], xds1.y, a));
                        sum[r][t] = a;
                    }
                } else {
                    const float2 xds = s_xds[t][lane >> 2];
                    const bool has_m = (QTYPE == QWEN4_TYPE_Q4_0 || QTYPE == QWEN4_TYPE_Q5_0 || QTYPE == QWEN4_TYPE_Q5_1);
                    const bool is_first = ((lane & 3) == 0);
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                        int32_t id = q4_sudot4(q_lo[r], xq.x, 0);
                        id         = q4_sudot4(q_hi[r], xq.y, id);
                        float a = fmaf(d0[r] * xds.x, float(id), sum[r][t]);
                        if (has_m && is_first) a = fmaf(m0[r], xds.y, a);
                        sum[r][t] = a;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int gr = row0 + r;
        if (gr < N) {
            #pragma unroll
            for (int t = 0; t < M_MAX; ++t) {
                if (t < M) {
                    const float val = wave32_sum(sum[r][t]);
                    if (lane == 0) {
                        const size_t off = size_t(t) * N + gr;
                        if (add_residual) out[off] += val;
                        else              out[off]  = val;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ float q4_halfwave16_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor(v, off, 16);
    return v;
}

__device__ __forceinline__ float q4_quarterwave8_sum(float v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 8);
    return v;
}

// ============================================================================
// 5E. Phase 3 Fused GGUF MoE: Gate+Up+SwiGLU -> h_q8_1 & 16-lane Half-Wave Down
//     Eliminates K=640 tile-2 50% idle lanes + unlocks hardware sudot4 on down!
// ============================================================================
template <int QTYPE, int C_TILE>
__global__ __launch_bounds__(256)
void k_moe_gate_up_to_q8_1(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ x,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    block_q8_1_fast* __restrict__ h_q8_1_out,
    int N_ff,
    int K,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = blockIdx.y;
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int tid    = threadIdx.x;
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int blk_ff = blockIdx.x;
    const int row0   = blk_ff * 32 + wave * 4;

    const uint8_t* g_base = w_gate_exps + size_t(eid) * exp_bytes;
    const uint8_t* u_base = w_up_exps   + size_t(eid) * exp_bytes;
    const int n_tiles  = (K + 255) >> 8;
    const int n_h_blks = N_ff >> 5;
    __shared__ float s_h[C_TILE][32];

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);
        const float* xr[C_TILE];
        int slot[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const int p = p_start + c0 + c;
                const int t = pair_tokens[p];
                xr[c]   = x + size_t(t) * K;
                slot[c] = t * top_k + pair_slots[p];
            } else { xr[c] = x; slot[c] = -1; }
        }

        // Process 2 pairs of rows sequentially (2 rows/iter x 2 iters = 4 rows/wave -> low VGPRs, 0 spills!)
        #pragma unroll
        for (int pair_r = 0; pair_r < 2; ++pair_r) {
            const int r0 = row0 + pair_r * 2;
            const int r1 = r0 + 1;
            const uint8_t* g0 = g_base + size_t(min(r0, N_ff - 1)) * row_bytes;
            const uint8_t* u0 = u_base + size_t(min(r0, N_ff - 1)) * row_bytes;
            const uint8_t* g1 = g_base + size_t(min(r1, N_ff - 1)) * row_bytes;
            const uint8_t* u1 = u_base + size_t(min(r1, N_ff - 1)) * row_bytes;

            float ga0[C_TILE], ga1[C_TILE], ua0[C_TILE], ua1[C_TILE];
            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) { ga0[c] = 0; ga1[c] = 0; ua0[c] = 0; ua1[c] = 0; }

            for (int tile = 0; tile < n_tiles; ++tile) {
                const LaneWeights8 wg0 = load_lane_weights_256<QTYPE>(g0, tile, K, lane);
                const LaneWeights8 wu0 = load_lane_weights_256<QTYPE>(u0, tile, K, lane);
                const LaneWeights8 wg1 = load_lane_weights_256<QTYPE>(g1, tile, K, lane);
                const LaneWeights8 wu1 = load_lane_weights_256<QTYPE>(u1, tile, K, lane);
                #pragma unroll
                for (int c = 0; c < C_TILE; ++c) {
                    if (c < cur_c) {
                        float4 x0, x1;
                        moe_load_x8(xr[c], tile, K, wg0.off0, wg0.off1, x0, x1);
                        ga0[c] = moe_lw_dot<QTYPE>(wg0, x0, x1, ga0[c]);
                        ua0[c] = moe_lw_dot<QTYPE>(wu0, x0, x1, ua0[c]);
                        ga1[c] = moe_lw_dot<QTYPE>(wg1, x0, x1, ga1[c]);
                        ua1[c] = moe_lw_dot<QTYPE>(wu1, x0, x1, ua1[c]);
                    }
                }
            }

            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c) {
                    const float gv0 = wave32_sum(ga0[c]), uv0 = wave32_sum(ua0[c]);
                    const float gv1 = wave32_sum(ga1[c]), uv1 = wave32_sum(ua1[c]);
                    if (lane == 0) {
                        s_h[c][wave * 4 + pair_r * 2 + 0] = (r0 < N_ff) ? (silu_f32(gv0) * uv0) : 0.0f;
                        s_h[c][wave * 4 + pair_r * 2 + 1] = (r1 < N_ff) ? (silu_f32(gv1) * uv1) : 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        if (wave < cur_c && blk_ff < n_h_blks) {
            const float v    = s_h[wave][lane];
            const float amax = wave32_max_abs(fabsf(v));
            const float d    = amax * (1.0f / 127.0f);
            const float invd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, static_cast<int32_t>(rintf(v * invd))));
            const float s    = d * wave32_sum(static_cast<float>(qi));
            block_q8_1_fast& dst = h_q8_1_out[size_t(slot[wave]) * n_h_blks + blk_ff];
            dst.qs[lane] = static_cast<int8_t>(qi);
            if (lane == 0) { dst.d = d; dst.s = s; }
        }
        __syncthreads();
    }
}

// 16-lane half-wave block-32 GGUF weight unpacker for sudot4 (Q5_1, Q5_0, Q4_0, IQ4_NL, Q8_0)
struct GgufHw16W8 {
    uint32_t q_lo, q_hi;
    float    d, m;
};

template <int QTYPE>
__device__ __forceinline__ GgufHw16W8 load_gguf_hw16_q8(const uint8_t* __restrict__ rp, int kb, int j, int n_blks_row) {
    GgufHw16W8 w = { 0u, 0u, 0.0f, 0.0f };
    if (kb >= n_blks_row) return w;
    if constexpr (QTYPE == QWEN4_TYPE_IQ4_NL) {
        const auto* blk = reinterpret_cast<const block_iq4_nl*>(rp) + kb;
        w.d = fp16_to_f32(load_u16_unaligned(&blk->d));
        const uint2 lut = iq4nl_lookup8(load_u32_unaligned(blk->qs + j * 4));
        w.q_lo = lut.x; w.q_hi = lut.y;
    } else if constexpr (QTYPE == QWEN4_TYPE_Q4_0) {
        const auto* blk = reinterpret_cast<const block_q4_0*>(rp) + kb;
        const float dd = fp16_to_f32(load_u16_unaligned(&blk->d));
        const uint32_t q4 = load_u32_unaligned(blk->qs + j * 4);
        w.d = dd; w.m = -8.0f * dd;
        w.q_lo = q4 & 0x0F0F0F0Fu;
        w.q_hi = (q4 >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (QTYPE == QWEN4_TYPE_Q5_0 || QTYPE == QWEN4_TYPE_Q5_1) {
        uint32_t ql, qh;
        float dd, mm;
        if constexpr (QTYPE == QWEN4_TYPE_Q5_0) {
            const auto* blk = reinterpret_cast<const block_q5_0*>(rp) + kb;
            dd = fp16_to_f32(load_u16_unaligned(&blk->d));
            mm = -16.0f * dd;
            qh = load_u32_unaligned(blk->qh);
            ql = load_u32_unaligned(blk->qs + j * 4);
        } else {
            const auto* blk = reinterpret_cast<const block_q5_1*>(rp) + kb;
            dd = fp16_to_f32(blk->d);
            mm = fp16_to_f32(blk->m);
            qh = load_u32_unaligned(blk->qh);
            ql = load_u32_unaligned(blk->qs + j * 4);
        }
        w.d = dd; w.m = mm;
        const int j4 = j * 4;
        const uint32_t h0 = ((qh >> (j4 + 0)) & 1u) << 4  | ((qh >> (j4 + 1)) & 1u) << 12 |
                            ((qh >> (j4 + 2)) & 1u) << 20 | ((qh >> (j4 + 3)) & 1u) << 28;
        const uint32_t h1 = ((qh >> (j4 + 16)) & 1u) << 4  | ((qh >> (j4 + 17)) & 1u) << 12 |
                            ((qh >> (j4 + 18)) & 1u) << 20 | ((qh >> (j4 + 19)) & 1u) << 28;
        w.q_lo = (ql & 0x0F0F0F0Fu) | h0;
        w.q_hi = ((ql >> 4) & 0x0F0F0F0Fu) | h1;
    } else { // Q8_0
        const auto* blk = reinterpret_cast<const block_q8_0*>(rp) + kb;
        w.d    = fp16_to_f32(load_u16_unaligned(&blk->d));
        w.q_lo = load_u32_unaligned(blk->qs + j * 8);
        w.q_hi = load_u32_unaligned(blk->qs + j * 8 + 4);
    }
    return w;
}

// 8-lane quarter-wave zero-LDS short-K FP32 GEMV (K <= 512, K % 64 == 0, e.g. hc_up K=320!)
// 100% active lanes on K=320 (5 exact steps), ZERO LDS, ZERO barriers, exact FP32 accuracy (< 1e-6)!
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_decode_shortk_f32(
    const uint8_t* __restrict__ w_raw,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride,
    int add_residual
) {
    const int tid   = threadIdx.x;
    const int qw    = tid >> 3;   // 0..31 -> 32 rows/WG!
    const int lane8 = tid & 7;    // 8 lanes = 64 weights/step
    const int sb    = lane8 >> 2; // 0..1
    const int j     = lane8 & 3;  // 0..3
    const int row   = blockIdx.x * 32 + qw;
    if (row >= N) return;

    const uint8_t* rp    = w_raw + size_t(row) * row_stride;
    const int n_steps    = K >> 6;
    const int n_blks_row = K >> 5;
    constexpr bool HAS_M = (QTYPE == QWEN4_TYPE_Q4_0 || QTYPE == QWEN4_TYPE_Q5_0 || QTYPE == QWEN4_TYPE_Q5_1);
    constexpr bool IS_SIGNED_W = (QTYPE == QWEN4_TYPE_IQ4_NL || QTYPE == QWEN4_TYPE_Q8_0);

    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
        const int kb = step * 2 + sb;
        const GgufHw16W8 w = load_gguf_hw16_q8<QTYPE>(rp, kb, j, n_blks_row);
        float4 fv0, fv1;
        if constexpr (IS_SIGNED_W) {
            fv0 = unpack_i8x4_f32(w.q_lo);
            fv1 = unpack_i8x4_f32(w.q_hi);
        } else {
            fv0 = make_float4(float((w.q_lo >> 0) & 0x1Fu), float((w.q_lo >> 8) & 0x1Fu),
                              float((w.q_lo >> 16) & 0x1Fu), float((w.q_lo >> 24) & 0x1Fu));
            fv1 = make_float4(float((w.q_hi >> 0) & 0x1Fu), float((w.q_hi >> 8) & 0x1Fu),
                              float((w.q_hi >> 16) & 0x1Fu), float((w.q_hi >> 24) & 0x1Fu));
        }
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const float* xf = x + size_t(t) * K + kb * 32;
                float4 x0, x1;
                if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
                    x0 = *reinterpret_cast<const float4*>(xf + j * 8);
                    x1 = *reinterpret_cast<const float4*>(xf + j * 8 + 4);
                } else {
                    x0 = *reinterpret_cast<const float4*>(xf + j * 4);
                    x1 = *reinterpret_cast<const float4*>(xf + 16 + j * 4);
                }
                float dot = fmaf(fv0.x, x0.x, fmaf(fv0.y, x0.y, fmaf(fv0.z, x0.z, fv0.w * x0.w)));
                dot       = fmaf(fv1.x, x1.x, fmaf(fv1.y, x1.y, fmaf(fv1.z, x1.z, fmaf(fv1.w, x1.w, dot))));
                float a   = fmaf(w.d, dot, sum[t]);
                if constexpr (HAS_M) {
                    const float sx = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                    a = fmaf(w.m, sx, a);
                }
                sum[t] = a;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float val = q4_quarterwave8_sum(sum[t]);
            if (lane8 == 0) {
                const size_t off = size_t(t) * N + row;
                if (add_residual) out[off] += val;
                else              out[off]  = val;
            }
        }
    }
}

// 8-lane quarter-wave zero-LDS short-K Q8_1 sudot4 GEMV (K <= 512, K % 64 == 0, e.g. hc_up K=320!)
// 1 Wave32 = 4 independent rows (8 lanes/row = 64 weights/step -> K=320 = EXACT 5 full steps, 100% active lanes!)
// block(256) = 32 rows/WG -> 320 WGs for N=10240 saturating all 40 CUs, ~24 VGPRs, ZERO LDS, ZERO barriers!
template <int QTYPE, int M_MAX>
__global__ __launch_bounds__(256)
void k_q4_gemm_q8_1_shortk(
    const uint8_t* __restrict__ w_raw,
    const block_q8_1_fast* __restrict__ xq_all,
    float* __restrict__ out,
    int M,
    int N,
    int K,
    size_t row_stride,
    int add_residual
) {
    const int tid   = threadIdx.x;
    const int qw    = tid >> 3; // 0..31 quarter-waves per WG -> 32 rows/WG!
    const int lane8 = tid & 7;  // 0..7 -> 2 blocks of 32 = 64 weights/step!
    const int sb    = lane8 >> 2; // 0..1
    const int j     = lane8 & 3;  // 0..3
    const int row   = blockIdx.x * 32 + qw;
    if (row >= N) return;

    const uint8_t* rp    = w_raw + size_t(row) * row_stride;
    const int n_steps    = K >> 6; // K / 64 (320 -> 5 exact steps!)
    const int n_blks_row = K >> 5;
    constexpr bool HAS_M = (QTYPE == QWEN4_TYPE_Q4_0 || QTYPE == QWEN4_TYPE_Q5_0 || QTYPE == QWEN4_TYPE_Q5_1);

    float sum[M_MAX];
    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) sum[t] = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
        const int kb = step * 2 + sb;
        const GgufHw16W8 w = load_gguf_hw16_q8<QTYPE>(rp, kb, j, n_blks_row);
        #pragma unroll
        for (int t = 0; t < M_MAX; ++t) {
            if (t < M) {
                const auto& xb = xq_all[size_t(t) * n_blks_row + kb];
                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t xlo = (QTYPE == QWEN4_TYPE_Q8_0) ? q32[2 * j]     : q32[j];
                const uint32_t xhi = (QTYPE == QWEN4_TYPE_Q8_0) ? q32[2 * j + 1] : q32[4 + j];
                int32_t id = q4_sudot4(w.q_lo, xlo, 0);
                id         = q4_sudot4(w.q_hi, xhi, id);
                float a    = fmaf(w.d * xb.d, float(id), sum[t]);
                if constexpr (HAS_M) { if (j == 0) a = fmaf(w.m, xb.s, a); }
                sum[t] = a;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_MAX; ++t) {
        if (t < M) {
            const float val = q4_quarterwave8_sum(sum[t]);
            if (lane8 == 0) {
                const size_t off = size_t(t) * N + row;
                if (add_residual) out[off] += val;
                else              out[off]  = val;
            }
        }
    }
}

// 16-lane half-wave hardware sudot4 GGUF MoE Down Projection (Q5_1, Q5_0, Q4_0, IQ4_NL, Q8_0)
// N_ff=640 -> EXACT 5 full steps (100% active lanes!), 2 rows/half-wave = 32 rows/WG, ZERO LDS!
template <int QTYPE, int C_TILE, bool H_IS_Q8_1, bool USE_TMP>
__global__ __launch_bounds__(256)
void k_moe_down_hw16_gguf(
    const uint8_t* __restrict__ w_down_exps,
    const void* __restrict__ h_any,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_tokens,
    const int32_t* __restrict__ pair_slots,
    const int32_t* __restrict__ n_unique_ptr,
    float* __restrict__ out_or_tmp,
    int N_out,
    int N_ff,
    int top_k,
    size_t row_bytes,
    size_t exp_bytes
) {
    const int u = blockIdx.y;
    if (u >= *n_unique_ptr) return;
    const int eid     = unique_experts[u];
    const int p_start = offsets[u];
    const int cnt     = offsets[u + 1] - p_start;
    if (cnt <= 0) return;

    const int tid    = threadIdx.x;
    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const int sb     = lane16 >> 2;
    const int j      = lane16 & 3;
    const int row0   = (blockIdx.x * 16 + hw) * 2;
    if (row0 >= N_out) return;
    const bool has1  = (row0 + 1 < N_out);

    const uint8_t* d0 = w_down_exps + size_t(eid) * exp_bytes + size_t(row0) * row_bytes;
    const uint8_t* d1 = has1 ? (d0 + row_bytes) : d0;
    const int n_steps    = (N_ff + 127) >> 7;
    const int n_blks_row = N_ff >> 5;
    constexpr bool HAS_M = (QTYPE == QWEN4_TYPE_Q4_0 || QTYPE == QWEN4_TYPE_Q5_0 || QTYPE == QWEN4_TYPE_Q5_1);
    constexpr bool IS_SIGNED_W = (QTYPE == QWEN4_TYPE_IQ4_NL || QTYPE == QWEN4_TYPE_Q8_0);

    for (int c0 = 0; c0 < cnt; c0 += C_TILE) {
        const int cur_c = min(C_TILE, cnt - c0);
        int tok[C_TILE], slot[C_TILE];
        float wt[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const int p = p_start + c0 + c;
                const int t = pair_tokens[p];
                const int f = t * top_k + pair_slots[p];
                tok[c] = t; slot[c] = f; wt[c] = expert_weights[f];
            } else { tok[c] = 0; slot[c] = -1; wt[c] = 0.0f; }
        }

        float a0[C_TILE], a1[C_TILE];
        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }

        for (int step = 0; step < n_steps; ++step) {
            const int kb = step * 4 + sb;
            const GgufHw16W8 w0 = load_gguf_hw16_q8<QTYPE>(d0, kb, j, n_blks_row);
            const GgufHw16W8 w1 = load_gguf_hw16_q8<QTYPE>(d1, kb, j, n_blks_row);

            #pragma unroll
            for (int c = 0; c < C_TILE; ++c) {
                if (c < cur_c && kb < n_blks_row) {
                    if constexpr (H_IS_Q8_1) {
                        const auto& hb = static_cast<const block_q8_1_fast*>(h_any)[size_t(slot[c]) * n_blks_row + kb];
                        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(hb.qs);
                        const uint32_t hlo = (QTYPE == QWEN4_TYPE_Q8_0) ? q32[2 * j]     : q32[j];
                        const uint32_t hhi = (QTYPE == QWEN4_TYPE_Q8_0) ? q32[2 * j + 1] : q32[4 + j];
                        const float dh = hb.d, sh = hb.s;

                        int32_t d_0 = q4_sudot4(w0.q_lo, hlo, 0); d_0 = q4_sudot4(w0.q_hi, hhi, d_0);
                        float v0 = fmaf(w0.d * dh, float(d_0), a0[c]);
                        if constexpr (HAS_M) { if (j == 0) v0 = fmaf(w0.m, sh, v0); }
                        a0[c] = v0;

                        int32_t d_1 = q4_sudot4(w1.q_lo, hlo, 0); d_1 = q4_sudot4(w1.q_hi, hhi, d_1);
                        float v1 = fmaf(w1.d * dh, float(d_1), a1[c]);
                        if constexpr (HAS_M) { if (j == 0) v1 = fmaf(w1.m, sh, v1); }
                        a1[c] = v1;
                    } else {
                        const float* hf = static_cast<const float*>(h_any) + size_t(slot[c]) * N_ff + kb * 32;
                        float4 x0, x1;
                        if constexpr (QTYPE == QWEN4_TYPE_Q8_0) {
                            x0 = *reinterpret_cast<const float4*>(hf + j * 8);
                            x1 = *reinterpret_cast<const float4*>(hf + j * 8 + 4);
                        } else {
                            x0 = *reinterpret_cast<const float4*>(hf + j * 4);
                            x1 = *reinterpret_cast<const float4*>(hf + 16 + j * 4);
                        }
                        const float sx = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                        auto acc_f = [&](const GgufHw16W8& lw, float a) {
                            float4 fv0, fv1;
                            if constexpr (IS_SIGNED_W) {
                                fv0 = unpack_i8x4_f32(lw.q_lo);
                                fv1 = unpack_i8x4_f32(lw.q_hi);
                            } else {
                                fv0 = make_float4(float((lw.q_lo >> 0) & 0x1Fu), float((lw.q_lo >> 8) & 0x1Fu),
                                                  float((lw.q_lo >> 16) & 0x1Fu), float((lw.q_lo >> 24) & 0x1Fu));
                                fv1 = make_float4(float((lw.q_hi >> 0) & 0x1Fu), float((lw.q_hi >> 8) & 0x1Fu),
                                                  float((lw.q_hi >> 16) & 0x1Fu), float((lw.q_hi >> 24) & 0x1Fu));
                            }
                            float dot = fmaf(fv0.x, x0.x, fmaf(fv0.y, x0.y, fmaf(fv0.z, x0.z, fv0.w * x0.w)));
                            dot       = fmaf(fv1.x, x1.x, fmaf(fv1.y, x1.y, fmaf(fv1.z, x1.z, fmaf(fv1.w, x1.w, dot))));
                            a = fmaf(lw.d, dot, a);
                            if constexpr (HAS_M) a = fmaf(lw.m, sx, a);
                            return a;
                        };
                        a0[c] = acc_f(w0, a0[c]);
                        a1[c] = acc_f(w1, a1[c]);
                    }
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < C_TILE; ++c) {
            if (c < cur_c) {
                const float v0 = q4_halfwave16_sum(a0[c]) * wt[c];
                const float v1 = q4_halfwave16_sum(a1[c]) * wt[c];
                if (lane16 == 0) {
                    if constexpr (USE_TMP) {
                        float* dst = out_or_tmp + size_t(slot[c]) * N_out;
                        dst[row0] = v0;
                        if (has1) dst[row0 + 1] = v1;
                    } else {
                        float* dst = out_or_tmp + size_t(tok[c]) * N_out;
                        atomicAdd(&dst[row0], v0);
                        if (has1) atomicAdd(&dst[row0 + 1], v1);
                    }
                }
            }
        }
    }
}

// Multi-WG deterministic reduction of down_tmp[M, top_k, N_out] + optional fused shared-expert sigmoid gate
// grid(ceil(N_out/256), M), block(256) — 10x more parallel for M=1!
__global__ __launch_bounds__(256)
void k_moe_reduce_and_shexp(
    const float* __restrict__ down_tmp,        // [M, top_k, N_out] (nullable when atomic mode)
    const float* __restrict__ x_opt,           // optional [M, N_out]
    const void* __restrict__ w_shexp_gate_opt, // optional [N_out] in shexp_gate_type
    int shexp_gate_type,
    const float* __restrict__ shexp_out_opt,   // optional [M, N_out]
    float* __restrict__ out,                   // [M, N_out]
    int N_out,
    int top_k
) {
    const int d    = blockIdx.x * 256 + threadIdx.x;
    const int m    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float sh_gate = 1.0f;
    if (shexp_out_opt != nullptr && w_shexp_gate_opt != nullptr && x_opt != nullptr) {
        const float* x_row = x_opt + size_t(m) * N_out;
        float dot = 0.0f;
        if (shexp_gate_type == QWEN4_TYPE_F32) {
            const float* wp = static_cast<const float*>(w_shexp_gate_opt);
            for (int k = tid; k < N_out; k += 256) dot = fmaf(wp[k], x_row[k], dot);
        } else if (shexp_gate_type == QWEN4_TYPE_F16) {
            const uint16_t* wp = static_cast<const uint16_t*>(w_shexp_gate_opt);
            for (int k = tid; k < N_out; k += 256) dot = fmaf(fp16_to_f32(wp[k]), x_row[k], dot);
        } else if (shexp_gate_type == QWEN4_TYPE_BF16) {
            const uint16_t* wp = static_cast<const uint16_t*>(w_shexp_gate_opt);
            for (int k = tid; k < N_out; k += 256) dot = fmaf(bf16_to_f32(wp[k]), x_row[k], dot);
        }
        dot = wave32_sum(dot);
        __shared__ float s_red[8];
        if (lane == 0) s_red[wave] = dot;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = sigmoid_f32(tot);
        }
        __syncthreads();
        sh_gate = s_red[0];
    }

    if (d >= N_out) return;
    float* o_row = out + size_t(m) * N_out;
    const float* sh_row = (shexp_out_opt != nullptr) ? (shexp_out_opt + size_t(m) * N_out) : nullptr;

    if (down_tmp != nullptr) {
        const float* tmp_m = down_tmp + size_t(m) * top_k * N_out;
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc += tmp_m[size_t(k) * N_out + d];
        }
        if (sh_row != nullptr) {
            acc = fmaf(sh_gate, sh_row[d], acc);
        }
        o_row[d] = acc;
    } else if (sh_row != nullptr) {
        o_row[d] = fmaf(sh_gate, sh_row[d], o_row[d]);
    }
}

// Prefill (M > 8) 1-WG-per-token reduction + shared-expert gate (computes shexp_gate ONCE/token!)
__global__ __launch_bounds__(256)
void k_moe_reduce_and_shexp_prefill(
    const float* __restrict__ down_tmp,
    const float* __restrict__ x_opt,
    const void* __restrict__ w_shexp_gate_opt,
    int shexp_gate_type,
    const float* __restrict__ shexp_out_opt,
    float* __restrict__ out,
    int N_out,
    int top_k
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float sh_gate = 1.0f;
    if (shexp_out_opt != nullptr && w_shexp_gate_opt != nullptr && x_opt != nullptr) {
        const float* x_row = x_opt + size_t(m) * N_out;
        float dot = 0.0f;
        if (shexp_gate_type == QWEN4_TYPE_F32) {
            const float* wp = static_cast<const float*>(w_shexp_gate_opt);
            for (int k = tid; k < N_out; k += 256) dot = fmaf(wp[k], x_row[k], dot);
        } else if (shexp_gate_type == QWEN4_TYPE_F16) {
            const uint16_t* wp = static_cast<const uint16_t*>(w_shexp_gate_opt);
            for (int k = tid; k < N_out; k += 256) dot = fmaf(fp16_to_f32(wp[k]), x_row[k], dot);
        } else if (shexp_gate_type == QWEN4_TYPE_BF16) {
            const uint16_t* wp = static_cast<const uint16_t*>(w_shexp_gate_opt);
            for (int k = tid; k < N_out; k += 256) dot = fmaf(bf16_to_f32(wp[k]), x_row[k], dot);
        }
        dot = wave32_sum(dot);
        __shared__ float s_red[8];
        if (lane == 0) s_red[wave] = dot;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) s_red[0] = sigmoid_f32(tot);
        }
        __syncthreads();
        sh_gate = s_red[0];
    }

    float* o_row = out + size_t(m) * N_out;
    const float* sh_row = (shexp_out_opt != nullptr) ? (shexp_out_opt + size_t(m) * N_out) : nullptr;
    if (down_tmp != nullptr) {
        const float* tmp_m = down_tmp + size_t(m) * top_k * N_out;
        for (int d = tid; d < N_out; d += 256) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) acc += tmp_m[size_t(k) * N_out + d];
            if (sh_row != nullptr) acc = fmaf(sh_gate, sh_row[d], acc);
            o_row[d] = acc;
        }
    } else if (sh_row != nullptr) {
        for (int d = tid; d < N_out; d += 256) {
            o_row[d] = fmaf(sh_gate, sh_row[d], o_row[d]);
        }
    }
}

// ============================================================================
// Type-Dispatch Launchers
// ============================================================================
template <int QTYPE>
int launch_gemm_typed(
    const void* w,
    const float* x,
    float* out,
    int M,
    int N,
    int K,
    size_t row_stride,
    int add_residual,
    hipStream_t st
) {
    const auto* w_u8 = static_cast<const uint8_t*>(w);
    if (M <= 8 || N <= 16) {
        // Pass 5 High-BW Coalesced Deterministic F32 / F16 / BF16 Path (0 Split-K, 0 atomicAdd, 0 hipMemset!)
        if constexpr (QTYPE == QWEN4_TYPE_F32 || QTYPE == QWEN4_TYPE_F16 || QTYPE == QWEN4_TYPE_BF16) {
            if (N <= 192) {
                for (int m0 = 0; m0 < M; m0 += 8) {
                    const int mc = (M - m0 < 8) ? (M - m0) : 8;
                    const float* xm = x + size_t(m0) * K;
                    float* om = out + size_t(m0) * N;
                    if (mc == 1)      hipLaunchKernelGGL((k_dense_vec_gemv_1row<QTYPE, 1>), dim3(N), dim3(256), 0, st, w_u8, xm, om, mc, N, K, add_residual);
                    else if (mc <= 4) hipLaunchKernelGGL((k_dense_vec_gemv_1row<QTYPE, 4>), dim3(N), dim3(256), 0, st, w_u8, xm, om, mc, N, K, add_residual);
                    else              hipLaunchKernelGGL((k_dense_vec_gemv_1row<QTYPE, 8>), dim3(N), dim3(256), 0, st, w_u8, xm, om, mc, N, K, add_residual);
                }
            } else {
                const int g4 = (N + 3) / 4;
                for (int m0 = 0; m0 < M; m0 += 8) {
                    const int mc = (M - m0 < 8) ? (M - m0) : 8;
                    const float* xm = x + size_t(m0) * K;
                    float* om = out + size_t(m0) * N;
                    if (mc == 1)      hipLaunchKernelGGL((k_dense_vec_gemv_4row<QTYPE, 1>), dim3(g4), dim3(128), 0, st, w_u8, xm, om, mc, N, K, add_residual);
                    else if (mc <= 4) hipLaunchKernelGGL((k_dense_vec_gemv_4row<QTYPE, 4>), dim3(g4), dim3(128), 0, st, w_u8, xm, om, mc, N, K, add_residual);
                    else              hipLaunchKernelGGL((k_dense_vec_gemv_4row<QTYPE, 8>), dim3(g4), dim3(128), 0, st, w_u8, xm, om, mc, N, K, add_residual);
                }
            }
            return static_cast<int>(hipGetLastError());
        }

        if constexpr (QTYPE == QWEN4_TYPE_Q8_0 || QTYPE == QWEN4_TYPE_Q4_0 ||
                      QTYPE == QWEN4_TYPE_Q5_0 || QTYPE == QWEN4_TYPE_Q5_1 ||
                      QTYPE == QWEN4_TYPE_IQ4_NL) {
            if (K <= 512 && (K & 63) == 0) {
                const int sgrid = (N + 31) / 32;
                for (int m0 = 0; m0 < M; m0 += 8) {
                    const int mc = (M - m0 < 8) ? (M - m0) : 8;
                    const float* xm = x + size_t(m0) * K;
                    float* om = out + size_t(m0) * N;
                    if (mc == 1)      hipLaunchKernelGGL((k_decode_shortk_f32<QTYPE, 1>), dim3(sgrid), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                    else if (mc <= 4) hipLaunchKernelGGL((k_decode_shortk_f32<QTYPE, 4>), dim3(sgrid), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                    else              hipLaunchKernelGGL((k_decode_shortk_f32<QTYPE, 8>), dim3(sgrid), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                }
                return static_cast<int>(hipGetLastError());
            }
        }
        // Deterministic Zero-Atomic Quantized Decode (RPW=1 for N < 1280 -> 64 WGs @ N=512; RPW=2 for N >= 1280!)
        const bool small_n = (N < 1280);
        const int grid_wgs = small_n ? ((N + 7) / 8) : ((N + 15) / 16);
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = (M - m0 < 8) ? (M - m0) : 8;
            const float* xm = x + size_t(m0) * K;
            float* om = out + size_t(m0) * N;
            if (small_n) {
                if (mc == 1)      hipLaunchKernelGGL((k_decode_gemv_m1<QTYPE, 1>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, N, K, row_stride, add_residual);
                else if (mc <= 4) hipLaunchKernelGGL((k_decode_gemv_quant<QTYPE, 4, 1>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                else              hipLaunchKernelGGL((k_decode_gemv_quant<QTYPE, 8, 1>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            } else {
                if (mc == 1)      hipLaunchKernelGGL((k_decode_gemv_m1<QTYPE, 2>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, N, K, row_stride, add_residual);
                else if (mc <= 4) hipLaunchKernelGGL((k_decode_gemv_quant<QTYPE, 4, 2>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
                else              hipLaunchKernelGGL((k_decode_gemv_quant<QTYPE, 8, 2>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, row_stride, add_residual);
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    if constexpr (QTYPE == QWEN4_TYPE_F32) {
        dim3 grid((M + 31) / 32, (N + 31) / 32);
        hipLaunchKernelGGL(k_prefill_f32_exact, grid, dim3(256), 0, st,
            static_cast<const float*>(w), x, out, M, N, K, add_residual);
        return static_cast<int>(hipGetLastError());
    } else {
        dim3 grid((M + 63) / 64, (N + 63) / 64);
        hipLaunchKernelGGL((k_prefill_wmma_quant<QTYPE>), grid, dim3(128), 0, st,
            w_u8, x, out, M, N, K, row_stride, add_residual);
        return static_cast<int>(hipGetLastError());
    }
}

template <int QTYPE>
int launch_lm_argmax_fused_typed(
    const void* w_out,
    const float* x,
    ArgmaxPair* partials,
    int M,
    int V,
    int K,
    size_t row_stride,
    hipStream_t st
) {
    const auto* w_u8 = static_cast<const uint8_t*>(w_out);
    if (M == 1) {
        hipLaunchKernelGGL((k_lm_head_argmax_stage1_quant<QTYPE, 1>),
            dim3(LM_PERSISTENT_WGS), dim3(256), 0, st,
            w_u8, x, partials, M, V, K, row_stride);
    } else if (M <= 4) {
        hipLaunchKernelGGL((k_lm_head_argmax_stage1_quant<QTYPE, 4>),
            dim3(LM_PERSISTENT_WGS), dim3(256), 0, st,
            w_u8, x, partials, M, V, K, row_stride);
    } else {
        hipLaunchKernelGGL((k_lm_head_argmax_stage1_quant<QTYPE, 8>),
            dim3(LM_PERSISTENT_WGS), dim3(256), 0, st,
            w_u8, x, partials, M, V, K, row_stride);
    }
    return static_cast<int>(hipGetLastError());
}

template <int QTYPE>
int launch_moe_gate_up_same_type(
    const void* w_gate,
    const void* w_up,
    const float* x,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    float* h_out,
    int M,
    int N_ff,
    int K,
    int n_experts,
    int top_k,
    size_t row_bytes,
    hipStream_t st
) {
    const int max_u = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    const size_t exp_bytes = size_t(N_ff) * row_bytes;
    dim3 grid((N_ff + 15) / 16, max_u); // 8 waves x 2 rows/wave, zero LDS, zero barriers
    const auto* wg = static_cast<const uint8_t*>(w_gate);
    const auto* wu = static_cast<const uint8_t*>(w_up);

    if (M > 8 && n_experts == 1 && top_k == 1 && QTYPE != QWEN4_TYPE_F32) {
        dim3 sgrid((M + 63) / 64, (N_ff + 63) / 64);
        hipLaunchKernelGGL((k_shexp_gate_up_wmma<QTYPE>), sgrid, dim3(256), 0, st,
            wg, wu, x, h_out, M, N_ff, K, row_bytes);
        return static_cast<int>(hipGetLastError());
    }

    if (M > 8 && (int64_t)M * top_k >= 4LL * n_experts && QTYPE != QWEN4_TYPE_F32) {
        dim3 wgrid((N_ff + 63) / 64, max_u);
        hipLaunchKernelGGL((k_moe_gate_up_wmma_m64_8w<QTYPE>),
            wgrid, dim3(256), 0, st,
            wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
            h_out, N_ff, K, top_k, row_bytes, exp_bytes);
        return static_cast<int>(hipGetLastError());
    }

    if (M == 1) {
        hipLaunchKernelGGL((k_moe_gate_up_reg<QTYPE, 1>),
            grid, dim3(256), 0, st,
            wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
            h_out, N_ff, K, top_k, row_bytes, exp_bytes);
    } else if (M < 8) {
        hipLaunchKernelGGL((k_moe_gate_up_reg<QTYPE, 4>),
            grid, dim3(256), 0, st,
            wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
            h_out, N_ff, K, top_k, row_bytes, exp_bytes);
    } else {
        hipLaunchKernelGGL((k_moe_gate_up_reg<QTYPE, 8>),
            grid, dim3(256), 0, st,
            wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique,
            h_out, N_ff, K, top_k, row_bytes, exp_bytes);
    }
    return static_cast<int>(hipGetLastError());
}

template <int QTYPE>
int launch_moe_down_typed(
    const void* w_down,
    const float* h_in,
    const float* expert_weights,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    float* out_or_tmp,
    bool use_tmp,
    int M,
    int N_out,
    int N_ff,
    int n_experts,
    int top_k,
    size_t row_bytes,
    hipStream_t st
) {
    const int max_u = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    const size_t exp_bytes = size_t(N_out) * row_bytes;
    dim3 grid((N_out + 15) / 16, max_u); // 8 waves x 2 rows/wave, zero LDS, zero barriers
    const auto* wd = static_cast<const uint8_t*>(w_down);

    if (M > 8 && (int64_t)M * top_k >= 4LL * n_experts && QTYPE != QWEN4_TYPE_F32) {
        dim3 wgrid((N_out + 63) / 64, max_u);
        if (M > 1024) {
            if (use_tmp) {
                hipLaunchKernelGGL((k_moe_down_wmma_m64_8w<QTYPE, true>), wgrid, dim3(256), 0, st,
                    wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots,
                    n_unique, out_or_tmp, N_out, N_ff, top_k, row_bytes, exp_bytes);
            } else {
                hipLaunchKernelGGL((k_moe_down_wmma_m64_8w<QTYPE, false>), wgrid, dim3(256), 0, st,
                    wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots,
                    n_unique, out_or_tmp, N_out, N_ff, top_k, row_bytes, exp_bytes);
            }
        } else {
            if (use_tmp) {
                hipLaunchKernelGGL((k_moe_down_wmma_m32_4w<QTYPE, true>), wgrid, dim3(128), 0, st,
                    wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots,
                    n_unique, out_or_tmp, N_out, N_ff, top_k, row_bytes, exp_bytes);
            } else {
                hipLaunchKernelGGL((k_moe_down_wmma_m32_4w<QTYPE, false>), wgrid, dim3(128), 0, st,
                    wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots,
                    n_unique, out_or_tmp, N_out, N_ff, top_k, row_bytes, exp_bytes);
            }
        }
        return static_cast<int>(hipGetLastError());
    }

    // Automatic 16-lane half-wave upgrade for block-32 GGUF down types (100% lane util on K=640!)
    if constexpr (QTYPE == QWEN4_TYPE_Q5_1 || QTYPE == QWEN4_TYPE_Q5_0 ||
                  QTYPE == QWEN4_TYPE_Q4_0 || QTYPE == QWEN4_TYPE_IQ4_NL ||
                  QTYPE == QWEN4_TYPE_Q8_0) {
        if ((N_ff & 31) == 0) {
            dim3 hgrid((N_out + 31) / 32, max_u);
            #define QWEN4_LAUNCH_MOE_DOWN_HW16(CT, UT) \
                hipLaunchKernelGGL((k_moe_down_hw16_gguf<QTYPE, CT, false, UT>), hgrid, dim3(256), 0, st, \
                    wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, \
                    n_unique, out_or_tmp, N_out, N_ff, top_k, row_bytes, exp_bytes)
            if (use_tmp) {
                if (M == 1)     QWEN4_LAUNCH_MOE_DOWN_HW16(1, true);
                else if (M < 8) QWEN4_LAUNCH_MOE_DOWN_HW16(4, true);
                else            QWEN4_LAUNCH_MOE_DOWN_HW16(8, true);
            } else {
                if (M == 1)     QWEN4_LAUNCH_MOE_DOWN_HW16(1, false);
                else if (M < 8) QWEN4_LAUNCH_MOE_DOWN_HW16(4, false);
                else            QWEN4_LAUNCH_MOE_DOWN_HW16(8, false);
            }
            #undef QWEN4_LAUNCH_MOE_DOWN_HW16
            return static_cast<int>(hipGetLastError());
        }
    }

#define QWEN4_LAUNCH_MOE_DOWN_REG(CT, UT) \
    hipLaunchKernelGGL((k_moe_down_reg<QTYPE, CT, UT>), grid, dim3(256), 0, st, \
        wd, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, \
        n_unique, out_or_tmp, N_out, N_ff, top_k, row_bytes, exp_bytes)

    if (use_tmp) {
        if (M == 1)     QWEN4_LAUNCH_MOE_DOWN_REG(1, true);
        else if (M < 8) QWEN4_LAUNCH_MOE_DOWN_REG(4, true);
        else            QWEN4_LAUNCH_MOE_DOWN_REG(8, true);
    } else {
        if (M == 1)     QWEN4_LAUNCH_MOE_DOWN_REG(1, false);
        else if (M < 8) QWEN4_LAUNCH_MOE_DOWN_REG(4, false);
        else            QWEN4_LAUNCH_MOE_DOWN_REG(8, false);
    }
#undef QWEN4_LAUNCH_MOE_DOWN_REG
    return static_cast<int>(hipGetLastError());
}

#define QWEN4_DISPATCH_TYPE(WTYPE, FN, ...) \
    switch (WTYPE) { \
        case QWEN4_TYPE_F32:    return FN<QWEN4_TYPE_F32>(__VA_ARGS__); \
        case QWEN4_TYPE_F16:    return FN<QWEN4_TYPE_F16>(__VA_ARGS__); \
        case QWEN4_TYPE_BF16:   return FN<QWEN4_TYPE_BF16>(__VA_ARGS__); \
        case QWEN4_TYPE_Q4_0:   return FN<QWEN4_TYPE_Q4_0>(__VA_ARGS__); \
        case QWEN4_TYPE_Q5_0:   return FN<QWEN4_TYPE_Q5_0>(__VA_ARGS__); \
        case QWEN4_TYPE_Q5_1:   return FN<QWEN4_TYPE_Q5_1>(__VA_ARGS__); \
        case QWEN4_TYPE_Q8_0:   return FN<QWEN4_TYPE_Q8_0>(__VA_ARGS__); \
        case QWEN4_TYPE_Q4_K:   return FN<QWEN4_TYPE_Q4_K>(__VA_ARGS__); \
        case QWEN4_TYPE_Q5_K:   return FN<QWEN4_TYPE_Q5_K>(__VA_ARGS__); \
        case QWEN4_TYPE_Q6_K:   return FN<QWEN4_TYPE_Q6_K>(__VA_ARGS__); \
        case QWEN4_TYPE_IQ4_NL: return FN<QWEN4_TYPE_IQ4_NL>(__VA_ARGS__); \
        case QWEN4_TYPE_IQ3_S:  return FN<QWEN4_TYPE_IQ3_S>(__VA_ARGS__); \
        case QWEN4_TYPE_IQ4_XS: return FN<QWEN4_TYPE_IQ4_XS>(__VA_ARGS__); \
        default:                return static_cast<int>(hipErrorInvalidValue); \
    }

} // namespace

// ============================================================================
// Extern "C" Public ABI Implementation
// ============================================================================
extern "C" {

int qwen4_type_is_supported(int weight_type) {
    return qwen4_type_block_size(weight_type) > 0 ? 1 : 0;
}

int qwen4_type_block_size(int weight_type) {
    switch (weight_type) {
        case QWEN4_TYPE_F32:
        case QWEN4_TYPE_F16:
        case QWEN4_TYPE_BF16:   return 1;
        case QWEN4_TYPE_Q4_0:
        case QWEN4_TYPE_Q5_0:
        case QWEN4_TYPE_Q5_1:
        case QWEN4_TYPE_Q8_0:
        case QWEN4_TYPE_IQ4_NL: return 32;
        case QWEN4_TYPE_Q4_K:
        case QWEN4_TYPE_Q5_K:
        case QWEN4_TYPE_Q6_K:
        case QWEN4_TYPE_IQ3_S:
        case QWEN4_TYPE_IQ4_XS: return 256;
        default:                return 0;
    }
}

size_t qwen4_type_block_bytes(int weight_type) {
    switch (weight_type) {
        case QWEN4_TYPE_F32:    return 4;
        case QWEN4_TYPE_F16:    return 2;
        case QWEN4_TYPE_BF16:   return 2;
        case QWEN4_TYPE_Q4_0:   return sizeof(block_q4_0);
        case QWEN4_TYPE_Q5_0:   return sizeof(block_q5_0);
        case QWEN4_TYPE_Q5_1:   return sizeof(block_q5_1);
        case QWEN4_TYPE_Q8_0:   return sizeof(block_q8_0);
        case QWEN4_TYPE_Q4_K:   return sizeof(block_q4_K);
        case QWEN4_TYPE_Q5_K:   return sizeof(block_q5_K);
        case QWEN4_TYPE_Q6_K:   return sizeof(block_q6_K);
        case QWEN4_TYPE_IQ4_NL: return sizeof(block_iq4_nl);
        case QWEN4_TYPE_IQ3_S:  return sizeof(block_iq3_s);
        case QWEN4_TYPE_IQ4_XS: return sizeof(block_iq4_xs);
        default:                return 0;
    }
}

size_t qwen4_row_bytes(int weight_type, int K) {
    const int bs = qwen4_type_block_size(weight_type);
    if (bs <= 0 || K <= 0 || (K % bs) != 0) return 0;
    return size_t(K / bs) * qwen4_type_block_bytes(weight_type);
}

size_t qwen4_lm_head_workspace_bytes(int M, int V) {
    (void)V;
    if (M <= 0) return 0;
    return size_t(M) * LM_PERSISTENT_WGS * sizeof(ArgmaxPair);
}

size_t qwen4_moe_router_workspace_bytes(int M, int n_experts) {
    if (M <= 0 || n_experts <= 0) return 0;
    return size_t(M) * size_t(n_experts) * sizeof(float);
}

size_t qwen4_moe_down_workspace_bytes(int M, int N_out, int top_k) {
    if (M <= 0 || N_out <= 0 || top_k <= 0) return 0;
    return size_t(M) * size_t(top_k) * size_t(N_out) * sizeof(float);
}

int qwen4_gemm_f32(
    const void* w,
    int weight_type,
    const float* x,
    float* out,
    int M,
    int N,
    int K,
    int add_residual,
    qwen4_stream_t stream
) {
    if (!w || !x || !out || M <= 0 || N <= 0 || K <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t row_stride = qwen4_row_bytes(weight_type, K);
    if (row_stride == 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    QWEN4_DISPATCH_TYPE(weight_type, launch_gemm_typed, w, x, out, M, N, K, row_stride, add_residual, st);
}

int qwen4_lm_head_logits(
    const void* w_output,
    int weight_type,
    const float* x,
    float* out_logits_opt,
    uint32_t* out_argmax_ids_opt,
    float* out_argmax_vals_opt,
    void* workspace,
    int M,
    int V,
    int K,
    qwen4_stream_t stream
) {
    if (!w_output || !x || M <= 0 || V <= 0 || K <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t row_stride = qwen4_row_bytes(weight_type, K);
    if (row_stride == 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool want_argmax = (out_argmax_ids_opt != nullptr || out_argmax_vals_opt != nullptr);
    if (want_argmax && workspace == nullptr) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (!out_logits_opt && !want_argmax) {
        return 0;
    }

    auto st = reinterpret_cast<hipStream_t>(stream);
    auto* partials = static_cast<ArgmaxPair*>(workspace);

    if (out_logits_opt == nullptr && M <= 8) {
        int rc = 0;
        switch (weight_type) {
            case QWEN4_TYPE_F32:    rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_F32>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_F16:    rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_F16>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_BF16:   rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_BF16>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_Q4_0:   rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_Q4_0>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_Q5_0:   rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_Q5_0>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_Q5_1:   rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_Q5_1>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_Q8_0:   rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_Q8_0>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_Q4_K:   rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_Q4_K>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_Q5_K:   rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_Q5_K>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_Q6_K:   rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_Q6_K>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_IQ4_NL: rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_IQ4_NL>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_IQ3_S:  rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_IQ3_S>(w_output, x, partials, M, V, K, row_stride, st); break;
            case QWEN4_TYPE_IQ4_XS: rc = launch_lm_argmax_fused_typed<QWEN4_TYPE_IQ4_XS>(w_output, x, partials, M, V, K, row_stride, st); break;
            default: return static_cast<int>(hipErrorInvalidValue);
        }
        if (rc != 0) return rc;
        hipLaunchKernelGGL(k_argmax_stage2, dim3(M), dim3(32), 0, st,
            partials, out_argmax_ids_opt, out_argmax_vals_opt, LM_PERSISTENT_WGS);
        return static_cast<int>(hipGetLastError());
    }

    if (out_logits_opt == nullptr) {
        // M > 8 with NULL logits: chunk in blocks of 8 using fused kernel
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = (M - m0 < 8) ? (M - m0) : 8;
            int rc = qwen4_lm_head_logits(
                w_output, weight_type, x + size_t(m0) * K, nullptr,
                out_argmax_ids_opt ? (out_argmax_ids_opt + m0) : nullptr,
                out_argmax_vals_opt ? (out_argmax_vals_opt + m0) : nullptr,
                workspace, mc, V, K, stream);
            if (rc != 0) return rc;
        }
        return 0;
    }

    int rc = qwen4_gemm_f32(w_output, weight_type, x, out_logits_opt, M, V, K, 0, stream);
    if (rc != 0) return rc;

    if (want_argmax) {
        hipLaunchKernelGGL(k_logits_argmax_stage1, dim3(LM_PERSISTENT_WGS, M), dim3(256), 0, st,
            out_logits_opt, partials, V);
        hipLaunchKernelGGL(k_argmax_stage2, dim3(M), dim3(32), 0, st,
            partials, out_argmax_ids_opt, out_argmax_vals_opt, LM_PERSISTENT_WGS);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

int qwen4_moe_router_topk(
    const float* x,
    const void* gate_inp,
    int gate_type,
    int32_t* out_expert_ids,
    float* out_expert_weights,
    int32_t* out_unique_experts,
    int32_t* out_offsets,
    int32_t* out_pair_tokens,
    int32_t* out_pair_slots,
    int32_t* out_n_unique,
    void* workspace,
    int M,
    int K,
    int n_experts,
    int top_k,
    int norm_topk_prob,
    float weights_scale,
    qwen4_stream_t stream
) {
    if (!x || !gate_inp || !out_expert_ids || !out_expert_weights || !workspace ||
        M <= 0 || K <= 0 || n_experts <= 0 || n_experts > 512 || top_k <= 0 || top_k > 16 || top_k > n_experts) {
        return static_cast<int>(hipErrorInvalidValue);
    }

    auto st = reinterpret_cast<hipStream_t>(stream);
    auto* router_logits = static_cast<float*>(workspace);

    int rc = qwen4_gemm_f32(gate_inp, gate_type, x, router_logits, M, n_experts, K, 0, stream);
    if (rc != 0) return rc;

    const bool want_sched = (out_unique_experts && out_offsets && out_pair_tokens && out_pair_slots && out_n_unique);
    const bool fuse_m1    = (M == 1 && want_sched);

    hipLaunchKernelGGL(k_moe_softmax_topk, dim3(M), dim3(256), 0, st,
        router_logits, out_expert_ids, out_expert_weights,
        fuse_m1 ? out_unique_experts : nullptr,
        fuse_m1 ? out_offsets : nullptr,
        fuse_m1 ? out_pair_tokens : nullptr,
        fuse_m1 ? out_pair_slots : nullptr,
        fuse_m1 ? out_n_unique : nullptr,
        n_experts, top_k, norm_topk_prob, weights_scale);
    rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;

    if (want_sched && !fuse_m1) {
        hipLaunchKernelGGL(k_moe_build_schedule, dim3(1), dim3(512), 0, st,
            out_expert_ids, out_unique_experts, out_offsets,
            out_pair_tokens, out_pair_slots, out_n_unique,
            M, n_experts, top_k);
        rc = static_cast<int>(hipGetLastError());
    }
    return rc;
}

int qwen4_moe_gate_up_swiglu(
    const void* w_gate_exps,
    int gate_type,
    const void* w_up_exps,
    int up_type,
    const float* x,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    float* h_out,
    int M,
    int N_ff,
    int K,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
) {
    if (!w_gate_exps || !w_up_exps || !x || !unique_experts || !offsets ||
        !pair_tokens || !pair_slots || !n_unique || !h_out ||
        M <= 0 || N_ff <= 0 || K <= 0 || n_experts <= 0 || top_k <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (gate_type != up_type) {
        // In all GGUFs gate_exps and up_exps share a single quant type per layer.
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t row_bytes = qwen4_row_bytes(gate_type, K);
    if (row_bytes == 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    QWEN4_DISPATCH_TYPE(gate_type, launch_moe_gate_up_same_type,
        w_gate_exps, w_up_exps, x, unique_experts, offsets, pair_tokens, pair_slots,
        n_unique, h_out, M, N_ff, K, n_experts, top_k, row_bytes, st);
}

int qwen4_moe_down_accum(
    const void* w_down_exps,
    int down_type,
    const float* h_in,
    const float* expert_weights,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    const float* x_opt,
    const void* w_shexp_gate_opt,
    int shexp_gate_type,
    const float* shexp_out_opt,
    float* out,
    void* workspace_opt,
    int M,
    int N_out,
    int N_ff,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
) {
    if (!w_down_exps || !h_in || !expert_weights || !unique_experts || !offsets ||
        !pair_tokens || !pair_slots || !n_unique || !out ||
        M <= 0 || N_out <= 0 || N_ff <= 0 || n_experts <= 0 || top_k <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t row_bytes = qwen4_row_bytes(down_type, N_ff);
    if (row_bytes == 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    const bool use_tmp = (workspace_opt != nullptr);
    float* proj_dst = use_tmp ? static_cast<float*>(workspace_opt) : out;

    if (!use_tmp) {
        hipError_t zrc = hipMemsetAsync(out, 0, size_t(M) * size_t(N_out) * sizeof(float), st);
        if (zrc != hipSuccess) return static_cast<int>(zrc);
    }

    int rc = 0;
    switch (down_type) {
        case QWEN4_TYPE_F32:    rc = launch_moe_down_typed<QWEN4_TYPE_F32>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_F16:    rc = launch_moe_down_typed<QWEN4_TYPE_F16>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_BF16:   rc = launch_moe_down_typed<QWEN4_TYPE_BF16>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_Q4_0:   rc = launch_moe_down_typed<QWEN4_TYPE_Q4_0>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_Q5_0:   rc = launch_moe_down_typed<QWEN4_TYPE_Q5_0>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_Q5_1:   rc = launch_moe_down_typed<QWEN4_TYPE_Q5_1>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_Q8_0:   rc = launch_moe_down_typed<QWEN4_TYPE_Q8_0>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_Q4_K:   rc = launch_moe_down_typed<QWEN4_TYPE_Q4_K>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_Q5_K:   rc = launch_moe_down_typed<QWEN4_TYPE_Q5_K>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_Q6_K:   rc = launch_moe_down_typed<QWEN4_TYPE_Q6_K>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_IQ4_NL: rc = launch_moe_down_typed<QWEN4_TYPE_IQ4_NL>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_IQ3_S:  rc = launch_moe_down_typed<QWEN4_TYPE_IQ3_S>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        case QWEN4_TYPE_IQ4_XS: rc = launch_moe_down_typed<QWEN4_TYPE_IQ4_XS>(w_down_exps, h_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, proj_dst, use_tmp, M, N_out, N_ff, n_experts, top_k, row_bytes, st); break;
        default: return static_cast<int>(hipErrorInvalidValue);
    }
    if (rc != 0) return rc;

    if (use_tmp || shexp_out_opt != nullptr) {
        if (M > 8) {
            hipLaunchKernelGGL(k_moe_reduce_and_shexp_prefill, dim3(M), dim3(256), 0, st,
                use_tmp ? static_cast<const float*>(workspace_opt) : nullptr,
                x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt,
                out, N_out, top_k);
        } else {
            hipLaunchKernelGGL(k_moe_reduce_and_shexp, dim3((N_out + 255) / 256, M), dim3(256), 0, st,
                use_tmp ? static_cast<const float*>(workspace_opt) : nullptr,
                x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt,
                out, N_out, top_k);
        }
        rc = static_cast<int>(hipGetLastError());
    }
    return rc;
}

size_t qwen4_q8_1_row_bytes(int K) {
    if (K <= 0 || (K & 31) != 0) return 0;
    return size_t(K / 32) * sizeof(block_q8_1_fast);
}

int qwen4_quantize_x_q8_1(
    const float* x_f32,
    void* x_q8_1,
    int M,
    int K,
    qwen4_stream_t stream
) {
    if (!x_f32 || !x_q8_1 || M <= 0 || K <= 0 || (K & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t total_blks = size_t(M) * (K / 32);
    hipLaunchKernelGGL(k_q4_quantize_x_q8_1,
        dim3(static_cast<unsigned int>((total_blks + 7) / 8)), dim3(256), 0,
        reinterpret_cast<hipStream_t>(stream),
        x_f32, static_cast<block_q8_1_fast*>(x_q8_1), M, K);
    return static_cast<int>(hipGetLastError());
}

int qwen4_gemm_q8_1(
    const void* w,
    int weight_type,
    const void* x_q8_1,
    float* out,
    int M,
    int N,
    int K,
    int add_residual,
    qwen4_stream_t stream
) {
    if (!w || !x_q8_1 || !out || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t rb = qwen4_row_bytes(weight_type, K);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);

    auto st = reinterpret_cast<hipStream_t>(stream);
    const auto* w_u8 = static_cast<const uint8_t*>(w);
    const auto* xq_all = static_cast<const block_q8_1_fast*>(x_q8_1);
    const size_t n_blks_row = size_t(K / 32);

    const bool use_shortk = (K <= 512 && (K & 63) == 0 &&
        (weight_type == QWEN4_TYPE_Q8_0 || weight_type == QWEN4_TYPE_Q4_0 ||
         weight_type == QWEN4_TYPE_Q5_0 || weight_type == QWEN4_TYPE_Q5_1 ||
         weight_type == QWEN4_TYPE_IQ4_NL));
    const bool small_n = (N < 1280);
    const int base_wgs = (N + 31) / 32;
    const int grid_wgs = small_n ? ((N + 7) / 8) : base_wgs;

    #define LAUNCH_Q8_1_TYPE(QT) do { \
        for (int m0 = 0; m0 < M; m0 += 8) { \
            const int mc = (M - m0 < 8) ? (M - m0) : 8; \
            const block_q8_1_fast* xm = xq_all + size_t(m0) * n_blks_row; \
            float* om = out + size_t(m0) * N; \
            if constexpr (QT == QWEN4_TYPE_Q8_0 || QT == QWEN4_TYPE_Q4_0 || QT == QWEN4_TYPE_Q5_0 || QT == QWEN4_TYPE_Q5_1 || QT == QWEN4_TYPE_IQ4_NL) { \
                if (use_shortk) { \
                    if (mc == 1)      hipLaunchKernelGGL((k_q4_gemm_q8_1_shortk<QT, 1>), dim3(base_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, rb, add_residual); \
                    else if (mc <= 4) hipLaunchKernelGGL((k_q4_gemm_q8_1_shortk<QT, 4>), dim3(base_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, rb, add_residual); \
                    else              hipLaunchKernelGGL((k_q4_gemm_q8_1_shortk<QT, 8>), dim3(base_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, rb, add_residual); \
                    continue; \
                } \
            } \
            if (small_n) { \
                if (mc == 1)      hipLaunchKernelGGL((k_q4_gemm_q8_1_sudot4<QT, 1, 1>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, rb, add_residual); \
                else if (mc <= 4) hipLaunchKernelGGL((k_q4_gemm_q8_1_sudot4<QT, 4, 1>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, rb, add_residual); \
                else              hipLaunchKernelGGL((k_q4_gemm_q8_1_sudot4<QT, 8, 1>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, rb, add_residual); \
            } else { \
                if (mc == 1)      hipLaunchKernelGGL((k_q4_gemm_q8_1_sudot4<QT, 1, 4>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, rb, add_residual); \
                else if (mc <= 4) hipLaunchKernelGGL((k_q4_gemm_q8_1_sudot4<QT, 4, 4>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, rb, add_residual); \
                else              hipLaunchKernelGGL((k_q4_gemm_q8_1_sudot4<QT, 8, 4>), dim3(grid_wgs), dim3(256), 0, st, w_u8, xm, om, mc, N, K, rb, add_residual); \
            } \
        } \
        return static_cast<int>(hipGetLastError()); \
    } while (0)

    switch (weight_type) {
        case QWEN4_TYPE_Q8_0:   LAUNCH_Q8_1_TYPE(QWEN4_TYPE_Q8_0);
        case QWEN4_TYPE_Q4_0:   LAUNCH_Q8_1_TYPE(QWEN4_TYPE_Q4_0);
        case QWEN4_TYPE_Q5_0:   LAUNCH_Q8_1_TYPE(QWEN4_TYPE_Q5_0);
        case QWEN4_TYPE_Q5_1:   LAUNCH_Q8_1_TYPE(QWEN4_TYPE_Q5_1);
        case QWEN4_TYPE_Q4_K:   LAUNCH_Q8_1_TYPE(QWEN4_TYPE_Q4_K);
        case QWEN4_TYPE_Q5_K:   LAUNCH_Q8_1_TYPE(QWEN4_TYPE_Q5_K);
        case QWEN4_TYPE_IQ4_NL: LAUNCH_Q8_1_TYPE(QWEN4_TYPE_IQ4_NL);
        case QWEN4_TYPE_IQ4_XS: LAUNCH_Q8_1_TYPE(QWEN4_TYPE_IQ4_XS);
        default:                return static_cast<int>(hipErrorInvalidValue);
    }
    #undef LAUNCH_Q8_1_TYPE
}

size_t qwen4_moe_h_q8_1_bytes(int M, int N_ff, int top_k) {
    if (M <= 0 || N_ff <= 0 || (N_ff & 31) != 0 || top_k <= 0) return 0;
    return size_t(M) * size_t(top_k) * qwen4_q8_1_row_bytes(N_ff);
}

int qwen4_moe_gate_up_swiglu_to_q8_1(
    const void* w_gate_exps,
    int gate_type,
    const void* w_up_exps,
    int up_type,
    const float* x,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    void* h_q8_1_out,
    int M,
    int N_ff,
    int K,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
) {
    if (!w_gate_exps || !w_up_exps || !x || !unique_experts || !offsets ||
        !pair_tokens || !pair_slots || !n_unique || !h_q8_1_out ||
        gate_type != up_type || M <= 0 || N_ff <= 0 || (N_ff & 31) != 0 ||
        K <= 0 || n_experts <= 0 || top_k <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t rb = qwen4_row_bytes(gate_type, K);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);

    const size_t eb = size_t(N_ff) * rb;
    const int max_u = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    dim3 grid((N_ff + 31) / 32, max_u);
    auto st = reinterpret_cast<hipStream_t>(stream);
    const auto* wg = static_cast<const uint8_t*>(w_gate_exps);
    const auto* wu = static_cast<const uint8_t*>(w_up_exps);
    auto*       hq = static_cast<block_q8_1_fast*>(h_q8_1_out);

    #define LAUNCH_GGUF_GU_Q8(QT) do { \
        if (M == 1) hipLaunchKernelGGL((k_moe_gate_up_to_q8_1<QT, 1>), grid, dim3(256), 0, st, wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique, hq, N_ff, K, top_k, rb, eb); \
        else        hipLaunchKernelGGL((k_moe_gate_up_to_q8_1<QT, 4>), grid, dim3(256), 0, st, wg, wu, x, unique_experts, offsets, pair_tokens, pair_slots, n_unique, hq, N_ff, K, top_k, rb, eb); \
        return static_cast<int>(hipGetLastError()); \
    } while (0)

    switch (gate_type) {
        case QWEN4_TYPE_F32:    LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_F32);
        case QWEN4_TYPE_F16:    LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_F16);
        case QWEN4_TYPE_BF16:   LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_BF16);
        case QWEN4_TYPE_Q4_0:   LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_Q4_0);
        case QWEN4_TYPE_Q5_0:   LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_Q5_0);
        case QWEN4_TYPE_Q5_1:   LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_Q5_1);
        case QWEN4_TYPE_Q8_0:   LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_Q8_0);
        case QWEN4_TYPE_Q4_K:   LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_Q4_K);
        case QWEN4_TYPE_Q5_K:   LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_Q5_K);
        case QWEN4_TYPE_Q6_K:   LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_Q6_K);
        case QWEN4_TYPE_IQ4_NL: LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_IQ4_NL);
        case QWEN4_TYPE_IQ3_S:  LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_IQ3_S);
        case QWEN4_TYPE_IQ4_XS: LAUNCH_GGUF_GU_Q8(QWEN4_TYPE_IQ4_XS);
        default:                return static_cast<int>(hipErrorInvalidValue);
    }
    #undef LAUNCH_GGUF_GU_Q8
}

int qwen4_moe_down_accum_q8_1(
    const void* w_down_exps,
    int down_type,
    const void* h_q8_1_in,
    const float* expert_weights,
    const int32_t* unique_experts,
    const int32_t* offsets,
    const int32_t* pair_tokens,
    const int32_t* pair_slots,
    const int32_t* n_unique,
    const float* x_opt,
    const void* w_shexp_gate_opt,
    int shexp_gate_type,
    const float* shexp_out_opt,
    float* out,
    void* workspace_opt,
    int M,
    int N_out,
    int N_ff,
    int n_experts,
    int top_k,
    qwen4_stream_t stream
) {
    if (!w_down_exps || !h_q8_1_in || !expert_weights || !unique_experts || !offsets ||
        !pair_tokens || !pair_slots || !n_unique || !out ||
        M <= 0 || N_out <= 0 || N_ff <= 0 || (N_ff & 31) != 0 || n_experts <= 0 || top_k <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t rb = qwen4_row_bytes(down_type, N_ff);
    if (rb == 0) return static_cast<int>(hipErrorInvalidValue);

    auto st = reinterpret_cast<hipStream_t>(stream);
    const bool use_tmp = (workspace_opt != nullptr);
    float* target = use_tmp ? static_cast<float*>(workspace_opt) : out;
    if (!use_tmp) {
        hipError_t e = hipMemsetAsync(out, 0, size_t(M) * N_out * sizeof(float), st);
        if (e != hipSuccess) return static_cast<int>(e);
    }

    const size_t eb = size_t(N_out) * rb;
    const int max_u = (M * top_k < n_experts) ? (M * top_k) : n_experts;
    dim3 hgrid((N_out + 31) / 32, max_u);
    const auto* wd = static_cast<const uint8_t*>(w_down_exps);

    #define LAUNCH_GGUF_DN_Q8(QT) do { \
        if (use_tmp) { \
            if (M == 1)     hipLaunchKernelGGL((k_moe_down_hw16_gguf<QT, 1, true, true>),  hgrid, dim3(256), 0, st, wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, N_out, N_ff, top_k, rb, eb); \
            else if (M < 8) hipLaunchKernelGGL((k_moe_down_hw16_gguf<QT, 4, true, true>),  hgrid, dim3(256), 0, st, wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, N_out, N_ff, top_k, rb, eb); \
            else            hipLaunchKernelGGL((k_moe_down_hw16_gguf<QT, 8, true, true>),  hgrid, dim3(256), 0, st, wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, N_out, N_ff, top_k, rb, eb); \
        } else { \
            if (M == 1)     hipLaunchKernelGGL((k_moe_down_hw16_gguf<QT, 1, true, false>), hgrid, dim3(256), 0, st, wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, N_out, N_ff, top_k, rb, eb); \
            else if (M < 8) hipLaunchKernelGGL((k_moe_down_hw16_gguf<QT, 4, true, false>), hgrid, dim3(256), 0, st, wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, N_out, N_ff, top_k, rb, eb); \
            else            hipLaunchKernelGGL((k_moe_down_hw16_gguf<QT, 8, true, false>), hgrid, dim3(256), 0, st, wd, h_q8_1_in, expert_weights, unique_experts, offsets, pair_tokens, pair_slots, n_unique, target, N_out, N_ff, top_k, rb, eb); \
        } \
    } while (0)

    switch (down_type) {
        case QWEN4_TYPE_Q5_1:   LAUNCH_GGUF_DN_Q8(QWEN4_TYPE_Q5_1);   break;
        case QWEN4_TYPE_Q5_0:   LAUNCH_GGUF_DN_Q8(QWEN4_TYPE_Q5_0);   break;
        case QWEN4_TYPE_Q4_0:   LAUNCH_GGUF_DN_Q8(QWEN4_TYPE_Q4_0);   break;
        case QWEN4_TYPE_IQ4_NL: LAUNCH_GGUF_DN_Q8(QWEN4_TYPE_IQ4_NL); break;
        case QWEN4_TYPE_Q8_0:   LAUNCH_GGUF_DN_Q8(QWEN4_TYPE_Q8_0);   break;
        default:                return static_cast<int>(hipErrorInvalidValue);
    }
    #undef LAUNCH_GGUF_DN_Q8

    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    if (use_tmp || shexp_out_opt != nullptr) {
        hipLaunchKernelGGL(k_moe_reduce_and_shexp, dim3((N_out + 255) / 256, M), dim3(256), 0, st,
            use_tmp ? static_cast<const float*>(workspace_opt) : nullptr,
            x_opt, w_shexp_gate_opt, shexp_gate_type, shexp_out_opt,
            out, N_out, top_k);
        return static_cast<int>(hipGetLastError());
    }
    return 0;
}

} // extern "C"
