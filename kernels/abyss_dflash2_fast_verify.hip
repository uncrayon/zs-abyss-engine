#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};

struct __attribute__((packed)) block_q8_1 {
    uint16_t d;
    uint16_t s;
    int32_t qs[8];
};

static_assert(sizeof(block_q8_0) == 34 && sizeof(block_q8_1) == 36);


// Use the target GEMM's Q8_1 quantizer, including its rounding and packet layout.
__global__ void kernel_quantize_f32_q8_1(const float *, block_q8_1 *, int, int);

namespace {
__device__ __forceinline__ float fp16_to_fp32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float wave32_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor(value, offset, 32);
    }
    return value;
}

// Stock projects with fma(scale, sum, +0). A plain multiply can return
// negative zero for a zero channel and a negative per-tensor scale.
__device__ __forceinline__ float scale_no_bias(float sum, float scale) {
    float value = 0.0f;
#if defined(__gfx1151__)
    asm("v_fma_f32 %0, %1, %2, 0" : "=v"(value) : "v"(scale), "v"(sum));
#endif
    return value;
}

// One wave stages each of the eight token packets. Each wave projects two
// weight rows. The weight loads are independent of the workgroup barrier.
struct Projection {
    const block_q8_0 *weights;
    float *out;
    float scale;
    int n;
};
static_assert(sizeof(Projection) == 24);
struct Group { Projection p[4]; };

template<int Count>
__global__ __launch_bounds__(256) void projections_m8(
    Group group, const block_q8_1 *__restrict__ activations, int k
) {
    int row_base = int(blockIdx.x) * 16;
    Projection p = group.p[0];
    #pragma unroll
    for (int i = 1; i < Count; ++i) {
        if (row_base >= p.n) {
            row_base -= p.n;
            p = group.p[i];
        } else {
            break;
        }
    }
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = row_base + 2 * wave, n = p.n;
    const int blocks = (Count == 1 ? k : 5120) / 32;
    const auto *weights = p.weights;
    float *output = p.out;
    const auto *row0 = weights + size_t(row) * blocks;
    const auto *row1 = row0 + blocks;
    __shared__ int32_t tile[8][9][32];
    float sum0[8] = {}, sum1[8] = {};
    for (int block = lane; block < blocks; block += 32) {
        const auto &a = activations[size_t(wave) * blocks + block];
        int32_t aw[9];
        __builtin_memcpy(aw, &a, sizeof(aw));
        const auto &w0 = row0[block], &w1 = row1[block];
        int32_t words0[8], words1[8];
        __builtin_memcpy(words0, w0.qs, sizeof(words0));
        __builtin_memcpy(words1, w1.qs, sizeof(words1));
        const float s0 = fp16_to_fp32(w0.d), s1 = fp16_to_fp32(w1.d);

        #pragma unroll
        for (int j = 0; j < 9; ++j) tile[wave][j][lane] = aw[j];
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float sa = fp16_to_fp32(uint16_t(tile[t][0][lane]));
            int32_t d0 = 0, d1 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
#if defined(__gfx1151__)
                const auto word = tile[t][j+1][lane];
                d0 = __builtin_amdgcn_sudot4(true, words0[j], true, word, d0, false);
                d1 = __builtin_amdgcn_sudot4(true, words1[j], true, word, d1, false);
#endif
            }
            sum0[t] += (s0 * sa) * float(d0);
            sum1[t] += (s1 * sa) * float(d1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float val0 = scale_no_bias(wave32_sum(sum0[t]), p.scale);
        const float val1 = scale_no_bias(wave32_sum(sum1[t]), p.scale);
        if (!lane) {
            auto *dst = output + size_t(t)*n + row;
            dst[0] = val0;
            dst[1] = val1;
        }
    }
}


__device__ __forceinline__ float lane_zero_sum(float value) {
    value += __shfl_xor(value, 16, 32);
#if defined(__gfx1151__)
#define UPPER(distance) asm("v_add_f32_dpp %0, %1, %1 row_shl:" #distance " row_mask:0xf bank_mask:0xf" : "=v"(value) : "v"(value))
    UPPER(8);
    UPPER(4);
    UPPER(2);
    UPPER(1);
#undef UPPER
#endif
    return value;
}
// Each of 32 waves produces one FFN channel. A token wave then packs
// the 32 SwiGLU outputs into one Q8_1 block for the down projection.
__global__ __launch_bounds__(1024) void ffn_gate_up_m8(
    const block_q8_0 *__restrict__ gate, const block_q8_0 *__restrict__ up,
    const block_q8_1 *__restrict__ input, void *__restrict__ output,
    float gate_scale, float up_scale
) {
    constexpr int Rows = 32, n = 17408, blocks = 5120 / 32;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = blockIdx.x * Rows + wave;
    __shared__ int32_t tile[8][9][32];
    __shared__ float gates[8][Rows + 1], ups[8][Rows + 1];
    float g[8] = {}, u[8] = {};
    for (int b = lane; b < blocks; b += 32) {
        const auto &wg = gate[row * blocks + b], &wu = up[row * blocks + b];
        int32_t gw[8], uw[8];
        __builtin_memcpy(gw, wg.qs, sizeof(gw));
        __builtin_memcpy(uw, wu.qs, sizeof(uw));
        const float sg = fp16_to_fp32(wg.d), su = fp16_to_fp32(wu.d);
        if (wave < 8) {
            int32_t packet[9];
            __builtin_memcpy(packet, &input[wave * blocks + b], sizeof(packet));
            #pragma unroll
            for (int j = 0; j < 9; ++j) tile[wave][j][lane] = packet[j];
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float sa = fp16_to_fp32(uint16_t(tile[t][0][lane]));
            int32_t dg = 0, du = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
#if defined(__gfx1151__)
                const int32_t a = tile[t][j+1][lane];
                dg = __builtin_amdgcn_sudot4(true, gw[j], true, a, dg, false);
                du = __builtin_amdgcn_sudot4(true, uw[j], true, a, du, false);
#endif
            }
            g[t] += (sg * sa) * float(dg);
            u[t] += (su * sa) * float(du);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float gate_v = scale_no_bias(lane_zero_sum(g[t]), gate_scale);
        const float up_v = scale_no_bias(lane_zero_sum(u[t]), up_scale);
        if (lane == 0) {
            gates[t][wave] = gate_v;
            ups[t][wave] = up_v;
        }
    }
    __syncthreads();
    if (wave < 8) {
        const float gate_v = gates[wave][lane];
        const float up_v = ups[wave][lane];
        const float v = (gate_v / (1.0f + expf(-gate_v))) * up_v;
        float amax = fabsf(v);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(v * id)));
        auto &packet = static_cast<block_q8_1 *>(output)[wave * (n / 32) + blockIdx.x];
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            packed |= uint32_t(__shfl(q, (lane & ~3) + j, 32) & 255) << (8 * j);
        const float sum_q = wave32_sum(float(q));
        if ((lane & 3) == 0) packet.qs[lane >> 2] = packed;
        if (lane == 0) {
            packet.d = __half_as_ushort(__float2half(d));
            packet.s = __half_as_ushort(__float2half(d * sum_q));
        }
    }
}

hipError_t quantize_m8(const float *input, block_q8_1 *scratch, int k) {
    hipLaunchKernelGGL(kernel_quantize_f32_q8_1, dim3(k / 32, 8), dim3(32), 0, 0,
                       input, scratch, k / 32, 8);
    return hipGetLastError();
}

template<int Count>
hipError_t project_group(Group group, const block_q8_1 *quantized, int k) {
    int tiles = 0;
    for (int i = 0; i < Count; ++i) tiles += group.p[i].n / 16;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(projections_m8<Count>), dim3(tiles), dim3(256),
                       0, 0, group, quantized, k);
    return hipGetLastError();
}
} // namespace

extern "C" int abyss_dflash2_fast_verify_available() {
#ifdef ABYSS_BUILD_GFX1151
    return 1;
#else
    return 0;
#endif
}

// The caller supplies exactly eight activation rows and K/32 Q8_1 blocks per row.
extern "C" int abyss_dflash2_q8_project_m8(const block_q8_0 *weights, const float *input,
    block_q8_1 *scratch, float *out, float scale, int k, int n) {
    if (!abyss_dflash2_fast_verify_available()) return hipErrorNotSupported;
    if (!((k == 5120 && (n == 17408 || n == 248320)) ||
          ((k == 17408 || k == 6144) && n == 5120))) return hipErrorInvalidValue;
    const auto status = quantize_m8(input, scratch, k);
    if (status != hipSuccess) return status;
    Group group{};
    group.p[0] = {weights, out, scale, n};
    return project_group<1>(group, scratch, k);
}

extern "C" int abyss_dflash2_q8_group_m8(const float *input, block_q8_1 *scratch,
    const Projection *p, size_t count) {
    if (!abyss_dflash2_fast_verify_available()) return hipErrorNotSupported;
    if (!((count == 3 && p[0].n == 12288 && p[1].n == 1024 && p[2].n == 1024) ||
          (count == 4 && p[0].n == 10240 && p[1].n == 6144 && p[2].n == 48 && p[3].n == 48)))
        return hipErrorInvalidValue;
    Group group{};
    for (size_t i = 0; i < count; ++i) group.p[i] = p[i];
    const auto status = quantize_m8(input, scratch, 5120);
    if (status != hipSuccess) return status;
    return count == 3 ? project_group<3>(group, scratch, 5120) : project_group<4>(group, scratch, 5120);
}

extern "C" int abyss_dflash2_q8_ffn_m8(const block_q8_0 *gate, const block_q8_0 *up,
    const block_q8_0 *down, const float *input, block_q8_1 *scratch, block_q8_1 *activated,
    float *out, float gs, float us, float ds) {
    if (!abyss_dflash2_fast_verify_available()) return hipErrorNotSupported;
    auto status = quantize_m8(input, scratch, 5120);
    if (status != hipSuccess) return status;
    hipLaunchKernelGGL(ffn_gate_up_m8, dim3(17408 / 32), dim3(1024), 0, 0,
                       gate, up, scratch, activated, gs, us);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    Group group{};
    group.p[0] = {down, out, ds, 5120};
    return project_group<1>(group, activated, 17408);
}
