#include <hip/hip_runtime.h>
#include <cfloat>
#include <climits>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int Dim = 256;
constexpr int Wave = 32;
constexpr int Waves = Dim / Wave;
constexpr int HeaderBytes = 8;
constexpr int KeyCodeBytes = 96;
constexpr int KeySignBytes = 32;
constexpr int ValueCodeBytes = 128;
constexpr int RowBytes = HeaderBytes + ValueCodeBytes;
constexpr int KLevels = 0;
constexpr int KCuts = 8;
constexpr int VLevels = 15;
constexpr int VCuts = 31;
constexpr int D1 = 46;
constexpr int D2 = D1 + Dim;
constexpr int S = D2 + Dim;
constexpr float InvSqrtDim = 1.0f / 16.0f;
constexpr float QjlScale = 1.2533141373155003f / Dim;
static_assert(RowBytes == 136 && HeaderBytes + KeyCodeBytes + KeySignBytes == RowBytes);
static_assert(S + Dim * Dim == 66094);

struct Pair {
    float first;
    float second;
};

__device__ __forceinline__ void write_f32_le(uint8_t* out, float value) {
    const uint32_t bits = __float_as_uint(value);
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = static_cast<uint8_t>(bits >> (8 * i));
}

__device__ __forceinline__ float read_f32_le(const uint8_t* in) {
    uint32_t bits = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) bits |= uint32_t(in[i]) << (8 * i);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float wave_sum(float value) {
    #pragma unroll
    for (int distance = Wave / 2; distance > 0; distance >>= 1) {
        value += __shfl_xor(value, distance, Wave);
    }
    return value;
}

__device__ __forceinline__ void submit_partials(Pair value, Pair* partials, int d) {
    const Pair subtotal{wave_sum(value.first), wave_sum(value.second)};
    if (d % Wave == 0) partials[d / Wave] = subtotal;
    __syncthreads();
}

__device__ __forceinline__ Pair sum_partials(const Pair* partials) {
    Pair result{};
    #pragma unroll
    for (int wave = 0; wave < Waves; ++wave) {
        result.first += partials[wave].first;
        result.second += partials[wave].second;
    }
    return result;
}

// Eight ping-pong stages leave the unnormalized result back in input.
__device__ __forceinline__ void hadamard(float* input, float* temp, int d) {
    #pragma unroll
    for (int stride = 1; stride < Dim; stride <<= 1) {
        const float self = input[d];
        const float peer = input[d ^ stride];
        temp[d] = (d & stride) ? peer - self : self + peer;
        __syncthreads();
        float* previous = input;
        input = temp;
        temp = previous;
    }
}

__device__ __forceinline__ void rotate(
    float x, float* vector, float* temp, const float* params, int d
) {
    vector[d] = x * params[D1 + d];
    __syncthreads();
    hadamard(vector, temp, d);
    vector[d] = vector[d] * InvSqrtDim * params[D2 + d];
    __syncthreads();
    hadamard(vector, temp, d);
    vector[d] *= InvSqrtDim;
    __syncthreads();
}

__device__ __forceinline__ float inverse_rotate(
    float x, float* vector, float* temp, const float* params, int d
) {
    vector[d] = x;
    __syncthreads();
    hadamard(vector, temp, d);
    vector[d] = vector[d] * InvSqrtDim * params[D2 + d];
    __syncthreads();
    hadamard(vector, temp, d);
    return vector[d] * InvSqrtDim * params[D1 + d];
}

// Each wave reads contiguous spans of one projection row. The completed
// projection stays in shared memory while the attention block scores its keys.
__device__ __forceinline__ void project(
    const float* input, const float* matrix, float* output, int d
) {
    const int lane = d % Wave;
    for (int row = d / Wave; row < Dim; row += Waves) {
        float sum = 0.0f;
        #pragma unroll
        for (int off = lane; off < Dim; off += Wave) {
            sum = fmaf(matrix[row * Dim + off], input[off], sum);
        }
        sum = wave_sum(sum);
        if (lane == 0) output[row] = sum;
    }
    __syncthreads();
}

template<int NumCuts>
__device__ __forceinline__ uint32_t quantize(float x, const float* cuts) {
    uint32_t code = 0;
    #pragma unroll
    for (int i = 0; i < NumCuts; ++i) code += x > cuts[i];
    return code;
}

__device__ __forceinline__ uint32_t key_code(const uint8_t* row, int d) {
    const uint8_t* group = row + HeaderBytes + (d / 8) * 3;
    const uint32_t packed = uint32_t(group[0]) | (uint32_t(group[1]) << 8) | (uint32_t(group[2]) << 16);
    return (packed >> ((d % 8) * 3)) & 7u;
}

__global__ __launch_bounds__(Dim) void turboquant_append(
    const float* __restrict__ k, const float* __restrict__ v,
    uint8_t* __restrict__ kcache, uint8_t* __restrict__ vcache,
    const float* __restrict__ params, int n_head_kv, int base_n_past
) {
    const int d = threadIdx.x;
    const size_t in_row = size_t(blockIdx.y) * n_head_kv + blockIdx.x;
    const size_t cache_row = (size_t(base_n_past) + blockIdx.y) * n_head_kv + blockIdx.x;
    uint8_t* target_k = kcache + cache_row * RowBytes;
    uint8_t* target_v = vcache + cache_row * RowBytes;
    const float kd = k[in_row * Dim + d];
    const float vd = v[in_row * Dim + d];

    __shared__ float vector[Dim], temp[Dim], projection[Dim];
    __shared__ uint32_t codes[Dim];
    __shared__ Pair partials[Waves];
    __shared__ float k_norm, v_norm;
    submit_partials({kd * kd, vd * vd}, partials, d);
    if (d == 0) {
        const Pair squares = sum_partials(partials);
        k_norm = sqrtf(squares.first);
        v_norm = sqrtf(squares.second);
    }
    __syncthreads();

    if (k_norm == 0.0f) {
        if (d < RowBytes) target_k[d] = 0;
    } else {
        rotate(kd / k_norm, vector, temp, params, d);
        const float rotated = vector[d];
        const uint32_t code = quantize<7>(rotated * 16.0f, params + KCuts);
        const float residual = rotated - params[KLevels + code] * InvSqrtDim;
        codes[d] = code;
        vector[d] = residual;
        submit_partials({residual * residual, 0.0f}, partials, d);
        if (d == 0) {
            write_f32_le(target_k, k_norm);
            write_f32_le(target_k + 4, sqrtf(sum_partials(partials).first) * k_norm);
        }
        project(vector, params + S, projection, d);
        if (d < Dim / 8) {
            uint32_t packed_codes = 0;
            uint32_t packed_signs = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int pos = d * 8 + i;
                packed_codes |= codes[pos] << (3 * i);
                packed_signs |= uint32_t(projection[pos] >= 0.0f) << i;
            }
            uint8_t* group = target_k + HeaderBytes + d * 3;
            group[0] = static_cast<uint8_t>(packed_codes);
            group[1] = static_cast<uint8_t>(packed_codes >> 8);
            group[2] = static_cast<uint8_t>(packed_codes >> 16);
            target_k[HeaderBytes + KeyCodeBytes + d] = static_cast<uint8_t>(packed_signs);
        }
        __syncthreads();
    }

    if (v_norm == 0.0f) {
        if (d < RowBytes) target_v[d] = 0;
    } else {
        rotate(vd / v_norm, vector, temp, params, d);
        codes[d] = quantize<15>(vector[d] * 16.0f, params + VCuts);
        __syncthreads();
        if (d == 0) {
            write_f32_le(target_v, v_norm);
            write_f32_le(target_v + 4, 0.0f);
        }
        if (d < ValueCodeBytes) {
            target_v[HeaderBytes + d] = static_cast<uint8_t>(codes[d * 2] | (codes[d * 2 + 1] << 4));
        }
    }
}

__global__ __launch_bounds__(Dim) void turboquant_attention(
    const float* __restrict__ q, const float* __restrict__ gate,
    const uint8_t* __restrict__ kcache, const uint8_t* __restrict__ vcache,
    const uint16_t* __restrict__ masks, float* __restrict__ out,
    const float* __restrict__ params, int n_head, int n_head_kv, int base_n_past
) {
    const int d = threadIdx.x;
    const int token = blockIdx.y;
    const int head = blockIdx.x;
    const int kv_head = head / (n_head / n_head_kv);
    const size_t q_offset = (size_t(token) * n_head + head) * Dim + d;
    const uint16_t mask = masks ? masks[token] : 0xffffu;
    const int last = base_n_past + token;

    __shared__ float vector[Dim], temp[Dim], projection[Dim];
    __shared__ Pair partials[Waves];
    __shared__ float max_score, sum_exp, alpha, p;
    if (d == 0) {
        max_score = -FLT_MAX;
        sum_exp = 0.0f;
    }
    rotate(q[q_offset], vector, temp, params, d);
    project(vector, params + S, projection, d);
    const float rq = vector[d], sq = projection[d];

    float rotated_out = 0.0f;
    for (int pos = 0; pos <= last; ++pos) {
        const int slot = pos - base_n_past;
        if (slot >= 0 && slot < 16 && ((mask >> slot) & 1u) == 0) continue;
        const size_t offset = (size_t(pos) * n_head_kv + kv_head) * RowBytes;
        const uint8_t* key = kcache + offset;
        const uint8_t* value = vcache + offset;
        const bool sign = (key[HeaderBytes + KeyCodeBytes + d / 8] >> (d % 8)) & 1u;
        submit_partials({rq * params[KLevels + key_code(key, d)], sign ? sq : -sq}, partials, d);
        if (d == 0) {
            const Pair dots = sum_partials(partials);
            const float key_norm = read_f32_le(key);
            const float residual_norm = read_f32_le(key + 4);
            const float dot = (key_norm * InvSqrtDim) * dots.first + (residual_norm * QjlScale) * dots.second;
            const float score = dot * InvSqrtDim;
            const float next_max = fmaxf(max_score, score);
            alpha = sum_exp == 0.0f ? 0.0f : expf(max_score - next_max);
            p = expf(score - next_max);
            sum_exp = sum_exp * alpha + p;
            max_score = next_max;
        }
        __syncthreads();
        const uint32_t code = (value[HeaderBytes + d / 2] >> ((d % 2) * 4)) & 15u;
        const float v = (read_f32_le(value) * InvSqrtDim) * params[VLevels + code];
        rotated_out = rotated_out * alpha + p * v;
    }

    const float restored = inverse_rotate(
        rotated_out / fmaxf(sum_exp, 1.0e-12f), vector, temp, params, d
    );
    const float gate_scale = 1.0f / (1.0f + expf(-gate[q_offset]));
    out[q_offset] = restored * gate_scale;
}

} // namespace

extern "C" int abyss_launch_turboquant_append(
    const float* k, const float* v, void* kcache, void* vcache,
    const float* params, int n_tokens, int n_head_kv, int base_n_past
) {
    if (!k || !v || !kcache || !vcache || !params || n_tokens <= 0 || n_head_kv <= 0
        || base_n_past < 0 || n_tokens > INT_MAX - base_n_past) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(turboquant_append, dim3(n_head_kv, n_tokens), dim3(Dim), 0, 0,
                       k, v, static_cast<uint8_t*>(kcache), static_cast<uint8_t*>(vcache),
                       params, n_head_kv, base_n_past);
    return static_cast<int>(hipGetLastError());
}

extern "C" int abyss_launch_turboquant_attention(
    const float* q, const float* gate, const void* kcache, const void* vcache,
    const uint16_t* masks, float* out, const float* params,
    int n_tokens, int n_head, int n_head_kv, int base_n_past
) {
    if (!q || !gate || !kcache || !vcache || !out || !params || n_tokens <= 0
        || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0
        || base_n_past < 0 || n_tokens > INT_MAX - base_n_past) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(turboquant_attention, dim3(n_head, n_tokens), dim3(Dim), 0, 0,
                       q, gate, static_cast<const uint8_t*>(kcache), static_cast<const uint8_t*>(vcache),
                       masks, out, params, n_head, n_head_kv, base_n_past);
    return static_cast<int>(hipGetLastError());
}
