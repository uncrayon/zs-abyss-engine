#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <climits>

namespace {
constexpr int splits = 8;
constexpr int bins = 32 / splits;
constexpr int outputs_per_tile = 128;
constexpr int tokens_per_tile = 64;
constexpr int token_groups = tokens_per_tile / 16;
constexpr int threads = 2 * outputs_per_tile;

struct WeightBlock { uint16_t scale; uint16_t q[16]; };
struct ActivationBlock { uint16_t scale, sum; int q[8]; };
static_assert(sizeof(WeightBlock) == 34 && sizeof(ActivationBlock) == 36);
struct TileBlock { int q[8]; float scale; };
using Int4 = int __attribute__((ext_vector_type(4)));
using Int8 = int __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float fp32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ Int4 frag(const TileBlock &block, int p) {
    return {block.q[p], block.q[p+1], block.q[p+2], block.q[p+3]};
}

// Eight lanes each read four adjacent values for one Q8 activation block.
__global__ void quantize(const float4 *input, ActivationBlock *out, int count) {
    constexpr int lanes = 8;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = tid / lanes;
    if (index >= count) return;
    const int lane = tid % lanes;
    const float4 x = input[tid];
    float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, lanes));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const char4 q = make_char4(
        max(-127, min(127, __float2int_rn(x.x * inv))),
        max(-127, min(127, __float2int_rn(x.y * inv))),
        max(-127, min(127, __float2int_rn(x.z * inv))),
        max(-127, min(127, __float2int_rn(x.w * inv))));
    reinterpret_cast<char4 *>(out[index].q)[lane] = q;
    if (lane == 0) out[index].scale = __half_as_ushort(__float2half(d));
}

constexpr int pack_tile = 16;

__global__ void pack_weights(const WeightBlock *weights, TileBlock *packed, int blocks, int rows) {
    __shared__ TileBlock tile[pack_tile][pack_tile];
    const int row0 = blockIdx.x * pack_tile;
    const int k0 = blockIdx.y * pack_tile;
    for (int i=threadIdx.x; i<pack_tile*pack_tile*8; i+=blockDim.x) {
        const int row=i/(pack_tile*8);
        const int k=(i/8)%pack_tile;
        const int word=i%8;
        const auto &source=weights[(row0+row)*blocks+k0+k];
        const unsigned word_bits=unsigned(source.q[2*word]) | (unsigned(source.q[2*word+1])<<16);
        tile[row][k].q[word]=static_cast<int>(word_bits);
        if (word==0) tile[row][k].scale=fp32(source.scale);
    }
    __syncthreads();
    for (int i=threadIdx.x; i<pack_tile*pack_tile*8; i+=blockDim.x) {
        const int k=i/(pack_tile*8);
        const int row=(i/8)%pack_tile;
        const int word=i%8;
        auto &dst=packed[(k0+k)*rows+row0+row];
        dst.q[word]=tile[row][k].q[word];
        if (word==0) dst.scale=tile[row][k].scale;
    }
}

__global__ __launch_bounds__(threads, 2)
void multiply(const TileBlock *__restrict__ weights, const ActivationBlock *__restrict__ acts,
              float *__restrict__ partial, int blocks, int n, int m) {
    #pragma clang fp reassociate(off)
    __shared__ TileBlock w_tile[bins][outputs_per_tile];
    __shared__ TileBlock a_tile[bins][tokens_per_tile];
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int w_base = blockIdx.y * outputs_per_tile;
    const int a_base = blockIdx.x * tokens_per_tile;
    const int split = blockIdx.z;
    const int output_group = (tid / 32) * 16;
    const int token_lane = lane % 16;
    Float8 accum[bins][token_groups]{};

    for (int first = 0; first < blocks; first += 32) {
        #pragma unroll 4
        for (int i = tid; i < outputs_per_tile * bins * 8; i += threads) {
            const int word = i % 8;
            const int row = (i / 8) % outputs_per_tile;
            const int bin = i / (8*outputs_per_tile);
            const int k = first + split + bin * splits;
            {
                const auto &block = weights[k*n + w_base + row];
                w_tile[bin][row].q[word] = block.q[word];
                if (word == 0) w_tile[bin][row].scale = block.scale;
            }
        }
        #pragma unroll 4
        for (int i = tid; i < tokens_per_tile * bins * 8; i += threads) {
            const int word = i % 8;
            const int bin = (i / 8) % bins;
            const int row = i / (8*bins);
            const int k = first + split + bin * splits;
            {
                auto &dst = a_tile[bin][row];
                if (a_base + row < m) {
                    const auto &block = acts[(a_base+row)*blocks + k];
                    dst.q[word] = block.q[word];
                    if (word == 0) dst.scale = fp32(block.scale);
                } else {
                    dst.q[word] = 0;
                    if (word == 0) dst.scale = 0;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int bin = 0; bin < bins; ++bin) {
            {
                const auto &w = w_tile[bin][output_group+token_lane];
                const Int4 w0 = frag(w,0);
                const Int4 w1 = frag(w,4);
                Float8 scale_w{};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    scale_w[j] = w_tile[bin][output_group + 2*j + lane/16].scale;
                }
                #pragma unroll
                for (int g = 0; g < token_groups; ++g) {
                    const auto &a = a_tile[bin][g*16+token_lane];
                    Int8 dot{};
#if defined(__gfx1151__)
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, w0, true, frag(a,0), dot, true);
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, w1, true, frag(a,4), dot, true);
#endif
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float scale = scale_w[j] * a.scale;
                        accum[bin][g][j] = __fmaf_rn(scale, float(dot[j]), accum[bin][g][j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Each split holds every original reduction lane with the same low bits.
    // Reproduce the first log2(bins) butterfly levels in that order.
    #pragma unroll
    for (int stride = bins / 2; stride > 0; stride >>= 1) {
        #pragma unroll
        for (int b = 0; b < stride; ++b) {
            #pragma unroll
            for (int g = 0; g < token_groups; ++g) accum[b][g] += accum[b+stride][g];
        }
    }
    #pragma unroll
    for (int g = 0; g < token_groups; ++g) {
        const int token = a_base + g*16 + token_lane;
        if (token < m) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = w_base + output_group + 2*j + lane/16;
                partial[(size_t(split)*m + token)*n + row] = accum[0][g][j];
            }
        }
    }
}

__global__ void finish(const float *__restrict__ partial, float *__restrict__ output, int count) {
    #pragma clang fp reassociate(off)
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sum[splits];
    #pragma unroll
    for (int p = 0; p < splits; ++p) sum[p] = partial[size_t(p)*count+i];
    #pragma unroll
    for (int stride = splits / 2; stride > 0; stride >>= 1) {
        #pragma unroll
        for (int p = 0; p < stride; ++p) sum[p] += sum[p+stride];
    }
    output[i] = sum[0];
}

__global__ void extract_dflash_features(
    const float *hidden, float *features, size_t width, size_t feature_stride
) {
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t token = blockIdx.y;
    if (col < width) features[token * feature_stride + col] = hidden[token * width + col];
}

} // namespace

extern "C" int abyss_launch_exact_prefill_extract_features(
    const float *hidden, float *features, size_t tokens, size_t width, size_t feature_stride
) {
    constexpr unsigned threads = 256;
    hipLaunchKernelGGL(extract_dflash_features, dim3((width + threads - 1) / threads, tokens),
        dim3(threads), 0, 0, hidden, features, width, feature_stride);
    return hipGetLastError();
}

// Zero selects the regular GEMM. The bounds keep the kernels' int indices representable.
extern "C" size_t abyss_exact_q8_prefill_workspace_bytes(size_t k, size_t n, size_t m) {
#if defined(ABYSS_BUILD_GFX1151)
    if ((m != 511 && m != 512) || k == 0 || k > INT_MAX || k % 1024 != 0 ||
        n == 0 || n > 17408 || n % outputs_per_tile != 0) return 0;
    const size_t blocks = k / 32;
    if (blocks > (size_t(25600) * 5120 / 32) / n ||
        blocks > (INT_MAX - 255) / (8 * m)) return 0;
    return blocks * n * sizeof(TileBlock) + splits * m * n * sizeof(float);
#else
    return 0;
#endif
}

// The caller supplies a workspace of the size returned above and a Q8_1 activation buffer.
extern "C" int abyss_launch_exact_q8_prefill(const void *weights, const float *acts,
        void *q8, void *workspace, float *output, int k, int n, int m) {
    const int blocks = k / 32;
    const int quant_blocks = m * blocks;
    auto *packed = static_cast<TileBlock *>(workspace);
    auto *partial = reinterpret_cast<float *>(packed + size_t(blocks) * n);

    hipLaunchKernelGGL(quantize, dim3((quant_blocks * 8 + 255) / 256), dim3(256), 0, 0,
                       reinterpret_cast<const float4 *>(acts), static_cast<ActivationBlock *>(q8), quant_blocks);
    hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    hipLaunchKernelGGL(pack_weights, dim3(n / pack_tile, blocks / pack_tile), dim3(256), 0, 0,
                       static_cast<const WeightBlock *>(weights), packed, blocks, n);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    hipLaunchKernelGGL(multiply, dim3((m + tokens_per_tile - 1) / tokens_per_tile, n / outputs_per_tile, splits),
                       dim3(threads), 0, 0, packed, static_cast<const ActivationBlock *>(q8), partial, blocks, n, m);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    hipLaunchKernelGGL(finish, dim3((n * m + 255) / 256), dim3(256), 0, 0, partial, output, n * m);
    return hipGetLastError();
}
