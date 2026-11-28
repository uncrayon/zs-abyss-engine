#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cstdint>

namespace {

constexpr int Rows = 8;
constexpr int QueryHeads = 24;
constexpr int KvHeads = 4;
constexpr int HeadsPerKv = QueryHeads / KvHeads;
constexpr int RowsPerPair = 2;
constexpr int HeadsPerPair = 2;
constexpr int QueriesPerBlock = RowsPerPair * HeadsPerPair;
static_assert(Rows % RowsPerPair == 0);
static_assert(QueryHeads % KvHeads == 0 && HeadsPerKv % HeadsPerPair == 0);
constexpr int HeadDim = 256;
constexpr int WaveSize = 32;
constexpr int Waves = HeadDim / WaveSize;
constexpr int ScoreTile = Waves;
constexpr int ScoreChunk = 8 * ScoreTile;
constexpr int ValueTile = WaveSize;
static_assert(QueriesPerBlock <= Waves);

__device__ __forceinline__ float fp16_to_fp32(uint16_t bits) {
    union { uint16_t u; __half f; } value = {bits};
    return __half2float(value.f);
}

struct Q8Block {
    uint16_t scale;
    int8_t values[32];
};
static_assert(sizeof(Q8Block) == 34);

__device__ __forceinline__ float read_f16(const void *storage, size_t i) {
    return fp16_to_fp32(static_cast<const uint16_t *>(storage)[i]);
}

// Keep the rounded scale products in the stock Q8_0 attention's FMA sequence.
__device__ __forceinline__ float multiply_rounded(float x, float y) {
    float result;
    asm ("v_mul_f32 %0, %1, %2" : "=v"(result) : "v"(x), "v"(y));
    return result;
}

__device__ __forceinline__ int query_index(int first_row, int first_head, int local_query) {
    return (first_row + local_query / HeadsPerPair) * QueryHeads
        + first_head + local_query % HeadsPerPair;
}

__device__ __forceinline__ uint32_t low_bits(int count) {
    return count == 32 ? UINT32_MAX : (1u << count) - 1u;
}

__device__ __forceinline__ uint32_t tile_mask(int begin, int count, int base_n_past, uint32_t ancestors) {
    const int prefix_count = min(count, max(0, base_n_past - begin));
    if (prefix_count == count) return low_bits(count);
    const int first_node = max(0, begin - base_n_past);
    return (low_bits(prefix_count) | ((ancestors >> first_node) << prefix_count)) & low_bits(count);
}

__device__ __forceinline__ float finish_wave_sum(float value, int first_offset) {
    #pragma unroll
    for (int offset = first_offset; offset > 0; offset >>= 1) {
        value += __shfl_xor(value, offset, WaveSize);
    }
    return value;
}

template<bool Q8>
__global__ __launch_bounds__(HeadDim) void tree_score_tile(
    const float * __restrict__ query,
    const void * __restrict__ keys,
    const uint16_t * __restrict__ masks,
    float * __restrict__ scores,
    int base_n_past
) {
    const int tid = threadIdx.x;
    const int lane = tid % WaveSize;
    const int wave = tid / WaveSize;
    const int first_head = blockIdx.x * HeadsPerPair;
    const int kv_head = first_head / HeadsPerKv;
    const int first_row = blockIdx.y * RowsPerPair;
    const int positions = base_n_past + Rows;
    const int start = blockIdx.z * ScoreChunk;
    const int end = min(positions, start + ScoreChunk);
    const float scale = rsqrtf(static_cast<float>(HeadDim));

    __shared__ float partial[QueriesPerBlock][ScoreTile][Waves];
    const uint32_t ancestors0 = masks[first_row];
    const uint32_t ancestors1 = masks[first_row + 1];
    float q_val[QueriesPerBlock];
    #pragma unroll
    for (int q = 0; q < QueriesPerBlock; ++q) {
        q_val[q] = query[query_index(first_row, first_head, q) * HeadDim + tid];
    }

    #pragma unroll 1
    for (int begin = start; begin < end; begin += ScoreTile) {
        const int count = min(ScoreTile, end - begin);
        const uint32_t mask0 = tile_mask(begin, count, base_n_past, ancestors0);
        const uint32_t mask1 = tile_mask(begin, count, base_n_past, ancestors1);
        const uint32_t tile_masks[RowsPerPair] = {mask0, mask1};
        const uint32_t union_mask = mask0 | mask1;

        #pragma unroll
        for (int i = 0; i < ScoreTile; ++i) {
            const uint32_t bit = 1u << i;
            if ((union_mask & bit) == 0) continue;
            const size_t index = (size_t(begin + i) * KvHeads + kv_head) * HeadDim + tid;
            #pragma unroll
            for (int q = 0; q < QueriesPerBlock; ++q) {
                if ((tile_masks[q / HeadsPerPair] & bit) == 0) continue;
                // Match the contraction in the first XOR step of the paired tree object.
                float left = q_val[q];
                float right;
                if constexpr (Q8) {
                    const auto &block = static_cast<const Q8Block *>(keys)[index / 32];
                    left = multiply_rounded(left, fp16_to_fp32(block.scale));
                    right = block.values[index % 32];
                } else {
                    right = read_f16(keys, index);
                }
                const float partner = __shfl_xor(left * right, 16, WaveSize);
                const float sum = finish_wave_sum(fmaf(left, right, partner), 8);
                if (lane == 0) partial[q][i][wave] = sum;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int q = 0; q < QueriesPerBlock; ++q) {
            if ((tile_masks[q / HeadsPerPair] & (1u << wave)) == 0) continue;
            const float sum = finish_wave_sum(lane < Waves ? partial[q][wave][lane] : 0.0f, 16);
            if (lane == 0) {
                scores[query_index(first_row, first_head, q) * positions + begin + wave] = sum * scale;
            }
        }
        if (begin + ScoreTile < end) __syncthreads();
    }
}

constexpr int ValueDimensions = 64;
constexpr int Queries = Rows * QueryHeads;
static_assert(HeadDim % ValueDimensions == 0 && ValueDimensions % WaveSize == 0);
static_assert(Queries % 2 == 0 && sizeof(float2) == 2 * sizeof(float));

__global__ __launch_bounds__(WaveSize) void tree_softmax_coefficients(
    const float * __restrict__ scores,
    const uint16_t * __restrict__ masks,
    float2 * __restrict__ coefficients,
    float * __restrict__ normalizers,
    int base_n_past
) {
    const int query = blockIdx.x;
    const int lane = threadIdx.x;
    const int positions = base_n_past + Rows;
    const int row_offset = query * positions;
    const uint32_t ancestors = masks[query / QueryHeads];
    float m = -FLT_MAX;
    float l = 0.0f;
    for (int begin = 0; begin < positions; begin += ValueTile) {
        const int count = min(ValueTile, positions - begin);
        const uint32_t visible = tile_mask(begin, count, base_n_past, ancestors);
        const bool active = (visible & (1u << lane)) != 0;
        const float score = active ? scores[row_offset + begin + lane] : -FLT_MAX;
        float prefix = fmaxf(m, score);
        #pragma unroll
        for (int distance = 1; distance < WaveSize; distance <<= 1) {
            const float earlier = __shfl_up(prefix, distance, WaveSize);
            if (lane >= distance) prefix = fmaxf(earlier, prefix);
        }
        const float previous_lane = __shfl_up(prefix, 1, WaveSize);
        const float previous = lane == 0 ? m : previous_lane;
        m = __shfl(prefix, WaveSize - 1, WaveSize);
        float2 pair = {0.0f, 0.0f};
        if (active) {
            pair.x = begin == 0 && lane == 0 ? 0.0f : expf(previous - prefix);
            pair.y = expf(score - prefix);
        }
        if (lane < count) coefficients[row_offset + begin + lane] = pair;
        #pragma unroll 4
        for (int i = 0; i < count; ++i) {
            if (visible & (1u << i)) {
                const float alpha = __shfl(pair.x, i, WaveSize);
                const float p = __shfl(pair.y, i, WaveSize);
                l = fmaf(l, alpha, p);
            }
        }
    }
    if (lane == 0) normalizers[query] = l;
}

template<bool Q8>
__global__ __launch_bounds__(ValueDimensions) void tree_values_dim_slice(
    const float * __restrict__ gate,
    const void * __restrict__ values,
    const uint16_t * __restrict__ masks,
    const float2 * __restrict__ coefficients,
    const float * __restrict__ normalizers,
    float * __restrict__ output,
    int base_n_past
) {
    const int lane = threadIdx.x % WaveSize;
    const int dim = blockIdx.z * ValueDimensions + threadIdx.x;
    const int first_head = blockIdx.x * HeadsPerPair;
    const int kv_head = first_head / HeadsPerKv;
    const int first_row = blockIdx.y * RowsPerPair;
    const int positions = base_n_past + Rows;
    const uint32_t mask0 = masks[first_row];
    const uint32_t mask1 = masks[first_row + 1];
    float acc[QueriesPerBlock] = {};
    for (int begin = 0; begin < positions; begin += ValueTile) {
        const int count = min(ValueTile, positions - begin);
        const uint32_t tile_masks[RowsPerPair] = {
            tile_mask(begin, count, base_n_past, mask0),
            tile_mask(begin, count, base_n_past, mask1),
        };
        const uint32_t union_mask = tile_masks[0] | tile_masks[1];
        float2 local[QueriesPerBlock];
        #pragma unroll
        for (int q = 0; q < QueriesPerBlock; ++q) {
            const int start = query_index(first_row, first_head, q) * positions + begin;
            local[q] = lane < count ? coefficients[start + lane] : make_float2(0.f, 0.f);
        }
        #pragma unroll 4
        for (int i = 0; i < count; ++i) {
            const uint32_t bit = 1u << i;
            if ((union_mask & bit) == 0) continue;
            const size_t index = (size_t(begin + i) * KvHeads + kv_head) * HeadDim + dim;
            #pragma unroll
            for (int q = 0; q < QueriesPerBlock; ++q) {
                if ((tile_masks[q / HeadsPerPair] & bit) == 0) continue;
                const float alpha = __shfl(local[q].x, i, WaveSize);
                const float p = __shfl(local[q].y, i, WaveSize);
                if constexpr (Q8) {
                    const auto &block = static_cast<const Q8Block *>(values)[index / 32];
                    const float scaled_p = multiply_rounded(p, fp16_to_fp32(block.scale));
                    const float previous = multiply_rounded(alpha, acc[q]);
                    acc[q] = fmaf(scaled_p, float(block.values[index % 32]), previous);
                } else {
                    acc[q] = fmaf(alpha, acc[q], p * read_f16(values, index));
                }
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < QueriesPerBlock; ++q) {
        const int query = query_index(first_row, first_head, q);
        const int offset = query * HeadDim + dim;
        const float l = fmaxf(normalizers[query], 1e-12f);
        const float norm = fmaf(expf(-gate[offset]), l, l);
        output[offset] = acc[q] / norm;
    }
}

template<bool Q8>
int launch_tree_attention(
    const float * query,
    const float * gate,
    const void * keys,
    const void * values,
    const uint16_t * masks,
    float * output,
    float * scores,
    int base_n_past
) {
    const int n_chunks = (base_n_past + Rows + ScoreChunk - 1) / ScoreChunk;
    const dim3 pairs(QueryHeads / HeadsPerPair, Rows / RowsPerPair);
    hipLaunchKernelGGL(tree_score_tile<Q8>, dim3(pairs.x, pairs.y, n_chunks), dim3(HeadDim), 0, 0,
                       query, keys, masks, scores, base_n_past);
    hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    const size_t entries = size_t(Queries) * (base_n_past + Rows);
    // The score plane has an even float count, so the float2 plane is 8-byte aligned.
    auto *coefficients = reinterpret_cast<float2 *>(scores + entries);
    float *normalizers = reinterpret_cast<float *>(coefficients + entries);
    hipLaunchKernelGGL(tree_softmax_coefficients, dim3(Queries), dim3(WaveSize), 0, 0,
                       scores, masks, coefficients, normalizers, base_n_past);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    hipLaunchKernelGGL(tree_values_dim_slice<Q8>, dim3(pairs.x, pairs.y, HeadDim / ValueDimensions),
                       dim3(ValueDimensions), 0, 0, gate, values, masks, coefficients, normalizers,
                       output, base_n_past);
    return hipGetLastError();
}

} // namespace

extern "C" int abyss_launch_dflash2_tree_attention(
    const float * query,
    const float * gate,
    const void * keys,
    const void * values,
    const uint16_t * masks,
    float * output,
    float * workspace,
    int base_n_past,
    int q8
) {
    return q8 ? launch_tree_attention<true>(query, gate, keys, values, masks, output, workspace, base_n_past)
              : launch_tree_attention<false>(query, gate, keys, values, masks, output, workspace, base_n_past);
}
