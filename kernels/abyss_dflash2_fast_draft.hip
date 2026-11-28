#include <hip/hip_runtime.h>
#include <rocprim/block/block_radix_sort.hpp>
#include <cstdint>
#include <cmath>
#include <cstddef>

namespace {

constexpr int QueryHeads = 32;
constexpr int KvHeads = 8;
constexpr int HeadDim = 128;
constexpr int KvWidth = KvHeads * HeadDim;
constexpr int RowsMax = 8;
constexpr int SuffixMax = 2048;
constexpr int PositionsMax = SuffixMax + RowsMax;
constexpr int KeyTile = 32;
constexpr int KeyTileWorkers = 8;
constexpr int ScoreBlock = 128;
constexpr float ScoreScale = 0x1.6a09e6p-4f;

__global__ __launch_bounds__(KeyTile * KeyTileWorkers) void transpose_keys(
    const float * __restrict__ suffix,
    const float * __restrict__ noise,
    float * __restrict__ transposed,
    int swa_len,
    int positions,
    int pitch
) {
    __shared__ float tile[KeyTile][KeyTile + 1];
    const int begin_pos = blockIdx.x * KeyTile;
    const int begin_dim = blockIdx.y * KeyTile;
    const int head = blockIdx.z;
    const int lane = threadIdx.x;
    const int worker = threadIdx.y;

    #pragma unroll
    for (int i = 0; i < KeyTile; i += KeyTileWorkers) {
        const int pos = begin_pos + worker + i;
        if (pos < positions) {
            const float *keys = pos < swa_len ? suffix : noise;
            const int row = pos < swa_len ? pos : pos - swa_len;
            tile[worker + i][lane] = keys[row * KvWidth + head * HeadDim + begin_dim + lane];
        }
    }
    __syncthreads();

    const int pos = begin_pos + lane;
    if (pos < positions) {
        #pragma unroll
        for (int i = 0; i < KeyTile; i += KeyTileWorkers) {
            const int column = head * HeadDim + begin_dim + worker + i;
            transposed[column * pitch + pos] = tile[lane][worker + i];
        }
    }
}

__global__ __launch_bounds__(ScoreBlock) void score_queries(
    const float * __restrict__ query,
    const float * __restrict__ transposed,
    float * __restrict__ scores,
    int positions,
    int pitch
) {
    __shared__ float q_row[HeadDim];
    const int tid = threadIdx.x;
    const int head = blockIdx.y;
    const int query_row = blockIdx.z * QueryHeads + head;
    q_row[tid] = query[query_row * HeadDim + tid];
    __syncthreads();

    const int pos = blockIdx.x * ScoreBlock + tid;
    if (pos < positions) {
        const int kv_head = head / (QueryHeads / KvHeads);
        const float *key = transposed + kv_head * HeadDim * pitch + pos;
        float dot = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < HeadDim; ++d) {
            dot = fmaf(q_row[d], key[d * pitch], dot);
        }
        scores[query_row * pitch + pos] = dot * ScoreScale;
    }
}

__global__ __launch_bounds__(HeadDim) void normalize_and_apply_values(
    const float * __restrict__ scores,
    const float * __restrict__ suffix,
    const float * __restrict__ noise,
    const float * __restrict__ sinks,
    float * __restrict__ output,
    int swa_len,
    int n_rows,
    int pitch
) {
    __shared__ float weights[PositionsMax];
    __shared__ float maxima[HeadDim];
    __shared__ float max_score;
    __shared__ float inv_sum;
    const int tid = threadIdx.x;
    const int head = blockIdx.x;
    const int query_row = blockIdx.y * QueryHeads + head;
    const int positions = swa_len + n_rows;
    const float *row_scores = scores + query_row * pitch;
    float local_max = -INFINITY;

    for (int pos = tid; pos < positions; pos += HeadDim) {
        const float score = row_scores[pos];
        weights[pos] = score;
        if (score > local_max) local_max = score;
    }
    maxima[tid] = local_max;
    __syncthreads();

    #pragma unroll
    for (int stride = HeadDim / 2; stride > 0; stride >>= 1) {
        if (tid < stride && maxima[tid + stride] > maxima[tid]) {
            maxima[tid] = maxima[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float sink = sinks != nullptr ? sinks[head] : -INFINITY;
        max_score = maxima[0] > sink ? maxima[0] : sink;
    }
    __syncthreads();

    for (int pos = tid; pos < positions; pos += HeadDim) {
        weights[pos] = expf(weights[pos] - max_score);
    }
    __syncthreads();

    if (tid == 0) {
        float sum = sinks != nullptr ? expf(sinks[head] - max_score) : 0.0f;
        for (int pos = 0; pos < positions; ++pos) {
            sum += weights[pos];
        }
        inv_sum = 1.0f / fmaxf(sum, 1e-12f);
    }
    __syncthreads();

    for (int pos = tid; pos < positions; pos += HeadDim) {
        weights[pos] *= inv_sum;
    }
    __syncthreads();

    const int value_offset = (head / (QueryHeads / KvHeads)) * HeadDim + tid;
    float acc = 0.0f;
    #pragma unroll 4
    for (int pos = 0; pos < swa_len; ++pos) {
        acc = fmaf(weights[pos], suffix[pos * KvWidth + value_offset], acc);
    }
    #pragma unroll 4
    for (int row = 0; row < n_rows; ++row) {
        acc = fmaf(weights[swa_len + row], noise[row * KvWidth + value_offset], acc);
    }
    output[query_row * HeadDim + tid] = acc;
}

} // namespace

extern "C" int abyss_launch_q8_dflash_swa_f32(
    const float *query,
    const float *suffix_k,
    const float *suffix_v,
    const float *noise_k,
    const float *noise_v,
    const float *sinks,
    float *output,
    float *workspace,
    std::size_t workspace_bytes,
    int swa_len,
    int n_rows
) {
    if (swa_len < 0 || swa_len > SuffixMax || n_rows < 1 || n_rows > RowsMax
        || query == nullptr || noise_k == nullptr || noise_v == nullptr
        || output == nullptr || workspace == nullptr
        || (swa_len != 0 && (suffix_k == nullptr || suffix_v == nullptr))) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int positions = swa_len + n_rows;
    const int pitch = (positions + KeyTile - 1) / KeyTile * KeyTile;
    const std::size_t key_words = KvWidth * static_cast<std::size_t>(pitch);
    const std::size_t required_bytes = (key_words + n_rows * QueryHeads * pitch) * sizeof(float);
    if (workspace_bytes < required_bytes) return static_cast<int>(hipErrorInvalidValue);
    float *scores = workspace + key_words;

    hipLaunchKernelGGL(transpose_keys, dim3(pitch / KeyTile, HeadDim / KeyTile, KvHeads),
                       dim3(KeyTile, KeyTileWorkers), 0, 0,
                       suffix_k, noise_k, workspace, swa_len, positions, pitch);
    hipError_t status = hipGetLastError();
    if (status != hipSuccess) return static_cast<int>(status);
    hipLaunchKernelGGL(score_queries, dim3((positions + ScoreBlock - 1) / ScoreBlock, QueryHeads, n_rows),
                       dim3(ScoreBlock), 0, 0, query, workspace, scores, positions, pitch);
    status = hipGetLastError();
    if (status != hipSuccess) return static_cast<int>(status);
    hipLaunchKernelGGL(normalize_and_apply_values, dim3(QueryHeads, n_rows), dim3(HeadDim), 0, 0,
                       scores, suffix_v, noise_v, sinks, output, swa_len, n_rows, pitch);
    return static_cast<int>(hipGetLastError());
}

namespace {

constexpr int Vocab = 248320;
constexpr int Rows = 8;
constexpr int Top = 16;
constexpr int Threads = 256;
constexpr int Items = 4;
constexpr int Shard = Threads * Items;
constexpr int Shards = (Vocab + Shard - 1) / Shard;
constexpr unsigned IdBits = 18;
constexpr uint32_t IdMask = (1u << IdBits) - 1;
constexpr uint64_t Invalid = UINT64_MAX;
static_assert(Vocab <= (1 << IdBits) && Vocab - (Shards - 1) * Shard >= Top);

using RadixSort = rocprim::block_radix_sort<uint64_t, Threads, Items>;

__global__ __launch_bounds__(Threads) void draft_top16_shards(
    const float* __restrict__ logits, uint64_t* __restrict__ candidates
) {
    const int thread = threadIdx.x;
    const int base = blockIdx.x * Shard;
    const float* row = logits + size_t(blockIdx.y) * Vocab;
    uint64_t* out = candidates + (size_t(blockIdx.y) * Shards + blockIdx.x) * Top;
    __shared__ RadixSort::storage_type radix;
    __shared__ unsigned invalid;
    if (thread == 0) invalid = 0;
    __syncthreads();

    uint64_t keys[Items]{};
    bool nonfinite = false;
    #pragma unroll
    for (int item = 0; item < Items; ++item) {
        const uint32_t token = base + thread + item * Threads;
        if (token < Vocab) {
            const uint32_t bits = __float_as_uint(row[token]);
            if ((bits & 0x7f800000u) == 0x7f800000u) {
                nonfinite = true;
            } else {
                // Stock uses numeric comparisons, so both signed zeros tie.
                const uint32_t sign = 0x80000000u;
                const uint32_t score = (bits << 1) == 0 ? sign
                    : (bits & sign) ? ~bits : bits ^ sign;
                keys[item] = (uint64_t(score) << IdBits) | (IdMask - token);
            }
        }
    }
    if (nonfinite) atomicOr(&invalid, 1u);
    __syncthreads();
    if (invalid) {
        if (thread < Top) out[thread] = Invalid;
        return;
    }

    RadixSort().sort_desc(keys, radix, 0, 32 + IdBits);
    if (thread < Top / Items) {
        #pragma unroll
        for (int item = 0; item < Items; ++item) {
            const uint32_t token = IdMask - uint32_t(keys[item] & IdMask);
            const uint32_t original_score = __float_as_uint(row[token]);
            out[thread * Items + item] = (uint64_t(original_score) << 32) | token;
        }
    }
}

} // namespace

extern "C" int abyss_launch_q8_draft_top16(const float* logits, uint64_t* shard_candidates) {
    if (logits == nullptr || shard_candidates == nullptr) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(draft_top16_shards, dim3(Shards, Rows), dim3(Threads), 0, 0,
                       logits, shard_candidates);
    return static_cast<int>(hipGetLastError());
}
