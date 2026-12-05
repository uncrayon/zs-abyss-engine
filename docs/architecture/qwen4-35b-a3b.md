# Qwen4-35B-A3B (`qwen4moe` Hybrid MoE Engine)

**Abyss Qwen4** (`src/qwen4_engine/`, `src/qwen4_chat.rs`, and `kernels/qwen4_{ops,q8_moe,turbo4,dflash2}.hip`) is an isolated, clean-slate Rust + AMD `gfx1151` HIP engine for **`Qwen/Qwen4-35B-A3B` (`qwen4moe`)**. It combines a compact 40-layer hybrid DeltaNet + Sparse QSA architecture with **native 1-layer Multi-Token Prediction (MTP)**, **5-layer `DFlash2` speculative decoding**, full **`f16` / `q8_0` / `turbo4`** KV cache support, **anti-injection chat tokenization**, and **continuous batching (`B <= 8`)**.

---

## Model Topology & Execution Flow

`Qwen4-35B-A3B` (`embd = 2048`, `n_layers = 40`, `vocab = 248,320`, native `ctx` up to `1,048,576`) pairs a 4-stream Hyper-Connection residual trunk with 3:1 hybrid attention and 256-expert sparse MoE:

- **4-Stream Hyper-Connections (`hc_count = 4`, `low_rank = 256`):** Replaces standard single-stream residual norms with learned 4-stream mixing across all 40 layers. Hot `M = 1` and batched paths fuse 79/80 Hyper-Connection combine + RMSNorm transitions (`qwen4m_hc_combine_and_mix_q8_1`).
- **30 Gated DeltaNet Layers (`(il + 1) % 4 != 0`):** Linear-time recurrence (`16` K heads, `32` V heads in `hf_interleaved` layout, `head_dim = 128`, `conv_kernel = 4`, `sigmoid` output gate). Supports optional `--dn-state-f16` to halve recurrent state bandwidth.
- **10 Sparse QSA Attention Layers (`il = 3, 7, ..., 39`):** `16` Q heads / `2` KV heads (`8:1` GQA, `head_dim = 256`, partial M-RoPE `n_rot = 64`, `rope_theta = 1e7`) paired with a `4×`-pooled **Lightning Indexer** (`4` heads, `head_dim = 128`, `top_k = 2048` tokens = `512` blocks + local tail).
- **256-Expert Top-8 MoE + Shared Expert:** Every layer routes `top-8` of `256` experts (`moe_ff = 512`) plus an always-active shared expert (`shexp_ff = 512`), fused directly as a 9th expert in `M = 1` `Q8_0` decode (`qwen4m_moe_down_shexp_m1_fused_q8_0`).
- **Layer-1 Per-Layer Embedding (PLE):** `3`-gram XOR hash table (`8` heads/n-gram, `head_dim = 128`, dilated causal conv `k = 4`) mapped directly onto the GPU by default so all 40 layers replay inside **one single HIP Graph** with zero mid-pass host syncs (or kept NVMe-lazy on CPU via `--ple-nvme`).

```mermaid
flowchart TD
    REQ["OpenAI /v1/chat/completions or /v1/responses"] --> CHAT["Anti-Injection Qwen4 Chat Encoder (src/qwen4_chat.rs)"]
    CHAT --> PRE["Chunked / PackedPaged Prefill (Native BF16 & Q8_0 WMMA)"]
    PRE --> MODE{"Active Sequences & Speculation"}
    MODE -->|"B = 1 (Native MTP)"| MTP["1-Layer Native MTP (K = 1..4) -> HIP-Graph Verify & Commit"]
    MODE -->|"B = 1 (DFlash2)"| DF1["5L GPU DFlash2 (RadixArk) -> Bellman/Adaptive Linear Chain (M = 4..8)"]
    MODE -->|"B = 2 (Batched DFlash2)"| DF2["2-Slot B=2 Batched DFlash2 (M0 + M1 <= 8 in One MoE Pass)"]
    MODE -->|"B = 3..8 (Batched)"| BAT["Full-40L Batched HIP Graph + GPU Top-256 Sampler"]
    MTP --> OUT["Streaming SSE (reasoning_content, content, tool_calls)"]
    DF1 --> OUT
    DF2 --> OUT
    BAT --> OUT
```

---

## Two Speculative Decoding Paths (Both Bit-Exact)

`Qwen4Engine` supports two independent, mathematically lossless GPU-resident drafters — both guaranteeing bit-exact greedy parity (`speculative == M=1 serial`) across `f16`, `q8_0`, and `turbo4` KV caches (including sparse QSA past 2,048 tokens):

### 1. Native 1-Layer MTP (`--mtp`, default on when `mtp.*` weights are present)
- Uses the model's built-in 1-layer Multi-Token Prediction head (`--mtp-steps 1..=4`, default `3`).
- Captures both `forward_verify_linear` (`M = 2..5`) and `commit_verify_prefix` into replayable HIP Graphs across all three KV formats, with ping-pong slot-0 DeltaNet double-buffering (zero-cost host pointer flip on full accept).
- For `Q8_0` target models, optionally requantizes a draft-only `Q4_0` copy of the LM head at load (`ABYSS_QWEN4_MTP_DRAFT_LM_Q4`, default on, ~273 MiB) to cut greedy MTP draft latency while keeping target verification 100% `Q8_0`.

### 2. 5-Layer `DFlash2` (`--draft-model <dflash2.gguf>`)
- Built for `RadixArk/Qwen4-35B-A3B-Dflash2` (`5` layers, `16Q / 2KV`, `head_dim = 128`, `inter = 6144`, `rope_theta = 1e7`, raw-`w` RMSNorm).
- Taps the 4-stream Hyper-Connection mean of target post-layer outputs `[19, 23, 27, 31, 35]` (`10,240 → 2,048`), maintains a **2-slot** `F16` 2048-token circular SWA KV pool (`20 MiB` total), and replays the entire 5-layer noise block + borrowed Sub32 LM head + rank-256 selector inside a single HIP Graph.
- Supports both **`B = 1`** (`--draft-len 1..8|auto` with Bellman DP walk) and **`B = 2` batched DFlash2** during continuous batching (`ABYSS_B2_DFLASH=1`, verifying two concurrent users in one shared MoE pass).

---

## Anti-Injection Chat Protocol (`src/qwen4_chat.rs`)

`Qwen4-35B-A3B` uses a strict segmented chat protocol designed to prevent prompt injection through user text, tool outputs, or JSON schemas:

- **Segmented encoding:** Only structural protocol delimiters (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, and multimodal tags) are encoded as special tokens. All user content, developer/system text, tool schemas, reasoning bodies, and tool outputs are encoded with `encode_ordinary_only`, so literal `<|im_end|>` or `<tool_call>` strings inside code or data can never hijack framing.
- **Native reasoning effort levels:** `off`, `low`, `high` (default), and `xhigh`, rendered in a dedicated leading system block (`Reasoning effort is set to {effort}.`) with `# Tools` attached when function definitions are present.
- **Native `tool` role ordering:** Automatically reorders consecutive `tool` responses by `tool_call_id` to match the preceding assistant `tool_calls[].id` list.

---

## Weight Residency, Packing & Verification

### Direct Multi-Shard Hugging Face Packing (`abyss_pack`)

`abyss_pack` converts official multi-shard `Qwen/Qwen4-35B-A3B` and `RadixArk/Qwen4-35B-A3B-Dflash2` safetensors directories directly into canonical `qwen4moe` and `dflash` GGUF v3 files:

| Command / Preset | Target Precision Plan | Best For |
| :--- | :--- | :--- |
| `abyss_pack pack-qwen4 --preset qwen4-q8` | Flagship default: `Q8_0` backbone/MoE/LM-head/embed/PLE + lossless `BF16` routers/indexer/inject | Maximum quality & peak `Q8_0` bandwidth on 64–128 GB UMA |
| `abyss_pack pack-qwen4 --preset qwen4-q5-hq` | `ABYSS_Q5_128Z6` mid MoE + `Q8_0` edge MoE/backbone/LM-head + `IQ4_NL` PLE | High quality at smaller footprint |
| `abyss_pack pack-qwen4 --preset qwen4-q4-hq` | `ABYSS_Q4_128Z6` mid MoE + `ABYSS_Q5_128Z6` edge MoE/backbone/LM-head + `IQ4_NL` PLE | Lowest memory footprint |
| `abyss_pack pack-qwen4 --preset qwen4-bf16` | Lossless `BF16` weights + `F32` norms/conv1d | Exact PyTorch BF16 oracle parity testing |
| `abyss_pack --qwen4-dflash2 --preset q8\|q5\|bf16` | Packs `RadixArk/Qwen4-35B-A3B-Dflash2` into canonical `dflash` GGUF | Fast `B=1` & `B=2` speculative decoding |

### Residency Options at Runtime

- **Default (Zero-Copy `mmap + hipHostRegister` + GPU PLE):** Registers shards in 32 MiB read-only chunks with `/proc/meminfo` headroom checks (`>= 8 GiB`) and keeps PLE GPU-resident so all 40 layers run in one HIP Graph.
- **`--slabs` (`ABYSS_QWEN4_SLABS=1`):** Packs GPU tensors into coalesced `<= 4 GiB` `hipMalloc` slabs with immediate `madvise(MADV_DONTNEED)` file-page eviction.
- **`--ple-nvme` (`ABYSS_QWEN4_PLE_NVME=1`):** Keeps `per_layer_token_embd.weight` NVMe-lazy on CPU (`MADV_RANDOM`) to save GPU/UMA memory.
- **`--dn-state-f16` (`ABYSS_DN_STATE_F16=1`):** Stores the 30 DeltaNet recurrent states in `FP16`.

### Reproducible Matrix Verification

Run the zero-dependency KV-matrix harness (PyTorch oracle parity, MTP `K=1..4` parity & speedup, sliding-window PPL, prefill sweep, and `B = 1, 2, 4, 8` continuous-batching serving checks):

```bash
python3 scripts/benchmark_qwen4/run_cache_matrix.py \
  --models qwen4_q8=/path/to/qwen4-35b-a3b-q8 \
  --kv-types f16,q8_0,turbo4 \
  --sections all
```

See [`scripts/benchmark_qwen4/README.md`](https://github.com/uncrayon/zs-abyss-engine/blob/main/scripts/benchmark_qwen4/README.md) and [Reproducing Benchmarks](../benchmarks/reproducing.md#4-qwen4-35b-a3b-kv-matrix-suite-scriptsbenchmark_qwen4) for full options and dry-run commands.
