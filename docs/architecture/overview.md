# System Architecture Overview

`zs-abyss-engine` is built around three engineering principles: **zero external Rust dependencies**, **strict clean-slate engine isolation**, and **memory-residency policies matched to each model's physical footprint on unified memory (UMA)**.

---

## Zero-External-Crate Philosophy

`Cargo.toml` lists **zero `[dependencies]`**. Every component in the Rust runtime runs directly on `std`, linking only against `libamdhip64`, `libstdc++`, and the `build.rs`-compiled static archive `libabyss_gfx1151.a` (**23 custom `.hip` translation units**):

- **GGUF & Safetensors I/O (`src/gguf.rs`, `src/bin/abyss_pack.rs`):** Zero-copy Linux `mmap(PROT_READ | MAP_PRIVATE)` single-file and multi-shard (`MultiGgufFile` auto-discovering `*-00001-of-0000N.gguf`) readers, plus a `32 MiB` streaming BF16/safetensors packer requiring `< 2 GiB` host RAM.
- **Quantization & Math (`src/quant.rs`, `src/turboquant.rs`, `src/sampler.rs`):** Bit-exact GGML CPU dequantizers (`Q4_0`..`Q8_0`, `Q4_K`..`Q6_K`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `GGML_TYPE_NVFP4`), custom Abyss formats (`102..107`), FP64 `imatrix` MSE+WLS refitters, deterministic SplitMix64 `TurboQuant4` codebooks, and `PhiloxRng` speculative rejection sampling.
- **Tokenizers & Chat Protocols (`src/tokenizer.rs`, `src/qwen4_chat.rs`, `src/qwen38_chat.rs`, `src/inkling_engine/tokenizer_chat.rs`):**
  - Pure-Rust `O(N)` `qwen35` tokenizer (`215,980/215,980` = `100.00%` `llama-tokenize` parity in `6.4 ms`, `34M tok/s`), Qwen4 anti-injection segmented chat encoder, and GPT-4o BPE tokenizer for Inkling-2-Mini (`100%` oracle parity).
  - RFC-8259 JSON parser/serializer (`src/openai_json.rs`) preserving **exact object key insertion order** — critical so repeated multi-turn tool definitions never shuffle JSON keys and invalidate the KV prefix cache.
- **OpenAI Server & Continuous Batching (`src/paged_kv.rs`, `src/scheduler.rs`, `src/serving.rs`, `src/server.rs`):**
  - Pure `std::net::TcpListener` + `std::thread` HTTP/1.1 + SSE server handling `64 MiB` request bodies, chunked transfer, `/v1/chat/completions`, `/v1/responses` (including `previous_response_id` chaining), `/v1/models`, `/v1/metrics`, and `DELETE /v1/cache/sessions/{key}`.
  - Unified 64-token paged KV pool (`q8_0` & `turbo4`), content-addressed radix prefix tree with cost-weighted leaf eviction, dual-tier recurrent checkpoints, and `B = 1` / `B = 2` speculative serving.

---

## Clean-Slate Four-Engine Isolation

Rather than branching inside shared GPU hot paths, each model family owns an isolated Rust directory and its own `.hip` translation units behind common `ServerEngine` / `ContinuousBatchBackend` traits:

```text
zs-abyss-engine/
├── Cargo.toml                         0 external crates; fat LTO; CLI bins: abyss, abyss_pack
├── build.rs                           Compiles 23 kernels/*.hip -> libabyss_gfx1151.a
├── kernels/                           Custom gfx1151 HIP kernels (0 warnings, 0 spills)
│   ├── qwen4_{ops,q8_moe,turbo4,dflash2}.*              Qwen4-35B-A3B Hybrid MoE
│   ├── inkling_{quant,ops,turbo4,dflash2}.*             Inkling-2-Mini Looped MoE (640 kernels)
│   ├── qwen4exp_{quant,ops,native_quant,turbo4,dflash2}.* Qwen3.8-Flash-Next 177B (962 kernels)
│   ├── qwen38_{gemm,ops,dflash2,turbo4}.*               Qwen3.8-27B Dense (v2)
│   └── abyss_*.hip                                      Legacy v1 kernels
└── src/
    ├── paged_kv.rs, scheduler.rs, serving.rs, server.rs Continuous batching + OpenAI HTTP/SSE
    ├── openai_json.rs, qwen4_chat.rs, qwen38_chat.rs    Order-preserving JSON + chat protocols
    ├── gguf.rs, quant.rs, turboquant.rs, tokenizer.rs, sampler.rs
    ├── bin/{abyss,abyss_pack}.rs                        Auto-dispatch CLI & offline packer
    ├── qwen4_engine/{mod,residency,target,mtp,drafter,ffi}.rs    Isolated Qwen4-35B-A3B engine
    ├── inkling_engine/{mod,residency,target,drafter,tokenizer_chat,ffi}.rs  Isolated Looped engine
    ├── flash_next_engine/{mod,residency,target,drafter,ffi}.rs   Isolated 177B MoE engine
    └── qwen38_engine/{mod,residency,target,drafter,ffi}.rs       Isolated v2 Dense engine
```

### Side-by-Side Architectural Comparison

| Dimension | **Qwen4-35B-A3B (`qwen4moe`)** | **Inkling-2-Mini (`inkling2_loop`)** | **Qwen3.8-Flash-Next (`qwen4exp`)** | **Qwen3.8-27B (`v2`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Topology** | 40L straight-through sparse MoE | **24 physical layers → 48 logical visits (`6 + 12×3 + 6`)** | 48L straight-through sparse MoE | 64L straight-through dense |
| **Params (Total / Active)** | `35B` / `~3B` (`256×top-8` + shared) | `26.07B` unique / `~4.89B` unrolled | `176.94B` / `6.67B` (`120.8B` MoE + `51.2B` PLE) | `27B` / `27B` |
| **Residual Stream** | **4-stream Hyper-Connections** (`low_rank=256`) | **Block Attention Residuals** (`block_size=6`) + **Rank-64 controllers** | **4-stream Hyper-Connections** (`low_rank=320`) | Single stream + `RMSNorm` |
| **Attention & Position** | 30 DeltaNet + 10 Sparse QSA (`16Q/2KV`, 4× indexer, `rope_theta=1e7`) | **40 SWA (`w=1024`) + 8 Full (`24Q/8KV`, No-RoPE, `d_rel=16`, log-pos `tau`)** | 36 DeltaNet + 12 Sparse QSA (`24Q/2KV`, 4× indexer) | 48 DeltaNet + 16 Full GQA (`24Q/4KV`, IMROPE) |
| **Local Recurrence** | 30× Conv1D + 30× DeltaNet `S` + Layer-1 PLE Conv | **192 `k=4` short-convolutions** (static + dynamic Full taps) | 36× Conv1D + 36× DeltaNet `S` + Layer-1 PLE Conv | 48× Conv1D + 48× DeltaNet `S` |
| **Weight Residency** | Zero-copy `mmap` + GPU PLE (opt. `--slabs`, `--ple-nvme`) | **Coalesced `hipMalloc` slabs (`<=4 GiB`, `16.1 GiB`) + `MADV_DONTNEED`** | Zero-copy `mmap` (`67.7 GiB`) + **NVMe-lazy PLE (`26.82 GiB`)** | Zero-copy `mmap + hipHostRegister` (`27.3 GiB`) |
| **Speculative Decoding** | Native 1L MTP (`K=1..4`) + 5L `DFlash2` (`B=1` & `B=2`) | 5L `DFlash2` Bellman/adaptive (`B=1` & `B=2`) | 5L `DFlash2` Bellman/adaptive (`B=1` & `B=2`) | 5L `DFlash2` `M=16` best-first tree |
| **Serving Mode** | Continuous batching (`B<=8`, `/v1/responses`) | Continuous batching (`B<=8`, `/v1/responses`) | Continuous batching (`B<=8`, `/v1/responses`) | Single-stream `v2` server |

---

## Memory Residency Strategies on Unified Memory (UMA)

On AMD Strix Halo (`128 GB` LPDDR5X-8000 shared between Zen 5 CPU and Radeon 8060S iGPU, `2 GiB` VRAM carveout + `118 GiB` GTT pool), one policy does not fit every model footprint. `zs-abyss-engine` matches residency to each engine:

1. **Zero-Copy `mmap + 32 MiB hipHostRegister(Mapped | ReadOnly)` (`Qwen4-35B-A3B`, `Qwen3.8-27B`, `Flash-Next`):**
   - Microbenchmarks showed read-only `mmap + hipHostRegister` streams raw `Q8_0` at **`225.77 GB/s`** — within **`0.4%`** of `hipMalloc` (`226.62 GB/s`) — while avoiding a multi-gigabyte H2D copy and delivering **`1.4–2.0 s` warm loads**.
   - Every 32 MiB chunk checks `/proc/meminfo` headroom (`>= 8 GiB`) and verifies affine GPU virtual address contiguity so every tensor resolves in `O(1)` at load time.
   - **Load-bearing Rust `Drop` ordering:** `GpuResidencyGuard` / `HostRegistrationGuard` sits *above* `GgufFile` / `MultiGgufFile` in the residency struct. Because Rust drops fields top-to-bottom, teardown always runs `hipDeviceSynchronize()` → `hipFree()` / LIFO `hipHostUnregister()` → `munmap()`, guaranteeing zero KFD/GTT leaks.

2. **NVMe-Lazy `MADV_RANDOM` Shard Isolation (`Flash-Next` 51.2B PLE, optional `--ple-nvme` on `Qwen4`):**
   - `Flash-Next`'s `per_layer_token_embd.weight` (`26.82 GiB` in `IQ4_NL`) touches only **`1.44 KB` per token** (`16` rows × `160` elements).
   - `residency.rs` excludes it from `hipHostRegister`, applies `madvise(MADV_RANDOM)`, and performs zero prefaulting. While the GPU runs Layer 0, the CPU computes the 64-bit XOR trigram hash, gathers those 16 rows in **`0.046 ms`**, and streams `10 KiB` async H2D before Layer 1 starts — saving **`26.82 GiB`** of RAM/GTT.

3. **Coalesced Device-Local `hipMalloc` Slabs + Immediate `MADV_DONTNEED` (`Inkling-2-Mini` default, optional `--slabs` on `Qwen4`):**
   - On `Inkling-2-Mini` (`15.85–16.23 GiB`), microbenchmarking caught a **`+12.3%` GTT page-snoop tax** on host-mapped `hipHostRegister` weights relative to device-local `hipMalloc` (`77.3` vs `68.8 ms` on `48× wo`).
   - `residency.rs` packs GPU tensors sequentially into `<= 4 GiB` 256B-aligned `hipMalloc` slabs using double-buffered `32 MiB × 2` pinned async H2D (`1.57 s` load) and immediately evicts each tensor's interior file pages via `madvise(MADV_DONTNEED)`. Result: **`349 MiB` process `VmRSS`**, zero RAM doubling, and `+8–9%` faster prefill (with `ABYSS_INKLING_ZERO_COPY=1` available for `0.59 s` startup).

---

## Prefix Caching & Dual-Tier Recurrent Checkpoints

Full-attention KV caches (`1.6–16.0 GiB` at `256K`) are **never** copied to host RAM. Instead:

- **Continuous-batching engines (`Qwen4`, `Inkling`, `Flash-Next`):** Share immutable 64-token KV pages through a content-addressed **Radix Prefix Tree** (`src/paged_kv.rs`) with cost-weighted leaf eviction, while snapshotting only the compact recurrent states (`DeltaNet` / `sconv` / SWA / PLE conv) into a bounded host-RAM LRU via pre-allocated pinned DMA (`--ram-checkpoint-gb`). See [Continuous Batching](continuous-batching-spec.md).
- **Single-stream `Qwen3.8-27B` (`v2`):** Keeps GPU KV buffers append-only and checkpoints `~190 MiB` of 48L DeltaNet + Conv1D + DFlash2 SWA state into host RAM (`--cache-ram` / `--checkpoint-every`).

On append-only multi-turn hits, prefill starts directly at the longest common prefix; on partial divergence (such as multi-turn `<think>` stripping in coding agents), the engine restores the deepest valid host checkpoint in milliseconds and prefills only the delta — sustaining **`83–99.99%` cache hits** at `200K–254K` context.
