# System Architecture Overview

`zs-abyss-engine` is designed around three core engineering principles: **zero external Rust dependencies**, **strict clean-slate engine isolation**, and **memory-residency policies matched to each model's physical byte footprint on unified memory (UMA)**.

---

## Zero-External-Crate Philosophy

`Cargo.toml` lists **zero `[dependencies]`**. Every component in the **~54K LOC** Rust codebase runs directly on `std`, linking only against `libamdhip64`, `libstdc++`, and the `build.rs`-compiled static archive `libabyss_gfx1151.a` (**~50K LOC** of HIP C++ across **19 `.hip` translation units**):

- **GGUF & Safetensors I/O (`src/gguf.rs`, `src/bin/abyss_pack.rs`):** Zero-copy Linux `mmap(PROT_READ | MAP_PRIVATE)` single-file and multi-shard (`MultiGgufFile` auto-discovering `*-00001-of-0000N.gguf`) readers, plus a `32 MiB` streaming BF16/safetensors packer requiring `< 2 GiB` host RAM.
- **Quantization & Math (`src/quant.rs`, `src/turboquant.rs`, `src/sampler.rs`):** Bit-exact GGML CPU dequantizers (`Q4_0`..`Q8_0`, `Q4_K`..`Q6_K`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `GGML_TYPE_NVFP4`), custom Abyss formats (`102..107`), FP64 `imatrix` MSE+WLS refitters, deterministic SplitMix64 `TurboQuant4` codebooks, and `PhiloxRng` speculative rejection sampling.
- **Tokenizers & OpenAI Agentic Server (`src/tokenizer.rs`, `src/openai_json.rs`, `src/qwen38_chat.rs`, `src/inkling_engine/tokenizer_chat.rs`, `src/server.rs`):**
  - Pure-Rust `O(N)` `qwen35` tokenizer (`215,980/215,980` = `100.00%` `llama-tokenize` parity in `6.4 ms`, `34M tok/s`) and GPT-4o BPE tokenizer for Inkling-2-Mini (`100%` oracle parity).
  - RFC-8259 JSON parser/serializer preserving **exact object key insertion order** — critical so repeated multi-turn tool definitions never shuffle JSON keys and invalidate the KV prefix cache.
  - Pure `std::net::TcpListener` HTTP/1.1 + SSE server handling `64 MiB` request bodies, chunked transfer, `usage.prompt_tokens_details.cached_tokens`, `timings`, and byte-exact `stream=True == stream=False` parity across `reasoning_content`, `content`, and structured `tool_calls`.

---

## Clean-Slate Three-Engine Isolation

Rather than branching inside shared GPU hot paths, each model family owns an isolated Rust directory and its own `.hip` translation units behind the common `ServerEngine` trait:

```text
zs-abyss-engine/
├── Cargo.toml                     0 external crates; fat LTO; bins: abyss, abyss_pack
├── build.rs                       Compiles 19 kernels/*.hip -> libabyss_gfx1151.a
├── kernels/                       ~50K LOC custom gfx1151 HIP kernels (0 warnings, 0 spills)
│   ├── qwen38_{gemm,ops,dflash2,turbo4}.*              Qwen3.8-27B Dense (v2)
│   ├── qwen4exp_{quant,ops,native_quant,turbo4,dflash2}.*  Qwen3.8-Flash-Next (962 kernels)
│   ├── inkling_{quant,ops,turbo4,dflash2}.*            Inkling-2-Mini Looped (640 kernels)
│   └── abyss_*.hip                                     Legacy v1 kernels
└── src/
    ├── server.rs, openai_json.rs, qwen38_chat.rs       Shared OpenAI HTTP/SSE + Qwen chat
    ├── gguf.rs, quant.rs, turboquant.rs, tokenizer.rs, sampler.rs
    ├── bin/{abyss,abyss_pack}.rs                       Auto-dispatch CLI & offline packer
    ├── qwen38_engine/{mod,residency,target,drafter,ffi}.rs      Isolated v2 Dense engine
    ├── flash_next_engine/{mod,residency,target,drafter,ffi}.rs  Isolated 177B MoE engine
    └── inkling_engine/{mod,residency,target,drafter,tokenizer_chat,ffi}.rs  Isolated Looped engine
```

### Side-by-Side Architectural Comparison

| Dimension | **Qwen3.8-27B (`v2`)** | **Qwen3.8-Flash-Next (`qwen4exp`)** | **Inkling-2-Mini (`inkling2_loop`)** |
| :--- | :--- | :--- | :--- |
| **Topology** | 64L straight-through dense | 48L straight-through sparse MoE | **24 physical layers → 48 logical visits (`6 + 12×3 + 6`)** |
| **Params (Total / Active)** | `27B` / `27B` | `176.94B` / `6.67B` (`120.8B` MoE + `51.2B` PLE) | `26.07B` unique / `~4.89B` unrolled active |
| **Residual Stream** | Single stream + `RMSNorm` | **4-stream Hyper-Connections** (`97×` `hc_mix`) | **Block Attention Residuals** (`block_size=6`) + **Rank-64 cross-pass controllers** |
| **Attention & Position** | 48 DeltaNet + 16 Full GQA (`24Q/4KV, D=256`, IMROPE) | 36 DeltaNet (`sigmoid(z)`) + 12 Sparse QSA (`24Q/2KV`, 4× pooled indexer) | **40 SWA (`w=1024`) + 8 Full (`24Q/8KV, D=128`) — ZERO RoPE!** (`d_rel=16` + log-pos `tau` + sinks) |
| **Local Recurrence** | 48× Conv1D + 48× DeltaNet `S` | 36× Conv1D + 36× DeltaNet `S` + 1× PLE Conv | **192 independent `k=4` short-convolutions** (static + dynamic Full taps) |
| **Weight Residency** | Zero-copy `mmap + hipHostRegister` (`27.3 GiB`) | Zero-copy multi-shard `mmap` (`67.7 GiB`) + **NVMe-lazy PLE (`26.82 GiB`)** | **Coalesced `hipMalloc` slabs (`<=4 GiB/slab`, `16.1 GiB`) + `MADV_DONTNEED`** |
| **Speculative Drafting** | `M=16` best-first tree (`+0%` weight tax) | Bellman/adaptive linear chain `M=4..8` | Bellman/adaptive linear chain `M=1..=8` |
| **M=1 Kernel Dispatch** | Eager stream (speculation primary) | **2-Part Replayable HIP Graph** (`L0` + CPU PLE + `L1..47`) | **Full 48-Visit Replayable HIP Graph** |

---

## Memory Residency Strategies on Unified Memory (UMA)

On Strix Halo (`128 GB` LPDDR5X-8000 shared between Zen 5 CPU and Radeon 8060S iGPU, `2 GiB` VRAM carveout + `118 GiB` GTT pool), one size does **not** fit all weights. `zs-abyss-engine` selects the exact residency strategy that maximizes bandwidth without doubling RAM:

1. **Zero-Copy `mmap + 32 MiB hipHostRegister(Mapped | ReadOnly)` (`Qwen3.8-27B` & `Flash-Next`):**
   - Microbenchmarks proved read-only file `mmap + hipHostRegister` streams raw `Q8_0` at **`225.77 GB/s`** — within **`0.4%`** of `hipMalloc` (`226.62 GB/s`) — while avoiding a `28–68 GiB` H2D copy and delivering **`1.4–2.0 s` warm loads**.
   - Every 32 MiB chunk checks `/proc/meminfo` headroom (`>= 8 GiB`) and verifies affine GPU virtual address contiguity so every tensor resolves in `O(1)` at load time into a flat pre-resolved pointer table.
   - **Load-bearing Rust `Drop` ordering:** `HostRegistrationGuard` sits *above* `GgufFile` / `MultiGgufFile` in the residency struct. Because Rust drops fields top-to-bottom, teardown always runs `hipDeviceSynchronize()` → LIFO `hipHostUnregister()` → `munmap()`, guaranteeing `+0 MiB` KFD/GTT leaks.

2. **NVMe-Lazy `MADV_RANDOM` Shard Isolation (`Flash-Next` 51.2B PLE):**
   - `per_layer_token_embd.weight` (`26.82 GiB` in `IQ4_NL`) touches only **`1.44 KB` per token** (`16` rows × `160` elements).
   - `residency.rs` excludes it completely from `hipHostRegister` (`0` GPU spans on its dedicated shard), applies `madvise(MADV_RANDOM)`, and performs zero prefaulting. While the GPU runs Layer 0, the CPU computes the 64-bit XOR trigram hash, gathers those 16 rows in **`0.046 ms`**, and streams `10 KiB` async H2D before Layer 1 starts — saving **`26.82 GiB`** of RAM/GTT!

3. **Coalesced Device-Local `hipMalloc` Slabs + Immediate `MADV_DONTNEED` (`Inkling-2-Mini`):**
   - Because Inkling's looped core fits in just `15.85–16.23 GiB`, Pass 3 microbenchmarking caught a **`+12.3%` GTT page-snoop tax** on host-mapped `hipHostRegister` weights relative to device-local `hipMalloc` (`77.3` vs `68.8 ms` on `48× wo`).
   - `src/inkling_engine/residency.rs` packs GPU tensors sequentially into `<= 4 GiB` 256B-aligned `hipMalloc` slabs using 4-thread double-buffered `32 MiB × 2` pinned async H2D (`1.57 s` load!) and immediately evicts each tensor's interior file pages via `madvise(MADV_DONTNEED)`. Result: **`349 MiB` process `VmRSS`**, **0% RAM doubling**, and **`+8–9%` faster prefill & `+6–7%` faster `M=8` decode** (with `ABYSS_INKLING_ZERO_COPY=1` available for `0.59 s` zero-copy startup).

---

## Append-Only Prefix Caching & Lightweight Recurrent Checkpoints

Full-attention KV caches (`1.6–16.0 GiB` at `256K`) are **never** copied to host RAM. Instead, all three engines keep GPU KV buffers **append-only** and checkpoint **only the tiny recurrent state** into a bounded host-RAM store (`--cache-ram` / `--checkpoint-every`):

- **Qwen3.8-27B:** `~190 MiB`/checkpoint (`149.6 MiB` 48L DeltaNet + Conv1D + `40 MiB` 5L DFlash2 SWA ring).
- **Qwen3.8-Flash-Next:** `~153 MiB` `F32` / `~99 MiB` `F16` per checkpoint (36L DeltaNet + Conv1D + Layer-1 PLE conv/trigram window + 12L QSA 3-token tail + 5L DFlash2 SWA ring, guarded by `is_swa_complete()`).
- **Inkling-2-Mini:** `3.66 MiB` 192 short-conv histories + 40 SWA rings + DFlash2 SWA ring (automatically skipped in one-shot CLI mode so single-prompt TTFT pays zero snapshot cost).

On append-only multi-turn hits, `cache_n = lcp` with zero rollback; on partial divergence (such as multi-turn `<think>` stripping in Hermes), the engine restores the highest valid host checkpoint in milliseconds and prefills only the delta — sustaining **`83–99.99%` cache hits** at `200K–254K` context.
