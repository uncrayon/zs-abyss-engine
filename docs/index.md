---
title: Home
---

<div class="abyss-hero" markdown>

# `zs-abyss-engine`

**Zero-dependency Rust + custom AMD ROCm/HIP (`gfx1151`) LLM inference engine — four isolated GPU engines and a continuous-batching OpenAI server in one single binary.**

[Install & Quickstart](getting-started/quickstart.md){ .md-button .md-button--primary }
[Qwen4-35B-A3B](architecture/qwen4-35b-a3b.md){ .md-button }
[Continuous Batching](architecture/continuous-batching-spec.md){ .md-button }
[Certified Benchmarks](benchmarks/overview.md){ .md-button }

</div>

<div class="abyss-grid" markdown>
<div class="abyss-card" markdown>
**0 External Crates**
Pure Rust `std` runtime, continuous-batching OpenAI HTTP/SSE server (`/v1/chat/completions` & `/v1/responses`), tokenizers, and `abyss_pack`.
</div>
<div class="abyss-card" markdown>
**4 Isolated GPU Engines**
Dedicated Rust + HIP backends for `Qwen4-35B-A3B`, `Inkling-2-Mini`, `Qwen3.8-Flash-Next` (177B), and `Qwen3.8-27B` across 23 `.hip` units.
</div>
<div class="abyss-card" markdown>
**0 Spills · Bit-Exact Speculation**
Hand-tuned `gfx1151` kernels with zero VGPR/SGPR spills, native 1-layer MTP, and 5-layer GPU `DFlash2` (`B=1` & `B=2`) matching serial greedy tokens.
</div>
<div class="abyss-card" markdown>
**1M-Context `TurboQuant4` KV**
4-bit Walsh-Hadamard + QJL KV cache compression fitting `256K` Flash-Next in `~3 GiB` GTT and `1M`-token Inkling in `9.14 GiB` persistent KV.
</div>
</div>

---

## Scope & Four-Engine Auto-Dispatch

Modern frontier models have fundamentally different memory, attention, and speculative-decoding physics: dense hybrid DeltaNet stacks (`Qwen3.8-27B`), 512-expert Hyper-Connection MoEs with 51.2B per-layer embeddings (`Qwen3.8-Flash-Next`), looped-core No-RoPE Transformers (`Inkling-2-Mini`), and compact 256-expert hybrid MoEs with native Multi-Token Prediction (`Qwen4-35B-A3B`).

Instead of branching through one monolithic matrix loop, `zs-abyss-engine` compiles **four strictly isolated engines** into a single `abyss` CLI binary. Passing `--engine auto` (the default) reads GGUF metadata and routes straight to the matching backend:

```mermaid
flowchart LR
    CLI["abyss serve --model model.gguf"] --> INSPECT["Inspect GGUF general.architecture"]
    INSPECT -->|"qwen4moe"| Q4["Qwen4Engine — 35B-A3B MoE · 4-Stream HC · Sparse QSA · MTP + DFlash2 · B<=8"]
    INSPECT -->|"inkling2_loop"| INK["InklingEngine — 26B Looped MoE · 24->48 Visits · NVFP4/MXFP8 · 1M TurboQuant4 · B<=8"]
    INSPECT -->|"qwen4exp"| FN["FlashNextEngine — 177B 512x10 MoE · NVMe PLE · Sparse QSA · B<=8"]
    INSPECT -->|"qwen35"| V2["Qwen38Engine — 27B Dense · 48 DeltaNet + 16 GQA · M=16 DFlash2 Tree"]
    Q4 --> CB["Continuous-Batching OpenAI Server (/v1/chat/completions, /v1/responses, /v1/metrics)"]
    INK --> CB
    FN --> CB
    V2 --> SRV["Single-Stream OpenAI Server (/v1/chat/completions, /v1/models)"]
```

!!! info "Target Hardware & Supported Models"
    `abyss` is built for **Linux with AMD ROCm** — tuned and benchmarked on **AMD Strix Halo (`gfx1151`, RDNA 3.5, 128 GB unified memory)** and portable to other AMD Wave32 GPUs (`ABYSS_GPU_ARCH`). A pure-Rust CPU path builds on any OS for `abyss_pack` and unit tests (`ABYSS_FORCE_CPU=1`). Only the four model families above are supported (not arbitrary Llama, Mistral, or Gemma GGUFs).

---

## Certified Performance Summary (`gfx1151` Strix Halo, 128 GB UMA)

Measured on an idle **AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 32 MiB MALL, 256 GB/s LPDDR5X-8000, ROCm 7.2.2)** against `llama.cpp b12623` (ROCm & Vulkan). See [Certified Performance](benchmarks/overview.md) for full tables, perplexity, and methodology.

| Engine / Model | Workload | Baseline (`llama.cpp b12623` ROCm unless noted) | `zs-abyss-engine` | Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Inkling-2-Mini** (`Native-Q5-HQ`) | `2K` prompt prefill (`pp2048`) | `377.1 tok/s` (`UD-Q4_K_XL`) | **`2,196.2 tok/s`** (`2,041.8` same GGUF) | **`5.4×`** faster on identical GGUF |
| **Inkling-2-Mini** (`Native-Q5-HQ`) | Decode (`M=1` / `DFlash2` / `B=4`) | `22.5 tok/s` serial | **`41.1`** / **`74.9–79.4`** / **`77.6 tok/s`** (`B=4`) | **`2.0×`** serial; **`82.5 tok/s`** peak (`Native-Q5`) |
| **Inkling-2-Mini** (`Native-Q5-HQ`) | Long context (`250K–1M`) | Qwen3.8-27B MRCR: `38.0%` | 250K agentic **`97.5/100`** · MRCR `516K` **`100%`** · **`1M` `turbo4` PASS** | `1M` ctx runs in `26.1 GiB` peak GTT |
| **Qwen3.8-Flash-Next** (`Native-Q4-HQ`) | Prefill (`2K` / `250.5K`) | `630.6 tok/s` (`2K`) · timeout @ `245K` | **`854.0 tok/s`** (`2K`) · **`678.8 tok/s`** (`250.5K`) | **`+35%`** short; flat scaling at `250K` |
| **Qwen3.8-Flash-Next** (`Native-Q4-HQ`) | Decode (`1K` / `250K` agentic / `B=4`) | `42.4–47.5 tok/s` (`1K`) · `4.6 tok/s` (`250K`)* | **`63.0–75.8`** (`1K`) · **`51.0`** (`250K`) · **`64.9 tok/s`** (`B=4`) | **`11.1×`** faster & **`29×`** less GTT at `250K` |
| **Qwen3.8-Flash-Next** (`Native-Q4-HQ`) | Quality (completed within `64K` budget) | Published BF16: GPQA `91.7`, LCB v6 `91.9` | **`93.6%`** GPQA · **`94.2%`** LCB v6 · **`98.9–100/100`** 250K agentic | Matches BF16 on non-truncated runs |
| **Qwen3.8-27B** (`Q8_0` + `DFlash2`) | `1K` TTFT & `M=16` decode | `3.33 s` TTFT · `172–180 ms/rd` (`M=8`) | **`2.00 s`** TTFT · **`31.4–32.6 tok/s`** (`166.3 ms/rd`, `M=16`) | `2×` wider tree in less time per round |
| **Qwen3.8-27B** (`Q8_0` + `DFlash2`) | `250K` decode & agentic audit | Pre-WMMA scalar: `680–733 ms/rd` | **`220.0 ms/rd`** (`q8_0`) · **`97.5/100`** on `f16`/`q8_0`/`turbo4` | **`3.3×`** WMMA speedup; `0.0` loss from `turbo4` |

*\*Flash-Next 250K agentic `llama.cpp` reference ran on `llama.cpp-qwen4exp-latest` (`UD-Q4_K_XL`, `f16` KV, `86.6 GiB` GTT). `Qwen4-35B-A3B` (`qwen4moe`) includes its own reproducible KV-matrix benchmark and PyTorch parity harness under [`scripts/benchmark_qwen4/`](benchmarks/reproducing.md#4-qwen4-35b-a3b-kv-matrix-suite-scriptsbenchmark_qwen4).*

---

## Where to Go Next

- **Installing & running your first model:** Start with [Installation](getting-started/installation.md) (`cargo install --path .`) and [Quickstart](getting-started/quickstart.md).
- **Serving multiple agents or users concurrently:** Read [Continuous Batching](architecture/continuous-batching-spec.md) for the radix prefix tree, zero-leak KV reclamation, and `/v1/responses` API.
- **Exploring model internals:** Dive into [Qwen4-35B-A3B](architecture/qwen4-35b-a3b.md), [Inkling-2-Mini](architecture/inkling-2-mini.md), [Qwen3.8-Flash-Next](architecture/qwen38-flash-next.md), or [Qwen3.8-27B](architecture/qwen38-27b.md).
- **Writing AMD ROCm / HIP kernels:** Start with the [AMD `gfx1151` HIP Kernel Guide](kernels/gfx1151-guide.md), then inspect [MoE & Looped Kernels](kernels/moe-and-looped.md), [TurboQuant4](kernels/turboquant4.md), and [GPU DFlash2](kernels/dflash2.md).
- **Reproducing benchmarks & verifying parity:** See [Certified Performance](benchmarks/overview.md) and [Reproducing Benchmarks](benchmarks/reproducing.md).
