---
title: Home
---

<div class="abyss-hero" markdown>

# `zs-abyss-engine`

**Zero-external-crate Rust + custom AMD RDNA 3.5 (`gfx1151`) ROCm/HIP inference engine — engineered from silicon rooflines up for unified memory.**

[Get Started](getting-started/quickstart.md){ .md-button .md-button--primary }
[Looped Transformer Deep Dive](architecture/inkling-2-mini.md){ .md-button }
[Certified Benchmarks](benchmarks/overview.md){ .md-button }

</div>

<div class="abyss-grid" markdown>
<div class="abyss-card" markdown>
**0 External Crates**
~54K LOC pure Rust `std` runtime + HTTP/SSE OpenAI server + BPE tokenizers + `abyss_pack`.
</div>
<div class="abyss-card" markdown>
**0 Spills · 0 Warnings**
~50K LOC custom `gfx1151` HIP kernels across 19 translation units (`962` Flash-Next + `640` Inkling + full `v2` 27B suite).
</div>
<div class="abyss-card" markdown>
**2,211 tok/s · 82.5 tok/s**
Inkling-2-Mini beats `llama.cpp b12623` by **5.41×** on prefill and **3.6×** on decode with verbatim `NVFP4`/`MXFP8`.
</div>
<div class="abyss-card" markdown>
**1M Context in 9.14 GiB**
No-RoPE `TurboQuant4` + sparse `QSA` deliver `100%` MRCR @ `516K` (`q8_0`) and `1,048,576`-token execution (`turbo4`).
</div>
</div>

---

## Vision & Three-Engine Auto-Dispatch

Modern frontier models no longer share one monolithic architecture: dense hybrid DeltaNet stacks (`Qwen3.8-27B`), ultra-sparse 512-expert Hyper-Connection MoEs with 51.2B per-layer embeddings (`Qwen3.8-Flash-Next`), and looped-core No-RoPE Transformers (`Inkling-2-Mini`) have completely different memory, caching, and speculative-decoding physics.

`zs-abyss-engine` compiles **three strictly isolated engines** into one single `abyss` binary. Every engine has its own dedicated `src/<engine>/` module and its own `kernels/<engine>_*.hip` translation units, so optimizations for a looped MoE never destabilize a 177B sparse MoE or a 27B dense model. Passing `--engine auto` (the default) inspects GGUF metadata and routes straight to the exact backend:

```mermaid
flowchart LR
    CLI["abyss --engine auto --model model.gguf"] --> INSPECT["Inspect GGUF general.architecture"]
    INSPECT -->|"inkling2_loop / inkling2"| INK["InklingEngine — 24 phys to 48 visits · hipMalloc slabs · NVFP4/MXFP8 · 1M TurboQuant4"]
    INSPECT -->|"qwen4exp"| FN["FlashNextEngine — 177B 512x10 MoE · 4-Stream HC · NVMe PLE · Sparse QSA · 2-Part HIP Graph"]
    INSPECT -->|"qwen35 (Q8_0)"| V2["Qwen38Engine — 27B Dense · 48 DeltaNet + 16 Full GQA · M=16 DFlash2 Tree · GQA x M WMMA"]
    INK --> SRV["Shared Zero-Dep OpenAI HTTP/SSE Server (src/server.rs)"]
    FN --> SRV
    V2 --> SRV
```

---

## Unified Certified Performance Matrix (`gfx1151` Strix Halo, 128 GB UMA)

Every measurement below was collected on an idle **AMD Ryzen AI Max+ 395 + Radeon 8060S (`gfx1151`, RDNA 3.5, 40 CUs, 32 MiB MALL, 128 GB LPDDR5X-8000 at 256 GB/s peak / 225.8 GB/s sustained, ROCm 7.2.2)** against freshly pulled `llama.cpp b12623` (`ROCm` & `Vulkan`), AMD Loom, community references, and official BF16 model cards.

| Engine / Model | Metric | Baseline Reference | **`zs-abyss-engine` Certified Result** | Advantage |
| :--- | :--- | :--- | :--- | :--- |
| **Inkling-2-Mini** (`Native-Q5` / `Q5-HQ`) | `pp2048` Prefill (`c2048`) | `llama.cpp b12623` ROCm: `377.1 t/s` · Vk: `396.0 t/s` · Loom: `1,857 t/s` · `@qtnx_`: `2,000 t/s` | **`2,211.5 t/s`** (`Native-Q5 q8_0`) · **`2,196.2 t/s`** (`Q5-HQ`) · **`2,041.8 t/s`** (`UD-Q4_K_XL`) | **`5.41×`** `b12623` ROCm same GGUF · **`+10.6%`** vs `@qtnx_` |
| **Inkling-2-Mini** (`Native-Q5` / `Q5-HQ`) | Decode (`M=1` / `DFlash2-Q5`) | `llama.cpp b12623` ROCm/Vk `M=1`: `22.5 / 22.4 t/s` · `@qtnx_` DFlash2: `64 t/s` | **`43.7–44.8 t/s`** (`M=1`) · **`78.2–82.5 t/s`** (`Native-Q5`) · **`74.9–79.4 t/s`** (`Q5-HQ`, `29/29 EXACT`) | **`2.00×`** serial · **`+22–29%`** vs `@qtnx_` |
| **Inkling-2-Mini** (`Native-Q5-HQ`) | Long Context (`250K–1M`) & Quality | `UD-Q4_K_XL` PPL `5.9333` · Qwen3.8-27B MRCR `38.0%` | PPL **`5.9362`** (`q8_0`, lossless) · 250K Hermes **`97.5/100`** (`8.56m`) · **MRCR `516K`: `100.0%`** · **`1M` `turbo4` PASS (`26.13 GiB`)** | Beats `Qwen3.8-27B` on MRCR `256K–512K` (`41.03%`) |
| **Qwen3.8-Flash-Next** (`Native-Q4-HQ` / `Q5-HQ`) | Prefill (`pp2048` / `250.5K`) | `llama.cpp b12623` ROCm `Mix-Q4-HQ`: `630.6 t/s` · `b12623` `245K`: timeout `>1,200 s` | **`854.0 t/s`** (`2.40 s` @ 2K) · **`690.9 t/s`** (`Mix-Q4-HQ` same GGUF) · **`678.8 t/s`** @ `250.5K` (`3.28 GiB` GTT) | **`+35.4%`** short · **`+9.6%`** same GGUF · **`3.55×`** Pass 5 @ 250K |
| **Qwen3.8-Flash-Next** (`Native-Q4-HQ` / `Q5-HQ`) | Decode (`1K` / `250K` Hermes) | `llama.cpp b12623` DFlash2: `42.4–51.6 t/s` · `llama.cpp` 250K Hermes: `4.61 t/s`, `86.6 GiB` GTT, timeout | **`75.81 t/s`** (`code_128 turbo4 auto`) · **`63.0–63.9 t/s`** (`q8_0`/`f16`) · **250K Hermes: `100.0/100`** (`Q5-HQ`) / **`98.9/100`** (`Q4-HQ`, **`51.01 t/s`**, `2.97 GiB` GTT) | **`+47–79%`** short · **`11.07×`** 250K decode · **`29.2×`** less GTT |
| **Qwen3.8-Flash-Next** (`Native-Q4-HQ`) | Model-Card vs Published BF16 | Published BF16 (`131K–262K` budget): IFBench `81.3`, GPQA `91.7`, LCB v6 `91.9` | Non-truncated within `64K`: **`80.68%` IFBench**, **`93.58%` GPQA** (Physics **`96.51%`**), **`94.24%` LCB v6** (`0` GPQA/LCB loops over `10.11M` tok) | **Matches BF16** within `64K` budget |
| **Qwen3.8-27B** (`v2`, `Q8_0` + `DFlash2`) | `1K` TTFT & Hot Decode (`M=16`) | Legacy HEAD: `8.15 s` / `23.9 t/s` · `llama.cpp`: `3.33 s` / `172–180 ms/rd` (`M=8`) | **`1.98–2.00 s`** TTFT · **`32.58 t/s`** (`turbo4`) / **`31.41 t/s`** (`f16`, `166.3 ms/rd` for `M=16`!, **`512/512 EXACT`**) | **`4.1×`** faster TTFT · `2×` wider tree in less time |
| **Qwen3.8-27B** (`v2`, `Q8_0` + `DFlash2`) | `250K` Agentic & WMMA Decode | Pre-WMMA scalar: `680–733 ms/rd` (`8.1–8.9 t/s`) · `llama.cpp` `b10815`: `11.7/100` | **`97.5 / 100`** across **all 3 KV modes** (`0.0` loss from `turbo4`, `5.48 GiB` GTT) · Post-WMMA **`220.0 ms/rd`** (`q8_0`, **`~25.8 t/s`** @ 80% acc, `64/64 EXACT`) | **`3.33×`** 250K round speedup · **0.0** 4-bit KV loss |

---

## Where to Go Next

- **New to `zs-abyss-engine`?** Follow [Installation](getting-started/installation.md) and the 60-second [Quickstart](getting-started/quickstart.md).
- **Want to understand looped transformers on real GPU silicon?** Read the [Inkling-2-Mini Deep Dive](architecture/inkling-2-mini.md) — including the 4 looped intuitions that fail on Strix Halo and the `swa_kv_cap = 3072` post-mortem.
- **Learning AMD ROCm / HIP optimization?** Start with the beginner-to-expert [AMD `gfx1151` HIP Kernel Guide](kernels/gfx1151-guide.md), then dive into [MoE & Looped Kernels](kernels/moe-and-looped.md), [TurboQuant4](kernels/turboquant4.md), and [GPU DFlash2](kernels/dflash2.md).
- **Looking for raw methodology and full tables?** Browse [Certified Performance](benchmarks/overview.md), [Reproducing Benchmarks](benchmarks/reproducing.md), and the three full engineering reports under **Benchmarks → Full Engineering Reports**.
