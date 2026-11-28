<div align="center">

# `zs-abyss-engine`

**Zero-External-Crate Rust + Custom AMD RDNA 3.5 (`gfx1151`) ROCm/HIP Inference Engine**

*Three clean-slate, isolated GPU inference engines in one single binary — engineered from silicon rooflines up for AMD Strix Halo unified memory (`128 GB` LPDDR5X-8000).*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-indigo.svg)](LICENSE)
[![Rust: Zero Crates](https://img.shields.io/badge/Rust-0%20External%20Crates-orange.svg)](Cargo.toml)
[![Target: AMD gfx1151](https://img.shields.io/badge/ROCm%20HIP-gfx1151%20RDNA%203.5-red.svg)](https://uncrayon.github.io/zs-abyss-engine/kernels/gfx1151-guide/)
[![Docs: MkDocs Material](https://img.shields.io/badge/Docs-GitHub%20Pages-00bcd4.svg)](https://uncrayon.github.io/zs-abyss-engine/)

**[Documentation](https://uncrayon.github.io/zs-abyss-engine/)** · **[Quickstart](https://uncrayon.github.io/zs-abyss-engine/getting-started/quickstart/)** · **[Looped Transformer Deep Dive](https://uncrayon.github.io/zs-abyss-engine/architecture/inkling-2-mini/)** · **[gfx1151 Kernel Guide](https://uncrayon.github.io/zs-abyss-engine/kernels/gfx1151-guide/)** · **[Certified Benchmarks](https://uncrayon.github.io/zs-abyss-engine/benchmarks/overview/)**

</div>

---

## Why `zs-abyss-engine`?

`zs-abyss-engine` (`abyss` + `abyss_pack`) is a from-scratch **~54K LOC pure-Rust `std`** runtime paired with **~50K LOC of hand-written AMD RDNA 3.5 (`gfx1151`) HIP kernels** across **19 `.hip` translation units** — **zero external Cargo crates**, **zero compiler warnings**, and **zero VGPR/SGPR register spills (`ScratchSize = 0`)**.

Instead of layering model hacks onto a generic matrix wrapper, `abyss` ships **three completely isolated, hardware-roofline-tuned engines** behind one OpenAI-compatible HTTP/SSE server with automatic GGUF detection (`--engine auto`):

1. **`Inkling-2-Mini` (`inkling2_loop`)** — **26.07B Looped-Core MoE** (`24` physical layers unrolled into `48` logical visits, No-RoPE relative bias, 192 short-convs, verbatim `NVFP4`/`MXFP8`, `1M`-context `TurboQuant4`).
2. **`Qwen3.8-Flash-Next` (`qwen4exp`)** — **176.94B Sparse MoE** (`512×top-10`, 4-stream Hyper-Connections, 51.2B NVMe-lazy PLE, 4× pooled QSA Lightning Indexer, custom `ABYSS_Q4/Q5_128Z6`).
3. **`Qwen3.8-27B` (`v2` / `qwen35`)** — **27B Dense Hybrid** (48 Gated DeltaNet + 16 Full GQA, Chunk-16 WY/UT prefill, `M=16` best-first DFlash2 trees, 250K append-only prefix caching).

---

## Certified 3-Engine Headline Benchmarks (AMD Strix Halo `gfx1151`, 128 GB UMA)

All results below were measured on an idle **AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 32 MiB MALL, 256 GB/s LPDDR5X-8000, ROCm 7.2.2)** with clean GPU teardown and zero errors.

| Metric | **Inkling-2-Mini (`26B` Looped MoE)** | **Qwen3.8-Flash-Next (`177B` Sparse MoE)** | **Qwen3.8-27B (`27B` Dense `Q8_0`)** |
| :--- | :--- | :--- | :--- |
| **Recommended Model** | `Native-Q5-HQ` (`16.11 GiB`, 0% MoE loss) | `Abyss-Native-Q4-HQ` (`67.67 GiB` GPU + `26.82 GiB` NVMe PLE) | `Qwen3.8-27B-Q8_0` (`27.05 GiB`) |
| **Warm Load Time** | **`1.52–1.72 s`** (`hipMalloc` slabs; `0.59 s` zero-copy) | **`1.37–1.79 s`** (`25–75×` faster than `llama-server`) | **`2.00 s`** (zero-copy `mmap`) |
| **Short Prefill (`pp2048` / `1K`)** | **`2,211.5 tok/s`** (`Native-Q5 q8_0`) · **`2,196.2 tok/s`** (`Q5-HQ`) · **`5.41×`** `llama.cpp b12623` ROCm! | **`854.0 tok/s`** (`2.40 s` @ `pp2048`, **`+35.4%`** vs `llama.cpp b12623` ROCm; `690.9 t/s` same GGUF) | **`~510 tok/s`** (`1.98–2.00 s` 1K HTTP TTFT, **`4.1×`** vs legacy) |
| **Serial Decode (`M=1`)** | **`43.7–44.8 tok/s`** (`Native-Q5`) · **`41.1 tok/s`** (`Q5-HQ`, **`2.00×`** `llama.cpp b12623`) | **`30.9–33.0 tok/s`** (2-part HIP Graph `+7.8%`, **`+41–64%`** vs `llama.cpp` ROCm) | **`7.58 tok/s`** (27.2 GB/tok LPDDR5X roofline) |
| **DFlash2 Speculative Decode** | **`78.2–82.5 tok/s`** (`Native-Q5`) · **`74.9–79.4 tok/s`** (`Q5-HQ`, **`29/29 EXACT(128)`**) | **`75.81 tok/s`** (`code_128 turbo4 auto`) · **`63.0–63.9 tok/s`** (`q8_0`/`f16`, **`128/128 EXACT`**) | **`32.58 tok/s`** (`turbo4` `M=16`) · **`31.41 tok/s`** (`f16`, **`512/512 EXACT`**) |
| **Long-Context Scaling (`250K–1M`)** | **`725 t/s`** @ 245K → **`419 t/s`** @ 516K (`q8_0`); **`1M` (`1,048,576`) `turbo4` PASS** (`26.13 GiB` GTT!) | **`678.8 tok/s`** prefill & **`43.88 tok/s`** decode @ `250.5K` (**`3.28 GiB` GTT**, `3/3` E·M·L, `64/64 EXACT`) | **`220.0 ms/rd`** @ `250.5K` (`q8_0`, **`~25.8 tok/s`** @ 80% acc, **`3.33×`** WMMA, `5.48 GiB` GTT `turbo4`) |
| **250K Real Hermes Agentic Audit** | **`97.5 / 100`** (`8.56 min`, `9/9` canaries, `15/15` TC; smoke **`100.0/100`**) | **`100.0 / 100`** (`Q5-HQ` & `Mix-Q4-HQ`) · **`98.9 / 100`** (`Q4-HQ`, **`51.01 t/s`** = **`11.1×`** `llama.cpp`!) | **`97.5 / 100`** across **all 3 KV modes** (`q8_0`/`f16`/`turbo4`, `0.0` loss from 4-bit KV!) |
| **Certified Quality / Model-Card** | WikiText-2 **`5.9362`** (lossless vs `UD-Q4_K_XL` `5.9333`); **MRCR v2 `516K`: `100.0%` verbatim** (`41.03%` avg) | WikiText-2 **`4.0503`** (`Q5-HQ`) / **`4.0683`** (`Q4-HQ`); **Completed @ `64K` matches BF16** (`93.6%` GPQA, `94.2%` LCB v6) | **`512/512`** (`1K`) + **`64/64`** (`32K–250K`) **0.0 ULP bit-exact** greedy parity |

> Full raw certification archives live in [`docs/reports/INKLING_2_MINI_ENGINE_REPORT.md`](docs/reports/INKLING_2_MINI_ENGINE_REPORT.md), [`docs/reports/QWEN38_FLASH_NEXT_ENGINE_REPORT.md`](docs/reports/QWEN38_FLASH_NEXT_ENGINE_REPORT.md), and [`docs/reports/QWEN38_27B_RUST_ENGINE_REPORT.md`](docs/reports/QWEN38_27B_RUST_ENGINE_REPORT.md).

---

## Key Technical Innovations

- **Zero-External-Crate Rust + Custom `gfx1151` HIP Stack:** Compiles directly with `cargo build --release --features rocm` using only Rust `std`, `hipcc`, and `libamdhip64`. Over **1,600+ audited zero-spill kernels** in Flash-Next (`962`) & Inkling-2-Mini (`640`) plus the complete Qwen3.8-27B `v2` & legacy suites across **19 `.hip` translation units** — **0 warnings, 0 VGPR/SGPR spills, 0 FP32 atomics** in Flash-Next decode.
- **Verbatim Zero-MoE-Loss `NVFP4 (106)` & `MXFP8 (107)` on RDNA 3.5:** Directly packs official `thinkingmachines/Inkling-2-Mini` safetensors with **0% MoE double-quantization** and unpacks OCP `E2M1` in **10 VALU ops** (`v_perm_b32`) and `E4M3FN` 2-at-a-time straight into FP16 WMMA at **`48.3 TFLOPS` (87% of `gfx1151` silicon peak)**.
- **Silicon-Co-Designed `ABYSS_Q4_128Z6 (104)` & `ABYSS_Q5_128Z6 (105)`:** 8-byte-aligned 128-element superblocks (`4×32` sub-blocks, zero cross-byte bitfields) hitting **`230.5 GB/s`** (`M=1`) and **`181.4 GB/s`** (`M=8`) via `Sub32` `sudot4` — **`1.38–1.52×` faster** than GGUF `Q4_K`/`Q5_K` at identical `4.50 / 5.50 bpw` and within `0.04–0.08 dB` SQNR.
- **Super-Fused MALL-Resident Looped Controller (`inkling_loop_ctrl_fused`):** Exploits RMSNorm algebraic linearity to eliminate `37.7 MB` `d_ctrl_concat` DRAM traffic and caps the persistent grid to `<= 68` WGs (`30.1 MB < 32 MiB` MALL), slashing Inkling's 96 rank-64 cross-pass controllers **`2.27×` (`120.3 → 52.9 ms`)**.
- **100% GPU-Resident `DFlash2` Speculative Decoding:** Topology-aware across all three engines — `M=16` best-first trees for dense 27B (`+0%` weight-sweep tax), Bellman-optimal confidence-adaptive linear chains (`M=4..8`) for 512-expert MoE and 48-visit looped MoE — with **100% bit-exact greedy parity** and rollback-safe batched commit.
- **`1M`-Context `TurboQuant4` KV Compression:** Block Walsh-Hadamard rotation + 3-bit Lloyd-Max K + 1-bit QJL residual signs + 4-bit V paired with Shared-KV FP16 WMMA decode, fitting **`262K` in `2.39 GiB` (`1.95 GiB` sparse QSA)** and **`1,048,576` (`1M`) tokens in `9.14 GiB`** with **`+0.07` PPL** and **`0.0` accuracy drop** on 250K Helios audits.
- **51.2B NVMe-Lazy PLE & Coalesced `hipMalloc` Slabs:** Keeps Flash-Next's `26.82 GiB` Layer-1 PLE table untouched on NVMe (`MADV_RANDOM`, `0.046 ms` overlapped behind Layer 0) while giving Inkling coalesced `<= 4 GiB` `hipMalloc` slabs with immediate `MADV_DONTNEED` eviction (`1.57 s` load, `349 MiB` RSS, `+8–9%` prefill).

---

## 60-Second Quickstart

### 1. Build & Verify

```bash
git clone https://github.com/uncrayon/zs-abyss-engine.git
cd zs-abyss-engine

# ROCm / AMD gfx1151 build (uses /opt/rocm-7.2.2 or /opt/rocm automatically; set ABYSS_GPU_ARCH if needed)
export HIPCC="/opt/rocm/bin/hipcc"
export ABYSS_GPU_ARCH="gfx1151"

cargo build --release --features rocm --bin abyss --bin abyss_pack
cargo test --features rocm
./target/release/abyss --self-test
```

*(No ROCm GPU on the host? Run `ABYSS_FORCE_CPU=1 cargo test` and `ABYSS_FORCE_CPU=1 cargo build --release --bins` for the pure-Rust CPU path.)*

### 2. Pack Official Weights (Optional — Standard GGUFs Also Load Directly)

```bash
# Inkling-2-Mini: Direct zero-MoE-loss pack from official safetensors (< 30 s)
./target/release/abyss_pack \
  --input /path/to/models/inkling-2-mini/model-00001-of-00001.safetensors \
  --output /path/to/models/Inkling-2-Mini-Native-Q5-HQ.gguf \
  --format inkling-q5-hq

./target/release/abyss_pack \
  --input /path/to/models/inkling-2-mini-dflash2/model.safetensors \
  --output /path/to/models/Inkling-2-Mini-DFlash2-Q5.gguf \
  --format inkling-dflash2-q5
```

### 3. Serve Any of the 3 Models with `--engine auto`

```bash
# Inkling-2-Mini (`2,196 t/s` prefill, `75–79 t/s` DFlash2, `516K` in `q8_0` or `1M` in `turbo4`)
ABYSS_INKLING_PREFILL_CHUNK=2048 ./target/release/abyss \
  --engine auto \
  --model /path/to/models/Inkling-2-Mini-Native-Q5-HQ.gguf \
  --draft-model /path/to/models/Inkling-2-Mini-DFlash2-Q5.gguf \
  --kv-type q8_0 --ctx-size 131072 \
  --alias inkling-2-mini --serve 127.0.0.1:8080
```

Query the OpenAI-compatible `/v1/chat/completions` endpoint with streaming, `reasoning_effort`, and tool calling:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "reasoning_effort": "medium",
    "stream": true,
    "messages": [{"role": "user", "content": "Explain why a looped transformer decouples physical layers from KV cache slots."}]
  }'
```

---

## Documentation Map

Explore the complete documentation site at **[https://uncrayon.github.io/zs-abyss-engine/](https://uncrayon.github.io/zs-abyss-engine/)**:

- **Getting Started:** [Installation](https://uncrayon.github.io/zs-abyss-engine/getting-started/installation/) · [Quickstart](https://uncrayon.github.io/zs-abyss-engine/getting-started/quickstart/) · [CLI & Environment Variables](https://uncrayon.github.io/zs-abyss-engine/getting-started/cli-and-env/)
- **Architecture:** [System Overview](https://uncrayon.github.io/zs-abyss-engine/architecture/overview/) · [Qwen3.8-27B (`v2`)](https://uncrayon.github.io/zs-abyss-engine/architecture/qwen38-27b/) · [Qwen3.8-Flash-Next (177B)](https://uncrayon.github.io/zs-abyss-engine/architecture/qwen38-flash-next/) · [Inkling-2-Mini (Looped MoE)](https://uncrayon.github.io/zs-abyss-engine/architecture/inkling-2-mini/)
- **GPU Kernels:** [AMD `gfx1151` HIP Guide](https://uncrayon.github.io/zs-abyss-engine/kernels/gfx1151-guide/) · [MoE & Looped Kernels](https://uncrayon.github.io/zs-abyss-engine/kernels/moe-and-looped/) · [TurboQuant4 (`1M` KV)](https://uncrayon.github.io/zs-abyss-engine/kernels/turboquant4/) · [GPU DFlash2](https://uncrayon.github.io/zs-abyss-engine/kernels/dflash2/)
- **Quantization & Benchmarks:** [Quantization Formats & `abyss_pack`](https://uncrayon.github.io/zs-abyss-engine/quantization/formats/) · [Certified Benchmarks](https://uncrayon.github.io/zs-abyss-engine/benchmarks/overview/) · [Reproducing Results](https://uncrayon.github.io/zs-abyss-engine/benchmarks/reproducing/)

---

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for full terms.
