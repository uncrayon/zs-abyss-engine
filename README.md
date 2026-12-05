<div align="center">

# `zs-abyss-engine`

**Zero-Dependency Rust + Custom AMD ROCm/HIP (`gfx1151`) LLM Inference Engine**

*Four isolated, hardware-tuned GPU inference engines and a continuous-batching OpenAI server in one single binary — built from scratch for AMD Strix Halo unified memory.*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-indigo.svg)](LICENSE)
[![Rust: Zero Crates](https://img.shields.io/badge/Rust-0%20External%20Crates-orange.svg)](Cargo.toml)
[![Target: AMD gfx1151](https://img.shields.io/badge/ROCm%20HIP-gfx1151%20RDNA%203.5-red.svg)](docs/kernels/gfx1151-guide.md)
[![Docs: MkDocs Material](https://img.shields.io/badge/Docs-GitHub%20Pages-00bcd4.svg)](https://uncrayon.github.io/zs-abyss-engine/)

**[Documentation Site](https://uncrayon.github.io/zs-abyss-engine/)** · **[Installation](docs/getting-started/installation.md)** · **[Quickstart](docs/getting-started/quickstart.md)** · **[CLI Reference](docs/getting-started/cli-and-env.md)** · **[Benchmarks](docs/benchmarks/overview.md)**

</div>

---

## What This Is (and Isn't)

`zs-abyss-engine` installs two standalone CLI tools — **`abyss`** (inference CLI and OpenAI-compatible HTTP/SSE server) and **`abyss_pack`** (streaming offline quantizer and safetensors-to-GGUF packer) — written in pure standard-library Rust (`0` external Cargo crates) paired with **23 hand-written AMD ROCm/HIP kernel translation units** (`0` compiler warnings, `0` register spills).

- **Hardware target:** Linux with AMD ROCm (`hipcc` + `libamdhip64`), engineered and benchmarked for **AMD Strix Halo (`gfx1151`, RDNA 3.5, 128 GB unified memory)** and portable to other AMD Wave32 GPUs via `ABYSS_GPU_ARCH`. A pure-Rust CPU fallback builds anywhere for `abyss_pack` and unit tests (`ABYSS_FORCE_CPU=1`).
- **Supported model families:** Rather than wrapping generic matrix code around every LLM ever released, `abyss` ships **four completely isolated, purpose-built engines** behind `--engine auto`. It is **not** a general-purpose runner for arbitrary Llama, Mistral, or Gemma GGUF files.

### Supported Models

| Model Family | Engine Key | Architecture | Speculative Decoding | Context & Serving |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B`** | `qwen4` (`qwen4moe`) | 40-layer hybrid MoE (256×top-8, 4-stream Hyper-Connections, 30 DeltaNet + 10 Sparse QSA, Layer-1 PLE) | Native 1-layer MTP (`K=1..4`) + 5-layer `DFlash2` (`B=1` & `B=2`) | Up to `1M` native ctx · `f16`/`q8_0`/`turbo4` KV · Continuous batching (`B<=8`) |
| **`Inkling-2-Mini`** | `inkling` (`inkling2_loop`) | 26B looped-core MoE (24 physical layers unrolled to 48 visits, 128×top-8, No-RoPE, verbatim `NVFP4`/`MXFP8`) | 5-layer `DFlash2` (`B=1` & `B=2`, Bellman/adaptive chain) | Up to `1M` (`turbo4`) · `f16`/`q8_0`/`turbo4` KV · Continuous batching (`B<=8`) |
| **`Qwen3.8-Flash-Next`** | `flash-next` (`qwen4exp`) | 177B sparse MoE (512×top-10, 4-stream Hyper-Connections, 51.2B NVMe-lazy PLE, 36 DeltaNet + 12 Sparse QSA) | 5-layer `DFlash2` (`B=1` & `B=2`, Bellman/adaptive chain) | `256K` ctx (`~3 GiB` GTT in `turbo4`) · Continuous batching (`B<=8`) |
| **`Qwen3.8-27B`** | `v2` (`qwen35`) | 27B dense hybrid (48 Gated DeltaNet + 16 Full GQA, Qwen3-VL vision support) | 5-layer `DFlash2` (`M=16` best-first tree) | `256K` ctx · `f16`/`q8_0`/`turbo4` KV · Append-only prefix caching |

---

## Install the CLI (`abyss` & `abyss_pack`)

Install both `abyss` and `abyss_pack` straight onto your `PATH` (typically `~/.cargo/bin`) so you can run them from anywhere:

```bash
# Option 1: Install directly from GitHub
cargo install --git https://github.com/uncrayon/zs-abyss-engine.git --locked

# Option 2: Clone and install locally
git clone https://github.com/uncrayon/zs-abyss-engine.git
cd zs-abyss-engine
cargo install --path . --locked
```

> **ROCm auto-detection:** On Linux, `build.rs` automatically detects `/opt/rocm-7.2.2/bin/hipcc`, `/opt/rocm/bin/hipcc`, or `/usr/bin/hipcc` and compiles for `gfx1151`. Override with `HIPCC=/path/to/hipcc` or `ABYSS_GPU_ARCH=gfx1100`, or pass `ABYSS_FORCE_CPU=1` for a CPU-only build. Prefer installing into `~/.local/bin` instead of `~/.cargo/bin`? Add `--root ~/.local`.

Verify your installation with the built-in synthetic self-test (no external model weights required):

```bash
abyss --version
abyss --help
abyss self-test
```

---

## 60-Second Quickstart

### 1. Pack Weights (Optional — Standard GGUFs Also Load Directly)

Standard GGUFs load directly with `abyss`. For official Hugging Face safetensors (or custom GPU-native quantization), pack them offline with `abyss_pack`:

```bash
# Example A: Inkling-2-Mini (copies official NVFP4/MXFP8 MoE weights verbatim in < 30 s)
abyss_pack \
  --input /path/to/inkling-2-mini/model-00001-of-00001.safetensors \
  --output /path/to/Inkling-2-Mini-Native-Q5-HQ.gguf \
  --format inkling-q5-hq

# Example B: Qwen4-35B-A3B directly from a multi-shard Hugging Face directory
abyss_pack pack-qwen4 \
  --input /path/to/Qwen4-35B-A3B-HF \
  --output /path/to/Qwen4-35B-A3B-Q8_0.gguf \
  --preset qwen4-q8
```

See [Quickstart](docs/getting-started/quickstart.md) for Hugging Face model links and packing recipes for all four model families and their `DFlash2` drafters.

### 2. Serve Any Supported Model

`abyss serve` auto-detects the model architecture from GGUF metadata and starts an OpenAI-compatible HTTP/SSE server supporting `/v1/chat/completions`, `/v1/responses` (including `previous_response_id`), `/v1/models`, and `/v1/metrics`:

```bash
abyss serve 127.0.0.1:8080 \
  --model /path/to/Inkling-2-Mini-Native-Q5-HQ.gguf \
  --draft-model /path/to/Inkling-2-Mini-DFlash2-Q5.gguf \
  --kv-type q8_0 \
  --ctx-size 131072 \
  --alias inkling-2-mini
```

Or run a quick one-shot prompt from the terminal:

```bash
abyss --model /path/to/Qwen4-35B-A3B-Q8_0.gguf \
  --prompt "Explain Walsh-Hadamard rotation in 3 concise bullet points." \
  --n-predict 256
```

### 3. Send a Streaming Request

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "reasoning_effort": "medium",
    "stream": true,
    "messages": [
      {"role": "user", "content": "Why does a looped transformer decouple physical layers from KV cache slots?"}
    ]
  }'
```

---

## Headline Benchmarks (AMD Strix Halo `gfx1151`, 128 GB UMA)

Measured sequentially on an idle **AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 32 MiB MALL, 256 GB/s LPDDR5X-8000, ROCm 7.2.2)** against `llama.cpp b12623` (ROCm) with bit-exact greedy parity checks between serial and speculative decoding.

| Metric | **Inkling-2-Mini** (`Native-Q5-HQ`, 16.1 GiB) | **Qwen3.8-Flash-Next** (`Native-Q4-HQ`, 67.7 GiB GPU) | **Qwen3.8-27B** (`Q8_0`, 27.1 GiB) |
| :--- | :--- | :--- | :--- |
| **Warm Load Time** | `1.5–1.7 s` (`hipMalloc` slabs) | `1.4–1.8 s` (`~25×` faster than `llama.cpp`) | `2.0 s` (zero-copy `mmap`) |
| **Short Prefill (`2K` / `1K`)** | `2,196 tok/s` (`5.4×` vs `llama.cpp` same GGUF) | `854 tok/s` (`+35%` vs `llama.cpp`) | `~510 tok/s` (`2.0 s` 1K TTFT) |
| **Serial Decode (`M=1`)** | `41.1 tok/s` (`2.0×` vs `llama.cpp`) | `30.9–33.0 tok/s` (2-part HIP Graph) | `7.6 tok/s` (LPDDR5X roofline) |
| **Speculative Decode (`DFlash2`)** | `74.9–79.4 tok/s` (`82.5` on `Native-Q5`) | `63.0–75.8 tok/s` (bit-exact greedy parity) | `31.4–32.6 tok/s` (`M=16` tree) |
| **Concurrent Serving (`B=4`, `turbo4`)** | `77.6 tok/s` aggregate (`0` page leaks) | `64.9 tok/s` aggregate (`0` page leaks) | *(single-stream `v2` server)* |
| **Long Context (`250K–1M`)** | `725 tok/s` @ 245K · `1M` ctx passes in `26.1 GiB` GTT | `679 tok/s` prefill & `43.9 tok/s` decode @ 250K (`3.3 GiB` GTT) | `220 ms/round` @ 250K (`5.5 GiB` GTT in `turbo4`) |
| **250K Multi-Turn Coding Agent Score** | `97.5 / 100` (Hermes CLI, `8.6 min`) | `98.9 / 100` (`100.0` on `Q5-HQ`, `51.0 tok/s`) | `97.5 / 100` across `f16`, `q8_0`, and `turbo4` |

- **Qwen4-35B-A3B (`qwen4moe`):** Includes a full reproducible KV-cache matrix harness (`f16` / `q8_0` / `turbo4`), PyTorch BF16 parity verification, native 1-layer MTP (`K=1..4`) + 5-layer `DFlash2`, and continuous batching (`B=1..8`) under [`scripts/benchmark_qwen4/`](scripts/benchmark_qwen4/README.md).
- For complete benchmark tables, perplexity numbers, methodology, and raw certification reports, see [Certified Benchmarks](docs/benchmarks/overview.md) and [Reproducing Benchmarks](docs/benchmarks/reproducing.md).

---

## Key Engineering Highlights

- **Zero external Rust crates:** GGUF/safetensors I/O, BPE tokenizers, RFC-8259 order-preserving JSON, HTTP/1.1 + SSE serving, continuous batching, and HIP FFI all live in standard-library Rust — only `libamdhip64` and `libstdc++` are linked on ROCm.
- **Continuous batching with zero-leak radix prefix caching:** Shared 64-token paged KV pool (`q8_0` and `turbo4`), cost-weighted leaf eviction (protecting sleeping long-context orchestrator sessions from short subagent churn), dual-tier recurrent checkpoints, `B=1`/`B=2` batched `DFlash2`, and packed multi-sequence prefill across both `/v1/chat/completions` and `/v1/responses`.
- **100% GPU speculative decoding with bit-exact greedy parity:** Topology-matched drafting — `M=16` best-first trees for dense 27B, Bellman-optimal confidence-adaptive chains (`M=4..8`) for sparse/looped MoEs, and native 1-layer HIP-graph MTP (`K=1..4`) for Qwen4-35B-A3B.
- **4-bit `TurboQuant4` KV compression up to `1M` context:** Block Walsh-Hadamard rotation + 3-bit Lloyd-Max keys + 1-bit QJL residual signs + 4-bit values compiled with strict `-fno-fast-math -ffp-contract=off`, cutting 256K KV memory by ~3.6–4× with zero measurable accuracy drop on 250K agentic evaluations.
- **GPU-native quantization & zero-loss OCP packing (`abyss_pack`):** 8-byte-aligned `ABYSS_Q4_128Z6` / `ABYSS_Q5_128Z6` superblocks (34–52% faster than K-quants on `gfx1151`), verbatim `NVFP4`/`MXFP8` Inkling MoE packing with zero requantization loss, and direct multi-shard Hugging Face safetensors packing for Qwen4-35B-A3B.
- **Residency matched to unified memory:** Zero-copy `mmap + hipHostRegister` for fast 1–2 s startup, NVMe-lazy `MADV_RANDOM` isolation for Flash-Next's 26.8 GiB Layer-1 embedding table, and coalesced `<= 4 GiB` `hipMalloc` slabs with immediate `MADV_DONTNEED` eviction where device-local memory beats GTT snooping.

---

## Documentation Map

Browse the rendered documentation site at **[https://uncrayon.github.io/zs-abyss-engine/](https://uncrayon.github.io/zs-abyss-engine/)** or read the Markdown sources directly:

- **Getting Started:** [Installation](docs/getting-started/installation.md) · [Quickstart & Model Downloads](docs/getting-started/quickstart.md) · [CLI & Environment Reference](docs/getting-started/cli-and-env.md)
- **Architecture:** [System Overview](docs/architecture/overview.md) · [Qwen4-35B-A3B](docs/architecture/qwen4-35b-a3b.md) · [Inkling-2-Mini (Looped MoE)](docs/architecture/inkling-2-mini.md) · [Qwen3.8-Flash-Next (177B MoE)](docs/architecture/qwen38-flash-next.md) · [Qwen3.8-27B (Dense)](docs/architecture/qwen38-27b.md) · [Continuous Batching](docs/architecture/continuous-batching-spec.md)
- **GPU Kernels:** [AMD `gfx1151` HIP Guide](docs/kernels/gfx1151-guide.md) · [MoE & Looped Kernels](docs/kernels/moe-and-looped.md) · [TurboQuant4 (`1M` KV)](docs/kernels/turboquant4.md) · [GPU DFlash2 Speculation](docs/kernels/dflash2.md)
- **Quantization & Benchmarks:** [Quantization Formats & `abyss_pack`](docs/quantization/formats.md) · [Certified Benchmarks](docs/benchmarks/overview.md) · [Reproducing Results](docs/benchmarks/reproducing.md)

---

## Contributing & License

- See [CONTRIBUTING.md](CONTRIBUTING.md) for engineering guidelines and verification commands, [CHANGELOG.md](CHANGELOG.md) for release history, and [SECURITY.md](SECURITY.md) for vulnerability reporting.
- Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
