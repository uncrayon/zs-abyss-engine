# Installation & Build Verification

`zs-abyss-engine` builds two binaries — **`abyss`** (the inference engine and OpenAI HTTP/SSE server) and **`abyss_pack`** (the streaming zero-dependency GGUF/safetensors quantizer and packer) — with **zero external Cargo crates**.

---

## Hardware & Software Prerequisites

### Recommended GPU Target (ROCm / HIP)

| Component | Certified Configuration | Notes |
| :--- | :--- | :--- |
| **GPU / APU** | AMD Radeon 8060S (`gfx1151`, RDNA 3.5, 40 CUs, 32 MiB MALL) — e.g. Ryzen AI Max+ 395 / Strix Halo 128 GB UMA | Other RDNA 3 / 3.5 / 4 Wave32 GPUs (`gfx1100`, `gfx1200`, `gfx1201`) can target `ABYSS_GPU_ARCH=<arch>` |
| **OS & Kernel** | Ubuntu Linux (kernel `6.12+` / `7.0` with unified GTT pool configured) | Uses Linux `mmap(PROT_READ \| MAP_PRIVATE)`, `madvise(MADV_RANDOM / MADV_DONTNEED)`, and `/proc/meminfo` headroom guards |
| **ROCm Toolkit** | **ROCm 7.2.2** (`amdclang++` / `hipcc` + `libamdhip64`) | `build.rs` auto-detects `/opt/rocm-7.2.2/bin/hipcc`, `/opt/rocm/bin/hipcc`, `/usr/bin/hipcc`, or explicit `HIPCC` |
| **Rust Toolchain** | Stable Rust (`rustc` / `cargo`, 2021 edition) | Zero crates.io downloads required (`Cargo.toml` has **0** `[dependencies]`) |
| **Python (optional)** | Python `3.10+` stdlib only | Used exclusively by portable benchmark scripts under `scripts/` |

### Pure-CPU Fallback (Any Host / CI)

`abyss` and `abyss_pack` also compile cleanly without ROCm installed (or when `ABYSS_FORCE_CPU=1` is set). The pure-Rust CPU path implements all GGUF/safetensors readers, BPE tokenizers, `TurboQuant4` reference math, OpenAI HTTP/JSON/chat framing, and all `abyss_pack` quantization pipelines (`106/106` CPU unit tests pass in CI).

---

## Minimum Memory Requirements by Model

Exact verified memory budgets on unified memory (UMA) or discrete VRAM:

| Model & Recipe | Disk Size | GPU-Resident Weights | `256K` KV + Runtime (`turbo4` / `q8_0`) | Minimum Recommended System |
| :--- | ---: | ---: | :---: | :--- |
| **Inkling-2-Mini `Native-Q5-HQ`** + `DFlash2-Q5` | `16.11 + 0.36 GiB` | `16.47 GiB` (`hipMalloc` slabs) | `2.39 GiB` / `4.50 GiB` *(1M `turbo4`: `9.14 GiB`)* | **24–32 GB** VRAM/UMA (`<=256K`) · **32–48 GB** (`512K–1M`) |
| **Qwen3.8-27B `Q8_0`** + `DFlash2-Q8_0` | `27.05 + 1.92 GiB` | `27.27 GiB` (zero-copy `mmap`) | `5.48 GiB` / `9.73 GiB` (+`1.23 GiB` fixed) | **40–48 GB** VRAM · **48–64+ GB** UMA (`256K` w/ host ckpts) |
| **Qwen3.8-Flash-Next `Native-Q4-HQ`** + `DFlash2-Q4_0` | `95.12 GiB` (incl. `26.82 GiB` PLE) | **`67.67 GiB`** *(PLE stays NVMe-lazy!)* | **`2.97–3.28 GiB`** / `4.46 GiB` | **80–96 GB** VRAM · **128 GB** UMA (`~47 GiB` OS headroom!) |
| **Qwen3.8-Flash-Next `Native-Q5-HQ`** + `DFlash2-Q4_0` | `112.35 GiB` (incl. `26.82 GiB` PLE) | **`84.90 GiB`** *(PLE stays NVMe-lazy!)* | **`2.98 GiB`** / `4.46 GiB` | **96 GB** VRAM · **128 GB** UMA (`~30 GiB` OS headroom!) |

---

## Building from Source

=== "AMD ROCm (`gfx1151` GPU)"

    ```bash
    git clone https://github.com/uncrayon/zs-abyss-engine.git
    cd zs-abyss-engine

    # Point build.rs to your ROCm installation and GPU ISA (gfx1151 is the default)
    export HIPCC="/opt/rocm/bin/hipcc"
    export ABYSS_GPU_ARCH="gfx1151"

    cargo build --release --features rocm --bin abyss --bin abyss_pack
    ```

    `build.rs` compiles all **19 `.hip` translation units** (`qwen38_*`, `qwen4exp_*`, `inkling_*`, and legacy `abyss_*`) into `$OUT_DIR/libabyss_gfx1151.a` with `-O3 -std=c++17 -fPIC`, applying `-ffast-math` to GEMM/ops kernels and strict **`-fno-fast-math -ffp-contract=off`** to all `*_turbo4.hip` kernels so Walsh-Hadamard butterflies match CPU reference math bit-for-bit.

=== "CPU-Only Build (No GPU Required)"

    ```bash
    git clone https://github.com/uncrayon/zs-abyss-engine.git
    cd zs-abyss-engine

    ABYSS_FORCE_CPU=1 cargo build --release --bin abyss --bin abyss_pack
    ```

---

## Verification & Self-Test Gates

Run the test suites and synthetic end-to-end GPU self-test immediately after building:

```bash
# 1. Full ROCm unit + integration test suite (109 tests, 0 warnings)
cargo test --features rocm

# 2. Pure-CPU test suite (106 tests, 0 warnings — runs anywhere)
ABYSS_FORCE_CPU=1 cargo test

# 3. Synthetic end-to-end GPU + DFlash2 + TurboQuant4 self-test (no external GGUF needed)
./target/release/abyss --self-test
```

Expected output from `--self-test` on Strix Halo (`gfx1151`):

```text
SELF_TEST_OK ... device=ROCm0 ... accept_rate=100.0% ... 8.00 tok/step
```

!!! tip "Zero-Spill Kernel Resource Audit"
    To verify `0` compiler warnings and `0` VGPR/SGPR register spills across any `.hip` translation unit directly with `hipcc`, compile with `-Wall -Wextra -Rpass-analysis=kernel-resource-usage`:
    ```bash
    /opt/rocm/bin/hipcc -c kernels/inkling_ops.hip -o /tmp/audit.o \
      -O3 --offload-arch=gfx1151 -std=c++17 -fPIC -DABYSS_BUILD_GFX1151 \
      -ffast-math -Wall -Wextra -Rpass-analysis=kernel-resource-usage
    ```
    Confirm every kernel reports `ScratchSize: 0` and zero SGPR/VGPR spills.
