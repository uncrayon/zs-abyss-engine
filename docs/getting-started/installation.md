# Installation & Build Verification

`zs-abyss-engine` provides two standalone CLI binaries — **`abyss`** (the inference CLI and OpenAI-compatible HTTP/SSE server) and **`abyss_pack`** (the streaming GGUF/safetensors quantizer and packer) — built with **zero external Cargo crates**.

---

## Hardware & Software Requirements

### Recommended GPU Target (AMD ROCm / HIP)

| Component | Certified Configuration | Notes |
| :--- | :--- | :--- |
| **GPU / APU** | AMD Radeon 8060S (`gfx1151`, RDNA 3.5, 40 CUs, 32 MiB MALL) — e.g. Ryzen AI Max+ 395 / Strix Halo 128 GB UMA | Other AMD Wave32 GPUs (`gfx1100`, `gfx1200`, `gfx1201`) can target `ABYSS_GPU_ARCH=<arch>`. NVIDIA GPUs are not natively built by `build.rs` (see the [HIP-to-CUDA porting guide](../kernels/gfx1151-guide.md#11-rocm-hip-nvidia-cuda-portability-measured-silicon-verification)). |
| **OS & Kernel** | Linux (tested on Ubuntu with kernel `6.12+` / `7.0` and unified GTT pool enabled) | Uses Linux `mmap`, `madvise`, and `/proc/meminfo` memory guards for ROCm builds. |
| **ROCm Toolkit** | **ROCm 7.2.2** (`hipcc` + `libamdhip64`) | `build.rs` auto-detects `/opt/rocm-7.2.2/bin/hipcc`, `/opt/rocm/bin/hipcc`, `/usr/bin/hipcc`, or an explicit `HIPCC` path. |
| **Rust Toolchain** | Stable Rust (`rustc` / `cargo`, 2021 edition) | Zero crates.io downloads required (`Cargo.toml` has **0** `[dependencies]`). |
| **Python (optional)** | Python `3.10+` stdlib only | Used exclusively by benchmark scripts under `scripts/`. |

### Pure-CPU Fallback (Any Host / CI)

Without ROCm installed (or with `ABYSS_FORCE_CPU=1`), both `abyss` and `abyss_pack` still compile cleanly as pure standard-library Rust. The CPU build includes the full `abyss_pack` safetensors/GGUF quantization pipelines, GGUF readers, BPE tokenizers, `TurboQuant4` reference math, OpenAI HTTP/JSON/chat framing, continuous-batching scheduler logic, and unit tests.

---

## Minimum Memory Requirements by Model

| Model & Recipe | Disk Size | GPU-Resident Weights | `256K` KV + Runtime (`turbo4` / `q8_0`) | Recommended System Memory |
| :--- | ---: | ---: | :---: | :--- |
| **Inkling-2-Mini `Native-Q5-HQ`** + `DFlash2-Q5` | `16.11 + 0.36 GiB` | `16.47 GiB` (`hipMalloc` slabs) | `2.39 GiB` / `4.50 GiB` *(1M `turbo4`: `9.14 GiB`)* | **24–32 GB** (`<=256K`) · **32–48 GB** (`512K–1M`) |
| **Qwen3.8-27B `Q8_0`** + `DFlash2-Q8_0` | `27.05 + 1.92 GiB` | `27.27 GiB` (zero-copy `mmap`) | `5.48 GiB` / `9.73 GiB` (+`1.23 GiB` fixed) | **48–64 GB** UMA (`256K` with host checkpoints) |
| **Qwen4-35B-A3B `Q8_0` / `Q5-HQ` / `Q4-HQ`** | `~21–38 GiB` *(by preset)* | Full zero-copy `mmap` (or `--ple-nvme` to offload PLE) | `10L` Sparse QSA (`2` KV heads) + `--kv-pool-gb` (default `8 GiB` serve) | **48–64+ GB** (`Q8_0`) · **32–48 GB** (`Q4-HQ` / `--ple-nvme`) |
| **Qwen3.8-Flash-Next `Native-Q4-HQ`** + `DFlash2-Q4_0` | `95.12 GiB` *(incl. `26.82 GiB` PLE)* | **`67.67 GiB`** *(PLE stays NVMe-lazy)* | **`2.97–3.28 GiB`** / `4.46 GiB` | **96–128 GB** UMA (`~47 GiB` OS headroom on 128 GB) |
| **Qwen3.8-Flash-Next `Native-Q5-HQ`** + `DFlash2-Q4_0` | `112.35 GiB` *(incl. `26.82 GiB` PLE)* | **`84.90 GiB`** *(PLE stays NVMe-lazy)* | **`2.98 GiB`** / `4.46 GiB` | **128 GB** UMA (`~30 GiB` OS headroom) |

---

## Installing the CLI (`abyss` & `abyss_pack`)

The recommended way to install `zs-abyss-engine` is via `cargo install`, which compiles both `abyss` and `abyss_pack` in release mode and puts them directly on your `PATH` (`~/.cargo/bin` by default):

=== "Install from GitHub (ROCm Auto-Detected)"

    ```bash
    # Optional: override hipcc path or GPU arch (defaults to auto-detect + gfx1151)
    # export HIPCC="/opt/rocm/bin/hipcc"
    # export ABYSS_GPU_ARCH="gfx1151"

    cargo install --git https://github.com/uncrayon/zs-abyss-engine.git --locked
    ```

=== "Install from a Local Clone (ROCm)"

    ```bash
    git clone https://github.com/uncrayon/zs-abyss-engine.git
    cd zs-abyss-engine

    cargo install --path . --locked
    ```

    `build.rs` compiles all **23 `.hip` translation units** (`qwen4_*`, `inkling_*`, `qwen4exp_*`, `qwen38_*`, and legacy `abyss_*`) into `$OUT_DIR/libabyss_gfx1151.a` with `-O3 -std=c++17 -fPIC`, applying `-ffast-math` to GEMM/ops kernels and strict **`-fno-fast-math -ffp-contract=off`** to all `*_turbo4.hip` kernels so Walsh-Hadamard rotations match CPU reference math bit-for-bit.

=== "CPU-Only Install (No GPU Required)"

    ```bash
    ABYSS_FORCE_CPU=1 cargo install --path . --locked
    ```

=== "Build Locally Without Installing"

    ```bash
    # Produces ./target/release/abyss and ./target/release/abyss_pack
    cargo build --release --bins
    ```

!!! tip "Installing to `~/.local/bin` Instead of `~/.cargo/bin`"
    If `~/.local/bin` is on your `PATH` instead of `~/.cargo/bin`, pass `--root ~/.local`:
    ```bash
    cargo install --path . --locked --root ~/.local
    ```

---

## Verification & Self-Test Gates

Verify your CLI installation and run the test suites immediately after building:

```bash
# 1. Confirm CLI binaries and build backend (rocm or cpu)
abyss --version
abyss --help
abyss_pack --version

# 2. Synthetic end-to-end target + DFlash2 + TurboQuant4 self-test (no external GGUF needed)
abyss self-test

# 3. Full unit + integration test suite (from a repo clone)
cargo test

# 4. Pure-CPU test suite (matches GitHub Actions CI, runs anywhere)
ABYSS_FORCE_CPU=1 cargo test
```

Expected output from `abyss self-test` on AMD Strix Halo (`gfx1151`):

```text
SELF_TEST_OK backend="ROCm" device="Radeon 8060S Graphics" ... accept_rate=100.0% ... tok_per_step=8.00 ...
```

!!! tip "Zero-Spill Kernel Resource Audit"
    To verify `0` compiler warnings and `0` VGPR/SGPR register spills across any `.hip` translation unit directly with `hipcc`, compile with `-Wall -Wextra -Rpass-analysis=kernel-resource-usage`:
    ```bash
    /opt/rocm/bin/hipcc -c kernels/inkling_ops.hip -o /tmp/audit.o \
      -O3 --offload-arch=gfx1151 -std=c++17 -fPIC -DABYSS_BUILD_GFX1151 \
      -ffast-math -Wall -Wextra -Rpass-analysis=kernel-resource-usage
    ```
    Confirm every kernel reports `ScratchSize: 0` and zero SGPR/VGPR spills.
