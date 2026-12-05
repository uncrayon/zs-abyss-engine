# Contributing to `zs-abyss-engine` (Abyss)

Thank you for your interest in contributing to **Abyss** (`zs-abyss-engine`). This repository implements a zero-external-crate Rust + AMD ROCm/HIP (`gfx1151`) LLM inference engine supporting **Qwen4-35B-A3B**, **Inkling-2-Mini (Looped Transformer)**, **Qwen3.8-Flash-Next (177B MoE)**, and **Qwen3.8-27B**, with continuous batching, **DFlash2** / **MTP** speculative decoding, and **TurboQuant4** 4-bit KV compression.

## Core Engineering Principles

1. **Zero External Rust Crates:** `Cargo.toml` intentionally has **zero `[dependencies]`**. All GGUF parsing, safetensors packing, BPE tokenization, HTTP/SSE serving, RFC-8259 JSON, sampling, and HIP FFI live in standard-library Rust. Do not introduce external Cargo dependencies.
2. **Zero-Dependency Python Tooling:** Benchmark and verification scripts under `scripts/` should rely only on the Python 3 standard library (optional integrations like HuggingFace `tokenizers` must degrade gracefully when absent).
3. **Clean-Slate Engine Isolation:** Each supported architecture owns its isolated Rust module and HIP translation units:
   - `src/qwen4_engine/` + `kernels/qwen4_*.hip` (Qwen4-35B-A3B hybrid MoE)
   - `src/inkling_engine/` + `kernels/inkling_*.hip` (Inkling-2-Mini looped transformer)
   - `src/flash_next_engine/` + `kernels/qwen4exp_*.hip` (Qwen3.8-Flash-Next 177B MoE)
   - `src/qwen38_engine/` + `kernels/qwen38_*.hip` (Qwen3.8-27B dense hybrid)
   Keep engine-specific kernel changes scoped to their respective engine so regressions cannot cross boundaries.
4. **HIP Kernel Discipline (`gfx1151` / RDNA 3.5):**
   - Preserve zero VGPR/SGPR register spills on hot decode and prefill kernels.
   - Keep `TurboQuant4` translation units compiled with `-fno-fast-math -ffp-contract=off` (configured in `build.rs`) to guarantee numerical stability across long contexts.
   - Maintain bit-exact greedy parity (`M=1` undrafted vs `DFlash2` speculative decoding) whenever modifying attention, GEMM, MoE, or drafter kernels.
5. **No Machine-Specific Paths or Secrets:** Never commit local user home paths, hostnames, private cache directories, API keys, or proprietary model weights. Gate optional real-model tests behind `ABYSS_TEST_*` environment variables so tests skip cleanly on machines without local weights.

## Development Workflow

### Prerequisites

- **Rust** stable toolchain (`edition = "2021"`)
- **ROCm / HIP** (`hipcc` and `libamdhip64`) for GPU builds (optional; CPU fallback compiles everywhere)
- **Python 3.10+** for benchmark script validation

### Local Verification Gate

Run the following checks before opening a pull request:

```bash
# 1. CPU-only unit tests & binary build (matches GitHub Actions CI)
ABYSS_FORCE_CPU=1 cargo test
cargo build --bins

# 2. Python benchmark script syntax check
find scripts -name '*.py' -print0 | xargs -0 python3 -m py_compile
python3 scripts/benchmark_v2/agentic_250k/test_harness.py
```

On an AMD ROCm (`gfx1151`) machine, also run the full GPU verification gate:

```bash
cargo test
cargo build --release --bins
./target/release/abyss self-test
```

### Optional Model-Backed Integration Tests

Certain unit tests verify GGUF auditing, tokenizer parity, and real-weight kernel parity when local models or oracle fixtures are provided via environment variables:

| Environment Variable | Purpose |
| --- | --- |
| `ABYSS_TEST_MODELS_DIR` | Root directory containing local GGUF/tokenizer test fixtures for real-model audit tests |
| `ABYSS_TEST_FLASH_NEXT_UD_IQ4_XS` | Path to `Qwen3.8-Flash-Next` `UD-IQ4_XS` shard-1 GGUF |
| `ABYSS_TEST_FLASH_NEXT_UD_Q4_K_XL` | Path to `Qwen3.8-Flash-Next` `UD-Q4_K_XL` shard-1 GGUF |
| `ABYSS_TEST_FLASH_NEXT_ORACLE_DIR` | Directory containing Flash-Next tokenizer parity JSON fixtures |
| `ABYSS_TEST_INKLING_TOKENIZE_ORACLE` | Path to Inkling-2-Mini `tokenize_parity.json` oracle |
| `ABYSS_QWEN4_ORACLE_JSON` | Path to official Qwen4 chat/tokenizer parity JSON oracle |
| `ABYSS_TEST_QWEN38_MODEL` | Path to `Qwen3.8-27B` GGUF for `--ignored` tokenizer benchmark |
| `ABYSS_TEST_LLAMA_TOKENIZE` | Path to `llama-tokenize` binary for token-exact parity check |
| `ABYSS_TEST_AGENTIC_FIXTURE_DIR` | Path to generated 250K Helios fixture repo |

All tests cleanly skip when these variables are unset.

### Documentation Changes

If you update documentation in `docs/` or `mkdocs.yml`, validate with:

```bash
pip install -r docs/requirements.txt
mkdocs build --strict
```

## Pull Request Checklist

- [ ] Code builds cleanly with zero compiler warnings (`cargo build --bins` and, if applicable, `--features rocm`).
- [ ] All unit tests pass (`ABYSS_FORCE_CPU=1 cargo test`, plus `cargo test --features rocm` and `--self-test` for kernel/engine changes).
- [ ] Any new or modified scripts pass `python3 -m py_compile`.
- [ ] No hardcoded user paths, hostnames, or secrets appear anywhere in the diff.
- [ ] Performance claims include reproducible commands, hardware details, and exact parity verification.

## License

By contributing to `zs-abyss-engine`, you agree that your contributions will be licensed under the [Apache License, Version 2.0](LICENSE).
