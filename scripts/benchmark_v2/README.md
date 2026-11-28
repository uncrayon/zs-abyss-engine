# Abyss v2 Reproducible Benchmark & Verification Suite

Portable scripts for reproducing all **Qwen3.8-27B (`Q8_0`) + DFlash2** benchmarks, parity checks, and long-context evaluations documented in [`docs/reports/QWEN38_27B_RUST_ENGINE_REPORT.md`](../../docs/reports/QWEN38_27B_RUST_ENGINE_REPORT.md).

## Scripts

1. **`run_1k_bench.py`** — End-to-end HTTP SSE 1K/4K benchmark, `tree_budget` × `ABYSS_TREE_TEMP` sweep, exact `512/512` self-speculative greedy parity (`bench_no_draft: true` vs `false`), golden reference prefix checks, host/GPU idle checks, and post-exit DRM/GTT/KFD cleanup verification.
2. **`run_long_ctx_decode_bench.py`** — Incremental `32K -> 128K -> 250K` live 27B decode throughput benchmark (`ctx=262144`) across `turbo4`, `q8_0`, and `f16` with checkpoint-resumed `M=1` vs `M=16` exact self-speculative parity, 3/3 Early/Middle/Late canary recall, and `ABYSS_WMMA_DECODE_MIN_CTX` Before/After A/B support.
3. **`agentic_250k/`** — Full 4-way 250K-context Helios Hermes agentic compliance audit benchmark (fixture generator, OpenAI recording proxy + GPU telemetry sampler, 0–100 ground-truth grader, sequential orchestrator, and CPU-only unit test suite).

## Examples

### 1K Code Gate + 512/512 Self-Speculative Parity

```bash
python3 scripts/benchmark_v2/run_1k_bench.py \
  --mode single \
  --kv-type f16 \
  --tree-budget 16 \
  --tree-temp 1.75 \
  --serial-parity
```

### Live 32K / 128K / 250K Decode + Parity + Canary Benchmark

```bash
python3 scripts/benchmark_v2/run_long_ctx_decode_bench.py \
  --kv-types turbo4,q8_0,f16 \
  --contexts 32768,131072,250000 \
  --decode-tokens 128 \
  --parity-tokens 64
```

### 250K Hermes Agentic Evaluation

See [`agentic_250k/README.md`](agentic_250k/README.md).
