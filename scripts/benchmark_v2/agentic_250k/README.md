# 250K-Context Helios Hermes Agentic Benchmark Harness

Reproducible, zero-dependency (Python 3 stdlib) multi-turn long-context agentic evaluation harness for **Qwen3.8-27B + DFlash2** across `Abyss v2` (`q8_0`, `f16`, `turbo4`) and `llama.cpp` (`q8_0`).

## Contents

- `generate_fixtures.py` — Deterministically generates the 9-shard 250K-context Helios Ledger Settlement & Risk Engine fixture (`fixture_repo/`, ~228K `read_file` tokens -> 252.8K–254.1K live context across 20 Hermes turns), the compact 3-bundle smoke fixture (`fixture_repo_smoke/`), `ground_truth.json`, `task_250k.txt`, and `task_smoke.txt`.
- `openai_proxy.py` — Transparent local OpenAI HTTP/SSE recording proxy + 250ms AMD `gfx1151` GPU/host telemetry sampler (Peak RSS, GTT, VRAM, SCLK, edge temp, swap, per-turn TTFT, prefill/decode tok/s, `cache_n`, DFlash2 acceptance, valid/invalid tool calls).
- `grade_run.py` — Automated 0–100 ground-truth grader running 12 public tests (`test_service.py`), 8 held-out hidden edge-case tests, 9 Early/Middle/Late shard canary checks, reconciliation token check, 14 normative rule checks, and 2 config discrepancy checks.
- `run_4way_250k.py` — Strictly sequential (zero GPU contention) orchestrator that launches each backend, proxies Hermes (`compression.enabled: false`, `temp=0.0`, `reasoning_effort=medium`), verifies clean GPU teardown, grades the resulting workspace, and emits `comparison.md` + `summary.json`.
- `test_harness.py` — CPU-only unit & integration tests for the grader, proxy, and orchestrator dry-run.

## Quick Start

### 1. Run CPU-Only Harness Verification (Zero GPU Required)

```bash
python3 scripts/benchmark_v2/agentic_250k/test_harness.py
```

### 2. Generate Deterministic Fixtures

Fixtures are generated outside the git tree by default (`/tmp/abyss-agentic-250k-fixtures`):

```bash
python3 scripts/benchmark_v2/agentic_250k/generate_fixtures.py \
  --out-dir /tmp/abyss-agentic-250k-fixtures
```

*(Pass `--tokenizer-json /path/to/qwen3.8/tokenizer.json` for exact Qwen3.8 token sizing, or `--approx-tokenizer` if HuggingFace `tokenizers` is unavailable.)*

### 3. Stage 1 Smoke Gate (`ctx=65536`, ~25K live context)

```bash
python3 scripts/benchmark_v2/agentic_250k/run_4way_250k.py \
  --mode smoke \
  --backends abyss_q8_0,abyss_turbo4
```

### 4. Stage 2 Full 4-Way 250K Comparison (`ctx=262144`)

```bash
python3 scripts/benchmark_v2/agentic_250k/run_4way_250k.py \
  --mode full \
  --backends abyss_q8_0,abyss_f16,abyss_turbo4,llama_q8_0 \
  --temp 0.0 \
  --reasoning-effort medium
```

Pass `--abyss-bin`, `--llama-bin`, `--hermes-bin`, `--model`, `--draft-model`, `--fixtures-dir`, or `--out-dir` to override any path.
