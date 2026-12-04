# Abyss Qwen4-35B-A3B (`qwen4moe`) KV Cache Matrix Suite

Reproducible, zero-dependency (Python 3 stdlib) verification and benchmark harness for **`Qwen/Qwen4-35B-A3B` (`qwen4moe`)** across the full **`f16` / `q8_0` / `turbo4`** KV cache matrix (both synthetic 4L/40L checkpoints and real `Q8_0` / `BF16` / `Q5-HQ` / `Q4-HQ` packed GGUFs).

## Script

- **`run_cache_matrix.py`** — Sequential matrix runner with AMD DRM GTT/VRAM and `/proc/<pid>/status` RSS telemetry emitting `summary.json` + `summary.md`:
  1. **`parity`**: Compares `ABYSS_QWEN4_DUMP_PARITY` JSON against `qwen4_parity_oracle.py` PyTorch BF16 oracle JSON across `f16` / `q8_0` / `turbo4` for both short (`<128` ctx) and sparse QSA (`>2048` ctx, top-512 blocks + tail) cases (top-1/top-20 logit cosine & max abs diff, per-layer 4-stream HC RMS norms, QSA selected token counts, multi-step greedy token IDs, and MTP draft IDs). Also supports offline `--compare-parity-only <abyss_dump.json> --oracle-json <oracle.json>`.
  2. **`mtp`**: Serial `M=1` baseline vs native 1-layer MTP `K=1..4` sweep verifying bit-exact greedy token-ID parity (`mtp_ids == serial_ids`) plus acceptance %, tok/step, speedup, and peak GTT/RSS across `f16` / `q8_0` / `turbo4`.
  3. **`ppl`**: Sliding-window perplexity (`--ppl`) across `f16` / `q8_0` / `turbo4` with delta vs `f16`.
  4. **`prefill`**: Exact-length prompt processing sweep (`pp512`, `pp2048`, `pp8192`, ...) using deterministic `--bench-prompt-ids` fixtures across `f16` / `q8_0` / `turbo4`.
  5. **`serve`**: Continuous batching (`--serve`) concurrency sweep (`B=1,2,4,8`) over `/v1/chat/completions` plus Qwen4 OpenAI protocol compliance checks (thinking / `reasoning_effort` validation, tool calls, streaming == non-streaming greedy parity, and anti-injection control-token isolation) with guaranteed server shutdown & GPU cleanup.

## Environment Overrides

| Variable | Purpose |
| --- | --- |
| `ABYSS_BIN` | Path to `abyss` binary (default: `<repo>/target/release/abyss`) |
| `ABYSS_MODELS_DIR` | Root directory for `qwen4-35b-a3b-*` GGUF folders (default: `/srv/models`) |
| `ABYSS_WIKITEXT2` | Default `wiki.test.raw` path for `--ppl-file` |

## Quick Start Examples

### 1. Dry-Run Validation (Zero GPU / Binary Required)

```bash
python3 scripts/benchmark_qwen4/run_cache_matrix.py \
  --models qwen4_q8 \
  --kv-types f16,q8_0,turbo4 \
  --sections all \
  --dry-run
```

### 2. Synthetic 4L / Real 40L Parity vs PyTorch Oracle (`f16` / `q8_0` / `turbo4`)

```bash
python3 scripts/benchmark_qwen4/run_cache_matrix.py \
  --models synth4l_bf16=/path/to/synth_4l_bf16-00001-of-00004.gguf \
  --kv-types f16,q8_0,turbo4 \
  --sections parity,mtp \
  --oracle-json /path/to/oracle_4l_dryrun.json \
  --n-predict 32
```

### 3. Full Real `Qwen4-35B-A3B` `Q8_0` Production Matrix

```bash
python3 scripts/benchmark_qwen4/run_cache_matrix.py \
  --models qwen4_q8=/srv/models/qwen4-35b-a3b-q8 \
  --kv-types f16,q8_0,turbo4 \
  --sections all \
  --oracle-json /path/to/oracle_40l.json \
  --ppl-file /path/to/wikitext-2-raw/wiki.test.raw \
  --ppl-ctx 2048 --ppl-chunks 8 \
  --pp-lengths 512,2048,8192 \
  --batch-sizes 1,2,4,8 \
  --n-predict 128
```
