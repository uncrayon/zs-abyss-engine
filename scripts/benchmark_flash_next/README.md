# Abyss Flash-Next (`qwen4exp`) Portable Benchmark Suite

Reproducible, zero-dependency (Python 3 stdlib) scripts for benchmarking **Qwen3.8-Flash-Next (`qwen4exp`) + DFlash2** across mixed GGUF and Abyss-Native quantization formats, KV cache modes (`f16`, `q8_0`, `turbo4`), WikiText-2 perplexity, `4K -> 32K -> 128K -> 250K` long-context scaling, and 250K-context Helios Hermes multi-turn agentic audits.

## Scripts

1. **`run_suite.py`** — Multi-format (`UD-Q4_K_XL`, `Abyss-Mix-Q4`, `Abyss-Mix-Q5`, `Abyss-Native-Q4`, `Abyss-Native-Q5`, or custom `label=path`) sequential matrix runner covering:
   - Serial `M=1`, DFlash2 `M=8`, and confidence-adaptive DFlash2 (`--adaptive-draft`) decode throughput & acceptance rate
   - KV cache sweep (`f16`, `q8_0`, `turbo4`) and DFlash2 drafter selection (`q4_0`, `q5_k_m`, `q8_0`, `bf16`)
   - Optional exact serial-vs-DFlash2 greedy token-ID parity verification (`--check-parity`)
   - Optional `ABYSS_FLASH_PROFILE=1` hardware-event per-stage latency capture (`--profile`)
   - WikiText-2 perplexity evaluation (`--ppl-file <wiki.test.raw>`, `--ppl-ctx 512`, `--ppl-chunks <N>`)
2. **`run_250k_decode.py`** — Incremental `4K -> 32K -> 128K -> 250K` live long-context decode benchmark (`--ctx-size 262144`) over Abyss HTTP SSE (`/v1/chat/completions`), measuring prefill tok/s, DFlash2 `M=8` & checkpoint-resumed serial `M=1` decode tok/s, exact greedy parity, 3/3 Early/Middle/Late canary recall, and Peak RSS/GTT/VRAM across `turbo4`, `q8_0`, and `f16`.
3. **`run_agentic_250k.py`** — Launches `abyss --engine flash-next --serve` and wraps [`scripts/benchmark_v2/agentic_250k/`](../benchmark_v2/agentic_250k/README.md) (`generate_fixtures.py`, `openai_proxy.py`, `grade_run.py`) for full 250K-context (or 64K smoke) Hermes multi-turn compliance auditing with guaranteed server & GPU cleanup.

## Environment Overrides (Portability)

All default paths can be overridden either via CLI flags or environment variables:

| Variable | Purpose |
| --- | --- |
| `ABYSS_BIN` | Path to `abyss` binary (default: `<repo>/target/release/abyss`) |
| `ABYSS_MODELS_DIR` | Root directory containing `qwen3.8-flash-next-*` model folders (default: `/srv/models`) |
| `ABYSS_FLASH_NEXT_MODEL` | Default primary shard-1 GGUF path for `run_250k_decode.py` & `run_agentic_250k.py` |
| `ABYSS_FLASH_NEXT_DRAFT` | Default DFlash2 drafter GGUF path |
| `ABYSS_WIKITEXT2` | Default `wiki.test.raw` path for `--ppl-file` |
| `HERMES_BIN` | Path to `hermes` CLI binary for `run_agentic_250k.py` |

## Key Flash-Next Runtime Knobs

| Flag / Env Var | Effect |
| --- | --- |
| `--kv-type f16\|q8_0\|turbo4` | 12-layer QSA KV cache quantization (`6.0` / `3.2` / `1.6 GiB` at `ctx=262144`) |
| `--draft-model <gguf>` | Enable 5-layer Flash-Next DFlash2 speculative decoding (`M=8` linear chain) |
| `--draft-len <1..8\|auto>` / `--adaptive-draft` | Fixed draft length or confidence-adaptive truncation (`M=4..8`) |
| `--ple-in-ram` / `ABYSS_PLE_IN_RAM=1` | Prefault 26.82 GiB Layer-1 PLE table into host RAM (default: NVMe-backed lazy `MADV_RANDOM`) |
| `--dn-state-f16` / `ABYSS_DN_STATE_F16=1` | Store 36-layer DeltaNet `S` state in FP16 (`54 MiB` vs `108 MiB` F32) |
| `ABYSS_DFLASH_WALK=bellman\|greedy` | DFlash2 selector chain extraction: Bellman optimal expected length (default) vs `llama.cpp` greedy walk |
| `ABYSS_FLASH_PROFILE=1` | Emit per-stage GPU `HipEvent` + CPU PLE latency breakdown |

## Quick Start Examples

### 1. Dry-Run Validation (Zero GPU Required)

```bash
python3 scripts/benchmark_flash_next/run_suite.py --dry-run
python3 scripts/benchmark_flash_next/run_250k_decode.py --dry-run
python3 scripts/benchmark_flash_next/run_agentic_250k.py --mode smoke --dry-run
```

### 2. 4-Format Speed + WikiText-2 PPL Matrix

```bash
python3 scripts/benchmark_flash_next/run_suite.py \
  --models ud_q4_k_xl,abyss_mix_q4,abyss_mix_q5,abyss_native_q4,abyss_native_q5 \
  --modes serial,dflash2,adaptive \
  --kv-types f16,q8_0,turbo4 \
  --draft-model /srv/models/qwen3.8-flash-next-dflash2-gguf/qwen3.8-flash-next-dflash2-q4_0.gguf \
  --n-predict 128 \
  --ppl-file /path/to/wikitext-2-raw/wiki.test.raw \
  --ppl-chunks 100 \
  --check-parity
```

### 3. Live `4K -> 32K -> 128K -> 250K` Context Scaling & Parity

```bash
python3 scripts/benchmark_flash_next/run_250k_decode.py \
  --model /srv/models/qwen3.8-flash-next-abyss-native-q4 \
  --draft-model /srv/models/qwen3.8-flash-next-dflash2-gguf/qwen3.8-flash-next-dflash2-q4_0.gguf \
  --kv-types turbo4,q8_0,f16 \
  --contexts 4096,32768,131072,250000 \
  --decode-tokens 128 \
  --parity-tokens 64
```

### 4. 250K-Context Helios Hermes Agentic Audit

```bash
# Stage 1 smoke gate (~25K live ctx, ctx_size=65536) across Native-Q4, Native-Q5 & Mix-Q4
python3 scripts/benchmark_flash_next/run_agentic_250k.py \
  --mode smoke \
  --models abyss_native_q4,abyss_native_q5,abyss_mix_q4 \
  --kv-types turbo4,q8_0 \
  --draft-len auto

# Stage 2 full 250K compliance audit (ctx_size=262144) + llama.cpp reference arm
python3 scripts/benchmark_flash_next/run_agentic_250k.py \
  --mode full \
  --models abyss_native_q4,abyss_native_q5,abyss_mix_q4 \
  --draft-model /srv/models/qwen3.8-flash-next-dflash2-gguf/qwen3.8-flash-next-dflash2-q4_0.gguf \
  --draft-len auto \
  --kv-types turbo4,q8_0,f16 \
  --include-llama --llama-model abyss_mix_q4 --llama-kv q8_0 \
  --cache-ram 2048 \
  --checkpoint-every 4096
```
