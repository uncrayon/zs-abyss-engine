# Abyss Inkling-2-Mini (`inkling2_loop`) Portable Benchmark & Certification Suite

Reproducible, zero-dependency (Python 3 stdlib) scripts for benchmarking and certifying **`thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) + `DFlash2`** on AMD ROCm (`gfx1151` Strix Halo / unified memory) across quantization formats, KV cache modes (`f16`, `q8_0`, `turbo4`), `32K -> 128K -> 248K` long-context scaling, `1M` (`1,048,576`) context allocation, WikiText-2 perplexity, `llama.cpp` ROCm/Vulkan comparisons, and live OpenAI `/v1/chat/completions` multi-turn tool calling.

## Scripts

1. **`run_inkling_bench.py`** — Sequential matrix runner with AMD DRM GTT/VRAM & RSS telemetry emitting `summary.json` + `summary.md`:
   - `pp`: Exact-length prompt processing sweep (`pp512`, `pp2048`, `pp4096`) using deterministic `--bench-prompt-ids` fixtures.
   - `tg`: `tg128` decode throughput & exact greedy token-ID parity (`--check-parity`) comparing serial `M=1` vs `M=8` / adaptive `DFlash2-{Q4,Q5,Q8}` across `UD-Q4_K_XL`, `Native-Q5`, `Native-Q5-HQ`, and `Native-Q8` and KV types (`f16`, `q8_0`, `turbo4`).
   - `long_ctx`: Incremental live HTTP SSE (`32K -> 128K -> 248K`, `ctx=262144`) scaling with `max_tokens=512` (so thinking finishes cleanly and emits verbatim Early/Middle/Late canaries) plus checkpoint-resumed `M=1` parity.
   - `ctx_1m`: Full `1,048,576`-token context allocation & generation smoke test (`turbo4`).
   - `ppl`: Optional WikiText-2 perplexity (`8x2048` quick or `145x2048` full via `--ppl-file`).
   - `llama_bench`: Optional side-by-side `llama.cpp` ROCm & Vulkan `llama-bench` comparison (`-fa 1 -ngl 99`).
2. **`run_inkling_agentic.py`** — Live OpenAI `/v1/chat/completions` certification suite verifying:
   - Multi-turn Inkling-2-Mini tool calling (`<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>` -> OpenAI `reasoning_content`, `content`, `tool_calls`), strict JSON argument validation, `reasoning_effort` validation, and zero raw special-token leakage.
   - Exact greedy streaming (`stream=True`) == non-streaming (`stream=False`) parity across reasoning, text, and tool calls.
   - Multi-engine `--engine auto` non-regression smoke across `Inkling-2-Mini`, `Qwen3.8-27B`, and `Qwen3.8-Flash-Next` with guaranteed server & GPU cleanup.

## Environment Overrides (Portability)

All paths default cleanly from the repository root or standard locations and can be overridden via CLI flags or environment variables:

| Variable | Purpose |
| --- | --- |
| `ABYSS_BIN` | Path to `abyss` binary (default: `<repo>/target/release/abyss`) |
| `ABYSS_MODELS_DIR` | Root directory for model families (default: `/srv/models`) |
| `ABYSS_INKLING_MODELS_DIR` | Directory containing Inkling-2-Mini & DFlash2 GGUFs (default: `$ABYSS_MODELS_DIR/inkling-2-mini/gguf`) |
| `ABYSS_INKLING_MODEL` | Default Inkling-2-Mini GGUF path for `run_inkling_agentic.py` |
| `ABYSS_INKLING_DRAFT` | Default Inkling DFlash2 GGUF path for `run_inkling_agentic.py` |
| `ABYSS_QWEN38_27B_MODEL` | Default Qwen3.8-27B GGUF path/dir for `--engine auto` smoke |
| `ABYSS_FLASH_NEXT_MODEL` | Default Qwen3.8-Flash-Next GGUF path/dir for `--engine auto` smoke |
| `ABYSS_WIKITEXT2` | Default `wiki.test.raw` path for `--ppl-file` |
| `LLAMA_BENCH_ROCM_BIN` | Path to `llama.cpp` ROCm `llama-bench` binary |
| `LLAMA_BENCH_VULKAN_BIN` | Path to `llama.cpp` Vulkan `llama-bench` binary |

## Key Inkling-2-Mini Runtime Knobs

| Flag / Env Var | Effect |
| --- | --- |
| `--engine auto\|inkling` | Auto-detect `inkling2_loop` GGUF or select Inkling engine explicitly |
| `--kv-type f16\|q8_0\|turbo4` | 40 SWA (`window=1024`) + 8 Full KV cache format (`turbo4` fits `1M` ctx in `~9.0 GiB`!) |
| `--draft-model <gguf>` | Enable 5-layer Inkling DFlash2 speculative decoding |
| `--draft-len <1..8\|auto>` / `--adaptive-draft` | Fixed block size (`M=8`) or confidence-adaptive truncation |
| `ABYSS_INKLING_ZERO_COPY=0\|1` | `0` (default): `hipMalloc` VRAM residency; `1`: `hipHostRegister` zero-copy mmap |
| `ABYSS_INKLING_HIP_GRAPH=1\|0` | Enable/disable `M=1` decode HIP Graph capture (default: `1`) |
| `ABYSS_INKLING_PREFILL_CHUNK=<N>` | Prefill chunk size override (default: `1024`; try `2048` for peak `pp2048`) |
| `ABYSS_INKLING_PROFILE=1` | Emit 13-stage GPU `HipEvent` latency breakdown |
| `ABYSS_DFLASH_WALK=bellman\|greedy` | DFlash2 selector chain walk (default: `bellman`) |

## Quick Start Examples

### 1. Dry-Run Validation (Zero GPU Required)

```bash
python3 scripts/benchmark_inkling/run_inkling_bench.py --sections all --dry-run
python3 scripts/benchmark_inkling/run_inkling_agentic.py --dry-run
```

### 2. Full Speed, KV, DFlash2 & `llama.cpp` Comparison Matrix

```bash
python3 scripts/benchmark_inkling/run_inkling_bench.py \
  --sections pp,tg,llama_bench \
  --models ud_q4_k_xl,native_q5,native_q5_hq,native_q8 \
  --kv-types f16,q8_0,turbo4 \
  --modes serial,dflash2_q4,dflash2_q5,dflash2_q8_0 \
  --pp-lengths 512,2048,4096 \
  --n-predict 128 \
  --check-parity \
  --include-llama
```

### 3. `32K -> 128K -> 248K` Long-Context Scaling + `1M` Allocation Smoke

```bash
python3 scripts/benchmark_inkling/run_inkling_bench.py \
  --sections long_ctx,ctx_1m \
  --long-models native_q5,native_q5_hq \
  --long-kv-types turbo4,q8_0 \
  --long-contexts 32768,131072,248000 \
  --long-draft q5 \
  --long-max-tokens 512 \
  --ctx-1m-kv turbo4
```

### 4. WikiText-2 Perplexity (`8x2048` Quick or `145x2048` Full)

```bash
python3 scripts/benchmark_inkling/run_inkling_bench.py \
  --sections ppl \
  --models ud_q4_k_xl,native_q5,native_q5_hq,native_q8 \
  --kv-types f16,q8_0,turbo4 \
  --ppl-file /path/to/wikitext-2-raw/wiki.test.raw \
  --ppl-ctx 2048 \
  --ppl-chunks 8   # set to 145 (or 0) for full WikiText-2
```

### 5. Live OpenAI Multi-Turn Tool Calling & Multi-Engine `--engine auto` Certification

```bash
python3 scripts/benchmark_inkling/run_inkling_agentic.py \
  --kv-type f16 \
  --reasoning-effort low \
  --smoke-engines inkling,qwen38_27b,flash_next
```
