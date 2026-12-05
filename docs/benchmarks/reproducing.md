# Reproducing Benchmarks

All four engines ship **zero-dependency Python 3 stdlib** benchmark and certification harnesses under `scripts/`. Every harness supports clean environment overrides (`ABYSS_BIN`, `ABYSS_MODELS_DIR`, `ABYSS_WIKITEXT2`, `HERMES_BIN`, `LLAMA_BENCH_ROCM_BIN`, `LLAMA_BENCH_VULKAN_BIN`) and **zero-GPU dry-run / unit-test gates** so you can validate wiring before touching the GPU.

---

## 0. Common Setup & Zero-GPU Dry Runs

```bash
export ABYSS_BIN="$(command -v abyss || echo "$PWD/target/release/abyss")"
export ABYSS_MODELS_DIR="/path/to/models"
export ABYSS_WIKITEXT2="/path/to/wikitext-2-raw/wiki.test.raw"

# Zero-GPU validation of all four benchmark harnesses
python3 scripts/benchmark_v2/agentic_250k/test_harness.py
python3 scripts/benchmark_flash_next/run_suite.py --dry-run
python3 scripts/benchmark_flash_next/run_250k_decode.py --dry-run
python3 scripts/benchmark_inkling/run_inkling_bench.py --sections all --dry-run
python3 scripts/benchmark_inkling/run_inkling_agentic.py --dry-run
python3 scripts/benchmark_qwen4/run_cache_matrix.py --models qwen4_q8 --kv-types f16,q8_0,turbo4 --sections all --dry-run
```

---

## 1. Inkling-2-Mini Suite (`scripts/benchmark_inkling/`)

```bash
export ABYSS_INKLING_MODELS_DIR="$ABYSS_MODELS_DIR/inkling-2-mini"

# A. Prompt processing (pp512/2048/4096) + tg128 DFlash2 parity matrix
python3 scripts/benchmark_inkling/run_inkling_bench.py \
  --sections pp,tg \
  --models ud_q4_k_xl,native_q5,native_q5_hq,native_q8 \
  --kv-types f16,q8_0,turbo4 \
  --modes serial,dflash2_q4,dflash2_q5,dflash2_q8_0 \
  --pp-lengths 512,2048,4096 \
  --n-predict 128 \
  --check-parity

# B. Long-context 32K -> 128K -> 248K scaling + 1M (1,048,576) turbo4 allocation smoke
python3 scripts/benchmark_inkling/run_inkling_bench.py \
  --sections long_ctx,ctx_1m \
  --long-models native_q5,native_q5_hq \
  --long-kv-types turbo4,q8_0 \
  --long-contexts 32768,131072,248000 \
  --long-draft q5 \
  --long-max-tokens 512 \
  --ctx-1m-kv turbo4

# C. Clean full WikiText-2 perplexity (152x2048; pass --ppl-chunks 8 for quick check)
python3 scripts/benchmark_inkling/run_inkling_bench.py \
  --sections ppl \
  --models ud_q4_k_xl,native_q5_hq \
  --kv-types f16,q8_0,turbo4 \
  --ppl-file "$ABYSS_WIKITEXT2" \
  --ppl-ctx 2048 --ppl-chunks 0

# D. Live OpenAI multi-turn tool calling & 3-engine `--engine auto` non-regression
python3 scripts/benchmark_inkling/run_inkling_agentic.py \
  --kv-type f16 --reasoning-effort low \
  --smoke-engines inkling,qwen38_27b,flash_next

# E. Real 250K 9-shard Hermes Agentic Coding & Audit Suite (97.5/100 in 8.56 min)
python3 scripts/benchmark_inkling/run_agentic_250k.py \
  --mode full --kv-type q8_0 --ctx-size 262144 --temp 0.0 --reasoning-effort medium
```

---

## 2. Qwen3.8-Flash-Next Suite (`scripts/benchmark_flash_next/`)

```bash
# A. 5-Model speed, DFlash2 auto/M=8, bit-exact parity & WikiText-2 PPL matrix
python3 scripts/benchmark_flash_next/run_suite.py \
  --models ud_q4_k_xl,abyss_mix_q4,abyss_mix_q5,abyss_native_q4,abyss_native_q5 \
  --modes serial,dflash2,adaptive \
  --kv-types f16,q8_0,turbo4 \
  --draft-model "$ABYSS_MODELS_DIR/qwen3.8-flash-next-dflash2/qwen3.8-flash-next-dflash2-q4_0.gguf" \
  --n-predict 128 \
  --ppl-file "$ABYSS_WIKITEXT2" \
  --ppl-ctx 2048 --ppl-chunks 145 \
  --check-parity

# B. 4K -> 32K -> 131K -> 250.5K HTTP SSE sparse scaling + 3/3 E/M/L canaries + 64/64 parity
python3 scripts/benchmark_flash_next/run_250k_decode.py \
  --model "$ABYSS_MODELS_DIR/qwen3.8-flash-next-native-q4-hq/Qwen3.8-Flash-Next-Abyss-Native-Q4-HQ-00001-of-00004.gguf" \
  --draft-model "$ABYSS_MODELS_DIR/qwen3.8-flash-next-dflash2/qwen3.8-flash-next-dflash2-q4_0.gguf" \
  --kv-types turbo4,q8_0 \
  --contexts 4096,32768,131072,250000 \
  --decode-tokens 128 --parity-tokens 64

# C. Real 250K Helios Hermes Agentic Audit (multi-model + optional llama.cpp arm)
python3 scripts/benchmark_flash_next/run_agentic_250k.py \
  --mode full \
  --models abyss_native_q4,abyss_native_q5,abyss_mix_q4 \
  --kv-types turbo4 \
  --draft-len auto \
  --temp 0.0 --reasoning-effort medium
```

---

## 3. Qwen3.8-27B (`v2`) Suite (`scripts/benchmark_v2/`)

```bash
# A. 1K Code HTTP SSE Gate + 512/512 Self-Speculative Greedy Parity
python3 scripts/benchmark_v2/run_1k_bench.py \
  --mode single \
  --kv-type turbo4 \
  --tree-budget 16 --tree-temp 1.75 \
  --serial-parity

# B. Live 32K -> 128K -> 250K Decode + M=1 vs M=16 Parity + E/M/L Canaries
#    (Add --wmma-min-ctx 1048576 to compare pre-WMMA scalar FP32 vs GQA x M WMMA!)
python3 scripts/benchmark_v2/run_long_ctx_decode_bench.py \
  --kv-types q8_0,turbo4,f16 \
  --contexts 32768,131072,250000 \
  --decode-tokens 128 --parity-tokens 64

# C. 250K 4-Way Helios Hermes Agentic Compliance Audit
python3 scripts/benchmark_v2/agentic_250k/generate_fixtures.py \
  --out-dir /tmp/abyss-agentic-250k-fixtures

python3 scripts/benchmark_v2/agentic_250k/run_4way_250k.py \
  --mode full \
  --backends abyss_q8_0,abyss_f16,abyss_turbo4 \
  --fixtures-dir /tmp/abyss-agentic-250k-fixtures \
  --temp 0.0 --reasoning-effort medium
```

---

## 4. Qwen4-35B-A3B KV-Matrix Suite (`scripts/benchmark_qwen4/`)

Runs PyTorch BF16 oracle parity (`parity`), native 1-layer MTP `K = 1..4` parity & speedup (`mtp`), sliding-window perplexity (`ppl`), prompt-processing sweeps (`prefill`), and `B = 1, 2, 4, 8` continuous-batching & OpenAI protocol compliance checks (`serve`) across `f16`, `q8_0`, and `turbo4`:

```bash
python3 scripts/benchmark_qwen4/run_cache_matrix.py \
  --models qwen4_q8="$ABYSS_MODELS_DIR/qwen4-35b-a3b-q8" \
  --kv-types f16,q8_0,turbo4 \
  --sections all \
  --ppl-file "$ABYSS_WIKITEXT2" \
  --ppl-ctx 2048 --ppl-chunks 8 \
  --pp-lengths 512,2048,8192 \
  --batch-sizes 1,2,4,8 \
  --n-predict 128
```

---

## Direct CLI Perplexity (`abyss --ppl`)

To run exact FP64 second-half sliding-window perplexity directly without Python wrappers (calibrated within `+0.21%` of `llama-perplexity`):

```bash
# Qwen3.8-Flash-Next (2048 x 145 parity)
abyss \
  --model "$ABYSS_MODELS_DIR/qwen3.8-flash-next-native-q4-hq/Qwen3.8-Flash-Next-Abyss-Native-Q4-HQ-00001-of-00004.gguf" \
  --kv-type f16 --ppl "$ABYSS_WIKITEXT2" --ppl-ctx 2048 --ppl-chunks 145

# Inkling-2-Mini (152 x 2048 full WikiText-2)
ABYSS_INKLING_PREFILL_CHUNK=2048 abyss \
  --model "$ABYSS_MODELS_DIR/inkling-2-mini/Inkling-2-Mini-Native-Q5-HQ.gguf" \
  --kv-type q8_0 --ppl "$ABYSS_WIKITEXT2" --ppl-ctx 2048 --ppl-chunks 0

# Qwen4-35B-A3B
abyss \
  --model "$ABYSS_MODELS_DIR/qwen4-35b-a3b-q8/Qwen4-35B-A3B-Q8_0-00001-of-00010.gguf" \
  --kv-type q8_0 --ppl "$ABYSS_WIKITEXT2" --ppl-ctx 2048 --ppl-chunks 8
```
