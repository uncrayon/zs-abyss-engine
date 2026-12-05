# CLI Flags & Environment Variable Reference

Complete reference verified directly against `src/bin/abyss.rs`, `src/bin/abyss_pack.rs`, `build.rs`, and all four GPU engines.

---

## `abyss` Subcommands & CLI Flags

```text
abyss --model <path.gguf> [OPTIONS]
abyss serve [host:port] --model <path.gguf> [OPTIONS]
abyss run --model <path.gguf> --prompt <text> [OPTIONS]
abyss self-test
```

### Subcommands & Meta Flags

| Subcommand / Flag | Description |
| :--- | :--- |
| `serve [host:port]` | Shorthand for `--serve [host:port]`. Starts the OpenAI-compatible HTTP/SSE server. |
| `run` | Explicit one-shot generation subcommand (equivalent to omitting `serve`). |
| `self-test` / `--self-test` | Run the synthetic end-to-end target + `DFlash2` + `TurboQuant4` self-test (no external GGUF required). |
| `help` / `-h` / `--help` | Print full CLI usage help and exit `0`. Running `abyss` with no arguments also prints help. |
| `version` / `-V` / `--version` | Print `abyss <version> (rocm|cpu)` and exit `0`. |

### Model, Engine & Server

| Flag / Alias | Default | Description |
| :--- | :--- | :--- |
| `--model`, `-m <path>` | *(required unless `self-test`)* | Path to primary GGUF file (or shard `*-00001-of-0000N.gguf`; sibling shards are auto-discovered). |
| `--draft-model`, `-md <path\|none>` | `none` | Path to compatible `DFlash2` drafter GGUF (`none` disables drafting). |
| `--mmproj <path\|none>` | `none` | Vision projector GGUF (`Qwen3-VL` multimodal path). |
| `--engine <mode>` | `auto` | Force backend: `auto`, `qwen4` (`qwen4moe`), `inkling` (`inkling2`, `inkling2_loop`, `inkling-2`), `flash-next` (`flash_next`, `qwen4exp`), `v2` (`qwen38`), or `legacy`. |
| `--serve [host:port]` | off | Launch OpenAI-compatible HTTP/1.1 + SSE server (accepts inline `127.0.0.1:8080` or separate `--host`/`--port`). |
| `--host <addr>` | `127.0.0.1` | Server bind address. |
| `--port <u16>` | `18080` | Server TCP port. |
| `--alias`, `-a <csv>` | model stem | Comma-separated OpenAI model aliases advertised on `/v1/models`. |

### Continuous Batching & Server Pool (`qwen4`, `inkling`, `flash-next`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--max-seqs <1..8>` | `8` | Maximum concurrent active sequences in the GPU scheduler. |
| `--kv-pool-gb <GiB>` | engine default (`32` Inkling, `18` Flash-Next, `8` Qwen4) | Fixed GPU paged KV pool budget in GiB (minimum `1.0`). |
| `--ram-checkpoint-gb <GiB>` | engine default (`4` Inkling, `3` Flash-Next & Qwen4) | Bounded host-RAM budget for recurrent prefix checkpoints. |
| `--prefill-chunk <64..=2048>` | `512` | Interleaved chunked prefill token size during concurrent serving. |
| `--cache-idle-ttl <seconds>` | `300` | Idle TTL for short radix leaf eviction (`deep_branch_ttl = 3 × TTL`; minimum `5`). |

### Context, KV Cache & Memory Residency

| Flag / Alias | Default | Description |
| :--- | :--- | :--- |
| `--kv-type`, `--kv`, `-ctk`, `-ctv <type>` | `q8_0` | Attention KV cache format: `f16`, `q8_0`, or `turbo4` (4-bit Walsh-Hadamard + QJL `TurboQuant4`). |
| `--ctx-size`, `-c <tokens>` | `262144` (`32768` Qwen4 CLI) | Maximum context length (up to `1,048,576` on Inkling-2-Mini and Qwen4-35B-A3B). |
| `--cache-ram`, `--cache-ram-mib <MiB>` | `32768` (`0` in one-shot Inkling CLI) | Host-RAM budget for recurrent prefix checkpoints (`DeltaNet` / `sconv` / `DFlash2` SWA). |
| `--checkpoint-every`, `--checkpoint-min-step <tokens>` | `4096` | Token interval between periodic recurrent prefix checkpoints. |
| `--slot-save-path <dir>` | `<temp_dir>/abyss-slots` | Directory for persisted `/slots/*` state archives (`TurboQuant4` uses a dedicated versioned format). |
| `--dn-state-f16` | off | **Flash-Next & Qwen4:** Store Gated DeltaNet recurrent state `S` in `FP16`. |
| `--ple-in-ram` | off | **Flash-Next & Qwen4:** Prefault Layer-1 PLE table into host RAM instead of NVMe-lazy `MADV_RANDOM`. |
| `--ple-nvme` | off | **Qwen4:** Keep Layer-1 PLE table NVMe-lazy on CPU instead of GPU-resident. |
| `--slabs` | off | **Qwen4:** Pack GPU weights into coalesced `<= 4 GiB` `hipMalloc` slabs with `MADV_DONTNEED`. |

### Speculative Decoding (`DFlash2` & Native `MTP`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--no-draft` | off | Disable speculative drafting (`DFlash2` and `MTP`) even if configured. |
| `--draft-len <1..8\|auto>` | `8` | **Qwen4 / Flash-Next / Inkling:** Fixed linear-chain length (`1..8`) or `auto` (`adaptive`) confidence-based truncation (`M = 4..8`). |
| `--adaptive-draft` / `--no-adaptive-draft` | off | Explicitly enable or disable confidence-adaptive draft chain truncation. |
| `--mtp` / `--no-mtp` | on *(when `mtp.*` present)* | **Qwen4:** Enable or disable native 1-layer Multi-Token Prediction drafting. |
| `--mtp-steps <1..4>` | `3` | **Qwen4:** Number of speculative MTP draft tokens per round (`1..=4`). |
| `--tree-budget <N>` | `16` | **Qwen3.8-27B (`v2`):** Speculative verification tree node budget (`1..=32`; `16` is optimal on `gfx1151`). |
| `--tree-temp <f32>` | `1.65` | **Qwen3.8-27B (`v2`):** Best-first tree calibration temperature (`1.75` peaks at `31.4–32.6 tok/s`). |

### Sampling, Prompting & Evaluation

| Flag / Alias | Default | Description |
| :--- | :--- | :--- |
| `--temp <f32>` | `1.0` | Sampling temperature (`0.0` uses the fast GPU argmax path). |
| `--top-p <f32>` | `0.95` | Nucleus sampling probability mass threshold. |
| `--top-k <u32>` | *(model default)* | Top-k token filtering cutoff. |
| `--repeat-penalty <f32>` | *(model default)* | Repetition penalty multiplier. |
| `--seed <u64>` | deterministic | Philox PRNG seed for sampling and speculative rejection sampling. |
| `--no-rejection` | off | Disable lossless speculative rejection sampling (debugging only). |
| `--reasoning-effort <level>` | model default | Thinking effort: `none`/`low`/`medium`/`high`/`xhigh`/`max` (Qwen3.8 & Inkling; plus `0.0..1.0` on Inkling) or `off`/`low`/`high`/`xhigh` (Qwen4). |
| `--prompt`, `-p <text>` | *(built-in)* | One-shot CLI prompt text. |
| `--prompt-file`, `-f <path>` | — | Load one-shot prompt from a file. |
| `--raw` | off | Bypass chat template rendering (treat prompt as raw text). |
| `--n-predict`, `--max-tokens`, `-n <N>` | `128` (`4096` in serve) | Maximum completion tokens. |
| `--print-token-ids` | off | Print generated token IDs to `stderr` for exact parity harnesses. |
| `--bench-prompt-ids <path>` | — | Pre-tokenized JSON/text prompt IDs file for deterministic benchmarking. |
| `--ppl <wiki.test.raw>` | — | Run exact FP64 sliding-window perplexity evaluation matching `llama-perplexity`. |
| `--ppl-ctx <N>` | `2048` (`512` Flash-Next/Qwen4) | Context window width for `--ppl`. |
| `--ppl-chunks <N>` | `0` (all) | Limit number of evaluated `--ppl` chunks (`0` scores the full file). |

---

## `abyss_pack` CLI Flags

```text
abyss_pack [pack-qwen4|--qwen4-dflash2] --input <in.gguf|hf_dir|safetensors> --output <out.gguf> [OPTIONS]
```

| Flag / Subcommand | Default | Description |
| :--- | :--- | :--- |
| `pack-qwen4` | auto-detected on HF dir | Explicitly select the multi-shard Hugging Face `Qwen4-35B-A3B` safetensors packer. |
| `--qwen4-dflash2` | auto-detected on HF dir | Pack `RadixArk/Qwen4-35B-A3B-Dflash2` safetensors into canonical `dflash` GGUF. |
| `--input`, `-i <path>` | *(required)* | Source lossless BF16 GGUF (shard 1 of N), official `.safetensors` file, or HF model directory. |
| `--output`, `-o <path>` | *(required)* | Output GGUF path (multi-shard outputs auto-format `*-00001-of-0000N.gguf`). |
| `--preset <name>` | `qwen4-q8` / `q8` | Qwen4 preset (`qwen4-q8`, `qwen4-bf16`, `qwen4-q5-hq`, `qwen4-q4-hq`) or `--qwen4-dflash2` preset (`q8`, `q5`, `bf16`). |
| `--format`, `-f <fmt>` | `q4` | Format selector: `q4`, `q5`, `q4-g32`, `q5-g32`, `qwen4-bf16`, `qwen4-q8`, `qwen4-q5-hq`, `qwen4-q4-hq`, `qwen4-dflash2-{q8,q5,bf16}`, `inkling-{q5,q5-hq,q8}`, `inkling-dflash2-{q4,q5,q8}`. |
| `--ple-type <type>` | preset default | **Qwen4:** PLE table dtype (`q8_0`, `iq4_nl`, or `bf16`). |
| `--no-mtp` | off | **Qwen4:** Skip packing native `mtp.*` weights (default: pack if present). |
| `--q5-backbone` / `--uniform-q4` | `--q5-backbone` on for `q4` | Promote always-active backbone (`HC`, dense attn, `shexp`, `output.weight`) to `Q5`, or opt out to uniform `Q4`. |
| `--upgrade-edge-layers` / `--no-upgrade-edge-layers` | on for `qwen4-q4/q5-hq` | Promote `blk.{0,1,2,N-2,N-1}` MoE/shexp + `output.weight` to higher precision. |
| `--imatrix <path.gguf>` | — | Apply `llama.cpp` importance matrix (`*.in_sum2`/`*.counts`) FP64 weighted MSE + WLS refitting. |
| `--keep-lm-head-q8` | off | Keep `output.weight` in `Q8_0` / original precision. |
| `--no-isolate-ple` | off | Do not isolate `per_layer_token_embd.weight` onto its own dedicated final shard. |
| `--shard-gib <f64>` | `4.0` (Qwen4) / `45.0` (GGUF) | Maximum output shard size in GiB. |
| `--threads`, `-t <N>` | CPU cores | Worker threads for streaming quantization (`32 MiB` chunks, `< 2 GiB` host RAM). |
| `--dry-run` | off | Print exact per-tensor quantization plan, GiB breakdown, and shard layout without writing files. |
| `-h` / `--help` · `-V` / `--version` | — | Show usage help or print `abyss_pack <version>`. |

---

## Runtime, Build & Test Environment Variables

### Build-Time (`build.rs`)

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `HIPCC` | auto (`/opt/rocm-7.2.2`, `/opt/rocm`, `/usr/bin`) | Explicit path to AMD `hipcc` compiler binary. |
| `ABYSS_GPU_ARCH` | `gfx1151` | Target AMD GPU offload ISA passed to `--offload-arch=...` (e.g. `gfx1151`, `gfx1100`, `gfx1200`). |
| `ABYSS_FORCE_CPU` | unset | Set `1` to disable ROCm compilation/runtime and build/run pure-Rust CPU mode. |

### Shared Engine, Scheduler & Serving Knobs

| Variable | Default | Scope | Effect |
| :--- | :---: | :--- | :--- |
| `ABYSS_ENGINE` | `auto` | All | Default engine selector (`auto`, `qwen4`, `inkling`, `flash-next`, `v2`, `legacy`). |
| `ABYSS_HIP_GRAPH` | `1` | Qwen4, Inkling, Flash-Next | Global kill switch for replayable decode/drafter HIP Graphs (`0` disables). |
| `ABYSS_DFLASH_HIP_GRAPH` | `1` | Qwen4, Inkling, Flash-Next | Toggle replayable HIP Graph capture for the 5-layer `DFlash2` drafter (`0` disables). |
| `ABYSS_B2_DFLASH` | `1` | Scheduler, Qwen4, Inkling, Flash-Next | Toggle 2-slot `B = 2` batched `DFlash2` speculative verification (`0` disables). |
| `ABYSS_PACKED_PREFILL` | `1` | Scheduler, Qwen4, Inkling, Flash-Next | Toggle packed multi-sequence batched prefill (`prefill_packed_paged`, `0` disables). |
| `ABYSS_DFLASH_WALK` | `bellman` | Qwen4, Flash-Next, Inkling | `DFlash2` selector chain walk: `bellman` (DP expected-length optimal) or `greedy` (1-step baseline). |
| `ABYSS_PREFILL_CHUNK` | `1024` | `v2`, Flash-Next | Prefill chunk width (`64..=2048` on `v2`; `512..=2048` on Flash-Next). |
| `ABYSS_PLE_IN_RAM` | `0` | Flash-Next, Qwen4 | Equivalent to `--ple-in-ram`. |
| `ABYSS_DN_STATE_F16` | `0` | Flash-Next, Qwen4 | Equivalent to `--dn-state-f16`. |
| `ABYSS_BENCH_PROMPT_IDS` | unset | Server / CLI | Path to pre-tokenized prompt IDs file for deterministic benchmark requests. |
| `ABYSS_BENCH_PROMPT_TEXT` | unset | Server | Companion prompt text file when running `--bench-prompt-ids` server mode. |

### Qwen4-35B-A3B (`src/qwen4_engine/`)

| Variable | Default | Effect |
| :--- | :---: | :--- |
| `ABYSS_QWEN4_MTP` | `1` | Enable/disable native 1-layer MTP speculative decoding (`0`/`false` disables). |
| `ABYSS_QWEN4_MTP_STEPS` | `3` | Default number of native MTP draft steps (`1..=4`). |
| `ABYSS_QWEN4_MTP_DRAFT_LM_Q4` | `1` | Use a lossless draft-only `Q4_0` LM head for greedy MTP drafting on `Q8_0` targets (`0` keeps `Q8_0`). |
| `ABYSS_QWEN4_DN_F16` | `0` | Store 30-layer Gated DeltaNet state `S` in `FP16` (equivalent to `--dn-state-f16`). |
| `ABYSS_QWEN4_SLABS` | `0` | Equivalent to `--slabs` (pack GPU weights into `<= 4 GiB` `hipMalloc` slabs). |
| `ABYSS_QWEN4_PLE_NVME` | `0` | Equivalent to `--ple-nvme` (keep Layer-1 PLE NVMe-lazy on CPU). |
| `ABYSS_QWEN4_NO_GRAPH` | `0` | Set `1` to disable Qwen4 target, MTP, and `DFlash2` HIP Graphs for debugging. |
| `ABYSS_QWEN4_PREFILL_CHUNK` | `2048` (`<=32K`) / `1024` | Override Qwen4 prefill chunk capacity. |
| `ABYSS_QWEN4_DFLASH_CAUSAL` | model metadata | Override `DFlash2` attention causality (`0`/`1`). |
| `ABYSS_QWEN4_DFLASH_POS_OFFSET` | `0` | Calibrated `DFlash2` RoPE position offset (`-1` or `0`). |
| `ABYSS_QWEN4_DFLASH_LM_Q4` | `0` | Set `1` to use a draft-only `Q4_0` LM head for `Qwen4` `DFlash2` drafting. |
| `ABYSS_QWEN4_DUMP_PARITY` | unset | File path to dump JSON logits/norm/QSA/MTP parity traces for `run_cache_matrix.py`. |

### Inkling-2-Mini (`src/inkling_engine/`)

| Variable | Default | Effect |
| :--- | :---: | :--- |
| `ABYSS_INKLING_PREFILL_CHUNK` | `1024` | Prefill chunk width (`64..=2048`). Set **`2048`** for peak `pp2048` throughput. |
| `ABYSS_INKLING_ZERO_COPY` | `0` | `0`: coalesced `hipMalloc` slabs (`1.57 s` load, `+8–9%` prefill); `1`: `0.59 s` zero-copy `mmap + hipHostRegister`. |
| `ABYSS_INKLING_HIP_GRAPH` | `1` | Capture all 48 logical visits + LM head into one replayable `M=1` `HipGraphExec`. |
| `ABYSS_INKLING_PROFILE` | `0` | Set `1` to emit the 13-stage GPU `HipEvent` + host-overhead latency breakdown. |
| `ABYSS_INKLING_Q8_1` | `1` | Toggle `Q8_1` `sudot4` decode fast path (`0` falls back to FP32 dequant GEMV). |
| `ABYSS_INKLING_DFLASH_EMBED_NORM` | `1` | Apply target `token_embd_norm` to `DFlash2` noise block embeddings (`0` disables for ablation). |

### Qwen3.8-Flash-Next (`src/flash_next_engine/`)

| Variable | Default | Effect |
| :--- | :---: | :--- |
| `ABYSS_FLASH_HIP_GRAPH` | `1` | Enable 2-part replayable `M=1` HIP Graph (`graph_l0` + overlapped CPU PLE + `graph_rest`). |
| `ABYSS_FLASH_PROFILE` | `0` | Set `1` to emit hardware-event per-stage GPU + overlapped CPU PLE latency breakdown. |
| `ABYSS_GGUF_MOE_Q8_1` | `0` | Opt-in `h_q8_1` MoE down path on standard block-32 GGUFs (Abyss-Native enables this automatically). |
| `ABYSS_DISABLE_Q8_1` / `ABYSS_STD_Q8_1_M1` | `0` | A/B switches for standard-GGUF `Q8_1` `sudot4` decode dispatch. |
| `ABYSS_MOE_ATOMIC` | `0` | A/B switch for atomic vs deterministic zero-atomic MoE down reduction (`0` = deterministic default). |

### Qwen3.8-27B (`src/qwen38_engine/` & legacy `v1`)

| Variable | Default | Effect |
| :--- | :---: | :--- |
| `ABYSS_WMMA_DECODE_MIN_CTX` | `4096` | Context threshold above which `M=1` and `M=2..32` dispatch to GQA×M FP16 WMMA Split-K decode attention. |
| `ABYSS_TREE_TEMP` | `1.65` | Default `DFlash2` tree calibration temperature (`--tree-temp` overrides). |
| `ABYSS_DRAFT_KV_F32` | `0` | Store 5L `DFlash2` 2048-slot SWA ring in `F32` instead of default `F16`. |
| `ABYSS_EXACT_Q8_PREFILL` / `ABYSS_FAST_DFLASH_*` | `0` | Opt-in experimental switches for the legacy `v1` engine (`src/engine.rs`, `src/dflash2/`). |

### Optional Model-Backed Test Fixtures (`cargo test`)

All model-backed tests skip cleanly when unset:

| Variable | Purpose |
| :--- | :--- |
| `ABYSS_TEST_MODELS_DIR` | Root directory containing local GGUF/tokenizer test fixtures (used by optional real-model audit tests). |
| `ABYSS_TEST_FLASH_NEXT_UD_IQ4_XS` / `ABYSS_TEST_FLASH_NEXT_UD_Q4_K_XL` | Specific `Qwen3.8-Flash-Next` GGUF shard-1 paths for residency/parity tests. |
| `ABYSS_TEST_FLASH_NEXT_ORACLE_DIR` | Directory containing Flash-Next tokenizer parity JSON fixtures. |
| `ABYSS_TEST_INKLING_TOKENIZE_ORACLE` | Path to Inkling-2-Mini `tokenize_parity.json` oracle. |
| `ABYSS_QWEN4_ORACLE_JSON` | Path to official `encoding_qwen4.py` parity JSON for `src/qwen4_chat.rs` tests. |
| `ABYSS_TEST_QWEN38_MODEL` / `ABYSS_TEST_LLAMA_TOKENIZE` / `ABYSS_TEST_AGENTIC_FIXTURE_DIR` | Optional `--ignored` tokenizer benchmark and `llama-tokenize` parity fixtures. |
