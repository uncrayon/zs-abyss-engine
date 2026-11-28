# CLI Flags & Environment Variable Reference

Complete reference verified directly against `src/bin/abyss.rs`, `src/bin/abyss_pack.rs`, `build.rs`, and the three GPU engines.

---

## `abyss` CLI Flags

### Model, Engine & Server

| Flag / Alias | Default | Description |
| :--- | :--- | :--- |
| `--model`, `-m <path>` | *(required)* | Path to primary GGUF file (or shard `*-00001-of-0000N.gguf`; sibling shards are auto-discovered by `MultiGgufFile`). |
| `--draft-model`, `-md <path\|none>` | `none` | Path to compatible `DFlash2` drafter GGUF (`none` disables drafting). |
| `--mmproj <path\|none>` | `none` | Vision projector GGUF (`Qwen3-VL` multimodal path). |
| `--engine <mode>` | `auto` | Force backend: `auto`, `inkling` (`inkling2`, `inkling2_loop`), `flash-next` (`flash_next`, `qwen4exp`), `v2` (`qwen38`), or `legacy`. |
| `--serve [host:port]` | off | Launch OpenAI-compatible HTTP/1.1 + SSE server (accepts inline `127.0.0.1:8080` or separate `--host`/`--port`). |
| `--host <addr>` | `127.0.0.1` | Server bind address. |
| `--port <u16>` | `18080` | Server TCP port. |
| `--alias`, `-a <csv>` | model stem | Comma-separated OpenAI model aliases advertised on `/v1/models`. |
| `--self-test` | off | Run synthetic end-to-end target + DFlash2 + TurboQuant4 GPU verification (no external weights needed). |

### Context, KV Cache & Prefix Caching

| Flag / Alias | Default | Description |
| :--- | :--- | :--- |
| `--kv-type`, `-ctk`, `-ctv <type>` | `q8_0` | Attention KV cache format: `f16`, `q8_0`, or `turbo4` (4-bit Walsh-Hadamard + QJL `TurboQuant4`). |
| `--ctx-size`, `-c <tokens>` | `262144` | Maximum allocated context length (supports up to `1048576` on Inkling-2-Mini). |
| `--cache-ram`, `--cache-ram-mib <MiB>` | `32768` (`0` in one-shot Inkling CLI) | Host-RAM budget for multi-turn recurrent prefix checkpoints (`DeltaNet` / `sconv` / `DFlash2` SWA). |
| `--checkpoint-every`, `--checkpoint-min-step <tokens>` | `4096` | Token interval between periodic recurrent prefix checkpoints. |
| `--slot-save-path <dir>` | *(optional)* | Directory for persisted `/slots/*` state archives (TurboQuant4 slots use a dedicated versioned format). |
| `--ple-in-ram` | off | **Flash-Next:** Prefault the `26.82 GiB` Layer-1 PLE table into host RAM instead of NVMe-lazy `MADV_RANDOM`. |
| `--dn-state-f16` | off | **Flash-Next:** Store 36-layer Gated DeltaNet recurrent state `S` in `FP16` (`123 MB/tok` vs `236 MB/tok` `F32`). |

### Speculative Decoding, Sampling & Evaluation

| Flag / Alias | Default | Description |
| :--- | :--- | :--- |
| `--no-draft` | off | Disable speculative drafting even if a draft model is configured. |
| `--tree-budget <N>` | `16` | **Qwen3.8-27B (`v2`):** Speculative verification tree node budget (`1..=32`; `16` is optimal on `gfx1151`). |
| `--tree-temp <f32>` | `1.65` | **Qwen3.8-27B (`v2`):** Best-first tree calibration temperature (`1.75` peaks at `31.4–32.6 tok/s`). |
| `--draft-len <1..8\|auto>` | `8` | **Flash-Next / Inkling:** Fixed linear-chain length (`1..8`) or `auto` (`adaptive`) confidence-based truncation (`M=4..8`). |
| `--adaptive-draft` | off | Enable confidence-adaptive draft chain truncation (`--draft-len auto` enables this automatically). |
| `--temp <f32>` | `1.0` | Sampling temperature (`0.0` triggers the zero-logits GPU argmax fast path). |
| `--top-p <f32>` | `0.95` | Nucleus sampling probability mass threshold. |
| `--top-k <u32>` | *(model def)* | Top-k token filtering cutoff. |
| `--repeat-penalty <f32>` | *(model def)* | Repetition penalty multiplier. |
| `--seed <u64>` | deterministic | Philox PRNG seed for reproducible sampling & speculative rejection sampling. |
| `--no-rejection` | off | Disable lossless speculative rejection sampling (debugging only). |
| `--reasoning-effort <level>` | model default | Thinking budget framing: `none`, `low`, `medium`, `high`, `xhigh`, `max` (plus numeric `0.0..1.0` on Inkling). |
| `--prompt`, `-p <text>` | *(built-in)* | One-shot CLI prompt text. |
| `--prompt-file`, `-f <path>` | — | Load one-shot prompt from a file. |
| `--raw` | off | Bypass chat template rendering (treat prompt as raw text). |
| `--n-predict`, `--max-tokens`, `-n <N>` | `128` (`4096` in `--serve`) | Maximum completion tokens. |
| `--print-token-ids` | off | Emit raw generated token IDs for exact parity harnesses. |
| `--bench-prompt-ids <path>` | — | Feed exact pre-tokenized JSON/text token IDs for deterministic `pp`/`tg` benchmarking. |
| `--ppl <wiki.test.raw>` | — | Run exact FP64 sliding-window perplexity evaluation matching `llama-perplexity`. |
| `--ppl-ctx <N>` | `2048` | Context chunk width for `--ppl`. |
| `--ppl-chunks <N>` | `0` (all) | Limit number of evaluated `--ppl` chunks (`0` scores the full corpus). |

---

## `abyss_pack` CLI Flags

```text
abyss_pack --input <in.gguf|safetensors> --output <out.gguf> [OPTIONS]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input`, `-i <path>` | *(required)* | Source lossless BF16 GGUF (shard 1 of N) or official Hugging Face `.safetensors` file (Inkling / DFlash2). |
| `--output`, `-o <path>` | *(required)* | Output GGUF path (multi-shard outputs auto-format `*-00001-of-0000N.gguf`). |
| `--format`, `-f <fmt>` | `q4` | Target format: `q4`, `q5`, `q4-g32`, `q5-g32`, `inkling-q5`, `inkling-q5-hq`, `inkling-q8`, `inkling-dflash2-q4`, `inkling-dflash2-q5`, `inkling-dflash2-q8`. |
| `--q5-backbone` | **on** (for `q4`) | Promote always-active Flash-Next backbone (`HC`, `DeltaNet`, `QSA`, `shexp`, `output.weight`) to `Q5` (`105`/`103`). |
| `--uniform-q4` | off | Opt out of `--q5-backbone` and pack the entire Flash-Next backbone at `Q4` (`104`/`102`). |
| `--upgrade-edge-layers` | off | Promote `blk.{0,1,2,N-2,N-1}` MoE + `shexp` + `output.weight` (`104→105` in `q4`, `105→Q8_0` in `q5`). |
| `--imatrix <path.gguf>` | — | Apply `llama.cpp` importance matrix (`*.in_sum2`/`*.counts`) FP64 weighted MSE + closed-form WLS refitting. |
| `--keep-lm-head-q8` | off | Keep `output.weight` in `Q8_0` rather than `ABYSS_Q5_128Z6`. |
| `--no-isolate-ple` | off | Disable isolating `per_layer_token_embd.weight` onto its own dedicated NVMe-lazy shard. |
| `--shard-gib <f64>` | `45.0` | Maximum shard size in GiB before splitting output GGUFs. |
| `--threads <N>` | CPU cores | Worker threads for streaming quantization (`32 MiB` chunks, `< 2 GiB` RAM). |
| `--dry-run` | off | Print exact per-tensor quantization plan, GiB breakdown, and shard layout without writing files. |

---

## Runtime & Build Environment Variables

### Build-Time (`build.rs`)

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `HIPCC` | auto (`/opt/rocm-7.2.2`, `/opt/rocm`) | Explicit path to AMD `hipcc` compiler binary. |
| `ABYSS_GPU_ARCH` | `gfx1151` | Target AMD GPU offload architecture passed to `--offload-arch=...` (e.g. `gfx1151`, `gfx1100`, `gfx1200`). |
| `ABYSS_FORCE_CPU` | unset | Set `1` to disable ROCm compilation/runtime and run pure-Rust CPU mode. |

### Shared & Engine-Dispatch Knobs

| Variable | Default | Scope | Effect |
| :--- | :---: | :--- | :--- |
| `ABYSS_ENGINE` | `auto` | All | Default engine selector (`auto`, `inkling`, `flash-next`, `v2`, `legacy`). |
| `ABYSS_DFLASH_WALK` | `bellman` | Flash-Next, Inkling | DFlash2 selector chain walk: `bellman` (DP expected-length optimal) or `greedy` (1-step baseline). |
| `ABYSS_PREFILL_CHUNK` | `1024` | `v2`, Flash-Next | Prefill chunk size (`64..=2048` on `v2`; `512..=2048` on Flash-Next; `1024` balances speed & `3.28 GiB` GTT). |
| `ABYSS_BENCH_PROMPT_IDS` | unset | Server / CLI | Path to pre-tokenized prompt IDs file for deterministic benchmark requests. |
| `ABYSS_BENCH_PROMPT_TEXT` | unset | Server | Companion prompt text file when running `--bench-prompt-ids` server mode. |

### Inkling-2-Mini (`src/inkling_engine/`)

| Variable | Default | Effect |
| :--- | :---: | :--- |
| `ABYSS_INKLING_PREFILL_CHUNK` | `1024` | Prefill chunk size (`64..=2048`). Set **`2048`** for peak **`2,196–2,211 tok/s`** `pp2048` throughput. |
| `ABYSS_INKLING_ZERO_COPY` | `0` | `0`: coalesced device-local `hipMalloc` slabs (`1.57 s` load, `+8–9%` prefill, `349 MiB` RSS); `1`: `0.59 s` zero-copy `mmap + hipHostRegister(RO)`. |
| `ABYSS_INKLING_HIP_GRAPH` | `1` | Captures all 48 logical visits + LM head into one replayable `M=1` `HipGraphExec` (`0` disables for debugging). |
| `ABYSS_INKLING_PROFILE` | `0` | Set `1` to emit the 13-stage GPU `HipEvent` + host-overhead latency breakdown. |
| `ABYSS_INKLING_Q8_1` | `1` | Toggle `Q8_1` `sudot4` decode fast path (`0` falls back to FP32 dequant GEMV for A/B). |
| `ABYSS_INKLING_DFLASH_EMBED_NORM` | `1` | Apply target `token_embd_norm` to DFlash2 noise block embeddings (`0` disables for ablation). |

### Qwen3.8-Flash-Next (`src/flash_next_engine/`)

| Variable | Default | Effect |
| :--- | :---: | :--- |
| `ABYSS_FLASH_HIP_GRAPH` | `1` | Enable 2-part replayable `M=1` HIP Graph (`graph_l0` + overlapped CPU PLE + `graph_rest`; `+7.8%` serial). |
| `ABYSS_FLASH_PROFILE` | `0` | Set `1` to emit hardware-event per-stage GPU + overlapped CPU PLE latency breakdown. |
| `ABYSS_PLE_IN_RAM` | `0` | Equivalent to `--ple-in-ram` (prefaults `26.82 GiB` PLE shard into RAM). |
| `ABYSS_DN_STATE_F16` | `0` | Equivalent to `--dn-state-f16` (FP16 DeltaNet state `S`). |
| `ABYSS_GGUF_MOE_Q8_1` | `0` | Opt-in `h_q8_1` MoE down path on standard block-32 GGUFs (Abyss-Native uses fused `h_q8_1` automatically). |
| `ABYSS_DISABLE_Q8_1` / `ABYSS_STD_Q8_1_M1` | `0` | A/B switches for standard-GGUF `Q8_1` `sudot4` decode dispatch. |
| `ABYSS_MOE_ATOMIC` | `0` | A/B switch for atomic vs deterministic zero-atomic MoE down accumulation (`0` = deterministic default). |

### Qwen3.8-27B (`src/qwen38_engine/` & `kernels/qwen38_*`)

| Variable | Default | Effect |
| :--- | :---: | :--- |
| `ABYSS_WMMA_DECODE_MIN_CTX` | `4096` | Context threshold above which both `M=1` and `M=2..32` dispatch to GQA×M FP16 WMMA Split-K decode attention (set `1048576` for scalar FP32 A/B). |
| `ABYSS_TREE_TEMP` | `1.65` | Default DFlash2 tree calibration temperature (`--tree-temp` overrides). |
| `ABYSS_DRAFT_KV_F32` | `0` | Store 5L DFlash2 2048-slot SWA ring in `F32` instead of default `F16`. |
