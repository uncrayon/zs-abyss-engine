# Quickstart: Model Weights, Serving & Agentic Clients

This guide walks through downloading or packing weights for all four supported model families — **Qwen4-35B-A3B**, **Inkling-2-Mini**, **Qwen3.8-Flash-Next (177B)**, and **Qwen3.8-27B** — launching the OpenAI-compatible server with `abyss serve`, and connecting agentic clients.

*(Commands below assume you installed `abyss` and `abyss_pack` onto your `PATH` via `cargo install --path . --locked`. If you only ran `cargo build --release --bins`, replace `abyss` with `./target/release/abyss`.)*

---

## Step 1: Obtain Model Weights

`abyss` loads standard GGUF files directly, and `abyss_pack` converts official Hugging Face safetensors (or lossless BF16 GGUFs) into hardware-optimized GGUF artifacts:

| Model Family | Official Target Repo | Official `DFlash2` Drafter Repo | Ready-to-Use GGUF Option |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** | `Qwen/Qwen4-35B-A3B` *(includes native 1L MTP)* | `RadixArk/Qwen4-35B-A3B-Dflash2` | Pack directly from HF safetensors with `abyss_pack pack-qwen4` |
| **Inkling-2-Mini** | `thinkingmachines/Inkling-2-Mini` | `incoai/Inkling-2-Mini-DFlash2` | Standard `UD-Q4_K_XL` GGUF, or zero-loss `abyss_pack --format inkling-q5-hq` |
| **Qwen3.8-Flash-Next** | `Qwen/Qwen3.8-Flash-Next` *(BF16 GGUF)* | `incoai/Qwen3.8-Flash-Next-DFlash2` | Standard `UD-Q4_K_XL` / `Abyss-Mix` GGUFs, or `abyss_pack --format q4` |
| **Qwen3.8-27B** | `Qwen/Qwen3.8-27B` *(GGUF `Q8_0`)* | `Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf` | Loads standard `Q8_0` GGUFs directly via zero-copy `mmap` |

Download Hugging Face repositories with `huggingface-cli download <repo> --local-dir <dir>` (or `git lfs`) into a directory such as `$ABYSS_MODELS_DIR`.

---

## Step 2: Pack Weights with `abyss_pack` (Optional for Standard GGUFs)

=== "Qwen4-35B-A3B (Direct from HF Safetensors)"

    Converts a multi-shard Hugging Face `Qwen/Qwen4-35B-A3B` directory into canonical sharded `qwen4moe` GGUF v3 (packing native 1-layer MTP weights automatically unless `--no-mtp` is passed):

    ```bash
    export ABYSS_MODELS_DIR="/path/to/models"

    # Flagship Q8_0 target (also available: qwen4-q5-hq, qwen4-q4-hq, qwen4-bf16)
    abyss_pack pack-qwen4 \
      --input "$ABYSS_MODELS_DIR/Qwen4-35B-A3B" \
      --output "$ABYSS_MODELS_DIR/qwen4-35b-a3b-q8/Qwen4-35B-A3B-Q8_0.gguf" \
      --preset qwen4-q8

    # Optional 5-layer DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2)
    abyss_pack --qwen4-dflash2 \
      --input "$ABYSS_MODELS_DIR/Qwen4-35B-A3B-Dflash2" \
      --output "$ABYSS_MODELS_DIR/Qwen4-35B-A3B-DFlash2-Q8_0.gguf" \
      --preset q8
    ```

=== "Inkling-2-Mini (Direct from Safetensors, `< 30 s`)"

    Copies official `L0..19` `NVFP4` and `L20..23` `MXFP8` MoE weights **bit-for-bit verbatim (0% requantization loss)** and packs attention/LM-head into `Native-Q5-HQ` (`16.11 GiB`, recommended default):

    ```bash
    export ABYSS_MODELS_DIR="/path/to/models"

    # Target: Native-Q5-HQ (16.11 GiB, lossless PPL 5.9362, 2,196 tok/s pp2048)
    abyss_pack \
      --input "$ABYSS_MODELS_DIR/inkling-2-mini/official/model-00001-of-00001.safetensors" \
      --output "$ABYSS_MODELS_DIR/inkling-2-mini/Inkling-2-Mini-Native-Q5-HQ.gguf" \
      --format inkling-q5-hq

    # Drafter: incoai/Inkling-2-Mini-DFlash2 -> DFlash2-Q5 (370 MiB)
    abyss_pack \
      --input "$ABYSS_MODELS_DIR/inkling-2-mini/dflash2-official/model.safetensors" \
      --output "$ABYSS_MODELS_DIR/inkling-2-mini/Inkling-2-Mini-DFlash2-Q5.gguf" \
      --format inkling-dflash2-q5
    ```

=== "Qwen3.8-Flash-Next 177B (From BF16 GGUF)"

    Streams a 7-shard BF16 GGUF (`329.7 GiB`) in `32 MiB` chunks (`< 2 GiB` host RAM), applies FP64 `imatrix` MSE+WLS refitting, promotes the ~3.6B always-active backbone to Q5 (`--q5-backbone`, default), casts MoE routers back to lossless `BF16`, repairs `compress_ratios`, and isolates the `26.82 GiB` PLE shard for NVMe-lazy execution:

    ```bash
    export ABYSS_MODELS_DIR="/path/to/models"

    # Recommended Q4-HQ (67.67 GiB GPU + 26.82 GiB NVMe PLE)
    abyss_pack \
      --input "$ABYSS_MODELS_DIR/qwen3.8-flash-next-bf16/Qwen3.8-Flash-Next-BF16-00001-of-00007.gguf" \
      --output "$ABYSS_MODELS_DIR/qwen3.8-flash-next-native-q4-hq/Qwen3.8-Flash-Next-Abyss-Native-Q4-HQ.gguf" \
      --format q4 --upgrade-edge-layers \
      --imatrix "$ABYSS_MODELS_DIR/qwen38_flash_next_imatrix.gguf"
    ```

    Pass `--format q5 --upgrade-edge-layers` for max-quality **`Abyss-Native-Q5-HQ`** (`84.90 GiB` GPU, `4.0503` PPL).

=== "Qwen3.8-27B Dense (`Q8_0`)"

    No packing step required — `Qwen38Engine` maps standard `Qwen3.8-27B-Q8_0.gguf` (`27.05 GiB`) and `Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf` (`1.92 GiB`) directly via zero-copy `mmap + hipHostRegister`.

---

## Step 3: Launch the OpenAI Server (`abyss serve`)

All four engines share one binary and auto-detect from GGUF metadata (`--engine auto`, the default):

=== "Qwen4-35B-A3B (35B MoE + MTP or DFlash2)"

    ```bash
    # With native 1-layer MTP (enabled automatically) + continuous batching:
    abyss serve 127.0.0.1:8080 \
      --model "$ABYSS_MODELS_DIR/qwen4-35b-a3b-q8/Qwen4-35B-A3B-Q8_0-00001-of-00010.gguf" \
      --kv-type q8_0 \
      --ctx-size 262144 \
      --max-seqs 8 \
      --kv-pool-gb 12 \
      --alias qwen4-35b-a3b

    # Or add `--draft-model "$ABYSS_MODELS_DIR/Qwen4-35B-A3B-DFlash2-Q8_0.gguf" --draft-len auto`
    # to use the 5-layer RadixArk DFlash2 drafter (supports B=1 and B=2 batched speculation).
    ```

=== "Inkling-2-Mini (26B Looped MoE)"

    ```bash
    # Daily / Coding / Long-Context up to 512K (lossless q8_0 KV, continuous batching up to 8 seqs)
    ABYSS_INKLING_PREFILL_CHUNK=2048 abyss serve 127.0.0.1:8080 \
      --model "$ABYSS_MODELS_DIR/inkling-2-mini/Inkling-2-Mini-Native-Q5-HQ.gguf" \
      --draft-model "$ABYSS_MODELS_DIR/inkling-2-mini/Inkling-2-Mini-DFlash2-Q5.gguf" \
      --kv-type q8_0 \
      --ctx-size 262144 \
      --checkpoint-every 16384 \
      --alias inkling-2-mini

    # For 512K -> 1M (1,048,576) ultra-long context in 26.13 GiB Peak GTT:
    # swap `--kv-type q8_0 --ctx-size 262144` to `--kv-type turbo4 --ctx-size 1048576`
    ```

=== "Qwen3.8-Flash-Next (177B Sparse MoE)"

    ```bash
    # Recommended 250K Agentic Server (turbo4 KV + FP16 DeltaNet state + continuous batching)
    abyss serve 127.0.0.1:8080 \
      --model "$ABYSS_MODELS_DIR/qwen3.8-flash-next-native-q4-hq/Qwen3.8-Flash-Next-Abyss-Native-Q4-HQ-00001-of-00004.gguf" \
      --draft-model "$ABYSS_MODELS_DIR/qwen3.8-flash-next-dflash2/qwen3.8-flash-next-dflash2-q4_0.gguf" \
      --draft-len auto \
      --kv-type turbo4 \
      --dn-state-f16 \
      --ctx-size 262144 \
      --kv-pool-gb 18 \
      --reasoning-effort medium \
      --alias qwen3.8-flash-next
    ```

=== "Qwen3.8-27B Dense (`v2`)"

    ```bash
    # Fastest 128K-250K post-WMMA (q8_0: 9.73 GiB GTT, 220 ms/rd @ 250K)
    # Or switch to `--kv-type turbo4` for fastest 1K (32.58 t/s) & minimum 256K GTT (5.48 GiB)
    abyss serve 127.0.0.1:8080 \
      --model "$ABYSS_MODELS_DIR/qwen3.8-27b-q8/Qwen3.8-27B-Q8_0.gguf" \
      --draft-model "$ABYSS_MODELS_DIR/qwen3.8-27b-dflash2-q8/Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf" \
      --kv-type q8_0 \
      --ctx-size 262144 \
      --cache-ram 4096 \
      --checkpoint-every 4096 \
      --tree-budget 16 \
      --tree-temp 1.75 \
      --reasoning-effort medium \
      --alias qwen3.8-27b-q8-dflash2
    ```

---

## Step 4: Query the OpenAI API (`/v1/chat/completions` & `/v1/responses`)

`abyss serve` exposes an HTTP/1.1 + SSE server accepting up to `64 MiB` request bodies, preserving exact RFC-8259 JSON key order (vital so repeated tool schemas never break KV prefix caching), and emitting `usage.prompt_tokens_details.cached_tokens`, `timings`, `reasoning_content`, `content`, and structured `tool_calls`.

### Streaming Chat Completions (`POST /v1/chat/completions`)

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "temperature": 1.0,
    "top_p": 0.95,
    "reasoning_effort": "medium",
    "max_tokens": 2048,
    "stream": true,
    "messages": [
      {"role": "system", "content": "You are a systems engineer specializing in GPU kernels."},
      {"role": "user", "content": "Why does 4-bit TurboQuant4 need Walsh-Hadamard rotation before quantization?"}
    ]
  }'
```

Supported `reasoning_effort` values:
- **Qwen3.8 / Inkling-2-Mini:** `none`, `low`, `medium`, `high`, `xhigh`, `max` (plus numeric `0.0..1.0` on Inkling-2-Mini).
- **Qwen4-35B-A3B:** `off`, `low`, `high` (default), `xhigh`.

### OpenAI Responses API (`POST /v1/responses`, Continuous-Batching Engines)

Available on **Qwen4-35B-A3B**, **Inkling-2-Mini**, and **Qwen3.8-Flash-Next** (with stateful `previous_response_id` chaining and live telemetry on `GET /v1/metrics`):

```bash
curl -s http://127.0.0.1:8080/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "instructions": "Answer concisely.",
    "input": "List three advantages of 64-token paged KV caches.",
    "reasoning": {"effort": "low"},
    "max_output_tokens": 512
  }'
```

### Structured Tool Calling (Streaming & Non-Streaming Parity)

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-flash-next",
    "temperature": 0.0,
    "reasoning_effort": "low",
    "tools": [{
      "type": "function",
      "function": {
        "name": "lookup_record",
        "description": "Retrieve an audit record by ID.",
        "parameters": {
          "type": "object",
          "properties": {"record_id": {"type": "string"}},
          "required": ["record_id"]
        }
      }
    }],
    "messages": [
      {"role": "user", "content": "Look up audit record REC-4096."}
    ]
  }'
```

Qwen3.8 / Qwen4 XML `<tool_call><function=...><parameter=...>` (with JSON-schema type coercion) and Inkling-2-Mini `<|content_invoke_tool_json|>` are parsed incrementally on the server into standard OpenAI `choices[0].message.tool_calls` / `delta.tool_calls` with zero raw framing-tag leaks.

---

## Step 5: Connecting Agentic Coding Clients (e.g., Hermes, Pi, OpenCode)

Any standard OpenAI-compatible agent CLI can point directly at `http://127.0.0.1:8080/v1` with no custom headers required. For example, to configure the **Hermes** coding agent (`compression.enabled: false` so `abyss` manages full native long context and prefix caching):

```yaml
# ~/.hermes/config.yaml
model:
  provider: custom
  base_url: http://127.0.0.1:8080/v1
  api_key: local-abyss
  default: qwen3.8-flash-next   # or qwen4-35b-a3b / inkling-2-mini / qwen3.8-27b-q8-dflash2
compression:
  enabled: false
```

!!! tip "Multi-Agent Prefix Sharing & Live Telemetry"
    When running a long-context parent orchestrator alongside parallel subagents on `Qwen4-35B-A3B`, `Inkling-2-Mini`, or `Qwen3.8-Flash-Next`, the radix prefix tree automatically shares common system/tool pages and evicts finished short subagents ahead of sleeping deep parents. Inspect live pool usage anytime via `curl http://127.0.0.1:8080/v1/metrics`.
