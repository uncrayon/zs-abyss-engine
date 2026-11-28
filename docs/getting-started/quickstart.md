# Quickstart: Packing, Serving & Agentic Clients

This guide gets all three supported model families — **Inkling-2-Mini (26B Looped MoE)**, **Qwen3.8-Flash-Next (177B Sparse MoE)**, and **Qwen3.8-27B (Dense `Q8_0`)** — packed, served over OpenAI `/v1/chat/completions`, and wired into agentic tools like the **Hermes CLI** in minutes.

---

## Step 1: Prepare Weights (`abyss_pack` or Standard GGUF)

Standard upstream GGUFs (`UD-Q4_K_XL`, `Qwen3.8-27B-Q8_0.gguf`, `Abyss-Mix-Q4-HQ`) load directly with zero conversion. For maximum throughput and zero MoE double-quantization loss, pack Abyss-Native artifacts using `abyss_pack`:

=== "Inkling-2-Mini (Direct from Safetensors, `< 30 s`)"

    Copies official `L0..19` `NVFP4` and `L20..23` `MXFP8` MoE weights **bit-for-bit verbatim (0% loss)** and packs attention/LM-head into `Native-Q5-HQ` (`16.11 GiB`, recommended default):

    ```bash
    export ABYSS_MODELS_DIR="/path/to/models"

    # Target: Native-Q5-HQ (16.11 GiB, lossless PPL 5.9362, 2,196 tok/s pp2048)
    ./target/release/abyss_pack \
      --input "$ABYSS_MODELS_DIR/inkling-2-mini/official/model-00001-of-00001.safetensors" \
      --output "$ABYSS_MODELS_DIR/inkling-2-mini/Inkling-2-Mini-Native-Q5-HQ.gguf" \
      --format inkling-q5-hq

    # Drafter: incoai/Inkling-2-Mini-DFlash2 -> DFlash2-Q5 (370 MiB)
    ./target/release/abyss_pack \
      --input "$ABYSS_MODELS_DIR/inkling-2-mini/dflash2-official/model.safetensors" \
      --output "$ABYSS_MODELS_DIR/inkling-2-mini/Inkling-2-Mini-DFlash2-Q5.gguf" \
      --format inkling-dflash2-q5
    ```

=== "Qwen3.8-Flash-Next 177B (From Lossless BF16 GGUF)"

    Streams a 7-shard BF16 GGUF (`329.71 GiB`) in `32 MiB` chunks (`< 2 GiB` host RAM), applies FP64 `imatrix` MSE+LS refitting, promotes the `~3.6B` always-active backbone to Q5 (`--q5-backbone`, default), casts MoE routers back to lossless `BF16`, repairs `compress_ratios`, and isolates the `26.82 GiB` PLE shard for NVMe-lazy execution:

    ```bash
    export ABYSS_MODELS_DIR="/path/to/models"

    # Recommended Q4-HQ (67.67 GiB GPU + 26.82 GiB NVMe PLE, 854 tok/s pp, 63-76 tok/s DFlash2)
    ./target/release/abyss_pack \
      --input "$ABYSS_MODELS_DIR/qwen3.8-flash-next-bf16/Qwen3.8-Flash-Next-BF16-00001-of-00007.gguf" \
      --output "$ABYSS_MODELS_DIR/qwen3.8-flash-next-native-q4-hq/Qwen3.8-Flash-Next-Abyss-Native-Q4-HQ.gguf" \
      --format q4 --upgrade-edge-layers \
      --imatrix "$ABYSS_MODELS_DIR/qwen38_flash_next_imatrix.gguf"
    ```

    Pass `--format q5 --upgrade-edge-layers` for max-quality **`Abyss-Native-Q5-HQ`** (`84.90 GiB` GPU, `4.0503` PPL, `100.0/100` 250K Hermes).

=== "Qwen3.8-27B Dense (`Q8_0`)"

    No packing step required — `Qwen38Engine` maps standard `Qwen3.8-27B-Q8_0.gguf` (`27.05 GiB`) and `Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf` (`1.92 GiB`) directly via zero-copy `mmap + hipHostRegister`.

---

## Step 2: Launch the OpenAI Server (`--engine auto`)

All three engines share one binary and auto-detect from GGUF metadata with `--engine auto`:

=== "Inkling-2-Mini (26B Looped MoE)"

    ```bash
    # Daily / Coding / Long-Context up to 512K (lossless q8_0 KV, 2,196 tok/s pp, 75-79 tok/s DFlash2)
    ABYSS_INKLING_PREFILL_CHUNK=2048 ./target/release/abyss \
      --engine auto \
      --model "$ABYSS_MODELS_DIR/inkling-2-mini/Inkling-2-Mini-Native-Q5-HQ.gguf" \
      --draft-model "$ABYSS_MODELS_DIR/inkling-2-mini/Inkling-2-Mini-DFlash2-Q5.gguf" \
      --kv-type q8_0 \
      --ctx-size 262144 \
      --checkpoint-every 16384 \
      --alias inkling-2-mini \
      --serve 127.0.0.1:8080

    # For 512K -> 1M (1,048,576) ultra-long context in just 26.13 GiB Peak GTT:
    # swap `--kv-type q8_0 --ctx-size 262144` to `--kv-type turbo4 --ctx-size 1048576`
    ```

=== "Qwen3.8-Flash-Next (177B Sparse MoE)"

    ```bash
    # Recommended 250K Agentic Server (turbo4 KV = 2.97-3.28 GiB GTT, 845 t/s pp, 51-76 t/s decode)
    ./target/release/abyss \
      --engine auto \
      --model "$ABYSS_MODELS_DIR/qwen3.8-flash-next-native-q4-hq/Qwen3.8-Flash-Next-Abyss-Native-Q4-HQ-00001-of-00004.gguf" \
      --draft-model "$ABYSS_MODELS_DIR/qwen3.8-flash-next-dflash2/qwen3.8-flash-next-dflash2-q4_0.gguf" \
      --draft-len auto \
      --kv-type turbo4 \
      --ctx-size 262144 \
      --cache-ram 4096 \
      --checkpoint-every 4096 \
      --reasoning-effort medium \
      --alias qwen3.8-flash-next \
      --serve 127.0.0.1:8080
    ```

=== "Qwen3.8-27B Dense (`v2`)"

    ```bash
    # Fastest 128K-250K post-WMMA (q8_0: 9.73 GiB GTT, 220 ms/rd @ 250K)
    # Or switch to `--kv-type turbo4` for fastest 1K (32.58 t/s) & minimum 256K GTT (5.48 GiB)!
    ./target/release/abyss \
      --engine auto \
      --model "$ABYSS_MODELS_DIR/qwen3.8-27b-q8/Qwen3.8-27B-Q8_0.gguf" \
      --draft-model "$ABYSS_MODELS_DIR/qwen3.8-27b-dflash2-q8/Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf" \
      --kv-type q8_0 \
      --ctx-size 262144 \
      --cache-ram 4096 \
      --checkpoint-every 4096 \
      --tree-budget 16 \
      --tree-temp 1.75 \
      --reasoning-effort medium \
      --alias qwen3.8-27b-q8-dflash2 \
      --serve 127.0.0.1:8080
    ```

---

## Step 3: OpenAI API Examples (Streaming, `reasoning_effort`, Tool Calling)

`abyss --serve` implements a pure-Rust HTTP/1.1 + SSE server supporting `64 MiB` request bodies, RFC-8259 key-order-preserving JSON (vital for prefix-cache stability), `usage.prompt_tokens_details.cached_tokens`, `timings`, and exact streaming parity across `reasoning_content`, `content`, and `tool_calls`.

### Streaming + `reasoning_effort`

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

Supported `reasoning_effort` levels: `none`, `low`, `medium`, `high`, `xhigh`, `max` (and numeric `0.0..1.0` on Inkling-2-Mini; invalid values return HTTP `400`).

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

Both Qwen3.8 XML `<tool_call><function=...><parameter=...>` (with JSON-schema type coercion) and Inkling-2-Mini `<|content_invoke_tool_json|>` are parsed incrementally on the server into standard OpenAI `choices[0].message.tool_calls` / `delta.tool_calls` with zero raw framing-tag leaks.

---

## Step 4: Hermes CLI Agentic Integration

All three engines are certified end-to-end with the **Hermes CLI** coding agent (`250K` live context, `compression.enabled: false`, `terminal` & `file` tools):

```yaml
# ~/.hermes/config.yaml (point Hermes at local abyss --serve)
model:
  provider: custom
  base_url: http://127.0.0.1:8080/v1
  api_key: local-abyss
  default: qwen3.8-flash-next   # or inkling-2-mini / qwen3.8-27b-q8-dflash2
compression:
  enabled: false                # let abyss handle full 256K-1M native context + prefix caching!
```

!!! tip "Multi-Turn Prefix Caching with Agentic Loops"
    Keep `--cache-ram 4096` and `--checkpoint-every 4096` (or `16384` for Inkling) enabled when serving Hermes. Because `abyss` snapshots only the tiny recurrent states (DeltaNet / short-conv / DFlash2 SWA) into host RAM while keeping full-attention KV append-only on GPU, multi-turn agentic loops achieve **`83–99.99%` prefix cache hits** and **`< 1.5 s` cached TTFT** even past `200K` context.
