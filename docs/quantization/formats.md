# Quantization Formats, `HQ` Recipes & `abyss_pack`

`zs-abyss-engine` ships a pure-Rust, streaming offline packer (`src/bin/abyss_pack.rs`) and six GPU-native quantization formats (`102–107`) alongside full support for standard GGUF types (`Q4_0..Q8_0`, `Q4_K..Q6_K`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `GGML_TYPE_NVFP4 (40)`).

---

## Custom Abyss-Native & Verbatim OCP Type IDs

Standard CPU-oriented GGUF K-quants (`Q4_K` / `Q5_K`) split 6-bit sub-block scales across byte boundaries and fail to divide `K = 640` (`ffn_down_exps`) or `K = 320` (`hc_*_up`), stalling `M=8` decode on `gfx1151` at `114–127 GB/s`. Conversely, naive 64-element single-scale blocks (`G64`) lost `-1.19 to -1.48 dB` SQNR and were rejected.

We therefore co-designed **8-byte-aligned 128-element superblocks (`104–105`)** for `sudot4`/`__dp4a` GPUs and **verbatim 128-element OCP wrappers (`106–107`)** for zero-loss Inkling safetensors packing:

| Type ID | Name | C Struct Layout & Alignment | Bytes / Elems (`bpw`) | Dequantization Formula | Primary Role |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **`102`** | `ABYSS_Q4_G32` | `{ half d, m; u32 qs[4]; }` (4B) | `20 B / 32` (`5.00`) | `d * nib(i) + m` | `K=320` `hc_*_up` (`--uniform-q4`) |
| **`103`** | `ABYSS_Q5_G32` | `{ half d, m; u32 qh; u32 qs[4]; }` (4B) | `24 B / 32` (`6.00`) | `d * q5(i) + m` | `K=320` `hc_*_up` (`Q4-HQ` / `Q5-HQ`) |
| **`104`** | **`ABYSS_Q4_128Z6`** | `{ u32 meta0, meta1, qs[16]; }` (8B) | **`72 B / 128` (`4.50`)** | 4×32 sub-blocks, `6b` `dq`/`zq` (`m = -d·zq/4`), `d_sup` in top bytes — **0 cross-byte bitfields!** | Flash-Next 43 mid-layer routed MoE |
| **`105`** | **`ABYSS_Q5_128Z6`** | `{ u32 meta0, meta1, qh[4], qs[16]; }` (8B) | **`88 B / 128` (`5.50`)** | 4×32 sub-blocks, `m = -d·zq/2`, pre-swizzled `qh[4]` | Flash-Next backbone & Q5 MoE; Inkling attn/LM-head |
| **`106`** | **`NvFp4`** | `{ u32 e4m3_scales[2]; u32 qs[16]; }` (8B) | **`72 B / 128` (`4.50`)** | `E2M1[nib(i)] * E4M3FN[s[i/16]] * outer_scale[e]` | **Verbatim `Inkling-2-Mini` `L0..19` MoE (0% re-quant loss!)** |
| **`107`** | **`MxFp8`** | `{ u32 ue8m0_4; u32 fp8[32]; }` (4B) | **`132 B / 128` (`8.25`)** | `E4M3FN[fp8[i]] * ldexp(1.0, ue8m0[i/32] - 127)` | **Verbatim `Inkling-2-Mini` `L20..23` MoE (0% re-quant loss!)** |
| **`40`** | `GgmlNvFp4` | Mainline `llama.cpp` `GGML_TYPE_NVFP4` (4×16 split-half) | `36 B / 64` (`4.50`) | `E2M1[split_half(i)] * E4M3FN[s[i/16]]` | Full compatibility with upstream GGUFs (`UD-Q4_K_XL`) |

### Cold-MALL Throughput & Real BF16 SQNR (`gfx1151`, `> 90 MiB` Matrices)

| Format | `bpw` | Real BF16 SQNR (`LM / MoE_GU / MoE_Dn`) | Dense `M=1` | Dense `M=8` | 48L MoE `M=1` / `M=8` |
| :--- | :---: | :---: | ---: | ---: | ---: |
| GGUF `Q4_K` (MSE) | `4.50` | `22.07 / 22.21 / 22.52 dB` | `167.5 GB/s` | `127.1 GB/s` | `213 us/L` / `1,161 us/L` |
| `ABYSS_Q4_G64` *(rejected)* | `4.50` | `20.59 / 20.88 / 21.33 dB` (**`-1.4 dB`**) | `219.8 GB/s` | `~165 GB/s` | — |
| **`ABYSS_Q4_128Z6 (104)`** | **`4.50`** | **`22.03 / 22.16 / 22.47 dB`** (`-0.04 dB`!) | **`230.5 GB/s` (`1.38×`)** | **`181.4 GB/s` (`1.43×`)** | **`230.1 GB/s` (`5.77 ms` 48L!) / `539.6 us/L`** |
| GGUF `Q5_K` (MSE) | `5.50` | `28.04 / 28.21 / 28.52 dB` | `165.7 GB/s` | `114.4 GB/s` | — |
| **`ABYSS_Q5_128Z6 (105)`** | **`5.50`** | **`27.96 / 28.10 / 28.43 dB`** (`-0.08 dB`!) | **`221.5 GB/s` (`1.34×`)** | **`174.3 GB/s` (`1.52×`)** | **`204.5 GB/s` (`7.93 ms` 48L) / `182.3 GB/s`** |

---

## Surgical `HQ` ("High-Quality") Precision Recipes

### 1. Flash-Next `Q4-HQ` & `Q5-HQ` (`abyss_pack` from Lossless BF16 + `imatrix`)
In `Qwen3.8-Flash-Next`, **90%+ of GPU bytes** sit in the 43 middle routed MoE layers (`10/512` active), whereas **only `~3.6B` parameters** form the always-active backbone (`HC`, `36L` DeltaNet, `12L` QSA, `48L` shared expert, `output.weight`).

- **Promoting only that `~3.6B` backbone + 5 edge MoE layers (`blk.{0,1,2,46,47}`) to Q5 (`--q5-backbone`, default for `q4`)** adds just **`+0.40 GiB`** GPU weights (`67.67 GiB` total) while slashing `512×64` WikiText-2 PPL by **`-0.1477`** (`3.5189 → 3.3712`) and hitting **`4.0683`** on certified `2048×145` (beating Unsloth `UD-IQ4_XS` `4.1289` by `-0.061`!).
- **Lossless `BF16` MoE Routers (`-120 MiB/tok` free):** `convert_hf_to_gguf.py` bloats original `BF16` `ffn_gate_inp` (`120 MiB`) to `F32` (`240 MiB`) and `llama-quantize` refuses to override it; `abyss_pack` restores lossless `BF16`, cutting `moe_router` **`2.43×`** (`3.683 → 1.513 ms/rnd`).
- **FP64 `imatrix` Weighted Least-Squares + Isolated NVMe PLE + Auto Metadata Repair:** Uses `93–99.8%` 512-expert `imatrix` coverage, isolates `per_layer_token_embd.weight` (`26.82 GiB` `IQ4_NL`) onto its own shard, and repairs upstream `compress_ratios = [0; 48] → 4`.

### 2. Inkling-2-Mini `Native-Q5-HQ` (`16.11 GiB`, 0% MoE Loss)
In a looped transformer, attention & output quantization noise compounds across 3 core passes. Promoting **only** `attn_k`, `attn_v`, `attn_output`, and `output.weight` from `ABYSS_Q5_128Z6 (105)` → `Q8_0` (`--format inkling-q5-hq`) while keeping all MoE layers verbatim `NVFP4 (106)` / `MXFP8 (107)` costs just **`+0.26 GiB`** over `Native-Q5`, stays **`0.31 GiB` smaller than `UD-Q4_K_XL` (`16.42 GiB`)**, and achieves **`5.9362` PPL** (`q8_0`) — statistically tied (`+0.0029`, `< 0.1σ`) with `UD-Q4_K_XL` (`5.9333`)!

---

## `llama.cpp` Compatibility: `Abyss-Mix` vs. `Abyss-Native` & Zero Vendor Lock-In

We deliberately maintain two companion Flash-Next model families from the exact same lossless BF16 weights and `imatrix`:

- **`Abyss-Mix-Q4-HQ` (`93.50 GiB` disk / `66.05 GiB` GPU) & `Abyss-Mix-Q5` → 100% Stock `llama.cpp` Compatible!** Uses only built-in GGUF types (`IQ4_XS`, `IQ4_NL`, `Q5_K`, `Q5_1`, `Q6_K`, `Q8_0`, `BF16`, `F32`). Inside unmodified `llama.cpp b12623`, `Abyss-Mix-Q4-HQ` beats Unsloth's `UD-Q4_K_XL` by **`+25.8%` on ROCm (`27.81` vs `22.10 tok/s`)** and **`+25.6%` on Vulkan (`32.12` vs `25.57 tok/s`)** while saving **`10.1 GiB` GTT**!
- **`Abyss-Native-Q4-HQ` / `Q5-HQ` & `Inkling-Native-*` → Custom Type IDs `102–107`:** Packed inside valid GGUF v3 containers, but unmodified `llama.cpp` rejects enum IDs `>= 44` cleanly at header load (`has invalid ggml type 105. should be in [0, 44)`).
- **Zero AMD hardware lock-in:** `102–107` are clean little-endian byte layouts with zero RDNA microcode or wave-width swizzling baked into the file — the exact same `.gguf` files run natively on CPU (`src/quant.rs`), other AMD RDNA/CDNA GPUs (`ABYSS_GPU_ARCH`), and NVIDIA CUDA via `__dp4a` (~150-line kernel).

---

## Complete `abyss_pack` Workflows

```bash
export ABYSS_MODELS_DIR="/path/to/models"

# 1. Inspect exact tensor plan & GiB layout without writing (--dry-run)
abyss_pack \
  --input "$ABYSS_MODELS_DIR/qwen3.8-flash-next-bf16/Qwen3.8-Flash-Next-BF16-00001-of-00007.gguf" \
  --output /tmp/dryrun.gguf --format q4 --upgrade-edge-layers --dry-run

# 2. Qwen4-35B-A3B direct from multi-shard HF safetensors (qwen4-q8, qwen4-q5-hq, qwen4-q4-hq, qwen4-bf16)
abyss_pack pack-qwen4 \
  --input "$ABYSS_MODELS_DIR/Qwen4-35B-A3B" \
  --output "$ABYSS_MODELS_DIR/qwen4-35b-a3b-q8/Qwen4-35B-A3B-Q8_0.gguf" \
  --preset qwen4-q8

#    and RadixArk/Qwen4-35B-A3B-Dflash2 drafter (presets: q8, q5, bf16)
abyss_pack --qwen4-dflash2 \
  --input "$ABYSS_MODELS_DIR/Qwen4-35B-A3B-Dflash2" \
  --output "$ABYSS_MODELS_DIR/Qwen4-35B-A3B-DFlash2-Q8_0.gguf" \
  --preset q8

# 3. Flash-Next Q4-HQ (recommended default: 67.67 GiB GPU + 26.82 GiB NVMe PLE)
abyss_pack \
  --input "$ABYSS_MODELS_DIR/qwen3.8-flash-next-bf16/Qwen3.8-Flash-Next-BF16-00001-of-00007.gguf" \
  --output "$ABYSS_MODELS_DIR/Qwen3.8-Flash-Next-Abyss-Native-Q4-HQ.gguf" \
  --format q4 --upgrade-edge-layers --imatrix "$ABYSS_MODELS_DIR/qwen38_flash_next_imatrix.gguf"

# 4. Flash-Next Q5-HQ (max quality: 84.90 GiB GPU, 4.0503 PPL, 100.0/100 @ 250K)
abyss_pack \
  --input "$ABYSS_MODELS_DIR/qwen3.8-flash-next-bf16/Qwen3.8-Flash-Next-BF16-00001-of-00007.gguf" \
  --output "$ABYSS_MODELS_DIR/Qwen3.8-Flash-Next-Abyss-Native-Q5-HQ.gguf" \
  --format q5 --upgrade-edge-layers --imatrix "$ABYSS_MODELS_DIR/qwen38_flash_next_imatrix.gguf"

# 5. Inkling-2-Mini Native-Q5-HQ (16.11 GiB, 0% MoE loss, < 30 s) & DFlash2-Q5 (370 MiB)
abyss_pack \
  --input "$ABYSS_MODELS_DIR/inkling-2-mini/official/model-00001-of-00001.safetensors" \
  --output "$ABYSS_MODELS_DIR/Inkling-2-Mini-Native-Q5-HQ.gguf" \
  --format inkling-q5-hq

abyss_pack \
  --input "$ABYSS_MODELS_DIR/inkling-2-mini/dflash2-official/model.safetensors" \
  --output "$ABYSS_MODELS_DIR/Inkling-2-Mini-DFlash2-Q5.gguf" \
  --format inkling-dflash2-q5
```
