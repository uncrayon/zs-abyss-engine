# Quantization & Packing Recipes

This directory is reserved for reproducible quantization profiles, importance-matrix (`imatrix`) configurations, and `abyss_pack` conversion recipes across Abyss's four supported model families:

- **Qwen4-35B-A3B** (`qwen4moe`): Direct multi-shard Hugging Face safetensors packing (`abyss_pack pack-qwen4 --preset qwen4-q8|qwen4-q5-hq|qwen4-q4-hq|qwen4-bf16`) and `RadixArk/Qwen4-35B-A3B-Dflash2` drafter packing (`abyss_pack --qwen4-dflash2 --preset q8|q5|bf16`).
- **Inkling-2-Mini** (`inkling2_loop`): `Native-Q5-HQ`, `Native-Q5`, and `Native-Q8` direct safetensors packing preserving verbatim `NVFP4 (106)` and `MXFP8 (107)` MoE weights with zero MoE requantization loss (`abyss_pack --format inkling-q5-hq|inkling-q5|inkling-q8`), plus `inkling-dflash2-{q4,q5,q8}` drafters.
- **Qwen3.8-Flash-Next** (`qwen4exp`, 177B MoE): `Abyss-Native-Q4-HQ`, `Abyss-Native-Q5`, and `Abyss-Mix-Q4/Q5` repacking from lossless BF16 GGUF with isolated NVMe-lazy PLE shards and BF16 MoE routers (`abyss_pack --format q4|q5 --upgrade-edge-layers`).
- **Qwen3.8-27B** (`qwen38`): GGUF (`Q8_0`, `Q4_K_M`, `ROCmFP4`) and `DFlash2` drafter packing.

See [`docs/quantization/formats.md`](../docs/quantization/formats.md) and `abyss_pack --help` for full CLI flags and packing commands.
