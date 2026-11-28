#!/usr/bin/env bash
set -euo pipefail

export HIPCC="${HIPCC:-/opt/rocm/bin/hipcc}"
export ABYSS_GPU_ARCH="${ABYSS_GPU_ARCH:-gfx1151}"

MODELS_DIR="${ABYSS_MODELS_DIR:-/srv/models}"
MODEL_Q8="${MODEL_Q8:-${MODELS_DIR}/qwen3.8-27b-q8/Qwen3.8-27B-Q8_0.gguf}"
MODEL_FP4="${MODEL_FP4:-${MODELS_DIR}/qwen3.8-27b-fp4/Qwen3.8-27B-ROCmFP4-FAST.gguf}"
DRAFT_MODEL="${DRAFT_MODEL:-${MODELS_DIR}/qwen3.8-27b-dflash2-q8/Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf}"
MMPROJ="${MMPROJ:-${MODELS_DIR}/qwen3.8-27b-q8/mmproj-Qwen3.8-27B-F16.gguf}"

cargo build --release --features rocm

./target/release/abyss --self-test

if [[ -f "${MODEL_Q8}" && -f "${DRAFT_MODEL}" ]]; then
	./target/release/abyss \
		--model "${MODEL_Q8}" \
		--draft-model "${DRAFT_MODEL}" \
		--mmproj "${MMPROJ}" \
		--kv-type q8_0 \
		--ctx-size 262144 \
		--cache-ram 32768 \
		--checkpoint-every 4096 \
		--temp 1.0 \
		--top-p 0.95 \
		--tree-budget 16 \
		--n-predict 256 \
		--reasoning-effort xhigh \
		--prompt "Derive the Gated DeltaNet recurrent update and explain how DFlash2 verifies 16-node speculative trees on RDNA 3.5."
fi

if [[ -f "${MODEL_FP4}" && -f "${DRAFT_MODEL}" ]]; then
	./target/release/abyss \
		--model "${MODEL_FP4}" \
		--draft-model "${DRAFT_MODEL}" \
		--mmproj "${MMPROJ}" \
		--kv-type q8_0 \
		--ctx-size 262144 \
		--cache-ram 32768 \
		--checkpoint-every 4096 \
		--temp 1.0 \
		--top-p 0.95 \
		--tree-budget 16 \
		--n-predict 256 \
		--reasoning-effort xhigh \
		--prompt "Derive the Gated DeltaNet recurrent update and explain how DFlash2 verifies 16-node speculative trees on RDNA 3.5."
fi
