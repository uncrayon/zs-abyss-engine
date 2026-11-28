# Changelog

All notable changes to `zs-abyss-engine` (**Abyss**) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-11-28

### Added

- **Zero-External-Crate Rust + AMD ROCm/HIP (`gfx1151`) Core:**
  - From-scratch multi-shard GGUF reader/writer, safetensors converter, `O(N)` BPE tokenizers, RFC-8259 order-preserving JSON parser, OpenAI-compatible `/v1/chat/completions` HTTP/SSE server with streaming reasoning & tool-call parsers, and unified `--engine auto` architecture dispatch.
  - `abyss` inference CLI/server binary and `abyss_pack` offline quantization/repacking tool (`src/bin/abyss_pack.rs`).
- **Qwen3.8-27B Dense Hybrid Engine (`src/qwen38_engine/`, `kernels/qwen38_*.hip`):**
  - 48 Gated DeltaNet recurrent layers + 16 Full GQA attention layers with Chunk-16 WY/UT prefill, GQA×M FP16 WMMA Split-K long-context decode, `M=16` best-first DFlash2 speculative trees, append-only 250K prefix caching, and Qwen3-VL vision support.
- **Qwen3.8-Flash-Next 177B MoE Engine (`src/flash_next_engine/`, `kernels/qwen4exp_*.hip`):**
  - 4-stream Hyper-Connections, 51.2B NVMe-lazy Layer-1 Per-Layer Embedding (`PLE`), 36 Gated DeltaNet layers + 12 Sparse QSA layers (4× Pooled Lightning Indexer), 512-expert MoE with CSR grouped kernels and FP16 WMMA prefill, 5-layer GPU-resident DFlash2, and 2-part `M=1` HIP Graph capture.
- **Inkling-2-Mini Looped Transformer Engine (`src/inkling_engine/`, `kernels/inkling_*.hip`):**
  - Clean-slate `inkling2_loop` engine unrolling 24 physical layers across 48 logical steps with decoupled `phys_layer` vs `cache_slot`, Block-AttnRes with prelude reset, rank-64 cross-pass controllers (`inkling_loop_ctrl_fused`), No-RoPE relative bias + log-pos `tau`, 192 short-convs, 40× SWA + 8× Full KV cache, 5-layer DFlash2, and up to `1M` (`1,048,576`) context support with `TurboQuant4`.
- **Native Quantization & KV Compression (`abyss_pack`, `TurboQuant4`):**
  - Custom GPU-native formats `ABYSS_Q4_G32` (102), `ABYSS_Q5_G32` (103), `ABYSS_Q4_128Z6` (104), `ABYSS_Q5_128Z6` (105), plus verbatim `NVFP4` (106) and `MXFP8` (107) MoE packing with zero MoE requantization loss.
  - Isolated `-fno-fast-math` `TurboQuant4` 4-bit KV compression (Block Walsh-Hadamard Transform, 3-bit K + 1-bit QJL, 4-bit V) across all three engines.
- **Portable Benchmark & Certification Harnesses (`scripts/`):**
  - Reproducible zero-dependency Python suites for Qwen3.8-27B (`scripts/benchmark_v2/`), Qwen3.8-Flash-Next (`scripts/benchmark_flash_next/`), and Inkling-2-Mini (`scripts/benchmark_inkling/`), including the 250K-context Helios Hermes agentic compliance audit.
- **Documentation, CI & Pages:**
  - Full engineering reports under `docs/reports/`, GitHub Actions CI (`ABYSS_FORCE_CPU=1 cargo test`, `cargo build --bins`, Python syntax verification), and MkDocs Material GitHub Pages deployment workflow.
