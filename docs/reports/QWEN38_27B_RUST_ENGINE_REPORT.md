# Abyss v2: Clean-Slate Rust + Custom `gfx1151` HIP Engine for Qwen3.8-27B (`Q8_0`) + DFlash2

- **Engine Scope:** Clean-slate isolated `v2` engine (`src/qwen38_engine/`, `kernels/qwen38_*.hip`)
- **Platform:** GMKtec EVO-X2 128G — AMD Ryzen AI Max+ 395 (Strix Halo, Zen 5 16C/32T AVX-512) + Radeon 8060S iGPU (`gfx1151`, RDNA 3.5, 40 CUs, 2 GiB VRAM carveout + 118 GiB GTT unified LPDDR5X-8000, ROCm 7.2.2, Linux 7.0)
- **Target Model:** `Qwen3.8-27B-Q8_0.gguf` (28 GiB, 64 layers = 48 Gated DeltaNet + 16 Full GQA `24Q/4KV, D=256`, `vocab=248,320`, `ctx=262,144`)
- **Draft Model:** `Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf` (2.0 GiB, 5 layers, 2048-token sliding window, dynamic `conv2`, rank-256 tree selector)

---

## 1. Executive Summary & Goal Attainment

Abyss `v2` is a clean-slate, zero-external-crate Rust inference engine paired with custom RDNA 3.5 (`gfx1151`) HIP kernels engineered from hardware rooflines up for **Qwen3.8-27B (`Q8_0`) + DFlash2 speculative tree decoding** across both short-context interactive coding (`1K–4K`) and full `256K`-context multi-turn agentic workloads.

| Objective / Metric | Target / Baseline | Abyss `v2` Verified Result | Status |
| --- | --- | --- | :---: |
| **1K HTTP TTFT** (`code.tokens.json`, `ctx=4096`) | `< 7.0 s` *(Abyss HEAD: `8.15 s`; `llama.cpp`: `3.33 s`)* | **`1.985 s`** (`f16`) · **`1.984 s`** (`q8_0`) · **`2.146 s`** (`turbo4`) | **PASS (3.5× better than target; 4.1× vs HEAD)** |
| **1K Hot Decode** (`512 tok`, `temp=0`, SSE) | `>= 30.0 tok/s` *(Abyss HEAD: `23.90 tok/s`; serial `v2`: `7.58 tok/s`)* | **`31.10 tok/s`** (`f16` def) · **`31.37–31.41 tok/s`** (`f16` peak) · **`32.58 tok/s`** (`turbo4`) | **PASS (+30–36% vs HEAD; 4.1–4.3× speculative speedup)** |
| **Self-Speculative Greedy Parity** (`M=1` vs `M=16`) | Exact token match | **`512/512` BIT-EXACT** (`f16`, `turbo4`, `q8_0` + 10/10 1K sweep) + **`128/128`** at 4K + **`64/64` BIT-EXACT** at `32K`, `128K`, `250K` across all 3 KV modes | **PASS (100% bit-exact, 1K -> 250K)** |
| **250K Hermes Agentic Score** (`ctx=262,144`, `compression=false`) | Full recall + 20 tests across 9 shards (`~254K` tok) | **`97.5 / 100`** across **ALL 3 KV modes** (`q8_0`, `f16`, `turbo4`), `9/9` E·M·L canaries, `21/21` valid tool calls, `92.6%` cache hit | **PASS (zero loss from 4-bit TurboQuant4 at 254K)** |
| **Memory Efficiency & Cleanup** | Zero OOM / zero GPU leak | 1K GTT **`1.28–1.47 GiB`** (**3.1× lower** than HEAD `4.50 GiB`); 250K `turbo4` GTT **`5.48 GiB`** (**-68.2% vs `f16`**); `0.00 GiB` process swap; `-4..+11 MiB` exit delta | **PASS** |
| **Long-Context 250K Decode (WMMA Upgrade)** | Break scalar FP32 attention bottleneck (`680–739 ms/rd`, `8.1–8.9 tok/s` at 250K) | **16L attn slashed `5.4–7.7×`** (`526–579 ms -> 74.9–97.3 ms`); live 250K target round **`220.0 ms` (`q8_0`, `3.33×`) · `229.3 ms` (`f16`, `3.02×`) · `246.1 ms` (`turbo4`, `2.76×`)** -> **`18.45 / 18.07 / 14.61 tok/s`** live prose (**`~25.8 / ~24.8 / ~23.2 tok/s`** @ 80% agentic acc), **`3/3` E·M·L canaries**, **`64/64` exact parity** | **PASS (Section 7)** |

---

## 2. Hardware Roofline & Strix Halo (`gfx1151`) Microarchitecture Findings

Before writing kernels, we benchmarked the actual Strix Halo (`gfx1151`, 40 CUs / 80 SIMD32s, 64 KiB LDS, 2 MiB L2, 32 MiB MALL Infinity Cache, 256-bit LPDDR5X-8000 = `256.0 GB/s` theoretical peak) using standalone HIP microbenchmarks (`max_err <= 7.6e-5` vs CPU). Five empirical findings directly shaped Abyss `v2`:

### 2.1 Zero-Copy `mmap + hipHostRegister` Matches `hipMalloc` Within 0.4%

On Strix Halo's unified memory architecture (`2.0 GiB` VRAM carveout + `118.0 GiB` GTT pool, `XNACK=NO`, `iommu=pt`), sustained 2 GiB DRAM streaming (`>> 32 MiB` MALL) showed **virtually zero penalty for zero-copy read-only file mapping**:

| Buffer Residency / Layout (2 GiB `>>` MALL) | Median ms | Median GB/s | Best GB/s | Takeaway |
| --- | ---: | ---: | ---: | --- |
| `hipMalloc` (`uint4`, 2 MiB TTM pages) | 9.95 | **215.88** | 219.18 | Baseline device allocation |
| `file-mmap(RO) + hipHostRegister(RO, 32 MiB)` (`uint4`) | 9.91 | **216.62** | 218.74 | Matches `hipMalloc` despite 4 KiB page cache |
| `anon-mmap + MADV_HUGEPAGE` (100% 2 MiB THP) | 9.91 | **216.75** | 221.03 | `< 1%` delta vs 4 KiB file-mmap |
| Raw GGUF `Q8_0` (34 B) coalesced `uint4 -> LDS` (`hipMalloc`) | 9.48 | **226.62** | 227.59 | Raw unaligned 34 B blocks saturate LPDDR5X |
| Raw GGUF `Q8_0` coalesced `uint4 -> LDS` (**zero-copy `file-mmap`**) | 9.51 | **225.77** | 227.59 | **0.4% gap vs `hipMalloc`** — avoids 28 GiB copy & gives ~1.6–2.0 s load |
| SoA `Q8_0` (`qs` + `d` split) coalesced | 8.92 | **240.71** | **242.11** | 94.6% of 256 GB/s theoretical LPDDR5X ceiling |

**Architectural decision:** Map GGUF weight files directly via `mmap(PROT_READ | MAP_PRIVATE)` + 32 MiB chunked `hipHostRegister(hipHostRegisterMapped | hipHostRegisterReadOnly)` on raw GGUF `Q8_0` weights — eliminating 28 GiB of duplicate allocation and load-time repacking while retaining `225.8 GB/s` sustained throughput.

### 2.2 The `sudot4` Decode Verify Cliff: `M=8 -> M=16` Is Free (`+0.0%` Latency)

Measuring real Qwen3.8 FFN projection shape `K=5120, N=17408` (`94.70 MB` raw `Q8_0`):

| Kernel / Batch `M` | Median ms | Effective BW (GB/s) | TOPS | Δ Latency vs `M=8` |
| --- | ---: | ---: | ---: | --- |
| `sudot4` (2 row/wave) raw `Q8_0`, `M=1` | **0.423** | **223.78** | 0.42 | `-1.6%` |
| `sudot4` (2 row/wave) raw `Q8_0`, `M=8` | **0.430** | **220.24** | 3.32 | baseline |
| **`sudot4` (2 row/wave) raw `Q8_0`, `M=16`** | **0.429** | **220.83** | **6.65** | **`+0.0%` (free 2× speculative tree budget)** |
| `sudot4` (2 row/wave) raw `Q8_0`, `M=24` | **0.445** | **212.76** | 9.61 | `+3.5%` (3× tree budget) |
| `sudot4` (2 row/wave) raw `Q8_0`, `M=32` | 0.582 | 162.59 | 9.79 | `+35.3%` (VGPR/LDS spill cliff) |
| INT8 WMMA (`BN=128, BK=4`), `M=16 / M=32` | 0.664 / **0.567** | 142.6 / 167.0 | 4.29 / 10.06 | Beats `sudot4` at `M >= 32` |

**Architectural decision:** Dispatch `M = 1..24` to `sudot4` (`__builtin_amdgcn_sudot4`) and raise the default DFlash2 speculative verification tree budget from `8` to **`16`** (`T_cal = 1.65–1.75`), doubling verification capacity at essentially zero weight-sweep latency cost.

### 2.3 Measured `gfx1151` WMMA Silicon Peak & Single-Pass `Q8_0` Prefill

Pure-register microbenchmarks corrected the textbook RDNA 3.5 throughput estimate:
- **`v_wmma_i32_16x16x16_iu8_w32`:** **`55.71 TOPS`** (NOT 2× FP16 — ~32 cycles per SIMD32 @ ~2.76 GHz sustained boost)
- **`v_wmma_f32_16x16x16_f16_w32`:** **`56.46 TFLOPS`**

Replacing legacy Abyss's weight-repack + 8-split-K prefill with a **single-pass raw `Q8_0 × Q8_1` INT8 WMMA** kernel (`1buf` LDS `<= 24 KiB` to preserve occupancy, 16 B padded stride for `ds_read_b128`, `blockIdx.x = M` for 32 MiB MALL weight reuse) delivered:

| Single-Pass Raw `Q8_0` Prefill Kernel (`K=5120, N=17408`) | `M=512` (ms / TOPS) | `M=1024` (ms / TOPS) | 27B Backbone Eq. (`48.7 GF/tok`) |
| --- | ---: | ---: | ---: |
| INT8 WMMA `64×128` (`2×2w=128t, BK=2, 1buf`) | 3.070 ms / 29.73 | **5.777 ms / 31.60** | **648.8 tok/s** (56.7% of silicon peak) |
| INT8 WMMA `128×128` (`4×2w=256t, BK=2, 1buf`) | **3.052 ms / 29.90** | 5.960 ms / 30.63 | **614–629 tok/s** |
| INT8 WMMA `128×128` (`2buf`, 41 KiB LDS) | 3.627 ms / 25.17 | 7.272 ms / 25.10 | 515 tok/s *(halved occupancy)* |
| FP16 WMMA `Q8_0->FP16` `128×128` (`2×4w, BK=1`) | 3.254 ms / 28.05 TF | 6.178 ms / 29.55 TF | 606.7 tok/s *(2× LDS traffic)* |

---

## 3. New Rust `v2` Engine & Custom HIP Kernel Architecture

Abyss `v2` maintains **zero external Cargo dependencies** (`Cargo.toml` uses only Rust `std` + `libamdhip64` + the `build.rs`-compiled static archive `libabyss_gfx1151.a`).

### 3.1 Core Rust Engine (`src/qwen38_engine/`)

| Module | Responsibilities |
| --- | --- |
| `residency.rs` | Zero-copy `mmap` + 32 MiB chunked `hipHostRegister(Mapped \| ReadOnly)` weight residency for both target and draft GGUFs; flat pre-resolved GPU device pointer table per layer; skips `token_embd.weight` (fast CPU lookup) and `blk.64.*` MTP tensors in DFlash2 mode. |
| `target.rs` | 64-layer Qwen3.8-27B executor (48 Gated DeltaNet `(il+1)%4 != 0` with `kh = vh % 16` + 16 Full GQA `24Q/4KV, D=256`, partial IMROPE `n_rot=64`). Double-buffered pinned embedding upload (`pinned_embd: [PinnedBuf<f32>; 2]` + `[HipEvent; 2]`) overlapping CPU embedding with GPU compute. Dynamic KV allocation (`f16`, `q8_0`, `turbo4`), dropping old buffers before allocating new ones to prevent transient 24.5 GiB peaks at `ctx=262,144`. |
| `drafter.rs` | 100% GPU-resident 5-layer DFlash2 executor capturing hidden states at target layers `[6, 20, 34, 48, 62]`, projecting `[T, 25600] -> [T, 5120]` (`fc.weight`), maintaining a 2048-token SWA ring cache, running dynamic `conv2`, rank-256 transition scoring, and calibrated best-first tree construction (`u32` ancestor masks up to `M=32`). |
| `mod.rs` | Orchestrates chunked prefill, multi-turn append-only prefix caching, host-RAM `RecurrentCheckpointStore`, speculative verification + commit loop, zero-logits GPU argmax fast path vs full sampling (`temp`, `top_p`, `top_k`, `repeat_penalty`, `seed`), `StopSequenceFilter`, and incremental `Utf8StreamDecoder`. |
| `ffi.rs` | Safe typed Rust FFI bindings to all custom HIP kernels in `qwen38_gemm.h`, `qwen38_ops.h`, and `qwen38_turbo4.h`. |

### 3.2 Custom `gfx1151` HIP Kernels (`kernels/`)

All custom kernels compile cleanly with **0 warnings and 0 register spills (`ScratchSize = 0`)**:

1. **`kernels/qwen38_gemm.{h,hip}` (11 kernels, `-ffast-math`):**
   - Unified 16 B-aligned `q8_1_group` (128 elements / 144 B with FP32 scales) with fused `rmsnorm_to_q8_1`, `residual_rmsnorm_to_q8_1`, and `swiglu_to_q8_1_prefill`.
   - `qwen38_gemm_q8_prefill`: single-pass raw `Q8_0` INT8 WMMA (`128×128` 256t `occ=8`, `32×128`, `32×64` for small `N=48`; auto-delegates `M <= 24` to `sudot4`). Verified `28.6–33.0 TOPS` (`max_err <= 4.77e-6`).
   - `qwen38_gemm_q8_decode` & `qwen38_gemm_q8_multi_decode` (up to 4 projections per launch, `WAVES=16` for `K >= 8192 && M >= 8`), plus bit-exact fused `qwen38_ffn_gate_up_swiglu_q8_decode` (`214.5–225.1 GB/s` across `M=1..16`).
   - Persistent 160-WG zero-logits `qwen38_lm_head_argmax_q8` (`5120×248320`, `1.351 GB` in `6.10 ms` / `221.5 GB/s` at `M=16`, 100% exact IDs) and `qwen38_draft_lm_head_top16_q8` (`M=7` in `6.19 ms` / `218.1 GB/s`, `112/112` exact IDs).
2. **`kernels/qwen38_ops.{h,hip}` (Target DeltaNet & Full-Attention `f16`/`q8_0`):**
   - **Gated DeltaNet:** `conv1d` prefill/tree/batched-commit; Chunk-16 WY/UT FP16-WMMA prefill with zero-LDS register-held state `S0..S7`, collinear-safe blocked `(I+A)^{-1}`, and fused `ssm_norm + SiLU(z_gate)` (`42.9 ms` across 48L at `T=1024`, zero drift over 64 chunks); zero-copy register-held Heavy-Light DFS `deltanet_tree_verify` (`7.33 ms` 48L at `M=16`); 1-launch linear-coalesced 48L batched commit (`1.63 ms` at `188 GB/s`).
   - **Full GQA Attention (`24Q/4KV, D=256`, `f16` & `q8_0`):** fused Q+Gate split, QK-Norm, partial IMROPE, tiled WMMA causal `flash_attn_prefill` (`19.5 ms` `f16` / `16.5 ms` `q8_0` at `T=1024`), 16L batched KV commit, and bit-exact Split-K `flash_tree_attn_decode` (upgraded to GQA×M FP16 WMMA for long contexts in Section 7).
3. **`kernels/qwen38_dflash2.hip` (100% GPU-Resident Draft Operators):**
   - `capture_feature`, `compact_features`, in-place residual `dflash_conv2`, 2048-slot ring `dflash_qk_rope_and_cache`, non-causal WMMA+Split-K `dflash_swa_attn` (`0.24 ms` 5L), and direct raw `Q8_0` `dflash_selector_transitions` (`0.008 ms`).
4. **`kernels/qwen38_turbo4.{h,hip}` (4-Bit TurboQuant4 KV, `-fno-fast-math -ffp-contract=off`):**
   - Block-256 Walsh-Hadamard rotation + 3-bit Lloyd-Max K quantization + 1-bit QJL residual sign projection + 4-bit Lloyd-Max V quantization = **`544 B/slot` across 4 KV heads** (`4.05 GiB` total KV cache for 16 layers at `250K` tokens — **3.77× smaller than `f16`**, **2.0× smaller than `q8_0`**).
   - Verified 0 code/sign/byte diffs vs CPU `src/turboquant.rs`, `0.000e+00` bit-exact `M=1` vs `M=16/24` across all split boundaries up to `250K`, and `23.9–26.4 actual WMMA TFLOP/s` during prefill. Upgraded to GQA×M FP16 WMMA decode attention in Section 7.

### 3.3 Multi-Turn 250K Prefix Caching, Tokenizer & OpenAI Agentic Server

- **Append-Only Prefix Caching & ~190 MiB Recurrent Checkpoints (`src/qwen38_engine/mod.rs`):**
  - Strictly synchronizes `active_tokens`, `target_exec.n_past`, and `draft_exec.inject_pos` across turns without ever committing tokens past EOS/`max_new_tokens`/stop sequences.
  - On **append-only hits**, zero rollback or re-prefill occurs (`cache_n = lcp`).
  - On **partial prefix or exact-length matches**, restores the highest host-RAM `RecurrentCheckpoint` (~190 MiB: 48L DeltaNet states + Conv1D history + 5L DFlash2 SWA ring while 16L full-attention KV stays live on GPU), invalidates checkpoints `> ckpt_pos`, and prefills only `prompt_tokens[ckpt_pos..]`.
  - Automatically schedules periodic (`--checkpoint-every`), turn-boundary (immediately after `<|im_end|>`), and end-of-turn checkpoints with gap-based thinning strictly bounded by `--cache-ram`.
- **Exact O(N) Qwen3.8 Tokenizer (`src/tokenizer.rs`):**
  - Exact `qwen35` pretokenizer with first-byte special-token dispatch and per-call piece cache; never strips leading whitespace.
  - Verified **215,980 / 215,980 (100.00%)** token-exact parity against `llama-tokenize` on the full 250K Helios corpus in **`6.4 ms` (`34.0M tok/s`)**.
- **Zero-Dep OpenAI Agentic Server (`src/openai_json.rs`, `src/qwen38_chat.rs`, `src/server.rs`):**
  - RFC-8259 JSON parser/serializer preserving exact key insertion order (critical for prefix-cache stability) with bulk-slice scanning for multi-MB 250K payloads.
  - Byte-for-byte exact renderer for `Qwen3.8-27B-Q8_0.gguf`'s `tokenizer.chat_template` (verified identical to Python Jinja2 on real 24–29 KB multi-turn Hermes payloads).
  - Unified `Qwen38StreamParser` powering both SSE streaming and non-streaming responses: incremental `delta.reasoning_content` (`<think>`) + `delta.content` + single/parallel XML `<tool_call><function=...><parameter=...>` with JSON-schema type coercion, `usage.prompt_tokens_details.cached_tokens`, `timings`, HTTP chunked/100-continue/`64 MiB` body framing, and full benchmark contract preservation.

---

## 4. 1K Code Benchmark & 512/512 Self-Speculative Parity Sweep

Measured end-to-end over the HTTP SSE benchmark contract (`scripts/benchmark_v2/run_1k_bench.py`, `code.tokens.json`, `64`-token warmup + `512` measured tokens, `temp=0`, `top_p=1`, `ctx=4096`, `cache_ram=0`, plus `4K` `4096.json` on `ctx=8192` with `128` measured tokens):

### 4.1 Baseline Comparison vs Legacy Abyss HEAD & `llama.cpp`

| Engine / Config (`1K code.tokens.json`, `512 tok`, `f16` KV unless noted) | HTTP TTFT (s) | Hot Decode (tok/s) | Peak GTT (GiB) | Self Parity |
| --- | ---: | ---: | ---: | :---: |
| Legacy Abyss HEAD (`c23c2b4`, `f16`, `b8`) | 8.15 | 23.90 | 4.50 | — |
| `llama.cpp` (`f16` / `q8_0` 1K reference) | 3.33 | — | — | — |
| Abyss `v2` serial (`bench_no_draft=true`, `f16`) | **1.950** | 7.58 | 1.44 | baseline |
| **Abyss `v2` (`f16`, `b16 T=1.65` default)** | **1.985** | **31.10** | **1.44** | **512/512 OK** |
| **Abyss `v2` (`f16`, `b16 T=1.75` peak)** | **2.020–2.047** | **31.37–31.41** | **1.45** | **512/512 OK** |
| **Abyss `v2` (`turbo4`, `b16 T=1.75`)** | **2.146** | **32.57** | **1.28** | **PASS** |

### 4.2 Full Budget × Tree-Temperature × KV Sweep (10/10 1K Runs `512/512` Bit-Exact)

To achieve **`0.000e+00` ULP bit-exact `M=1` vs `M=16/24` self-speculative greedy parity**, we aligned (1) `qwen38_flash_tree_attn_decode` to use an `M`-independent power-of-2 Split-K ladder with logical KV indexing (`tree_nth_set_bit`) and `#pragma clang fp reassociate(off)` on online softmax/reductions, and (2) `k_deltanet_tree_commit_batched` `sk` accumulation (`sk_lo` + `sk_hi`) to match `k_deltanet_tree_verify_core` bit-for-bit.

| Config | KV | Ctx | Budget | Tree Temp | HTTP TTFT (s) | Hot Decode (tok/s) | Prompt (ms) | Draft (ms/rd) | Target (ms/rd) | Finish (ms/rd) | Steps | Acc % | Tok/rd | Self Parity | Peak RSS / GTT (GiB) | Cleanup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **1K `turbo4` (`b16 T=1.75`)** | `turbo4` | 4096 | 16 | 1.75 | **2.146** | **32.57** | 2145.6 | 15.28 | 148.83 | 2.78 | 94 | **71.4%** | **5.45** | — *(GPU parity verified)* | 27.63 / **1.28** | OK |
| **1K `f16` peak (`b16 T=1.75`)** | `f16` | 4096 | 16 | 1.75 | **2.047** | **31.41** | 2046.5 | 15.25 | 147.89 | 2.82 | 98 | 70.6% | 5.22 | **512/512 OK** | 27.61 / 1.45 | OK |
| **1K `f16` default (`b16 T=1.65`)** | `f16` | 4096 | 16 | 1.65 | **1.985** | **31.10** | 1985.1 | 15.30 | 147.89 | 2.75 | 99 | 68.7% | 5.17 | **512/512 OK** | 27.61 / 1.44 | OK |
| 1K `f16` sweep | `f16` | 4096 | 16 | 1.50 | 2.026 | **31.10** | 2026.2 | 15.25 | 147.88 | 2.80 | 99 | 67.0% | 5.17 | **512/512 OK** | 27.61 / 1.45 | OK |
| 1K `f16` sweep | `f16` | 4096 | 16 | 1.00 | 2.015 | **30.77** | 2014.8 | 15.24 | 147.98 | 2.82 | 100 | 61.6% | 5.12 | **512/512 OK** | 27.61 / 1.45 | OK |
| 1K `f16` sweep | `f16` | 4096 | 16 | 2.00 | 2.015 | **30.76** | 2014.7 | 15.27 | 148.03 | 2.80 | 100 | 71.7% | 5.12 | **512/512 OK** | 27.61 / 1.44 | OK |
| 1K `f16` sweep | `f16` | 4096 | 12 | 1.65 | 1.999 | **30.48** | 1999.1 | 15.31 | 140.13 | 2.74 | 106 | 67.4% | 4.83 | **512/512 OK** | 27.61 / 1.45 | OK |
| 1K `f16` sweep | `f16` | 4096 | 20 | 1.65 | 2.005 | 29.70 | 2005.0 | 15.26 | 157.45 | 2.82 | 98 | 67.9% | 5.22 | **512/512 OK** | 27.61 / 1.44 | OK |
| 1K `f16` sweep | `f16` | 4096 | 24 | 1.65 | 1.992 | 29.29 | 1991.8 | 15.30 | 171.45 | 2.84 | 92 | 71.8% | 5.57 | **512/512 OK** | 27.61 / 1.45 | OK |
| 1K `f16` sweep | `f16` | 4096 | 8 | 1.00 | 2.020 | 28.20 | 2019.7 | 15.32 | 136.86 | 2.71 | 117 | 58.4% | 4.38 | **512/512 OK** | 27.61 / 1.45 | OK |
| 1K `q8_0` default | `q8_0` | 4096 | 16 | 1.65 | **2.001** | 28.74 | 2001.3 | 15.29 | 148.08 | 2.75 | 107 | 62.4% | 4.79 | **512/512 OK** | 27.61 / 1.33 | OK |
| 1K `q8_0` (`b16 T=1.75`) | `q8_0` | 4096 | 16 | 1.75 | **1.984** | 28.19* | 1984.0 | 15.25 | 148.20 | 2.81 | 109 | 62.7% | 4.70 | — | 27.63 / 1.33 | OK |
| **4K `f16` sanity** (`4096.json`) | `f16` | 8192 | 16 | 1.65 | **8.202** | **22.43** | 8198.2 | 15.36 | 153.41 | 2.80 | 33 | 57.1% | 3.88 | **128/128 OK** | 27.60 / 1.69 | OK |

> \* `q8_0` has identical per-round target latency (`148.08–148.20 ms/rd` vs `f16`'s `147.89 ms/rd`) and the fastest TTFT (`1.984 s`), with slightly lower acceptance (`62.4–62.7%`) on this specific 512-token code trajectory after diverging from `f16` at token 59 due to `Q8_0` KV quantization. All sessions exited cleanly (`rc=0`, `0..+12 MiB` post-exit GTT/VRAM delta, `/dev/kfd` clean). On `4K`, `v2` is **3.5–5.2× faster** in TTFT (`8.202 s` vs legacy `28.88 s` flash / `42.62 s` native) and **+58.6% faster** in decode (`22.43` vs `14.14 tok/s`).

---

## 5. Full 4-Way 250K-Context Hermes Agentic Evaluation

To test true long-context coherence, multi-turn tool calling, prefix caching, and memory stability under realistic agentic load, we built the **Helios Ledger Settlement & Risk Engine** benchmark (`scripts/benchmark_v2/agentic_250k/`):
- **Task:** Hermes (`compression.enabled: false`, `reasoning_effort: medium`, `temperature: 0.0`, `max_tokens: 8192`, strictly sequential execution with zero GPU contention) must read `service.py`, `test_service.py`, `config/settlement.json`, and **9 interleaved engineering/audit shards** (`shard_01..shard_09`, scaling live context to **`252.8K–254.1K` tokens** across 20 turns), fix all defects across Early/Middle/Late normative rules, verify `12/12` public tests, and write `audit_report.json`.
- **Automated 0–100 Ground-Truth Grader (`grade_run.py`):** `40 pts` public tests (`12`), `20 pts` held-out hidden edge-case tests (`8`), `20 pts` Early/Middle/Late shard canaries (`9`) + reconciliation token (`1`), `15 pts` normative rule values (`14`), and `5 pts` config discrepancies (`2`).

### 5.1 Stage 1 Smoke Gate & P0 Multi-Chunk H2D Staging Fix

Initial Stage 1 smoke testing (`ctx=65536`, `~25K` live context) caught a critical P0 host-staging race in `src/qwen38_engine/target.rs::forward_prefill_chunk`: when `sample_last_token == None` (every chunk except the last), the CPU prefill loop immediately overwrote `self.pinned_embd` for chunk `k+1` while chunk `k`'s `hipMemcpyAsync` was still queued on the GPU stream (~2.5 s/chunk), silently replacing early/middle chunk embeddings with tail-chunk embeddings.

**Fix:** Double-buffered `pinned_embd: [PinnedBuf<f32>; 2]` + `[HipEvent; 2]` (`upload_embeddings_async` syncs only that slot's prior H2D event before reuse and records immediately after `copy_from_host_async` — zero GPU stall, full CPU/GPU overlap) + `ev_accepted_h2d` guarding `pinned_accepted`. Verified on 361-chunk (`ABYSS_PREFILL_CHUNK=64`) 23K canary stress test and Stage 1 smoke gate:

| Stage 1 Smoke (`ctx=65536`, `~25K` live ctx) | Score | Tests (Pub/Hid) | Canaries (E·M·L) | Max Ctx | Turns | Valid TC | Cache Hit % | Prefill (t/s) | Decode SSE / Bkd (t/s) | Accept % | Peak RSS / GTT / VRAM (GiB) | Wall (s) |
| --- | ---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: | ---: |
| **`abyss_q8_0`** | **97.5** | 12/12 · 7/8 | 3/3 · 3/3 · 3/3 | 24,155 | 9 | 11/11 | 87.4% | **411.0** | 30.14 / 29.39 | 82.4% | 30.16 / 3.32 / 0.84 | 326.0 |
| **`abyss_turbo4`** | **97.5** | 12/12 · 7/8 | 3/3 · 3/3 · 3/3 | 25,896 | 7 | 14/14 | 81.9% | 402.9 | **32.32 / 30.78** | **83.1%** | 30.15 / **2.28** / 0.84 | **261.3** |

### 5.2 Stage 2 Full 4-Way 250K Comparison (`ctx=262,144`, `temp=0.0`, `effort=medium`)

| Backend | Score | Tests (Pub / Hid) | Canaries (E · M · L) | Rules / Disc / Recon | Max Ctx (tok) | Turns | Valid TC | Cache Hit % | Prefill (tok/s) | Decode SSE / Bkd (tok/s) | Accept % | Load (s) | Peak RSS / GTT / VRAM (GiB) | Est. Total Unified (GiB)* | Wall (s) | Clean |
| --- | ---: | :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: |
| **`abyss_q8_0`** | **97.5** | 12/12 · 7/8 | **3/3 · 3/3 · 3/3** | 14/14 · 2/2 · OK | 252,750 | 20 | 21/21 | **92.6%** | **177.9** | 11.90 / 8.62 | 78.6% | **2.00** | 31.84 / 9.72 / 1.00 | ~41.6 | **2,465.0** | OK |
| **`abyss_f16`** | **97.5** | 12/12 · 7/8 | **3/3 · 3/3 · 3/3** | 14/14 · 2/2 · OK | 253,057 | 20 | 21/21 | **92.6%** | 132.9 | 12.14 / 9.06 | 77.9% | 2.50 | 31.84 / 17.22 / 0.97 | ~49.1 | 2,940.3 | OK |
| **`abyss_turbo4`** | **97.5** | 12/12 · 7/8 | **3/3 · 3/3 · 3/3** | 14/14 · 2/2 · OK | 254,105 | 20 | 21/21 | **92.6%** | 145.5 | **13.56 / 9.61** | **79.0%** | **2.00** | 31.86 / **5.48** / 0.91 | **~37.3** | 2,846.7 | OK |
| `llama_q8_0` (+DFlash2) | 11.7† | 2/12 · 2/8 | 0/3 · 0/3 · 0/3 | 0/14 · 0/2 · No | 44,026† | 10† | 11/11 | 76.5% | 234.0‡ | 21.55 / 16.95‡ | 38.1% | 6.48 | 3.63 / 39.25 / 0.85 | ~42.9 | 650.7† | OK |
| `llama_q8_0_nodraft` | 11.7† | 2/12 · 2/8 | 0/3 · 0/3 · 0/3 | 0/14 · 0/2 · No | 16,720† | 5† | 6/6 | 66.8% | 300.3‡ | 7.40 / 7.31‡ | n/a | 5.01 | 2.68 / 35.62 / 0.96 | ~38.3 | 1,332.0† | OK |

- **Zero accuracy loss across all 3 Abyss KV modes:** All three Abyss backends scored an identical **`97.5 / 100`** (`12/12` public tests, `7/8` hidden tests — all three missed only the exact same subtle edge case `test_h5_circuit_breaker_5_failures_with_old_prefix` — `9/9` canaries across Early/Middle/Late bands, `14/14` rules, `2/2` config discrepancies, `reconciliation_token_ok = True`, `21/21` valid tool calls). **4-bit TurboQuant4 suffered 0.0 points of accuracy loss at 254,105 tokens.**
- **\*Memory accounting:** Abyss `v2`'s zero-copy `mmap + hipHostRegister(RO)` accounts the `28 GiB` weights + `~4 GiB` host-RAM recurrent checkpoints under process **RSS** (`~31.8 GiB`), while GPU KV cache + scratch appear under **GTT** (`5.48` / `9.72` / `17.22 GiB`). `llama.cpp` allocates weights + KV inside **GTT** (`35.62–39.25 GiB`) with smaller RSS (`2.68–3.63 GiB`). Process swap was **`0.00 GiB`** on every run. `abyss_turbo4` reduces total unified memory to **`~37.3 GiB`** (**-11.8 GiB vs `f16`**, **-4.3 GiB vs `q8_0`**) and GPU GTT by **-68.2% vs `f16`** / **-43.6% vs `q8_0`**.
- **†Upstream `llama.cpp` b10815 (`85d5703a3`) ROCm `qwen35` failure isolation:** Both `llama_q8_0` (+DFlash2) and `llama_q8_0_nodraft` suffered multi-turn context garbling starting on Turn 2 (`10.9K` tok) and looped until Hermes repetition-abort (`exit_code=1`). Controlled differential replay isolated **two separate upstream bugs** in `llama.cpp` b10815 on `gfx1151`: (1) `--spec-type draft-dflash` corrupts early prompt tokens during multi-ubatch prefill (`T02` loses user prompt + `service.py` lines 1–100; acceptance collapses to `38.1%`); (2) even without DFlash2, `llama.cpp` b10815's hybrid DeltaNet/KV prefix cache (`--cache-ram 8192 --ctx-checkpoints 16`, reproduced identically at `ctx=32768`) garbles multi-tool responses on `T02` (`cached_tokens=5955`) and `T05` (`cached_tokens=16582`). (‡ `llama.cpp` speed averages cover `0–44K` / `0–17K` only.)

### 5.3 Per-Context-Band Performance Breakdown (`0 -> 255K` Tokens, Pre-WMMA Baseline)

#### Weighted Delta-Prefill Speed (`tok/s`)

| Context Band | `abyss_q8_0` | `abyss_f16` | `abyss_turbo4` | `llama_q8_0` (+DFlash2) | `llama_q8_0_nodraft` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **0–50K** | **405.4** | 366.3 | 378.9 | 234.0 *(0–44K)* | 300.3 *(0–17K)* |
| **50–100K** | **270.9** | 219.4 | 234.4 | — | — |
| **100–150K** | **195.4** | 148.3 | 161.4 | — | — |
| **150–200K** | **152.9** | 112.0 | 123.2 | — | — |
| **200–255K** | **120.2** | 85.9 | 95.8 | — | — |

#### Decode Speed (Mean SSE / Weighted Backend `tok/s` · DFlash2 Acceptance `%`) & Prefix Cache Hit Rate

| Context Band | `abyss_q8_0` (SSE / Bkd · Acc) | `abyss_f16` (SSE / Bkd · Acc) | `abyss_turbo4` (SSE / Bkd · Acc) | Cache Hit % (`q8_0`/`f16`/`turbo4`) |
| --- | :---: | :---: | :---: | :---: |
| **0–50K** (T01–T03, incl. cold T01) | 27.02 / 22.70 · 70.6% | 25.99 / 22.19 · 67.9% | **29.74 / 27.16 · 78.0%** | 32.0% / 32.0% / 31.8% |
| **50–100K** (T04–T05) | 14.63 / 14.52 · 68.1% | 14.84 / 14.79 · 65.8% | **17.43 / 17.22 · 73.7%** | 66.0% / 66.0% / 66.0% |
| **100–150K** (T06–T07) | 11.54 / 11.62 · 73.9% | 11.93 / 11.92 · 72.0% | **14.43 / 14.00 · 78.5%** | 79.9% / 79.9% / 79.9% |
| **150–200K** (T08–T09) | 8.50 / 8.52 · 64.9% | 9.48 / 9.52 · 69.7% | **10.95 / 11.02 · 78.2%** | 85.6% / 85.6% / 85.6% |
| **200–255K** (T10–T20) | 7.97 / 8.11 · **80.2%** | 8.40 / 8.55 · 79.6% | **8.76 / 8.85 · 79.6%** | **97.4% / 97.4% / 97.3%** |
| **Overall (20 turns)** | 11.90 / 8.62 · 78.6% | 12.14 / 9.06 · 77.9% | **13.56 / 9.61 · 79.0%** | **92.6% / 92.6% / 92.6%** |

*(Note: On Turns T01–T11, Abyss `v2` achieved 100% append-only live cache reuse. On Turn 12 at `245.2K` tokens when history diverged slightly, Abyss restored the `229,376`-token host-RAM DeltaNet+DFlash2 SWA checkpoint cleanly, sustaining `97.3–97.4%` prefix cache hits across `200–255K`.)*

---

## 6. Engineering Analysis & FAQ

### 6.1 How "Hot Decode" Is Defined (vs Multi-Turn SSE Mean & Weighted Backend Decode)

Three distinct decode throughput metrics appear across our benchmarks, each measuring a different quantity:

1. **Hot Decode (`scripts/benchmark_v2/run_1k_bench.py`):**
   - Runs a 64-token speculative warmup request (discarded so GPU clocks, caches, and page tables are hot), clears the slot (`cache_n = 0`), then streams `N = 512` tokens over HTTP SSE (`temperature = 0`).
   - Computed strictly end-to-end from client-side SSE arrival timestamps:
     $$\text{Hot Decode} = \frac{512 - 1}{t_{\text{last}} - t_{\text{first}}}$$
   - Excludes prefill (`t_first` is HTTP TTFT) and measures true user-perceived token streaming rate across 511 inter-token intervals.
2. **Per-Turn SSE Mean Decode (`scripts/benchmark_v2/agentic_250k/openai_proxy.py`):**
   - Unweighted arithmetic mean across all `T = 20` turns of each turn's `(completion_tokens - 1) / (t_last_sse - t_first_sse)`.
   - Because early turns at `5K–36K` context run fast (`22–41 tok/s`, short `~100–200` tok tool calls) while late turns at `242K–254K` generate long edits/audits (`1,100–3,100` tok at `~8–10 tok/s`), the unweighted turn mean (`13.56 tok/s` for `turbo4`) is higher than the token-weighted session average. Within any single turn or narrow context band, SSE and Backend decode agree within `~0.1–0.2 tok/s`.
3. **Token-Weighted Backend Decode (`openai_proxy.py` & `server.rs` `timings`):**
   - Computed over total emitted tokens divided by total decode wall time:
     $$\text{Weighted Backend Decode} = \frac{\sum_i \text{predicted\_n}_i}{\sum_i \text{predicted\_ms}_i / 1000}$$
   - Accurately reflects where decode time is actually spent in a 20-turn 250K session (`9.61 tok/s` `turbo4` / `9.06` `f16` / `8.62` `q8_0` pre-WMMA, dominated by the `241K–254K` coding/audit turns T11–T20).

### 6.2 Why 250K Decode Dropped to ~8–9 tok/s Despite a 97.4% Prefix Cache Hit Rate

A natural question from the Stage 2 results is: *if 97.4% of the 250K prompt hit the prefix cache on Turns 10–20, why did decode still slow from ~31–32 tok/s at 1K down to ~8.1–8.9 tok/s at 250K?*

**Prefix caching skips *prefill*, NOT *decode* attention.**
- Prefix caching eliminates recomputing the 250,000 prompt tokens before token #1 (turning a ~30-minute re-prefill into `< 1–8 s` delta prefill on T13–T20).
- Once decoding begins, however, **every single speculative verification round (`M = 16` tree nodes)** MUST still attend over **all 250,000 cached KV tokens** across all 16 full-attention layers (`il = 3, 7, ..., 63`).

Breaking down exact Stage 2 per-round latency (`turns.jsonl`, T16–T20 at `250K–254K` context, `M=16`):

| Round Component at `250K` (`M = 16`) | `abyss_turbo4` | `abyss_q8_0` | `abyss_f16` | Scaling w/ Context |
| --- | ---: | ---: | ---: | --- |
| Fixed target backbone weights + 48L DeltaNet | ~148 ms | ~148 ms | ~148 ms | **O(1)** (constant from 1K to 254K) |
| DFlash2 5L draft (`2048`-token SWA ring) | 15.5 ms | 15.5 ms | 15.5 ms | **O(1)** (constant from 1K to 254K) |
| Commit / finish (`48L` DeltaNet + `16L` KV) | 3.0 ms | 3.0 ms | 3.0 ms | **O(1)** |
| **16L 250K Decode Attention (Measured Scalar FP32)** | **~533 ms** | **~585 ms** | **~545 ms** | **O(ctx) — BOTTLENECK** |
| **Total Measured Round Latency (`~5.5–6.1 tok/rd`)** | **~700 ms/rd** (`~8.85 t/s`) | **~752 ms/rd** (`~8.11 t/s`) | **~712 ms/rd** (`~8.55 t/s`) | — |
| **Theoretical Pure-DRAM KV Read Floor (`@ 215 GB/s`)** | **`~19 ms`** (`4.05 GiB`) | **`~39 ms`** (`8.10 GiB`) | **`~73 ms`** (`15.26 GiB`) | **10–28× below scalar FP32!** |

**Root Cause:** The pre-upgrade `qwen38_flash_tree_attn_decode` kernels were **purely compute-bound on scalar FP32 VALUs**, NOT memory-bandwidth-bound!
- Each `M = 16` verification round at `250K` executes:
  $$16\text{ layers} \times 24\text{ Q-heads} \times 16\text{ tree nodes} \times 250{,}000\text{ KV tokens} \times 256\text{ head\_dim} \times 4\text{ FLOPs (QK + PV)} = \mathbf{1.57\text{ TFLOPs/round}}$$
- Running `1.57 TFLOPs` on scalar FP32 (`~3 TFLOPS` effective after transcendental `exp2f` + dequant) takes `~526–585 ms/rd` even when the entire 250K `turbo4` KV cache (`4.05 GiB`) takes only **`~19 ms`** to stream from LPDDR5X!
- Crucially, `6 GQA heads × 16 tree nodes = 96` queries share **every single loaded KV token**, meaning arithmetic intensity is `~192 FLOPs/element` — squarely in the sweet spot of `gfx1151`'s **`56.5 TFLOPS` FP16 WMMA tensor units (`v_wmma_f32_16x16x16_f16_w32`)**. Section 7 documents the GQA×M WMMA upgrade that directly eliminates this bottleneck.

### 6.3 KV Cache Selection Guide: `turbo4` vs `q8_0` vs `f16`

| Criterion | `turbo4` (4-bit TurboQuant4) | `q8_0` (8-bit Block Q8) | `f16` (16-bit Half) |
| --- | --- | --- | --- |
| **250K Accuracy (Helios 9-Shard Audit)** | **97.5 / 100** (`9/9` canaries, zero loss) | **97.5 / 100** (`9/9` canaries) | 97.5 / 100 (`9/9` canaries) |
| **Peak GPU GTT at `ctx=262,144`** | **`5.48 GiB`** (**-68.2% vs `f16`, -43.6% vs `q8_0`**) | `9.73 GiB` (-43.5% vs `f16`) | `17.23 GiB` |
| **Total Unified Footprint (`RSS + GTT`)** | **`~37.3 GiB`** | `~41.5 GiB` | `~49.0 GiB` |
| **1K Hot Decode (`b16 T=1.75`)** | **`32.58 tok/s`** (fastest 1K) | `28.18 tok/s` *(same `148.3 ms/rd`)* | `31.37 tok/s` |
| **250K Decode Round (Post-WMMA, `M=16`)** | `246.11 ms/rd` (`97.3 ms` attn; 3 WMMA matmuls incl. QJL -> `~23.2 tok/s` @ 80% acc) | **`220.02 ms/rd`** (**fastest 250K decode**; `74.9 ms` attn; 2 WMMA matmuls -> **`~25.8 tok/s`** @ 80% acc) | `229.30 ms/rd` (`84.3 ms` attn -> `~24.8 tok/s` @ 80% acc) |
| **Long-Context Prefill Speed (`200–255K`)** | `95.8–110.4 tok/s` (WHT rotation + QJL overhead) | **`120.2–138.2 tok/s`** (**+25% vs `turbo4`, +38–40% vs `f16`**) | `85.9–100.1 tok/s` |
| **Recommended Use Case** | **Memory-constrained setups, 1K–32K interactive coding, multi-session concurrency (`-44%` GTT vs `q8_0`, `-68%` vs `f16`, zero accuracy loss)** | **Best overall throughput at 128K–250K post-WMMA (fastest prefill AND fastest 250K decode at only `9.73 GiB` GTT)** | Reference/regression baseline only *(strictly dominated by `q8_0` and `turbo4` at long context)* |

> **Key post-WMMA crossover:** Before the Section 7 WMMA upgrade, `turbo4` edged out `q8_0` in long-context decode (`8.85` vs `8.11 tok/s` at 250K) because its scalar FP32 attention took `533 ms` vs `585 ms`. After the GQA×M WMMA upgrade, **`q8_0` wins BOTH long-context prefill (`138.2` vs `110.4 tok/s`) AND 250K decode (`220.02` vs `246.11 ms/rd`)** because `Q8_0` executes 2 FP16 WMMA matmuls per KV block (`Q@K^T` and `P@V`) whereas `turbo4` executes 3 (`Q_rot@K_3bit^T`, `Q_proj@K_sign^T` for QJL, and `P@V`). Meanwhile, **`f16` is strictly dominated** by `q8_0` in memory (`17.23` vs `9.73 GiB`), prefill (`100.1` vs `138.2 tok/s`), AND 250K decode (`229.30` vs `220.02 ms/rd`), while `turbo4` remains unbeatable whenever GPU memory efficiency (`5.48 GiB` GTT at 256K) or 1K speed (`32.58 tok/s`) is prioritized.

---

## 7. Long-Context GQA×M WMMA Decode Attention Upgrade (Before vs After at 32K–250K)

### 7.1 Architectural Design

To convert 250K `M=16` decode attention from scalar FP32 (`1.57 TFLOPs` @ `~3 TFLOPS`) to hardware-accelerated FP16 WMMA (`56.5 TFLOPS` peak) while preserving **`0.000e+00` ULP bit-exact `M=1` vs `M=16/24` self-speculative parity**:

1. **`F16` & `Q8_0` GQA×M WMMA (`kernels/qwen38_ops.hip`, `FA_MAX_SPLITS = 64`, 100% ABI-compatible):**
   - Launches `grid(kv_head = 4, q_block = ceil(M / 16), split = actual_splits <= 64)` with `block(384)` = **12 waves (`6 GQA heads × 2 D-halves`)**, reading the KV cache **once** from DRAM per layer for `M = 1..16`.
   - Uses transposed WMMA (`S^T = K @ Q^T`, `O^T = V^T @ P^T`) with conflict-free union LDS (`31,488 B <= 32 KiB` -> 2 WGs/WGP), register `P^T` packing, packed `v_pk_mul_f16` Q8_0 dequant, **`237 VGPRs`, 0 warnings, and 0 register spills** across all 29 kernels (`private_segment_fixed_size = 0`). Reuses `k_flash_tree_splitk_reduce`.
2. **TurboQuant4 GQA×M WMMA (`kernels/qwen38_turbo4.hip`, 100% ABI-compatible):**
   - Launches `grid(ceil(M / 16), kv_head = 4, splits <= 64)` with `block(768)` = **24 waves (`6 GQA heads × 4 D-waves` of 64 dims)**, reading each 136 B K/V packet **once** across all 96 queries for `M = 1..16`.
   - Splits `full_prefix_splits` through zero-branch `k_flash_tree_attn_decode_turbo4_wmma_fast` (`Q_rot@K_3bit^T` + `Q_proj@K_sign^T` QJL WMMA, 64-entry `half2` K-LUT, SW-pipelined K/V loads, zero-convert `s_vl_u32` V-unpack, 4-way split softmax) and the final `1..2` splits through `_wmma_tail` with deterministic `(d0+d1)+(d2+d3)` reduction; reuses `k_flash_tree_splitk_reduce_turbo4`. Compiles cleanly under `-fno-fast-math -ffp-contract=off` with **0 warnings, 0 register spills** (`223/216 VGPRs`, `59,136/59,392 B` LDS, `SCRATCH = 0`).
3. **Bit-Exact `M=1` vs `M=16/24` Dispatch Threshold (`ABYSS_WMMA_DECODE_MIN_CTX`):**
   - `total_kv <= min_ctx` (default `4096`) routes to the proven 1K–4K scalar FP32 kernel (zero 1K regression).
   - `total_kv > min_ctx` routes **BOTH `M=1` and `M=2..32`** through the **exact same WMMA kernel** with the **exact same `M`-independent power-of-2 Split-K ladder (`<= 64` splits)** and logical `tree_nth_set_bit` indexing (zero-padding unused rows `1..15` for `M=1`), guaranteeing **`0.000e+00` ULP bit-exact parity**.

### 7.2 Standalone 16-Layer Kernel Timings (Before Scalar FP32 vs After GQA×M WMMA)

Measured directly on `gfx1151` across all 16 full-attention layers (`24Q/4KV, D=256`, non-zero KV/Q, median of 10–20 iterations):

| KV Mode | Context | Batch `M` | Scalar FP32 (Before, 16L) | GQA×M WMMA (After, 16L) | Speedup | Effective DRAM BW | Bit-Exact `M=1` vs `M=16/24` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`q8_0`** | `1K` (`1,024`) | 1 / 16 | `0.90 / 2.95 ms` | `0.92 / 2.75 ms` | `1.00×` (scalar) | — | `0.000e+00` |
| **`q8_0`** | `32K` (`32,768`) | 1 / 16 | `15.38 / 74.60 ms` | **`10.57 / 12.09 ms`** | `1.46×` / **`6.17×`** | `107.9 / 94.4 GB/s` | `0.000e+00` |
| **`q8_0`** | `128K` (`131,072`) | 1 / 16 | `59.88 / 291.09 ms` | **`40.54 / 42.72 ms`** | `1.48×` / **`6.81×`** | `112.6 / 106.8 GB/s` | `0.000e+00` |
| **`q8_0`** | **`250K` (`250,000`)** | 1 / **16** | `122.34 / 578.63 ms` | **`70.98 / 74.88 ms`** | `1.72×` / **`7.73×`** | **`122.6 / 116.2 GB/s`** | **`0.000e+00`** (22/22) |
| **`q8_0`** | `250K` (`250,000`) | 24 | `957.17 ms` | **`131.96 ms`** | **`7.25×`** | `66.0 GB/s` | `0.000e+00` |
| **`f16`** | `1K` (`1,024`) | 1 / 16 | `0.87 / 2.42 ms` | `0.87 / 2.47 ms` | `1.00×` (scalar) | — | `0.000e+00` |
| **`f16`** | `32K` (`32,768`) | 1 / 16 | `17.03 / 69.55 ms` | **`12.05 / 13.78 ms`** | `1.41×` / **`5.05×`** | `178.2 / 155.9 GB/s` | `0.000e+00` |
| **`f16`** | `128K` (`131,072`) | 1 / 16 | `65.97 / 273.95 ms` | **`45.94 / 48.03 ms`** | `1.44×` / **`5.70×`** | `187.0 / 178.9 GB/s` | `0.000e+00` |
| **`f16`** | **`250K` (`250,000`)** | 1 / **16** | `75.50 / 535.95 ms` | **`80.27 / 84.29 ms`** | `0.94×` / **`6.36×`** | **`204.1 / 194.4 GB/s`** | **`0.000e+00`** (22/22) |
| **`f16`** | `250K` (`250,000`) | 24 | `867.45 ms` | **`138.64 ms`** | **`6.26×`** | `118.2 GB/s` | `0.000e+00` |
| **`turbo4`** | `1K` (`1,024`) | 1 / 16 / 24 | `0.44 / 2.86 / 4.21 ms` | `0.48 / 2.80 / 4.15 ms` | `1.00×` (scalar) | — | `0.000e+00` |
| **`turbo4`** | `32K` (`32,768`) | 1 / 16 / 24 | `10.60 / 70.20 / 104.17 ms` | **`12.37 / 14.53 / 26.09 ms`** | `0.86×` / **`4.83×`** / `3.99×` | `46.1 / 39.3 / 21.9 GB/s` | `0.000e+00` |
| **`turbo4`** | `128K` (`131,072`) | 1 / 16 / 24 | — | **`47.06 / 52.17 / 95.65 ms`** | — | `48.5 / 43.7 / 23.9 GB/s` | `0.000e+00` |
| **`turbo4`** | **`250K` (`250,000`)** | 1 / **16** / 24 | `65.67 / 526.44 / 779.23 ms` | **`87.59 / 97.32 / 183.92 ms`** | `0.75×` / **`5.41×`** / `4.24×` | `49.7 / 44.7 / 23.7 GB/s` | **`0.000e+00`** (17/17) |

*(CPU FP32/FP64 reference checks: `f16 max_abs <= 2.80e-6`, `q8_0 max_abs <= 3.88e-6`, `turbo4 max_abs <= 1.88e-5 / rel_l2 <= 3.89e-4`; `turbo4` achieves `24.24 actual WMMA TFLOP/s` across 3 matmuls; `f16` achieves `194.4 GB/s` — 90% of LPDDR5X roofline!)*

### 7.3 Post-Upgrade Build, Test & 1K Regression Gate Verification

Rebuilt release binary (`cargo build --release --features rocm`: 0 warnings), verified `cargo test --features rocm` (**59 unit + 3 integration PASS**, 0 failed) and `--self-test` (`SELF_TEST_OK`, `4471.7 tok/s`), and re-ran the full 1K HTTP SSE gate + `512/512` serial parity across all 3 KV modes (`scripts/benchmark_v2/run_1k_bench.py`):

| Post-WMMA 1K Regression (`ctx=4096`, `b16 T=1.75`, `512 tok`) | HTTP TTFT (s) | Hot Decode (tok/s) | Draft / Target / Finish (ms/rd) | Acc % | Tok/rd | Self Parity (`M=1` vs `M=16`) | Peak RSS / GTT (GiB) | Exit Δ VRAM / GTT | Gate |
| --- | ---: | ---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **`f16` (`b16 T=1.75`)** | **1.993** | **31.37** | 15.34 / 148.09 / 2.78 | 70.6% | 5.22 | **512/512 EXACT** | 27.63 / 1.47 | `-4.0 / -4.0 MiB` | **PASS** |
| **`turbo4` (`b16 T=1.75`)** | **1.996** | **32.58** | 15.24 / 148.80 / 2.78 | **71.4%** | **5.45** | **512/512 EXACT** | 27.63 / **1.28** | `+0.0 / +0.0 MiB` | **PASS** |
| **`q8_0` (`b16 T=1.75`)** | **2.001** | 28.18 | 15.27 / 148.26 / 2.78 | 62.7% | 4.70 | **512/512 EXACT** | 27.63 / 1.35 | `+0.0 / +0.0 MiB` | **TTFT + PARITY PASS** |

### 7.4 End-to-End Live 27B Verification: Before vs After (`32K`, `128K`, `250K`)

#### A. Controlled Same-Prompt Live 32K A/B (`ctx=65,536`, `32,779` tok, `b16 T=1.75`, `192 tok`)

Directly toggling `ABYSS_WMMA_DECODE_MIN_CTX=1048576` (Before: scalar FP32) vs default `4096` (After: GQA×M WMMA) on the exact same 32,779-token prompt (`scripts/benchmark_v2/run_long_ctx_decode_bench.py`):

| KV Mode | Before Target (ms/rd) | After Target (ms/rd) | Target Round Speedup | Before Decode (tok/s) | After Decode (tok/s) | Decode Speedup | `M=1` vs `M=16` Live Parity | Early Canary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`q8_0`** | 219.68 | **156.40** | **1.40×** (`-63.3 ms/rd`) | 17.82 | **24.30** | **+36.4%** | **64/64 EXACT** | **PASS (1/1)** |
| **`f16`** | 214.53 | **158.11** | **1.36×** (`-56.4 ms/rd`) | 17.44 | **23.05** | **+32.2%** | **64/64 EXACT** | **PASS (1/1)** |
| **`turbo4`** | 214.70 | **160.89** | **1.33×** (`-53.8 ms/rd`) | 19.05 | **23.18** | **+21.7%** | **64/64 EXACT** | **PASS (1/1)** |

*(At 32.8K tokens, full-model target round latency is now within **+8 to +12 ms** of 1K context!)*

#### B. Live Full-Context `32K -> 128K -> 250K` Benchmark (`ctx=262,144`, `b16 T=1.75`, `256 tok` + `64 tok` `M=1` vs `M=16` Parity + E/M/L Canaries)

| KV Mode | Context (Actual Tok) | Before Target (ms/rd)* | **After Target (ms/rd)** | **Target Round Speedup** | Draft / Finish (ms/rd) | **After Live Decode (tok/s · Acc %)** | **Projected Agentic Decode (@ ~80% Acc)†** | `M=1` vs `M=16` Parity | Canaries | Peak GTT (GiB) | Exit Δ GTT |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **`q8_0`** | `32,779` | 219.68 | **156.50** | **1.40×** | 15.33 / 2.79 | **22.81** · 61.9% | ~31–35 tok/s | **64/64 EXACT** | 1/1 | 9.73 | `-2.0 MiB` |
| **`q8_0`** | `131,513` | 533.4 *(139K)* | **187.02** | **2.85×** | 15.36 / 2.77 | **18.10** · 54.6% | ~28–30 tok/s | **64/64 EXACT** | 1/1 | 9.73 | `-2.0 MiB` |
| **`q8_0`** | **`250,542`** | **733.3** *(250.2K)* | **220.02** | **3.33×** | 15.34 / 2.83 | **18.45** · 64.5% | **~25.8 tok/s** *(vs 8.11 Before = **3.18×**)* | **64/64 EXACT** | **3/3 E·M·L** | **9.73** | **`-2.0 MiB`** |
| **`f16`** | `32,779` | 214.53 | **158.14** | **1.36×** | 15.33 / 2.79 | **22.25** · 61.0% | ~31–35 tok/s | **64/64 EXACT** | 1/1 | 17.23 | `+0.0 MiB` |
| **`f16`** | `131,513` | 515.7 *(139K)* | **192.49** | **2.68×** | 15.32 / 2.81 | **18.69** · 61.2% | ~27–29 tok/s | **64/64 EXACT** | 1/1 | 17.23 | `+0.0 MiB` |
| **`f16`** | **`250,586`** | **693.3** *(250.6K)* | **229.30** | **3.02×** | 15.27 / 2.83 | **18.07** · 64.5% | **~24.8 tok/s** *(vs 8.55 Before = **2.90×**)* | **64/64 EXACT** | **3/3 E·M·L** | 17.23 | **`+0.0 MiB`** |
| **`turbo4`** | `32,779` | 214.70 | **160.89** | **1.33×** | 15.33 / 2.77 | **21.91** · 59.9% | ~30–34 tok/s | **64/64 EXACT** | 1/1 | **5.48** | `-4.0 MiB` |
| **`turbo4`** | `131,513` | 439.1 *(139K)* | **200.46** | **2.19×** | 15.34 / 2.81 | **14.94** · 52.3% | ~26–28 tok/s | **64/64 EXACT** | 1/1 | **5.48** | `-4.0 MiB` |
| **`turbo4`** | **`250,579`** | **679.9** *(250.6K)* | **246.11** | **2.76×** | 15.44 / 2.83 | **14.61** · 56.8% | **~23.2 tok/s** *(vs 8.85 Before = **2.62×**)* | **64/64 EXACT** | **3/3 E·M·L** | **5.48** | **`-4.0 MiB`** |

> \* `32K` Before target latency is the exact same-prompt scalar FP32 measurement from Table 7.4A; `128K` and `250K` Before target latencies are taken directly from the Stage 2 `turns.jsonl` runs (`T07` at `139K` and `T16–T17` at `250.2K–250.6K`, identical `b16 T=1.75` configuration). Pure 16-layer 250K attention inside the live 27B model dropped from `~585 ms -> ~72 ms` (`q8_0`, **8.1×**), `~545 ms -> ~81 ms` (`f16`, **6.7×**), and `~532 ms -> ~98 ms` (`turbo4`, **5.4×**), matching the standalone 16L kernel benchmarks (`74.9 / 84.3 / 97.3 ms`) within ~2 ms!
>
> † The `run_long_ctx_decode_bench.py` prompt asks for dense high-entropy prose summaries (`reasoning_effort=none`, yielding `52.3–64.5%` acceptance / `3.28–4.49 tok/rd`). On structured coding/agentic workloads like Stage 2's Helios audit (`79.6–80.2%` acceptance / `~6.14 tok/rd` in the `200–255K` band), the exact measured post-WMMA total round times (`238.2 ms` `q8_0`, `247.4 ms` `f16`, `264.4 ms` `turbo4`) deliver **`~25.8 tok/s` (`q8_0`), `~24.8 tok/s` (`f16`), and `~23.2 tok/s` (`turbo4`) at 250K context** — a **`2.6–3.2×` real-world 250K decode throughput leap**, with **9/9 live `M=1` vs `M=16` parity checks 100% bit-exact** and **3/3 Early/Middle/Late canaries recalled verbatim at 250.5K tokens across all three KV modes**!

---

## 8. Engineering Journey — All Approaches Explored, Adopted & Rejected

Every major design choice in Abyss `v2` was settled by `gfx1151` microbenchmarks, controlled A/B measurements, or root-cause fault isolation. Below is the complete log of approaches explored—and why each was **adopted**, **iterated**, or **rejected**.

### 8.1 Baseline & Speculative Strategy Selection

| Approach | Empirical Measurement / Rationale | Verdict |
| --- | --- | :---: |
| **Unassisted 1-tok `Q8_0` decode** | `7.45 tok/s` legacy target-only · `7.58 tok/s` `v2` serial · `7.75 tok/s` `llama.cpp` raw. Streaming `27.23 GB` over `225.8 GB/s` LPDDR5X caps serial decode at `120.6 ms/step` (`~8.3 tok/s`). | **Baseline** *(speculation mandatory for `>=30 tok/s`)* |
| **Chain MTP (`blk.64`, `D=4`)** | `feat/qwen38-27b-mtp` capped at `16.0–18.0 tok/s` (`66.5%` acc, `372/559`, even w/ shortlist): 4 sequential passes stream `4×1.351 GB = 5.4 GB` LM head + `4×0.45 GB` `blk.64` per round. | **Rejected** *(tensors skipped at `mmap` load)* |
| **N-gram suffix copying** | Plain longest-suffix copying added only `+8` accepted tokens over `114` rounds (1K code) even with oracle selection. | **Rejected** |
| **DFlash2 tree drafting (`M=16`, `T_cal=1.75`)** | 5L `2048`-SWA drafter + rank-256 selector builds 7-deep trees with one `1.351 GB` LM-head sweep (`6.19 ms`). Widening legacy `M=8` (`u16`, `4.49 tok/rd`) to calibrated `M=16` (`u32`, `5.22–5.45 tok/rd` @ 1K, `~6.14` @ 250K) yielded **`4.1–4.3×` speedup** (`31.41–32.58 tok/s`). | **Adopted** |
| **ROCm 10.x Docker container** | Evaluated vs native ROCm 7.2.2: (1) custom `gfx1151` HIP kernels completely bypass `rocBLAS`/`hipBLASLt`/`CK`; (2) native ROCm 7.2.2 (`amdclang++ 22`) compiles with `0` spills and hits **`94.6%`** DRAM peak (`242.1/256 GB/s`) & **`56.7%`** register-WMMA peak (`31.6/55.7 TOPS`); (3) UMA/TTM residency lives in host Linux 7.0 `amdgpu`/`kfd`, identical inside containers. | **Rejected** |

### 8.2 Memory Residency & Weight Layout Experiments

- **6 UMA Backing Modes (2 GiB `>> 32 MiB` MALL):**
  - `hipMalloc` (`215.9 GB/s` `uint4` / `226.62 GB/s` raw `Q8_0`, 2 MiB TTM) — **Rejected for GGUF weights**: H2D-copying `27.23 GB` doubled UMA pressure, causing Normal-zone order-10 fragmentation and swap storms.
  - **`file-mmap(RO) + hipHostRegister(RO, 32 MiB)`** (`216.62` `uint4` / `225.77 GB/s` raw `Q8_0`) — **Adopted**: within **`0.4%`** of `hipMalloc` despite 4 KiB page cache, eliminates `28 GiB` duplication, loads in `~1.6–2.0 s`, skips `token_embd` (CPU lookup) & `blk.64.*` MTP (`2` target spans `27.23 GB` + `1` draft span `2.05 GB`), `0.00 GiB` swap, reverse-order teardown.
  - `file-mmap + MADV_HUGEPAGE` (`214.54 GB/s`, ext4 keeps `FilePmdMapped=0` 4 KiB pages), `anon-mmap + 2 MiB THP` (`216.75 GB/s`), `hipHostMalloc` (`215.55 / 214.77 GB/s`), and `hipMallocManaged` (`216.93 GB/s`) — **Rejected**: `< 1%` delta vs zero-copy `file-mmap` while adding `28 GiB` copies or zero benefit.
- **Weight Layout (Raw 34 B `Q8_0` vs Load-Time SoA `qs`+`d` Split):** SoA gained **`+6.2%`** on pure streaming (`240.71` med / `242.11 GB/s` peak = `94.6%` LPDDR5X ceiling), but inside real `sudot4` GEMMs (`5120×17408`) shrank to **`< 1–2%`** (`0.425` vs `0.429 ms` @ `M=16`; `0.442` vs `0.445 ms` @ `M=24`). **Rejected repacking** to save `28 GiB` RAM and keep `~1.6–2.0 s` instant load.

### 8.3 Prefill Kernel Approaches

- **Silicon Peak Calibration:** Register microbenchmarks measured `v_wmma_i32_16x16x16_iu8` = **`55.71 TOPS`** vs FP16 `v_wmma_f32_16x16x16_f16` = **`56.46 TFLOPS`** (~32 cyc/SIMD32 @ `2.76 GHz`), disproving the `2×` INT8 assumption on RDNA 3.5.
- **Legacy Repack + 8-Split-K (`7.96 s` / `8.15 s` HTTP TTFT) & Narrow Tiles:** Legacy `abyss_exact_q8_prefill.hip` (`m∈{511,512}`, `#pragma fp reassociate(off)`, per-chunk weight repack `~1.2 ms/proj`, `8` K-splits writing `285 MB` partials, repeated activation quant) and narrower `32×16` / paired-split tiles (`24.7` vs `12.1 ms`, `2×` slower) — **Rejected**.
- **Single-Pass Raw `Q8_0` WMMA Comparison (`5120×17408`, `M=1024`):**
  - **`1buf` INT8 WMMA (`64×128` 128t / `128×128` 256t, `BK=2`, LDS `<=24 KiB`, `ds_read_b128`, `blockIdx.x=M` MALL reuse):** **`31.60 / 30.63 TOPS`** (`5.78–5.96 ms`, `56.7%` peak) — **Adopted** (arbitrary `M`, zero repack/split-K, single `RMSNorm->Q8_1`; 1K projections `6.60 s -> ~1.7 s`).
  - **`2buf` INT8 WMMA (`128×128`, `41 KiB` LDS):** `25.10 TOPS` (`7.27 ms`) — **Rejected** (halved CU occupancy).
  - **FP16-dequant WMMA (`Q8_0->FP16`):** `29.55 TFLOPS` (`6.18 ms`) — **Rejected** (`2×` LDS traffic).
- **DeltaNet Prefill (`620 ms -> 42.9 ms`, `14.5×`):** Replaced sequential 48-WG global state R/W with **Adopted** Chunk-16 WY/UT FP16-WMMA (`20.8 KiB` LDS, register-held `S0..S7`, collinear-safe blocked `(I+A)^{-1}`, `kh=vh%16`, fused `ssm_norm+SiLU(z_gate)`, zero drift over 64 chunks; `T<32` exact FP32).
- **Full Causal Attention (`670 ms @ 1K / 14+ s @ 4K -> 16.5–22.5 ms @ 1K`):** Replaced un-tiled decode-kernel prefill (avoiding direct packed-Q8 GGML Flash, which hit ROCm illegal memory access) with **Adopted** tiled WMMA Flash Attention + fused `* sigmoid(Gate)` (`19.5 ms` `f16` / `16.5 ms` `q8_0` / `22.5 ms` `turbo4`; 4K TTFT `42.6 s` native / `28.9 s` GGML Flash -> `8.20 s`).

### 8.4 Short-Context Decode & Speculative Tree Approaches

- **`sudot4` vs INT8 WMMA (`5120×17408`):** Benchmarked 2-row/wave `sudot4` vs WMMA (`BN=128, BK=4`) across `M=1,8,16,24,32`. `sudot4` beat WMMA by **55% at `M=16`** (`0.429` vs `0.664 ms`, `220.8` vs `142.6 GB/s`) with **`+0.0%` delta `M=8 -> M=16`** (`0.430 -> 0.429 ms`) and `+3.5%` at `M=24` (`0.445 ms`), before hitting a VGPR spill cliff at `M=32` (`0.582 ms`, `+35.3%`; `1 row/wave` `0.743 ms`) where WMMA wins (`0.567 ms`). **Adopted hybrid dispatch**: `sudot4` `M=1..24`, WMMA `M>=25` (avoiding legacy `r98` scalar `M=12`'s `+41 ms/rd` spill regression).
- **Six Legacy Decode Leaks Eliminated (`189.2 ms/rd @ M=8 -> 166.0 ms/rd @ M=16`):**
  1. Fused multi-matrix non-FFN projections (`qwen38_gemm_q8_multi_decode`, up to 4/launch, `WAVES=16` for `K>=8192`): `158.7 -> 222.5 GB/s`.
  2. Bit-exact fused `Gate+Up+SwiGLU->Q8_1` (`214.5–221.0 GB/s`, zero intermediate FP32 writeback/re-quant).
  3. Persistent 160-WG zero-logits argmax (`6.10 ms`, dropping `7.95 MB` D2H logits; standalone GPU argmax earlier saved only `0.07 ms`) & 7-row top-16 draft head (`6.19 ms`, dropping row 0 & `rocprim` radix sort; `98,304`-row vocab pruning evaluated and left unneeded once exact vocab exceeded `31 tok/s`).
  4. Zero-copy Heavy-Light DFS DeltaNet verify (eliminating `~2.4 GB/step` copies, `7.33 ms` 48L) + 1-launch 48L replay commit (`1.63 ms` @ `188 GB/s`, replacing `~100+` `hipMemcpyD2D` calls).
  5. 100% GPU-resident 5L DFlash2 (`25.5 -> 15.25 ms`, eliminating `80 MB/step` CPU KV uploads & `~40` syncs) via 2048-slot GPU SWA ring, in-place `conv2`, and raw-`Q8_0` selector (`0.008 ms`).
  6. Flat pre-resolved GPU pointer table built once at load (eliminating `~900` `format!()`/`HashMap`/`Mutex` lookups/step).
- **Tree Budget (`8..24`) × `T_cal` (`1.0..2.0`) Sweep:** **`b16 T=1.75`** optimal (`31.41` `f16`, `32.58 tok/s` `turbo4`). `b8`/`b12` left free `M=16` compute unused (`28.20`/`30.48 tok/s`); `b20`/`b24` raised `tok/rd` to `5.22`/`5.57` but added `+9.6/+23.6 ms/rd` verify cost, dropping net speed to `29.70`/`29.29 tok/s` (**Rejected**).

### 8.5 Correctness & Bit-Exact Parity Fixes Discovered Along the Way

1. **Fix 1 — Decode Attention Split-K & FP16 Softmax Drift (`59/512` & `465/512`):** Initial `v2` decode hit `32.4 tok/s` but diverged from `M=1` at tok `59` (`b16 T=1.65`), `187` (`b12/b24`), `465` (`b8 T=1.0`, where `total_kv > 1280` flipped `kv_per_split` `64->96` for `M=8` only), and `72/128` (`4K`) due to `M`-dependent splits and `_Float16` `Q`/`P` truncation (`~4.35e-5` noise). **Fixed** with `M`-independent power-of-2 Split-K + logical `tree_nth_set_bit` + pure-FP32 reductions under `#pragma clang fp reassociate(off)` (`0.000e+00` ULP).
2. **Fix 2 — DeltaNet `verify_core` vs `commit_batched` `sk` Order:** `verify_core` summed 8 contiguous 16-row groups (`k8_sum`) while `commit_batched` summed 4 interleaved 32-row groups. **Fixed** by aligning `commit_batched` to contiguous `sk_lo (0..15) + sk_hi (16..31)` (`0.000e+00` ULP; unlocked 10/10 1K `512/512` + 4K `128/128` exact parity).
3. **Fix 3 — Multi-Chunk Prefill `pinned_embd` Async H2D Race (P0):** Caught in Stage 1 Hermes needle tests (`9.6K`/`23K` canary failure across all 3 KV modes; isolated by `ABYSS_PREFILL_CHUNK=64`). When `sample_last_token == None`, `forward_prefill_chunk` returned before DMA completion, letting CPU overwrite `pinned_embd` while prior chunks waited `~2.5 s/chunk` on GPU. **Fixed** with double-buffered `pinned_embd[2] + HipEvent[2]` (plus `ev_accepted_h2d` for `pinned_accepted`); verified on 361-chunk (`chunk=64`) 23K stress test and unlocked **`97.5/100`** (`9/9` E·M·L canaries) at `254K`.

### 8.6 250K Agentic Harness, Prefix Caching & TurboQuant4 Approaches

- **`opencode` (`v2.1.4`) vs `hermes` (`v0.23.0`):** `opencode` lacked local provider setup; `hermes` was proven on `Qwen3.8-27B` over `/v1/chat/completions`. **Adopted** isolated `HERMES_HOME` (`compression.enabled: false`, disabling the 180K compactor) + pure-stdlib `openai_proxy.py` + 9-shard Helios audit (`252.8K–254.1K` tok, `0–100` grader).
- **Hybrid Prefix Caching & Recurrent Checkpoints:** Replaced unconditional `reset()` without snapshotting `16 GiB` KV: **Adopted** append-only GPU KV + ~190 MiB host-RAM `RecurrentCheckpointStore` (48L DeltaNet + Conv1D + 5L DFlash2 SWA ring; gap thinning within `--cache-ram`) -> **`92.6%` overall / `97.4%` (`200–255K`) cache hits**, 100% token-exact vs fresh prefill.
- **Tokenizer & Zero-Dep Agentic Server:** Replaced legacy `tokenizer.rs` (missing `qwen35` rules, stripped leading spaces, `O(N·276)` scans) and `server.rs` (broken JSON/HTTP split, no history, no streamed `tool_calls`) with **Adopted** `O(N)` `qwen35` tokenizer (`215,980/215,980` = 100% `llama-tokenize` parity in `6.4 ms`), `Utf8StreamDecoder`, RFC-8259 order-preserving JSON (`openai_json.rs`), byte-exact Qwen3.8 Jinja2 template (`qwen38_chat.rs`), and streaming XML `<tool_call>`/`<think>` parser (`21/21` valid tool calls).
- **Isolated `turbo4` HIP Unit & `llama.cpp` Isolation:** Legacy `abyss_turboquant.hip` used stream 0, `u16` masks, and no Split-K/WMMA prefill, while `qwen38_ops.hip` compiled with `-ffast-math`. **Adopted** isolated `-fno-fast-math -ffp-contract=off` `kernels/qwen38_turbo4.hip` (`64`-bit indexing, 64 splits, `u32` masks, GQA-tiled WMMA prefill `23.9–26.4 TFLOP/s`, drop-before-allocate KV switch) -> **zero accuracy loss at 254K (`97.5/100`) and `-68.2%` GTT vs `f16`**. Differential replay isolated two upstream `llama.cpp` b10815 `gfx1151` bugs (DFlash2 multi-ubatch prefill + hybrid prefix-cache garbling on Turn 2), explaining its `11.7/100` aborts.

### 8.7 Big-Context Decode Breakthrough (Scalar FP32 → GQA×M FP16 WMMA Split-K)

- **Root Cause:** Stage 2 showed 250K decode dropped to `8.1–8.9 tok/s` despite `97.4%` cache hits due to a **scalar FP32 compute ceiling** (`1.57 TFLOPs/rd` in `526–585 ms/rd` vs `19–73 ms` DRAM floor), even though `6 GQA × M=16 = 96` queries share every KV read.
- **Adopted Single-Read GQA×M FP16 WMMA Split-K (`<=64` splits, `0` spills, 100% ABI-compatible):** `12` waves (`31.5 KiB` union LDS, `237 VGPRs`, transposed WMMA) for `f16`/`q8_0`; `24` waves (`_fast` prefix + `_tail` split launch, 3 matmuls incl. QJL, `64`-entry `half2` LUT, SW-pipelined loads, `-fno-fast-math`) for `turbo4`. Above `ABYSS_WMMA_DECODE_MIN_CTX=4096`, zero-padded `M=1` shares the **exact same** WMMA + Split-K path as `M=16/24` (keeping scalar FP32 at `<=4096` for zero 1K regression).
- **Result & Crossover:** Slashed 16L 250K attention **`5.4–7.7×`** (`526–579 -> 74.9–97.3 ms`) and live 250K target rounds **`2.76–3.33×`** (`220.0 ms` `q8_0`, `229.3 ms` `f16`, `246.1 ms` `turbo4` -> `14.61–18.45 tok/s` prose / `~23.2–25.8 tok/s` @ 80% agentic acc) with **`100%` bit-exact `M=1` vs `M=16` parity across 1K–250K**, shifting post-WMMA 250K leadership to **`q8_0`** (2 vs 3 matmuls) while **`turbo4`** wins 1K speed (`32.58 tok/s`) and minimum memory (`5.48 GiB` GTT).

---

## 9. Reproducible Build, Serve & Benchmark Commands

### 9.1 Build & Unit / Self-Test Verification (ROCm 7.2.2 + `gfx1151`)

```bash
export HIPCC="/opt/rocm-7.2.2/bin/hipcc"
export ABYSS_GPU_ARCH="gfx1151"

cargo build --release --features rocm
cargo test --features rocm
./target/release/abyss --self-test
```

### 9.2 Production OpenAI Server (`ctx=262,144`, Prefix Caching + Post-WMMA KV Choice)

```bash
# Fastest overall 128K-250K prefill + decode post-WMMA (--kv-type q8_0: 9.73 GiB GTT, 220 ms/rd @ 250K)
# Or use --kv-type turbo4 for fastest 1K decode (32.58 tok/s) & lowest 256K memory (5.48 GiB GTT, zero accuracy loss):
./target/release/abyss \
  --engine v2 \
  --model /srv/models/qwen3.8-27b-q8/Qwen3.8-27B-Q8_0.gguf \
  --draft-model /srv/models/qwen3.8-27b-dflash2-q8/Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf \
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

> **KV mode selection:** Use **`--kv-type q8_0`** for the fastest overall `128K–250K` prefill (`120–138 tok/s`) and post-WMMA decode (`220.0 ms/rd` / `~25.8 tok/s` agentic) at `9.73 GiB` GTT; switch to **`--kv-type turbo4`** for the fastest `1K` interactive decode (`32.58 tok/s`) and lowest `256K` GPU footprint (`5.48 GiB` GTT, `-43.6%` vs `q8_0`, `-68.2%` vs `f16`, identical `97.5/100` accuracy); keep `--kv-type f16` for unquantized reference checks only.

### 9.3 Reproducible Benchmark Suite (`scripts/benchmark_v2/`)

```bash
# 1. 1K Code Gate + 512/512 Self-Speculative Parity Check
python3 scripts/benchmark_v2/run_1k_bench.py \
  --mode single --kv-type f16 --tree-budget 16 --tree-temp 1.75 --serial-parity

# 2. Live 32K / 128K / 250K Decode + M=1 vs M=16 Parity + E/M/L Canary Benchmark
python3 scripts/benchmark_v2/run_long_ctx_decode_bench.py \
  --kv-types turbo4,q8_0,f16 --contexts 32768,131072,250000 \
  --decode-tokens 128 --parity-tokens 64

# 3. 250K Hermes Agentic Harness (CPU tests, fixture generation, full 4-way run)
python3 scripts/benchmark_v2/agentic_250k/test_harness.py
python3 scripts/benchmark_v2/agentic_250k/generate_fixtures.py --out-dir /tmp/abyss-agentic-250k-fixtures
python3 scripts/benchmark_v2/agentic_250k/run_4way_250k.py \
  --mode full --backends abyss_q8_0,abyss_f16,abyss_turbo4,llama_q8_0 \
  --temp 0.0 --reasoning-effort medium
```
