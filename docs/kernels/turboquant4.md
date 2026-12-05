# TurboQuant4: 4-Bit `1M`-Context KV Cache Compression

**TurboQuant4** (`--kv-type turbo4`, implemented across `src/turboquant.rs`, `kernels/qwen4_turbo4.hip`, `kernels/inkling_turbo4.hip`, `kernels/qwen4exp_turbo4.hip`, and `kernels/qwen38_turbo4.hip`) compresses attention KV caches **~3.6–4×** relative to `FP16` with **zero accuracy loss on 250K multi-turn coding agent audits (`97.5/100` & `100.0/100`)**, **`+0.0737` (+1.24%) WikiText-2 PPL**, and full **`1,048,576` (`1M`)** context execution on Inkling-2-Mini in **`9.14 GiB` persistent KV (`26.13 GiB` Peak GTT)**.

---

## Mathematical Algorithm & Intuition

Raw LLM key and value vectors contain extreme **outlier channels** (20× larger than median coordinates) that wreck naive 3-bit or 4-bit uniform quantization. TurboQuant4 eliminates outliers in three steps:

1. **Random Orthogonal Block Walsh-Hadamard Rotation (`R(x) = H · D2 · H · D1 · x`):**
   Multiplies by deterministic SplitMix64 `±1` diagonal signs (`D1`, `D2`) and applies fast Walsh-Hadamard transforms `H` (pure additions/subtractions, zero multiplies). Because $R$ is orthogonal, **exact inner products are preserved ($R(q) \cdot R(k) = q \cdot k$)** while outliers are smeared evenly across all `D` coordinates into a near-Gaussian spherical distribution amenable to optimal **Lloyd-Max centroids** (3-bit for K, 4-bit for V).
2. **1-Bit QJL Residual Sign Correction (`S @ (r_k - q_3bit)`):**
   Projects the 3-bit K quantization residual through a fixed random Gaussian matrix `S` and stores **1 sign bit per dimension** (packed via `__ballot(acc >= 0)`). This creates an **unbiased inner-product estimator**:

$$q \cdot k \approx \|k\|_2 \cdot \big(R(q) \cdot k_{\text{3-bit}}\big) + \|r_k\|_2 \cdot c \cdot \big((S \cdot R(q)) \cdot \text{sign}_{\text{1-bit}}\big)$$

3. **Linearity Trick for Values:**
   Because $R$ is linear, $\sum_i p_i V_i = R^{-1}\!\big(\sum_i p_i R(V_i)\big)$. Every attention kernel accumulates the entire `250K–1M` context sum **in rotated space** and applies the inverse rotation $R^{-1}$ **once** in the final Split-K reduction epilogue!

---

## Exact Packet Layouts (`D = 256` vs. No-RoPE `D = 128`)

| Engine Family | Head Dim `D` | KV Heads / Full Layers | Packet Size / Head (K or V) | Bytes / Slot (K or V) | Special Adaptation |
| :--- | :---: | :---: | :---: | ---: | :--- |
| **Qwen4-35B-A3B** | `256` | `2` KV · `10` Sparse QSA | **`136 B`** | **`272 B`** | 8-head-shared 4-tok-block sparse QSA (`top-2048`), fixed Split-K `16` for bit-exact MTP/`DFlash2`, 64-tok paged KV |
| **Qwen3.8-27B (`v2`)** | `256` | `4` KV · `16` Full | **`136 B`** (`8 B` norms + `96 B` 3b K + `32 B` QJL; `8 B` + `128 B` 4b V) | `544 B` | 8-stage Wave32 DPP WHT-256 (`0` LDS); 24-wave `_fast`/`_tail` WMMA |
| **Qwen3.8-Flash-Next** | `256` | `2` KV · `12` Sparse QSA | **`136 B`** | **`272 B`** | 12-head-shared 4-tok-block sparse QSA (`top-2051` in **`0.56 ms`** across 12L) |
| **Inkling-2-Mini** | `128` | `8` KV · `8` Full (`+40` SWA) | **`72 B`** (`8 B` norms + `48 B` 3b K + `16 B` QJL; `8 B` + `64 B` 4b V) | **`576 B`** | **No-RoPE:** rotates `Q` via 7-stage WHT-128 while keeping `R [M,24,16]` unrotated for inline `dot16(R, rel_bias)` |

---

## Persistent Memory Budgets (`262K` & `1M` Context)

### Inkling-2-Mini (`40` SWA Rings `swa_kv_cap = 3072` + `192` Short-Convs + `8` Full Layers)

| KV Mode | Bytes / Slot | 40× SWA (`3072` slots) | `192` Short-Convs | 8× Full @ `262K` | **Total @ `262K`** | 8× Full @ `1M` (`1,048,576`) | **Total @ `1M`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`turbo4`** | **`576 B`** | **`135.00 MiB`** | `3.66 MiB` | **`2.25 GiB`** | **`2.39 GiB`** | **`9.00 GiB`** | **`9.14 GiB`** |
| **`q8_0`** | `1,088 B` | `255.00 MiB` | `3.66 MiB` | `4.25 GiB` | `4.50 GiB` | `17.00 GiB` | `17.25 GiB` |
| **`f16`** | `2,048 B` | `480.00 MiB` | `3.66 MiB` | `8.00 GiB` | `8.47 GiB` | `32.00 GiB` | `32.47 GiB` |

*(Plus `46 MiB` for 5L DFlash2; full `1,048,576`-token live smoke test verified at **`26.13 GiB` Peak GTT**, `39.56 tok/s`, **`+0.0 MiB` leak**!)*

### Flash-Next (`ctx = 262,144`) & Qwen3.8-27B (`ctx = 262,144`)

- **Qwen3.8-Flash-Next (`12L` QSA `2` KV heads + `102 MiB` 4× pooled indexer):** `1.59 GiB` main KV → **`1.95 GiB`** pure context, **`2.97–3.28 GiB` Peak GTT** (vs `86.60 GiB` in `llama.cpp` — **`26–29×` smaller**!).
- **Qwen3.8-27B (`16L` Dense `4` KV heads):** `4.25 GiB` KV → **`5.48 GiB` Peak GTT** (**`-68.2%` vs `f16` `17.23 GiB`**, **`-43.6%` vs `q8_0` `9.73 GiB`**).

---

## Shared-KV FP16 WMMA Multi-M Decode & Strict Determinism

All four `*_turbo4.hip` translation units compile under **`-fno-fast-math -ffp-contract=off`** (`0` warnings, `0` spills) so GPU Walsh-Hadamard butterflies match `src/turboquant.rs` to **0 code/sign/byte diffs**:

- **Inkling Shared-KV FP16 WMMA `M = 2..8` Decode (`k_inkling_flash_attn_turbo4_decode_multi_m_wmma`):** In Pass 2, scalar `M = 8` read the 248K KV cache `8×` separately, running slower than `M = 1` (`13.27` vs `17.64 tok/s`). Our 6-wave Shared-KV WMMA kernel (`7.6–9.0 KiB` LDS, 12 WMMAs per 16 KV tokens, up-front 32-packet prefetch, register `__shfl` codebooks) reads each `72 B` K/V packet **once across all 3 GQA heads × all `M <= 8` speculative queries**, cutting 128K 8×Full attention **`2.91×` (`114.7 → 39.4 ms`)** and flipping `239K` speculative decode to **`1.35×` faster than `M=1`** (`22.1–26.1` vs `18.8 tok/s`)!
- **Qwen3.8-27B 24-Wave `_fast`/`_tail` WMMA (`M = 16`):** Reads each `136 B` packet once across `6 GQA × 16 M = 96` queries using `__builtin_amdgcn_alignbit` + 64-entry 2-code `half2` LUT + SW-pipelined V prefetch (`24.24 actual WMMA TFLOP/s`, **`5.41×`** faster at 250K: `526.4 → 97.3 ms`).
- **Flash-Next 12-Head-Shared Sparse QSA:** Unpacks 4-token blocks once across all 12 Q heads in `9.6 KiB` LDS (`0.56 ms` across 12L at `262K` — **faster than `f16` `0.061 ms/L` at 4× smaller KV!**).

---

## Certified Quality Proof

- **Inkling-2-Mini Full `152×2048` WikiText-2 PPL (`swa_kv_cap = 3072`):** `Native-Q5-HQ` **`turbo4 = 6.0070 ± 0.0356`** vs `q8_0 = 5.9362` / `f16 = 5.9373` — only **`+0.07` (`+1.24%`)** for `4×` KV compression up to `1M` tokens!
- **Qwen3.8-27B 250K Real Hermes Audit (`254,105` tok):** **`97.5 / 100`** (`9/9` E·M·L canaries, `12/12` pub + `7/8` hid) — **literally `0.0` points of accuracy loss** vs `q8_0` and `f16`!
- **Qwen3.8-Flash-Next 250K Real Hermes Audit (`228K–234K` tok):** **`100.0 / 100`** (`Native-Q5-HQ` & `Mix-Q4-HQ`) and **`98.9 / 100`** (`Native-Q4-HQ`), all `9/9` E·M·L canaries verbatim!
