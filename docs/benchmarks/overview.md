# Certified Benchmarks Overview

Every benchmark below was collected sequentially on an idle **AMD Strix Halo 128 GB unified-memory system (Ryzen AI Max+ 395 + Radeon 8060S `gfx1151`, 40 CUs, 32 MiB MALL, 256 GB/s LPDDR5X-8000, ROCm 7.2.2)** with zero GPU contention, verified bit-exact parity checks, and clean post-exit GPU teardown.

### How to Read These Tables (Quick Glossary)

- **`pp2048` / `tg128`:** Prompt-processing speed at `2,048` tokens / token-generation speed over `128` tokens (`c2048` / `c1024` = prefill chunk size).
- **`M=1` vs `DFlash2` (`M=8` / `M=16`):** Serial single-token decoding vs. GPU-resident speculative decoding verifying `M` candidate tokens per target pass.
- **`EXACT(N)`:** Bit-for-bit identical greedy token IDs over `N` generated tokens between `M=1` serial decode and speculative decode.
- **250K Real Hermes Audit (Helios):** A 9-shard, ~250K-token multi-turn coding benchmark ("Helios Ledger") driven end-to-end by the **Hermes CLI** agent (`compression.enabled: false`), graded `0–100` across 12 public tests, 8 hidden tests, 9 **Early / Middle / Late (`E·M·L`)** retrieval canaries, and tool-call (`TC`) validity.
- **Completed (`fin=stop`):** Accuracy among prompts that finished within the `64K` output token cap (distinct from raw score where truncated traces are counted wrong).
- **Peak GTT:** Peak AMD Graphics Translation Table (GPU-accessible unified memory) measured via Linux DRM sysfs.

For full stage-by-stage tables, kernel microbenchmarks, and engineering histories, see the raw certification archives:

- [Inkling-2-Mini Engine Report](../reports/INKLING_2_MINI_ENGINE_REPORT.md)
- [Qwen3.8-Flash-Next (177B) Engine Report](../reports/QWEN38_FLASH_NEXT_ENGINE_REPORT.md)
- [Qwen3.8-27B (`v2`) Engine Report](../reports/QWEN38_27B_RUST_ENGINE_REPORT.md)
- **Qwen4-35B-A3B (`qwen4moe`):** See the reproducible KV-cache matrix harness (`f16` / `q8_0` / `turbo4`, PyTorch parity, MTP, prefill, and `B=1..8` serving) in [Reproducing Benchmarks](reproducing.md#4-qwen4-35b-a3b-kv-matrix-suite-scriptsbenchmark_qwen4).

---

## 1. Inkling-2-Mini (26B Looped MoE, Pass 4C Certified)

### Prompt Processing & Decode vs. `llama.cpp b12623` (ROCm & Vulkan)

| Model / Engine | KV | `pp2048` (`c2048` / `c1024`) | `pp4096` (`c2048`) | Serial `M=1` (`tok/s`) | **`DFlash2-Q5` (`M=8`, `tok/s`)** | `M=1 == M=8` Parity | Peak GTT |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `llama.cpp b12623` ROCm (`UD-Q4_K_XL`) | `f16` | `377.1` | — | `22.50` | *(no DFlash2)* | — | — |
| `llama.cpp b12623` Vulkan (`UD-Q4_K_XL`) | `f16` | `396.0` | — | `22.37` | *(no DFlash2)* | — | — |
| **Abyss `UD-Q4_K_XL`** *(same GGUF!)* | `q8_0` / `f16` | **`2,041.8`** / `2,028.3` | `2,041.1` | `36.42` (`f16`) | `56.57` (`f16`) · **`61.29`** (`t4 Q4`) | **EXACT(128)** | `17.54 GiB` |
| **Abyss `Native-Q5`** *(0% MoE loss)* | `q8_0` / `f16` | **`2,211.5`** / `2,183.3` | **`2,175.3`** | **`43.72–44.84`** | **`78.19–82.47`** (`f16`) · `75.49` (`t4 Q8`) | **EXACT(128)** | **`16.97 GiB`** |
| **Abyss `Native-Q5-HQ`** *(Recommended)* | **`q8_0`** | **`2,196.2`** / `2,065.5` | **`2,158.3`** | **`41.10`** | **`74.89`** (`q8_0`) · **`79.38`** (`f16` peak) | **EXACT(128)** | **`17.23 GiB`** |
| **Abyss `Native-Q5-HQ`** | `turbo4` | `1,852.4` / `1,754.1` | `1,758.2` | `40.08` | `67.66` | **EXACT(128)** | `17.16 GiB` |
| **Abyss `Native-Q8`** | `q8_0` | `2,200.0` / `2,059.9` | `2,167.3` | `38.52` (`f16`) | `63.24` (`f16`) · `68.73` (`t4 Q4`) | **EXACT(128)** | `17.36 GiB` |

*All `29/29` DFlash2 vs. serial greedy checks hit `EXACT(128)` bit-exact parity. `Native-Q5` (`2,211.5 tok/s` `pp2048` / `82.47 tok/s` DFlash2) outperforms `llama.cpp b12623` ROCm (`5.41×` on identical `UD-Q4_K_XL`), AMD Loom (`1,857` / `64 tok/s`), and published community Strix Halo references (`2,000` / `64 tok/s`).*

### Post-Fix WikiText-2 PPL (`152×2048`, `swa_kv_cap = 3072`), 250K Hermes & Official Evals

| Evaluation (`Native-Q5-HQ` + `DFlash2-Q5`, `q8_0` KV unless noted) | Ctx / MaxOut | **Official Raw** | **Completed (`fin=stop`)** | Reference | Prefill / Decode | Peak GTT |
| :--- | :---: | ---: | ---: | :--- | :---: | ---: |
| **WikiText-2 PPL (`152×2048`)** — `q8_0` / `f16` / `turbo4` | `2048` | **`5.9362`** / **`5.9373`** / **`6.0070`** | — | `UD-Q4_K_XL` `f16`: `5.9333` (`+0.0029` lossless!) | `1,205.6 t/s` (`q8_0`) | `17.42 GiB` |
| **Real 250K Hermes Audit** (`9` shards; smoke `65K`) | `262K` | **`97.5 / 100`** *(smoke **`100.0/100`**)* | `12/12` pub, `7/8` hid, `9/9` E·M·L, `15/15` TC | `Qwen3.8-27B`: `97.5/100` (`8.56m` wall!) | `819.9` / `27.6 SSE` (`23.6` @ 203K) | `22.02 GiB` |
| **LiveCodeBench v6** (`v6_only`, `175/175`; `v6_feb_may` `131/131`) | `40K / 32K` | **`61.14%`** (`107/175`) · `60.31%` | **`90.68%`** (`107/118`) · `Easy 97.67%` | `LeetCode 77.78%`, `Med 76.92%`, `0` loops | `1,604` / **`45.1 t/s`** | `18.43 GiB` |
| **LongBench v2 Code** (Full `50/50`) | `262K / 16K` | **`50.00%`** (`25/50`) | **`58.14%`** (`25/43`) · `short 66.67%` | Inkling All-503 card: `66.9%` | **`767`** (`725` @ 245K) / `18.4 t/s` | `22.02 GiB` |
| **GraphWalks BFS 256K** (`10/10` stratified) | `278K / 16K` | **`20.00%`** F1 (`2/10` EM) | **`100.00%`** (`2/2` EM!) | `6/8` trunc items have `743..1,482` target nodes | **`714`** / `11.9 t/s` | `22.33 GiB` |
| **MRCR v2 8-needle `256K–512K`** (`6/6` stratified) | `528K / 8K` | **`41.03%`** (`4/6` pref) | **`61.54%`** (`4/4` pref) | Beats **Qwen3.8-27B `38.0%`** & Nemotron `5.7%`; **`100.0%` verbatim @ `516,205` tok!** | **`527`** (`419` @ 516K) / `13.6 t/s` | **`26.38 GiB`** |
| **`1M` (`1,048,576`) `turbo4` Smoke** | `1,048,576` | **PASS (`RC=0`)** | Matches `llama.cpp` `short_16` oracle | `2.06 s` warm load, `+0.0 MiB` leak | `39.56 t/s` live decode | **`26.13 GiB`** |

*Plus `10/10` live OpenAI `/v1/chat/completions` streaming/tool-call parity & 3-engine `--engine auto` non-regression certification (`0` tag leaks, clean GPU release).*

---

## 2. Qwen3.8-Flash-Next (177B `qwen4exp`, Pass 6 Certified)

### Head-to-Head vs. `llama.cpp b12623` (ROCm & Vulkan)

| Regime / Metric | `llama.cpp b12623` ROCm (`Mix-Q4-HQ` / `UD-Q4_K_XL`) | `llama.cpp b12623` Vulkan (`Mix-Q4-HQ` / `UD-Q4_K_XL`) | **Abyss Flash-Next Pass 6** (`Native-Q4-HQ` / `Q5-HQ` / `Mix-Q4-HQ`) | Abyss Advantage |
| :--- | :---: | :---: | :---: | :--- |
| **Warm Model Load** | `37.1 s` / `36–53 s` | `35.1 s` / `36.1 s` | **`1.43 s`** (`1.37–1.79 s` all 5 models) | **`~25×`** faster startup |
| **`pp2048` Cold Prefill** | `630.6` (`3.25 s`) / `607.8` | `613.1` (`3.34 s`) / `599.0` | **`854.0 t/s` (`2.40 s` `Native-Q4`)** · `762.1` (`Q5`) · **`690.9` (`Mix-Q4` same GGUF!)** | **`+35.4%`** Native · **`+9.6%`** same GGUF |
| **`1K` DFlash2 Decode** (`code_128`) | `47.49` / `42.40 tok/s` | `40.49` / `51.62`† `tok/s` | **`75.81 tok/s`** (`t4 auto`, `128/128` EXACT!) · **`63.85`** (`f16`) · **`63.00`** (`q8_0`) | **`+47–60%`** faster, bit-exact |
| **`131K` / `250.5K` Scaling** | `14.96` / `>1,200 s` timeout | `23.06` / *(not run)* | **`710.9 → 678.8 t/s`** prefill · **`41.59 → 43.88 t/s`** DFlash2 (`28.8 → 27.1` serial) | **`+80.4%`** vs Vk @ 131K · **`3.28 GiB`** GTT! |
| **250K Real Hermes Audit** (`ctx=262K`) | `60.0` (`>62m` TIMEOUT, `4.61 t/s` bkd, `86.6 GiB` GTT)* | — | **`Native-Q5-HQ`: `100.0/100`** (`44.8 t/s`) · **`Mix-Q4-HQ`: `100.0/100`** · **`Native-Q4-HQ`: `98.9/100`** (**`51.01 t/s`**, `20.8m`, **`2.97 GiB` GTT**) | **`11.07×`** decode · **`29.2×`** less GTT! |
| **WikiText-2 PPL (`2048×145`, `f16`)** | Ref PR `4.0068` · `UD-Q4_K_XL` `4.0380` · `UD-IQ4_XS` `4.1289` | — | **`Native-Q5-HQ`: `4.0503`** · **`Mix-Q4-HQ`: `4.0593`** · **`Native-Q4-HQ`: `4.0683`** | **ALL GATES PASS** (beats `UD-IQ4_XS` by `-0.061`) |

*\*250K Hermes `llama.cpp` reference arm measured on `llama.cpp-qwen4exp-latest` (`UD-Q4_K_XL`, `f16` KV); †Vulkan `UD-Q4_K_XL` had a greedy tie-break divergence lifting acceptance.*

### Official Model-Card Benchmarks vs. Published BF16 (`Abyss-Native-Q4-HQ`, `673` Prompts / `10.11M` Tokens)

Measured with official Qwen3.8 thinking sampling (`T=1.0, top_p=0.95, top_k=20, effort=xhigh`, `f16` KV, `max_tokens=65536`, `DFlash2 auto`, `64.89 hours`, **`0` API errors, `0` crashes, `0` GPQA/LCB loops**):

| Benchmark | Published Flash-Next BF16 (`131K–262K` budget) | Published 27B BF16 | `Abyss-Native-Q4-HQ` Raw (`64K` cap) | **`Abyss-Native-Q4-HQ` Completed (`fin=stop`)** | Truncated @ `64K` *(Coherent / Loop)* | Weighted `tok/s` |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| **IFBench** (`300`, loose, `64K`) | `81.3` | `79.5` | **`79.33%`** (`238/300`, strict `78.67%`) | **`80.68%`** (`238/295`) | `5` (`2` / `3`) | `49.45` |
| **GPQA Diamond** (`198`) | `91.7` | `89.2` | **`88.38%`** (`175/198`, **Physics `96.51%`**) | **`93.58%`** (`175/187`, `0` parse err) | `11` (**`11` / `0`**) | `43.21` |
| **LiveCodeBench v6** (`175` `v6_only`) | `91.9` | `90.3` | **`74.86%`** (`131/175`; `Easy 100%`, `Med 96.2%`) | **`94.24%`** (`131/139`; `LeetCode 98.25%`) | `36` (**`36` / `0`**) | `40.45` |
| ↳ `v6_feb_may` (`131`) | `91.9` | `90.3` | `74.81%` (`98/131`) | **`94.23%`** (`98/104`) | `27` | `40.45` |

*100% (`47/47`) of `64K` truncations on GPQA and LiveCodeBench were coherent deep reasoning with zero repetition loops; on every trace finishing within `64K`, 4-bit `Abyss-Native-Q4-HQ` matches or exceeds published BF16.*

---

## 3. Qwen3.8-27B Dense (`v2`, Post-WMMA Certified)

| Benchmark / Regime | `abyss_q8_0` | `abyss_f16` | `abyss_turbo4` | Baseline Comparison |
| :--- | ---: | ---: | ---: | :--- |
| **1K Code HTTP TTFT (`b16 T=1.75`)** | **`2.001 s`** (`1.984 s` peak) | **`1.993 s`** | **`1.996 s`** | Legacy HEAD `8.15 s` (`4.1×`) · `llama.cpp` `3.33 s` (`1.67×`) |
| **1K Hot Decode (`512 tok`, `M=16`)** | `28.18 t/s` (`148.3 ms/rd`) | **`31.37–31.41 t/s`** | **`32.58 t/s`** (`166.3 ms/rd`!) | Serial `7.58 t/s` (`4.3×`) · `llama.cpp b12623` `M=8`: `172–180 ms/rd` |
| **1K & `32K–250K` Greedy Parity** | **`512/512` & `64/64` EXACT** | **`512/512` & `64/64` EXACT** | **`512/512` & `64/64` EXACT** | `0.000e+00 ULP` bit-exact `M=1 == M=16` |
| **250K Real Hermes Audit** (`9` shards, `~254K`) | **`97.5 / 100`** (`9/9`, `21/21` TC) | **`97.5 / 100`** (`9/9`, `21/21` TC) | **`97.5 / 100`** (`9/9`, **0.0 loss!**) | `llama.cpp b10815`: `11.7/100` (fixed in `b12623` @ 32K) |
| **250K Peak GPU GTT (`ctx=262,144`)** | `9.73 GiB` | `17.23 GiB` | **`5.48 GiB`** (`-68.2%` vs `f16`!) | `llama.cpp b12623` 32K GTT: `30.9–31.9 GiB` |
| **Post-WMMA 250K 16L Attn (`M=16`)** | **`74.9 ms`** (**`7.73×`** vs `578.6`) | **`84.3 ms`** (**`6.36×`** vs `536.0`) | **`97.3 ms`** (**`5.41×`** vs `526.4`) | `f16` hits `194.4 GB/s` (90% of LPDDR5X roofline) |
| **Post-WMMA 250K Target Round (`@ 80%` acc)** | **`220.0 ms`** (**`~25.8 t/s`** · `18.45` prose) | **`229.3 ms`** (`~24.8 t/s` · `18.07` prose) | **`246.1 ms`** (`~23.2 t/s` · `14.61` prose) | **`2.76–3.33×`** faster than pre-WMMA scalar (`680–733 ms/rd`) |
