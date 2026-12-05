# 100% GPU-Resident `DFlash2` Speculative Decoding

All four engines in `zs-abyss-engine` run **100% GPU-resident 5-layer `DFlash2` speculative decoding** (`kernels/{qwen4,inkling,qwen4exp,qwen38}_dflash2.hip`) with zero CPU KV transfers, single tiny D2H candidate readback, rollback-safe batched GPU commit, and **bit-exact greedy parity (`M=1 == speculative`)** across short and long contexts. *(Qwen4-35B-A3B also supports native 1-layer MTP drafting when no external DFlash2 drafter is supplied.)*

---

## Topology-Aware Speculation: Wide Trees vs. Adaptive Linear Chains

The optimal speculative verification shape depends directly on whether the target is **dense** or **Mixture-of-Experts**:

| Property | **Qwen4-35B-A3B (`256×8` MoE)** | **Qwen3.8-27B (`v2` Dense)** | **Qwen3.8-Flash-Next (`177B` 512×10 MoE)** | **Inkling-2-Mini (`26B` 128×8 Looped MoE)** |
| :--- | :--- | :--- | :--- | :--- |
| **Draft Model** | `RadixArk/Qwen4-35B-A3B-Dflash2` (`Q8`/`Q5`/`BF16`) | `Qwen3.8-27B-DFlash2-Q8_0` (`1.92 GiB`) | `Qwen3.8-Flash-Next-DFlash2-Q4_0` (`334 MiB`) | `Inkling-2-Mini-DFlash2-{Q4,Q5,Q8}` (`327–502 MiB`) |
| **Target Feature Taps** | **4-stream HC mean** post-layers `[19, 23, 27, 31, 35]` (`10240 → 2048`) | Layers `[6, 20, 34, 48, 62]` (`25600 → 5120`) | **4-stream HC mean** before `[6, 16, 26, 36, 46]` (`12800 → 2560`) | **Logical visits `[5, 23, 41, 48]`** (`9216 → 2304`, visit 48 post-norm) |
| **Verify Shape** | **Bellman / Adaptive Chain (`M = 4..8`, `B=1` & `B=2`)** | **Calibrated Best-First Tree (`M = 16`, `T_cal = 1.75`)** | **Bellman / Adaptive Chain (`M = 4..8`, `B=1` & `B=2`)** | **Bellman / Adaptive Chain (`M = 1..=8`, `B=1` & `B=2`)** |
| **Why That Shape?** | `256×top-8` MoE union grows with `M`; 2-slot `20 MiB` SWA pool enables `B=1` & `B=2` HIP-Graph drafting (`rope_theta=1e7`) | Dense `sudot4` verifies `M=16` for **`+0.0%` latency vs `M=8`** (`0.429` vs `0.430 ms`) | `M=16` explodes 512-expert MoE union to `87–139` unique experts (slower than `M=8`) | `M=16` explodes 128-expert MoE union to `64–82` experts; `M=8` hits `78–82.5 tok/s` |
| **Draft Round Cost** | 5L HIP Graph + borrowed `sub32` LM head (opt. draft `Q4_0`) | `15.25 ms` (5L SWA + `6.19 ms` top-16 head) | `7.92 ms` (`sub32` borrowed head **`3.05 ms`**, `2.54×` faster) | **`~4.3 ms`** (`6.3%` of target verify round) |
| **Peak Speed & Speedup** | Verified via `scripts/benchmark_qwen4/` KV matrix | **`32.58 tok/s`** (`4.3×` over `7.58 t/s`) | **`75.81 tok/s`** (`1K`) · **`51.01 tok/s`** (`227K` Hermes) | **`78.2–82.5 tok/s`** (`Native-Q5`) · **`74.9–79.4 tok/s`** (`Q5-HQ`) |
| **Greedy Parity Gate** | Bit-exact `M=1 == DFlash2` (`f16`/`q8_0`/`turbo4`) | **`512/512`** (`1K`) + **`64/64`** (`32K–250K`) | **`18/18` `128/128`** + **`64/64`** (`32K–250K`) | **`29/29` `EXACT(128)`** + `124K`/`239K` `EXACT` |

---

## Core GPU Operators & Engineering Breakthroughs

### 1. Target Feature Capture & Zero-D2H Compaction
- **Qwen4-35B-A3B:** Captures the 4-stream Hyper-Connection mean of post-layer outputs at `[19, 23, 27, 31, 35]` into `[M, 10240]` and replays the full 5-layer drafter + borrowed LM head + selector inside a per-slot HIP Graph (2-slot `20 MiB` SWA pool supporting `B=1` and `B=2`).
- **27B:** `k_capture_feature_vec4` copies layer-entry hidden states at `[6, 20, 34, 48, 62]`; after verification, `k_compact_features_vec4` gathers only the `L` accepted rows directly on GPU.
- **Flash-Next:** `k_dflash_capture_hc_mean_vec4` fuses the `0.25×` mean across all 4 Hyper-Connection streams directly into `[M, 5, 2560]` using coalesced `float4` loads.
- **Inkling-2-Mini:** Captures post-residual hidden states at logical visits `[5, 23, 41]` and post-final-norm at visit `48` via a HIP-Graph-safe kernel.

### 2. The Inkling `token_embd_norm` Catch (`0.0% → 62.0%` Acceptance)
During Inkling-2-Mini bring-up, feeding raw `token_embd` rows for the `block_size = 8` `[anchor, MASK×7]` noise block (`mask_token_id = 200056`) collapsed acceptance to **`0.0%` (`1.01 tok/step`)**. Root cause: `Inkling-2-Mini` applies `token_embd_norm` to every embedding before Layer 0, and `incoai/Inkling-2-Mini-DFlash2` was trained on those normalized embeddings.

Applying `token_embd_norm` to the noise block (`embed_norm_noise = true`, default ON) immediately jumped acceptance to **`56–62%` (`4.92–5.33 tok/step`, `78–82.5 tok/s`)** with `128/128` exact parity. Similarly, Inkling's rank-256 selector must apply its edge corrections to raw borrowed `output.weight` top-16 logits (`vocab_unpadded = 200,058`) **before** applying `30.0 * tanh(x / 30.0)` (`selector_softcap_mode = "after_correction"`).

### 3. `sub32` Zero-DRAM-Write Borrowed LM Head (`7.75 → 3.05 ms`, `2.54×` Faster)
Every DFlash2 round projects 7 draft hidden states through the target's borrowed `output.weight` (`248,320` or `200,058` vocab rows) to extract only the top-16 candidates per slot — never writing a multi-megabyte logits matrix to DRAM:
- Launches `120–160` persistent workgroups striding across the vocabulary using low-LDS `Sub32` `sudot4` (8-lane quarter-waves) with a running `min_val[t]` threshold that rejects `> 95%` of rows before heap insertion.
- Cut Flash-Next's borrowed LM-head latency from **`7.75 → 3.05 ms` (`2.54×`)** on `ABYSS_Q4_128Z6` and `7.67 → 3.48 ms` (`2.20×`) on `ABYSS_Q5_128Z6`, saving `4.2–4.7 ms` on **every speculative round** (`112/112` exact match).

### 4. Bellman DP Chain Walk & `--draft-len auto` Confidence Truncation
Instead of `llama.cpp`'s 1-step greedy walk over the `[7, 16, 16]` rank-256 transition table, Qwen4, Flash-Next, and Inkling run a **Bellman dynamic-programming optimal walk** (`ABYSS_DFLASH_WALK=bellman` default) maximizing expected accepted tokens (**`+5.3%` / `+0.25 tok/step`**). Enabling **`--draft-len auto`** dynamically truncates low-confidence tails (`M ∈ [4..8]`) so MoE targets skip wasted expert reads (**`+4.9–7.4%`** faster: `52.95 → 56.87 → 63.00–75.81 tok/s`).

---

## Rollback-Safe Verification & Bit-Exact Greedy Parity

Speculative verification must never corrupt recurrent states (`DeltaNet`, `Conv1D`, `PLE`, or `192` Inkling short-convs) when draft tokens are rejected:

- **Qwen4-35B-A3B, Qwen3.8-27B & Flash-Next:** During verification, DeltaNet reads the committed state without mutating it in DRAM. Once `L` accepted tokens are selected (greedy argmax or lossless `PhiloxRng` rejection sampling), a batched commit replays the exact `L` accepted steps across all DeltaNet/Conv1D layers, compacts accepted KV slots, and compacts accepted DFlash2 features.
- **Inkling-2-Mini:** All `192` short-conv histories remain strictly read-only during `forward_verify_linear` (`M = 1..=8`), while raw pre-conv inputs write directly to verify staging buffers; `commit_verify_linear` advances all 192 streams in **2 batched GPU launches**.
- **0.0 ULP Bit-Exact Guarantees:** Power-of-2 / absolute-position-aligned Split-K ladders, contiguous `sk_lo + sk_hi` DeltaNet reductions, `#pragma clang fp reassociate(off)`, and `0` FP32 atomics guarantee **`M=1` serial and `DFlash2` speculative decoding produce bit-for-bit identical greedy token streams** across every certified benchmark (`512/512`, `18/18` `128/128`, `29/29` `EXACT(128)`, and `64/64` at `250K`).
