# Inkling-2-Mini (`inkling2_loop` Looped Transformer Deep Dive)

**Abyss Inkling-2-Mini** (`src/inkling_engine/`, `12,184` LOC + `kernels/inkling_{quant,ops,turbo4,dflash2}.hip`, **`640` kernels, `0` warnings, `0` VGPR/SGPR spills**) is a clean-slate engine built specifically for **`thinkingmachines/Inkling-2-Mini` (`inkling2_loop`)** — one of the first open-weights **looped-core Mixture-of-Experts Transformers** — hitting **`2,211.5 tok/s`** `pp2048` (**`5.41×`** `llama.cpp b12623`), **`82.47 tok/s`** `DFlash2-Q5`, **`97.5/100`** on 250K Hermes in **`8.56 min`**, **`100.0%`** verbatim MRCR at **`516,205`** tokens, and full **`1,048,576` (`1M`)** `TurboQuant4` execution in **`26.13 GiB` Peak GTT**.

---

## What Makes a Looped Transformer Fundamentally Different

Every standard LLM (`Llama`, `Qwen`, `DeepSeek`, `Mistral`) is a straight-through stack where layer `i` executes once and owns one KV slot. **`Inkling-2-Mini` (`26.07B` unique physical params, `hidden = 2304`, `vocab = 200,058 / 201,024 padded`) breaks that assumption:** it has only **24 physical layers**, yet every token executes **48 logical layer visits**:

- **Prelude (`L0..L5`, `1×`):** Extracts initial token features and builds the prelude residual block bank (`d_prelude`, `prelude_blocks`).
- **Looped Core (`L6..L17`, 12 physical layers × `3` passes = `36` logical visits):** Reuses the exact same 12 physical weight sets three times, **resetting `cur` and `d_blocks` back to Prelude at the start of Pass 1 and Pass 2**, while injecting cross-pass representations from the prior pass via **rank-64 gated controllers** and maintaining **completely separate KV caches and short-conv histories on every pass**.
- **Coda (`L18..L23`, `1×`):** Converts the final refined representation through final Block-AttnRes (`output_res_query`), `output_norm`, and an untied LM head with `30.0 * tanh(x / 30.0)` softcap.

### Exact 24 Physical → 48 Logical Unrolled Execution Graph

```mermaid
flowchart TD
    IN["Tokens -> token_embd -> token_embd_norm"] --> PRE["Prelude: Physical L0..L5 (Cache Slots 0..5, Full at L5)"]
    PRE --> SAVE["Save d_prelude & prelude_blocks"]
    SAVE --> P0["Core Pass 0: Physical L6..L17 (Cache Slots 6..17, Full at 11 & 17, No Loop Ctrl)"]

    P0 --> R1["Pass 1 Reset (resets_for_next_pass): bank = [mid_core_block, end_core_out]; cur = d_prelude; blocks = prelude_blocks"]
    R1 --> P1["Core Pass 1: Physical L6..L17 (Cache Slots 24..35, Full at 29 & 35) + 4x Rank-64 Controllers (Q, K, V, FFN)"]

    P1 --> R2["Pass 2 Reset (resets_for_next_pass): bank = [mid_core_block(p1), end_core_out(p1)]; cur = d_prelude; blocks = prelude_blocks"]
    R2 --> P2["Core Pass 2: Physical L6..L17 (Cache Slots 36..47, Full at 41 & 47) + 4x Rank-64 Controllers (Q, K, V, FFN)"]

    P2 --> CODA["Coda: Physical L18..L23 (Cache Slots 18..23, Full at L23)"]
    CODA --> OUT["Final Block-AttnRes (output_res_query) -> output_norm -> LM Head -> 30.0 * tanh(x / 30.0)"]

    PRE -. "Tap Visit 5" .-> DF["5L GPU DFlash2 Drafter (9216 -> 2304)"]
    P1 -. "Tap Visit 23" .-> DF
    P2 -. "Tap Visit 41" .-> DF
    OUT -. "Tap Visit 48 (post-norm)" .-> DF
```

---

## Five Architectural Sub-Problems & Engine Adaptations

### 1. Decoupling `phys_layer` (`0..23`) From `cache_slot` (`0..47`)

Reusing physical weights does **not** mean reusing KV or short-conv states: Pass 0 processes raw first-pass features while Passes 1 and 2 process controller-refined latent states. Overwriting Pass 0's KV cache on Pass 1 destroys generation completely.

`src/inkling_engine/mod.rs` therefore compiles a static **48-entry `Vec<InklingLogicalVisit>` schedule** driving prefill, `M=1` HIP-Graph decode, `M=1..=8` speculative verify, and `--ppl` through the exact same loop:

| Stage | Physical Layers | Logical Cache Slots | Full-Attention Slots | Loop Controllers? |
| :--- | :---: | :---: | :---: | :---: |
| **Prelude** | `L0..5` | `0..5` | `[5]` | No |
| **Core Pass 0** | `L6..17` | `6..17` | `[11, 17]` | No |
| **Core Pass 1** | `L6..17` | `24..35` | `[29, 35]` | **Yes** (`4×` rank-64/layer) |
| **Core Pass 2** | `L6..17` | `36..47` | `[41, 47]` | **Yes** (`4×` rank-64/layer) |
| **Coda** | `L18..23` | `18..23` | `[23]` | No |

Total stateful slots: **`40` SWA KV rings (`window = 1024`) + `8` Full KV caches + `192` causal short-conv streams (`48 × 4`)**.

### 2. Block Attention Residuals + Prelude Reset + Rank-64 Cross-Pass Controllers

- **Block-AttnRes (`block_size = 6`):** Whenever `phys_layer % 6 == 0`, the current residual pushes into `d_blocks`. Before attention and FFN, parameterless RMSNorm'd blocks `[d_blocks..., cur]` are softmax-mixed using learned queries (`attn_res_query` with `nq=1` on SWA and `nq=3` separate Q/K/V mixtures on Full layers; `ffn_res_query` `nq=1`; `output_res_query` `nq=1`).
- **Prelude Reset & Cross-Pass Bank (`pass > 0`):** At `visit.resets_for_next_pass`, the prior pass's `[mid_core_block, end_core_out]` snapshot into `d_bank_blocks` / `d_bank_out`, while `cur` and `d_blocks` reset back to Prelude.
- **Rank-64 Gated Controllers (`96` calls per forward pass = `24` visits × `4` streams `{Q, K, V, FFN}`):** Each core layer mixes 4 cross-pass messages `msg[0..4]` from the bank via `loop_msg_query` (`nq=4`), then blends current state $c$ with message $m$:

$$g_{\text{rank64}} = W_{\text{down}}^{(j)} \cdot \begin{bmatrix} \text{RMSNorm}_0(c) \\ \text{RMSNorm}_0(m) \end{bmatrix} \in \mathbb{R}^{64}$$

$$f = W_{\text{forget}}^{(j)} \cdot g_{\text{rank64}}, \qquad g = W_{\text{gain}}^{(j)} \cdot g_{\text{rank64}}$$

$$y = \big(c - \tanh(f) \odot c\big) + \tanh(g) \odot m$$

See [MoE & Looped Kernels](../kernels/moe-and-looped.md) for how Pass 4C's `inkling_loop_ctrl_fused` slashed those 96 calls **`2.27×` (`120.3 → 52.9 ms`)** using algebraic linearity and `<= 68`-WG MALL residency!

### 3. Zero-RoPE Attention: Inline Relative Bias, Log-Pos `tau`, Clipping & Sinks

`Inkling-2-Mini` eliminates RoPE completely (`24Q / 8KV`, `D = 128`) and stabilizes context out to `1M` tokens with five mechanisms:

1. **Inline learned relative-position bias (`d_rel = 16`, `rel_extent = 1024`):** Projects `R [M, 24, 16]` per query and adds `dot16(R, rel_bias[head, clamp(q_pos - k_pos, 0, 1023)])` directly inside FlashAttention2 — **0 bytes of materialized `kq_b` DRAM traffic**.
2. **L2 norm clipping:** `Q`/`K` heads clipped to $\|\cdot\|_2 \le 16\sqrt{2} \approx 22.627417$, `R` clipped to $\|\cdot\|_2 \le 8.0$.
3. **Full-layer log-position scaling:** On the 8 Full visits, queries at `pos >= 8192` scale by:

$$\tau(\text{pos}) = 1 + 0.1 \cdot \ln\!\left(\max\!\left(1, \frac{\text{pos} + 1}{8192}\right)\right)$$

4. **V-branch RMSNorm + Learned per-query attention sinks (`attn_sink_proj`) + Sigmoid output gating (`wqkv_gate`).**

### 4. 192 Causal Short-Convolutions (`k = 4`) & 2-Launch Rollback-Safe Commit

Each logical visit owns 4 depthwise `k=4` causal short-convs (`attn_k_conv`, `attn_v_conv` — static on SWA, **static + input-projected `4×8` dynamic per-head taps on Full layers** — plus `attn_post_conv` and `ffn_post_conv`), totaling **`192` streams (`3.66 MiB`)**.

- During `M=1..=8` speculative verification (`update_hist == false`), all 192 committed histories remain read-only while raw pre-conv inputs write directly to verify staging buffers.
- Once greedy or rejection-sampling verification chooses `committed_len`, `commit_verify_linear` advances **all 192 streams in just 2 batched GPU launches** (`inkling_sconv_commit_batched`).
- For serial `M=1` decode, `target.rs` captures all 48 visits + final AttnRes + LM head into **one single replayable `HipGraphExec`** (`ABYSS_INKLING_HIP_GRAPH=1`), hitting **`44.84 tok/s`** undrafted.

### 5. Native `NVFP4`/`MXFP8` SITU MoE & Coalesced `hipMalloc` Slabs

Official `Inkling-2-Mini` ships with `L0..19` `128×top-8` MoE (`d_ff = 1152`, sigmoid router × `8.0`) natively in OCP **`NVFP4`** and `L20..23` in OCP **`MXFP8`**, using the bounded **SITU** activation:

$$\text{SITU}(g, u) = \Big(4\tanh(g/4)\,\sigma(g)\Big) \cdot \Big(25\tanh(u/25)\Big)$$

`abyss_pack` copies every MoE nibble, FP8 weight, and scale **bit-for-bit verbatim** into **`NVFP4 (106)`** & **`MXFP8 (107)`**, while `residency.rs` loads the `15.85–16.23 GiB` model into **4 coalesced `<= 4 GiB` `hipMalloc` slabs** with immediate per-entry `madvise(MADV_DONTNEED)` (`1.57 s` warm load, `349 MiB` `VmRSS`, **`+8.2–9.4%`** prefill and **`+6.0–6.8%`** `M=8` over host-mapped `hipHostRegister`).

---

## Four Looped-Transformer Myths That Fail on Strix Halo

| Tempting Idea | Why Hardware Reality Kills It on `gfx1151` | What We Built Instead |
| :--- | :--- | :--- |
| **1. "Pin the 12L looped core inside the `32 MiB` MALL across passes!"** | 12 physical MoE layers weigh **`~7.08 GiB`** — **`226×` larger than the `32 MiB` MALL**! Pass 1 cannot start `L6` until Pass 0 finishes `L17`, evicting every weight long before reuse. | Move weights to device-local `hipMalloc` slabs (killing `+12.3%` GTT snoop tax) and cap `inkling_loop_ctrl_fused` to `<= 68` WGs so **activations (`30.1 MB < 32 MiB`)** actually stay MALL-resident! |
| **2. "Use Pass 0 (`r = 1`) as a free self-speculative drafter!"** | `Inkling-2-Mini` has **`is_varloop = false`**, and even 1 pass runs `6 + 12 + 6 = 24` layers (`50%` of full cost), capping speedup `< 1.5×`. | Wire dedicated 5L **`DFlash2`** (`370 MiB`, `~4.3 ms/rd` = `6.3%` of target round) tapping logical visits `[5, 23, 41, 48]` → **`78–82.5 tok/s`**! |
| **3. "Re-quantize official `NVFP4`/`MXFP8` → `BF16` → `Q4_K_XL`!"** | Double-quantization injects avoidable noise, inflates disk size (`16.42 GiB`), and runs slower K-quant unpacking (`56.6` vs `78–82.5 t/s`). | Verbatim zero-loss `NVFP4 (106)` + `MXFP8 (107)` + `Native-Q5-HQ` (`16.11 GiB`, lossless `5.9362` PPL)! |
| **4. "Use wide `M = 16` draft trees like dense 27B!"** | On `128×top-8` MoE, `M=1` activates `8` experts, `M=8` activates `~42–52`, and `M=16` explodes to `64–82` unique experts/layer — doubling bandwidth latency! | Calibrated linear chain `M = 1..=8` with Bellman/adaptive walk + Shared-KV WMMA `turbo4` decode (`1.35×` faster than `M=1` even at `248K`). |

---

## The `swa_kv_cap = 3072` Post-Mortem (And `top_p = 1.0` Catch)

!!! warning "Critical Engineering Lesson: SWA Ring Buffer Sizing Under Multi-Token Prefill"
    Originally, the 40 SWA rings were sized to `swa_window + MAX_VERIFY_M = 1024 + 8 = 1032` slots. That worked for `M <= 8` decode — **but during prefill (`chunk = 1024` or `2048`), writing all `M` tokens into `pos % 1032` BEFORE `inkling_flash_attn` overwrote live earlier keys inside `[base_pos - 1023, base_pos + M - 1]`!**

    Real Hermes smoke testing caught it immediately (`11.7/100`; `shard_01` PPL spiked `2.21 → 4.57` at `chunk=2048`). Because every HIP kernel reads `kv_cap` dynamically, raising **`swa_kv_cap = swa_window + MAX_PREFILL_CHUNK = 3072`** in `target.rs` (zero kernel edits, only `+135..255 MiB` total for 40 rings in `turbo4`/`q8_0`):

    - Made `chunk = 512`, `1024`, and `2048` **bit-identical** (`2.2155` `f16`, `2.2168` `q8_0`, `2.2153` `turbo4` on `shard_01`).
    - Dropped full `152×2048` WikiText-2 PPL by **`-1.49`** (`7.42 → 5.9362` `q8_0`; `turbo4` `7.92 → 6.0070`).
    - Jumped Hermes smoke from **`11.7 → 100.0 / 100`** and full 250K 9-shard Hermes to **`97.5 / 100`** in **`8.56 minutes`**!

    Additionally, during `LiveCodeBench v6`, `T = 1.0, top_p = 1.0` triggered a full `200,058`-token CPU sort per verify slot (`+65 ms/step`, `28.1 tok/s`). Using standard **`top_p = 0.95`** raised GPU utilization to `94–96%` and lifted weighted LCB decode **`1.89×` to `45.1 tok/s`** across `2.67M` generated tokens.
