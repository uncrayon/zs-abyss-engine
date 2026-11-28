# MoE & Looped Transformer Kernels

This page dives into the four signature GPU kernel breakthroughs across **Inkling-2-Mini** (`kernels/inkling_{quant,ops}.hip`) and **Qwen3.8-Flash-Next** (`kernels/qwen4exp_{native_quant,quant,ops}.hip`).

---

## 1. Super-Fused MALL-Resident Loop Controller (`inkling_loop_ctrl_fused`)

On paper, Inkling's rank-64 cross-pass controller (`2304 × 2 → 64 → 2304`, executed `96` times per forward pass across `24` looped visits × `4` streams `{Q, K, V, FFN}`) performs only `~128 GFLOP` at `M = 2048` (`~3 ms` compute). Yet our Pass 4A 13-stage profiler showed it burning **`120.29 ms` (`10.1%` of `pp2048`)** because 4 separate launches wrote and re-read a `37.7 MB` `d_ctrl_concat` tensor (`2048 × 4608 × 4 B`) across LPDDR5X 96 times — evicting the `32 MiB` MALL on every call.

Pass 4C's `k_inkling_loop_ctrl_fused_wmma` (`kernels/inkling_ops.hip`) slashed this **`2.27×` to `52.92 ms`** using two techniques:

1. **Algebraic Linearity Eliminates `d_ctrl_concat` Completely:** Because `norm_concat` applies *parameterless* RMSNorm (a scalar $1/\text{RMS}$ per row), scaling commutes with matrix multiplication:

$$W_{\text{down}} \cdot \begin{bmatrix} \frac{\text{cur}}{\text{RMS}(\text{cur})} \\ \frac{\text{msg}}{\text{RMS}(\text{msg})} \end{bmatrix} = \frac{1}{\text{RMS}(\text{cur})}\big(W_{\text{down,cur}}\cdot \text{cur}\big) + \frac{1}{\text{RMS}(\text{msg})}\big(W_{\text{down,msg}}\cdot \text{msg}\big)$$

   - **Stage A** streams `cur` once, accumulating both `cur @ W_down_cur^T` via FP16 WMMA and `sq_cur` in registers, scales by `rsqrtf(sq_cur / H + eps)`, repeats for `msg`, and stores the tiny `[16, 64]` bottleneck inside on-chip LDS `s_G[16][80]` (`2.5 KiB`) — **0 bytes written to DRAM**.
   - **Stage B** (inside the same launch!) runs `s_G @ W_gain^T` and `s_G @ W_forget^T` via FP16 WMMA, reads `cur` & `msg` with `float4`, applies `(c - fast_tanh(f)*c) + fast_tanh(g)*m`, writes `out`, and accumulates `sq_out`.
   - **Stage C** applies the optional in-place `RMSNorm` to `out` before advancing to the next persistent tile.

2. **Persistent Grid Capped to `<= 68` Workgroups (`< 32 MiB` MALL):**
   Each persistent workgroup (`256` threads, `BM = 16`, `24.5 KiB` LDS → `2 WGs/CU`) touches `16 × 3 × 2304 × 4 B = 442 KiB`. Capping concurrent workgroups at `<= 68` keeps the entire active working set at **`30.1 MB < 32 MiB` MALL**, so every repeat read of `cur`, `msg`, and `out` across Stages A, B, and C hits on-chip cache instead of DRAM!

---

## 2. Software-Unpacked `NVFP4 (106)` & `MXFP8 (107)` at `48.3 TFLOPS` (`87%` Peak)

AMD RDNA 3.5 (`gfx1151`) has **no native FP4 or FP8 matrix instructions**. Rather than double-quantizing Thinking Machines' official `NVFP4` (`L0..19`) and `MXFP8` (`L20..23`) MoE weights into K-quants, `kernels/inkling_quant.hip` unpacks them directly in registers into IEEE FP16 right inside the LDS loader feeding `v_wmma_f32_16x16x16_f16_w32`:

- **10-VALU-Op Bit-Exact `NVFP4` (`E2M1`) → `FP16` (`nvfp4_unpack8_half2`):** Every OCP FP4 magnitude `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}` maps to an exact FP16 bit pattern whose low byte is always `0x00` (`HI0 = 0x3E3C3800`, `HI1 = 0x46444240`). Using `__builtin_amdgcn_perm` (`v_perm_b32`), one lane unpacks **8 FP4 weights (1 `uint32`) into 4 exact `Half2` pairs in 10 VALU instructions** — zero LUTs, zero branches, zero bank conflicts.
- **2-at-a-Time `MXFP8` (`E4M3FN`) → `FP16` (`e4m3fn_u32_to_half2_pair`):** Every non-NaN `E4M3FN` byte (including all 7 subnormals) is an exact normal FP16 value; processing two bytes per 32-bit lane halves VALU unpack cost.
- **`512t BK=64` MoE `w13_situ` / `w2_accum` (`48.3 TFLOPS`):** Combining inline 32-element unpack with `512`-thread `BK=64` WMMA tiles (`2×` fewer barriers, `256 B` coalesced `s_A`) hits **`48.3 TFLOPS` (87% of `56.46 TFLOPS` peak)**, cutting Inkling MoE prefill `-100.2 ms` (`581.8 → 481.6 ms`) alongside a `32.0 KiB` XOR-swizzled `256t 128×128_bk64` dense kernel (`30.3 TFLOPS` Q5).

---

## 3. Zero-`kq_b` 3-Wave FlashAttention2 (Inkling-2-Mini)

Materializing Inkling's `[24 heads, 2048, 2048]` relative-position bias tensor `kq_b` would read/write `~19 GB` across 48 visits. `kernels/inkling_ops.hip` eliminates `kq_b` completely via a **zero-idle 3-wave (`96t`) full-D 3-GQA-head-shared FlashAttention2 prefill kernel**:

- **`20.5 KiB` LDS → `3 WGs/CU`**, XOR-swizzled `s_vt`, `exp2f` log2 online softmax, longest-first causal scheduling.
- Holds the 16-dim query projection `R` in registers and computes `dot16(R, rel_bias[clamp(q_pos - k_pos, 0, 1023)])` inline on every score tile (**0 bytes `kq_b` DRAM traffic**).
- Decode aligns Split-K stripes strictly to **absolute KV position** (`n_splits = 8` for `eff_kv <= 1024`), matching `_graph` (`M=1`) and `M=2..8` to **`29/29 EXACT(128)`** parity.

### 13-Stage `ABYSS_INKLING_PROFILE=1` Prefill Progression (`pp2048`, `Native-Q5`, `f16`)

| Stage (`ms / 2048 tok`) | Pass 4A (`hipMalloc`) | Pass 4B (`BK=64` MoE + 3w FA2) | **Pass 4C (Fused `loop_ctrl`)** | Savings (4A → 4C) |
| :--- | ---: | ---: | ---: | ---: |
| `moe_w13_situ` + `moe_w2_accum` (`48L`) | `581.84` | `480.00` | **`481.60`** | **`-100.24 ms`** |
| `attn_qkv_rel_sink_gate_proj` + `attn_wo` | `250.87` | `214.40` | **`213.50`** | **`-37.37 ms`** |
| `zero_kqb_flash_attn` (`40 SWA + 8 Full`) | `135.70` | `113.50` | **`114.70`** | **`-21.00 ms`** |
| **`loop_ctrl` (`24L × 4` rank-64 + bank)** | **`120.29`** | `115.56` | **`52.92`** | **`-67.37 ms` (`2.27×`!)** |
| All remaining stages (`attn_res`, `sconv`, router, head) | `101.34` | `100.54` | `102.03` | *LPDDR5X BW-bound* |
| **Total GPU (`target_gpu` · `host_overhead`)** | **`1,190.04 ms`** | **`1,024.00 ms`** | **`964.75 ms` (`4.15 ms` host = `99.6%` GPU!)** | **`-225.29 ms` (`2,186–2,211 t/s`)** |

---

## 4. `qwen4exp` 512-Expert CSR MoE (`230.1 GB/s` Decode & `6.45×` Prefill WMMA)

In `Qwen3.8-Flash-Next`, every one of the 48 layers routes `top-10` of `512` experts (`moe_ff = 640`). Grouping multi-token batches via a GPU **Compressed Sparse Row (CSR)** expert schedule (`unique_experts[u]`, `offsets[u..u+1]`, `*n_unique_ptr`, fused directly into `k_moe_softmax_topk` for `M=1` to save 48 launches/tok) avoids reading any shared expert twice:

- **Fused `k_native_moe_gate_up_to_q8_1` (`kernels/qwen4exp_native_quant.hip`):** Each WG owns 32 contiguous `N_ff` rows (`= 1 Q8_1 block`), computes `SiLU(gate) * up` in registers, reduces `amax`/`sum` in-wave, and writes `h_q8_1` directly to DRAM (zero FP32 writeback, zero quant launch).
- **16-Lane Half-Wave `sudot4` MoE Down (`k_native_moe_down_hw16`):** A full Wave32 reading `256` elements/step wastes 50% of lanes on the third iteration of `N_ff = 640 = 256 + 256 + 128`. Assigning **16 lanes (`lane16 = tid & 15`)** to 2 output rows processes `128` elements/step — **`640 / 128 = 5` exact full steps with 100% lane utilization**, driving all 48 cold-MALL `ABYSS_Q4_128Z6` MoE layers in **`5.77 ms` (`120.2 us/layer` = `230.1 GB/s`)**!
- **Zero-Atomic Deterministic Reduction:** Static grids exit immediately on `u >= *n_unique_ptr` (HIP-Graph safe) and write to deterministic per-slot staging buffers (`USE_TMP = true`, `0` FP32 `atomicAdd`, `0` `hipMemsetAsync`), delivering **`18/18` `128/128` bit-exact parity**.
- **Pass 6 Prefill MoE WMMA (`M_TILE=64, BK=64`):** Streams each active expert once into FP16 LDS across 8 waves, slashing `moe_gate_up` **`4.17×`** on `Native-Q4-HQ` (`1,367.8 → 328.2 ms/1024t`) and **`6.45×`** on `Mix-Q4-HQ` (`2,363.8 → 366.2 ms`), and `moe_down` **`4.84×`** (`944.8 → 195.3 ms`).
