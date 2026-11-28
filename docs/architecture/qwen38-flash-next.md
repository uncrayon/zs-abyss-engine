# Qwen3.8-Flash-Next (177B `qwen4exp` Sparse MoE)

**Abyss Flash-Next** (`src/flash_next_engine/` + `kernels/qwen4exp_{quant,ops,native_quant,turbo4,dflash2}.hip`) runs **`Qwen/Qwen3.8-Flash-Next` (`176.94B` total / `6.671B` active)** across `962` zero-spill `gfx1151` kernels (`0` warnings, `0` spills, `0` FP32 atomics), achieving **`854.0 tok/s`** short prefill, **`678.8 tok/s`** prefill at `250.5K`, **`75.81 tok/s`** interactive DFlash2 decode, and **`100.0 / 100`** on 250K real Hermes agentic audits in **`2.98 GiB` Peak GTT**.

---

## Four Architectural Primitives of `qwen4exp`

`Qwen3.8-Flash-Next` (`hidden = 2560`, `n_layers = 48`, `vocab = 248,320`, `ctx = 262,144`) breaks far beyond standard dense or MoE transformers by combining four new subsystems (`120.80B` routed MoE + `51.20B` Layer-1 PLE + `4.31B` always-active dense backbone + `0.64B` `token_embd`):

```mermaid
flowchart TD
    REQ["OpenAI /v1/chat/completions (64 MiB JSON)"] --> CACHE["resolve_prefix_cache_plan() + FlashNextCheckpointStore"]
    CACHE -->|"Prefill (Pass 6, chunk=1024)"| PRE["FP16 WMMA Dense + 512-Expert MoE + 3-Launch FP16-xn HC + Pooled QSA"]
    CACHE -->|"Serial M=1 (2-Part HIP Graph)"| G0["graph_l0: hc_init + Layer 0 (reads *d_step_pos)"]
    G0 -->|"Overlapped CPU Gather during L0 (0.046 ms!)"| PLE["NVMe-Lazy MADV_RANDOM 51.2B PLE (16 rows = 1.44 KB -> 10 KiB H2D)"]
    PLE --> GR["graph_rest: Layers 1..47 (36L DeltaNet + 12L Sparse QSA + 48L 512x10 MoE) + LM Head"]
    CACHE -->|"Speculative (--draft-len auto)"| DRAFT["5L GPU DFlash2: 4-Stream HC Mean Taps + sub32 LM Head + Bellman Chain (M=4..8)"]
    DRAFT --> VER["Rollback-Safe Verify (M=4..8, 0 Atomics) -> 3-Launch Commit -> SSE"]
```

### 1. 4-Stream Hyper-Connections (`hc_count = 4`, `low_rank = 320`, `hc_dim = 10,240`)
Replaces every `attn_norm`/`ffn_norm`/`output_norm` with a 4-stream residual `[2560, 4, T]` (`97` `hc_mix` calls/token, `640.6M` always-active params). Early `ABYSS_FLASH_PROFILE=1` traces exposed `hc_mix_combine` burning **`12.82 / 20.51 ms`** at `52 / 33 GB/s` because `N=320, K=10240` left 50–75% of the 40 CUs idle! Our **3-launch zero-atomic Split-K `hc_mix_q8_1`** (fusing `w_inject` into extra `blockIdx.x` WGs and eliminating `gate_raw` DRAM R/W) slashed `hc_mix` to **`3.33 ms` (`M=1`) / `4.65 ms` (`M=8`)** with bit-exact determinism.

### 2. Layer-1 51.2B NVMe-Lazy PLE Table (`-26.82 GiB` GTT/RAM)
`per_layer_token_embd.weight` (`[160, 320,001,536]`, `26.82 GiB` in `IQ4_NL`) is a 16-bucket XOR trigram hash table touching only **`1.44 KB/token`** at Layer 1. Isolating it onto its own shard (`0` GPU spans, `madvise(MADV_RANDOM)`), overlapping CPU gather behind Layer 0 (**`0.046 ms`** warm), and adding `std::thread::scope` parallel QD=32 gather for prefill (`750–967 ms → 42–96 ms`) frees **`26.82 GiB`** of unified memory and slashes warm startup to **`1.37–1.79 s`** (vs `35–102 s` in `llama.cpp`).

### 3. Hybrid 3:1 Attention: 36 Gated DeltaNet + 12 Sparse QSA (4× Pooled Lightning Indexer)
- **36 Gated DeltaNet layers (`il % 4 != 3`):** Same `16K/48V, D=128` geometry as 27B, but with **`sigmoid(z)` output gating** (not `silu(z)`) and optional `--dn-state-f16` halving recurrent bandwidth from `236 → 123 MB/tok`.
- **12 QSA Sparse Full-Attention layers (`il = 3, 7, ..., 47`):** `24Q / 2KV` (`12:1` GQA, `D=256`) paired with a 4-head **Lightning Indexer** (`compress_ratio = 4`, `D=128`, `BF16`). Instead of storing `262K` raw indexer keys + wasted V (`2.30 GiB` in `llama.cpp`), Abyss maintains an `18 KiB` 3-token tail buffer and caches **already mean-pooled + RMSNorm'd + IMRoPE'd 4-token blocks** (`65.5K` blocks = **`102 MiB` `Q8_0` / `192 MiB` `F16`** across all 12 layers at `262K`!).
- **Top-2051 Sparse `TurboQuant4` (`0.56 ms` across 12L at `262K`):** Because `qwen4exp` has only `2` KV heads (`272 B/slot` in `turbo4`), the entire `262,144`-token KV cache fits in **`1.59 GiB`** (**`1.95 GiB`** pure context, **`2.97–3.28 GiB`** total Peak GTT!), and target round latency grows by only **`+7.2 to +9.5 ms`** from `4K → 250.5K`!

### 4. 48 × 512-Expert Top-10 MoE + Shared Expert & 2-Part `M=1` HIP Graph
- Every layer routes `top-10` of `512` experts (`moe_ff = 640`, SwiGLU) + scalar sigmoid-gated shared expert.
- **2-Part `M=1` Replayable HIP Graph:** Splits serial decode into `graph_l0` (`hc_init + L0`) → overlapped CPU PLE gather → `graph_rest` (`L1..47 + LM head`, calling 5 `_graph` device-pointer QSA exports keyed by `DecodeGraphBucket::{DenseShort, DenseMid, SparseLong}`), delivering **`+7.8%`** serial decode (`32.52–33.02 tok/s`) with `128/128` exact parity.

---

## Honest Roofline: Why 512-Expert MoE Rejects Wide `M=16` Trees

On `225.8 GB/s` Strix Halo LPDDR5X, verifying `M` draft tokens on a 512×top-10 MoE activates the **union** of routed experts across all `M` tokens ($E_{\text{unique}}(M) = 512(1 - (502/512)^M)$):

- `M = 1`: `10` experts/layer (`~4.52 GB` active in `Native-Q4-HQ`)
- `M = 8`: **`48.8–74.7` unique experts/layer** (`9.6–13.4 GB/round`)
- `M = 16`: **`87.1–138.6` unique experts/layer** (`15–23 GB/round`) — **slower** than `M = 8` because DFlash2 caps accepted tokens at `block_size = 8`!

Therefore, `src/flash_next_engine/drafter.rs` uses a **Bellman-optimal linear chain (`+5.3%` over greedy)** paired with **`--draft-len auto`** confidence-adaptive truncation (`M ∈ [4..8]`, **`+4.9–7.4%`** over fixed `M=8`), reaching **`75.81 tok/s`** (`code_128 turbo4`) and **`51.01 tok/s`** backend decode at `227K` real Hermes!

---

## Pass 6 Prefill WMMA Breakthrough (`854 t/s` @ 2K, `678.8 t/s` @ 250.5K)

Pass 6 upgraded strictly `M > 8` prefill (**zero changes to `M=1..8` decode or HIP Graphs**), cutting 1024-token GPU prefill **`3.44×`** (`3,974 → 1,153.8 ms` on `Native-Q4-HQ` `f16`) and **`3.04×`** (`4,462 → 1,470 ms` on `Mix-Q4-HQ`):

| Optimization in Pass 6 | Mechanism | Measured Impact |
| :--- | :--- | :--- |
| **Vectorized Dense & Shared-Expert WMMA** | 6-VALU `v_perm_b32 + v_pk_fma_f16` (`0x6400` trick) & 7-VALU `Q8_0` unpack into `128×128 BK=32` / `64×64 BK=64` single-buf LDS (`28.4 TFLOPS`) | `shexp_proj` **`8.84–11.08×`** faster (`247.6 → 28.0 ms`); `gdn_proj` **`2.70×`** faster |
| **512-Expert MoE Prefill WMMA** | Streams each active expert once into FP16 LDS for `M_TILE=64, BK=64` 8-wave fused `gate+up+SwiGLU` & `down` WMMA + 1-WG/tok reduce | `moe_gate_up` **`4.17×`** (`Native`) / **`6.45×`** (`Mix`); `moe_down` **`4.84×`** (`Native`) |
| **3-Launch FP16-`xn` MALL-Resident HC WMMA** | Emits `_Float16 xn_f16` (`20.97 MiB < 32 MiB` MALL vs `41.94 MiB` FP32!) into `BM=64 BN=64 BK=64` N-fastest split-wave WMMA | `hc_mix_combine` **`2.66×`** (`467.6 → 175.8 ms` Native; `177.3 ms` Mix) |
| **Unified GQA-12 QSA & `turbo4` QJL WMMA** | 4-wave `22 KiB` LDS FP16 WMMA with `±1.0h` QJL sign WMMA + `64×64` `project_s` + `DEFAULT_PREFILL_CHUNK=1024` + QD=32 parallel PLE | `Native-Q4-HQ`: **`854.0 t/s` @ 2K** (`+35.4%` vs `b12623`), **`678.8 t/s` @ 250.5K** (`3.55×`, `3.28 GiB` GTT); `Mix-Q4-HQ`: **`690.9 t/s`** (`+9.6%` vs `b12623` on identical GGUF!) |

---

## Two Real-World 250K Bugs Caught & Permanently Fixed

1. **Upstream `convert_hf_to_gguf.py` `compress_ratios = [0; 48]` Bug:** Upstream conversion emitted zeros instead of `4` on the 12 QSA layers, silently turning sparse attention into `O(N²)` dense attention (`53.8 t/s` prefill, `363 ms/rd` at 131K). Fixed inside `abyss_pack.rs::build_shard_header` AND guarded with a defensive runtime fallback (`idx_top_k > 0 → 4`) in `FlashNextSpec::from_gguf` — instantly lifting 131K prefill **`3.8×`** and decode **`4.9×`**.
2. **Prefix-Cache Wipe Across `bench_no_draft ↔ use_drafter` Transitions:** Extracted pure `resolve_prefix_cache_plan()` so `common_prefix_len` is computed *before* any draft-sync reset, falling through cleanly to `checkpoints.find_best(..., use_drafter)` (`is_swa_complete()` guarded) for `83–91%` multi-turn cache reuse.
