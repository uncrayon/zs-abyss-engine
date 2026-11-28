# Qwen3.8-27B Dense (`v2` Engine)

**Abyss `v2`** (`src/qwen38_engine/` + `kernels/qwen38_{gemm,ops,dflash2,turbo4}.hip`) is a clean-slate Rust + custom `gfx1151` HIP engine engineered for **`Qwen/Qwen3.8-27B` (`Q8_0`, 27.05 GiB) + `DFlash2` (`1.92 GiB`)** across interactive coding (`1K–4K`) and full `256K` multi-turn agentic sessions.

---

## Model Topology & Speculative Dataflow

`Qwen3.8-27B` (`qwen35`) is a **64-layer hybrid dense Transformer** (`hidden = 5120`, `ffn = 17408`, `vocab = 248,320`, `ctx = 262,144`):

- **48 Gated DeltaNet layers (`(il + 1) % 4 != 0`):** Linear-time recurrent attention (`16` K heads, `48` V heads mapped via `kh = vh % 16`, `head_dim = 128`, `conv_kernel = 4`, `ssm_norm + SiLU(z_gate)`). State is constant `O(1)` in context length (`144.0 MiB` `S` + `5.6 MiB` Conv1D across all 48 layers).
- **16 Full GQA Attention layers (`il = 3, 7, ..., 63`):** `24` Q heads, `4` KV heads (`6:1` GQA), `head_dim = 256`, fused `[Q | gate]` (`* sigmoid(gate)`), QK-RMSNorm, partial IMROPE (`n_rot = 64`).
- **5-Layer GPU-Resident `DFlash2` Drafter:** Taps target hidden states at layers `[6, 20, 34, 48, 62]`, projects `[T, 25600] → [T, 5120]`, maintains a `40 MiB` 2048-slot F16 SWA ring, runs dynamic `conv2`, and feeds a raw-`Q8_0` rank-256 selector.

```mermaid
flowchart TD
    REQ["OpenAI /v1/chat/completions"] --> TOK["O(N) qwen35 Tokenizer (34M tok/s) + Prefix Cache"]
    TOK -->|"Delta tokens (chunk <= 1024)"| PRE["Chunked Prefill: Double-Buffered pinned_embd[2]"]
    PRE -->|"1buf INT8 WMMA (31.6 TOPS) + Chunk-16 WY/UT DeltaNet (42.9 ms) + WMMA FlashAttn"| DSW["Inject Taps [6,20,34,48,62] -> DFlash2 2048-SWA Ring"]
    TOK -->|"Speculative Round"| DRAFT["5L GPU DFlash2 (15.3 ms): 7-row Top-16 + Rank-256 Selector -> 7.6 KiB D2H -> M=16 Tree"]
    DRAFT --> VERIFY["64L Target Verify (M=16): sudot4 GEMMs + Heavy-Light DFS DeltaNet + GQA x M WMMA Attn"]
    VERIFY --> ARGMAX["160-WG Persistent Zero-Logits Argmax (6.10 ms, 64 B D2H)"]
    ARGMAX --> COMMIT["3-Launch Batched Commit (2.8 ms): 48L Conv1D + 48L DeltaNet + 16L KV -> SSE"]
```

---

## Hardware Roofline Findings That Shaped `v2`

1. **Zero-Copy `mmap + hipHostRegister(RO, 32 MiB)` Matches `hipMalloc` Within `0.4%`:** Raw unaligned `34 B` GGUF `Q8_0` streams at **`225.77 GB/s`** zero-copy vs `226.62 GB/s` `hipMalloc` (and `< 1–2%` delta vs SoA repacking inside real `sudot4` GEMMs) — eliminating `28 GiB` of weight duplication and giving `~2.0 s` loads.
2. **The `sudot4` Verify Cliff — `M = 8 → M = 16` Costs `+0.0%` Latency:** On real FFN shape `5120 × 17408` (`94.70 MB` raw `Q8_0`), 2-row/wave `sudot4` runs in `0.423 ms` (`M=1`), `0.430 ms` (`M=8`), and **`0.429 ms` (`M=16`, `220.8 GB/s`)** before hitting a VGPR spill cliff at `M=32` (`0.582 ms`, `+35.3%`). That single curve dictated hybrid dispatch (`M <= 24` → `sudot4`, `M >= 25` → INT8 WMMA) and default **`--tree-budget 16 --tree-temp 1.75`**, delivering **`31.41 tok/s` (`f16`) / `32.58 tok/s` (`turbo4`)** (`4.1–4.3×` over `7.58 tok/s` serial).
3. **Single-Pass `1buf` INT8 WMMA Prefill (`31.6 TOPS`):** Register microbenchmarks proved `v_wmma_i32_16x16x16_iu8_w32` peaks at **`55.71 TOPS`** (equal to FP16 `56.46 TFLOPS`, not `2×`). Keeping LDS `<= 24 KiB` (`1buf` vs `41 KiB` `2buf`) preserved occupancy and hit **`30.6–31.6 TOPS`** (`56.7%` peak), cutting 1K HTTP TTFT from `8.15 s` → **`1.98–2.00 s`**.
4. **Chunk-16 WY/UT FP16-WMMA DeltaNet Prefill (`14.5×` Faster):** Holds `S[128, 128]` 100% in VGPRs (`Float8 S0..S7`) with zero-LDS register C→B transposes (`__shfl_xor(..., 16)` + `v_perm_b32`), `kh`-grouped scheduling, and an exact blocked 4×4→8×8→16×16 lower-triangular inverse `(I + A)^{-1}` (`20.8 KiB` LDS, **`42.9 ms`** across 48L at `T=1024`).
5. **Zero-Copy Heavy-Light DFS DeltaNet Tree Verify (`7.33 ms` 48L):** Compiles a Heavy-Light DFS tape visiting light branches first and descending into the heaviest child without checkpointing. By the Heavy-Light bound ($M \ge 2^{d+1}-1$), `M <= 30` needs at most **3 checkpoints in dynamic LDS (`24 KiB`)** and **0 bytes** of global state copying, followed by a single-launch 48L coalesced replay commit (`1.63 ms` @ `188 GB/s`).

---

## Breaking the 250K Decode Wall: Scalar FP32 → GQA×M FP16 WMMA Split-K

On the 250K Hermes audit, Abyss `v2` achieved **`97.5/100`** across all three KV modes with `97.4%` prefix cache hits on turns 10–20 — yet decode dropped to `8.1–8.9 tok/s`. Profiling revealed why: **prefix caching skips *prefill*, not *decode* attention**. Each `M=16` round at 250K computes **`1.57 TFLOPs`** (`16L × 24Q × 16M × 250K × 256 × 4`), which was compute-bound on scalar FP32 (`526–585 ms/rd` vs `19–73 ms` DRAM floor).

Because **`6` GQA heads × `16` tree nodes = `96` queries share every loaded KV token** (`192 FLOPs/element`), moving decode attention (`total_kv > ABYSS_WMMA_DECODE_MIN_CTX`, default `4096`) onto **transposed GQA×M FP16 WMMA Split-K (`<= 64` splits)** slashed 16L 250K attention **`5.4–7.7×`**:

| KV Mode | 16L Attn @ 250K (Before → After) | Live 250K Target Round (Before → After) | Live Prose Decode | Agentic Decode (`@ 80%` Acc) | Peak GTT (`256K`) | `M=1 == M=16` Parity |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| **`q8_0`** | `578.6 → 74.9 ms` (**`7.73×`**) | `733.3 → 220.0 ms` (**`3.33×`**) | **`18.45 tok/s`** | **`~25.8 tok/s`** | `9.73 GiB` | **`64/64 EXACT`** |
| **`f16`** | `536.0 → 84.3 ms` (**`6.36×`**) | `693.3 → 229.3 ms` (**`3.02×`**) | `18.07 tok/s` | `~24.8 tok/s` | `17.23 GiB` | **`64/64 EXACT`** |
| **`turbo4`** | `526.4 → 97.3 ms` (**`5.41×`**) | `679.9 → 246.1 ms` (**`2.76×`**) | `14.61 tok/s` | `~23.2 tok/s` | **`5.48 GiB`** (`-68.2%`) | **`64/64 EXACT`** |

!!! tip "Post-WMMA KV Mode Selection for 27B"
    - Use **`--kv-type q8_0`** for fastest `128K–250K` prefill (`120–138 tok/s`) AND fastest 250K decode (`220.0 ms/rd`, 2 WMMA matmuls vs `turbo4`'s 3 incl. QJL).
    - Use **`--kv-type turbo4`** for fastest `1K` decode (`32.58 tok/s`) and minimal 256K GPU footprint (`5.48 GiB` GTT, **0.0** accuracy loss at `254K`).
    - `--kv-type f16` is strictly dominated by `q8_0` on memory, prefill, and 250K decode.

---

## Three Bit-Exact & Correctness Catches Solved in `v2`

1. **Split-K & FP16 Softmax Parity Drift (Tok `59/512`):** Fixed with an `M`-independent power-of-2 Split-K ladder (`<= 64` splits), logical `tree_nth_set_bit` indexing, zero-padded `M=1` sharing the exact WMMA kernel above `4096`, and `#pragma clang fp reassociate(off)` (`0.000e+00 ULP`).
2. **DeltaNet `verify_core` vs `commit_batched` `sk` Order:** Aligned `commit_batched` to contiguous `sk_lo (0..15) + sk_hi (16..31)` matching `verify_core`'s `k8_sum`, unlocking `512/512` (1K), `128/128` (4K), and `64/64` (32K–250K) bit-exact parity.
3. **Multi-Chunk Prefill `pinned_embd` Async H2D Race (P0):** Caught during 23K needle testing when chunk `k+1` overwrote `pinned_embd` before chunk `k`'s DMA completed. Fixed with double-buffered `pinned_embd: [PinnedBuf<f32>; 2]` + `[HipEvent; 2]` for full CPU/GPU overlap with zero stalls.
