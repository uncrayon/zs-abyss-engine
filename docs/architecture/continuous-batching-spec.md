# Continuous Batching & Multi-Agent Serving

!!! success "Status: Implemented & GPU-Certified (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `Qwen3.8-Flash-Next`)"
    The shared engine-agnostic serving core (`src/paged_kv.rs`, `src/scheduler.rs`, `src/serving.rs`, `src/sampler.rs`) and continuous-batching backends for **`Inkling-2-Mini`**, **`Qwen3.8-Flash-Next`**, and **`Qwen4-35B-A3B`** are implemented and running on AMD Strix Halo (`gfx1151`) across `turbo4` and `q8_0` KV caches — with zero external Cargo crates, zero leaked KV pages/slots, `B=1`/`B=2` batched `DFlash2`, and packed multi-sequence prefill.

---

## 1. Goals & Target Workloads

`abyss serve` pairs a multi-threaded HTTP/1.1 + SSE frontend (`src/serving.rs`) with a single-thread GPU continuous-batching scheduler (`src/scheduler.rs`) across the three MoE engines (**`Qwen4-35B-A3B`**, **`Inkling-2-Mini`**, and **`Qwen3.8-Flash-Next`**) for two primary production workloads at **`128K–256K` (`262,144`) token context**:

1. **Agentic Orchestrator + `>= 4` Concurrent Subagents (`>= 5` total sessions):**
   - Example: **Hermes**, **Pi**, or **OpenCode** running 1 long-lived parent orchestrator (`128K–250K` context) that spawns `>= 4` parallel subagents (`15K–40K` context each) across repeated waves.
   - **Hard requirement:** Finished subagents' KV cache and recurrent state MUST be reclaimed automatically with **zero leaks and zero OOM crashes**, while protecting the sleeping `200K` parent session from accidental eviction.
2. **Multi-User Continuous Serving (`2–4` simultaneous active users):**
   - Concurrent users continuously sending streaming chat, coding, and tool-calling requests without stalling each other during long prompt ingestion (`32K–250K`).
3. **Hardware Trajectory:**
   - **Primary build & certification target:** **AMD Strix Halo (`gfx1151`, RDNA 3.5)** — `128 GiB` unified LPDDR5X (`118 GiB` GTT), `256 GB/s` (`~210 GB/s` sustained), `40` CUs, Wave32 WMMA.
   - **Scale-out architecture target:** **AMD Instinct MI300X (`gfx942`, CDNA 3)** — `192 GiB` dedicated HBM3, `5.3 TB/s` (`20.7×`), `304` CUs (`7.6×`), Wave64 MFMA (FP16 + native hardware FP8).

### Non-Negotiable Engineering Constraints

- **Zero External Cargo Crates:** Pure Rust `std` (`std::thread`, `std::sync::mpsc`, `std::net::TcpListener`) + custom HIP C++. No `tokio`, `hyper`, or `axum`.
- **Zero (`0.0%`) `B=1` Regression:** Whenever `running_seqs == 1`, execution routes directly into the existing `B=1` + `DFlash2` (`M=8`) + replayable `M=1` HIP Graph fast path (hard merge gate: `<= 1.0%` delta vs. certified baselines).
- **100% Standard OpenAI Compatibility:** Must work out-of-the-box with **unmodified** OpenAI clients (**Hermes**, **Pi**, **OpenCode**, **Open WebUI**) over **both** `POST /v1/chat/completions` and `POST /v1/responses` — zero custom headers required for prefix caching or KV reclamation.
- **Target KV Quantization Formats:** `q8_0` and `turbo4` as first-class paged formats (`--dn-state-f16` for `Qwen3.8-Flash-Next` recurrent state).

---

## 2. MoE Workload Analysis (`128K–256K` Context)

Both MoE engines combine sparse expert FFN routing with hybrid attention (only a small fraction of layers hold global KV), giving `2–4×` smaller `256K` KV footprints and `2–3×` faster prefill than dense transformers.

### Verified Per-Context Footprints & Bandwidth (Strix Halo `gfx1151`)

| Metric | **`Inkling-2-Mini-Native-Q5-HQ`** (`26.07B`, `128×top-8` MoE) | **`Qwen3.8-Flash-Next-Native-Q4-HQ`** (`176.94B`, `512×top-10` MoE) |
| :--- | :--- | :--- |
| **GPU Weights (+ DFlash2)** | **`~16.5 GiB`** (`~91 GiB` free GTT) | **`~68.6 GiB`** (`~40–45 GiB` usable UMA headroom) |
| **Global KV Architecture** | `8` dense Full visits (`8 KV heads × 128`) | `12` sparse QSA layers (`2 KV heads × 256`) + `4×` pooled Indexer |
| **Global KV Bytes / Token** | `17 KiB` (`q8_0`) · `9 KiB` (`turbo4`) · `32 KiB` (`f16`) | `13.15 KiB` (`q8_0`) · `~6.7 KiB` (`turbo4`) · `24.4 KiB` (`f16`) |
| **Global KV @ `256K` (`262,144` tok)** | **`4.25 GiB`** (`q8_0`) / **`2.25 GiB`** (`turbo4`) | **`3.29 GiB`** (`q8_0`) / **`~1.6–1.7 GiB`** (`turbo4`) |
| **Active Recurrent State / Slot** | `3.66 MiB` `sconv` + `40L` SWA (`~85–170 MiB` `q8_0` / `~45–90 MiB` `turbo4`) | `36L` DeltaNet (`~54 MiB` `f16` S-matrix + convs ≈ `~65–125 MiB`) |
| **Worst-Case `5 × 256K` (0% shared)** | **`~22.5 GiB` (`q8_0`)** / **`~12.0 GiB` (`turbo4`)** (`~39 GiB` total) | **`~17.0 GiB` (`q8_0`)** / **`~9.0 GiB` (`turbo4`)** (`~78–86 GiB` total) |
| **Prefill Throughput (`2K → 128K → 250K`)** | `2,196 → ~1,050 → 725 t/s` (`O(N²)` Full attn drop) | `854 → 711 → 679 t/s` (nearly flat!) |
| **KV Bytes Read / Decode Step @ `256K`** | **`4.25 GiB` (`q8_0`) / `2.25 GiB` (`turbo4`)** | **`~0.12 GiB`** (`102 MiB` indexer + `2,051` keys — **`35×` less**) |

### Two Key Scaling Takeaways

1. **The `250K` KV-Bandwidth Crossover:**
   - **Short-to-medium context (`2K–64K`) & Hermes subagent workloads (`1 × 200K` parent + `4 × 25K` subagents):** **`Inkling-2-Mini` wins** on prefill TTFT (`2.6×` faster), memory headroom (`~91 GiB` free GTT), simpler recurrent state, and higher MoE expert overlap (`128` experts vs `512`).
   - **`4` *independent* users simultaneously decoding at `250K`:** **`Qwen3.8-Flash-Next` wins by `35×` on KV bandwidth** (`4 × 0.12 GiB = 0.48 GiB/step` ≈ `2.3 ms` vs `Inkling`'s `4 × 4.25 GiB = 17 GiB/step` ≈ `81 ms` on `210 GB/s` LPDDR5X).
2. **MoE Expert Fan-Out vs. Dense Amortization:**
   - At `B = 4`, independent tokens activate `~29/128` unique experts in `Inkling` and `~39/512` in `Flash-Next`, while all dense projections (QKV/O, shared expert, norms, LM head) and shared overhead amortize `4×`.
   - Projected Strix Halo decode throughput (`short–64K` ctx): **`Inkling` `B=4` `~85–105 t/s` agg (`~21–26 t/s/user`), `B=8` `~125–145 t/s` agg**; **`Flash-Next` `B=4` `~55–70 t/s` agg (`~14–18 t/s/user`)**, remaining nearly flat out to **`250K`**.

---

## 3. System Architecture

```mermaid
flowchart TD
    Clients["OpenAI Clients (Hermes / Pi / OpenCode / Open WebUI)"]
    HTTP["Threaded HTTP/1.1 + SSE Pool (std::thread, 0 crates)"]
    ChatAPI["/v1/chat/completions Adapter"]
    RespAPI["/v1/responses Adapter + previous_response_id Ring"]
    MetricsAPI["/v1/models, /v1/metrics, DELETE /v1/cache/sessions/{key}"]
    Chan["mpsc Channel: NewRequest / CancelRequest"]
    Sched["Single GPU Scheduler Thread (max_running_seqs = 8)"]
    Radix["Content-Addressed Radix Prefix Tree + Cost-Weighted Leaf Evictor"]
    KvPool["Unified GPU Paged KV Pool (page_size = 64 tokens)"]
    RecPool["Dual-Tier Recurrent Pool (8 GPU slots + Bounded Host-RAM Checkpoint LRU)"]
    FastPath["B=1 Fast Path: DFlash2 (M=8) + M=1 HIP Graph"]
    BatchPath["B>1 Path: Interleaved Chunked Prefill (512/1024) + Batched Decode (B<=8 q8_1)"]

    Clients --> HTTP
    HTTP --> ChatAPI
    HTTP --> RespAPI
    HTTP --> MetricsAPI
    ChatAPI --> Chan
    RespAPI --> Chan
    Chan --> Sched
    Sched --> Radix
    Radix --> KvPool
    Radix --> RecPool
    Sched -->|"running_seqs == 1"| FastPath
    Sched -->|"running_seqs > 1 or chunked prefill"| BatchPath
```

---

## 4. OpenAI API Surface (`/v1/chat/completions` & `/v1/responses`)

Both endpoints compile into a single internal `ScheduledRequest` struct (`prompt_tokens`, `sampling`, `stop_sequences`, `cache_key`, `stream_tx`) before entering the scheduler — **zero engine duplication**:

| Endpoint | Purpose & Key Capabilities |
| :--- | :--- |
| `POST /v1/chat/completions` | Full OpenAI Chat Completions (SSE streaming & non-streaming, tool calls, `reasoning_content`, `usage.prompt_tokens_details.cached_tokens`, `stream_options.include_usage`, optional standard `prompt_cache_key` / `user`). |
| `POST /v1/responses` | OpenAI Responses API adapter supporting `instructions`, `input` (string or structured `message`/`function_call`/`function_call_output`/`reasoning` items), flat `tools` schema, `max_output_tokens`, `reasoning.effort`, `prompt_cache_key`, named SSE events (`response.created`, `response.output_text.delta`, `response.function_call_arguments.delta`, `response.completed`), and **`previous_response_id` stateful chaining** via a bounded host-RAM response ring (`~256` entries). |
| `GET /v1/models` | Lists loaded model IDs and aliases. |
| `GET /v1/metrics` | Live JSON telemetry: `running_seqs`, `waiting_seqs`, `kv_pages_used / kv_pages_total`, `kv_pages_pinned`, `radix_prefix_hit_rate`, `evictions_total`, `ram_checkpoints_bytes`, `preemptions_total`. |
| `DELETE /v1/cache/sessions/{key}` | Optional explicit `< 0.1 ms` purge for clients that tag `prompt_cache_key` (never required for leak-free operation). |

### Instant Disconnect Cancellation

Each client `std::thread` monitors socket health during streaming and waiting. When a user clicks **Stop** or an agent kills a timed-out subagent (closing the TCP socket), the thread immediately emits `CancelRequest(req_id)` over `mpsc`. The GPU scheduler aborts that sequence on the very next decode step (`< 30 ms`), dropping its KV page `ref_cnt` and immediately freeing its active GPU recurrent slot.

### Prompt Determinism Guarantee

`src/openai_json.rs` preserves exact RFC-8259 JSON object key insertion order, and all chat renderers (`render_inkling_chat_prompt`, `render_qwen38_chat_prompt`, `encode_qwen4_chat_prompt`, and the `/v1/responses` normalizer) emit deterministic token sequences across turns so agent clients such as Hermes, Pi, and OpenCode sustain `> 99%` radix prefix hits.

---

## 5. Paged KV, Radix Prefix Tree & Zero-Leak Reclamation

### 5.1 Unified Page Size: `page_size = 64` Tokens

`page_size = 64` is chosen to align simultaneously across all four constraints:

1. **FlashAttention Tile Alignment:** 1 KV tile = 1 contiguous physical page → **1 single `int32` block-table lookup per `64`-token tile** (`~0.003%` bandwidth overhead; zero coalescing loss).
2. **`256K` Table Compactness:** `262,144 / 64 = 4,096` pages/sequence → only `16 KiB` block table per active slot.
3. **`Qwen3.8-Flash-Next` `4×` Lightning Indexer Alignment:** `64 / 4 = 16` pooled indexer entries per page — an exact integer! A single `block_table[seq, logical_page]` indexes **both** the `12L` QSA KV pages **and** the `12L` `4×`-pooled `Q8_0` Lightning Indexer pages.
4. **Dual-Architecture Coalescing:** Optimal for both RDNA 3.5 Wave32 (`gfx1151`) and CDNA 3 Wave64 (`gfx942` MI300X).

### 5.2 Content-Addressed Radix Prefix Tree

Every full `64`-token page is keyed by a chained 64-bit hash:

```text
page_hash[0] = hash64(SEED, tokens[0..64])
page_hash[i] = hash64(page_hash[i - 1], tokens[i*64 .. (i+1)*64])
```

- **Zero-Copy Prefix Sharing:** Shared system prompts, tool schemas, and codebase context across a parent orchestrator and 4 parallel subagents resolve to the **exact same physical GPU pages** (`ref_cnt = 5`).
- **Instant Pin/Unpin Lifecycle:** Running sequences hold `ref_cnt > 0` on every page in their chain. The millisecond a request completes or cancels, `ref_cnt` decrements back to `0` — making its unique leaf pages immediately eligible for zero-copy recycling. **Total GPU KV memory is fixed at startup (`--kv-pool-gb`) and can mathematically never leak or grow unbounded.**

### 5.3 Solving the "Parent Eviction" Bug: Cost-Weighted Leaf-First Eviction

Under naive LRU, a `200K` Hermes parent sleeping for `90s` while 4 short subagents run 32 tool calls has the **oldest** `last_used_at` timestamp and gets evicted ahead of finished `15K` subagent leaves (triggering a `~5 min` re-prefill).

Instead, when free pages are needed, the allocator evicts **unreferenced (`ref_cnt == 0`) leaf pages** in descending order of dampened cost-weighted idle score:

$$\text{evict\_score}(\text{leaf}) = \frac{\text{idle\_seconds} + 1.0}{\text{unique\_branch\_tokens}^{\alpha}} \quad (\alpha = 0.85)$$

- **Internal shared nodes** (e.g., shared system prompt / repo prefix with child branches) are **never evicted** while any child leaf exists.
- **Short one-off calls** (`2K–4K` auto-titles / summaries) and **finished short subagents** (`15K–30K`) receive `5×–50×` higher eviction scores than a sleeping `70K–200K` parent — so dead subagents are always harvested first without needing any custom headers, while the `+1.0` numerator floor and `α = 0.85` damping prevent stale deep branches from becoming permanently unevictable!
- **Bounded Idle TTL Reaper (`--cache-idle-ttl`, default `300s` for short leaves / `900s` for deep branches):** Ensures truly abandoned sessions are proactively reclaimed and never occupy RAM checkpoints indefinitely.

### 5.4 Dual-Tier Hybrid Recurrent State Pool

Because `Inkling`'s `sconv`+SWA (`48` visits) and `Flash-Next`'s `DeltaNet` (`36` layers) are Markovian per-sequence states that cannot be shared block-by-block like Full KV:

1. **Active GPU Slot Pool (`N_active = 8`):** Dedicated per-slot GPU recurrent buffers (`sconv` + SWA ring for `Inkling`; `DeltaNet` `--dn-state-f16` + Conv1D + PLE conv for `Flash-Next`).
2. **Bounded Host-RAM Checkpoint LRU (`--ram-checkpoint-gb`):**
   - Checkpoints are captured automatically at:
     1. **End of every turn** (`100%` hit on next turn),
     2. **System-prompt + tools boundary** (instant skip for every new subagent),
     3. **Periodic `16,384`-token stride during long prefill** (caps worst-case rollback after mid-conversation edits/forks to `< 16K` tokens).
   - **Resume Rule:** A prefix hit resolves to the deepest Radix node `P <= longest_token_match` that holds a valid recurrent checkpoint (page-aligned `P % 64 == 0`).
   - **`Inkling` `3×` SWA Snapshot Compression:** Even though GPU prefill uses `swa_kv_cap = 2048` (supporting `chunk <= 1024`), checkpoints copy **only the `1,024` live trailing SWA tokens** (`~49 MiB` in `turbo4`, `~89 MiB` in `q8_0`; `< 0.5 ms` transfer).
   - **Coupled Eviction:** Evicting a Radix leaf immediately drops its orphaned Host-RAM checkpoints — zero RAM leaks.

---

## 6. Continuous Batching Scheduler & Zero-Regression `B=1` Fast Path

### 6.1 Guaranteeing `0.0%` `B=1` Regression

1. **HIP Graph Compatibility With Paged KV:**
   - Existing `*_graph` kernels in `src/inkling_engine/target.rs` already read `d_step_pos` from a fixed device pointer.
   - Extending the `M=1` graph kernels to also read `d_slot0_block_table` (fixed `int32[4096]` device pointer, updated with 1 `int32` once every `64` tokens) preserves the **exact 48-visit single-launch replayable HIP Graph with zero recapture**.
2. **Runtime Fast-Path Dispatch (`running_seqs == 1`):**
   - When `running_seqs == 1` (and no queued prefill): dispatch directly into the existing **`B=1` + `DFlash2` (`M=8`) + HIP Graph** path.
   - When a 2nd request arrives: slot `0` finishes its in-flight verify step (`~100 ms`), commits accepted tokens into its existing Paged KV pages, and seamlessly joins `B=2` batched decode on the next tick with **zero KV copy**.
   - When `running_seqs` returns to `1`: `DFlash2` re-engages automatically (its tiny `5`-layer `2048`-window SWA cache resets cleanly from the next target step in `~1 ms`).

### 6.2 Interleaved Chunked Prefill (`chunk = 512 / 1024`) + Batched Decode (`B <= 8`)

Both `Inkling` (`src/inkling_engine/target.rs:1250`) and `Flash-Next` (`src/flash_next_engine/target.rs:425`) select their fastest **`q8_1` activation-quantized GEMM/MoE kernels specifically when `M <= 8`** (`MAX_VERIFY_M = 8`), switching to tiled WMMA GEMM for `M > 8`.

Therefore, the scheduler uses **Interleaved Chunked Prefill** rather than mixing `[512 prefill + 4 decode]` into a single `M = 516` launch:

- **Decode Tick (`M = B <= 8`):** All active decoding sequences run 1 token each in a single batched forward pass — staying **100% inside the ultra-fast `M <= 8` `q8_1` kernels**!
  - Existing `M`-token ops (`RMSNorm`, `QKV/O GEMM`, `MoE Router`, `MoE W13/W2`, `LM Head`, `Block-AttnRes`, `loop_ctrl`) require **zero kernel changes**.
  - Only **KV Store + Paged Attention** (indexed by `block_table[b]`, `pos[b]`) and **Recurrent ops** (`sconv`/SWA or `DeltaNet`/Conv1D, indexed by `slot_id[b]`) need `B`-sequence dispatch.
- **Prefill Chunk Tick (`M = 512` or `1024`, 1 sequence at a time):** Slices long incoming prompts (`32K–250K`) into `512`-token chunks (`~230–600 ms` on Strix Halo, `~15–30 ms` on MI300X), alternating with `2–4` batched decode ticks so active streaming users never freeze.
- **Adaptive `DFlash2` Gating (Tier B 2-Slot Pool):**
  - `running_seqs == 1` → `B = 1` `DFlash2` (`M <= 8`, HIP-Graph-captured 5-layer drafter).
  - `running_seqs == 2` → `B = 2` Batched `DFlash2` (`2` independent drafter SWA slots, `M_0 + M_1 <= 8` verified in ONE shared MoE/GEMM/HC pass; disableable via `ABYSS_B2_DFLASH=0`).
  - `running_seqs >= 3` → `M = B <= 8` replayable Batched HIP Graph decode + exact GPU Top-256 sampler (`100%` token utilization, zero wasted MoE experts on rejected drafts).
- **Graceful Preemption (Anti-OOM Safety Net):**
  - Default `--max-seqs 8` (overflow requests wait cleanly in FIFO/priority queue).
  - If running sequences grow past `95%` of `--kv-pool-gb` with zero evictable `ref_cnt == 0` pages remaining, the scheduler preempts the newest/lowest-priority running sequence (releasing its pages back to the pool and returning it to the front of the waiting queue) so active sequences complete cleanly instead of raising `hipErrorOutOfMemory`.

---

## 7. Memory Budgets (Strix Halo) & MI300X (`gfx942`) Scaling Blueprint

### 7.1 Strix Halo `128 GiB` Unified Memory Defaults

Because Strix Halo shares `128 GiB` between Linux host RAM and GPU GTT, both `--kv-pool-gb` and `--ram-checkpoint-gb` are strictly capped with safe defaults:

| Engine (Strix Halo `128 GiB` UMA) | GPU Weights | `--kv-pool-gb` (Capacity @ `256K`) | `8` Active Recurrent GPU Slots | `--ram-checkpoint-gb` | Total / OS Safety Margin |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Inkling-2-Mini` (`q8_0` / `turbo4`)** | `16.5 GiB` | **`32 GiB`** (`7.5×` `q8_0` / `14.2×` `turbo4`) | `~1.3 GiB` (`q8_0`) / `~0.7 GiB` (`turbo4`) | `4 GiB` (`~45–80` ckpts) | **`~54 GiB`** (`~74 GiB` free!) |
| **`Qwen3.8-Flash-Next` (`turbo4` / `q8_0`)** | `68.6 GiB` | **`18 GiB`** (`10.5×` `turbo4` / `5.4×` `q8_0`) | `~0.9 GiB` (`--dn-state-f16`) | `3 GiB` (`~25–45` ckpts) | **`~91 GiB`** (`~37 GiB` free!) |

### 7.2 Scaling to AMD Instinct MI300X (`gfx942`, `192 GiB` HBM3, `5.3 TB/s`, `304` CUs)

| Dimension | Strix Halo (`gfx1151`, RDNA 3.5) | AMD MI300X (`gfx942`, CDNA 3) |
| :--- | :--- | :--- |
| **Memory & Bandwidth** | `118 GiB` GTT (UMA) · `256 GB/s` | **`192 GiB` HBM3 (dedicated) · `5,300 GB/s` (`20.7×`)** |
| **Compute Units / Matrix** | `40` CUs · Wave32 · FP16 WMMA | **`304` CUs (`7.6×`) · Wave64 · FP16 + native FP8 MFMA** |
| **`Inkling-2-Mini` KV Capacity** | `32 GiB` (`~7.5–14` × `256K`) | **`~170 GiB` HBM3 free (`~40` `q8_0` / `~75` `turbo4` × `256K`)** |
| **`Flash-Next` 177B Residency** | `68.6 GiB` GPU + `26.8 GiB` **NVMe PLE** | **`95.4 GiB` ALL IN HBM3 (`--ple-in-vram`, 0 NVMe!) + `~90 GiB` KV (`~27–50` × `256K`)** |
| **Projected `Inkling` Throughput** *(est.)* | `B=1`: `44 t/s` · `B=4`: `~95 t/s` · `pp2048`: `2.2K` | **`B=1`: `~500–750 t/s` · `B=4`: `~1.2–1.8K` · `B=32`: `~3.5–5.5K` · `pp`: `25–45K t/s`** |
| **Projected `Flash-Next` Throughput** *(est.)* | `B=1`: `32 t/s` · `B=4`: `~65 t/s` · `pp250K`: `679` | **`B=1`: `~350–500 t/s` · `B=16 @ 250K`: `~1.5–2.5K` · `pp250K`: `12–20K t/s`** |

**Portability Boundary:**
- **100% Architecture-Agnostic (write once in Rust):** Threaded HTTP/SSE server, `/v1/chat/completions` & `/v1/responses` adapters, Continuous-Batching Scheduler, Paged KV Block Allocator (`page_size = 64`), Radix Prefix Tree, Cost-Weighted Evictor, Recurrent Slot Pool, and `--ple-in-vram` residency toggle.
- **GPU-Specific Kernel Boundary:** Existing HIP kernels use RDNA 3.5 Wave32 (`wmma`, `sudot4`). MI300X (`gfx942`) uses CDNA 3 Wave64 (`mfma`, including native `v_mfma_f32_16x16x32_fp8_fp8` for `Inkling`'s `MXFP8` weights). All newly written Paged-Attention and Batched-Step kernels will isolate warp-size and matrix primitives behind clean compile-time arch guards (`#if defined(__gfx942__) ... #else ...`) so Phase 3 plugs directly underneath Phases 1–2 with zero Rust scheduler changes.

---

## 8. Sampling Fixes & Per-Sequence Isolation

1. **Eliminated `top_p = 1.0` CPU Sort Stall (`src/sampler.rs`):** Previously, `top_p = 1.0` fell back to sorting all `200K–248K` vocabulary tokens on CPU (`+65 ms/step`), which serialized multi-user decoding. Skipping the full-vocab fallback sort when `top_p >= 0.9999` (alongside the HIP-graph-safe GPU Top-256 sampler) keeps per-sequence sampling under **`< 0.3 ms`**.
2. **Per-Sequence Independent Sampling:** Each active sequence retains independent `temperature`, `top_p`, `top_k`, `repeat_penalty`, `seed`, `stop_sequences`, `max_tokens`, and `reasoning_effort`.

---

## 9. Phased Implementation Plan & Acceptance Gates

### Phase 1 — Shared Serving Core + `Inkling-2-Mini` (First Target)

1. **Shared Core Modules (Engine-Agnostic):**
   - `src/paged_kv.rs` — `PagedKvPool` (`page_size = 64`), `RadixPrefixTree`, cost-weighted leaf-first evictor, idle TTL reaper, `RecurrentCheckpointStore`.
   - `src/scheduler.rs` — Single-thread continuous-batching scheduler (`--max-seqs 8`, interleaved chunked prefill `512`/`1024`, adaptive `DFlash2` gating, graceful preemption, cancel-on-disconnect).
   - `src/server.rs` — Multi-threaded `std::thread` HTTP/1.1 + SSE frontend implementing `/v1/chat/completions`, `/v1/responses` (incl. `previous_response_id`), `/v1/models`, `/v1/metrics`, and optional `DELETE /v1/cache/sessions/{key}`.
   - `src/sampler.rs` — Fix `top_p = 1.0` CPU sort stall.
2. **`Inkling-2-Mini` Paged & Batched Integration (`src/inkling_engine/`, `kernels/inkling_*.hip`):**
   - Paged `8L` Full KV (`q8_0` & `turbo4`, `page_size = 64`) + HIP-Graph-safe `d_slot0_block_table`.
   - `8`-slot GPU `sconv` + SWA ring pool (`swa_kv_cap = 2048`) + `1024`-token compressed Host-RAM SWA snapshots.
   - Batched `B <= 8` decode kernels for Paged Full Attention, SWA Attention, and `sconv`.
3. **Phase 1 Acceptance Gates (Certified on Strix Halo `gfx1151`):**
   - [x] `ABYSS_FORCE_CPU=1 cargo test` (`0` failed, `0` warnings) & `cargo build --release --bins` (`0` warnings).
   - [x] **`B=1` Zero-Regression Gate:** `Inkling-2-Mini` (`turbo4`, 256-tok prompt, 256 gen) prefill `160.7 ms → 146.8 ms` (`-8.6%` faster) and `B=1` `DFlash2` `48.20 → 47.74 t/s` (`-0.95%`, identical `84` steps & `3.05 tok/step`, bit-exact greedy parity).
   - [x] **Hermes 1-Parent + 4-Subagent Churn Stress Test:** `70,201`-tok (`turbo4`) and `37,169`-tok (`q8_0`) sleeping Parent + `5` waves × `4` concurrent subagents (`20` subagents) — **0 OOMs, 0 leaked KV pages/slots/RAM checkpoints**, Parent wake TTFT **`836.2 ms` (`127.9×` speedup)** on `turbo4` and **`508.4 ms` (`58.1×` speedup)** on `q8_0`.
   - [x] **4-User Continuous Serving Benchmark:** Simultaneous `/v1/chat/completions` + `/v1/responses` (with `previous_response_id` chaining) + instant mid-stream TCP disconnect cancel (`cancelled_requests_total = 1`, `0` leaks).

### Phase 2 — `Qwen3.8-Flash-Next` (`qwen4exp`) on the Same Scheduler

1. Paged `12L` QSA KV (`turbo4` & `q8_0`, `page_size = 64`) + unified `4×`-pooled Lightning Indexer (`16` entries/page, same `block_table`).
2. `8`-slot GPU `36L` DeltaNet (`--dn-state-f16`) + Conv1D + PLE dilated conv pool (with parallel multi-threaded NVMe PLE gather overlapped behind GPU Layer 0) + Host-RAM checkpoint LRU.
3. **Phase 2 Acceptance Gates (Certified on Strix Halo `gfx1151`):**
   - [x] **`<= 1.0%` `B=1` Zero-Regression Gate:** `Qwen3.8-Flash-Next` (`turbo4 + --dn-state-f16`) `B=1` serial `29.17 → 30.79 t/s` (`+5.6%` faster, `32.10 t/s` warm) and `B=1` `DFlash2` `37.94 → 43.44–45.56 t/s`, with `100%` exact `B=4 == B=1 DFlash2` greedy parity.
   - [x] **Hermes Deep Parent + 20 Subagents & 4-User Mixed Serving:** `78,017`-tok (`turbo4`) and `41,379`-tok (`q8_0`) sleeping Parent (exercising sparse Top-2051 QSA Lightning Indexer) + `5` waves × `4` concurrent subagents (`20` subagents) — Parent wake TTFT **`203.1 ms` (`610.5×` speedup)** on `turbo4` and **`305.5 ms` (`203.4×` speedup)** on `q8_0`, **0 OOMs, 0 leaked pages/slots**.

### Phase 2B — `Qwen4-35B-A3B` (`qwen4moe`) on the Same Scheduler (Implemented)

- Implements `ContinuousBatchBackend` in `src/qwen4_engine/mod.rs` with 64-token paged Sparse QSA KV (`f16` / `q8_0` / `turbo4`), `PackedPaged` multi-sequence prefill, `B = 1` native 1-layer MTP or 5-layer `DFlash2`, `B = 2` batched `DFlash2` (2-slot SWA pool), and `B <= 8` batched HIP Graphs.

### Phase 3 (Future) — AMD MI300X (`gfx942`) Kernel Backend

1. `#if defined(__gfx942__)` Wave64 MFMA (FP16 + native FP8 for `MXFP8`) kernel implementations underneath the identical Rust scheduler and Paged KV layer.
2. `--ple-in-vram` flag to place `Qwen3.8-Flash-Next`'s `26.8 GiB` PLE table directly in HBM3 (`0` NVMe reads).

---

## 10. Measured Strix Halo (`gfx1151`) Hardware Certification Results

All measurements below were captured directly on **AMD Strix Halo (`Radeon 8060S Graphics`, `gfx1151`, `128 GiB` UMA)** with `--ctx-size 262144 --max-seqs 8 --prefill-chunk 512` and `DFlash2` (`M = 8`) active:

| Engine & KV Format | Paged Pool Capacity | Load Time | `B=1` Serial (`--serve`) | `B=1` `DFlash2` (`--serve`) | `B=4` Batched Wall (Per-User) | 4-User Mixed + Cancel | Hermes Parent Context → Wake TTFT (Speedup) | Post-Purge Leaks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Inkling-2-Mini-Native-Q5-HQ` (`turbo4`)** | `16 GiB` (`29,127` pages = `1.86M` tok) | `2.66 s` | `39.85–43.9 t/s` | `47.74 t/s` (`-0.95%` vs CLI) | **`74.56 t/s`** (`20.0–21.9 t/s`) | `71.19 t/s` (`cancel=1`) | `70,201` tok (`70,144` hit) → **`836.2 ms` (`127.9×`)** | **`0` pages / `0` slots** |
| **`Inkling-2-Mini-Native-Q5-HQ` (`q8_0`)** | `16 GiB` (`15,420` pages = `987K` tok) | `2.49 s` | Certified | Certified (exact greedy parity) | **`73.38 t/s`** (`19.7–21.5 t/s`) | `69.81 t/s` (`cancel=1`) | `37,169` tok (`37,120` hit) → **`508.4 ms` (`58.1×`)** | **`0` pages / `0` slots** |
| **`Qwen3.8-Flash-Next-Native-Q4-HQ` (`turbo4`, `--dn-state-f16`)** | `18 GiB` (`41,391` pages = `2.65M` tok) | `4.11 s` | `30.79–32.10 t/s` (`+5.6%` vs CLI) | `43.44–45.56 t/s` | **`50.10 t/s`** (`14.8–17.9 t/s`) | `48.80 t/s` (`cancel=1`) | `78,017` tok (`78,016` hit) → **`203.1 ms` (`610.5×`)** | **`0` pages / `0` slots** |
| **`Qwen3.8-Flash-Next-Native-Q4-HQ` (`q8_0`, `--dn-state-f16`)** | `18 GiB` (`22,429` pages = `1.44M` tok) | `4.43 s` | `24.38 t/s` | `40.22 t/s` | **`52.73 t/s`** (`15.5–19.1 t/s`) | `49.50 t/s` (`cancel=1`) | `41,379` tok (`41,344` hit) → **`305.5 ms` (`203.4×`)** | **`0` pages / `0` slots** |

### Key Verified Takeaways

- **Hermes Multi-Wave Subagent Churn:** Across all four certified runs (`80` total concurrent subagents across `20` waves), every subagent hit `100%` of its shared system/tool prefix (`4,096` tok on Inkling, `4,672` tok on Flash-Next), completed without OOM or eviction of the sleeping deep Parent, and returned `/v1/metrics` to `running_seqs = 0, active_slots_used = 0, kv_pages_pinned = 0, kv_pages_private = 0`.
- **Explicit Session Purge (`DELETE /v1/cache/sessions/{key}`):** Verified reclaiming `518–1,146` private parent pages (`176–355 MiB` of Host-RAM recurrent checkpoints) in `< 1 ms` while preserving the shared Radix system prefix for subsequent subagents.
- **Standard OpenAI Endpoints:** Verified concurrent streaming on both `POST /v1/chat/completions` and `POST /v1/responses` (including `previous_response_id` stateful chaining) plus instant mid-stream TCP disconnect cancellation.

---

## 11. Tier A & Tier B Zero-Quality-Loss Optimizations (Certified)

All nine optimizations below are **mathematically lossless** (zero approximation, zero extra Cargo crates, zero quality loss) and independently toggleable via runtime environment variables:

### Tier A — Scheduler, Prefill, Batched HIP Graphs & GPU Sampling

1. **Skip `DFlash2` Prefill Feature Capture/Injection Before `prompt_len - 2048`:** Because the `DFlash2` SWA ring only retains the trailing `2,048` tokens, earlier prefill chunks skip target feature extraction and 5-layer drafter K/V injection completely.
2. **Dynamic Prefill Chunk Sizing & Short-Prompt Fast Path:** Expands prefill chunks to backend optimal (`1024` for `Inkling`, `2048` for `Flash-Next`) whenever `decoding_seqs == 0` while preserving `--prefill-chunk 512` during decode interleaving; skips the `< 192`-token `TurnEnd` split so short prompts complete in a single pass.
3. **Fused GPU Greedy Argmax on Final Prefill Chunk:** Returns `PrefillOutput::GreedyToken` (`4 B` D2H) instead of copying full `200K–248K` vocab logits when `temperature == 0` and no penalties apply.
4. **Replayable Batched HIP Graphs (`B = 1..=8`) + 8-Row Block-Table Shadow:** Captures full multi-sequence decode graphs for both `Inkling` and `Flash-Next` (`ABYSS_HIP_GRAPH=0` to disable), maintaining an 8-row host shadow table so `63/64` steps require `0 B` H2D and page-append steps copy only `4 B`.
5. **Exact HIP-Graph-Safe GPU Top-256 Sampler (`T > 0`):** Performs exact GPU Top-256 reduction (`~2 KiB` D2H) inside the batched graph with an automatic exact full-vocab D2H fallback whenever `top_p` tail probability requires `> 256` candidates — eliminating the `4 MiB` D2H + CPU vocab scan stall at `T > 0`.
6. **Pre-Allocated Pinned DMA for Recurrent Checkpoints:** Uses pre-allocated `PinnedBuf<u8>` DMA in `snapshot_slot_compact` and `restore_slot_compact` for both engines.

### Tier B — Drafter HIP Graphs, `B = 2` Batched `DFlash2`, Packed Prefill & `Q8_1` PLE

7. **HIP-Graph-Captured 5-Layer `DFlash2` Drafter + 2-Slot `B = 2` Batched `DFlash2`:**
   - Captures the 5-layer `DFlash2` noise block (`M = 8`) into replayable HIP Graphs keyed by `(slot, fixed_n_splits)` using a 12-byte device metadata header (`[base_pos, swa_len, anchor_token]`; toggle: `ABYSS_DFLASH_HIP_GRAPH=0`).
   - Adds a 2-slot `DFlash2` SWA ring pool (`~86 MiB` total) and `PackedPaged` `forward_verify_b2_paged` + `commit_verify_linear_slot_at` to verify **two concurrent users (`M_0 <= 4` + `M_1 <= 4`, total `<= 8` tokens) in ONE shared MoE/GEMM/HC pass** with exact lossless rejection sampling (toggle: `ABYSS_B2_DFLASH=0`; telemetry: `b2_spec_steps_total`).
8. **Packed Multi-Sequence Batched Prefill (`prefill_packed_paged`):** Packs `K = 2..=8` prefilling sequences (up to `effective_chunk` total tokens) into ONE shared MoE/GEMM/HC/AttnRes pass plus ONE batched LM-head pass for all finishing segments, amortizing short prompts and `< 64`-token `TurnEnd` tails across concurrent subagents (toggle: `ABYSS_PACKED_PREFILL=0`; telemetry: `packed_prefill_batches_total`).
9. **`Flash-Next` Layer-1 PLE `Q8_1` `sudot4` Acceleration:** Accelerates `w_ple_key` and `w_ple_value` GEMMs with `q8_1` `sudot4` in both `qwen4_ple_forward` (`M <= 8`) and `qwen4_ple_forward_batched` (`B <= 8`), reusing existing `gated` scratch with zero extra VRAM.

### Certified Strix Halo (`gfx1151`) Progression: Baseline → Tier A → Tier B

All runs measured on **AMD Strix Halo (`Radeon 8060S Graphics`, `gfx1151`)** with `--ctx-size 262144 --max-seqs 8 --prefill-chunk 512`, `turbo4` KV (`--dn-state-f16` for `Flash-Next`), and verified **`0` leaked pages/slots**:

| Model & Benchmark | Phase 1/2 Baseline | Tier A | **Tier B (Final)** | Total Gain vs Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **`Inkling-2-Mini` (`26B`, `turbo4`)** | | | | |
| Short-Prompt Cold TTFT (`48` tok) | `~390 ms` | `200.1–251.0 ms` | **`226.4–246.3 ms`** | **`-37%` to `-42%`** |
| `B = 1` `DFlash2` (`prompt=48, gen=96`) | `47.74 t/s` *(CLI `48.20`)* | `51.37 t/s` | **`53.18 t/s`** | **`+11.4%`** *(`+10.3%` > CLI)* |
| `B = 2` Concurrent (`T = 0.0` / `T = 0.7`, `gen=128`) | `~44–52 t/s` *(plain `M=1`)* | `~46–54 t/s` | **`61.54` / `68.25 t/s` pure** *(`34.6 + 33.6 t/s/u`)* | **`+26%` to `+31%`** |
| `B = 4` Steady-State (`T = 0.0` / `T = 0.7`, `gen=128`) | `74.56 t/s` *(`gen=96`)* | `75.02 t/s` (`82.0` pure) | **`77.61` / `76.61 t/s`** *(`82.82` / `81.52` pure)* | **`+4.1%`** *(`0` `T>0` tax)* |
| 4-User Mixed (`T = 0.7`) + Cancel | `71.19 t/s` | — | **`75.62 t/s`** | **`+6.2%`** |
| Hermes 5 Waves (`20` subagents) + Deep Parent Wake | `~10.9 s/wave` | `10.61 s/wave` (`18.1 t/s`) | **`9.96–10.03 s/wave` (`19.2 t/s`)** · `145K` wake **`746.9 ms` (`465×`)** | **`-8.4%`/wave** (`0` leaks) |
| **`Qwen3.8-Flash-Next` (`177B`, `turbo4`, `--dn-state-f16`)** | | | | |
| Short-Prompt Cold TTFT (`81` tok) | `409.6 ms` | `250.2–312.6 ms` | **`254.7–286.2 ms`** | **`-30%` to `-38%`** |
| Deep Parent Cold Prefill (`78K–116K` tok) | `629.1 tok/s` (`124.0 s` @ `78K`) | `734.9 tok/s` (`106.2 s` @ `78K`) | **`715.1 tok/s`** *(@ `116.6K`)* | **`+13.7%` to `+16.8%`** |
| `B = 1` `DFlash2` (`prompt=81, gen=96`) | — | `35.72 t/s` | **`39.18 t/s`** *(`41.51 t/s` @ `gen=128`)* | **`+9.7%` vs Tier A** |
| `B = 2` Concurrent (`T = 0.0` / `T = 0.7`, `gen=128`) | `~38–42 t/s` *(plain `M=1`)* | `~40–45 t/s` | **`52.62` / `61.15 t/s` pure** *(`27.7 + 33.5 t/s/u`)* | **`+35%` to `+45%`** |
| `B = 4` Batched (`T = 0.0`, `gen=96`) | `50.10 t/s` | `57.86 t/s` | **`61.51 t/s`** | **`+22.8%`** |
| `B = 4` Steady-State (`T = 0.0` / `T = 0.7`, `gen=128`) | `~50–52 t/s` | `60.60` / `60.91 t/s` (`68.4` pure) | **`64.89` / `64.57 t/s`** *(`71.07` / `70.62` pure)* | **`+25%` to `+30%`** |
| 4-User Mixed (`T = 0.7`) + Cancel | `48.80 t/s` | `54.74 t/s` | **`62.23 t/s`** | **`+27.5%`** |
| Hermes 5 Waves (`20` subagents) + Deep Parent Wake | `~19.1 s/wave` | `18.64–18.79 s/wave` (`10.3 t/s`) | **`17.46–17.53 s/wave` (`11.0 t/s`)** · `116.6K` wake **`238.6 ms` (`683×`)** | **`-8.4%`/wave** (`0` leaks) |
