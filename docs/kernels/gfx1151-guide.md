# AMD RDNA 3.5 (`gfx1151`) HIP Kernel Guide

Every custom kernel in `zs-abyss-engine` (23 `.hip` translation units, **0 warnings, 0 VGPR/SGPR register spills, 0 `ScratchSize`**) is engineered from first principles around **AMD Strix Halo (`gfx1151`, RDNA 3.5)** hardware rooflines. Whether you are reading a HIP kernel for the first time or porting algorithms to NVIDIA CUDA, this guide explains the silicon model and every core optimization pattern.

---

## Strix Halo (`gfx1151`) Hardware Specifications & Measured Rooflines

Before writing production kernels, we calibrated the actual silicon ceilings of **Radeon 8060S (`gfx1151`)** via standalone microbenchmarks:

| Hardware Resource | Specification / Measured Ceiling | Why It Matters in Kernels |
| :--- | :--- | :--- |
| **Compute Units / SIMDs** | **40 CUs** (`20` WGPs, `80` SIMD32s) | Launch `>= 80–160` workgroups to saturate every CU (`Split-K` when `N` is small like `hc_down N=320`) |
| **Wavefront Width** | **`Wave32`** (32 lockstep lanes!) | **1:1 twin of NVIDIA `Warp32`!** All shuffles, ballots, and butterflies port cleanly without Wave64 rewrites |
| **VGPRs / Lane** | `256` max (`> 256` spills to slow scratch!) | Keep every kernel strictly **`ScratchSize = 0`**; monitor with `-Rpass-analysis=kernel-resource-usage` |
| **LDS (Shared Memory)** | **`64 KiB` / CU** (`32` × 4-byte banks) | `<= 21 KiB` → `3 WGs/CU`; `<= 32 KiB` → `2 WGs/CU`; `> 32 KiB` (`41 KiB` `2buf`) halves occupancy! |
| **L1 / L2 / MALL Cache** | `32 KiB` L1 / `2 MiB` L2 / **`32 MiB` MALL** | Cap persistent working sets `< 32 MiB` (e.g. `inkling_loop_ctrl_fused` `<= 68` WGs = `30.1 MB`, FP16 `xn_f16` = `20.97 MiB`) |
| **Unified DRAM Bus** | 256-bit LPDDR5X-8000 (`256 GB/s` peak) | **`225.8 GB/s`** sustained raw `Q8_0` (`242.1 GB/s` SoA = `94.6%` peak) |
| **Measured FP16 WMMA** | **`56.46 TFLOPS`** (`v_wmma_f32_16x16x16_f16_w32`) | Prefill MoE hits **`48.3 TFLOPS` (`87%` peak!)**; ridge point **`~249 FLOPs/byte`** |
| **Measured INT8 WMMA** | **`55.71 TOPS`** (`v_wmma_i32_16x16x16_iu8_w32`) | **Equal to FP16** (~32 cyc/SIMD32 @ ~2.76 GHz) — disproving the textbook `2×` INT8 assumption on RDNA 3.5! |

---

## Execution Hierarchy & Mental Model

```text
GRID  (entire launch — e.g. grid = (4 kv_heads, 1 q_block, 64 splits) = 256 Workgroups)
 └── WORKGROUP / Block (blockIdx.{x,y,z} — runs on 1 CU, shares 64 KiB LDS)
      ├── WAVEFRONT 0  (wave = threadIdx.x >> 5 — 32 lanes in lockstep on 1 SIMD32)
      │    ├── Lane 0  (lane = threadIdx.x & 31)
      │    ...         ──► 1-cycle register exchanges via __shfl_xor / RDNA3 DPP
      │    └── Lane 31
      └── WAVEFRONT W-1 (we use 2..24 waves depending on LDS & VGPR budget)
```

Whenever you open any kernel in `kernels/`, identify three lines first:

```cpp
const int tid  = threadIdx.x; // 0 .. blockDim.x - 1
const int wave = tid >> 5;    // which 32-thread wavefront
const int lane = tid & 31;    // seat 0..31 inside the wavefront
```

Ask: *what output tile does one Workgroup own, what sub-tile does one Wave own, and which exact elements live in one Lane's VGPRs?*

---

## Core `gfx1151` Optimization Patterns Used Across Abyss

### 1. Coalesced 128-Bit Loads & Memory-Bound vs. Compute-Bound Regimes

- **Decode (`M = 1..24`):** Reading gigabytes of weights for a handful of tokens gives arithmetic intensity `2–32 FLOPs/byte << 249` ridge point. Kernels issue coalesced 128-bit `uint4`/`float4` bursts and feed hardware **`__builtin_amdgcn_sudot4`** (`4` INT8 MACs in 1 instruction) with **latency hiding** (issuing global weight loads *before* `__syncthreads()`).
- **Prefill (`M >= 32..2048`) & Long-Context GQA×M Decode (`M = 16`):** Arithmetic intensity exceeds `192–249 FLOPs/byte`. Kernels tile weights and activations into single-buffered LDS (`<= 24–32 KiB`) and saturate `v_wmma_*_16x16x16`.

### 2. LDS Bank Conflicts: Padding vs. XOR Swizzling

LDS is split into **32 four-byte banks** (`bank = (byte_addr / 4) % 32`). Simultaneous accesses to the same bank serialize up to `32×`:

- **Padding:** Declare `float s_swiglu[M_MAX][33]` or `Int4 s_w_q[BK][BN][3]` (`48 B` = `32 B` payload + `16 B` pad, preserving 16-byte `ds_read_b128` alignment while shifting bank strides).
- **XOR Swizzling (zero wasted bytes!):** Store `(row, col)` at `col ^ (row & 7)` (used in `qwen38_ops.hip`, `qwen38_turbo4.hip`, `inkling_quant.hip` `32 KiB` `128×128_bk64` dense, and `inkling_ops.hip` FlashAttention2 `s_vt`), ensuring both row-major stores and column-major reads hit 32 distinct banks in 1 cycle.

### 3. Single-Cycle Byte-Permute Unpacking (`v_perm_b32`) & FP16 Bias Trick

On RDNA 3.5, `__builtin_amdgcn_perm(hi, lo, sel)` (`v_perm_b32`) unpacks quantized nibbles/bytes directly into IEEE FP16 pairs inside registers with zero lookup tables and zero LDS conflicts:

- **Zero-LDS WMMA C→B Transpose (`qwen38_ops.hip`):** 4× `__shfl_xor(..., 16)` + 8× `v_perm_b32` interleave even/odd FP16 rows straight out of FP32 accumulators without touching LDS.
- **6-VALU `ABYSS_Q4/Q5` & K-quant FP16 Unpack (`qwen4exp_native_quant.hip`):** Uses the `0x64006400u` IEEE FP16 bias trick + `v_perm_b32` + `v_pk_fma_f16` (and 7-VALU `qw ^ 0x80808080u` for signed `Q8_0`).
- **10-VALU `NVFP4 (E2M1)` → `FP16` (`inkling_quant.hip`):** Exploits the fact that all 8 OCP FP4 magnitudes have exact FP16 encodings with low byte `0x00` (`HI0 = 0x3E3C3800`, `HI1 = 0x46444240`), unpacking 8 FP4 weights per `uint32` into 4 exact `Half2` pairs in 10 VALU ops!

### 4. Zero-LDS RDNA3 DPP Butterflies & Strict IEEE Math Discipline

For Walsh-Hadamard transforms in `*_turbo4.hip`, 1-cycle DPP intrinsics (`__builtin_amdgcn_mov_dpp`, `__builtin_amdgcn_permlane16`, `__builtin_amdgcn_permlanex16`) run all 5 cross-lane butterfly stages (`XOR 1, 2, 4, 8, 16`) with **0 LDS and 0 `ds_bpermute` waits**.

In `build.rs`, fast GEMM/ops TUs compile with `-ffast-math` (locally pinning exact reduction sums with `#pragma clang fp reassociate(off)`), while every `*_turbo4.hip` TU compiles with **`-fno-fast-math -ffp-contract=off`** so GPU Walsh-Hadamard rotations match Rust CPU reference math (`src/turboquant.rs`) to `0` code/sign/byte diffs.

### 5. Zero-Spill (`ScratchSize = 0`) & Zero-Atomic Discipline

Every kernel in the flagship engines is verified via `-Wall -Wextra -Rpass-analysis=kernel-resource-usage`:
- **Qwen4-35B-A3B (`4` TUs):** `qwen4_{ops,q8_moe,turbo4,dflash2}.hip` — `0` warnings, `0` spills, HIP-Graph-safe `M=1`, MTP, `DFlash2`, and `B<=8` batched decode.
- **Flash-Next (`5` TUs):** `962/962` kernels, `0` warnings, `0` spills, **`0` FP32 `atomicAdd`**, **`0` Split-K `hipMemsetAsync`**.
- **Inkling-2-Mini (`4` TUs):** `640/640` kernels, `0` warnings, `0` spills, `0` `ScratchSize`.
- **Qwen3.8-27B (`4` TUs):** `0` warnings, `0` spills (`private_segment_fixed_size = 0`).

---

## 1:1 ROCm HIP → NVIDIA CUDA Portability & Measured Silicon Verification

Because RDNA 3.5 **`Wave32` == CUDA `Warp32`**, Abyss's kernels map directly onto NVIDIA CUDA without altering warp geometry:

| AMD ROCm / `gfx1151` Primitive | NVIDIA CUDA / PTX Equivalent | Porting Note |
| :--- | :--- | :--- |
| `WAVE_SIZE = 32` (`tid & 31`) | `warpSize = 32` (`laneid`) | Identical width — exact same butterfly & WHT lane indices |
| `__builtin_amdgcn_sudot4(true, a, true, b, acc, false)` | `__dp4a(a, b, acc)` | 1:1 4×INT8 dot-accumulate (`SM_61+`) |
| `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` | `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` | `2×` K per instruction on NVIDIA Tensor Cores |
| `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` | `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | `2× m16n8k16` replaces `1× 16×16×16` |
| `mov_dpp` + `permlane16` + `permlanex16` | `__shfl_xor_sync(0xFFFFFFFFu, v, mask)` | Identical butterfly reduction order |
| `__builtin_amdgcn_perm(hi, lo, sel)` | `__byte_perm(lo, hi, sel)` | Swap operand order & use nibble selector |
| `__builtin_amdgcn_alignbit(hi, lo, sh)` | `__funnelshift_r(lo, hi, sh)` | 1:1 funnel shift for 3-bit `TurboQuant4` K unpack |
| `64 KiB` static LDS | `48 KiB` static SMEM (`100–228 KiB` dynamic) | Use `extern __shared__` + `cudaFuncSetAttribute` for `> 48 KiB` kernels |

### Measured 1:1 CUDA Port Verification (`Qwen3.8-27B` Algorithms, CUDA 13.0)

We validated this exact mapping with a standalone 1:1 CUDA port passing CPU parity (`<= 3.3e-5` max abs) on **NVIDIA L4 (`sm_89`, 300 GB/s)** and **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 95 GiB GDDR7, 1,598 GB/s)**:

| Kernel / Workload (`Qwen3.8-27B Q8_0`) | AMD Strix Halo (`gfx1151`, 256 GB/s) | NVIDIA L4 (`sm_89`, 300 GB/s) | RTX PRO 6000 Blackwell (`sm_120`, 1,598 GB/s) |
| :--- | ---: | ---: | ---: |
| **Raw `Q8_0` (34 B) Streaming BW** | `225.8 GB/s` (`88.2%`) | `251.3 GB/s` (`83.8%`) | **`1,457.4 GB/s`** (`91.2%`) |
| **FFN `5120×17408` `M=16` Decode** | **`0.429 ms`** (`220.8 GB/s`) | `0.617 ms` (`153.4 GB/s`) | **`0.106 ms`** (`889.2 GB/s`) |
| **INT8 TC Prefill (`M=1024`, `5120×17408`)** | `5.777 ms` (`31.60 TOPS`) | `3.894 ms` (`46.87 TOPS`) | **`0.992 ms` (`183.97 TOPS`)** |
| **250K 16L `Q8_0` GQA×M Attn (`M=16`)** | **`74.88 ms`** (`116.2 GB/s`) | `83.74 ms` (`106.4 GB/s`) | **`19.02 ms`** (`468.6 GB/s`) |
| **Implied 1K / 250K `M=16` Speculative** | **`31.4–32.6` / `~25.8 t/s`** *(live)* | `29.9–32.3` / `18.7–20.2 t/s` *(proxy)* | **`150.9–163.0` / `91.0–98.3 t/s`** |
