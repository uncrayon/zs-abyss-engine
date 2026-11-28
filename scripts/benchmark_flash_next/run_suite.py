#!/usr/bin/env python3
"""Portable multi-format speed, parity, and WikiText-2 PPL benchmark suite for Abyss Flash-Next.

Evaluates Qwen3.8-Flash-Next (`qwen4exp`) across quantization formats (UD-Q4_K_XL,
Abyss-Mix-Q4/Q5, Abyss-Native-Q4/Q5, or custom `label=/path/to/shard1.gguf`),
execution modes (`serial`, `dflash2`, `adaptive`), KV cache types (`f16`, `q8_0`, `turbo4`),
and WikiText-2 perplexity (`--ppl-file`) strictly sequentially with AMD DRM GTT/VRAM
and RSS telemetry.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINARY = Path(os.environ.get("ABYSS_BIN", str(REPO_ROOT / "target" / "release" / "abyss")))
DEFAULT_MODELS_DIR = Path(os.environ.get("ABYSS_MODELS_DIR", "/srv/models"))

DEFAULT_DRAFTER_CANDIDATES = {
    "q4_0": [
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next-dflash2-gguf" / "qwen3.8-flash-next-dflash2-q4_0.gguf",
    ],
    "q5_k_m": [
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next-dflash2-gguf" / "qwen3.8-flash-next-dflash2-q5_k_m.gguf",
    ],
    "q8_0": [
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next-dflash2-gguf" / "qwen3.8-flash-next-dflash2-q8_0.gguf",
    ],
    "bf16": [
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next-dflash2-gguf" / "qwen3.8-flash-next-dflash2-bf16.gguf",
    ],
}

KNOWN_MODEL_DIRS = {
    "ud_q4_k_xl": [
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next-ud-q4-k-xl",
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next" / "UD-Q4_K_XL",
    ],
    "abyss_mix_q4": [
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next-abyss-mix-q4",
    ],
    "abyss_mix_q5": [
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next-abyss-mix-q5",
    ],
    "abyss_native_q4": [
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next-abyss-native-q4",
    ],
    "abyss_native_q5": [
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next-abyss-native-q5",
    ],
}

BUILTIN_PROMPTS: dict[str, str] = {
    "code_reasoning": (
        "Write a concise, bug-free Rust implementation of an O(1) amortized LRU cache "
        "using only the Rust standard library (no external crates), then explain its "
        "memory layout and complexity in 4 bullet points."
    ),
    "structured_recall": (
        "Summarize the exact architectural differences between Gated DeltaNet recurrent "
        "layers, QSA Lightning Indexer sparse attention, 4-stream Hyper-Connections, and "
        "Layer-1 Per-Layer Embedding (PLE) n-gram hashing in 6 numbered technical points."
    ),
}

RE_STATS = re.compile(
    r"\[abyss-flash-next\]\s+backend=(?P<backend>[^|]+?)\s+\|\s+"
    r"kv=(?P<kv>\S+)\s+dn_state=(?P<dn_state>\S+)\s+ple=(?P<ple>\S+)\s+\|\s+"
    r"prompt=(?P<prompt_tok>\d+)\s+tok\s+\(cached=(?P<cached>\d+),\s*"
    r"(?P<prefill_ms>[0-9.]+)\s+ms,\s*(?P<prefill_tps>[0-9.]+)\s+tok/s\)\s+\|\s+"
    r"gen=(?P<gen_tok>\d+)\s+tok\s+\((?P<decode_ms>[0-9.]+)\s+ms,\s*"
    r"(?P<decode_tps>[0-9.]+)\s+tok/s\)\s+\|\s+"
    r"steps=(?P<steps>\d+)\s+accept=(?P<acc_n>\d+)/(?P<draft_n>\d+)\s+"
    r"\((?P<acc_pct>[0-9.]+)%,\s*(?P<tok_per_step>[0-9.]+)\s+tok/step\)\s+\|\s+"
    r"draft=(?P<draft_ms>[0-9.]+)ms\s+target=(?P<target_ms>[0-9.]+)ms\s+"
    r"finish=(?P<finish_ms>[0-9.]+)ms"
)
RE_READY = re.compile(
    r"\[flash-next\]\s+ready\s+in\s+(?P<load_s>[0-9.]+)s.*?"
    r"gpu_weights=(?P<gpu_weights_mib>\d+)\s+MiB,\s*exec=(?P<exec_mib>\d+)\s+MiB"
)
RE_TOKENS = re.compile(r"\[tokens\]\s+\[(?P<ids>[0-9,\s]*)\]")
RE_PPL = re.compile(r"Final estimate:\s+PPL\s*=\s*(?P<ppl>[0-9.]+)\s*\+/-\s*(?P<stderr>[0-9.]+)")


def find_drm_gpu_dir() -> Path | None:
    for cand in sorted(glob.glob("/sys/class/drm/card*/device")):
        p = Path(cand)
        if (p / "mem_info_gtt_used").exists():
            return p
    return None


def read_int(path: Path) -> int:
    try:
        return int(path.read_text().strip())
    except OSError:
        return 0


def read_proc_rss_kib(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def resolve_gguf_shard1(path_or_dir: Path) -> Path | None:
    if path_or_dir.is_file():
        return path_or_dir
    if path_or_dir.is_dir():
        shards = sorted(path_or_dir.glob("*-00001-of-*.gguf"))
        if shards:
            return shards[0]
        ggufs = sorted(path_or_dir.glob("*.gguf"))
        if ggufs:
            return ggufs[0]
    return None


def resolve_model_specs(raw_specs: list[str], allow_missing: bool) -> list[tuple[str, Path]]:
    resolved: list[tuple[str, Path]] = []
    for raw in raw_specs:
        if "=" in raw:
            label, path_s = raw.split("=", 1)
            label = label.strip()
            p = Path(path_s.strip()).expanduser()
            found = resolve_gguf_shard1(p)
            if found is not None:
                resolved.append((label, found))
            elif allow_missing:
                resolved.append((label, p))
            else:
                print(f"[warn] skipping missing model '{label}': {p}", file=sys.stderr)
            continue

        key = raw.strip()
        if key in KNOWN_MODEL_DIRS:
            found = None
            fallback = KNOWN_MODEL_DIRS[key][0]
            for cand_dir in KNOWN_MODEL_DIRS[key]:
                found = resolve_gguf_shard1(cand_dir)
                if found is not None:
                    break
            if found is not None:
                resolved.append((key, found))
            elif allow_missing:
                resolved.append((key, fallback))
            else:
                print(f"[warn] skipping unavailable model alias '{key}' (checked {KNOWN_MODEL_DIRS[key]})", file=sys.stderr)
        else:
            p = Path(key).expanduser()
            found = resolve_gguf_shard1(p)
            label = p.stem if p.is_file() else p.name
            if found is not None:
                resolved.append((label, found))
            elif allow_missing:
                resolved.append((label, p))
            else:
                print(f"[warn] skipping missing model path: {p}", file=sys.stderr)
    return resolved


def resolve_draft_path(spec: str | None) -> Path | None:
    if not spec or spec.lower() == "none":
        return None
    if spec in DEFAULT_DRAFTER_CANDIDATES:
        for cand in DEFAULT_DRAFTER_CANDIDATES[spec]:
            if cand.exists():
                return cand
        return DEFAULT_DRAFTER_CANDIDATES[spec][0]
    return Path(spec).expanduser()


def run_monitored_command(
    cmd: list[str],
    env: dict[str, str],
    timeout_s: float,
    dry_run: bool,
) -> dict[str, Any]:
    if dry_run:
        return {
            "dry_run": True,
            "cmd": cmd,
            "rc": 0,
            "wall_s": 0.0,
            "stdout": "",
            "stderr": "",
            "peak_rss_gib": 0.0,
            "peak_gtt_gib": 0.0,
            "peak_vram_gib": 0.0,
            "gtt_delta_mib": 0.0,
        }

    gpu_dir = find_drm_gpu_dir()
    base_gtt = read_int(gpu_dir / "mem_info_gtt_used") if gpu_dir else 0
    peak_rss_kib = 0
    peak_gtt_b = 0
    peak_vram_b = 0
    stop_mon = threading.Event()

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    def monitor() -> None:
        nonlocal peak_rss_kib, peak_gtt_b, peak_vram_b
        while not stop_mon.is_set() and proc.poll() is None:
            peak_rss_kib = max(peak_rss_kib, read_proc_rss_kib(proc.pid))
            if gpu_dir:
                peak_gtt_b = max(peak_gtt_b, read_int(gpu_dir / "mem_info_gtt_used"))
                peak_vram_b = max(peak_vram_b, read_int(gpu_dir / "mem_info_vram_used"))
            stop_mon.wait(0.25)

    t_mon = threading.Thread(target=monitor, daemon=True)
    t_mon.start()
    try:
        out_b, err_b = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        out_b, err_b = proc.communicate()
        raise
    finally:
        stop_mon.set()
        t_mon.join(timeout=3.0)

    wall_s = time.monotonic() - t0
    time.sleep(0.5)
    post_gtt = read_int(gpu_dir / "mem_info_gtt_used") if gpu_dir else 0
    gib = 1024 ** 3
    return {
        "dry_run": False,
        "cmd": cmd,
        "rc": proc.returncode,
        "wall_s": round(wall_s, 3),
        "stdout": out_b.decode("utf-8", errors="replace"),
        "stderr": err_b.decode("utf-8", errors="replace"),
        "peak_rss_gib": round(peak_rss_kib / (1024 ** 2), 3),
        "peak_gtt_gib": round(peak_gtt_b / gib, 3),
        "peak_vram_gib": round(peak_vram_b / gib, 3),
        "gtt_delta_mib": round((post_gtt - base_gtt) / (1024 ** 2), 1),
    }


def parse_gen_metrics(stderr_text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_ready = RE_READY.search(stderr_text)
    if m_ready:
        out["load_s"] = float(m_ready.group("load_s"))
        out["gpu_weights_mib"] = int(m_ready.group("gpu_weights_mib"))
        out["exec_mib"] = int(m_ready.group("exec_mib"))
    m_st = RE_STATS.search(stderr_text)
    if m_st:
        out.update({
            "backend": m_st.group("backend"),
            "kv": m_st.group("kv"),
            "dn_state": m_st.group("dn_state"),
            "ple": m_st.group("ple"),
            "prompt_tokens": int(m_st.group("prompt_tok")),
            "cached_tokens": int(m_st.group("cached")),
            "prefill_ms": float(m_st.group("prefill_ms")),
            "prefill_tok_s": float(m_st.group("prefill_tps")),
            "gen_tokens": int(m_st.group("gen_tok")),
            "decode_ms": float(m_st.group("decode_ms")),
            "decode_tok_s": float(m_st.group("decode_tps")),
            "steps": int(m_st.group("steps")),
            "draft_accepted": int(m_st.group("acc_n")),
            "draft_proposed": int(m_st.group("draft_n")),
            "acceptance_pct": float(m_st.group("acc_pct")),
            "tok_per_step": float(m_st.group("tok_per_step")),
            "draft_ms": float(m_st.group("draft_ms")),
            "target_ms": float(m_st.group("target_ms")),
            "finish_ms": float(m_st.group("finish_ms")),
        })
    m_tok = RE_TOKENS.search(stderr_text)
    if m_tok:
        ids_s = m_tok.group("ids").strip()
        out["token_ids"] = [int(x.strip()) for x in ids_s.split(",") if x.strip()] if ids_s else []
    profile_lines = [ln for ln in stderr_text.splitlines() if "[flash-profile]" in ln or ln.startswith("  ")]
    if profile_lines:
        out["profile_lines"] = profile_lines
    return out


def render_markdown(speed_rows: list[dict[str, Any]], ppl_rows: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# Abyss Flash-Next Benchmark Suite Summary", ""]
    if speed_rows:
        lines.extend([
            "## Decode & Speculative Throughput",
            "",
            "| Model | Mode | KV | Prompt | Prefill (t/s) | Decode (t/s) | Acc % | Tok/step | Target / Draft (ms/step) | Load (s) | Peak GTT (GiB) | Parity |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
        ])
        for r in speed_rows:
            if r.get("dry_run"):
                lines.append(
                    f"| `{r['model']}` | `{r['mode']}` | `{r['kv']}` | `{r['prompt_name']}` | "
                    "DRY-RUN | - | - | - | - | - | - | - |"
                )
                continue
            m = r.get("metrics", {})
            steps = max(1, int(m.get("steps", 0) or 1))
            tgt_ms = float(m.get("target_ms", 0.0)) / steps
            dft_ms = float(m.get("draft_ms", 0.0)) / steps
            par = r.get("parity_status", "-")
            lines.append(
                f"| `{r['model']}` | `{r['mode']}` | `{r['kv']}` | `{r['prompt_name']}` | "
                f"{m.get('prefill_tok_s', 0.0):.1f} | **{m.get('decode_tok_s', 0.0):.2f}** | "
                f"{m.get('acceptance_pct', 0.0):.1f}% | {m.get('tok_per_step', 0.0):.2f} | "
                f"{tgt_ms:.1f} / {dft_ms:.1f} | {m.get('load_s', 0.0):.2f} | "
                f"{r.get('peak_gtt_gib', 0.0):.2f} | {par} |"
            )
        lines.append("")

    if ppl_rows:
        lines.extend([
            "## WikiText-2 Perplexity",
            "",
            "| Model | KV | Ctx | Chunks | PPL | StdErr | Wall (s) | Peak GTT (GiB) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in ppl_rows:
            if r.get("dry_run"):
                lines.append(
                    f"| `{r['model']}` | `{r['kv']}` | {r['ppl_ctx']} | {r['ppl_chunks']} | DRY-RUN | - | - | - |"
                )
                continue
            lines.append(
                f"| `{r['model']}` | `{r['kv']}` | {r['ppl_ctx']} | {r['ppl_chunks']} | "
                f"**{r.get('ppl', 0.0):.4f}** | +/- {r.get('ppl_stderr', 0.0):.5f} | "
                f"{r.get('wall_s', 0.0):.1f} | {r.get('peak_gtt_gib', 0.0):.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Portable multi-format speed, DFlash2 parity, and WikiText-2 PPL benchmark suite for Abyss Flash-Next"
    )
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help="Path to abyss binary")
    ap.add_argument(
        "--models",
        default="ud_q4_k_xl,abyss_mix_q4,abyss_mix_q5,abyss_native_q4,abyss_native_q5",
        help="Comma-separated aliases (ud_q4_k_xl, abyss_mix_q4, abyss_mix_q5, abyss_native_q4, abyss_native_q5) or label=/path/to/shard1.gguf",
    )
    ap.add_argument(
        "--modes",
        default="serial,dflash2",
        help="Comma-separated generation modes: serial, dflash2, adaptive (empty skips generation)",
    )
    ap.add_argument("--kv-types", default="f16,q8_0,turbo4", help="Comma-separated KV cache types")
    ap.add_argument(
        "--draft-model",
        default=os.environ.get("ABYSS_FLASH_NEXT_DRAFT", "q4_0"),
        help="DFlash2 drafter alias (q4_0, q5_k_m, q8_0, bf16) or path to GGUF",
    )
    ap.add_argument("--draft-len", type=int, default=8, help="Draft length for dflash2 mode (1..8)")
    ap.add_argument(
        "--dflash-walk",
        choices=["bellman", "greedy"],
        default="bellman",
        help="Selector walk strategy passed via ABYSS_DFLASH_WALK",
    )
    ap.add_argument("--ctx-size", type=int, default=4096, help="Context size for speed runs")
    ap.add_argument("--n-predict", type=int, default=128, help="Tokens to generate per speed run")
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 for greedy)")
    ap.add_argument("--reasoning-effort", default="none", choices=["none", "low", "medium", "high", "xhigh"])
    ap.add_argument(
        "--prompts",
        default="code_reasoning",
        help="Comma-separated builtin prompts (code_reasoning, structured_recall)",
    )
    ap.add_argument("--prompt-file", type=Path, default=None, help="Optional custom prompt file overriding --prompts")
    ap.add_argument("--ple-in-ram", action="store_true", help="Prefault 26.82 GiB PLE table into RAM")
    ap.add_argument("--dn-state-f16", action="store_true", help="Use FP16 DeltaNet recurrent state")
    ap.add_argument("--profile", action="store_true", help="Enable ABYSS_FLASH_PROFILE=1 GPU stage breakdown")
    ap.add_argument(
        "--check-parity",
        action="store_true",
        help="Verify exact token-ID parity between serial and dflash2/adaptive (requires temp=0 and serial mode)",
    )
    ap.add_argument(
        "--ppl-file",
        type=Path,
        default=Path(os.environ["ABYSS_WIKITEXT2"]) if os.environ.get("ABYSS_WIKITEXT2") else None,
        help="Path to wiki.test.raw for WikiText-2 perplexity evaluation (omit to skip PPL)",
    )
    ap.add_argument("--ppl-ctx", type=int, default=512, help="Perplexity context window size")
    ap.add_argument("--ppl-chunks", type=int, default=100, help="Max WikiText-2 chunks (0 = full test set)")
    ap.add_argument("--timeout", type=float, default=1800.0, help="Per-invocation timeout in seconds")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "abyss-flash-next-suite" / time.strftime("%Y%m%d-%H%M%S"),
    )
    ap.add_argument("--dry-run", action="store_true", help="Stage commands & summary without invoking GPU")
    args = ap.parse_args()

    model_specs = resolve_model_specs(
        [m.strip() for m in args.models.split(",") if m.strip()],
        allow_missing=args.dry_run,
    )
    if not model_specs:
        print("error: no valid models resolved; pass --models label=/path/to/shard1.gguf", file=sys.stderr)
        return 2

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    kv_types = [k.strip() for k in args.kv_types.split(",") if k.strip()]
    draft_path = resolve_draft_path(args.draft_model)

    if args.prompt_file is not None:
        prompts = [(args.prompt_file.stem, args.prompt_file.read_text(encoding="utf-8"))]
    else:
        prompts = []
        for pname in [p.strip() for p in args.prompts.split(",") if p.strip()]:
            if pname not in BUILTIN_PROMPTS:
                print(f"error: unknown builtin prompt '{pname}' (valid: {sorted(BUILTIN_PROMPTS)})", file=sys.stderr)
                return 2
            prompts.append((pname, BUILTIN_PROMPTS[pname]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    speed_rows: list[dict[str, Any]] = []
    ppl_rows: list[dict[str, Any]] = []
    serial_token_ref: dict[tuple[str, str, str], list[int]] = {}
    any_fail = False

    base_env = os.environ.copy()
    base_env.pop("ABYSS_FORCE_CPU", None)
    base_env["ABYSS_DFLASH_WALK"] = args.dflash_walk
    if args.profile:
        base_env["ABYSS_FLASH_PROFILE"] = "1"
    else:
        base_env.pop("ABYSS_FLASH_PROFILE", None)

    # 1. Speed & Speculative Parity Matrix
    for model_label, model_path in model_specs:
        for kv in kv_types:
            for prompt_name, prompt_text in prompts:
                for mode in modes:
                    cmd = [
                        str(args.binary),
                        "--engine", "flash-next",
                        "--model", str(model_path),
                        "--kv-type", kv,
                        "--ctx-size", str(args.ctx_size),
                        "--n-predict", str(args.n_predict),
                        "--temp", f"{args.temp}",
                        "--top-p", "1.0" if args.temp == 0.0 else "0.95",
                        "--reasoning-effort", args.reasoning_effort,
                        "--prompt", prompt_text,
                    ]
                    if args.ple_in_ram:
                        cmd.append("--ple-in-ram")
                    if args.dn_state_f16:
                        cmd.append("--dn-state-f16")
                    if args.check_parity:
                        cmd.append("--print-token-ids")

                    if mode == "serial":
                        cmd.extend(["--draft-model", "none", "--no-draft"])
                    elif mode in ("dflash2", "adaptive"):
                        if draft_path is None or (not args.dry_run and not draft_path.exists()):
                            print(f"[warn] skipping mode '{mode}': missing draft model {draft_path}", file=sys.stderr)
                            continue
                        cmd.extend(["--draft-model", str(draft_path)])
                        if mode == "adaptive":
                            cmd.extend(["--draft-len", "auto", "--adaptive-draft"])
                        else:
                            cmd.extend(["--draft-len", str(args.draft_len)])
                    else:
                        print(f"error: unknown mode '{mode}'", file=sys.stderr)
                        return 2

                    tag = f"{model_label}__{kv}__{prompt_name}__{mode}"
                    print(f"[suite] running {tag} ...", flush=True)
                    run = run_monitored_command(cmd, base_env, args.timeout, args.dry_run)
                    if not args.dry_run:
                        (args.out_dir / f"{tag}.stderr.log").write_text(run["stderr"], encoding="utf-8")
                        (args.out_dir / f"{tag}.stdout.txt").write_text(run["stdout"], encoding="utf-8")
                    metrics = parse_gen_metrics(run["stderr"]) if not args.dry_run else {}
                    parity_status = "-"
                    if args.check_parity and not args.dry_run and args.temp == 0.0:
                        key = (model_label, kv, prompt_name)
                        toks = metrics.get("token_ids", [])
                        if mode == "serial":
                            serial_token_ref[key] = toks
                            parity_status = f"REF({len(toks)})"
                        elif key in serial_token_ref:
                            ref = serial_token_ref[key]
                            n_cmp = min(len(ref), len(toks))
                            if n_cmp > 0 and ref[:n_cmp] == toks[:n_cmp]:
                                parity_status = f"EXACT({n_cmp})"
                            else:
                                diff_i = next((i for i in range(n_cmp) if ref[i] != toks[i]), n_cmp)
                                parity_status = f"DIFF@{diff_i}"
                                any_fail = True
                    if run["rc"] != 0:
                        any_fail = True
                    speed_rows.append({
                        "model": model_label,
                        "model_path": str(model_path),
                        "mode": mode,
                        "kv": kv,
                        "prompt_name": prompt_name,
                        "dry_run": args.dry_run,
                        "cmd": cmd,
                        "rc": run["rc"],
                        "wall_s": run["wall_s"],
                        "peak_rss_gib": run["peak_rss_gib"],
                        "peak_gtt_gib": run["peak_gtt_gib"],
                        "peak_vram_gib": run["peak_vram_gib"],
                        "gtt_delta_mib": run["gtt_delta_mib"],
                        "parity_status": parity_status,
                        "metrics": {k: v for k, v in metrics.items() if k != "token_ids"},
                    })

    # 2. WikiText-2 Perplexity Matrix
    if args.ppl_file is not None:
        if not args.dry_run and not args.ppl_file.exists():
            print(f"error: --ppl-file does not exist: {args.ppl_file}", file=sys.stderr)
            return 2
        for model_label, model_path in model_specs:
            for kv in kv_types:
                cmd = [
                    str(args.binary),
                    "--engine", "flash-next",
                    "--model", str(model_path),
                    "--kv-type", kv,
                    "--ppl", str(args.ppl_file),
                    "--ppl-ctx", str(args.ppl_ctx),
                    "--ppl-chunks", str(args.ppl_chunks),
                ]
                if args.ple_in_ram:
                    cmd.append("--ple-in-ram")
                if args.dn_state_f16:
                    cmd.append("--dn-state-f16")

                tag = f"ppl__{model_label}__{kv}"
                print(f"[suite] running {tag} ...", flush=True)
                run = run_monitored_command(cmd, base_env, args.timeout * 4.0, args.dry_run)
                ppl_val = 0.0
                ppl_se = 0.0
                if not args.dry_run:
                    (args.out_dir / f"{tag}.stderr.log").write_text(run["stderr"], encoding="utf-8")
                    (args.out_dir / f"{tag}.stdout.txt").write_text(run["stdout"], encoding="utf-8")
                    m_ppl = RE_PPL.search(run["stdout"] + "\n" + run["stderr"])
                    if m_ppl:
                        ppl_val = float(m_ppl.group("ppl"))
                        ppl_se = float(m_ppl.group("stderr"))
                    else:
                        any_fail = True
                if run["rc"] != 0:
                    any_fail = True
                ppl_rows.append({
                    "model": model_label,
                    "model_path": str(model_path),
                    "kv": kv,
                    "ppl_ctx": args.ppl_ctx,
                    "ppl_chunks": args.ppl_chunks,
                    "dry_run": args.dry_run,
                    "cmd": cmd,
                    "rc": run["rc"],
                    "wall_s": run["wall_s"],
                    "ppl": ppl_val,
                    "ppl_stderr": ppl_se,
                    "peak_rss_gib": run["peak_rss_gib"],
                    "peak_gtt_gib": run["peak_gtt_gib"],
                    "peak_vram_gib": run["peak_vram_gib"],
                    "gtt_delta_mib": run["gtt_delta_mib"],
                })

    summary = {"speed": speed_rows, "ppl": ppl_rows}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(speed_rows, ppl_rows)
    (args.out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"[done] saved suite artifacts to {args.out_dir}")
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
