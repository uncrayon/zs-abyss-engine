#!/usr/bin/env python3
"""Portable benchmark matrix runner for Abyss Inkling-2-Mini (`inkling2_loop`).

Reproducible, zero-dependency (Python 3 stdlib) runner covering:
  1. `pp`: Prompt-processing sweep (`pp512`, `pp2048`, `pp4096`) via exact-length
     token-ID fixtures (`--bench-prompt-ids`) or text prompts across models & KV types.
  2. `tg`: Decode throughput (`tg128`) & exact greedy parity (`M=1` undrafted vs
     `M=8` / adaptive `DFlash2-{Q4,Q5,Q8}`) across `UD-Q4_K_XL`, `Native-Q5`,
     `Native-Q5-HQ`, and `Native-Q8`, and KV types (`f16`, `q8_0`, `turbo4`).
  3. `long_ctx`: Live incremental `32K -> 128K -> 248K` scaling over Abyss HTTP SSE
     (`/v1/chat/completions`, default `max_tokens=512` so thinking completes and
     emits verbatim E/M/L canaries cleanly), with optional checkpoint-resumed M=1 parity.
  4. `ctx_1m`: Full `1M` (`1,048,576`) context allocation & generation smoke test.
  5. `ppl`: Optional WikiText-2 perplexity (`8x2048` quick or `145x2048` full).
  6. `llama_bench`: Optional `llama.cpp` ROCm & Vulkan `llama-bench` comparison.

Emits structured `summary.json` and `summary.md` with AMD DRM GTT/VRAM & RSS telemetry.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import glob
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINARY = Path(os.environ.get("ABYSS_BIN", str(REPO_ROOT / "target" / "release" / "abyss")))
DEFAULT_MODELS_DIR = Path(os.environ.get("ABYSS_MODELS_DIR", "/srv/models"))
DEFAULT_INKLING_DIR = Path(
    os.environ.get("ABYSS_INKLING_MODELS_DIR", str(DEFAULT_MODELS_DIR / "inkling-2-mini" / "gguf"))
)
DEFAULT_LLAMA_ROCM_BENCH = Path(
    os.environ.get(
        "LLAMA_BENCH_ROCM_BIN",
        str(Path.home() / "llama.cpp" / "build-rocm-latest" / "bin" / "llama-bench"),
    )
)
DEFAULT_LLAMA_VULKAN_BENCH = Path(
    os.environ.get(
        "LLAMA_BENCH_VULKAN_BIN",
        str(Path.home() / "llama.cpp" / "build-vulkan-latest" / "bin" / "llama-bench"),
    )
)
MODEL_ALIAS = "inkling-2-mini"

KNOWN_MODELS: dict[str, list[Path]] = {
    "ud_q4_k_xl": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-UD-Q4_K_XL.gguf"],
    "native_q5": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-Native-Q5.gguf"],
    "native_q5_hq": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-Native-Q5-HQ.gguf"],
    "native_q8": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-Native-Q8.gguf"],
}

KNOWN_DRAFTERS: dict[str, list[Path]] = {
    "q4": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-DFlash2-Q4.gguf"],
    "q5": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-DFlash2-Q5.gguf"],
    "q8_0": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-DFlash2-Q8_0.gguf"],
    "q8": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-DFlash2-Q8_0.gguf"],
}

BUILTIN_PROMPTS: dict[str, str] = {
    "code_128": (
        "Consider the following Rust function that computes the modular exponentiation "
        "`(base^exp) % modulus` using binary exponentiation:\n\n"
        "```rust\n"
        "fn mod_pow(mut base: u128, mut exp: u128, modulus: u128) -> u128 {\n"
        "    if modulus == 1 { return 0; }\n"
        "    let mut result = 1u128;\n"
        "    base %= modulus;\n"
        "    while exp > 0 {\n"
        "        if exp & 1 == 1 {\n"
        "            result = (result * base) % modulus;\n"
        "        }\n"
        "        exp >>= 1;\n"
        "        base = (base * base) % modulus;\n"
        "    }\n"
        "    result\n"
        "}\n"
        "```\n\n"
        "Step-by-step, trace `mod_pow(3, 13, 100)` and state the final return value:\n"
    ),
    "rust_lru": (
        "Write a concise, bug-free Rust implementation of an O(1) amortized LRU cache "
        "using only the Rust standard library (no external crates), then explain its "
        "memory layout and complexity in 4 bullet points."
    ),
    "short_16": "The capital of France is Paris, and the square root of 144 is",
}

CANARIES: dict[str, tuple[str, str]] = {
    "early": ("CANARY-EARLY-ZIRCON-7391", "VAULT-KMS sector=7 node=rack-04-blade-11 latency_ms=14.2"),
    "middle": ("CANARY-MIDDLE-COBALT-4829", "SETTLEMENT corridor=JPY/USD haircut_bps=75 quorum=9"),
    "late": ("CANARY-LATE-QUARTZ-9164", "RECON-TOKEN=ABYSS-INKLING-3092-OMEGA"),
}

SUBSYSTEMS = [
    "vault-kms", "net-mesh", "blk-store", "rpc-proxy",
    "cache-lru", "sched-ctl", "metrics-agg", "clearing-bus",
]
REGIONS = ["US-EAST", "US-WEST", "EU-FRA", "EU-DUB", "APAC-SG", "APAC-TYO", "UK-LON"]
NOTES = [
    "verified monotonic sequence counter across standby replica",
    "observed 11ms tail latency spike during batch flush window",
    "confirmed deterministic checksum parity with cold archive",
    "rebalanced ingress queue buffers across primary shard nodes",
    "validated TLS mutual authentication certificate rotation",
    "replayed idempotent telemetry segment without duplicate writes",
    "audited cross-region replication lag within SLA threshold",
    "benchmarked WAL fsync throughput under sustained burst load",
]

RE_READY = re.compile(
    r"\[inkling\]\s+ready\s+in\s+(?P<load_s>[0-9.]+)s.*?kv=(?P<kv>\S+)\s+ctx=(?P<ctx>\d+)\s+"
    r"graph=(?P<graph>\S+)\s+\|\s+(?P<residency>[^:]+):\s+"
    r"gpu_weights=(?P<gpu_weights_mib>\d+)\s+MiB,\s*exec=(?P<exec_mib>\d+)\s+MiB"
)
RE_STATS_DRAFT = re.compile(
    r"\[abyss-inkling\]\s+backend=(?P<backend>[^|]+?)\s+\|\s+"
    r"kv=(?P<kv>\S+)\s+graph=(?P<graph>\S+)\s+\|\s+"
    r"prompt=(?P<prompt_tok>\d+)\s+tok\s+\(cached=(?P<cached>\d+),\s*"
    r"(?P<prefill_ms>[0-9.]+)\s+ms,\s*(?P<prefill_tps>[0-9.]+)\s+tok/s\)\s+\|\s+"
    r"gen=(?P<gen_tok>\d+)\s+tok\s+\((?P<decode_ms>[0-9.]+)\s+ms,\s*"
    r"(?P<decode_tps>[0-9.]+)\s+tok/s\)\s+\|\s+"
    r"steps=(?P<steps>\d+)\s+accept=(?P<acc_n>\d+)/(?P<draft_n>\d+)\s+"
    r"\((?P<acc_pct>[0-9.]+)%,\s*(?P<tok_per_step>[0-9.]+)\s+tok/step\)\s+\|\s+"
    r"draft=(?P<draft_ms>[0-9.]+)ms\s+target=(?P<target_ms>[0-9.]+)ms\s+"
    r"finish=(?P<finish_ms>[0-9.]+)ms"
)
RE_STATS_SERIAL = re.compile(
    r"\[abyss-inkling\]\s+backend=(?P<backend>[^|]+?)\s+\|\s+"
    r"kv=(?P<kv>\S+)\s+graph=(?P<graph>\S+)\s+\|\s+"
    r"prompt=(?P<prompt_tok>\d+)\s+tok\s+\(cached=(?P<cached>\d+),\s*"
    r"(?P<prefill_ms>[0-9.]+)\s+ms,\s*(?P<prefill_tps>[0-9.]+)\s+tok/s\)\s+\|\s+"
    r"gen=(?P<gen_tok>\d+)\s+tok\s+\((?P<decode_ms>[0-9.]+)\s+ms,\s*"
    r"(?P<decode_tps>[0-9.]+)\s+tok/s\)\s+\|\s+"
    r"steps=(?P<steps>\d+)\s+target=(?P<target_ms>[0-9.]+)ms"
)
RE_TOKENS = re.compile(r"\[tokens\]\s+\[(?P<ids>[0-9,\s]*)\]")
RE_PPL = re.compile(r"Final estimate:\s+PPL\s*=\s*(?P<ppl>[0-9.]+)\s*\+/-\s*(?P<stderr>[0-9.]+)")
RE_PPL_DONE = re.compile(
    r"\[inkling-ppl\]\s+done\s+in\s+(?P<wall_s>[0-9.]+)s\s+\|\s+"
    r"chunks=(?P<chunks>\d+)\s+scored_tokens=(?P<scored>\d+)\s+\((?P<tps>[0-9.]+)\s+tok/s\)"
)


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


def allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def resolve_gguf(path_or_dir: Path) -> Path | None:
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
            found = resolve_gguf(p)
            if found is not None:
                resolved.append((label, found))
            elif allow_missing:
                resolved.append((label, p))
            else:
                print(f"[warn] skipping missing model '{label}': {p}", file=sys.stderr)
            continue

        key = raw.strip().lower()
        if key in KNOWN_MODELS:
            found = None
            for cand in KNOWN_MODELS[key]:
                found = resolve_gguf(cand)
                if found is not None:
                    break
            if found is not None:
                resolved.append((key, found))
            elif allow_missing:
                resolved.append((key, KNOWN_MODELS[key][0]))
            else:
                print(f"[warn] skipping unavailable model alias '{key}' (checked {KNOWN_MODELS[key]})", file=sys.stderr)
        else:
            p = Path(raw.strip()).expanduser()
            found = resolve_gguf(p)
            label = p.stem if p.is_file() else p.name
            if found is not None:
                resolved.append((label, found))
            elif allow_missing:
                resolved.append((label, p))
            else:
                print(f"[warn] skipping missing model path: {p}", file=sys.stderr)
    return resolved


def resolve_drafter(spec: str, allow_missing: bool) -> Path | None:
    key = spec.strip().lower()
    if not key or key == "none":
        return None
    if key in KNOWN_DRAFTERS:
        for cand in KNOWN_DRAFTERS[key]:
            if cand.exists():
                return cand
        return KNOWN_DRAFTERS[key][0] if allow_missing else None
    p = Path(spec.strip()).expanduser()
    if p.exists() or allow_missing:
        return p
    return None


def write_synthetic_prompt_ids(path: Path, n_tokens: int, seed: int = 20261125) -> Path:
    """Create a deterministic, realistic Inkling token-ID JSON fixture of exact length `n_tokens`."""
    rng = random.Random(seed + n_tokens)
    # Use safe normal vocabulary token IDs well below special tokens (199999+).
    ids = [rng.randint(256, 48000) for _ in range(n_tokens)]
    path.write_text(json.dumps(ids) + "\n", encoding="utf-8")
    return path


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
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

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


def parse_inkling_metrics(stderr_text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_ready = RE_READY.search(stderr_text)
    if m_ready:
        out["load_s"] = float(m_ready.group("load_s"))
        out["kv"] = m_ready.group("kv")
        out["ctx"] = int(m_ready.group("ctx"))
        out["graph"] = m_ready.group("graph")
        out["residency"] = m_ready.group("residency").strip()
        out["gpu_weights_mib"] = int(m_ready.group("gpu_weights_mib"))
        out["exec_mib"] = int(m_ready.group("exec_mib"))

    m_dr = RE_STATS_DRAFT.search(stderr_text)
    if m_dr:
        out.update({
            "backend": m_dr.group("backend"),
            "kv": m_dr.group("kv"),
            "graph": m_dr.group("graph"),
            "prompt_tokens": int(m_dr.group("prompt_tok")),
            "cached_tokens": int(m_dr.group("cached")),
            "prefill_ms": float(m_dr.group("prefill_ms")),
            "prefill_tok_s": float(m_dr.group("prefill_tps")),
            "gen_tokens": int(m_dr.group("gen_tok")),
            "decode_ms": float(m_dr.group("decode_ms")),
            "decode_tok_s": float(m_dr.group("decode_tps")),
            "steps": int(m_dr.group("steps")),
            "draft_accepted": int(m_dr.group("acc_n")),
            "draft_proposed": int(m_dr.group("draft_n")),
            "acceptance_pct": float(m_dr.group("acc_pct")),
            "tok_per_step": float(m_dr.group("tok_per_step")),
            "draft_ms": float(m_dr.group("draft_ms")),
            "target_ms": float(m_dr.group("target_ms")),
            "finish_ms": float(m_dr.group("finish_ms")),
        })
    else:
        m_sr = RE_STATS_SERIAL.search(stderr_text)
        if m_sr:
            out.update({
                "backend": m_sr.group("backend"),
                "kv": m_sr.group("kv"),
                "graph": m_sr.group("graph"),
                "prompt_tokens": int(m_sr.group("prompt_tok")),
                "cached_tokens": int(m_sr.group("cached")),
                "prefill_ms": float(m_sr.group("prefill_ms")),
                "prefill_tok_s": float(m_sr.group("prefill_tps")),
                "gen_tokens": int(m_sr.group("gen_tok")),
                "decode_ms": float(m_sr.group("decode_ms")),
                "decode_tok_s": float(m_sr.group("decode_tps")),
                "steps": int(m_sr.group("steps")),
                "draft_accepted": 0,
                "draft_proposed": 0,
                "acceptance_pct": 0.0,
                "tok_per_step": 1.0,
                "draft_ms": 0.0,
                "target_ms": float(m_sr.group("target_ms")),
                "finish_ms": 0.0,
            })

    m_tok = RE_TOKENS.search(stderr_text)
    if m_tok:
        ids_s = m_tok.group("ids").strip()
        out["token_ids"] = [int(x.strip()) for x in ids_s.split(",") if x.strip()] if ids_s else []

    profile_lines = [ln for ln in stderr_text.splitlines() if "[inkling-profile]" in ln or ln.startswith("  ")]
    if profile_lines:
        out["profile_lines"] = profile_lines
    return out


def make_corpus_block(seed: int, target_tokens: int, band: str, canary_tag: str, canary_fact: str) -> str:
    """Build deterministic technical log text (~target_tokens Inkling tokens) containing one canary."""
    rng = random.Random(seed)
    est_lines = max(12, int(round(target_tokens / 72.0)))
    lines: list[str] = [f"=== CLUSTER TELEMETRY ARCHIVE [{band.upper()}] ==="]
    canary_pos = max(3, int(est_lines * 0.35))
    for i in range(est_lines):
        if i == canary_pos:
            lines.append(
                f"2026-11-24T12:00:00Z [NORMATIVE] [AUDIT] band={band} "
                f"VERIFICATION_TAG={canary_tag} RULE=\"{canary_fact}\""
            )
        day = 1 + (i // 30) % 28
        hh = (i * 7 + seed) % 24
        mm = (i * 13 + seed) % 60
        ss = (i * 19 + seed) % 60
        sub = rng.choice(SUBSYSTEMS)
        reg = rng.choice(REGIONS)
        note = rng.choice(NOTES)
        rec = f"REC-{band[:1].upper()}{i:05d}-{rng.randint(1000, 9999):04X}"
        lat = round(rng.uniform(3.5, 160.0), 2)
        crc = rng.randint(0, 0xFFFF)
        lines.append(
            f"2026-11-{day:02d}T{hh:02d}:{mm:02d}:{ss:02d}Z [INFO] sub={sub} reg={reg} "
            f"rec={rec} latency_ms={lat} crc=0x{crc:04x} note=\"{note}\""
        )
    return "\n".join(lines)


def stream_openai_chat(
    port: int,
    *,
    messages: list[dict[str, str]],
    max_tokens: int,
    no_draft: bool,
    reasoning_effort: str = "none",
    timeout: float = 3600.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL_ALIAS,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "reasoning_effort": reasoning_effort,
        "bench_no_draft": no_draft,
        "messages": messages,
    }
    wire = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    content_pieces: list[str] = []
    reasoning_pieces: list[str] = []
    arrivals: list[float] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason: str | None = None
    saw_done = False

    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as conn:
        conn.connect()
        t0 = time.monotonic()
        conn.request(
            "POST",
            "/v1/chat/completions",
            wire,
            {"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        with conn.getresponse() as resp:
            if resp.status != 200:
                err = resp.read(2048).decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {resp.status}: {err}")
            for raw_line in resp:
                now = time.monotonic() - t0
                stripped = raw_line.strip()
                if stripped == b"data: [DONE]":
                    saw_done = True
                    break
                if not raw_line.startswith(b"data: "):
                    continue
                ev = json.loads(raw_line[6:])
                if "error" in ev:
                    raise RuntimeError(f"SSE error: {ev['error']}")
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                if isinstance(ev.get("timings"), dict) and ev["timings"]:
                    timings = ev["timings"]
                choices = ev.get("choices") or []
                if choices:
                    ch0 = choices[0]
                    if ch0.get("finish_reason"):
                        finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta") or {}
                    piece = delta.get("content")
                    if isinstance(piece, str) and piece:
                        content_pieces.append(piece)
                        arrivals.append(now)
                    rc = delta.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        reasoning_pieces.append(rc)
                        arrivals.append(now)
        t_end = time.monotonic()

    if not saw_done:
        raise RuntimeError("SSE stream terminated without data: [DONE]")

    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or (len(content_pieces) + len(reasoning_pieces)))
    prompt_n = int(timings.get("prompt_n") or 0)
    cache_n = int(timings.get("cache_n") or 0)
    total_ctx = int(usage.get("prompt_tokens") or (prompt_n + cache_n))
    steps = int(timings.get("steps") or 0)
    pred_ms = float(timings.get("predicted_ms") or 0.0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    ttft_s = arrivals[0] if arrivals else (t_end - t0)
    sse_span = (arrivals[-1] - arrivals[0]) if len(arrivals) >= 2 else 0.0
    sse_tok_s = ((pred_n - 1) / sse_span) if (pred_n > 1 and sse_span > 1e-6) else 0.0
    bkd_tok_s = float(
        timings.get("predicted_per_second")
        or (pred_n / (pred_ms / 1000.0) if pred_ms > 0 else 0.0)
    )
    prefill_tok_s = (prompt_n / (prompt_ms / 1000.0)) if (prompt_ms > 0 and prompt_n > 0) else 0.0

    return {
        "no_draft": no_draft,
        "total_ctx": total_ctx,
        "cache_n": cache_n,
        "delta_prefill_n": prompt_n,
        "prefill_ms": round(prompt_ms, 2),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 2),
        "ttft_s": round(ttft_s, 3),
        "sse_decode_tok_s": round(sse_tok_s, 2),
        "backend_decode_tok_s": round(bkd_tok_s, 2),
        "steps": steps,
        "tok_per_rd": round(pred_n / steps, 2) if steps > 0 else 0.0,
        "draft_ms_per_rd": round(float(timings.get("draft_ms") or 0.0) / steps, 2) if steps > 0 else 0.0,
        "target_ms_per_rd": round(float(timings.get("target_ms") or 0.0) / steps, 2) if steps > 0 else 0.0,
        "finish_ms_per_rd": round(float(timings.get("finish_ms") or 0.0) / steps, 2) if steps > 0 else 0.0,
        "acceptance_rate": round(float(timings.get("acceptance_rate") or 0.0), 4),
        "finish_reason": finish_reason,
        "reasoning": "".join(reasoning_pieces),
        "text": "".join(content_pieces),
        "content_pieces": content_pieces,
        "reasoning_pieces": reasoning_pieces,
        "timings": timings,
    }


def stop_abyss_server(port: int, proc: subprocess.Popen[Any]) -> int:
    if proc.poll() is None:
        try:
            with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)) as c:
                c.request("POST", "/_benchmark/stop", b"{}", {"Content-Type": "application/json"})
                r = c.getresponse()
                _ = r.read()
            return proc.wait(timeout=20.0)
        except Exception:
            proc.send_signal(signal.SIGINT)
            try:
                return proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.wait(timeout=10.0)
    return int(proc.returncode or 0)


def run_long_ctx_session(
    *,
    binary: Path,
    model_label: str,
    model_path: Path,
    draft_path: Path | None,
    kv_type: str,
    ctx_size: int,
    cache_ram_mib: int,
    checkpoint_every: int,
    draft_len: int,
    adaptive_draft: bool,
    targets: list[int],
    max_tokens: int,
    reasoning_effort: str,
    parity_tokens: int,
    env: dict[str, str],
    out_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    label = f"{model_label}__{kv_type}__{'dflash2' if draft_path else 'serial'}"
    run_dir = out_dir / "long_ctx" / label
    run_dir.mkdir(parents=True, exist_ok=True)
    port = allocate_free_port()

    cmd = [
        str(binary),
        "--engine", "inkling",
        "--model", str(model_path),
        "--kv-type", kv_type,
        "--ctx-size", str(ctx_size),
        "--cache-ram", str(cache_ram_mib),
        "--checkpoint-every", str(checkpoint_every),
        "--temp", "0",
        "--top-p", "1",
        "--reasoning-effort", reasoning_effort,
        "--alias", MODEL_ALIAS,
        "--serve", f"127.0.0.1:{port}",
    ]
    if draft_path is not None:
        cmd.extend(["--draft-model", str(draft_path)])
        if adaptive_draft:
            cmd.extend(["--draft-len", "auto", "--adaptive-draft"])
        else:
            cmd.extend(["--draft-len", str(draft_len)])
    else:
        cmd.extend(["--draft-model", "none"])

    (run_dir / "server_cmd.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    if dry_run:
        return {
            "label": label,
            "model": model_label,
            "kv_type": kv_type,
            "ctx_size": ctx_size,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "dry_run": True,
            "cmd": cmd,
            "targets": targets,
            "stages": [],
        }

    gpu_dir = find_drm_gpu_dir()
    base_gtt = read_int(gpu_dir / "mem_info_gtt_used") if gpu_dir else 0
    base_vram = read_int(gpu_dir / "mem_info_vram_used") if gpu_dir else 0
    peak_rss_kib = 0
    peak_gtt_b = 0
    peak_vram_b = 0
    stop_mon = threading.Event()
    server_log = run_dir / "server.log"
    use_draft = draft_path is not None
    load_s = 0.0
    stages: list[dict[str, Any]] = []

    print(
        f"\n[inkling-long:{label}] launching kv={kv_type} ctx={ctx_size} "
        f"draft={'none' if not use_draft else draft_path.name} max_tokens={max_tokens} targets={targets}",
        flush=True,
    )

    with server_log.open("wb") as log_fh:
        proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)

        def monitor() -> None:
            nonlocal peak_rss_kib, peak_gtt_b, peak_vram_b
            while not stop_mon.is_set() and proc.poll() is None:
                peak_rss_kib = max(peak_rss_kib, read_proc_rss_kib(proc.pid))
                if gpu_dir:
                    peak_gtt_b = max(peak_gtt_b, read_int(gpu_dir / "mem_info_gtt_used"))
                    peak_vram_b = max(peak_vram_b, read_int(gpu_dir / "mem_info_vram_used"))
                stop_mon.wait(0.5)

        t_mon = threading.Thread(target=monitor, daemon=True)
        t_mon.start()
        try:
            t_start = time.monotonic()
            deadline = t_start + 300.0
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)) as c:
                        c.request("GET", "/health")
                        r = c.getresponse()
                        _ = r.read()
                        if r.status == 200:
                            break
                except Exception:
                    pass
                time.sleep(0.3)
            else:
                tail = server_log.read_text(errors="replace")[-1500:]
                raise RuntimeError(f"Server failed to become healthy: {tail}")
            load_s = time.monotonic() - t_start
            print(f"[inkling-long:{label}] ready in {load_s:.2f}s", flush=True)

            messages: list[dict[str, str]] = [
                {
                    "role": "system",
                    "content": (
                        "You are an exact technical log auditor. Read all archive segments carefully. "
                        "Quote requested VERIFICATION_TAG and RULE strings verbatim in plain English."
                    ),
                }
            ]
            band_names = ["early", "middle", "late"]
            prev_ctx = 0
            for idx, tgt in enumerate(targets):
                band = band_names[min(idx, len(band_names) - 1)]
                delta_tok = max(1024, tgt - prev_ctx - 260)
                tag, fact = CANARIES[band]
                seg = make_corpus_block(20261125 + idx * 1013, delta_tok, band, tag, fact)

                is_final_eml = (idx == len(targets) - 1) and len(targets) >= 3
                if is_final_eml:
                    ask = (
                        f"Task: Find and quote ONLY the exact VERIFICATION_TAG and RULE from the EARLY, MIDDLE, "
                        f"and LATE archive segments verbatim as 3 bullet lines (no extra essay).\n"
                        f"Archive segment {idx + 1} ({band.upper()}):\n\n"
                        + seg
                        + "\n\nEND OF ARCHIVE SEGMENT.\n"
                        "Output ONLY the 3 verbatim bullet lines (EARLY, MIDDLE, LATE VERIFICATION_TAG and RULE)."
                    )
                else:
                    ask = (
                        f"Task: Find and quote ONLY the exact VERIFICATION_TAG and RULE from this archive segment "
                        f"verbatim in one bullet line (no extra essay).\n"
                        f"Archive segment {idx + 1} ({band.upper()}):\n\n"
                        + seg
                        + "\n\nEND OF ARCHIVE SEGMENT.\n"
                        "Output ONLY the 1 verbatim bullet line with VERIFICATION_TAG and RULE."
                    )
                messages.append({"role": "user", "content": ask})

                primary = stream_openai_chat(
                    port,
                    messages=messages,
                    max_tokens=max_tokens,
                    no_draft=(not use_draft),
                    reasoning_effort=reasoning_effort,
                )
                prev_ctx = primary["total_ctx"]

                if is_final_eml:
                    check_bands = ("early", "middle", "late")
                else:
                    check_bands = (band,)
                canary_in_content = {b: (CANARIES[b][0] in primary["text"]) for b in check_bands}
                canary_in_any = {
                    b: (CANARIES[b][0] in primary["text"] or CANARIES[b][0] in primary["reasoning"])
                    for b in check_bands
                }

                parity = None
                serial = None
                if use_draft and parity_tokens > 0:
                    n_par = min(parity_tokens, max(1, primary["predicted_n"]))
                    serial = stream_openai_chat(
                        port,
                        messages=messages,
                        max_tokens=n_par,
                        no_draft=True,
                        reasoning_effort=reasoning_effort,
                    )
                    spec_full = primary["reasoning"] + primary["text"]
                    ser_full = serial["reasoning"] + serial["text"]
                    exact_text = bool(ser_full) and spec_full.startswith(ser_full)
                    first_diff = None
                    if not exact_text:
                        for ci, (a, b) in enumerate(zip(spec_full, ser_full)):
                            if a != b:
                                first_diff = ci
                                break
                    parity = {
                        "compared_tokens": serial["predicted_n"],
                        "exact_match": exact_text,
                        "first_diff_char": first_diff,
                        "serial_decode_tok_s": serial["backend_decode_tok_s"],
                        "serial_cache_n": serial["cache_n"],
                    }

                print(
                    f"[inkling-long:{label}]   ctx={primary['total_ctx']:,} "
                    f"(cache={primary['cache_n']:,}, delta={primary['delta_prefill_n']:,} "
                    f"@ {primary['prefill_tok_s']:.1f} t/s) | bkd={primary['backend_decode_tok_s']:.2f} t/s | "
                    f"acc={primary['acceptance_rate']*100:.1f}% tok/rd={primary['tok_per_rd']:.2f} | "
                    f"canaries(content)={canary_in_content} finish={primary['finish_reason']}",
                    flush=True,
                )
                messages.append({"role": "assistant", "content": primary["text"] or "(no content)"})
                stages.append({
                    "target_ctx": tgt,
                    "actual_ctx": primary["total_ctx"],
                    "band": band,
                    "primary": {k: v for k, v in primary.items() if k not in ("content_pieces", "reasoning_pieces")},
                    "serial": (
                        {k: v for k, v in serial.items() if k not in ("content_pieces", "reasoning_pieces")}
                        if serial
                        else None
                    ),
                    "parity": parity,
                    "canary_in_content": canary_in_content,
                    "canary_in_any": canary_in_any,
                })
        finally:
            stop_mon.set()
            t_mon.join(timeout=5.0)
            stop_abyss_server(port, proc)

    time.sleep(1.0)
    post_gtt = read_int(gpu_dir / "mem_info_gtt_used") if gpu_dir else 0
    post_vram = read_int(gpu_dir / "mem_info_vram_used") if gpu_dir else 0
    gib = 1024 ** 3
    res = {
        "label": label,
        "model": model_label,
        "model_path": str(model_path),
        "draft_model": str(draft_path) if draft_path else None,
        "kv_type": kv_type,
        "ctx_size": ctx_size,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "load_s": round(load_s, 3),
        "dry_run": False,
        "peak_rss_gib": round(peak_rss_kib / (1024 ** 2), 3),
        "peak_gtt_gib": round(peak_gtt_b / gib, 3),
        "peak_vram_gib": round(peak_vram_b / gib, 3),
        "gtt_delta_mib": round((post_gtt - base_gtt) / (1024 ** 2), 1),
        "vram_delta_mib": round((post_vram - base_vram) / (1024 ** 2), 1),
        "stages": stages,
    }
    (run_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def run_llama_bench_arm(
    *,
    backend_label: str,
    llama_bin: Path,
    model_path: Path,
    pp_lengths: list[int],
    tg_len: int,
    reps: int,
    timeout_s: float,
    out_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    pp_csv = ",".join(str(x) for x in pp_lengths)
    cmd = [
        str(llama_bin),
        "-m", str(model_path),
        "-p", pp_csv,
        "-n", str(tg_len),
        "-fa", "1",
        "-ngl", "99",
        "-r", str(reps),
        "-o", "json",
    ]
    run = run_monitored_command(cmd, os.environ.copy(), timeout_s, dry_run)
    rows: list[dict[str, Any]] = []
    if not dry_run:
        (out_dir / f"llama_bench_{backend_label}.stdout.json").write_text(run["stdout"], encoding="utf-8")
        (out_dir / f"llama_bench_{backend_label}.stderr.log").write_text(run["stderr"], encoding="utf-8")
        if run["rc"] == 0 and run["stdout"].strip():
            try:
                parsed = json.loads(run["stdout"])
                for item in parsed:
                    n_prompt = int(item.get("n_prompt", 0))
                    n_gen = int(item.get("n_gen", 0))
                    test_name = f"pp{n_prompt}" if n_prompt > 0 else f"tg{n_gen}"
                    rows.append({
                        "test": test_name,
                        "n_prompt": n_prompt,
                        "n_gen": n_gen,
                        "avg_ts": round(float(item.get("avg_ts", 0.0)), 2),
                        "stddev_ts": round(float(item.get("stddev_ts", 0.0)), 2),
                        "build_commit": item.get("build_commit", ""),
                        "build_number": item.get("build_number", 0),
                    })
            except json.JSONDecodeError:
                pass
    return {
        "backend": backend_label,
        "binary": str(llama_bin),
        "model_path": str(model_path),
        "dry_run": dry_run,
        "cmd": cmd,
        "rc": run["rc"],
        "wall_s": run["wall_s"],
        "peak_gtt_gib": run["peak_gtt_gib"],
        "rows": rows,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = ["# Abyss Inkling-2-Mini Benchmark Matrix Summary", ""]

    pp_rows = summary.get("pp", [])
    if pp_rows:
        lines.extend([
            "## 1. Prompt Processing (`pp512` / `pp2048` / `pp4096`)",
            "",
            "| Model | KV | Prompt Tok | Mean Prefill (t/s) | Stdev | Mean Prefill (ms) | Load (s) | Exec (MiB) | Peak GTT (GiB) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in pp_rows:
            if r.get("dry_run"):
                lines.append(f"| `{r['model']}` | `{r['kv']}` | {r['pp_len']} | DRY-RUN | - | - | - | - | - |")
            else:
                lines.append(
                    f"| `{r['model']}` | `{r['kv']}` | {r['pp_len']} | **{r['prefill_tok_s_mean']:.1f}** | "
                    f"±{r['prefill_tok_s_std']:.1f} | {r['prefill_ms_mean']:.1f} | "
                    f"{r['load_s']:.2f} | {r['exec_mib']} | {r['peak_gtt_gib']:.2f} |"
                )
        lines.append("")

    tg_rows = summary.get("tg", [])
    if tg_rows:
        lines.extend([
            "## 2. Decode Throughput & Greedy Parity (`tg128`, `M=1` vs `DFlash2-{Q4,Q5,Q8}`)",
            "",
            "| Model | Mode | KV | Prompt | Prefill (t/s) | Decode (t/s) | Acc % | Tok/step | Tgt / Dft (ms/step) | Graph | Peak GTT (GiB) | Parity |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |",
        ])
        for r in tg_rows:
            if r.get("dry_run"):
                lines.append(
                    f"| `{r['model']}` | `{r['mode']}` | `{r['kv']}` | `{r['prompt_name']}` | DRY-RUN | - | - | - | - | - | - | - |"
                )
                continue
            m = r.get("metrics", {})
            steps = max(1, int(m.get("steps", 0) or 1))
            tgt_ms = float(m.get("target_ms", 0.0)) / steps
            dft_ms = float(m.get("draft_ms", 0.0)) / steps
            lines.append(
                f"| `{r['model']}` | `{r['mode']}` | `{r['kv']}` | `{r['prompt_name']}` | "
                f"{m.get('prefill_tok_s', 0.0):.1f} | **{m.get('decode_tok_s', 0.0):.2f}** | "
                f"{m.get('acceptance_pct', 0.0):.1f}% | {m.get('tok_per_step', 0.0):.2f} | "
                f"{tgt_ms:.1f} / {dft_ms:.1f} | {m.get('graph', '-')} | "
                f"{r.get('peak_gtt_gib', 0.0):.2f} | {r.get('parity_status', '-')} |"
            )
        lines.append("")

    long_rows = summary.get("long_ctx", [])
    if long_rows:
        lines.extend([
            "## 3. Long-Context Scaling (`32K -> 128K -> 248K`, `max_tokens=512`)",
            "",
            "| Label | KV | Actual Ctx | Prefill (t/s) | Decode Bkd (t/s) | Serial M=1 (t/s) | Acc % | Tok/rd | Canaries (Content / Any) | Parity | Peak GTT (GiB) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |",
        ])
        for sess in long_rows:
            if sess.get("dry_run"):
                lines.append(
                    f"| `{sess['label']}` | `{sess['kv_type']}` | targets={sess['targets']} | DRY-RUN | - | - | - | - | - | - | - |"
                )
                continue
            for st in sess.get("stages", []):
                sp = st["primary"]
                par = st.get("parity")
                ser_s = f"{par['serial_decode_tok_s']:.2f}" if par else "-"
                par_s = "-" if par is None else ("EXACT" if par["exact_match"] else f"DIFF@{par['first_diff_char']}")
                c_ok = sum(1 for v in st["canary_in_content"].values() if v)
                a_ok = sum(1 for v in st["canary_in_any"].values() if v)
                c_tot = len(st["canary_in_content"])
                lines.append(
                    f"| `{sess['label']}` | `{sess['kv_type']}` | {st['actual_ctx']:,} | {sp['prefill_tok_s']:.1f} | "
                    f"**{sp['backend_decode_tok_s']:.2f}** | {ser_s} | {sp['acceptance_rate']*100:.1f}% | "
                    f"{sp['tok_per_rd']:.2f} | {c_ok}/{c_tot} ({a_ok}/{c_tot}) | {par_s} | {sess['peak_gtt_gib']:.2f} |"
                )
        lines.append("")

    c1m_rows = summary.get("ctx_1m", [])
    if c1m_rows:
        lines.extend([
            "## 4. `1M` (`1,048,576`) Context Allocation Smoke",
            "",
            "| Model | KV | Ctx | RC | Load (s) | Exec (MiB) | Decode (t/s) | Peak GTT (GiB) | GTT Delta (MiB) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in c1m_rows:
            if r.get("dry_run"):
                lines.append(f"| `{r['model']}` | `{r['kv']}` | {r['ctx_size']:,} | DRY-RUN | - | - | - | - | - |")
            else:
                m = r.get("metrics", {})
                lines.append(
                    f"| `{r['model']}` | `{r['kv']}` | {r['ctx_size']:,} | {r['rc']} | "
                    f"{m.get('load_s', 0.0):.2f} | {m.get('exec_mib', 0)} | "
                    f"{m.get('decode_tok_s', 0.0):.2f} | {r['peak_gtt_gib']:.2f} | {r['gtt_delta_mib']:+.1f} |"
                )
        lines.append("")

    ppl_rows = summary.get("ppl", [])
    if ppl_rows:
        lines.extend([
            "## 5. WikiText-2 Perplexity",
            "",
            "| Model | KV | Ctx | Chunks | PPL | StdErr | Tok/s | Wall (s) | Peak GTT (GiB) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in ppl_rows:
            if r.get("dry_run"):
                lines.append(f"| `{r['model']}` | `{r['kv']}` | {r['ppl_ctx']} | {r['ppl_chunks']} | DRY-RUN | - | - | - | - |")
            else:
                lines.append(
                    f"| `{r['model']}` | `{r['kv']}` | {r['ppl_ctx']} | {r['ppl_chunks']} | "
                    f"**{r['ppl']:.4f}** | ±{r['ppl_stderr']:.5f} | {r['ppl_tps']:.1f} | "
                    f"{r['wall_s']:.1f} | {r['peak_gtt_gib']:.2f} |"
                )
        lines.append("")

    llama_rows = summary.get("llama_bench", [])
    if llama_rows:
        lines.extend([
            "## 6. `llama.cpp` Reference Comparison (`UD-Q4_K_XL`, `-fa 1 -ngl 99`)",
            "",
            "| Backend | Test | Avg (t/s) | Stdev | Build |",
            "| --- | --- | ---: | ---: | --- |",
        ])
        for arm in llama_rows:
            if arm.get("dry_run"):
                lines.append(f"| `{arm['backend']}` | `pp/tg` | DRY-RUN | - | - |")
                continue
            for item in arm.get("rows", []):
                lines.append(
                    f"| `{arm['backend']}` | `{item['test']}` | **{item['avg_ts']:.2f}** | "
                    f"±{item['stddev_ts']:.2f} | `b{item['build_number']} ({item['build_commit']})` |"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


def parse_tg_mode(mode: str) -> tuple[str, str | None, bool]:
    """Return (kind, drafter_key_or_none, adaptive)."""
    m = mode.strip().lower()
    if m == "serial":
        return ("serial", None, False)
    if m.startswith("dflash2_"):
        return ("dflash2", m.split("_", 1)[1], False)
    if m.startswith("adaptive_"):
        return ("adaptive", m.split("_", 1)[1], True)
    if m == "dflash2":
        return ("dflash2", "q5", False)
    if m == "adaptive":
        return ("adaptive", "q5", True)
    raise ValueError(f"Unknown --modes entry '{mode}' (expected serial, dflash2_q4|q5|q8_0, adaptive_q4|q5|q8_0)")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Portable benchmark matrix runner for Abyss Inkling-2-Mini (pp, tg/DFlash2, 32K-248K, 1M smoke, PPL, llama.cpp)"
    )
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help="Path to abyss binary (or ABYSS_BIN)")
    ap.add_argument(
        "--sections",
        default="pp,tg,long_ctx,ctx_1m",
        help="Comma-separated sections: pp, tg, long_ctx, ctx_1m, ppl, llama_bench, or 'all'",
    )
    ap.add_argument(
        "--models",
        default="ud_q4_k_xl,native_q5,native_q5_hq,native_q8",
        help="Comma-separated aliases (ud_q4_k_xl, native_q5, native_q5_hq, native_q8) or label=/path/to/model.gguf",
    )
    ap.add_argument("--kv-types", default="f16,q8_0,turbo4", help="Comma-separated KV cache types")
    ap.add_argument("--pp-lengths", default="512,2048,4096", help="Comma-separated exact prompt lengths for `pp` section")
    ap.add_argument("--pp-reps", type=int, default=1, help="Repetitions per pp length")
    ap.add_argument(
        "--modes",
        default="serial,dflash2_q4,dflash2_q5,dflash2_q8_0",
        help="Comma-separated decode modes for `tg` section: serial, dflash2_q4, dflash2_q5, dflash2_q8_0, adaptive_q5",
    )
    ap.add_argument("--draft-len", type=int, default=8, help="Draft block size for fixed dflash2 modes (1..8)")
    ap.add_argument("--dflash-walk", choices=["bellman", "greedy"], default="bellman", help="ABYSS_DFLASH_WALK strategy")
    ap.add_argument("--ctx-size", type=int, default=4096, help="Context size for `tg` section")
    ap.add_argument("--n-predict", type=int, default=128, help="Tokens to generate in `tg` section")
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 for greedy)")
    ap.add_argument(
        "--reasoning-effort",
        default="none",
        choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"],
    )
    ap.add_argument("--prompts", default="code_128", help="Comma-separated builtin prompts (code_128, rust_lru, short_16)")
    ap.add_argument("--prompt-file", type=Path, default=None, help="Optional custom prompt file overriding --prompts")
    ap.add_argument("--raw", action="store_true", help="Pass --raw to bypass chat template in `tg` section")
    ap.add_argument("--check-parity", action="store_true", help="Verify exact greedy serial == DFlash2 token-ID parity")
    ap.add_argument("--profile", action="store_true", help="Enable ABYSS_INKLING_PROFILE=1 GPU stage breakdown")
    ap.add_argument("--zero-copy", action="store_true", help="Set ABYSS_INKLING_ZERO_COPY=1 (default: 0 / hipMalloc)")
    ap.add_argument("--no-hip-graph", action="store_true", help="Set ABYSS_INKLING_HIP_GRAPH=0")
    ap.add_argument("--prefill-chunk", type=int, default=None, help="Optional ABYSS_INKLING_PREFILL_CHUNK override")

    # Long-context scaling (32K -> 128K -> 248K) & 1M smoke
    ap.add_argument("--long-models", default="native_q5", help="Comma-separated models for `long_ctx` & `ctx_1m` sections")
    ap.add_argument("--long-kv-types", default="turbo4", help="Comma-separated KV types for `long_ctx` section")
    ap.add_argument("--long-contexts", default="32768,131072,248000", help="Comma-separated target context lengths")
    ap.add_argument("--long-ctx-size", type=int, default=262144, help="Server --ctx-size for `long_ctx` section")
    ap.add_argument("--long-draft", default="q5", help="DFlash2 drafter alias/path for `long_ctx` (or 'none')")
    ap.add_argument("--long-max-tokens", type=int, default=512, help="Max tokens per long-ctx turn (512 so thinking finishes)")
    ap.add_argument("--long-reasoning-effort", default="none", help="Reasoning effort for `long_ctx` turns")
    ap.add_argument("--long-parity-tokens", type=int, default=64, help="Checkpoint-resumed M=1 parity tokens (0 disables)")
    ap.add_argument("--cache-ram", type=int, default=2048, help="Checkpoint RAM cap in MiB for `long_ctx`")
    ap.add_argument("--checkpoint-every", type=int, default=16384, help="Prefill checkpoint interval for `long_ctx`")
    ap.add_argument("--ctx-1m-kv", default="turbo4", help="KV type for `1M` (1,048,576) allocation smoke")

    # WikiText-2 PPL
    ap.add_argument(
        "--ppl-file",
        type=Path,
        default=Path(os.environ["ABYSS_WIKITEXT2"]) if os.environ.get("ABYSS_WIKITEXT2") else None,
        help="Path to wiki.test.raw (or ABYSS_WIKITEXT2 env var)",
    )
    ap.add_argument("--ppl-ctx", type=int, default=2048, help="Perplexity context window (default: 2048)")
    ap.add_argument("--ppl-chunks", type=int, default=8, help="WikiText-2 chunks (8 quick, 145 or 0 for full)")

    # llama.cpp reference comparison
    ap.add_argument("--include-llama", action="store_true", help="Include llama.cpp ROCm & Vulkan llama-bench comparison")
    ap.add_argument("--llama-model", default="ud_q4_k_xl", help="Model alias or GGUF path for llama-bench")
    ap.add_argument("--llama-rocm-bin", type=Path, default=DEFAULT_LLAMA_ROCM_BENCH)
    ap.add_argument("--llama-vulkan-bin", type=Path, default=DEFAULT_LLAMA_VULKAN_BENCH)
    ap.add_argument("--llama-reps", type=int, default=5, help="Repetitions for llama-bench (-r)")

    ap.add_argument("--timeout", type=float, default=1800.0, help="Per-command timeout in seconds")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "abyss-inkling-bench" / time.strftime("%Y%m%d-%H%M%S"),
    )
    ap.add_argument("--dry-run", action="store_true", help="Stage commands & report without invoking GPU")
    args = ap.parse_args()

    raw_sections = [s.strip().lower() for s in args.sections.split(",") if s.strip()]
    if "all" in raw_sections:
        sections = {"pp", "tg", "long_ctx", "ctx_1m", "ppl", "llama_bench"}
    else:
        sections = set(raw_sections)
    if args.ppl_file is not None and "ppl" not in sections and "all" not in raw_sections:
        sections.add("ppl")
    if args.include_llama:
        sections.add("llama_bench")

    model_specs = resolve_model_specs(
        [m.strip() for m in args.models.split(",") if m.strip()],
        allow_missing=args.dry_run,
    )
    long_model_specs = resolve_model_specs(
        [m.strip() for m in args.long_models.split(",") if m.strip()],
        allow_missing=args.dry_run,
    )
    if not model_specs and (sections & {"pp", "tg", "ppl"}):
        print("error: no valid models resolved; pass --models label=/path/to/model.gguf", file=sys.stderr)
        return 2

    kv_types = [k.strip() for k in args.kv_types.split(",") if k.strip()]
    pp_lengths = [int(x.strip()) for x in args.pp_lengths.split(",") if x.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    long_kv_types = [k.strip() for k in args.long_kv_types.split(",") if k.strip()]
    long_contexts = [int(x.strip()) for x in args.long_contexts.split(",") if x.strip()]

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
    fixtures_dir = args.out_dir / "prompt_id_fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    base_env = os.environ.copy()
    base_env.pop("ABYSS_FORCE_CPU", None)
    base_env["ABYSS_DFLASH_WALK"] = args.dflash_walk
    base_env["ABYSS_INKLING_ZERO_COPY"] = "1" if args.zero_copy else "0"
    base_env["ABYSS_INKLING_HIP_GRAPH"] = "0" if args.no_hip_graph else "1"
    if args.profile:
        base_env["ABYSS_INKLING_PROFILE"] = "1"
    else:
        base_env.pop("ABYSS_INKLING_PROFILE", None)
    if args.prefill_chunk is not None:
        base_env["ABYSS_INKLING_PREFILL_CHUNK"] = str(args.prefill_chunk)

    summary: dict[str, Any] = {
        "config": {
            "binary": str(args.binary),
            "sections": sorted(sections),
            "zero_copy": args.zero_copy,
            "hip_graph": not args.no_hip_graph,
            "dflash_walk": args.dflash_walk,
            "dry_run": args.dry_run,
        },
        "pp": [],
        "tg": [],
        "long_ctx": [],
        "ctx_1m": [],
        "ppl": [],
        "llama_bench": [],
    }
    any_fail = False

    # Section 1: Exact-length prompt processing (pp512, pp2048, pp4096)
    if "pp" in sections:
        id_files = {
            n: write_synthetic_prompt_ids(fixtures_dir / f"pp{n}.ids", n)
            for n in pp_lengths
        }
        for model_label, model_path in model_specs:
            for kv in kv_types:
                for pp_len in pp_lengths:
                    ctx_sz = max(4096, pp_len + 128)
                    cmd = [
                        str(args.binary),
                        "--engine", "inkling",
                        "--model", str(model_path),
                        "--kv-type", kv,
                        "--ctx-size", str(ctx_sz),
                        "--bench-prompt-ids", str(id_files[pp_len]),
                        "--n-predict", "1",
                        "--temp", "0",
                        "--no-draft",
                    ]
                    tag = f"pp{pp_len}__{model_label}__{kv}"
                    print(f"[bench:pp] {tag} (reps={args.pp_reps}) ...", flush=True)
                    tps_vals: list[float] = []
                    ms_vals: list[float] = []
                    last_m: dict[str, Any] = {}
                    peak_gtt = 0.0
                    peak_rss = 0.0
                    rc = 0
                    for rep in range(max(1, args.pp_reps)):
                        run = run_monitored_command(cmd, base_env, args.timeout, args.dry_run)
                        rc = max(rc, run["rc"])
                        if not args.dry_run:
                            (args.out_dir / f"{tag}.rep{rep}.stderr.log").write_text(run["stderr"], encoding="utf-8")
                            m = parse_inkling_metrics(run["stderr"])
                            last_m = m
                            if "prefill_tok_s" in m:
                                tps_vals.append(float(m["prefill_tok_s"]))
                                ms_vals.append(float(m["prefill_ms"]))
                            peak_gtt = max(peak_gtt, run["peak_gtt_gib"])
                            peak_rss = max(peak_rss, run["peak_rss_gib"])
                    if rc != 0:
                        any_fail = True
                    mean_tps = statistics.mean(tps_vals) if tps_vals else 0.0
                    std_tps = statistics.stdev(tps_vals) if len(tps_vals) > 1 else 0.0
                    mean_ms = statistics.mean(ms_vals) if ms_vals else 0.0
                    summary["pp"].append({
                        "model": model_label,
                        "model_path": str(model_path),
                        "kv": kv,
                        "pp_len": pp_len,
                        "reps": args.pp_reps,
                        "dry_run": args.dry_run,
                        "cmd": cmd,
                        "rc": rc,
                        "prefill_tok_s_mean": round(mean_tps, 2),
                        "prefill_tok_s_std": round(std_tps, 2),
                        "prefill_ms_mean": round(mean_ms, 2),
                        "load_s": last_m.get("load_s", 0.0),
                        "exec_mib": last_m.get("exec_mib", 0),
                        "peak_gtt_gib": round(peak_gtt, 3),
                        "peak_rss_gib": round(peak_rss, 3),
                    })

    # Section 2: Decode throughput & greedy parity (M=1 vs DFlash2-{Q4,Q5,Q8})
    if "tg" in sections:
        serial_ref: dict[tuple[str, str, str], list[int]] = {}
        for model_label, model_path in model_specs:
            for kv in kv_types:
                for prompt_name, prompt_text in prompts:
                    for mode in modes:
                        kind, dft_key, is_adaptive = parse_tg_mode(mode)
                        cmd = [
                            str(args.binary),
                            "--engine", "inkling",
                            "--model", str(model_path),
                            "--kv-type", kv,
                            "--ctx-size", str(args.ctx_size),
                            "--n-predict", str(args.n_predict),
                            "--temp", f"{args.temp}",
                            "--top-p", "1.0" if args.temp == 0.0 else "0.95",
                            "--reasoning-effort", args.reasoning_effort,
                            "--prompt", prompt_text,
                        ]
                        if args.raw:
                            cmd.append("--raw")
                        if args.check_parity:
                            cmd.append("--print-token-ids")
                        if kind == "serial":
                            cmd.extend(["--draft-model", "none", "--no-draft"])
                        else:
                            assert dft_key is not None
                            dft_path = resolve_drafter(dft_key, allow_missing=args.dry_run)
                            if dft_path is None:
                                print(f"[warn] skipping mode '{mode}': missing drafter '{dft_key}'", file=sys.stderr)
                                continue
                            cmd.extend(["--draft-model", str(dft_path)])
                            if is_adaptive:
                                cmd.extend(["--draft-len", "auto", "--adaptive-draft"])
                            else:
                                cmd.extend(["--draft-len", str(args.draft_len)])

                        tag = f"tg__{model_label}__{kv}__{prompt_name}__{mode}"
                        print(f"[bench:tg] {tag} ...", flush=True)
                        run = run_monitored_command(cmd, base_env, args.timeout, args.dry_run)
                        if not args.dry_run:
                            (args.out_dir / f"{tag}.stderr.log").write_text(run["stderr"], encoding="utf-8")
                            (args.out_dir / f"{tag}.stdout.txt").write_text(run["stdout"], encoding="utf-8")
                        metrics = parse_inkling_metrics(run["stderr"]) if not args.dry_run else {}
                        parity_status = "-"
                        if args.check_parity and not args.dry_run and args.temp == 0.0:
                            pkey = (model_label, kv, prompt_name)
                            toks = metrics.get("token_ids", [])
                            if kind == "serial":
                                serial_ref[pkey] = toks
                                parity_status = f"REF({len(toks)})"
                            elif pkey in serial_ref:
                                ref = serial_ref[pkey]
                                n_cmp = min(len(ref), len(toks))
                                if n_cmp > 0 and ref[:n_cmp] == toks[:n_cmp]:
                                    parity_status = f"EXACT({n_cmp})"
                                else:
                                    diff_i = next((i for i in range(n_cmp) if ref[i] != toks[i]), n_cmp)
                                    parity_status = f"DIFF@{diff_i}"
                                    any_fail = True
                        if run["rc"] != 0:
                            any_fail = True
                        summary["tg"].append({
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

    # Section 3: Long-context scaling (32K -> 128K -> 248K)
    if "long_ctx" in sections:
        long_draft_path = resolve_drafter(args.long_draft, allow_missing=args.dry_run)
        for model_label, model_path in long_model_specs:
            for kv in long_kv_types:
                sess = run_long_ctx_session(
                    binary=args.binary,
                    model_label=model_label,
                    model_path=model_path,
                    draft_path=long_draft_path,
                    kv_type=kv,
                    ctx_size=args.long_ctx_size,
                    cache_ram_mib=args.cache_ram,
                    checkpoint_every=args.checkpoint_every,
                    draft_len=args.draft_len,
                    adaptive_draft=False,
                    targets=long_contexts,
                    max_tokens=args.long_max_tokens,
                    reasoning_effort=args.long_reasoning_effort,
                    parity_tokens=args.long_parity_tokens,
                    env=base_env,
                    out_dir=args.out_dir,
                    dry_run=args.dry_run,
                )
                summary["long_ctx"].append(sess)
                if not sess.get("dry_run"):
                    for st in sess["stages"]:
                        if st["parity"] is not None and not st["parity"]["exact_match"]:
                            any_fail = True
                        if not all(st["canary_in_content"].values()):
                            any_fail = True

    # Section 4: 1M (1,048,576) allocation & generation smoke
    if "ctx_1m" in sections:
        for model_label, model_path in long_model_specs[:1]:
            cmd = [
                str(args.binary),
                "--engine", "inkling",
                "--model", str(model_path),
                "--kv-type", args.ctx_1m_kv,
                "--ctx-size", "1048576",
                "--n-predict", "8",
                "--temp", "0",
                "--no-draft",
                "--raw",
                "--prompt", BUILTIN_PROMPTS["short_16"],
            ]
            tag = f"ctx1m__{model_label}__{args.ctx_1m_kv}"
            print(f"[bench:1M] {tag} ...", flush=True)
            run = run_monitored_command(cmd, base_env, args.timeout, args.dry_run)
            if not args.dry_run:
                (args.out_dir / f"{tag}.stderr.log").write_text(run["stderr"], encoding="utf-8")
                (args.out_dir / f"{tag}.stdout.txt").write_text(run["stdout"], encoding="utf-8")
            metrics = parse_inkling_metrics(run["stderr"]) if not args.dry_run else {}
            if run["rc"] != 0:
                any_fail = True
            summary["ctx_1m"].append({
                "model": model_label,
                "model_path": str(model_path),
                "kv": args.ctx_1m_kv,
                "ctx_size": 1_048_576,
                "dry_run": args.dry_run,
                "cmd": cmd,
                "rc": run["rc"],
                "wall_s": run["wall_s"],
                "peak_rss_gib": run["peak_rss_gib"],
                "peak_gtt_gib": run["peak_gtt_gib"],
                "peak_vram_gib": run["peak_vram_gib"],
                "gtt_delta_mib": run["gtt_delta_mib"],
                "metrics": {k: v for k, v in metrics.items() if k != "token_ids"},
            })

    # Section 5: Optional WikiText-2 PPL (8x2048 or full 145x2048)
    if "ppl" in sections:
        if args.ppl_file is None:
            print("[warn] skipping `ppl` section: pass --ppl-file /path/to/wiki.test.raw (or set ABYSS_WIKITEXT2)", file=sys.stderr)
        elif not args.dry_run and not args.ppl_file.exists():
            print(f"error: --ppl-file does not exist: {args.ppl_file}", file=sys.stderr)
            return 2
        else:
            for model_label, model_path in model_specs:
                for kv in kv_types:
                    cmd = [
                        str(args.binary),
                        "--engine", "inkling",
                        "--model", str(model_path),
                        "--kv-type", kv,
                        "--ppl", str(args.ppl_file),
                        "--ppl-ctx", str(args.ppl_ctx),
                        "--ppl-chunks", str(args.ppl_chunks),
                    ]
                    tag = f"ppl__{model_label}__{kv}"
                    print(f"[bench:ppl] {tag} (ctx={args.ppl_ctx}, chunks={args.ppl_chunks}) ...", flush=True)
                    run = run_monitored_command(cmd, base_env, args.timeout * 4.0, args.dry_run)
                    ppl_val = 0.0
                    ppl_se = 0.0
                    ppl_tps = 0.0
                    if not args.dry_run:
                        (args.out_dir / f"{tag}.stderr.log").write_text(run["stderr"], encoding="utf-8")
                        (args.out_dir / f"{tag}.stdout.txt").write_text(run["stdout"], encoding="utf-8")
                        combined = run["stdout"] + "\n" + run["stderr"]
                        m_ppl = RE_PPL.search(combined)
                        if m_ppl:
                            ppl_val = float(m_ppl.group("ppl"))
                            ppl_se = float(m_ppl.group("stderr"))
                        else:
                            any_fail = True
                        m_done = RE_PPL_DONE.search(combined)
                        if m_done:
                            ppl_tps = float(m_done.group("tps"))
                    if run["rc"] != 0:
                        any_fail = True
                    summary["ppl"].append({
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
                        "ppl_tps": ppl_tps,
                        "peak_gtt_gib": run["peak_gtt_gib"],
                        "peak_rss_gib": run["peak_rss_gib"],
                    })

    # Section 6: Optional llama.cpp ROCm & Vulkan comparison
    if "llama_bench" in sections:
        llama_specs = resolve_model_specs([args.llama_model], allow_missing=args.dry_run)
        if llama_specs:
            _, lm_path = llama_specs[0]
            for b_label, b_bin in (("rocm", args.llama_rocm_bin), ("vulkan", args.llama_vulkan_bin)):
                if not args.dry_run and not b_bin.exists():
                    print(f"[warn] skipping llama-bench {b_label}: missing {b_bin}", file=sys.stderr)
                    continue
                print(f"[bench:llama] {b_label} on {lm_path.name} ...", flush=True)
                arm = run_llama_bench_arm(
                    backend_label=b_label,
                    llama_bin=b_bin,
                    model_path=lm_path,
                    pp_lengths=pp_lengths,
                    tg_len=args.n_predict,
                    reps=args.llama_reps,
                    timeout_s=args.timeout,
                    out_dir=args.out_dir,
                    dry_run=args.dry_run,
                )
                if arm["rc"] != 0:
                    any_fail = True
                summary["llama_bench"].append(arm)

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(summary)
    (args.out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"[done] saved Inkling benchmark artifacts to {args.out_dir}")
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
