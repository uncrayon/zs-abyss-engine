#!/usr/bin/env python3
"""Live 4K -> 32K -> 128K -> 250K context-scaling decode, parity & canary benchmark for Abyss Flash-Next.

Evaluates Qwen3.8-Flash-Next (`qwen4exp`) + DFlash2 over HTTP SSE (`/v1/chat/completions`) on
`ctx=262144` across `turbo4`, `q8_0`, and `f16` KV cache modes using incremental prefix-cached turns:
  1. Stage 1 (~4K ctx):  warmup + short-context baseline (DFlash2 M=8 + optional serial M=1 parity)
  2. Stage 2 (~32K ctx): embeds EARLY canary, reuses 4K KV cache
  3. Stage 3 (~128K ctx): embeds MIDDLE canary, reuses 32K KV cache
  4. Stage 4 (~250K ctx): embeds LATE canary, reuses 128K KV cache + verifies 3/3 E/M/L canary recall

Supports `--dry-run` for zero-GPU command/config validation, `--no-draft` for serial-only runs,
`--adaptive-draft`, `--ple-in-ram`, `--dn-state-f16`, and `--dflash-walk bellman|greedy`.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import glob
import http.client
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINARY = Path(os.environ.get("ABYSS_BIN", str(REPO_ROOT / "target" / "release" / "abyss")))
DEFAULT_MODELS_DIR = Path(os.environ.get("ABYSS_MODELS_DIR", "/srv/models"))
DEFAULT_MODEL = Path(
    os.environ.get(
        "ABYSS_FLASH_NEXT_MODEL",
        str(DEFAULT_MODELS_DIR / "qwen3.8-flash-next-abyss-native-q4"),
    )
)
DEFAULT_DRAFT = Path(
    os.environ.get(
        "ABYSS_FLASH_NEXT_DRAFT",
        str(DEFAULT_MODELS_DIR / "qwen3.8-flash-next-dflash2-gguf" / "qwen3.8-flash-next-dflash2-q4_0.gguf"),
    )
)
MODEL_ALIAS = "qwen3.8-flash-next"

CANARIES = {
    "warmup": ("CANARY-WARMUP-VEGA-4102", "POL-101 min_quorum_validators=7"),
    "early": ("CANARY-EARLY-ORION-7319", "POL-882 max_batch_exposure_cents=720000000"),
    "middle": ("CANARY-MIDDLE-DRACO-3357", "INC-5521 JPY/USD T+2 haircut=75bps"),
    "late": ("CANARY-LATE-HYDRA-9736", "RECON-TOKEN=HELIOS-REV-9042-SIGMA"),
}

REGIONS = ["US-EAST", "US-WEST", "EU-FRA", "EU-DUB", "APAC-SG", "APAC-TYO", "UK-LON"]
CORRIDORS = ["EUR/USD", "JPY/USD", "BRL/USD", "GBP/USD", "CHF/USD", "SGD/USD"]
SUBSYSTEMS = [
    "ledger-ingestor", "fx-quoter", "clearing-router", "risk-evaluator",
    "idempotency-gate", "circuit-watcher", "batch-reconciler", "fee-calculator",
]
NOTES = [
    "verified monotonic sequence counter across standby replica",
    "observed 14ms tail latency spike during London close auction",
    "confirmed deterministic rounding parity with clearinghouse EOD file",
    "rebalanced nostro liquidity buffer across primary custodian accounts",
    "validated TLS client certificate rotation on settlement gateway",
    "replayed idempotent webhook batch without duplicate ledger postings",
    "audited cross-border tax withholding flag propagation in ISO-20022 payload",
    "benchmarked WAL fsync throughput under bursty institutional settlement load",
]


def resolve_gguf_shard1(path_or_dir: Path) -> Path:
    if path_or_dir.is_file():
        return path_or_dir
    if path_or_dir.is_dir():
        shards = sorted(path_or_dir.glob("*-00001-of-*.gguf"))
        if shards:
            return shards[0]
        ggufs = sorted(path_or_dir.glob("*.gguf"))
        if ggufs:
            return ggufs[0]
    return path_or_dir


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


def make_corpus_block(seed: int, target_tokens: int, band: str, canary_tag: str, canary_fact: str) -> str:
    """Build deterministic high-entropy technical log text (~target_tokens Qwen3.8 tokens)."""
    rng = random.Random(seed)
    est_lines = max(12, int(round(target_tokens / 91.8)))
    lines: list[str] = [f"=== HELIOS ARCHIVE SEGMENT [{band.upper()}] ==="]
    canary_pos = max(3, int(est_lines * 0.45))
    for i in range(est_lines):
        if i == canary_pos:
            lines.append(
                f"2026-11-20T12:00:00Z [NORMATIVE] [AUDIT] band={band} "
                f"VERIFICATION_TAG={canary_tag} RULE=\"{canary_fact}\""
            )
        day = 1 + (i // 30) % 28
        hh = (i * 7 + seed) % 24
        mm = (i * 13 + seed) % 60
        ss = (i * 19 + seed) % 60
        sub = rng.choice(SUBSYSTEMS)
        reg = rng.choice(REGIONS)
        cor = rng.choice(CORRIDORS)
        note = rng.choice(NOTES)
        tx = f"TX-{band[:1].upper()}{i:05d}-{rng.randint(1000, 9999):04X}"
        notional = rng.randint(100_000, 500_000_000)
        p99 = round(rng.uniform(4.5, 180.0), 2)
        lines.append(
            f"2026-10-{day:02d}T{hh:02d}:{mm:02d}:{ss:02d}Z [INFO] sub={sub} reg={reg} "
            f"cor={cor} tx={tx} notional_cents={notional} p99_ms={p99} note=\"{note}\""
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

    pieces: list[str] = []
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
                        pieces.append(piece)
                        arrivals.append(now)
                    rc = delta.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        arrivals.append(now)
        t_end = time.monotonic()

    if not saw_done:
        raise RuntimeError("SSE stream terminated without data: [DONE]")

    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or len(pieces))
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
        "text": "".join(pieces),
        "pieces": pieces,
        "timings": timings,
    }


def build_server_cmd(
    *,
    binary: Path,
    model: Path,
    draft_model: Path | None,
    kv_type: str,
    ctx_size: int,
    cache_ram_mib: int,
    checkpoint_every: int,
    draft_len: int,
    adaptive_draft: bool,
    ple_in_ram: bool,
    dn_state_f16: bool,
    port: int,
) -> list[str]:
    cmd = [
        str(binary),
        "--engine", "flash-next",
        "--model", str(model),
        "--kv-type", kv_type,
        "--ctx-size", str(ctx_size),
        "--cache-ram", str(cache_ram_mib),
        "--checkpoint-every", str(checkpoint_every),
        "--temp", "0",
        "--top-p", "1",
        "--reasoning-effort", "none",
        "--alias", MODEL_ALIAS,
        "--serve", f"127.0.0.1:{port}",
    ]
    if draft_model is not None:
        cmd.extend(["--draft-model", str(draft_model)])
        if adaptive_draft:
            cmd.extend(["--draft-len", "auto", "--adaptive-draft"])
        else:
            cmd.extend(["--draft-len", str(draft_len)])
    else:
        cmd.extend(["--draft-model", "none"])
    if ple_in_ram:
        cmd.append("--ple-in-ram")
    if dn_state_f16:
        cmd.append("--dn-state-f16")
    return cmd


def bands_for_targets(targets: list[int]) -> list[str]:
    if len(targets) >= 4:
        base = ["warmup", "early", "middle", "late"]
        return [base[min(i, len(base) - 1)] for i in range(len(targets))]
    base = ["early", "middle", "late"]
    return [base[min(i, len(base) - 1)] for i in range(len(targets))]


def run_kv_session(
    *,
    binary: Path,
    model: Path,
    draft_model: Path | None,
    kv_type: str,
    ctx_size: int,
    cache_ram_mib: int,
    checkpoint_every: int,
    draft_len: int,
    adaptive_draft: bool,
    ple_in_ram: bool,
    dn_state_f16: bool,
    dflash_walk: str,
    targets: list[int],
    decode_tokens: int,
    parity_tokens: int,
    out_dir: Path,
    label: str,
    dry_run: bool,
) -> dict[str, Any]:
    run_dir = out_dir / label
    run_dir.mkdir(parents=True, exist_ok=True)
    port = allocate_free_port()
    cmd = build_server_cmd(
        binary=binary,
        model=model,
        draft_model=draft_model,
        kv_type=kv_type,
        ctx_size=ctx_size,
        cache_ram_mib=cache_ram_mib,
        checkpoint_every=checkpoint_every,
        draft_len=draft_len,
        adaptive_draft=adaptive_draft,
        ple_in_ram=ple_in_ram,
        dn_state_f16=dn_state_f16,
        port=port,
    )
    (run_dir / "server_cmd.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")

    if dry_run:
        return {
            "label": label,
            "kv_type": kv_type,
            "ctx_size": ctx_size,
            "dry_run": True,
            "cmd": cmd,
            "targets": targets,
            "stages": [],
        }

    gpu_dir = find_drm_gpu_dir()
    base_gtt = read_int(gpu_dir / "mem_info_gtt_used") if gpu_dir else 0
    base_vram = read_int(gpu_dir / "mem_info_vram_used") if gpu_dir else 0

    env = os.environ.copy()
    env.pop("ABYSS_FORCE_CPU", None)
    env["ABYSS_DFLASH_WALK"] = dflash_walk

    print(
        f"\n[flash-next-250k:{label}] launching kv={kv_type} ctx={ctx_size} "
        f"draft={'none' if draft_model is None else draft_model.name} "
        f"walk={dflash_walk} targets={targets}",
        flush=True,
    )

    peak_rss_kib = 0
    peak_gtt_b = 0
    peak_vram_b = 0
    stop_mon = threading.Event()
    server_log = run_dir / "server.log"
    use_draft = draft_model is not None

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

        stages: list[dict[str, Any]] = []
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
            print(f"[flash-next-250k:{label}] ready in {load_s:.2f}s", flush=True)

            messages: list[dict[str, str]] = [
                {
                    "role": "system",
                    "content": (
                        "You are an exact technical auditor. Read all archive segments carefully. "
                        "Always respond concisely in plain English without markdown tables."
                    ),
                }
            ]
            bands = bands_for_targets(targets)
            prev_target = 0
            for idx, tgt in enumerate(targets):
                band = bands[idx]
                delta_tok = max(1024, tgt - prev_target - 220)
                tag, fact = CANARIES[band]
                seg = make_corpus_block(20261120 + idx * 1009, delta_tok, band, tag, fact)

                is_final_eml = (idx == len(targets) - 1) and all(b in bands for b in ("early", "middle", "late"))
                if is_final_eml:
                    ask = (
                        f"Archive segment {idx + 1} ({band.upper()}) attached below.\n"
                        "List the exact VERIFICATION_TAG and RULE from the EARLY, MIDDLE, and LATE archive segments verbatim, "
                        "then write a 6-sentence technical risk summary covering settlement exposure, FX haircuts, and reconciliation.\n\n"
                        + seg
                    )
                else:
                    ask = (
                        f"Archive segment {idx + 1} ({band.upper()}) attached below.\n"
                        "Cite the exact VERIFICATION_TAG and RULE from this segment verbatim, "
                        "then summarize the top 5 operational risk observations from this segment in 6 sentences.\n\n"
                        + seg
                    )
                messages.append({"role": "user", "content": ask})

                print(
                    f"[flash-next-250k:{label}] stage {idx + 1}/{len(targets)} target~{tgt:,} tok "
                    f"({'DFlash2' if use_draft else 'Serial'})...",
                    flush=True,
                )
                primary = stream_openai_chat(
                    port, messages=messages, max_tokens=decode_tokens, no_draft=(not use_draft)
                )
                prev_target = primary["total_ctx"]

                print(
                    f"[flash-next-250k:{label}]   ctx={primary['total_ctx']:,} "
                    f"(cache={primary['cache_n']:,}, delta={primary['delta_prefill_n']:,} "
                    f"@ {primary['prefill_tok_s']:.1f} t/s) | bkd={primary['backend_decode_tok_s']:.2f} "
                    f"sse={primary['sse_decode_tok_s']:.2f} t/s | "
                    f"tgt={primary['target_ms_per_rd']:.2f}ms dft={primary['draft_ms_per_rd']:.2f}ms /rd | "
                    f"acc={primary['acceptance_rate']*100:.1f}% tok/rd={primary['tok_per_rd']:.2f}",
                    flush=True,
                )

                if is_final_eml:
                    canary_hits = {b: (CANARIES[b][0] in primary["text"]) for b in ("early", "middle", "late")}
                else:
                    canary_hits = {band: (tag in primary["text"])}

                parity = None
                serial = None
                if use_draft and parity_tokens > 0:
                    n_par = min(parity_tokens, primary["predicted_n"])
                    print(
                        f"[flash-next-250k:{label}]   PARITY check (bench_no_draft=true, {n_par} tok, checkpoint-resumed)...",
                        flush=True,
                    )
                    serial = stream_openai_chat(port, messages=messages, max_tokens=n_par, no_draft=True)
                    spec_prefix_pieces = primary["pieces"][: len(serial["pieces"])]
                    exact_pieces = (spec_prefix_pieces == serial["pieces"]) and (len(serial["pieces"]) > 0)
                    exact_text_prefix = primary["text"].startswith(serial["text"]) and (len(serial["text"]) > 0)
                    first_diff_char = None
                    if not exact_text_prefix:
                        for ci, (a, b) in enumerate(zip(primary["text"], serial["text"])):
                            if a != b:
                                first_diff_char = ci
                                break
                    parity = {
                        "compared_tokens": serial["predicted_n"],
                        "exact_pieces": exact_pieces,
                        "exact_text_prefix": exact_text_prefix,
                        "exact_match": exact_pieces or exact_text_prefix,
                        "serial_cache_n": serial["cache_n"],
                        "serial_delta_prefill_n": serial["delta_prefill_n"],
                        "serial_decode_tok_s": serial["backend_decode_tok_s"],
                        "serial_target_ms_per_rd": serial["target_ms_per_rd"],
                        "first_diff_char": first_diff_char,
                    }
                    print(
                        f"[flash-next-250k:{label}]   PARITY: {'EXACT PASS' if parity['exact_match'] else 'MISMATCH'} "
                        f"({serial['predicted_n']} tok, ser_cache={serial['cache_n']:,}, ser_delta={serial['delta_prefill_n']}, "
                        f"M=1 {serial['backend_decode_tok_s']:.2f} tok/s)",
                        flush=True,
                    )

                print(f"[flash-next-250k:{label}]   CANARIES: {canary_hits}", flush=True)
                messages.append({"role": "assistant", "content": primary["text"]})

                stages.append({
                    "target_ctx": tgt,
                    "actual_ctx": primary["total_ctx"],
                    "band": band,
                    "primary": {k: v for k, v in primary.items() if k != "pieces"},
                    "serial": ({k: v for k, v in serial.items() if k != "pieces"} if serial else None),
                    "parity": parity,
                    "canary_hits": canary_hits,
                })
        finally:
            stop_mon.set()
            t_mon.join(timeout=5.0)
            if proc.poll() is None:
                try:
                    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)) as c:
                        c.request("POST", "/_benchmark/stop", b"{}", {"Content-Type": "application/json"})
                        r = c.getresponse()
                        _ = r.read()
                    proc.wait(timeout=20.0)
                except Exception:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=15.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10.0)

    time.sleep(1.0)
    post_gtt = read_int(gpu_dir / "mem_info_gtt_used") if gpu_dir else 0
    post_vram = read_int(gpu_dir / "mem_info_vram_used") if gpu_dir else 0
    gib = 1024 ** 3
    res = {
        "label": label,
        "kv_type": kv_type,
        "ctx_size": ctx_size,
        "dry_run": False,
        "model": str(model),
        "draft_model": str(draft_model) if draft_model else None,
        "dflash_walk": dflash_walk,
        "peak_rss_gib": round(peak_rss_kib / (1024 ** 2), 3),
        "peak_gtt_gib": round(peak_gtt_b / gib, 3),
        "peak_vram_gib": round(peak_vram_b / gib, 3),
        "gtt_delta_mib": round((post_gtt - base_gtt) / (1024 ** 2), 1),
        "vram_delta_mib": round((post_vram - base_vram) / (1024 ** 2), 1),
        "stages": stages,
    }
    (run_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def render_summary_md(all_results: list[dict[str, Any]]) -> tuple[str, bool]:
    lines = [
        "# Abyss Flash-Next 4K -> 32K -> 128K -> 250K Scaling Summary",
        "",
        "| Label | KV | Actual Ctx | Prefill (t/s) | DFlash2 Bkd (t/s) | Serial M=1 (t/s) | Target / Draft (ms/rd) | Acc % | Tok/rd | Parity | Canaries | Peak GTT (GiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: | ---: |",
    ]
    any_fail = False
    for r in all_results:
        if r.get("dry_run"):
            lines.append(
                f"| `{r['label']}` | `{r['kv_type']}` | targets={r['targets']} | DRY-RUN | - | - | - | - | - | - | - | - |"
            )
            continue
        for st in r["stages"]:
            sp = st["primary"]
            par = st["parity"]
            ser_tps = f"{par['serial_decode_tok_s']:.2f}" if par else "-"
            if par is None:
                par_s = "-"
            elif par["exact_match"]:
                par_s = f"EXACT ({par['compared_tokens']})"
            else:
                par_s = f"MISMATCH@{par['first_diff_char']}"
                any_fail = True
            can_ok = sum(1 for v in st["canary_hits"].values() if v)
            can_tot = len(st["canary_hits"])
            if can_ok != can_tot:
                any_fail = True
            lines.append(
                f"| `{r['label']}` | `{r['kv_type']}` | {st['actual_ctx']:,} | {sp['prefill_tok_s']:.1f} | "
                f"**{sp['backend_decode_tok_s']:.2f}** | {ser_tps} | "
                f"{sp['target_ms_per_rd']:.2f} / {sp['draft_ms_per_rd']:.2f} | "
                f"{sp['acceptance_rate']*100:.1f}% | {sp['tok_per_rd']:.2f} | {par_s} | "
                f"{can_ok}/{can_tot} | {r['peak_gtt_gib']:.2f} |"
            )
    return "\n".join(lines) + "\n", any_fail


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Abyss Flash-Next live 4K -> 32K -> 128K -> 250K decode, parity & canary benchmark"
    )
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Flash-Next shard-1 GGUF or model directory")
    ap.add_argument("--draft-model", type=str, default=str(DEFAULT_DRAFT), help="DFlash2 GGUF path (or 'none')")
    ap.add_argument("--no-draft", action="store_true", help="Disable speculative drafting (serial M=1 only)")
    ap.add_argument("--kv-types", default="turbo4,q8_0,f16", help="Comma-separated KV types")
    ap.add_argument("--ctx-size", type=int, default=262144)
    ap.add_argument(
        "--contexts",
        default="4096,32768,131072,250000",
        help="Comma-separated incremental target context lengths",
    )
    ap.add_argument("--cache-ram", type=int, default=2048, help="Recurrent checkpoint RAM cap in MiB")
    ap.add_argument("--checkpoint-every", type=int, default=16384, help="Prefill checkpoint interval in tokens")
    ap.add_argument("--draft-len", type=int, default=8)
    ap.add_argument("--adaptive-draft", action="store_true")
    ap.add_argument("--ple-in-ram", action="store_true")
    ap.add_argument("--dn-state-f16", action="store_true")
    ap.add_argument("--dflash-walk", choices=["bellman", "greedy"], default="bellman")
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--parity-tokens", type=int, default=64, help="Serial vs DFlash2 parity tokens (0 disables)")
    ap.add_argument("--label-prefix", default="flash-next")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "abyss-flash-next-250k" / time.strftime("%Y%m%d-%H%M%S"),
    )
    ap.add_argument("--dry-run", action="store_true", help="Stage server commands without launching GPU server")
    args = ap.parse_args()

    model_path = resolve_gguf_shard1(args.model.expanduser())
    draft_path: Path | None = None
    if not args.no_draft and args.draft_model.lower() != "none":
        draft_path = Path(args.draft_model).expanduser()

    kv_types = [x.strip() for x in args.kv_types.split(",") if x.strip()]
    targets = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict[str, Any]] = []
    for kv in kv_types:
        res = run_kv_session(
            binary=args.binary,
            model=model_path,
            draft_model=draft_path,
            kv_type=kv,
            ctx_size=args.ctx_size,
            cache_ram_mib=args.cache_ram,
            checkpoint_every=args.checkpoint_every,
            draft_len=args.draft_len,
            adaptive_draft=args.adaptive_draft,
            ple_in_ram=args.ple_in_ram,
            dn_state_f16=args.dn_state_f16,
            dflash_walk=args.dflash_walk,
            targets=targets,
            decode_tokens=args.decode_tokens,
            parity_tokens=args.parity_tokens,
            out_dir=args.out_dir,
            label=f"{args.label_prefix}-{kv}",
            dry_run=args.dry_run,
        )
        all_results.append(res)

    (args.out_dir / "summary.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    md, any_fail = render_summary_md(all_results)
    (args.out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"[done] saved summary to {args.out_dir}")
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
