#!/usr/bin/env python3
"""Automated 1K/4K benchmark, parity, sweep, and memory-cleanup verifier for Abyss v2 (Qwen3.8-27B Q8 + DFlash2)."""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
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
DEFAULT_MODEL = Path(
    os.environ.get(
        "ABYSS_MODEL",
        str(DEFAULT_MODELS_DIR / "qwen3.8-27b-q8" / "Qwen3.8-27B-Q8_0.gguf"),
    )
)
DEFAULT_DRAFT = Path(
    os.environ.get(
        "ABYSS_DRAFT_MODEL",
        str(DEFAULT_MODELS_DIR / "qwen3.8-27b-dflash2-q8" / "Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf"),
    )
)
DEFAULT_FIXTURES_DIR = Path(
    os.environ.get("ABYSS_FIXTURES_DIR", str(Path(tempfile.gettempdir()) / "abyss-v2-fixtures"))
)
FIXTURE_1K = Path(
    os.environ.get("ABYSS_FIXTURE_1K", str(DEFAULT_FIXTURES_DIR / "code_1k.tokens.json"))
)
FIXTURE_4K = Path(
    os.environ.get("ABYSS_FIXTURE_4K", str(DEFAULT_FIXTURES_DIR / "prompt_4k.json"))
)

GOLDEN_1K_SERIAL: Path | None = (
    Path(os.environ["ABYSS_GOLDEN_1K_SERIAL"]) if os.environ.get("ABYSS_GOLDEN_1K_SERIAL") else None
)
GOLDEN_1K_STOCK: Path | None = (
    Path(os.environ["ABYSS_GOLDEN_1K_STOCK"]) if os.environ.get("ABYSS_GOLDEN_1K_STOCK") else None
)
GOLDEN_4K_FLASH: Path | None = (
    Path(os.environ["ABYSS_GOLDEN_4K_FLASH"]) if os.environ.get("ABYSS_GOLDEN_4K_FLASH") else None
)

ROCM_SMI_CANDIDATES = [
    "/opt/rocm/bin/rocm-smi",
    "/opt/rocm-7.2.2/bin/rocm-smi",
    "rocm-smi",
]
DRM_GPU_DIR = Path("/sys/class/drm/card1/device")

TARGET_TTFT_S = 7.0
TARGET_DECODE_TOKS = 30.0
VRAM_LEAK_THRESHOLD_BYTES = 128 * 1024 * 1024  # 128 MiB
GTT_LEAK_THRESHOLD_BYTES = 256 * 1024 * 1024   # 256 MiB


def find_drm_gpu_dir() -> Path | None:
    if (DRM_GPU_DIR / "mem_info_gtt_used").exists():
        return DRM_GPU_DIR
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        if (card / "mem_info_gtt_used").exists():
            return card
    return None


def read_int_file(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except OSError:
        return None


def parse_proc_fields(path: str | Path) -> dict[str, int]:
    try:
        content = Path(path).read_text()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return {}
    return {
        key.rstrip(":"): int(val)
        for key, val in re.findall(r"^([\w:-]+)\s+(\d+)\b", content, re.M)
    }


def _try_float(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _try_int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def query_rocm_smi() -> dict[str, Any]:
    for exe in ROCM_SMI_CANDIDATES:
        if "/" in exe and not Path(exe).exists():
            continue
        try:
            proc = subprocess.run(
                [exe, "--showuse", "--showmeminfo", "vram", "gtt", "--showpower", "--showclocks", "--json"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                raw = json.loads(proc.stdout)
                card_key = next(iter(raw.keys()), None)
                if card_key and isinstance(raw[card_key], dict):
                    c = raw[card_key]
                    return {
                        "source": exe,
                        "card": card_key,
                        "sclk": c.get("sclk clock speed:", "").strip("()"),
                        "sclk_level": c.get("sclk clock level:"),
                        "power_w": _try_float(c.get("Current Socket Graphics Package Power (W)")),
                        "gpu_use_pct": _try_float(c.get("GPU use (%)")),
                        "vram_used_bytes": _try_int(c.get("VRAM Total Used Memory (B)")),
                        "vram_total_bytes": _try_int(c.get("VRAM Total Memory (B)")),
                        "gtt_used_bytes": _try_int(c.get("GTT Total Used Memory (B)")),
                        "gtt_total_bytes": _try_int(c.get("GTT Total Memory (B)")),
                        "raw": c,
                    }
        except Exception:
            continue
    return {"source": "unavailable"}


def check_kfd_users() -> list[str]:
    try:
        proc = subprocess.run(["fuser", "/dev/kfd"], capture_output=True, text=True, timeout=5, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().split()
    except FileNotFoundError:
        pass
    return []


def sample_telemetry(pid: int | None, gpu_dir: Path | None) -> dict[str, Any]:
    mem = parse_proc_fields("/proc/meminfo")
    vm = parse_proc_fields("/proc/vmstat")
    proc_status = parse_proc_fields(f"/proc/{pid}/status") if pid else {}
    load1, load5, load15 = os.getloadavg()
    row: dict[str, Any] = {
        "at": time.monotonic(),
        "rss_kib": proc_status.get("VmRSS", 0),
        "rss_hwm_kib": proc_status.get("VmHWM", 0),
        "process_swap_kib": proc_status.get("VmSwap", 0),
        "available_kib": mem.get("MemAvailable", 0),
        "swap_free_kib": mem.get("SwapFree", 0),
        "swapout_pages": vm.get("pswpout", 0),
        "oom_kills": vm.get("oom_kill", 0),
        "load_1m": load1,
        "load_5m": load5,
        "load_15m": load15,
    }
    if gpu_dir is not None:
        row["gtt_bytes"] = read_int_file(gpu_dir / "mem_info_gtt_used") or 0
        row["vram_bytes"] = read_int_file(gpu_dir / "mem_info_vram_used") or 0
        row["gpu_busy"] = read_int_file(gpu_dir / "gpu_busy_percent") or 0
        power_files = list(gpu_dir.glob("hwmon/hwmon*/power1_average"))
        if power_files:
            uw = read_int_file(power_files[0])
            row["power_w"] = (uw / 1e6) if uw is not None else None
    else:
        row["gtt_bytes"] = 0
        row["vram_bytes"] = 0
        row["gpu_busy"] = 0
    return row


def check_host_idle(allow_busy: bool = False) -> dict[str, Any]:
    gpu_dir = find_drm_gpu_dir()
    smi = query_rocm_smi()
    sys_sample = sample_telemetry(None, gpu_dir)
    kfd_pids = check_kfd_users()

    gpu_util = smi.get("gpu_use_pct")
    if gpu_util is None:
        gpu_util = float(sys_sample.get("gpu_busy", 0))
    load_1m = sys_sample["load_1m"]
    avail_gib = sys_sample["available_kib"] / (1024 * 1024)

    warnings: list[str] = []
    if kfd_pids:
        warnings.append(f"/dev/kfd already held by PIDs: {kfd_pids}")
    if gpu_util is not None and gpu_util > 10.0:
        warnings.append(f"GPU busy ({gpu_util:.1f}% > 10%)")
    if load_1m > 4.0:
        warnings.append(f"High CPU load average (1m={load_1m:.2f} > 4.0)")
    if avail_gib < 45.0:
        warnings.append(f"Low MemAvailable ({avail_gib:.1f} GiB < 45 GiB)")

    report = {
        "idle": len(warnings) == 0,
        "warnings": warnings,
        "kfd_pids": kfd_pids,
        "load_avg": [sys_sample["load_1m"], sys_sample["load_5m"], sys_sample["load_15m"]],
        "mem_available_gib": round(avail_gib, 2),
        "swap_free_gib": round(sys_sample["swap_free_kib"] / (1024 * 1024), 2),
        "rocm_smi": {k: v for k, v in smi.items() if k != "raw"},
        "sysfs_vram_mib": round(sys_sample["vram_bytes"] / (1024 * 1024), 1),
        "sysfs_gtt_mib": round(sys_sample["gtt_bytes"] / (1024 * 1024), 1),
        "sysfs_gpu_busy_pct": sys_sample["gpu_busy"],
        "sysfs_power_w": sys_sample.get("power_w"),
    }

    print(
        f"[host-check] idle={report['idle']} load={load_1m:.2f}/{sys_sample['load_5m']:.2f}/{sys_sample['load_15m']:.2f} "
        f"gpu_util={gpu_util}% sclk={smi.get('sclk', '?')} power={smi.get('power_w', sys_sample.get('power_w'))}W "
        f"vram={report['sysfs_vram_mib']}MiB gtt={report['sysfs_gtt_mib']}MiB "
        f"mem_avail={avail_gib:.1f}GiB kfd_pids={kfd_pids}",
        flush=True,
    )
    if warnings:
        for w in warnings:
            print(f"[host-check] WARNING: {w}", flush=True)
        if not allow_busy:
            raise RuntimeError("Host is not idle (pass --allow-busy to override): " + "; ".join(warnings))
    return report


def load_fixture(fixture_arg: str, work_dir: Path) -> dict[str, Any]:
    if fixture_arg == "1k":
        path = FIXTURE_1K
    elif fixture_arg == "4k":
        path = FIXTURE_4K
    else:
        path = Path(fixture_arg)
    if not path.exists():
        raise FileNotFoundError(
            f"Fixture not found: {path}. Pass --fixture /path/to/prompt_ids.json or set ABYSS_FIXTURE_1K."
        )

    raw = json.loads(path.read_text())
    if isinstance(raw, list):
        ids = raw
        text = None
        ids_path = path
        text_path = None
    elif isinstance(raw, dict) and "ids" in raw:
        ids = raw["ids"]
        text = raw.get("text")
        ids_path = work_dir / f"prompt_ids_{len(ids)}.json"
        ids_path.write_text(json.dumps(ids, separators=(",", ":")))
        text_path = None
        if isinstance(text, str):
            text_path = work_dir / f"prompt_text_{len(ids)}.txt"
            text_path.write_text(text)
    else:
        raise ValueError(f"Unsupported fixture JSON structure in {path}")

    encoded = json.dumps(ids, separators=(",", ":")).encode()
    return {
        "source_path": str(path),
        "ids_path": str(ids_path),
        "text_path": str(text_path) if text_path else None,
        "prompt_len": len(ids),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def load_golden_refs(prompt_len: int) -> dict[str, list[int]]:
    refs: dict[str, list[int]] = {}
    if prompt_len == 1024:
        if GOLDEN_1K_SERIAL is not None and GOLDEN_1K_SERIAL.exists():
            d = json.loads(GOLDEN_1K_SERIAL.read_text())
            if "tokens" in d:
                refs["f16-serial.json"] = d["tokens"]
        if GOLDEN_1K_STOCK is not None and GOLDEN_1K_STOCK.exists():
            d = json.loads(GOLDEN_1K_STOCK.read_text())
            if "token_ids" in d:
                refs["idle-stock-1/1024.json"] = d["token_ids"]
    elif prompt_len == 4096:
        if GOLDEN_4K_FLASH is not None and GOLDEN_4K_FLASH.exists():
            d = json.loads(GOLDEN_4K_FLASH.read_text())
            if "token_ids" in d:
                refs["flash-4096/4096.json"] = d["token_ids"]
    return refs


def compare_token_lists(actual: list[int], expected: list[int]) -> dict[str, Any]:
    n = min(len(actual), len(expected))
    diffs = [(i, actual[i], expected[i]) for i in range(n) if actual[i] != expected[i]]
    exact_prefix = diffs[0][0] if diffs else n
    return {
        "compared": n,
        "exact_match": len(diffs) == 0 and len(actual) == len(expected),
        "prefix_exact_match": len(diffs) == 0,
        "matching_tokens": n - len(diffs),
        "first_divergence_index": diffs[0][0] if diffs else None,
        "exact_prefix_len": exact_prefix,
        "first_diff": (
            {"index": diffs[0][0], "actual": diffs[0][1], "expected": diffs[0][2]}
            if diffs
            else None
        ),
        "total_diffs": len(diffs),
    }


def allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json_post(port: int, path: str, payload: dict[str, Any], timeout: float = 30.0) -> tuple[int, Any]:
    wire = json.dumps(payload, separators=(",", ":"))
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as conn:
        conn.connect()
        conn.request("POST", path, wire, {"Content-Type": "application/json"})
        with conn.getresponse() as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                body = {"raw": raw}
            return resp.status, body


def stream_chat_completion(
    port: int,
    *,
    max_tokens: int,
    kv_type: str,
    no_draft: bool,
    prompt_len: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    timeout: float = 600.0,
) -> dict[str, Any]:
    try:
        http_json_post(port, "/slots/0?action=erase", {}, timeout=15.0)
    except Exception:
        pass

    payload: dict[str, Any] = {
        "model": "bench",
        "stream": True,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": "benchmark fixture"}],
        "temperature": temperature,
        "top_p": top_p,
        "bench_kv": kv_type,
        "bench_no_draft": no_draft,
    }
    wire = json.dumps(payload, separators=(",", ":"))

    token_ids: list[int] = []
    arrivals: list[float] = []
    pieces: list[str] = []
    final_event: dict[str, Any] | None = None
    saw_done = False

    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as conn:
        conn.connect()
        t_start = time.monotonic()
        conn.request(
            "POST",
            "/v1/chat/completions",
            wire,
            {"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        with conn.getresponse() as resp:
            if resp.status != 200:
                err_body = resp.read(1024).decode("utf-8", errors="replace")
                raise RuntimeError(f"POST /v1/chat/completions failed: HTTP {resp.status}: {err_body}")
            ctype = resp.getheader("Content-Type", "")
            if not ctype.startswith("text/event-stream"):
                err_body = resp.read(1024).decode("utf-8", errors="replace")
                raise RuntimeError(f"Unexpected Content-Type {ctype!r}: {err_body}")

            for raw_line in resp:
                mark = time.monotonic() - t_start
                stripped = raw_line.strip()
                if stripped == b"data: [DONE]":
                    saw_done = True
                    break
                if not raw_line.startswith(b"data: "):
                    continue
                event = json.loads(raw_line[6:])
                if "error" in event:
                    raise RuntimeError(f"SSE error event: {event['error']}")
                if "timings" in event:
                    final_event = event
                    if "token_id" in event and len(token_ids) < max_tokens:
                        token_ids.append(int(event["token_id"]))
                        arrivals.append(mark)
                    continue
                if "token_id" in event:
                    tok = event["token_id"]
                    if not isinstance(tok, int) or not (0 <= tok < 248320):
                        raise RuntimeError(f"Invalid token_id in SSE stream: {tok!r}")
                    token_ids.append(tok)
                    arrivals.append(mark)
                delta = event.get("choices", [{}])[0].get("delta", {})
                if isinstance(delta.get("content"), str):
                    pieces.append(delta["content"])
        t_end = time.monotonic()

    if not saw_done:
        raise RuntimeError(f"SSE stream ended without data: [DONE] (got {len(token_ids)}/{max_tokens} tokens)")
    if final_event is None or "timings" not in final_event:
        raise RuntimeError(f"SSE stream missing final timings chunk (got {len(token_ids)}/{max_tokens} tokens)")
    if len(token_ids) != max_tokens:
        raise RuntimeError(f"Token count mismatch: got {len(token_ids)} expected {max_tokens}")

    timings = final_event["timings"]
    if timings.get("prompt_n") != prompt_len:
        raise RuntimeError(f"Unexpected prompt_n: got {timings.get('prompt_n')} expected {prompt_len} ({timings})")
    if timings.get("predicted_n") != max_tokens:
        raise RuntimeError(f"Unexpected predicted_n: got {timings.get('predicted_n')} expected {max_tokens} ({timings})")
    if timings.get("cache_n", 0) != 0:
        raise RuntimeError(f"Expected cache_n == 0 (fresh prefill), got {timings}")
    if not no_draft and timings.get("draft_n", 0) <= 0:
        raise RuntimeError(f"Speculative run reported draft_n <= 0: {timings}")
    if no_draft and timings.get("draft_n", 0) != 0:
        raise RuntimeError(f"Serial (bench_no_draft=true) run unexpectedly drafted: {timings}")

    http_ttft_s = arrivals[0]
    decode_span = arrivals[-1] - arrivals[0]
    hot_decode_tok_s = ((max_tokens - 1) / decode_span) if decode_span > 0 and max_tokens > 1 else 0.0

    steps = timings.get("steps") or 0
    tok_per_rd = (max_tokens / steps) if steps > 0 else 0.0
    ms_per_rd = (timings.get("predicted_ms", 0.0) / steps) if steps > 0 else 0.0
    draft_ms_per_rd = (timings.get("draft_ms", 0.0) / steps) if steps > 0 else 0.0
    target_ms_per_rd = (timings.get("target_ms", 0.0) / steps) if steps > 0 else 0.0
    finish_ms_per_rd = (timings.get("finish_ms", 0.0) / steps) if steps > 0 else 0.0

    return {
        "no_draft": no_draft,
        "kv_type": kv_type,
        "prompt_tokens": prompt_len,
        "predicted_tokens": max_tokens,
        "http_ttft_s": http_ttft_s,
        "hot_decode_tok_s": hot_decode_tok_s,
        "engine_decode_tok_s": timings.get("predicted_per_second"),
        "http_total_s": t_end - t_start,
        "request_start": t_start,
        "request_end": t_end,
        "tok_per_rd": tok_per_rd,
        "ms_per_rd": ms_per_rd,
        "draft_ms_per_rd": draft_ms_per_rd,
        "target_ms_per_rd": target_ms_per_rd,
        "finish_ms_per_rd": finish_ms_per_rd,
        "timings": timings,
        "token_ids": token_ids,
        "arrival_s": arrivals,
        "content_preview": "".join(pieces)[:240],
    }


def summarize_memory(
    samples: list[dict[str, Any]],
    win_start: float,
    win_end: float,
    ttft_s: float,
) -> dict[str, Any]:
    window = [s for s in samples if win_start <= s["at"] <= win_end]
    if not window:
        window = samples
    decode = [s for s in window if s["at"] >= win_start + ttft_s]
    return {
        "peak_rss_gib": round(max((s["rss_kib"] for s in window), default=0) / (1024 * 1024), 3),
        "rss_hwm_gib": round(max((s["rss_hwm_kib"] for s in window), default=0) / (1024 * 1024), 3),
        "peak_gtt_gib": round(max((s["gtt_bytes"] for s in window), default=0) / (1024**3), 3),
        "steady_decode_gtt_gib": (
            round(statistics.median(s["gtt_bytes"] for s in decode) / (1024**3), 3) if decode else None
        ),
        "peak_vram_gib": round(max((s["vram_bytes"] for s in window), default=0) / (1024**3), 3),
        "peak_swap_mib": round(max((s["process_swap_kib"] for s in window), default=0) / 1024, 2),
        "min_mem_available_gib": round(min((s["available_kib"] for s in window), default=0) / (1024 * 1024), 2),
        "samples": len(window),
    }


def run_server_session(
    *,
    binary: Path,
    model: Path,
    draft_model: Path,
    fixture: dict[str, Any],
    kv_type: str,
    ctx_size: int,
    tree_budget: int,
    tree_temp: float | None,
    warmup_tokens: int,
    measure_tokens: int,
    run_serial_parity: bool,
    serial_tokens: int | None,
    extra_env: dict[str, str],
    extra_args: list[str],
    out_dir: Path,
    label: str,
) -> dict[str, Any]:
    run_dir = out_dir / label
    run_dir.mkdir(parents=True, exist_ok=True)
    gpu_dir = find_drm_gpu_dir()
    pre_baseline = sample_telemetry(None, gpu_dir)
    pre_smi = query_rocm_smi()
    pre_kfd_pids = set(check_kfd_users())

    port = allocate_free_port()
    env = os.environ.copy()
    env.pop("ABYSS_FORCE_CPU", None)
    env["ABYSS_BENCH_PROMPT_IDS"] = fixture["ids_path"]
    if fixture.get("text_path"):
        env["ABYSS_BENCH_PROMPT_TEXT"] = fixture["text_path"]
    if tree_temp is not None:
        env["ABYSS_TREE_TEMP"] = f"{tree_temp:.4g}"
    else:
        env.pop("ABYSS_TREE_TEMP", None)
    env.update(extra_env)

    cmd = [
        str(binary),
        "--model", str(model),
        "--draft-model", str(draft_model),
        "--mmproj", "none",
        "--kv-type", kv_type,
        "--ctx-size", str(ctx_size),
        "--cache-ram", "0",
        "--temp", "0",
        "--top-p", "1",
        "--tree-budget", str(tree_budget),
        "--alias", "bench",
        "--serve", f"127.0.0.1:{port}",
        *extra_args,
    ]

    print(
        f"\n[run:{label}] launching kv={kv_type} ctx={ctx_size} budget={tree_budget} "
        f"tree_temp={tree_temp if tree_temp is not None else 'default'} port={port}",
        flush=True,
    )

    samples: list[dict[str, Any]] = []
    monitor_errors: list[str] = []
    stop_event = threading.Event()
    server_log_path = run_dir / "server.log"

    t_launch = time.monotonic()
    clean_stop = False
    proc: subprocess.Popen[bytes] | None = None

    with server_log_path.open("wb") as log_fh:
        proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)

        def monitor_loop() -> None:
            while not stop_event.is_set() and proc.poll() is None:
                try:
                    row = sample_telemetry(proc.pid, gpu_dir)
                    samples.append(row)
                    if row["oom_kills"] > pre_baseline["oom_kills"]:
                        monitor_errors.append("Host OOM kill counter increased")
                    if (
                        row["available_kib"] < 8 * 1024 * 1024
                        and (row["swapout_pages"] - pre_baseline["swapout_pages"]) > 262144
                    ):
                        monitor_errors.append("Host memory pressure with >1 GiB swapout")
                    if monitor_errors:
                        proc.terminate()
                        return
                except Exception as exc:
                    monitor_errors.append(f"monitor exception: {exc}")
                stop_event.wait(0.25)

        watcher = threading.Thread(target=monitor_loop, daemon=True)
        watcher.start()

        try:
            deadline = time.monotonic() + 300.0
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)) as conn:
                        conn.request("GET", "/health")
                        with conn.getresponse() as resp:
                            if resp.status == 200:
                                body = json.loads(resp.read().decode("utf-8", errors="replace"))
                                if body.get("status") == "ok":
                                    break
                except (OSError, http.client.HTTPException, json.JSONDecodeError):
                    pass
                time.sleep(0.2)
            else:
                log_tail = server_log_path.read_text(errors="replace")[-2000:]
                raise RuntimeError(
                    f"Server failed to become healthy (exit={proc.poll()}, monitor={monitor_errors}):\n{log_tail}"
                )

            load_s = time.monotonic() - t_launch
            post_load = sample_telemetry(proc.pid, gpu_dir)
            print(
                f"[run:{label}] ready in {load_s:.2f}s | RSS={post_load['rss_kib']/(1024**2):.2f}GiB "
                f"GTT={post_load['gtt_bytes']/(1024**3):.2f}GiB VRAM={post_load['vram_bytes']/(1024**3):.2f}GiB",
                flush=True,
            )

            warmup_res = None
            if warmup_tokens > 0:
                print(f"[run:{label}] warmup ({warmup_tokens} tok, speculative)...", flush=True)
                warmup_res = stream_chat_completion(
                    port,
                    max_tokens=warmup_tokens,
                    kv_type=kv_type,
                    no_draft=False,
                    prompt_len=fixture["prompt_len"],
                )
                print(
                    f"[run:{label}] warmup done: TTFT={warmup_res['http_ttft_s']:.2f}s "
                    f"decode={warmup_res['hot_decode_tok_s']:.2f} tok/s",
                    flush=True,
                )

            print(f"[run:{label}] measuring ({measure_tokens} tok, speculative)...", flush=True)
            spec_res = stream_chat_completion(
                port,
                max_tokens=measure_tokens,
                kv_type=kv_type,
                no_draft=False,
                prompt_len=fixture["prompt_len"],
            )
            spec_mem = summarize_memory(samples, spec_res["request_start"], spec_res["request_end"], spec_res["http_ttft_s"])

            t = spec_res["timings"]
            ttft_ok = spec_res["http_ttft_s"] < TARGET_TTFT_S
            dec_ok = spec_res["hot_decode_tok_s"] >= TARGET_DECODE_TOKS
            print(
                f"[run:{label}] SPEC RESULT: TTFT={spec_res['http_ttft_s']:.3f}s ({'PASS' if ttft_ok else 'MISS'} <7.0s) | "
                f"HotDecode={spec_res['hot_decode_tok_s']:.2f} tok/s ({'PASS' if dec_ok else 'MISS'} >=30.0) | "
                f"EngineDecode={(spec_res['engine_decode_tok_s'] or 0.0):.2f} tok/s | "
                f"prompt={t.get('prompt_ms', 0):.1f}ms steps={t.get('steps')} tok/rd={spec_res['tok_per_rd']:.2f} "
                f"acc={100.0*t.get('acceptance_rate', 0):.1f}% "
                f"(draft={spec_res['draft_ms_per_rd']:.1f}ms target={spec_res['target_ms_per_rd']:.1f}ms "
                f"finish={spec_res['finish_ms_per_rd']:.1f}ms /rd)",
                flush=True,
            )

            serial_res = None
            self_parity = None
            if run_serial_parity:
                n_ser = serial_tokens or measure_tokens
                print(f"[run:{label}] running serial parity check (bench_no_draft=true, {n_ser} tok)...", flush=True)
                serial_res = stream_chat_completion(
                    port,
                    max_tokens=n_ser,
                    kv_type=kv_type,
                    no_draft=True,
                    prompt_len=fixture["prompt_len"],
                    timeout=900.0,
                )
                self_parity = compare_token_lists(spec_res["token_ids"][:n_ser], serial_res["token_ids"])
                print(
                    f"[run:{label}] SELF-SPECULATIVE PARITY: {self_parity['matching_tokens']}/{self_parity['compared']} "
                    f"({'EXACT PASS' if self_parity['exact_match'] else 'MISMATCH at idx ' + str(self_parity['first_divergence_index'])}) | "
                    f"serial TTFT={serial_res['http_ttft_s']:.3f}s decode={serial_res['hot_decode_tok_s']:.2f} tok/s",
                    flush=True,
                )

            golden_refs = load_golden_refs(fixture["prompt_len"])
            golden_cmp: dict[str, Any] = {}
            for ref_name, ref_ids in golden_refs.items():
                cmp_spec = compare_token_lists(spec_res["token_ids"], ref_ids[: len(spec_res["token_ids"])])
                golden_cmp[ref_name] = cmp_spec
                print(
                    f"[run:{label}] GOLDEN ({ref_name}): {cmp_spec['matching_tokens']}/{cmp_spec['compared']} "
                    f"(exact_prefix={cmp_spec['exact_prefix_len']}, first_div={cmp_spec['first_divergence_index']})",
                    flush=True,
                )

            if warmup_res is not None:
                warm_prefix_cmp = compare_token_lists(
                    warmup_res["token_ids"],
                    spec_res["token_ids"][: len(warmup_res["token_ids"])],
                )
            else:
                warm_prefix_cmp = None

            if monitor_errors:
                raise RuntimeError(f"Monitor aborted run: {monitor_errors}")

        finally:
            stop_event.set()
            watcher.join(timeout=5.0)
            if proc is not None and proc.poll() is None:
                try:
                    status, _ = http_json_post(port, "/_benchmark/stop", {}, timeout=10.0)
                    if status == 200:
                        proc.wait(timeout=20.0)
                        clean_stop = (proc.returncode == 0)
                except (OSError, http.client.HTTPException, subprocess.TimeoutExpired):
                    pass
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=20.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10.0)

    time.sleep(1.0)
    post_exit = sample_telemetry(None, gpu_dir)
    post_smi = query_rocm_smi()
    post_kfd_pids = check_kfd_users()

    vram_delta = post_exit["vram_bytes"] - pre_baseline["vram_bytes"]
    gtt_delta = post_exit["gtt_bytes"] - pre_baseline["gtt_bytes"]
    new_kfd_pids = sorted(set(post_kfd_pids) - pre_kfd_pids)
    cleanup_ok = (
        clean_stop
        and (proc.returncode == 0)
        and vram_delta <= VRAM_LEAK_THRESHOLD_BYTES
        and gtt_delta <= GTT_LEAK_THRESHOLD_BYTES
        and not new_kfd_pids
        and str(proc.pid) not in post_kfd_pids
    )
    print(
        f"[run:{label}] CLEANUP: clean_stop={clean_stop} rc={proc.returncode} "
        f"vram_delta={vram_delta/(1024**2):+.1f}MiB gtt_delta={gtt_delta/(1024**2):+.1f}MiB "
        f"kfd_pids={post_kfd_pids} ({'PASS' if cleanup_ok else 'CHECK'})",
        flush=True,
    )

    result = {
        "label": label,
        "config": {
            "binary": str(binary),
            "model": str(model),
            "draft_model": str(draft_model),
            "fixture": fixture,
            "kv_type": kv_type,
            "ctx_size": ctx_size,
            "tree_budget": tree_budget,
            "tree_temp": tree_temp,
            "warmup_tokens": warmup_tokens,
            "measure_tokens": measure_tokens,
            "extra_env": extra_env,
            "extra_args": extra_args,
        },
        "load_s": round(load_s, 3),
        "warmup": warmup_res,
        "speculative": spec_res,
        "serial": serial_res,
        "self_speculative_parity": self_parity,
        "warmup_prefix_parity": warm_prefix_cmp,
        "golden_comparison": golden_cmp,
        "memory": spec_mem,
        "cleanup": {
            "clean_stop": clean_stop,
            "returncode": proc.returncode,
            "vram_delta_bytes": vram_delta,
            "gtt_delta_bytes": gtt_delta,
            "pre_vram_bytes": pre_baseline["vram_bytes"],
            "post_vram_bytes": post_exit["vram_bytes"],
            "pre_gtt_bytes": pre_baseline["gtt_bytes"],
            "post_gtt_bytes": post_exit["gtt_bytes"],
            "post_kfd_pids": post_kfd_pids,
            "pre_rocm_smi": {k: v for k, v in pre_smi.items() if k != "raw"},
            "post_rocm_smi": {k: v for k, v in post_smi.items() if k != "raw"},
            "cleanup_ok": cleanup_ok,
        },
        "goals": {
            "ttft_under_7s": spec_res["http_ttft_s"] < TARGET_TTFT_S,
            "decode_ge_30tps": spec_res["hot_decode_tok_s"] >= TARGET_DECODE_TOKS,
            "self_parity_exact": self_parity["exact_match"] if self_parity is not None else None,
            "cleanup_ok": cleanup_ok,
        },
        "server_log": str(server_log_path),
    }

    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def print_summary_table(results: list[dict[str, Any]]) -> None:
    print("\n### Benchmark Summary Table\n")
    print(
        "| Label | KV | Ctx | Budget | Temp | HTTP TTFT (s) | Hot Decode (tok/s) | Prompt (ms) | "
        "Draft (ms/rd) | Target (ms/rd) | Finish (ms/rd) | Steps | Acc % | Tok/rd | Self Parity | Golden Prefix | Peak RSS / GTT (GiB) | Cleanup |"
    )
    print(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|\n",
        end="",
    )
    for r in results:
        c = r["config"]
        s = r["speculative"]
        t = s["timings"]
        m = r["memory"]
        sp = r["self_speculative_parity"]
        sp_str = (
            f"{sp['matching_tokens']}/{sp['compared']}"
            + (" OK" if sp["exact_match"] else f" div@{sp['first_divergence_index']}")
            if sp is not None
            else "-"
        )
        gc = r["golden_comparison"]
        if gc:
            first_ref = next(iter(gc.values()))
            g_str = (
                f"{first_ref['exact_prefix_len']}/{first_ref['compared']}"
                + ("" if first_ref["exact_match"] else f" (div@{first_ref['first_divergence_index']})")
            )
        else:
            g_str = "-"
        temp_str = f"{c['tree_temp']:.2f}" if c["tree_temp"] is not None else "def"
        cl = "OK" if r["cleanup"]["cleanup_ok"] else "WARN"
        print(
            f"| {r['label']} | {c['kv_type']} | {c['ctx_size']} | {c['tree_budget']} | {temp_str} | "
            f"{s['http_ttft_s']:.3f} | {s['hot_decode_tok_s']:.2f} | {t.get('prompt_ms', 0):.1f} | "
            f"{s['draft_ms_per_rd']:.2f} | {s['target_ms_per_rd']:.2f} | {s['finish_ms_per_rd']:.2f} | "
            f"{t.get('steps', 0)} | {100.0 * t.get('acceptance_rate', 0):.1f}% | {s['tok_per_rd']:.2f} | "
            f"{sp_str} | {g_str} | {m['peak_rss_gib']:.2f} / {m['peak_gtt_gib']:.2f} | {cl} |"
        )


def parse_env_list(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --env entry (expected KEY=VAL): {item}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Abyss v2 Qwen3.8-27B Q8 1K/4K benchmark & parity verifier")
    parser.add_argument(
        "--mode",
        choices=("idle-check", "single", "sweep", "4k", "full"),
        default="single",
        help="Execution mode",
    )
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--draft-model", type=Path, default=DEFAULT_DRAFT)
    parser.add_argument("--fixture", default="1k", help="'1k', '4k', or path to JSON fixture")
    parser.add_argument("--kv-type", default="f16", choices=("f16", "q8_0", "turbo4"))
    parser.add_argument("--kv-types", default="f16,q8_0,turbo4", help="Comma-separated KV types for sweep/full")
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--tree-budget", type=int, default=16)
    parser.add_argument("--tree-temp", type=float, default=None, help="Explicit ABYSS_TREE_TEMP (default: engine default)")
    parser.add_argument("--budgets", default="8,12,16,20,24", help="Comma-separated budgets for sweep")
    parser.add_argument("--temps", default="1.0,1.5,1.65,1.75,2.0", help="Comma-separated ABYSS_TREE_TEMP values for sweep")
    parser.add_argument("--sweep-cartesian", action="store_true", help="Run full Cartesian product of budgets x temps")
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--serial-parity", action="store_true", help="Also run bench_no_draft=true parity verification")
    parser.add_argument("--serial-tokens", type=int, default=None, help="Token count for serial parity check (default: --tokens)")
    parser.add_argument("--allow-busy", action="store_true", help="Proceed even if host/GPU idle checks warn")
    parser.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env vars (repeatable)")
    parser.add_argument("--extra-arg", action="append", default=[], help="Extra CLI args for abyss (repeatable)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "abyss-bench-v2" / time.strftime("%Y%m%d-%H%M%S"),
    )
    args = parser.parse_args()

    idle_report = check_host_idle(allow_busy=args.allow_busy)
    if args.mode == "idle-check":
        print(json.dumps(idle_report, indent=2))
        return 0 if idle_report["idle"] else 2

    if not args.binary.exists():
        raise FileNotFoundError(f"Binary not found: {args.binary}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    extra_env = parse_env_list(args.env)
    results: list[dict[str, Any]] = []

    if args.mode == "single":
        fixture = load_fixture(args.fixture, args.out_dir)
        ctx = max(args.ctx_size, fixture["prompt_len"] + args.tokens + 64)
        label = f"single-{args.kv_type}-b{args.tree_budget}-t{args.tree_temp if args.tree_temp is not None else 'def'}"
        results.append(
            run_server_session(
                binary=args.binary,
                model=args.model,
                draft_model=args.draft_model,
                fixture=fixture,
                kv_type=args.kv_type,
                ctx_size=ctx,
                tree_budget=args.tree_budget,
                tree_temp=args.tree_temp,
                warmup_tokens=args.warmup,
                measure_tokens=args.tokens,
                run_serial_parity=args.serial_parity,
                serial_tokens=args.serial_tokens,
                extra_env=extra_env,
                extra_args=args.extra_arg,
                out_dir=args.out_dir,
                label=label,
            )
        )

    elif args.mode == "4k":
        fixture = load_fixture("4k", args.out_dir)
        n_tok = args.tokens if args.tokens != 512 else 128
        ctx = max(args.ctx_size, 8192, fixture["prompt_len"] + n_tok + 64)
        results.append(
            run_server_session(
                binary=args.binary,
                model=args.model,
                draft_model=args.draft_model,
                fixture=fixture,
                kv_type=args.kv_type,
                ctx_size=ctx,
                tree_budget=args.tree_budget,
                tree_temp=args.tree_temp,
                warmup_tokens=min(args.warmup, 32),
                measure_tokens=n_tok,
                run_serial_parity=args.serial_parity,
                serial_tokens=args.serial_tokens,
                extra_env=extra_env,
                extra_args=args.extra_arg,
                out_dir=args.out_dir,
                label=f"4k-{args.kv_type}-b{args.tree_budget}",
            )
        )

    elif args.mode == "sweep":
        fixture = load_fixture(args.fixture, args.out_dir)
        ctx = max(args.ctx_size, fixture["prompt_len"] + args.tokens + 64)
        budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
        temps = [float(x.strip()) for x in args.temps.split(",") if x.strip()]
        kv_types = [x.strip() for x in args.kv_types.split(",") if x.strip()]

        if args.sweep_cartesian:
            combos = [(kv, b, t) for kv in kv_types for b in budgets for t in temps]
        else:
            combos = []
            primary_kv = kv_types[0]
            for b in budgets:
                t_def = 1.0 if b <= 8 else (args.tree_temp if args.tree_temp is not None else 1.65)
                combos.append((primary_kv, b, t_def))
            anchor_b = args.tree_budget if args.tree_budget in budgets else budgets[-1]
            for t_val in temps:
                if (primary_kv, anchor_b, t_val) not in combos:
                    combos.append((primary_kv, anchor_b, t_val))
            for kv in kv_types[1:]:
                combos.append((kv, anchor_b, args.tree_temp if args.tree_temp is not None else 1.65))

        for kv, b, t_val in combos:
            label = f"sweep-{kv}-b{b}-t{t_val:.2f}".replace(".", "p")
            results.append(
                run_server_session(
                    binary=args.binary,
                    model=args.model,
                    draft_model=args.draft_model,
                    fixture=fixture,
                    kv_type=kv,
                    ctx_size=ctx,
                    tree_budget=b,
                    tree_temp=t_val,
                    warmup_tokens=args.warmup,
                    measure_tokens=args.tokens,
                    run_serial_parity=args.serial_parity,
                    serial_tokens=args.serial_tokens,
                    extra_env=extra_env,
                    extra_args=args.extra_arg,
                    out_dir=args.out_dir,
                    label=label,
                )
            )

    elif args.mode == "full":
        fixture_1k = load_fixture("1k", args.out_dir)
        kv_types = [x.strip() for x in args.kv_types.split(",") if x.strip()]
        budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
        temps = [float(x.strip()) for x in args.temps.split(",") if x.strip()]

        for kv in kv_types:
            results.append(
                run_server_session(
                    binary=args.binary,
                    model=args.model,
                    draft_model=args.draft_model,
                    fixture=fixture_1k,
                    kv_type=kv,
                    ctx_size=4096,
                    tree_budget=args.tree_budget,
                    tree_temp=args.tree_temp,
                    warmup_tokens=args.warmup,
                    measure_tokens=args.tokens,
                    run_serial_parity=True,
                    serial_tokens=args.serial_tokens or args.tokens,
                    extra_env=extra_env,
                    extra_args=args.extra_arg,
                    out_dir=args.out_dir,
                    label=f"full-1k-{kv}-b{args.tree_budget}",
                )
            )

        primary_kv = kv_types[0]
        seen = {(primary_kv, args.tree_budget, args.tree_temp)}
        for b in budgets:
            t_val = 1.0 if b <= 8 else (args.tree_temp if args.tree_temp is not None else 1.65)
            if (primary_kv, b, t_val) in seen or (b == args.tree_budget and args.tree_temp is None):
                continue
            seen.add((primary_kv, b, t_val))
            results.append(
                run_server_session(
                    binary=args.binary,
                    model=args.model,
                    draft_model=args.draft_model,
                    fixture=fixture_1k,
                    kv_type=primary_kv,
                    ctx_size=4096,
                    tree_budget=b,
                    tree_temp=t_val,
                    warmup_tokens=args.warmup,
                    measure_tokens=args.tokens,
                    run_serial_parity=False,
                    serial_tokens=None,
                    extra_env=extra_env,
                    extra_args=args.extra_arg,
                    out_dir=args.out_dir,
                    label=f"full-sweep-{primary_kv}-b{b}-t{t_val:.2f}".replace(".", "p"),
                )
            )
        best_1k = max(
            (r for r in results if r["config"]["kv_type"] == primary_kv),
            key=lambda r: r["speculative"]["hot_decode_tok_s"],
        )
        best_b = best_1k["config"]["tree_budget"]
        for t_val in temps:
            if (primary_kv, best_b, t_val) in seen:
                continue
            seen.add((primary_kv, best_b, t_val))
            results.append(
                run_server_session(
                    binary=args.binary,
                    model=args.model,
                    draft_model=args.draft_model,
                    fixture=fixture_1k,
                    kv_type=primary_kv,
                    ctx_size=4096,
                    tree_budget=best_b,
                    tree_temp=t_val,
                    warmup_tokens=args.warmup,
                    measure_tokens=args.tokens,
                    run_serial_parity=False,
                    serial_tokens=None,
                    extra_env=extra_env,
                    extra_args=args.extra_arg,
                    out_dir=args.out_dir,
                    label=f"full-temp-{primary_kv}-b{best_b}-t{t_val:.2f}".replace(".", "p"),
                )
            )

        fixture_4k = load_fixture("4k", args.out_dir)
        results.append(
            run_server_session(
                binary=args.binary,
                model=args.model,
                draft_model=args.draft_model,
                fixture=fixture_4k,
                kv_type=primary_kv,
                ctx_size=8192,
                tree_budget=best_b,
                tree_temp=args.tree_temp,
                warmup_tokens=32,
                measure_tokens=128,
                run_serial_parity=True,
                serial_tokens=128,
                extra_env=extra_env,
                extra_args=args.extra_arg,
                out_dir=args.out_dir,
                label=f"full-4k-{primary_kv}-b{best_b}",
            )
        )

    print_summary_table(results)
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps({"idle_check": idle_report, "runs": results}, indent=2) + "\n")
    print(f"\n[done] saved summary to {summary_path}", flush=True)

    any_parity_fail = any(
        r["self_speculative_parity"] is not None and not r["self_speculative_parity"]["exact_match"]
        for r in results
    )
    if any_parity_fail:
        print("[FAIL] One or more self-speculative parity checks failed!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
