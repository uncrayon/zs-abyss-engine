#!/usr/bin/env python3
"""Sequential 4-way 250K-context & smoke Hermes agentic benchmark orchestrator.

Runs the exact same isolated Helios fixture workspace & Hermes audit task sequentially
(zero GPU contention) across:
  1. abyss_q8_0       : Abyss v2 (--kv-type q8_0 --ctx-size 262144 --cache-ram 4096 --checkpoint-every 4096 --tree-budget 16 --tree-temp 1.75)
  2. abyss_f16        : Abyss v2 (--kv-type f16  --ctx-size 262144 --cache-ram 4096 --checkpoint-every 4096 --tree-budget 16 --tree-temp 1.75)
  3. abyss_turbo4     : Abyss v2 (--kv-type turbo4 --ctx-size 262144 --cache-ram 4096 --checkpoint-every 4096 --tree-budget 16 --tree-temp 1.75)
  4. llama_q8_0       : llama.cpp + DFlash2 (-ctk q8_0 -ctv q8_0 --ctx-size 262144 --cache-ram 8192 --ctx-checkpoints 16 --jinja ...)
  5. llama_q8_0_nodraft: llama.cpp without draft (-ctk q8_0 -ctv q8_0 --ctx-size 262144 ...)
"""

from __future__ import annotations

import argparse
import glob
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[2]
sys.path.insert(0, str(BASE_DIR))

import generate_fixtures
import grade_run
import openai_proxy

DEFAULT_ABYSS_BIN = Path(os.environ.get("ABYSS_BIN", str(REPO_ROOT / "target" / "release" / "abyss")))
DEFAULT_LLAMA_BIN = Path(
    os.environ.get("LLAMA_SERVER_BIN", str(Path.home() / "llama.cpp" / "build-rocm" / "bin" / "llama-server"))
)
DEFAULT_HERMES_BIN = Path(
    os.environ.get("HERMES_BIN", shutil.which("hermes") or str(Path.home() / ".local" / "bin" / "hermes"))
)
DEFAULT_MODEL = Path(
    os.environ.get("ABYSS_MODEL", "/srv/models/qwen3.8-27b-q8/Qwen3.8-27B-Q8_0.gguf")
)
DEFAULT_DRAFT = Path(
    os.environ.get(
        "ABYSS_DRAFT_MODEL",
        "/srv/models/qwen3.8-27b-dflash2-q8/Qwen3.8-27B-DFlash2-Q8_0-mrope.gguf",
    )
)
DEFAULT_FIXTURES_DIR = generate_fixtures.DEFAULT_OUT_DIR
DEFAULT_RUNS_ROOT = Path(os.environ.get("ABYSS_AGENTIC_RUNS_DIR", str(Path(tempfile.gettempdir()) / "abyss-agentic-250k-runs")))
MODEL_ALIAS = "qwen3.8-27b-q8-dflash2"

ALL_BACKENDS = ["abyss_q8_0", "abyss_f16", "abyss_turbo4", "llama_q8_0", "llama_q8_0_nodraft"]


def find_free_port(start: int = 18200) -> int:
    for p in range(start, start + 400):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("No free TCP port found")


def read_gpu_mem_gib() -> Dict[str, float]:
    out = {"gtt_gib": 0.0, "vram_gib": 0.0}
    for cand in sorted(glob.glob("/sys/class/drm/card*/device")):
        p = Path(cand)
        if (p / "mem_info_gtt_used").exists():
            try:
                out["gtt_gib"] = round(int((p / "mem_info_gtt_used").read_text().strip()) / (1024 ** 3), 3)
                out["vram_gib"] = round(int((p / "mem_info_vram_used").read_text().strip()) / (1024 ** 3), 3)
            except Exception:
                pass
            break
    return out


def build_backend_cmd(
    backend: str,
    port: int,
    ctx_size: int,
    temp: float,
    reasoning_effort: str,
    abyss_bin: Path,
    llama_bin: Path,
    model_path: Path = DEFAULT_MODEL,
    draft_path: Path = DEFAULT_DRAFT,
) -> List[str]:
    if backend in ("abyss_q8_0", "abyss_f16", "abyss_turbo4"):
        kv_type = backend.replace("abyss_", "")
        return [
            str(abyss_bin),
            "--engine", "v2",
            "--model", str(model_path),
            "--draft-model", str(draft_path),
            "--kv-type", kv_type,
            "--ctx-size", str(ctx_size),
            "--cache-ram", "4096",
            "--checkpoint-every", "4096",
            "--tree-budget", "16",
            "--tree-temp", "1.75",
            "--temp", f"{temp}",
            "--top-p", "0.95" if temp > 0 else "1.0",
            "--reasoning-effort", reasoning_effort,
            "--alias", MODEL_ALIAS,
            "--n-predict", "8192",
            "--serve", f"127.0.0.1:{port}",
        ]
    if backend == "llama_q8_0":
        return [
            str(llama_bin),
            "--model", str(model_path),
            "--spec-draft-model", str(draft_path),
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", "7",
            "--spec-draft-n-min", "0",
            "--spec-draft-p-min", "0",
            "--spec-draft-backend-sampling",
            "--device", "ROCm0",
            "--spec-draft-device", "ROCm0",
            "--n-gpu-layers", "all",
            "--spec-draft-ngl", "all",
            "--split-mode", "none",
            "--ctx-size", str(ctx_size),
            "--parallel", "1",
            "--batch-size", "2048",
            "--ubatch-size", "512",
            "--threads", "16",
            "--threads-batch", "16",
            "--spec-draft-threads", "16",
            "--spec-draft-threads-batch", "16",
            "--flash-attn", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--spec-draft-type-k", "f16",
            "--spec-draft-type-v", "f16",
            "--fit", "off",
            "--load-mode", "none",
            "--cache-ram", "8192",
            "--ctx-checkpoints", "16",
            "--checkpoint-min-step", "4096",
            "--jinja",
            "--reasoning", "auto",
            "--reasoning-format", "deepseek",
            "--reasoning-preserve",
            "--reasoning-effort", reasoning_effort,
            "--reasoning-budget", "-1",
            "--temp", f"{temp}",
            "--top-p", "0.95" if temp > 0 else "1.0",
            "--alias", MODEL_ALIAS,
            "--n-predict", "8192",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--metrics", "--perf", "--no-webui", "--offline", "--log-colors", "off",
        ]
    if backend == "llama_q8_0_nodraft":
        return [
            str(llama_bin),
            "--model", str(model_path),
            "--device", "ROCm0",
            "--n-gpu-layers", "all",
            "--split-mode", "none",
            "--ctx-size", str(ctx_size),
            "--parallel", "1",
            "--batch-size", "2048",
            "--ubatch-size", "512",
            "--threads", "16",
            "--threads-batch", "16",
            "--flash-attn", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--fit", "off",
            "--load-mode", "none",
            "--cache-ram", "8192",
            "--ctx-checkpoints", "16",
            "--checkpoint-min-step", "4096",
            "--jinja",
            "--reasoning", "auto",
            "--reasoning-format", "deepseek",
            "--reasoning-preserve",
            "--reasoning-effort", reasoning_effort,
            "--reasoning-budget", "-1",
            "--temp", f"{temp}",
            "--top-p", "0.95" if temp > 0 else "1.0",
            "--alias", MODEL_ALIAS,
            "--n-predict", "8192",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--metrics", "--perf", "--no-webui", "--offline", "--log-colors", "off",
        ]
    raise ValueError(f"Unknown backend: {backend}")


def write_hermes_config(
    hermes_home: Path,
    workspace: Path,
    proxy_port: int,
    ctx_size: int,
    max_turns: int,
    run_budget: int,
    temp: float,
    reasoning_effort: str,
) -> Path:
    hermes_home.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": {
            "provider": "custom",
            "default": MODEL_ALIAS,
            "base_url": f"http://127.0.0.1:{proxy_port}/v1",
            "api_mode": "chat_completions",
            "context_length": ctx_size,
            "reasoning_echo": True,
            "extra_body": {
                "temperature": temp,
                "chat_template_kwargs": {
                    "preserve_reasoning": True,
                },
            },
        },
        "toolsets": ["terminal", "file"],
        "fallback_providers": [],
        "plugins": {
            "enabled": [],
            "disabled": ["kvpark", "mem0", "qwen-slot", "sloth-memory"],
        },
        "file_read_max_chars": 140000,
        "tool_output": {
            "max_bytes": 120000,
            "max_lines": 3000,
            "max_line_length": 2000,
        },
        "agent": {
            "max_turns": max_turns,
            "run_budget_seconds": run_budget,
            "api_max_retries": 0,
            "auto_recovery_cycles": 0,
            "tool_use_enforcement": True,
            "environment_probe": False,
            "max_tokens": 8192,
            "reasoning_effort": reasoning_effort,
            "local_stream_stale_timeout": 1800,
            "verbose": False,
        },
        "compression": {
            "enabled": False,
            "proactive_prune_tokens": 0,
        },
        "memory": {
            "memory_enabled": False,
        },
        "auxiliary": {
            "transient_retries": 0,
            "title_generation": {"enabled": False, "model_upgrade_enabled": False},
            "background_review": {"enabled": False},
        },
        "terminal": {
            "backend": "local",
            "cwd": str(workspace),
            "timeout": 120,
        },
        "tool_loop_guardrails": {
            "warnings_enabled": True,
            "hard_stop_enabled": False,
        },
    }
    cfg_path = hermes_home / "config.yaml"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (hermes_home / ".env").write_text("OPENAI_API_KEY=local-bench-only\n", encoding="utf-8")
    src_installs = Path.home() / ".hermes" / "installs"
    dst_installs = hermes_home / "installs"
    if src_installs.exists() and not dst_installs.exists():
        dst_installs.symlink_to(src_installs)
    return cfg_path


def wait_for_health(port: int, proc: subprocess.Popen[Any], timeout_s: float = 180.0) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Backend process exited early with rc={proc.returncode}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            if resp.status == 200:
                return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Backend on port {port} did not become healthy within {timeout_s}s")


def stop_backend(backend: str, port: int, proc: subprocess.Popen[Any]) -> int:
    if proc.poll() is None and backend.startswith("abyss_"):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
            conn.request("POST", "/_benchmark/stop", body=b"{}", headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
        except Exception:
            pass
        try:
            return proc.wait(timeout=20.0)
        except subprocess.TimeoutExpired:
            pass

    if proc.poll() is None:
        proc.terminate()
        try:
            return proc.wait(timeout=20.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            return proc.wait(timeout=10.0)
    return proc.returncode


def wait_gpu_cleanup(baseline_gtt: float, timeout_s: float = 20.0) -> Dict[str, float]:
    deadline = time.perf_counter() + timeout_s
    last = read_gpu_mem_gib()
    while time.perf_counter() < deadline:
        last = read_gpu_mem_gib()
        if last["gtt_gib"] <= baseline_gtt + 0.5:
            return last
        time.sleep(0.5)
    return last


def ensure_fixtures(fixtures_dir: Path) -> None:
    required = [
        fixtures_dir / "fixture_repo" / "service.py",
        fixtures_dir / "fixture_repo_smoke" / "service.py",
        fixtures_dir / "task_250k.txt",
        fixtures_dir / "task_smoke.txt",
        fixtures_dir / "ground_truth.json",
    ]
    if all(p.exists() for p in required):
        return
    print(f"[setup] Generating Helios benchmark fixtures into {fixtures_dir} ...", flush=True)
    generate_fixtures.generate_all(fixtures_dir)


def run_one_backend(
    backend: str,
    run_root: Path,
    mode: str,
    ctx_size: int,
    max_turns: int,
    run_budget: int,
    temp: float,
    reasoning_effort: str,
    abyss_bin: Path,
    llama_bin: Path,
    hermes_bin: Path,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    model_path: Path = DEFAULT_MODEL,
    draft_path: Path = DEFAULT_DRAFT,
    dry_run: bool = False,
) -> Dict[str, Any]:
    ensure_fixtures(fixtures_dir)
    bdir = run_root / backend
    workspace = bdir / "workspace"
    hermes_home = bdir / "hermes_home"
    proxy_dir = bdir / "proxy"
    bdir.mkdir(parents=True, exist_ok=True)
    proxy_dir.mkdir(parents=True, exist_ok=True)

    fixture_src = fixtures_dir / ("fixture_repo" if mode == "full" else "fixture_repo_smoke")
    task_file = fixtures_dir / ("task_250k.txt" if mode == "full" else "task_smoke.txt")
    shutil.copytree(fixture_src, workspace, ignore=shutil.ignore_patterns("__pycache__"))

    backend_port = find_free_port(18300)
    proxy_port = find_free_port(backend_port + 50)

    server_cmd = build_backend_cmd(
        backend,
        backend_port,
        ctx_size,
        temp,
        reasoning_effort,
        abyss_bin,
        llama_bin,
        model_path=model_path,
        draft_path=draft_path,
    )
    cfg_path = write_hermes_config(
        hermes_home, workspace, proxy_port, ctx_size, max_turns, run_budget, temp, reasoning_effort
    )
    hermes_cmd = [
        str(hermes_bin),
        "chat",
        "--provider", "custom",
        "--base-url", f"http://127.0.0.1:{proxy_port}/v1",
        "--api-key", "local-bench-only",
        "-m", MODEL_ALIAS,
        "-t", "terminal,file",
        "--reasoning", reasoning_effort,
        "--query-file", str(task_file),
        "--oneshot",
        "--format", "stream-json",
        "--yolo",
        "--in", str(workspace),
        "--max-turns", str(max_turns),
        "--ignore-rules",
    ]

    (bdir / "server_cmd.json").write_text(json.dumps(server_cmd, indent=2) + "\n")
    (bdir / "hermes_cmd.json").write_text(json.dumps(hermes_cmd, indent=2) + "\n")

    if dry_run:
        return {
            "backend": backend,
            "mode": mode,
            "dry_run": True,
            "workspace": str(workspace),
            "hermes_config": str(cfg_path),
            "server_cmd": server_cmd,
            "hermes_cmd": hermes_cmd,
            "backend_bin_exists": Path(server_cmd[0]).exists(),
            "hermes_bin_exists": hermes_bin.exists(),
        }

    baseline_gpu = read_gpu_mem_gib()
    server_log = (bdir / "server.log").open("wb")
    server_proc = subprocess.Popen(
        server_cmd,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        cwd=str(bdir),
    )

    proxy_state: Optional[openai_proxy.ProxyState] = None
    proxy_srv: Optional[openai_proxy.ThreadedProxyServer] = None
    proxy_thread: Optional[threading.Thread] = None
    load_s = 0.0
    hermes_rc = -1
    hermes_wall_s = 0.0
    error_msg: Optional[str] = None

    try:
        load_s = wait_for_health(backend_port, server_proc, timeout_s=240.0)
        proxy_state = openai_proxy.ProxyState(
            "127.0.0.1", backend_port, proxy_dir, server_proc.pid, timeout_s=1800.0
        )
        proxy_srv = openai_proxy.ThreadedProxyServer(("127.0.0.1", proxy_port), proxy_state)
        proxy_state.telemetry.start()
        proxy_thread = threading.Thread(target=proxy_srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
        proxy_thread.start()

        env = os.environ.copy()
        env["HERMES_HOME"] = str(hermes_home)
        env["HERMES_YOLO_MODE"] = "1"
        env["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
        env["OPENAI_API_KEY"] = "local-bench-only"
        env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{proxy_port}/v1"

        t_h0 = time.perf_counter()
        with (bdir / "hermes.stdout.jsonl").open("wb") as h_out, (bdir / "hermes.stderr.log").open("wb") as h_err:
            h_proc = subprocess.run(
                hermes_cmd,
                stdout=h_out,
                stderr=h_err,
                cwd=str(workspace),
                env=env,
                timeout=run_budget + 120,
            )
            hermes_rc = h_proc.returncode
        hermes_wall_s = time.perf_counter() - t_h0
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        if proxy_srv is not None:
            proxy_srv.shutdown()
            proxy_srv.server_close()
        if proxy_thread is not None:
            proxy_thread.join(timeout=5.0)
        if proxy_state is not None:
            proxy_state.telemetry.stop()
            proxy_state.write_summary()
        server_rc = stop_backend(backend, backend_port, server_proc)
        server_log.close()
        post_gpu = wait_gpu_cleanup(baseline_gpu["gtt_gib"], timeout_s=25.0)

    proxy_summary_path = proxy_dir / "proxy_summary.json"
    proxy_summary = (
        json.loads(proxy_summary_path.read_text()) if proxy_summary_path.exists() else {}
    )
    grade = grade_run.grade_workspace(
        workspace,
        proxy_summary_path,
        mode=mode,
        ground_truth_path=fixtures_dir / "ground_truth.json",
    )

    result = {
        "backend": backend,
        "mode": mode,
        "ctx_size": ctx_size,
        "temp": temp,
        "reasoning_effort": reasoning_effort,
        "load_s": round(load_s, 3),
        "hermes_rc": hermes_rc,
        "hermes_wall_s": round(hermes_wall_s, 3),
        "server_rc": server_rc,
        "error": error_msg,
        "baseline_gpu": baseline_gpu,
        "post_exit_gpu": post_gpu,
        "gpu_clean": post_gpu["gtt_gib"] <= baseline_gpu["gtt_gib"] + 0.5,
        "proxy_summary": proxy_summary,
        "grade": grade,
    }
    (bdir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def render_comparison_md(results: List[Dict[str, Any]], mode: str) -> str:
    lines = [
        f"# 4-Way Agentic Benchmark Comparison (`mode={mode}`)",
        "",
        "| Backend | Score | Tests (Pub/Hid) | Canaries (E/M/L) | Max Ctx (tok) | Turns | Cache Hit % | Prefill (tok/s) | Decode SSE / Bkd (tok/s) | Accept % | Valid TC | Peak RSS / GTT / VRAM (GiB) | Wall (s) | Clean |",
        "| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: | ---: | :---: |",
    ]
    for r in results:
        if r.get("dry_run"):
            lines.append(f"| `{r['backend']}` | DRY-RUN | - | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        g = r.get("grade", {})
        ps = r.get("proxy_summary", {})
        tel = ps.get("telemetry", {})
        pub = g.get("public_tests", {})
        hid = g.get("hidden_tests", {})
        rep = g.get("audit_report", {})
        cbb = rep.get("canaries_by_band", {"early": [0, 3], "middle": [0, 3], "late": [0, 3]})
        acc = ps.get("overall_acceptance_rate")
        acc_s = f"{acc * 100:.1f}%" if acc is not None else "n/a"
        lines.append(
            f"| `{r['backend']}` | **{g.get('total_score', 0):.1f}** | "
            f"{pub.get('passed', 0)}/12 / {hid.get('passed', 0)}/8 | "
            f"{cbb['early'][0]}/3 · {cbb['middle'][0]}/3 · {cbb['late'][0]}/3 | "
            f"{ps.get('max_prompt_tokens', 0):,} | {ps.get('turns', 0)} | "
            f"{ps.get('overall_cache_hit_pct', 0):.1f}% | {ps.get('weighted_prefill_tok_s', 0):.1f} | "
            f"{ps.get('mean_sse_decode_tok_s', 0):.2f} / {ps.get('weighted_backend_decode_tok_s', 0):.2f} | "
            f"{acc_s} | {ps.get('total_valid_tool_calls', 0)}/{ps.get('total_valid_tool_calls', 0) + ps.get('total_invalid_tool_calls', 0)} | "
            f"{tel.get('peak_rss_gib', 0):.2f} / {tel.get('peak_gtt_gib', 0):.2f} / {tel.get('peak_vram_gib', 0):.2f} | "
            f"{r.get('hermes_wall_s', 0):.1f} | {'OK' if r.get('gpu_clean') else 'WARN'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="4-way sequential 250K-context Hermes agentic benchmark")
    ap.add_argument("--mode", choices=["full", "smoke"], default="full")
    ap.add_argument("--smoke-1k", action="store_true", help="Alias for --mode smoke")
    ap.add_argument("--single", choices=ALL_BACKENDS, default=None, help="Run a single backend")
    ap.add_argument("--backends", type=str, default=None, help="Comma-separated list of backends")
    ap.add_argument("--ctx-size", type=int, default=None, help="Override ctx_size (default: 262144 full, 65536 smoke)")
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--run-budget", type=int, default=None)
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default 0.0 for deterministic parity)")
    ap.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high", "xhigh"], default="medium")
    ap.add_argument("--abyss-bin", type=Path, default=DEFAULT_ABYSS_BIN)
    ap.add_argument("--llama-bin", type=Path, default=DEFAULT_LLAMA_BIN)
    ap.add_argument("--hermes-bin", type=Path, default=DEFAULT_HERMES_BIN)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--draft-model", type=Path, default=DEFAULT_DRAFT)
    ap.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU-only dry run: stage configs & verify commands without launching GPU servers")
    args = ap.parse_args()

    mode = "smoke" if args.smoke_1k else args.mode
    ctx_size = args.ctx_size if args.ctx_size is not None else (262_144 if mode == "full" else 65_536)
    max_turns = args.max_turns if args.max_turns is not None else (32 if mode == "full" else 18)
    run_budget = args.run_budget if args.run_budget is not None else (3600 if mode == "full" else 600)

    if args.single:
        backends = [args.single]
    elif args.backends:
        backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    else:
        backends = ["abyss_q8_0", "abyss_f16", "abyss_turbo4", "llama_q8_0"]

    run_id = args.run_id or f"{mode}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_root = args.out_dir / run_id
    run_root.mkdir(parents=True, exist_ok=True)

    results = []
    for b in backends:
        print(f"\n=== [{run_id}] Running backend: {b} (mode={mode}, ctx={ctx_size}, temp={args.temp}, effort={args.reasoning_effort}) ===", flush=True)
        r = run_one_backend(
            backend=b,
            run_root=run_root,
            mode=mode,
            ctx_size=ctx_size,
            max_turns=max_turns,
            run_budget=run_budget,
            temp=args.temp,
            reasoning_effort=args.reasoning_effort,
            abyss_bin=args.abyss_bin,
            llama_bin=args.llama_bin,
            hermes_bin=args.hermes_bin,
            fixtures_dir=args.fixtures_dir,
            model_path=args.model,
            draft_path=args.draft_model,
            dry_run=args.dry_run,
        )
        results.append(r)
        if not args.dry_run:
            g = r["grade"]
            ps = r["proxy_summary"]
            print(
                f"  -> {b}: score={g['total_score']}/100 | tests={g['public_tests']['passed']}/12 pub, "
                f"{g['hidden_tests']['passed']}/8 hid | max_ctx={ps.get('max_prompt_tokens', 0):,} tok | "
                f"wall={r['hermes_wall_s']:.1f}s | gpu_clean={r['gpu_clean']}",
                flush=True,
            )

    md = render_comparison_md(results, mode)
    (run_root / "comparison.md").write_text(md, encoding="utf-8")
    (run_root / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\n" + md)
    print(f"Artifacts saved to: {run_root}")


if __name__ == "__main__":
    main()
