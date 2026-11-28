#!/usr/bin/env python3
"""250K-context Helios Hermes agentic compliance audit runner for Abyss Flash-Next (`qwen4exp`).

Wraps `scripts/benchmark_v2/agentic_250k/` (`generate_fixtures.py`, `openai_proxy.py`,
`grade_run.py`, and Hermes orchestration) for Qwen3.8-Flash-Next + DFlash2 across one or
more certified models (`abyss_native_q4`, `abyss_native_q5`, `abyss_mix_q4`, `abyss_mix_q5`,
`ud_q4_k_xl`, or custom `label=/path/to/shard1.gguf`), KV cache types (`turbo4`, `q8_0`,
`f16`), DFlash2 `auto`/`M=8`/serial modes, and an optional `llama.cpp` (`qwen4exp`) reference
arm — strictly sequentially with guaranteed server & GPU cleanup on exit or error.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
AGENTIC_V2_DIR = REPO_ROOT / "scripts" / "benchmark_v2" / "agentic_250k"
sys.path.insert(0, str(AGENTIC_V2_DIR))

import generate_fixtures  # type: ignore[import-not-found]
import grade_run  # type: ignore[import-not-found]
import openai_proxy  # type: ignore[import-not-found]
import run_4way_250k as v2_runner  # type: ignore[import-not-found]

DEFAULT_ABYSS_BIN = Path(os.environ.get("ABYSS_BIN", str(REPO_ROOT / "target" / "release" / "abyss")))
DEFAULT_MODELS_DIR = Path(os.environ.get("ABYSS_MODELS_DIR", "/srv/models"))
DEFAULT_LLAMA_BIN = Path(
    os.environ.get(
        "LLAMA_QWEN4_SERVER_BIN",
        os.environ.get("LLAMA_SERVER_BIN", shutil.which("llama-server") or "llama-server"),
    )
)
DEFAULT_DRAFT = Path(
    os.environ.get(
        "ABYSS_FLASH_NEXT_DRAFT",
        str(DEFAULT_MODELS_DIR / "qwen3.8-flash-next-dflash2-gguf" / "qwen3.8-flash-next-dflash2-q4_0.gguf"),
    )
)
DEFAULT_HERMES_BIN = Path(
    os.environ.get("HERMES_BIN", shutil.which("hermes") or str(Path.home() / ".local" / "bin" / "hermes"))
)
DEFAULT_RUNS_ROOT = Path(
    os.environ.get(
        "ABYSS_FLASH_NEXT_AGENTIC_DIR",
        str(Path(tempfile.gettempdir()) / "abyss-flash-next-agentic-250k"),
    )
)
MODEL_ALIAS = "qwen3.8-flash-next-dflash2"

KNOWN_MODEL_DIRS = {
    "ud_q4_k_xl": [
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next-ud-q4-k-xl",
        DEFAULT_MODELS_DIR / "qwen3.8-flash-next" / "UD-Q4_K_XL",
    ],
    "abyss_mix_q4": [DEFAULT_MODELS_DIR / "qwen3.8-flash-next-abyss-mix-q4"],
    "abyss_mix_q5": [DEFAULT_MODELS_DIR / "qwen3.8-flash-next-abyss-mix-q5"],
    "abyss_native_q4": [DEFAULT_MODELS_DIR / "qwen3.8-flash-next-abyss-native-q4"],
    "abyss_native_q5": [DEFAULT_MODELS_DIR / "qwen3.8-flash-next-abyss-native-q5"],
}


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


def resolve_model_list(raw_specs: list[str], allow_missing: bool) -> list[tuple[str, Path]]:
    resolved: list[tuple[str, Path]] = []
    for raw in raw_specs:
        if "=" in raw:
            label, path_s = raw.split("=", 1)
            p = Path(path_s.strip()).expanduser()
            found = resolve_gguf_shard1(p)
            if found is not None:
                resolved.append((label.strip(), found))
            elif allow_missing:
                resolved.append((label.strip(), p))
            else:
                raise FileNotFoundError(f"Model '{label.strip()}' not found at {p}")
            continue
        key = raw.strip()
        if key in KNOWN_MODEL_DIRS:
            found = None
            for cand in KNOWN_MODEL_DIRS[key]:
                found = resolve_gguf_shard1(cand)
                if found is not None:
                    break
            if found is not None:
                resolved.append((key, found))
            elif allow_missing:
                resolved.append((key, KNOWN_MODEL_DIRS[key][0]))
            else:
                raise FileNotFoundError(f"Model alias '{key}' not found in {KNOWN_MODEL_DIRS[key]}")
        else:
            p = Path(key).expanduser()
            found = resolve_gguf_shard1(p)
            label = p.stem if p.is_file() else p.name
            if found is not None:
                resolved.append((label, found))
            elif allow_missing:
                resolved.append((label, p))
            else:
                raise FileNotFoundError(f"Model path not found: {p}")
    return resolved


def build_flash_next_server_cmd(
    *,
    abyss_bin: Path,
    model_path: Path,
    draft_path: Path | None,
    kv_type: str,
    ctx_size: int,
    cache_ram_mib: int,
    checkpoint_every: int,
    draft_len: str,
    adaptive_draft: bool,
    ple_in_ram: bool,
    dn_state_f16: bool,
    temp: float,
    reasoning_effort: str,
    port: int,
) -> list[str]:
    cmd = [
        str(abyss_bin),
        "--engine", "flash-next",
        "--model", str(model_path),
        "--kv-type", kv_type,
        "--ctx-size", str(ctx_size),
        "--cache-ram", str(cache_ram_mib),
        "--checkpoint-every", str(checkpoint_every),
        "--temp", f"{temp}",
        "--top-p", "0.95" if temp > 0 else "1.0",
        "--reasoning-effort", reasoning_effort,
        "--alias", MODEL_ALIAS,
        "--n-predict", "8192",
        "--serve", f"127.0.0.1:{port}",
    ]
    if draft_path is not None:
        cmd.extend(["--draft-model", str(draft_path)])
        if adaptive_draft or draft_len.lower() in ("auto", "adaptive"):
            cmd.extend(["--draft-len", "auto", "--adaptive-draft"])
        else:
            cmd.extend(["--draft-len", str(int(draft_len))])
    else:
        cmd.extend(["--draft-model", "none"])
    if ple_in_ram:
        cmd.append("--ple-in-ram")
    if dn_state_f16:
        cmd.append("--dn-state-f16")
    return cmd


def build_llama_qwen4_server_cmd(
    *,
    llama_bin: Path,
    model_path: Path,
    kv_type: str,
    ctx_size: int,
    cache_ram_mib: int,
    checkpoint_every: int,
    temp: float,
    reasoning_effort: str,
    port: int,
) -> list[str]:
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
        "-ctk", kv_type,
        "-ctv", kv_type,
        "--fit", "off",
        "--cache-ram", str(cache_ram_mib),
        "--ctx-checkpoints", "16",
        "--checkpoint-min-step", str(checkpoint_every),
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


def write_hermes_config_for_flash_next(
    hermes_home: Path,
    workspace: Path,
    proxy_port: int,
    ctx_size: int,
    max_turns: int,
    run_budget: int,
    temp: float,
    reasoning_effort: str,
) -> Path:
    cfg_path = v2_runner.write_hermes_config(
        hermes_home, workspace, proxy_port, ctx_size, max_turns, run_budget, temp, reasoning_effort
    )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["model"]["default"] = MODEL_ALIAS
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def run_one_arm(
    *,
    label: str,
    engine_kind: str,
    kv_type: str,
    server_cmd: list[str],
    server_env_extra: dict[str, str],
    run_root: Path,
    mode: str,
    ctx_size: int,
    max_turns: int,
    run_budget: int,
    temp: float,
    reasoning_effort: str,
    hermes_bin: Path,
    fixtures_dir: Path,
    model_path: Path,
    draft_path: Path | None,
    backend_port: int,
    dry_run: bool,
) -> dict[str, Any]:
    v2_runner.ensure_fixtures(fixtures_dir)
    bdir = run_root / label
    workspace = bdir / "workspace"
    hermes_home = bdir / "hermes_home"
    proxy_dir = bdir / "proxy"
    bdir.mkdir(parents=True, exist_ok=True)
    proxy_dir.mkdir(parents=True, exist_ok=True)

    fixture_src = fixtures_dir / ("fixture_repo" if mode == "full" else "fixture_repo_smoke")
    task_file = fixtures_dir / ("task_250k.txt" if mode == "full" else "task_smoke.txt")
    shutil.copytree(fixture_src, workspace, ignore=shutil.ignore_patterns("__pycache__"))

    proxy_port = v2_runner.find_free_port(backend_port + 50)
    cfg_path = write_hermes_config_for_flash_next(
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

    (bdir / "server_cmd.json").write_text(json.dumps(server_cmd, indent=2) + "\n", encoding="utf-8")
    (bdir / "hermes_cmd.json").write_text(json.dumps(hermes_cmd, indent=2) + "\n", encoding="utf-8")

    if dry_run:
        return {
            "backend": label,
            "engine_kind": engine_kind,
            "mode": mode,
            "dry_run": True,
            "workspace": str(workspace),
            "hermes_config": str(cfg_path),
            "server_cmd": server_cmd,
            "hermes_cmd": hermes_cmd,
            "backend_bin_exists": Path(server_cmd[0]).exists(),
            "hermes_bin_exists": hermes_bin.exists(),
        }

    baseline_gpu = v2_runner.read_gpu_mem_gib()
    server_env = os.environ.copy()
    server_env.pop("ABYSS_FORCE_CPU", None)
    server_env.update(server_env_extra)

    server_log = (bdir / "server.log").open("wb")
    server_proc = subprocess.Popen(
        server_cmd,
        env=server_env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        cwd=str(bdir),
    )

    proxy_state: openai_proxy.ProxyState | None = None
    proxy_srv: openai_proxy.ThreadedProxyServer | None = None
    proxy_thread: threading.Thread | None = None
    load_s = 0.0
    hermes_rc = -1
    hermes_wall_s = 0.0
    error_msg: str | None = None

    try:
        load_s = v2_runner.wait_for_health(backend_port, server_proc, timeout_s=360.0)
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
        stop_key = "abyss_flash_next" if engine_kind == "abyss" else "llama_qwen4"
        server_rc = v2_runner.stop_backend(stop_key, backend_port, server_proc)
        server_log.close()
        post_gpu = v2_runner.wait_gpu_cleanup(baseline_gpu["gtt_gib"], timeout_s=30.0)

    proxy_summary_path = proxy_dir / "proxy_summary.json"
    proxy_summary = json.loads(proxy_summary_path.read_text(encoding="utf-8")) if proxy_summary_path.exists() else {}
    grade = grade_run.grade_workspace(
        workspace,
        proxy_summary_path,
        mode=mode,
        ground_truth_path=fixtures_dir / "ground_truth.json",
    )

    result = {
        "backend": label,
        "engine_kind": engine_kind,
        "kv_type": kv_type,
        "model": str(model_path),
        "draft_model": str(draft_path) if draft_path else None,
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


def main() -> int:
    ap = argparse.ArgumentParser(
        description="250K-context Helios Hermes agentic compliance audit runner for Abyss Flash-Next + optional llama.cpp reference"
    )
    ap.add_argument("--mode", choices=["full", "smoke"], default="full")
    ap.add_argument("--abyss-bin", type=Path, default=DEFAULT_ABYSS_BIN)
    ap.add_argument("--llama-bin", type=Path, default=DEFAULT_LLAMA_BIN)
    ap.add_argument("--hermes-bin", type=Path, default=DEFAULT_HERMES_BIN)
    ap.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model aliases (abyss_native_q4, abyss_native_q5, abyss_mix_q4, abyss_mix_q5, ud_q4_k_xl) or label=/path/to/shard1.gguf",
    )
    ap.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Single Flash-Next shard-1 GGUF or model directory (overridden by --models)",
    )
    ap.add_argument("--draft-model", type=str, default=str(DEFAULT_DRAFT), help="DFlash2 GGUF path (or 'none')")
    ap.add_argument("--no-draft", action="store_true", help="Disable DFlash2 speculative decoding")
    ap.add_argument("--kv-types", default="turbo4,q8_0,f16", help="Comma-separated KV cache types to run sequentially")
    ap.add_argument("--ctx-size", type=int, default=None, help="Override ctx_size (default: 262144 full, 65536 smoke)")
    ap.add_argument("--cache-ram", type=int, default=2048, help="Recurrent checkpoint RAM cap in MiB")
    ap.add_argument("--checkpoint-every", type=int, default=4096, help="Prefill checkpoint interval in tokens")
    ap.add_argument("--draft-len", type=str, default="auto", help="Draft length: 'auto' (adaptive M=4..8) or integer 1..8")
    ap.add_argument("--adaptive-draft", action="store_true", help="Enable confidence-adaptive drafting")
    ap.add_argument("--ple-in-ram", action="store_true")
    ap.add_argument("--dn-state-f16", action="store_true")
    ap.add_argument("--dflash-walk", choices=["bellman", "greedy"], default="bellman")
    ap.add_argument("--include-llama", action="store_true", help="Also run a sequential llama.cpp (qwen4exp) reference arm")
    ap.add_argument("--llama-model", type=str, default="abyss_mix_q4", help="Model alias or GGUF path for llama.cpp reference arm")
    ap.add_argument("--llama-kv", choices=["q8_0", "f16"], default="q8_0", help="KV cache type for llama.cpp reference arm")
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--run-budget", type=int, default=None)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high", "xhigh"], default="medium")
    ap.add_argument("--fixtures-dir", type=Path, default=generate_fixtures.DEFAULT_OUT_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU-only dry run: stage fixtures & configs without launching GPU")
    args = ap.parse_args()

    if args.models:
        raw_models = [m.strip() for m in args.models.split(",") if m.strip()]
    elif args.model is not None:
        raw_models = [str(args.model)]
    else:
        default_m = os.environ.get("ABYSS_FLASH_NEXT_MODEL", "abyss_native_q4")
        raw_models = [default_m]

    model_specs = resolve_model_list(raw_models, allow_missing=args.dry_run)
    draft_path: Path | None = None
    if not args.no_draft and args.draft_model.lower() != "none":
        draft_path = Path(args.draft_model).expanduser()

    ctx_size = args.ctx_size if args.ctx_size is not None else (262_144 if args.mode == "full" else 65_536)
    max_turns = args.max_turns if args.max_turns is not None else (32 if args.mode == "full" else 18)
    run_budget = args.run_budget if args.run_budget is not None else (3600 if args.mode == "full" else 600)
    kv_types = [k.strip() for k in args.kv_types.split(",") if k.strip()]

    run_id = args.run_id or f"flash-next-{args.mode}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_root = args.out_dir / run_id
    run_root.mkdir(parents=True, exist_ok=True)

    arms: list[tuple[str, str, str, list[str], dict[str, str], Path, Path | None, int]] = []
    port_cursor = 18400
    is_auto = args.adaptive_draft or args.draft_len.lower() in ("auto", "adaptive")
    draft_tag = "nodraft" if draft_path is None else ("auto" if is_auto else f"m{args.draft_len}")

    for model_label, model_path in model_specs:
        for kv in kv_types:
            port = v2_runner.find_free_port(port_cursor)
            port_cursor = port + 100
            label = f"{model_label}_{kv}_{draft_tag}"
            cmd = build_flash_next_server_cmd(
                abyss_bin=args.abyss_bin,
                model_path=model_path,
                draft_path=draft_path,
                kv_type=kv,
                ctx_size=ctx_size,
                cache_ram_mib=args.cache_ram,
                checkpoint_every=args.checkpoint_every,
                draft_len=args.draft_len,
                adaptive_draft=args.adaptive_draft,
                ple_in_ram=args.ple_in_ram,
                dn_state_f16=args.dn_state_f16,
                temp=args.temp,
                reasoning_effort=args.reasoning_effort,
                port=port,
            )
            arms.append((label, "abyss", kv, cmd, {"ABYSS_DFLASH_WALK": args.dflash_walk}, model_path, draft_path, port))

    if args.include_llama:
        llama_specs = resolve_model_list([args.llama_model], allow_missing=args.dry_run)
        lm_label, lm_path = llama_specs[0]
        port = v2_runner.find_free_port(port_cursor)
        cmd = build_llama_qwen4_server_cmd(
            llama_bin=args.llama_bin,
            model_path=lm_path,
            kv_type=args.llama_kv,
            ctx_size=ctx_size,
            cache_ram_mib=max(4096, args.cache_ram),
            checkpoint_every=args.checkpoint_every,
            temp=args.temp,
            reasoning_effort=args.reasoning_effort,
            port=port,
        )
        arms.append((f"llama_{lm_label}_{args.llama_kv}", "llama", args.llama_kv, cmd, {}, lm_path, None, port))

    results: list[dict[str, Any]] = []
    for label, kind, kv, cmd, env_extra, m_path, d_path, bport in arms:
        print(
            f"\n=== [{run_id}] Running {label} (engine={kind}, mode={args.mode}, ctx={ctx_size}, "
            f"kv={kv}, temp={args.temp}, effort={args.reasoning_effort}) ===",
            flush=True,
        )
        res = run_one_arm(
            label=label,
            engine_kind=kind,
            kv_type=kv,
            server_cmd=cmd,
            server_env_extra=env_extra,
            run_root=run_root,
            mode=args.mode,
            ctx_size=ctx_size,
            max_turns=max_turns,
            run_budget=run_budget,
            temp=args.temp,
            reasoning_effort=args.reasoning_effort,
            hermes_bin=args.hermes_bin,
            fixtures_dir=args.fixtures_dir,
            model_path=m_path,
            draft_path=d_path,
            backend_port=bport,
            dry_run=args.dry_run,
        )
        results.append(res)
        if not args.dry_run:
            g = res["grade"]
            ps = res["proxy_summary"]
            print(
                f"  -> {label}: score={g['total_score']}/100 | tests={g['public_tests']['passed']}/12 pub, "
                f"{g['hidden_tests']['passed']}/8 hid | max_ctx={ps.get('max_prompt_tokens', 0):,} tok | "
                f"wall={res['hermes_wall_s']:.1f}s | gpu_clean={res['gpu_clean']}",
                flush=True,
            )

    md = v2_runner.render_comparison_md(results, args.mode)
    (run_root / "comparison.md").write_text(md, encoding="utf-8")
    (run_root / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\n" + md)
    print(f"Artifacts saved to: {run_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
