#!/usr/bin/env python3
"""250K-context Helios Hermes agentic compliance audit runner for Abyss Inkling-2-Mini (`inkling2_loop`).

Wraps `scripts/benchmark_v2/agentic_250k/` (`generate_fixtures.py`, `openai_proxy.py`,
`grade_run.py`, and Hermes orchestration) for `thinkingmachines/Inkling-2-Mini` + `DFlash2`
across certified models (`native_q5_hq`, `native_q5`, `native_q8`, `ud_q4_k_xl`, or custom
`label=/path/to/model.gguf`), KV cache types (`q8_0`, `f16`, `turbo4`), and `DFlash2`
adaptive/fixed/serial modes — strictly sequentially with guaranteed server & GPU cleanup
on exit or error.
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
DEFAULT_INKLING_DIR = Path(
    os.environ.get("ABYSS_INKLING_MODELS_DIR", str(DEFAULT_MODELS_DIR / "inkling-2-mini" / "gguf"))
)
DEFAULT_MODEL = Path(
    os.environ.get(
        "ABYSS_INKLING_MODEL",
        str(DEFAULT_INKLING_DIR / "Inkling-2-Mini-Native-Q5-HQ.gguf"),
    )
)
DEFAULT_DRAFT = Path(
    os.environ.get(
        "ABYSS_INKLING_DRAFT",
        str(DEFAULT_INKLING_DIR / "Inkling-2-Mini-DFlash2-Q5.gguf"),
    )
)
DEFAULT_HERMES_BIN = Path(
    os.environ.get("HERMES_BIN", shutil.which("hermes") or str(Path.home() / ".local" / "bin" / "hermes"))
)
DEFAULT_RUNS_ROOT = Path(
    os.environ.get(
        "ABYSS_INKLING_AGENTIC_DIR",
        str(Path(tempfile.gettempdir()) / "abyss-inkling-agentic-250k"),
    )
)
DEFAULT_PREFILL_CHUNK = int(os.environ.get("ABYSS_INKLING_PREFILL_CHUNK", "2048"))
MODEL_ALIAS = "inkling-2-mini"

KNOWN_MODELS: dict[str, list[Path]] = {
    "native_q5_hq": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-Native-Q5-HQ.gguf"],
    "native_q5": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-Native-Q5.gguf"],
    "native_q8": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-Native-Q8.gguf"],
    "ud_q4_k_xl": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-UD-Q4_K_XL.gguf"],
}

KNOWN_DRAFTERS: dict[str, list[Path]] = {
    "q4": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-DFlash2-Q4.gguf"],
    "q5": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-DFlash2-Q5.gguf"],
    "q8_0": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-DFlash2-Q8_0.gguf"],
    "q8": [DEFAULT_INKLING_DIR / "Inkling-2-Mini-DFlash2-Q8_0.gguf"],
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
        key_low = key.lower()
        if key_low in KNOWN_MODELS:
            found = None
            for cand in KNOWN_MODELS[key_low]:
                found = resolve_gguf_shard1(cand)
                if found is not None:
                    break
            if found is not None:
                resolved.append((key_low, found))
            elif allow_missing:
                resolved.append((key_low, KNOWN_MODELS[key_low][0]))
            else:
                raise FileNotFoundError(f"Model alias '{key}' not found in {KNOWN_MODELS[key_low]}")
        else:
            p = Path(key).expanduser()
            found = resolve_gguf_shard1(p)
            label = p.stem if p.is_file() or p.suffix == ".gguf" else p.name
            if found is not None:
                resolved.append((label, found))
            elif allow_missing:
                resolved.append((label, p))
            else:
                raise FileNotFoundError(f"Model path not found: {p}")
    return resolved


def resolve_draft_model(raw: str, no_draft: bool, allow_missing: bool) -> Path | None:
    key = raw.strip()
    if no_draft or not key or key.lower() == "none":
        return None
    key_low = key.lower()
    if key_low in KNOWN_DRAFTERS:
        for cand in KNOWN_DRAFTERS[key_low]:
            if cand.exists():
                return cand
        if allow_missing:
            return KNOWN_DRAFTERS[key_low][0]
        raise FileNotFoundError(f"Draft alias '{key}' not found in {KNOWN_DRAFTERS[key_low]}")
    p = Path(key).expanduser()
    if p.exists() or allow_missing:
        return p
    raise FileNotFoundError(f"Draft model not found: {p}")


def build_inkling_server_cmd(
    *,
    abyss_bin: Path,
    engine: str,
    model_path: Path,
    draft_path: Path | None,
    kv_type: str,
    ctx_size: int,
    cache_ram_mib: int,
    checkpoint_every: int,
    draft_len: str,
    adaptive_draft: bool,
    temp: float,
    reasoning_effort: str,
    n_predict: int,
    port: int,
) -> list[str]:
    cmd = [
        str(abyss_bin),
        "--engine", engine,
        "--model", str(model_path),
        "--kv-type", kv_type,
        "--ctx-size", str(ctx_size),
        "--cache-ram", str(cache_ram_mib),
        "--checkpoint-every", str(checkpoint_every),
        "--temp", f"{temp}",
        "--top-p", "0.95" if temp > 0 else "1.0",
        "--reasoning-effort", reasoning_effort,
        "--alias", MODEL_ALIAS,
        "--n-predict", str(n_predict),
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
    return cmd


def write_hermes_config_for_inkling(
    hermes_home: Path,
    workspace: Path,
    proxy_port: int,
    ctx_size: int,
    max_turns: int,
    run_budget: int,
    temp: float,
    reasoning_effort: str,
    max_tokens: int,
) -> Path:
    cfg_path = v2_runner.write_hermes_config(
        hermes_home, workspace, proxy_port, ctx_size, max_turns, run_budget, temp, reasoning_effort
    )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["model"]["default"] = MODEL_ALIAS
    cfg["agent"]["max_tokens"] = max_tokens
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def summarize_speculative_stats(proxy_summary: dict[str, Any]) -> dict[str, Any]:
    turns = proxy_summary.get("turns_detail") or []
    total_steps = 0
    total_draft_n = 0
    total_draft_acc = 0
    total_decode_toks = 0
    for t in turns:
        steps = t.get("steps")
        if isinstance(steps, int) and steps > 0:
            total_steps += steps
            total_draft_n += int(t.get("draft_n") or 0)
            total_draft_acc += int(t.get("draft_n_accepted") or 0)
            comp = int(t.get("completion_tokens") or 0)
            if comp > 1:
                total_decode_toks += comp - 1
    acc_rate = round(total_draft_acc / total_draft_n, 4) if total_draft_n > 0 else None
    tok_per_step = round((total_draft_acc + total_steps) / total_steps, 3) if total_steps > 0 else None
    decode_tok_per_step = round(total_decode_toks / total_steps, 3) if total_steps > 0 else None
    return {
        "total_steps": total_steps,
        "total_draft_n": total_draft_n,
        "total_draft_n_accepted": total_draft_acc,
        "acceptance_rate": acc_rate,
        "tok_per_step": tok_per_step,
        "decode_tok_per_step": decode_tok_per_step,
    }


def run_one_arm(
    *,
    label: str,
    engine: str,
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
    n_predict: int,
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
    if workspace.exists():
        shutil.rmtree(workspace)
    shutil.copytree(fixture_src, workspace, ignore=shutil.ignore_patterns("__pycache__"))

    proxy_port = v2_runner.find_free_port(backend_port + 50)
    cfg_path = write_hermes_config_for_inkling(
        hermes_home,
        workspace,
        proxy_port,
        ctx_size,
        max_turns,
        run_budget,
        temp,
        reasoning_effort,
        n_predict,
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
    (bdir / "server_env.json").write_text(json.dumps(server_env_extra, indent=2) + "\n", encoding="utf-8")
    (bdir / "hermes_cmd.json").write_text(json.dumps(hermes_cmd, indent=2) + "\n", encoding="utf-8")

    if dry_run:
        return {
            "backend": label,
            "engine": engine,
            "kv_type": kv_type,
            "model": str(model_path),
            "draft_model": str(draft_path) if draft_path else None,
            "mode": mode,
            "ctx_size": ctx_size,
            "dry_run": True,
            "workspace": str(workspace),
            "hermes_config": str(cfg_path),
            "server_cmd": server_cmd,
            "server_env": server_env_extra,
            "hermes_cmd": hermes_cmd,
            "backend_bin_exists": Path(server_cmd[0]).exists(),
            "model_exists": model_path.exists(),
            "draft_exists": draft_path.exists() if draft_path else True,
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
        server_rc = v2_runner.stop_backend("abyss_inkling", backend_port, server_proc)
        server_log.close()
        post_gpu = v2_runner.wait_gpu_cleanup(baseline_gpu["gtt_gib"], timeout_s=30.0)

    proxy_summary_path = proxy_dir / "proxy_summary.json"
    proxy_summary = json.loads(proxy_summary_path.read_text(encoding="utf-8")) if proxy_summary_path.exists() else {}
    spec_stats = summarize_speculative_stats(proxy_summary)
    grade = grade_run.grade_workspace(
        workspace,
        proxy_summary_path,
        mode=mode,
        ground_truth_path=fixtures_dir / "ground_truth.json",
    )

    result = {
        "backend": label,
        "engine": engine,
        "kv_type": kv_type,
        "model": str(model_path),
        "draft_model": str(draft_path) if draft_path else None,
        "mode": mode,
        "ctx_size": ctx_size,
        "temp": temp,
        "reasoning_effort": reasoning_effort,
        "server_env": server_env_extra,
        "load_s": round(load_s, 3),
        "hermes_rc": hermes_rc,
        "hermes_wall_s": round(hermes_wall_s, 3),
        "server_rc": server_rc,
        "error": error_msg,
        "baseline_gpu": baseline_gpu,
        "post_exit_gpu": post_gpu,
        "gpu_clean": post_gpu["gtt_gib"] <= baseline_gpu["gtt_gib"] + 0.5,
        "speculative": spec_stats,
        "proxy_summary": proxy_summary,
        "grade": grade,
    }
    (bdir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(
        description="250K-context Helios Hermes agentic compliance audit runner for Abyss Inkling-2-Mini"
    )
    ap.add_argument("--mode", choices=["full", "smoke"], default="full")
    ap.add_argument("--engine", choices=["auto", "inkling"], default="auto")
    ap.add_argument("--abyss-bin", type=Path, default=DEFAULT_ABYSS_BIN)
    ap.add_argument("--hermes-bin", type=Path, default=DEFAULT_HERMES_BIN)
    ap.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model aliases (native_q5_hq, native_q5, native_q8, ud_q4_k_xl) or label=/path/to/model.gguf",
    )
    ap.add_argument(
        "--model",
        type=str,
        default=None,
        help="Single Inkling-2-Mini GGUF path or alias (overridden by --models)",
    )
    ap.add_argument(
        "--draft-model",
        type=str,
        default=str(DEFAULT_DRAFT),
        help="DFlash2 GGUF path, alias (q4, q5, q8_0), or 'none'",
    )
    ap.add_argument("--no-draft", action="store_true", help="Disable DFlash2 speculative decoding")
    ap.add_argument(
        "--kv-type",
        type=str,
        default=None,
        help="Single KV cache type (q8_0, f16, turbo4); overrides --kv-types",
    )
    ap.add_argument(
        "--kv-types",
        type=str,
        default="q8_0",
        help="Comma-separated KV cache types to run sequentially (default: q8_0)",
    )
    ap.add_argument("--ctx-size", type=int, default=None, help="Override ctx_size (default: 262144 full, 65536 smoke)")
    ap.add_argument("--cache-ram", type=int, default=4096, help="Host-RAM recurrent checkpoint cap in MiB (default: 4096)")
    ap.add_argument("--checkpoint-every", type=int, default=16384, help="Prefill checkpoint interval in tokens (default: 16384)")
    ap.add_argument("--prefill-chunk", type=int, default=DEFAULT_PREFILL_CHUNK, help="ABYSS_INKLING_PREFILL_CHUNK value (default: 2048)")
    ap.add_argument("--draft-len", type=str, default="auto", help="Draft length: 'auto' (adaptive M<=8) or integer 1..8")
    ap.add_argument("--adaptive-draft", action="store_true", help="Enable confidence-adaptive drafting (implied by --draft-len auto)")
    ap.add_argument("--dflash-walk", choices=["bellman", "greedy"], default="bellman")
    ap.add_argument("--zero-copy", action="store_true", help="Set ABYSS_INKLING_ZERO_COPY=1 (mmap+hipHostRegister instead of hipMalloc)")
    ap.add_argument("--no-hip-graph", action="store_true", help="Set ABYSS_INKLING_HIP_GRAPH=0")
    ap.add_argument("--n-predict", type=int, default=8192, help="Per-turn max completion tokens (default: 8192)")
    ap.add_argument("--max-turns", type=int, default=None, help="Max Hermes turns (default: 32 full, 18 smoke)")
    ap.add_argument("--run-budget", type=int, default=None, help="Hermes run budget in seconds (default: 3600 full, 600 smoke)")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument(
        "--reasoning-effort",
        choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"],
        default="medium",
    )
    ap.add_argument("--fixtures-dir", type=Path, default=generate_fixtures.DEFAULT_OUT_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU-only dry run: stage fixtures & configs without launching GPU")
    args = ap.parse_args()

    if args.models:
        raw_models = [m.strip() for m in args.models.split(",") if m.strip()]
    elif args.model is not None:
        raw_models = [args.model.strip()]
    else:
        raw_models = [f"native_q5_hq={DEFAULT_MODEL}"] if DEFAULT_MODEL.name == "Inkling-2-Mini-Native-Q5-HQ.gguf" else [str(DEFAULT_MODEL)]

    model_specs = resolve_model_list(raw_models, allow_missing=args.dry_run)
    draft_path = resolve_draft_model(args.draft_model, args.no_draft, allow_missing=args.dry_run)

    ctx_size = args.ctx_size if args.ctx_size is not None else (262_144 if args.mode == "full" else 65_536)
    max_turns = args.max_turns if args.max_turns is not None else (32 if args.mode == "full" else 18)
    run_budget = args.run_budget if args.run_budget is not None else (3600 if args.mode == "full" else 600)
    if args.kv_type is not None:
        kv_types = [args.kv_type.strip()]
    else:
        kv_types = [k.strip() for k in args.kv_types.split(",") if k.strip()]

    run_id = args.run_id or f"inkling-{args.mode}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_root = args.out_dir / run_id
    run_root.mkdir(parents=True, exist_ok=True)

    arms: list[tuple[str, str, list[str], dict[str, str], Path, Path | None, int]] = []
    port_cursor = 18500
    is_auto = args.adaptive_draft or args.draft_len.lower() in ("auto", "adaptive")
    draft_tag = "nodraft" if draft_path is None else ("auto" if is_auto else f"m{args.draft_len}")

    env_extra: dict[str, str] = {
        "ABYSS_INKLING_PREFILL_CHUNK": str(args.prefill_chunk),
        "ABYSS_DFLASH_WALK": args.dflash_walk,
    }
    if args.zero_copy:
        env_extra["ABYSS_INKLING_ZERO_COPY"] = "1"
    if args.no_hip_graph:
        env_extra["ABYSS_INKLING_HIP_GRAPH"] = "0"

    for model_label, model_path in model_specs:
        for kv in kv_types:
            port = v2_runner.find_free_port(port_cursor)
            port_cursor = port + 100
            label = f"{model_label}_{kv}_{draft_tag}"
            cmd = build_inkling_server_cmd(
                abyss_bin=args.abyss_bin,
                engine=args.engine,
                model_path=model_path,
                draft_path=draft_path,
                kv_type=kv,
                ctx_size=ctx_size,
                cache_ram_mib=args.cache_ram,
                checkpoint_every=args.checkpoint_every,
                draft_len=args.draft_len,
                adaptive_draft=args.adaptive_draft,
                temp=args.temp,
                reasoning_effort=args.reasoning_effort,
                n_predict=args.n_predict,
                port=port,
            )
            arms.append((label, kv, cmd, dict(env_extra), model_path, draft_path, port))

    results: list[dict[str, Any]] = []
    for label, kv, cmd, arm_env, m_path, d_path, bport in arms:
        print(
            f"\n=== [{run_id}] Running {label} (engine={args.engine}, mode={args.mode}, ctx={ctx_size}, "
            f"kv={kv}, temp={args.temp}, effort={args.reasoning_effort}, prefill_chunk={args.prefill_chunk}) ===",
            flush=True,
        )
        res = run_one_arm(
            label=label,
            engine=args.engine,
            kv_type=kv,
            server_cmd=cmd,
            server_env_extra=arm_env,
            run_root=run_root,
            mode=args.mode,
            ctx_size=ctx_size,
            max_turns=max_turns,
            run_budget=run_budget,
            temp=args.temp,
            reasoning_effort=args.reasoning_effort,
            n_predict=args.n_predict,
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
            sp = res["speculative"]
            tps_s = f"{sp['tok_per_step']:.2f} tok/step" if sp.get("tok_per_step") is not None else "n/a"
            print(
                f"  -> {label}: score={g['total_score']}/100 | tests={g['public_tests']['passed']}/12 pub, "
                f"{g['hidden_tests']['passed']}/8 hid | canaries={g['audit_report']['canaries_passed']}/9 | "
                f"max_ctx={ps.get('max_prompt_tokens', 0):,} tok | turns={ps.get('turns', 0)} | "
                f"cache={ps.get('overall_cache_hit_pct', 0):.1f}% | dflash={tps_s} | "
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
