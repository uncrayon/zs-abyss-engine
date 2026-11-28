#!/usr/bin/env python3
"""Live OpenAI `/v1/chat/completions` agentic certification & multi-engine smoke suite for Abyss Inkling-2-Mini.

Zero-dependency (Python 3 stdlib) certification harness verifying:
  1. Multi-turn Inkling-2-Mini OpenAI tool calling (`<|content_thinking|>`,
     `<|content_text|>`, `<|content_invoke_tool_json|>` -> OpenAI `reasoning_content`,
     `content`, `tool_calls`, `finish_reason="tool_calls"` -> `role="tool"` -> final answer).
  2. Exact greedy streaming (`stream=True`) == non-streaming (`stream=False`) parity
     across `reasoning_content`, `content`, `tool_calls`, and `finish_reason`, plus
     zero raw `<|message_*|>` / `<|content_*|>` / `<|end_message|>` tag leakage.
  3. Strict JSON Schema validation of emitted tool call arguments and `reasoning_effort`
     controls (`none`, `low`, invalid -> HTTP 400).
  4. Multi-engine `--engine auto` non-regression smoke across `Inkling-2-Mini`,
     `Qwen3.8-27B`, and `Qwen3.8-Flash-Next` with guaranteed server & GPU cleanup.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import glob
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINARY = Path(os.environ.get("ABYSS_BIN", str(REPO_ROOT / "target" / "release" / "abyss")))
DEFAULT_MODELS_DIR = Path(os.environ.get("ABYSS_MODELS_DIR", "/srv/models"))
DEFAULT_INKLING_MODEL = Path(
    os.environ.get(
        "ABYSS_INKLING_MODEL",
        str(DEFAULT_MODELS_DIR / "inkling-2-mini" / "gguf" / "Inkling-2-Mini-Native-Q5.gguf"),
    )
)
DEFAULT_INKLING_DRAFT = os.environ.get(
    "ABYSS_INKLING_DRAFT",
    str(DEFAULT_MODELS_DIR / "inkling-2-mini" / "gguf" / "Inkling-2-Mini-DFlash2-Q5.gguf"),
)
DEFAULT_QWEN38_27B_MODEL = Path(
    os.environ.get("ABYSS_QWEN38_27B_MODEL", str(DEFAULT_MODELS_DIR / "qwen3.8-27b-q8"))
)
DEFAULT_FLASH_NEXT_MODEL = Path(
    os.environ.get("ABYSS_FLASH_NEXT_MODEL", str(DEFAULT_MODELS_DIR / "qwen3.8-flash-next-abyss-native-q4"))
)

LEAK_PATTERNS = (
    "<|message_system|>",
    "<|message_user|>",
    "<|message_model|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|content_tool_error|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|im_start|>",
    "<|im_end|>",
)

CERT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_record",
            "description": "Retrieve a cluster audit record by its exact record_id string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "record_id": {
                        "type": "string",
                        "description": "Exact record identifier such as REC-4096.",
                    }
                },
                "required": ["record_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_checksum",
            "description": "Compute the weighted sum and parity checksum of a list of integers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "values": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Non-empty list of integers.",
                    }
                },
                "required": ["values"],
            },
        },
    },
]

TOOL_FIXTURE_DB: dict[str, dict[str, Any]] = {
    "REC-4096": {
        "record_id": "REC-4096",
        "node": "rack-04-blade-11",
        "token": "BERYL-8421-SIGMA",
        "metrics": [17, 29, 43],
    }
}


def find_drm_gpu_dir() -> Path | None:
    for cand in sorted(glob.glob("/sys/class/drm/card*/device")):
        p = Path(cand)
        if (p / "mem_info_gtt_used").exists():
            return p
    return None


def read_gtt_gib(gpu_dir: Path | None) -> float:
    if gpu_dir is None:
        return 0.0
    try:
        return round(int((gpu_dir / "mem_info_gtt_used").read_text().strip()) / (1024 ** 3), 3)
    except OSError:
        return 0.0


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


def check_leaked_tags(text: str) -> list[str]:
    return [tok for tok in LEAK_PATTERNS if tok in text]


def execute_local_tool(name: str, args_obj: dict[str, Any]) -> tuple[bool, str, str | None]:
    """Validate tool arguments against CERT_TOOLS schema and return JSON tool response."""
    if name == "lookup_record":
        rid = args_obj.get("record_id")
        if not isinstance(rid, str) or not rid.strip():
            return False, json.dumps({"error": "record_id must be a non-empty string"}), "invalid record_id"
        rec = TOOL_FIXTURE_DB.get(rid.strip(), {"record_id": rid, "status": "NOT_FOUND"})
        return True, json.dumps(rec, separators=(",", ":")), None
    if name == "compute_checksum":
        vals = args_obj.get("values")
        if not isinstance(vals, list) or not vals or not all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
            return False, json.dumps({"error": "values must be a non-empty integer array"}), "invalid values"
        weighted = sum((idx + 1) * v for idx, v in enumerate(vals))
        return True, json.dumps({"sum": sum(vals), "weighted_checksum": weighted}, separators=(",", ":")), None
    return False, json.dumps({"error": f"unknown tool {name}"}), f"unknown tool {name}"


def http_get_json(port: int, path: str, timeout: float = 10.0) -> tuple[int, dict[str, Any]]:
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as conn:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            data = {"raw": body}
        return resp.status, data


def chat_completion_nonstream(port: int, payload: dict[str, Any], timeout: float = 300.0) -> tuple[int, dict[str, Any]]:
    req = dict(payload)
    req["stream"] = False
    wire = json.dumps(req, separators=(",", ":")).encode("utf-8")
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as conn:
        conn.request("POST", "/v1/chat/completions", wire, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            data = {"raw": body}
        return resp.status, data


def chat_completion_stream(port: int, payload: dict[str, Any], timeout: float = 300.0) -> tuple[int, dict[str, Any]]:
    req = dict(payload)
    req["stream"] = True
    req["stream_options"] = {"include_usage": True}
    wire = json.dumps(req, separators=(",", ":")).encode("utf-8")

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_acc: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    saw_done = False

    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as conn:
        conn.request(
            "POST",
            "/v1/chat/completions",
            wire,
            {"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, {"raw": body}

        for raw_line in resp:
            stripped = raw_line.strip()
            if stripped == b"data: [DONE]":
                saw_done = True
                break
            if not raw_line.startswith(b"data: "):
                continue
            ev = json.loads(raw_line[6:])
            if isinstance(ev.get("usage"), dict) and ev["usage"]:
                usage = ev["usage"]
            if isinstance(ev.get("timings"), dict) and ev["timings"]:
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = str(ch0["finish_reason"])
            delta = ch0.get("delta") or {}
            if isinstance(delta.get("content"), str) and delta["content"]:
                content_parts.append(delta["content"])
            if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                reasoning_parts.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", len(tc_acc)))
                entry = tc_acc.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    entry["id"] = str(tc["id"])
                if tc.get("type"):
                    entry["type"] = str(tc["type"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    entry["function"]["arguments"] += str(fn["arguments"])

    tool_calls = [tc_acc[i] for i in sorted(tc_acc)]
    return 200, {
        "saw_done": saw_done,
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "usage": usage,
        "timings": timings,
    }


def extract_nonstream_normalized(data: dict[str, Any]) -> dict[str, Any]:
    ch0 = (data.get("choices") or [{}])[0]
    msg = ch0.get("message") or {}
    return {
        "finish_reason": ch0.get("finish_reason"),
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
    }


def normalize_tool_calls(tool_calls: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse and canonicalize tool_calls for strict JSON validation & stream==nonstream comparison."""
    norm: list[dict[str, Any]] = []
    errors: list[str] = []
    for idx, tc in enumerate(tool_calls):
        fn = tc.get("function") or {}
        name = fn.get("name")
        raw_args = fn.get("arguments", "")
        if not isinstance(name, str) or not name:
            errors.append(f"tool_calls[{idx}] missing function.name")
            continue
        if isinstance(raw_args, dict):
            parsed = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                errors.append(f"tool_calls[{idx}] ({name}) invalid JSON arguments: {exc}: {raw_args!r}")
                parsed = None
        else:
            errors.append(f"tool_calls[{idx}] ({name}) unexpected arguments type: {type(raw_args).__name__}")
            parsed = None
        if parsed is not None and not isinstance(parsed, dict):
            errors.append(f"tool_calls[{idx}] ({name}) arguments must decode to JSON object, got {type(parsed).__name__}")
        norm.append({"name": name, "arguments": parsed})
    return norm, errors


def start_server(
    cmd: list[str],
    port: int,
    log_path: Path,
    env: dict[str, str],
    timeout_s: float = 240.0,
) -> tuple[subprocess.Popen[Any], float, Any]:
    log_fh = log_path.open("wb")
    proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            st, data = http_get_json(port, "/health", timeout=2.0)
            if st == 200 and data.get("status") == "ok":
                return proc, round(time.monotonic() - t0, 3), log_fh
        except Exception:
            pass
        time.sleep(0.3)
    log_fh.close()
    tail = log_path.read_text(errors="replace")[-1500:]
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=10.0)
    raise RuntimeError(f"Server failed health check within {timeout_s}s: {tail}")


def stop_server(port: int, proc: subprocess.Popen[Any], log_fh: Any) -> int:
    rc = 0
    try:
        if proc.poll() is None:
            try:
                with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)) as conn:
                    conn.request("POST", "/_benchmark/stop", b"{}", {"Content-Type": "application/json"})
                    r = conn.getresponse()
                    _ = r.read()
                rc = proc.wait(timeout=20.0)
            except Exception:
                proc.send_signal(signal.SIGINT)
                try:
                    rc = proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait(timeout=10.0)
        else:
            rc = int(proc.returncode or 0)
    finally:
        try:
            log_fh.close()
        except Exception:
            pass
    return rc


def run_inkling_certification(
    *,
    binary: Path,
    model_path: Path,
    draft_path: Path | None,
    kv_type: str,
    ctx_size: int,
    draft_len: int,
    reasoning_effort: str,
    env: dict[str, str],
    out_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    cert_dir = out_dir / "inkling_agentic"
    cert_dir.mkdir(parents=True, exist_ok=True)
    port = allocate_free_port()
    alias = "inkling-2-mini"
    cmd = [
        str(binary),
        "--engine", "auto",
        "--model", str(model_path),
        "--kv-type", kv_type,
        "--ctx-size", str(ctx_size),
        "--temp", "0",
        "--top-p", "1",
        "--reasoning-effort", reasoning_effort,
        "--alias", alias,
        "--serve", f"127.0.0.1:{port}",
    ]
    if draft_path is not None:
        cmd.extend(["--draft-model", str(draft_path), "--draft-len", str(draft_len)])
    else:
        cmd.extend(["--draft-model", "none"])

    (cert_dir / "server_cmd.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    if dry_run:
        return {"dry_run": True, "cmd": cmd, "checks": [], "passed": True}

    gpu_dir = find_drm_gpu_dir()
    base_gtt = read_gtt_gib(gpu_dir)
    log_path = cert_dir / "server.log"
    checks: list[dict[str, Any]] = []

    print(f"[agentic:inkling] starting {model_path.name} (kv={kv_type}, --engine auto) on :{port} ...", flush=True)
    proc, load_s, log_fh = start_server(cmd, port, log_path, env)
    try:
        # 1. /props capability check
        st_props, props = http_get_json(port, "/props")
        caps = props.get("chat_template_caps") or {}
        checks.append({
            "name": "server_props_caps",
            "passed": st_props == 200 and bool(caps.get("supports_tools")) and bool(caps.get("supports_reasoning_effort")),
            "detail": f"HTTP {st_props}, caps={caps}",
        })

        # 2. Invalid reasoning_effort -> HTTP 400 validation check
        st_bad, bad_resp = chat_completion_nonstream(
            port,
            {
                "model": alias,
                "max_tokens": 16,
                "temperature": 0.0,
                "reasoning_effort": "invalid_level",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        checks.append({
            "name": "invalid_reasoning_effort_400",
            "passed": st_bad == 400,
            "detail": f"HTTP {st_bad} resp={str(bad_resp)[:160]}",
        })

        # 3. Reasoning + text stream == non-stream parity (exercises <|content_thinking|> & <|content_text|>)
        think_payload = {
            "model": alias,
            "max_tokens": 384,
            "temperature": 0.0,
            "top_p": 1.0,
            "reasoning_effort": reasoning_effort,
            "messages": [
                {"role": "system", "content": "Be concise and exact."},
                {"role": "user", "content": "Compute 17 * 23 and explain in one short sentence."},
            ],
        }
        st_ns, raw_ns = chat_completion_nonstream(port, think_payload)
        ns = extract_nonstream_normalized(raw_ns)
        st_s, sr = chat_completion_stream(port, think_payload)
        leaks = check_leaked_tags(ns["content"] + ns["reasoning_content"] + sr["content"] + sr["reasoning_content"])
        parity_ok = (
            st_ns == 200
            and st_s == 200
            and bool(sr.get("saw_done"))
            and ns["content"] == sr["content"]
            and ns["reasoning_content"] == sr["reasoning_content"]
            and ns["finish_reason"] == sr["finish_reason"]
            and "391" in ns["content"]
            and not leaks
        )
        checks.append({
            "name": "reasoning_text_stream_parity",
            "passed": parity_ok,
            "detail": (
                f"HTTP {st_ns}/{st_s}, finish={ns['finish_reason']}/{sr['finish_reason']}, "
                f"reasoning_len={len(ns['reasoning_content'])}/{len(sr['reasoning_content'])}, "
                f"content_len={len(ns['content'])}/{len(sr['content'])}, leaks={leaks}"
            ),
        })

        # 4. Multi-turn tool calling + stream == non-stream parity on Turn 1 (<|content_invoke_tool_json|>)
        t1_messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a disciplined operations assistant. Always call the declared tools "
                    "to retrieve data and compute checksums before giving your final answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Look up audit record REC-4096 using lookup_record, then compute the weighted "
                    "checksum of its metrics array using compute_checksum, and finally report the "
                    "record's exact token and weighted_checksum."
                ),
            },
        ]
        t1_payload = {
            "model": alias,
            "max_tokens": 512,
            "temperature": 0.0,
            "top_p": 1.0,
            "reasoning_effort": reasoning_effort,
            "tools": CERT_TOOLS,
            "messages": t1_messages,
        }
        st_t1_ns, raw_t1_ns = chat_completion_nonstream(port, t1_payload)
        t1_ns = extract_nonstream_normalized(raw_t1_ns)
        st_t1_s, t1_s = chat_completion_stream(port, t1_payload)

        ns_tcs, ns_tc_errs = normalize_tool_calls(t1_ns["tool_calls"])
        s_tcs, s_tc_errs = normalize_tool_calls(t1_s["tool_calls"])
        t1_leaks = check_leaked_tags(
            t1_ns["content"] + t1_ns["reasoning_content"] + t1_s["content"] + t1_s["reasoning_content"]
        )
        t1_stream_parity = (
            st_t1_ns == 200
            and st_t1_s == 200
            and bool(t1_s.get("saw_done"))
            and t1_ns["finish_reason"] == t1_s["finish_reason"]
            and t1_ns["content"] == t1_s["content"]
            and t1_ns["reasoning_content"] == t1_s["reasoning_content"]
            and ns_tcs == s_tcs
            and not ns_tc_errs
            and not s_tc_errs
            and not t1_leaks
        )
        checks.append({
            "name": "tool_call_turn1_stream_parity",
            "passed": t1_stream_parity and t1_ns["finish_reason"] == "tool_calls" and len(ns_tcs) >= 1,
            "detail": (
                f"HTTP {st_t1_ns}/{st_t1_s}, finish={t1_ns['finish_reason']}/{t1_s['finish_reason']}, "
                f"tool_calls={ns_tcs}, errs={ns_tc_errs + s_tc_errs}, leaks={t1_leaks}"
            ),
        })

        # Complete multi-turn tool loop (up to 4 turns)
        transcript: list[dict[str, Any]] = list(t1_messages)
        cur_resp = t1_ns
        tool_invocations: list[dict[str, Any]] = []
        schema_errors: list[str] = list(ns_tc_errs)
        final_answer = ""
        final_finish = cur_resp.get("finish_reason")

        for turn_idx in range(1, 5):
            tcs = cur_resp.get("tool_calls") or []
            if not tcs:
                final_answer = cur_resp.get("content") or ""
                final_finish = cur_resp.get("finish_reason")
                break
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": cur_resp.get("content") or "",
                "tool_calls": tcs,
            }
            if cur_resp.get("reasoning_content"):
                assistant_msg["reasoning_content"] = cur_resp["reasoning_content"]
            transcript.append(assistant_msg)

            norm_tcs, tc_errs = normalize_tool_calls(tcs)
            schema_errors.extend(tc_errs)
            for idx, tc in enumerate(tcs):
                tc_id = str(tc.get("id") or f"call_{turn_idx}_{idx}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                parsed_args = norm_tcs[idx]["arguments"] if idx < len(norm_tcs) and isinstance(norm_tcs[idx]["arguments"], dict) else {}
                ok, result_json, err = execute_local_tool(fn_name, parsed_args)
                if not ok and err:
                    schema_errors.append(f"turn{turn_idx}:{fn_name}:{err}")
                tool_invocations.append({"turn": turn_idx, "name": fn_name, "args": parsed_args, "ok": ok})
                transcript.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": result_json,
                })

            st_next, raw_next = chat_completion_stream(
                port,
                {
                    "model": alias,
                    "max_tokens": 512,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "reasoning_effort": reasoning_effort,
                    "tools": CERT_TOOLS,
                    "messages": transcript,
                },
            )
            if st_next != 200:
                schema_errors.append(f"turn{turn_idx + 1} HTTP {st_next}")
                break
            cur_resp = raw_next
            leaks_n = check_leaked_tags(cur_resp.get("content", "") + cur_resp.get("reasoning_content", ""))
            if leaks_n:
                schema_errors.append(f"turn{turn_idx + 1} leaked tags: {leaks_n}")
            if not cur_resp.get("tool_calls"):
                final_answer = cur_resp.get("content") or ""
                final_finish = cur_resp.get("finish_reason")
                break

        # Expected checksum: 1*17 + 2*29 + 3*43 = 17 + 58 + 129 = 204
        called_names = [inv["name"] for inv in tool_invocations]
        multi_turn_ok = (
            "lookup_record" in called_names
            and "BERYL-8421-SIGMA" in final_answer
            and "204" in final_answer
            and final_finish == "stop"
            and not schema_errors
        )
        checks.append({
            "name": "multi_turn_tool_loop_end_to_end",
            "passed": multi_turn_ok,
            "detail": (
                f"tools_called={called_names}, finish={final_finish}, "
                f"has_token={'BERYL-8421-SIGMA' in final_answer}, has_204={'204' in final_answer}, "
                f"errors={schema_errors}, answer={final_answer[:160]!r}"
            ),
        })
        (cert_dir / "transcript.json").write_text(json.dumps(transcript, indent=2) + "\n", encoding="utf-8")
    finally:
        stop_server(port, proc, log_fh)

    time.sleep(1.0)
    post_gtt = read_gtt_gib(gpu_dir)
    server_log_txt = log_path.read_text(errors="replace")
    auto_selected = "[inkling] ready" in server_log_txt
    gpu_clean = post_gtt <= base_gtt + 0.5
    checks.append({
        "name": "engine_auto_routed_inkling",
        "passed": auto_selected,
        "detail": f"load_s={load_s}, saw '[inkling] ready'={auto_selected}",
    })
    checks.append({
        "name": "gpu_clean_release",
        "passed": gpu_clean,
        "detail": f"base_gtt={base_gtt:.3f} GiB, post_gtt={post_gtt:.3f} GiB",
    })

    passed = all(c["passed"] for c in checks)
    return {
        "dry_run": False,
        "model": str(model_path),
        "draft_model": str(draft_path) if draft_path else None,
        "kv_type": kv_type,
        "load_s": load_s,
        "checks": checks,
        "passed": passed,
    }


def run_engine_auto_smoke(
    *,
    engine_key: str,
    expected_log_marker: str,
    binary: Path,
    model_path: Path,
    kv_type: str,
    env: dict[str, str],
    out_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    sdir = out_dir / f"smoke_{engine_key}"
    sdir.mkdir(parents=True, exist_ok=True)
    port = allocate_free_port()
    alias = f"smoke-{engine_key}"
    cmd = [
        str(binary),
        "--engine", "auto",
        "--model", str(model_path),
        "--draft-model", "none",
        "--kv-type", kv_type,
        "--ctx-size", "4096",
        "--temp", "0",
        "--top-p", "1",
        "--reasoning-effort", "none",
        "--alias", alias,
        "--serve", f"127.0.0.1:{port}",
    ]
    (sdir / "server_cmd.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    if dry_run:
        return {"engine": engine_key, "model": str(model_path), "dry_run": True, "cmd": cmd, "passed": True}

    gpu_dir = find_drm_gpu_dir()
    base_gtt = read_gtt_gib(gpu_dir)
    log_path = sdir / "server.log"
    print(f"[smoke:{engine_key}] launching --engine auto on {model_path.name} (:{port}) ...", flush=True)
    proc, load_s, log_fh = start_server(cmd, port, log_path, env)
    try:
        payload = {
            "model": alias,
            "max_tokens": 128,
            "temperature": 0.0,
            "top_p": 1.0,
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
        }
        st_ns, raw_ns = chat_completion_nonstream(port, payload)
        ns = extract_nonstream_normalized(raw_ns)
        st_s, sr = chat_completion_stream(port, payload)
        leaks = check_leaked_tags(ns["content"] + ns["reasoning_content"] + sr["content"] + sr["reasoning_content"])
        parity_ok = (
            st_ns == 200
            and st_s == 200
            and bool(sr.get("saw_done"))
            and bool(ns["content"].strip())
            and ns["content"] == sr["content"]
            and ns["reasoning_content"] == sr["reasoning_content"]
            and "Paris" in ns["content"]
            and not leaks
        )
    finally:
        stop_server(port, proc, log_fh)

    time.sleep(1.0)
    post_gtt = read_gtt_gib(gpu_dir)
    log_txt = log_path.read_text(errors="replace")
    marker_ok = bool(re.search(expected_log_marker, log_txt))
    gpu_clean = post_gtt <= base_gtt + 0.5
    passed = parity_ok and marker_ok and gpu_clean
    return {
        "engine": engine_key,
        "model": str(model_path),
        "dry_run": False,
        "load_s": load_s,
        "marker_ok": marker_ok,
        "stream_parity_ok": parity_ok,
        "gpu_clean": gpu_clean,
        "content": ns["content"][:120],
        "base_gtt_gib": base_gtt,
        "post_gtt_gib": post_gtt,
        "passed": passed,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Abyss Inkling-2-Mini Agentic & Multi-Engine Certification Summary", ""]
    cert = report.get("inkling_agentic")
    if cert:
        lines.extend(["## 1. Inkling-2-Mini OpenAI `/v1/chat/completions` Tool & Parity Certification", ""])
        if cert.get("dry_run"):
            lines.append("- Status: **DRY-RUN** (zero GPU invoked)")
        else:
            lines.extend([
                "| Check | Status | Details |",
                "| --- | :---: | --- |",
            ])
            for c in cert["checks"]:
                lines.append(f"| `{c['name']}` | {'**PASS**' if c['passed'] else '**FAIL**'} | {c['detail']} |")
        lines.append("")

    smokes = report.get("multi_engine_smoke", [])
    if smokes:
        lines.extend([
            "## 2. Multi-Engine `--engine auto` Non-Regression Smoke",
            "",
            "| Engine | Model | Auto-Route | Stream==NonStream | GPU Clean | Load (s) | Status |",
            "| --- | --- | :---: | :---: | :---: | ---: | :---: |",
        ])
        for s in smokes:
            if s.get("dry_run"):
                lines.append(f"| `{s['engine']}` | `{Path(s['model']).name}` | DRY-RUN | - | - | - | DRY-RUN |")
            elif s.get("skipped"):
                lines.append(f"| `{s['engine']}` | `{s['model']}` | SKIP | - | - | - | SKIP ({s['reason']}) |")
            else:
                lines.append(
                    f"| `{s['engine']}` | `{Path(s['model']).name}` | "
                    f"{'PASS' if s['marker_ok'] else 'FAIL'} | {'PASS' if s['stream_parity_ok'] else 'FAIL'} | "
                    f"{'PASS' if s['gpu_clean'] else 'FAIL'} | {s['load_s']:.2f} | "
                    f"{'**PASS**' if s['passed'] else '**FAIL**'} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Live OpenAI /v1/chat/completions Inkling-2-Mini tool-calling certification & multi-engine --engine auto smoke"
    )
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help="Path to abyss binary (or ABYSS_BIN)")
    ap.add_argument("--inkling-model", type=Path, default=DEFAULT_INKLING_MODEL, help="Inkling-2-Mini GGUF path")
    ap.add_argument("--inkling-draft", type=str, default=DEFAULT_INKLING_DRAFT, help="Inkling DFlash2 GGUF path or 'none'")
    ap.add_argument("--no-draft", action="store_true", help="Disable DFlash2 drafter during Inkling certification")
    ap.add_argument("--kv-type", default="f16", choices=["f16", "q8_0", "turbo4"], help="KV type for Inkling certification")
    ap.add_argument("--ctx-size", type=int, default=8192, help="Context size for Inkling certification")
    ap.add_argument("--draft-len", type=int, default=8, help="Draft length when drafter is enabled")
    ap.add_argument(
        "--reasoning-effort",
        default="low",
        choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"],
        help="Reasoning effort for Inkling tool/thinking certification",
    )
    ap.add_argument("--skip-inkling-cert", action="store_true", help="Skip Inkling tool/streaming certification")
    ap.add_argument(
        "--smoke-engines",
        default="inkling,qwen38_27b,flash_next",
        help="Comma-separated engines for --engine auto non-regression smoke (empty disables)",
    )
    ap.add_argument("--qwen38-27b-model", type=Path, default=DEFAULT_QWEN38_27B_MODEL)
    ap.add_argument("--flash-next-model", type=Path, default=DEFAULT_FLASH_NEXT_MODEL)
    ap.add_argument("--strict-smoke", action="store_true", help="Fail if any requested smoke model path is missing")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "abyss-inkling-agentic" / time.strftime("%Y%m%d-%H%M%S"),
    )
    ap.add_argument("--dry-run", action="store_true", help="Stage server commands without launching GPU servers")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("ABYSS_FORCE_CPU", None)

    report: dict[str, Any] = {"inkling_agentic": None, "multi_engine_smoke": []}
    any_fail = False

    if not args.skip_inkling_cert:
        ink_model = resolve_gguf(args.inkling_model.expanduser())
        if ink_model is None:
            if args.dry_run:
                ink_model = args.inkling_model.expanduser()
            else:
                print(f"error: Inkling model not found: {args.inkling_model}", file=sys.stderr)
                return 2
        draft_path: Path | None = None
        if not args.no_draft and args.inkling_draft.lower() != "none":
            cand = Path(args.inkling_draft).expanduser()
            if cand.exists() or args.dry_run:
                draft_path = cand

        cert = run_inkling_certification(
            binary=args.binary,
            model_path=ink_model,
            draft_path=draft_path,
            kv_type=args.kv_type,
            ctx_size=args.ctx_size,
            draft_len=args.draft_len,
            reasoning_effort=args.reasoning_effort,
            env=env,
            out_dir=args.out_dir,
            dry_run=args.dry_run,
        )
        report["inkling_agentic"] = cert
        if not cert["passed"]:
            any_fail = True

    smoke_specs = {
        "inkling": (args.inkling_model, r"\[inkling\]\s+ready", "f16"),
        "qwen38_27b": (args.qwen38_27b_model, r"\[v2\]|Qwen38Engine|qwen38", "q8_0"),
        "flash_next": (args.flash_next_model, r"\[flash-next\]\s+ready", "turbo4"),
    }
    for key in [k.strip().lower() for k in args.smoke_engines.split(",") if k.strip()]:
        if key not in smoke_specs:
            print(f"error: unknown smoke engine '{key}' (valid: {sorted(smoke_specs)})", file=sys.stderr)
            return 2
        raw_path, marker, kv = smoke_specs[key]
        found = resolve_gguf(raw_path.expanduser())
        if found is None and not args.dry_run:
            if args.strict_smoke:
                print(f"error: missing model for smoke engine '{key}': {raw_path}", file=sys.stderr)
                return 2
            report["multi_engine_smoke"].append({
                "engine": key,
                "model": str(raw_path),
                "skipped": True,
                "reason": "model not found",
                "passed": True,
            })
            continue
        sm = run_engine_auto_smoke(
            engine_key=key,
            expected_log_marker=marker,
            binary=args.binary,
            model_path=found if found is not None else raw_path.expanduser(),
            kv_type=kv,
            env=env,
            out_dir=args.out_dir,
            dry_run=args.dry_run,
        )
        report["multi_engine_smoke"].append(sm)
        if not sm["passed"]:
            any_fail = True

    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    (args.out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"[done] saved certification artifacts to {args.out_dir}")
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
