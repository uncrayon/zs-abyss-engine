#!/usr/bin/env python3
"""Transparent local OpenAI recording proxy + live host/GPU telemetry sampler.

Sits between Hermes and any OpenAI-compatible backend (`Abyss v2` or `llama-server`).
Records per-turn request/response archives, exact SSE timing (TTFT, prefill tok/s,
decode tok/s), backend `timings` (cache_n, acceptance_rate, draft/target/finish ms),
valid/invalid tool-call verification, and 250ms host/GPU telemetry (Peak RSS, GTT,
VRAM, SCLK, edge temp, swap).

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import glob
import http.client
import http.server
import json
import re
import signal
import socketserver
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _read_int(path: str) -> Optional[int]:
    try:
        return int(Path(path).read_text().strip())
    except Exception:
        return None


def _find_drm_card_dir() -> Optional[Path]:
    for cand in sorted(glob.glob("/sys/class/drm/card*/device")):
        p = Path(cand)
        if (p / "mem_info_gtt_used").exists():
            return p
    return None


def _read_sclk_mhz(card_dir: Path) -> Optional[int]:
    try:
        txt = (card_dir / "pp_dpm_sclk").read_text()
        for line in txt.splitlines():
            if "*" in line:
                m = re.search(r"(\d+)\s*Mhz", line, re.IGNORECASE)
                if m:
                    return int(m.group(1))
    except Exception:
        pass
    return None


def _read_edge_temp_c(card_dir: Path) -> Optional[float]:
    try:
        for lbl in sorted(card_dir.glob("hwmon/hwmon*/temp*_label")):
            if lbl.read_text().strip().lower() == "edge":
                inp = Path(str(lbl).replace("_label", "_input"))
                val = _read_int(str(inp))
                if val is not None:
                    return val / 1000.0
        for inp in sorted(card_dir.glob("hwmon/hwmon*/temp1_input")):
            val = _read_int(str(inp))
            if val is not None:
                return val / 1000.0
    except Exception:
        pass
    return None


def _read_proc_mem_kb(pid: int) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Return (VmRSS_kB, VmHWM_kB, VmSwap_kB) for PID."""
    rss = hwm = swp = None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1])
            elif line.startswith("VmSwap:"):
                swp = int(line.split()[1])
    except Exception:
        pass
    return rss, hwm, swp


def _read_sys_swap_used_kb() -> Optional[int]:
    total = free = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("SwapTotal:"):
                total = int(line.split()[1])
            elif line.startswith("SwapFree:"):
                free = int(line.split()[1])
        if total is not None and free is not None:
            return max(0, total - free)
    except Exception:
        pass
    return None


class TelemetrySampler:
    def __init__(self, out_jsonl: Path, backend_pid: Optional[int], interval_s: float = 0.25) -> None:
        self.out_jsonl = out_jsonl
        self.backend_pid = backend_pid
        self.interval_s = interval_s
        self.card_dir = _find_drm_card_dir()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self.samples = 0
        self.peak_rss_bytes = 0
        self.peak_proc_swap_bytes = 0
        self.peak_sys_swap_bytes = 0
        self.peak_gtt_bytes = 0
        self.peak_vram_bytes = 0
        self.peak_sclk_mhz = 0
        self.sum_sclk_mhz = 0
        self.sclk_samples = 0
        self.peak_temp_c = 0.0
        self.sum_gpu_busy = 0
        self.gpu_busy_samples = 0
        self.baseline_gtt_bytes = 0
        self.baseline_vram_bytes = 0
        if self.card_dir:
            self.baseline_gtt_bytes = _read_int(str(self.card_dir / "mem_info_gtt_used")) or 0
            self.baseline_vram_bytes = _read_int(str(self.card_dir / "mem_info_vram_used")) or 0

    def sample_once(self) -> Dict[str, Any]:
        ts = time.time()
        rec: Dict[str, Any] = {"ts": round(ts, 3)}
        if self.backend_pid and self.backend_pid > 0:
            rss_kb, hwm_kb, swp_kb = _read_proc_mem_kb(self.backend_pid)
            if rss_kb is not None:
                rec["rss_bytes"] = rss_kb * 1024
            if hwm_kb is not None:
                rec["hwm_bytes"] = hwm_kb * 1024
            if swp_kb is not None:
                rec["proc_swap_bytes"] = swp_kb * 1024
        sys_swp_kb = _read_sys_swap_used_kb()
        if sys_swp_kb is not None:
            rec["sys_swap_bytes"] = sys_swp_kb * 1024
        if self.card_dir:
            gtt = _read_int(str(self.card_dir / "mem_info_gtt_used"))
            vram = _read_int(str(self.card_dir / "mem_info_vram_used"))
            busy = _read_int(str(self.card_dir / "gpu_busy_percent"))
            sclk = _read_sclk_mhz(self.card_dir)
            temp_c = _read_edge_temp_c(self.card_dir)
            if gtt is not None:
                rec["gtt_bytes"] = gtt
            if vram is not None:
                rec["vram_bytes"] = vram
            if busy is not None:
                rec["gpu_busy_pct"] = busy
            if sclk is not None:
                rec["sclk_mhz"] = sclk
            if temp_c is not None:
                rec["temp_c"] = round(temp_c, 1)

        with self._lock:
            self.samples += 1
            for k in ("rss_bytes", "hwm_bytes"):
                if k in rec:
                    self.peak_rss_bytes = max(self.peak_rss_bytes, rec[k])
            if "proc_swap_bytes" in rec:
                self.peak_proc_swap_bytes = max(self.peak_proc_swap_bytes, rec["proc_swap_bytes"])
            if "sys_swap_bytes" in rec:
                self.peak_sys_swap_bytes = max(self.peak_sys_swap_bytes, rec["sys_swap_bytes"])
            if "gtt_bytes" in rec:
                self.peak_gtt_bytes = max(self.peak_gtt_bytes, rec["gtt_bytes"])
            if "vram_bytes" in rec:
                self.peak_vram_bytes = max(self.peak_vram_bytes, rec["vram_bytes"])
            if "sclk_mhz" in rec:
                self.peak_sclk_mhz = max(self.peak_sclk_mhz, rec["sclk_mhz"])
                self.sum_sclk_mhz += rec["sclk_mhz"]
                self.sclk_samples += 1
            if "temp_c" in rec:
                self.peak_temp_c = max(self.peak_temp_c, rec["temp_c"])
            if "gpu_busy_pct" in rec:
                self.sum_gpu_busy += rec["gpu_busy_pct"]
                self.gpu_busy_samples += 1
        return rec

    def start(self) -> None:
        self.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        with self.out_jsonl.open("a", encoding="utf-8") as fp:
            while not self._stop.is_set():
                rec = self.sample_once()
                fp.write(json.dumps(rec) + "\n")
                fp.flush()
                self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def summary(self) -> Dict[str, Any]:
        gib = 1024 ** 3
        with self._lock:
            return {
                "samples": self.samples,
                "peak_rss_gib": round(self.peak_rss_bytes / gib, 3),
                "peak_gtt_gib": round(self.peak_gtt_bytes / gib, 3),
                "peak_vram_gib": round(self.peak_vram_bytes / gib, 3),
                "baseline_gtt_gib": round(self.baseline_gtt_bytes / gib, 3),
                "baseline_vram_gib": round(self.baseline_vram_bytes / gib, 3),
                "peak_proc_swap_gib": round(self.peak_proc_swap_bytes / gib, 3),
                "peak_sys_swap_gib": round(self.peak_sys_swap_bytes / gib, 3),
                "peak_sclk_mhz": self.peak_sclk_mhz,
                "mean_sclk_mhz": round(self.sum_sclk_mhz / self.sclk_samples, 1) if self.sclk_samples else 0.0,
                "peak_temp_c": round(self.peak_temp_c, 1),
                "mean_gpu_busy_pct": round(self.sum_gpu_busy / self.gpu_busy_samples, 1) if self.gpu_busy_samples else 0.0,
            }


class ChatTurnTracker:
    def __init__(self, turn_idx: int, req_bytes: bytes) -> None:
        self.turn_idx = turn_idx
        self.t_req_send = time.perf_counter()
        self.t_first_header: Optional[float] = None
        self.t_first_token: Optional[float] = None
        self.t_last_token: Optional[float] = None
        self.t_done: Optional[float] = None
        self.http_status = 0
        self.is_stream = False
        self.req_messages_count = 0
        self.req_tools_count = 0
        try:
            req_obj = json.loads(req_bytes.decode("utf-8", errors="replace"))
            self.is_stream = bool(req_obj.get("stream", False))
            self.req_messages_count = len(req_obj.get("messages") or [])
            self.req_tools_count = len(req_obj.get("tools") or [])
        except Exception:
            pass

        self.sse_token_frames = 0
        self.reasoning_chars = 0
        self.content_chars = 0
        self.finish_reason: Optional[str] = None
        self.usage: Dict[str, Any] = {}
        self.timings: Dict[str, Any] = {}
        self.tool_calls: Dict[int, Dict[str, Any]] = {}
        self._sse_buf = bytearray()

    def feed_sse_bytes(self, chunk: bytes, now: float) -> None:
        self._sse_buf.extend(chunk)
        while True:
            nl = self._sse_buf.find(b"\n")
            if nl < 0:
                break
            raw_line = bytes(self._sse_buf[:nl]).rstrip(b"\r")
            del self._sse_buf[: nl + 1]
            if not raw_line.startswith(b"data:"):
                continue
            payload = raw_line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            try:
                ev = json.loads(payload.decode("utf-8", errors="replace"))
            except Exception:
                continue
            self._ingest_event(ev, now)

    def _ingest_event(self, ev: Dict[str, Any], now: float) -> None:
        if isinstance(ev.get("usage"), dict) and ev["usage"]:
            self.usage = ev["usage"]
        if isinstance(ev.get("timings"), dict) and ev["timings"]:
            self.timings = ev["timings"]
        choices = ev.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        ch0 = choices[0]
        if not isinstance(ch0, dict):
            return
        if ch0.get("finish_reason"):
            self.finish_reason = str(ch0["finish_reason"])
        delta = ch0.get("delta")
        if not isinstance(delta, dict):
            return

        has_tok_content = False
        rc = delta.get("reasoning_content")
        if isinstance(rc, str) and rc:
            self.reasoning_chars += len(rc)
            has_tok_content = True
        ct = delta.get("content")
        if isinstance(ct, str) and ct:
            self.content_chars += len(ct)
            has_tok_content = True
        tcs = delta.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            has_tok_content = True
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                idx = int(tc.get("index", 0))
                entry = self.tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc.get("id"):
                    entry["id"] = str(tc["id"])
                fn = tc.get("function")
                if isinstance(fn, dict):
                    if fn.get("name"):
                        entry["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["arguments"] += str(fn["arguments"])

        if has_tok_content:
            if self.t_first_token is None:
                self.t_first_token = now
            self.t_last_token = now
            self.sse_token_frames += 1

    def ingest_non_streaming(self, body: bytes, now: float) -> None:
        self.t_first_token = now
        self.t_last_token = now
        try:
            obj = json.loads(body.decode("utf-8", errors="replace"))
        except Exception:
            return
        if isinstance(obj.get("usage"), dict):
            self.usage = obj["usage"]
        if isinstance(obj.get("timings"), dict):
            self.timings = obj["timings"]
        choices = obj.get("choices") or []
        if choices and isinstance(choices[0], dict):
            ch0 = choices[0]
            self.finish_reason = ch0.get("finish_reason")
            msg = ch0.get("message") or {}
            if isinstance(msg.get("reasoning_content"), str):
                self.reasoning_chars = len(msg["reasoning_content"])
            if isinstance(msg.get("content"), str):
                self.content_chars = len(msg["content"])
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                fn = tc.get("function") or {}
                self.tool_calls[idx] = {
                    "id": str(tc.get("id", "")),
                    "name": str(fn.get("name", "")),
                    "arguments": str(fn.get("arguments", "")),
                }

    def finalize(self) -> Dict[str, Any]:
        self.t_done = time.perf_counter()
        prompt_tokens = int(self.usage.get("prompt_tokens") or 0)
        completion_tokens = int(self.usage.get("completion_tokens") or self.timings.get("predicted_n") or 0)
        cached_tokens = 0
        ptd = self.usage.get("prompt_tokens_details")
        if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
            cached_tokens = int(ptd["cached_tokens"])
        elif self.timings.get("cache_n") is not None:
            cached_tokens = int(self.timings["cache_n"])
        if prompt_tokens == 0 and self.timings.get("prompt_n") is not None:
            prompt_tokens = int(self.timings["prompt_n"]) + cached_tokens

        delta_prefill = max(0, prompt_tokens - cached_tokens)
        total_wall_s = max(self.t_done - self.t_req_send, 1e-9)
        ttft_s = (
            (self.t_first_token - self.t_req_send)
            if self.t_first_token is not None
            else total_wall_s
        )
        sse_decode_wall_s = (
            max(self.t_last_token - self.t_first_token, 1e-9)
            if (self.t_first_token is not None and self.t_last_token is not None)
            else 0.0
        )
        sse_decode_tok_s = (
            (completion_tokens - 1) / sse_decode_wall_s
            if (completion_tokens > 1 and sse_decode_wall_s > 1e-6)
            else 0.0
        )

        prompt_ms = float(self.timings.get("prompt_ms") or 0.0)
        predicted_ms = float(self.timings.get("predicted_ms") or 0.0)
        backend_decode_tok_s = float(self.timings.get("predicted_per_second") or 0.0)
        if backend_decode_tok_s == 0.0 and predicted_ms > 0 and completion_tokens > 0:
            backend_decode_tok_s = completion_tokens / (predicted_ms / 1000.0)

        if prompt_ms > 0 and delta_prefill > 0:
            prefill_tok_s = delta_prefill / (prompt_ms / 1000.0)
        elif ttft_s > 0 and delta_prefill > 0:
            prefill_tok_s = delta_prefill / ttft_s
        else:
            prefill_tok_s = 0.0

        draft_n = int(self.timings.get("draft_n") or 0)
        draft_acc = int(self.timings.get("draft_n_accepted") or 0)
        acc_rate = self.timings.get("acceptance_rate")
        if acc_rate is None and draft_n > 0:
            acc_rate = draft_acc / draft_n

        valid_tc = 0
        invalid_tc = 0
        tc_names: List[str] = []
        for idx in sorted(self.tool_calls):
            tc = self.tool_calls[idx]
            name = tc["name"].strip()
            args_str = tc["arguments"].strip()
            tc_names.append(name)
            ok = bool(name)
            if ok:
                try:
                    parsed = json.loads(args_str) if args_str else {}
                    ok = isinstance(parsed, dict)
                except Exception:
                    ok = False
            if ok:
                valid_tc += 1
            else:
                invalid_tc += 1

        return {
            "turn": self.turn_idx,
            "http_status": self.http_status,
            "stream": self.is_stream,
            "req_messages": self.req_messages_count,
            "req_tools": self.req_tools_count,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "delta_prefill_tokens": delta_prefill,
            "cache_hit_pct": round(100.0 * cached_tokens / prompt_tokens, 2) if prompt_tokens > 0 else 0.0,
            "completion_tokens": completion_tokens,
            "ttft_s": round(ttft_s, 4),
            "total_wall_s": round(total_wall_s, 4),
            "prefill_tok_s": round(prefill_tok_s, 2),
            "sse_decode_tok_s": round(sse_decode_tok_s, 2),
            "backend_decode_tok_s": round(backend_decode_tok_s, 2),
            "prompt_ms": round(prompt_ms, 2),
            "predicted_ms": round(predicted_ms, 2),
            "draft_n": draft_n,
            "draft_n_accepted": draft_acc,
            "acceptance_rate": round(float(acc_rate), 4) if acc_rate is not None else None,
            "steps": self.timings.get("steps"),
            "draft_ms": self.timings.get("draft_ms"),
            "target_ms": self.timings.get("target_ms"),
            "finish_ms": self.timings.get("finish_ms"),
            "finish_reason": self.finish_reason,
            "tool_calls_count": len(self.tool_calls),
            "valid_tool_calls": valid_tc,
            "invalid_tool_calls": invalid_tc,
            "tool_names": tc_names,
            "reasoning_chars": self.reasoning_chars,
            "content_chars": self.content_chars,
            "sse_token_frames": self.sse_token_frames,
        }


class ProxyState:
    def __init__(
        self,
        backend_host: str,
        backend_port: int,
        log_dir: Path,
        backend_pid: Optional[int],
        timeout_s: float = 1800.0,
    ) -> None:
        self.backend_host = backend_host
        self.backend_port = backend_port
        self.log_dir = log_dir
        self.turns_dir = log_dir / "turns"
        self.turns_dir.mkdir(parents=True, exist_ok=True)
        self.turns_jsonl = log_dir / "turns.jsonl"
        self.timeout_s = timeout_s
        self.lock = threading.Lock()
        self.turn_counter = 0
        self.turns: List[Dict[str, Any]] = []
        self.other_requests: List[Dict[str, Any]] = []
        self.t_start = time.time()
        self.telemetry = TelemetrySampler(log_dir / "telemetry.jsonl", backend_pid)

    def next_turn_idx(self) -> int:
        with self.lock:
            self.turn_counter += 1
            return self.turn_counter

    def record_turn(self, rec: Dict[str, Any]) -> None:
        with self.lock:
            self.turns.append(rec)
            with self.turns_jsonl.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec) + "\n")

    def record_other(self, method: str, path: str, status: int) -> None:
        with self.lock:
            self.other_requests.append({"ts": round(time.time(), 3), "method": method, "path": path, "status": status})

    def write_summary(self) -> Dict[str, Any]:
        with self.lock:
            turns = list(self.turns)
        tot_prompt = sum(t["prompt_tokens"] for t in turns)
        tot_cached = sum(t["cached_tokens"] for t in turns)
        tot_delta = sum(t["delta_prefill_tokens"] for t in turns)
        tot_comp = sum(t["completion_tokens"] for t in turns)
        tot_valid_tc = sum(t["valid_tool_calls"] for t in turns)
        tot_invalid_tc = sum(t["invalid_tool_calls"] for t in turns)
        tot_draft_n = sum(t["draft_n"] for t in turns)
        tot_draft_acc = sum(t["draft_n_accepted"] for t in turns)
        max_prompt = max((t["prompt_tokens"] for t in turns), default=0)
        tot_prompt_ms = sum(t["prompt_ms"] for t in turns)
        tot_pred_ms = sum(t["predicted_ms"] for t in turns)
        tot_ttft_s = sum(t["ttft_s"] for t in turns)
        tot_wall_s = sum(t["total_wall_s"] for t in turns)

        sse_rates = [t["sse_decode_tok_s"] for t in turns if t["sse_decode_tok_s"] > 0]
        backend_rates = [t["backend_decode_tok_s"] for t in turns if t["backend_decode_tok_s"] > 0]

        summary = {
            "elapsed_s": round(time.time() - self.t_start, 3),
            "turns": len(turns),
            "max_prompt_tokens": max_prompt,
            "total_prompt_tokens": tot_prompt,
            "total_cached_tokens": tot_cached,
            "total_delta_prefill_tokens": tot_delta,
            "overall_cache_hit_pct": round(100.0 * tot_cached / tot_prompt, 2) if tot_prompt > 0 else 0.0,
            "total_completion_tokens": tot_comp,
            "total_ttft_s": round(tot_ttft_s, 3),
            "total_model_wall_s": round(tot_wall_s, 3),
            "weighted_prefill_tok_s": (
                round(tot_delta / (tot_prompt_ms / 1000.0), 2)
                if tot_prompt_ms > 0
                else (round(tot_delta / tot_ttft_s, 2) if tot_ttft_s > 0 else 0.0)
            ),
            "weighted_backend_decode_tok_s": (
                round(tot_comp / (tot_pred_ms / 1000.0), 2)
                if tot_pred_ms > 0
                else (round(sum(backend_rates) / len(backend_rates), 2) if backend_rates else 0.0)
            ),
            "mean_sse_decode_tok_s": round(sum(sse_rates) / len(sse_rates), 2) if sse_rates else 0.0,
            "overall_acceptance_rate": round(tot_draft_acc / tot_draft_n, 4) if tot_draft_n > 0 else None,
            "total_draft_n": tot_draft_n,
            "total_draft_n_accepted": tot_draft_acc,
            "total_valid_tool_calls": tot_valid_tc,
            "total_invalid_tool_calls": tot_invalid_tc,
            "telemetry": self.telemetry.summary(),
            "turns_detail": turns,
        }
        (self.log_dir / "proxy_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary


class RecordingProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _read_request_body(self) -> bytes:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            out = bytearray()
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                size_str = line.split(b";", 1)[0].strip()
                size = int(size_str, 16)
                if size == 0:
                    self.rfile.readline()
                    break
                out.extend(self.rfile.read(size))
                self.rfile.readline()
            return bytes(out)
        cl = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(cl) if cl > 0 else b""

    def _forward(self, method: str) -> None:
        state: ProxyState = self.server.proxy_state  # type: ignore[attr-defined]
        if method == "POST" and self.path == "/_proxy/stop":
            body = json.dumps({"status": "stopping"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        req_body = self._read_request_body()
        is_chat = method == "POST" and self.path.split("?", 1)[0] in (
            "/v1/chat/completions",
            "/chat/completions",
        )
        tracker: Optional[ChatTurnTracker] = None
        turn_idx = 0
        if is_chat:
            turn_idx = state.next_turn_idx()
            tracker = ChatTurnTracker(turn_idx, req_body)
            (state.turns_dir / f"turn_{turn_idx:03d}_req.json").write_bytes(req_body)

        fwd_headers: Dict[str, str] = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in ("host", "connection", "transfer-encoding", "content-length", "accept-encoding"):
                continue
            fwd_headers[k] = v
        fwd_headers["Host"] = f"{state.backend_host}:{state.backend_port}"
        fwd_headers["Connection"] = "close"
        if req_body:
            fwd_headers["Content-Length"] = str(len(req_body))

        conn = http.client.HTTPConnection(
            state.backend_host, state.backend_port, timeout=state.timeout_s
        )
        try:
            conn.request(method, self.path, body=req_body if req_body else None, headers=fwd_headers)
            resp = conn.getresponse()
            now_hdr = time.perf_counter()
            if tracker:
                tracker.t_first_header = now_hdr
                tracker.http_status = resp.status

            ctype = resp.getheader("Content-Type") or "application/octet-stream"
            is_sse = "text/event-stream" in ctype.lower()

            if is_sse:
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.flush()

                raw_chunks: List[bytes] = []
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    now_tok = time.perf_counter()
                    raw_chunks.append(line)
                    if tracker:
                        tracker.feed_sse_bytes(line, now_tok)
                    try:
                        self.wfile.write(line)
                        self.wfile.flush()
                    except BrokenPipeError:
                        break

                if tracker:
                    (state.turns_dir / f"turn_{turn_idx:03d}_resp.raw").write_bytes(b"".join(raw_chunks))
                    rec = tracker.finalize()
                    state.record_turn(rec)
            else:
                body = resp.read()
                now_done = time.perf_counter()
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

                if tracker:
                    (state.turns_dir / f"turn_{turn_idx:03d}_resp.raw").write_bytes(body)
                    tracker.ingest_non_streaming(body, now_done)
                    rec = tracker.finalize()
                    state.record_turn(rec)
                else:
                    state.record_other(method, self.path, resp.status)
        except Exception as exc:
            err_body = json.dumps({"error": {"message": f"proxy error: {exc}", "type": "proxy_error"}}).encode()
            try:
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err_body)
                self.wfile.flush()
            except Exception:
                pass
            if tracker:
                tracker.http_status = 502
                rec = tracker.finalize()
                rec["error"] = str(exc)
                state.record_turn(rec)
        finally:
            conn.close()

    def do_GET(self) -> None:
        self._forward("GET")

    def do_POST(self) -> None:
        self._forward("POST")

    def do_DELETE(self) -> None:
        self._forward("DELETE")


class ThreadedProxyServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: Tuple[str, int], proxy_state: ProxyState) -> None:
        self.proxy_state = proxy_state
        super().__init__(addr, RecordingProxyHandler)


def run_proxy_cli() -> None:
    ap = argparse.ArgumentParser(description="Transparent OpenAI recording proxy + GPU telemetry")
    ap.add_argument("--listen-host", default="127.0.0.1")
    ap.add_argument("--listen-port", type=int, required=True)
    ap.add_argument("--backend-host", default="127.0.0.1")
    ap.add_argument("--backend-port", type=int, required=True)
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--backend-pid", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=1800.0)
    args = ap.parse_args()

    state = ProxyState(
        args.backend_host, args.backend_port, args.log_dir, args.backend_pid, args.timeout
    )
    srv = ThreadedProxyServer((args.listen_host, args.listen_port), state)
    state.telemetry.start()

    def _sig_handler(_signum: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        srv.serve_forever(poll_interval=0.2)
    finally:
        state.telemetry.stop()
        srv.server_close()
        state.write_summary()


if __name__ == "__main__":
    run_proxy_cli()
