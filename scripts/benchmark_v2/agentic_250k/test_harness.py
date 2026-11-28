#!/usr/bin/env python3
"""CPU-only unit & integration test suite for the 250K agentic harness (proxy, grader, orchestrator)."""

from __future__ import annotations

import http.client
import http.server
import json
import os
import socket
import socketserver
import sys
import tempfile
import threading
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import generate_fixtures
import grade_run
import openai_proxy
import run_4way_250k


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    turn = 0

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            body = b'{"status":"ok"}'
        elif self.path == "/v1/models":
            body = b'{"object":"list","data":[{"id":"qwen3.8-27b-q8-dflash2","object":"model"}]}'
        else:
            body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        cl = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(cl) if cl > 0 else b"{}"
        req = json.loads(raw.decode("utf-8"))
        MockOpenAIHandler.turn += 1
        t = MockOpenAIHandler.turn

        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            if t == 1:
                events = [
                    {"id": "cmpl-1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}, "finish_reason": None}]},
                    {"id": "cmpl-1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"reasoning_content": "Inspecting shard 1."}, "finish_reason": None}]},
                    {"id": "cmpl-1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":"}}]}, "finish_reason": None}]},
                    {"id": "cmpl-1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"shards/shard_01_architecture_spec.md\"}"}}]}, "finish_reason": None}]},
                    {"id": "cmpl-1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 1, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"service.py\"}"}}]}, "finish_reason": None}]},
                    {"id": "cmpl-1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                    {
                        "id": "cmpl-1", "object": "chat.completion.chunk", "choices": [],
                        "usage": {"prompt_tokens": 5000, "completion_tokens": 42, "total_tokens": 5042, "prompt_tokens_details": {"cached_tokens": 0}},
                        "timings": {"cache_n": 0, "prompt_n": 5000, "prompt_ms": 2500.0, "predicted_n": 42, "predicted_ms": 1400.0, "predicted_per_second": 30.0, "draft_n": 60, "draft_n_accepted": 40, "acceptance_rate": 0.6667, "steps": 9, "draft_ms": 135.0, "target_ms": 1240.0, "finish_ms": 25.0},
                    },
                ]
            else:
                events = [
                    {"id": "cmpl-2", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}, "finish_reason": None}]},
                    {"id": "cmpl-2", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "All "}, "finish_reason": None}]},
                    {"id": "cmpl-2", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "done."}, "finish_reason": None}]},
                    {"id": "cmpl-2", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    {
                        "id": "cmpl-2", "object": "chat.completion.chunk", "choices": [],
                        "usage": {"prompt_tokens": 248000, "completion_tokens": 25, "total_tokens": 248025, "prompt_tokens_details": {"cached_tokens": 245000}},
                        "timings": {"cache_n": 245000, "prompt_n": 3000, "prompt_ms": 1500.0, "predicted_n": 25, "predicted_ms": 1000.0, "predicted_per_second": 25.0, "draft_n": 35, "draft_n_accepted": 24, "acceptance_rate": 0.6857},
                    },
                ]

            for ev in events:
                line = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            body = json.dumps({
                "id": "cmpl-nonstream",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105, "prompt_tokens_details": {"cached_tokens": 50}},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)


class MockServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def test_proxy_end_to_end() -> None:
    mock_port = _free_port()
    proxy_port = _free_port()
    MockOpenAIHandler.turn = 0

    mock_srv = MockServer(("127.0.0.1", mock_port), MockOpenAIHandler)
    mt = threading.Thread(target=mock_srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    mt.start()

    with tempfile.TemporaryDirectory(prefix="helios-proxy-test-") as td:
        log_dir = Path(td)
        pstate = openai_proxy.ProxyState("127.0.0.1", mock_port, log_dir, os.getpid(), timeout_s=30.0)
        psrv = openai_proxy.ThreadedProxyServer(("127.0.0.1", proxy_port), pstate)
        pstate.telemetry.start()
        pt = threading.Thread(target=psrv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        pt.start()

        try:
            c = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=10)
            c.request("GET", "/health")
            r = c.getresponse()
            assert r.status == 200 and b'"ok"' in r.read()
            c.close()

            c = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=10)
            c.request("GET", "/v1/models")
            r = c.getresponse()
            assert r.status == 200 and b"qwen3.8-27b-q8-dflash2" in r.read()
            c.close()

            for msg in ("turn1", "turn2"):
                payload = json.dumps({
                    "model": "qwen3.8-27b-q8-dflash2",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content": msg}],
                    "tools": [{"type": "function", "function": {"name": "read_file"}}],
                }).encode("utf-8")
                c = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=10)
                c.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
                r = c.getresponse()
                body = r.read()
                assert r.status == 200 and b"data: [DONE]" in body
                c.close()

            payload = json.dumps({"model": "qwen3.8-27b-q8-dflash2", "stream": False, "messages": [{"role": "user", "content": "ping"}]}).encode()
            c = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=10)
            c.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            r = c.getresponse()
            assert r.status == 200 and b'"finish_reason": "stop"' in r.read()
            c.close()

            time.sleep(0.35)
        finally:
            psrv.shutdown()
            psrv.server_close()
            pt.join(timeout=5)
            pstate.telemetry.stop()
            summary = pstate.write_summary()
            mock_srv.shutdown()
            mock_srv.server_close()
            mt.join(timeout=5)

        assert summary["turns"] == 3, summary
        assert summary["max_prompt_tokens"] == 248_000, summary
        assert summary["total_cached_tokens"] == 245_050, summary
        assert summary["total_valid_tool_calls"] == 2, summary
        assert summary["total_invalid_tool_calls"] == 0, summary
        assert summary["turns_detail"][0]["finish_reason"] == "tool_calls"
        assert summary["turns_detail"][0]["tool_names"] == ["read_file", "read_file"]
        assert summary["turns_detail"][0]["reasoning_chars"] == len("Inspecting shard 1.")
        assert summary["turns_detail"][1]["cache_hit_pct"] == round(100.0 * 245000 / 248000, 2)
        assert summary["telemetry"]["samples"] >= 1
        assert summary["telemetry"]["peak_rss_gib"] > 0
        print(
            f"PROXY_TEST_OK (turns=3, max_ctx=248,000, valid_tc=2/2, "
            f"telemetry_samples={summary['telemetry']['samples']}, "
            f"peak_rss={summary['telemetry']['peak_rss_gib']:.3f} GiB)"
        )


def test_orchestrator_dry_run() -> None:
    with tempfile.TemporaryDirectory(prefix="helios-dryrun-") as td:
        fixtures_dir = Path(td) / "fixtures"
        # Minimal fast fixture setup for CPU-only dry run
        generate_fixtures.write_repo(fixtures_dir / "fixture_repo", [])
        generate_fixtures.write_repo(fixtures_dir / "fixture_repo_smoke", [])
        (fixtures_dir / "task_250k.txt").write_text(generate_fixtures.TASK_250K_TEXT, encoding="utf-8")
        (fixtures_dir / "task_smoke.txt").write_text(generate_fixtures.TASK_SMOKE_TEXT, encoding="utf-8")
        (fixtures_dir / "ground_truth.json").write_text(json.dumps(grade_run.DEFAULT_GROUND_TRUTH), encoding="utf-8")

        for mode, ctx in (("full", 262_144), ("smoke", 32_768)):
            run_root = Path(td) / mode
            for b in run_4way_250k.ALL_BACKENDS:
                r = run_4way_250k.run_one_backend(
                    backend=b,
                    run_root=run_root,
                    mode=mode,
                    ctx_size=ctx,
                    max_turns=32 if mode == "full" else 18,
                    run_budget=3600 if mode == "full" else 600,
                    temp=0.0,
                    reasoning_effort="medium",
                    abyss_bin=run_4way_250k.DEFAULT_ABYSS_BIN,
                    llama_bin=run_4way_250k.DEFAULT_LLAMA_BIN,
                    hermes_bin=run_4way_250k.DEFAULT_HERMES_BIN,
                    fixtures_dir=fixtures_dir,
                    dry_run=True,
                )
                assert r["dry_run"] is True
                assert (Path(r["workspace"]) / "service.py").exists()
                assert (Path(r["workspace"]) / "test_service.py").exists()
                cfg = json.loads(Path(r["hermes_config"]).read_text())
                assert cfg["compression"]["enabled"] is False
                assert cfg["memory"]["memory_enabled"] is False
                assert cfg["model"]["context_length"] == ctx
                if b == "abyss_turbo4":
                    assert "--kv-type" in r["server_cmd"] and "turbo4" in r["server_cmd"]
                if b == "llama_q8_0":
                    assert "-ctk" in r["server_cmd"] and "q8_0" in r["server_cmd"]
                    assert "--jinja" in r["server_cmd"]
    print("ORCHESTRATOR_DRY_RUN_OK (5 backends x {full, smoke}, configs & workspaces verified)")


if __name__ == "__main__":
    grade_run.self_test()
    test_proxy_end_to_end()
    test_orchestrator_dry_run()
    print("ALL_HARNESS_CPU_TESTS_PASS")
