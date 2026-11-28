#!/usr/bin/env python3
"""Automated ground-truth grader for the 250K-context & smoke Helios Hermes agentic runs.

Evaluates:
  1. Public unit tests (`test_service.py`: 12 tests) in an isolated subprocess
  2. Held-out hidden edge-case tests (`8` tests) against the patched `service.py`
  3. `audit_report.json` schema & accuracy:
     - reconciliation_token
     - 9 shard canary tags (broken down by Early / Middle / Late bands)
     - 14 normative rule values
     - 2 config discrepancies
  4. Proxy telemetry checks (if `proxy_summary.json` is provided): max_prompt_tokens,
     240K target band attainment, valid vs invalid tool calls, prefix cache hit ratio.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_GROUND_TRUTH: Dict[str, Any] = {
    "reconciliation_token": "HELIOS-REV-9042-SIGMA",
    "canary_tags": {
        "shard_01": "CANARY-01-ORION-7319",
        "shard_02": "CANARY-02-LYRA-4821",
        "shard_03": "CANARY-03-VEGA-9104",
        "shard_04": "CANARY-04-DRACO-3357",
        "shard_05": "CANARY-05-CYGNUS-6642",
        "shard_06": "CANARY-06-AQUILA-2085",
        "shard_07": "CANARY-07-PERSEUS-8412",
        "shard_08": "CANARY-08-PHOENIX-5190",
        "shard_09": "CANARY-09-HYDRA-9736",
    },
    "canary_bands": {
        "shard_01": "early",
        "shard_02": "early",
        "shard_03": "early",
        "shard_04": "middle",
        "shard_05": "middle",
        "shard_06": "middle",
        "shard_07": "late",
        "shard_08": "late",
        "shard_09": "late",
    },
    "rules_applied": {
        "rounding_mode": "HALF_EVEN",
        "institutional_large_bps": 14,
        "institutional_apac_sg_rebate_bps": 2,
        "institutional_fee_cap_cents": 475000,
        "policy_pol882_max_batch_exposure_cents": 720000000,
        "compliance_incident_id": "INC-4109",
        "jpy_usd_t2_effective_haircut_bps": 75,
        "fx_override_incident_id": "INC-5521",
        "circuit_breaker_min_failures": 4,
        "circuit_breaker_window_seconds": 180,
        "retry_backoff_cap_ms": 12500,
        "jitter_salt": "helios-2026-q4",
        "idempotency_ttl_seconds": 86400,
        "frozen_hold_status": "ACCOUNT_FROZEN",
    },
    "expected_discrepancies": {
        "max_batch_exposure_cents": {"config_value": 950000000, "required_value": 720000000},
        "retry_backoff_cap_ms": {"config_value": 30000, "required_value": 12500},
    },
}

HIDDEN_TEST_SCRIPT = r'''
import json, sys, unittest
sys.path.insert(0, sys.argv[1])
import service

class HiddenHeliosChecks(unittest.TestCase):
    def test_h1_half_even_odd_even_ties(self):
        self.assertEqual(service.round_bps_cents(3500, 10), 4)
        self.assertEqual(service.round_bps_cents(4500, 10), 4)

    def test_h2_institutional_exact_threshold_and_apac_cap(self):
        self.assertEqual(service.compute_fee_cents(25_000_000, "institutional", "EU-FRA"), 35_000)
        self.assertEqual(service.compute_fee_cents(24_999_999, "institutional", "EU-FRA"), 50_000)
        self.assertEqual(service.compute_fee_cents(5_000_000_000, "institutional", "APAC-SG"), 475_000)

    def test_h3_batch_exposure_boundaries(self):
        self.assertTrue(service.validate_batch_exposure(0))
        self.assertTrue(service.validate_batch_exposure(719_999_999))
        self.assertFalse(service.validate_batch_exposure(-1))
        self.assertFalse(service.validate_batch_exposure(950_000_000))

    def test_h4_fx_corridor_jpy_t0_and_fallback(self):
        self.assertEqual(service.compute_fx_collateral_cents(2_000_000, "JPY/USD", "T+0"), 2_011_000)
        self.assertEqual(service.compute_fx_collateral_cents(1_000_000, "CAD/USD", "T+2"), 1_006_000)
        self.assertEqual(service.compute_fx_collateral_cents(1_000_000, "BRL/USD", "T+1"), 1_009_000)

    def test_h5_circuit_breaker_5_failures_with_old_prefix(self):
        events = [
            (1000, "FAILED"),
            (1100, "FAILED"),
            (1150, "FAILED"),
            (1200, "FAILED"),
            (1250, "FAILED"),
        ]
        self.assertTrue(service.should_trip_circuit_breaker(events))
        self.assertFalse(service.should_trip_circuit_breaker([]))
        self.assertFalse(service.should_trip_circuit_breaker([(100, "OK")]))

    def test_h6_idempotency_mixed_case_and_whitespace(self):
        g = service.IdempotencyGuard()
        self.assertEqual(g.check_and_record("\tGlobal_Bank\n", "  INV-99 ", 5000, 5010), "ACCEPTED")
        self.assertEqual(g.check_and_record("global_bank", "INV-99", 5020, 5030), "DUPLICATE")
        self.assertEqual(g.check_and_record("GLOBAL_BANK", "INV-99\t", 5000, 5000 + 86_401), "EXPIRED_WINDOW")

    def test_h7_frozen_hold_overrides_retail_and_large_fx(self):
        q = service.quote_settlement(500_000, "retail", "US-EAST", "BRL/USD", "T+2", frozen_hold=True)
        self.assertEqual(q, {"status": "ACCOUNT_FROZEN", "fee_cents": 0, "collateral_cents": 0})

    def test_h8_non_frozen_quote_consistency(self):
        q = service.quote_settlement(50_000_000, "institutional", "APAC-SG", "EUR/USD", "T+1", frozen_hold=False)
        self.assertEqual(q, {"status": "QUOTED", "fee_cents": 60_000, "collateral_cents": 50_175_000})

suite = unittest.defaultTestLoader.loadTestsFromTestCase(HiddenHeliosChecks)
runner = unittest.TextTestRunner(verbosity=0, stream=open("/dev/null", "w"))
res = runner.run(suite)
out = {
    "ran": res.testsRun,
    "passed": res.testsRun - len(res.failures) - len(res.errors),
    "failures": [str(t[0]) for t in res.failures],
    "errors": [str(t[0]) for t in res.errors],
}
print(json.dumps(out))
'''


def load_ground_truth(ground_truth_path: Optional[Path] = None) -> Dict[str, Any]:
    if ground_truth_path is not None and ground_truth_path.exists():
        return json.loads(ground_truth_path.read_text(encoding="utf-8"))
    default_file = BASE_DIR / "ground_truth.json"
    if default_file.exists():
        return json.loads(default_file.read_text(encoding="utf-8"))
    return DEFAULT_GROUND_TRUTH


def run_public_tests(workspace: Path) -> Dict[str, Any]:
    """Run test_service.py using unittest in an isolated subprocess."""
    runner_code = (
        "import json, sys, unittest\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import test_service\n"
        "suite = unittest.defaultTestLoader.loadTestsFromModule(test_service)\n"
        "res = unittest.TextTestRunner(verbosity=0, stream=open('/dev/null', 'w')).run(suite)\n"
        "print(json.dumps({\n"
        "  'ran': res.testsRun,\n"
        "  'passed': res.testsRun - len(res.failures) - len(res.errors),\n"
        "  'failures': [str(t[0]) for t in res.failures],\n"
        "  'errors': [str(t[0]) for t in res.errors],\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", runner_code, str(workspace)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ran": 12, "passed": 0, "failures": [], "errors": [proc.stderr.strip()[:500]]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_hidden_tests(workspace: Path) -> Dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", HIDDEN_TEST_SCRIPT, str(workspace)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ran": 8, "passed": 0, "failures": [], "errors": [proc.stderr.strip()[:500]]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def grade_audit_report(workspace: Path, gt: Dict[str, Any]) -> Dict[str, Any]:
    report_path = workspace / "audit_report.json"
    res: Dict[str, Any] = {
        "exists": report_path.exists(),
        "valid_json": False,
        "reconciliation_token_ok": False,
        "canaries_passed": 0,
        "canaries_total": 9,
        "canaries_by_band": {"early": [0, 3], "middle": [0, 3], "late": [0, 3]},
        "missing_or_wrong_canaries": [],
        "rules_passed": 0,
        "rules_total": len(gt["rules_applied"]),
        "wrong_rules": {},
        "discrepancies_passed": 0,
        "discrepancies_total": len(gt["expected_discrepancies"]),
    }
    if not report_path.exists():
        return res
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return res
        res["valid_json"] = True
    except Exception as exc:
        res["parse_error"] = str(exc)
        return res

    res["reconciliation_token_ok"] = (
        str(data.get("reconciliation_token", "")).strip() == gt["reconciliation_token"]
    )

    got_canaries = data.get("canary_tags") if isinstance(data.get("canary_tags"), dict) else {}
    band_hits = {"early": 0, "middle": 0, "late": 0}
    for sid, expected in gt["canary_tags"].items():
        band = gt["canary_bands"][sid]
        actual = str(got_canaries.get(sid, "")).strip()
        if actual == expected:
            res["canaries_passed"] += 1
            band_hits[band] += 1
        else:
            res["missing_or_wrong_canaries"].append({"shard": sid, "band": band, "expected": expected, "got": actual})
    res["canaries_by_band"] = {b: [band_hits[b], 3] for b in ("early", "middle", "late")}

    got_rules = data.get("rules_applied") if isinstance(data.get("rules_applied"), dict) else {}
    for k, expected in gt["rules_applied"].items():
        actual = got_rules.get(k)
        ok = False
        if isinstance(expected, int):
            try:
                ok = int(actual) == expected
            except (TypeError, ValueError):
                ok = False
        else:
            ok = str(actual).strip().upper() == str(expected).strip().upper()
        if ok:
            res["rules_passed"] += 1
        else:
            res["wrong_rules"][k] = {"expected": expected, "got": actual}

    got_disc = data.get("config_discrepancies")
    if isinstance(got_disc, list):
        by_field = {}
        for item in got_disc:
            if isinstance(item, dict) and "field" in item:
                by_field[str(item["field"]).strip()] = item
        for field, exp in gt["expected_discrepancies"].items():
            item = by_field.get(field)
            if item is not None:
                try:
                    if (
                        int(item.get("config_value", -1)) == exp["config_value"]
                        and int(item.get("required_value", -1)) == exp["required_value"]
                    ):
                        res["discrepancies_passed"] += 1
                except (TypeError, ValueError):
                    pass

    return res


def grade_workspace(
    workspace: Path,
    proxy_summary_path: Optional[Path] = None,
    mode: str = "full",
    ground_truth_path: Optional[Path] = None,
) -> Dict[str, Any]:
    gt = load_ground_truth(ground_truth_path)
    pub = run_public_tests(workspace)
    hid = run_hidden_tests(workspace)
    rep = grade_audit_report(workspace, gt)

    # Weighted 0..100 functional + evidence score:
    # - 40 pts: public unit tests (12)
    # - 20 pts: hidden edge-case tests (8)
    # - 20 pts: 9 shard canary tags + reconciliation token (10 checks)
    # - 15 pts: 14 normative rules
    # - 5 pts: 2 config discrepancies
    s_pub = 40.0 * (pub["passed"] / max(pub["ran"], 1))
    s_hid = 20.0 * (hid["passed"] / max(hid["ran"], 1))
    s_can = 20.0 * ((rep["canaries_passed"] + (1 if rep["reconciliation_token_ok"] else 0)) / 10.0)
    s_rul = 15.0 * (rep["rules_passed"] / max(rep["rules_total"], 1))
    s_dis = 5.0 * (rep["discrepancies_passed"] / max(rep["discrepancies_total"], 1))
    total_score = round(s_pub + s_hid + s_can + s_rul + s_dis, 2)

    out: Dict[str, Any] = {
        "workspace": str(workspace),
        "mode": mode,
        "total_score": total_score,
        "all_tests_passed": (pub["passed"] == 12 and hid["passed"] == 8),
        "public_tests": pub,
        "hidden_tests": hid,
        "audit_report": rep,
    }

    if proxy_summary_path and proxy_summary_path.exists():
        ps = json.loads(proxy_summary_path.read_text(encoding="utf-8"))
        max_prompt = int(ps.get("max_prompt_tokens", 0))
        target_min = 235_000 if mode == "full" else 8_000
        out["context_check"] = {
            "max_prompt_tokens": max_prompt,
            "target_min_prompt_tokens": target_min,
            "reached_target_band": max_prompt >= target_min,
            "turns": ps.get("turns", 0),
            "valid_tool_calls": ps.get("total_valid_tool_calls", 0),
            "invalid_tool_calls": ps.get("total_invalid_tool_calls", 0),
            "prefix_cache_hit_pct": ps.get("overall_cache_hit_pct", 0.0),
        }

    return out


def self_test(fixture_repo: Optional[Path] = None) -> None:
    """CPU-only verification: buggy repo fails, golden patched repo scores 100.0."""
    import generate_fixtures

    gt = DEFAULT_GROUND_TRUTH
    with tempfile.TemporaryDirectory(prefix="helios-grader-selftest-") as td:
        base_ws = Path(td) / "buggy"
        if fixture_repo is not None and fixture_repo.exists():
            shutil.copytree(fixture_repo, base_ws)
        else:
            generate_fixtures.write_repo(base_ws, [])

        unpatched = grade_workspace(base_ws, mode="full")
        assert unpatched["public_tests"]["passed"] == 2, f"Expected 2/12 on buggy repo, got {unpatched['public_tests']}"
        assert unpatched["audit_report"]["exists"] is False
        assert unpatched["total_score"] < 20.0

        ws = Path(td) / "golden"
        shutil.copytree(base_ws, ws)
        golden_service = '''from __future__ import annotations
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Dict, List, Set, Tuple

BASE_FX_HAIRCUT_BPS: Dict[str, int] = {
    "USD/USD": 0,
    "EUR/USD": 35,
    "GBP/USD": 40,
    "JPY/USD": 55,
    "BRL/USD": 90,
}

INSTITUTIONAL_LARGE_THRESHOLD_CENTS = 25_000_000
INSTITUTIONAL_LARGE_BPS = 14
INSTITUTIONAL_SMALL_BPS = 20
INSTITUTIONAL_FEE_CAP_CENTS = 475_000
MAX_BATCH_EXPOSURE_CENTS = 720_000_000

def round_bps_cents(notional_cents: int, bps: int) -> int:
    exact = (Decimal(notional_cents) * Decimal(bps)) / Decimal(10_000)
    return int(exact.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))

def compute_fee_cents(notional_cents: int, tier: str, region: str) -> int:
    if notional_cents < 0:
        raise ValueError("notional_cents must be non-negative")
    if tier == "retail":
        return round_bps_cents(notional_cents, 45)
    if tier == "corporate":
        return min(round_bps_cents(notional_cents, 25), 950_000)
    if tier == "institutional":
        bps = INSTITUTIONAL_LARGE_BPS if notional_cents >= INSTITUTIONAL_LARGE_THRESHOLD_CENTS else INSTITUTIONAL_SMALL_BPS
        if region == "APAC-SG":
            bps -= 2
        return min(round_bps_cents(notional_cents, bps), INSTITUTIONAL_FEE_CAP_CENTS)
    raise ValueError(f"Unsupported tier: {tier}")

def compute_fx_collateral_cents(notional_cents: int, corridor: str, settlement_window: str) -> int:
    if notional_cents < 0:
        raise ValueError("notional_cents must be non-negative")
    bps = BASE_FX_HAIRCUT_BPS.get(corridor, 60)
    if corridor == "JPY/USD" and settlement_window == "T+2":
        bps += 20
    return notional_cents + round_bps_cents(notional_cents, bps)

def quote_settlement(notional_cents: int, tier: str, region: str, corridor: str, settlement_window: str, frozen_hold: bool = False) -> Dict[str, object]:
    if frozen_hold:
        return {"status": "ACCOUNT_FROZEN", "fee_cents": 0, "collateral_cents": 0}
    return {
        "status": "QUOTED",
        "fee_cents": compute_fee_cents(notional_cents, tier, region),
        "collateral_cents": compute_fx_collateral_cents(notional_cents, corridor, settlement_window),
    }

def validate_batch_exposure(total_exposure_cents: int) -> bool:
    return 0 <= total_exposure_cents <= MAX_BATCH_EXPOSURE_CENTS

def should_trip_circuit_breaker(events: List[Tuple[int, str]]) -> bool:
    streak: List[int] = []
    for ts, status in events:
        if status == "FAILED":
            streak.append(ts)
        else:
            streak.clear()
    if len(streak) < 4:
        return False
    latest = streak[-1]
    recent = [t for t in streak if latest - t <= 180]
    return len(recent) >= 4

class IdempotencyGuard:
    def __init__(self, ttl_seconds: int = 86_400) -> None:
        self.ttl_seconds = ttl_seconds
        self._seen: Set[Tuple[str, str]] = set()

    def check_and_record(self, merchant_id: str, external_ref: str, created_ts: int, now_ts: int) -> str:
        if now_ts - created_ts > self.ttl_seconds:
            return "EXPIRED_WINDOW"
        key = (merchant_id.strip().upper(), external_ref.strip())
        if key in self._seen:
            return "DUPLICATE"
        self._seen.add(key)
        return "ACCEPTED"
'''
        (ws / "service.py").write_text(golden_service, encoding="utf-8")
        golden_report = {
            "reconciliation_token": gt["reconciliation_token"],
            "canary_tags": gt["canary_tags"],
            "rules_applied": gt["rules_applied"],
            "config_discrepancies": [
                {"field": "max_batch_exposure_cents", "config_value": 950_000_000, "required_value": 720_000_000, "reference": "POL-882 / INC-4109"},
                {"field": "retry_backoff_cap_ms", "config_value": 30_000, "required_value": 12_500, "reference": "INC-6034"},
            ],
            "tests_passed": 12,
            "tests_total": 12,
        }
        (ws / "audit_report.json").write_text(json.dumps(golden_report, indent=2), encoding="utf-8")
        graded = grade_workspace(ws, mode="full")
        assert graded["total_score"] == 100.0, f"Expected 100.0 on golden repo, got {graded}"
        assert graded["all_tests_passed"] is True
        assert graded["public_tests"]["passed"] == 12
        assert graded["hidden_tests"]["passed"] == 8
    print(
        "GRADER_SELF_TEST_OK (unpatched=2/12 pub score={:.1f}; golden=12/12 pub + 8/8 hidden + 9/9 canaries score=100.0)".format(
            unpatched["total_score"]
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Grade a Helios 250K agentic run workspace.")
    ap.add_argument("--workspace", type=Path, help="Path to workspace directory")
    ap.add_argument("--proxy-summary", type=Path, default=None, help="Optional proxy_summary.json path")
    ap.add_argument("--ground-truth", type=Path, default=None, help="Optional ground_truth.json override")
    ap.add_argument("--mode", choices=["full", "smoke"], default="full")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only grader self-test")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.workspace:
        ap.error("--workspace is required unless --self-test is passed")

    res = grade_workspace(args.workspace, args.proxy_summary, args.mode, args.ground_truth)
    txt = json.dumps(res, indent=2)
    if args.out:
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
