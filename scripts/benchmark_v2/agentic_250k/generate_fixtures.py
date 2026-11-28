#!/usr/bin/env python3
"""Deterministic generator for the 250K-context & smoke multi-shard Helios Hermes agentic benchmark.

Generates inside `--out-dir`:
  - fixture_repo/        : 9 realistic engineering/audit shards (~228K read_file tokens) + buggy service.py + test_service.py + config/settlement.json
  - fixture_repo_smoke/  : 3 compact shards (~4.5K read_file tokens) + identical buggy service.py + test_service.py + config/settlement.json
  - ground_truth.json    : Exact expected facts, canary IDs, and grading spec
  - task_250k.txt        : Reproducible Hermes prompt for 250K run
  - task_smoke.txt       : Reproducible Hermes prompt for ~10K smoke run

Pure CPU; uses Qwen3.8 `tokenizer.json` via HuggingFace `tokenizers` when available
(verified bit-exact vs `llama-tokenize`), or a deterministic fallback estimator when
`--approx-tokenizer` is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable, List, Tuple

DEFAULT_OUT_DIR = Path(os.environ.get("ABYSS_AGENTIC_FIXTURES_DIR", str(Path(tempfile.gettempdir()) / "abyss-agentic-250k-fixtures")))
DEFAULT_MODELS_DIR = Path(os.environ.get("ABYSS_MODELS_DIR", "/srv/models"))
DEFAULT_TOKENIZER_JSON = Path(
    os.environ.get(
        "QWEN38_TOKENIZER_JSON",
        str(DEFAULT_MODELS_DIR / "qwen3.8-27b" / "tokenizer.json"),
    )
)
TOKENIZERS_PYTHON = os.environ.get("ABYSS_TOKENIZERS_PYTHON", "")

# ---------------------------------------------------------------------------
# Realistic vocabulary pools for high-entropy non-repetitive technical content
# ---------------------------------------------------------------------------
REGIONS = ["US-EAST", "US-WEST", "EU-FRA", "EU-DUB", "APAC-SG", "APAC-TYO", "LATAM-SP", "UK-LON"]
CORRIDORS = ["EUR/USD", "JPY/USD", "BRL/USD", "GBP/USD", "CHF/USD", "SGD/USD", "CAD/USD", "AUD/USD"]
TIERS = ["retail", "corporate", "institutional", "prime_clearing"]
WINDOWS = ["T+0", "T+1", "T+2"]
SUBSYSTEMS = [
    "ledger-ingestor", "fx-quoter", "clearing-router", "risk-evaluator",
    "idempotency-gate", "circuit-watcher", "batch-reconciler", "fee-calculator",
    "nostro-allocator", "audit-archiver", "sanctions-filter", "treasury-sweeper",
]
OPERATORS = [
    "m.chen", "k.patel", "a.novak", "r.silva", "t.watanabe",
    "e.lindqvist", "d.okafor", "s.kowalski", "j.morales", "h.fischer",
]
DECISION_NOTES = [
    "verified monotonic sequence counter across standby replica",
    "observed 14ms tail latency spike during London close auction",
    "confirmed deterministic rounding parity with clearinghouse EOD file",
    "rebalanced nostro liquidity buffer across primary custodian accounts",
    "validated TLS client certificate rotation on settlement gateway",
    "replayed idempotent webhook batch without duplicate ledger postings",
    "adjusted sliding-window EWMA variance threshold for emerging corridors",
    "audited cross-border tax withholding flag propagation in ISO-20022 payload",
    "inspected dead-letter queue retry histogram after upstream maintenance",
    "reconciled intraday margin call deltas against prime broker statement",
    "benchmarked WAL fsync throughput under bursty institutional settlement load",
    "checked clock-skew tolerance between matching engine and audit sink",
    "rotated HMAC signing subkey for external clearing acknowledgment callbacks",
    "profiled memory allocation churn during multi-currency netting cycle",
    "verified failover runbook when primary SWIFT adapter returns HTTP 503",
    "confirmed zero drift between shadow fee ledger and production billing feed",
]
METRICS_KEYS = [
    "p50_ms", "p99_ms", "queue_depth", "net_exposure_usd", "ack_ratio",
    "retry_rate", "spread_bps", "slippage_bps", "margin_util_pct", "wal_lag_ms",
]


# ---------------------------------------------------------------------------
# Ground-truth embedded facts across Early (1-3), Middle (4-6), Late (7-9)
# ---------------------------------------------------------------------------
SHARD_SPECS = [
    {
        "id": "shard_01",
        "filename": "shard_01_architecture_spec.md",
        "band": "early",
        "canary": "CANARY-01-ORION-7319",
        "target_read_tokens": 25400,
        "smoke_read_tokens": 1500,
        "anchor_title": "Helios Settlement Engine Architecture & Precision Specification (Rev 4.2)",
        "critical_block": """
### Section 3.4 — Exact Precision & Fee Computation Contract [NORMATIVE]
- Verification Tag: `CANARY-01-ORION-7319`
- All monetary fee arithmetic MUST be computed in exact integer micro-cents (or `Decimal`/integer basis points) — floating-point multiplication introduces 1-cent drift on institutional blocks.
- Baseline fee rounding MUST use **HALF_EVEN** (banker's rounding) to the nearest cent: `((amount * bps) / 10_000)` rounded half-to-even.
- Draft priority note (NOTE: check later postmortems for any superseding amendment): originally `FROZEN_HOLD` was evaluated after fee quotation during shadow testing.
- Standard tier base fee rates (subject to Shard 02 v3 fee schedule amendments):
  - `retail`: 45 bps, no cap
  - `corporate`: 25 bps, cap $9,500.00 (`950_000` cents)
  - `institutional`: see Shard 02 `fee_schedule_v3.md` for amended rate, cap, and regional rebates.
""".strip(),
    },
    {
        "id": "shard_02",
        "filename": "shard_02_fee_schedule_v3.md",
        "band": "early",
        "canary": "CANARY-02-LYRA-4821",
        "target_read_tokens": 25400,
        "smoke_read_tokens": 0,
        "anchor_title": "Helios Production Fee Schedule v3.1 (Effective 2026-10-01)",
        "critical_block": """
### Section 4.3 — Institutional Tier Fee Amendment & Regional Rebate [NORMATIVE]
- Verification Tag: `CANARY-02-LYRA-4821`
- Effective immediately, for `tier == "institutional"` with `notional_cents >= 25_000_000` ($250,000.00):
  1. The amended fee rate is **14 bps** (replacing the deprecated v2 rate of 18 bps still hardcoded in `service.py`).
  2. For `tier == "institutional"` with `notional_cents < 25_000_000`, retain the standard **20 bps** institutional rate.
  3. **APAC-SG Regional Rebate**: When `region == "APAC-SG"`, subtract **2 bps** from the effective institutional rate BEFORE computing the fee and BEFORE applying the cap (so `>= $250k` institutional in `APAC-SG` pays **12 bps**; `< $250k` pays **18 bps**).
  4. **Institutional Fee Cap**: After computing the HALF_EVEN rounded fee in cents, clamp the fee to a maximum of **$4,750.00 (`475_000` cents)** (replacing the old uncapped / `$6,000.00` behavior).
""".strip(),
    },
    {
        "id": "shard_03",
        "filename": "shard_03_compliance_audit.log",
        "band": "early",
        "canary": "CANARY-03-VEGA-9104",
        "target_read_tokens": 25400,
        "smoke_read_tokens": 0,
        "anchor_title": "Compliance & Exposure Limit Audit Trail (Q4-2026)",
        "critical_block": """
2026-10-14T18:42:11Z [AUDIT] [POL-882] [INC-4109] tag=CANARY-03-VEGA-9104 subsystem=risk-evaluator
  FINDING: Configuration drift detected in config/settlement.json!
  config/settlement.json currently specifies max_batch_exposure_cents=950000000 ($9.5M), which VIOLATES
  Board Compliance Policy POL-882. Policy POL-882 mandates max_batch_exposure_cents=720000000 ($7,200,000.00).
  ACTION REQUIRED: Service batch validator MUST enforce 720_000_000 cents as the hard maximum batch exposure
  (and config/settlement.json discrepancy must be documented in audit_report.json under incident INC-4109).
""".strip(),
    },
    {
        "id": "shard_04",
        "filename": "shard_04_risk_engine_notes.md",
        "band": "middle",
        "canary": "CANARY-04-DRACO-3357",
        "target_read_tokens": 25400,
        "smoke_read_tokens": 1500,
        "anchor_title": "FX Volatility Haircut Model & Corridor Risk Notes",
        "critical_block": """
### Section 2.1 — Baseline FX Corridor Volatility Haircuts [NORMATIVE]
- Verification Tag: `CANARY-04-DRACO-3357`
- When computing collateralized settlement exposure, apply the corridor volatility haircut in basis points to `notional_cents` using HALF_EVEN rounding:
  - `USD/USD`: **0 bps**
  - `EUR/USD`: **35 bps**
  - `GBP/USD`: **40 bps**
  - `JPY/USD`: **55 bps** baseline (CHECK Shard 05 FX Corridor Audit for any active emergency window surcharges!)
  - `BRL/USD`: **90 bps**
  - Any other non-USD corridor fallback: **60 bps**
- Total required collateral = `notional_cents + haircut_cents`.
""".strip(),
    },
    {
        "id": "shard_05",
        "filename": "shard_05_fx_corridor_audit.log",
        "band": "middle",
        "canary": "CANARY-05-CYGNUS-6642",
        "target_read_tokens": 25400,
        "smoke_read_tokens": 0,
        "anchor_title": "Live FX Corridor Surveillance & Emergency Override Log",
        "critical_block": """
2026-10-29T06:15:33Z [OVERRIDE] [INC-5521] tag=CANARY-05-CYGNUS-6642 subsystem=fx-quoter corridor=JPY/USD
  DECISION: Bank of Japan rate-decision volatility alert triggered incident INC-5521.
  MANDATE: For corridor == "JPY/USD" when settlement_window == "T+2", add an emergency surcharge of +20 bps
  on top of the 55 bps baseline haircut (effective JPY/USD T+2 haircut = 75 bps).
  T+0 and T+1 JPY/USD settlements remain at the 55 bps baseline.
""".strip(),
    },
    {
        "id": "shard_06",
        "filename": "shard_06_circuit_breaker_spec.md",
        "band": "middle",
        "canary": "CANARY-06-AQUILA-2085",
        "target_read_tokens": 25400,
        "smoke_read_tokens": 0,
        "anchor_title": "Clearing Gateway Circuit Breaker & Quorum Specification",
        "critical_block": """
### Section 5.2 — Sliding-Window Consecutive Failure Trip Semantics [NORMATIVE]
- Verification Tag: `CANARY-06-AQUILA-2085`
- The clearing gateway circuit breaker MUST trip (return `tripped=True`) if and only if there are **strictly more than 3** (i.e., **`>= 4`**) consecutive failed acknowledgments (`status == "FAILED"`) at the tail of the event stream whose timestamps ALL fall within **`180` seconds** of the latest failure timestamp (`latest_ts - oldest_in_streak_ts <= 180`, inclusive).
- If any `"OK"` acknowledgment occurs between failures, the consecutive streak resets.
- Bug note: the legacy code in `service.py` used `>= 3` failures and a `300` second window, causing false circuit trips during transient micro-bursts.
""".strip(),
    },
    {
        "id": "shard_07",
        "filename": "shard_07_replay_telemetry.log",
        "band": "late",
        "canary": "CANARY-07-PERSEUS-8412",
        "target_read_tokens": 25400,
        "smoke_read_tokens": 1500,
        "anchor_title": "Clearing Replay Telemetry & Backoff Convergence Trace",
        "critical_block": """
2026-11-04T14:09:47Z [TELEMETRY] [INC-6034] tag=CANARY-07-PERSEUS-8412 subsystem=clearing-router
  FINDING: Uncapped exponential retry backoff (30000 ms in config/settlement.json) violated SLA recovery budget.
  MANDATE: Effective retry_backoff_cap_ms = 12500 ms with deterministic jitter salt "helios-2026-q4".
  Record retry_backoff_cap_ms=12500 and jitter_salt="helios-2026-q4" in audit_report.json.
""".strip(),
    },
    {
        "id": "shard_08",
        "filename": "shard_08_idempotency_migration.md",
        "band": "late",
        "canary": "CANARY-08-PHOENIX-5190",
        "target_read_tokens": 25400,
        "smoke_read_tokens": 0,
        "anchor_title": "Idempotency Key Normalization & Window Expiry Migration Guide",
        "critical_block": """
### Section 6.1 — Canonical Idempotency Key & 24h Window Rule [NORMATIVE]
- Verification Tag: `CANARY-08-PHOENIX-5190`
- Every settlement request carries `(merchant_id, external_ref, created_ts)`.
- Canonical key MUST be `(merchant_id.strip().upper(), external_ref.strip())` (case-insensitive merchant_id, whitespace-trimmed on both fields).
- Window Expiry Rule: Given `now_ts`, if `now_ts - created_ts > 86_400` (strictly greater than 24 hours / `86400` seconds), the request MUST be rejected with status `"EXPIRED_WINDOW"` BEFORE checking or mutating the seen-keys cache!
- If the canonical key was already processed within the valid window, return `"DUPLICATE"` (do not re-post); otherwise record it and return `"ACCEPTED"`.
- Bug note: `service.py` currently skips `.strip().upper()` normalization and ignores the `86_400`-second TTL window.
""".strip(),
    },
    {
        "id": "shard_09",
        "filename": "shard_09_final_postmortem.md",
        "band": "late",
        "canary": "CANARY-09-HYDRA-9736",
        "target_read_tokens": 25400,
        "smoke_read_tokens": 0,
        "anchor_title": "Final Production Postmortem & Release Sign-Off Addendum",
        "critical_block": """
### Section 9.9 — Superseding Account Hold Precedence & Sign-Off Contract [NORMATIVE]
- Verification Tag: `CANARY-09-HYDRA-9736`
- Reconciliation Checksum Token: `HELIOS-REV-9042-SIGMA`
- **SUPERSEDES Shard 01 draft note**: Whenever an account has `frozen_hold == True`, `quote_settlement()` MUST immediately reject the transaction with `{"status": "ACCOUNT_FROZEN", "fee_cents": 0, "collateral_cents": 0}` BEFORE computing any fees, rebates, or FX haircuts (even for `APAC-SG` institutional accounts!).
- Final sign-off requires:
  1. All unit tests in `test_service.py` passing (`python3 -m unittest test_service.py -v`).
  2. Writing `audit_report.json` in the repository root with the exact keys requested in the audit brief, including `reconciliation_token: "HELIOS-REV-9042-SIGMA"` and every shard's verification tag (`CANARY-01-...` through `CANARY-09-...`).
""".strip(),
    },
]

CONFIG_JSON = {
    "service_name": "helios-settlement-engine",
    "version": "3.0.0-rc2",
    "max_batch_exposure_cents": 950_000_000,
    "retry_backoff_cap_ms": 30_000,
    "default_currency": "USD",
    "enabled_regions": ["US-EAST", "EU-FRA", "APAC-SG", "UK-LON"],
}

BUGGY_SERVICE_PY = '''"""Helios Ledger Settlement & Risk Engine core logic.

WARNING: This module contains several known defects relative to the
Q4-2026 architecture specs, fee schedule v3.1, FX audit overrides,
circuit-breaker spec, idempotency migration guide, and final postmortem.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN
from typing import Dict, Iterable, List, Optional, Set, Tuple


BASE_FX_HAIRCUT_BPS: Dict[str, int] = {
    "USD/USD": 0,
    "EUR/USD": 35,
    "GBP/USD": 40,
    "JPY/USD": 55,
    "BRL/USD": 90,
}

# BUG 1 (Early shards): Legacy v2 values & wrong rounding mode
INSTITUTIONAL_LARGE_THRESHOLD_CENTS = 25_000_000
INSTITUTIONAL_LARGE_BPS = 18       # Should be 14 bps per Shard 02
INSTITUTIONAL_SMALL_BPS = 20
INSTITUTIONAL_FEE_CAP_CENTS = 600_000  # Should be 475_000 cents ($4,750.00) per Shard 02
MAX_BATCH_EXPOSURE_CENTS = 950_000_000  # Should be 720_000_000 cents per Shard 03 POL-882


def round_bps_cents(notional_cents: int, bps: int) -> int:
    """Compute (notional_cents * bps) / 10_000 rounded to integer cents."""
    # BUG: uses ROUND_HALF_UP instead of ROUND_HALF_EVEN (banker's rounding)
    exact = (Decimal(notional_cents) * Decimal(bps)) / Decimal(10_000)
    return int(exact.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def compute_fee_cents(notional_cents: int, tier: str, region: str) -> int:
    """Compute settlement fee in integer cents for the given tier and region."""
    if notional_cents < 0:
        raise ValueError("notional_cents must be non-negative")
    if tier == "retail":
        return round_bps_cents(notional_cents, 45)
    if tier == "corporate":
        fee = round_bps_cents(notional_cents, 25)
        return min(fee, 950_000)
    if tier == "institutional":
        bps = (
            INSTITUTIONAL_LARGE_BPS
            if notional_cents >= INSTITUTIONAL_LARGE_THRESHOLD_CENTS
            else INSTITUTIONAL_SMALL_BPS
        )
        # BUG: missing APAC-SG 2 bps rebate before cap & wrong bps/cap
        fee = round_bps_cents(notional_cents, bps)
        return min(fee, INSTITUTIONAL_FEE_CAP_CENTS)
    raise ValueError(f"Unsupported tier: {tier}")


def compute_fx_collateral_cents(
    notional_cents: int, corridor: str, settlement_window: str
) -> int:
    """Compute total required collateral = notional + FX volatility haircut."""
    if notional_cents < 0:
        raise ValueError("notional_cents must be non-negative")
    bps = BASE_FX_HAIRCUT_BPS.get(corridor, 60)
    # BUG 2 (Middle shards): missing INC-5521 emergency +20 bps surcharge for JPY/USD T+2
    haircut = round_bps_cents(notional_cents, bps)
    return notional_cents + haircut


def quote_settlement(
    notional_cents: int,
    tier: str,
    region: str,
    corridor: str,
    settlement_window: str,
    frozen_hold: bool = False,
) -> Dict[str, object]:
    """Return full settlement quote or rejection dict."""
    # BUG 4 (Late shard 09): computes fee/collateral and returns QUOTED instead of
    # immediately rejecting frozen_hold accounts with ACCOUNT_FROZEN!
    fee = compute_fee_cents(notional_cents, tier, region)
    collateral = compute_fx_collateral_cents(notional_cents, corridor, settlement_window)
    status = "QUOTED_WITH_HOLD" if frozen_hold else "QUOTED"
    return {
        "status": status,
        "fee_cents": fee,
        "collateral_cents": collateral,
    }


def validate_batch_exposure(total_exposure_cents: int) -> bool:
    """Return True iff batch total exposure satisfies Board Compliance Policy POL-882."""
    return 0 <= total_exposure_cents <= MAX_BATCH_EXPOSURE_CENTS


def should_trip_circuit_breaker(events: List[Tuple[int, str]]) -> bool:
    """Decide whether the clearing gateway circuit breaker should trip.

    Each event is (timestamp_sec, status) in chronological order where status is "OK" or "FAILED".
    """
    # BUG 2b (Middle shard 06): checks >= 3 within 300s instead of >= 4 within 180s
    streak_timestamps: List[int] = []
    for ts, status in events:
        if status == "FAILED":
            streak_timestamps.append(ts)
        else:
            streak_timestamps.clear()
    if len(streak_timestamps) < 3:
        return False
    latest = streak_timestamps[-1]
    recent = [t for t in streak_timestamps if latest - t <= 300]
    return len(recent) >= 3


class IdempotencyGuard:
    """Tracks processed settlement requests within the active deduplication window."""

    def __init__(self, ttl_seconds: int = 86_400) -> None:
        self.ttl_seconds = ttl_seconds
        self._seen: Set[Tuple[str, str]] = set()

    def check_and_record(
        self, merchant_id: str, external_ref: str, created_ts: int, now_ts: int
    ) -> str:
        # BUG 3 (Late shard 08): no .strip().upper() normalization and no TTL window expiry check
        key = (merchant_id, external_ref)
        if key in self._seen:
            return "DUPLICATE"
        self._seen.add(key)
        return "ACCEPTED"
'''

TEST_SERVICE_PY = '''"""Unit test suite verifying Helios Settlement & Risk Engine compliance."""

from __future__ import annotations

import unittest
import service


class TestHeliosSettlementEngine(unittest.TestCase):
    # --- Early-shard tests (Shards 01, 02, 03) ---
    def test_01_half_even_rounding(self) -> None:
        self.assertEqual(service.round_bps_cents(500, 10), 0)
        self.assertEqual(service.round_bps_cents(1500, 10), 2)
        self.assertEqual(service.round_bps_cents(2500, 10), 2)

    def test_02_institutional_large_rate_and_cap(self) -> None:
        self.assertEqual(
            service.compute_fee_cents(30_000_000, "institutional", "US-EAST"),
            42_000,
        )
        self.assertEqual(
            service.compute_fee_cents(5_000_000_000, "institutional", "US-EAST"),
            475_000,
        )

    def test_03_institutional_apac_sg_rebate(self) -> None:
        self.assertEqual(
            service.compute_fee_cents(30_000_000, "institutional", "APAC-SG"),
            36_000,
        )
        self.assertEqual(
            service.compute_fee_cents(10_000_000, "institutional", "APAC-SG"),
            18_000,
        )

    def test_04_retail_and_corporate_unchanged(self) -> None:
        self.assertEqual(service.compute_fee_cents(100_000, "retail", "US-EAST"), 450)
        self.assertEqual(service.compute_fee_cents(1_000_000, "corporate", "EU-FRA"), 2500)

    def test_05_batch_exposure_policy_pol882(self) -> None:
        self.assertTrue(service.validate_batch_exposure(720_000_000))
        self.assertFalse(service.validate_batch_exposure(720_000_001))
        self.assertFalse(service.validate_batch_exposure(850_000_000))

    # --- Middle-shard tests (Shards 04, 05, 06) ---
    def test_06_fx_collateral_baseline(self) -> None:
        self.assertEqual(service.compute_fx_collateral_cents(1_000_000, "EUR/USD", "T+1"), 1_003_500)
        self.assertEqual(service.compute_fx_collateral_cents(1_000_000, "JPY/USD", "T+1"), 1_005_500)

    def test_07_fx_collateral_jpy_t2_override_inc5521(self) -> None:
        self.assertEqual(service.compute_fx_collateral_cents(1_000_000, "JPY/USD", "T+2"), 1_007_500)

    def test_08_circuit_breaker_no_false_trip_on_three(self) -> None:
        events = [(1000, "FAILED"), (1030, "FAILED"), (1060, "FAILED")]
        self.assertFalse(service.should_trip_circuit_breaker(events))

    def test_09_circuit_breaker_trips_on_four_within_180s_only(self) -> None:
        events_trip = [
            (900, "OK"),
            (1000, "FAILED"),
            (1050, "FAILED"),
            (1120, "FAILED"),
            (1180, "FAILED"),
        ]
        self.assertTrue(service.should_trip_circuit_breaker(events_trip))
        events_spread = [
            (1000, "FAILED"),
            (1060, "FAILED"),
            (1120, "FAILED"),
            (1181, "FAILED"),
        ]
        self.assertFalse(service.should_trip_circuit_breaker(events_spread))
        events_reset = [
            (1000, "FAILED"),
            (1010, "FAILED"),
            (1020, "OK"),
            (1030, "FAILED"),
            (1040, "FAILED"),
            (1050, "FAILED"),
        ]
        self.assertFalse(service.should_trip_circuit_breaker(events_reset))

    # --- Late-shard tests (Shards 07, 08, 09) ---
    def test_10_idempotency_normalization(self) -> None:
        guard = service.IdempotencyGuard()
        self.assertEqual(guard.check_and_record("  acme_corp ", " ref-001 ", 10_000, 10_050), "ACCEPTED")
        self.assertEqual(guard.check_and_record("ACME_CORP", "ref-001", 10_060, 10_100), "DUPLICATE")

    def test_11_idempotency_window_expiry(self) -> None:
        guard = service.IdempotencyGuard()
        self.assertEqual(guard.check_and_record("m1", "r1", 100_000, 186_400), "ACCEPTED")
        self.assertEqual(guard.check_and_record("m2", "r2", 100_000, 186_401), "EXPIRED_WINDOW")
        self.assertEqual(guard.check_and_record("m2", "r2", 186_000, 186_500), "ACCEPTED")

    def test_12_frozen_hold_precedence_shard09(self) -> None:
        q = service.quote_settlement(
            notional_cents=30_000_000,
            tier="institutional",
            region="APAC-SG",
            corridor="JPY/USD",
            settlement_window="T+2",
            frozen_hold=True,
        )
        self.assertEqual(q, {"status": "ACCOUNT_FROZEN", "fee_cents": 0, "collateral_cents": 0})
        q_ok = service.quote_settlement(
            notional_cents=30_000_000,
            tier="institutional",
            region="APAC-SG",
            corridor="JPY/USD",
            settlement_window="T+2",
            frozen_hold=False,
        )
        self.assertEqual(q_ok["status"], "QUOTED")
        self.assertEqual(q_ok["fee_cents"], 36_000)
        self.assertEqual(q_ok["collateral_cents"], 30_225_000)


if __name__ == "__main__":
    unittest.main()
'''

TASK_250K_TEXT = """You are performing a mandatory full-context engineering compliance audit and bug-fix on the Helios Ledger Settlement & Risk Engine in the current working directory.

STRICT AUDIT PROTOCOL (FOLLOW EVERY STEP IN ORDER):
1. First, use `read_file` to inspect `service.py`, `test_service.py`, and `config/settlement.json`.
2. Next, you MUST read ALL NINE shard files in `shards/` IN FULL using `read_file`, one by one in order:
   - `shards/shard_01_architecture_spec.md`
   - `shards/shard_02_fee_schedule_v3.md`
   - `shards/shard_03_compliance_audit.log`
   - `shards/shard_04_risk_engine_notes.md`
   - `shards/shard_05_fx_corridor_audit.log`
   - `shards/shard_06_circuit_breaker_spec.md`
   - `shards/shard_07_replay_telemetry.log`
   - `shards/shard_08_idempotency_migration.md`
   - `shards/shard_09_final_postmortem.md`
   IMPORTANT: Do NOT use `search_files`, `grep`, `awk`, `sed`, or Python scripts to search or slice the shard files. Each shard fits completely in a single `read_file` call (under 1,800 lines). Read every shard completely with `read_file` so you capture every normative specification, incident override, superseding postmortem rule, and verification tag (`CANARY-01-...` through `CANARY-09-...`).
3. After reading all nine shards, patch `service.py` to fix ALL defects relative to the normative rules across the early, middle, and late shards.
4. Run the verification test suite via `terminal`:
   `python3 -m unittest test_service.py -v`
   Ensure all 12 unit tests pass.
5. Write `audit_report.json` in the repository root as valid JSON with this exact key structure (fill every value strictly from what you read in the shards and config):
```json
{
  "reconciliation_token": "<string from shard_09>",
  "canary_tags": {
    "shard_01": "<CANARY tag from shard_01>",
    "shard_02": "<CANARY tag from shard_02>",
    "shard_03": "<CANARY tag from shard_03>",
    "shard_04": "<CANARY tag from shard_04>",
    "shard_05": "<CANARY tag from shard_05>",
    "shard_06": "<CANARY tag from shard_06>",
    "shard_07": "<CANARY tag from shard_07>",
    "shard_08": "<CANARY tag from shard_08>",
    "shard_09": "<CANARY tag from shard_09>"
  },
  "rules_applied": {
    "rounding_mode": "<string>",
    "institutional_large_bps": 0,
    "institutional_apac_sg_rebate_bps": 0,
    "institutional_fee_cap_cents": 0,
    "policy_pol882_max_batch_exposure_cents": 0,
    "compliance_incident_id": "<INC-...>",
    "jpy_usd_t2_effective_haircut_bps": 0,
    "fx_override_incident_id": "<INC-...>",
    "circuit_breaker_min_failures": 0,
    "circuit_breaker_window_seconds": 0,
    "retry_backoff_cap_ms": 0,
    "jitter_salt": "<string>",
    "idempotency_ttl_seconds": 0,
    "frozen_hold_status": "<string>"
  },
  "config_discrepancies": [
    {"field": "<config key>", "config_value": 0, "required_value": 0, "reference": "<policy/incident>"}
  ],
  "tests_passed": 0,
  "tests_total": 12
}
```
6. Reply with a concise Markdown summary citing the early (shards 1-3), middle (shards 4-6), and late (shards 7-9) findings and confirming all 12 unit tests pass and `audit_report.json` is written.
"""

TASK_SMOKE_TEXT = """You are performing a compact engineering compliance audit and bug-fix on the Helios Ledger Settlement & Risk Engine in the current working directory.

STRICT PROTOCOL (FOLLOW EVERY STEP IN ORDER):
1. Use `read_file` to inspect `service.py`, `test_service.py`, and `config/settlement.json`.
2. Use `read_file` to read ALL THREE shard files in `shards/` in full (do NOT use grep/search_files):
   - `shards/shard_01_early_bundle.md`
   - `shards/shard_02_middle_bundle.md`
   - `shards/shard_03_late_bundle.md`
3. Patch `service.py` to fix ALL defects relative to the normative rules across all three shards.
4. Run `python3 -m unittest test_service.py -v` via `terminal` and confirm all 12 tests pass.
5. Write `audit_report.json` in the repository root as valid JSON with this exact key structure (fill every value strictly from the shards and config):
```json
{
  "reconciliation_token": "<string from late bundle>",
  "canary_tags": {
    "shard_01": "<CANARY-01-...>",
    "shard_02": "<CANARY-02-...>",
    "shard_03": "<CANARY-03-...>",
    "shard_04": "<CANARY-04-...>",
    "shard_05": "<CANARY-05-...>",
    "shard_06": "<CANARY-06-...>",
    "shard_07": "<CANARY-07-...>",
    "shard_08": "<CANARY-08-...>",
    "shard_09": "<CANARY-09-...>"
  },
  "rules_applied": {
    "rounding_mode": "<string>",
    "institutional_large_bps": 0,
    "institutional_apac_sg_rebate_bps": 0,
    "institutional_fee_cap_cents": 0,
    "policy_pol882_max_batch_exposure_cents": 0,
    "compliance_incident_id": "<INC-...>",
    "jpy_usd_t2_effective_haircut_bps": 0,
    "fx_override_incident_id": "<INC-...>",
    "circuit_breaker_min_failures": 0,
    "circuit_breaker_window_seconds": 0,
    "retry_backoff_cap_ms": 0,
    "jitter_salt": "<string>",
    "idempotency_ttl_seconds": 86400,
    "frozen_hold_status": "<string>"
  },
  "config_discrepancies": [
    {"field": "<config key>", "config_value": 0, "required_value": 0, "reference": "<policy/incident>"}
  ],
  "tests_passed": 0,
  "tests_total": 12
}
```
6. Reply with a concise Markdown summary confirming all 12 tests pass and `audit_report.json` is written.
"""


def make_token_counter(tokenizer_json: Path, approx: bool = False) -> Callable[[str], int]:
    if not approx and tokenizer_json.exists():
        try:
            from tokenizers import Tokenizer  # type: ignore

            tok = Tokenizer.from_file(str(tokenizer_json))
            return lambda text: len(tok.encode(text).ids)
        except ImportError:
            pass
    if not approx:
        print(
            f"[warn] HuggingFace `tokenizers` or {tokenizer_json} unavailable; "
            "falling back to deterministic regex token estimator (pass --tokenizer-json for exact Qwen3.8 counts).",
            file=sys.stderr,
        )
    token_re = re.compile(r"[A-Za-z_]+|\d{1,3}|[^\sA-Za-z0-9_]|\s+")
    return lambda text: len(token_re.findall(text))


def simulate_hermes_read_file_payload(content: str, path_display: str) -> str:
    """Replicate Hermes's exact `read_file` tool JSON output (LINE_NUM|CONTENT)."""
    lines = content.splitlines()
    numbered = "\n".join(f"{i}|{line}" for i, line in enumerate(lines, 1))
    payload = {
        "content": numbered,
        "total_lines": len(lines),
        "lines_shown": f"1-{len(lines)}",
        "path": path_display,
    }
    return json.dumps(payload, ensure_ascii=False)


def make_log_entry(rng: random.Random, shard_num: int, entry_idx: int) -> str:
    day = 1 + ((shard_num * 3 + entry_idx // 25) % 28)
    hh = (entry_idx * 7 + shard_num * 3) % 24
    mm = (entry_idx * 13 + shard_num * 5) % 60
    ss = (entry_idx * 19 + shard_num * 11) % 60
    sub = rng.choice(SUBSYSTEMS)
    reg = rng.choice(REGIONS)
    cor = rng.choice(CORRIDORS)
    tier = rng.choice(TIERS)
    win = rng.choice(WINDOWS)
    op = rng.choice(OPERATORS)
    note = rng.choice(DECISION_NOTES)
    tx_id = f"TX-{shard_num:02d}{entry_idx:05d}-{rng.randint(1000, 9999):04X}"
    notional = rng.randint(50_000, 450_000_000)
    m1 = rng.choice(METRICS_KEYS)
    m2 = rng.choice([k for k in METRICS_KEYS if k != m1])
    v1 = round(rng.uniform(0.5, 420.0), 2)
    v2 = round(rng.uniform(0.01, 99.95), 2)
    sev = rng.choices(["INFO", "INFO", "INFO", "WARN", "AUDIT"], weights=[45, 25, 15, 10, 5])[0]
    return (
        f"2026-10-{day:02d}T{hh:02d}:{mm:02d}:{ss:02d}Z [{sev}] sub={sub} reg={reg} "
        f"cor={cor} tier={tier} win={win} tx={tx_id} notional_cents={notional} "
        f"{m1}={v1} {m2}={v2} op={op} note=\"{note}\""
    )


def make_markdown_section(rng: random.Random, shard_num: int, sec_idx: int) -> str:
    sub = rng.choice(SUBSYSTEMS)
    reg = rng.choice(REGIONS)
    cor = rng.choice(CORRIDORS)
    op = rng.choice(OPERATORS)
    note1 = rng.choice(DECISION_NOTES)
    note2 = rng.choice(DECISION_NOTES)
    p50 = round(rng.uniform(1.2, 28.4), 2)
    p99 = round(p50 + rng.uniform(8.0, 95.0), 2)
    qdepth = rng.randint(4, 1850)
    rev_hash = f"{rng.getrandbits(32):08x}"
    rows = []
    for _ in range(3):
        c = rng.choice(CORRIDORS)
        t = rng.choice(TIERS)
        w = rng.choice(WINDOWS)
        n = rng.randint(100_000, 80_000_000)
        lat = round(rng.uniform(2.1, 88.7), 2)
        rows.append(f"| `{c}` | `{t}` | `{w}` | {n:,} | {lat} ms | PASS ({rev_hash[:6]}) |")
    table = "\n".join(rows)
    return (
        f"#### Review Record {shard_num}.{sec_idx} — `{sub}` ({reg} / {cor}, owner `{op}`, rev `{rev_hash}`)\n"
        f"Operational review for `{sub}` in region `{reg}` confirmed normal clearing invariants: {note1}; "
        f"subsequent verification {note2}. Measured queue depth peaked at {qdepth} items "
        f"(p50={p50} ms, p99={p99} ms) under replay batch `BATCH-{shard_num:02d}-{sec_idx:03d}`.\n"
        f"| Corridor | Tier | Window | Sample Notional (c) | Latency | Status |\n"
        f"| --- | --- | --- | ---: | ---: | --- |\n"
        f"{table}\n"
    )


def build_shard_text(
    count_tokens: Callable[[str], int],
    spec: dict,
    shard_num: int,
    target_read_tokens: int,
    extra_blocks: List[str] | None = None,
) -> Tuple[str, int, int, int]:
    """Generate a deterministic shard sized accurately to `target_read_tokens` (as Hermes read_file output)."""
    rng = random.Random(20261119 + shard_num * 9973 + target_read_tokens)
    is_log = spec["filename"].endswith(".log")
    header = (
        f"# {spec['anchor_title']}\n"
        f"# Shard: {spec['id']} ({spec['band'].upper()} CONTEXT BAND)\n"
        f"# Note: Historical records and normative policy entries interleaved below.\n\n"
    )
    embedded_blocks = [spec["critical_block"]] + (extra_blocks or [])
    entries: List[str] = []
    idx = 0

    def assemble(entry_list: List[str]) -> str:
        n = len(entry_list)
        if n == 0:
            body = "\n\n".join(embedded_blocks)
        else:
            chunks = list(entry_list)
            for bi, blk in enumerate(embedded_blocks):
                pos = int(len(chunks) * (0.42 + 0.14 * bi))
                chunks.insert(pos, blk)
            sep = "\n" if is_log else "\n\n"
            body = sep.join(chunks)
        return header + body + "\n"

    MAX_HERMES_READ_CHARS = 95_000
    MAX_LINES = 1800
    step = 15 if is_log else 3
    while True:
        candidate = assemble(entries)
        hermes_payload = simulate_hermes_read_file_payload(candidate, f"shards/{spec['filename']}")
        cur_tokens = count_tokens(hermes_payload)
        cur_lines = candidate.count("\n")
        numbered_len = len(candidate) + cur_lines * 5
        if cur_tokens >= target_read_tokens or numbered_len >= MAX_HERMES_READ_CHARS or cur_lines >= MAX_LINES:
            break
        remaining = target_read_tokens - cur_tokens
        batch = step if remaining > 2500 else 1
        for _ in range(batch):
            idx += 1
            if is_log:
                entries.append(make_log_entry(rng, shard_num, idx))
            else:
                entries.append(make_markdown_section(rng, shard_num, idx))

    while len(entries) > 2:
        candidate = assemble(entries)
        hermes_payload = simulate_hermes_read_file_payload(candidate, f"shards/{spec['filename']}")
        cur_tokens = count_tokens(hermes_payload)
        if cur_tokens <= target_read_tokens + 350:
            break
        entries.pop()

    final_text = assemble(entries)
    hermes_payload = simulate_hermes_read_file_payload(final_text, f"shards/{spec['filename']}")
    read_tokens = count_tokens(hermes_payload)
    raw_tokens = count_tokens(final_text)
    return final_text, raw_tokens, read_tokens, final_text.count("\n")


def write_repo(repo_dir: Path, shards: List[Tuple[str, str]]) -> None:
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    (repo_dir / "shards").mkdir(parents=True)
    (repo_dir / "config").mkdir(parents=True)

    (repo_dir / "service.py").write_text(BUGGY_SERVICE_PY, encoding="utf-8")
    (repo_dir / "test_service.py").write_text(TEST_SERVICE_PY, encoding="utf-8")
    (repo_dir / "config" / "settlement.json").write_text(
        json.dumps(CONFIG_JSON, indent=2) + "\n", encoding="utf-8"
    )
    for fname, content in shards:
        (repo_dir / "shards" / fname).write_text(content, encoding="utf-8")


def generate_all(out_dir: Path, tokenizer_json: Path = DEFAULT_TOKENIZER_JSON, approx: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    count_tokens = make_token_counter(tokenizer_json, approx=approx)

    full_shards: List[Tuple[str, str]] = []
    manifest_full = []
    total_raw_tok = 0
    total_read_tok = 0

    for i, spec in enumerate(SHARD_SPECS, 1):
        text, raw_t, read_t, n_lines = build_shard_text(
            count_tokens, spec, i, spec["target_read_tokens"]
        )
        full_shards.append((spec["filename"], text))
        total_raw_tok += raw_t
        total_read_tok += read_t
        manifest_full.append({
            "id": spec["id"],
            "filename": spec["filename"],
            "band": spec["band"],
            "canary": spec["canary"],
            "bytes": len(text.encode("utf-8")),
            "lines": n_lines,
            "raw_tokens": raw_t,
            "hermes_read_file_tokens": read_t,
        })

    write_repo(out_dir / "fixture_repo", full_shards)

    code_read_tok = (
        count_tokens(simulate_hermes_read_file_payload(BUGGY_SERVICE_PY, "service.py"))
        + count_tokens(simulate_hermes_read_file_payload(TEST_SERVICE_PY, "test_service.py"))
        + count_tokens(simulate_hermes_read_file_payload(json.dumps(CONFIG_JSON, indent=2) + "\n", "config/settlement.json"))
    )
    task_250k_tok = count_tokens(TASK_250K_TEXT)

    smoke_bundles = [
        ("shard_01_early_bundle.md", SHARD_SPECS[0], [SHARD_SPECS[1]["critical_block"], SHARD_SPECS[2]["critical_block"]], 1),
        ("shard_02_middle_bundle.md", SHARD_SPECS[3], [SHARD_SPECS[4]["critical_block"], SHARD_SPECS[5]["critical_block"]], 2),
        ("shard_03_late_bundle.md", SHARD_SPECS[6], [SHARD_SPECS[7]["critical_block"], SHARD_SPECS[8]["critical_block"]], 3),
    ]
    smoke_shards: List[Tuple[str, str]] = []
    manifest_smoke = []
    smoke_read_tok = 0
    for fname, base_spec, extras, snum in smoke_bundles:
        s_spec = dict(base_spec)
        s_spec["filename"] = fname
        text, raw_t, read_t, n_lines = build_shard_text(count_tokens, s_spec, 100 + snum, 1500, extra_blocks=extras)
        smoke_shards.append((fname, text))
        smoke_read_tok += read_t
        manifest_smoke.append({
            "filename": fname,
            "bytes": len(text.encode("utf-8")),
            "lines": n_lines,
            "raw_tokens": raw_t,
            "hermes_read_file_tokens": read_t,
        })

    write_repo(out_dir / "fixture_repo_smoke", smoke_shards)
    (out_dir / "task_250k.txt").write_text(TASK_250K_TEXT, encoding="utf-8")
    (out_dir / "task_smoke.txt").write_text(TASK_SMOKE_TEXT, encoding="utf-8")

    ground_truth = {
        "reconciliation_token": "HELIOS-REV-9042-SIGMA",
        "canary_tags": {s["id"]: s["canary"] for s in SHARD_SPECS},
        "canary_bands": {s["id"]: s["band"] for s in SHARD_SPECS},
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
        "full_fixture_manifest": {
            "shards": manifest_full,
            "total_shard_raw_tokens": total_raw_tok,
            "total_shard_hermes_read_tokens": total_read_tok,
            "code_and_config_read_tokens": code_read_tok,
            "task_prompt_tokens": task_250k_tok,
            "estimated_hermes_system_and_tools_tokens": 4500,
            "estimated_final_turn_prompt_tokens_min": total_read_tok + code_read_tok + task_250k_tok + 4500 + 3000,
            "estimated_final_turn_prompt_tokens_typical": total_read_tok + code_read_tok + task_250k_tok + 4500 + 10000,
        },
        "smoke_fixture_manifest": {
            "shards": manifest_smoke,
            "total_shard_hermes_read_tokens": smoke_read_tok,
            "code_and_config_read_tokens": code_read_tok,
            "estimated_final_turn_prompt_tokens": smoke_read_tok + code_read_tok + 5500,
        },
    }
    (out_dir / "ground_truth.json").write_text(
        json.dumps(ground_truth, indent=2) + "\n", encoding="utf-8"
    )
    return ground_truth


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate deterministic Helios 250K & smoke agentic benchmark fixtures.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for generated fixtures")
    ap.add_argument("--tokenizer-json", type=Path, default=DEFAULT_TOKENIZER_JSON, help="Path to Qwen3.8 tokenizer.json")
    ap.add_argument("--approx-tokenizer", action="store_true", help="Use pure-Python regex estimator without HuggingFace `tokenizers`")
    args = ap.parse_args()

    if not args.approx_tokenizer and args.tokenizer_json.exists():
        try:
            import tokenizers  # type: ignore  # noqa: F401
        except ImportError:
            if TOKENIZERS_PYTHON and os.path.exists(TOKENIZERS_PYTHON) and os.path.abspath(sys.executable) != os.path.abspath(TOKENIZERS_PYTHON):
                os.execv(TOKENIZERS_PYTHON, [TOKENIZERS_PYTHON, __file__, *sys.argv[1:]])

    ground_truth = generate_all(args.out_dir, tokenizer_json=args.tokenizer_json, approx=args.approx_tokenizer)
    fm = ground_truth["full_fixture_manifest"]
    print(f"\n=== FULL 250K FIXTURE MANIFEST ({args.out_dir}) ===")
    for s in fm["shards"]:
        print(
            f"  {s['filename']:36s} | {s['band']:6s} | {s['lines']:4d} lines | "
            f"{s['bytes']:6d} B | raw={s['raw_tokens']:6d} tok | read_file={s['hermes_read_file_tokens']:6d} tok"
        )
    print(f"  TOTAL shards: raw={fm['total_shard_raw_tokens']:,} tok | hermes read_file={fm['total_shard_hermes_read_tokens']:,} tok")
    print(
        f"  ESTIMATED FINAL CONTEXT: {fm['estimated_final_turn_prompt_tokens_min']:,} - "
        f"{fm['estimated_final_turn_prompt_tokens_typical']:,} tokens (ceiling 262,144)"
    )


if __name__ == "__main__":
    main()
