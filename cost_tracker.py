"""Records what each pipeline phase cost, from token counts and, when an admin key is
set, from the account balance before and after.

Token counts come from each batch result's usage field and are priced with the constants
below, one row per phase in phase_cost_log. With ANTHROPIC_ADMIN_KEY set, the admin API
balance is also read before and after each phase, which gives the exact cost without
pricing constants; those readings go to balance_snapshots.

    acc = CostAccumulator(run_id, model)
    for result in batch_results:
        acc.add_result(result)
    acc.flush(phase_name)
    print_phase_summary(run_id)
"""

import os
import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:
    import httpx as _httpx

    _HAS_HTTPX = True
except ImportError:
    _HAS_HTTPX = False

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "patents.db"


# Admin-key balance polling

# Module-level cache: once we discover the working endpoint + header, we reuse
# them for the rest of the process lifetime (avoids repeated 404 probing).
_working_endpoint: Optional[str] = None
_working_header: Optional[str] = None  # "x-api-key" | "anthropic-admin-key"

# Candidates tried in order.  Anthropic hasn't published the admin endpoint
# publicly, so we probe all plausible paths and cache the first that works.
_CANDIDATE_ENDPOINTS = [
    "https://api.anthropic.com/v1/organizations/credits/balance",
    "https://api.anthropic.com/v1/credits/balance",
    "https://api.anthropic.com/v1/billing/credits/balance",
    "https://api.anthropic.com/v1/organization/credits/balance",
    "https://api.anthropic.com/v1/usage/credits",
]
_CANDIDATE_HEADERS = ["anthropic-admin-key", "x-api-key"]


def _try_balance_request(url: str, header_name: str, admin_key: str) -> Optional[float]:
    """
    Try one (url, header) combination.  Returns USD balance float on success,
    None on any error (404, auth failure, unexpected JSON shape, network error).
    Uses httpx (bundled with the Anthropic SDK) so SSL certs work on macOS.
    """
    if not _HAS_HTTPX:
        return None
    try:
        resp = _httpx.get(
            url,
            headers={
                header_name: admin_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            timeout=10,
        )
        if resp.status_code != 200:
            return None
        body = resp.json()
        # balance may be int cents or float dollars, at the top or under credits or data
        balance = None
        if "balance" in body:
            balance = body["balance"]
        elif "credits" in body and isinstance(body["credits"], dict):
            balance = body["credits"].get("balance")
        elif "data" in body and isinstance(body["data"], dict):
            balance = body["data"].get("balance")

        if balance is None:
            return None

        balance = float(balance)
        if balance > 10_000:  # looks like cents, not dollars
            balance /= 100.0
        return round(balance, 4)
    except (_httpx.HTTPError, ValueError, TypeError, AttributeError, KeyError):
        return None


def get_credit_balance() -> Optional[float]:
    """Reads the current credit balance in USD from the Anthropic admin API.

    Needs ANTHROPIC_ADMIN_KEY. Returns None if the key is missing, every endpoint fails,
    or the response is not recognized. The result is not cached, so call it once before
    and once after a phase and take the difference.
    """
    global _working_endpoint, _working_header

    admin_key = os.environ.get("ANTHROPIC_ADMIN_KEY", "").strip()
    if not admin_key:
        return None

    # Fast path: reuse the already-discovered working endpoint
    if _working_endpoint and _working_header:
        result = _try_balance_request(_working_endpoint, _working_header, admin_key)
        if result is not None:
            return result
        # the endpoint stopped working, so rediscover it
        _working_endpoint = None
        _working_header = None

    # Discovery: try every combination until one succeeds
    for url in _CANDIDATE_ENDPOINTS:
        for hdr in _CANDIDATE_HEADERS:
            result = _try_balance_request(url, hdr, admin_key)
            if result is not None:
                _working_endpoint = url
                _working_header = hdr
                print(
                    f"  [cost] Admin balance endpoint discovered: {url}  header={hdr}"
                )
                return result

    # every probe failed; return None and the caller falls back to token counts
    return None


# Pricing constants (token-based fallback)

# Batch API pricing (per million tokens, 50% discount already applied)
# Source: https://anthropic.com/pricing
BATCH_PRICING = {
    # Haiku output price calibrated on run 20260603_193858 (estimated $27.51, actual about $17)
    "claude-haiku-4-5-20251001": {"input": 0.40, "output": 1.25},
    "claude-haiku-4-5": {"input": 0.40, "output": 1.25},
    # Sonnet 4.5/4.6
    "claude-sonnet-4-6": {"input": 1.50, "output": 7.50},
    "claude-sonnet-4-5": {"input": 1.50, "output": 7.50},
    # Opus 4.5/4.6
    "claude-opus-4-6": {"input": 7.50, "output": 37.50},
    "claude-opus-4-5": {"input": 7.50, "output": 37.50},
    # Fallback
    "default": {"input": 1.50, "output": 7.50},
}


def _get_pricing(model: str) -> dict:
    """Return batch pricing dict for a model, falling back to default."""
    # Try exact match, then prefix match
    if model in BATCH_PRICING:
        return BATCH_PRICING[model]
    for key in BATCH_PRICING:
        if model.startswith(key) or key.startswith(model):
            return BATCH_PRICING[key]
    return BATCH_PRICING["default"]


def tokens_to_usd(input_tokens: int, output_tokens: int, model: str) -> float:
    """Convert token counts to USD using batch pricing."""
    p = _get_pricing(model)
    cost = (input_tokens * p["input"] + output_tokens * p["output"]) / 1_000_000
    return round(cost, 6)


class CostAccumulator:
    """
    Accumulates token counts across all results in a batch phase,
    then flushes a single row to phase_cost_log.
    """

    def __init__(self, run_id: str, model: str):
        self.run_id = run_id
        self.model = model
        self.input_tokens = 0
        self.output_tokens = 0
        self.n_requests = 0
        self.n_errors = 0

    def add_result(self, result) -> None:
        """
        Add a BetaMessageBatchIndividualResponse (SDK object).
        Extracts usage from result.result.message.usage if present.
        """
        self.n_requests += 1
        try:
            msg = result.result.message
            self.input_tokens += msg.usage.input_tokens
            self.output_tokens += msg.usage.output_tokens
        except AttributeError:
            # errored or empty result, no usage
            self.n_errors += 1

    def add_usage_dict(self, input_tokens: int, output_tokens: int) -> None:
        """Add usage from a plain dict (for non-SDK callers)."""
        self.n_requests += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    def cost_usd(self) -> float:
        return tokens_to_usd(self.input_tokens, self.output_tokens, self.model)

    def flush(self, phase: str) -> dict:
        """
        Write accumulated totals to phase_cost_log.
        Returns a summary dict.
        """
        cost = self.cost_usd()
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """
            INSERT INTO phase_cost_log
            (run_id, phase, model, input_tokens, output_tokens,
             cost_usd, n_requests, n_errors, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.run_id,
                phase,
                self.model,
                self.input_tokens,
                self.output_tokens,
                cost,
                self.n_requests,
                self.n_errors,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        conn.close()

        return {
            "phase": phase,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": cost,
            "n_requests": self.n_requests,
            "n_errors": self.n_errors,
        }


# Balance snapshot shim (kept for API compatibility with the spec)


def record_balance(run_id: str, phase: str, timing: str, balance_usd: float) -> None:
    """Records a balance snapshot. Standard API keys cannot read the balance, so callers
    may pass None.
    """
    if balance_usd is None:
        return
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO balance_snapshots (run_id, phase, timing, balance_usd, recorded_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (run_id, phase, timing, balance_usd, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    conn.close()


def record_manual_balance(
    run_id: str, phase: str, timing: str, balance_usd: float
) -> None:
    """
    Record a manually-entered balance snapshot (read from console.anthropic.com).
    timing: 'BEFORE' or 'AFTER'
    Exact cost = BEFORE - AFTER, written by get_run_cost_manual().
    """
    record_balance(run_id, phase, timing, balance_usd)
    print(
        f"  [cost] Recorded balance {timing}: ${balance_usd:.4f} (run={run_id}, phase={phase})"
    )


def prompt_balance(label: str) -> Optional[float]:
    """Asks the user to read the balance from console.anthropic.com and type it in.
    Returns a float, or None if skipped.
    """
    try:
        raw = input(
            f"\n  >>> Open console.anthropic.com and enter your current balance ({label}): $"
        ).strip()
        if not raw:
            return None
        return round(float(raw.replace(",", "")), 4)
    except (ValueError, EOFError):
        return None


def get_run_cost_manual(run_id: str) -> Optional[float]:
    """
    Returns exact run cost from manual balance snapshots (BEFORE - AFTER),
    or None if snapshots are incomplete.
    """
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT timing, balance_usd FROM balance_snapshots WHERE run_id=? AND phase='RUN'",
        (run_id,),
    ).fetchall()
    conn.close()
    snaps = {r[0]: r[1] for r in rows}
    if "BEFORE" in snaps and "AFTER" in snaps:
        return round(snaps["BEFORE"] - snaps["AFTER"], 4)
    return None


# Query helpers


def get_run_cost(run_id: str) -> dict:
    """Return total cost and per-phase breakdown for a run."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        """
        SELECT phase, model, input_tokens, output_tokens,
               cost_usd, n_requests, n_errors, recorded_at
        FROM phase_cost_log
        WHERE run_id = ?
        ORDER BY recorded_at
        """,
        (run_id,),
    ).fetchall()
    conn.close()

    by_phase = []
    total = 0.0
    for phase, model, inp, out, cost, n_req, n_err, _ts in rows:
        by_phase.append(
            {
                "phase": phase,
                "model": model,
                "input_tokens": inp,
                "output_tokens": out,
                "cost_usd": cost,
                "n_requests": n_req,
                "n_errors": n_err,
            }
        )
        total += cost

    return {
        "run_id": run_id,
        "total_cost_usd": round(total, 4),
        "by_phase": by_phase,
    }


def get_phase_cost(run_id: str, phase: str) -> Optional[float]:
    """Return cost of a specific phase, or None if not recorded."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT cost_usd FROM phase_cost_log WHERE run_id=? AND phase=?",
        (run_id, phase),
    ).fetchone()
    conn.close()
    return row[0] if row else None


def print_phase_summary(run_id: str, phase: Optional[str] = None) -> None:
    """Print current cost table for a run after a phase completes."""
    report = get_run_cost(run_id)

    print(f"\n{'=' * 62}")
    if phase:
        cost = get_phase_cost(run_id, phase)
        if cost is not None:
            print(f"PHASE COMPLETE: {phase}  (cost: ${cost:.4f})")
    print(f"{'-' * 62}")
    print(f"  {'Phase':<30} {'Requests':>8} {'In-tok':>8} {'Out-tok':>7} {'Cost':>8}")
    print(f"  {'-' * 30} {'-' * 8} {'-' * 8} {'-' * 7} {'-' * 8}")
    for p in report["by_phase"]:
        err_flag = f" [{p['n_errors']} err]" if p["n_errors"] else ""
        print(
            f"  {p['phase']:<30} {p['n_requests']:>8,} "
            f"{p['input_tokens']:>8,} {p['output_tokens']:>7,} "
            f"${p['cost_usd']:>7.4f}{err_flag}"
        )
    print(f"  {'-' * 30} {'-' * 8} {'-' * 8} {'-' * 7} {'-' * 8}")
    total_inp = sum(p["input_tokens"] for p in report["by_phase"])
    total_out = sum(p["output_tokens"] for p in report["by_phase"])
    print(
        f"  {'TOTAL':<30} {sum(p['n_requests'] for p in report['by_phase']):>8,} "
        f"{total_inp:>8,} {total_out:>7,} "
        f"${report['total_cost_usd']:>7.4f}"
    )
    print(f"{'=' * 62}\n")


def generate_cost_report(run_id: str) -> dict:
    """Generate full cost report, save to run archive, print table."""
    report = get_run_cost(run_id)

    report_path = BASE / f"outputs/runs/{run_id}/cost_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(report_path, "w"), indent=2)

    print_phase_summary(run_id)
    print(f"  Cost report saved: {report_path}")

    return report


def print_all_runs() -> None:
    """Print cost summary for all runs that have phase_cost_log entries."""
    conn = sqlite3.connect(DB_PATH)
    runs = conn.execute(
        """
        SELECT run_id, MIN(recorded_at) as started,
               SUM(cost_usd) as total, COUNT(DISTINCT phase) as phases
        FROM phase_cost_log
        GROUP BY run_id
        ORDER BY started DESC
        """
    ).fetchall()
    conn.close()

    if not runs:
        print("No cost data recorded yet.")
        return

    print(f"\n{'Run ID':<26} {'Started':<22} {'Phases':>6} {'Total Cost':>12}")
    print("-" * 70)
    for run_id, started, total, phases in runs:
        print(f"{run_id:<26} {started[:19]:<22} {phases:>6} ${total:>11.4f}")
    print()
