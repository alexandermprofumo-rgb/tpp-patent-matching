#!/usr/bin/env python3
"""Checks the result cache by running the same needs live and then from cache and
comparing every field.

The first run clears the checkpoint and writes fresh cache entries, and the second
should be served entirely from cache. A field that differs for the same patent and need
points to a cache reconstruction bug.

    python differential_test.py --needs WHO-TPP-046 WHO-TPP-031 [--patents-only]
"""

import json
import os
import subprocess
import sys
import shutil
from pathlib import Path

PIPELINE_DIR = Path(__file__).parent
RUNNER = PIPELINE_DIR / "step10_runner.py"


def run_pipeline(needs: list[str], extra_args: list[str], label: str) -> dict:
    """Run the pipeline and return full_run_results.json as dict."""
    cmd = [
        sys.executable,
        str(RUNNER),
        "--needs",
        *needs,
        "--defer-step8",
        *extra_args,
    ]
    env = os.environ.copy()
    print(f"\n[DIFF] {label}: {' '.join(cmd[-6:])}")
    result = subprocess.run(
        cmd, capture_output=True, text=True, cwd=str(PIPELINE_DIR), env=env
    )
    if result.returncode != 0:
        print("  STDERR (last 60 lines):")
        for line in result.stderr.splitlines()[-60:]:
            print(f"    {line}")
        raise RuntimeError(
            f"Pipeline run '{label}' failed with code {result.returncode}"
        )
    out_path = PIPELINE_DIR / "outputs" / "full_run_results.json"
    if not out_path.exists():
        raise RuntimeError(f"full_run_results.json not found after run '{label}'")
    return json.loads(out_path.read_text())


def extract_pairs(run_data: dict) -> dict[tuple, dict]:
    """Builds one comparison dict per need and patent pair from full_run_results.

    full_run_results.json holds a flat list of per-patent rows under ai_verdicts, whose
    fields match the live and cached s5 to s7 outputs.
    """
    pairs = {}
    for row in run_data.get("ai_verdicts", []):
        key = (row["need_id"], row["patent_id"])
        pairs[key] = {
            "s5_verdict": row.get("tier2_verdict"),
            "s5_coverage_pct": row.get("coverage_pct"),
            "s5_n_req": row.get("n_requirements"),
            "s5_n_cov": row.get("n_covered"),
            "s6_overall": row.get("constraint_overall"),
            "s6_violations": row.get("hard_violation_count"),
            "s7_match": row.get("technical_match"),
            "s7_eq": row.get("evidence_quality"),
            "s7_conf": row.get("confidence"),
        }
    return pairs


def compare_runs(run1: dict, run2: dict) -> list[str]:
    pairs1 = extract_pairs(run1)
    pairs2 = extract_pairs(run2)

    diffs = []
    all_keys = sorted(set(pairs1) | set(pairs2))
    for key in all_keys:
        nid, pid = key
        if key not in pairs1:
            diffs.append(
                f"[{nid}/{pid}] present in Run 2 (cache) but missing in Run 1 (live)"
            )
            continue
        if key not in pairs2:
            diffs.append(
                f"[{nid}/{pid}] present in Run 1 (live) but missing in Run 2 (cache)"
            )
            continue
        p1, p2 = pairs1[key], pairs2[key]
        for field, v1, v2 in [(f, p1.get(f), p2.get(f)) for f in p1]:
            if v1 != v2:
                diffs.append(f"[{nid}/{pid}] field={field!r} live={v1!r} cache={v2!r}")
    return diffs


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--needs", nargs="+", default=["WHO-TPP-046", "WHO-TPP-031"])
    parser.add_argument(
        "--no-publications",
        action="store_true",
        help="Pass --no-publications to the runner (patents only)",
    )
    args = parser.parse_args()

    extra = []
    if args.no_publications:
        extra.append("--no-publications")

    print("\n" + "=" * 60)
    print("DIFFERENTIAL TEST")
    print("=" * 60)

    run1_data = run_pipeline(args.needs, extra + ["--clear-checkpoint"], "Run 1 (live)")
    # Backup the full_run_results so Run 2 doesn't overwrite it
    run1_backup = PIPELINE_DIR / "outputs" / "_diff_run1.json"
    shutil.copy(PIPELINE_DIR / "outputs" / "full_run_results.json", run1_backup)

    # Run 2 repeats the same needs and should be served from cache
    run2_data = run_pipeline(args.needs, extra, "Run 2 (cache)")

    diffs = compare_runs(run1_data, run2_data)

    print(f"\n{'=' * 60}")
    if not diffs:
        print("DIFFERENTIAL TEST: CLEAN — 0 discrepancies between live and cache runs")
    else:
        print(f"DIFFERENTIAL TEST: {len(diffs)} DISCREPANCY(IES) FOUND")
        for d in diffs:
            print(f"  {d}")
        sys.exit(1)

    # Cleanup backup
    run1_backup.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
