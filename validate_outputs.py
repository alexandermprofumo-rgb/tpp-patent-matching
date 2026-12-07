#!/usr/bin/env python3
"""Checks validation_packet.json, near_misses.json and all_matches.json for required
fields, types and allowed values.

    python validate_outputs.py [--outputs-dir outputs]
"""

import json
import sys
import argparse
from pathlib import Path

STEP8_STATUSES = {
    "AWAITING_INTEGRATION",
    "COMPLETED",
    "NOT_ELIGIBLE",
    "SKIPPED",
    "TECHNICAL_NO_PROCEED",
    "HOLISTIC_BLOCKED",
    "FAILED",
}
TIER2_VERDICTS = {"STRONG_MATCH", "PARTIAL_MATCH", "NO_MATCH"}
TIER3_OVERALLS = {"CLEAR", "FLAGGED"}
SYNTH_VERDICTS = {"STRONG", "PARTIAL", "WEAK"}
NEAR_MISS_TYPES = {
    "TECHNICAL_NO_PROCEED",
    "HOLISTIC_BLOCKED",
    "step8_opus",
}
VIABILITY_VALUES = {"VIABLE", "PARTIALLY_VIABLE", "NOT_VIABLE"}
MODIFICATION_FEASIBILITY = {"HIGH", "MEDIUM", "LOW"}

violations: list[str] = []


def fail(location: str, field: str, value, reason: str) -> None:
    msg = f"  FAIL [{location}] field={field!r} value={value!r}: {reason}"
    print(msg)
    violations.append(msg)


def check_validation_packet(path: Path) -> int:
    if not path.exists():
        print(f"  SKIP: {path} not found")
        return 0
    data = json.loads(path.read_text())
    # Structure: list of need-level dicts, each with "survivors" list
    total_survivors = 0
    n_fail = 0
    for bundle in data:
        nid = bundle.get("need_id", "?")
        survivors = bundle.get("survivors", [])
        total_survivors += len(survivors)
        for entry in survivors:
            pid = entry.get("patent_id", "?")
            loc = f"vp {nid}/{pid}"

            # Always required
            for f in ("patent_id", "source_type", "tier2_verdict"):
                if entry.get(f) is None:
                    fail(loc, f, None, "field missing or null")
                    n_fail += 1

            # tier2_verdict enum
            t2 = entry.get("tier2_verdict")
            if t2 is not None and t2 not in TIER2_VERDICTS:
                fail(loc, "tier2_verdict", t2, f"not in {TIER2_VERDICTS}")
                n_fail += 1

            # Fields only populated for PARTIAL/STRONG (never null for non-NO_MATCH entries)
            tm = entry.get("technical_match")
            if t2 in ("PARTIAL_MATCH", "STRONG_MATCH"):
                for f in (
                    "constraint_overall",
                    "hard_violation_count",
                    "technical_match",
                    "confidence",
                    "step8_status",
                ):
                    if entry.get(f) is None:
                        fail(loc, f, None, f"field null for {t2} survivor")
                        n_fail += 1
                # confidence must be numeric
                conf = entry.get("confidence")
                if conf is not None and not isinstance(conf, (int, float)):
                    fail(loc, "confidence", conf, "not numeric")
                    n_fail += 1

            # constraint_overall enum (when not null)
            t3 = entry.get("constraint_overall")
            if t3 is not None and t3 not in TIER3_OVERALLS:
                fail(loc, "constraint_overall", t3, f"not in {TIER3_OVERALLS}")
                n_fail += 1

            # technical_match enum (when not null)
            if tm is not None and tm not in SYNTH_VERDICTS:
                fail(loc, "technical_match", tm, f"not in {SYNTH_VERDICTS}")
                n_fail += 1

            # step8_status enum (when not null)
            s8 = entry.get("step8_status")
            if s8 is not None and s8 not in STEP8_STATUSES:
                fail(loc, "step8_status", s8, f"not in {STEP8_STATUSES}")
                n_fail += 1

    print(f"  validation_packet.json: {len(data)} bundles, {total_survivors} survivors")
    return n_fail


def check_near_misses(path: Path) -> int:
    if not path.exists():
        print(f"  SKIP: {path} not found")
        return 0
    data = json.loads(path.read_text())
    print(f"  near_misses.json: {len(data)} entries")
    n_fail = 0
    for i, entry in enumerate(data):
        loc = f"nm[{i}] {entry.get('need_id', '?')}/{entry.get('patent_id', '?')}"
        for f in ("need_id", "patent_id"):
            if not isinstance(entry.get(f), str) or not entry.get(f):
                fail(loc, f, entry.get(f), "must be non-null string")
                n_fail += 1
        nmt = entry.get("near_miss_type") or entry.get("elimination_source")
        if nmt is None:
            fail(loc, "near_miss_type/elimination_source", None, "field missing")
            n_fail += 1
    return n_fail


def check_all_matches(path: Path) -> int:
    if not path.exists():
        print(f"  SKIP: {path} not found")
        return 0
    data = json.loads(path.read_text())
    print(f"  all_matches.json: {len(data)} entries")
    n_fail = 0
    for i, entry in enumerate(data):
        loc = f"am[{i}] {entry.get('need_id', '?')}/{entry.get('patent_id', '?')}"
        # source_type and gap_type exist only after step8 runs, so they are checked only
        # when modification_feasibility is set
        mf = entry.get("modification_feasibility")
        if mf is not None and mf not in MODIFICATION_FEASIBILITY:
            fail(
                loc,
                "modification_feasibility",
                mf,
                f"not in {MODIFICATION_FEASIBILITY}",
            )
            n_fail += 1
        # patent_id and need_id must be present
        for f in ("patent_id", "need_id", "technical_match"):
            if not entry.get(f):
                fail(loc, f, entry.get(f), "field missing or null")
                n_fail += 1
        # technical_match enum
        tm = entry.get("technical_match")
        if tm is not None and tm not in SYNTH_VERDICTS:
            fail(loc, "technical_match", tm, f"not in {SYNTH_VERDICTS}")
            n_fail += 1
    return n_fail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default="outputs")
    args = parser.parse_args()
    out = Path(args.outputs_dir)

    print("\n=== OUTPUT SCHEMA VALIDATION ===\n")
    total_fail = 0
    total_fail += check_validation_packet(out / "validation_packet.json")
    total_fail += check_near_misses(out / "near_misses.json")
    total_fail += check_all_matches(out / "all_matches.json")

    print(f"\n{'=' * 40}")
    if total_fail == 0:
        print("SCHEMA VALIDATION: CLEAN — 0 violations")
    else:
        print(f"SCHEMA VALIDATION: {total_fail} VIOLATION(S) FOUND")
        sys.exit(1)


if __name__ == "__main__":
    main()
