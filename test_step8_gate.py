#!/usr/bin/env python3
"""Runs the four-step Sonnet combination gate on fixed scenarios in dry-run mode, with
no model calls.

    python test_step8_gate.py
"""

import config

config.DRY_RUN = True

import step8_multi_source


def _make_need(need_id, reqs, constraints=None):
    return {
        "need_id": need_id,
        "title": f"Test need {need_id}",
        "functional_requirements": [
            {"variable": r, "minimum": "required"} for r in reqs
        ],
        "hard_constraints": [
            {"variable": c, "minimum": "required"} for c in (constraints or [])
        ],
    }


def _make_source(pid, stype, covered, uncovered, violations=0, match="PARTIAL"):
    req_coverage = [{"requirement": r, "covered": True} for r in covered] + [
        {"requirement": r, "covered": False} for r in uncovered
    ]
    return {
        "pid": pid,
        "source_type": stype,
        "s5": {
            "requirement_coverage": req_coverage,
            "n_covered": len(covered),
            "n_requirements": len(covered) + len(uncovered),
            "uncovered_requirements": uncovered,
        },
        "s6": {"hard_violation_count": violations, "violations": []},
        "s7": {
            "technical_match": match,
            "confidence": "MEDIUM",
            "justification": f"[TEST] {pid}",
        },
        "patent_map_entry": {
            "title": f"Title of {pid}",
            "abstract": (
                f"Abstract of {pid} describing technology for {', '.join(covered[:2])}."
            ),
            "source_type": stype,
        },
    }


REQS = [
    "sensitivity_95pct",
    "specificity_99pct",
    "no_refrigeration",
    "whole_blood_sample",
    "result_in_15min",
    "no_electricity",
]


def run_scenario(label, need, sources):
    print("=" * 62)
    print(f"SCENARIO: {label}")
    print("=" * 62)
    result = step8_multi_source.generate_combination_analysis(
        need=need,
        step5_results={s["pid"]: s["s5"] for s in sources},
        step6_results={s["pid"]: s["s6"] for s in sources},
        step7_results={s["pid"]: s["s7"] for s in sources},
        patent_map={s["pid"]: s["patent_map_entry"] for s in sources},
    )
    if result is None:
        print("  Result: None (trigger not met — need ≥2 PARTIAL/STRONG sources)")
        return
    gate = result.get("gate") or {}
    s4 = gate.get("step4", {})
    print(
        f"\nGate step1={gate.get('step1', {}).get('result')}  "
        f"step2={gate.get('step2', {}).get('result')}  "
        f"step3={gate.get('step3', {}).get('result')}"
    )
    print(
        f"step1.incremental_requirements = {gate.get('step1', {}).get('incremental_requirements')}"
    )
    print(
        f"Recommendation: {s4.get('recommendation')}  confidence={s4.get('confidence')}"
    )
    if s4.get("skip_reason"):
        print(f"skip_reason: {s4['skip_reason']}")
    rec_combo = gate.get("recommended_combination", {})
    print(
        f"Primary: {rec_combo.get('primary_source_id')}  "
        f"Secondary: {rec_combo.get('secondary_source_ids')}"
    )
    if gate.get("opus_context"):
        ctx = gate["opus_context"]
        print(
            f"opus_context.combination_hypothesis: {ctx.get('combination_hypothesis', '')[:100]}"
        )
    print()


# Scenario 1: Fully complementary, PAT-A covers detection, PAT-B covers field requirements
# Expected: ESCALATE (union covers all 6, best single covers only 3)


def main() -> None:
    run_scenario(
        "ESCALATE — fully complementary coverage (no overlap)",
        _make_need("TEST-001", REQS, constraints=["no_cold_chain", "whole_blood_only"]),
        [
            _make_source(
                "PAT-A",
                "PATENT",
                covered=["sensitivity_95pct", "specificity_99pct", "result_in_15min"],
                uncovered=["no_refrigeration", "whole_blood_sample", "no_electricity"],
            ),
            _make_source(
                "PAT-B",
                "PATENT",
                covered=["no_refrigeration", "whole_blood_sample", "no_electricity"],
                uncovered=["sensitivity_95pct", "specificity_99pct", "result_in_15min"],
            ),
        ],
    )

    # Scenario 2: Identical coverage, both sources cover exactly the same requirements
    # Expected: SKIP (union == best single, no qualitative improvements)
    run_scenario(
        "SKIP — identical coverage (no incremental value)",
        _make_need("TEST-002", REQS[:4]),
        [
            _make_source(
                "PAT-C",
                "PATENT",
                covered=["sensitivity_95pct", "specificity_99pct"],
                uncovered=["no_refrigeration", "whole_blood_sample"],
            ),
            _make_source(
                "PAT-D",
                "PATENT",
                covered=["sensitivity_95pct", "specificity_99pct"],
                uncovered=["no_refrigeration", "whole_blood_sample"],
            ),
        ],
    )

    # Scenario 3: Partial overlap, PAT-E covers detection+speed, PUB-F adds field requirements
    # Expected: ESCALATE (union=5, best single=3, incremental=2)
    run_scenario(
        "ESCALATE — partial overlap with 2 incremental requirements",
        _make_need("TEST-003", REQS[:5], constraints=["no_cold_chain"]),
        [
            _make_source(
                "PAT-E",
                "PATENT",
                covered=["sensitivity_95pct", "specificity_99pct", "result_in_15min"],
                uncovered=["no_refrigeration", "whole_blood_sample"],
            ),
            _make_source(
                "PUB-F",
                "PUBLICATION",
                covered=["sensitivity_95pct", "no_refrigeration", "whole_blood_sample"],
                uncovered=["specificity_99pct", "result_in_15min"],
            ),
        ],
    )

    print("All scenarios complete.")


if __name__ == "__main__":
    main()
