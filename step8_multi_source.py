"""Evaluates whether two or more partly matching sources could be combined to meet a
need, with a Sonnet gate and then Opus.

It runs only when at least two sources are PARTIAL or STRONG and one of them has at most
one hard-constraint violation. The Sonnet gate works in four steps (whether the
combination adds anything, whether each source fills a specific gap, whether the sources
are compatible under the need's hard constraints, and a decision to escalate, escalate
with caution or skip) and prepares context for Opus. On escalation Opus works out how to
integrate the sources and, if gaps remain and feasibility is not LOW, writes a
modification pathway for the combination. That pathway is in addition to the per-source
pathways step10_runner.py already produces. The result is stored at
bundle["step8_multi_source"] and always includes the gate output.
"""

from __future__ import annotations

import config
import llm_client


# Trigger


def should_run_multi_source(
    step7_results: dict,
    step6_results: dict,
) -> bool:
    """
    Return True when ≥2 sources have PARTIAL|STRONG match
    and at least one of them has ≤1 hard constraint violation.
    """
    qualifying = []
    for pid, s7 in step7_results.items():
        if s7.get("technical_match") not in ("PARTIAL", "STRONG"):
            continue
        violations = step6_results.get(pid, {}).get("hard_violation_count", 0)
        qualifying.append({"pid": pid, "violations": violations})

    if len(qualifying) < 2:
        return False
    return any(s["violations"] <= 1 for s in qualifying)


# Stage 1, Sonnet four-step combination gate

_GATE_SYSTEM = """\
You are a technical feasibility analyst evaluating whether combining multiple expired \
patents and/or academic publications would provide incremental value for a WHO \
humanitarian technology need.

Perform a structured four-step evaluation and return a single JSON object. \
Be lenient at Step 1 — the goal is to catch obviously worthless combinations \
early, not to filter aggressively.

Return ONLY valid JSON. No text outside the JSON object.\
"""

_GATE_USER = """\
== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Need Title: {need_title}
Total requirements: {total_requirements}

HARD CONSTRAINTS:
{hard_constraints_block}

== SOURCES AND THEIR COVERAGE ==
{sources_gaps_block}

== TASK: FOUR-STEP COMBINATION EVALUATION ==

Identify the best two-source combination (best single source by requirement count \
+ the source that adds the most value as secondary). Then perform each step in sequence.

STEP 1 — INCREMENTAL VALUE SCREEN (lenient):
Compute union_coverage (requirements covered by either source), \
best_single_coverage (covered by best source alone), \
incremental_requirements (union minus best_single), \
incremental_percent (incremental / total).

Also assess qualitative improvements even when incremental_requirements == 0:
- CONSTRAINT_RESOLVED: secondary resolves a hard constraint violation present in primary
- STRONGER_COVERAGE: secondary covers same requirements with stronger claims/evidence
- MORE_DEPLOYABLE: secondary provides more deployable implementation of a weakly-covered req

SKIP at Step 1 ONLY if ALL of these are true: incremental_requirements==0, no constraint \
violations resolved, no requirements covered more strongly, sources appear identical or \
near-identical. Otherwise PROCEED. This threshold is intentionally lenient.

STEP 2 — GAP-FILLING SPECIFICITY CHECK:
For each incremental requirement and each resolved violation from Step 1, assess:
- SPECIFIC: source claims/methods explicitly describe a mechanism that addresses this — \
  cite the exact text from the abstract/claims provided
- COINCIDENTAL: source mentions related concepts but no concrete mechanism

If ALL assessments are COINCIDENTAL → result=SKIP. If any SPECIFIC → result=PROCEED.
If Step 1 result was SKIP, set step2 result=SKIP with reason "Step 1 SKIP".

STEP 3 — COMPATIBILITY MATRIX:
Derive 2-3 compatibility dimensions directly from the need's hard constraints \
(e.g. if need requires no cold chain → "cold chain tolerance"; whole blood required \
→ "sample type"; no electricity → "power requirements"). Derive from the specific \
need context, not generic labels.

For each source pair and each derived dimension:
- COMPATIBLE: requirements/ranges are consistent across sources
- MARGINAL: partial overlap, integration requires adaptation but is plausible
- INCOMPATIBLE: requirements cannot be reconciled — combination physically cannot work

Hard stop if any INCOMPATIBLE → result=SKIP.
Two or more MARGINAL → result=PROCEED_WITH_CAUTION.
One or fewer MARGINAL → result=PROCEED.
If Step 2 result was SKIP, set step3 result=SKIP with reason "Step 2 SKIP".

STEP 4 — DECISION:
ESCALATE: Step1=PROCEED, Step2=PROCEED, Step3=PROCEED (≤1 MARGINAL)
ESCALATE_WITH_CAUTION: Step1=PROCEED, Step2=PROCEED, Step3=PROCEED_WITH_CAUTION
SKIP: Step1=SKIP, or Step2=SKIP, or Step3=SKIP (any INCOMPATIBLE)

Populate opus_context ONLY when recommendation is ESCALATE or ESCALATE_WITH_CAUTION. \
Set opus_context to null when SKIP.

Return ONLY this JSON (no markdown, no commentary):
{{
  "need_id": "<string>",
  "need_title": "<string>",
  "sources_evaluated": [
    {{
      "source_id": "<string>",
      "source_type": "PATENT or PUBLICATION",
      "title": "<string>",
      "tier2_coverage_percent": <float 0-100>,
      "covered_requirements": ["<req text>"],
      "uncovered_requirements": ["<req text>"],
      "tier3_violations": ["<constraint name>"],
      "why_considered": "<one sentence>"
    }}
  ],
  "recommended_combination": {{
    "primary_source_id": "<string>",
    "secondary_source_ids": ["<string>"],
    "combination_rationale": "<one paragraph written for Opus explaining what each source contributes and why they are complementary>"
  }},
  "step1": {{
    "incremental_requirements": <int>,
    "incremental_percent": <float>,
    "qualitative_improvements": [
      {{
        "type": "CONSTRAINT_RESOLVED or STRONGER_COVERAGE or MORE_DEPLOYABLE",
        "requirement": "<string>",
        "evidence": "<quote from source>"
      }}
    ],
    "result": "PROCEED or SKIP",
    "reason": "<string>"
  }},
  "step2": {{
    "gap_filling_assessments": [
      {{
        "requirement": "<string>",
        "source_id": "<string>",
        "specificity": "SPECIFIC or COINCIDENTAL",
        "supporting_text": "<exact quote>"
      }}
    ],
    "result": "PROCEED or SKIP",
    "reason": "<string>"
  }},
  "step3": {{
    "derived_dimensions": ["<dimension name>"],
    "compatibility_matrix": [
      {{
        "source_pair": ["<id_a>", "<id_b>"],
        "dimension": "<string>",
        "rating": "COMPATIBLE or MARGINAL or INCOMPATIBLE",
        "evidence": "<specific text from each source>"
      }}
    ],
    "marginal_count": <int>,
    "incompatible_count": <int>,
    "result": "PROCEED or PROCEED_WITH_CAUTION or SKIP",
    "reason": "<string>"
  }},
  "step4": {{
    "recommendation": "ESCALATE or ESCALATE_WITH_CAUTION or SKIP",
    "confidence": "HIGH or MEDIUM or LOW",
    "skip_reason": "<string or null>",
    "caution_notes": "<string or null>"
  }},
  "opus_context": {{
    "combination_hypothesis": "<one clear statement of what combination achieves that neither source achieves alone>",
    "primary_contribution": "<what the primary source provides as core technology foundation>",
    "secondary_contributions": [
      {{
        "source_id": "<string>",
        "contribution": "<specifically what this source adds to the primary>",
        "mechanism": "<how the two technologies would physically or procedurally integrate>"
      }}
    ],
    "requirements_addressed_by_combination": [
      {{
        "requirement": "<string>",
        "addressed_by": "<source_id or COMBINATION>",
        "how": "<brief explanation>"
      }}
    ],
    "known_compatibility_concerns": ["<each MARGINAL dimension stated as a specific question for Opus to resolve>"],
    "suggested_opus_focus": "<one sentence on what aspect Opus should spend the most effort evaluating>"
  }}
}}
"""


def _build_sources_gaps_block(sources: list[dict]) -> str:
    """
    Show per-source coverage, then a union-vs-best-single summary so the gate
    can immediately see whether combination adds coverage.
    """
    covered_per_source: dict[str, set[str]] = {}
    for s in sources:
        covered_per_source[s["pid"]] = {
            item.get("requirement", "")
            for item in s["s5"].get("requirement_coverage", [])
            if item.get("covered") and item.get("requirement")
        }

    best_pid, best_covered = max(
        covered_per_source.items(), key=lambda kv: len(kv[1]), default=("", set())
    )

    union_covered: set[str] = set()
    for cov in covered_per_source.values():
        union_covered |= cov

    newly_covered = union_covered - best_covered

    parts = []
    for s in sources:
        pid = s["pid"]
        stype = s["source_type"]
        info = s["patent_map_entry"]
        s5 = s["s5"]
        s6 = s["s6"]
        s7 = s["s7"]
        title = info.get("title", "")
        abstract = (info.get("abstract") or "")[:300]
        n_cov = s5.get("n_covered", "?")
        n_req = s5.get("n_requirements", "?")
        violations = s6.get("hard_violation_count", 0)
        cov_set = covered_per_source.get(pid, set())
        uncov_reqs = s5.get("uncovered_requirements", [])

        unique_to_this = cov_set - set().union(
            *[v for k, v in covered_per_source.items() if k != pid]
        )

        parts.append(
            f"--- {pid} [{stype}] ---\n"
            f"Title: {title}\n"
            f"Abstract: {abstract}\n"
            f"Match: {s7.get('technical_match')}  Hard violations: {violations}  "
            f"Coverage: {n_cov}/{n_req}\n"
            f"COVERED ({len(cov_set)}): {'; '.join(sorted(cov_set)[:6]) or '(none)'}\n"
            f"UNIQUE TO THIS SOURCE: {'; '.join(sorted(unique_to_this)) or '(none)'}\n"
            f"UNCOVERED: {'; '.join(str(r) for r in uncov_reqs[:6]) or '(none)'}\n"
        )

    summary = "\n".join(parts)
    summary += (
        f"\n== COVERAGE SUMMARY ==\n"
        f"Best single source : {best_pid} — covers {len(best_covered)} requirement(s)\n"
        f"Union (all sources): covers {len(union_covered)} requirement(s)\n"
        f"Combination gain   : +{len(newly_covered)} requirement(s) beyond best single source\n"
    )
    if newly_covered:
        summary += "Requirements newly covered by combination:\n"
        for r in sorted(newly_covered):
            covering = [pid for pid, cov in covered_per_source.items() if r in cov]
            summary += f"  ✓ {r}  (covered by: {', '.join(covering)})\n"
    else:
        summary += (
            "No requirement is newly covered by combination — the best single source "
            "already covers everything that any source covers.\n"
        )

    return summary


def _sonnet_gate(need: dict, sources: list[dict]) -> dict:
    """
    Four-step Sonnet combination gate (replaces old _sonnet_prescreen).

    Returns the full structured gate output:
      step1 (incremental value screen)
      step2 (gap-filling specificity)
      step3 (compatibility matrix)
      step4 (ESCALATE | ESCALATE_WITH_CAUTION | SKIP)
      opus_context (populated when escalating, null when SKIP)
    """
    total_reqs = len(need.get("functional_requirements", []))

    # DRY RUN
    if config.DRY_RUN:
        covered_per: dict[str, set[str]] = {}
        for s in sources:
            covered_per[s["pid"]] = {
                item.get("requirement", "")
                for item in s["s5"].get("requirement_coverage", [])
                if item.get("covered") and item.get("requirement")
            }
        best_pid, best_cov = max(
            covered_per.items(), key=lambda kv: len(kv[1]), default=("", set())
        )
        union_cov: set[str] = set()
        for cov in covered_per.values():
            union_cov |= cov
        newly = union_cov - best_cov
        inc_pct = round(len(newly) / total_reqs, 3) if total_reqs else 0.0
        secondary_pids = [s["pid"] for s in sources if s["pid"] != best_pid]

        sources_evaluated = []
        for s in sources:
            cov_set = covered_per.get(s["pid"], set())
            n_req = s["s5"].get("n_requirements", 1) or 1
            sources_evaluated.append(
                {
                    "source_id": s["pid"],
                    "source_type": s["source_type"],
                    "title": s["patent_map_entry"].get("title", ""),
                    "tier2_coverage_percent": round(100 * len(cov_set) / n_req, 1),
                    "covered_requirements": sorted(cov_set),
                    "uncovered_requirements": s["s5"].get("uncovered_requirements", []),
                    "tier3_violations": [],
                    "why_considered": (
                        f"[DRY_RUN] {s['s7'].get('technical_match', 'PARTIAL')} match "
                        f"with {len(cov_set)}/{n_req} requirements covered."
                    ),
                }
            )

        if newly:
            recommendation = "ESCALATE"
            opus_ctx = {
                "combination_hypothesis": (
                    f"[DRY_RUN] {best_pid} + {secondary_pids} together cover "
                    f"{len(union_cov)} requirements vs {len(best_cov)} for best single source."
                ),
                "primary_contribution": (
                    f"[DRY_RUN] {best_pid} provides core coverage of {len(best_cov)} requirements."
                ),
                "secondary_contributions": [
                    {
                        "source_id": pid,
                        "contribution": (
                            f"[DRY_RUN] adds "
                            f"{sum(1 for r in newly if r in covered_per.get(pid, set()))} "
                            "incremental requirements"
                        ),
                        "mechanism": "[DRY_RUN] integration mechanism TBD",
                    }
                    for pid in secondary_pids[:2]
                ],
                "requirements_addressed_by_combination": [
                    {
                        "requirement": r,
                        "addressed_by": next(
                            (pid for pid, cov in covered_per.items() if r in cov),
                            "COMBINATION",
                        ),
                        "how": "[DRY_RUN]",
                    }
                    for r in sorted(newly)[:5]
                ],
                "known_compatibility_concerns": [],
                "suggested_opus_focus": (
                    "[DRY_RUN] Verify that integration mechanisms are technically feasible."
                ),
            }
            s1_result = "PROCEED"
            s2_result = "PROCEED"
            s3_result = "PROCEED"
            skip_reason = None
            caution_notes = None
        else:
            recommendation = "SKIP"
            opus_ctx = None
            s1_result = "SKIP"
            s2_result = "SKIP"
            s3_result = "SKIP"
            skip_reason = (
                f"[DRY_RUN] Union coverage ({len(union_cov)}) equals best single source "
                f"{best_pid} ({len(best_cov)}). Combination adds no incremental value."
            )
            caution_notes = None

        return {
            "need_id": need.get("need_id", ""),
            "need_title": need.get("title", ""),
            "sources_evaluated": sources_evaluated,
            "recommended_combination": {
                "primary_source_id": best_pid,
                "secondary_source_ids": secondary_pids,
                "combination_rationale": (
                    f"[DRY_RUN] {best_pid} covers {len(best_cov)} requirements; "
                    f"combination adds {len(newly)} more via secondary sources."
                ),
            },
            "step1": {
                "incremental_requirements": len(newly),
                "incremental_percent": inc_pct,
                "qualitative_improvements": [],
                "result": s1_result,
                "reason": f"[DRY_RUN] incremental_requirements={len(newly)}",
            },
            "step2": {
                "gap_filling_assessments": [
                    {
                        "requirement": r,
                        "source_id": next(
                            (pid for pid, cov in covered_per.items() if r in cov), "?"
                        ),
                        "specificity": "SPECIFIC",
                        "supporting_text": "[DRY_RUN]",
                    }
                    for r in sorted(newly)[:3]
                ],
                "result": s2_result,
                "reason": "[DRY_RUN]",
            },
            "step3": {
                "derived_dimensions": [
                    "[DRY_RUN] operating conditions",
                    "[DRY_RUN] sample type",
                ],
                "compatibility_matrix": [],
                "marginal_count": 0,
                "incompatible_count": 0,
                "result": s3_result,
                "reason": "[DRY_RUN] No compatibility issues identified.",
            },
            "step4": {
                "recommendation": recommendation,
                "confidence": "HIGH",
                "skip_reason": skip_reason,
                "caution_notes": caution_notes,
            },
            "opus_context": opus_ctx,
        }

    # LIVE
    user_prompt = _GATE_USER.format(
        need_id=need.get("need_id", ""),
        need_title=need.get("title", ""),
        total_requirements=total_reqs,
        hard_constraints_block=_format_requirements_block(
            need.get("hard_constraints", [])
        ),
        sources_gaps_block=_build_sources_gaps_block(sources),
    )
    try:
        raw = llm_client.call(
            step="step8_ms_gate",
            need_id=need.get("need_id", ""),
            patent_id="__multi_source__",
            pipeline_tier="modification",
            model=config.MODEL_TIER2,
            system_prompt=_GATE_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=2000,
            temperature=0.0,
        )
        raw.setdefault(
            "step1",
            {
                "result": "PROCEED",
                "reason": "default",
                "incremental_requirements": 0,
                "incremental_percent": 0.0,
                "qualitative_improvements": [],
            },
        )
        raw.setdefault(
            "step2",
            {
                "result": "PROCEED",
                "reason": "default",
                "gap_filling_assessments": [],
            },
        )
        raw.setdefault(
            "step3",
            {
                "result": "PROCEED",
                "reason": "default",
                "derived_dimensions": [],
                "compatibility_matrix": [],
                "marginal_count": 0,
                "incompatible_count": 0,
            },
        )
        raw.setdefault(
            "step4",
            {
                "recommendation": "ESCALATE",
                "confidence": "LOW",
                "skip_reason": None,
                "caution_notes": None,
            },
        )
        raw.setdefault("opus_context", None)
        raw.setdefault("sources_evaluated", [])
        raw.setdefault("recommended_combination", {})
        return raw
    except Exception as exc:
        print(f"  [step8_multi_source] Gate error: {exc} — defaulting to ESCALATE")
        return {
            "need_id": need.get("need_id", ""),
            "need_title": need.get("title", ""),
            "sources_evaluated": [],
            "recommended_combination": {},
            "step1": {
                "incremental_requirements": 0,
                "incremental_percent": 0.0,
                "qualitative_improvements": [],
                "result": "PROCEED",
                "reason": f"Gate error (defaulted): {exc}",
            },
            "step2": {
                "gap_filling_assessments": [],
                "result": "PROCEED",
                "reason": "Gate error — defaulted to PROCEED",
            },
            "step3": {
                "derived_dimensions": [],
                "compatibility_matrix": [],
                "marginal_count": 0,
                "incompatible_count": 0,
                "result": "PROCEED",
                "reason": "Gate error — defaulted",
            },
            "step4": {
                "recommendation": "ESCALATE",
                "confidence": "LOW",
                "skip_reason": None,
                "caution_notes": None,
            },
            "opus_context": None,
        }


# Stage 2, Opus combination analysis

_OPUS_CONTEXT_PREAMBLE = """\
COMBINATION PRE-ANALYSIS FROM SCREENING STAGE:
The following analysis was completed by a screening model before this evaluation. \
Use it as starting context but do not treat it as definitive — verify and expand on \
each point using the full source texts provided.

Combination hypothesis: {hypothesis}
Primary contribution: {primary}
Secondary contributions: {secondary}
Known compatibility concerns to resolve: {concerns}
Suggested focus: {focus}
{caution}
"""


def _render_opus_context(gate: dict) -> str:
    """Format opus_context from gate output into a preamble for the Stage 2 Opus prompt."""
    ctx = gate.get("opus_context") or {}
    if not ctx:
        return ""
    sec_parts = (
        "; ".join(
            f"{s['source_id']}: {s['contribution']} (via {s['mechanism']})"
            for s in ctx.get("secondary_contributions", [])
        )
        or "(none)"
    )
    concerns = (
        "; ".join(ctx.get("known_compatibility_concerns", [])) or "None identified"
    )
    rec = gate.get("step4", {}).get("recommendation", "")
    caution_line = (
        f"CAUTION NOTES (address explicitly): "
        f"{gate.get('step4', {}).get('caution_notes', '')}\n"
        if rec == "ESCALATE_WITH_CAUTION"
        else ""
    )
    return _OPUS_CONTEXT_PREAMBLE.format(
        hypothesis=ctx.get("combination_hypothesis", ""),
        primary=ctx.get("primary_contribution", ""),
        secondary=sec_parts,
        concerns=concerns,
        focus=ctx.get("suggested_opus_focus", ""),
        caution=caution_line,
    )


_COMBINATION_SYSTEM = """\
You are analysing whether multiple expired patents and/or academic publications can \
be COMBINED to fully address a WHO humanitarian technology need.

This is a freedom-to-operate analysis. Combining expired patents and published \
academic methods is legally straightforward — the IP is in the public domain. Focus \
entirely on technical feasibility.

STRICT RULES:
- Every combination claim must cite specific components from named sources.
- Count redundancy honestly: if two sources cover the same requirement, that is one \
  requirement covered, not two.
- Flag all remaining gaps after combination explicitly in unaddressed_gaps.
- Feasibility must reference analogous real-world precedents.
- Do not propose combinations that amount to inventing a new device; the combined \
  product must be recognisably derived from the source technologies.

Return ONLY valid JSON matching the schema. No text outside the JSON.
"""

_COMBINATION_USER_TEMPLATE = """\
== RESEARCH CONTEXT ==
ISEF humanitarian patent matching. Multi-source combination analysis. \
The screening gate determined that combining these sources can address \
the following previously-violated requirements:
{addressable_reqs_block}

== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}

FUNCTIONAL REQUIREMENTS:
{functional_requirements_block}

HARD CONSTRAINTS:
{hard_constraints_block}

== SOURCES TO COMBINE ==
{sources_block}

== INDIVIDUAL PIPELINE EVALUATION SUMMARY ==
{evaluation_summary}

== TASK ==
Produce a full integration pathway showing how the sources together address \
the WHO TPP requirements. Flag any gaps that remain even after combination.

Return a JSON object with this exact schema:
{{
  "evaluation_mode": "MULTI_SOURCE",
  "sources_evaluated": [
    {{
      "source_id": "<patent_id or pmid>",
      "source_type": "PATENT" | "PUBLICATION",
      "role": "<what this source contributes to the combined solution>",
      "match_level": "STRONG" | "PARTIAL",
      "key_component": "<specific claim number/passage from this source>"
    }}
  ],
  "combination_analysis": {{
    "feasibility": "HIGH" | "MEDIUM" | "LOW",
    "combination_rationale": "<paragraph: why these sources are complementary and how they integrate>",
    "complementarity_score": <float 0.0-1.0>,
    "requirements_coverage": [
      {{
        "requirement": "<requirement text>",
        "covered_by": ["<source_id>", ...],
        "status": "MET" | "PARTIALLY_MET" | "NOT_MET"
      }}
    ],
    "integration_barriers": ["<specific technical challenge in combining these sources>"],
    "integration_precedents": ["<real-world example of analogous technology combination>"],
    "recommended_approach": "<specific integration strategy paragraph>"
  }},
  "unaddressed_gaps": [
    {{
      "requirement": "<requirement text>",
      "reason": "<why no combination of these sources addresses this, even together>"
    }}
  ],
  "expert_review_questions": [
    "<specific question requiring empirical knowledge — omit if answerable from literature>"
  ],
  "recommended_approach": "<copy of combination_analysis.recommended_approach>",
  "disclaimer": "FOR EXPERT EVALUATION ONLY. NOT A VALIDATED IMPLEMENTATION PATHWAY. Generated by AI pipeline for ISEF scientific research. Multi-source combination analysis is speculative and requires domain expert review.",
  "expert_review_evaluation": {{
    "warrants_expert_review": true | false,
    "verdict": "<one sentence>",
    "blocking_reasons": [],
    "confidence": "HIGH" | "MEDIUM" | "LOW",
    "recommendation": "<what expert should focus on>"
  }}
}}

Return ONLY the JSON. No commentary.
"""


# Stage 3, Opus combination modification pathway

_MOD_PATHWAY_SYSTEM = """\
You are proposing modification pathways for a COMBINED set of expired patents and/or \
academic publications to address a WHO humanitarian technology need. The combination \
has been shown to partially cover the need, but gaps remain. Your task is to describe \
how the combined technology base can be modified to close those gaps.

The starting point is not a single patent but a combined technology platform built \
from the sources listed. Treat the combination as a single modifiable system.

STRICT RULES (same as standard Step 8):
- Every modification must cite a specific component from a named source.
- Do not propose modifications that effectively invent a new device.
- Every feasibility claim must cite prior art, scientific principles, or analogous implementations.
- Distinguish core technology modifications from operational adaptations.
- Be explicit about what each modification addresses and what gaps remain.

Return ONLY valid JSON matching the schema. No text outside the JSON.
"""

_MOD_PATHWAY_USER_TEMPLATE = """\
== RESEARCH CONTEXT ==
ISEF humanitarian patent matching. Modification pathway analysis for a combined \
technology base derived from multiple expired patents and/or academic publications.

== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}

FUNCTIONAL REQUIREMENTS:
{functional_requirements_block}

HARD CONSTRAINTS:
{hard_constraints_block}

== COMBINED TECHNOLOGY BASE ==
The following sources have been combined into an integrated platform:
{sources_block}

== WHAT THE COMBINATION ALREADY ADDRESSES ==
{covered_summary}

== REMAINING GAPS AFTER COMBINATION ==
These requirements are NOT addressed by any of the sources above, even in combination:
{gaps_block}

== TASK ==
Propose specific modification pathways for the COMBINED technology base to close \
the remaining gaps listed above. Treat the combination as a single modifiable system.

Return a JSON object with this schema:
{{
  "modification_basis": "COMBINED_SOURCES",
  "source_ids": [<list of source IDs used as the combined base>],
  "overall_viability": "VIABLE" | "PARTIALLY_VIABLE" | "NOT_VIABLE",
  "viability_summary": "<one paragraph>",
  "core_technology_modifications": [
    {{
      "barrier": "<specific gap from the remaining gaps list>",
      "modification_type": "<category>",
      "modification_scope": "INCREMENTAL" | "SUBSTANTIAL" | "TRANSFORMATIVE",
      "scope_justification": "<why this scope rating>",
      "starting_component": "<specific component from the combined base — cite source and claim/passage>",
      "technical_description": "<specific concrete change>",
      "analogous_technology": "<proven technology this draws from, with reference>",
      "feasibility": "HIGH" | "MEDIUM" | "LOW",
      "feasibility_justification": "<specific evidence>",
      "feasibility_assumptions": "<what must be true for this rating>",
      "remaining_gaps": "<what this modification still does not address>"
    }}
  ],
  "adaptations": [
    {{
      "adaptation_type": "<category>",
      "description": "<specific change required>",
      "addresses": "<which TPP requirement>"
    }}
  ],
  "completeness_check": [
    {{
      "requirement": "<TPP requirement>",
      "status": "MET" | "PARTIALLY_MET" | "NOT_MET",
      "how_addressed": "<explanation or null>"
    }}
  ],
  "unaddressable_gaps": [
    {{
      "requirement": "<requirement>",
      "reason": "<why even with modifications the combined base cannot address this>"
    }}
  ],
  "expert_review_questions": [
    "<specific question requiring empirical domain knowledge>"
  ],
  "disclaimer": "FOR EXPERT EVALUATION ONLY. Combined-source modification pathway. Generated by AI pipeline for ISEF scientific research.",
  "expert_review_evaluation": {{
    "warrants_expert_review": true | false,
    "verdict": "<one sentence>",
    "blocking_reasons": [],
    "confidence": "HIGH" | "MEDIUM" | "LOW",
    "recommendation": "<focus area for expert>"
  }}
}}

Return ONLY the JSON. No commentary.
"""


# Shared helpers


def _format_requirements_block(reqs: list) -> str:
    if not reqs:
        return "  (none specified)"
    lines = []
    for i, r in enumerate(reqs, 1):
        var = r.get("variable", "")
        mn = r.get("minimum", "")
        lines.append(f"  {i}. {var}: {mn}")
    return "\n".join(lines)


def _format_source_block(sources: list[dict]) -> str:
    parts = []
    for s in sources:
        pid = s["pid"]
        stype = s["source_type"]
        info = s["patent_map_entry"]
        s5 = s["s5"]
        s7 = s["s7"]

        title = info.get("title", "")
        abstract = (info.get("abstract") or "")[:400]
        match = s7.get("technical_match", "")
        conf = s7.get("confidence", "")
        n_cov = s5.get("n_covered", "?")
        n_req = s5.get("n_requirements", "?")
        uncovered = s5.get("uncovered_requirements", [])
        uncov_str = "\n    ".join(f"- {r}" for r in uncovered[:5]) or "(none)"

        parts.append(
            f"--- {pid} [{stype}] ---\n"
            f"Title: {title}\n"
            f"Abstract: {abstract}\n"
            f"Match: {match}  Confidence: {conf}  Coverage: {n_cov}/{n_req}\n"
            f"Uncovered requirements:\n    {uncov_str}\n"
        )
    return "\n".join(parts)


def _format_evaluation_summary(sources: list[dict]) -> str:
    lines = []
    for s in sources:
        s6 = s["s6"]
        s7 = s["s7"]
        lines.append(
            f"  {s['pid']} [{s['source_type']}]: "
            f"match={s7.get('technical_match')}  "
            f"conf={s7.get('confidence')}  "
            f"violations={s6.get('hard_violation_count', 0)}  "
            f"justification: {s7.get('justification', '')[:150]}"
        )
    return "\n".join(lines)


def _covered_summary(combination_result: dict) -> str:
    cov = combination_result.get("combination_analysis", {}).get(
        "requirements_coverage", []
    )
    met = [r["requirement"] for r in cov if r.get("status") in ("MET", "PARTIALLY_MET")]
    not_met = [r["requirement"] for r in cov if r.get("status") == "NOT_MET"]
    lines = []
    if met:
        lines.append("Already addressed by combination:")
        lines += [f"  ✓ {r}" for r in met]
    if not_met:
        lines.append("Not addressed:")
        lines += [f"  ✗ {r}" for r in not_met]
    return "\n".join(lines) if lines else "(coverage details unavailable)"


def _format_gaps_block(unaddressed_gaps: list[dict]) -> str:
    if not unaddressed_gaps:
        return "  (none — all requirements covered by combination)"
    return "\n".join(
        f"  - {g.get('requirement', '')}: {g.get('reason', '')}"
        for g in unaddressed_gaps
    )


def _addressable_reqs_block(addressable: list[dict]) -> str:
    if not addressable:
        return "  (pre-screen identified no specific addressable requirements — proceed based on overall complementarity)"
    return "\n".join(
        f"  - {a.get('requirement', '')}: {a.get('how', '')}" for a in addressable
    )


# Public API


def generate_combination_analysis(
    need: dict,
    step5_results: dict,
    step6_results: dict,
    step7_results: dict,
    patent_map: dict,
) -> dict | None:
    """
    Multi-source combination analysis.

    Returns None if ≥2-source trigger is not met.
    Returns a result dict with gate output always present.
    prescreen_skipped=True when gate returned SKIP.
    Attaches combination_modification_pathway when Stage 3 runs.
    """
    if not should_run_multi_source(step7_results, step6_results):
        return None

    nid = need.get("need_id", "")

    sources: list[dict] = []
    for pid, s7 in step7_results.items():
        if s7.get("technical_match") not in ("PARTIAL", "STRONG"):
            continue
        s5 = step5_results.get(pid, {})
        s6 = step6_results.get(pid, {})
        info = patent_map.get(pid, {})
        sources.append(
            {
                "pid": pid,
                "source_type": info.get("source_type", "PATENT"),
                "s5": s5,
                "s6": s6,
                "s7": s7,
                "patent_map_entry": info,
            }
        )

    # Stage 1, the four-step Sonnet gate
    print(f"  [{nid}] Multi-source gate — {len(sources)} sources")

    gate = _sonnet_gate(need, sources)
    rec = gate.get("step4", {}).get("recommendation", "SKIP")
    print(
        f"  [{nid}] Gate: {rec}  "
        f"(step1={gate.get('step1', {}).get('result', '?')}  "
        f"step2={gate.get('step2', {}).get('result', '?')}  "
        f"step3={gate.get('step3', {}).get('result', '?')})"
    )

    if rec == "SKIP":
        return {
            "evaluation_mode": "MULTI_SOURCE",
            "gate": gate,
            "prescreen_skipped": True,
            "sources_evaluated": gate.get("sources_evaluated", []),
            "combination_analysis": None,
            "combination_modification_pathway": None,
            "unaddressed_gaps": [],
            "recommended_approach": "",
            "expert_review_evaluation": {
                "warrants_expert_review": False,
                "verdict": gate.get("step4", {}).get("skip_reason")
                or "Combination gate returned SKIP.",
                "blocking_reasons": [gate.get("step4", {}).get("skip_reason", "")],
                "confidence": gate.get("step4", {}).get("confidence", "HIGH"),
                "recommendation": "",
            },
            "disclaimer": (
                "FOR EXPERT EVALUATION ONLY. Combination gate returned SKIP — "
                "combination adds insufficient incremental value or sources are incompatible."
            ),
        }

    # Stage 2, the Opus combination analysis
    print(f"  [{nid}] Multi-source Stage 2 (Opus combination analysis)")

    if config.DRY_RUN:
        combination_result = _dry_run_combination(need, sources, gate)
    else:
        gate_s1 = gate.get("step1", {})
        gate_s2 = gate.get("step2", {})
        addressable = [
            {"requirement": imp.get("requirement", ""), "how": imp.get("evidence", "")}
            for imp in gate_s1.get("qualitative_improvements", [])
        ]
        for a in gate_s2.get("gap_filling_assessments", []):
            if a.get("specificity") == "SPECIFIC":
                addressable.append(
                    {
                        "requirement": a.get("requirement", ""),
                        "how": a.get("supporting_text", ""),
                    }
                )

        opus_preamble = _render_opus_context(gate)
        base_prompt = _COMBINATION_USER_TEMPLATE.format(
            need_id=need.get("need_id", ""),
            need_title=need.get("title", ""),
            addressable_reqs_block=_addressable_reqs_block(addressable),
            functional_requirements_block=_format_requirements_block(
                need.get("functional_requirements", [])
            ),
            hard_constraints_block=_format_requirements_block(
                need.get("hard_constraints", [])
            ),
            sources_block=_format_source_block(sources),
            evaluation_summary=_format_evaluation_summary(sources),
        )
        user_prompt = (opus_preamble + base_prompt) if opus_preamble else base_prompt

        combination_result = llm_client.call(
            step="step8_multi_source_combo",
            need_id=nid,
            patent_id="__multi_source__",
            pipeline_tier="modification",
            model=config.MODEL_MODIFICATION,
            system_prompt=_COMBINATION_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=config.TIER2_MODIFICATION_MAX_TOKENS,
            temperature=config.TIER2_MODIFICATION_TEMPERATURE,
        )

    combination_result.setdefault("evaluation_mode", "MULTI_SOURCE")
    combination_result.setdefault("sources_evaluated", [])
    combination_result.setdefault("combination_analysis", {})
    combination_result.setdefault("unaddressed_gaps", [])
    combination_result.setdefault("recommended_approach", "")
    combination_result.setdefault("expert_review_questions", [])
    combination_result.setdefault(
        "disclaimer",
        "FOR EXPERT EVALUATION ONLY. NOT A VALIDATED IMPLEMENTATION PATHWAY. "
        "Generated by AI pipeline for ISEF scientific research.",
    )
    combination_result.setdefault(
        "expert_review_evaluation",
        {
            "warrants_expert_review": False,
            "verdict": "No expert_review_evaluation returned.",
            "blocking_reasons": [],
            "confidence": "LOW",
            "recommendation": "",
        },
    )

    combination_result["gate"] = gate
    combination_result["prescreen_skipped"] = False

    # Stage 3, an Opus modification pathway for the combination when gaps remain
    combination_modification_pathway = None
    unaddressed_gaps = combination_result.get("unaddressed_gaps", [])
    combo_feasibility = combination_result.get("combination_analysis", {}).get(
        "feasibility", "LOW"
    )

    if unaddressed_gaps and combo_feasibility != "LOW":
        print(
            f"  [{nid}] Multi-source Stage 3 (Opus combination modification) — "
            f"{len(unaddressed_gaps)} gap(s) remain"
        )

        if config.DRY_RUN:
            combination_modification_pathway = _dry_run_mod_pathway(
                need, sources, unaddressed_gaps
            )
        else:
            mod_user_prompt = _MOD_PATHWAY_USER_TEMPLATE.format(
                need_id=nid,
                need_title=need.get("title", ""),
                functional_requirements_block=_format_requirements_block(
                    need.get("functional_requirements", [])
                ),
                hard_constraints_block=_format_requirements_block(
                    need.get("hard_constraints", [])
                ),
                sources_block=_format_source_block(sources),
                covered_summary=_covered_summary(combination_result),
                gaps_block=_format_gaps_block(unaddressed_gaps),
            )
            combination_modification_pathway = llm_client.call(
                step="step8_ms_mod_pathway",
                need_id=nid,
                patent_id="__multi_source_mod__",
                pipeline_tier="modification",
                model=config.MODEL_MODIFICATION,
                system_prompt=_MOD_PATHWAY_SYSTEM,
                user_prompt=mod_user_prompt,
                max_tokens=config.TIER2_MODIFICATION_MAX_TOKENS,
                temperature=config.TIER2_MODIFICATION_TEMPERATURE,
            )

            combination_modification_pathway.setdefault(
                "modification_basis", "COMBINED_SOURCES"
            )
            combination_modification_pathway.setdefault(
                "source_ids", [s["pid"] for s in sources]
            )
            combination_modification_pathway.setdefault(
                "overall_viability", "NOT_VIABLE"
            )
            combination_modification_pathway.setdefault(
                "core_technology_modifications", []
            )
            combination_modification_pathway.setdefault("adaptations", [])
            combination_modification_pathway.setdefault("completeness_check", [])
            combination_modification_pathway.setdefault("unaddressable_gaps", [])
            combination_modification_pathway.setdefault("expert_review_questions", [])
            combination_modification_pathway.setdefault(
                "expert_review_evaluation",
                {
                    "warrants_expert_review": False,
                    "verdict": "",
                    "blocking_reasons": [],
                    "confidence": "LOW",
                    "recommendation": "",
                },
            )
    else:
        if not unaddressed_gaps:
            print(
                f"  [{nid}] Multi-source Stage 3: skipped — no remaining gaps after combination"
            )
        else:
            print(
                f"  [{nid}] Multi-source Stage 3: skipped — combination feasibility is LOW"
            )

    combination_result["combination_modification_pathway"] = (
        combination_modification_pathway
    )
    return combination_result


# DRY_RUN mocks


def _dry_run_combination(need: dict, sources: list[dict], gate: dict) -> dict:
    source_ids = [s["pid"] for s in sources]
    return {
        "evaluation_mode": "MULTI_SOURCE",
        "sources_evaluated": [
            {
                "source_id": s["pid"],
                "source_type": s["source_type"],
                "role": f"[DRY_RUN] Role for {s['pid']}",
                "match_level": s["s7"].get("technical_match", "PARTIAL"),
                "key_component": "[DRY_RUN] specific claim or passage",
            }
            for s in sources
        ],
        "combination_analysis": {
            "feasibility": "MEDIUM",
            "combination_rationale": f"[DRY_RUN] {source_ids} are complementary.",
            "complementarity_score": 0.65,
            "requirements_coverage": [],
            "integration_barriers": ["[DRY_RUN] integration barrier"],
            "integration_precedents": ["[DRY_RUN] analogous precedent"],
            "recommended_approach": "[DRY_RUN] Combine detection mechanism + field adaptation.",
        },
        "unaddressed_gaps": [
            {
                "requirement": "[DRY_RUN] Remaining gap requirement",
                "reason": "[DRY_RUN] Neither source addresses this even in combination.",
            }
        ],
        "recommended_approach": "[DRY_RUN] Combine detection mechanism + field adaptation.",
        "disclaimer": "FOR EXPERT EVALUATION ONLY. DRY RUN MOCK.",
        "expert_review_evaluation": {
            "warrants_expert_review": True,
            "verdict": "[DRY_RUN] Combination warrants expert review.",
            "blocking_reasons": [],
            "confidence": "MEDIUM",
            "recommendation": "[DRY_RUN] Expert should validate integration.",
        },
    }


# Batch API helpers


def build_gate_request(need: dict, sources: list[dict]) -> dict | None:
    """
    Build multi-source gate batch request dict.
    Returns None if should_run_multi_source() is False.
    sources: list of {pid, source_type, s5, s6, s7, patent_map_entry}
    """
    step7_results = {s["pid"]: s["s7"] for s in sources}
    step6_results = {s["pid"]: s["s6"] for s in sources}
    if not should_run_multi_source(step7_results, step6_results):
        return None

    nid = need.get("need_id", "")
    total_reqs = len(need.get("functional_requirements", []))
    user_prompt = _GATE_USER.format(
        need_id=nid,
        need_title=need.get("title", ""),
        total_requirements=total_reqs,
        hard_constraints_block=_format_requirements_block(
            need.get("hard_constraints", [])
        ),
        sources_gaps_block=_build_sources_gaps_block(sources),
    )
    return {
        "custom_id": f"{nid}__gate",
        "model": config.MODEL_TIER2,
        "system_prompt": _GATE_SYSTEM,
        "user_prompt": user_prompt,
        "max_tokens": 2000,
        "temperature": 0.0,
    }


def parse_gate_result(raw: dict) -> dict:
    """Parse gate batch result. Returns gate dict."""
    raw.setdefault(
        "step1",
        {
            "result": "PROCEED",
            "reason": "default",
            "incremental_requirements": 0,
            "incremental_percent": 0.0,
            "qualitative_improvements": [],
        },
    )
    raw.setdefault(
        "step2",
        {
            "result": "PROCEED",
            "reason": "default",
            "gap_filling_assessments": [],
        },
    )
    raw.setdefault(
        "step3",
        {
            "result": "PROCEED",
            "reason": "default",
            "derived_dimensions": [],
            "compatibility_matrix": [],
            "marginal_count": 0,
            "incompatible_count": 0,
        },
    )
    raw.setdefault(
        "step4",
        {
            "recommendation": "ESCALATE",
            "confidence": "LOW",
            "skip_reason": None,
            "caution_notes": None,
        },
    )
    raw.setdefault("opus_context", None)
    raw.setdefault("sources_evaluated", [])
    raw.setdefault("recommended_combination", {})
    return raw


def build_combo_request(need: dict, gate: dict, sources: list[dict]) -> dict | None:
    """
    Build combination analysis batch request dict.
    Returns None if gate recommends SKIP.
    """
    rec = gate.get("step4", {}).get("recommendation", "SKIP")
    if rec == "SKIP":
        return None

    nid = need.get("need_id", "")
    gate_s1 = gate.get("step1", {})
    gate_s2 = gate.get("step2", {})
    addressable = [
        {"requirement": imp.get("requirement", ""), "how": imp.get("evidence", "")}
        for imp in gate_s1.get("qualitative_improvements", [])
    ]
    for a in gate_s2.get("gap_filling_assessments", []):
        if a.get("specificity") == "SPECIFIC":
            addressable.append(
                {
                    "requirement": a.get("requirement", ""),
                    "how": a.get("supporting_text", ""),
                }
            )

    opus_preamble = _render_opus_context(gate)
    base_prompt = _COMBINATION_USER_TEMPLATE.format(
        need_id=nid,
        need_title=need.get("title", ""),
        addressable_reqs_block=_addressable_reqs_block(addressable),
        functional_requirements_block=_format_requirements_block(
            need.get("functional_requirements", [])
        ),
        hard_constraints_block=_format_requirements_block(
            need.get("hard_constraints", [])
        ),
        sources_block=_format_source_block(sources),
        evaluation_summary=_format_evaluation_summary(sources),
    )
    user_prompt = (opus_preamble + base_prompt) if opus_preamble else base_prompt

    return {
        "custom_id": f"{nid}__combo",
        "model": config.MODEL_MODIFICATION,
        "system_prompt": _COMBINATION_SYSTEM,
        "user_prompt": user_prompt,
        "max_tokens": config.TIER2_MODIFICATION_MAX_TOKENS,
        "temperature": config.TIER2_MODIFICATION_TEMPERATURE,
    }


def parse_combo_result(raw: dict) -> dict:
    """Parse combo batch result."""
    raw.setdefault("evaluation_mode", "MULTI_SOURCE")
    raw.setdefault("sources_evaluated", [])
    raw.setdefault("combination_analysis", {})
    raw.setdefault("unaddressed_gaps", [])
    raw.setdefault("recommended_approach", "")
    raw.setdefault("expert_review_questions", [])
    raw.setdefault(
        "disclaimer",
        "FOR EXPERT EVALUATION ONLY. NOT A VALIDATED IMPLEMENTATION PATHWAY. "
        "Generated by AI pipeline for ISEF scientific research.",
    )
    raw.setdefault(
        "expert_review_evaluation",
        {
            "warrants_expert_review": False,
            "verdict": "No expert_review_evaluation returned.",
            "blocking_reasons": [],
            "confidence": "LOW",
            "recommendation": "",
        },
    )
    return raw


def _dry_run_mod_pathway(
    need: dict, sources: list[dict], unaddressed_gaps: list[dict]
) -> dict:
    return {
        "modification_basis": "COMBINED_SOURCES",
        "source_ids": [s["pid"] for s in sources],
        "overall_viability": "PARTIALLY_VIABLE",
        "viability_summary": "[DRY_RUN] Combined base can be modified to address some remaining gaps.",
        "core_technology_modifications": [
            {
                "barrier": g.get("requirement", "[DRY_RUN gap]"),
                "modification_type": "detection chemistry",
                "modification_scope": "SUBSTANTIAL",
                "scope_justification": "[DRY_RUN]",
                "starting_component": "[DRY_RUN] specific combined-base component",
                "technical_description": "[DRY_RUN] specific modification",
                "analogous_technology": "[DRY_RUN] analogous technology",
                "feasibility": "MEDIUM",
                "feasibility_justification": "[DRY_RUN] evidence",
                "feasibility_assumptions": "[DRY_RUN] assumptions",
                "remaining_gaps": "[DRY_RUN] what remains",
            }
            for g in unaddressed_gaps[:3]
        ],
        "adaptations": [],
        "completeness_check": [],
        "unaddressable_gaps": [],
        "expert_review_questions": [],
        "disclaimer": "FOR EXPERT EVALUATION ONLY. Combined-source modification pathway. DRY RUN.",
        "expert_review_evaluation": {
            "warrants_expert_review": True,
            "verdict": "[DRY_RUN] Combined modification warrants expert review.",
            "blocking_reasons": [],
            "confidence": "MEDIUM",
            "recommendation": "[DRY_RUN] Validate modification feasibility.",
        },
    }
