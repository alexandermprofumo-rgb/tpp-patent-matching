"""Combines the claims analysis and the constraint check into one verdict per patent
using Haiku.

The output gives technical_match (STRONG, PARTIAL or WEAK), evidence_quality
(WELL_SUPPORTED, PLAUSIBLE or SPECULATIVE), a confidence from 0 to 1 and a one-paragraph
justification grounded in the patent text.
"""

import config
import llm_client

SYSTEM_PROMPT = (
    "You are synthesising a final assessment of whether an expired patent can address "
    "a WHO-identified unmet healthcare technology need in low-resource settings. "
    "Base every claim strictly on the evidence provided. "
    "Your justification must cite specific text from the patent. "
    "Do not speculate beyond what the patent text supports."
)

USER_PROMPT_TEMPLATE = """\
== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}

Functional requirements: {n_requirements} total, {n_covered} covered \
({coverage_pct}% coverage)
Hard constraint violations: {violation_count} ({constraint_overall})

Uncovered requirements:
{uncovered_block}

Violated constraints:
{violations_block}

== PATENT ==
Patent ID: {patent_id}
Title: {patent_title}
Abstract: {abstract}

Tier 2 verdict: {step5_verdict}

== TASK ==
Synthesise a final assessment of this patent's suitability for the need above.

Return a JSON object with:
  - "technical_match": "STRONG" (patent directly addresses the core need with \
minimal adaptation), "PARTIAL" (patent addresses part of the need or requires \
moderate adaptation), or "WEAK" (patent is tangentially related or requires \
substantial re-engineering)
  - "evidence_quality": "WELL_SUPPORTED" (multiple specific claims directly \
address requirements), "PLAUSIBLE" (abstract or general claims suggest relevance), \
or "SPECULATIVE" (match relies on inference not grounded in patent text)
  - "confidence": a float from 0.0 to 1.0 reflecting your certainty in the \
technical_match verdict
  - "justification": one paragraph (3-5 sentences) explaining the verdict, \
citing at least one specific passage from the patent text

Return ONLY the JSON object. No commentary.
"""


def _format_list_block(items: list, empty_msg: str = "None") -> str:
    if not items:
        return f"  {empty_msg}"
    return "\n".join(f"  - {item}" for item in items)


def synthesise(
    need: dict,
    step5_result: dict,
    step6_result: dict,
    patent_map: dict,
) -> dict:
    """
    Run synthesis for one patent.

    Returns dict with: patent_id, technical_match, evidence_quality,
                       confidence, justification
    """
    patent_id = step5_result["patent_id"]
    patent_info = patent_map.get(patent_id, {})

    n_requirements = step5_result.get("n_requirements", 0)
    n_covered = step5_result.get("n_covered", 0)
    coverage_pct = round(100 * n_covered / n_requirements) if n_requirements else 0
    uncovered = step5_result.get("uncovered_requirements", [])
    violation_count = step6_result.get("hard_violation_count", 0)
    constraint_overall = step6_result.get("overall", "CLEAR")

    violated_constraints = [
        c
        for c, v in step6_result.get("constraint_verdicts", {}).items()
        if v == "VIOLATION"
    ]

    user_prompt = USER_PROMPT_TEMPLATE.format(
        need_id=need.get("need_id", ""),
        need_title=need.get("title", ""),
        n_requirements=n_requirements,
        n_covered=n_covered,
        coverage_pct=coverage_pct,
        violation_count=violation_count,
        constraint_overall=constraint_overall,
        uncovered_block=_format_list_block(uncovered, "All requirements covered"),
        violations_block=_format_list_block(violated_constraints, "No violations"),
        patent_id=patent_id,
        patent_title=patent_info.get("title", ""),
        abstract=(patent_info.get("abstract") or "")[:500],
        step5_verdict=step5_result.get("verdict", ""),
    )

    raw = llm_client.call(
        step="step7_synthesis",
        need_id=need.get("need_id", ""),
        patent_id=patent_id,
        pipeline_tier="synthesis",
        model=config.MODEL_TIER1,  # Haiku
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=1024,
        temperature=0.1,
    )

    technical_match = str(raw.get("technical_match", "WEAK")).upper()
    if technical_match not in ("STRONG", "PARTIAL", "WEAK"):
        technical_match = "WEAK"

    evidence_quality = str(raw.get("evidence_quality", "SPECULATIVE")).upper()
    if evidence_quality not in ("WELL_SUPPORTED", "PLAUSIBLE", "SPECULATIVE"):
        evidence_quality = "SPECULATIVE"

    try:
        confidence = float(raw.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = 0.0

    justification = str(raw.get("justification", ""))

    return {
        "patent_id": patent_id,
        "technical_match": technical_match,
        "evidence_quality": evidence_quality,
        "confidence": round(confidence, 3),
        "justification": justification,
        "coverage_pct": coverage_pct,
        "violation_count": violation_count,
    }


# Batch API helpers


def build_batch_request(need: dict, s5: dict, patent_map: dict) -> dict:
    """Builds one synthesis request for the batch API.

    In batch mode the constraint check runs in parallel with synthesis, so the prompt
    leaves out constraint data (violation_count 0, overall CLEAR). The Phase 5 gate
    reads s6 directly.
    """
    nid = need.get("need_id", "")
    patent_id = s5["patent_id"]
    patent_info = patent_map.get(patent_id, {})

    n_requirements = s5.get("n_requirements", 0)
    n_covered = s5.get("n_covered", 0)
    coverage_pct = round(100 * n_covered / n_requirements) if n_requirements else 0
    uncovered = s5.get("uncovered_requirements", [])

    user_prompt = USER_PROMPT_TEMPLATE.format(
        need_id=nid,
        need_title=need.get("title", ""),
        n_requirements=n_requirements,
        n_covered=n_covered,
        coverage_pct=coverage_pct,
        violation_count=0,
        constraint_overall="CLEAR",
        uncovered_block=_format_list_block(uncovered, "All requirements covered"),
        violations_block=_format_list_block([], "No violations"),
        patent_id=patent_id,
        patent_title=patent_info.get("title", ""),
        abstract=(patent_info.get("abstract") or "")[:500],
        step5_verdict=s5.get("verdict", ""),
    )
    return {
        "custom_id": f"{nid}__{patent_id}__s7",
        "model": config.MODEL_TIER1,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "max_tokens": 1024,
        "temperature": 0.1,
    }


def parse_batch_result(s5: dict, raw: dict) -> dict:
    """Parse one synthesis batch result. Returns s7 dict."""
    patent_id = s5["patent_id"]

    technical_match = str(raw.get("technical_match", "WEAK")).upper()
    if technical_match not in ("STRONG", "PARTIAL", "WEAK"):
        technical_match = "WEAK"

    evidence_quality = str(raw.get("evidence_quality", "SPECULATIVE")).upper()
    if evidence_quality not in ("WELL_SUPPORTED", "PLAUSIBLE", "SPECULATIVE"):
        evidence_quality = "SPECULATIVE"

    try:
        confidence = float(raw.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = 0.0

    justification = str(raw.get("justification", ""))

    n_requirements = s5.get("n_requirements", 0)
    n_covered = s5.get("n_covered", 0)
    coverage_pct = round(100 * n_covered / n_requirements) if n_requirements else 0

    return {
        "patent_id": patent_id,
        "technical_match": technical_match,
        "evidence_quality": evidence_quality,
        "confidence": round(confidence, 3),
        "justification": justification,
        "coverage_pct": coverage_pct,
        "violation_count": 0,  # will be updated from s6 after parallel phases complete
    }
