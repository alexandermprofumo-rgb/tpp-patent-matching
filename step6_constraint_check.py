"""Checks each hard constraint of a need against the patent text with Haiku and blocks
the patent on any violation.

Each constraint comes back as VIOLATION, which needs a quote showing the patent
contradicts it, NO_VIOLATION, or UNCLEAR when the patent says nothing, which goes to
human review. A violation is a gate, not a weight.
"""

import config
import llm_client

SYSTEM_PROMPT = (
    "You are checking whether a patent explicitly violates deployment constraints "
    "for use in low-resource healthcare settings. "
    "The default verdict when a patent is silent on a constraint is NO_VIOLATION — "
    "silence is not a problem. "
    "Only flag VIOLATION when the patent text explicitly contradicts a constraint. "
    "Only flag UNCLEAR when the patent describes something partially relevant to the "
    "constraint but the evidence is genuinely ambiguous — for example, the patent "
    "describes powered operation but does not specify whether battery or mains. "
    "Every VIOLATION verdict requires a verbatim quote from the patent text."
)

USER_PROMPT_TEMPLATE = """\
== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}

HARD CONSTRAINTS (must not be violated):
{constraints_block}

== PATENT TEXT ==
Patent ID: {patent_id}
Title: {patent_title}
Abstract: {abstract}

{claims_block}

== TASK ==
For each hard constraint listed above, determine whether the patent text \
explicitly violates it.

Rules:
- NO_VIOLATION: the patent text contains nothing that contradicts this constraint,
  INCLUDING when the patent simply does not mention it. Silence = NO_VIOLATION.
- VIOLATION: the patent text explicitly contradicts the constraint (requires verbatim quote)
- UNCLEAR: the patent describes something partially relevant to the constraint but the
  evidence is genuinely ambiguous (e.g. describes powered operation but does not specify
  battery vs. mains power). Only use UNCLEAR when there is actual described ambiguity,
  not merely missing information.

Return a JSON object with:
  - "constraint_verdicts": object mapping each constraint text to one of \
VIOLATION / NO_VIOLATION / UNCLEAR
  - "violation_evidence": object mapping violated constraints to verbatim quotes
  - "hard_violation_count": integer count of VIOLATION verdicts
  - "overall": "FLAGGED" if hard_violation_count > 0, else "CLEAR"
  - "unclear_constraints": list of constraint texts marked UNCLEAR

Return ONLY the JSON object. No commentary.
"""

_NO_CONSTRAINTS_RESULT = {
    "constraint_verdicts": {},
    "violation_evidence": {},
    "hard_violation_count": 0,
    "overall": "CLEAR",
    "unclear_constraints": [],
    "violations": [],
    "_skipped": "no_hard_constraints",
}


def _format_constraints_block(constraints: list) -> str:
    if not constraints:
        return "(No hard constraints listed for this need)"
    return "\n".join(f"{i + 1}. {c}" for i, c in enumerate(constraints))


def _format_claims_block(claims: list[dict] | None) -> str:
    if not claims:
        return "(Claims text not available)"
    lines = []
    for c in claims[:8]:
        lines.append(f"Claim {c['claim_number']}: {c['claim_text']}")
    return "CLAIMS:\n" + "\n\n".join(lines)


def check_constraints(
    need: dict,
    step5_result: dict,
    patent_map: dict,
) -> dict:
    """
    Run Tier 3 constraint check for one patent.

    Returns dict with: patent_id, constraint_verdicts, violation_evidence,
                       hard_violation_count, overall, unclear_constraints
    """
    patent_id = step5_result["patent_id"]
    constraints = need.get("hard_constraints") or []

    if not constraints:
        result = dict(_NO_CONSTRAINTS_RESULT)
        result["patent_id"] = patent_id
        return result

    patent_info = patent_map.get(patent_id, {})

    user_prompt = USER_PROMPT_TEMPLATE.format(
        need_id=need.get("need_id", ""),
        need_title=need.get("title", ""),
        constraints_block=_format_constraints_block(constraints),
        patent_id=patent_id,
        patent_title=patent_info.get("title", ""),
        abstract=(patent_info.get("abstract") or "")[:500],
        claims_block=_format_claims_block(step5_result.get("claims")),
    )

    raw = llm_client.call(
        step="step6_constraint_check",
        need_id=need.get("need_id", ""),
        patent_id=patent_id,
        pipeline_tier="tier3",
        model=config.MODEL_TIER1,  # Haiku, hard gate, not deep analysis
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=config.TIER2_CONSTRAINT_MAX_TOKENS,
        temperature=config.TIER2_CONSTRAINT_TEMPERATURE,
    )

    # a VIOLATION without a quote is demoted to UNCLEAR
    verdicts = raw.get("constraint_verdicts", {})
    evidence = raw.get("violation_evidence", {})
    for constraint_text, verdict in list(verdicts.items()):
        if verdict == "VIOLATION" and not evidence.get(constraint_text):
            verdicts[constraint_text] = "UNCLEAR"

    violation_count = sum(1 for v in verdicts.values() if v == "VIOLATION")
    violated_constraints = [c for c, v in verdicts.items() if v == "VIOLATION"]
    unclear = [c for c, v in verdicts.items() if v == "UNCLEAR"]
    overall = "FLAGGED" if violation_count > 0 else "CLEAR"

    return {
        "patent_id": patent_id,
        "constraint_verdicts": verdicts,
        "violation_evidence": evidence,
        "hard_violation_count": violation_count,
        "violations": violated_constraints,
        "overall": overall,
        "unclear_constraints": unclear,
    }


# Batch API helpers


def build_batch_request(need: dict, s5: dict, patent_map: dict) -> dict:
    """Build one constraint check batch request dict."""
    nid = need.get("need_id", "")
    patent_id = s5["patent_id"]
    constraints = need.get("hard_constraints") or []
    patent_info = patent_map.get(patent_id, {})

    user_prompt = USER_PROMPT_TEMPLATE.format(
        need_id=nid,
        need_title=need.get("title", ""),
        constraints_block=_format_constraints_block(constraints),
        patent_id=patent_id,
        patent_title=patent_info.get("title", ""),
        abstract=(patent_info.get("abstract") or "")[:500],
        claims_block=_format_claims_block(s5.get("claims")),
    )
    return {
        "custom_id": f"{nid}__{patent_id}__s6",
        "model": config.MODEL_TIER1,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "max_tokens": config.TIER2_CONSTRAINT_MAX_TOKENS,
        "temperature": config.TIER2_CONSTRAINT_TEMPERATURE,
    }


def parse_batch_result(s5: dict, raw: dict) -> dict:
    """Parse one constraint check batch result. Returns s6 dict."""
    patent_id = s5["patent_id"]

    # a VIOLATION without a quote is demoted to UNCLEAR
    verdicts = raw.get("constraint_verdicts", {})
    evidence = raw.get("violation_evidence", {})
    for constraint_text, verdict in list(verdicts.items()):
        if verdict == "VIOLATION" and not evidence.get(constraint_text):
            verdicts[constraint_text] = "UNCLEAR"

    violation_count = sum(1 for v in verdicts.values() if v == "VIOLATION")
    violated_constraints = [c for c, v in verdicts.items() if v == "VIOLATION"]
    unclear = [c for c, v in verdicts.items() if v == "UNCLEAR"]
    overall = "FLAGGED" if violation_count > 0 else "CLEAR"

    return {
        "patent_id": patent_id,
        "constraint_verdicts": verdicts,
        "violation_evidence": evidence,
        "hard_violation_count": violation_count,
        "violations": violated_constraints,
        "overall": overall,
        "unclear_constraints": unclear,
    }
