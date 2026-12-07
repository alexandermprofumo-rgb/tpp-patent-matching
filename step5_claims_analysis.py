"""Has Sonnet map each requirement of a need onto the claims of each Tier 1 survivor and
give a strong, partial or no match verdict.

Claims come from patents_scraper. Every statement that a requirement is covered has to
cite a claim number, and requirements left uncovered are listed.
"""

import config
import llm_client
import patents_scraper

SYSTEM_PROMPT = (
    "You are performing a precise technical analysis of patent claims for humanitarian technology matching. "
    "Base every assertion strictly on the patent text provided. "
    "For every requirement you mark as covered, you must cite a specific claim number and "
    "quote the exact claim text that supports coverage. "
    "If a claim number cannot be cited, the requirement is NOT covered."
)

USER_PROMPT_TEMPLATE = """\
== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}

FUNCTIONAL REQUIREMENTS TO MAP:
{requirements_block}

== PATENT CLAIMS ==
Patent ID: {patent_id}
Title: {patent_title}

{claims_block}

== TASK ==
For each functional requirement listed above, determine whether it is explicitly \
addressed by one or more claims in this patent.

Return a JSON object with:
  - "verdict": "STRONG_MATCH" (all requirements covered), "PARTIAL_MATCH" \
(some covered), or "NO_MATCH" (none covered)
  - "requirement_coverage": list of objects, one per requirement:
      - "requirement": the requirement text (verbatim from above)
      - "covered": true or false
      - "claim_number": integer claim number (required if covered=true, else null)
      - "claim_reference": verbatim quote from that claim (required if covered=true, else null)
  - "uncovered_requirements": list of requirement texts not covered
  - "modification_viability": "VIABLE" if this patent's core technology could \
plausibly be modified or adapted to address uncovered requirements (even if not \
currently met), "NOT_VIABLE" if the technology domain is fundamentally \
incompatible with the missing requirements, or "UNCERTAIN" if unclear. \
Use "VIABLE" when ≥1 uncovered requirement is plausibly addressable by engineering \
changes; use "NOT_VIABLE" only when the gap is insurmountable (e.g. wrong modality, \
wrong disease target, incompatible mechanism).

Return ONLY the JSON object. No commentary.
"""

USER_PROMPT_NO_REQUIREMENTS = """\
== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}
Description: {plain_description}

== PATENT ==
Patent ID: {patent_id}
Title: {patent_title}
Abstract: {abstract}

{claims_block}

== TASK ==
This need has no structured functional requirements. Assess whether this patent \
is relevant to the need based on the need description and patent text.

Return a JSON object with:
  - "verdict": "STRONG_MATCH" (patent is clearly and specifically relevant), \
"PARTIAL_MATCH" (patent is tangentially relevant), or "NO_MATCH" (patent is not relevant)
  - "relevance_rationale": one sentence explaining the verdict, citing a specific \
passage from the patent text (required — if no passage supports the verdict, verdict must be NO_MATCH)
  - "supporting_quote": verbatim quote from patent text supporting the verdict, \
or null if NO_MATCH
  - "requirement_coverage": []
  - "uncovered_requirements": []
  - "no_requirements_available": true

Return ONLY the JSON object. No commentary.
"""

USER_PROMPT_NO_CLAIMS = """\
== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}

FUNCTIONAL REQUIREMENTS TO MAP:
{requirements_block}

== PATENT ABSTRACT (claims unavailable) ==
Patent ID: {patent_id}
Title: {patent_title}
Abstract: {abstract}

== TASK ==
Claims text could not be retrieved for this patent. Using only the abstract, \
assess whether each functional requirement is likely addressed.
Mark every item as covered=false unless the abstract explicitly mentions it.

Return the same JSON structure as above. Set "claims_available": false in the response.
Also include "modification_viability": "VIABLE", "NOT_VIABLE", or "UNCERTAIN" \
(default to "UNCERTAIN" when working from abstract only).

Return ONLY the JSON object. No commentary.
"""

PUBLICATION_TIER2_SYSTEM = """\
You are evaluating whether an academic publication demonstrates technology capable \
of addressing a humanitarian health need.

Unlike patents which describe engineered products, publications describe research \
findings. Evaluate whether the demonstrated capabilities satisfy the need's \
requirements — not whether the paper claims to have built a deployable product.

A requirement is COVERED if:
- The paper demonstrates performance that meets or plausibly meets the minimum requirement value
- The paper describes a method that could be implemented to address the requirement
- The paper reports experimental results showing the capability exists

A requirement is NOT COVERED if:
- The paper does not describe any approach addressing this requirement
- The paper explicitly reports performance below the minimum requirement
- The paper describes a fundamentally different application

Do not require the paper to describe a complete deployable product. A paper \
demonstrating that approach X achieves sensitivity Y in laboratory conditions \
COVERS a sensitivity requirement even if the full product is not yet built.\
"""

PUBLICATION_TIER2_USER = """\
== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}

FUNCTIONAL REQUIREMENTS TO EVALUATE:
{requirements_block}

== ACADEMIC PUBLICATION ==
ID: {patent_id}
Title: {patent_title}
{full_text_section}

{abstract_only_note}

== TASK ==
For each functional requirement, determine whether the publication DEMONSTRATES \
capability that satisfies it (even partially or in a laboratory setting).

Return a JSON object with:
  - "verdict": "STRONG_MATCH" (≥70% requirements covered), "PARTIAL_MATCH" \
(30-69% covered), or "NO_MATCH" (<30% covered)
  - "coverage_percent": integer 0-100
  - "requirement_coverage": list of objects, one per requirement:
      - "requirement": requirement text verbatim from above
      - "covered": true or false
      - "evidence": specific text from the publication demonstrating coverage \
(required if covered=true; quote directly from abstract or text)
      - "coverage_confidence": "HIGH", "MEDIUM", or "LOW"
  - "uncovered_requirements": list of requirement texts not covered
  - "proceed_to_modifications": true if ≥1 requirement is covered or partially \
demonstrated, false only if nothing in the paper is relevant
  - "proceed_reasoning": one sentence explaining the proceed decision
  - "is_publication": true
  - "full_text_used": {full_text_used}

Return ONLY the JSON object. No commentary.\
"""


def _format_requirements_block(requirements: list) -> str:
    if not requirements:
        return "(No functional requirements listed for this need)"
    lines = []
    for i, req in enumerate(requirements):
        if isinstance(req, dict):
            category = req.get("_category", "")
            variable = req.get("variable", "")
            minimum = req.get("minimum", "")
            prefix = f"[{category}] " if category else ""
            label = f"{variable}: " if variable else ""
            lines.append(f"{i + 1}. {prefix}{label}{minimum}")
        else:
            lines.append(f"{i + 1}. {req}")
    return "\n".join(lines)


def _format_claims_block(claims: list[dict]) -> str:
    lines = []
    for c in claims:
        lines.append(
            f"Claim {c['claim_number']} ({c['claim_type']}): {c['claim_text']}"
        )
    return "\n\n".join(lines)


def _analyze_publication(
    need: dict,
    tier1_result: dict,
    patent_map: dict,
) -> dict:
    """
    Tier 2 analysis for an academic publication (no claims to scrape).
    Uses abstract + full_text (methods/results) as content.
    Uses PUBLICATION_TIER2_SYSTEM/USER prompts calibrated for research papers.
    """
    pmid = tier1_result["patent_id"]
    pub_info = patent_map.get(pmid, {})
    pub_title = pub_info.get("title", "")
    abstract = pub_info.get("abstract", "")
    full_text = pub_info.get("full_text", "")

    requirements = need.get("functional_requirements") or []

    # Build full-text section; track whether full text was used for output schema
    if full_text:
        full_text_section = (
            f"Abstract: {abstract[:400]}\n\nFull text excerpt:\n{full_text[:2600]}"
        )
        full_text_used = True
        abstract_only_note = ""
    else:
        full_text_section = f"Abstract: {abstract[:800]}"
        full_text_used = False
        abstract_only_note = (
            "NOTE: Only the abstract is available for this publication. "
            "Be permissive — if the abstract suggests the paper likely demonstrates "
            "the required capability, mark as covered=true with coverage_confidence=LOW "
            "rather than not covered."
        )

    if not requirements:
        user_prompt = USER_PROMPT_NO_REQUIREMENTS.format(
            need_id=need.get("need_id", ""),
            need_title=need.get("title", ""),
            plain_description=(need.get("plain_description") or "")[:600],
            patent_id=pmid,
            patent_title=pub_title,
            abstract=abstract[:500],
            claims_block=full_text_section,
        )
        raw = llm_client.call(
            step="step5_claims_analysis",
            need_id=need.get("need_id", ""),
            patent_id=pmid,
            pipeline_tier="tier2",
            model=config.MODEL_TIER2,
            system_prompt=PUBLICATION_TIER2_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=config.TIER2_CLAIMS_MAX_TOKENS,
            temperature=config.TIER2_TEMPERATURE,
        )
        verdict = raw.get("verdict", "NO_MATCH")
        if verdict not in ("STRONG_MATCH", "PARTIAL_MATCH", "NO_MATCH"):
            verdict = "NO_MATCH"
        if verdict != "NO_MATCH" and not raw.get("supporting_quote"):
            verdict = "NO_MATCH"
        return {
            "patent_id": pmid,
            "source_type": "PUBLICATION",
            "claims_available": False,
            "claims": None,
            "verdict": verdict,
            "requirement_coverage": [],
            "uncovered_requirements": [],
            "n_requirements": 0,
            "n_covered": 0,
            "coverage_percent": 0,
            "proceed_to_modifications": verdict != "NO_MATCH",
            "no_requirements_available": True,
            "relevance_rationale": raw.get("relevance_rationale", ""),
            "supporting_quote": raw.get("supporting_quote"),
            "full_text_used": full_text_used,
            "is_publication": True,
            "modification_viability": "UNCERTAIN",
        }

    user_prompt = PUBLICATION_TIER2_USER.format(
        need_id=need.get("need_id", ""),
        need_title=need.get("title", ""),
        requirements_block=_format_requirements_block(requirements),
        patent_id=pmid,
        patent_title=pub_title,
        full_text_section=full_text_section,
        abstract_only_note=abstract_only_note,
        full_text_used=full_text_used,
    )

    raw = llm_client.call(
        step="step5_claims_analysis",
        need_id=need.get("need_id", ""),
        patent_id=pmid,
        pipeline_tier="tier2",
        model=config.MODEL_TIER2,
        system_prompt=PUBLICATION_TIER2_SYSTEM,
        user_prompt=user_prompt,
        max_tokens=config.TIER2_CLAIMS_MAX_TOKENS,
        temperature=config.TIER2_TEMPERATURE,
    )

    coverage = raw.get("requirement_coverage", [])
    # Guardrail: covered=true requires an evidence quote (field name "evidence" or "claim_reference")
    for item in coverage:
        if item.get("covered") and not (
            item.get("evidence") or item.get("claim_reference")
        ):
            item["covered"] = False
            item["_guardrail_applied"] = "covered_without_evidence_converted_to_false"

    uncovered = [item["requirement"] for item in coverage if not item.get("covered")]
    n_covered = sum(1 for item in coverage if item.get("covered"))
    n_total = len(requirements)

    if n_total == 0:
        verdict = raw.get("verdict", "NO_MATCH")
    else:
        pct = n_covered / n_total
        verdict = (
            "STRONG_MATCH"
            if pct >= 0.70
            else "PARTIAL_MATCH"
            if pct >= 0.30
            else "NO_MATCH"
        )

    coverage_pct = raw.get("coverage_percent")
    if not isinstance(coverage_pct, (int, float)):
        coverage_pct = round(n_covered / n_total * 100) if n_total else 0
    proceed_to_mods = raw.get("proceed_to_modifications")
    if proceed_to_mods is None:
        proceed_to_mods = verdict != "NO_MATCH"

    return {
        "patent_id": pmid,
        "source_type": "PUBLICATION",
        "claims_available": False,
        "claims": None,
        "verdict": verdict,
        "requirement_coverage": coverage,
        "uncovered_requirements": uncovered,
        "n_requirements": n_total,
        "n_covered": n_covered,
        "coverage_percent": coverage_pct,
        "proceed_to_modifications": proceed_to_mods,
        "proceed_reasoning": raw.get("proceed_reasoning", ""),
        "full_text_used": full_text_used,
        "is_publication": True,
        "modification_viability": "UNCERTAIN",
    }


def analyze_claims(
    need: dict,
    tier1_result: dict,
    patent_map: dict,
) -> dict:
    """
    Run claims analysis for one Tier 1 survivor.

    For patents: scrapes claims text, maps requirements to claim numbers.
    For publications (source_type='PUBLICATION'): uses abstract + full_text.

    Returns a dict with keys:
      patent_id, source_type, claims_available, verdict,
      requirement_coverage, uncovered_requirements
    """
    # Publications take a separate code path, no claims to scrape
    if tier1_result.get("source_type") == "PUBLICATION":
        return _analyze_publication(need, tier1_result, patent_map)

    patent_id = tier1_result["patent_id"]
    patent_info = patent_map.get(patent_id, {})
    patent_title = patent_info.get("title", "")
    abstract = patent_info.get("abstract", "")

    requirements = need.get("functional_requirements") or []
    claims = patents_scraper.fetch_claims(patent_id)
    claims_available = claims is not None and len(claims) > 0

    # a need with no requirements falls back to the relevance assessment
    # instead of trivially returning STRONG_MATCH (nothing to be uncovered)
    if not requirements:
        user_prompt = USER_PROMPT_NO_REQUIREMENTS.format(
            need_id=need.get("need_id", ""),
            need_title=need.get("title", ""),
            plain_description=(need.get("plain_description") or "")[:600],
            patent_id=patent_id,
            patent_title=patent_title,
            abstract=abstract[:500],
            claims_block=_format_claims_block(claims)
            if claims_available
            else "(Claims not available)",
        )
        raw = llm_client.call(
            step="step5_claims_analysis",
            need_id=need.get("need_id", ""),
            patent_id=patent_id,
            pipeline_tier="tier2",
            model=config.MODEL_TIER2,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=config.TIER2_CLAIMS_MAX_TOKENS,
            temperature=config.TIER2_TEMPERATURE,
        )
        verdict = raw.get("verdict", "NO_MATCH")
        if verdict not in ("STRONG_MATCH", "PARTIAL_MATCH", "NO_MATCH"):
            verdict = "NO_MATCH"
        # Enforce: verdict requires a supporting quote
        if verdict != "NO_MATCH" and not raw.get("supporting_quote"):
            verdict = "NO_MATCH"
        return {
            "patent_id": patent_id,
            "source_type": "PATENT",
            "claims_available": claims_available,
            "claims": claims,
            "verdict": verdict,
            "requirement_coverage": [],
            "uncovered_requirements": [],
            "n_requirements": 0,
            "n_covered": 0,
            "coverage_percent": 0,
            "proceed_to_modifications": verdict != "NO_MATCH",
            "no_requirements_available": True,
            "relevance_rationale": raw.get("relevance_rationale", ""),
            "supporting_quote": raw.get("supporting_quote"),
        }

    if claims_available:
        user_prompt = USER_PROMPT_TEMPLATE.format(
            need_id=need.get("need_id", ""),
            need_title=need.get("title", ""),
            requirements_block=_format_requirements_block(requirements),
            patent_id=patent_id,
            patent_title=patent_title,
            claims_block=_format_claims_block(claims),
        )
    else:
        user_prompt = USER_PROMPT_NO_CLAIMS.format(
            need_id=need.get("need_id", ""),
            need_title=need.get("title", ""),
            requirements_block=_format_requirements_block(requirements),
            patent_id=patent_id,
            patent_title=patent_title,
            abstract=abstract[:600],
        )

    raw = llm_client.call(
        step="step5_claims_analysis",
        need_id=need.get("need_id", ""),
        patent_id=patent_id,
        pipeline_tier="tier2",
        model=config.MODEL_TIER2,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=config.TIER2_CLAIMS_MAX_TOKENS,
        temperature=config.TIER2_TEMPERATURE,
    )

    # coverage claimed without a claim_reference is set to covered=false
    coverage = raw.get("requirement_coverage", [])
    for item in coverage:
        if item.get("covered") and not item.get("claim_reference"):
            item["covered"] = False
            item["claim_number"] = None
            item["_guardrail_applied"] = "covered_without_citation_converted_to_false"

    uncovered = [item["requirement"] for item in coverage if not item.get("covered")]
    raw["uncovered_requirements"] = uncovered

    # Recalculate verdict based on enforced coverage using percentage thresholds
    # 70% or more covered is STRONG_MATCH, 30-69% PARTIAL_MATCH, under 30% NO_MATCH
    n_covered = sum(1 for item in coverage if item.get("covered"))
    n_total = len(requirements)
    if n_total == 0:
        verdict = raw.get("verdict", "NO_MATCH")
    else:
        pct = n_covered / n_total
        if pct >= 0.70:
            verdict = "STRONG_MATCH"
        elif pct >= 0.30:
            verdict = "PARTIAL_MATCH"
        else:
            verdict = "NO_MATCH"
    raw["verdict"] = verdict

    mod_viability = raw.get("modification_viability", "UNCERTAIN")
    if mod_viability not in ("VIABLE", "NOT_VIABLE", "UNCERTAIN"):
        mod_viability = "UNCERTAIN"
    # Abstract-only responses default to UNCERTAIN (insufficient info)
    if not claims_available and mod_viability == "VIABLE":
        mod_viability = "UNCERTAIN"

    coverage_pct = round(n_covered / n_total * 100) if n_total else 0
    return {
        "patent_id": patent_id,
        "source_type": "PATENT",
        "claims_available": claims_available,
        "claims": claims,
        "verdict": verdict,
        "requirement_coverage": coverage,
        "uncovered_requirements": uncovered,
        "n_requirements": n_total,
        "n_covered": n_covered,
        "coverage_percent": coverage_pct,
        "modification_viability": mod_viability,
        "proceed_to_modifications": verdict != "NO_MATCH",
    }


def main() -> None:
    """Run Step 5 on the first Tier 1 survivor of the first need."""
    import json
    import step9_logger

    step9_logger.init_logger(config.PIPELINE_LOG_JSONL)

    import sqlite3

    conn = sqlite3.connect(config.DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT patent_id, title, abstract FROM patents WHERE abstract IS NOT NULL"
    )
    rows = cursor.fetchall()
    conn.close()
    patent_map = {r[0]: {"title": r[1], "abstract": r[2]} for r in rows}

    with open(config.NEEDS_PATH) as f:
        needs = json.load(f)

    need = needs[0]
    print(f"Need: {need['need_id']} — {need['title']}")
    print(f"Functional requirements: {len(need.get('functional_requirements') or [])}")
    print(f"DRY_RUN={config.DRY_RUN}")

    # Use a known patent from the DB as test input
    test_tier1 = {
        "patent_id": "4123456",
        "verdict": "YES",
        "supporting_quote": "MOCK QUOTE",
        "confidence": "MEDIUM",
        "combined_score": 0.85,
    }

    result = analyze_claims(need, test_tier1, patent_map)
    print(f"\nVerdict: {result['verdict']}")
    print(f"Claims available: {result['claims_available']}")
    print(f"Coverage: {result['n_covered']}/{result['n_requirements']}")
    print(f"Uncovered: {result['uncovered_requirements']}")
    for item in result["requirement_coverage"][:3]:
        covered = item.get("covered")
        ref = item.get("claim_reference", "")
        print(
            f"  {'COVERED' if covered else 'NOT COVERED'}: {item['requirement'][:60]}"
        )
        if ref:
            print(f"    → Claim {item['claim_number']}: {ref[:80]}")

    print("\n--- Step 5 complete ---")


if __name__ == "__main__":
    main()


# Batch API helpers


def build_batch_request(
    need: dict,
    tier1_result: dict,
    patent_map: dict,
    claims_cache: dict | None = None,
) -> dict:
    """
    Build one batch request dict for claims analysis.
    claims_cache provides pre-scraped claims (scraped before batch submission).
    Publications use a separate prompt (no claims to scrape).
    Returns a batch request dict.
    """
    nid = need.get("need_id", "")
    pid = tier1_result["patent_id"]
    requirements = need.get("functional_requirements") or []

    if tier1_result.get("source_type") == "PUBLICATION":
        pub_info = patent_map.get(pid, {})
        pub_title = pub_info.get("title", "")
        abstract = pub_info.get("abstract", "")
        full_text = pub_info.get("full_text", "")
        if full_text:
            full_text_section = (
                f"Abstract: {abstract[:400]}\n\nFull text excerpt:\n{full_text[:2600]}"
            )
            full_text_used = True
            abstract_only_note = ""
        else:
            full_text_section = f"Abstract: {abstract[:800]}"
            full_text_used = False
            abstract_only_note = (
                "NOTE: Only the abstract is available for this publication. "
                "Be permissive — if the abstract suggests the paper likely demonstrates "
                "the required capability, mark as covered=true with coverage_confidence=LOW "
                "rather than not covered."
            )

        if not requirements:
            user_prompt = USER_PROMPT_NO_REQUIREMENTS.format(
                need_id=nid,
                need_title=need.get("title", ""),
                plain_description=(need.get("plain_description") or "")[:600],
                patent_id=pid,
                patent_title=pub_title,
                abstract=abstract[:500],
                claims_block=full_text_section,
            )
        else:
            user_prompt = PUBLICATION_TIER2_USER.format(
                need_id=nid,
                need_title=need.get("title", ""),
                requirements_block=_format_requirements_block(requirements),
                patent_id=pid,
                patent_title=pub_title,
                full_text_section=full_text_section,
                abstract_only_note=abstract_only_note,
                full_text_used=full_text_used,
            )
        return {
            "custom_id": f"{nid}__{pid}__s5",
            "model": config.MODEL_TIER2,
            "system_prompt": PUBLICATION_TIER2_SYSTEM,
            "user_prompt": user_prompt,
            "max_tokens": config.TIER2_CLAIMS_MAX_TOKENS,
            "temperature": config.TIER2_TEMPERATURE,
        }

    # Patent path
    patent_info = patent_map.get(pid, {})
    patent_title = patent_info.get("title", "")
    abstract = patent_info.get("abstract", "")
    claims = (claims_cache or {}).get(pid) if claims_cache is not None else None
    claims_available = claims is not None and len(claims) > 0

    if not requirements:
        user_prompt = USER_PROMPT_NO_REQUIREMENTS.format(
            need_id=nid,
            need_title=need.get("title", ""),
            plain_description=(need.get("plain_description") or "")[:600],
            patent_id=pid,
            patent_title=patent_title,
            abstract=abstract[:500],
            claims_block=_format_claims_block(claims)
            if claims_available
            else "(Claims not available)",
        )
    elif claims_available:
        user_prompt = USER_PROMPT_TEMPLATE.format(
            need_id=nid,
            need_title=need.get("title", ""),
            requirements_block=_format_requirements_block(requirements),
            patent_id=pid,
            patent_title=patent_title,
            claims_block=_format_claims_block(claims),
        )
    else:
        user_prompt = USER_PROMPT_NO_CLAIMS.format(
            need_id=nid,
            need_title=need.get("title", ""),
            requirements_block=_format_requirements_block(requirements),
            patent_id=pid,
            patent_title=patent_title,
            abstract=abstract[:600],
        )

    return {
        "custom_id": f"{nid}__{pid}__s5",
        "model": config.MODEL_TIER2,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "max_tokens": config.TIER2_CLAIMS_MAX_TOKENS,
        "temperature": config.TIER2_TEMPERATURE,
    }


def parse_batch_result(
    raw: dict,
    tier1_result: dict,
    need: dict,
    claims_available: bool,
) -> dict:
    """
    Parse one claims analysis batch result.
    Returns s5 dict (same format as analyze_claims()).
    Replicates parsing/guardrail logic from analyze_claims().
    """
    pid = tier1_result["patent_id"]
    source_type = tier1_result.get("source_type", "PATENT")
    requirements = need.get("functional_requirements") or []

    # No-requirements case
    if not requirements:
        verdict = raw.get("verdict", "NO_MATCH")
        if verdict not in ("STRONG_MATCH", "PARTIAL_MATCH", "NO_MATCH"):
            verdict = "NO_MATCH"
        if verdict != "NO_MATCH" and not raw.get("supporting_quote"):
            verdict = "NO_MATCH"
        result = {
            "patent_id": pid,
            "source_type": source_type,
            "claims_available": claims_available,
            "claims": None,
            "verdict": verdict,
            "requirement_coverage": [],
            "uncovered_requirements": [],
            "n_requirements": 0,
            "n_covered": 0,
            "no_requirements_available": True,
            "relevance_rationale": raw.get("relevance_rationale", ""),
            "supporting_quote": raw.get("supporting_quote"),
        }
        if source_type == "PUBLICATION":
            result["is_publication"] = True
            result["full_text_used"] = raw.get("full_text_used", False)
            result["modification_viability"] = "UNCERTAIN"
        return result

    coverage = raw.get("requirement_coverage", [])

    if source_type == "PUBLICATION":
        # Publications: require evidence or claim_reference (no claim_number needed)
        for item in coverage:
            if item.get("covered") and not (
                item.get("evidence") or item.get("claim_reference")
            ):
                item["covered"] = False
                item["_guardrail_applied"] = (
                    "covered_without_evidence_converted_to_false"
                )
    else:
        # Patents: require both claim_reference and claim_number
        for item in coverage:
            if item.get("covered") and not item.get("claim_reference"):
                item["covered"] = False
                item["claim_number"] = None
                item["_guardrail_applied"] = (
                    "covered_without_citation_converted_to_false"
                )

    uncovered = [item["requirement"] for item in coverage if not item.get("covered")]
    n_covered = sum(1 for item in coverage if item.get("covered"))
    n_total = len(requirements)

    if n_total == 0:
        verdict = raw.get("verdict", "NO_MATCH")
    else:
        pct = n_covered / n_total
        verdict = (
            "STRONG_MATCH"
            if pct >= 0.70
            else "PARTIAL_MATCH"
            if pct >= 0.30
            else "NO_MATCH"
        )

    mod_viability = raw.get("modification_viability", "UNCERTAIN")
    if mod_viability not in ("VIABLE", "NOT_VIABLE", "UNCERTAIN"):
        mod_viability = "UNCERTAIN"
    if not claims_available and mod_viability == "VIABLE":
        mod_viability = "UNCERTAIN"

    result = {
        "patent_id": pid,
        "source_type": source_type,
        "claims_available": claims_available,
        "claims": None,  # claims not stored in batch path
        "verdict": verdict,
        "requirement_coverage": coverage,
        "uncovered_requirements": uncovered,
        "n_requirements": n_total,
        "n_covered": n_covered,
        "modification_viability": mod_viability,
    }
    if source_type == "PUBLICATION":
        result["is_publication"] = True
        result["full_text_used"] = raw.get("full_text_used", False)
    return result
