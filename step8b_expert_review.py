"""Has Opus turn a Step 8 result into a readable expert review document when the result
says expert review is warranted.

The Markdown is returned as expert_review_document and saved to
outputs/expert_review/{need_id}_{patent_id}_expert_review.md. step8b_v2.py produces the
same document without a model call.
"""

import json
import re

import config
import llm_client

MODEL = config.MODEL_MODIFICATION  # claude-opus-4-6
MAX_TOKENS = 10000

SYSTEM_PROMPT = (
    "You are writing a rigorous scientific expert review document. "
    "Write for a domain expert who has no knowledge of the AI pipeline that produced this analysis. "
    "Use correct technical terminology. Be direct about limitations and uncertainties. "
    "Do not oversell modification pathways. Do not use marketing language. "
    "The document should read as a scientific assessment, not a product pitch. "
    "Sections 3 and 6 are the most important — spend the most effort on these. "
    "Format as clean markdown."
)

USER_PROMPT_TEMPLATE = """\
You have just completed a technical modification analysis for an expired patent \
against a WHO humanitarian technology need. Using your analysis output below, \
write a clear, well-structured expert review document in TWO PARTS.

== PATENT ==
ID: {patent_id}
Title: {patent_title}
Grant Date: {grant_date}

== WHO NEED ==
ID: {need_id}
Title: {need_title}

== STEP 8 ANALYSIS OUTPUT ==
{step8_json}

== WRITING TASK ==

The document has two parts. Part 1 is self-contained — an expert must be able to \
read Part 1 alone (in 20–30 minutes) and answer all questions without needing \
Part 2. Part 2 provides full technical reference for experts who want to verify \
the pipeline's findings before answering.

---

# PART 1 — BRIEF AND QUESTIONS

## 1.1 Three-Sentence Summary
Write exactly three sentences:
- Sentence 1: What the patent describes and what it was originally designed for.
- Sentence 2: What the WHO need requires and the deployment context (where, by \
whom, under what conditions).
- Sentence 3: What the pipeline found — coverage verdict, number of uncovered \
requirements, key constraint status, and overall viability rating.

## 1.2 Viability Verdict
State the overall_viability rating in bold, followed by one sentence giving the \
single most important reason for it. On the next line, write one sentence beginning \
with "Gap type:" that names the gap_type value and explains in plain language what \
kind of unmet need this patent addresses — e.g. "Gap type: CONTEXT_GAP — commercial \
products exist for hospital settings but none are validated for field use by \
minimally trained operators in low-resource environments." This tells the expert \
immediately whether the value proposition is technical novelty, cost reduction, \
access, or filling a remaining specification gap. If any holistic_viability_concerns \
with severity BLOCKING or SIGNIFICANT were identified, list them here as a brief \
bulleted note beneath the gap type line. Also check the Step 8 JSON for a \
"_phase4b_screen" key — if it is present and contains market_competition_blocking \
or policy_misalignment_blocking set to true (even if holistic_blocking is false), \
summarise those concerns here as an additional bulleted note labelled \
"Pre-screen flags (non-blocking)".

## 1.3 Questions for Expert Review
Present ALL expert_review_questions as a numbered list. For each question include:
- The question itself (verbatim from the analysis, do not paraphrase or shorten)
- **Target expertise:** one line naming the type of expertise needed to answer it
- **Most useful answer:** one line stating what kind of response is most useful \
(quantitative data, qualitative judgment, yes/no with explanation, specific \
example from field experience, etc.)

Leave a blank line between questions for readability.

---

*The following technical sections provide the full analysis context. You may \
refer to them while answering the questions above, or answer from your domain \
knowledge alone.*

---

# PART 2 — TECHNICAL REFERENCE

## 2.1 Patent-Need Alignment
Explain in prose — not bullet points — how the patent's core technology relates \
to the WHO need. What does it address well, what does it miss, and why.

## 2.2 Proposed Modification Pathways
For each core technology modification write 2-4 paragraphs covering what the \
modification involves, what part of the patent it builds on, what analogous \
technologies support its feasibility, and what assumptions the feasibility rating \
depends on. Be specific enough that the expert can form an independent view \
without asking for more information.

## 2.3 Adaptations Required
Write a clean prose summary of the non-technical adaptations needed, grouped by \
theme rather than listed individually.

## 2.4 Completeness Assessment
Present as a table with three columns: Requirement | Status | How Addressed. \
Every TPP minimum requirement from the completeness_check must appear in this table.

## 2.5 Holistic Viability Concerns
If holistic_viability_concerns is non-empty, present each concern as a brief \
paragraph stating the concern type, description, severity, and how it could be \
investigated or resolved. Also inspect the "_phase4b_screen" key in the Step 8 \
JSON (if present): if market_competition_blocking or policy_misalignment_blocking \
is true (even when holistic_blocking is false), write a dedicated paragraph for \
each such concern labelled "Pre-screen flag — [concern type] (SIGNIFICANT, not \
blocking)" and describe the concern from market_competition_reason / \
policy_misalignment_reason together with concrete steps the expert or implementer \
could take to investigate or mitigate it. If holistic_viability_concerns is empty \
and no _phase4b_screen flags are present, write one sentence stating that no \
significant non-technical concerns were identified.

## 2.6 Unaddressed Gaps
For each unaddressed gap write a clear explanation of why the gap exists and why \
it cannot be closed through modification of this specific patent technology. \
Be direct — do not soften this section.

## 2.7 Resolved Technical Questions
Write a brief paragraph summarising what technical questions the pipeline resolved \
internally through literature and first-principles analysis — i.e., what was NOT \
forwarded to the expert and why. This gives the expert context for evaluating \
whether the pipeline's self-assessed confidence is warranted.

## 2.8 Disclaimer
Include the full disclaimer from the Step 8 JSON verbatim.

---

WRITING GUIDELINES:
- Write for a domain expert, not a general audience. Use correct technical \
terminology but do not explain basic concepts.
- Be direct about limitations and uncertainties. Do not oversell the modification \
pathways.
- Use active voice and concrete language throughout.
- Do not use marketing language or phrases like "innovative solution" or \
"promising approach".
- The document should read as a rigorous scientific assessment, not a product pitch.
- Part 1 must be self-contained — write it as if Part 2 does not exist.
- Sections 2.2 and 2.6 are the most important in Part 2 — spend the most effort \
on these.

Format as clean markdown. Use headers as specified, a table for section 2.4, and \
numbered lists only for section 1.3. Use prose everywhere else.

Return ONLY the markdown document. No preamble, no commentary outside the document.
"""


def generate_expert_review(
    need: dict,
    patent_map: dict,
    step8_result: dict,
) -> str | None:
    """
    Generate a human-readable expert review document from Step 8 output.

    Returns the markdown string, or None on failure.
    Saves to outputs/expert_review/{need_id}_{patent_id}_expert_review.md.
    """
    patent_id = step8_result.get("patent_id", "")
    need_id = need.get("need_id", "")
    patent_info = patent_map.get(patent_id, {})

    # Serialize Step 8 output for the prompt (exclude backward-compat aliases)
    step8_clean = {
        k: v
        for k, v in step8_result.items()
        if k
        not in (
            "modifications",
            "overall_feasibility",
            "is_speculative",
            "_mock_citations",
        )
    }
    step8_json = json.dumps(step8_clean, indent=2)

    user_prompt = USER_PROMPT_TEMPLATE.format(
        patent_id=patent_id,
        patent_title=patent_info.get("title", ""),
        grant_date=patent_info.get("grant_date", "not available"),
        need_id=need_id,
        need_title=need.get("title", ""),
        step8_json=step8_json,
    )

    raw = llm_client.call(
        step="step8b_expert_review",
        need_id=need_id,
        patent_id=patent_id,
        pipeline_tier="expert_review",
        model=MODEL,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=MAX_TOKENS,
        temperature=0.1,
    )

    # The response should be markdown text, not JSON.
    # llm_client._parse_json_response wraps non-JSON in {"raw_response": ...}
    if isinstance(raw, dict) and "raw_response" in raw:
        markdown = raw["raw_response"]
    elif isinstance(raw, dict) and "_parse_error" in raw:
        markdown = raw.get("raw_response", "")
    else:
        # the model returned JSON instead of Markdown; convert it back to a string
        markdown = json.dumps(raw, indent=2)

    if not markdown or not markdown.strip():
        return None

    safe_pid = re.sub(r"[^\w-]", "_", patent_id)
    safe_nid = re.sub(r"[^\w-]", "_", need_id)
    out_path = config.EXPERT_REVIEW_DIR / f"{safe_nid}_{safe_pid}_expert_review.md"
    out_path.write_text(markdown, encoding="utf-8")

    return markdown


# Standalone test


def main() -> None:
    """
    Run Step 8b using the stored Step 8 output for SYN00001 x DEMO-001 (the synthetic demo corpus).
    Requires ANTHROPIC_API_KEY.
    """
    import os
    import sqlite3
    import step9_logger

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    step9_logger.init_logger(config.PIPELINE_LOG_JSONL)

    PATENT_ID = "SYN00001"
    NEED_ID = "DEMO-001"

    print(f"Step 8b standalone test: {PATENT_ID} x {NEED_ID}")
    print(f"Model: {MODEL}  DRY_RUN={config.DRY_RUN}\n")

    with open(config.NEEDS_PATH) as f:
        needs = json.load(f)
    need = next(n for n in needs if n["need_id"] == NEED_ID)

    conn = sqlite3.connect(config.DB_PATH)
    row = conn.execute(
        "SELECT patent_id, title, abstract, grant_date FROM patents WHERE patent_id=?",
        (PATENT_ID,),
    ).fetchone()
    conn.close()
    patent_map = {row[0]: {"title": row[1], "abstract": row[2], "grant_date": row[3]}}

    # Load Step 8 output from the validation_packet or re-run Step 8
    import step8_modification
    import patents_scraper

    claims = patents_scraper.fetch_claims(PATENT_ID)

    step5_result = {
        "patent_id": PATENT_ID,
        "verdict": "STRONG_MATCH",
        "n_requirements": 1,
        "n_covered": 1,
        "requirement_coverage": [
            {
                "requirement": "Key Function — Detection of fecal contamination equivalent to E. coli in drinking water",
                "covered": True,
                "claim_reference": "Claim 1: 'A method of detecting the growth of E. coli and/or total coliforms in a liquid sample'",
                "claim_number": 1,
            }
        ],
        "uncovered_requirements": [],
        "claims": claims,
        "_tier1_quote": (
            "An improved method for detection of total coliforms and E. coli comprising "
            "a broth containing an ingredient that will encourage growth and repair of "
            "injured coliforms, buffers to maintain a pH in the range of 6.5-8."
        ),
    }
    step6_result = {
        "patent_id": PATENT_ID,
        "overall": "FLAGGED",
        "hard_violation_count": 1,
        "constraint_verdicts": {
            "Operating Conditions — 0-45 deg C, 40-88% RH, no cold chain": "VIOLATION",
        },
        "violation_evidence": {
            "Operating Conditions — 0-45 deg C, 40-88% RH, no cold chain": (
                "Patent specifies incubation at 20-37 deg C with no provision for "
                "ambient temperatures up to 45 deg C or cold-chain-free reagent storage."
            ),
        },
    }
    step7_result = {
        "technical_match": "PARTIAL",
        "evidence_quality": "PLAUSIBLE",
        "confidence": 0.35,
        "justification": (
            "The patent directly addresses E. coli detection but the operating condition "
            "constraint (field use 0-45 deg C, no cold chain) is not addressed."
        ),
    }

    print("Running Step 8 to get analysis output...")
    step8_result = step8_modification.generate_pathways(
        need, step5_result, step6_result, step7_result, patent_map
    )

    if step8_result is None:
        print("Step 8 returned None — skipping Step 8b")
        return

    ere = step8_result.get("expert_review_evaluation", {})
    print(f"Step 8 warrants_expert_review: {ere.get('warrants_expert_review')}")
    print(f"Step 8 overall_viability: {step8_result.get('overall_viability')}\n")

    if not ere.get("warrants_expert_review"):
        print("Expert review not warranted.")
        for reason in ere.get("blocking_reasons", []):
            print(f"  Blocking: {reason}")
        return

    print("Running Step 8b (Opus) to generate expert review document...\n")
    markdown = generate_expert_review(need, patent_map, step8_result)

    if markdown:
        safe_pid = re.sub(r"[^\w-]", "_", PATENT_ID)
        safe_nid = re.sub(r"[^\w-]", "_", NEED_ID)
        out_path = config.EXPERT_REVIEW_DIR / f"{safe_nid}_{safe_pid}_expert_review.md"
        print(f"Saved to: {out_path}")
        print("\nDocument preview (first 2000 chars):\n")
        print(markdown[:2000])
        print("...\n[truncated — see file for full document]")
    else:
        print("Step 8b returned empty document.")


if __name__ == "__main__":
    main()


# Batch API helpers (Phase 6c)

MULTI_SOURCE_SYSTEM_PROMPT = (
    "You are writing a rigorous scientific expert review document for a multi-patent "
    "combination analysis. Write for a domain expert who has no knowledge of the AI "
    "pipeline that produced this analysis. Use correct technical terminology. Be direct "
    "about limitations and uncertainties. Do not oversell modification pathways. "
    "The document should read as a scientific assessment, not a product pitch. "
    "Format as clean markdown."
)

MULTI_SOURCE_USER_PROMPT_TEMPLATE = """\
You have completed a multi-source combination analysis for a WHO humanitarian technology \
need. Multiple expired patents have been assessed for combined use to meet the need. \
Write a clear, well-structured expert review document using the analysis below.

== WHO NEED ==
ID: {need_id}
Title: {need_title}

== PATENTS EVALUATED ==
{sources_block}

== COMBINATION ANALYSIS ==
{combo_json}

== WRITING TASK ==

# PART 1 — BRIEF AND QUESTIONS

## 1.1 Three-Sentence Summary
- Sentence 1: What each patent contributes and what combination approach is proposed.
- Sentence 2: What the WHO need requires and the deployment context.
- Sentence 3: What the pipeline found — combined coverage, key gaps, feasibility rating.

## 1.2 Viability Verdict
State the overall feasibility in bold. Give the single most important reason. List any \
blocking concerns as brief bullets.

## 1.3 Questions for Expert Review
Present ALL expert_review_questions as a numbered list. For each:
- The question verbatim
- **Target expertise:** type of expertise needed
- **Most useful answer:** what kind of response is most useful

---

# PART 2 — TECHNICAL REFERENCE

## 2.1 Combination Rationale
Explain in prose how the patents complement each other and why this combination was selected.

## 2.2 Proposed Combination Pathway
Describe the modification and integration steps required. Be specific enough for an expert \
to assess feasibility independently.

## 2.3 Unaddressed Gaps
For each unaddressed gap explain why it cannot be closed through this combination. Be direct.

## 2.4 Disclaimer
Include the full disclaimer verbatim.

---

Return ONLY the markdown document. No preamble or commentary outside the document.
"""


def build_complete_match_s8(
    need: dict,
    s5: dict,
    s6: dict,
    s7: dict,
    patent_id: str,
    prescreen: dict | None = None,
) -> dict:
    """
    Build a synthetic Step 8 result for a complete-match patent.

    A complete match is one where:
      - synthesis_verdict = STRONG
      - hard_violation_count = 0
      - uncovered_requirements = []

    No Opus modification analysis was run (none needed), but we still want
    an expert review document so the match is properly documented.  If a
    Phase 4b prescreen result is provided it is embedded verbatim so the
    expert review prompt has full holistic context (market competition,
    policy alignment, IP landscape).

    This dict feeds directly into build_expert_review_batch_request / Phase 6c.
    """
    covered = s5.get("requirement_coverage") or s5.get("covered_requirements") or []
    cov_pct = int(float(s5.get("coverage_percent", 100)))
    confidence = float(s7.get("confidence") or 0.9)

    # Derive holistic concerns from the prescreen when available.
    holistic_concerns: list[dict] = []
    holistic_blocking = False
    if prescreen:
        if prescreen.get("market_competition_blocking"):
            holistic_concerns.append(
                {
                    "concern_type": "MARKET_COMPETITION",
                    "description": prescreen.get("market_competition_reason", ""),
                    "severity": "BLOCKING",
                }
            )
            holistic_blocking = True
        if prescreen.get("policy_misalignment_blocking"):
            holistic_concerns.append(
                {
                    "concern_type": "POLICY_MISALIGNMENT",
                    "description": prescreen.get("policy_misalignment_reason", ""),
                    "severity": "BLOCKING",
                }
            )
            holistic_blocking = True

    # If holistic blocking was found, downgrade viability accordingly.
    overall_viability = "NOT_VIABLE" if holistic_blocking else "VIABLE"

    return {
        "patent_id": patent_id,
        "overall_viability": overall_viability,
        "gap_type": "COMPLETE_MATCH",
        "gap_type_rationale": (
            "Patent directly addresses all functional requirements with no hard constraint "
            "violations and no uncovered requirements identified at Phase 2 (claims analysis). "
            "No modifications are required — the technology as described can be applied to "
            "the stated need without adaptation."
        ),
        "viability_summary": (
            f"Complete match for {need.get('need_id', '')} — {need.get('title', '')}. "
            f"Functional requirement coverage: {cov_pct}%. "
            "Hard constraint violations: 0. No modification pathway needed."
            + (
                " NOTE: holistic screen identified blocking concerns — see holistic_screen "
                "and holistic_viability_concerns for details."
                if holistic_blocking
                else ""
            )
        ),
        "core_modifications": [],
        "adaptations": [],
        "completeness_check": {
            "all_requirements_addressed": True,
            "covered_requirements": covered,
            "uncovered_requirements": [],
        },
        # Holistic concerns surfaced from the Phase 4b Sonnet screen.
        "holistic_viability_concerns": holistic_concerns,
        # Unaddressed gaps only from holistic blocking (no technical gaps for a complete match).
        "unaddressed_gaps": [
            {
                "gap": c["concern_type"],
                "reason": c["description"],
                "addressable": False,
            }
            for c in holistic_concerns
            if c.get("severity") == "BLOCKING"
        ],
        # Full Phase 4b prescreen output embedded verbatim for the expert review prompt.
        "holistic_screen": prescreen
        or {
            "_note": (
                "Phase 4b holistic screen was not run for this patent. "
                "Market competition, policy alignment, and IP landscape were not evaluated. "
                "Expert review should assess these dimensions independently."
            )
        },
        "expert_review_evaluation": {
            "warrants_expert_review": True,
            "verdict": (
                "Complete match — this patent directly meets the stated humanitarian need "
                "without modification. Expert review should validate this assessment, "
                "confirm no implementation barriers exist, and resolve any holistic "
                "concerns identified in the Phase 4b screen."
            ),
            "blocking_reasons": [c["description"] for c in holistic_concerns],
            "confidence": confidence,
            "recommendation": (
                "Review the patent's technical specifications against ALL TPP requirements, "
                "including performance requirements not evaluated by the automated pipeline "
                "(e.g. quantification thresholds, shelf life, mass production capacity). "
                "Assess regulatory, manufacturing, and field deployment feasibility. "
                "Validate or dispute any holistic concerns flagged in the Phase 4b screen."
            ),
        },
        "expert_review_questions": [
            (
                "Does this patent's technology meet all performance requirements in the TPP "
                "beyond basic functional coverage — including quantification capability, "
                "shelf life, throughput, and mass production capacity?"
            ),
            (
                "Are there regulatory, supply chain, or manufacturing barriers that would "
                "prevent deployment of this technology in the target humanitarian context?"
            ),
            (
                "What field validation evidence exists for this approach under the environmental "
                "and operational conditions in the TPP (temperature range, humidity, "
                "operator training level)?"
            ),
            (
                "Is this technology distinguishable from currently available commercial "
                "products? If similar products already exist, what is the humanitarian "
                "access gap this expired patent could help address, and does the holistic "
                "screen's market competition assessment match your knowledge of the current "
                "commercial landscape?"
            ),
        ],
        "disclaimer": (
            "This complete-match assessment was generated by an automated AI pipeline. "
            "The STRONG verdict reflects Phase 2 (claims analysis) coverage of functional "
            "requirements and Phase 3 (constraint check) finding no hard violations. "
            "Performance requirements beyond functional coverage were NOT independently "
            "evaluated by any pipeline phase. No Opus modification analysis was run "
            "because no modifications were deemed necessary — this also means the deeper "
            "feasibility scrutiny of Phase 5 was not applied. "
            "The holistic_screen field contains the Phase 4b Sonnet assessment of market "
            "competition, policy alignment, and IP landscape — these findings have NOT "
            "been validated by Opus or by human experts. "
            "Expert validation is required before any implementation or procurement decision."
        ),
        "_complete_match": True,
    }


def build_expert_review_batch_request(
    need: dict, patent_map: dict, s8: dict
) -> dict | None:
    """
    Build a batch request for an individual-patent expert review.
    Returns None if warrants_expert_review is False or s8 is None.
    """
    if not s8:
        return None
    ere = s8.get("expert_review_evaluation", {})
    if not ere.get("warrants_expert_review"):
        return None

    patent_id = s8.get("patent_id", "")
    need_id = need.get("need_id", "")
    patent_info = patent_map.get(patent_id, {})

    step8_clean = {
        k: v
        for k, v in s8.items()
        if k
        not in (
            "modifications",
            "overall_feasibility",
            "is_speculative",
            "_mock_citations",
        )
    }

    user_prompt = USER_PROMPT_TEMPLATE.format(
        patent_id=patent_id,
        patent_title=patent_info.get("title", ""),
        grant_date=patent_info.get("grant_date", "not available"),
        need_id=need_id,
        need_title=need.get("title", ""),
        step8_json=json.dumps(step8_clean, indent=2),
    )

    return {
        "custom_id": f"{need_id}__{patent_id}__expert_review",
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.1,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
    }


def build_multi_source_expert_review_batch_request(
    need: dict, patent_map: dict, ms_combo: dict
) -> dict | None:
    """
    Build a batch request for a multi-source combination expert review.
    Returns None if warrants_expert_review is False or no combo result.
    """
    if not ms_combo:
        return None
    ere = ms_combo.get("expert_review_evaluation", {})
    if not ere.get("warrants_expert_review"):
        return None

    need_id = need.get("need_id", "")

    sources = ms_combo.get("sources_evaluated", [])

    def _src_pid(s):
        """Extract patent_id string from a source entry (may be str or dict)."""
        return s.get("patent_id", "") if isinstance(s, dict) else str(s)

    sources_block = (
        "\n".join(
            f"- {_src_pid(s)}: {patent_map.get(_src_pid(s), {}).get('title', '')}"
            for s in sources
        )
        if sources
        else "(see combination analysis)"
    )

    combo_clean = {
        k: v for k, v in ms_combo.items() if k not in ("gate", "prescreen_skipped")
    }

    user_prompt = MULTI_SOURCE_USER_PROMPT_TEMPLATE.format(
        need_id=need_id,
        need_title=need.get("title", ""),
        sources_block=sources_block,
        combo_json=json.dumps(combo_clean, indent=2),
    )

    return {
        "custom_id": f"{need_id}__multi_source__expert_review",
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.1,
        "system_prompt": MULTI_SOURCE_SYSTEM_PROMPT,
        "user_prompt": user_prompt,
    }


def parse_expert_review_batch_result(raw: dict) -> str | None:
    """
    Extract the markdown document from a batch result dict.
    The batch API wraps non-JSON text in {"raw_response": "..."}.
    """
    if not raw:
        return None
    md = raw.get("raw_response") or (json.dumps(raw, indent=2) if raw else "")
    return md.strip() or None


def save_expert_review(need_id: str, patent_id: str, markdown: str) -> None:
    """Save expert review markdown to outputs/expert_review/."""
    safe_pid = re.sub(r"[^\w-]", "_", patent_id)
    safe_nid = re.sub(r"[^\w-]", "_", need_id)
    out_path = config.EXPERT_REVIEW_DIR / f"{safe_nid}_{safe_pid}_expert_review.md"
    out_path.write_text(markdown, encoding="utf-8")
