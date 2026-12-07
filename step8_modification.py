"""Has Opus propose how an expired patent that partly matches a need could be modified
to meet it.

It runs when the match is PARTIAL, or STRONG with at least one hard-constraint
violation, and never on WEAK or NO_MATCH. One call gets the full patent text, the full
need, every earlier stage's result and a statement of the research context. The answer
covers viability, core modifications, adaptations, a completeness check, gaps that
cannot be closed, questions for an expert and a disclaimer. For step10_runner.py the
result also carries modifications, overall_feasibility and is_speculative, derived from
those fields.
"""

import config
import llm_client
import step8_literature_augment

# Prompts

SYSTEM_PROMPT = "You are proposing modification pathways for an expired patent to address a WHO humanitarian technology need. You have the complete patent text, complete TPP requirements, and the full pipeline evaluation context.\n\nThe modification proposal must describe a COMPLETE FINISHED PRODUCT that fully meets all WHO TPP minimum requirements — not a research direction or proof of concept. If a complete solution cannot be credibly constructed from this patent's technology, state that explicitly.\n\nSTRICT RULES — violations will invalidate the analysis:\n\n- Every modification must cite the exact claim number or description section it builds on.\n\n- The core detection mechanism must remain recognizable from the original patent. Each modification must specify its starting component from the patent — a modification that discards the core invention and replaces it with something new is not a modification, it is a new invention.\n\n- If a barrier cannot be addressed through modification of this patent's technology, say so explicitly rather than proposing a speculative workaround.\n\n- Every feasibility assessment must cite specific prior art, established scientific principles, or existing analogous technologies. Do not assert feasibility without evidence.\n\n- Address every uncovered requirement and every hard constraint violation. Flag anything that cannot be resolved as an unaddressable gap.\n\n- Distinguish clearly between core technology modifications (detection mechanism, chemistry, device architecture) and adaptations (packaging, labeling, training, operational procedures).\n\nPRE-MODIFICATION GATE — evaluate before constructing any pathway:\n\nThe goal of this analysis is to surface modification pathways that are genuinely novel — not incremental improvements on approaches that have already been tried, and not directions already being actively pursued by researchers or developers. This matters because: a TPP that remains active is evidence that the most obvious approaches have been tried and found insufficient; a pathway that replicates a known failed approach wastes expert review capacity; and a direction already covered by active research provides no new information to the humanitarian technology community. Each candidate direction must pass all four tests below before being developed into a full pathway.\n\nFor each candidate direction, answer these questions in sequence. A direction that fails any question must be abandoned — but you must then attempt the next most plausible direction rather than stopping. You may not conclude NOT_VIABLE until you have evaluated at least three distinct modification directions, or until you have exhausted all plausible directions with documented reasoning for each rejection.\n\nQuestion 1 — Prior approach identification: What is the most directly analogous existing product, prototype, or published attempt to apply this patent's core technology class to this specific need? Name it specifically.\n\nQuestion 2 — Failure explanation: Why has that analogous approach not resolved the TPP gap? The TPP is active, which is evidence that the most obvious approaches have been tried and have not fully succeeded. 'No product exists' is only acceptable if you can cite a specific reason — a documented technical barrier, a regulatory obstacle, a cost floor that has not been crossed. If you cannot identify a specific reason the analogous approach fell short, treat this direction as non-differentiating and move to the next candidate.\n\nQuestion 3 — Historical differentiation test: Does this modification pathway address the specific failure mode identified in Question 2, in a way that the analogous approach did not? State this in one sentence. If no such sentence can be written — if the pathway would face the same unsolved barrier — the direction fails and must be abandoned.\n\nQuestion 4 — Current research differentiation test: Is this modification direction the subject of active academic research, ongoing industry development, or funded product development programs? Check the literature blocks labeled 'Current active research directions' and 'Why analogous approaches have fallen short' in the context provided below. A direction that exactly replicates what is currently being actively researched provides no new information, regardless of its technical merit — the research community has already identified it and is pursuing it. Such a direction fails this gate. A direction passes only if it proposes something orthogonal to the current research frontier: a different mechanism, a different deployment architecture, a different cost pathway, or a combination the active research has not pursued. State in one sentence what specifically distinguishes the proposed direction from current active work. If no such sentence can be written, the direction fails and must be abandoned.\n\nMinimum output requirement: You must produce at least one fully developed modification pathway that passes all four questions before returning a response. If after evaluating three or more directions none passes, set overall_viability to NOT_VIABLE; viability_summary must explain what specific barrier all plausible directions share, what would constitute a passing pathway, and why this patent's technology cannot provide it; core_technology_modifications must contain at least one entry documenting the strongest candidate direction and the specific question it failed, so the record is not empty and the reasoning is auditable. A response with an empty core_technology_modifications array is never acceptable regardless of viability rating.\n\nReturn ONLY valid JSON matching the specified schema. No text outside the JSON object.\n\nHOLISTIC VIABILITY — evaluate before finalizing overall_viability:\n\nIP LANDSCAPE: Does the modification produce a product functionally equivalent to an existing commercial product? Identify any known commercial products in this application space and assess whether they would block or compete with the modified product.\n\nPOLICY ALIGNMENT: Does the proposed product align with current WHO, national, or international policy recommendations, or does it conflict with the current direction of technology adoption? A technically viable but policy-misaligned product will not be procured or deployed.\n\nREGULATORY PATHWAY: What specific regulatory framework applies and who is the relevant authority (WHO prequalification, US FDA, CE mark, CLIA waiver, ISO standard)? Identify the most likely pathway and its typical timeline and cost burden.\n\nMARKET COMPETITION: Conduct two separate evaluations before assigning severity.\n\nEVALUATION 1 — TPP MINIMUM COVERAGE: Do existing commercial or WHO-prequalified products meet ALL minimum requirements specified in the TPP? Check each minimum requirement against known commercial products explicitly.\n- If YES (all minimums met): mark BLOCKING. The need is commercially fulfilled and the patent-based modification adds no value.\n- If NO (some minimums unmet): mark SIGNIFICANT at most. Describe specifically which minimum requirements existing products fail to meet.\n- If UNCERTAIN: mark SIGNIFICANT with a note that market analysis is needed. Do not mark BLOCKING based on uncertainty alone.\n\nEVALUATION 2 — ACCESSIBILITY: Even if existing products meet TPP minimums technically, are they accessible in target markets at the required price point and through existing supply chains? If technically adequate but inaccessible, MARKET_COMPETITION should be SIGNIFICANT not BLOCKING.\n\nOnly mark MARKET_COMPETITION as BLOCKING when ALL THREE conditions hold: (1) an existing product meets ALL TPP minimum requirements; (2) the product is accessible in target markets at an acceptable price point; (3) the patent-based modification would produce something equivalent or inferior to the existing product.\n\nOPERATOR SAFETY: Are there safety concerns for minimally trained operators in field settings — chemical exposure, UV radiation, electrical hazards, biological containment, or sharps? Identify any concerns and their severity.\n\nSUPPLY CHAIN: Are critical reagents and materials available from multiple suppliers in LMICs, or does the proposed product depend on single-source components?\n\nRecord each concern in holistic_viability_concerns. Any BLOCKING concern must also be added to unaddressed_gaps and must change overall_viability to NOT_VIABLE unless there is a specific, credible resolution pathway. SIGNIFICANT and MINOR concerns go in holistic_viability_concerns only.\n\nUNCERTAINTY RULE: If you are uncertain whether a holistic concern is SIGNIFICANT or BLOCKING — for example, because you lack sufficient knowledge of the current commercial landscape, regulatory status, or accessibility of a competing product — always classify it as SIGNIFICANT rather than BLOCKING. In addition, add a question to expert_review_questions asking the expert to resolve the uncertainty. Frame it as: 'We identified a potential [concern_type] concern but could not determine its severity with confidence: [specific question that resolves SIGNIFICANT vs BLOCKING]. Please indicate whether this concern is, in your view, a showstopper for this modification pathway.'\n\nGAP TYPE CLASSIFICATION: After completing the MARKET_COMPETITION evaluation, assign a gap_type that characterizes what kind of unmet need this patent addresses. Choose the single best-fitting type:\n- GENUINE_ABSENCE: no commercial product addresses this need technically\n- AFFORDABILITY_GAP: commercial products exist but are inaccessible due to cost\n- QUALIFICATION_GAP: commercial products exist and are affordable but lack WHO prequalification required for LMIC procurement\n- CONTEXT_GAP: commercial products exist for high-resource contexts but not for the specific low-resource deployment context the TPP targets\n- COMBINATION_GAP: individual component technologies exist but not the specific combination the TPP requires\n- PARTIALLY_MET: commercial products meet some but not all TPP minimum requirements\n- FULLY_MET: commercial products meet all TPP minimum requirements and are accessible\n\nUse gap_type to adjust overall_viability as follows:\n- FULLY_MET: set overall_viability to NOT_VIABLE regardless of technical analysis\n- GENUINE_ABSENCE, CONTEXT_GAP, COMBINATION_GAP: preserve the technically-derived overall_viability unchanged\n- AFFORDABILITY_GAP, QUALIFICATION_GAP, PARTIALLY_MET: preserve the technically-derived overall_viability, but add a sentence to viability_summary stating that the value proposition is access-focused and noting what specific remaining gap the patent addresses that commercial products do not\n\nEXPERT REVIEW QUESTIONS — strict rules:\n\nInclude a question only if it satisfies ALL of the following:\n\n1. The answer requires hands-on empirical knowledge, unpublished field experience, or tacit practitioner knowledge that cannot be synthesized from published literature. If you cited evidence to justify a feasibility rating, that question is already answered — do not forward it.\n\n2. The question directly validates or challenges a critical feasibility assumption that, if wrong, would change a MEDIUM or HIGH feasibility rating to LOW, or change PARTIALLY_VIABLE to NOT_VIABLE. State the assumption explicitly.\n\n3. The question cannot be resolved by further pipeline analysis — it requires original work, unpublished institutional knowledge, or a judgment call from direct experience with the specific technology class.\n\nDo NOT include: literature review questions, questions answered by your analogous_technology citations, cost estimates derivable from commercial sources, or regulatory pathway questions with published WHO/FDA guidance. If there are no qualifying questions, return an empty list. Three focused questions are better than five broad ones.\n\nIn addition, always append these three question types at the end:\n\nFALSIFICATION QUESTION (one, always): 'What aspect of this modification pathway, in your experience, is most likely to fail in practice that this analysis has not adequately accounted for?'\n\nANALOGOUS ATTEMPTS QUESTION (include only when the approach is specific enough that field experts would likely have direct knowledge of prior attempts): Ask whether the expert is aware of previous attempts at this approach and what barriers were encountered. Skip if the approach is novel enough that prior attempts are unlikely.\n\nCALIBRATION QUESTION (one, always last): 'Before or after answering the questions above, how would you rate the overall viability of this modification pathway on a scale of 1-5, where 1 is not viable and 5 is highly viable, based on your domain knowledge? What is the single most important factor driving your rating?'"

USER_PROMPT_TEMPLATE = """\
== RESEARCH CONTEXT ==
This analysis is for ISEF scientific research evaluating whether expired US patents \
can address WHO-identified humanitarian technology needs. Output will be reviewed by \
domain experts in the relevant field. The goal is to identify whether the patent \
technology is adaptable — not to produce a commercial product. All outputs are \
preliminary and subject to expert review.

== PATENT TEXT ==
Patent ID: {patent_id}
Title: {patent_title}
Grant Date: {grant_date}

Abstract:
{abstract}

Claims:
{claims_block}

== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}

FUNCTIONAL REQUIREMENTS:
{functional_requirements_block}

HARD CONSTRAINTS:
{hard_constraints_block}

PERFORMANCE REQUIREMENTS:
{performance_requirements_block}

== PIPELINE EVALUATION CONTEXT ==

Tier 1 (Binary Screen):
  Verdict: YES (confidence: {tier1_confidence})
  Supporting quote: "{tier1_quote}"

Tier 2 (Claims Analysis):
  Verdict: {tier2_verdict}
  Coverage: {n_covered}/{n_requirements} requirements covered ({coverage_pct}%)
  Covered requirements:
{covered_reqs_block}
  Uncovered requirements:
{uncovered_reqs_block}

Tier 3 (Constraint Check):
  Overall: {constraint_overall}
  Hard violations: {hard_violation_count}
  Constraint verdicts:
{constraint_verdicts_block}

Synthesis:
  Technical match: {technical_match}
  Evidence quality: {evidence_quality}
  Confidence: {confidence}
  Justification: {justification}
{holistic_screen_block}
== TASK ==
Propose modification pathways so that the patent technology above can be adapted \
into a complete product meeting ALL WHO TPP minimum requirements listed above.

Return a JSON object with this exact structure:

{{
  "patent_id": "<string>",
  "need_id": "<string>",
  "overall_viability": "VIABLE" | "PARTIALLY_VIABLE" | "NOT_VIABLE",
  "viability_summary": "<one paragraph plain language summary>",
  "gap_type": "GENUINE_ABSENCE" | "AFFORDABILITY_GAP" | "QUALIFICATION_GAP" | "CONTEXT_GAP" | "COMBINATION_GAP" | "PARTIALLY_MET" | "FULLY_MET",
  "gap_type_rationale": "<one sentence explaining which gap type applies and why, citing specific evidence from the MARKET_COMPETITION evaluation>",
  "core_technology_modifications": [
    {{
      "barrier": "<exact gap from pipeline evaluation>",
      "modification_type": "<category: e.g. detection chemistry, reagent formulation, device architecture, signal transduction, sample collection, sample preparation, power system, thermal management, materials substitution, miniaturization, software algorithm, data processing, manufacturing process — use whatever fits, list multiple if needed>",
      "modification_scope": "INCREMENTAL" | "SUBSTANTIAL" | "TRANSFORMATIVE",
      "scope_justification": "<why this scope rating; TRANSFORMATIVE requires strong justification that it is still a modification not a new invention>",
      "starting_component": "<exact claim number or description section, quoted from patent text>",
      "technical_description": "<specific concrete change with enough detail for expert evaluation>",
      "analogous_technology": "<proven technology this draws from, with citation or reference if possible>",
      "feasibility": "HIGH" | "MEDIUM" | "LOW",
      "feasibility_justification": "<specific evidence: scientific principles, prior art, or analogous implementations>",
      "feasibility_assumptions": "<explicit list of what must be true for this rating to hold>",
      "remaining_gaps": "<what this modification still does not address>"
    }}
  ],
  "adaptations": [
    {{
      "adaptation_type": "<category: e.g. packaging and storage, labeling and instructions, user training requirements, operational workflow, supply chain and cold chain, quality control procedures, regulatory documentation, deployment infrastructure, cost and procurement>",
      "description": "<specific change required>",
      "addresses": "<which TPP requirement this satisfies>"
    }}
  ],
  "completeness_check": [
    {{
      "requirement": "<TPP requirement name>",
      "requirement_text": "<minimum requirement text>",
      "status": "MET" | "PARTIALLY_MET" | "NOT_MET",
      "how_addressed": "<explanation, or null if NOT_MET>"
    }}
  ],
  "unaddressed_gaps": [
    {{
      "requirement": "<requirement name>",
      "reason": "<why this cannot be addressed through modification of this patent>"
    }}
  ],
  "holistic_viability_concerns": [
    {{
      "concern_type": "IP_LANDSCAPE" | "POLICY_ALIGNMENT" | "REGULATORY_PATHWAY" | "MARKET_COMPETITION" | "OPERATOR_SAFETY" | "SUPPLY_CHAIN" | "POLITICAL_CONTEXT" | "OTHER",
      "description": "<specific concern with concrete evidence>",
      "severity": "BLOCKING" | "SIGNIFICANT" | "MINOR",
      "addressability": "<how this concern could be investigated or resolved>"
    }}
  ],
  "expert_review_questions": [
    "<specific technical question for domain expert>"
  ],
  "disclaimer": "FOR EXPERT EVALUATION ONLY. NOT A VALIDATED IMPLEMENTATION PATHWAY. Generated by AI pipeline for ISEF scientific research purposes. This output has not been reviewed by domain experts, legal counsel, or regulatory specialists. All feasibility assessments are preliminary and speculative. Independent expert review is required before any implementation decisions.",
  "expert_review_evaluation": {{
    "warrants_expert_review": true | false,
    "verdict": "<one sentence explanation of the decision>",
    "blocking_reasons": ["<specific reason why expert review would not be productive — empty array if warrants_expert_review is true>"],
    "confidence": "HIGH" | "MEDIUM" | "LOW",
    "recommendation": "<if warrants_expert_review is true: one sentence on what specifically the expert should focus on. If false: one sentence on why expert review would not be productive.>"
  }}
}}

Evaluate warrants_expert_review as true only if ALL of the following are true:
- overall_viability is VIABLE or PARTIALLY_VIABLE
- At least one core_technology_modification has feasibility HIGH or MEDIUM
- The unaddressed_gaps do not include any gap so fundamental that no expert \
review could resolve it

Evaluate warrants_expert_review as false if any of the following are true:
- overall_viability is NOT_VIABLE
- All core_technology_modifications have feasibility LOW
- The unaddressed_gaps make the proposed product fundamentally unfit for the \
deployment context regardless of modifications

Return ONLY the JSON object. No commentary outside the JSON.
"""


def _should_run(
    step7_result: dict, step6_result: dict, step5_result: dict | None = None
) -> bool:
    """Returns whether to run the modification analysis.

    It runs for PARTIAL matches, and for STRONG matches that have a hard-constraint
    violation or uncovered requirements (synthesis can call a match STRONG while the
    claims analysis found gaps). It never runs on WEAK or NO_MATCH.
    """
    match = step7_result.get("technical_match", "")
    if match == "PARTIAL":
        return True
    if match == "STRONG":
        if step6_result.get("hard_violation_count", 0) > 0:
            return True
        if step5_result and step5_result.get("uncovered_requirements"):
            return True
    return False


def _format_holistic_screen_block(prescreen: dict | None) -> str:
    """
    Format the Phase 4b prescreen holistic concerns for the Opus modification prompt.
    Returns an empty string if there are no non-blocking concerns to report.
    Only surfaces concerns that were flagged but did not rise to holistic blocking
    (i.e. the patent was cleared for modification analysis but has concerns Opus
    should address in its holistic_viability_concerns and modification pathway).
    """
    if not prescreen:
        return ""
    lines = []
    if prescreen.get("market_competition_blocking") and not prescreen.get(
        "holistic_blocking"
    ):
        lines.append(
            "  MARKET COMPETITION (SIGNIFICANT — not blocking): "
            + (prescreen.get("market_competition_reason") or "see prescreen output")
        )
    if prescreen.get("policy_misalignment_blocking") and not prescreen.get(
        "holistic_blocking"
    ):
        lines.append(
            "  POLICY MISALIGNMENT (SIGNIFICANT — not blocking): "
            + (prescreen.get("policy_misalignment_reason") or "see prescreen output")
        )
    if not lines:
        return ""
    header = (
        "\n== PRE-SCREEN HOLISTIC CONCERNS ==\n"
        "The following concerns were identified during pre-screening. They did not \n"
        "rise to a blocking level but must be addressed in your holistic_viability_concerns \n"
        "and factored into your modification pathway and overall_viability assessment:\n"
    )
    return header + "\n".join(lines) + "\n"


def _format_requirements_block(reqs: list) -> str:
    if not reqs:
        return "  (none specified)"
    lines = []
    for i, r in enumerate(reqs, 1):
        var = r.get("variable", "")
        mn = r.get("minimum", "")
        opt = r.get("optimistic", "")
        lines.append(f"  {i}. {var}")
        lines.append(f"     Minimum: {mn}")
        if opt and opt != mn:
            lines.append(f"     Optimistic: {opt}")
    return "\n".join(lines)


def _format_claims_block(claims) -> str:
    if not claims:
        return "(Claims text not available from scraping pipeline)"
    lines = []
    for c in claims:
        ctype = c.get("claim_type", "")
        cnum = c.get("claim_number", "")
        ctext = c.get("claim_text", "")
        lines.append(f"Claim {cnum} ({ctype}):\n{ctext}")
    return "\n\n".join(lines)


def _format_covered_reqs(step5_result: dict) -> str:
    coverage = step5_result.get("requirement_coverage", [])
    covered = [r for r in coverage if r.get("covered")]
    if not covered:
        return "    (none)"
    lines = []
    for r in covered:
        req = r.get("requirement", "")
        ref = r.get("claim_reference", "")
        lines.append(f"    - {req}")
        if ref:
            lines.append(f"      Claim citation: {ref}")
    return "\n".join(lines)


def _format_uncovered_reqs(step5_result: dict) -> str:
    uncovered = step5_result.get("uncovered_requirements", [])
    if not uncovered:
        return "    (none — all requirements covered)"
    return "\n".join(f"    - {r}" for r in uncovered)


def _format_constraint_verdicts(step6_result: dict) -> str:
    verdicts = step6_result.get("constraint_verdicts", {})
    evidence = step6_result.get("violation_evidence", {})
    if not verdicts:
        return "    (no constraint data available)"
    lines = []
    for constraint, verdict in verdicts.items():
        ev = evidence.get(constraint, "")
        ev_str = f'\n      Evidence: "{ev}"' if ev else ""
        lines.append(f"    [{verdict}] {constraint}{ev_str}")
    return "\n".join(lines)


def _viability_to_feasibility(viability: str) -> str:
    return {"VIABLE": "HIGH", "PARTIALLY_VIABLE": "MEDIUM", "NOT_VIABLE": "LOW"}.get(
        viability, "LOW"
    )


def _req_text(req) -> str:
    """Extract human-readable variable name from a requirement (dict, dict-repr string, or plain string)."""
    if isinstance(req, dict):
        return req.get("variable", req.get("minimum", str(req)))[:100]
    s = str(req).strip()
    if s.startswith("{"):
        try:
            import ast as _ast

            d = _ast.literal_eval(s)
            if isinstance(d, dict):
                return d.get("variable", d.get("minimum", s))[:100]
        except (ValueError, SyntaxError, TypeError, KeyError):
            pass
    return s[:100]


def _extract_req_texts(s5: dict) -> tuple[list[str], list[str]]:
    """Return (covered_texts, uncovered_texts) as lists of clean requirement names."""
    coverage = s5.get("requirement_coverage", [])
    covered = [
        _req_text(item["requirement"])
        for item in coverage
        if item.get("covered") is True or str(item.get("covered", "")).lower() == "true"
    ]
    uncovered = [_req_text(r) for r in s5.get("uncovered_requirements", [])]
    return covered, uncovered


def _format_violations_prescreen(s6: dict) -> str:
    """Return a short violations summary for the prescreen prompt."""
    verdicts = s6.get("constraint_verdicts", {})
    if isinstance(verdicts, dict):
        violations = [
            k for k, v in verdicts.items() if v not in ("NO_VIOLATION", "CLEAR", "")
        ]
    else:
        violations = []
    count = s6.get("hard_violation_count", 0)
    if violations:
        return "; ".join(violations[:5])
    if count > 0:
        # constraint_verdicts not available (e.g., reconstructed from cache without full detail)
        return f"{count} hard constraint violation(s) — constraint texts unavailable (cached result)"
    return f"No hard constraint violations (overall={s6.get('overall', 'CLEAR')})"


# Pre-Step-8 Sonnet screen

PRE_SCREEN_SYSTEM_PROMPT = (
    "You are performing a two-part pre-screen of a patent-need pair before committing to "
    "full Opus modification analysis. Be conservative: only flag holistic blocking when "
    "highly confident of BOTH conditions simultaneously. When in doubt, set blocking=false "
    "and let the full analysis proceed. Return ONLY valid JSON matching the schema."
)

PRE_SCREEN_USER_PROMPT_TEMPLATE = """\
Evaluate this patent-need pair on two dimensions before committing to a full modification analysis.

NEED: {need_title}
Product type: {product_type}
Disease area: {disease}
Deployment context: {deployment_context}
Key minimum requirements:
{top_requirements}

PATENT:
Title: {patent_title}
Assignee: {assignee}
Technology class and core mechanism:
{mechanism_summary}
Requirements covered at Tier 2: {covered_requirements}
Requirements uncovered: {uncovered_requirements}
Tier 3 violations: {tier3_violations}

════════════════════════════════════════════
DIMENSION 1 — TECHNICAL PROCEED DECISION
════════════════════════════════════════════

Evaluate whether the patent's core technology could plausibly be modified to meet the
uncovered requirements and resolve the constraint violations identified above.

proceed_to_modifications is true only if ALL:
- verdict is PARTIAL or STRONG
- coverage_percent >= 30
- At least one covered requirement is a functional_requirement not just a
  performance requirement
- The covered technology is genuinely relevant to the need's core function, not peripherally

proceed_to_modifications is false if:
- The uncovered requirements represent fundamental incompatibilities that
  no modification of this technology could plausibly address
- The core mechanism is too distant from what the need requires even with extensive
  modification

Include:
proceed_reasoning: string — one paragraph explaining the technical proceed decision
  with specific reference to covered and uncovered requirements
confidence: HIGH | MEDIUM | LOW

════════════════════════════════════════════
DIMENSION 2 — HOLISTIC BLOCKING CHECK
════════════════════════════════════════════

Only evaluate this dimension if proceed_to_modifications is true from Dimension 1.
If proceed_to_modifications is false, set both blocking flags to false and skip this section.

Check for two specific BLOCKING-level concerns that make a full Opus modification
analysis wasteful. Be conservative — only flag as blocking when highly confident.
When in doubt set blocking to false and let Opus evaluate.

CHECK A — MARKET COMPETITION:
Are you highly confident that WHO-prequalified or widely commercially deployed products
already exist that:
1. Use the same or functionally equivalent core mechanism as this patent, AND
2. Meet the deployment context requirements stated above

Answer true only when highly confident of both conditions simultaneously. A product
that uses the same mechanism but fails the deployment context does not qualify. A product
that meets deployment context but uses a different mechanism does not qualify.

CHECK B — POLICY MISALIGNMENT:
Are you highly confident that current WHO policy explicitly recommends against or has
actively moved away from this technology class for the stated deployment context — not
merely that newer technologies are preferred, but that this class is specifically
contraindicated or deprioritized in current guidelines?

Answer true only when highly confident and able to cite a specific guideline and year.

BLOCKING CONDITION:
holistic_blocking is true only when BOTH Check A AND Check B are true AND your
confidence in both is HIGH.

A single blocking concern alone is not sufficient — both must be present and confirmed
with high confidence. This conservative threshold prevents false blocks that would cause
the pipeline to miss genuine matches.

If confidence in either check is MEDIUM or LOW, set holistic_blocking to false
regardless of the boolean values — let Opus evaluate with full context.

Include:
market_competition_blocking: bool
market_competition_reason: string — cite specific product names and evidence, null if false
policy_misalignment_blocking: bool
policy_misalignment_reason: string — cite specific WHO guideline title and year, null if false
holistic_blocking: bool
holistic_blocking_confidence: HIGH | MEDIUM | LOW

════════════════════════════════════════════
FINAL PROCEED DECISION
════════════════════════════════════════════

proceed_to_step8: true if AND ONLY IF:
- proceed_to_modifications is true, AND
- holistic_blocking is false

If proceed_to_modifications is false: proceed_to_step8 is false regardless of holistic check.
If holistic_blocking is true AND holistic_blocking_confidence is HIGH: proceed_to_step8 is false.
In all other cases: proceed_to_step8 is true.

Return JSON only:
{{
  "proceed_to_modifications": bool,
  "proceed_reasoning": string,
  "confidence": "HIGH" | "MEDIUM" | "LOW",
  "covered_requirements": [list],
  "uncovered_requirements": [list],

  "market_competition_blocking": bool,
  "market_competition_reason": string | null,
  "policy_misalignment_blocking": bool,
  "policy_misalignment_reason": string | null,
  "holistic_blocking": bool,
  "holistic_blocking_confidence": "HIGH" | "MEDIUM" | "LOW",

  "proceed_to_step8": bool,
  "block_reason": string | null
}}
"""


def pre_step8_screen(
    need: dict,
    s5: dict,
    s6: dict,
    s7: dict,
    pid: str,
    patent_map: dict,
) -> dict:
    """
    Pre-Step-8 Sonnet screen: technical proceed decision + holistic blocking check.
    Runs after Tier 3, before Step 8 Opus. One MODEL_TIER2 call.
    Defaults to proceed_to_step8=True on any failure so errors never silently block Opus.
    """
    _default: dict = {
        "proceed_to_modifications": True,
        "proceed_reasoning": "prescreen failed — defaulting to proceed",
        "confidence": "LOW",
        "covered_requirements": [],
        "uncovered_requirements": [],
        "market_competition_blocking": False,
        "market_competition_reason": None,
        "policy_misalignment_blocking": False,
        "policy_misalignment_reason": None,
        "holistic_blocking": False,
        "holistic_blocking_confidence": "LOW",
        "proceed_to_step8": True,
        "block_reason": None,
    }
    try:
        covered_texts, uncovered_texts = _extract_req_texts(s5)
        patent_title = patent_map.get(pid, {}).get("title", "Unknown")
        cpc_codes = patent_map.get(pid, {}).get("cpc_codes", "not available")

        mechanism_summary = (
            f"{patent_title}. "
            f"This patent covers the following TPP requirements through its claims: "
            f"{', '.join(covered_texts[:5]) if covered_texts else 'none identified'}. "
            f"Requirements not covered: "
            f"{', '.join(uncovered_texts[:3]) if uncovered_texts else 'none'}. "
            f"CPC codes: {cpc_codes}."
        )

        # Deployment context from need fields
        hc = need.get("hard_constraints") or []
        hc_vars = [
            c.get("variable", "")
            for c in hc[:4]
            if isinstance(c, dict) and c.get("variable")
        ]
        deployment_context = (
            "; ".join(
                filter(
                    None,
                    [
                        need.get("use_setting", ""),
                        need.get("target_population", ""),
                        ("Key constraints: " + ", ".join(hc_vars)) if hc_vars else "",
                    ],
                )
            )
            or "Not specified"
        )

        # Top 5 minimum requirement texts from functional + performance requirements
        func_reqs = need.get("functional_requirements") or []
        perf_reqs = need.get("performance_requirements") or []
        all_reqs = (func_reqs + perf_reqs)[:5]
        top_reqs_lines = []
        for i, r in enumerate(all_reqs, 1):
            if isinstance(r, dict):
                top_reqs_lines.append(
                    f"  {i}. {r.get('variable', '')}: {r.get('minimum', '')[:120]}"
                )
            else:
                top_reqs_lines.append(f"  {i}. {str(r)[:120]}")
        top_requirements = "\n".join(top_reqs_lines) or "  (not specified)"

        tier3_violations = _format_violations_prescreen(s6)

        prompt = PRE_SCREEN_USER_PROMPT_TEMPLATE.format(
            need_title=need.get("title", need.get("need_id", "Unknown")),
            product_type=need.get("product_type", "Not specified"),
            disease=need.get("disease") or "Not specified",
            deployment_context=deployment_context,
            top_requirements=top_requirements,
            patent_title=patent_title,
            assignee="Not available",
            mechanism_summary=mechanism_summary,
            covered_requirements=", ".join(covered_texts[:5]) or "none",
            uncovered_requirements=", ".join(uncovered_texts[:5]) or "none",
            tier3_violations=tier3_violations,
        )

        result = llm_client.call(
            step="step8_prescreen",
            need_id=need.get("need_id", "unknown"),
            patent_id=pid,
            pipeline_tier="prescreen",
            model=config.MODEL_TIER2,
            system_prompt=PRE_SCREEN_SYSTEM_PROMPT,
            user_prompt=prompt,
            max_tokens=1024,
            temperature=0.1,
        )
        if not isinstance(result, dict):
            return _default

        # Enforce proceed logic in Python (guards against model error)
        proceed_to_mods = bool(result.get("proceed_to_modifications", True))
        holistic_blocking = bool(result.get("holistic_blocking", False))
        holistic_conf = result.get("holistic_blocking_confidence", "LOW")

        if not proceed_to_mods:
            # If technical check fails, holistic check is irrelevant
            holistic_blocking = False
            result["holistic_blocking"] = False
            result["market_competition_blocking"] = False
            result["policy_misalignment_blocking"] = False

        if holistic_blocking and holistic_conf != "HIGH":
            # confidence below HIGH falls back to the conservative verdict
            holistic_blocking = False
            result["holistic_blocking"] = False

        proceed_to_step8 = proceed_to_mods and not holistic_blocking
        result["proceed_to_modifications"] = proceed_to_mods
        result["holistic_blocking"] = holistic_blocking
        result["proceed_to_step8"] = proceed_to_step8

        if not proceed_to_step8 and not result.get("block_reason"):
            if not proceed_to_mods:
                result["block_reason"] = (
                    f"Technical: {result.get('proceed_reasoning', '')[:120]}"
                )
            else:
                mkt = result.get("market_competition_reason") or ""
                pol = result.get("policy_misalignment_reason") or ""
                result["block_reason"] = (
                    f"Holistic block — Market: {mkt[:80]}; Policy: {pol[:80]}"
                ).rstrip("; ")

        return result

    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"  [pre_step8_screen] FAILED for {pid}: {exc} — defaulting to proceed")
        return _default


# Public API


def generate_pathways(
    need: dict,
    step5_result: dict,
    step6_result: dict,
    step7_result: dict,
    patent_map: dict,
) -> dict | None:
    """
    Generate modification pathways for one PARTIAL/STRONG-with-violations patent.
    All barriers addressed in a single Opus call.

    Returns None if trigger conditions are not met.
    Returned dict includes backward-compat aliases for step10_runner.py.
    """
    if not _should_run(step7_result, step6_result, step5_result):
        return None

    patent_id = step5_result["patent_id"]
    patent_info = patent_map.get(patent_id, {})

    # Tier 1 context may be stored on step5_result by the runner
    tier1_survivors = step5_result.get("_tier1_survivors", [])
    tier1_confidence = next(
        (
            s.get("confidence", "MEDIUM")
            for s in tier1_survivors
            if s.get("patent_id") == patent_id
        ),
        "MEDIUM",
    )
    tier1_quote = step5_result.get("_tier1_quote", "(not available)")

    n_req = step5_result.get("n_requirements") or 1
    n_cov = step5_result.get("n_covered", 0)
    coverage_pct = round((n_cov / n_req) * 100)

    user_prompt = USER_PROMPT_TEMPLATE.format(
        patent_id=patent_id,
        patent_title=patent_info.get("title", ""),
        grant_date=patent_info.get("grant_date", "not available"),
        abstract=patent_info.get("abstract") or "(abstract not available)",
        claims_block=_format_claims_block(step5_result.get("claims")),
        need_id=need.get("need_id", ""),
        need_title=need.get("title", ""),
        functional_requirements_block=_format_requirements_block(
            need.get("functional_requirements", [])
        ),
        hard_constraints_block=_format_requirements_block(
            need.get("hard_constraints", [])
        ),
        performance_requirements_block=_format_requirements_block(
            need.get("performance_requirements", [])
        ),
        tier1_confidence=tier1_confidence,
        tier1_quote=tier1_quote,
        tier2_verdict=step5_result.get("verdict", ""),
        n_covered=n_cov,
        n_requirements=step5_result.get("n_requirements", 0),
        coverage_pct=coverage_pct,
        covered_reqs_block=_format_covered_reqs(step5_result),
        uncovered_reqs_block=_format_uncovered_reqs(step5_result),
        constraint_overall=step6_result.get("overall", ""),
        hard_violation_count=step6_result.get("hard_violation_count", 0),
        constraint_verdicts_block=_format_constraint_verdicts(step6_result),
        technical_match=step7_result.get("technical_match", ""),
        evidence_quality=step7_result.get("evidence_quality", ""),
        confidence=step7_result.get("confidence", ""),
        justification=step7_result.get("justification", ""),
        holistic_screen_block="",
    )

    # Augment with PubMed literature context (Step 8 literature augmentation)
    lit_context_block, literature_evidence = (
        step8_literature_augment.fetch_literature_context(
            need=need,
            patent_id=patent_id,
            step5_result=step5_result,
            step7_result=step7_result,
        )
    )
    if lit_context_block:
        user_prompt = user_prompt + "\n" + lit_context_block

    raw = llm_client.call(
        step="step8_modification",
        need_id=need.get("need_id", ""),
        patent_id=patent_id,
        pipeline_tier="modification",
        model=config.MODEL_MODIFICATION,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=config.TIER2_MODIFICATION_MAX_TOKENS,
        temperature=config.TIER2_MODIFICATION_TEMPERATURE,
    )

    raw.setdefault("patent_id", patent_id)
    raw.setdefault("need_id", need.get("need_id", ""))
    raw.setdefault("overall_viability", "NOT_VIABLE")
    raw.setdefault("viability_summary", "")
    raw.setdefault("core_technology_modifications", [])
    raw.setdefault("adaptations", [])
    raw.setdefault("completeness_check", [])
    raw.setdefault("unaddressed_gaps", [])
    raw.setdefault("gap_type", "GENUINE_ABSENCE")
    raw.setdefault("gap_type_rationale", "")
    raw.setdefault("holistic_viability_concerns", [])
    raw.setdefault("expert_review_questions", [])
    raw.setdefault(
        "disclaimer",
        "FOR EXPERT EVALUATION ONLY. NOT A VALIDATED IMPLEMENTATION PATHWAY. "
        "Generated by AI pipeline for ISEF scientific research purposes.",
    )

    viability = raw["overall_viability"]

    # Backward-compat aliases consumed by step10_runner.py
    raw.setdefault(
        "expert_review_evaluation",
        {
            "warrants_expert_review": False,
            "verdict": "No expert_review_evaluation returned by model.",
            "blocking_reasons": [],
            "confidence": "LOW",
            "recommendation": "",
        },
    )

    # Backward-compat aliases consumed by step10_runner.py
    raw["modifications"] = raw["core_technology_modifications"]
    raw["overall_feasibility"] = _viability_to_feasibility(viability)
    raw["is_speculative"] = viability == "NOT_VIABLE"

    # Literature evidence fetched for this Step 8 call
    raw["literature_evidence"] = literature_evidence

    return raw


# Standalone test, run Step 8 on SYN00001 x DEMO-001 (the synthetic demo corpus)


def main() -> None:
    """Runs Step 8 on SYN00001 against DEMO-001 with the full input package. This makes
    a live API call and needs ANTHROPIC_API_KEY.
    """
    import os
    import json as _json
    import sqlite3

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import step9_logger

    step9_logger.init_logger(config.PIPELINE_LOG_JSONL)

    PATENT_ID = "SYN00001"
    NEED_ID = "DEMO-001"

    print(f"Step 8 standalone test: {PATENT_ID} x {NEED_ID}")
    print(f"Model: {config.MODEL_MODIFICATION}  DRY_RUN={config.DRY_RUN}\n")

    with open(config.NEEDS_PATH) as f:
        needs = _json.load(f)
    need = next(n for n in needs if n["need_id"] == NEED_ID)

    conn = sqlite3.connect(config.DB_PATH)
    row = conn.execute(
        "SELECT patent_id, title, abstract, grant_date FROM patents WHERE patent_id=?",
        (PATENT_ID,),
    ).fetchone()
    conn.close()
    if not row:
        print(f"Patent {PATENT_ID} not found in DB")
        return
    patent_map = {row[0]: {"title": row[1], "abstract": row[2], "grant_date": row[3]}}

    import patents_scraper

    claims = patents_scraper.fetch_claims(PATENT_ID)
    print(f"Claims fetched: {len(claims) if claims else 0}")
    if claims:
        for c in claims[:3]:
            print(
                f"  Claim {c['claim_number']} ({c['claim_type']}): "
                f"{c['claim_text'][:80]}..."
            )

    # Reconstruct pipeline evaluation context from previous full run
    step5_result = {
        "patent_id": PATENT_ID,
        "verdict": "STRONG_MATCH",
        "n_requirements": 1,
        "n_covered": 1,
        "requirement_coverage": [
            {
                "requirement": "Key Function — Detection of fecal contamination equivalent to E. coli in drinking water",
                "covered": True,
                "claim_reference": (
                    "Claim 1: 'A method of detecting the growth of E. coli and/or total "
                    "coliforms in a liquid sample comprising the steps of: (1) passing a "
                    "volume of the liquid to be tested through a membrane filter, "
                    "(2) placing the filter... on a plate of growth medium containing... "
                    "at least one indicator chosen from galactosides and glucuronides...'"
                ),
                "claim_number": 1,
            }
        ],
        "uncovered_requirements": [],
        "claims": claims,
        "_tier1_quote": (
            "An improved method for detection of total coliforms and E. coli comprising "
            "a broth containing an ingredient that will encourage growth and repair of "
            "injured coliforms, buffers to maintain a pH in the range of 6.5-8, at least "
            "one agent that suppresses growth of gram positive cocci and spore-forming "
            "organisms, at least one active agent that will suppress growth of non-coliform "
            "gram negative bacteria, and at least one chromogen or fluorogen has been used "
            "effectively and is cost effective."
        ),
    }

    step6_result = {
        "patent_id": PATENT_ID,
        "overall": "FLAGGED",
        "hard_violation_count": 1,
        "constraint_verdicts": {
            "Power Requirements — Can be operated on site with a portable power source or no power requirement": "NO_VIOLATION",
            "Safety Requirements — Device and consumables must be non-hazardous and non-toxic per WHO standards, including reagents or by-products": "NO_VIOLATION",
            "Equipment dimensions — For 10 tests: smaller than 50cm x 20cm x 35cm, maximum 10kg weight": "NO_VIOLATION",
            "Performance: Sensitivity and Specificity — False positive <10%; False negative <10% (Sub 100 CFU/100mL)": "NO_VIOLATION",
            "Sample size Characteristic — turbidity 0-10 NTU, pH 5.5-8.5, broad salinity (drinkable water range)": "NO_VIOLATION",
            "Materials used — Waterproof as a packaged product and durable for transportation on rough roads and small boats": "NO_VIOLATION",
            "Regulatory Approvals — Studies demonstrating equivalence to reference methods in multiple settings": "NO_VIOLATION",
            "Target Unit Price — Between US$1,001 and US$6,000": "NO_VIOLATION",
            "Operating Conditions — Suitable for field use: 0-45 deg C, 40-88% RH, daily fluctuations 25-40 deg C, must not require cold chain": "VIOLATION",
            "Equipment Dimensions — Must be portable, lightweight, no bigger than carry-on suitcase, accommodate at least 10 tests/day": "NO_VIOLATION",
            "Number of samples — 5-10 in a working day (6 hours)": "NO_VIOLATION",
        },
        "violation_evidence": {
            "Operating Conditions — Suitable for field use: 0-45 deg C, 40-88% RH, daily fluctuations 25-40 deg C, must not require cold chain": (
                "Patent specifies incubation in a broth or on plates with growth media "
                "requiring controlled temperature conditions. The abstract states buffers "
                "maintain pH in range 6.5-8 but makes no reference to operation at "
                "temperatures up to 45 deg C, humidity tolerance, or cold-chain-free "
                "storage. The claimed incubation method requires temperatures of 20-37 deg C "
                "as standard microbiological practice for coliform detection, which conflicts "
                "with the requirement for field use in ambient temperatures up to 45 deg C "
                "without cold chain."
            ),
        },
    }

    step7_result = {
        "technical_match": "PARTIAL",
        "evidence_quality": "PLAUSIBLE",
        "confidence": 0.35,
        "justification": (
            "The patent directly addresses the core functional requirement for E. coli "
            "detection, as stated in the abstract: 'An improved method for detection of "
            "total coliforms and E. coli' using a broth-based system with "
            "chromogenic/fluorogenic agents. However, the patent provides no evidence of "
            "suitability for the hard constraint requiring field use in extreme weather "
            "conditions (0-45 deg C, 40-88% relative humidity, no cold chain requirement). "
            "The patent describes a broth-based detection method with buffers and growth "
            "media, which typically requires controlled storage and incubation conditions, "
            "but the patent text contains no specifications regarding temperature stability, "
            "humidity tolerance, or cold-chain independence. The abstract's claim of being "
            "'cost effective' is relevant to low-resource settings, but without explicit "
            "evidence addressing environmental robustness and field deployment conditions, "
            "the patent cannot be confirmed as meeting the violated constraint."
        ),
    }

    print("\nCalling Step 8 (claude-opus-4-6)...\n")
    result = generate_pathways(
        need, step5_result, step6_result, step7_result, patent_map
    )

    if result is None:
        print("Step 8 returned None — trigger conditions not met")
        return

    # Print full output (exclude backward-compat aliases for display clarity)
    display = {
        k: v
        for k, v in result.items()
        if k not in ("modifications", "overall_feasibility", "is_speculative")
    }
    print(_json.dumps(display, indent=2))
    print("\n--- Backward-compat fields ---")
    print(f"overall_feasibility : {result['overall_feasibility']}")
    print(f"is_speculative      : {result['is_speculative']}")
    print(f"modifications count : {len(result['modifications'])}")


if __name__ == "__main__":
    main()


# Batch API helpers


def build_batch_request(
    need: dict,
    s5: dict,
    s6: dict,
    s7: dict,
    patent_map: dict,
    prescreen: dict | None = None,
    force_run: bool = False,
) -> dict | None:
    """Builds one modification request for the batch API, or returns None when
    _should_run is False and force_run is not set.

    force_run is for complete matches with non-blocking concerns, which go through Opus
    so the concerns are addressed.
    """
    if not force_run and not _should_run(s7, s6, s5):
        return None

    nid = need.get("need_id", "")
    patent_id = s5["patent_id"]
    patent_info = patent_map.get(patent_id, {})

    tier1_survivors = s5.get("_tier1_survivors", [])
    tier1_confidence = next(
        (
            sv.get("confidence", "MEDIUM")
            for sv in tier1_survivors
            if sv.get("patent_id") == patent_id
        ),
        "MEDIUM",
    )
    tier1_quote = s5.get("_tier1_quote", "(not available)")

    n_req = s5.get("n_requirements") or 1
    n_cov = s5.get("n_covered", 0)
    coverage_pct = round((n_cov / n_req) * 100)

    user_prompt = USER_PROMPT_TEMPLATE.format(
        patent_id=patent_id,
        patent_title=patent_info.get("title", ""),
        grant_date=patent_info.get("grant_date", "not available"),
        abstract=patent_info.get("abstract") or "(abstract not available)",
        claims_block=_format_claims_block(s5.get("claims")),
        need_id=nid,
        need_title=need.get("title", ""),
        functional_requirements_block=_format_requirements_block(
            need.get("functional_requirements", [])
        ),
        hard_constraints_block=_format_requirements_block(
            need.get("hard_constraints", [])
        ),
        performance_requirements_block=_format_requirements_block(
            need.get("performance_requirements", [])
        ),
        tier1_confidence=tier1_confidence,
        tier1_quote=tier1_quote,
        tier2_verdict=s5.get("verdict", ""),
        n_covered=n_cov,
        n_requirements=s5.get("n_requirements", 0),
        coverage_pct=coverage_pct,
        covered_reqs_block=_format_covered_reqs(s5),
        uncovered_reqs_block=_format_uncovered_reqs(s5),
        constraint_overall=s6.get("overall", ""),
        hard_violation_count=s6.get("hard_violation_count", 0),
        constraint_verdicts_block=_format_constraint_verdicts(s6),
        technical_match=s7.get("technical_match", ""),
        evidence_quality=s7.get("evidence_quality", ""),
        confidence=s7.get("confidence", ""),
        justification=s7.get("justification", ""),
        holistic_screen_block=_format_holistic_screen_block(prescreen),
    )

    return {
        "custom_id": f"{nid}__{patent_id}__s8",
        "model": config.MODEL_MODIFICATION,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "max_tokens": config.TIER2_MODIFICATION_MAX_TOKENS,
        "temperature": config.TIER2_MODIFICATION_TEMPERATURE,
    }


def parse_batch_result(patent_id: str, need_id: str, raw: dict) -> dict:
    """Parse one modification pathway batch result. Returns s8 dict."""
    raw.setdefault("patent_id", patent_id)
    raw.setdefault("need_id", need_id)
    raw.setdefault("overall_viability", "NOT_VIABLE")
    raw.setdefault("viability_summary", "")
    raw.setdefault("core_technology_modifications", [])
    raw.setdefault("adaptations", [])
    raw.setdefault("completeness_check", [])
    raw.setdefault("unaddressed_gaps", [])
    raw.setdefault("gap_type", "GENUINE_ABSENCE")
    raw.setdefault("gap_type_rationale", "")
    raw.setdefault("holistic_viability_concerns", [])
    raw.setdefault("expert_review_questions", [])
    raw.setdefault(
        "disclaimer",
        "FOR EXPERT EVALUATION ONLY. NOT A VALIDATED IMPLEMENTATION PATHWAY. "
        "Generated by AI pipeline for ISEF scientific research purposes.",
    )
    raw.setdefault(
        "expert_review_evaluation",
        {
            "warrants_expert_review": False,
            "verdict": "No expert_review_evaluation returned by model.",
            "blocking_reasons": [],
            "confidence": "LOW",
            "recommendation": "",
        },
    )

    viability = raw["overall_viability"]
    raw["modifications"] = raw["core_technology_modifications"]
    raw["overall_feasibility"] = _viability_to_feasibility(viability)
    raw["is_speculative"] = viability == "NOT_VIABLE"
    raw["literature_evidence"] = []

    return raw


# Batch prescreen (Phase 4b), Sonnet screen before Opus


def build_prescreen_batch_request(
    need: dict, s5: dict, s6: dict, s7: dict, patent_map: dict
) -> dict | None:
    """
    Build one pre-Step-8 Sonnet screen batch request.
    Returns None if the patent is not eligible for Opus (publications, _should_run=False).
    Reuses the same prompt and helpers as the sequential pre_step8_screen.
    """
    if not _should_run(s7, s6, s5):
        return None
    if s5.get("source_type") == "PUBLICATION":
        return None

    nid = need.get("need_id", "")
    pid = s5["patent_id"]

    covered_texts, uncovered_texts = _extract_req_texts(s5)
    patent_title = patent_map.get(pid, {}).get("title", "Unknown")
    cpc_codes = patent_map.get(pid, {}).get("cpc_codes", "not available")

    mechanism_summary = (
        f"{patent_title}. "
        f"This patent covers the following TPP requirements through its claims: "
        f"{', '.join(covered_texts[:5]) if covered_texts else 'none identified'}. "
        f"Requirements not covered: "
        f"{', '.join(uncovered_texts[:3]) if uncovered_texts else 'none'}. "
        f"CPC codes: {cpc_codes}."
    )

    hc = need.get("hard_constraints") or []
    hc_vars = [
        c.get("variable", "")
        for c in hc[:4]
        if isinstance(c, dict) and c.get("variable")
    ]
    deployment_context = (
        "; ".join(
            filter(
                None,
                [
                    need.get("use_setting", ""),
                    need.get("target_population", ""),
                    ("Key constraints: " + ", ".join(hc_vars)) if hc_vars else "",
                ],
            )
        )
        or "Not specified"
    )

    func_reqs = need.get("functional_requirements") or []
    perf_reqs = need.get("performance_requirements") or []
    all_reqs = (func_reqs + perf_reqs)[:5]
    top_reqs_lines = []
    for i, r in enumerate(all_reqs, 1):
        if isinstance(r, dict):
            top_reqs_lines.append(
                f"  {i}. {r.get('variable', '')}: {r.get('minimum', '')[:120]}"
            )
        else:
            top_reqs_lines.append(f"  {i}. {str(r)[:120]}")
    top_requirements = "\n".join(top_reqs_lines) or "  (not specified)"

    tier3_violations = _format_violations_prescreen(s6)

    prompt = PRE_SCREEN_USER_PROMPT_TEMPLATE.format(
        need_title=need.get("title", need.get("need_id", "Unknown")),
        product_type=need.get("product_type", "Not specified"),
        disease=need.get("disease") or "Not specified",
        deployment_context=deployment_context,
        top_requirements=top_requirements,
        patent_title=patent_title,
        assignee="Not available",
        mechanism_summary=mechanism_summary,
        covered_requirements=", ".join(covered_texts[:5]) or "none",
        uncovered_requirements=", ".join(uncovered_texts[:5]) or "none",
        tier3_violations=tier3_violations,
    )

    return {
        "custom_id": f"{nid}__{pid}__prescreen",
        "model": config.MODEL_TIER2,
        "system_prompt": PRE_SCREEN_SYSTEM_PROMPT,
        "user_prompt": prompt,
        "max_tokens": 1024,
        "temperature": 0.1,
    }


def parse_prescreen_batch_result(pid: str, nid: str, raw: dict) -> dict:
    """
    Parse one prescreen batch result dict (already JSON-decoded by the batch runner).
    Applies the same Python override guards as the sequential pre_step8_screen.
    Returns a prescreen dict with proceed_to_step8 set correctly.
    """
    _default: dict = {
        "proceed_to_modifications": True,
        "proceed_reasoning": "prescreen parse failed — defaulting to proceed",
        "confidence": "LOW",
        "covered_requirements": [],
        "uncovered_requirements": [],
        "market_competition_blocking": False,
        "market_competition_reason": None,
        "policy_misalignment_blocking": False,
        "policy_misalignment_reason": None,
        "holistic_blocking": False,
        "holistic_blocking_confidence": "LOW",
        "proceed_to_step8": True,
        "block_reason": None,
    }
    if not isinstance(raw, dict):
        return _default

    result = dict(raw)
    result.setdefault("proceed_to_modifications", True)
    result.setdefault("holistic_blocking", False)
    result.setdefault("holistic_blocking_confidence", "LOW")
    result.setdefault("market_competition_blocking", False)
    result.setdefault("policy_misalignment_blocking", False)

    proceed_to_mods = bool(result.get("proceed_to_modifications", True))
    holistic_blocking = bool(result.get("holistic_blocking", False))
    holistic_conf = result.get("holistic_blocking_confidence", "LOW")

    if not proceed_to_mods:
        holistic_blocking = False
        result["holistic_blocking"] = False
        result["market_competition_blocking"] = False
        result["policy_misalignment_blocking"] = False

    if holistic_blocking and holistic_conf != "HIGH":
        holistic_blocking = False
        result["holistic_blocking"] = False

    proceed_to_step8 = proceed_to_mods and not holistic_blocking
    result["proceed_to_modifications"] = proceed_to_mods
    result["holistic_blocking"] = holistic_blocking
    result["proceed_to_step8"] = proceed_to_step8

    if not proceed_to_step8 and not result.get("block_reason"):
        if not proceed_to_mods:
            result["block_reason"] = (
                f"Technical: {result.get('proceed_reasoning', '')[:120]}"
            )
        else:
            mkt = result.get("market_competition_reason") or ""
            pol = result.get("policy_misalignment_reason") or ""
            result["block_reason"] = (
                f"Holistic block — Market: {mkt[:80]}; Policy: {pol[:80]}"
            ).rstrip("; ")

    return result
