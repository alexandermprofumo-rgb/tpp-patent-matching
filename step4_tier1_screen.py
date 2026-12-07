"""Screens each candidate with Haiku for a yes or no on whether it addresses the need at
all.

The prompt rules out a different disease or biological target, a detection target unlike
the need's, a lab-only method when the need is point-of-care, and therapeutics or
vaccines when the need is a diagnostic. A yes has to quote the patent text and becomes a
no without one. Confidence is a number from 0 to 1, and any verdict below
TIER1_LOW_CONFIDENCE_THRESHOLD (0.6 by default) is also written to
outputs/tier1_low_confidence.jsonl for review.
"""

import json
import random
import re

import config
import llm_client

SYSTEM_PROMPT = """\
You are evaluating patent relevance for humanitarian technology matching. Base decisions
strictly on the text provided — never infer or assume.

ELIMINATE (return NO) if ANY of the following are true:
- The patent's primary application is a different disease or biological target than the
  need. Shared platform technology is not sufficient — the specific organism, pathogen
  class, or analyte must match.
- The patent describes a laboratory-only method and the need specifies point-of-care or
  field deployment, with no indication the method could adapt to non-laboratory settings.
- The patent is primarily about drug treatment, vaccine, or therapeutic intervention
  rather than diagnosis or detection.

PASS (return YES) only if ALL THREE are true:
1. The patent's primary disease area or biological target matches the need's specific
   organism, pathogen class, or analyte.
2. The patent describes a detection, diagnostic, monitoring, or measurement technology.
3. There is a plausible direct connection between the patent's core mechanism and the
   need's primary functional requirement, evidenced by text in the abstract.

For every YES verdict, include a verbatim quote from the patent abstract that directly
supports the match. A YES verdict without a supporting quote is automatically converted
to NO.\
"""

USER_PROMPT_TEMPLATE = """\
== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}
Description: {plain_description}
Intended use: {intended_use}
Use setting: {use_setting}

== CANDIDATE PATENTS TO SCREEN ==
Apply the elimination and pass criteria from the system prompt to each patent below.

Return a JSON object with a single key "verdicts" containing a list.
Each item must have:
  - "patent_id": the patent ID string
  - "verdict": "YES" or "NO"
  - "supporting_quote": verbatim text from the abstract that directly supports the
    verdict (required for YES; use null for NO)
  - "confidence": a decimal number from 0.0 to 1.0 representing your certainty.
    Use 0.9-1.0 for clear matches or clear mismatches. Use 0.6-0.89 when there is
    some ambiguity. Use below 0.6 only when you are genuinely uncertain whether the
    elimination criteria apply.
  - "elimination_reason": if verdict is NO, briefly state which elimination criterion
    was triggered (e.g. "different disease target", "therapeutic not diagnostic",
    "lab-only method"); use null for YES verdicts.

Patents:
{candidates_block}

Return ONLY the JSON object. No commentary.
"""

# Publications get harder Tier 1 questions, since unlike patents they have no claims to show
# implementability, and the publication score threshold already covers topical relevance.

_PUB_SYSTEM_PROMPT = """\
You are screening academic publications for humanitarian technology needs. Disease
relevance is already confirmed. Apply THREE harder filters:

Q1 — IMPLEMENTABILITY
Does this paper describe a specific technical method, assay, device, compound, or
biological component that could be implemented by another laboratory or manufacturer?

Answer NO if the paper:
- Is primarily a review or meta-analysis of existing approaches
- Describes epidemiology or disease burden without a new method
- Evaluates or validates an existing commercial product without new technology
- Is a clinical trial of an existing approved intervention
- Describes computational or modelling methods with no physical implementation
- Describes a laboratory-only method when the need requires field/POC use

Answer YES only if the paper describes something new and implementable with sufficient
technical detail that a domain expert could reproduce or build upon it.
Required if YES: verbatim quote ≤30 words from the abstract with concrete technical
language (method name, measurable parameter, device component, compound class, or
performance result). If no such quote exists, answer NO.

Q2A — DEPLOYMENT COMPATIBILITY
Does the technology match the deployment context?

Answer NO if ANY explicit mismatch:
- Requires central/reference laboratory when need specifies peripheral/field deployment
- Requires specialist operators when need specifies minimally trained workers
- Requires equipment explicitly excluded by the need's hard constraints
  (e.g., cold chain when need prohibits it; electricity when need specifies no-power)
- Time-to-result demonstrably exceeds the need's stated maximum

Answer YES if compatible or if the paper does not specify deployment constraints.

Q2B — PERFORMANCE PLAUSIBILITY
Does the technology plausibly meet minimum performance thresholds?

Answer NO only if BOTH: (1) the abstract explicitly states a performance figure AND
(2) that figure is demonstrably below a stated minimum threshold, OR the method class
is fundamentally incompatible with a hard constraint.
Answer YES if performance is not reported, meets thresholds, or the technology is novel.

Q2C — REQUIREMENT QUOTE
Does the technology directly address at least one stated minimum requirement?
Required if YES: verbatim quote ≤30 words from the abstract showing direct technical
connection to a specific requirement. If no such quote exists, answer NO.

PASS (tier1_pass: true) ONLY if Q1 AND Q2A AND Q2B AND Q2C are all YES, with Q1 and
Q2C both having non-empty supporting quotes.\
"""

_PUB_USER_PROMPT_TEMPLATE = """\
== WHO TARGET PRODUCT PROFILE NEED ==
Need ID: {need_id}
Title: {need_title}
Use setting: {use_setting}

== DEPLOYMENT CONSTRAINTS (for Q2A check) ==
{deployment_constraints_block}

== MINIMUM PERFORMANCE THRESHOLDS (for Q2B check) ==
{performance_thresholds_block}

== MINIMUM REQUIREMENTS (for Q2C quote; must address at least one) ==
{requirements_block}

== PUBLICATIONS TO SCREEN ==
For each publication return a JSON object with key "verdicts" containing a list.
Each item must have:
  "pub_id": the publication ID string
  "implementability": true or false  (Q1)
  "implementability_quote": verbatim ≤30-word quote from abstract (required if true, null if false)
  "implementability_reason": one sentence explaining what the quote demonstrates (null if false)
  "deployment_compatible": true or false  (Q2A)
  "deployment_reason": one sentence — if false, name the specific mismatch; if true, "compatible" or "unspecified"
  "performance_plausible": true or false  (Q2B)
  "performance_reason": one sentence — if false, cite the reported figure vs. threshold; if true, "meets threshold", "not reported", or "novel method"
  "requirement_relevance": true or false  (Q2C)
  "requirement_relevance_quote": verbatim ≤30-word quote from abstract (required if true, null if false)
  "requirement_matched": which specific requirement the quote addresses (null if false)
  "tier1_pass": true only if Q1 AND Q2A AND Q2B AND Q2C are all true, with implementability_quote AND requirement_relevance_quote both non-empty
  "confidence": "HIGH", "MEDIUM", or "LOW"

Rule: if tier1_pass is true but implementability_quote or requirement_relevance_quote is null/empty, force tier1_pass to false.
Return ONLY the JSON object. No commentary.

Publications:
{candidates_block}
"""

_PUB_TIER1_BATCH_SIZE = 25  # fewer, larger Haiku calls


# Appended to USER_PROMPT_TEMPLATE when the need is detected as software/algorithm type
SOFTWARE_NEED_ADDENDUM = """
== ADDITIONAL SCREENING CRITERIA FOR THIS NEED ==
This need requires a SOFTWARE or ALGORITHM platform, not a physical diagnostic device.
ALL THREE of the following must be true for a YES verdict:

1. The patent addresses software, algorithms, or computational decision support
   (not merely a physical device with embedded firmware).
2. The patent explicitly incorporates or integrates diagnostic test results as
   inputs to the decision logic (not just vital signs, clinical observations,
   or laboratory reference values alone).
3. The patent has evidence of applicability to resource-limited or low-infrastructure
   settings, OR addresses infectious disease diagnosis specifically.

Return NO for:
- Patents that are purely physical diagnostic devices with no software decision component
- Patents that are clinical decision algorithms using only vital signs or lab values
  with no point-of-care diagnostic test integration
- Generic EHR, hospital information systems, or patient management software
  with no diagnostic test integration

"""

# Keywords that indicate a need is software/algorithm type
_SOFTWARE_TITLE_KEYWORDS = [
    "algorithm",
    "software",
    "decision support",
    "clinical decision",
    "electronic",
    "platform",
    "system",
    "digital",
    "computational",
    "information system",
    "data",
]

_SOFTWARE_REQ_KEYWORDS = [
    "algorithm",
    "software",
    "decision logic",
    "decision support",
    "electronic",
    "digital",
    "computational",
    "data processing",
    "user interface",
    "database",
    "network",
    "connectivity",
]


def _is_software_need(need: dict) -> bool:
    """
    Return True when the need is a software/algorithm TPP rather than a
    device or diagnostic reagent TPP.
    Checks title and functional_requirements for indicator keywords.
    """
    title = (need.get("title") or "").lower()
    if any(kw in title for kw in _SOFTWARE_TITLE_KEYWORDS):
        # Confirm with requirements, avoid false positives from titles like
        # "diagnostic test system" that describe hardware
        reqs = need.get("functional_requirements") or []
        req_text = " ".join(str(r) for r in reqs).lower()
        if any(kw in req_text for kw in _SOFTWARE_REQ_KEYWORDS):
            return True
    return False


def _format_candidates_block(candidates: list[dict]) -> str:
    lines = []
    for c in candidates:
        title = c.get("title") or ""
        abstract = c.get("abstract") or ""
        lines.append(f"[{c['patent_id']}]\nTitle: {title}\nAbstract: {abstract}\n")
    return "\n---\n".join(lines)


def _format_requirements_block(need: dict, max_reqs: int = 5) -> str:
    """
    Return a bullet list of the top functional requirements + hard constraints
    for use in the publication Tier 1 two-question screen.
    """
    lines = []
    func_reqs = need.get("functional_requirements") or []
    hard_cons = need.get("hard_constraints") or []

    for r in func_reqs[: max(max_reqs - 1, 3)]:
        var = r.get("variable") or r.get("name") or ""
        minv = r.get("minimum") or ""
        if var or minv:
            lines.append(f"- {var}: {minv}" if minv else f"- {var}")

    for c in hard_cons[:2]:
        var = c.get("variable") or c.get("name") or ""
        minv = c.get("minimum") or ""
        if var or minv:
            lines.append(f"- [HARD] {var}: {minv}" if minv else f"- [HARD] {var}")

    return "\n".join(lines) if lines else "- (no requirements listed)"


# Keywords for deployment constraint extraction (Q2A)
_DEPLOYMENT_KEYWORDS = [
    "setting",
    "deploy",
    "infrastructure",
    "operator",
    "facility",
    "level",
    "community",
    "field",
    "peripheral",
    "district",
    "hospital",
    "clinic",
    "laboratory",
    "lab",
    "turnaround",
    "time-to-result",
    "electricity",
    "power",
    "cold chain",
    "refrigerat",
    "technician",
    "training",
    "trained",
    "skill",
    "rural",
    "resource-limited",
    "resource limited",
    "primary care",
]

# Keywords for performance threshold extraction (Q2B)
_PERFORMANCE_KEYWORDS = [
    "sensitivity",
    "specificity",
    "accuracy",
    "time-to-result",
    "turnaround",
    "temperature",
    "stability",
    "shelf",
    "detection limit",
    "limit of detection",
    "lod",
    "throughput",
    "reproducibility",
    "precision",
    "recall",
    "positive predictive",
    "negative predictive",
    "ppv",
    "npv",
]


def _format_deployment_constraints(need: dict) -> str:
    """Lists the hard constraints about deployment setting, infrastructure, operator
    skill or turnaround time, for question 2A of the screen. Draws on
    hard_constraints, use_setting and intended_use.
    """
    lines = []

    # Pull use_setting as top context
    use_setting = (need.get("use_setting") or "").strip()
    if use_setting:
        lines.append(f"- Use setting: {use_setting}")

    # Filter hard_constraints for deployment-relevant entries
    hard_cons = need.get("hard_constraints") or []
    for c in hard_cons:
        var = (c.get("variable") or c.get("name") or "").lower()
        minv = c.get("minimum") or c.get("value") or ""
        text = f"{var} {str(minv)}".lower()
        if any(kw in text for kw in _DEPLOYMENT_KEYWORDS):
            label = c.get("variable") or c.get("name") or ""
            if minv:
                lines.append(f"- [HARD] {label}: {minv}")
            elif label:
                lines.append(f"- [HARD] {label}")

    # Also scan functional_requirements for setting/operator references
    func_reqs = need.get("functional_requirements") or []
    for r in func_reqs:
        var = (r.get("variable") or r.get("name") or "").lower()
        minv = r.get("minimum") or ""
        text = f"{var} {str(minv)}".lower()
        if any(
            kw in text for kw in _DEPLOYMENT_KEYWORDS[:8]
        ):  # core deployment terms only
            label = r.get("variable") or r.get("name") or ""
            if minv:
                lines.append(f"- {label}: {minv}")
            elif label:
                lines.append(f"- {label}")

    return (
        "\n".join(lines)
        if lines
        else "- (no specific deployment constraints listed; use setting above applies)"
    )


def _format_performance_thresholds(need: dict, max_thresholds: int = 4) -> str:
    """Lists quantitative performance thresholds from hard_constraints and
    functional_requirements for question 2B, putting entries with numeric minimums
    and performance variable names first.
    """
    lines = []
    seen = set()

    def _add(label: str, minv: str, prefix: str = "") -> None:
        key = label.lower()
        if key not in seen:
            seen.add(key)
            if minv:
                lines.append(f"- {prefix}{label}: {minv}")
            elif label:
                lines.append(f"- {prefix}{label}")

    # Hard constraints first (higher priority)
    hard_cons = need.get("hard_constraints") or []
    for c in hard_cons:
        if len(lines) >= max_thresholds:
            break
        var = c.get("variable") or c.get("name") or ""
        minv = c.get("minimum") or c.get("value") or ""
        text = f"{var} {str(minv)}".lower()
        if any(kw in text for kw in _PERFORMANCE_KEYWORDS):
            _add(var, str(minv) if minv else "", "[HARD] ")

    # Functional requirements for remaining slots
    func_reqs = need.get("functional_requirements") or []
    for r in func_reqs:
        if len(lines) >= max_thresholds:
            break
        var = r.get("variable") or r.get("name") or ""
        minv = r.get("minimum") or ""
        text = f"{var} {str(minv)}".lower()
        if any(kw in text for kw in _PERFORMANCE_KEYWORDS):
            _add(var, str(minv) if minv else "")

    return (
        "\n".join(lines)
        if lines
        else "- (no quantitative performance thresholds listed)"
    )


_TIER1_BATCH_SIZE = 40  # candidates per LLM call, keeps output well within 4096 tokens

_EXCLUSION_BLOCK_TEMPLATE = """\

== EXPLICIT EXCLUSIONS FOR THIS NEED ==
{exclusion_context}
Patents or publications describing ANY of the following technology classes should be
eliminated at Tier 1 regardless of disease relevance:
{excluded_classes_block}
"""


def _format_exclusion_block(need: dict) -> str:
    """
    Return the formatted exclusion block if the need has a non-null
    need_exclusion_context, otherwise return an empty string.
    """
    ctx = need.get("need_exclusion_context") or {}
    exc_context = ctx.get("exclusion_context") or ""
    exc_classes = ctx.get("excluded_technology_classes") or []
    if not exc_context:
        return ""
    classes_block = (
        "\n".join(f"  - {c}" for c in exc_classes)
        if exc_classes
        else "  (see exclusion context above)"
    )
    return _EXCLUSION_BLOCK_TEMPLATE.format(
        exclusion_context=exc_context,
        excluded_classes_block=classes_block,
    )


def _screen_batch(
    need: dict,
    batch: list[dict],
    score_map: dict,
    source_map: dict,
    is_software: bool,
    pub_addendum: str,
) -> tuple[list[dict], list[dict]]:
    """Screen one batch of candidates. Returns (results, low_confidence_log)."""
    user_prompt = pub_addendum
    if is_software:
        user_prompt += SOFTWARE_NEED_ADDENDUM
    exclusion_block = _format_exclusion_block(need)
    user_prompt += USER_PROMPT_TEMPLATE.format(
        need_id=need.get("need_id", ""),
        need_title=need.get("title", ""),
        plain_description=need.get("plain_description", ""),
        intended_use=need.get("intended_use", ""),
        use_setting=need.get("use_setting", ""),
        candidates_block=_format_candidates_block(batch),
    )
    if exclusion_block:
        # Insert exclusion block before the candidates section
        user_prompt = user_prompt.replace(
            "== CANDIDATE PATENTS TO SCREEN ==",
            exclusion_block.strip() + "\n\n== CANDIDATE PATENTS TO SCREEN ==",
        )

    raw = llm_client.call(
        step="step4_tier1_screen",
        need_id=need.get("need_id", ""),
        patent_id=None,
        pipeline_tier="tier1",
        model=config.MODEL_TIER1,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=config.TIER1_MAX_TOKENS,
        temperature=config.TIER1_TEMPERATURE,
    )

    verdicts_raw = raw.get("verdicts", [])
    if not isinstance(verdicts_raw, list):
        verdicts_raw = [raw] if "verdict" in raw else []

    nid = need.get("need_id", "")
    results: list[dict] = []
    low_confidence_log: list[dict] = []

    for item in verdicts_raw:
        pid = str(item.get("patent_id", ""))
        verdict = str(item.get("verdict", "NO")).upper()
        quote = item.get("supporting_quote") or ""
        elimination_reason = item.get("elimination_reason") or ""

        raw_conf = item.get("confidence", 0.8)
        if isinstance(raw_conf, (int, float)):
            confidence_score = float(max(0.0, min(1.0, raw_conf)))
        else:
            confidence_score = {"HIGH": 0.9, "MEDIUM": 0.7, "LOW": 0.4}.get(
                str(raw_conf).upper(), 0.7
            )

        if verdict == "YES" and not quote.strip():
            verdict = "NO"
            elimination_reason = "auto-converted: no supporting quote"

        if confidence_score < config.TIER1_LOW_CONFIDENCE_THRESHOLD:
            low_confidence_log.append(
                {
                    "need_id": nid,
                    "patent_id": pid,
                    "verdict": verdict,
                    "confidence": confidence_score,
                    "elimination_reason": elimination_reason,
                    "supporting_quote": quote,
                }
            )

        if verdict == "YES":
            results.append(
                {
                    "patent_id": pid,
                    "source_type": source_map.get(pid, "PATENT"),
                    "verdict": verdict,
                    "supporting_quote": quote,
                    "confidence": confidence_score,
                    "elimination_reason": None,
                    "combined_score": score_map.get(pid, 0.0),
                }
            )

    return results, low_confidence_log


def _screen_pub_batch(
    need: dict,
    batch: list[dict],
    score_map: dict,
) -> tuple[list[dict], list[dict]]:
    """
    Screen one batch of PUBLICATIONS with the two-question implementability +
    requirement-relevance prompt. Returns (results, low_confidence_log).

    A publication passes ONLY if both implementability AND requirement_relevance
    are true AND both have non-empty supporting quotes.
    """
    nid = need.get("need_id", "")

    # Publications use pub_id field (stored in patent_id column)
    candidates_block = "\n---\n".join(
        f"[{c['patent_id']}]\nTitle: {c.get('title', '')}\nAbstract: {c.get('abstract', '')}\n"
        for c in batch
    )

    pub_exclusion_block = _format_exclusion_block(need)
    user_prompt = _PUB_USER_PROMPT_TEMPLATE.format(
        need_id=nid,
        need_title=need.get("title", ""),
        use_setting=need.get("use_setting", ""),
        deployment_constraints_block=_format_deployment_constraints(need),
        performance_thresholds_block=_format_performance_thresholds(need),
        requirements_block=_format_requirements_block(need),
        candidates_block=candidates_block,
    )
    if pub_exclusion_block:
        user_prompt = user_prompt.replace(
            "== PUBLICATIONS TO SCREEN ==",
            pub_exclusion_block.strip() + "\n\n== PUBLICATIONS TO SCREEN ==",
        )

    raw = llm_client.call(
        step="step4_tier1_screen",
        need_id=nid,
        patent_id=None,
        pipeline_tier="tier1",
        model=config.MODEL_TIER1,
        system_prompt=_PUB_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=config.TIER1_MAX_TOKENS,
        temperature=config.TIER1_TEMPERATURE,
    )

    verdicts_raw = raw.get("verdicts", [])
    if not isinstance(verdicts_raw, list):
        verdicts_raw = []

    results: list[dict] = []
    low_confidence_log: list[dict] = []

    for item in verdicts_raw:
        pid = str(item.get("pub_id") or item.get("patent_id", ""))
        impl = bool(item.get("implementability", False))
        deploy_compat = bool(
            item.get("deployment_compatible", True)
        )  # default True: benefit of doubt
        perf_plausible = bool(
            item.get("performance_plausible", True)
        )  # default True: benefit of doubt
        req_rel = bool(item.get("requirement_relevance", False))
        impl_q = (item.get("implementability_quote") or "").strip()
        req_q = (item.get("requirement_relevance_quote") or "").strip()
        tier1_pass = bool(item.get("tier1_pass", False))
        req_matched = item.get("requirement_matched") or ""
        impl_reason = item.get("implementability_reason") or ""
        deploy_reason = item.get("deployment_reason") or ""
        perf_reason = item.get("performance_reason") or ""

        # Hard guardrail: tier1_pass requires Q1 AND Q2A AND Q2B AND Q2C(with both quotes)
        if tier1_pass and (
            not impl
            or not deploy_compat
            or not perf_plausible
            or not req_rel
            or not impl_q
            or not req_q
        ):
            tier1_pass = False

        raw_conf = item.get("confidence", "MEDIUM")
        confidence_score = {"HIGH": 0.9, "MEDIUM": 0.7, "LOW": 0.4}.get(
            str(raw_conf).upper(), 0.7
        )

        if confidence_score < config.TIER1_LOW_CONFIDENCE_THRESHOLD:
            low_confidence_log.append(
                {
                    "need_id": nid,
                    "patent_id": pid,
                    "source_type": "PUBLICATION",
                    "verdict": "YES" if tier1_pass else "NO",
                    "confidence": confidence_score,
                    "implementability": impl,
                    "deployment_compatible": deploy_compat,
                    "performance_plausible": perf_plausible,
                    "requirement_relevance": req_rel,
                }
            )

        if tier1_pass:
            results.append(
                {
                    "patent_id": pid,
                    "source_type": "PUBLICATION",
                    "verdict": "YES",
                    "supporting_quote": impl_q,  # primary quote for downstream compat
                    "implementability_quote": impl_q,
                    "implementability_reason": impl_reason,
                    "deployment_compatible": deploy_compat,
                    "deployment_reason": deploy_reason,
                    "performance_plausible": perf_plausible,
                    "performance_reason": perf_reason,
                    "requirement_relevance_quote": req_q,
                    "requirement_matched": req_matched,
                    "confidence": confidence_score,
                    "elimination_reason": None,
                    "combined_score": score_map.get(pid, 0.0),
                }
            )

    return results, low_confidence_log


def screen_candidates(need: dict, candidates: list[dict]) -> list[dict]:
    """
    Screen candidates for a single need.

    Patents use the existing implementability/target-match prompt (unchanged).
    Publications use the stricter two-question implementability + requirement
    relevance screen, processed in smaller batches.

    Both types are processed in fixed-size batches so JSON output never
    exceeds TIER1_MAX_TOKENS regardless of corpus size.

    Returns only passing verdicts.
    Low-confidence verdicts are written to outputs/tier1_low_confidence.jsonl.

    Each returned item:
        {patent_id, source_type, verdict, supporting_quote, confidence,
         elimination_reason, combined_score}
    Publications additionally carry:
        {implementability_quote, implementability_reason,
         requirement_relevance_quote, requirement_matched}
    """
    if not candidates:
        return []

    score_map = {c["patent_id"]: c.get("combined_score", 0.0) for c in candidates}
    source_map = {c["patent_id"]: c.get("source_type", "PATENT") for c in candidates}

    # Split into patents and publications, each gets a different prompt
    patents = [c for c in candidates if c.get("source_type") != "PUBLICATION"]
    publications = [c for c in candidates if c.get("source_type") == "PUBLICATION"]

    random.shuffle(patents)
    random.shuffle(publications)

    nid = need.get("need_id", "")
    is_software = _is_software_need(need)
    all_results: list[dict] = []
    all_low_conf: list[dict] = []

    if patents:
        pat_batches = [
            patents[i : i + _TIER1_BATCH_SIZE]
            for i in range(0, len(patents), _TIER1_BATCH_SIZE)
        ]
        for b_idx, batch in enumerate(pat_batches):
            if len(pat_batches) > 1:
                print(
                    f"    [{nid}] Tier 1 patent batch {b_idx + 1}/{len(pat_batches)} ({len(batch)} patents)"
                )
            results, low_conf = _screen_batch(
                need, batch, score_map, source_map, is_software, pub_addendum=""
            )
            all_results.extend(results)
            all_low_conf.extend(low_conf)

    # publications get a two-question screen
    if publications:
        pub_batches = [
            publications[i : i + _PUB_TIER1_BATCH_SIZE]
            for i in range(0, len(publications), _PUB_TIER1_BATCH_SIZE)
        ]
        n_pub_batches = len(pub_batches)
        print(
            f"    [{nid}] Tier 1 publications: {len(publications)} pubs → {n_pub_batches} batch(es)"
        )
        for b_idx, batch in enumerate(pub_batches):
            if n_pub_batches > 1:
                print(
                    f"    [{nid}] Tier 1 pub batch {b_idx + 1}/{n_pub_batches} ({len(batch)} pubs)"
                )
            results, low_conf = _screen_pub_batch(need, batch, score_map)
            all_results.extend(results)
            all_low_conf.extend(low_conf)

    if all_low_conf:
        _append_low_confidence_log(all_low_conf)

    all_results.sort(key=lambda x: x["combined_score"], reverse=True)
    return all_results


def _append_low_confidence_log(entries: list[dict]) -> None:
    """Append low-confidence Tier 1 verdicts to outputs/tier1_low_confidence.jsonl."""
    from pathlib import Path

    log_path = Path("outputs/tier1_low_confidence.jsonl")
    log_path.parent.mkdir(exist_ok=True)
    with open(log_path, "a") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


def main() -> None:
    """Run Step 4 on the first need as a smoke test."""
    import os, sqlite3

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import faiss
    import torch

    torch.backends.mps.is_available = lambda: False
    torch.backends.mps.is_built = lambda: False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    # Bootstrap logger for standalone test
    import step9_logger

    step9_logger.init_logger(config.PIPELINE_LOG_JSONL)

    print(f"DRY_RUN={config.DRY_RUN}")
    print("Loading data for Step 3 retrieval...")

    conn = sqlite3.connect(config.DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT patent_id, title, abstract FROM patents WHERE abstract IS NOT NULL AND abstract != ''"
    )
    rows = cursor.fetchall()
    conn.close()

    patent_map = {r[0]: {"title": r[1], "abstract": r[2]} for r in rows}

    def tokenize(t):
        return re.sub(r"[^a-z0-9\s]", " ", t.lower()).split()

    ids = [r[0] for r in rows]
    corpus = [tokenize(f"{r[1] or ''} {r[2] or ''}") for r in rows]
    bm25 = BM25Okapi(corpus)

    index = faiss.read_index(str(config.FAISS_PATH))
    with open(config.IDS_PATH) as f:
        faiss_ids = json.load(f)

    model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")

    with open(config.NEEDS_PATH) as f:
        needs = json.load(f)

    need = needs[0]
    print(f"\nNeed: {need['need_id']} — {need['title']}")

    # Step 3 retrieval
    from step3_hybrid import hybrid_search

    candidates = hybrid_search(need, index, faiss_ids, bm25, ids, model, patent_map)
    print(f"  Step 3 candidates: {len(candidates)}")

    # Step 4 screen
    print("  Running Tier 1 screen...")
    survivors = screen_candidates(need, candidates)
    print(f"  Tier 1 survivors: {len(survivors)}/{len(candidates)}")
    for s in survivors:
        print(
            f"    [{s['patent_id']}] confidence={s['confidence']} score={s['combined_score']:.4f}"
        )
        print(f"      Quote: {s['supporting_quote'][:100]}")

    print("\n--- Step 4 complete ---")


if __name__ == "__main__":
    main()


# Batch API helpers


def build_batch_requests(need: dict, candidates: list[dict]) -> list[dict]:
    """
    Build batch request dicts for all candidate batches for one need.
    Splits into patent batches and pub batches, same sizes as screen_candidates().
    Returns list of batch request dicts.
    custom_id: "{need_id}__t1pat_{i}" and "{need_id}__t1pub_{i}"
    """
    if not candidates:
        return []

    nid = need.get("need_id", "")
    is_software = _is_software_need(need)

    patents = [c for c in candidates if c.get("source_type") != "PUBLICATION"]
    publications = [c for c in candidates if c.get("source_type") == "PUBLICATION"]

    requests: list[dict] = []

    pat_batches = [
        patents[i : i + _TIER1_BATCH_SIZE]
        for i in range(0, len(patents), _TIER1_BATCH_SIZE)
    ]
    for i, batch in enumerate(pat_batches):
        user_prompt = ""
        if is_software:
            user_prompt += SOFTWARE_NEED_ADDENDUM
        exclusion_block = _format_exclusion_block(need)
        user_prompt += USER_PROMPT_TEMPLATE.format(
            need_id=nid,
            need_title=need.get("title", ""),
            plain_description=need.get("plain_description", ""),
            intended_use=need.get("intended_use", ""),
            use_setting=need.get("use_setting", ""),
            candidates_block=_format_candidates_block(batch),
        )
        if exclusion_block:
            user_prompt = user_prompt.replace(
                "== CANDIDATE PATENTS TO SCREEN ==",
                exclusion_block.strip() + "\n\n== CANDIDATE PATENTS TO SCREEN ==",
            )
        requests.append(
            {
                "custom_id": f"{nid}__t1pat_{i}",
                "model": config.MODEL_TIER1,
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                "max_tokens": config.TIER1_MAX_TOKENS,
                "temperature": config.TIER1_TEMPERATURE,
            }
        )

    # publications get a two-question screen
    pub_batches = [
        publications[i : i + _PUB_TIER1_BATCH_SIZE]
        for i in range(0, len(publications), _PUB_TIER1_BATCH_SIZE)
    ]
    for i, batch in enumerate(pub_batches):
        candidates_block = "\n---\n".join(
            f"[{c['patent_id']}]\nTitle: {c.get('title', '')}\nAbstract: {c.get('abstract', '')}\n"
            for c in batch
        )
        pub_exclusion_block = _format_exclusion_block(need)
        user_prompt = _PUB_USER_PROMPT_TEMPLATE.format(
            need_id=nid,
            need_title=need.get("title", ""),
            use_setting=need.get("use_setting", ""),
            deployment_constraints_block=_format_deployment_constraints(need),
            performance_thresholds_block=_format_performance_thresholds(need),
            requirements_block=_format_requirements_block(need),
            candidates_block=candidates_block,
        )
        if pub_exclusion_block:
            user_prompt = user_prompt.replace(
                "== PUBLICATIONS TO SCREEN ==",
                pub_exclusion_block.strip() + "\n\n== PUBLICATIONS TO SCREEN ==",
            )
        requests.append(
            {
                "custom_id": f"{nid}__t1pub_{i}",
                "model": config.MODEL_TIER1,
                "system_prompt": _PUB_SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                "max_tokens": config.TIER1_MAX_TOKENS,
                "temperature": config.TIER1_TEMPERATURE,
            }
        )

    return requests


def parse_tier1_batch_result(
    raw: dict,
    custom_id: str,
    score_map: dict,
    source_map: dict,
    need_id: str,
) -> tuple[list[dict], list[dict]]:
    """
    Parse one tier1 batch result.
    Returns (survivors, low_confidence_entries).
    Replicates parsing logic from _screen_batch() and _screen_pub_batch().
    """
    is_pub_batch = "__t1pub_" in custom_id

    if is_pub_batch:
        # Publication batch parsing
        verdicts_raw = raw.get("verdicts", [])
        if not isinstance(verdicts_raw, list):
            verdicts_raw = []

        results: list[dict] = []
        low_confidence_log: list[dict] = []

        for item in verdicts_raw:
            pid = str(item.get("pub_id") or item.get("patent_id", ""))
            impl = bool(item.get("implementability", False))
            deploy_compat = bool(item.get("deployment_compatible", True))
            perf_plausible = bool(item.get("performance_plausible", True))
            req_rel = bool(item.get("requirement_relevance", False))
            impl_q = (item.get("implementability_quote") or "").strip()
            req_q = (item.get("requirement_relevance_quote") or "").strip()
            tier1_pass = bool(item.get("tier1_pass", False))
            req_matched = item.get("requirement_matched") or ""
            impl_reason = item.get("implementability_reason") or ""
            deploy_reason = item.get("deployment_reason") or ""
            perf_reason = item.get("performance_reason") or ""

            if tier1_pass and (
                not impl
                or not deploy_compat
                or not perf_plausible
                or not req_rel
                or not impl_q
                or not req_q
            ):
                tier1_pass = False

            raw_conf = item.get("confidence", "MEDIUM")
            confidence_score = {"HIGH": 0.9, "MEDIUM": 0.7, "LOW": 0.4}.get(
                str(raw_conf).upper(), 0.7
            )

            if confidence_score < config.TIER1_LOW_CONFIDENCE_THRESHOLD:
                low_confidence_log.append(
                    {
                        "need_id": need_id,
                        "patent_id": pid,
                        "source_type": "PUBLICATION",
                        "verdict": "YES" if tier1_pass else "NO",
                        "confidence": confidence_score,
                        "implementability": impl,
                        "deployment_compatible": deploy_compat,
                        "performance_plausible": perf_plausible,
                        "requirement_relevance": req_rel,
                    }
                )

            if tier1_pass:
                results.append(
                    {
                        "patent_id": pid,
                        "source_type": "PUBLICATION",
                        "verdict": "YES",
                        "supporting_quote": impl_q,
                        "implementability_quote": impl_q,
                        "implementability_reason": impl_reason,
                        "deployment_compatible": deploy_compat,
                        "deployment_reason": deploy_reason,
                        "performance_plausible": perf_plausible,
                        "performance_reason": perf_reason,
                        "requirement_relevance_quote": req_q,
                        "requirement_matched": req_matched,
                        "confidence": confidence_score,
                        "elimination_reason": None,
                        "combined_score": score_map.get(pid, 0.0),
                    }
                )

        return results, low_confidence_log

    else:
        # Patent batch parsing
        verdicts_raw = raw.get("verdicts", [])
        if not isinstance(verdicts_raw, list):
            verdicts_raw = [raw] if "verdict" in raw else []

        results = []
        low_confidence_log = []

        for item in verdicts_raw:
            pid = str(item.get("patent_id", ""))
            verdict = str(item.get("verdict", "NO")).upper()
            quote = item.get("supporting_quote") or ""
            elimination_reason = item.get("elimination_reason") or ""

            raw_conf = item.get("confidence", 0.8)
            if isinstance(raw_conf, (int, float)):
                confidence_score = float(max(0.0, min(1.0, raw_conf)))
            else:
                confidence_score = {"HIGH": 0.9, "MEDIUM": 0.7, "LOW": 0.4}.get(
                    str(raw_conf).upper(), 0.7
                )

            if verdict == "YES" and not quote.strip():
                verdict = "NO"
                elimination_reason = "auto-converted: no supporting quote"

            if confidence_score < config.TIER1_LOW_CONFIDENCE_THRESHOLD:
                low_confidence_log.append(
                    {
                        "need_id": need_id,
                        "patent_id": pid,
                        "verdict": verdict,
                        "confidence": confidence_score,
                        "elimination_reason": elimination_reason,
                        "supporting_quote": quote,
                    }
                )

            if verdict == "YES":
                results.append(
                    {
                        "patent_id": pid,
                        "source_type": source_map.get(pid, "PATENT"),
                        "verdict": verdict,
                        "supporting_quote": quote,
                        "confidence": confidence_score,
                        "elimination_reason": None,
                        "combined_score": score_map.get(pid, 0.0),
                    }
                )

        return results, low_confidence_log
