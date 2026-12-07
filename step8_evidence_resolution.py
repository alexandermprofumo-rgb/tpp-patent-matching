"""Searches the web for published evidence on the open questions in a Step 8 result and
sorts the questions for the expert.

It adds literature_evidence_v2 (findings, each pointing at the questions it resolves)
and expert_review_questions_structured (the triaged questions), and leaves
expert_review_questions unchanged. If the API fails it returns a minimal result that
sends every question to the expert.
"""

from __future__ import annotations
import json
import re
from typing import Any

import config

_RESEARCH_MODEL = config.MODEL_TIER2  # claude-sonnet-4-6
_MAX_WEB_USES = 8
_RESEARCH_MAX_TOKENS = 6000
_TRIAGE_MAX_TOKENS = 4096


# Public API


def enrich_step8_result(need: dict, patent_map: dict, s8: dict) -> dict:
    """Returns a copy of s8 with literature_evidence_v2 and
    expert_review_questions_structured added, leaving the original unchanged.

    For VIABLE and PARTIALLY_VIABLE patents the prior-attempt screen runs first. If it
    returns FOUND_FAILED, the result is marked suppressed and returned before the
    costlier web search and triage.
    """
    enriched = dict(s8)
    patent_id = s8.get("patent_id", "")
    need_id = need.get("need_id", "")
    viability = s8.get("overall_viability", "")

    # Phase 3 (pre-screen): run before web search so FOUND_FAILED aborts early
    if viability in ("VIABLE", "PARTIALLY_VIABLE"):
        print(f"  [ev_res/{patent_id}] Running prior attempt screen (pre-screen)...")
        prior = _prior_attempt_screen(need, s8)
        enriched["prior_attempt_screen"] = prior
        status = prior.get("status", "")
        print(f"  [ev_res/{patent_id}] Prior attempt status: {status}")
        if status == "FOUND_FAILED":
            print(
                f"  [ev_res/{patent_id}] SUPPRESSED — analogous attempt found and failed."
            )
            enriched["suppressed"] = True
            enriched["suppressed_reason"] = prior.get(
                "summary", "Prior attempt found and failed."
            )
            enriched["literature_evidence_v2"] = []
            enriched["expert_review_questions_structured"] = []
            return enriched
    else:
        enriched["prior_attempt_screen"] = {
            "status": "NOT_SCREENED",
            "summary": "",
            "examples": [],
        }

    targets = _extract_research_targets(s8)
    if not targets:
        print(f"  [ev_res/{patent_id}] No research targets — using minimal fallback.")
        enriched["literature_evidence_v2"] = []
        enriched["expert_review_questions_structured"] = _minimal_structured(
            s8.get("expert_review_questions", []),
            s8.get("holistic_viability_concerns", []),
        )
        return enriched

    # Phase 1: gather evidence via web search
    evidence = _run_web_research(targets, patent_id, need_id)
    enriched["literature_evidence_v2"] = evidence
    n_ev = len(evidence)
    print(
        f"  [ev_res/{patent_id}] {n_ev} evidence item{'s' if n_ev != 1 else ''} retrieved."
    )

    # Phase 2: triage questions against gathered evidence
    structured = _triage_questions(
        s8.get("expert_review_questions", []),
        evidence,
        s8,
        need,
    )
    enriched["expert_review_questions_structured"] = structured

    n_res = sum(1 for q in structured if q.get("status") == "RESOLVED")
    n_narr = sum(1 for q in structured if q.get("status") == "NARROWED")
    n_exp = sum(1 for q in structured if q.get("status") == "EXPERT_ONLY")
    print(
        f"  [ev_res/{patent_id}] {len(structured)} questions: "
        f"{n_res} resolved, {n_narr} narrowed, {n_exp} expert-only."
    )

    return enriched


# Target extraction


def _extract_research_targets(s8: dict) -> list[dict]:
    """Extract specific empirical claims to research from a Step 8 result."""
    targets: list[dict] = []

    # SIGNIFICANT/BLOCKING holistic concerns, empirical unknowns about incumbents
    for c in s8.get("holistic_viability_concerns", []):
        if c.get("severity") in ("SIGNIFICANT", "BLOCKING"):
            targets.append(
                {
                    "type": "holistic_concern",
                    "label": c.get("concern_type", "CONCERN"),
                    "query": c.get("description", "")[:400],
                    "resolves": f"holistic_{c.get('concern_type', '').lower()}",
                }
            )

    # HIGH/MEDIUM modification feasibility assumptions
    for mod in s8.get("core_technology_modifications", []):
        if mod.get("feasibility") in ("HIGH", "MEDIUM") and mod.get(
            "feasibility_assumptions"
        ):
            targets.append(
                {
                    "type": "feasibility_assumption",
                    "label": mod.get("barrier", "")[:80],
                    "query": mod.get("feasibility_assumptions", "")[:400],
                    "resolves": f"assumption_{mod.get('barrier', '')[:50]}",
                }
            )

    return targets[:8]


# Web research


def _build_research_prompt(targets: list[dict]) -> str:
    lines = [
        "Research the following specific technical claims for a humanitarian diagnostics project.",
        "For each target, find the best available evidence and report with a real, verifiable citation.",
        "Priority sources: manufacturer product specs, WHO documents, peer-reviewed papers.",
        "",
        "RESEARCH TARGETS:",
    ]
    for i, t in enumerate(targets, 1):
        lines.append(f"{i}. [{t['label']}]")
        lines.append(f"   {t['query']}")
        lines.append("")

    lines += [
        "Return a JSON array. Each item has these keys:",
        '  "claim"          — specific claim being verified',
        '  "source_name"    — name of source (e.g. "IDEXX Colilert Product Sheet", "PMID:12345678")',
        '  "url_or_citation" — real URL or PMID:XXXXXXXX — do NOT fabricate URLs',
        '  "key_finding"    — specific data point found, quoted directly where possible',
        '  "resolves"       — which target label this evidence bears on',
        '  "confidence"     — HIGH | MEDIUM | LOW',
        "",
        "STRICT RULES:",
        "- Only include items where you found a genuine, specific source.",
        "- Never fabricate a URL or DOI. If uncertain, use Source: [publisher year] format.",
        "- Quote specific numbers (times, temperatures, concentrations) directly.",
        "- If no real source is found for a claim, omit it entirely.",
        "- Return ONLY the JSON array. No text before or after.",
    ]
    return "\n".join(lines)


def _run_web_research(targets: list[dict], patent_id: str, need_id: str) -> list[dict]:
    """Call Sonnet + web_search to gather cited evidence. Returns [] on failure."""
    system = (
        "You are a technical research analyst for a humanitarian diagnostics project. "
        "Find real, verifiable evidence for specific technical claims. "
        "Never fabricate citations or URLs — omit any item you cannot source. "
        "Return ONLY valid JSON. No text outside the array."
    )
    prompt = _build_research_prompt(targets)
    raw = _call_with_web_search(system, prompt)
    if not raw:
        return []

    parsed = _extract_json_from_text(raw)
    if not isinstance(parsed, list):
        return []

    valid = [
        item
        for item in parsed
        if isinstance(item, dict) and item.get("claim") and item.get("source_name")
    ]
    return valid


# Question triage


def _build_triage_prompt(
    questions: list[str],
    evidence: list[dict],
    s8: dict,
    need: dict,
) -> str:
    patent_id = s8.get("patent_id", "")
    need_id = need.get("need_id", "")
    viability = s8.get("overall_viability", "")

    ev_block = (
        "NONE RETRIEVED"
        if not evidence
        else "\n".join(
            f"{i + 1}. [{item.get('source_name', '')}] {item.get('url_or_citation', '')}\n"
            f"   Claim: {item.get('claim', '')}\n"
            f"   Finding: {item.get('key_finding', '')}\n"
            f"   Resolves: {item.get('resolves', '')}"
            for i, item in enumerate(evidence)
        )
    )

    q_block = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))

    sig_concerns = [
        c
        for c in s8.get("holistic_viability_concerns", [])
        if c.get("severity") in ("SIGNIFICANT", "BLOCKING")
    ]
    concerns_block = (
        "NONE"
        if not sig_concerns
        else "\n".join(
            f"- [{c.get('concern_type', '')}] severity={c.get('severity', '')}: "
            f"{c.get('description', '')[:300]}"
            for c in sig_concerns
        )
    )

    schema = (
        "[\n  {\n"
        '    "original_question": "verbatim original question text, or null if triage-generated",\n'
        '    "question": "self-contained final question for the expert (see rules below)",\n'
        '    "status": "RESOLVED|NARROWED|EXPERT_ONLY",\n'
        '    "question_type": "technical|market|policy|ip|falsification|calibration",\n'
        '    "searched_baseline": "PIPELINE-INTERNAL: what evidence found, not shown to expert",\n'
        '    "residual_ask": "what only an expert can answer, or null if RESOLVED",\n'
        '    "evidence_quote": "PIPELINE-INTERNAL: verbatim source quote, not shown to expert",\n'
        '    "source_citations": ["url_or_citation"],\n'
        '    "target_expertise": "type of expert who can answer this",\n'
        '    "useful_answer_shape": "what kind of response is most useful",\n'
        '    "resolved_answer": "the answer if RESOLVED, else null"\n'
        "  }\n]"
    )

    lines = [
        f"Patent: {patent_id}  |  Need: {need_id}  |  Overall viability: {viability}",
        "",
        "== GATHERED EVIDENCE ==",
        ev_block,
        "",
        "== CURRENT QUESTIONS ==",
        q_block,
        "",
        "== CLASSIFICATION TASK ==",
        "Classify each original question. You may also add triage-generated questions",
        "when evidence reveals a genuine gap — see rules below.",
        "",
        "Status rules:",
        "  RESOLVED   — gathered evidence directly answers it (confirms OR denies).",
        "               Include resolved_answer. Do not forward to the expert.",
        "               If the question can be answered by a literature search, mark RESOLVED.",
        "  NARROWED   — evidence establishes the published baseline; only expert field experience",
        "               fills what remains. Set searched_baseline to what literature found.",
        "  EXPERT_ONLY — only direct field experience or unpublished knowledge resolves it.",
        "",
        "ADDING TRIAGE-GENERATED QUESTIONS (original_question: null):",
        "  You MAY add a question ONLY when ALL of the following are true:",
        "    (a) The evidence revealed a specific technical uncertainty not addressed by any",
        "        original question above.",
        "    (b) It significantly affects the feasibility of this modification pathway.",
        "    (c) It requires field expertise or unpublished knowledge to resolve — not",
        "        a literature search.",
        "  Set question_type to 'technical' for these additions.",
        "  NEVER add questions of question_type 'market', 'policy', or 'ip' — those are",
        "  pipeline research tasks, not questions for the domain expert.",
        "",
        "QUESTION FIELD RULES (for all NARROWED and EXPERT_ONLY questions):",
        "  Write a self-contained question the expert reads in isolation (no separate context).",
        "  (a) Open with one sentence framing what is already known from published sources.",
        "  (b) Ask specifically for the expert's field observations, direct measurements, or",
        "      unpublished experience — not for awareness of published work.",
        "  (c) Do NOT phrase as 'Are you aware of...' — that is a literature question.",
        "  (d) Do NOT embed raw evidence paragraphs or source quotes in the question text.",
        "  searched_baseline and evidence_quote are pipeline-internal; the expert sees",
        "  ONLY the 'question' field.",
        "",
        "Always classify 'most likely to fail' / falsification questions as EXPERT_ONLY.",
        "Always classify '1-5 rating' / calibration questions as EXPERT_ONLY.",
        "For falsification and calibration questions: the expert will have just read all",
        "preceding questions and the document header — they know the pathway. Set the",
        "opening clause to ≤10 words (e.g. 'For this MUG-based field detection pathway:').",
        "Go directly to the direct question. Do not re-summarise the full pathway.",
        "",
        "Return the JSON array schema below. Preserve order: original questions first",
        "(classified), then any triage-generated technical questions, then falsification,",
        "then calibration last.",
        "",
        "Schema:",
        schema,
        "",
        "Return ONLY the JSON array. No text before or after.",
    ]
    return "\n".join(lines)


def _triage_questions(
    questions: list[str],
    evidence: list[dict],
    s8: dict,
    need: dict,
) -> list[dict]:
    if not questions and not s8.get("holistic_viability_concerns"):
        return []

    system = (
        "You are classifying expert review questions for a patent modification document. "
        "Goal: ensure experts are asked ONLY what their field experience uniquely provides. "
        "Do not ask what literature search or basic engineering resolves. "
        "Return ONLY valid JSON. No text outside the array."
    )
    prompt = _build_triage_prompt(questions, evidence, s8, need)
    raw = _call_sonnet(system, prompt)

    parsed = _extract_json_from_text(raw) if raw else None
    if isinstance(parsed, list) and parsed:
        return parsed

    print("  [ev_res] Triage parse failed — using minimal fallback.")
    return _minimal_structured(questions, s8.get("holistic_viability_concerns", []))


# Prior attempt screen


def _build_prior_attempt_prompt(need: dict, s8: dict) -> str:
    need_title = need.get("title", "")
    need_context = need.get("context", "") or need.get("description", "")
    patent_id = s8.get("patent_id", "")
    viability = s8.get("overall_viability", "")

    mods = s8.get("core_technology_modifications") or s8.get("modifications") or []
    approach_lines = []
    for m in mods[:4]:
        barrier = m.get("barrier", "")
        tech = (m.get("technical_description", "") or "")[:150]
        if barrier:
            approach_lines.append(f"- {barrier}: {tech}")
    approach_block = (
        "\n".join(approach_lines) if approach_lines else "(no modifications listed)"
    )

    schema = (
        "{\n"
        '  "status": "FOUND_WORKING | FOUND_FAILED | FOUND_IN_PROGRESS | NOT_FOUND",\n'
        '  "summary": "1-2 sentences summarising prior development landscape",\n'
        '  "examples": [\n'
        "    {\n"
        '      "name": "product or project name",\n'
        '      "by": "organisation or researchers",\n'
        '      "outcome": "succeeded | failed | ongoing | abandoned",\n'
        '      "key_finding": "most important result or failure mode",\n'
        '      "url_or_citation": "source URL or citation"\n'
        "    }\n"
        "  ],\n"
        '  "implication": "1 sentence: what this means for this pipeline\'s proposed approach"\n'
        "}"
    )

    lines = [
        f"Need: {need_title}",
        f"Context: {need_context[:300]}" if need_context else "",
        f"Patent: {patent_id}  |  Pipeline viability: {viability}",
        "",
        "WHAT THE PIPELINE PROPOSES TO BUILD:",
        approach_block,
        "",
        "TASK: Search for prior attempts to develop a product or system addressing this same need",
        "using a similar technical approach. Focus on:",
        "  1. Existing commercial products that already (fully or partially) address this need",
        "  2. Development programs, prototypes, or field trials that were attempted",
        "  3. Published research that progressed toward a product but did not succeed",
        "  4. WHO/UNICEF/NGO initiatives targeting this specific gap",
        "",
        "For each finding, identify:",
        "  - What was built or attempted, and by whom",
        "  - Outcome: did it work, fail, get abandoned, or is it ongoing?",
        "  - If failed: what specific technical or commercial barrier caused failure?",
        "  - How similar is it to what this pipeline proposes?",
        "",
        "Status rules:",
        "  FOUND_WORKING     — a product exists that addresses this need (may still leave gaps)",
        "  FOUND_FAILED      — prior attempts were made and failed; report why",
        "  FOUND_IN_PROGRESS — active development found (academic, NGO, or commercial)",
        "  NOT_FOUND         — no meaningful prior development landscape found",
        "",
        "Return ONLY this JSON object. No text before or after.",
        "",
        "Schema:",
        schema,
    ]
    return "\n".join(l for l in lines if l is not None)


def _prior_attempt_screen(need: dict, s8: dict) -> dict:
    """Search for prior attempts to build what this pipeline proposes. Returns screen dict."""
    system = (
        "You are a researcher investigating the prior development landscape for a humanitarian "
        "diagnostic device. Search for concrete evidence of prior attempts — products, prototypes, "
        "field trials, published development programs, and known failures. "
        "Report failures and successes with equal care — a known failure mode is as valuable as "
        "a success. Never fabricate examples. Return ONLY valid JSON."
    )
    prompt = _build_prior_attempt_prompt(need, s8)
    raw = _call_with_web_search(system, prompt)

    if not raw:
        return {
            "status": "NOT_FOUND",
            "summary": "Prior attempt search failed.",
            "examples": [],
            "implication": "",
        }

    parsed = _extract_json_from_text(raw)
    if isinstance(parsed, dict) and parsed.get("status"):
        return parsed

    return {
        "status": "NOT_FOUND",
        "summary": "Could not parse prior attempt results.",
        "examples": [],
        "implication": "",
    }


# Fallback


def _minimal_structured(questions: list[str], concerns: list[dict]) -> list[dict]:
    """Minimal structure when triage cannot run (no API, parse failure, etc.)."""
    result = []
    for q in questions:
        q_lower = q.lower()
        if "falsif" in q_lower or "most likely to fail" in q_lower:
            qtype, status = "falsification", "EXPERT_ONLY"
        elif "1-5" in q or "scale of 1" in q or "rate the overall" in q_lower:
            qtype, status = "calibration", "EXPERT_ONLY"
        else:
            qtype, status = "technical", "EXPERT_ONLY"
        result.append(
            {
                "original_question": q,
                "question": q,
                "status": status,
                "question_type": qtype,
                "searched_baseline": None,
                "residual_ask": q,
                "evidence_quote": None,
                "source_citations": [],
                "target_expertise": "Domain expert with field experience",
                "useful_answer_shape": "Specific empirical data or direct field observations",
                "resolved_answer": None,
            }
        )
    return result


# API helpers


def _call_with_web_search(system: str, user_prompt: str) -> str:
    """Call Sonnet with web_search_20250305. Falls back to knowledge-based on error."""
    try:
        import anthropic as _ant

        client = _ant.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=_RESEARCH_MODEL,
            max_tokens=_RESEARCH_MAX_TOKENS,
            system=system,
            tools=[
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": _MAX_WEB_USES,
                }
            ],
            messages=[{"role": "user", "content": user_prompt}],
        )
        return _extract_text(response.content)
    except Exception as exc:
        print(
            f"  [ev_res] Web search unavailable ({type(exc).__name__}), "
            "falling back to knowledge-based research."
        )
        return _call_knowledge_based(system, user_prompt)


def _call_knowledge_based(system: str, user_prompt: str) -> str:
    """Calls Sonnet without tools, so citations come from the model's training
    knowledge.
    """
    try:
        import anthropic as _ant

        client = _ant.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=_RESEARCH_MODEL,
            max_tokens=_RESEARCH_MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return _extract_text(response.content)
    except Exception as exc:
        print(f"  [ev_res] Knowledge-based call failed: {exc}")
        return ""


def _call_sonnet(system: str, user_prompt: str) -> str:
    """Sonnet call (no tools) for triage and classification."""
    try:
        import anthropic as _ant

        client = _ant.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=_RESEARCH_MODEL,
            max_tokens=_TRIAGE_MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return _extract_text(response.content)
    except Exception as exc:
        print(f"  [ev_res] Triage call failed: {exc}")
        return ""


def _extract_text(content_blocks: Any) -> str:
    parts = []
    for block in content_blocks or []:
        if hasattr(block, "text") and block.text:
            parts.append(block.text)
    return "\n".join(parts)


def _extract_json_from_text(text: str) -> Any:
    """Extract first JSON array or object from text (handles markdown code fences)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?\s*", "", text)
    # Try object first, prevents nested arrays inside objects from being grabbed
    for pattern in (r"\{[\s\S]*\}", r"\[[\s\S]*\]"):
        m = re.search(pattern, text)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None
