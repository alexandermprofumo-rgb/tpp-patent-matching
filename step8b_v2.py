"""Renders the expert review document from a Step 8 result in plain Python, with no
model call.

It replaces the Opus call in step8b_expert_review.py. Part 1 reads on its own in about
ten minutes and presents the verdict as a hypothesis to test. Questions the literature
has narrowed show what is known before the remaining question, resolved ones appear as
answered, and gaps are stated plainly. Part 2 is reference material with the
modifications set apart. Display rules live here rather than in prompts.
"""

from __future__ import annotations
import re
from pathlib import Path

import config

_V2_DIR = config.OUTPUTS_DIR / "expert_review_v2"
_V2_DIR.mkdir(exist_ok=True)


# Public API


def render_v2(need: dict, patent_map: dict, s8: dict) -> str:
    """
    Render v2 expert review document from a Step 8 result.

    Uses expert_review_questions_structured[] if present (from enrich_step8_result).
    Falls back to the original expert_review_questions[] flat array otherwise.
    Returns markdown string. No LLM calls.
    """
    patent_id = s8.get("patent_id", "")
    patent_info = patent_map.get(patent_id, {})

    structured_qs = s8.get("expert_review_questions_structured") or _minimal_structured(
        s8.get("expert_review_questions", [])
    )

    mods = s8.get("core_technology_modifications") or s8.get("modifications") or []
    ranked_mods = _rank_modifications(mods)

    parts = [
        _render_header(need, patent_info, s8),
        "# Part 1 — The Ask",
        "",
        _render_summary(s8),
        _render_verdict(s8),
        _render_prior_attempts(s8),
        _render_roadmap(ranked_mods),
        _render_resolved_findings(structured_qs),
        _render_questions(structured_qs),
        _render_gaps(s8),
        "\n---\n",
        "# Part 2 — Technical Reference",
        "",
        _render_patent_abstract(patent_info, patent_id, need),
        _render_modifications_detail(ranked_mods),
        _render_adaptations(s8.get("adaptations", [])),
        _render_completeness_table(s8.get("completeness_check", [])),
        _render_concerns(s8),
        _render_evidence_section(s8),
        _render_appendix(s8),
    ]
    return "\n\n".join(p for p in parts if p and p.strip())


def save_expert_review_v2(need_id: str, patent_id: str, markdown: str) -> Path:
    """Save v2 expert review markdown. Returns the saved path."""
    safe_pid = re.sub(r"[^\w-]", "_", patent_id)
    safe_nid = re.sub(r"[^\w-]", "_", need_id)
    out_path = _V2_DIR / f"{safe_nid}_{safe_pid}_expert_review_v2.md"
    out_path.write_text(markdown, encoding="utf-8")
    return out_path


# Part 1 sections


def _render_header(need: dict, patent_info: dict, s8: dict) -> str:
    patent_id = s8.get("patent_id", "")
    need_id = need.get("need_id", "")
    viability = s8.get("overall_viability", "UNKNOWN")
    grant_date = patent_info.get("grant_date", "")
    title = _clean_title(patent_info.get("title", ""))

    viability_label = {
        "VIABLE": "Viable",
        "PARTIALLY_VIABLE": "Partially viable",
        "NOT_VIABLE": "Not viable",
    }.get(viability, viability)

    lines = [
        "# Expert Review Document",
        "",
        f"**Patent**: {patent_id} — {title}" if title else f"**Patent**: {patent_id}",
    ]
    if grant_date:
        lines.append(f"**Grant date**: {grant_date}")
    lines += [
        f"**WHO Need**: {need_id} — {need.get('title', '')}",
        f"**Pipeline assessment**: {viability_label}",
        "",
    ]
    return "\n".join(lines)


def _render_summary(s8: dict) -> str:
    summary = s8.get("viability_summary", "")
    if not summary:
        return ""
    return f"## Summary\n\n{summary}"


def _render_verdict(s8: dict) -> str:
    viability = s8.get("overall_viability", "")
    gap_type = s8.get("gap_type", "")
    gap_rationale = s8.get("gap_type_rationale", "")

    viability_label = {
        "VIABLE": "**Viable**",
        "PARTIALLY_VIABLE": "**Partially viable**",
        "NOT_VIABLE": "**Not viable**",
    }.get(viability, f"**{viability}**")

    # Short parenthetical label; full explanation comes from gap_rationale if present.
    gap_short = {
        "GENUINE_ABSENCE": "genuine absence",
        "AFFORDABILITY_GAP": "affordability gap",
        "QUALIFICATION_GAP": "qualification gap",
        "CONTEXT_GAP": "context gap",
        "COMBINATION_GAP": "combination gap",
        "PARTIALLY_MET": "partial match",
        "FULLY_MET": "fully met",
    }.get(gap_type, gap_type.lower().replace("_", " "))

    gap_label = {
        "GENUINE_ABSENCE": "a genuine absence — no commercial product addresses this need technically",
        "AFFORDABILITY_GAP": "an affordability gap — products exist but are inaccessible due to cost",
        "QUALIFICATION_GAP": "a qualification gap — products exist but lack WHO prequalification for LMIC procurement",
        "CONTEXT_GAP": "a context gap — products exist for high-resource settings but not for this deployment context",
        "COMBINATION_GAP": "a combination gap — component technologies exist but not the required combination",
        "PARTIALLY_MET": "a partial match — no existing product simultaneously meets all requirements",
        "FULLY_MET": "fully met — existing products address all requirements",
    }.get(gap_type, gap_type.lower().replace("_", " "))

    lines = ["## Assessment", ""]
    if gap_rationale:
        # Rationale is specific (names products/data); use it as the explanation.
        # Parenthetical label avoids repeating the same claim in generic form.
        lines.append(
            f"Our analysis rates this pathway {viability_label} ({gap_short}). {gap_rationale}"
        )
    else:
        lines.append(
            f"Our analysis rates this pathway {viability_label}. The gap type is {gap_label}."
        )

    # Surface non-technical concerns as integrated prose, referencing the questions
    sig = [
        c
        for c in s8.get("holistic_viability_concerns", [])
        if c.get("severity") in ("BLOCKING", "SIGNIFICANT")
    ]
    if sig:
        ctype_names = [
            c.get("concern_type", "").replace("_", " ").title().replace("Ip ", "IP ")
            for c in sig
        ]
        if len(ctype_names) == 1:
            clist = ctype_names[0]
        elif len(ctype_names) == 2:
            clist = f"{ctype_names[0]} and {ctype_names[1]}"
        else:
            clist = ", ".join(ctype_names[:-1]) + f", and {ctype_names[-1]}"

        count_word = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}.get(
            len(sig), str(len(sig))
        )
        plural = len(sig) > 1
        lines += [
            "",
            f"{count_word} significant non-technical concern{'s were' if plural else ' was'} "
            f"also identified — {clist}. "
            f"{'These do' if plural else 'This does'} not change the technical "
            f"feasibility assessment but must be addressed before development. "
            f"See the Holistic Viability Concerns section in Part 2.",
        ]

    lines += [
        "",
        "This is a tentative assessment. We are asking you to confirm or overturn it.",
    ]
    return "\n".join(lines)


def _render_prior_attempts(s8: dict) -> str:
    screen = s8.get("prior_attempt_screen", {})
    if not screen or screen.get("status") in ("NOT_SCREENED", None):
        return ""

    status = screen.get("status", "NOT_FOUND")
    summary = screen.get("summary", "")
    examples = screen.get("examples") or []
    implication = screen.get("implication", "")

    status_label = {
        "FOUND_WORKING": "Existing product found",
        "FOUND_FAILED": "Prior attempts found — did not succeed",
        "FOUND_IN_PROGRESS": "Active development found",
        "NOT_FOUND": "No prior attempts found",
    }.get(status, status.replace("_", " ").lower())

    lines = ["## Prior Development Landscape", "", f"**{status_label}.** {summary}"]

    if examples:
        lines.append("")
        for ex in examples[:4]:
            name = ex.get("name", "")
            outcome = ex.get("outcome", "")
            finding = ex.get("key_finding", "")
            url = ex.get("url_or_citation", "")
            by = ex.get("by", "")
            by_str = f" ({by})" if by else ""
            if url and url.startswith("http"):
                cite = f" — [{url}]({url})"
            elif url:
                cite = f" — {url}"
            else:
                cite = ""
            lines.append(f"- **{name}**{by_str}{cite} [{outcome}]: {finding}")

    if implication:
        lines += ["", f"*{implication}*"]

    return "\n".join(lines)


def _render_roadmap(ranked_mods: list[dict]) -> str:
    if not ranked_mods:
        return ""
    lines = ["## Modification Roadmap", ""]
    for i, mod in enumerate(ranked_mods, 1):
        barrier = mod.get("barrier", "")
        tech = mod.get("technical_description", "")
        label = _barrier_label(barrier)
        desc = _tech_oneliner(tech)
        if desc and desc != label:
            lines.append(f"{i}. **{label}** — {desc}")
        else:
            lines.append(f"{i}. **{label}**")
    return "\n".join(lines)


def _render_resolved_findings(structured_qs: list[dict]) -> str:
    resolved = [q for q in structured_qs if q.get("status") == "RESOLVED"]
    if not resolved:
        return ""
    lines = [
        "## What the Literature Search Resolved",
        "",
        "The following questions were answered through literature review and are not forwarded to you:",
        "",
    ]
    for q in resolved:
        answer = q.get("resolved_answer") or q.get("searched_baseline") or ""
        sources = q.get("source_citations", [])
        claim = q.get("original_question") or q.get("question") or ""
        cite = f" ({_format_citations_inline(sources)})" if sources else ""
        lines.append(f"- {claim}: {answer}{cite}")
    return "\n".join(lines)


_PIPELINE_CONCERN_TYPES = {"market", "policy", "ip", "promoted"}


def _render_questions(structured_qs: list[dict]) -> str:
    # only expert-knowledge question types are forwarded; market, policy, IP and promoted
    # questions are the pipeline's own research tasks
    active = [
        q
        for q in structured_qs
        if q.get("status") != "RESOLVED"
        and q.get("question_type", "technical") not in _PIPELINE_CONCERN_TYPES
    ]
    if not active:
        return (
            "## Questions\n\n*All questions were resolved through literature search.*"
        )

    ordered = sorted(active, key=_question_sort_key)
    lines = ["## Questions", ""]

    for i, q in enumerate(ordered, 1):
        qtext = (
            q.get("question")
            or q.get("residual_ask")
            or q.get("original_question")
            or ""
        )

        lines.append(f"**{i}.**")
        lines.append("")
        lines.append(qtext)
        lines.append("")

    return "\n".join(lines)


def _render_gaps(s8: dict) -> str:
    gaps = s8.get("unaddressed_gaps") or s8.get("unaddressable_gaps") or []
    if not gaps:
        return ""
    lines = ["## Where This Falls Short", ""]
    for i, gap in enumerate(gaps, 1):
        req = _clean_gap_title(gap.get("requirement") or gap.get("gap") or f"Gap {i}")
        reason = gap.get("reason") or ""
        lines.append(f"{i}. **{req}** — {reason}")
    return "\n".join(lines)


# Part 2 sections


def _render_modifications_detail(ranked_mods: list[dict]) -> str:
    if not ranked_mods:
        return ""
    sections = ["## Modification Pathways"]
    for mod in ranked_mods:
        scope = mod.get("modification_scope", "")
        feas = mod.get("feasibility", "")
        barrier = mod.get("barrier", "")

        block = [
            "",
            f"### {_barrier_label(barrier)}",
            "",
        ]
        for field, label in [
            ("starting_component", "Starting point in patent"),
            ("technical_description", "What is proposed"),
            ("analogous_technology", "Analogous technology"),
            ("feasibility_justification", "Feasibility basis"),
            ("feasibility_assumptions", "Assumptions this rating depends on"),
            ("remaining_gaps", "Remaining gaps after this modification"),
        ]:
            val = mod.get(field, "")
            if val:
                val = (
                    _clean_starting_component(val)
                    if field == "starting_component"
                    else val
                )
                block.append(f"**{label}:** {val}")
                block.append("")

        block.append("---")
        sections.append("\n".join(block))

    return "\n".join(sections)


def _render_adaptations(adaptations: list[dict]) -> str:
    if not adaptations:
        return ""
    by_type: dict[str, list[dict]] = {}
    for a in adaptations:
        t = a.get("adaptation_type", "other")
        by_type.setdefault(t, []).append(a)

    lines = ["## Adaptations Required", ""]
    for atype, items in by_type.items():
        lines.append(f"**{atype.replace('_', ' ').capitalize()}**")
        lines.append("")
        for a in items:
            desc = a.get("description", "")
            addresses = a.get("addresses", "")
            lines.append(desc)
            if addresses:
                lines.append(f"*Addresses: {addresses}*")
            lines.append("")

    return "\n".join(lines)


def _render_completeness_table(completeness_check: list[dict]) -> str:
    if not completeness_check:
        return ""

    not_met = [c for c in completeness_check if c.get("status") == "NOT_MET"]
    partial = [c for c in completeness_check if c.get("status") == "PARTIALLY_MET"]
    met = [c for c in completeness_check if c.get("status") == "MET"]
    n_total = len(completeness_check)

    lines = ["## Completeness Assessment", ""]

    if not_met or partial:
        lines += [
            "| Requirement | TPP minimum | Status | Analysis |",
            "|---|---|---|---|",
        ]
        for c in not_met:
            req = c.get("requirement", "")
            req_txt = c.get("requirement_text", "")
            ha = (
                c.get("how_addressed")
                or "Cannot be addressed through modification of this patent"
            )
            lines.append(f"| **{req}** | {req_txt} | Not met | {ha} |")
        for c in partial:
            req = c.get("requirement", "")
            req_txt = c.get("requirement_text", "")
            ha = c.get("how_addressed", "")
            lines.append(f"| {req} | {req_txt} | Partial | {ha} |")
        lines.append("")

    if met:
        lines.append(
            f"**{len(met)} of {n_total} requirements fully met:** "
            + ", ".join(c.get("requirement", "") for c in met)
        )

    return "\n".join(lines)


def _render_concerns(s8: dict) -> str:
    """Renders only SIGNIFICANT and BLOCKING concerns. Minor concerns go to the Appendix."""
    concerns = s8.get("holistic_viability_concerns", [])
    phase4b = s8.get("_phase4b_screen", {})
    evidence = s8.get("literature_evidence_v2", []) or s8.get("literature_evidence", [])

    sig_concerns = [
        c for c in concerns if c.get("severity") in ("BLOCKING", "SIGNIFICANT")
    ]

    if not sig_concerns and not phase4b:
        return "## Holistic Viability Concerns\n\nNo significant non-technical concerns identified."

    ev_index: dict[str, list[dict]] = {}
    for ev in evidence:
        key = ev.get("resolves", "")
        if key:
            ev_index.setdefault(key, []).append(ev)

    sorted_sig = sorted(
        sig_concerns,
        key=lambda c: 0 if c.get("severity") == "BLOCKING" else 1,
    )

    lines = ["## Holistic Viability Concerns", ""]

    if any(c.get("severity") == "BLOCKING" for c in sig_concerns):
        lines += [
            "> **Note:** One or more concerns are marked BLOCKING. "
            "This pathway should not advance to implementation unless these are resolved.",
            "",
        ]

    for c in sorted_sig:
        ctype = c.get("concern_type", "")
        ctype_label = ctype.replace("_", " ").title().replace("Ip ", "IP ")
        sev = c.get("severity", "").lower()
        desc = c.get("description", "")

        lines.append(f"### {ctype_label}")
        lines.append(f"*Severity: {sev}*")
        lines.append("")
        lines.append(desc)

        # Web research labels evidence with the raw concern_type (e.g. "MARKET_COMPETITION")
        ev_key = ctype.upper()
        matching = ev_index.get(ev_key, [])
        if matching:
            lines.append("")
            lines.append("*Relevant evidence found:*")
            for ev in matching[:2]:
                src = ev.get("source_name", "")
                finding = ev.get("key_finding", "")
                lines.append(f"- {src}: {finding}")
        lines.append("")

    for flag_key, reason_key, label in [
        (
            "market_competition_blocking",
            "market_competition_reason",
            "Market competition",
        ),
        (
            "policy_misalignment_blocking",
            "policy_misalignment_reason",
            "Policy misalignment",
        ),
    ]:
        if phase4b.get(flag_key) and not any(
            c.get("concern_type") == label.upper().replace(" ", "_") for c in concerns
        ):
            reason = phase4b.get(reason_key, "")
            lines.append(f"### {label}")
            lines.append("*Severity: significant (pre-screen flag)*")
            lines.append("")
            lines.append(reason)
            lines.append("")

    return "\n".join(lines)


def _render_minor_concerns(s8: dict) -> str:
    """Renders MINOR concerns for the Appendix with implementation notes."""
    minor = [
        c
        for c in s8.get("holistic_viability_concerns", [])
        if c.get("severity", "").upper() not in ("BLOCKING", "SIGNIFICANT")
    ]
    if not minor:
        return ""

    lines = ["### Minor Concerns", ""]
    for c in minor:
        ctype_label = (
            c.get("concern_type", "").replace("_", " ").title().replace("Ip ", "IP ")
        )
        desc = c.get("description", "")
        addr = c.get("addressability", "")
        lines.append(f"**{ctype_label}**")
        lines.append("")
        lines.append(desc)
        if addr:
            lines.append("")
            lines.append(f"*Implementation note:* {addr}")
        lines.append("")

    return "\n".join(lines)


def _render_evidence_section(s8: dict) -> str:
    all_evidence = s8.get("literature_evidence_v2", []) or s8.get(
        "literature_evidence", []
    )
    # Holistic-concern evidence is already shown inline in the Concerns section.
    # Only show technical-assumption evidence here (what underpins modification feasibility).
    concern_types = {
        c.get("concern_type", "").upper()
        for c in s8.get("holistic_viability_concerns", [])
    }
    evidence = [
        e for e in all_evidence if e.get("resolves", "").upper() not in concern_types
    ]
    if not evidence:
        return (
            "## Evidence Base\n\nNo external evidence retrieved for this document. "
            "Feasibility assessments draw on model training knowledge only."
        )

    lines = ["## Evidence Base", ""]
    for item in evidence:
        source = item.get("source_name", "Unknown source")
        url = item.get("url_or_citation", "")
        finding = item.get("key_finding", "")
        resolves = item.get("resolves", "")

        if url and url.startswith("http"):
            lines.append(f"**{source}** — [{url}]({url})")
        elif url:
            lines.append(f"**{source}** — {url}")
        else:
            lines.append(f"**{source}**")

        if finding:
            lines.append(f"> {finding}")
        if resolves:
            lines.append(f"*Relevant to: {_humanize_key(resolves)}*")
        lines.append("")

    return "\n".join(lines)


def _render_appendix(s8: dict) -> str:
    lines = ["## Appendix", ""]
    disclaimer = s8.get("disclaimer", "")
    if disclaimer:
        lines += ["### Disclaimer", "", disclaimer, ""]
    minor = _render_minor_concerns(s8)
    if minor:
        lines += [minor, ""]
    phase4b = s8.get("_phase4b_screen", {})
    if phase4b:
        lines.append("### Phase 4b Pre-screen Flags")
        for key, val in phase4b.items():
            if val and key != "_note":
                lines.append(f"- **{key}**: {val}")
        lines.append("")
    return "\n".join(lines)


def _scope_rank(scope: str) -> int:
    return {"TRANSFORMATIVE": 3, "SUBSTANTIAL": 2, "INCREMENTAL": 1}.get(scope, 0)


def _feasibility_rank(f: str) -> int:
    return {"HIGH": 3, "MEDIUM": 2, "LOW": 1}.get(f, 0)


def _rank_modifications(mods: list[dict]) -> list[dict]:
    return sorted(
        mods,
        key=lambda m: (
            _scope_rank(m.get("modification_scope", "")),
            _feasibility_rank(m.get("feasibility", "")),
        ),
        reverse=True,
    )


def _question_sort_key(q: dict) -> int:
    qtype = q.get("question_type", "technical")
    status = q.get("status", "EXPERT_ONLY")
    if qtype == "calibration":
        return 100
    if qtype == "falsification":
        return 90
    if status == "NARROWED":
        return 20
    return 30


def _clean_title(title: str) -> str:
    """Strip trailing punctuation artifacts from patent titles."""
    return re.sub(r"[-–—\s]+$", "", title).strip()


def _barrier_label(barrier: str) -> str:
    """Extract the short name from a barrier string."""
    for sep in (": ", "—", " (", "; "):
        if sep in barrier:
            part = barrier.split(sep)[0].strip()
            if len(part) > 5:
                return part
    if len(barrier) <= 50:
        return barrier
    truncated = barrier[:50]
    last_space = truncated.rfind(" ")
    return (truncated[:last_space] if last_space > 20 else truncated).rstrip(" ,;")


def _tech_oneliner(tech: str, max_len: int = 200) -> str:
    """Extract the first meaningful sentence from a technical description."""
    if not tech:
        return ""
    # Split before numbered list "(1)"
    for marker in [": (1)", ":(1)", ": 1.", ": a)"]:
        if marker in tech:
            before = tech.split(marker)[0].strip().rstrip(":")
            last_word = before.rsplit(None, 1)[-1] if before.strip() else ""
            # Return bare `before` only when it's long enough AND ends on a content word
            # (not a preposition/article like "in", "to", "for", "the", "a", "an")
            if len(before) > 50 and len(last_word) > 3:
                return before[:max_len]
            # a short phrase or one ending in a preposition takes the first list item too
            after = tech[tech.find(marker) + len(marker) :]
            first_item = after.split(";")[0].strip().lstrip("(").strip()
            combined = f"{before}: {first_item}"
            return combined[:max_len].rstrip(",").rstrip(";")
    # No list marker, full first sentence; allow longer budget then truncate at word boundary
    first = tech.split(".")[0].strip()
    sentence_max = max(max_len, 300)
    if len(first) <= sentence_max:
        return first
    truncated = first[:sentence_max]
    last_space = truncated.rfind(" ")
    return truncated[:last_space].rstrip(" ,;") if last_space > 50 else truncated


def _clean_starting_component(sc: str) -> str:
    """Strips the 'Abstract: ' prefix from starting_component."""
    return re.sub(r"^(Abstract|Claim \d+):\s*", "", sc).strip()


def _clean_gap_title(req: str) -> str:
    """Strip pipeline annotations from gap requirement titles."""
    return re.sub(r"\s*\([^)]*\)", "", req).strip()


def _format_citations_inline(sources: list) -> str:
    """Format citation list as brief inline references."""
    parts = []
    for s in sources[:3]:
        s = str(s)
        if s.startswith("PMID:"):
            parts.append(s)
        elif s.startswith("https://"):
            # Use domain name only
            domain = s.replace("https://", "").split("/")[0]
            parts.append(domain)
        else:
            parts.append(s)
    return "; ".join(parts)


def _render_patent_abstract(patent_info: dict, patent_id: str, need: dict) -> str:
    lines = ["## Patent and TPP Sources", ""]

    patent_url = f"https://patents.google.com/patent/US{patent_id}"
    title = _clean_title(patent_info.get("title", ""))
    lines.append(
        f"**Patent {patent_id}**: [{patent_id} — {title}]({patent_url})"
        if title
        else f"**Patent {patent_id}**: [{patent_id}]({patent_url})"
    )

    source_url = need.get("source_url", "")
    source_label = need.get("source", "TPP document")
    if source_url:
        lines.append(f"**TPP source**: [{source_label}]({source_url})")

    abstract = patent_info.get("abstract", "")
    if abstract:
        lines += ["", "**Patent Abstract:**", "", abstract]

    return "\n".join(lines)


def _humanize_key(key: str) -> str:
    """Turn 'holistic_IP_LANDSCAPE' or 'MARKET_COMPETITION' into 'IP Landscape'."""
    s = key.replace("holistic_", "").replace("assumption_", "").replace("_", " ")
    return s.title().replace("Ip ", "IP ")


def _minimal_structured(questions: list[str]) -> list[dict]:
    """Minimal question structure when no enriched data is available."""
    result = []
    for q in questions:
        q_lower = q.lower()
        if "falsif" in q_lower or "most likely to fail" in q_lower:
            qtype = "falsification"
        elif "1-5" in q or "scale of 1" in q or "rate the overall" in q_lower:
            qtype = "calibration"
        else:
            qtype = "technical"
        result.append(
            {
                "original_question": q,
                "question": q,
                "status": "EXPERT_ONLY",
                "question_type": qtype,
                "searched_baseline": None,
                "residual_ask": q,
                "evidence_quote": None,
                "source_citations": [],
                "target_expertise": None,
                "useful_answer_shape": None,
                "resolved_answer": None,
            }
        )
    return result
