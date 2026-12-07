"""Collects PubMed context for a Step 8 call from three Haiku-written queries on
implementation, failure modes and current research.

Each query fetches up to MAX_ARTICLES_PER_QUERY articles and duplicates are removed by
PMID. The result is three labeled text blocks for the Step 8 prompt plus the
literature_evidence records saved with the output. The implementation block backs the
feasibility questions of the Step 8 pre-modification gate, the failure-mode block the
question of why similar approaches fell short, and the research block the question of
what current work already covers. On any error it returns an empty block, and dry runs
return fixed mock evidence.
"""

from __future__ import annotations


import config
import llm_client
import pubmed_fetcher


MAX_ARTICLES_PER_QUERY = 5  # per query; three queries = up to 15 total (deduplicated)
MAX_ABSTRACT_CHARS = 800  # truncation for prompt injection
MIN_YEAR = 1985  # older literature rarely relevant to modern device implementations

_HAIKU_SYSTEM = """\
You are a biomedical literature search specialist. Given a patent modification \
challenge for a humanitarian medical device, generate three focused PubMed search queries \
that together will support evaluating whether the proposed modification approach is \
genuinely novel.

Return ONLY a JSON object with three keys:
  "implementation_query": "<PubMed boolean query targeting implementation feasibility — \
what techniques, materials, and engineering approaches have been used to address this \
modification challenge>",
  "failure_modes_query": "<PubMed boolean query targeting documented failure modes, \
unresolved limitations, or barriers of analogous existing products or approaches — \
what has been tried and why it fell short>",
  "active_research_query": "<PubMed boolean query targeting current active research, \
clinical trials, or ongoing development programs in this technology class and need area — \
what is being pursued right now>"

Each query should use MeSH terms and boolean operators (AND, OR, NOT).
Keep each specific enough to return <200 results but broad enough to capture key papers.
Do not include patent numbers or proprietary names.
"""

_HAIKU_USER = """\
HUMANITARIAN NEED: {need_title}

PATENT BEING MODIFIED: {patent_id}
MODIFICATION FOCUS: {modification_focus}

Key technical gaps to address:
{gaps}

Generate three PubMed queries as specified. The failure_modes_query and \
active_research_query are especially important: Step 8 must determine whether \
the proposed modification replicates a known failed approach or an actively \
pursued research direction.
"""


# Public API


def fetch_literature_context(
    need: dict,
    patent_id: str,
    step5_result: dict,
    step7_result: dict,
) -> tuple[str, list[dict]]:
    """
    Generate three PubMed queries via Haiku, fetch articles, return context block.

    Args:
        need:         WHO TPP need dict (need_id, title, requirements, …).
        patent_id:    Patent being analysed in Step 8.
        step5_result: Step 5 claims analysis output (n_covered, uncovered_reqs, …).
        step7_result: Step 7 synthesis output (technical_match, justification, …).

    Returns:
        (context_block: str, literature_evidence: list[dict])
        context_block contains three labeled sections for injection into the Step 8 prompt.
        literature_evidence is a list of dicts suitable for JSON output.
        Both are empty on failure.
    """
    if config.DRY_RUN:
        return _dry_run_context(need, patent_id)

    queries = _generate_queries(need, patent_id, step5_result, step7_result)
    if not queries:
        return "", []

    query_specs = [
        ("Implementation approaches", queries.get("implementation_query", "")),
        (
            "Why analogous approaches have fallen short",
            queries.get("failure_modes_query", ""),
        ),
        (
            "Current active research directions",
            queries.get("active_research_query", ""),
        ),
    ]

    seen_pmids: set[str] = set()
    all_evidence: list[dict] = []
    blocks: list[str] = []

    for label, query in query_specs:
        if not query:
            continue
        try:
            articles = pubmed_fetcher.search_and_fetch(
                query=query,
                max_results=MAX_ARTICLES_PER_QUERY,
                min_year=MIN_YEAR,
            )
        except Exception as exc:
            print(f"  [lit_augment/{patent_id}] PubMed fetch error ({label}): {exc}")
            articles = []

        # Deduplicate across queries
        fresh = [a for a in articles if a.get("pmid") not in seen_pmids]
        for a in fresh:
            seen_pmids.add(a.get("pmid", ""))

        if fresh:
            blocks.append(_format_labeled_block(fresh, label, query))
            all_evidence.extend(_format_evidence_list(fresh))
            print(
                f"  [lit_augment/{patent_id}] {len(fresh)} articles — {label} "
                f"(query: {query[:55]}…)"
            )
        else:
            print(f"  [lit_augment/{patent_id}] No results — {label}")

    context_block = "\n".join(blocks)
    return context_block, all_evidence


# Internal helpers


def _generate_queries(
    need: dict,
    patent_id: str,
    step5_result: dict,
    step7_result: dict,
) -> dict[str, str]:
    """Call Haiku to produce three focused PubMed query strings."""

    uncovered = step5_result.get("uncovered_requirements", [])
    if isinstance(uncovered, list) and uncovered:
        mod_focus = "; ".join(str(r) for r in uncovered[:3])
    else:
        mod_focus = step7_result.get("justification", "technical adaptation")[:200]

    gaps_raw = step5_result.get("uncovered_requirements", [])
    if gaps_raw:
        gaps = "\n".join(f"- {g}" for g in gaps_raw[:5])
    else:
        gaps = f"- {step7_result.get('justification', 'adaptation required')[:300]}"

    user_prompt = _HAIKU_USER.format(
        need_title=need.get("title", need.get("need_id", "")),
        patent_id=patent_id,
        modification_focus=mod_focus,
        gaps=gaps,
    )

    try:
        result = llm_client.call(
            step="step8_lit_query",
            need_id=need.get("need_id", ""),
            patent_id=patent_id,
            pipeline_tier="augmentation",
            model=config.MODEL_TIER1,
            system_prompt=_HAIKU_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=384,
            temperature=0.1,
        )
        if not isinstance(result, dict):
            return {}
        return {
            "implementation_query": result.get("implementation_query", ""),
            "failure_modes_query": result.get("failure_modes_query", ""),
            "active_research_query": result.get("active_research_query", ""),
        }
    except Exception as exc:
        print(f"  [lit_augment/{patent_id}] Haiku query gen error: {exc}")
        return {}


def _format_labeled_block(articles: list[dict], label: str, query: str) -> str:
    """Format a batch of articles as a labeled context block."""
    lines = [
        "",
        "━" * 70,
        f"SUPPORTING LITERATURE — {label.upper()}",
        f"Search query: {query}",
        f"Articles found: {len(articles)}",
        "━" * 70,
        "",
    ]

    for i, art in enumerate(articles, 1):
        authors = art.get("authors", [])
        author_str = ", ".join(authors[:3])
        if len(authors) > 3:
            author_str += " et al."

        abstract = art.get("abstract", "")
        if len(abstract) > MAX_ABSTRACT_CHARS:
            abstract = abstract[:MAX_ABSTRACT_CHARS] + "…"

        lines += [
            f"[L{i}] {art.get('title', '(no title)')}",
            f"     {author_str} | {art.get('journal', '')} ({art.get('year', '?')})",
            f"     PMID: {art.get('pmid', '')}",
            f"     {abstract}",
            "",
        ]

    lines += [
        "When citing literature in your modification pathways, reference articles",
        "using [L1], [L2], … notation as shown above.",
        "━" * 70,
        "",
    ]

    return "\n".join(lines)


def _format_evidence_list(articles: list[dict]) -> list[dict]:
    """Return structured list suitable for JSON output (literature_evidence field)."""
    return [
        {
            "pmid": art.get("pmid", ""),
            "title": art.get("title", ""),
            "journal": art.get("journal", ""),
            "year": art.get("year"),
            "pmc_id": art.get("pmc_id", ""),
            "abstract_snippet": art.get("abstract", "")[:300],
        }
        for art in articles
    ]


def _dry_run_context(need: dict, patent_id: str) -> tuple[str, list[dict]]:
    """Returns three labeled mock context blocks for dry runs."""
    nid = need.get("need_id", "WHO-TPP-XXX")

    mock_implementation = [
        {
            "pmid": "12345678",
            "title": f"Implementation approaches for {nid} diagnostic requirements",
            "authors": ["Smith J", "Doe A", "Lee B"],
            "journal": "Diagnostics",
            "year": 2019,
            "pmc_id": "PMC1234567",
            "abstract": (
                "Background: Point-of-care diagnostics require robust signal amplification "
                "compatible with resource-limited settings. Methods: We evaluated lateral "
                "flow and electrochemical detection platforms. Results: Sensitivity of 95% "
                "was achieved with optimised antibody conjugates at 37°C ambient temperature. "
                "Conclusion: The described modifications enable field-deployable operation."
            ),
        },
    ]
    mock_failures = [
        {
            "pmid": "23456789",
            "title": "Barriers to scale-up of low-cost biosensors in tropical settings",
            "authors": ["Chen W", "Kumar R"],
            "journal": "Biosensors and Bioelectronics",
            "year": 2021,
            "pmc_id": "",
            "abstract": (
                "Despite promising laboratory performance, many low-cost biosensor platforms "
                "have failed to achieve reliable field performance in high-humidity, "
                "high-temperature environments. Key failure modes identified include "
                "reagent degradation, non-specific binding under field conditions, and "
                "user error rates higher than anticipated in community health worker studies."
            ),
        },
    ]
    mock_active = [
        {
            "pmid": "34567890",
            "title": f"Current development landscape for {nid} point-of-care devices",
            "authors": ["Osei K", "Patel N", "Williams T"],
            "journal": "PLOS ONE",
            "year": 2023,
            "pmc_id": "PMC3456789",
            "abstract": (
                "We surveyed active development programs for low-cost diagnostic devices "
                "targeting LMIC deployment. Several academic groups and NGO-affiliated "
                "programmes are pursuing electrochemical and paper-based approaches. "
                "Key unresolved challenges include cold-chain independence and sub-$2 "
                "per-test cost targets at volumes below 100,000 units/year."
            ),
        },
    ]

    blocks = [
        _format_labeled_block(
            mock_implementation,
            "Implementation approaches",
            f"[DRY_RUN] {nid} implementation",
        ),
        _format_labeled_block(
            mock_failures,
            "Why analogous approaches have fallen short",
            f"[DRY_RUN] {nid} failure modes",
        ),
        _format_labeled_block(
            mock_active,
            "Current active research directions",
            f"[DRY_RUN] {nid} active research",
        ),
    ]

    all_articles = mock_implementation + mock_failures + mock_active
    return "\n".join(blocks), _format_evidence_list(all_articles)
