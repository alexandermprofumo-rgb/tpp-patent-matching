"""Asks Haiku for three OpenAlex search queries per need and writes them to
outputs/openalex_query_plan.json.

The file has the same layout as lens_query_plan.json.

    python generate_openalex_plan.py [--needs WHO-TPP-046 WHO-TPP-031] [--status]
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import anthropic

# Paths / constants

NEEDS_PATH = Path("who_tpp_needs_expanded.json")
OUTPUT_PATH = Path("outputs/openalex_query_plan.json")
CHECKPOINT_PATH = Path("outputs/openalex_plan_checkpoint.json")

MODEL = "claude-haiku-4-5-20251001"
QUERIES_PER_NEED = 3

# Concept IDs used to build openalex_filter enrichments per disease area.
# Papers with matching concepts skip redundant Haiku filtering (Part 3).
CONCEPT_FILTER_MAP: dict[str, list[str]] = {
    "malaria": ["C2778048844"],
    "tuberculosis": ["C2781069245"],
    "hiv": ["C3013748606"],
    "aids": ["C3013748606"],
    "leishmaniasis": ["C2776555147"],
    "schistosomiasis": ["C2776225656"],
    "trypanosomiasis": ["C2778143080"],
    "cholera": ["C2780722889"],
    "dengue": ["C533803919"],
    "hepatitis": ["C2776029263"],
    "lassa": ["C2777427142"],
    "escherichia": ["C547475151"],
    "diagnostics": ["C82157600"],
    "drug delivery": ["C2779820397"],
}

SYSTEM_PROMPT = (
    "You are an expert academic literature search specialist for humanitarian "
    "medical technology. Generate precise OpenAlex abstract search queries to "
    "find papers describing original implementable technology."
)

USER_TEMPLATE = """\
Generate {n} OpenAlex abstract search queries for papers describing implementable \
technology that could address this humanitarian health need.

Need ID: {need_id}
Title: {title}
Product type: {product_type}
Core requirements:
{requirements}

Rules:
- Each query is a short phrase (3-8 words) used as abstract.search:{{term}} in OpenAlex
- Combine disease/target terms with technology/method terms
- Diagnostic needs: include assay, detection, rapid test, point-of-care terms
- Drug/medicine needs: include synthesis, formulation, stability, delivery terms
- Vaccine needs: include antigen, adjuvant, immunisation, thermostable terms
- Device needs: focus on device function (not disease name)
- Aim for 200-2000 results per query — specific but not too narrow
- Each query should cover a DIFFERENT aspect of the technology

Return ONLY a JSON array of {n} strings. No markdown, no explanations.
Example: ["lateral flow immunoassay point of care", "rapid antigen detection strip", \
"colloidal gold immunochromatographic diagnostic"]"""


def _load_env() -> None:
    env = Path(".env")
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        if k.strip() and v.strip() and k.strip() not in os.environ:
            os.environ[k.strip()] = v.strip()


def _get_client() -> anthropic.Anthropic:
    _load_env()
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        sys.exit("ERROR: ANTHROPIC_API_KEY not set")
    return anthropic.Anthropic(api_key=key)


def _requirements_text(need: dict) -> str:
    reqs = need.get("functional_requirements", [])[:5]
    lines = [
        f"- {r['variable']}: {r.get('minimum', '')}" for r in reqs if r.get("variable")
    ]
    return "\n".join(lines) or "(see title)"


def _concept_ids_for_need(need: dict) -> list[str]:
    """Return relevant OpenAlex concept IDs based on disease/product keywords."""
    text = " ".join(
        filter(
            None,
            [
                need.get("title", ""),
                need.get("plain_description", ""),
                need.get("disease", ""),
                need.get("product_type", ""),
            ],
        )
    ).lower()
    ids: list[str] = []
    for keyword, cids in CONCEPT_FILTER_MAP.items():
        if keyword in text:
            ids.extend(cids)
    return list(dict.fromkeys(ids))  # deduplicate, preserve order


# Haiku query generation


def generate_queries(client: anthropic.Anthropic, need: dict) -> list[str]:
    """Call Haiku to generate QUERIES_PER_NEED OpenAlex search terms."""
    prompt = USER_TEMPLATE.format(
        n=QUERIES_PER_NEED,
        need_id=need["need_id"],
        title=(need.get("title") or need.get("plain_description", ""))[:120],
        product_type=need.get("product_type", ""),
        requirements=_requirements_text(need),
    )
    for attempt in range(3):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text.strip()
            if raw.startswith("```"):
                parts = raw.split("```")
                raw = parts[1] if len(parts) > 1 else raw
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            queries = json.loads(raw)
            if isinstance(queries, list) and queries:
                return [str(q).strip() for q in queries[:QUERIES_PER_NEED]]
        except json.JSONDecodeError:
            pass
        except anthropic.APIError as e:
            print(f"    [haiku] API error attempt {attempt + 1}: {e}")
        time.sleep(2**attempt)
    return []


def run(needs_filter: list[str] | None = None) -> None:
    client = _get_client()

    needs: list[dict] = json.loads(NEEDS_PATH.read_text())
    if needs_filter:
        needs = [n for n in needs if n["need_id"] in needs_filter]
        print(f"Filtered to {len(needs)} needs: {needs_filter}")

    ckpt: dict = {}
    if CHECKPOINT_PATH.exists():
        try:
            ckpt = json.loads(CHECKPOINT_PATH.read_text())
        except (OSError, ValueError):
            pass
    completed: dict[str, list[str]] = ckpt.get("completed", {})

    print(
        f"Generating OpenAlex query plan — {len(needs)} needs "
        f"({len(completed)} already done)"
    )

    entries: list[dict] = []
    q_counter = ckpt.get("q_counter", 0)

    for i, need in enumerate(needs, 1):
        nid = need["need_id"]
        title = (need.get("title") or need.get("plain_description", ""))[:70]
        print(f"[{i}/{len(needs)}] {nid} — {title}")

        if nid in completed:
            queries = completed[nid]
            print(f"  (cached: {queries})")
        else:
            queries = generate_queries(client, need)
            if queries:
                print(f"  Generated: {queries}")
            else:
                print("  FAILED — skipping")
            completed[nid] = queries
            q_counter += len(queries)
            ckpt["completed"] = completed
            ckpt["q_counter"] = q_counter
            CHECKPOINT_PATH.parent.mkdir(exist_ok=True)
            CHECKPOINT_PATH.write_text(json.dumps(ckpt, indent=2))
            time.sleep(0.3)

        concept_ids = _concept_ids_for_need(need)

        query_list: list[dict] = []
        for q_term in completed[nid]:
            qid = f"OA-Q{len(entries) * QUERIES_PER_NEED + len(query_list) + 1:04d}"
            base_filter = (
                f"type:article,has_abstract:true,"
                f"publication_year:>1989,"
                f"abstract.search:{q_term}"
            )
            query_list.append(
                {
                    "query_id": qid,
                    "search_term": q_term,
                    "openalex_filter": base_filter,
                    "concept_ids": concept_ids,
                    "description": q_term,
                }
            )

        entries.append(
            {
                "need_id": nid,
                "need_title": need.get("title") or need.get("plain_description", ""),
                "product_type": need.get("product_type", ""),
                "disease": need.get("disease", ""),
                "concept_ids": concept_ids,
                "queries": query_list,
            }
        )

    plan = {
        "generated_at": datetime.now().isoformat(),
        "total_needs": len(entries),
        "total_queries": sum(len(e["queries"]) for e in entries),
        "queries_per_need": QUERIES_PER_NEED,
        "queries_by_need": entries,
    }
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    tmp = OUTPUT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, indent=2))
    tmp.replace(OUTPUT_PATH)
    print(
        f"\nSaved {OUTPUT_PATH} — {plan['total_needs']} needs, "
        f"{plan['total_queries']} queries"
    )


def print_status() -> None:
    ckpt: dict = {}
    if CHECKPOINT_PATH.exists():
        ckpt = json.loads(CHECKPOINT_PATH.read_text())
    done = len(ckpt.get("completed", {}))
    needs = json.loads(NEEDS_PATH.read_text())
    print(f"Query plan: {done}/{len(needs)} needs done")
    if OUTPUT_PATH.exists():
        plan = json.loads(OUTPUT_PATH.read_text())
        print(
            f"Saved plan: {plan['total_needs']} needs, "
            f"{plan['total_queries']} queries  ({OUTPUT_PATH})"
        )
    else:
        print(f"Plan file not yet generated ({OUTPUT_PATH})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OpenAlex query plan")
    parser.add_argument(
        "--needs", nargs="*", metavar="ID", help="Generate only for specific need IDs"
    )
    parser.add_argument("--status", action="store_true", help="Show progress and exit")
    args = parser.parse_args()

    if args.status:
        print_status()
        return

    run(needs_filter=args.needs)


if __name__ == "__main__":
    main()
