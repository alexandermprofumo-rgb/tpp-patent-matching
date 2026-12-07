"""Adds PubMed papers about putting each need into practice to the publications table
and publications.faiss.

For each query it searches PubMed, fetches metadata, drops articles by type, year and
abstract length, asks Haiku whether each remaining article describes implementation,
embeds the ones that pass, and keeps those scoring at least SCORE_THRESHOLD against the
need. Progress per need and query is saved in outputs/pub_corpus_checkpoint.json.

    python publication_corpus_builder.py [--needs WHO-TPP-031 WHO-TPP-012] [--resume] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sqlite3
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import faiss
import torch

torch.backends.mps.is_available = lambda: False
torch.backends.mps.is_built = lambda: False
torch.set_num_threads(1)

from sentence_transformers import SentenceTransformer

import config
import llm_client
import pubmed_fetcher


FETCH_LIMIT = 50  # PMIDs to retrieve per query before filtering
SCREEN_BATCH = 10  # Articles per Haiku screening call
SCORE_THRESHOLD = 0.30  # Cosine similarity cutoff (same as patent pipeline)
MAX_FULL_TEXT_LEN = (
    20_000  # Characters of full text to store (PMC articles can be huge)
)

_CHECKPOINT_PATH = config.OUTPUTS_DIR / "pub_corpus_checkpoint.json"

# Haiku implementation screen prompts

_SCREEN_SYSTEM = """\
You are screening biomedical publications for relevance to a humanitarian \
technology development need. You will evaluate whether each article provides \
useful implementation-level information — not just background science, but \
practical methods, materials, device designs, or validated protocols that could \
directly inform how to build or adapt a device or assay for the stated need.

Return ONLY a JSON object with one key:
  "verdicts": [{"pmid": "<pmid>", "pass": true|false, "reason": "<≤15 words>"}]

Criteria for PASS:
- The article describes a specific device design, assay protocol, or material/reagent
  system that could be adapted for the stated need.
- The article provides quantitative performance data (sensitivity, specificity, LOD,
  stability) for a technology relevant to the need.
- The article describes fabrication, manufacturing, or formulation methods for a
  relevant technology.

Criteria for FAIL:
- Pure epidemiology, disease burden, or surveillance study with no device methods.
- Commentary, editorial, or opinion without technical content.
- Animal or cell biology study with no diagnostic/device component.
- Only tangentially related to the stated technology need.
"""

_SCREEN_USER = """\
HUMANITARIAN NEED: {need_title}
NEED DESCRIPTION: {need_description}

ARTICLES TO SCREEN:
{articles_block}

Screen each article for implementation relevance to the need above.
"""


# Query generation for PubMed (uses same approach as generate_lens_plan but
# simpler, we generate need-level queries here, not per-gap queries)

_QUERY_GEN_SYSTEM = """\
You are a biomedical literature search specialist. Generate focused PubMed search \
queries for finding implementation-relevant publications about a humanitarian medical \
technology need.

Return ONLY a JSON object:
{
  "queries": [
    {"query_id": "Q1", "query": "<PubMed boolean string>", "focus": "<what this targets>"},
    {"query_id": "Q2", "query": "<PubMed boolean string>", "focus": "<what this targets>"}
  ]
}

Generate 2-3 complementary queries with different focuses:
  Q1: Core detection mechanism / technology type
  Q2: Field deployment / resource-limited setting adaptation
  Q3 (optional): Specific biomarker or disease pathogen focus

Each query must:
- Use MeSH terms and Boolean operators (AND, OR, NOT)
- Target <500 results on PubMed
- Focus on implementation papers (methods, devices, protocols) not epidemiology
"""

_QUERY_GEN_USER = """\
Need ID: {need_id}
Title: {need_title}
Disease: {disease}
Product type: {product_type}
Key requirements:
{requirements_summary}
"""


def _load_checkpoint() -> dict:
    """Returns a dict from need_id to the set of query_ids already completed."""
    if not _CHECKPOINT_PATH.exists():
        return {}
    try:
        data = json.loads(_CHECKPOINT_PATH.read_text())
        return {k: set(v) for k, v in data.items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def _save_checkpoint(checkpoint: dict, need_id: str, query_id: str) -> None:
    checkpoint.setdefault(need_id, set()).add(query_id)
    serializable = {k: sorted(v) for k, v in checkpoint.items()}
    _CHECKPOINT_PATH.write_text(json.dumps(serializable, indent=2))


def _load_needs(need_ids: list[str] | None = None) -> list[dict]:
    with open(config.NEEDS_PATH) as f:
        needs = json.load(f)
    if need_ids:
        needs = [n for n in needs if n["need_id"] in need_ids]
    return needs


def _requirements_summary(need: dict, max_items: int = 5) -> str:
    all_reqs = (
        need.get("functional_requirements", [])
        + need.get("hard_constraints", [])
        + need.get("performance_requirements", [])
    )
    lines = []
    for r in all_reqs[:max_items]:
        var = r.get("variable", "")
        mn = r.get("minimum", "")
        if var:
            lines.append(f"- {var}: {mn}")
    return "\n".join(lines) if lines else "(see need specification)"


def _generate_queries(need: dict) -> list[dict]:
    """Use Haiku to generate 2-3 PubMed queries for a need."""
    if config.DRY_RUN:
        nid = need.get("need_id", "WHO-TPP-XXX")
        return [
            {
                "query_id": "Q1",
                "query": f"{nid} diagnostic detection method",
                "focus": "Core detection mechanism",
            },
            {
                "query_id": "Q2",
                "query": f"{nid} point-of-care resource-limited",
                "focus": "Field deployment",
            },
        ]

    user_prompt = _QUERY_GEN_USER.format(
        need_id=need.get("need_id", ""),
        need_title=need.get("title", ""),
        disease=need.get("disease", ""),
        product_type=need.get("product_type", ""),
        requirements_summary=_requirements_summary(need),
    )

    try:
        result = llm_client.call(
            step="pub_corpus_query_gen",
            need_id=need.get("need_id", ""),
            patent_id="",
            pipeline_tier="corpus",
            model=config.MODEL_TIER1,
            system_prompt=_QUERY_GEN_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=512,
            temperature=0.1,
        )
        queries = result.get("queries", [])
        if not queries:
            raise ValueError("Empty queries list returned")
        return queries
    except Exception as exc:
        print(f"  [pub_corpus] Query gen error for {need.get('need_id')}: {exc}")
        # Fallback: simple keyword query
        title = need.get("title", "")
        words = re.sub(r"[^a-z0-9\s]", " ", title.lower()).split()[:5]
        return [{"query_id": "Q1", "query": " AND ".join(words), "focus": "fallback"}]


def _haiku_screen(articles: list[dict], need: dict) -> list[dict]:
    """
    Screen articles for implementation relevance using Haiku.
    Returns the subset that pass.
    """
    if config.DRY_RUN:
        # In dry run: pass all articles
        return articles

    if not articles:
        return []

    def art_block(arts: list[dict]) -> str:
        parts = []
        for a in arts:
            parts.append(
                f"PMID: {a['pmid']}\n"
                f"Title: {a['title']}\n"
                f"Abstract: {a.get('abstract', '')[:400]}\n"
            )
        return "\n---\n".join(parts)

    # Batch into groups of SCREEN_BATCH
    passed: list[dict] = []
    pmid_map = {a["pmid"]: a for a in articles}

    for i in range(0, len(articles), SCREEN_BATCH):
        batch = articles[i : i + SCREEN_BATCH]
        user_prompt = _SCREEN_USER.format(
            need_title=need.get("title", ""),
            need_description=need.get("description", need.get("title", "")),
            articles_block=art_block(batch),
        )

        try:
            result = llm_client.call(
                step="pub_corpus_screen",
                need_id=need.get("need_id", ""),
                patent_id="",
                pipeline_tier="corpus",
                model=config.MODEL_TIER1,
                system_prompt=_SCREEN_SYSTEM,
                user_prompt=user_prompt,
                max_tokens=1024,
                temperature=0.0,
            )
            verdicts = result.get("verdicts", [])
            for v in verdicts:
                if v.get("pass") and v.get("pmid") in pmid_map:
                    passed.append(pmid_map[v["pmid"]])
        except Exception as exc:
            print(f"  [pub_corpus] Haiku screen error (batch {i}): {exc}")
            # On error, pass all in batch conservatively
            passed.extend(batch)

    return passed


# FAISS index management


def _load_faiss() -> tuple[faiss.Index, list[str]]:
    """Load publications FAISS index and ID list."""
    if config.PUBLICATIONS_FAISS_PATH.exists():
        index = faiss.read_index(str(config.PUBLICATIONS_FAISS_PATH))
    else:
        index = faiss.IndexFlatIP(768)

    if config.PUBLICATIONS_IDS_PATH.exists():
        ids = json.loads(config.PUBLICATIONS_IDS_PATH.read_text())
    else:
        ids = []

    return index, ids


def _save_faiss(index: faiss.Index, ids: list[str]) -> None:
    faiss.write_index(index, str(config.PUBLICATIONS_FAISS_PATH))
    config.PUBLICATIONS_IDS_PATH.write_text(json.dumps(ids))


def _embed_texts(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    """Embed a list of strings; returns L2-normalised float32 array."""
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)
    vecs = model.encode(
        texts,
        batch_size=config.EMBEDDING_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    vecs = vecs.astype(np.float32)
    faiss.normalize_L2(vecs)
    return vecs


# DB persistence


def _get_existing_pmids(conn: sqlite3.Connection) -> set[str]:
    cur = conn.execute("SELECT pmid FROM publications")
    return {r[0] for r in cur.fetchall()}


def _upsert_publication(
    conn: sqlite3.Connection,
    article: dict,
    embedding: np.ndarray,
    need_score: float,
    need_id: str,
) -> None:
    """Insert or update one publication row."""
    embedding_blob = pickle.dumps(embedding.astype(np.float32))

    conn.execute(
        """
        INSERT INTO publications
            (pmid, title, abstract, authors, journal, year, doi, pmc_id,
             mesh_terms, publication_type, full_text_available, full_text,
             embedding_vector, max_need_score, best_need_id, source, fetched_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'pubmed', CURRENT_TIMESTAMP)
        ON CONFLICT(pmid) DO UPDATE SET
            max_need_score  = MAX(max_need_score, excluded.max_need_score),
            best_need_id    = CASE WHEN excluded.max_need_score > max_need_score
                                   THEN excluded.best_need_id ELSE best_need_id END,
            fetched_at      = excluded.fetched_at
        """,
        (
            article["pmid"],
            article.get("title", ""),
            article.get("abstract", ""),
            json.dumps(article.get("authors", [])),
            article.get("journal", ""),
            article.get("year"),
            article.get("doi", ""),
            article.get("pmc_id", ""),
            json.dumps(article.get("mesh_terms", [])),
            article.get("publication_type", ""),
            1 if article.get("pmc_id") else 0,
            article.get("full_text"),
            embedding_blob,
            need_score,
            need_id,
        ),
    )


# Per-need processing


def process_need(
    need: dict,
    model: SentenceTransformer,
    faiss_index: faiss.Index,
    faiss_ids: list[str],
    conn: sqlite3.Connection,
    checkpoint: dict,
    dry_run: bool = False,
) -> dict:
    """
    Run the full corpus-building pipeline for one need.
    Returns a summary dict with counts.
    """
    nid = need.get("need_id", "")
    print(f"\n  [{nid}] Generating PubMed queries…")

    queries = _generate_queries(need)
    print(f"  [{nid}] {len(queries)} queries generated")

    # Embed the need query for scoring
    need_text = f"{need.get('title', '')} {need.get('description', '')}"
    need_vec = _embed_texts([need_text], model)[0]  # shape (768,)

    existing_pmids = _get_existing_pmids(conn)
    completed_queries = checkpoint.get(nid, set())

    total_fetched = 0
    total_passed_filter = 0
    total_passed_screen = 0
    total_added = 0

    for q in queries:
        qid = q["query_id"]
        query_str = q["query"]

        if qid in completed_queries:
            print(f"  [{nid}/{qid}] Skipped (checkpoint)")
            continue

        print(f"  [{nid}/{qid}] Fetching: {query_str[:70]}")

        # Step 1: esearch + efetch
        pmids = (
            pubmed_fetcher.esearch(
                query=query_str,
                retmax=FETCH_LIMIT,
                min_year=pubmed_fetcher._MIN_YEAR_DEFAULT,
            )
            if not dry_run
            else ["12345678", "23456789"]
        )

        if not pmids:
            print(f"  [{nid}/{qid}] No results")
            _save_checkpoint(checkpoint, nid, qid)
            continue

        articles = (
            pubmed_fetcher.efetch(pmids)
            if not dry_run
            else [
                {
                    "pmid": "12345678",
                    "title": "Dry run article 1",
                    "abstract": "Implementation of lateral flow assay " * 20,
                    "authors": ["Test A"],
                    "journal": "Test Journal",
                    "year": 2020,
                    "doi": "",
                    "pmc_id": "PMC123",
                    "mesh_terms": [],
                    "publication_type": "Journal Article",
                }
            ]
        )
        total_fetched += len(articles)

        # Step 2: metadata filter
        filtered = pubmed_fetcher.metadata_filter(articles)
        total_passed_filter += len(filtered)

        if not filtered:
            print(
                f"  [{nid}/{qid}] All {len(articles)} articles failed metadata filter"
            )
            _save_checkpoint(checkpoint, nid, qid)
            continue

        # Step 3: Haiku implementation screen
        screened = _haiku_screen(filtered, need)
        total_passed_screen += len(screened)
        print(
            f"  [{nid}/{qid}] {len(articles)} fetched → "
            f"{len(filtered)} after metadata → "
            f"{len(screened)} after Haiku screen"
        )

        if not screened or dry_run:
            _save_checkpoint(checkpoint, nid, qid)
            if dry_run:
                print(f"  [{nid}/{qid}] DRY RUN — skipping embed/store")
            continue

        # Step 4: embed + score
        texts = [f"{a.get('title', '')} {a.get('abstract', '')}" for a in screened]
        vecs = _embed_texts(texts, model)  # shape (n, 768)
        scores = (vecs @ need_vec).tolist()  # cosine similarity (already L2-normed)

        # Step 5: threshold filter + persist
        for article, vec, score in zip(screened, vecs, scores):
            if score < SCORE_THRESHOLD:
                continue
            pmid = article["pmid"]

            # Add to FAISS if not already present
            if pmid not in faiss_ids:
                faiss_index.add(vec.reshape(1, -1))
                faiss_ids.append(pmid)

            if pmid not in existing_pmids:
                # Optionally fetch full text from PMC
                if article.get("pmc_id"):
                    ft = pubmed_fetcher.fetch_pmc_fulltext(article["pmc_id"])
                    if ft:
                        article["full_text"] = ft[:MAX_FULL_TEXT_LEN]

                _upsert_publication(conn, article, vec, score, nid)
                existing_pmids.add(pmid)
                total_added += 1
            else:
                _upsert_publication(conn, article, vec, score, nid)

        _save_checkpoint(checkpoint, nid, qid)

    # Commit DB and FAISS after all queries for this need
    conn.commit()
    _save_faiss(faiss_index, faiss_ids)

    summary = {
        "need_id": nid,
        "queries_run": len(queries),
        "fetched": total_fetched,
        "passed_filter": total_passed_filter,
        "passed_screen": total_passed_screen,
        "added_to_corpus": total_added,
        "corpus_total": faiss_index.ntotal,
    }
    print(
        f"  [{nid}] Done: {total_added} new publications added "
        f"(corpus now {faiss_index.ntotal} total)"
    )
    return summary


# Main runner


def run(
    need_ids: list[str] | None = None,
    resume: bool = True,
    dry_run: bool = False,
) -> list[dict]:
    """
    Build PubMed publication corpus for all (or selected) needs.

    Args:
        need_ids: Restrict to specific need IDs. None = all needs.
        resume:   If True, skip needs fully completed in checkpoint.
        dry_run:  If True, fetch from PubMed but don't write to DB/FAISS.

    Returns:
        List of per-need summary dicts.
    """
    if dry_run:
        config.DRY_RUN = True

    print(f"\n{'=' * 60}")
    print("Publication Corpus Builder")
    print(f"DRY_RUN={config.DRY_RUN}  resume={resume}")
    print(f"{'=' * 60}")

    needs = _load_needs(need_ids)
    print(f"Needs to process: {len(needs)}")

    print("Loading embedding model…")
    model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")

    print("Loading publications FAISS index…")
    faiss_index, faiss_ids = _load_faiss()
    print(f"  {faiss_index.ntotal} publications currently in index")

    checkpoint = _load_checkpoint() if resume else {}

    conn = sqlite3.connect(config.DB_PATH)
    summaries: list[dict] = []

    t0 = time.monotonic()
    for i, need in enumerate(needs, 1):
        nid = need.get("need_id", "")
        print(f"\n[{i}/{len(needs)}] {nid}")

        # Skip if all queries for this need are checkpointed
        # (can't know without generating queries, so just proceed)

        try:
            summary = process_need(
                need=need,
                model=model,
                faiss_index=faiss_index,
                faiss_ids=faiss_ids,
                conn=conn,
                checkpoint=checkpoint,
                dry_run=dry_run,
            )
            summaries.append(summary)
        except Exception as exc:
            print(f"  [{nid}] ERROR: {exc}")
            summaries.append({"need_id": nid, "error": str(exc)})

    conn.close()
    elapsed = time.monotonic() - t0

    # Final report
    total_added = sum(s.get("added_to_corpus", 0) for s in summaries)
    print(f"\n{'=' * 60}")
    print("PUBLICATION CORPUS BUILD COMPLETE")
    print(f"  Needs processed  : {len(needs)}")
    print(f"  Publications added: {total_added}")
    print(f"  Corpus total     : {faiss_index.ntotal}")
    print(f"  Elapsed          : {elapsed:.0f}s")
    print(f"{'=' * 60}\n")

    return summaries


# CLI

if __name__ == "__main__":
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                v = v.split("#")[0].strip()  # strip inline comments
                if v:
                    os.environ.setdefault(k.strip(), v)

    parser = argparse.ArgumentParser(description="Build PubMed publication corpus")
    parser.add_argument(
        "--needs",
        nargs="+",
        metavar="WHO-TPP-XXX",
        help="Restrict to specific need IDs (default: all needs)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore checkpoint and reprocess all needs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch from PubMed but don't write to DB or FAISS",
    )
    args = parser.parse_args()

    summaries = run(
        need_ids=args.needs,
        resume=not args.no_resume,
        dry_run=args.dry_run,
    )

    print("\nPer-need summary:")
    print(f"  {'Need':<15} {'Fetched':>8} {'Filter':>8} {'Screen':>8} {'Added':>7}")
    print(f"  {'-' * 50}")
    for s in summaries:
        if "error" in s:
            print(f"  {s['need_id']:<15} ERROR: {s['error'][:40]}")
        else:
            print(
                f"  {s['need_id']:<15} "
                f"{s.get('fetched', 0):>8} "
                f"{s.get('passed_filter', 0):>8} "
                f"{s.get('passed_screen', 0):>8} "
                f"{s.get('added_to_corpus', 0):>7}"
            )
