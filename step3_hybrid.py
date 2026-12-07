"""Combines semantic and BM25 search into one ranked list per need, keeping every patent
with a combined score of at least 0.3.

The combined score is FAISS_WEIGHT times the semantic score plus BM25_WEIGHT times the
normalized BM25 score, 0.7 and 0.3 in config.py. At most 500 patents are kept per need,
with a warning when more pass.
"""

import os
import sqlite3
import json
import re

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import faiss

import torch

torch.backends.mps.is_available = lambda: False
torch.backends.mps.is_built = lambda: False
# the runner may already have set thread counts; only set them when run directly
try:
    torch.set_num_threads(1)
except RuntimeError:
    pass
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DB_PATH = "patents.db"
FAISS_PATH = "patents.faiss"
IDS_PATH = "patent_ids.json"
NEEDS_PATH = "who_tpp_needs.json"
MODEL_NAME = "all-mpnet-base-v2"
SCORE_THRESHOLD = 0.3  # combined_score minimum for patents (FAISS+BM25)
MAX_CANDIDATES = 500  # hard cap; logs warning if exceeded

# Weights and thresholds read from config so they're centrally controlled.
try:
    import config as _cfg

    FAISS_WEIGHT = _cfg.HYBRID_FAISS_WEIGHT
    BM25_WEIGHT = _cfg.HYBRID_BM25_WEIGHT
    PUB_SCORE_THRESHOLD = _cfg.PUBLICATION_SCORE_THRESHOLD
except Exception:
    FAISS_WEIGHT = 0.7  # fallback
    BM25_WEIGHT = 0.3
    PUB_SCORE_THRESHOLD = 0.6


def load_patents(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT patent_id, title, abstract
        FROM patents
        WHERE abstract IS NOT NULL AND abstract != ''
        ORDER BY rowid
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows


def load_patent_map(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT patent_id, title, abstract FROM patents")
    rows = cursor.fetchall()
    conn.close()
    return {row[0]: {"title": row[1], "abstract": row[2]} for row in rows}


def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def build_bm25(rows):
    ids = []
    corpus = []
    for patent_id, title, abstract in rows:
        ids.append(patent_id)
        combined = f"{title or ''} {abstract or ''}".strip()
        corpus.append(tokenize(combined))
    bm25 = BM25Okapi(corpus)
    return bm25, ids


def make_query(need):
    parts = [need.get("title", ""), need.get("plain_description", "")]
    return " ".join(p for p in parts if p).strip()


def search_faiss(index, faiss_ids, model, query):
    """Return ALL patents from FAISS with their cosine similarity scores."""
    emb = model.encode([query], normalize_embeddings=True, device="cpu")
    # Search all vectors, IndexFlatIP is O(n) regardless of k
    k = index.ntotal
    scores, indices = index.search(emb, k)
    results = {}
    for idx, score in zip(indices[0], scores[0]):
        if idx == -1:
            continue
        pid = faiss_ids[idx]
        results[pid] = {"faiss_score": float(score), "faiss_rank": len(results) + 1}
    return results


def search_bm25(bm25, bm25_ids, query):
    """Return ALL patents from BM25 with positive scores."""
    tokens = tokenize(query)
    scores = bm25.get_scores(tokens)
    results = {}
    for i, score in enumerate(scores):
        if score <= 0:
            continue
        pid = bm25_ids[i]
        results[pid] = {
            "bm25_score": float(score),
            "bm25_rank": 0,
        }  # rank assigned after sort
    # Assign ranks by descending score
    ranked = sorted(results.items(), key=lambda x: x[1]["bm25_score"], reverse=True)
    for rank, (pid, _) in enumerate(ranked, 1):
        results[pid]["bm25_rank"] = rank
    return results


def normalize_scores(results_dict, score_key):
    scores = [v[score_key] for v in results_dict.values() if score_key in v]
    if not scores:
        return
    max_s = max(scores)
    min_s = min(scores)
    rng = max_s - min_s if max_s != min_s else 1.0
    for v in results_dict.values():
        if score_key in v:
            v[f"{score_key}_norm"] = (v[score_key] - min_s) / rng


def hybrid_search(
    need,
    index,
    faiss_ids,
    bm25,
    bm25_ids,
    model,
    patent_map,
    score_threshold=SCORE_THRESHOLD,
    max_candidates=MAX_CANDIDATES,
    pub_faiss_index=None,
    pub_faiss_ids=None,
    pub_map=None,
    pub_max_candidates=None,
    skip_patents: bool = False,
):
    """
    Threshold-only retrieval: returns ALL patents (and optionally publications)
    with combined_score >= score_threshold, sorted descending.
    Hard cap at max_candidates (logs warning if hit).

    Publications are searched via a separate FAISS index (pub_faiss_index).
    For publications, combined_score = faiss_score_norm (no BM25 component).
    All results carry a `source_type` field: 'PATENT' or 'PUBLICATION'.

    skip_patents=True: skip patent FAISS+BM25 entirely; score_threshold applies
    to publications (enables per-need pub adaptive thresholds).
    """
    query = make_query(need)
    merged = []

    if not skip_patents:
        # patents use semantic and BM25 scores
        faiss_results = search_faiss(index, faiss_ids, model, query)
        bm25_results = search_bm25(bm25, bm25_ids, query)

        normalize_scores(faiss_results, "faiss_score")
        normalize_scores(bm25_results, "bm25_score")

        patent_ids = set(faiss_results) | set(bm25_results)

        for pid in patent_ids:
            f = faiss_results.get(pid, {})
            b = bm25_results.get(pid, {})

            faiss_norm = f.get("faiss_score_norm", 0.0)
            bm25_norm = b.get("bm25_score_norm", 0.0)
            combined = FAISS_WEIGHT * faiss_norm + BM25_WEIGHT * bm25_norm

            if combined < score_threshold:
                continue

            retrieval_source = (
                "both"
                if (pid in faiss_results and pid in bm25_results)
                else "faiss"
                if pid in faiss_results
                else "bm25"
            )

            merged.append(
                {
                    "patent_id": pid,
                    "source_type": "PATENT",
                    "combined_score": round(combined, 6),
                    "faiss_score": f.get("faiss_score"),
                    "faiss_score_norm": round(faiss_norm, 6),
                    "bm25_score": b.get("bm25_score"),
                    "bm25_score_norm": round(bm25_norm, 6),
                    "source": retrieval_source,
                    "title": patent_map.get(pid, {}).get("title", ""),
                    "abstract": (patent_map.get(pid, {}).get("abstract") or "")[:300],
                }
            )

    # publications use semantic scores only
    if pub_faiss_index is not None and pub_faiss_ids and pub_faiss_index.ntotal > 0:
        pub_faiss_results = search_faiss(pub_faiss_index, pub_faiss_ids, model, query)

        # Publication-only runs filter raw cosine scores, which the adaptive thresholds
        # use; mixed runs apply PUB_SCORE_THRESHOLD to the normalized score.
        pub_map_safe = pub_map or {}
        if skip_patents:
            # Use raw cosine similarity directly, no normalization needed since
            # adaptive thresholds are computed against raw cosine scores.
            for pmid, pf in pub_faiss_results.items():
                raw_score = pf.get("faiss_score", 0.0)
                if raw_score < score_threshold:
                    continue
                pub_info = pub_map_safe.get(pmid, {})
                merged.append(
                    {
                        "patent_id": pmid,
                        "source_type": "PUBLICATION",
                        "combined_score": round(raw_score, 6),
                        "faiss_score": raw_score,
                        "faiss_score_norm": round(raw_score, 6),
                        "bm25_score": None,
                        "bm25_score_norm": 0.0,
                        "source": "pub_faiss",
                        "title": pub_info.get("title", ""),
                        "abstract": (pub_info.get("abstract") or "")[:300],
                    }
                )
        else:
            normalize_scores(pub_faiss_results, "faiss_score")
            for pmid, pf in pub_faiss_results.items():
                faiss_norm = pf.get("faiss_score_norm", 0.0)
                combined = faiss_norm
                if combined < PUB_SCORE_THRESHOLD:
                    continue
                pub_info = pub_map_safe.get(pmid, {})
                merged.append(
                    {
                        "patent_id": pmid,
                        "source_type": "PUBLICATION",
                        "combined_score": round(combined, 6),
                        "faiss_score": pf.get("faiss_score"),
                        "faiss_score_norm": round(faiss_norm, 6),
                        "bm25_score": None,
                        "bm25_score_norm": 0.0,
                        "source": "pub_faiss",
                        "title": pub_info.get("title", ""),
                        "abstract": (pub_info.get("abstract") or "")[:300],
                    }
                )

    # Apply optional per-source publication cap (top-N by score) before global cap
    if pub_max_candidates is not None:
        pubs = sorted(
            [c for c in merged if c["source_type"] == "PUBLICATION"],
            key=lambda x: x["combined_score"],
            reverse=True,
        )
        patents = [c for c in merged if c["source_type"] != "PUBLICATION"]
        if len(pubs) > pub_max_candidates:
            nid = need.get("need_id", "?")
            print(
                f"  [{nid}] Publications capped at {pub_max_candidates} "
                f"(was {len(pubs)}, cutoff score {pubs[pub_max_candidates - 1]['combined_score']:.3f})"
            )
            pubs = pubs[:pub_max_candidates]
        merged = patents + pubs

    merged.sort(key=lambda x: x["combined_score"], reverse=True)

    if len(merged) > max_candidates:
        nid = need.get("need_id", "?")
        print(
            f"  WARNING [{nid}]: {len(merged)} candidates above {score_threshold} "
            f"— capping at {max_candidates}. Consider reviewing threshold."
        )
        merged = merged[:max_candidates]

    for i, item in enumerate(merged):
        item["rank"] = i + 1

    return merged


def main():
    print("Loading data...")
    rows = load_patents(DB_PATH)
    patent_map = load_patent_map(DB_PATH)
    print(f"  Patents with abstracts: {len(rows)}")

    print("Building BM25 index...")
    bm25, bm25_ids = build_bm25(rows)

    print(f"Loading FAISS index from {FAISS_PATH}...")
    index = faiss.read_index(FAISS_PATH)
    with open(IDS_PATH) as f:
        faiss_ids = json.load(f)
    print(f"  FAISS vectors: {index.ntotal}, IDs: {len(faiss_ids)}")

    print(f"Loading sentence-transformer model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    print("Loading WHO TPP needs...")
    with open(NEEDS_PATH) as f:
        needs = json.load(f)
    print(f"  Needs: {len(needs)}")

    print("\n--- Testing on first 3 needs ---\n")
    for need in needs[:3]:
        nid = need["need_id"]
        title = need["title"]
        print(f"Need: {nid} — {title[:70]}")
        results = hybrid_search(
            need, index, faiss_ids, bm25, bm25_ids, model, patent_map
        )
        print(f"  Candidates returned: {len(results)}")
        for r in results[:5]:
            print(
                f"  #{r['rank']} [{r['patent_id']}] combined={r['combined_score']:.4f} "
                f"faiss={r['faiss_score_norm']:.4f} bm25={r['bm25_score_norm']:.4f} "
                f"src={r['source']}"
            )
            print(f"         {r['title'][:80]}")
        print()

    print("--- Step 3 complete ---")
    return index, faiss_ids, bm25, bm25_ids, model, patent_map, needs


if __name__ == "__main__":
    main()
