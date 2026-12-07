"""Runs hybrid retrieval for every need and prints how many candidates each has, before
any money is spent on model calls.

The table is also saved to outputs/coverage_preview.json.

    python coverage_preview.py [--threshold 0.25] [--top 10]
"""

import argparse
import json
import os
import sys

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import faiss

import torch

torch.backends.mps.is_available = lambda: False
torch.backends.mps.is_built = lambda: False
try:
    torch.set_num_threads(1)
except RuntimeError:
    pass
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from sentence_transformers import SentenceTransformer

import config
from step3_hybrid import (
    load_patents,
    load_patent_map,
    build_bm25,
    hybrid_search,
)

COVERAGE_PREVIEW_PATH = config.OUTPUTS_DIR / "coverage_preview.json"
DEFAULT_THRESHOLD = 0.30


def run_preview(
    threshold: float = DEFAULT_THRESHOLD, top_n: int | None = None
) -> list[dict]:
    print("Loading patents from DB...")
    rows = load_patents(str(config.DB_PATH))
    patent_map = load_patent_map(str(config.DB_PATH))
    print(f"  Patents with abstracts: {len(rows)}")

    if len(rows) == 0:
        print("ERROR: No patents with abstracts found. Run corpus_expander.py first.")
        sys.exit(1)

    print("Building BM25 index...")
    bm25, bm25_ids = build_bm25(rows)

    if not config.FAISS_PATH.exists():
        print(
            f"ERROR: {config.FAISS_PATH} not found. Run step1_rebuild_faiss.py first."
        )
        sys.exit(1)

    print(f"Loading FAISS index from {config.FAISS_PATH}...")
    index = faiss.read_index(str(config.FAISS_PATH))
    with open(config.IDS_PATH) as f:
        faiss_ids = json.load(f)
    print(f"  FAISS vectors: {index.ntotal}")

    print(f"Loading embedding model: {config.EMBEDDING_MODEL}...")
    model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")

    if not config.NEEDS_PATH.exists():
        print(f"ERROR: {config.NEEDS_PATH} not found.")
        sys.exit(1)

    with open(config.NEEDS_PATH) as f:
        needs = json.load(f)
    print(f"  WHO TPP needs: {len(needs)}")

    print(
        f"\nRunning hybrid retrieval for {len(needs)} needs (threshold={threshold})...\n"
    )

    rows_out = []
    for i, need in enumerate(needs, 1):
        nid = need.get("need_id", f"NEED-{i:03d}")
        title = need.get("title", "")
        candidates = hybrid_search(
            need,
            index,
            faiss_ids,
            bm25,
            bm25_ids,
            model,
            patent_map,
            k=config.TOP_K,
        )
        above = [c for c in candidates if c["combined_score"] >= threshold]
        top_score = candidates[0]["combined_score"] if candidates else 0.0
        top_patent = candidates[0]["patent_id"] if candidates else ""
        top_title = candidates[0]["title"] if candidates else ""

        rows_out.append(
            {
                "need_id": nid,
                "title": title,
                "n_above_threshold": len(above),
                "top_score": round(top_score, 4),
                "top_patent_id": top_patent,
                "top_patent_title": top_title,
                "threshold": threshold,
                "top_candidates": [
                    {
                        "patent_id": c["patent_id"],
                        "combined_score": c["combined_score"],
                        "source": c["source"],
                        "title": c["title"],
                    }
                    for c in candidates[:5]
                ],
            }
        )
        # Progress dot every 10 needs
        if i % 10 == 0 or i == len(needs):
            print(f"  Processed {i}/{len(needs)} needs...")

    COVERAGE_PREVIEW_PATH.write_text(json.dumps(rows_out, indent=2))

    display = rows_out
    if top_n is not None:
        display = sorted(rows_out, key=lambda r: r["n_above_threshold"], reverse=True)[
            :top_n
        ]

    _print_table(display, threshold)

    needs_with_any = sum(1 for r in rows_out if r["n_above_threshold"] > 0)
    needs_strong = sum(1 for r in rows_out if r["top_score"] >= 0.5)
    needs_zero = sum(1 for r in rows_out if r["n_above_threshold"] == 0)
    avg_candidates = (
        sum(r["n_above_threshold"] for r in rows_out) / len(rows_out) if rows_out else 0
    )

    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Total needs            : {len(needs)}")
    print(
        f"  Needs with ≥1 candidate: {needs_with_any}  ({needs_with_any / len(needs):.0%})"
    )
    print(
        f"  Needs with top score ≥0.5: {needs_strong}  ({needs_strong / len(needs):.0%})"
    )
    print(f"  Needs with 0 candidates: {needs_zero}  ({needs_zero / len(needs):.0%})")
    print(f"  Avg candidates/need    : {avg_candidates:.1f}")
    print(f"\n  Saved to: {COVERAGE_PREVIEW_PATH}")
    print(f"{'=' * 70}\n")

    return rows_out


def _print_table(rows: list[dict], threshold: float) -> None:
    COL_NID = 14
    COL_TITLE = 42
    COL_N = 10
    COL_SCORE = 10

    header = (
        f"{'Need ID':<{COL_NID}} "
        f"{'Title':<{COL_TITLE}} "
        f"{'≥{:.2f}'.format(threshold):>{COL_N}} "
        f"{'TopScore':>{COL_SCORE}}"
    )
    sep = "-" * len(header)

    print(f"\n{sep}")
    print(header)
    print(sep)
    for r in rows:
        nid = r["need_id"][:COL_NID]
        title = r["title"][:COL_TITLE]
        n = r["n_above_threshold"]
        score = r["top_score"]

        # Visual indicator
        indicator = " *" if n > 0 else "  "
        print(
            f"{nid:<{COL_NID}} "
            f"{title:<{COL_TITLE}} "
            f"{n:>{COL_N}} "
            f"{score:>{COL_SCORE}.4f}"
            f"{indicator}"
        )
    print(sep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Coverage preview: hybrid retrieval across all WHO TPP needs"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Combined score threshold for counting viable candidates (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Print only top N needs sorted by candidate count (default: all)",
    )
    args = parser.parse_args()

    run_preview(threshold=args.threshold, top_n=args.top)
