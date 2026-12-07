"""Deletes patents whose abstract scores below 0.3 against every need, then rebuilds
patents.faiss and patent_ids.json.

Scoring runs in batches of 200 to limit memory. Without --delete it only reports how
many would go.

    python purge_low_score_patents.py [--delete]
"""

import argparse
import gc
import json
import os
import sqlite3
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

torch.backends.mps.is_available = lambda: False
torch.backends.mps.is_built = lambda: False
try:
    torch.set_num_threads(1)
except RuntimeError:
    pass

from sentence_transformers import SentenceTransformer

DB_PATH = Path("patents.db")
NEEDS_PATH = Path("who_tpp_needs.json")
EMBEDDING_MODEL = "all-mpnet-base-v2"
SCORE_THRESHOLD = 0.3
BATCH_SIZE = 200


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def build_need_embeddings(needs: list, model: SentenceTransformer) -> np.ndarray:
    texts = []
    for n in needs:
        title = n.get("title", "")
        reqs = n.get("functional_requirements", [])[:6]
        req_text = "; ".join(str(r) for r in reqs) if reqs else ""
        texts.append(f"{title}. {req_text}".strip())
    print(f"  Embedding {len(texts)} WHO needs...")
    embs = model.encode(
        texts,
        batch_size=8,
        convert_to_numpy=True,
        normalize_embeddings=True,
        device="cpu",
        show_progress_bar=False,
    )
    return embs


def rebuild_indices(conn: sqlite3.Connection, model: SentenceTransformer) -> None:
    import faiss

    cursor = conn.cursor()
    cursor.execute(
        "SELECT patent_id, title, abstract FROM patents "
        "WHERE abstract IS NOT NULL AND abstract != '' ORDER BY rowid"
    )
    rows = cursor.fetchall()
    print(f"  Corpus after purge: {len(rows):,} patents")

    ids = [r[0] for r in rows]
    texts = [f"{r[1] or ''}. {r[2] or ''}".strip() for r in rows]

    print("  Embedding corpus for FAISS rebuild...")
    all_embeddings = []
    n = len(texts)
    for start in range(0, n, 16):
        batch = texts[start : start + 16]
        emb = model.encode(
            batch,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=False,
            device="cpu",
        )
        all_embeddings.append(emb)
        done = min(start + 16, n)
        if done % 500 == 0 or done == n:
            print(f"    {done:,}/{n:,}")

    embeddings = np.vstack(all_embeddings)
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, "patents.faiss")
    with open("patent_ids.json", "w") as f:
        json.dump(ids, f)
    print(f"  Saved patents.faiss ({index.ntotal:,} vectors) and patent_ids.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Actually delete failing patents and rebuild index",
    )
    args = parser.parse_args()

    with open(NEEDS_PATH) as f:
        needs = json.load(f)

    print(f"Loading {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    print("Pre-embedding WHO needs...")
    need_embs = build_need_embeddings(needs, model)
    print(f"  Need matrix: {need_embs.shape}  (~{need_embs.nbytes // 1024} KB)\n")

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT patent_id, title, abstract FROM patents "
        "WHERE abstract IS NOT NULL AND abstract != '' ORDER BY rowid"
    )
    rows = cursor.fetchall()
    total = len(rows)
    print(f"Scoring {total:,} patents against threshold {SCORE_THRESHOLD} ...\n")

    ids_to_delete: list[str] = []
    kept = 0

    for batch_start in range(0, total, BATCH_SIZE):
        batch = rows[batch_start : batch_start + BATCH_SIZE]
        texts = [f"{r[1] or ''}. {r[2] or ''}".strip() for r in batch]

        embs = model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            device="cpu",
            show_progress_bar=False,
        )
        scores = embs @ need_embs.T  # (B, N_needs)
        max_scores = scores.max(axis=1)  # (B,)

        del embs, scores
        gc.collect()

        for i, row in enumerate(batch):
            if max_scores[i] < SCORE_THRESHOLD:
                ids_to_delete.append(row[0])
            else:
                kept += 1

        del max_scores
        gc.collect()

        done = min(batch_start + BATCH_SIZE, total)
        if done % 1000 == 0 or done == total:
            print(
                f"  Scored {done:,}/{total:,}  "
                f"(keep so far: {kept:,}  delete so far: {len(ids_to_delete):,})"
            )

    print(f"\n{'=' * 55}")
    print("Score scan complete")
    print(f"  Total patents scored : {total:,}")
    print(f"  Will keep (>= 0.3)   : {kept:,}")
    print(
        f"  Will delete (< 0.3)  : {len(ids_to_delete):,}  ({len(ids_to_delete) / total * 100:.1f}%)"
    )
    print(f"{'=' * 55}\n")

    if not args.delete:
        print("Dry-run complete. Re-run with --delete to apply changes.")
        conn.close()
        return

    if ids_to_delete:
        print(f"Deleting {len(ids_to_delete):,} patents...")
        # Delete in chunks of 500 to avoid SQLite variable limit
        chunk = 500
        deleted = 0
        for i in range(0, len(ids_to_delete), chunk):
            batch_ids = ids_to_delete[i : i + chunk]
            placeholders = ",".join("?" * len(batch_ids))
            conn.execute(
                f"DELETE FROM patents WHERE patent_id IN ({placeholders})",
                batch_ids,
            )
            conn.commit()
            deleted += len(batch_ids)
        print(f"  Deleted {deleted:,} rows.")

    remaining = conn.execute(
        "SELECT COUNT(*) FROM patents WHERE abstract IS NOT NULL AND abstract != ''"
    ).fetchone()[0]
    print(f"  Corpus size after purge: {remaining:,} patents\n")

    print("Rebuilding FAISS index...")
    rebuild_indices(conn, model)
    conn.close()

    print(f"\nDone. Corpus reduced from {total:,} → {remaining:,} patents.")


if __name__ == "__main__":
    main()
