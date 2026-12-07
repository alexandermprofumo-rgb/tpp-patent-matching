"""Rebuilds publications.faiss from the publications table, for when a crash has left
the index out of step with the database.

    python step2_rebuild_pub_faiss.py
"""

import json
import os
import sqlite3

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import faiss
import torch

torch.backends.mps.is_available = lambda: False
torch.backends.mps.is_built = lambda: False
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from sentence_transformers import SentenceTransformer

DB_PATH = "patents.db"
FAISS_PATH = "publications.faiss"
IDS_PATH = "publication_ids.json"
MODEL_NAME = "all-mpnet-base-v2"
BATCH_SIZE = 32


def main() -> None:
    print("Loading publications from DB...")
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT pub_id, title, abstract FROM publications "
        "WHERE abstract IS NOT NULL AND abstract != ''"
    ).fetchall()
    conn.close()
    print(f"  Found {len(rows)} publications with abstracts")

    if not rows:
        print("Nothing to embed.")
        return

    ids = [r[0] for r in rows]
    texts = [f"{r[1] or ''}. {r[2] or ''}".strip() for r in rows]

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    print(f"Embedding {len(texts)} publications (batch={BATCH_SIZE})...")
    all_vecs = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        vecs = model.encode(
            batch,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=BATCH_SIZE,
            device="cpu",
        )
        all_vecs.append(vecs)
        done = min(start + BATCH_SIZE, len(texts))
        if done % 200 == 0 or done == len(texts):
            print(f"  {done}/{len(texts)}", flush=True)

    embeddings = np.vstack(all_vecs).astype("float32")
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    print(f"Building IndexFlatIP (dim={dim})...")
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"  Vectors: {index.ntotal}")

    # Atomic write
    tmp_f = FAISS_PATH + ".tmp"
    tmp_i = IDS_PATH + ".tmp"
    faiss.write_index(index, tmp_f)
    with open(tmp_i, "w") as f:
        json.dump(ids, f)
    import os

    os.replace(tmp_f, FAISS_PATH)
    os.replace(tmp_i, IDS_PATH)

    print(f"\nSaved {FAISS_PATH} ({index.ntotal} vectors) and {IDS_PATH}")

    # Sanity check
    print("\nSanity check — querying 'tuberculosis drug susceptibility lateral flow':")
    q = model.encode(
        ["tuberculosis drug susceptibility lateral flow"],
        normalize_embeddings=True,
        device="cpu",
    )
    scores, idxs = index.search(np.array(q, dtype="float32"), 5)
    for rank, (i, s) in enumerate(zip(idxs[0], scores[0]), 1):
        print(f"  #{rank} [{ids[i]}]  score={s:.4f}")


if __name__ == "__main__":
    main()
