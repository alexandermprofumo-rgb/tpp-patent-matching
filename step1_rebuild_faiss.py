"""Embeds the title and abstract of every patent in patents.db with all-mpnet-base-v2
and saves the cosine index to patents.faiss and patent_ids.json.
"""

import os
import sqlite3
import json

# Env vars must be set before importing torch or faiss
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# Import faiss before torch to avoid AVX2/OpenMP segfault on macOS x86_64
import numpy as np
import faiss

import torch

torch.backends.mps.is_available = lambda: False
torch.backends.mps.is_built = lambda: False
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from sentence_transformers import SentenceTransformer

DB_PATH = "patents.db"
FAISS_PATH = "patents.faiss"
IDS_PATH = "patent_ids.json"
MODEL_NAME = "all-mpnet-base-v2"
BATCH_SIZE = 16


def load_patents(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT patent_id, title, abstract
        FROM patents
        WHERE abstract IS NOT NULL AND abstract != ''
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows


def build_corpus(rows):
    ids = []
    texts = []
    for patent_id, title, abstract in rows:
        ids.append(patent_id)
        title_str = title or ""
        abstract_str = abstract or ""
        texts.append(f"{title_str}. {abstract_str}".strip())
    return ids, texts


def main():
    print("Loading patents from database...")
    rows = load_patents(DB_PATH)
    print(f"  Found {len(rows)} patents with abstracts")

    ids, texts = build_corpus(rows)
    print(f"  Corpus size: {len(texts)} documents")
    print(f"  Sample text: {texts[0][:120]}...")

    print(f"\nLoading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    print(f"\nEmbedding corpus in batches of {BATCH_SIZE}...")
    all_embeddings = []
    n = len(texts)
    for start in range(0, n, BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        emb = model.encode(
            batch,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=False,
            device="cpu",
        )
        all_embeddings.append(emb)
        done = min(start + BATCH_SIZE, n)
        print(f"  Embedded {done}/{n}", flush=True)
    embeddings = np.vstack(all_embeddings)
    print(f"  Embedding shape: {embeddings.shape}")

    print("\nNormalizing embeddings (L2)...")
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    print(f"\nBuilding IndexFlatIP (dim={dim})...")
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"  Index total vectors: {index.ntotal}")

    print(f"\nSaving to {FAISS_PATH} and {IDS_PATH}...")
    faiss.write_index(index, FAISS_PATH)
    with open(IDS_PATH, "w") as f:
        json.dump(ids, f)

    print("\n--- Step 1 complete ---")
    print(f"  Corpus size : {len(ids)}")
    print(f"  Embedding shape: {embeddings.shape}")
    print(f"  FAISS vectors: {index.ntotal}")
    print(f"  Saved: {FAISS_PATH}, {IDS_PATH}")

    # Quick sanity check
    print("\nSanity check — querying 'obstetric ultrasound fetal monitoring':")
    q_emb = model.encode(
        ["obstetric ultrasound fetal monitoring"], normalize_embeddings=True
    )
    scores, indices = index.search(q_emb, 5)
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), 1):
        print(f"  #{rank} [{ids[idx]}] score={score:.4f}")


if __name__ == "__main__":
    main()
