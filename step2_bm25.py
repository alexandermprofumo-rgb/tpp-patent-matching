"""Builds a BM25 index over patent titles and abstracts and returns the top matches for
a query with their scores.
"""

import sqlite3
import re
from rank_bm25 import BM25Okapi

DB_PATH = "patents.db"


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
    return bm25, ids, corpus


def search_bm25(bm25, ids, query, k=50):
    tokens = tokenize(query)
    scores = bm25.get_scores(tokens)
    top_k = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
    results = [
        {"patent_id": ids[i], "bm25_score": float(score), "rank": rank + 1}
        for rank, (i, score) in enumerate(top_k)
        if score > 0
    ]
    return results


def main():
    print("Loading patents from database...")
    rows = load_patents(DB_PATH)
    print(f"  Found {len(rows)} patents with abstracts")

    print("Building BM25 index...")
    bm25, ids, corpus = build_bm25(rows)
    print(f"  BM25 corpus size: {len(ids)}")
    print(f"  Average tokens per doc: {sum(len(d) for d in corpus) / len(corpus):.1f}")

    query = "obstetric ultrasound fetal monitoring"
    print(f"\nTest query: '{query}'")
    results = search_bm25(bm25, ids, query, k=5)
    print(f"  Top {len(results)} results:")
    for r in results:
        print(f"    #{r['rank']} [{r['patent_id']}] bm25={r['bm25_score']:.4f}")

    print("\n--- Step 2 complete ---")
    return bm25, ids


if __name__ == "__main__":
    main()
