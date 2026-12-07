"""Expands the patent corpus from USPTO searches, keeping patents whose abstract scores
at least 0.3 against some need.

For each need Haiku writes five USPTO queries. Results from 1995 to 2010 are fetched in
batches of 200, their abstracts are pulled from Google Patents and embedded, and patents
below the score are dropped before the next batch. Memory is checked every batch (pause
at 80%, checkpoint and exit at 90%), and a checkpoint after every batch lets a crashed
run resume mid-query. The first run seeds itself from
outputs/expander_v2_checkpoint.json. lens_corpus_builder.py replaced this script.

    python corpus_expander_v3.py [--status | --clear | --no-rebuild]
"""

import argparse
import gc
import json
import os
import re
import subprocess
import sqlite3
import time
from pathlib import Path

import anthropic
import numpy as np
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

import patent_cache


DB_PATH = Path("patents.db")
NEEDS_PATH = Path("who_tpp_needs_expanded.json")
CHECKPOINT_PATH = Path("outputs/expander_v3_checkpoint.json")
V2_CHECKPOINT = Path("outputs/expander_v2_checkpoint.json")

ODP_URL = "https://api.uspto.gov/api/v1/patent/applications/search"
ODP_KEY = os.environ.get("USPTO_API_KEY", "ngaphllluundclioykdwbmutnrgubv")
ODP_HEADERS = {"X-API-KEY": ODP_KEY, "Content-Type": "application/json"}
ODP_PAGE_SIZE = 25
DATE_FROM = "1995-01-01"
DATE_TO = "2010-12-31"
MAX_FETCH_PER_QUERY = 100  # max ODP results fetched per query

BATCH_SIZE = 200  # patents per embedding/scoring batch
SCORE_THRESHOLD = 0.3  # min cosine similarity to keep a patent

QUERIES_PER_NEED = 5
GOOGLE_DELAY = 0.8  # seconds between Google Patents requests

RAM_PAUSE_PCT = 80.0  # pause and wait if RAM pressure exceeds this
RAM_EXIT_PCT = 90.0  # save checkpoint and exit cleanly if above this
RAM_PAUSE_WAIT = 30  # seconds to wait per RAM-pressure check

EMBEDDING_MODEL = "all-mpnet-base-v2"
HAIKU_MODEL = "claude-haiku-4-5-20251001"

SCRAPER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

QUERY_GEN_SYSTEM = (
    "You are a patent search expert. Generate precise USPTO search queries "
    "to find expired patents relevant to a specific WHO healthcare technology need. "
    "Return only valid JSON."
)

QUERY_GEN_USER = """\
Given this WHO technology need, generate {n} USPTO patent search queries that would \
find expired patents containing relevant technology.

Need title: {title}

Functional requirements:
{requirements}

Hard constraints (for context on the technology setting):
{constraints}

Each query should be 3-6 keywords targeting the core detection method, biological \
target, chemical principle, or device mechanism. Do not use boolean operators — \
just space-separated keywords.

Return ONLY a JSON array of {n} query strings, nothing else.
Example format: ["query one here", "query two here", "query three here"]
"""


# RAM monitoring (macOS: vm_stat + sysctl, no psutil required)


def get_ram_pct() -> float:
    """
    Return RAM pressure % on macOS.
    Pressure = 1 - (free + inactive) / total_physical.
    Free+inactive pages are reclaimable; active+wired+compressor are not.
    """
    try:
        total_bytes = int(
            subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
            ).stdout.strip()
        )

        vm = subprocess.run(["vm_stat"], capture_output=True, text=True)
        stats: dict[str, int] = {}
        page_size = 4096  # default; overridden by vm_stat header
        header = vm.stdout.strip().split("\n")[0]
        import re as _re

        m = _re.search(r"page size of (\d+) bytes", header)
        if m:
            page_size = int(m.group(1))
        for line in vm.stdout.strip().split("\n")[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                try:
                    stats[k.strip()] = int(v.strip().rstrip("."))
                except ValueError:
                    pass
        free = (
            stats.get("Pages free", 0) + stats.get("Pages speculative", 0)
        ) * page_size
        inactive = stats.get("Pages inactive", 0) * page_size
        available = free + inactive
        pct = (1.0 - available / total_bytes) * 100.0
        return max(0.0, min(100.0, pct))
    except Exception:
        return 0.0


def wait_for_ram(target_pct: float, label: str) -> None:
    """Block until RAM pressure drops below target_pct."""
    while True:
        pct = get_ram_pct()
        if pct < target_pct:
            return
        print(f"  [RAM] {pct:.1f}% — waiting {RAM_PAUSE_WAIT}s ({label})...")
        time.sleep(RAM_PAUSE_WAIT)


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS patents (
            patent_id     TEXT PRIMARY KEY,
            app_number    TEXT,
            title         TEXT,
            abstract      TEXT,
            grant_date    TEXT,
            keyword_group TEXT,
            raw_json      TEXT
        )
    """)
    patent_cache.init_db(conn)
    conn.commit()
    return conn


def patent_exists(conn: sqlite3.Connection, patent_id: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM patents WHERE patent_id = ?", (patent_id,)
        ).fetchone()
        is not None
    )


def store_patent(
    conn, patent_id, app_number, title, abstract, grant_date, keyword_group, raw_json
) -> bool:
    cursor = conn.execute(
        """INSERT OR IGNORE INTO patents
           (patent_id, app_number, title, abstract, grant_date, keyword_group, raw_json)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (patent_id, app_number, title, abstract, grant_date, keyword_group, raw_json),
    )
    conn.commit()
    return cursor.rowcount > 0


def corpus_size(conn: sqlite3.Connection) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM patents WHERE abstract IS NOT NULL AND abstract != ''"
    ).fetchone()[0]


# need embeddings, computed once and kept in memory


def build_need_embeddings(needs: list, model: SentenceTransformer) -> np.ndarray:
    """
    Embed all needs; returns float32 array of shape (N, dim), L2-normalized
    so that dot-product == cosine similarity.
    """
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
    print(f"  Need matrix: {embs.shape}  ({embs.nbytes / 1024:.0f} KB)")
    return embs


# LLM query generation


def generate_queries(client: anthropic.Anthropic, need: dict) -> list[str]:
    reqs = need.get("functional_requirements") or []
    constraints = need.get("hard_constraints") or []
    req_text = "\n".join(f"- {r}" for r in reqs[:10]) or "(none listed)"
    con_text = "\n".join(f"- {c}" for c in constraints[:8]) or "(none listed)"

    user_msg = QUERY_GEN_USER.format(
        n=QUERIES_PER_NEED,
        title=need.get("title", ""),
        requirements=req_text,
        constraints=con_text,
    )

    for attempt in range(3):
        try:
            resp = client.messages.create(
                model=HAIKU_MODEL,
                max_tokens=512,
                temperature=0.3,
                system=QUERY_GEN_SYSTEM,
                messages=[{"role": "user", "content": user_msg}],
            )
            text = resp.content[0].text.strip()
            try:
                queries = json.loads(text)
                if isinstance(queries, list):
                    return [str(q).strip() for q in queries if q][:QUERIES_PER_NEED]
            except json.JSONDecodeError:
                pass
            match = re.search(r"\[[\s\S]+?\]", text)
            if match:
                queries = json.loads(match.group(0))
                if isinstance(queries, list):
                    return [str(q).strip() for q in queries if q][:QUERIES_PER_NEED]
            print(f"    [query-gen] Could not parse: {text[:200]}")
            return []
        except anthropic.RateLimitError:
            wait = 8 * (attempt + 1)
            print(f"    [query-gen] Rate limited. Waiting {wait}s...")
            time.sleep(wait)
        except Exception as e:
            print(f"    [query-gen] Error (attempt {attempt + 1}): {e}")
            time.sleep(5)
    return []


# ODP API


def fetch_odp_page(query: str, offset: int, limit: int = ODP_PAGE_SIZE) -> dict:
    payload = {
        "q": query,
        "filters": [
            {
                "name": "applicationMetaData.applicationStatusDescriptionText",
                "value": ["Patented Case"],
            }
        ],
        "rangeFilters": [
            {
                "field": "applicationMetaData.grantDate",
                "valueFrom": DATE_FROM,
                "valueTo": DATE_TO,
            }
        ],
        "fields": [
            "applicationNumberText",
            "applicationMetaData.inventionTitle",
            "applicationMetaData.grantDate",
            "applicationMetaData.applicationStatusDescriptionText",
            "applicationMetaData.patentNumber",
        ],
        "pagination": {"offset": offset, "limit": limit},
    }
    for attempt in range(3):
        try:
            resp = requests.post(ODP_URL, headers=ODP_HEADERS, json=payload, timeout=30)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                wait = 10 * (attempt + 1)
                print(f"    ODP rate limited. Waiting {wait}s...")
                time.sleep(wait)
                continue
            print(f"    ODP HTTP {resp.status_code}")
            return {}
        except requests.RequestException as e:
            print(f"    ODP error (attempt {attempt + 1}): {e}")
            time.sleep(5)
    return {}


def parse_odp_results(data: dict) -> tuple[int, list[dict]]:
    total = data.get("count", 0)
    patents = []
    for item in data.get("patentFileWrapperDataBag", []):
        meta = item.get("applicationMetaData", {})
        patent_number = meta.get("patentNumber", "").strip()
        if not patent_number:
            continue
        patents.append(
            {
                "patent_id": patent_number,
                "app_number": item.get("applicationNumberText", ""),
                "title": meta.get("inventionTitle", ""),
                "grant_date": meta.get("grantDate", ""),
                "raw_json": json.dumps(item),
            }
        )
    return total, patents


# Abstract fetcher, cache-first, Google Patents fallback
# Claims are never fetched during corpus building (fetched on-demand at Tier 2)


def fetch_abstract(
    patent_id: str, conn: sqlite3.Connection, grant_date: str = ""
) -> str:
    """Returns the abstract for patent_id from the patent_full_text cache, or else from
    Google Patents. A fetched abstract is written to the cache on its own, without
    claims.
    """
    cached = patent_cache.get_cached_abstract(conn, patent_id)
    if cached:
        return cached

    # 2. patents table (already populated from prior expansion)
    row = conn.execute(
        "SELECT abstract FROM patents WHERE patent_id = ?", (patent_id,)
    ).fetchone()
    if row and row[0]:
        patent_cache.store_full_text(
            conn,
            patent_id,
            abstract=row[0],
            grant_date=grant_date,
            source="patents_table",
        )
        return row[0]

    # 3. Google Patents, abstract-only scrape (fast path, no claims)
    url = f"https://patents.google.com/patent/US{patent_id}/en"
    try:
        time.sleep(GOOGLE_DELAY)
        resp = requests.get(url, headers=SCRAPER_HEADERS, timeout=15)
        if resp.status_code != 200:
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        tag = soup.find("meta", {"name": "DC.description"})
        abstract = tag["content"].strip() if tag and tag.get("content") else ""
        if abstract:
            patent_cache.store_full_text(
                conn,
                patent_id,
                abstract=abstract,
                grant_date=grant_date,
                source="google_patents",
            )
        return abstract
    except Exception:
        return ""


# Core batch processor


def process_batch(
    conn: sqlite3.Connection,
    batch: list[dict],
    need_id: str,
    model: SentenceTransformer,
    need_embs: np.ndarray,
    ckpt: dict,
) -> tuple[int, int, int]:
    """
    Embed a batch of up to BATCH_SIZE patents, score against all needs,
    store those scoring >= SCORE_THRESHOLD, discard the rest.

    RAM is checked at entry: pauses at RAM_PAUSE_PCT, exits cleanly at RAM_EXIT_PCT.

    Returns (stored, skipped_no_abstract, filtered_below_threshold).
    """
    ram = get_ram_pct()
    if ram >= RAM_EXIT_PCT:
        print(
            f"  [RAM] {ram:.1f}% >= {RAM_EXIT_PCT}% — saving checkpoint and exiting cleanly."
        )
        save_checkpoint(ckpt)
        raise SystemExit(f"RAM limit reached ({ram:.1f}%)")
    if ram >= RAM_PAUSE_PCT:
        print(f"  [RAM] {ram:.1f}% — pausing until below {RAM_PAUSE_PCT - 5}%")
        wait_for_ram(RAM_PAUSE_PCT - 5, label="RAM cooldown before batch")

    new_batch = [p for p in batch if not patent_exists(conn, p["patent_id"])]
    if not new_batch:
        return 0, 0, 0

    # abstracts only; claims are fetched later, when a step needs them
    valid: list[dict] = []
    skipped_no_abstract = 0
    for p in new_batch:
        abstract = fetch_abstract(p["patent_id"], conn, p.get("grant_date", ""))
        if not abstract:
            skipped_no_abstract += 1
            continue
        p["abstract"] = abstract
        valid.append(p)

    if not valid:
        return 0, skipped_no_abstract, 0

    texts = [f"{p['title'] or ''}. {p['abstract']}".strip() for p in valid]
    embs = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        device="cpu",
        show_progress_bar=False,
    )  # shape (B, dim), L2-normalized

    scores = embs @ need_embs.T  # (B, N_needs) cosine similarities
    max_scores = scores.max(axis=1)  # (B,), best match across all needs

    del embs, scores
    gc.collect()

    stored = 0
    filtered = 0
    for i, p in enumerate(valid):
        if max_scores[i] >= SCORE_THRESHOLD:
            is_new = store_patent(
                conn,
                p["patent_id"],
                p["app_number"],
                p["title"],
                p["abstract"],
                p["grant_date"],
                need_id,
                p["raw_json"],
            )
            if is_new:
                stored += 1
        else:
            filtered += 1

    del max_scores
    gc.collect()

    return stored, skipped_no_abstract, filtered


# Per-query fetch loop (v3: accumulates batches, checkpoints after each)


def fetch_query_v3(
    conn: sqlite3.Connection,
    need_id: str,
    query: str,
    query_idx: int,
    model: SentenceTransformer,
    need_embs: np.ndarray,
    ckpt: dict,
) -> tuple[int, int, int]:
    """
    Paginate through ODP results for one query, processing in BATCH_SIZE chunks.
    Saves checkpoint after every batch.
    Returns (total_stored, total_skipped_no_abstract, total_filtered).
    """
    prog_key = f"{need_id}::{query_idx}"
    in_prog = ckpt.setdefault("in_progress", {})
    state = in_prog.get(prog_key, {})

    offset = state.get("offset", 0)
    total_stored = state.get("stored", 0)
    total_skipped = state.get("skipped", 0)
    total_filtered = state.get("filtered", 0)

    if offset > 0:
        print(f"      Resuming at offset={offset}  ({total_stored} stored so far)")

    batch_buffer: list[dict] = []

    while offset < MAX_FETCH_PER_QUERY:
        to_fetch = min(ODP_PAGE_SIZE, MAX_FETCH_PER_QUERY - offset)
        data = fetch_odp_page(query, offset, to_fetch)
        if not data:
            break

        total_available, patents = parse_odp_results(data)
        if not patents:
            break

        batch_buffer.extend(patents)
        offset += len(patents)

        exhausted = offset >= min(total_available, MAX_FETCH_PER_QUERY)

        # Process when batch is full or the query source is exhausted
        if len(batch_buffer) >= BATCH_SIZE or exhausted:
            if batch_buffer:
                s, sk, f = process_batch(
                    conn, batch_buffer, need_id, model, need_embs, ckpt
                )
                total_stored += s
                total_skipped += sk
                total_filtered += f
                batch_buffer = []
                gc.collect()

                in_prog[prog_key] = {
                    "offset": offset,
                    "stored": total_stored,
                    "skipped": total_skipped,
                    "filtered": total_filtered,
                }
                save_checkpoint(ckpt)

                print(
                    f"      batch: stored={s}  filtered={f}  skipped={sk}  "
                    f"offset={offset}/{min(total_available, MAX_FETCH_PER_QUERY)}  "
                    f"corpus={corpus_size(conn):,}"
                )

        if exhausted:
            break

    if batch_buffer:
        s, sk, f = process_batch(conn, batch_buffer, need_id, model, need_embs, ckpt)
        total_stored += s
        total_skipped += sk
        total_filtered += f
        gc.collect()
        in_prog[prog_key] = {
            "offset": offset,
            "stored": total_stored,
            "skipped": total_skipped,
            "filtered": total_filtered,
        }
        save_checkpoint(ckpt)

    in_prog.pop(prog_key, None)
    save_checkpoint(ckpt)

    return total_stored, total_skipped, total_filtered


# Checkpoint (auto-migrates from v2 on first run)


def load_checkpoint() -> dict:
    CHECKPOINT_PATH.parent.mkdir(exist_ok=True)
    if CHECKPOINT_PATH.exists():
        try:
            return json.loads(CHECKPOINT_PATH.read_text())
        except (OSError, ValueError):
            pass

    # First run: seed completed_needs + queries from v2 checkpoint if present
    ckpt: dict = {
        "completed_needs": [],
        "queries_generated": {},
        "in_progress": {},
        "need_stats": {},
    }
    if V2_CHECKPOINT.exists():
        try:
            v2 = json.loads(V2_CHECKPOINT.read_text())
            ckpt["completed_needs"] = list(v2.get("completed_needs", []))
            ckpt["queries_generated"] = dict(v2.get("queries_generated", {}))
            print(
                f"  [v3 init] Seeded from v2 checkpoint: "
                f"{len(ckpt['completed_needs'])} needs already completed, "
                f"{len(ckpt['queries_generated'])} query sets cached"
            )
        except (OSError, ValueError, AttributeError, TypeError) as e:
            print(f"  [v3 init] Could not migrate v2 checkpoint: {e}")

    return ckpt


def save_checkpoint(ckpt: dict) -> None:
    CHECKPOINT_PATH.write_text(json.dumps(ckpt, indent=2))


def clear_checkpoint() -> None:
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
    print("Expander v3 checkpoint cleared.")


def print_status(ckpt: dict, conn: sqlite3.Connection) -> None:
    completed = ckpt.get("completed_needs", [])
    need_stats = ckpt.get("need_stats", {})
    ram = get_ram_pct()

    print(f"\nCorpus size     : {corpus_size(conn):,} patents with abstracts")
    print(f"Needs completed : {len(completed)}")
    print(f"RAM pressure    : {ram:.1f}%")
    print(f"Score threshold : {SCORE_THRESHOLD}")

    if need_stats:
        total_new = sum(v.get("new_patents", 0) for v in need_stats.values())
        total_filt = sum(v.get("filtered", 0) for v in need_stats.values())
        print(f"Total stored    : {total_new:,}")
        print(f"Total filtered  : {total_filt:,} (scored < {SCORE_THRESHOLD})")
        print(f"\n{'Need':<16} {'Stored':>7} {'Filtered':>9}  Top query")
        print("─" * 72)
        for nid, s in need_stats.items():
            qs = s.get("queries", [])
            print(
                f"{nid:<16} {s.get('new_patents', 0):>7} "
                f"{s.get('filtered', 0):>9}  "
                f"{qs[0][:35] if qs else ''}"
            )

    in_prog = ckpt.get("in_progress", {})
    if in_prog:
        print("\nIn progress:")
        for k, v in in_prog.items():
            print(f"  {k}: offset={v['offset']} stored={v['stored']}")


# Main expansion loop


def run_expansion(
    client: anthropic.Anthropic,
    conn: sqlite3.Connection,
    ckpt: dict,
    model: SentenceTransformer,
    need_embs: np.ndarray,
    needs: list,
) -> dict:
    completed = set(ckpt.get("completed_needs", []))
    remaining = [n for n in needs if n["need_id"] not in completed]

    print(f"\nNeeds total      : {len(needs)}")
    print(f"Already done     : {len(completed)}")
    print(f"Remaining        : {len(remaining)}")
    print(f"Score threshold  : {SCORE_THRESHOLD}")
    print(f"Max ODP/query    : {MAX_FETCH_PER_QUERY}")
    print(f"Batch size       : {BATCH_SIZE}")
    print(f"Date range       : {DATE_FROM} – {DATE_TO}\n")

    total_new = 0
    run_stats: dict = {}

    for i, need in enumerate(remaining, 1):
        nid = need["need_id"]
        print(f"[{i}/{len(remaining)}] {nid} — {need.get('title', '')[:60]}")

        # RAM check before each need
        ram = get_ram_pct()
        print(f"  RAM: {ram:.1f}%")
        if ram >= RAM_EXIT_PCT:
            print(f"  RAM at {ram:.1f}% — saving checkpoint and exiting before {nid}")
            save_checkpoint(ckpt)
            break
        if ram >= RAM_PAUSE_PCT:
            wait_for_ram(RAM_PAUSE_PCT - 5, label=f"before {nid}")

        if nid in ckpt.get("queries_generated", {}):
            queries = ckpt["queries_generated"][nid]
            print(f"  Queries (cached): {queries}")
        else:
            queries = generate_queries(client, need)
            if not queries:
                print(f"  Query generation failed — skipping {nid}")
                ckpt.setdefault("completed_needs", []).append(nid)
                save_checkpoint(ckpt)
                continue
            ckpt.setdefault("queries_generated", {})[nid] = queries
            save_checkpoint(ckpt)
            print("  Generated queries:")
            for q in queries:
                print(f"    - {q}")

        need_new = 0
        need_skipped = 0
        need_filtered = 0

        for qi, query in enumerate(queries):
            print(f"  Query {qi + 1}/{len(queries)}: '{query}'")
            new, skipped, filtered = fetch_query_v3(
                conn, nid, query, qi, model, need_embs, ckpt
            )
            need_new += new
            need_skipped += skipped
            need_filtered += filtered
            print(
                f"    → stored={new}  filtered={filtered}  skipped={skipped}  "
                f"corpus={corpus_size(conn):,}"
            )

        total_new += need_new
        run_stats[nid] = {
            "queries": queries,
            "new_patents": need_new,
            "skipped": need_skipped,
            "filtered": need_filtered,
        }
        ckpt["need_stats"][nid] = run_stats[nid]
        ckpt.setdefault("completed_needs", []).append(nid)
        save_checkpoint(ckpt)
        print(f"  {nid} done — {need_new} stored, {need_filtered} filtered out\n")

    return run_stats


# FAISS index rebuild (streamed encoding to avoid RAM spike)


def rebuild_indices(conn: sqlite3.Connection) -> None:
    print(f"\n{'=' * 60}")
    print("Rebuilding FAISS + BM25 indices...")
    print(f"{'=' * 60}\n")

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import faiss
    import torch

    torch.backends.mps.is_available = lambda: False
    torch.backends.mps.is_built = lambda: False
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass

    cursor = conn.cursor()
    cursor.execute(
        "SELECT patent_id, title, abstract FROM patents "
        "WHERE abstract IS NOT NULL AND abstract != '' ORDER BY rowid"
    )
    rows = cursor.fetchall()
    print(f"  Corpus: {len(rows):,} patents")

    ids = [r[0] for r in rows]
    texts = [f"{r[1] or ''}. {r[2] or ''}".strip() for r in rows]

    print(f"  Loading {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    print("  Embedding corpus (batch_size=16)...")
    n = len(texts)
    all_embeddings = []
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
    print(f"  Building IndexFlatIP (dim={dim})...")
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, "patents.faiss")
    with open("patent_ids.json", "w") as f:
        json.dump(ids, f)
    print(f"  Saved patents.faiss ({index.ntotal:,} vectors) and patent_ids.json\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAM-safe corpus expansion v3")
    parser.add_argument(
        "--clear", action="store_true", help="Clear v3 checkpoint and restart"
    )
    parser.add_argument("--status", action="store_true", help="Print status and exit")
    parser.add_argument(
        "--no-rebuild", action="store_true", help="Skip FAISS rebuild after fetching"
    )
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key and not args.status:
        print("ERROR: ANTHROPIC_API_KEY not set.")
        print("Run as:  ANTHROPIC_API_KEY=sk-ant-... python corpus_expander_v3.py")
        return

    conn = get_db()

    if args.clear:
        clear_checkpoint()

    ckpt = load_checkpoint()

    if args.status:
        print_status(ckpt, conn)
        conn.close()
        return

    with open(NEEDS_PATH) as f:
        needs = json.load(f)

    # Load embedding model once, kept in RAM for the entire run
    print(f"\nLoading {EMBEDDING_MODEL}...")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import torch

    torch.backends.mps.is_available = lambda: False
    torch.backends.mps.is_built = lambda: False
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass

    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    # need embeddings are small (tens of KB) and kept for the whole run
    print("Pre-embedding WHO needs...")
    need_embs = build_need_embeddings(needs, model)

    client = anthropic.Anthropic(api_key=api_key)

    print("\nStarting RAM-safe corpus expansion v3")
    print(f"Current corpus : {corpus_size(conn):,} patents")
    print(f"Current RAM    : {get_ram_pct():.1f}%")

    try:
        run_stats = run_expansion(client, conn, ckpt, model, need_embs, needs)
    except KeyboardInterrupt:
        print("\n\nInterrupted — checkpoint saved. Resume by re-running.")
        conn.close()
        return
    except SystemExit as e:
        print(f"\nClean exit: {e}")
        conn.close()
        return

    total_new = sum(s.get("new_patents", 0) for s in run_stats.values())
    total_filtered = sum(s.get("filtered", 0) for s in run_stats.values())
    final_size = corpus_size(conn)

    print(f"\n{'=' * 60}")
    print("EXPANSION COMPLETE")
    print(f"{'=' * 60}")
    print(f"\n{'Need':<16} {'Stored':>7} {'Filtered':>9}  Top query")
    print("─" * 72)
    for nid, s in sorted(run_stats.items()):
        qs = s.get("queries", [])
        print(
            f"{nid:<16} {s.get('new_patents', 0):>7} "
            f"{s.get('filtered', 0):>9}  "
            f"{qs[0][:35] if qs else ''}"
        )
    print("─" * 72)
    print(f"{'TOTAL':<16} {total_new:>7} {total_filtered:>9}")
    print(f"\nFinal corpus: {final_size:,} patents")
    print(f"{'=' * 60}\n")

    conn.close()

    if not args.no_rebuild:
        conn2 = get_db()
        rebuild_indices(conn2)
        conn2.close()
        print(
            "Done. Run:  python step10_runner.py --clear-checkpoint --live --no-modifications"
        )


if __name__ == "__main__":
    main()
