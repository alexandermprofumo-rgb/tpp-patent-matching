"""Expands the corpus from the USPTO using the queries already in
outputs/lens_query_plan.json, with no model calls.

The query terms become USPTO keyword queries, and expired patents not already in
patents.db are added.

    python lens_free_expander.py [--status | --needs CEPI-TPP-001 MMV-TPP-001]
"""

import argparse
import json
import re
import sqlite3
import subprocess
import time
from pathlib import Path

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

DB_PATH = Path("patents.db")
NEEDS_PATH = Path("who_tpp_needs_expanded.json")
PLAN_PATH = Path("outputs/lens_query_plan.json")
CHECKPOINT_PATH = Path("outputs/lens_free_checkpoint.json")

ODP_URL = "https://api.uspto.gov/api/v1/patent/applications/search"
ODP_KEY = "ngaphllluundclioykdwbmutnrgubv"
ODP_HEADERS = {"X-API-KEY": ODP_KEY, "Content-Type": "application/json"}
ODP_PAGE_SIZE = 25
MAX_FETCH = 100  # per query

SCORE_THRESHOLD = 0.28  # cosine sim cutoff
EMBEDDING_MODEL = "all-mpnet-base-v2"
RAM_PAUSE_PCT = 80.0
RAM_PAUSE_WAIT = 30

# Expiry: patents filed 1982-2004 and granted before 2024 are expired
# ODP filter: filing date range
YEAR_FROM = "1982"
YEAR_TO = "2004"


# RAM monitor (macOS)
def get_ram_pct() -> float:
    try:
        total = int(
            subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
            ).stdout.strip()
        )
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True)
        page_size = 4096
        m = re.search(r"page size of (\d+) bytes", vm.stdout)
        if m:
            page_size = int(m.group(1))
        stats = {}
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
        return max(0.0, min(100.0, (1.0 - (free + inactive) / total) * 100.0))
    except Exception:
        return 0.0


def wait_for_ram():
    while True:
        pct = get_ram_pct()
        if pct < RAM_PAUSE_PCT:
            return
        print(f"  [RAM] {pct:.1f}% — waiting {RAM_PAUSE_WAIT}s...")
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
        )""")
    conn.commit()
    return conn


def patent_exists(conn, pid):
    return (
        conn.execute("SELECT 1 FROM patents WHERE patent_id=?", (pid,)).fetchone()
        is not None
    )


def store_patent(conn, pid, app_no, title, abstract, grant_date, kw_group, raw):
    cur = conn.execute(
        "INSERT OR IGNORE INTO patents (patent_id,app_number,title,abstract,grant_date,keyword_group,raw_json) VALUES(?,?,?,?,?,?,?)",
        (pid, app_no, title, abstract, grant_date, kw_group, json.dumps(raw)),
    )
    conn.commit()
    return cur.rowcount > 0


def corpus_size(conn):
    return conn.execute(
        "SELECT COUNT(*) FROM patents WHERE abstract IS NOT NULL AND abstract!=''"
    ).fetchone()[0]


def load_checkpoint():
    if CHECKPOINT_PATH.exists():
        return json.loads(CHECKPOINT_PATH.read_text())
    return {"completed_needs": [], "total_added": 0}


def save_checkpoint(cp):
    CHECKPOINT_PATH.write_text(json.dumps(cp, indent=2))


# Lens query plan turned into keyword strings
def extract_query_strings(lens_query: dict) -> list[str]:
    """
    Convert Lens API query format (must/should match fields) into simple
    keyword strings suitable for USPTO ODP full-text search.
    Returns one string per query entry (must terms joined, should added).
    """
    terms = []
    for clause in lens_query.get("must", []):
        if "match" in clause:
            for _field, val in clause["match"].items():
                if isinstance(val, str):
                    terms.append(val)
    should_terms = []
    for clause in lens_query.get("should", []):
        if "match" in clause:
            for _field, val in clause["match"].items():
                if isinstance(val, str):
                    should_terms.append(val)
    # Build one keyword string: must terms + up to 3 should terms
    all_terms = terms + should_terms[:3]
    seen = set()
    deduped = []
    for t in all_terms:
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            deduped.append(t)
    return deduped  # caller joins as needed


# USPTO ODP search
def fetch_odp_page(query: str, offset: int, limit: int = ODP_PAGE_SIZE) -> dict:
    payload = {
        "searchText": query,
        "dateRangeData": {
            "filingDateFrom": f"{YEAR_FROM}-01-01",
            "filingDateTo": f"{YEAR_TO}-12-31",
        },
        "start": offset,
        "rows": limit,
    }
    for attempt in range(4):
        try:
            resp = requests.post(ODP_URL, headers=ODP_HEADERS, json=payload, timeout=30)
            if resp.status_code == 429:
                wait = 60 * (attempt + 1)
                print(f"    Rate limited — waiting {wait}s...")
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                print(f"    ODP HTTP {resp.status_code}")
                return {}
            return resp.json()
        except Exception as e:
            print(f"    ODP error ({attempt + 1}): {e}")
            time.sleep(10 * (attempt + 1))
    return {}


def parse_odp_patent(hit: dict) -> dict | None:
    """Extract fields from an ODP hit dict."""
    pid = (hit.get("patentNumber") or "").strip()
    if not pid:
        return None
    return {
        "patent_id": pid,
        "app_number": hit.get("applicationNumber", ""),
        "title": (hit.get("inventionTitle") or ""),
        "abstract": (hit.get("abstractText") or ""),
        "grant_date": (hit.get("grantDate") or hit.get("patentIssueDate") or ""),
        "raw": hit,
    }


def search_odp(query_str: str, need_id: str) -> list[dict]:
    """Paginate ODP for a keyword query, return list of patent dicts."""
    results = []
    offset = 0
    while offset < MAX_FETCH:
        data = fetch_odp_page(query_str, offset)
        hits = data.get("patents") or data.get("patentFileWrapperDataBag") or []
        if not hits:
            hits = data.get("results") or []
        if not hits:
            break
        for h in hits:
            p = parse_odp_patent(h)
            if p and p["abstract"]:
                results.append(p)
        if len(hits) < ODP_PAGE_SIZE:
            break
        offset += len(hits)
        time.sleep(0.5)
    return results


# Embedding & filtering
def embed_texts(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    vecs = model.encode(
        texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
    )
    return vecs.astype(np.float32)


def build_need_text(need: dict) -> str:
    title = need.get("title", "")
    reqs = need.get("functional_requirements", [])[:6]
    req_t = "; ".join(str(r) for r in reqs) if reqs else ""
    desc = (need.get("plain_description") or "")[:200]
    return f"{title}. {req_t} {desc}".strip()


# Main per-need expansion
def expand_need(
    need: dict,
    plan_entry: dict,
    model: SentenceTransformer,
    conn: sqlite3.Connection,
    need_vec: np.ndarray,
) -> int:
    need_id = need["need_id"]
    added = 0
    queries = plan_entry.get("queries", [])
    print(f"  {len(queries)} queries defined in plan")

    seen_ids = set()
    candidates = []

    for q in queries:
        kw_terms = extract_query_strings(q.get("lens_query", {}))
        if not kw_terms:
            continue
        query_str = " ".join(kw_terms[:6])  # ODP works best with ≤6 terms
        print(f"    → ODP: {query_str[:80]}")
        hits = search_odp(query_str, need_id)
        print(f"       {len(hits)} hits")
        for h in hits:
            pid = h["patent_id"]
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            candidates.append(h)
        time.sleep(0.8)

    if not candidates:
        print(f"  No candidates for {need_id}")
        return 0

    # Embed abstracts and filter by cosine similarity
    abstracts = [c["abstract"][:400] for c in candidates]
    wait_for_ram()
    cand_vecs = embed_texts(abstracts, model)
    scores = cand_vecs @ need_vec  # cosine similarities (both L2-normalized)

    for _i, (cand, score) in enumerate(zip(candidates, scores)):
        if score < SCORE_THRESHOLD:
            continue
        pid = cand["patent_id"]
        if patent_exists(conn, pid):
            continue
        ok = store_patent(
            conn,
            pid,
            cand["app_number"],
            cand["title"],
            cand["abstract"],
            cand["grant_date"],
            need_id,
            cand["raw"],
        )
        if ok:
            added += 1
            print(f"    + {pid} score={score:.3f} — {cand['title'][:60]}")

    return added


# CLI
def cmd_status(plan, cp):
    done = set(cp["completed_needs"])
    total = len(plan["queries_by_need"])
    print(f"Completed: {len(done)}/{total}")
    remaining = [
        e["need_id"] for e in plan["queries_by_need"] if e["need_id"] not in done
    ]
    print(f"Remaining: {remaining}")
    print(f"Total patents added by this script: {cp.get('total_added', 0)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--needs", nargs="*", help="Specific need IDs to process")
    args = parser.parse_args()

    plan = json.loads(PLAN_PATH.read_text())
    cp = load_checkpoint()

    if args.status:
        cmd_status(plan, cp)
        return

    needs_list = json.loads(NEEDS_PATH.read_text())
    need_map = {n["need_id"]: n for n in needs_list}
    plan_map = {e["need_id"]: e for e in plan["queries_by_need"]}

    done = set(cp["completed_needs"])

    # Determine which needs to process
    if args.needs:
        to_process = [nid for nid in args.needs if nid in plan_map]
    else:
        to_process = [
            e["need_id"] for e in plan["queries_by_need"] if e["need_id"] not in done
        ]

    if not to_process:
        print("Nothing to process.")
        cmd_status(plan, cp)
        return

    print(f"Loading embedding model {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    conn = get_db()

    total_added = 0
    for i, need_id in enumerate(to_process, 1):
        need = need_map.get(need_id)
        plan_entry = plan_map.get(need_id)
        if not need or not plan_entry:
            print(f"[{i}/{len(to_process)}] {need_id} — not in needs/plan, skipping")
            done.add(need_id)
            cp["completed_needs"] = sorted(done)
            save_checkpoint(cp)
            continue

        print(f"\n[{i}/{len(to_process)}] {need_id} — {need['title'][:60]}")
        print(f"  Corpus size: {corpus_size(conn)}")

        need_text = build_need_text(need)
        need_vec = embed_texts([need_text], model)[0]

        wait_for_ram()
        added = expand_need(need, plan_entry, model, conn, need_vec)
        total_added += added
        cp["total_added"] = cp.get("total_added", 0) + added

        done.add(need_id)
        cp["completed_needs"] = sorted(done)
        save_checkpoint(cp)
        print(f"  Added {added} new patents. Total this run: {total_added}")
        time.sleep(1.0)

    conn.close()
    print(f"\nDone. Total new patents: {total_added}")
    print("Final corpus size: ", end="")
    conn2 = get_db()
    print(corpus_size(conn2))
    conn2.close()


if __name__ == "__main__":
    main()
