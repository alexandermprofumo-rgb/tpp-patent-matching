"""Fetches 200 patents from unrelated fields to serve as negative controls when
validating the pipeline.

Fifty each come from semiconductor transistor fabrication, automotive fuel injection,
textile fiber manufacturing and building construction materials, stored with
keyword_group set to negative_control. With --dry-run it prints the counts without
fetching.

    python fetch_negative_controls.py [--dry-run]
"""

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

DB_PATH = Path("patents.db")
CHECKPOINT_PATH = Path("outputs/negative_control_checkpoint.json")

ODP_URL = "https://api.uspto.gov/api/v1/patent/applications/search"
ODP_KEY = os.environ.get("USPTO_API_KEY", "ngaphllluundclioykdwbmutnrgubv")
ODP_HEADERS = {"X-API-KEY": ODP_KEY, "Content-Type": "application/json"}
ODP_PAGE_SIZE = 25
DATE_FROM = "2001-01-01"
DATE_TO = "2004-12-31"

GOOGLE_DELAY = 0.8

SCRAPER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

NEGATIVE_CONTROL_QUERIES = [
    ("semiconductor transistor fabrication", 50),
    ("automotive fuel injection system", 50),
    ("textile fiber manufacturing", 50),
    ("building construction material", 50),
]

KEYWORD_GROUP = "negative_control"


# DB helpers (mirror corpus_expander.py, same schema)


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
    conn.commit()
    return conn


def store_patent(
    conn, patent_id, app_number, title, abstract, grant_date, raw_json
) -> bool:
    cursor = conn.execute(
        """INSERT OR IGNORE INTO patents
           (patent_id, app_number, title, abstract, grant_date, keyword_group, raw_json)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (patent_id, app_number, title, abstract, grant_date, KEYWORD_GROUP, raw_json),
    )
    conn.commit()
    return cursor.rowcount > 0


# ODP + Google Patents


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
            print(f"    ODP request error (attempt {attempt + 1}): {e}")
            time.sleep(5)
    return {}


def parse_odp_results(data: dict) -> tuple[int, list[dict]]:
    total = data.get("count", 0)
    raw_list = data.get("patentFileWrapperDataBag", [])
    patents = []
    for item in raw_list:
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


def fetch_abstract(patent_id: str) -> str:
    url = f"https://patents.google.com/patent/US{patent_id}/en"
    try:
        time.sleep(GOOGLE_DELAY)
        resp = requests.get(url, headers=SCRAPER_HEADERS, timeout=15)
        if resp.status_code != 200:
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        tag = soup.find("meta", {"name": "DC.description"})
        if tag and tag.get("content"):
            return tag["content"].strip()
        return ""
    except Exception:
        return ""


def load_checkpoint() -> dict:
    CHECKPOINT_PATH.parent.mkdir(exist_ok=True)
    if CHECKPOINT_PATH.exists():
        try:
            return json.loads(CHECKPOINT_PATH.read_text())
        except (OSError, ValueError):
            pass
    return {"completed": [], "in_progress": {}}


def save_checkpoint(ckpt: dict) -> None:
    CHECKPOINT_PATH.write_text(json.dumps(ckpt, indent=2))


def fetch_group(conn, query: str, cap: int, ckpt: dict) -> tuple[int, int]:
    key = query  # use query string as checkpoint key
    in_prog = ckpt.setdefault("in_progress", {})

    offset = in_prog.get(key, {}).get("offset", 0)
    stored = in_prog.get(key, {}).get("stored", 0)
    skipped = in_prog.get(key, {}).get("skipped", 0)

    if offset > 0:
        print(f"  Resuming at offset={offset} ({stored} stored so far)")

    while stored < cap:
        to_fetch = min(ODP_PAGE_SIZE, cap - stored)
        data = fetch_odp_page(query, offset, to_fetch)
        if not data:
            break

        total_available, patents = parse_odp_results(data)
        if not patents:
            break

        for p in patents:
            if stored >= cap:
                break
            abstract = fetch_abstract(p["patent_id"])
            if not abstract:
                skipped += 1
                continue
            is_new = store_patent(
                conn,
                p["patent_id"],
                p["app_number"],
                p["title"],
                abstract,
                p["grant_date"],
                p["raw_json"],
            )
            if is_new:
                stored += 1
                if stored % 10 == 0 or stored == cap:
                    print(f"    stored={stored}/{cap}  skipped={skipped}")

        offset += len(patents)
        in_prog[key] = {"offset": offset, "stored": stored, "skipped": skipped}
        save_checkpoint(ckpt)

        if offset >= total_available:
            break

    ckpt["completed"].append(key)
    in_prog.pop(key, None)
    save_checkpoint(ckpt)

    return stored, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Query ODP for counts only, do not store patents",
    )
    args = parser.parse_args()

    conn = get_db()

    existing = conn.execute(
        "SELECT COUNT(*) FROM patents WHERE keyword_group = ?", (KEYWORD_GROUP,)
    ).fetchone()[0]
    print(f"Existing negative control patents in DB: {existing}")

    if args.dry_run:
        print("\nDry-run: checking ODP result counts only...\n")
        for query, cap in NEGATIVE_CONTROL_QUERIES:
            data = fetch_odp_page(query, 0, 1)
            total = data.get("count", "ERROR")
            print(f"  '{query}' → {total} total ODP results (want {cap})")
        conn.close()
        return

    ckpt = load_checkpoint()
    completed = set(ckpt.get("completed", []))

    print(
        f"\nFetching negative controls ({len(NEGATIVE_CONTROL_QUERIES)} queries × 50 patents)\n"
    )

    total_stored = 0
    total_skipped = 0

    try:
        for i, (query, cap) in enumerate(NEGATIVE_CONTROL_QUERIES, 1):
            if query in completed:
                print(f"[{i}/4] SKIP (already done): '{query}'")
                continue
            print(f"[{i}/4] '{query}' — target={cap}")
            stored, skipped = fetch_group(conn, query, cap, ckpt)
            total_stored += stored
            total_skipped += skipped
            print(f"  → stored={stored}  skipped={skipped}\n")

    except KeyboardInterrupt:
        print("\nInterrupted — checkpoint saved. Re-run to resume.")

    finally:
        final = conn.execute(
            "SELECT COUNT(*) FROM patents WHERE keyword_group = ?", (KEYWORD_GROUP,)
        ).fetchone()[0]
        print(f"\nNegative control patents in DB: {final}")
        print(
            f"New this run: stored={total_stored}  skipped_no_abstract={total_skipped}"
        )
        conn.close()


if __name__ == "__main__":
    main()
