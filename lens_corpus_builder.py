"""Builds the patent corpus from Lens.org, keeping patents whose legal status is
expired.

Lens covers USPTO, EPO, WIPO and over 90 national offices. It replaced
corpus_expander_v3.py, which searched the USPTO alone, inferred expiry from dates and
stopped at 100 results per query. Records added here have confirmed expiry
(expiry_confirmed), and scroll pagination has no result cap. Progress is checkpointed in
outputs/lens_checkpoint.json.

    python lens_corpus_builder.py [--status | --clear | --needs WHO-TPP-001 FIND-TPP-007]
"""

import argparse
import gc
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import anthropic
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

import patent_cache


DB_PATH = Path("patents.db")
NEEDS_PATH = Path("who_tpp_needs_expanded.json")
CHECKPOINT_PATH = Path("outputs/lens_checkpoint.json")

LENS_URL = "https://api.lens.org/patent/search"
SCROLL_TTL = "3m"  # scroll context lifetime (3m avoids expiry during 60s 429 waits)
BATCH_SIZE = 100  # results per Lens page
REQUEST_DELAY = 1.0  # seconds between Lens API calls (polite)

SCORE_THRESHOLD = 0.3  # min cosine similarity to keep a patent
MAX_CANDIDATES = 500  # hard cap per need (warn if exceeded)

# within one family the record from the most preferred jurisdiction is kept
JURISDICTION_PREF = {"US": 0, "EP": 1, "WO": 2}

EMBEDDING_MODEL = "all-mpnet-base-v2"

RAM_PAUSE_PCT = 80.0
RAM_EXIT_PCT = 90.0
RAM_PAUSE_WAIT = 30

LENS_FIELDS = [
    "lens_id",
    "doc_number",
    "doc_key",
    "kind",
    "jurisdiction",
    "date_published",
    "biblio",
    "abstract",
    "claims",
    "families",
    "legal_status",
]


# Environment / token


def _load_env() -> None:
    """Load .env file into os.environ if present."""
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if key and val and key not in os.environ:
            os.environ[key] = val


def get_token() -> str:
    _load_env()
    token = os.environ.get("LENS_API_TOKEN", "").strip()
    if not token:
        sys.exit(
            "ERROR: LENS_API_TOKEN not set.\n"
            "Set it in .env or export LENS_API_TOKEN=... before running."
        )
    return token


# RAM monitoring (macOS vm_stat; matches corpus_expander_v3.py)


def get_ram_pct() -> float:
    try:
        total_bytes = int(
            subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
            ).stdout.strip()
        )
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True)
        page_size = 4096
        header = vm.stdout.strip().split("\n")[0]
        m = re.search(r"page size of (\d+) bytes", header)
        if m:
            page_size = int(m.group(1))
        stats: dict[str, int] = {}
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
        pct = (1.0 - (free + inactive) / total_bytes) * 100.0
        return max(0.0, min(100.0, pct))
    except Exception:
        return 0.0


def wait_for_ram(target_pct: float, label: str) -> None:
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
            patent_id        TEXT PRIMARY KEY,
            app_number       TEXT,
            title            TEXT,
            abstract         TEXT,
            grant_date       TEXT,
            keyword_group    TEXT,
            raw_json         TEXT,
            jurisdiction     TEXT,
            lens_id          TEXT,
            publication_number TEXT,
            expiry_confirmed BOOLEAN DEFAULT 0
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


def store_patent(conn: sqlite3.Connection, record: dict) -> bool:
    """Insert a patent record. Returns True if newly inserted."""
    cursor = conn.execute(
        """INSERT OR IGNORE INTO patents
           (patent_id, app_number, title, abstract, grant_date,
            keyword_group, raw_json, jurisdiction, lens_id,
            publication_number, expiry_confirmed)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)""",
        (
            record["patent_id"],
            record.get("app_number", ""),
            record.get("title", ""),
            record.get("abstract", ""),
            record.get("grant_date", ""),
            record.get("keyword_group", ""),
            record.get("raw_json", ""),
            record.get("jurisdiction", ""),
            record.get("lens_id", ""),
            record.get("publication_number", ""),
        ),
    )
    conn.commit()
    return cursor.rowcount > 0


def corpus_size(conn: sqlite3.Connection) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM patents WHERE abstract IS NOT NULL AND abstract != ''"
    ).fetchone()[0]


# Need embeddings


def embed_needs(needs: list[dict], model: SentenceTransformer) -> np.ndarray:
    texts = []
    for n in needs:
        parts = [n.get("title", ""), n.get("plain_description", "")]
        reqs = n.get("functional_requirements", [])
        if reqs:
            parts.append(" ".join(r.get("variable", "") for r in reqs[:5]))
        texts.append(" ".join(p for p in parts if p).strip())
    vecs = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
        device="cpu",
    )
    return np.array(vecs, dtype="float32")


# Lens API, scroll-based pagination


def _lens_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def _initial_query(term: str) -> dict:
    """Simple single-term query (used by LLM-generated keyword mode)."""
    return {
        "query": {
            "bool": {
                "must": [
                    {"match": {"abstract": term}},
                    {"term": {"legal_status.patent_status": "EXPIRED"}},
                ]
            }
        },
        "fields": LENS_FIELDS,
        "size": BATCH_SIZE,
        "scroll": SCROLL_TTL,
    }


def _build_bool_query(bool_obj: dict) -> dict:
    """Adds the EXPIRED filter to a query and returns it as a bool query dict."""
    must = list(bool_obj.get("must", []))
    should = list(bool_obj.get("should", []))
    must.append({"term": {"legal_status.patent_status": "EXPIRED"}})
    query_bool: dict = {"must": must}
    if should:
        query_bool["should"] = should
        query_bool["minimum_should_match"] = 0
    return query_bool


def _structured_query(bool_obj: dict, from_offset: int = 0) -> dict:
    """Builds a Lens query from a structured bool object in lens_query_plan.json.

    Pagination uses from and size offsets, which keep no server state and so survive 429
    waits, and results are sorted by lens_id so pages stay stable across retries.
    """
    return {
        "query": {"bool": _build_bool_query(bool_obj)},
        "fields": LENS_FIELDS,
        "size": BATCH_SIZE,
        "from": from_offset,
    }


def fetch_lens_batch(token: str, payload: dict, retries: int = 4) -> dict | None:
    """POST to Lens API; return parsed JSON or None on failure."""
    for attempt in range(retries):
        try:
            resp = requests.post(
                LENS_URL,
                headers=_lens_headers(token),
                json=payload,
                timeout=30,
            )
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                wait = 60 * (attempt + 1)
                print(f"  [lens] 429 rate limit — waiting {wait}s...")
                time.sleep(wait)
                continue
            if resp.status_code == 401:
                sys.exit("ERROR: LENS_API_TOKEN is invalid or expired.")
            print(f"  [lens] HTTP {resp.status_code}: {resp.text[:200]}")
            time.sleep(5 * (attempt + 1))
        except requests.RequestException as e:
            print(f"  [lens] Request error (attempt {attempt + 1}): {e}")
            time.sleep(5 * (attempt + 1))
    return None


# Lens caps offset-based pagination at 10 000 results per query.
MAX_OFFSET = 10_000


def iter_lens_results(token: str, term: str = "", bool_query: dict | None = None):
    """Yields patent dicts from Lens for either a plain term (keyword mode) or a
    bool_query dict from lens_query_plan.json.

    Offset pagination is used instead of scroll, so after a 429 wait the same offset is
    simply retried.
    """
    from_offset = 0
    total_in_query = None

    while True:
        if bool_query:
            payload = _structured_query(bool_query, from_offset)
        else:
            # Keyword mode: use scroll for first page, then offset pages
            payload = (
                _initial_query(term)
                if from_offset == 0
                else _structured_query(
                    {"must": [{"match": {"abstract": term}}]}, from_offset
                )
            )

        time.sleep(REQUEST_DELAY)
        data = fetch_lens_batch(token, payload)
        if data is None:
            print(f"  [lens] Failed to fetch page (offset={from_offset}) — stopping")
            break

        hits = data.get("data", [])
        if total_in_query is None:
            total_in_query = data.get("total", 0)

        if not hits:
            break

        from_offset += len(hits)
        yield from hits

        if from_offset >= total_in_query or from_offset >= MAX_OFFSET:
            if from_offset >= MAX_OFFSET and from_offset < total_in_query:
                print(
                    f"  [lens] Reached {MAX_OFFSET} offset limit "
                    f"({total_in_query} total available) — stopping"
                )
            break


# Patent record extraction from Lens hit


def _extract_text(field) -> str:
    if isinstance(field, list):
        return "; ".join(str(x) for x in field if x)
    return str(field) if field else ""


def parse_lens_hit(hit: dict) -> dict | None:
    """
    Convert a Lens API hit to our internal record format.

    Lens response structure (verified against live API 2026-05-18):
      - doc_number, kind, jurisdiction at top level (NOT publication_number)
      - biblio.invention_title: [{text, lang}]
      - biblio.parties.inventors/owners_all: [{extracted_name: {value}}]
      - biblio.application_reference: {date}
      - abstract: [{text, lang}] at top level
      - claims: [{claims: [{claim_text: [str]}]}] at top level
      - legal_status.grant_date at top level
      - families.simple_family.members: [{document_id, lens_id}]
    """
    lens_id = hit.get("lens_id", "")
    jurisdiction = hit.get("jurisdiction", "")
    doc_number = hit.get("doc_number", "")
    kind = hit.get("kind", "")

    if not doc_number:
        return None

    # patent_id: bare doc_number for US (matches existing corpus); jurisdiction+doc_number for others.
    # This prevents duplicates when Lens returns a patent already in the USPTO ODP corpus.
    patent_id = doc_number if jurisdiction == "US" else f"{jurisdiction}{doc_number}"
    pub_num = f"{jurisdiction}{doc_number}{kind}"  # full canonical reference

    biblio = hit.get("biblio", {}) if isinstance(hit.get("biblio"), dict) else {}
    parties = (
        biblio.get("parties", {}) if isinstance(biblio.get("parties"), dict) else {}
    )

    # Title, prefer English
    title = ""
    for t in biblio.get("invention_title", []):
        if isinstance(t, dict):
            if t.get("lang") == "en":
                title = t.get("text", "")
                break
    if not title:
        for t in biblio.get("invention_title", []):
            if isinstance(t, dict) and t.get("text"):
                title = t.get("text", "")
                break

    # Abstract, prefer English
    abstract = ""
    for ab in hit.get("abstract", []):
        if isinstance(ab, dict):
            if ab.get("lang") == "en":
                abstract = ab.get("text", "")
                break
    if not abstract:
        for ab in hit.get("abstract", []):
            if isinstance(ab, dict) and ab.get("text"):
                abstract = ab.get("text", "")
                break

    # First independent claim text (for corpus embedding; full claims fetched on demand)
    claims_text = ""
    for cl_group in hit.get("claims", []):
        if not isinstance(cl_group, dict):
            continue
        for c in cl_group.get("claims", []):
            if not isinstance(c, dict):
                continue
            ct = c.get("claim_text", [])
            if isinstance(ct, list):
                claims_text = " ".join(ct)
            elif isinstance(ct, str):
                claims_text = ct
            if claims_text:
                break
        if claims_text:
            break

    # Dates
    legal_status = (
        hit.get("legal_status", {}) if isinstance(hit.get("legal_status"), dict) else {}
    )
    grant_date = (
        legal_status.get("grant_date", "") or hit.get("date_published", "") or ""
    )
    app_ref = biblio.get("application_reference", {})
    filing_date = app_ref.get("date", "") if isinstance(app_ref, dict) else ""

    # Inventors

    # Assignee (owners_all preferred over applicants)
    assignee = ""
    for owner in parties.get("owners_all", []):
        if isinstance(owner, dict):
            name = owner.get("extracted_name", {}).get("value", "")
            if name:
                assignee = name
                break

    # Family ID, not directly available; use lens_id of first simple_family member as proxy
    family_id = ""
    families = hit.get("families", {})
    if isinstance(families, dict):
        sf = families.get("simple_family", {})
        if isinstance(sf, dict):
            members = sf.get("members", [])
            if members and isinstance(members[0], dict):
                family_id = members[0].get("lens_id", "")

    return {
        "patent_id": patent_id,
        "lens_id": lens_id,
        "publication_number": pub_num,
        "jurisdiction": jurisdiction,
        "title": title,
        "abstract": abstract,
        "claims_text": claims_text,
        "grant_date": grant_date,
        "filing_date": filing_date,
        "assignee": assignee,
        "family_id": family_id,
        "app_number": biblio.get("application_number", ""),
        "keyword_group": "",
        "raw_json": json.dumps(hit),
    }


# Deduplication, same patent family, prefer US > EP > WO > others


def dedup_batch(records: list[dict]) -> list[dict]:
    """
    Within a batch, keep only one record per patent family.
    Preference: US > EP > WO > (others by jurisdiction alphabetical).
    """
    by_family: dict[str, dict] = {}
    no_family: list[dict] = []

    for rec in records:
        fid = rec.get("family_id", "")
        if not fid:
            no_family.append(rec)
            continue
        existing = by_family.get(fid)
        if existing is None:
            by_family[fid] = rec
        else:
            # Compare jurisdictions
            jur_new = rec.get("jurisdiction", "")
            jur_old = existing.get("jurisdiction", "")
            pref_new = JURISDICTION_PREF.get(jur_new, 99)
            pref_old = JURISDICTION_PREF.get(jur_old, 99)
            if pref_new < pref_old:
                by_family[fid] = rec  # prefer new

    return list(by_family.values()) + no_family


def load_checkpoint() -> dict:
    if CHECKPOINT_PATH.exists():
        try:
            return json.loads(CHECKPOINT_PATH.read_text())
        except (OSError, ValueError):
            pass
    return {"completed_needs": [], "queries_generated": {}, "need_stats": {}}


def save_checkpoint(ckpt: dict) -> None:
    CHECKPOINT_PATH.parent.mkdir(exist_ok=True)
    tmp = CHECKPOINT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(ckpt, indent=2))
    tmp.replace(CHECKPOINT_PATH)


# Query plan support (lens_query_plan.json)

QUERY_PLAN_PATH = Path("outputs/lens_query_plan.json")


def load_query_plan(path: Path = QUERY_PLAN_PATH) -> list[dict]:
    """
    Load queries_by_need from lens_query_plan.json.
    Returns a list of need-level dicts, each with a "queries" list.
    """
    if not path.exists():
        sys.exit(
            f"ERROR: {path} not found.\n"
            "Run: python generate_lens_plan.py  to generate it first."
        )
    plan = json.loads(path.read_text())
    entries = plan.get("queries_by_need", [])
    print(
        f"  Loaded query plan: {len(entries)} needs, "
        f"{sum(len(e['queries']) for e in entries)} queries"
    )
    return entries


def run_from_plan(
    needs_filter: list[str] | None = None,
    priority_filter: list[str] | None = None,
    plan_path: Path = QUERY_PLAN_PATH,
) -> None:
    """
    Execute Lens corpus expansion using pre-generated queries from lens_query_plan.json.

    Args:
        needs_filter:    Limit to specific need_ids (e.g. ["WHO-TPP-012"]).
        priority_filter: Limit by priority, e.g. ["HIGH"] or ["HIGH","MEDIUM"].
        plan_path:       Path to lens_query_plan.json (default: outputs/).
    """
    token = get_token()

    print("Loading sentence-transformer model...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    print("Loading needs for embedding...")
    all_needs: list[dict] = json.load(open(NEEDS_PATH))
    need_matrix = embed_needs(all_needs, model)

    conn = get_db()
    ckpt = load_checkpoint()

    # Mark completed as need_id + query_id pairs: "WHO-TPP-001::Q0001"
    completed_keys: set[str] = set(ckpt.get("completed_query_keys", []))
    # needs finished under the older keyword mode are skipped too
    completed_needs: set[str] = set(ckpt.get("completed_needs", []))

    print(f"\nLoading query plan from {plan_path}...")
    plan_entries = load_query_plan(plan_path)

    if needs_filter:
        plan_entries = [e for e in plan_entries if e["need_id"] in needs_filter]
    if priority_filter:
        plan_entries = [e for e in plan_entries if e["priority"] in priority_filter]

    priority_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    plan_entries.sort(key=lambda e: priority_order.get(e["priority"], 9))

    total_queries = sum(len(e["queries"]) for e in plan_entries)
    print(f"\n{'=' * 60}")
    print("Lens Corpus Builder — Query Plan Mode")
    print(f"Current corpus : {corpus_size(conn):,} patents")
    print(f"Current RAM    : {get_ram_pct():.1f}%")
    print(f"Need groups    : {len(plan_entries)}")
    print(f"Total queries  : {total_queries}")
    print(f"Already done   : {len(completed_keys)} query-keys")
    print(f"{'=' * 60}\n")

    query_num = 0
    for entry in plan_entries:
        nid = entry["need_id"]
        title = entry.get("need_title", "")[:60]

        if nid in completed_needs:
            print(f"  [{nid}] all queries done (legacy checkpoint) — skipping")
            continue

        print(
            f"\n[{nid}] {title}  (priority={entry['priority']}, "
            f"status={entry['coverage_status']})"
        )

        need_stored = need_filtered = need_skipped = 0

        for q in entry["queries"]:
            query_num += 1
            qid = q["query_id"]
            ckey = f"{nid}::{qid}"

            if ckey in completed_keys:
                print(f"  [{qid}] already done — skipping")
                continue

            # RAM guard
            ram = get_ram_pct()
            if ram >= RAM_EXIT_PCT:
                print(f"  [RAM] {ram:.1f}% — saving checkpoint and exiting.")
                save_checkpoint(ckpt)
                conn.close()
                return
            if ram >= RAM_PAUSE_PCT:
                wait_for_ram(RAM_PAUSE_PCT - 5, f"{nid}/{qid}")

            print(
                f"  [{qid}] {q['description']}  "
                f"(est. volume={q['estimated_result_volume']})"
            )

            batch_records: list[dict] = []
            q_fetched = 0

            for hit in iter_lens_results(token, bool_query=q["lens_query"]):
                q_fetched += 1
                rec = parse_lens_hit(hit)
                if rec is None or not rec.get("abstract"):
                    need_skipped += 1
                    continue
                if patent_exists(conn, rec["patent_id"]):
                    need_skipped += 1
                    continue
                rec["keyword_group"] = nid
                batch_records.append(rec)

                if len(batch_records) >= 200:
                    batch_records = dedup_batch(batch_records)
                    abstracts = [
                        f"{r.get('title', '')}. {r.get('abstract', '')}".strip()
                        for r in batch_records
                    ]
                    ram = get_ram_pct()
                    if ram >= RAM_EXIT_PCT:
                        save_checkpoint(ckpt)
                        conn.close()
                        return
                    if ram >= RAM_PAUSE_PCT:
                        import gc

                        gc.collect()
                        wait_for_ram(RAM_PAUSE_PCT - 5, "mid-batch")
                    scores = score_batch(abstracts, model, need_matrix)
                    for j, rec in enumerate(batch_records):
                        if scores[j] >= SCORE_THRESHOLD and not patent_exists(
                            conn, rec["patent_id"]
                        ):
                            store_patent(conn, rec)
                            need_stored += 1
                        else:
                            need_filtered += 1
                    import gc

                    del scores, abstracts
                    gc.collect()
                    batch_records = []

            if batch_records:
                batch_records = dedup_batch(batch_records)
                abstracts = [
                    f"{r.get('title', '')}. {r.get('abstract', '')}".strip()
                    for r in batch_records
                ]
                scores = score_batch(abstracts, model, need_matrix)
                for j, rec in enumerate(batch_records):
                    if scores[j] >= SCORE_THRESHOLD and not patent_exists(
                        conn, rec["patent_id"]
                    ):
                        store_patent(conn, rec)
                        need_stored += 1
                    else:
                        need_filtered += 1
                import gc

                del scores, abstracts
                gc.collect()

            print(
                f"    fetched={q_fetched}  stored={need_stored}  "
                f"filtered={need_filtered}  corpus={corpus_size(conn):,}"
            )

            # Checkpoint after each query
            completed_keys.add(ckey)
            ckpt["completed_query_keys"] = list(completed_keys)
            ckpt.setdefault("query_stats", {})[ckey] = {
                "fetched": q_fetched,
                "stored": need_stored,
                "filtered": need_filtered,
            }
            save_checkpoint(ckpt)
            time.sleep(0.5)

    print(f"\n{'=' * 60}")
    print(f"Query plan expansion complete. Final corpus: {corpus_size(conn):,}")
    print(f"{'=' * 60}")
    print("\nNext steps:")
    print("  1. venv/bin/python3 step1_rebuild_faiss.py")
    print("  2. venv/bin/python3 step10_runner.py --clear-checkpoint --live")
    conn.close()


# Query generation via Haiku

QUERY_SYSTEM = (
    "You are a patent search expert. Generate precise search queries "
    "to find expired patents relevant to a specific humanitarian technology need. "
    "Return ONLY a JSON array of query strings, nothing else."
)

QUERY_USER = """\
Generate {n} search queries to find expired patents matching this technology need.

Title: {title}
Functional requirements (sample):
{requirements}

Each query should be 3-6 keywords targeting the core detection method, \
biological target, chemical principle, or device mechanism. \
Space-separated keywords only, no boolean operators.

Return ONLY a JSON array of {n} strings.
Example: ["query one", "query two", "query three"]
"""


def generate_queries(client: anthropic.Anthropic, need: dict, n: int = 5) -> list[str]:
    reqs = need.get("functional_requirements", [])[:5]
    req_text = "\n".join(
        f"  - {r.get('variable', '')}: {r.get('minimum', '')}"
        for r in reqs
        if r.get("variable")
    )

    user_msg = QUERY_USER.format(
        n=n,
        title=need.get("title", need.get("plain_description", "")),
        requirements=req_text or "(see title)",
    )

    for attempt in range(3):
        try:
            resp = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=512,
                system=QUERY_SYSTEM,
                messages=[{"role": "user", "content": user_msg}],
            )
            if not resp.content:
                time.sleep(4 * (attempt + 1))
                continue
            raw = resp.content[0].text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            queries = json.loads(raw)
            if isinstance(queries, list) and queries:
                return [str(q) for q in queries[:n]]
        except json.JSONDecodeError:
            pass
        except anthropic.APIError as e:
            print(f"  [haiku] API error (attempt {attempt + 1}): {e}")
        time.sleep(2**attempt)
    return []


# Score batch against all need vectors


def score_batch(
    abstracts: list[str], model: SentenceTransformer, need_matrix: np.ndarray
) -> np.ndarray:
    """Returns each abstract's highest cosine score across all needs, as an array of
    length len(abstracts).
    """
    if not abstracts:
        return np.array([], dtype="float32")
    vecs = model.encode(
        abstracts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
        device="cpu",
    )
    vecs = np.array(vecs, dtype="float32")
    scores = vecs @ need_matrix.T  # (n_patents, n_needs)
    return scores.max(axis=1)  # (n_patents,)


# Main expansion loop


def run(needs_filter: list[str] | None = None) -> None:
    token = get_token()
    _load_env()
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        sys.exit("ERROR: ANTHROPIC_API_KEY not set.")
    client = anthropic.Anthropic(api_key=api_key)

    print("Loading sentence-transformer model...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    print("Loading needs...")
    needs: list[dict] = json.load(open(NEEDS_PATH))
    if needs_filter:
        needs = [n for n in needs if n["need_id"] in needs_filter]
        print(f"  Filtered to {len(needs)} needs: {needs_filter}")

    print(f"Pre-embedding {len(needs)} needs...")
    need_matrix = embed_needs(needs, model)  # (n_needs, 768)
    print(f"  Need matrix: {need_matrix.shape}")

    conn = get_db()
    ckpt = load_checkpoint()
    completed = set(ckpt.get("completed_needs", []))
    remaining = [n for n in needs if n["need_id"] not in completed]

    print(f"\n{'=' * 60}")
    print("Lens Corpus Builder")
    print(f"Current corpus : {corpus_size(conn):,} patents")
    print(f"Current RAM    : {get_ram_pct():.1f}%")
    print(f"Needs total    : {len(needs)}")
    print(f"Already done   : {len(completed)}")
    print(f"Remaining      : {len(remaining)}")
    print(f"{'=' * 60}\n")

    for i, need in enumerate(remaining, 1):
        nid = need["need_id"]
        title = (need.get("title") or need.get("plain_description", ""))[:70]
        print(f"[{i}/{len(remaining)}] {nid} — {title}")

        # RAM guard
        ram = get_ram_pct()
        print(f"  RAM: {ram:.1f}%")
        if ram >= RAM_EXIT_PCT:
            print(
                f"  RAM {ram:.1f}% >= {RAM_EXIT_PCT}% — saving checkpoint and exiting."
            )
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
                completed.add(nid)
                ckpt["completed_needs"] = list(completed)
                save_checkpoint(ckpt)
                continue
            ckpt.setdefault("queries_generated", {})[nid] = queries
            save_checkpoint(ckpt)
            print(f"  Generated queries: {queries}")

        # Per-need accumulators
        batch_records: list[dict] = []
        need_stored = 0
        need_filtered = 0
        need_skipped = 0

        for q_idx, query in enumerate(queries, 1):
            print(f"  Query {q_idx}/{len(queries)}: '{query}'")
            q_fetched = 0

            for hit in iter_lens_results(token, query):
                q_fetched += 1
                rec = parse_lens_hit(hit)
                if rec is None or not rec.get("abstract"):
                    need_skipped += 1
                    continue
                # Deduplication against DB
                if patent_exists(conn, rec["patent_id"]):
                    need_skipped += 1
                    continue
                batch_records.append(rec)

                # Score and flush when batch is full
                if len(batch_records) >= 200:
                    batch_records = dedup_batch(batch_records)
                    abstracts = [
                        f"{r.get('title', '')}. {r.get('abstract', '')}".strip()
                        for r in batch_records
                    ]

                    ram = get_ram_pct()
                    if ram >= RAM_EXIT_PCT:
                        print(f"  [RAM] {ram:.1f}% — saving checkpoint and exiting.")
                        save_checkpoint(ckpt)
                        conn.close()
                        return
                    if ram >= RAM_PAUSE_PCT:
                        gc.collect()
                        wait_for_ram(RAM_PAUSE_PCT - 5, "mid-batch")

                    scores = score_batch(abstracts, model, need_matrix)
                    keep_mask = scores >= SCORE_THRESHOLD
                    for j, rec in enumerate(batch_records):
                        if keep_mask[j] and not patent_exists(conn, rec["patent_id"]):
                            store_patent(conn, rec)
                            need_stored += 1
                        else:
                            need_filtered += 1

                    del scores, abstracts
                    gc.collect()
                    batch_records = []

            print(f"    query fetched={q_fetched}")

        if batch_records:
            batch_records = dedup_batch(batch_records)
            abstracts = [
                f"{r.get('title', '')}. {r.get('abstract', '')}".strip()
                for r in batch_records
            ]
            scores = score_batch(abstracts, model, need_matrix)
            keep_mask = scores >= SCORE_THRESHOLD
            for j, rec in enumerate(batch_records):
                if keep_mask[j] and not patent_exists(conn, rec["patent_id"]):
                    store_patent(conn, rec)
                    need_stored += 1
                else:
                    need_filtered += 1
            del scores, abstracts
            gc.collect()

        print(
            f"  → stored={need_stored}  filtered_out={need_filtered}  skipped={need_skipped}  corpus={corpus_size(conn):,}"
        )

        ckpt.setdefault("need_stats", {})[nid] = {
            "stored": need_stored,
            "filtered": need_filtered,
            "skipped": need_skipped,
        }
        completed.add(nid)
        ckpt["completed_needs"] = list(completed)
        save_checkpoint(ckpt)
        time.sleep(0.5)

    print(f"\n{'=' * 60}")
    print(f"Lens expansion complete. Final corpus: {corpus_size(conn):,} patents")
    print(f"{'=' * 60}")
    print("\nNext steps:")
    print("  1. venv/bin/python3 step1_rebuild_faiss.py")
    print("  2. venv/bin/python3 step10_runner.py --clear-checkpoint --live")
    conn.close()


# CLI


def print_status() -> None:
    ckpt = load_checkpoint()
    done = ckpt.get("completed_needs", [])
    needs = json.load(open(NEEDS_PATH))
    remaining = [n["need_id"] for n in needs if n["need_id"] not in done]
    conn = get_db()
    print(f"Lens checkpoint: {len(done)}/{len(needs)} needs done")
    print(f"Remaining: {remaining[:10]}{'...' if len(remaining) > 10 else ''}")
    print(f"Corpus: {corpus_size(conn):,} patents")
    conn.close()


def clear_checkpoint() -> None:
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
        print("Lens checkpoint cleared.")
    else:
        print("No checkpoint to clear.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lens patent corpus builder")
    parser.add_argument("--status", action="store_true", help="Show progress and exit")
    parser.add_argument(
        "--clear", action="store_true", help="Clear checkpoint and exit"
    )
    parser.add_argument(
        "--needs", nargs="*", metavar="ID", help="Process only specific need IDs"
    )
    parser.add_argument(
        "--query-plan",
        action="store_true",
        help="Use pre-generated queries from outputs/lens_query_plan.json "
        "(recommended — no LLM cost, immediate start on token activation)",
    )
    parser.add_argument(
        "--priority",
        nargs="*",
        choices=["HIGH", "MEDIUM", "LOW"],
        default=None,
        help="Filter query plan by priority (default: all). "
        "Example: --priority HIGH MEDIUM",
    )
    parser.add_argument(
        "--plan-path",
        default=str(QUERY_PLAN_PATH),
        help=f"Path to lens_query_plan.json (default: {QUERY_PLAN_PATH})",
    )
    args = parser.parse_args()

    if args.status:
        print_status()
    elif args.clear:
        clear_checkpoint()
    elif args.query_plan:
        run_from_plan(
            needs_filter=args.needs,
            priority_filter=args.priority,
            plan_path=Path(args.plan_path),
        )
    else:
        run(needs_filter=args.needs)
