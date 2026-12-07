"""Builds the publication corpus from OpenAlex, embedding and scoring each page of
results as it arrives so memory stays small.

Each cursor page of up to 200 works is filtered on metadata, embedded, and scored
against all need embeddings at once. Papers that reach SCORE_THRESHOLD against any need
are written to the publications table and publications.faiss before the next page is
fetched, so no more than 200 embeddings are held at a time. Fetching is asynchronous and
capped at 8 requests per second. Open-access links come from OpenAlex itself, disease-
specific needs add a concept filter so OpenAlex drops off-topic works before download,
and raw pages are cached in openalex_cache/ so a restart replays them through the same
steps. A full build of about 489 queries for 163 needs takes 90 to 120 minutes on a CPU,
mostly embedding, or 20 to 30 on a Colab A100.

    python openalex_corpus_builder.py [--needs WHO-TPP-031 WHO-TPP-046] [--expand-citations] [--status] [--clear]
"""

import argparse
import asyncio
import gc
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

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

import aiohttp
import requests
from sentence_transformers import SentenceTransformer

import config as cfg


BASE_URL = "https://api.openalex.org"
UNPAYWALL_URL = "https://api.unpaywall.org/v2"
PMC_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

NEEDS_PATH = Path("who_tpp_needs_expanded.json")
QUERY_PLAN_PATH = Path("outputs/openalex_query_plan.json")
CHECKPOINT_PATH = Path("outputs/openalex_checkpoint.json")
CACHE_DIR = Path("openalex_cache")
DB_PATH = Path("patents.db")

PUB_FAISS_PATH = Path("publications.faiss")
PUB_IDS_PATH = Path("publication_ids.json")

EMBEDDING_MODEL = "all-mpnet-base-v2"

SCORE_THRESHOLD = 0.50  # min cosine similarity against any need to keep a paper
MIN_ABSTRACT_WORDS = 100  # Stage 1: reject if fewer unique words / 2
MIN_YEAR = 1990  # Stage 1: reject pre-1990

PER_PAGE = 200  # OpenAlex max results per page
MAX_PER_QUERY = 5000  # hard cap per query
CACHE_MAX_AGE = 7  # days before cache is stale

OA_RATE_LIMIT = 8.0  # global req/sec to OpenAlex
OA_CONCURRENCY = 5  # max concurrent query streams
UP_CONCURRENCY = 3  # max concurrent Unpaywall requests (step10 use)
REQUEST_TIMEOUT = 30  # seconds

RAM_PAUSE_PCT = 80.0
RAM_EXIT_PCT = 90.0
RAM_PAUSE_WAIT = 30

# Fields to request from OpenAlex, has_abstract is filter-only, NOT selectable
_OA_SELECT = (
    "id,title,abstract_inverted_index,type,publication_year,"
    "doi,cited_by_count,open_access,primary_location,"
    "best_oa_location,ids,authorships,concepts"
)


# Environment


def _load_env() -> None:
    env = Path(".env")
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        if k.strip() and v.strip() and k.strip() not in os.environ:
            os.environ[k.strip()] = v.strip()


def get_mailto() -> str:
    _load_env()
    m = os.environ.get("OPENALEX_MAILTO", "").strip()
    if not m:
        sys.exit("ERROR: OPENALEX_MAILTO not set in .env")
    return m


def get_ncbi_key() -> str:
    _load_env()
    return os.environ.get("NCBI_API_KEY", "").strip()


# RAM monitoring (macOS)


def get_ram_pct() -> float:
    try:
        total = int(
            subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
            ).stdout.strip()
        )
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True)
        pgsz = 4096
        m = re.search(r"page size of (\d+) bytes", vm.stdout.split("\n")[0])
        if m:
            pgsz = int(m.group(1))
        stats: dict[str, int] = {}
        for line in vm.stdout.splitlines()[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                try:
                    stats[k.strip()] = int(v.strip().rstrip("."))
                except ValueError:
                    pass
        free = (stats.get("Pages free", 0) + stats.get("Pages speculative", 0)) * pgsz
        inact = stats.get("Pages inactive", 0) * pgsz
        return max(0.0, min(100.0, (1.0 - (free + inact) / total) * 100.0))
    except Exception:
        return 0.0


def wait_for_ram(target_pct: float, label: str) -> None:
    while True:
        pct = get_ram_pct()
        if pct < target_pct:
            return
        print(f"  [RAM] {pct:.1f}% — waiting {RAM_PAUSE_WAIT}s ({label})...")
        gc.collect()
        time.sleep(RAM_PAUSE_WAIT)


# Database

PUBLICATIONS_DDL = """
CREATE TABLE IF NOT EXISTS publications (
    pub_id           TEXT PRIMARY KEY,
    openalex_id      TEXT,
    pmid             TEXT,
    pmcid            TEXT,
    title            TEXT,
    abstract         TEXT,
    authors          TEXT,
    journal          TEXT,
    year             INTEGER,
    doi              TEXT,
    publication_type TEXT,
    concepts         TEXT,
    cited_by_count   INTEGER DEFAULT 0,
    oa_url           TEXT,
    is_oa            INTEGER DEFAULT 0,
    oa_status        TEXT,
    full_text        TEXT,
    full_text_source TEXT DEFAULT 'ABSTRACT',
    abstract_only    INTEGER DEFAULT 1,
    keyword_group    TEXT,
    max_need_score   REAL,
    best_need_id     TEXT,
    source           TEXT DEFAULT 'openalex',
    fetched_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""

PUBLICATIONS_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_pub_openalex ON publications(openalex_id)",
    "CREATE INDEX IF NOT EXISTS idx_pub_pmid     ON publications(pmid)",
    "CREATE INDEX IF NOT EXISTS idx_pub_pmcid    ON publications(pmcid)",
    "CREATE INDEX IF NOT EXISTS idx_pub_year     ON publications(year)",
    "CREATE INDEX IF NOT EXISTS idx_pub_score    ON publications(max_need_score)",
    "CREATE INDEX IF NOT EXISTS idx_pub_is_oa    ON publications(is_oa)",
]

_ADD_COLUMNS = {
    "is_oa": "INTEGER DEFAULT 0",
    "oa_status": "TEXT",
}


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='publications'"
    ).fetchone()
    if row and "pub_id" not in row[0]:
        print("  [db] Migrating publications table to pub_id PK schema...")
        conn.execute("DROP TABLE IF EXISTS publications")
    conn.execute(PUBLICATIONS_DDL)
    existing = {
        r[1] for r in conn.execute("PRAGMA table_info(publications)").fetchall()
    }
    for col, col_def in _ADD_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE publications ADD COLUMN {col} {col_def}")
            print(f"  [db] Added column: {col}")
    for idx_sql in PUBLICATIONS_INDEXES:
        conn.execute(idx_sql)
    conn.commit()
    return conn


def pub_exists(conn: sqlite3.Connection, pub_id: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM publications WHERE pub_id = ?", (pub_id,)
        ).fetchone()
        is not None
    )


def store_publication(conn: sqlite3.Connection, rec: dict) -> bool:
    cur = conn.execute(
        """INSERT OR IGNORE INTO publications
           (pub_id, openalex_id, pmid, pmcid, title, abstract, authors, journal,
            year, doi, publication_type, concepts, cited_by_count, oa_url,
            is_oa, oa_status, full_text, full_text_source, abstract_only,
            keyword_group, max_need_score, best_need_id, source)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            rec["pub_id"],
            rec.get("openalex_id", ""),
            rec.get("pmid", ""),
            rec.get("pmcid", ""),
            rec.get("title", ""),
            rec.get("abstract", ""),
            json.dumps(rec.get("authors", [])),
            rec.get("journal", ""),
            rec.get("year"),
            rec.get("doi", ""),
            rec.get("publication_type", ""),
            json.dumps(rec.get("concepts", [])),
            rec.get("cited_by_count", 0),
            rec.get("oa_url", ""),
            1 if rec.get("is_oa") else 0,
            rec.get("oa_status", ""),
            rec.get("full_text", ""),
            rec.get("full_text_source", "ABSTRACT"),
            1 if not rec.get("full_text") else 0,
            rec.get("keyword_group", ""),
            rec.get("max_need_score"),
            rec.get("best_need_id", ""),
            "openalex",
        ),
    )
    conn.commit()
    return cur.rowcount > 0


def corpus_size(conn: sqlite3.Connection) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM publications "
        "WHERE abstract IS NOT NULL AND abstract != ''"
    ).fetchone()[0]


# FAISS


def load_pub_faiss() -> tuple[faiss.Index, list[str]]:
    if PUB_FAISS_PATH.exists() and PUB_IDS_PATH.exists():
        idx = faiss.read_index(str(PUB_FAISS_PATH))
        ids = json.loads(PUB_IDS_PATH.read_text())
        if idx.ntotal > 0:
            print(f"  Loaded publications.faiss: {idx.ntotal} vectors")
            return idx, ids
    return faiss.IndexFlatIP(768), []


def save_pub_faiss(index: faiss.Index, ids: list[str]) -> None:
    tmp_faiss = PUB_FAISS_PATH.with_suffix(".tmp")
    tmp_ids = PUB_IDS_PATH.with_suffix(".tmp")
    faiss.write_index(index, str(tmp_faiss))
    tmp_ids.write_text(json.dumps(ids))
    tmp_faiss.replace(PUB_FAISS_PATH)
    tmp_ids.replace(PUB_IDS_PATH)


# Need matrix


def embed_needs(needs: list[dict], model: SentenceTransformer) -> np.ndarray:
    """Embed all needs into a (N, 768) matrix for per-page cosine scoring."""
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


# Concept filter helpers


def _resolve_concept_ids(entry: dict, all_needs: list[dict]) -> list[str]:
    """
    Return OpenAlex concept IDs for a need entry.
    Tries: (1) concept_ids field in query plan, (2) disease-keyword match
    from config.OPENALEX_CONCEPT_FILTERS.
    """
    ids = entry.get("concept_ids", [])
    if ids:
        return ids
    nid = entry["need_id"]
    need = next((n for n in all_needs if n["need_id"] == nid), {})
    disease = (need.get("disease") or "").lower()
    for keyword, concept_id in cfg.OPENALEX_CONCEPT_FILTERS.items():
        if keyword in disease:
            return [concept_id]
    return []


def _augment_filter(base_filter: str, concept_ids: list[str]) -> str:
    """Append concept ID filter to the OpenAlex filter string."""
    if not concept_ids:
        return base_filter
    concept_part = "concepts.id:" + "|".join(concept_ids[:3])
    return f"{base_filter},{concept_part}"


# Per-page cache (append-as-you-go, so partial fetches are replayable)


def _cache_path(need_id: str, query_id: str) -> Path:
    return CACHE_DIR / f"{need_id}_{query_id}_raw.jsonl"


def _append_to_cache(p: Path, works: list[dict]) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    with open(p, "a") as f:
        for w in works:
            f.write(json.dumps(w) + "\n")


def _cache_is_fresh(p: Path) -> bool:
    if not p.exists():
        return False
    return (time.time() - p.stat().st_mtime) / 86400 < CACHE_MAX_AGE


def _iter_cache_chunks(p: Path, chunk_size: int = PER_PAGE) -> Iterator[list[dict]]:
    chunk: list[dict] = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                chunk.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []
    if chunk:
        yield chunk


# Async OpenAlex fetch


class _RateLimiter:
    """Global token-bucket rate limiter for asyncio tasks."""

    def __init__(self, rate: float) -> None:
        self._interval = 1.0 / rate
        self._lock = asyncio.Lock()
        self._next_ok = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = asyncio.get_event_loop().time()
            wait = max(0.0, self._next_ok - now)
            if wait:
                await asyncio.sleep(wait)
            self._next_ok = asyncio.get_event_loop().time() + self._interval


async def _fetch_page_async(
    session: aiohttp.ClientSession,
    params: dict,
    mailto: str,
    rate_limiter: _RateLimiter,
    retries: int = 3,
) -> dict | None:
    full_params = {**params, "mailto": mailto}
    for attempt in range(retries):
        await rate_limiter.acquire()
        try:
            async with session.get(
                f"{BASE_URL}/works",
                params=full_params,
                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
            ) as resp:
                if resp.status == 200:
                    return await resp.json(content_type=None)
                if resp.status == 429:
                    wait = 60 * (attempt + 1)
                    print(f"  [openalex] 429 — waiting {wait}s...")
                    await asyncio.sleep(wait)
                    continue
                text = await resp.text()
                print(f"  [openalex] HTTP {resp.status}: {text[:200]}")
                await asyncio.sleep(5 * (attempt + 1))
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            print(f"  [openalex] request error attempt {attempt + 1}: {e}")
            await asyncio.sleep(5 * (attempt + 1))
    return None


# Stage 1, metadata filter


def stage1_filter(work: dict) -> tuple[bool, str]:
    pub_type = (work.get("type") or "").lower()
    if pub_type not in ("article", ""):
        return False, f"type={pub_type}"
    year = work.get("publication_year")
    if year and year < MIN_YEAR:
        return False, f"year={year}"
    inv = work.get("abstract_inverted_index") or {}
    if len(inv) < (MIN_ABSTRACT_WORDS // 2):
        return False, f"short_abstract({len(inv)} words)"
    return True, ""


def reconstruct_abstract(inverted_index: dict | None) -> str:
    if not inverted_index:
        return ""
    try:
        max_pos = max(pos for positions in inverted_index.values() for pos in positions)
        words = [""] * (max_pos + 1)
        for word, positions in inverted_index.items():
            for pos in positions:
                if pos <= max_pos:
                    words[pos] = word
        return " ".join(w for w in words if w)
    except Exception:
        return ""


def parse_work(work: dict) -> dict | None:
    oa_id = work.get("id", "")
    if not oa_id:
        return None
    oa_short = oa_id.split("/")[-1]

    ids_block = work.get("ids", {}) or {}
    pmid_raw = ids_block.get("pmid", "") or ""
    pmid = pmid_raw.split("/")[-1] if pmid_raw else ""
    pmcid_raw = ids_block.get("pmcid", "") or ""
    pmcid = pmcid_raw.split("/")[-1] if pmcid_raw else ""
    doi_raw = work.get("doi", "") or ids_block.get("doi", "") or ""
    doi = doi_raw.replace("https://doi.org/", "").strip()

    title = (work.get("title") or "").strip()
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))

    authorships = work.get("authorships", []) or []
    authors = [
        a.get("author", {}).get("display_name", "")
        for a in authorships[:10]
        if a.get("author", {}).get("display_name")
    ]

    loc = work.get("primary_location") or {}
    journal = (loc.get("source") or {}).get("display_name", "")

    oa_block = work.get("open_access") or {}
    is_oa = bool(oa_block.get("is_oa", False))
    oa_status = oa_block.get("oa_status", "")
    best_oa = work.get("best_oa_location") or {}
    oa_url = (
        best_oa.get("pdf_url")
        or best_oa.get("landing_page_url")
        or oa_block.get("oa_url")
        or ""
    )

    concepts = [
        {
            "id": c.get("id", "").split("/")[-1],
            "name": c.get("display_name", ""),
            "score": round(c.get("score", 0.0), 3),
        }
        for c in (work.get("concepts") or [])[:10]
    ]

    return {
        "pub_id": oa_short,
        "openalex_id": oa_short,
        "pmid": pmid,
        "pmcid": pmcid,
        "doi": doi,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "journal": journal,
        "year": work.get("publication_year"),
        "publication_type": work.get("type", ""),
        "concepts": concepts,
        "cited_by_count": work.get("cited_by_count", 0),
        "oa_url": oa_url,
        "is_oa": is_oa,
        "oa_status": oa_status,
    }


# one page of works is filtered, embedded, scored and stored
# Called synchronously from within async coroutines, no awaits.


def _process_page(
    works: list[dict],
    nid: str,
    model: SentenceTransformer,
    need_matrix: np.ndarray,  # (N_needs, 768)
    need_ids: list[str],
    conn: sqlite3.Connection,
    pub_index: faiss.Index,
    pub_ids: list[str],
    stats: dict,
) -> None:
    """
    Streaming inner loop. At most len(works) ≤ 200 embeddings created;
    all released before returning.
    """
    # Stage 1 filter + parse
    survivors: list[dict] = []
    for work in works:
        ok, _ = stage1_filter(work)
        if not ok:
            continue
        rec = parse_work(work)
        if rec and rec.get("abstract") and not pub_exists(conn, rec["pub_id"]):
            survivors.append(rec)

    stats["stage1"] += len(survivors)
    if not survivors:
        return

    # Embed (max 200 vectors)
    abstracts = [r["abstract"] for r in survivors]
    vecs = model.encode(
        abstracts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
        device="cpu",
    )
    vecs = np.array(vecs, dtype="float32")
    stats["scored"] += len(survivors)

    # Score against all 163 needs in one matmul
    page_scores = vecs @ need_matrix.T  # (n_survivors, N_needs)
    max_scores = page_scores.max(axis=1)
    best_idxs = page_scores.argmax(axis=1)

    # Keep papers above threshold
    keep_vecs: list[np.ndarray] = []
    keep_ids: list[str] = []
    for i, (rec, max_s) in enumerate(zip(survivors, max_scores)):
        if max_s < SCORE_THRESHOLD:
            continue
        rec["max_need_score"] = round(float(max_s), 4)
        rec["best_need_id"] = need_ids[int(best_idxs[i])]
        rec["keyword_group"] = nid
        if store_publication(conn, rec):
            stats["stored"] += 1
            keep_vecs.append(vecs[i])
            keep_ids.append(rec["pub_id"])

    if keep_vecs:
        arr = np.array(keep_vecs, dtype="float32")
        pub_index.add(arr)
        pub_ids.extend(keep_ids)
        del arr

    # Release embeddings immediately
    del vecs, page_scores, max_scores
    gc.collect()


# Streaming query coroutine


async def _stream_query_async(
    session: aiohttp.ClientSession,
    query: dict,
    mailto: str,
    model: SentenceTransformer,
    need_matrix: np.ndarray,
    need_ids: list[str],
    conn: sqlite3.Connection,
    pub_index: faiss.Index,
    pub_ids: list[str],
    rate_limiter: _RateLimiter,
) -> dict:
    """Fetches, processes and then requests the next page for one query.

    Embedding blocks the event loop for about 0.5 to 2 seconds per page; other queries'
    responses wait in the buffer and are handled when it resumes.
    """
    nid = query["need_id"]
    qid = query["query_id"]
    desc = query.get("description", qid)
    filter_str = query["openalex_filter"]  # already concept-augmented

    cache_p = _cache_path(nid, qid)
    stats = {"fetched": 0, "stage1": 0, "scored": 0, "stored": 0}

    if _cache_is_fresh(cache_p):
        n_cached = sum(1 for line in open(cache_p) if line.strip())
        print(f"  [{qid}] {desc}  (cache: {n_cached} works)")
        stats["fetched"] = n_cached
        for chunk in _iter_cache_chunks(cache_p):
            _process_page(
                chunk,
                nid,
                model,
                need_matrix,
                need_ids,
                conn,
                pub_index,
                pub_ids,
                stats,
            )
        return stats

    # Remove any stale partial cache before starting
    if cache_p.exists():
        cache_p.unlink()

    params: dict = {
        "filter": filter_str,
        "per-page": PER_PAGE,
        "cursor": "*",
        "select": _OA_SELECT,
    }
    print(f"  [{qid}] {desc}")

    while stats["fetched"] < MAX_PER_QUERY:
        page_data = await _fetch_page_async(session, params, mailto, rate_limiter)
        if page_data is None:
            break

        results = page_data.get("results", [])
        next_cursor = page_data.get("meta", {}).get("next_cursor")

        if not results:
            break

        stats["fetched"] += len(results)

        # Cache this page before processing (enables partial-run replay)
        _append_to_cache(cache_p, results)

        # Embed + score + store immediately (blocks event loop ~0.5–2s)
        _process_page(
            results, nid, model, need_matrix, need_ids, conn, pub_index, pub_ids, stats
        )

        if stats["fetched"] % 400 == 0 or stats["fetched"] >= MAX_PER_QUERY:
            print(
                f"    ...{stats['fetched']} fetched  "
                f"{stats['stage1']} stage1  {stats['stored']} stored",
                flush=True,
            )

        if not next_cursor:
            break
        params = {**params, "cursor": next_cursor}

    return stats


# Concurrent query runner (one need at a time)


async def _run_need_async(
    pending_queries: list[dict],
    mailto: str,
    model: SentenceTransformer,
    need_matrix: np.ndarray,
    need_ids: list[str],
    conn: sqlite3.Connection,
    pub_index: faiss.Index,
    pub_ids: list[str],
) -> list[dict]:
    """Run all pending queries for one need concurrently."""
    rate_limiter = _RateLimiter(OA_RATE_LIMIT)
    semaphore = asyncio.Semaphore(OA_CONCURRENCY)
    connector = aiohttp.TCPConnector(limit=OA_CONCURRENCY * 2, ssl=False)

    async def bounded(q: dict) -> dict:
        async with semaphore:
            return await _stream_query_async(
                session,
                q,
                mailto,
                model,
                need_matrix,
                need_ids,
                conn,
                pub_index,
                pub_ids,
                rate_limiter,
            )

    async with aiohttp.ClientSession(connector=connector) as session:
        return list(await asyncio.gather(*[bounded(q) for q in pending_queries]))


def load_checkpoint() -> dict:
    if CHECKPOINT_PATH.exists():
        try:
            return json.loads(CHECKPOINT_PATH.read_text())
        except (OSError, ValueError):
            pass
    return {"completed_query_keys": [], "query_stats": {}}


def save_checkpoint(ckpt: dict) -> None:
    CHECKPOINT_PATH.parent.mkdir(exist_ok=True)
    tmp = CHECKPOINT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(ckpt, indent=2))
    tmp.replace(CHECKPOINT_PATH)


# Main corpus build loop


def run_from_plan(needs_filter: list[str] | None = None) -> None:
    if not QUERY_PLAN_PATH.exists():
        sys.exit(
            f"ERROR: {QUERY_PLAN_PATH} not found.\n"
            "Run: venv/bin/python3 generate_openalex_plan.py"
        )

    mailto = get_mailto()

    # Need matrix, computed once, held in memory throughout
    print("Loading model and embedding need matrix...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    all_needs = json.loads(NEEDS_PATH.read_text())
    need_ids = [n["need_id"] for n in all_needs]
    need_matrix = embed_needs(all_needs, model)
    print(f"  Need matrix: {need_matrix.shape}  ({len(need_ids)} needs)")

    conn = get_db()
    pub_index, pub_ids = load_pub_faiss()
    ckpt = load_checkpoint()
    completed_keys: set[str] = set(ckpt.get("completed_query_keys", []))

    plan = json.loads(QUERY_PLAN_PATH.read_text())
    entries = plan["queries_by_need"]
    if needs_filter:
        entries = [e for e in entries if e["need_id"] in needs_filter]
        print(f"  Filtered to {len(entries)} need groups")

    total_queries = sum(len(e["queries"]) for e in entries)

    print(f"\n{'=' * 62}")
    print("OpenAlex Corpus Builder  (streaming embed, no bulk phase)")
    print(f"Corpus:        {corpus_size(conn):,} publications")
    print(f"FAISS:         {pub_index.ntotal} vectors")
    print(f"RAM:           {get_ram_pct():.1f}%")
    print(f"Need groups:   {len(entries)}")
    print(f"Total queries: {total_queries}")
    print(f"Completed:     {len(completed_keys)} query-keys")
    print(f"Score thresh:  {SCORE_THRESHOLD}  (per-page cosine, any need)")
    print(f"Mailto:        {mailto}")
    print(f"{'=' * 62}\n")

    for entry in entries:
        nid = entry["need_id"]
        title = entry.get("need_title", "")[:60]

        # Resolve concept IDs and build augmented queries
        concept_ids = _resolve_concept_ids(entry, all_needs)
        pending: list[dict] = []
        for q in entry["queries"]:
            ckey = f"{nid}::{q['query_id']}"
            if ckey in completed_keys:
                print(f"  [{q['query_id']}] already done — skipping")
                continue
            aug_filter = _augment_filter(q["openalex_filter"], concept_ids)
            pending.append({**q, "need_id": nid, "openalex_filter": aug_filter})

        if not pending:
            continue

        ram = get_ram_pct()
        if ram >= RAM_EXIT_PCT:
            print(f"  [RAM] {ram:.1f}% — saving and exiting.")
            save_pub_faiss(pub_index, pub_ids)
            save_checkpoint(ckpt)
            conn.close()
            return
        if ram >= RAM_PAUSE_PCT:
            wait_for_ram(RAM_PAUSE_PCT - 5, nid)

        print(f"\n[{nid}] {title}")
        if concept_ids:
            print(f"  concept filter: {concept_ids}")

        t0 = time.monotonic()
        all_stats = asyncio.run(
            _run_need_async(
                pending,
                mailto,
                model,
                need_matrix,
                need_ids,
                conn,
                pub_index,
                pub_ids,
            )
        )
        elapsed = time.monotonic() - t0

        # Summary + checkpoint per query
        for q, stats in zip(pending, all_stats):
            qid = q["query_id"]
            ckey = f"{nid}::{qid}"
            print(
                f"  [{qid}]  fetched={stats['fetched']}  "
                f"stage1={stats['stage1']}  scored={stats['scored']}  "
                f"stored={stats['stored']}"
            )
            completed_keys.add(ckey)
            ckpt["completed_query_keys"] = list(completed_keys)
            ckpt.setdefault("query_stats", {})[ckey] = stats

        save_pub_faiss(pub_index, pub_ids)
        save_checkpoint(ckpt)

        need_stored = sum(s["stored"] for s in all_stats)
        need_fetched = sum(s["fetched"] for s in all_stats)
        print(
            f"  [{nid}] done  {need_fetched} fetched → {need_stored} stored  "
            f"({elapsed:.0f}s)  corpus={corpus_size(conn):,}  faiss={pub_index.ntotal}"
        )

    print(f"\n{'=' * 62}")
    print("OpenAlex expansion complete.")
    print(f"Final corpus: {corpus_size(conn):,} publications")
    print(f"Final FAISS:  {pub_index.ntotal} vectors")
    print(f"{'=' * 62}")
    print("\nNext steps:")
    print("  1. venv/bin/python3 step10_runner.py --clear-checkpoint --live")
    print("  2. venv/bin/python3 openalex_corpus_builder.py --expand-citations")
    conn.close()


# Full-text utilities, called by step10_runner for Tier 1 survivors only


def fetch_pmc_fulltext(pmcid: str, ncbi_key: str) -> str:
    pmcid_clean = pmcid.replace("PMC", "").strip()
    params = {"db": "pmc", "id": pmcid_clean, "rettype": "full", "retmode": "xml"}
    if ncbi_key:
        params["api_key"] = ncbi_key
    try:
        resp = requests.get(PMC_EFETCH_URL, params=params, timeout=30)
        if resp.status_code != 200:
            return ""
        text = re.sub(r"<[^>]+>", " ", resp.text)
        return re.sub(r"\s+", " ", text).strip()[:100_000]
    except Exception:
        return ""


async def _check_unpaywall_async(
    session: aiohttp.ClientSession,
    doi: str,
    mailto: str,
    semaphore: asyncio.Semaphore,
) -> tuple[str, str]:
    if not doi:
        return doi, ""
    async with semaphore:
        try:
            async with session.get(
                f"{UNPAYWALL_URL}/{doi}",
                params={"email": mailto},
                timeout=aiohttp.ClientTimeout(total=8),
            ) as resp:
                if resp.status != 200:
                    return doi, ""
                data = await resp.json(content_type=None)
                loc = data.get("best_oa_location") or {}
                return doi, (
                    loc.get("url_for_pdf") or loc.get("url_for_landing_page") or ""
                )
        except Exception:
            return doi, ""


async def check_unpaywall_batch_async(
    doi_list: list[str], mailto: str
) -> dict[str, str]:
    """Looks up open-access links on Unpaywall in one async batch, for step10_runner.
    Call it only for works with is_oa True and no oa_url.
    """
    semaphore = asyncio.Semaphore(UP_CONCURRENCY)
    connector = aiohttp.TCPConnector(limit=UP_CONCURRENCY * 2, ssl=False)
    async with aiohttp.ClientSession(connector=connector) as session:
        results = await asyncio.gather(
            *[
                _check_unpaywall_async(session, doi, mailto, semaphore)
                for doi in doi_list
            ]
        )
    return {doi: url for doi, url in results if doi}


def check_unpaywall(doi: str, mailto: str) -> str:
    """Synchronous single-DOI Unpaywall (step10_runner compatibility)."""
    if not doi:
        return ""
    try:
        resp = requests.get(
            f"{UNPAYWALL_URL}/{doi}", params={"email": mailto}, timeout=8
        )
        if resp.status_code != 200:
            return ""
        loc = resp.json().get("best_oa_location") or {}
        return loc.get("url_for_pdf") or loc.get("url_for_landing_page") or ""
    except Exception:
        return ""


# Citation network expansion


def expand_citations(needs_filter: list[str] | None = None) -> None:
    """Expand corpus via references + forward citations of Tier 2 publications."""
    mailto = get_mailto()
    verdicts_path = Path("outputs/ai_verdicts.json")
    if not verdicts_path.exists():
        print("No ai_verdicts.json found — run the pipeline first.")
        return

    verdicts: list[dict] = json.loads(verdicts_path.read_text())
    tier2_pub_ids = [
        v["patent_id"]
        for v in verdicts
        if v.get("source_type") == "PUBLICATION"
        and v.get("tier2_verdict") not in (None, "NO_MATCH")
    ]
    if not tier2_pub_ids:
        print("No Tier 2 publications found.")
        return

    print(f"Citation expansion: {len(tier2_pub_ids)} Tier 2 publications")

    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    all_needs = json.loads(NEEDS_PATH.read_text())
    need_ids = [n["need_id"] for n in all_needs]
    need_matrix = embed_needs(all_needs, model)

    conn = get_db()
    pub_index, pub_ids = load_pub_faiss()
    ckpt = load_checkpoint()
    expanded = set(ckpt.get("citation_expanded", []))
    faiss_dirty = False

    for pub_id in tier2_pub_ids:
        if pub_id in expanded:
            continue
        print(f"\n  Expanding {pub_id}...")
        try:
            resp = requests.get(
                f"{BASE_URL}/works/{pub_id.split('/')[-1]}",
                params={"mailto": mailto},
                timeout=REQUEST_TIMEOUT,
            )
            work = resp.json() if resp.status_code == 200 else None
        except Exception:
            work = None
        if not work:
            continue

        ref_ids = [r.split("/")[-1] for r in (work.get("referenced_works") or [])]
        print(f"    refs: {len(ref_ids)}")

        candidate_works: list[dict] = []
        for ref_id in ref_ids[:50]:
            if not pub_exists(conn, ref_id):
                time.sleep(1.0 / OA_RATE_LIMIT)
                try:
                    r = requests.get(
                        f"{BASE_URL}/works/{ref_id}",
                        params={"mailto": mailto},
                        timeout=REQUEST_TIMEOUT,
                    )
                    if r.status_code == 200:
                        candidate_works.append(r.json())
                except (requests.RequestException, ValueError):
                    pass

        fwd_q = {
            "need_id": "citation_expansion",
            "query_id": f"cites_{pub_id}",
            "openalex_filter": (
                f"cites:{pub_id},type:article,has_abstract:true,publication_year:>1989"
            ),
            "description": f"papers citing {pub_id}",
        }
        asyncio.run(
            _run_need_async(
                [fwd_q],
                mailto,
                model,
                need_matrix,
                need_ids,
                conn,
                pub_index,
                pub_ids,
            )
        )
        faiss_dirty = True

        expanded.add(pub_id)
        ckpt["citation_expanded"] = list(expanded)
        save_checkpoint(ckpt)

    if faiss_dirty:
        save_pub_faiss(pub_index, pub_ids)
    print(f"\nDone. Corpus: {corpus_size(conn):,}  FAISS: {pub_index.ntotal}")
    conn.close()


# Status / clear


def print_status() -> None:
    ckpt = load_checkpoint()
    done = len(ckpt.get("completed_query_keys", []))
    plan = json.loads(QUERY_PLAN_PATH.read_text()) if QUERY_PLAN_PATH.exists() else {}
    total = sum(len(e["queries"]) for e in plan.get("queries_by_need", []))
    conn = get_db()
    print(f"OpenAlex checkpoint: {done}/{total} queries done")
    print(f"Publications corpus: {corpus_size(conn):,}")
    idx, _ = load_pub_faiss()
    print(f"Publications FAISS:  {idx.ntotal} vectors")
    conn.close()


def clear_checkpoint() -> None:
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
        print("OpenAlex checkpoint cleared.")
    else:
        print("No checkpoint to clear.")


# CLI


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OpenAlex corpus builder — streaming embed-and-score"
    )
    parser.add_argument("--needs", nargs="*", metavar="ID")
    parser.add_argument("--expand-citations", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args()

    if args.status:
        print_status()
    elif args.clear:
        clear_checkpoint()
    elif args.expand_citations:
        expand_citations(needs_filter=args.needs)
    else:
        run_from_plan(needs_filter=args.needs)


if __name__ == "__main__":
    main()
