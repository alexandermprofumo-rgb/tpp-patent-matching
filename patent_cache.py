"""Keeps patent full text in the patent_full_text table, filling it on first request
from USPTO bulk XML or from Google Patents.

Lookups try the table first, then USPTO bulk data where the network allows it, then
Google Patents at about 15 seconds per patent. Every step that reads claims goes through
this cache. Bulk file names are ipgYYMMDD.zip (XML 4.0) from 2005, pgYYMMDD.zip (XML
1.5) for 2002 to 2004, and pgYYJJJ.zip (APS/SGML with a Julian day) before 2002.
"""

import json
import random
import re
import sqlite3
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup


BULK_BASE = "https://bulkdata.uspto.gov/data/patent/grant/redbook/fulltext"
BULK_CACHE_DIR = Path("bulk_data")  # local directory for downloaded ZIP files
GOOGLE_DELAY_MIN = 3.0  # minimum seconds between Google Patents requests
GOOGLE_DELAY_MAX = 8.0  # maximum seconds between Google Patents requests
GOOGLE_TIMEOUT = 20
# Exponential backoff waits after consecutive failures (seconds)
GOOGLE_BACKOFF = [30, 60, 120]
GOOGLE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

_BULK_REACHABLE: bool | None = None  # cached connectivity probe result


# Schema

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS patent_full_text (
    patent_id        TEXT PRIMARY KEY,
    title            TEXT,
    abstract         TEXT,
    claims_text      TEXT,
    description_text TEXT,
    inventors        TEXT,
    assignee         TEXT,
    grant_date       TEXT,
    filing_date      TEXT,
    source           TEXT,
    cached_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(CREATE_TABLE_SQL)
    conn.commit()


# Cache read / write


def get_cached(conn: sqlite3.Connection, patent_id: str) -> dict | None:
    """Return the full cached record for patent_id, or None if not cached."""
    row = conn.execute(
        "SELECT patent_id, title, abstract, claims_text, description_text, "
        "inventors, assignee, grant_date, filing_date, source "
        "FROM patent_full_text WHERE patent_id = ?",
        (patent_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "patent_id": row[0],
        "title": row[1],
        "abstract": row[2],
        "claims_text": row[3],
        "description_text": row[4],
        "inventors": row[5],
        "assignee": row[6],
        "grant_date": row[7],
        "filing_date": row[8],
        "source": row[9],
    }


def get_cached_claims(conn: sqlite3.Connection, patent_id: str) -> list[dict] | None:
    """
    Return parsed claims list from cache, or None if not cached.
    Claims are stored as JSON-encoded list[dict] in claims_text.
    """
    row = conn.execute(
        "SELECT claims_text FROM patent_full_text WHERE patent_id = ?",
        (patent_id,),
    ).fetchone()
    if row is None or not row[0]:
        return None
    try:
        return json.loads(row[0])
    except (json.JSONDecodeError, TypeError):
        return None


def get_cached_abstract(conn: sqlite3.Connection, patent_id: str) -> str | None:
    """Return cached abstract string, or None if not cached."""
    row = conn.execute(
        "SELECT abstract FROM patent_full_text WHERE patent_id = ?",
        (patent_id,),
    ).fetchone()
    return row[0] if row and row[0] else None


def store_full_text(
    conn: sqlite3.Connection,
    patent_id: str,
    *,
    title: str = "",
    abstract: str = "",
    claims: list[dict] | None = None,
    description_text: str = "",
    inventors: str = "",
    assignee: str = "",
    grant_date: str = "",
    filing_date: str = "",
    source: str = "google_patents",
) -> None:
    """
    Upsert a full-text record.  claims is stored as JSON.
    Only non-empty fields overwrite existing values.
    """
    claims_json = json.dumps(claims) if claims is not None else None
    conn.execute(
        """
        INSERT INTO patent_full_text
            (patent_id, title, abstract, claims_text, description_text,
             inventors, assignee, grant_date, filing_date, source, cached_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(patent_id) DO UPDATE SET
            title            = COALESCE(NULLIF(excluded.title,''),            title),
            abstract         = COALESCE(NULLIF(excluded.abstract,''),         abstract),
            claims_text      = COALESCE(NULLIF(excluded.claims_text,''),      claims_text),
            description_text = COALESCE(NULLIF(excluded.description_text,''), description_text),
            inventors        = COALESCE(NULLIF(excluded.inventors,''),        inventors),
            assignee         = COALESCE(NULLIF(excluded.assignee,''),         assignee),
            grant_date       = COALESCE(NULLIF(excluded.grant_date,''),       grant_date),
            filing_date      = COALESCE(NULLIF(excluded.filing_date,''),      filing_date),
            source           = excluded.source,
            cached_at        = CURRENT_TIMESTAMP
        """,
        (
            patent_id,
            title,
            abstract,
            claims_json,
            description_text,
            inventors,
            assignee,
            grant_date,
            filing_date,
            source,
        ),
    )
    conn.commit()


# USPTO bulk data URL construction


def _grant_date_to_bulk_url(grant_date: str) -> tuple[str, str]:
    """Returns (url, format_version) of the USPTO weekly ZIP for a grant date given as
    YYYY-MM-DD or YYYYMMDD.

    The format is xml_v4 (ipgYYMMDD.zip) from 2005-01-04, xml_v15 (pgYYMMDD.zip) from
    2002 through 2004, and aps (pgYYJJJ.zip with a Julian day) before 2002.
    """
    # Normalise to datetime
    date_str = grant_date.replace("-", "")
    dt = datetime.strptime(date_str[:8], "%Y%m%d")

    year = dt.strftime("%Y")
    yy = dt.strftime("%y")
    mm = dt.strftime("%m")
    dd = dt.strftime("%d")

    if dt >= datetime(2005, 1, 4):
        fname = f"ipg{yy}{mm}{dd}.zip"
        fmt = "xml_v4"
    elif dt >= datetime(2002, 1, 1):
        fname = f"pg{yy}{mm}{dd}.zip"
        fmt = "xml_v15"
    else:
        # Julian day (3-digit, zero-padded)
        jday = dt.timetuple().tm_yday
        fname = f"pg{yy}{jday:03d}.zip"
        fmt = "aps"

    url = f"{BULK_BASE}/{year}/{fname}"
    return url, fmt


def is_bulk_data_reachable() -> bool:
    """Probe bulkdata.uspto.gov once; cache result for the process lifetime."""
    global _BULK_REACHABLE
    if _BULK_REACHABLE is not None:
        return _BULK_REACHABLE
    try:
        resp = requests.head(BULK_BASE, timeout=5)
        _BULK_REACHABLE = resp.status_code < 500
    except Exception:
        _BULK_REACHABLE = False
    return _BULK_REACHABLE


# USPTO bulk XML parsing, XML v4.0 (2005+)


def _extract_text_from_elements(el) -> str:
    """Recursively collect text from an lxml/BS4 element."""
    if el is None:
        return ""
    return " ".join(el.get_text(" ", strip=True).split())


def _parse_xml_v4_patent(patent_xml: str) -> dict:
    """Parse a single <us-patent-grant> XML document (v4.0)."""
    soup = BeautifulSoup(patent_xml, "xml")

    # Patent number
    doc_num_el = soup.find("publication-reference")
    patent_id = ""
    if doc_num_el:
        dn = doc_num_el.find("doc-number")
        patent_id = dn.get_text(strip=True) if dn else ""

    # Title
    title_el = soup.find("invention-title")
    title = title_el.get_text(strip=True) if title_el else ""

    # Abstract
    abstract_el = soup.find("abstract")
    abstract = _extract_text_from_elements(abstract_el)

    # Claims, each <claim> element
    claims_parsed = []
    claims_el = soup.find("claims")
    if claims_el:
        for i, claim_el in enumerate(claims_el.find_all("claim"), 1):
            ct = claim_el.find("claim-text")
            text = (
                ct.get_text(" ", strip=True)
                if ct
                else claim_el.get_text(" ", strip=True)
            )
            # Detect dependency from "claim N" reference in first 120 chars
            dep = None
            dep_match = re.search(r"claim[s]?\s+(\d+)", text[:120], re.IGNORECASE)
            if dep_match:
                dep = int(dep_match.group(1))
            claims_parsed.append(
                {
                    "claim_number": i,
                    "claim_type": "dependent" if dep else "independent",
                    "claim_text": text,
                    "depends_on": dep,
                }
            )

    # Description
    desc_el = soup.find("description")
    description = _extract_text_from_elements(desc_el)[:50_000]  # cap at 50 KB

    # Inventors
    inventors_list = []
    for inv in soup.find_all("inventor"):
        last = inv.find("last-name")
        first = inv.find("first-name")
        if last:
            name = f"{first.get_text(strip=True)} {last.get_text(strip=True)}".strip()
            inventors_list.append(name)
    inventors = "; ".join(inventors_list)

    # Assignee
    assignee_el = soup.find("assignee")
    assignee = ""
    if assignee_el:
        org = assignee_el.find("orgname")
        assignee = org.get_text(strip=True) if org else ""

    # Dates
    pub_ref = soup.find("publication-reference")
    grant_date = ""
    if pub_ref:
        date_el = pub_ref.find("date")
        if date_el:
            raw = date_el.get_text(strip=True)
            if len(raw) == 8:
                grant_date = f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"

    app_ref = soup.find("application-reference")
    filing_date = ""
    if app_ref:
        date_el = app_ref.find("date")
        if date_el:
            raw = date_el.get_text(strip=True)
            if len(raw) == 8:
                filing_date = f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"

    return {
        "patent_id": patent_id,
        "title": title,
        "abstract": abstract,
        "claims": claims_parsed,
        "description_text": description,
        "inventors": inventors,
        "assignee": assignee,
        "grant_date": grant_date,
        "filing_date": filing_date,
    }


# USPTO bulk XML parsing, XML v1.5 (2002-2004)


def _parse_xml_v15_patent(patent_xml: str) -> dict:
    """Parse a single <PATDOC> XML document (v1.5, 2002-2004)."""
    soup = BeautifulSoup(patent_xml, "xml")

    # Patent number
    dnum = soup.find("DNUM")
    patent_id = (
        dnum.find("PDAT").get_text(strip=True) if dnum and dnum.find("PDAT") else ""
    )

    # Title
    title_el = soup.find("B540")
    title = (
        title_el.find("STEXT").get_text(strip=True)
        if title_el and title_el.find("STEXT")
        else ""
    )
    if not title:
        ti = soup.find("TI")
        title = _extract_text_from_elements(ti)

    # Abstract
    abstract_el = soup.find("SDOAB") or soup.find("BTEXT")
    abstract = _extract_text_from_elements(abstract_el)

    # Claims
    claims_parsed = []
    cl_section = soup.find("SDOCL") or soup.find("CL")
    if cl_section:
        for i, clm in enumerate(cl_section.find_all(re.compile(r"^CLM$", re.I)), 1):
            ct = clm.find("CLTEXT") or clm.find("PDAT")
            text = ct.get_text(" ", strip=True) if ct else clm.get_text(" ", strip=True)
            dep = None
            dep_match = re.search(r"claim[s]?\s+(\d+)", text[:120], re.IGNORECASE)
            if dep_match:
                dep = int(dep_match.group(1))
            claims_parsed.append(
                {
                    "claim_number": i,
                    "claim_type": "dependent" if dep else "independent",
                    "claim_text": text,
                    "depends_on": dep,
                }
            )

    # Description
    desc_el = soup.find("SDODE")
    description = _extract_text_from_elements(desc_el)[:50_000]

    # Inventors, B721 block
    inventors_list = []
    for inv in soup.find_all("B721"):
        snm = inv.find("SNM")
        fnm = inv.find("FNM")
        if snm:
            last = snm.find("STEXT") or snm
            first = fnm.find("STEXT") if fnm and fnm.find("STEXT") else fnm
            name = f"{_extract_text_from_elements(first)} {_extract_text_from_elements(last)}".strip()
            inventors_list.append(name)
    inventors = "; ".join(inventors_list)

    # Assignee, B731 block
    assignee_el = soup.find("B731")
    assignee = ""
    if assignee_el:
        on = assignee_el.find("ONM") or assignee_el.find("STEXT")
        assignee = _extract_text_from_elements(on)

    # Dates
    b110 = soup.find("B110")  # publication (grant) date area
    grant_date = ""
    if b110:
        date_el = soup.find("B140")
        if date_el:
            pdat = date_el.find("PDAT")
            raw = pdat.get_text(strip=True) if pdat else ""
            if len(raw) == 8:
                grant_date = f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"

    return {
        "patent_id": patent_id,
        "title": title,
        "abstract": abstract,
        "claims": claims_parsed,
        "description_text": description,
        "inventors": inventors,
        "assignee": assignee,
        "grant_date": grant_date,
        "filing_date": "",
    }


# USPTO bulk XML parsing, APS/SGML (pre-2002)


def _parse_aps_patent(text: str) -> dict:
    """
    Parse a single patent document from APS/SGML full-text format.
    Each field starts with a 4-char tag at column 0, data in columns 5+.
    Multi-line fields continue with leading whitespace.
    """
    lines = text.splitlines()
    fields: dict[str, list[str]] = {}
    current_tag: str | None = None

    for line in lines:
        if line and not line[0].isspace() and len(line) >= 4:
            tag = line[:4].strip()
            data = line[5:].strip() if len(line) > 5 else ""
            current_tag = tag
            fields.setdefault(tag, []).append(data)
        elif current_tag and line.strip():
            fields[current_tag].append(line.strip())

    def get(tag: str) -> str:
        return " ".join(fields.get(tag, [])).strip()

    patent_id = get("WKU").lstrip("0")  # strip leading zeros from 7-digit number
    title = get("TTL")
    abstract = get("ABST")
    inventors = get("INVT")
    assignee = get("ASSG")
    grant_date_raw = get("ISD")  # e.g. 19990104
    grant_date = (
        f"{grant_date_raw[:4]}-{grant_date_raw[4:6]}-{grant_date_raw[6:]}"
        if len(grant_date_raw) == 8
        else ""
    )

    # Claims, everything between ACLM and the next section tag
    claims_raw = get("ACLM")
    claims_parsed = []
    if claims_raw:
        # Split on claim number boundaries: digit(s) followed by period
        segments = re.split(r"(?<!\w)(\d+)\.\s+", claims_raw)
        i = 1
        while i < len(segments) - 1:
            try:
                cnum = int(segments[i])
                ctext = segments[i + 1].strip()
                dep = None
                dep_match = re.search(r"claim[s]?\s+(\d+)", ctext[:120], re.IGNORECASE)
                if dep_match:
                    dep = int(dep_match.group(1))
                claims_parsed.append(
                    {
                        "claim_number": cnum,
                        "claim_type": "dependent" if dep else "independent",
                        "claim_text": f"{cnum}. {ctext}",
                        "depends_on": dep,
                    }
                )
                i += 2
            except (ValueError, IndexError):
                i += 1

    description = get("DETD")[:50_000]

    return {
        "patent_id": patent_id,
        "title": title,
        "abstract": abstract,
        "claims": claims_parsed,
        "description_text": description,
        "inventors": inventors,
        "assignee": assignee,
        "grant_date": grant_date,
        "filing_date": "",
    }


# Bulk data fetch and extract


def _download_bulk_file(url: str, local_path: Path) -> bool:
    """Download a USPTO weekly ZIP to local_path. Returns True on success."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.exists():
        return True
    try:
        print(f"  [bulk] Downloading {url} ...")
        resp = requests.get(url, stream=True, timeout=120)
        if resp.status_code != 200:
            print(f"  [bulk] HTTP {resp.status_code} for {url}")
            return False
        with open(local_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                f.write(chunk)
        size_mb = local_path.stat().st_size / 1e6
        print(f"  [bulk] Downloaded {local_path.name}  ({size_mb:.0f} MB)")
        return True
    except Exception as e:
        print(f"  [bulk] Download error: {e}")
        if local_path.exists():
            local_path.unlink()
        return False


def _find_patent_in_zip(zip_path: Path, patent_id: str, fmt: str) -> str | None:
    """
    Open the ZIP file and scan for a specific patent document.
    Returns the patent document as a string, or None if not found.
    """
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            if not names:
                return None
            fname = names[0]

            if fmt in ("xml_v4", "xml_v15"):
                return _find_patent_in_xml_stream(zf, fname, patent_id, fmt)
            elif fmt == "aps":
                return _find_patent_in_aps_stream(zf, fname, patent_id)
    except Exception as e:
        print(f"  [bulk] ZIP read error: {e}")
    return None


def _find_patent_in_xml_stream(
    zf: zipfile.ZipFile, fname: str, patent_id: str, fmt: str
) -> str | None:
    """
    Stream through a large multi-document XML file and extract the
    document containing patent_id.  Each document begins with <?xml.
    """
    # The search tag differs by format
    if fmt == "xml_v4":
        start_tag = b"<us-patent-grant"
        end_tag = b"</us-patent-grant>"
        id_needle = patent_id.encode()
    else:
        start_tag = b"<PATDOC"
        end_tag = b"</PATDOC>"
        id_needle = patent_id.encode()

    with zf.open(fname) as f:
        buf = b""
        in_doc = False
        doc_buf = b""

        while True:
            chunk = f.read(1 << 20)  # 1 MB at a time
            if not chunk:
                break
            buf += chunk

            while True:
                if not in_doc:
                    idx = buf.find(start_tag)
                    if idx == -1:
                        # Keep tail in case start_tag spans chunk boundary
                        buf = buf[-len(start_tag) :]
                        break
                    buf = buf[idx:]
                    in_doc = True
                    doc_buf = b""

                end_idx = buf.find(end_tag)
                if end_idx == -1:
                    doc_buf += buf
                    buf = b""
                    break

                doc_buf += buf[: end_idx + len(end_tag)]
                buf = buf[end_idx + len(end_tag) :]
                in_doc = False

                if id_needle in doc_buf:
                    return doc_buf.decode("utf-8", errors="replace")
                doc_buf = b""

    return None


def _find_patent_in_aps_stream(
    zf: zipfile.ZipFile, fname: str, patent_id: str
) -> str | None:
    """Extract a single patent from an APS text file by WKU tag."""
    # APS files may be large; stream line by line
    with zf.open(fname) as f:
        in_patent = False
        patent_lines: list[str] = []

        for raw_line in f:
            line = raw_line.decode("latin-1", errors="replace")
            if line.startswith("PATN"):
                if in_patent and patent_lines:
                    # past the target patent, so stop
                    break
                in_patent = False
                patent_lines = [line]
            elif patent_lines is not None:
                patent_lines.append(line)
                if line.startswith("WKU") and patent_id in line:
                    in_patent = True

        if in_patent and patent_lines:
            return "".join(patent_lines)
    return None


def _bulk_search_id(patent_id: str) -> str:
    """Returns the bare number used inside USPTO bulk XML, so US1234567B2 becomes
    1234567 and an older bare ID such as 1234567 is unchanged.
    """
    # Strip leading jurisdiction prefix (e.g. "US", "EP") and trailing kind code (e.g. "B2", "A1")
    m = re.match(r"^[A-Z]{2}[\s-]*0*(\d+)", patent_id)
    if m:
        return m.group(1)
    return patent_id


def cache_from_bulk(conn: sqlite3.Connection, patent_id: str, grant_date: str) -> bool:
    """
    Try to populate patent_full_text from USPTO bulk data.
    Downloads the weekly ZIP if not already cached locally.
    Returns True if caching succeeded.
    """
    if not is_bulk_data_reachable():
        return False
    try:
        url, fmt = _grant_date_to_bulk_url(grant_date)
    except Exception:
        return False

    year = grant_date[:4]
    local_zip = BULK_CACHE_DIR / year / Path(url).name

    if not _download_bulk_file(url, local_zip):
        return False

    # Use bare numeric ID for XML search; Lens IDs include jurisdiction prefix + kind code
    search_id = _bulk_search_id(patent_id)
    doc_text = _find_patent_in_zip(local_zip, search_id, fmt)
    if not doc_text:
        print(f"  [bulk] {patent_id} not found in {local_zip.name}")
        return False

    if fmt == "xml_v4":
        data = _parse_xml_v4_patent(doc_text)
    elif fmt == "xml_v15":
        data = _parse_xml_v15_patent(doc_text)
    else:
        data = _parse_aps_patent(doc_text)

    if not data.get("patent_id"):
        data["patent_id"] = patent_id

    store_full_text(
        conn,
        patent_id,
        title=data.get("title", ""),
        abstract=data.get("abstract", ""),
        claims=data.get("claims"),
        description_text=data.get("description_text", ""),
        inventors=data.get("inventors", ""),
        assignee=data.get("assignee", ""),
        grant_date=data.get("grant_date", "") or grant_date,
        filing_date=data.get("filing_date", ""),
        source="USPTO_BULK",
    )
    return True


# Google Patents fetch and cache


def _fetch_google_html(patent_id: str, jurisdiction: str = "US") -> str | None:
    """Returns the Google Patents page for a patent as HTML, or None.

    Requests are spaced by a random 3 to 8 seconds. Failures back off 30, 60 and then
    120 seconds before the patent is logged as fetch_failed. Works for every
    jurisdiction.
    """
    # Lens IDs already carry a jurisdiction prefix (US1234567B2); older US IDs are bare numbers
    if re.match(r"^[A-Z]{2}", patent_id):
        url = f"https://patents.google.com/patent/{patent_id}/en"
    elif jurisdiction == "US":
        url = f"https://patents.google.com/patent/US{patent_id}/en"
    else:
        url = f"https://patents.google.com/patent/{patent_id}/en"

    consecutive_failures = 0
    for attempt in range(3):
        try:
            time.sleep(random.uniform(GOOGLE_DELAY_MIN, GOOGLE_DELAY_MAX))
            resp = requests.get(url, headers=GOOGLE_HEADERS, timeout=GOOGLE_TIMEOUT)
            if resp.status_code == 200:
                return resp.text
            if resp.status_code == 404:
                return None
            if resp.status_code == 429:
                wait = GOOGLE_BACKOFF[
                    min(consecutive_failures, len(GOOGLE_BACKOFF) - 1)
                ]
                print(f"  [google] 429 for {patent_id} — waiting {wait}s")
                time.sleep(wait)
                consecutive_failures += 1
                continue
            print(f"  [google] HTTP {resp.status_code} for {patent_id}")
            consecutive_failures += 1
            wait = GOOGLE_BACKOFF[
                min(consecutive_failures - 1, len(GOOGLE_BACKOFF) - 1)
            ]
            time.sleep(wait)
        except requests.RequestException as e:
            print(f"  [google] Error (attempt {attempt + 1}) for {patent_id}: {e}")
            consecutive_failures += 1
            wait = GOOGLE_BACKOFF[
                min(consecutive_failures - 1, len(GOOGLE_BACKOFF) - 1)
            ]
            time.sleep(wait)

    print(f"  [google] 3 consecutive failures for {patent_id} — logging fetch_failed")
    return None


def _parse_google_html(html: str, patent_id: str) -> dict:
    """Extract abstract, claims, and description from a Google Patents page."""
    soup = BeautifulSoup(html, "html.parser")

    # Abstract, meta tag is fastest
    abstract = ""
    meta = soup.find("meta", {"name": "DC.description"})
    if meta and meta.get("content"):
        abstract = meta["content"].strip()

    # Title
    title = ""
    title_meta = soup.find("meta", {"name": "DC.title"})
    if title_meta and title_meta.get("content"):
        title = title_meta["content"].strip()
    if not title:
        og_title = soup.find("meta", {"property": "og:title"})
        if og_title:
            title = og_title.get("content", "").strip()

    # Claims, JSON-LD first
    claims_parsed: list[dict] | None = None
    scripts = soup.find_all("script", {"type": "application/ld+json"})
    for script in scripts:
        try:
            data = json.loads(script.string or "")
            items = data if isinstance(data, list) else [data]
            for item in items:
                raw = item.get("claims")
                if raw:
                    claims_parsed = _parse_claims_text(raw)
                    break
        except (ValueError, AttributeError, TypeError):
            continue

    # Claims, HTML fallback
    if not claims_parsed:
        claim_divs = soup.find_all("div", {"class": re.compile(r"\bclaim\b")})
        if not claim_divs:
            claim_divs = soup.find_all("claim")
        if claim_divs:
            claims_parsed = []
            for i, div in enumerate(claim_divs, 1):
                text = div.get_text(separator=" ", strip=True)
                if not text:
                    continue
                dep_match = re.search(r"claim[s]?\s+(\d+)", text[:120], re.IGNORECASE)
                dep = int(dep_match.group(1)) if dep_match else None
                claims_parsed.append(
                    {
                        "claim_number": i,
                        "claim_type": "dependent" if dep else "independent",
                        "claim_text": text,
                        "depends_on": dep,
                    }
                )

    # Description
    desc_section = soup.find("section", {"itemprop": "description"})
    if not desc_section:
        desc_section = soup.find("div", {"class": re.compile(r"\bdescription\b")})
    description = ""
    if desc_section:
        description = desc_section.get_text(separator=" ", strip=True)[:50_000]

    # Inventors
    inventors_list = []
    for inv in soup.find_all("dd", {"itemprop": "inventor"}):
        name = inv.get_text(strip=True)
        if name:
            inventors_list.append(name)
    inventors = "; ".join(inventors_list)

    # Assignee
    assignee = ""
    assg_el = soup.find("dd", {"itemprop": "assignee"})
    if assg_el:
        assignee = assg_el.get_text(strip=True)

    # Filing date
    filing_date = ""
    filed_el = soup.find("time", {"itemprop": "filingDate"})
    if filed_el:
        filing_date = filed_el.get("datetime", "").strip()

    return {
        "patent_id": patent_id,
        "title": title,
        "abstract": abstract,
        "claims": claims_parsed,
        "description_text": description,
        "inventors": inventors,
        "assignee": assignee,
        "grant_date": "",  # not reliably on the page
        "filing_date": filing_date,
    }


def _parse_claims_text(claims_raw: Any) -> list[dict] | None:
    """Parse claims from JSON-LD value (list or string)."""
    if isinstance(claims_raw, list):
        claims = []
        seen: set[str] = set()
        for item in claims_raw:
            text = item.get("claimText", "") if isinstance(item, dict) else str(item)
            text = text.strip()
            if not text:
                continue
            norm = text[:120]
            if norm in seen:
                continue
            seen.add(norm)
            dep_match = re.search(r"claim[s]?\s+(\d+)", text[:120], re.IGNORECASE)
            dep = int(dep_match.group(1)) if dep_match else None
            claims.append(
                {
                    "claim_number": len(claims) + 1,
                    "claim_type": "dependent" if dep else "independent",
                    "claim_text": text,
                    "depends_on": dep,
                }
            )
        return claims or None

    if isinstance(claims_raw, str):
        segments = re.split(r"(?m)(?=^\d+\.[ \t])", claims_raw.strip())
        claims = []
        seen: set[str] = set()
        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue
            num_match = re.match(r"^(\d+)\.\s*", seg)
            claim_num = int(num_match.group(1)) if num_match else len(claims) + 1
            norm = seg[:120]
            if norm in seen:
                continue
            seen.add(norm)
            dep_match = re.search(r"claim[s]?\s+(\d+)", seg[:120], re.IGNORECASE)
            dep = int(dep_match.group(1)) if dep_match else None
            claims.append(
                {
                    "claim_number": claim_num,
                    "claim_type": "dependent" if dep else "independent",
                    "claim_text": seg,
                    "depends_on": dep,
                }
            )
        return claims or None
    return None


def cache_from_google(
    conn: sqlite3.Connection,
    patent_id: str,
    grant_date: str = "",
    jurisdiction: str = "US",
) -> bool:
    """
    Fetch full text from Google Patents and store in cache.
    Returns True if at least abstract or claims were obtained.
    After 3 consecutive failures the patent is logged as fetch_failed and
    False is returned so the pipeline can continue without it.
    """
    html = _fetch_google_html(patent_id, jurisdiction=jurisdiction)
    if html is None:
        return False

    data = _parse_google_html(html, patent_id)
    has_content = bool(data.get("abstract") or data.get("claims"))
    if not has_content:
        return False

    store_full_text(
        conn,
        patent_id,
        title=data.get("title", ""),
        abstract=data.get("abstract", ""),
        claims=data.get("claims"),
        description_text=data.get("description_text", ""),
        inventors=data.get("inventors", ""),
        assignee=data.get("assignee", ""),
        grant_date=grant_date,
        filing_date=data.get("filing_date", ""),
        source="GOOGLE_PATENTS",
    )
    return True


# Unified public API (cache-first, with source fallback)


def get_or_fetch_full_text(
    conn: sqlite3.Connection,
    patent_id: str,
    grant_date: str = "",
    jurisdiction: str = "US",
) -> dict | None:
    """Returns the full text for patent_id, filling the cache if needed from USPTO bulk
    XML (US only) or else Google Patents.

    After three Google failures the patent is logged as fetch_failed and None is
    returned, so the pipeline carries on without it.
    """
    # Priority 1, local cache (instant)
    cached = get_cached(conn, patent_id)
    if cached:
        return cached

    # Priority 2, USPTO bulk XML (US patents only)
    if jurisdiction == "US" and grant_date:
        if cache_from_bulk(conn, patent_id, grant_date):
            return get_cached(conn, patent_id)

    # Priority 3, Google Patents scraping (all jurisdictions)
    if cache_from_google(conn, patent_id, grant_date, jurisdiction=jurisdiction):
        return get_cached(conn, patent_id)

    return None


def get_or_fetch_claims(
    conn: sqlite3.Connection,
    patent_id: str,
    grant_date: str = "",
    jurisdiction: str = "US",
) -> list[dict] | None:
    """
    Return parsed claims list for patent_id. Populates cache if needed.
    Returns None if claims cannot be retrieved.
    """
    cached_claims = get_cached_claims(conn, patent_id)
    if cached_claims is not None:
        return cached_claims

    full = get_or_fetch_full_text(
        conn, patent_id, grant_date, jurisdiction=jurisdiction
    )
    if full is None:
        return None
    return get_cached_claims(conn, patent_id)


def get_or_fetch_abstract(
    conn: sqlite3.Connection,
    patent_id: str,
    grant_date: str = "",
    jurisdiction: str = "US",
) -> str | None:
    """
    Return abstract for patent_id. Populates cache if needed.
    Checks patent_full_text first, then patents table, then fetches.
    """
    cached_abstract = get_cached_abstract(conn, patent_id)
    if cached_abstract:
        return cached_abstract

    # 2. patents table (already has abstract from corpus build)
    row = conn.execute(
        "SELECT abstract, jurisdiction FROM patents WHERE patent_id = ?", (patent_id,)
    ).fetchone()
    if row and row[0]:
        store_full_text(conn, patent_id, abstract=row[0], source="PATENTS_TABLE")
        return row[0]
    if row and row[1]:
        jurisdiction = row[1]  # use stored jurisdiction for fetch

    full = get_or_fetch_full_text(
        conn, patent_id, grant_date, jurisdiction=jurisdiction
    )
    if full:
        return full.get("abstract", "")
    return None


# Cache statistics (for reports)


def cache_stats(conn: sqlite3.Connection) -> dict:
    """Return a dict of cache coverage statistics."""
    total = conn.execute(
        "SELECT COUNT(*) FROM patents WHERE abstract IS NOT NULL"
    ).fetchone()[0]

    cached_any = conn.execute("SELECT COUNT(*) FROM patent_full_text").fetchone()[0]

    cached_with_claims = conn.execute(
        "SELECT COUNT(*) FROM patent_full_text "
        "WHERE claims_text IS NOT NULL AND claims_text != ''"
    ).fetchone()[0]

    cached_with_desc = conn.execute(
        "SELECT COUNT(*) FROM patent_full_text "
        "WHERE description_text IS NOT NULL AND description_text != ''"
    ).fetchone()[0]

    by_source = conn.execute(
        "SELECT source, COUNT(*) FROM patent_full_text GROUP BY source"
    ).fetchall()

    return {
        "corpus_size": total,
        "cached_any": cached_any,
        "cached_with_claims": cached_with_claims,
        "cached_with_desc": cached_with_desc,
        "uncached": total - cached_any,
        "by_source": dict(by_source),
    }
