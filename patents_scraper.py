"""Fetches a patent's claims, from the local cache when they are there and otherwise
from its Google Patents page.

The page's JSON-LD data is read first, with its claim elements as the fallback, and live
results are written back to the cache. Returns None when no claims can be found, so
callers have to handle None.
"""

import json
import re
import sqlite3
import time
from typing import Any

import requests
from bs4 import BeautifulSoup

import config

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

_MOCK_CLAIMS = [
    {
        "claim_number": 1,
        "claim_type": "independent",
        "claim_text": (
            "MOCK Claim 1: A portable medical device comprising: "
            "a sensor array configured to detect physiological parameters; "
            "a processing unit operably connected to said sensor array; "
            "and a display unit configured to present results to a user."
        ),
        "depends_on": None,
    },
    {
        "claim_number": 2,
        "claim_type": "dependent",
        "claim_text": (
            "MOCK Claim 2: The device of claim 1, wherein the sensor array "
            "is configured to operate without requiring external power."
        ),
        "depends_on": 1,
    },
    {
        "claim_number": 3,
        "claim_type": "dependent",
        "claim_text": (
            "MOCK Claim 3: The device of claim 1, wherein the housing "
            "is formed from injection-molded polycarbonate rated for sterilization."
        ),
        "depends_on": 1,
    },
]


# Public API


def fetch_claims(
    patent_id: str, grant_date: str = "", jurisdiction: str = ""
) -> list[dict[str, Any]] | None:
    """Returns the parsed claims for a patent, or None on failure.

    The cache is tried first, then USPTO bulk XML when bulkdata.uspto.gov is reachable
    (US only), then Google Patents. A missing jurisdiction is looked up in the patents
    table so EP and WO patents get the right URL. Dry runs return _MOCK_CLAIMS without
    any request.
    """
    if config.DRY_RUN:
        return _MOCK_CLAIMS

    import patent_cache

    conn = sqlite3.connect(str(config.DB_PATH))
    try:
        patent_cache.init_db(conn)
        # Auto-lookup jurisdiction from DB so Lens EP/WO patents get correct fetch URLs
        if not jurisdiction:
            row = conn.execute(
                "SELECT jurisdiction, grant_date FROM patents WHERE patent_id = ?",
                (patent_id,),
            ).fetchone()
            if row:
                jurisdiction = row[0] or ""
                if not grant_date and row[1]:
                    grant_date = row[1]
        result = patent_cache.get_or_fetch_claims(
            conn, patent_id, grant_date, jurisdiction=jurisdiction or "US"
        )
        if result is not None:
            return result
    finally:
        conn.close()

    # Hard fallback: scrape Google directly without caching
    # (happens only if DB is inaccessible)
    html = fetch_patent_page(patent_id)
    if html is None:
        return None
    claims = parse_claims_from_json_ld(html)
    if claims:
        return claims
    return parse_claims_from_html(html)


def fetch_patent_page(patent_id: str) -> str | None:
    """Fetch the raw HTML for a Google Patents page, with retries."""
    url = f"https://patents.google.com/patent/US{patent_id}/en"

    for attempt in range(config.SCRAPER_MAX_RETRIES):
        try:
            time.sleep(config.SCRAPER_DELAY_SEC)
            resp = requests.get(url, headers=HEADERS, timeout=config.SCRAPER_TIMEOUT)
            if resp.status_code == 200:
                return resp.text
            if resp.status_code == 404:
                print(f"  [scraper] 404 for {patent_id}")
                return None
            if resp.status_code == 429:
                wait = config.SCRAPER_DELAY_SEC * (2 ** (attempt + 1))
                print(f"  [scraper] 429 rate-limited, waiting {wait:.0f}s...")
                time.sleep(wait)
                continue
            print(f"  [scraper] HTTP {resp.status_code} for {patent_id}")
            return None
        except requests.RequestException as e:
            print(f"  [scraper] Request error (attempt {attempt + 1}): {e}")
            if attempt < config.SCRAPER_MAX_RETRIES - 1:
                time.sleep(config.SCRAPER_DELAY_SEC * 2)

    print(
        f"  [scraper] Failed to fetch {patent_id} after {config.SCRAPER_MAX_RETRIES} attempts"
    )
    return None


def parse_claims_from_json_ld(html: str) -> list[dict[str, Any]] | None:
    """Extracts claims from the JSON-LD block that Google Patents embeds in each page."""
    soup = BeautifulSoup(html, "html.parser")
    scripts = soup.find_all("script", {"type": "application/ld+json"})

    for script in scripts:
        try:
            data = json.loads(script.string or "")
        except (json.JSONDecodeError, TypeError):
            continue

        # JSON-LD may be a list or a single object
        items = data if isinstance(data, list) else [data]
        for item in items:
            claims_raw = item.get("claims")
            if claims_raw:
                return _parse_claims_text(claims_raw)

    return None


def parse_claims_from_html(html: str) -> list[dict[str, Any]] | None:
    """Extracts claims from the page's claim elements, for pages without usable JSON-LD."""
    soup = BeautifulSoup(html, "html.parser")
    claim_divs = soup.find_all("div", {"class": re.compile(r"\bclaim\b")})

    if not claim_divs:
        claim_divs = soup.find_all("claim")

    if not claim_divs:
        return None

    claims = []
    for i, div in enumerate(claim_divs, 1):
        text = div.get_text(separator=" ", strip=True)
        if not text:
            continue
        dep = _extract_dependency(text)
        claims.append(
            {
                "claim_number": i,
                "claim_type": "dependent" if dep else "independent",
                "claim_text": text,
                "depends_on": dep,
            }
        )

    return claims if claims else None


def _parse_claims_text(claims_raw: Any) -> list[dict[str, Any]] | None:
    """
    Parse claims from JSON-LD value, which may be a string blob or a list.
    Deduplicates by normalised claim text to handle Google Patents pages that
    repeat the same claim text multiple times across JSON-LD blocks.
    """
    if isinstance(claims_raw, list):
        claims = []
        seen: set[str] = set()
        for _i, item in enumerate(claims_raw, 1):
            text = item.get("claimText", "") if isinstance(item, dict) else str(item)
            text = text.strip()
            if not text:
                continue
            norm = text[:120]  # normalise on first 120 chars for dedup
            if norm in seen:
                continue
            seen.add(norm)
            dep = _extract_dependency(text)
            claims.append(
                {
                    "claim_number": len(claims) + 1,  # renumber after dedup
                    "claim_type": "dependent" if dep else "independent",
                    "claim_text": text,
                    "depends_on": dep,
                }
            )
        return claims if claims else None

    if isinstance(claims_raw, str):
        # split where a line starts with "N.", so "(1)" inside a claim is not a new claim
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
            dep = _extract_dependency(seg)
            claims.append(
                {
                    "claim_number": claim_num,
                    "claim_type": "dependent" if dep else "independent",
                    "claim_text": seg,
                    "depends_on": dep,
                }
            )
        return claims if claims else None

    return None


def _extract_dependency(text: str) -> int | None:
    """Return the claim number this claim depends on, or None."""
    match = re.search(r"claim[s]?\s+(\d+)", text, re.IGNORECASE)
    if match:
        # Only count as dependency if it appears early in the claim
        pos = match.start()
        if pos < 120:
            return int(match.group(1))
    return None


# Quick test

if __name__ == "__main__":
    if config.DRY_RUN:
        print("DRY_RUN mode — returning mock claims")
        claims = fetch_claims("4123456")
        for c in claims:
            print(
                f"  Claim {c['claim_number']} ({c['claim_type']}): {c['claim_text'][:80]}..."
            )
    else:
        test_id = "4123456"
        print(f"Fetching claims for US{test_id}...")
        claims = fetch_claims(test_id)
        if claims:
            print(f"  Found {len(claims)} claims")
            for c in claims[:3]:
                print(
                    f"  Claim {c['claim_number']} ({c['claim_type']}): {c['claim_text'][:100]}..."
                )
        else:
            print("  No claims found")
