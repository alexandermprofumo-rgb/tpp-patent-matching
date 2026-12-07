"""Calls the NCBI E-utilities to search PubMed, fetch article metadata and PMC full
text, and filter articles by type, year and abstract length.

Requests are capped at 8 per second with an API key (NCBI allows 10) and 3 without.

    articles = search_and_fetch(query="lateral flow assay point-of-care E. coli", max_results=10, min_year=2000)
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET

import requests

import config


_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# Minimum abstract length (chars) to be considered useful
_MIN_ABSTRACT_LEN = 100

# Publication types that indicate implementation-relevant content.
# We EXCLUDE pure case reports, editorials, letters, comments.
_ELIGIBLE_PUBLICATION_TYPES = {
    "Journal Article",
    "Review",
    "Systematic Review",
    "Meta-Analysis",
    "Clinical Trial",
    "Randomized Controlled Trial",
    "Comparative Study",
    "Validation Study",
    "Multicenter Study",
    "Technical Report",
}

# Rate limit: with key = 10/s; without = 3/s. We use conservative values.
_RATE_LIMIT_WITH_KEY = 8  # requests per second
_RATE_LIMIT_NO_KEY = 3

# Oldest year for eligible publications (matches typical patent expiry window)
_MIN_YEAR_DEFAULT = 1980


# Rate limiter (simple inter-request delay)


class _RateLimiter:
    def __init__(self, rps: int) -> None:
        self._delay = 1.0 / rps
        self._last: float = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last
        if elapsed < self._delay:
            time.sleep(self._delay - elapsed)
        self._last = time.monotonic()


_limiter: _RateLimiter | None = None


def _get_limiter() -> _RateLimiter:
    global _limiter
    if _limiter is None:
        rps = _RATE_LIMIT_WITH_KEY if config.NCBI_API_KEY else _RATE_LIMIT_NO_KEY
        _limiter = _RateLimiter(rps)
    return _limiter


def _api_key_params() -> dict:
    params: dict = {}
    if config.NCBI_API_KEY:
        params["api_key"] = config.NCBI_API_KEY
    return params


# Core E-utilities calls


def esearch(
    query: str,
    db: str = "pubmed",
    retmax: int = 20,
    min_year: int | None = None,
    max_year: int | None = None,
) -> list[str]:
    """
    Search PubMed and return up to `retmax` PMIDs (most-recent first).

    Args:
        query:    Entrez query string (boolean operators supported).
        db:       Entrez database (default: 'pubmed').
        retmax:   Maximum number of PMIDs to return.
        min_year: If set, appends `AND {min_year}:3000[dp]` date filter.
        max_year: If set, appends `AND 1000:{max_year}[dp]` date filter.

    Returns:
        List of PMID strings (may be empty).
    """
    date_parts = []
    if min_year:
        date_parts.append(f"{min_year}[pdat]")
    if max_year:
        date_parts.append(f"{max_year}[pdat]")
    full_query = query
    if date_parts:
        full_query = f"({query}) AND {' AND '.join(date_parts)}"

    params = {
        "db": db,
        "term": full_query,
        "retmax": retmax,
        "retmode": "json",
        "sort": "relevance",
        **_api_key_params(),
    }

    _get_limiter().wait()
    try:
        resp = requests.get(f"{_BASE_URL}/esearch.fcgi", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        return data.get("esearchresult", {}).get("idlist", [])
    except Exception as exc:
        print(f"[pubmed_fetcher] esearch error: {exc}")
        return []


def efetch(pmids: list[str], db: str = "pubmed") -> list[dict]:
    """
    Fetch article metadata for a list of PMIDs.

    Returns a list of dicts with keys:
        pmid, title, abstract, authors, journal, year, doi, pmc_id,
        mesh_terms, publication_type
    """
    if not pmids:
        return []

    params = {
        "db": db,
        "id": ",".join(pmids),
        "retmode": "xml",
        "rettype": "abstract",
        **_api_key_params(),
    }

    _get_limiter().wait()
    try:
        resp = requests.get(f"{_BASE_URL}/efetch.fcgi", params=params, timeout=30)
        resp.raise_for_status()
        return _parse_efetch_xml(resp.text)
    except Exception as exc:
        print(f"[pubmed_fetcher] efetch error: {exc}")
        return []


def fetch_pmc_fulltext(pmc_id: str) -> str | None:
    """
    Fetch plain-text full article from PMC Open Access subset.

    Args:
        pmc_id: PMC ID with or without 'PMC' prefix (e.g., 'PMC12345' or '12345').

    Returns:
        Plain-text string (may be very long), or None on failure.
    """
    # Normalize PMC ID
    if not pmc_id.startswith("PMC"):
        pmc_id = f"PMC{pmc_id}"

    params = {
        "db": "pmc",
        "id": pmc_id,
        "retmode": "xml",
        **_api_key_params(),
    }

    _get_limiter().wait()
    try:
        resp = requests.get(f"{_BASE_URL}/efetch.fcgi", params=params, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        texts = []
        for elem in root.iter():
            if elem.text and elem.text.strip():
                texts.append(elem.text.strip())
            if elem.tail and elem.tail.strip():
                texts.append(elem.tail.strip())
        return " ".join(texts) if texts else None
    except Exception as exc:
        print(f"[pubmed_fetcher] PMC full-text error for {pmc_id}: {exc}")
        return None


# XML parser


def _text(elem: ET.Element | None, default: str = "") -> str:
    if elem is None:
        return default
    return (elem.text or "").strip()


def _parse_efetch_xml(xml_text: str) -> list[dict]:
    """Parse PubMed efetch XML into a list of article dicts."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        print(f"[pubmed_fetcher] XML parse error: {exc}")
        return []

    articles: list[dict] = []
    for article_node in root.iter("PubmedArticle"):
        pmid_node = article_node.find(".//PMID")
        pmid = _text(pmid_node)
        if not pmid:
            continue

        medline = article_node.find("MedlineCitation")
        art = medline.find("Article") if medline is not None else None
        if art is None:
            continue

        title = _text(art.find("ArticleTitle"))

        # Abstract (may have multiple AbstractText nodes with labels)
        abstract_parts = []
        for ab in art.findall(".//AbstractText"):
            label = ab.get("Label", "")
            text = (ab.text or "").strip()
            if text:
                if label:
                    abstract_parts.append(f"{label}: {text}")
                else:
                    abstract_parts.append(text)
        abstract = " ".join(abstract_parts)

        # Authors
        authors = []
        for author in art.findall(".//Author"):
            last = _text(author.find("LastName"))
            first = _text(author.find("ForeName"))
            if last:
                authors.append(f"{last} {first}".strip())

        # Journal
        journal_node = art.find(".//Journal/Title")
        journal = _text(journal_node)

        # Year
        year: int | None = None
        for y_path in [
            ".//PubDate/Year",
            ".//PubDate/MedlineDate",
            ".//ArticleDate/Year",
        ]:
            yn = art.find(y_path)
            if yn is not None and yn.text:
                try:
                    year = int(yn.text[:4])
                    break
                except ValueError:
                    pass

        # DOI
        doi = ""
        for id_node in art.findall(".//ArticleId"):
            if id_node.get("IdType") == "doi":
                doi = _text(id_node)
                break

        # PMC ID
        pmc_id = ""
        for id_node in article_node.findall(".//ArticleId"):
            if id_node.get("IdType") == "pmc":
                pmc_id = _text(id_node)
                break

        # MeSH terms
        mesh_terms = [
            _text(mh.find("DescriptorName"))
            for mh in (medline.findall(".//MeshHeading") if medline else [])
        ]
        mesh_terms = [m for m in mesh_terms if m]

        # Publication type(s)
        pub_types = [
            _text(pt) for pt in art.findall(".//PublicationTypeList/PublicationType")
        ]

        articles.append(
            {
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "journal": journal,
                "year": year,
                "doi": doi,
                "pmc_id": pmc_id,
                "mesh_terms": mesh_terms,
                "publication_type": pub_types[0] if pub_types else "",
                "pub_types_all": pub_types,
            }
        )

    return articles


# Metadata eligibility filter


def metadata_filter(
    articles: list[dict],
    min_year: int = _MIN_YEAR_DEFAULT,
    min_abstract_len: int = _MIN_ABSTRACT_LEN,
) -> list[dict]:
    """Keeps the articles from efetch() that are from min_year or later, have an
    abstract of at least min_abstract_len characters, and have an eligible
    publication type.

    An empty publication type is let through, since NCBI sometimes omits it. Returns the
    filtered list, which may be empty.
    """
    kept = []
    for art in articles:
        year = art.get("year")
        if year is not None and year < min_year:
            continue
        if len(art.get("abstract", "")) < min_abstract_len:
            continue
        pt = art.get("publication_type", "")
        if pt and pt not in _ELIGIBLE_PUBLICATION_TYPES:
            continue
        kept.append(art)
    return kept


# Convenience: search + fetch + filter in one call


def search_and_fetch(
    query: str,
    max_results: int = 10,
    min_year: int = _MIN_YEAR_DEFAULT,
) -> list[dict]:
    """Searches PubMed, fetches the results and filters them with metadata_filter.

    Twice max_results are fetched to allow for filtering, and the list is trimmed to
    max_results afterwards.
    """
    # Over-fetch to compensate for filter drop-off
    pmids = esearch(query, retmax=max_results * 2, min_year=min_year)
    if not pmids:
        return []

    articles = efetch(pmids)
    filtered = metadata_filter(articles, min_year=min_year)
    return filtered[:max_results]
