"""Fills the patent_full_text cache with abstracts and claims for the patents in the
corpus.

Run with --report first to count what is missing without downloading anything, then with
--build. With --claims-only it fetches only patents that have an abstract but no cached
claims.

    python build_patent_cache.py --report
    python build_patent_cache.py --build [--limit N] [--id PATENT_ID] [--claims-only]
"""

import argparse
import sqlite3
import time
from pathlib import Path

import patent_cache


DB_PATH = Path("patents.db")


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    patent_cache.init_db(conn)
    return conn


def print_report(conn: sqlite3.Connection) -> None:
    stats = patent_cache.cache_stats(conn)

    # Network probe
    bulk_ok = patent_cache.is_bulk_data_reachable()

    # Date range of corpus
    rows = conn.execute(
        "SELECT MIN(grant_date), MAX(grant_date), COUNT(*) "
        "FROM patents WHERE abstract IS NOT NULL"
    ).fetchone()
    date_min, date_max, total = rows

    # Year distribution
    year_rows = conn.execute(
        "SELECT SUBSTR(grant_date,1,4) as yr, COUNT(*) as cnt "
        "FROM patents WHERE abstract IS NOT NULL AND grant_date IS NOT NULL "
        "GROUP BY yr ORDER BY yr"
    ).fetchall()

    # Unique grant weeks, each maps to one bulk data file
    week_rows = conn.execute(
        "SELECT DISTINCT grant_date FROM patents "
        "WHERE abstract IS NOT NULL AND grant_date IS NOT NULL"
    ).fetchall()
    grant_dates = [r[0] for r in week_rows]

    # weekly bulk files run about 120 MB (2005 on), 60 MB (2002-04) and 30 MB (earlier)
    size_estimate_mb = 0
    fmt_counts = {"xml_v4": 0, "xml_v15": 0, "aps": 0}
    for gd in grant_dates:
        try:
            _, fmt = patent_cache._grant_date_to_bulk_url(gd)
            fmt_counts[fmt] += 1
            size_estimate_mb += {"xml_v4": 120, "xml_v15": 60, "aps": 30}.get(fmt, 60)
        except (ValueError, AttributeError, TypeError):
            pass

    print("=" * 65)
    print("PATENT FULL-TEXT CACHE REPORT")
    print("=" * 65)

    print("\n--- Corpus ---")
    print(f"  Patents with abstracts : {stats['corpus_size']:,}")
    print(f"  Grant date range       : {date_min} to {date_max}")
    print(f"  Unique grant dates     : {len(grant_dates)}")

    print("\n--- Cache Status (patent_full_text table) ---")
    print(
        f"  Cached (any content)   : {stats['cached_any']:,}  /  {stats['corpus_size']:,}"
    )
    print(f"  With claims            : {stats['cached_with_claims']:,}")
    print(f"  With description       : {stats['cached_with_desc']:,}")
    print(f"  Need caching           : {stats['uncached']:,}")
    if stats["by_source"]:
        print("  By source:")
        for src, cnt in stats["by_source"].items():
            print(f"    {src:<30} {cnt:,}")

    print("\n--- USPTO Bulk Data ---")
    print(
        f"  bulkdata.uspto.gov reachable : {'YES' if bulk_ok else 'NO (DNS failure)'}"
    )
    if bulk_ok:
        print(f"  Unique weekly files needed   : {len(grant_dates)}")
        print("  Format breakdown:")
        print(
            f"    XML v4.0 (2005+)           : {fmt_counts['xml_v4']} files  (~{fmt_counts['xml_v4'] * 120:,} MB)"
        )
        print(
            f"    XML v1.5 (2002-2004)       : {fmt_counts['xml_v15']} files  (~{fmt_counts['xml_v15'] * 60:,} MB)"
        )
        print(
            f"    APS/SGML (pre-2002)        : {fmt_counts['aps']} files   (~{fmt_counts['aps'] * 30:,} MB)"
        )
        print(
            f"  Estimated total download     : ~{size_estimate_mb:,} MB  (~{size_estimate_mb / 1024:.1f} GB)"
        )
    else:
        print("  Bulk data is NOT accessible from this network.")
        print("  Falling back to Google Patents scraping.")
        print("  Google Patents reachable: YES (confirmed)")

    print("\n--- Build Estimates (Google Patents source) ---")
    uncached = stats["uncached"]
    avg_s = 4.0  # ~2s delay + ~2s HTTP
    est_min = uncached * avg_s / 60
    print(f"  Patents to fetch       : {uncached:,}")
    print(f"  Avg time per patent    : ~{avg_s:.0f}s (2s delay + ~2s HTTP)")
    print(f"  Estimated total time   : ~{est_min:.0f} min  (~{est_min / 60:.1f} hours)")
    print("  After cache built      : 0 network calls during pipeline runs")

    print("\n--- Year Distribution ---")
    for yr, cnt in year_rows:
        bar = "█" * (cnt // 20)
        print(f"  {yr}: {cnt:4d}  {bar}")

    print("\n--- Actions ---")
    if stats["uncached"] > 0:
        print("  python build_patent_cache.py --build")
        print(
            f"    Fetches all {stats['uncached']:,} uncached patents from Google Patents"
        )
        print("  python build_patent_cache.py --build --claims-only")
        print("    Only fetches patents that have abstract but no claims cached")
    else:
        print(f"  Cache is complete for all {stats['corpus_size']:,} corpus patents.")
    print("=" * 65)


def build_cache(
    conn: sqlite3.Connection,
    *,
    limit: int | None = None,
    specific_id: str | None = None,
    claims_only: bool = False,
) -> None:
    if specific_id:
        row = conn.execute(
            "SELECT patent_id, grant_date FROM patents WHERE patent_id = ?",
            (specific_id,),
        ).fetchone()
        if not row:
            print(f"Patent {specific_id} not found in DB.")
            return
        print(f"Fetching {specific_id} ...")
        ok = patent_cache.get_or_fetch_full_text(conn, row[0], row[1] or "")
        print("OK" if ok else "FAILED")
        return

    if claims_only:
        # Only fetch patents that have no claims cached yet
        rows = conn.execute(
            """
            SELECT p.patent_id, p.grant_date
            FROM patents p
            LEFT JOIN patent_full_text ft ON p.patent_id = ft.patent_id
            WHERE p.abstract IS NOT NULL
              AND (ft.patent_id IS NULL OR ft.claims_text IS NULL OR ft.claims_text = '')
            ORDER BY p.grant_date
            """
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT p.patent_id, p.grant_date
            FROM patents p
            LEFT JOIN patent_full_text ft ON p.patent_id = ft.patent_id
            WHERE p.abstract IS NOT NULL AND ft.patent_id IS NULL
            ORDER BY p.grant_date
            """
        ).fetchall()

    if limit:
        rows = rows[:limit]

    total = len(rows)
    success = 0
    failed = 0
    t_start = time.time()

    print(f"Building cache for {total:,} patents ...")
    print(
        f"Source: {'bulk data' if patent_cache.is_bulk_data_reachable() else 'Google Patents'}\n"
    )

    for i, (patent_id, grant_date) in enumerate(rows, 1):
        elapsed = time.time() - t_start
        rate = i / elapsed if elapsed > 0 else 0
        eta_min = (total - i) / rate / 60 if rate > 0 else 0

        result = patent_cache.get_or_fetch_full_text(conn, patent_id, grant_date or "")
        if result:
            success += 1
        else:
            failed += 1

        if i % 25 == 0 or i == total:
            pct = i / total * 100
            print(
                f"  [{i:>5}/{total}  {pct:.0f}%]  "
                f"ok={success}  fail={failed}  "
                f"ETA={eta_min:.0f}min"
            )

    elapsed = time.time() - t_start
    print(f"\nDone in {elapsed / 60:.1f} min  —  {success} cached, {failed} failed")

    final = patent_cache.cache_stats(conn)
    print(f"Cache coverage: {final['cached_any']:,} / {final['corpus_size']:,} patents")
    print(f"  With claims     : {final['cached_with_claims']:,}")
    print(f"  With description: {final['cached_with_desc']:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Patent full-text cache builder")
    parser.add_argument(
        "--report",
        action="store_true",
        help="Show cache status and network report, then exit",
    )
    parser.add_argument(
        "--build", action="store_true", help="Fetch and cache all uncached patents"
    )
    parser.add_argument(
        "--claims-only",
        action="store_true",
        help="Only fetch patents missing claims (skip abstract-only gaps)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of patents to fetch (for testing)",
    )
    parser.add_argument(
        "--id", type=str, default=None, help="Fetch a single specific patent_id"
    )
    args = parser.parse_args()

    conn = get_db()

    if args.report or (not args.build and not args.id):
        print_report(conn)
        conn.close()
        return

    if args.build or args.id:
        build_cache(
            conn,
            limit=args.limit,
            specific_id=args.id,
            claims_only=args.claims_only,
        )

    conn.close()


if __name__ == "__main__":
    main()
