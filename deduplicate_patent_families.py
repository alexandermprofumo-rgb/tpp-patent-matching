"""Marks duplicate patent records in patents.db so each invention is screened once.

The first pass pairs US grants with their published applications by application number.
The second finds Lens simple-family records stored under two IDs. The duplicate's
superseded_by column points at the record that is kept, preferring a granted patent over
an application and a Lens ID over a bare document number.

    python deduplicate_patent_families.py [--dry-run]
"""

import argparse
import json
import re
import sqlite3
from pathlib import Path

DB_PATH = Path("patents.db")


def normalize_app_number(s: str) -> str:
    """Strip all non-digit characters to get a raw digit string for matching."""
    return re.sub(r"\D", "", s or "")


def is_us_grant(patent_id: str) -> bool:
    """True if patent_id looks like a US granted patent number (7-8 pure digits)."""
    return bool(re.fullmatch(r"\d{7,8}", patent_id))


def is_us_application(patent_id: str) -> bool:
    """True if patent_id looks like a US publication number (11 digits starting 20)."""
    return bool(re.fullmatch(r"20\d{9}", patent_id))


def get_lens_kind(raw_json: str | None) -> str:
    """Extract the 'kind' code (A=application, B=grant) from Lens raw_json."""
    if not raw_json:
        return ""
    try:
        d = json.loads(raw_json)
        return d.get("kind", "") or d.get("biblio", {}).get(
            "publication_reference", {}
        ).get("kind", "")
    except (ValueError, TypeError, AttributeError):
        return ""


def run(dry_run: bool = False) -> None:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Schema migration
    existing_cols = {
        row[1] for row in cur.execute("PRAGMA table_info(patents)").fetchall()
    }
    if "superseded_by" not in existing_cols:
        cur.execute("ALTER TABLE patents ADD COLUMN superseded_by TEXT DEFAULT NULL")
        conn.commit()
        print("Added superseded_by column to patents table.")
    else:
        print("superseded_by column already exists.")

    # Pass A: US grant / application pairs via app_number
    print("\n=== Pass A: US application → grant matching ===")

    rows = cur.execute(
        "SELECT patent_id, app_number, lens_id FROM patents WHERE app_number IS NOT NULL AND app_number != ''"
    ).fetchall()

    app_map: dict[str, list[str]] = {}
    for row in rows:
        key = normalize_app_number(row["app_number"])
        if key:
            app_map.setdefault(key, []).append(row["patent_id"])

    pass_a_pairs: list[tuple[str, str]] = []  # (superseded, canonical)
    for _key, pids in app_map.items():
        if len(pids) < 2:
            continue
        grants = [p for p in pids if is_us_grant(p)]
        apps = [p for p in pids if is_us_application(p)]
        if grants and apps:
            canonical = grants[0]  # prefer first grant (usually only one)
            for app in apps:
                pass_a_pairs.append((app, canonical))

    print(f"  Found {len(pass_a_pairs)} application → grant supersession pairs")
    for superseded, canonical in pass_a_pairs[:10]:
        print(f"    {superseded}  →  {canonical}")
    if len(pass_a_pairs) > 10:
        print(f"    ... ({len(pass_a_pairs) - 10} more)")

    # Simple families are not merged, because a family's US, EP and JP documents
    # have different claims and stay separate.
    print("\n=== Pass B: Same-document / same-lens_id duplicates ===")

    same_lens = cur.execute("""
        SELECT a.patent_id AS pid_a, b.patent_id AS pid_b,
               a.lens_id, a.raw_json AS raw_a, b.raw_json AS raw_b
        FROM patents a
        JOIN patents b ON a.lens_id = b.lens_id
                      AND a.patent_id < b.patent_id
        WHERE a.lens_id IS NOT NULL AND a.lens_id != ''
    """).fetchall()

    def is_lens_format(pid: str) -> bool:
        return bool(re.fullmatch(r"\d{3}-\d{3}-\d{3}-\d{3}-\d{2,3}X?", pid))

    pass_b_pairs: list[tuple[str, str]] = []
    for row in same_lens:
        pid_a, pid_b = row["pid_a"], row["pid_b"]
        kind_a = get_lens_kind(row["raw_a"])
        kind_b = get_lens_kind(row["raw_b"])
        a_is_grant = kind_a.startswith("B")
        b_is_grant = kind_b.startswith("B")

        if a_is_grant and not b_is_grant:
            pass_b_pairs.append((pid_b, pid_a))  # b superseded by a
        elif b_is_grant and not a_is_grant:
            pass_b_pairs.append((pid_a, pid_b))  # a superseded by b
        elif is_lens_format(pid_a) and not is_lens_format(pid_b):
            pass_b_pairs.append((pid_b, pid_a))  # keep the Lens-format one
        elif is_lens_format(pid_b) and not is_lens_format(pid_a):
            pass_b_pairs.append((pid_a, pid_b))
        else:
            pass_b_pairs.append((pid_b, pid_a))  # arbitrary: keep alphabetically first

    print(f"  Found {len(pass_b_pairs)} same-document supersession pairs")
    for superseded, canonical in pass_b_pairs[:10]:
        print(f"    {superseded}  →  {canonical}")
    if len(pass_b_pairs) > 10:
        print(f"    ... ({len(pass_b_pairs) - 10} more)")

    all_pairs = pass_a_pairs + pass_b_pairs
    total = len(all_pairs)
    print(f"\n=== Total supersessions: {total} ===")

    if dry_run:
        print("DRY RUN — no changes written.")
        conn.close()
        return

    cur.execute("UPDATE patents SET superseded_by = NULL")

    applied = 0
    for superseded, canonical in all_pairs:
        exists = cur.execute(
            "SELECT COUNT(*) FROM patents WHERE patent_id IN (?, ?)",
            (superseded, canonical),
        ).fetchone()[0]
        if exists < 2:
            continue
        cur.execute(
            "UPDATE patents SET superseded_by = ? WHERE patent_id = ?",
            (canonical, superseded),
        )
        applied += 1

    conn.commit()
    conn.close()

    print(f"  Applied {applied} supersession marks.")

    conn2 = sqlite3.connect(str(DB_PATH))
    total_patents = conn2.execute("SELECT COUNT(*) FROM patents").fetchone()[0]
    superseded_count = conn2.execute(
        "SELECT COUNT(*) FROM patents WHERE superseded_by IS NOT NULL"
    ).fetchone()[0]
    active_count = total_patents - superseded_count
    conn2.close()

    print(f"\n  Corpus size (total):      {total_patents:,}")
    print(f"  Superseded (will skip):   {superseded_count:,}")
    print(f"  Active (deduplicated):    {active_count:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(dry_run=args.dry_run)
