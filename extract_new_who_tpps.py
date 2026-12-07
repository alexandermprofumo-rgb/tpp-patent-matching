"""Extracts seven WHO needs that are not yet in the corpus from five profile PDFs and
appends them to who_tpp_needs.json.

These PDFs have a text layer, so Haiku reads the text instead of page images, at about a
tenth of the cost. Profiles already in the corpus are skipped (typhoid, TB, neonatal
sepsis, meningitis, leprosy, mpox, G6PD, mycetoma, scabies, leishmaniases and Buruli
ulcer). The new needs are WHO-TPP-055 and 056 (yaws case detection and azithromycin
resistance), 057 and 058 (Dracunculus medinensis in environmental samples and in
animals), 059 (trachoma surveillance), and 060 and 061 (P. vivax relapse risk, as a
point-of-care and a laboratory test).
"""

import json
import os
import sys
import time
from pathlib import Path

import anthropic
import fitz  # PyMuPDF


PDF_DIR = Path("new_who_pdfs")
NEEDS_PATH = Path("who_tpp_needs.json")
API_KEY = os.environ.get("ANTHROPIC_API_KEY")
MODEL = "claude-haiku-4-5-20251001"

# (need_id, title, disease, product_type, pdf_filename, page_start_1idx, page_end_1idx, scope_note)
# page_end is inclusive. scope_note tells Haiku which section to focus on.
NEW_NEEDS = [
    (
        "WHO-TPP-055",
        "TPP: For detection of a case of yaws (active infection confirmation)",
        "Yaws",
        "Diagnostic",
        "9789240045743-eng.pdf",
        11,
        15,
        "Extract from the first TPP section 'Identify a single case of yaws' (pages with "
        "Minimum/Ideal columns). Columns are 'Minimum' and 'Ideal' — map to minimum/optimistic.",
    ),
    (
        "WHO-TPP-056",
        "TPP: For detection of azithromycin resistance in Treponema pallidum pertenue (yaws)",
        "Yaws",
        "Diagnostic",
        "9789240045743-eng.pdf",
        16,
        20,
        "Extract from the second TPP section 'Azithromycin resistance' (pages with "
        "Minimum/Ideal columns). Columns are 'Minimum' and 'Ideal' — map to minimum/optimistic.",
    ),
    (
        "WHO-TPP-057",
        "TPP: To detect Dracunculus medinensis presence in environmental samples",
        "Dracunculiasis (Guinea-worm disease)",
        "Diagnostic",
        "9789240090781-eng.pdf",
        10,
        18,
        "Extract from Annex 1 'Characteristics of a target product profile to detect "
        "Dracunculus medinensis presence in environmental samples'. "
        "Columns are 'Minimum' and 'Ideal' — map to minimum/optimistic.",
    ),
    (
        "WHO-TPP-058",
        "TPP: To detect prepatent Dracunculus medinensis infections in animals",
        "Dracunculiasis (Guinea-worm disease)",
        "Diagnostic",
        "9789240090804-eng.pdf",
        10,
        17,
        "Extract from Annex 1 'Characteristics of a target product profile to detect "
        "prepatent Dracunculus medinensis infections in animals'. "
        "Columns are 'Minimum' and 'Ideal' — map to minimum/optimistic.",
    ),
    (
        "WHO-TPP-059",
        "TPP: Diagnostic tests for trachoma surveillance",
        "Trachoma",
        "Diagnostic",
        "9789240103641-eng.pdf",
        12,
        20,
        "Extract from Table 1 (newly suspected endemic evaluation units), Table 2 "
        "(post-MDA differences), and Table 3 (unusual epidemiology differences). "
        "Tables use 'Ideal' and 'Minimum' columns — map to optimistic/minimum. "
        "Where Table 2 or 3 say 'Same', use the Table 1 value for that row.",
    ),
    (
        "WHO-TPP-060",
        "TPP: Point-of-care test to detect risk of Plasmodium vivax relapse",
        "Malaria (Plasmodium vivax)",
        "Diagnostic",
        "9789240089846-eng.pdf",
        15,
        22,
        "Extract from Section 3 'PPC 1: point-of-care test to detect risk of P. vivax relapse'. "
        "This document uses a single 'Characteristics' column (no Minimum/Ideal split) — "
        "use the stated characteristic as both minimum and optimistic.",
    ),
    (
        "WHO-TPP-061",
        "TPP: Laboratory-based test to detect risk of Plasmodium vivax relapse",
        "Malaria (Plasmodium vivax)",
        "Diagnostic",
        "9789240089846-eng.pdf",
        23,
        30,
        "Extract from Section 4 'PPC 2: laboratory-based test to detect risk of P. vivax relapse'. "
        "This document uses a single 'Characteristics' column (no Minimum/Ideal split) — "
        "use the stated characteristic as both minimum and optimistic.",
    ),
]


def extract_text_pages(pdf_path: Path, start: int, end: int) -> str:
    """Extract raw text from pages [start..end] inclusive (1-indexed)."""
    doc = fitz.open(str(pdf_path))
    parts = []
    for i in range(start - 1, min(end, len(doc))):
        parts.append(f"[PAGE {i + 1}]\n{doc[i].get_text()}")
    doc.close()
    return "\n".join(parts)


# Haiku extraction

SYSTEM_PROMPT = """You are a precise requirements extractor for WHO medical device/diagnostic Target Product Profiles (TPPs).

Extract every measurable requirement from the TPP table text provided. Return a JSON array (no markdown fences, no extra text) where each element is:
{
  "variable": "<requirement name or row label>",
  "minimum": "<minimum/minimally acceptable specification>",
  "optimistic": "<ideal/preferred specification, or same as minimum if not stated separately>",
  "category": "<functional_requirement | hard_constraint | performance_requirement>"
}

Category definitions:
- functional_requirement: what the device must DO — intended use, sample type, operator, target population, setting, workflow steps
- hard_constraint: non-negotiable limits — regulatory standards, safety, cost ceiling, storage conditions, power requirements
- performance_requirement: measurable accuracy/speed metrics — sensitivity, specificity, LOD, time-to-result, reproducibility, battery life

Rules:
- Extract ALL rows from the TPP table — do not skip any row
- If only one value is given (no split columns), use it for both minimum and optimistic
- Use exact text from the document; do not paraphrase
- Stop before any References, Acknowledgements, or Annex sections that follow the table
- Return ONLY valid JSON — no preamble, no explanation"""


def extract_requirements(
    client: anthropic.Anthropic,
    text: str,
    need_id: str,
    need_title: str,
    scope_note: str,
) -> list[dict]:
    user_msg = (
        f"Extract all requirements from the WHO TPP text below.\n"
        f"Need ID: {need_id}\n"
        f"Need Title: {need_title}\n"
        f"Scope: {scope_note}\n\n"
        f"---BEGIN DOCUMENT TEXT---\n{text}\n---END DOCUMENT TEXT---\n\n"
        f"Return a JSON array of requirement objects."
    )

    for attempt in range(3):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            if not resp.content:
                print(
                    f"  [{need_id}] empty response (stop_reason={resp.stop_reason}), retry {attempt + 1}"
                )
                time.sleep(4 * (attempt + 1))
                continue
            raw = resp.content[0].text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            reqs = json.loads(raw)
            if isinstance(reqs, list):
                return reqs
            print(f"  [{need_id}] WARNING: response not a list")
            return []
        except json.JSONDecodeError as e:
            print(f"  [{need_id}] JSON parse error (attempt {attempt + 1}): {e}")
            if attempt < 2:
                time.sleep(2**attempt)
        except anthropic.APIError as e:
            print(f"  [{need_id}] API error (attempt {attempt + 1}): {e}")
            if attempt < 2:
                time.sleep(4 * (attempt + 1))

    return []


def build_need_entry(
    need_id: str,
    title: str,
    disease: str,
    product_type: str,
    reqs: list[dict],
) -> dict:
    functional, hard, performance = [], [], []
    source_passages = {}

    for r in reqs:
        cat = r.get("category", "").strip()
        var = r.get("variable", "").strip()
        mn = r.get("minimum", "").strip()
        opt = r.get("optimistic", mn).strip() or mn

        item = {"variable": var, "minimum": mn, "optimistic": opt}

        if cat == "functional_requirement":
            functional.append(item)
        elif cat == "hard_constraint":
            hard.append(item)
        elif cat == "performance_requirement":
            performance.append(item)
        else:
            functional.append(item)

        if var:
            source_passages[var] = {"minimum": mn, "optimistic": opt}

    return {
        "need_id": need_id,
        "title": title,
        "source": "WHO",
        "source_url": None,
        "disease": disease,
        "product_type": product_type,
        "plain_description": title,
        "intended_use": None,
        "target_population": None,
        "use_setting": None,
        "functional_requirements": functional,
        "hard_constraints": hard,
        "performance_requirements": performance,
        "has_sufficient_data": len(functional) + len(hard) + len(performance) > 0,
        "source_passages": source_passages,
    }


def main() -> None:
    if not API_KEY:
        print("ERROR: ANTHROPIC_API_KEY not set.")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=API_KEY)

    results: dict[str, dict] = {}
    retry_ids: list[tuple] = []

    print(
        f"Extracting {len(NEW_NEEDS)} new WHO TPP needs (text-based, no vision)\n{'=' * 60}"
    )

    for (
        need_id,
        title,
        disease,
        product_type,
        pdf_fname,
        p_start,
        p_end,
        scope,
    ) in NEW_NEEDS:
        pdf_path = PDF_DIR / pdf_fname
        if not pdf_path.exists():
            print(f"\n[{need_id}] SKIP — PDF not found: {pdf_fname}")
            continue

        print(f"\n[{need_id}] {title[:65]}")
        print(f"  PDF: {pdf_fname}  pages {p_start}-{p_end}")

        text = extract_text_pages(pdf_path, p_start, p_end)
        char_count = len(text)
        print(f"  Extracted {char_count} chars — calling Haiku...")

        reqs = extract_requirements(client, text, need_id, title, scope)
        entry = build_need_entry(need_id, title, disease, product_type, reqs)
        results[need_id] = entry

        n_f = len(entry["functional_requirements"])
        n_c = len(entry["hard_constraints"])
        n_p = len(entry["performance_requirements"])
        total = n_f + n_c + n_p
        flag = "  ← ZERO REQS — will retry" if total == 0 else ""
        print(f"  F={n_f}  C={n_c}  P={n_p}  total={total}{flag}")

        if total == 0:
            retry_ids.append(
                (
                    need_id,
                    title,
                    disease,
                    product_type,
                    pdf_fname,
                    p_start,
                    p_end,
                    scope,
                )
            )

        time.sleep(1)

    # Retry zero-req needs with extended page range (+3 pages each side)
    if retry_ids:
        print(f"\n{'=' * 60}")
        print(
            f"RETRY: {len(retry_ids)} needs had 0 requirements — retrying with wider page range"
        )
        for (
            need_id,
            title,
            disease,
            product_type,
            pdf_fname,
            p_start,
            p_end,
            scope,
        ) in retry_ids:
            new_start = max(1, p_start - 2)
            new_end = p_end + 3
            print(f"\n  Retry {need_id} (pages {new_start}-{new_end})...")
            text = extract_text_pages(PDF_DIR / pdf_fname, new_start, new_end)
            reqs = extract_requirements(client, text, need_id, title, scope)
            entry = build_need_entry(need_id, title, disease, product_type, reqs)
            results[need_id] = entry
            n_f = len(entry["functional_requirements"])
            n_c = len(entry["hard_constraints"])
            n_p = len(entry["performance_requirements"])
            print(f"    F={n_f}  C={n_c}  P={n_p}  total={n_f + n_c + n_p}")

    print(f"\n{'=' * 60}")
    print("EXTRACTION SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'Need ID':<16} {'Title':<52} F  C  P  Total")
    print(f"{'─' * 16} {'─' * 52} ─  ─  ─  ─────")
    grand_total = 0
    for need_id, title, *_ in NEW_NEEDS:
        e = results.get(need_id, {})
        n_f = len(e.get("functional_requirements", []))
        n_c = len(e.get("hard_constraints", []))
        n_p = len(e.get("performance_requirements", []))
        total = n_f + n_c + n_p
        grand_total += total
        flag = " !" if total == 0 else ""
        print(
            f"{need_id:<16} {title[:52]:<52} {n_f:<2} {n_c:<2} {n_p:<2} {total}{flag}"
        )
    print(
        f"\n  Total requirements extracted: {grand_total} across {len(results)} new WHO needs"
    )

    print(f"\nLoading {NEEDS_PATH}...")
    with open(NEEDS_PATH) as f:
        existing = json.load(f)

    existing_ids = {n["need_id"] for n in existing}
    new_entries = [
        results[nid]
        for (nid, *_) in NEW_NEEDS
        if nid not in existing_ids and nid in results
    ]
    already_present = [nid for (nid, *_) in NEW_NEEDS if nid in existing_ids]

    if already_present:
        print(f"  Already in file (skipped): {', '.join(already_present)}")

    combined = existing + new_entries
    print(f"  Appending {len(new_entries)} new WHO needs to {NEEDS_PATH}...")

    tmp = NEEDS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(combined, indent=2))
    tmp.replace(NEEDS_PATH)

    who_count = sum(1 for n in combined if n["need_id"].startswith("WHO"))
    find_count = sum(1 for n in combined if n["need_id"].startswith("FIND"))
    unicef_count = sum(1 for n in combined if n["need_id"].startswith("UNICEF"))
    print(
        f"\n  Final corpus: {who_count} WHO + {find_count} FIND + {unicef_count} UNICEF = {len(combined)} total"
    )

    print(
        "\nDone. Run step1_rebuild_faiss.py once after all extractions and splitting are complete."
    )


if __name__ == "__main__":
    main()
