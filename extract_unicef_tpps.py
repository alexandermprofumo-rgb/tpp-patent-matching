"""Extracts the 15 UNICEF newborn-care target product profiles from one 233-page PDF and
appends them to who_tpp_needs.json.

Only the one to three pages holding each final profile table are sent to Haiku, which
keeps each call inside the context window and leaves out the surrounding discussion.
"""

import base64
import json
import os
import sys
import time
from pathlib import Path

import anthropic
import fitz  # PyMuPDF


PDF_PATH = Path("unicef_tpps/12887_2023_4342_MOESM3_ESM.pdf")
NEEDS_PATH = Path("who_tpp_needs.json")
API_KEY = os.environ.get("ANTHROPIC_API_KEY")
MODEL = "claude-haiku-4-5-20251001"

# (need_id, title, product_type, first table page, n_pages); one extra page is read as a buffer
UNICEF_TPPS = [
    (
        "UNICEF-TPP-001",
        "Syringe pump for neonatal drug and fluid delivery in low-resource settings",
        "Medical Device",
        22,
        2,
    ),
    (
        "UNICEF-TPP-002",
        "Bilirubinometer for neonatal jaundice screening in low-resource settings",
        "Medical Device",
        37,
        3,
    ),
    (
        "UNICEF-TPP-003",
        "Phototherapy light for neonatal jaundice treatment in low-resource settings",
        "Medical Device",
        48,
        3,
    ),
    (
        "UNICEF-TPP-004",
        "Glucometer for neonatal blood glucose monitoring in low-resource settings",
        "Diagnostic Device",
        59,
        3,
    ),
    (
        "UNICEF-TPP-005",
        "Hemoglobinometer for neonatal anaemia detection in low-resource settings",
        "Diagnostic Device",
        69,
        3,
    ),
    (
        "UNICEF-TPP-006",
        "pH monitor for neonatal blood gas and acid-base assessment in low-resource settings",
        "Diagnostic Device",
        77,
        3,
    ),
    (
        "UNICEF-TPP-007",
        "CPAP device for neonatal respiratory support in low-resource settings",
        "Medical Device",
        96,
        2,
    ),
    (
        "UNICEF-TPP-008",
        "Flow splitter for neonatal respiratory support in low-resource settings",
        "Medical Device",
        108,
        2,
    ),
    (
        "UNICEF-TPP-009",
        "Oxygen concentrator for neonatal care in low-resource settings",
        "Medical Device",
        114,
        4,
    ),
    (
        "UNICEF-TPP-010",
        "Continuous pulse oximeter for neonatal oxygen saturation monitoring in low-resource settings",
        "Medical Device",
        139,
        3,
    ),
    (
        "UNICEF-TPP-011",
        "Respiratory rate and apnea monitor for neonates in low-resource settings",
        "Medical Device",
        162,
        3,
    ),
    (
        "UNICEF-TPP-012",
        "Suction pump for neonatal airway clearance in low-resource settings",
        "Medical Device",
        177,
        2,
    ),
    (
        "UNICEF-TPP-013",
        "Radiant warmer for neonatal thermoregulation in low-resource settings",
        "Medical Device",
        187,
        3,
    ),
    (
        "UNICEF-TPP-014",
        "Continuous temperature monitor for neonates in low-resource settings",
        "Medical Device",
        200,
        3,
    ),
    (
        "UNICEF-TPP-015",
        "Conductive warmer for neonatal thermoregulation in low-resource settings",
        "Medical Device",
        212,
        3,
    ),
]

# a page range of the PDF as base64 images


def pages_to_images(
    doc: fitz.Document, start_page: int, n_pages: int, dpi: int = 120
) -> list[str]:
    """Return base64 PNGs for pages [start_page, start_page+n_pages) (1-indexed start)."""
    images = []
    total = len(doc)
    for p in range(start_page - 1, min(start_page - 1 + n_pages, total)):
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = doc[p].get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        images.append(base64.standard_b64encode(pix.tobytes("png")).decode("utf-8"))
    return images


# Haiku extraction

SYSTEM_PROMPT = """You are a precise requirements extractor for medical device Target Product Profiles (TPPs).

The document uses two performance tiers: "Optimal" (best-case / ideal) and "Minimal" (minimum acceptable).
Map these to: "optimistic" = Optimal column, "minimum" = Minimal column.
If a row has only one value (applies to both tiers), use it for both fields.

Return a JSON array (no markdown, no extra text) where each element is:
{
  "variable": "<characteristic name>",
  "minimum": "<Minimal specification>",
  "optimistic": "<Optimal specification>",
  "category": "<functional_requirement | hard_constraint | performance_requirement>"
}

Category definitions:
- functional_requirement: what the device must DO — intended use, target operator/population/setting, workflow, sample handling
- hard_constraint: non-negotiable limits — regulatory approval, safety standards, cost ceilings, sterilization, storage conditions, power requirements, IP rating
- performance_requirement: measurable accuracy/speed/durability metrics — measurement accuracy, flow rate, battery life, weight, dimensions, response time

Rules:
- Extract ALL rows from the TPP table — do not skip any
- Populate both minimum and optimistic (copy the single value into both if no dual columns)
- Use exact text from the document; do not paraphrase
- Ignore all text after the table (consensus meeting discussion, Delphi survey results)
- Return ONLY valid JSON — no preamble, no explanation"""


def extract_requirements(
    client: anthropic.Anthropic,
    images: list[str],
    need_id: str,
    need_title: str,
    max_tokens: int = 8192,
) -> list[dict]:
    user_text = (
        f"Extract all requirements from the FINAL TPP table in these document pages.\n"
        f"Need ID: {need_id}\n"
        f"Need Title: {need_title}\n\n"
        f"Return a JSON array of requirement objects. Stop at any 'Consensus Meeting Summary' section."
    )

    content: list[dict] = [{"type": "text", "text": user_text}]
    for b64 in images:
        content.append(
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": b64},
            }
        )

    for attempt in range(3):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": content}],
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
            print(f"  [{need_id}] WARNING: response not a list — got {type(reqs)}")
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
    need_id: str, title: str, product_type: str, reqs: list[dict]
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
        "source": "UNICEF",
        "source_url": "https://doi.org/10.1186/s12887-023-4342-4",
        "disease": "Neonatal conditions",
        "product_type": product_type,
        "plain_description": title,
        "intended_use": "Newborn care in low-resource settings",
        "target_population": "Neonates",
        "use_setting": "Hospitals in low-resource settings",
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

    if not PDF_PATH.exists():
        print(f"ERROR: PDF not found at {PDF_PATH}")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=API_KEY)

    print(f"Opening {PDF_PATH} ({233} pages)...")
    doc = fitz.open(str(PDF_PATH))

    results: dict[str, dict] = {}
    retry_ids: list[tuple] = []

    for need_id, title, product_type, start_page, n_pages in UNICEF_TPPS:
        print(f"\n{'─' * 60}")
        print(f"[{need_id}] {title[:60]}")
        print(
            f"  Pages {start_page}–{start_page + n_pages - 1} → converting to images..."
        )

        images = pages_to_images(doc, start_page, n_pages)
        print(f"  {len(images)} page(s) ready — calling Haiku...")

        reqs = extract_requirements(client, images, need_id, title)
        entry = build_need_entry(need_id, title, product_type, reqs)
        results[need_id] = entry

        n_f = len(entry["functional_requirements"])
        n_c = len(entry["hard_constraints"])
        n_p = len(entry["performance_requirements"])
        total = n_f + n_c + n_p
        flag = "  ← ZERO REQS — will retry" if total == 0 else ""
        print(f"  F={n_f}  C={n_c}  P={n_p}  total={total}{flag}")

        if total == 0:
            retry_ids.append((need_id, title, product_type, start_page, n_pages))

        time.sleep(1)

    doc.close()

    # Retry zero-req needs with +2 extra pages
    if retry_ids:
        print(f"\n{'=' * 60}")
        print(
            f"RETRY: {len(retry_ids)} needs had 0 requirements — retrying with extra pages"
        )
        doc = fitz.open(str(PDF_PATH))

        for need_id, title, product_type, start_page, n_pages in retry_ids:
            expanded = min(n_pages + 2, 6)
            print(
                f"\n  Retry {need_id} (pages {start_page}–{start_page + expanded - 1})..."
            )
            images = pages_to_images(doc, start_page, expanded)
            reqs = extract_requirements(client, images, need_id, title, max_tokens=8192)
            entry = build_need_entry(need_id, title, product_type, reqs)
            results[need_id] = entry

            n_f = len(entry["functional_requirements"])
            n_c = len(entry["hard_constraints"])
            n_p = len(entry["performance_requirements"])
            print(f"    F={n_f}  C={n_c}  P={n_p}  total={n_f + n_c + n_p}")

        doc.close()

    print(f"\n{'=' * 60}")
    print("EXTRACTION SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'Need ID':<18} {'Title':<48} F  C  P  Total")
    print(f"{'─' * 18} {'─' * 48} ─  ─  ─  ─────")
    grand_total = 0
    for need_id, title, _, _, _ in UNICEF_TPPS:
        e = results.get(need_id, {})
        n_f = len(e.get("functional_requirements", []))
        n_c = len(e.get("hard_constraints", []))
        n_p = len(e.get("performance_requirements", []))
        total = n_f + n_c + n_p
        grand_total += total
        flag = " !" if total == 0 else ""
        print(
            f"{need_id:<18} {title[:48]:<48} {n_f:<2} {n_c:<2} {n_p:<2} {total}{flag}"
        )
    print(
        f"\n  Total requirements extracted: {grand_total} across {len(results)} UNICEF needs"
    )

    print(f"\nLoading {NEEDS_PATH}...")
    with open(NEEDS_PATH) as f:
        existing = json.load(f)

    existing_ids = {n["need_id"] for n in existing}
    new_entries = [
        results[nid]
        for (nid, *_) in UNICEF_TPPS
        if nid not in existing_ids and nid in results
    ]
    already_present = [nid for (nid, *_) in UNICEF_TPPS if nid in existing_ids]

    if already_present:
        print(f"  Already in file (skipped): {', '.join(already_present)}")

    combined = existing + new_entries
    print(f"  Appending {len(new_entries)} new UNICEF needs to {NEEDS_PATH}...")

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
