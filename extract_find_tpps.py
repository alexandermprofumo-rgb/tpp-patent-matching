"""Extracts requirements from FIND target product profile PDFs and appends them to
who_tpp_needs.json.

Each page is rendered as an image and read by Haiku. Requirements are sorted into
functional_requirements, hard_constraints and performance_requirements, as in the WHO
entries.
"""

import base64
import json
import os
import sys
import time
from pathlib import Path

import anthropic
import fitz  # PyMuPDF


PDF_DIR = Path("find_pdfs")
NEEDS_PATH = Path("who_tpp_needs.json")
API_KEY = os.environ.get("ANTHROPIC_API_KEY")
MODEL = "claude-haiku-4-5-20251001"

PDF_TO_NEEDS = {
    "20190731_tpp_amr_ng_FV_EN.pdf": ["FIND-TPP-001"],
    "20190731_tpp_amr_ng_chlamydia_FV_EN.pdf": ["FIND-TPP-002"],
    "20160825_ttp_bacterial_vs_nonbacterial_FV_EN.pdf": ["FIND-TPP-003"],
    "20191220_tpp_fever_illness_test_FV_EN.pdf": ["FIND-TPP-004"],
    "20150422_tpp_hepatitis_C_FV_EN.pdf": ["FIND-TPP-005"],
    "20240403_tpp_surveillance_cholera_FV_EN.pdf": ["FIND-TPP-006"],
    "20240618_tpp_cholera_surveillance_FV_EN.pdf": ["FIND-TPP-007"],
    "20240613_tpp_measles_rubell_FV_EN.pdf": ["FIND-TPP-008"],
    "20180901_tpp_fever_molecular_antimalaria_FV_EN.pdf": ["FIND-TPP-009"],
    "20190303_tpp_fever_pvb1_FV_EN.pdf": ["FIND-TPP-010"],
    "20190303_tpp_fever_pvb2_FV_EN.pdf": ["FIND-TPP-011"],
    "20150606_tpp_ntds_chagas_poc_FV_EN.pdf": ["FIND-TPP-012"],
    "20170217_tpp_ntds_hat_screening_FV_EN.pdf": ["FIND-TPP-013"],
    "20170201_tpp_ntds_hat_malaria_screening_FV_EN.pdf": ["FIND-TPP-014"],
    "20231031_tpp_glucose_self-monitoring_FV_EN.pdf": ["FIND-TPP-015"],
    "20211001_tpp_ncds_poc_cardio_FV_EN.pdf": ["FIND-TPP-016"],
    "20140606_tpp_pp_ebola_FV_EN.pdf": ["FIND-TPP-017"],
    "20140606_tpp_tb_high_new_tb_diagnostics_FV_EN.pdf": [
        "FIND-TPP-018",
        "FIND-TPP-019",
        "FIND-TPP-020",
    ],
    "20190505_tpp_tb_mycrobacterium_FV_EN.pdf": ["FIND-TPP-021"],
    "20170606_tpp_tb_clinical_FV_EN.pdf": ["FIND-TPP-022"],
    "20190306_tpp_tb_digital_FV_EN.pdf": ["FIND-TPP-023"],
}

NEED_TITLES = {
    "FIND-TPP-001": "Test to identify susceptibility and resistance of gonorrhoea to antibiotics",
    "FIND-TPP-002": "Rapid low-cost diagnostic to distinguish gonorrhoea from chlamydia infection at primary care",
    "FIND-TPP-003": "Diagnostic assay to differentiate bacterial from non-bacterial infections in resource-limited settings",
    "FIND-TPP-004": "Multiplex multi-analyte febrile illness test for use on the MAPDx platform",
    "FIND-TPP-005": "Hepatitis C diagnosis in decentralized settings",
    "FIND-TPP-006": "Rapid diagnostic test for surveillance of cholera",
    "FIND-TPP-007": "Molecular test for surveillance of cholera",
    "FIND-TPP-008": "Surveillance tests for measles and rubella",
    "FIND-TPP-009": "Molecular assays for antimalarial drug resistance surveillance",
    "FIND-TPP-010": "Point-of-care diagnosis of subpatent Plasmodium vivax infection",
    "FIND-TPP-011": "Population screening for Plasmodium vivax infection surveillance",
    "FIND-TPP-012": "Point-of-care test for congenital Chagas disease diagnosis",
    "FIND-TPP-013": "Rapid test for screening of human African trypanosomiasis",
    "FIND-TPP-014": "Rapid test for simultaneous diagnosis of malaria and screening for HAT",
    "FIND-TPP-015": "Glucose self-monitoring technologies for use in low and middle income countries",
    "FIND-TPP-016": "Point-of-care cardiometabolic device for primary care in low-resource settings",
    "FIND-TPP-017": "Rapid simple test for Ebola virus disease early detection",
    "FIND-TPP-018": "Rapid biomarker-based non-sputum-based test for detecting tuberculosis",
    "FIND-TPP-019": "Community-based triage or referral test for identifying people suspected of having tuberculosis",
    "FIND-TPP-020": "Rapid sputum-based test to replace smear microscopy for detecting tuberculosis",
    "FIND-TPP-021": "NGS-based detection of resistance-associated mutations in Mycobacterium tuberculosis complex",
    "FIND-TPP-022": "Sample transport solution for tuberculosis clinical specimens",
    "FIND-TPP-023": "Digital health connectivity products for the End TB Strategy",
}

EXCLUSION_NOTES = {
    "FIND-TPP-018": (
        "This document contains 4 TPPs. Extract ONLY Section 2 "
        "'Rapid biomarker-based non-sputum-based test for detecting TB' "
        "(Table 3 / Table A1). Ignore Sections 3, 4, and 5."
    ),
    "FIND-TPP-019": (
        "This document contains 4 TPPs. Extract ONLY Section 3 "
        "'Community-based triage or referral test for identifying TB suspects' "
        "(Table 6 / Table A2). Ignore Sections 2, 4, and 5."
    ),
    "FIND-TPP-020": (
        "This document contains 4 TPPs. Extract ONLY Section 4 "
        "'Rapid sputum-based test to replace smear microscopy' "
        "(Table 9 / Table A3). Ignore Sections 2, 3, and 5."
    ),
}

TB_HIGH_PDF = "20140606_tpp_tb_high_new_tb_diagnostics_FV_EN.pdf"


# PDF pages as base64 images


def pdf_to_images(pdf_path: Path, max_pages: int = 40, dpi: int = 120) -> list[str]:
    """Return list of base64-encoded PNG strings, one per page (up to max_pages)."""
    doc = fitz.open(str(pdf_path))
    images = []
    n = min(len(doc), max_pages)
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    for i in range(n):
        page = doc[i]
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        png_bytes = pix.tobytes("png")
        images.append(base64.standard_b64encode(png_bytes).decode("utf-8"))
    doc.close()
    return images


# Haiku extraction call

SYSTEM_PROMPT = """You are a precise requirements extractor for medical device Target Product Profiles (TPPs).

Your task: extract every measurable, technical requirement from the TPP document images provided.

Return a JSON array (no markdown fences, no extra text) where each element is:
{
  "variable": "<requirement name>",
  "minimum": "<minimum acceptable specification>",
  "optimistic": "<ideal/optimistic specification, or same as minimum if not specified>",
  "category": "<functional_requirement | hard_constraint | performance_requirement>"
}

Category definitions:
- functional_requirement: what the device must DO (intended use, key functions, sample types, workflow steps)
- hard_constraint: non-negotiable limits (regulatory approval, safety requirements, cost ceilings, storage conditions, CLIA waiver)
- performance_requirement: measurable accuracy/speed/limit-of-detection metrics (sensitivity, specificity, time-to-result, LOD, reproducibility)

Rules:
- Extract ALL requirements from TPP tables — do not skip rows
- Both minimum and optimistic must be populated (copy minimum into optimistic if identical)
- Use the exact text from the document; do not paraphrase
- Return ONLY valid JSON — no preamble, no explanation"""


def extract_requirements(
    client: anthropic.Anthropic,
    images: list[str],
    need_id: str,
    need_title: str,
    exclusion_note: str | None = None,
    max_tokens: int = 8192,
) -> list[dict]:
    """Call Haiku with page images and return parsed requirements list."""
    scope_note = f"\nIMPORTANT: {exclusion_note}" if exclusion_note else ""
    user_text = (
        f"Extract all requirements from the FIND TPP document.\n"
        f"Need ID: {need_id}\n"
        f"Need Title: {need_title}{scope_note}\n\n"
        f"Return a JSON array of requirement objects."
    )

    # Build content: text first, then all page images
    content: list[dict] = [{"type": "text", "text": user_text}]
    for b64 in images:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64,
                },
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
            raw = resp.content[0].text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            reqs = json.loads(raw)
            if isinstance(reqs, list):
                return reqs
            print(f"  [{need_id}] WARNING: response not a list, got {type(reqs)}")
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


def build_need_entry(need_id: str, reqs: list[dict]) -> dict:
    functional = []
    hard = []
    performance = []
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
            # Default uncategorized items to functional_requirement
            functional.append(item)

        if var:
            source_passages[var] = {"minimum": mn, "optimistic": opt}

    return {
        "need_id": need_id,
        "title": NEED_TITLES[need_id],
        "source": "FIND",
        "source_url": None,
        "disease": None,
        "product_type": "Diagnostic",
        "plain_description": NEED_TITLES[need_id],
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

    missing = [f for f in PDF_TO_NEEDS if not (PDF_DIR / f).exists()]
    if missing:
        print(f"WARNING: {len(missing)} PDFs not found in {PDF_DIR}/:")
        for f in missing:
            print(f"  {f}")

    results: dict[str, dict] = {}  # keyed by need_id
    retry_ids: list[str] = []

    for pdf_name, need_ids in PDF_TO_NEEDS.items():
        pdf_path = PDF_DIR / pdf_name
        if not pdf_path.exists():
            print(f"\nSKIP (not found): {pdf_name}")
            continue

        is_multi = len(need_ids) > 1
        max_pages = 50 if pdf_name == TB_HIGH_PDF else 40

        print(f"\n{'─' * 60}")
        print(f"PDF: {pdf_name}  ({len(need_ids)} need(s), max_pages={max_pages})")

        print(f"  Converting {max_pages} pages to images...", end=" ", flush=True)
        images = pdf_to_images(pdf_path, max_pages=max_pages)
        print(f"{len(images)} pages")

        for need_id in need_ids:
            exclusion = EXCLUSION_NOTES.get(need_id) if is_multi else None
            print(f"  Extracting {need_id}: {NEED_TITLES[need_id][:55]}...")
            if exclusion:
                print(f"    Scope: {exclusion[:80]}...")

            reqs = extract_requirements(
                client,
                images,
                need_id,
                NEED_TITLES[need_id],
                exclusion_note=exclusion,
                max_tokens=8192,
            )
            entry = build_need_entry(need_id, reqs)
            results[need_id] = entry

            n_f = len(entry["functional_requirements"])
            n_c = len(entry["hard_constraints"])
            n_p = len(entry["performance_requirements"])
            total = n_f + n_c + n_p
            flag = " ← ZERO REQS — will retry" if total == 0 else ""
            print(f"    F={n_f}  C={n_c}  P={n_p}  total={total}{flag}")

            if total == 0:
                retry_ids.append(need_id)

            time.sleep(0.5)  # brief pause between API calls

    # Retry zero-requirement needs with higher max_tokens
    if retry_ids:
        print(f"\n{'=' * 60}")
        print(
            f"RETRY: {len(retry_ids)} needs had 0 requirements — retrying with max_tokens=6000"
        )
        for need_id in retry_ids:
            pdf_name = next(
                (f for f, ids in PDF_TO_NEEDS.items() if need_id in ids), None
            )
            if not pdf_name:
                continue
            pdf_path = PDF_DIR / pdf_name
            if not pdf_path.exists():
                continue
            max_pages = 50 if pdf_name == TB_HIGH_PDF else 40
            images = pdf_to_images(pdf_path, max_pages=max_pages)
            exclusion = (
                EXCLUSION_NOTES.get(need_id)
                if len(PDF_TO_NEEDS[pdf_name]) > 1
                else None
            )

            print(f"  Retry {need_id}...")
            reqs = extract_requirements(
                client,
                images,
                need_id,
                NEED_TITLES[need_id],
                exclusion_note=exclusion,
                max_tokens=8192,
            )
            entry = build_need_entry(need_id, reqs)
            results[need_id] = entry

            n_f = len(entry["functional_requirements"])
            n_c = len(entry["hard_constraints"])
            n_p = len(entry["performance_requirements"])
            total = n_f + n_c + n_p
            print(f"    F={n_f}  C={n_c}  P={n_p}  total={total}")

    print(f"\n{'=' * 60}")
    print("EXTRACTION SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'Need ID':<16} {'Title':<50} F  C  P  Total")
    print(f"{'─' * 16} {'─' * 50} ─  ─  ─  ─────")
    grand_total = 0
    for nid in sorted(results.keys()):
        e = results[nid]
        n_f = len(e["functional_requirements"])
        n_c = len(e["hard_constraints"])
        n_p = len(e["performance_requirements"])
        total = n_f + n_c + n_p
        grand_total += total
        flag = " !" if total == 0 else ""
        print(
            f"{nid:<16} {e['title'][:50]:<50} {n_f:<2} {n_c:<2} {n_p:<2} {total}{flag}"
        )
    print(
        f"\n  Total requirements extracted: {grand_total} across {len(results)} FIND needs"
    )

    print(f"\nLoading {NEEDS_PATH}...")
    with open(NEEDS_PATH) as f:
        existing = json.load(f)

    existing_ids = {n["need_id"] for n in existing}
    new_entries = [
        results[nid] for nid in sorted(results.keys()) if nid not in existing_ids
    ]
    already_present = [nid for nid in sorted(results.keys()) if nid in existing_ids]

    if already_present:
        print(f"  Already in file (skipped): {', '.join(already_present)}")

    combined = existing + new_entries
    print(f"  Appending {len(new_entries)} new FIND needs to who_tpp_needs.json...")

    # Atomic write
    tmp = NEEDS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(combined, indent=2))
    tmp.replace(NEEDS_PATH)

    who_count = sum(1 for n in combined if n["need_id"].startswith("WHO"))
    find_count = sum(1 for n in combined if n["need_id"].startswith("FIND"))
    print(
        f"\n  Final corpus: {who_count} WHO needs + {find_count} FIND needs = {len(combined)} total"
    )

    print("\nDone. FIND TPP extraction complete.")
    print(
        "Run step1_rebuild_faiss.py once after all extractions and splitting are complete."
    )


if __name__ == "__main__":
    main()
