"""Builds a small invented corpus so the pipeline runs end to end without the real data
or an API key.

Writes patents.db, patents.faiss with patent_ids.json, publications.faiss with
publication_ids.json, and who_tpp_needs_expanded.json next to config.py. The three
needs, 40 patents and 10 papers are made up, and patent IDs start with SYN so they
cannot be mistaken for real ones. The embedding model downloads on first use (about 420
MB).

    python demo/build_synthetic_corpus.py
    python step10_runner.py --dry-run --clear-checkpoint
    python step10_runner.py --dry-run
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402


def req(variable: str, minimum: str, optimistic: str) -> dict:
    return {"variable": variable, "minimum": minimum, "optimistic": optimistic}


NEEDS = [
    {
        "need_id": "DEMO-001",
        "source": "Synthetic example",
        "source_url": "",
        "title": "Solar-powered cold box for last-mile vaccine delivery",
        "disease": None,
        "product_type": "Medical device",
        "plain_description": (
            "A portable insulated container that keeps vaccines between 2 and 8 degrees C "
            "for several days in places without grid electricity, recharged by a small "
            "solar panel."
        ),
        "intended_use": "Carrying vaccines from a district store to remote outreach sessions",
        "target_population": "Health workers in rural clinics",
        "use_setting": "No reliable electricity; ambient up to 43 degrees C",
        "functional_requirements": [
            req("Holdover time", "72 hours at 43 C ambient", "120 hours"),
            req("Temperature range", "2 to 8 C", "2 to 8 C with no freezing risk"),
            req("Recharge", "Solar panel under 100 W", "Solar or vehicle power"),
            req("Temperature logging", "Alarm on excursion", "Remote data upload"),
        ],
        "hard_constraints": [
            req("Weight when loaded", "Under 15 kg", "Under 10 kg"),
            req("Unit price", "Under 400 USD", "Under 250 USD"),
        ],
        "performance_requirements": [
            req("Freeze prevention", "No exposure below 0 C", "No exposure below 2 C"),
        ],
        "has_sufficient_data": True,
        "source_passages": {},
    },
    {
        "need_id": "DEMO-002",
        "source": "Synthetic example",
        "source_url": "",
        "title": "Point-of-care hemoglobin test without a laboratory",
        "disease": "Anemia",
        "product_type": "Diagnostic",
        "plain_description": (
            "A handheld test that measures hemoglobin from a finger-prick drop of blood "
            "in under two minutes, usable by a community health worker."
        ),
        "intended_use": "Anemia screening during antenatal visits",
        "target_population": "Pregnant women and young children",
        "use_setting": "Community health posts",
        "functional_requirements": [
            req("Sample", "Single finger-prick drop", "Under 10 microlitres"),
            req("Time to result", "Under 2 minutes", "Under 30 seconds"),
            req("Accuracy", "Within 1 g/dL of lab reference", "Within 0.5 g/dL"),
        ],
        "hard_constraints": [
            req("Cost per test", "Under 0.50 USD", "Under 0.20 USD"),
            req("Storage", "Reagents stable at 30 C", "No reagents"),
        ],
        "performance_requirements": [
            req("Operator training", "Under 1 hour", "Under 15 minutes"),
        ],
        "has_sufficient_data": True,
        "source_passages": {},
    },
    {
        "need_id": "DEMO-003",
        "source": "Synthetic example",
        "source_url": "",
        "title": "Low-cost bubble CPAP for newborns in district hospitals",
        "disease": "Neonatal respiratory distress",
        "product_type": "Medical device",
        "plain_description": (
            "A continuous positive airway pressure device for newborns that works from a "
            "compressed-air or oxygen concentrator source, with blended oxygen and humidity."
        ),
        "intended_use": "Treating respiratory distress in preterm newborns",
        "target_population": "Newborns under 2.5 kg",
        "use_setting": "District hospitals with intermittent power",
        "functional_requirements": [
            req("Pressure", "5 to 8 cm H2O", "Adjustable 4 to 10 cm H2O"),
            req("Oxygen blending", "21 to 60 percent", "21 to 100 percent"),
            req("Humidification", "Heated or passover humidifier", "Heated with alarm"),
        ],
        "hard_constraints": [
            req("Power", "Runs through a 2 hour outage", "No electricity needed"),
            req("Unit price", "Under 1,500 USD", "Under 800 USD"),
        ],
        "performance_requirements": [
            req(
                "Nasal interface",
                "Sizes for 0.8 to 4 kg",
                "Reusable after sterilization",
            ),
        ],
        "has_sufficient_data": True,
        "source_passages": {},
    },
]

# (title, abstract) pairs. Roughly a third are on-topic for each need; the rest are
# plausible distractors from other fields so retrieval has something to reject.
PATENTS = [
    (
        "Phase-change insulated container for temperature-sensitive biologics",
        "An insulated box with phase-change material panels holding 2 to 8 C for up to five days at high ambient temperature without power.",
    ),
    (
        "Solar direct-drive refrigerator with ice-lined storage",
        "A refrigerator compressor driven directly by photovoltaic panels freezes an ice lining that keeps the storage compartment cool overnight and on cloudy days.",
    ),
    (
        "Freeze-preventing vaccine carrier with thermal buffer layer",
        "A carrier that separates ice packs from vials with a buffer layer so contents never fall below zero degrees while remaining under 8 C.",
    ),
    (
        "Temperature data logger with excursion alarm for cold chain",
        "A battery-powered logger records container temperature every minute and sounds an alarm when readings leave a configured range.",
    ),
    (
        "Thermoelectric cooler powered by a portable battery pack",
        "A Peltier-based cool box run from a rechargeable battery and a small solar panel, intended for transporting medicines.",
    ),
    (
        "Vacuum insulation panel with getter for long holdover",
        "Vacuum insulation panels with a getter maintain low thermal conductivity for years, extending passive cooling time in transport containers.",
    ),
    (
        "Evaporative cooling pot for vegetable storage",
        "Two nested clay pots separated by wet sand cool stored produce by evaporation in dry climates.",
    ),
    (
        "Insulated lunch box with removable gel pack",
        "A consumer lunch container with a removable freezer gel pack and foam walls.",
    ),
    (
        "Reflectance photometer for hemoglobin in capillary blood",
        "A handheld photometer measures hemoglobin from a microcuvette filled with capillary blood, giving a result in under a minute.",
    ),
    (
        "Paper-based colorimetric strip for blood hemoglobin",
        "A paper strip changes color in proportion to hemoglobin concentration in a single drop of blood and is read against a printed color scale.",
    ),
    (
        "Smartphone camera reading of conjunctival pallor",
        "Software estimates anemia from a photograph of the inner eyelid using color calibration and a learned model.",
    ),
    (
        "Non-invasive spectroscopic hemoglobin sensor on the fingertip",
        "Multi-wavelength light through the fingertip estimates total hemoglobin without drawing blood.",
    ),
    (
        "Reagent-free microfluidic cartridge for whole-blood analysis",
        "A dry cartridge draws a finger-prick sample by capillary action into an optical chamber; no liquid reagents are stored.",
    ),
    (
        "Lancet with depth control for capillary sampling",
        "A single-use lancet with an adjustable depth stop for obtaining a drop of capillary blood.",
    ),
    (
        "Glucose test strip with enzyme electrode",
        "An electrochemical strip with glucose oxidase measures blood glucose from a small sample.",
    ),
    (
        "Water hardness test kit with titration drops",
        "A kit determines calcium and magnesium in water by counting drops of titrant to a color change.",
    ),
    (
        "Bubble continuous positive airway pressure generator with water seal",
        "Expiratory gas bubbles through a water column whose depth sets the airway pressure for neonatal respiratory support.",
    ),
    (
        "Low-flow oxygen blender using venturi entrainment",
        "A venturi entrains room air into an oxygen stream to deliver a set oxygen fraction without compressed air.",
    ),
    (
        "Passover humidifier for neonatal breathing circuits",
        "Gas passes over a heated water surface to add humidity before reaching an infant nasal interface.",
    ),
    (
        "Nasal prong interface sized for preterm infants",
        "Soft silicone nasal prongs in a range of sizes with a fixation bonnet for infants from 0.8 kg.",
    ),
    (
        "Battery-backed air compressor for respiratory devices",
        "A small compressor with an internal battery supplies medical air during power outages for several hours.",
    ),
    (
        "Mechanical ventilator with volume control mode",
        "An intensive-care ventilator delivers set tidal volumes with pressure limits and alarms.",
    ),
    (
        "Snorkel mask with anti-fog coating",
        "A diving mask with a hydrophobic anti-fog coating on the lens.",
    ),
    (
        "Aquarium air pump with adjustable outlet",
        "A diaphragm pump moves air into an aquarium through an adjustable valve.",
    ),
    (
        "Solar charge controller for small off-grid systems",
        "A controller regulates charging of a lead-acid or lithium battery from a solar panel and protects against deep discharge.",
    ),
    (
        "Insulated shipping box made from recycled fibre",
        "A molded fibre box with an inner foil layer for shipping chilled food.",
    ),
    (
        "Cold storage room with thermal energy storage tank",
        "A walk-in cold room stores cooling in a tank of brine to ride through power cuts.",
    ),
    (
        "Infant warmer with radiant heater",
        "A radiant warmer keeps a newborn at a set skin temperature using a servo-controlled heater.",
    ),
    (
        "Pulse oximeter with motion artefact rejection",
        "A fingertip oximeter estimates oxygen saturation while rejecting signal noise from movement.",
    ),
    (
        "Hand-crank charger for mobile phones",
        "A crank generator charges a phone battery when no electricity is available.",
    ),
    (
        "Ceramic water filter with silver coating",
        "A porous ceramic pot filter coated with colloidal silver removes bacteria from drinking water.",
    ),
    (
        "Bicycle-mounted cargo cooler",
        "An insulated box fixed to a bicycle rack for carrying chilled goods.",
    ),
    (
        "Colorimetric urine dipstick with multiple pads",
        "A dipstick with reagent pads for protein, glucose and pH read by color comparison.",
    ),
    (
        "Oxygen concentrator with pressure swing adsorption",
        "Zeolite beds separate oxygen from room air by pressure swing adsorption, producing up to 10 litres per minute.",
    ),
    (
        "Wearable temperature patch for infants",
        "An adhesive sensor patch reports an infant's skin temperature to a phone.",
    ),
    (
        "Drone delivery pod with passive cooling",
        "An insulated pod carried by a drone keeps medical samples cool for short flights.",
    ),
    (
        "Mosquito net treated with long-lasting insecticide",
        "A net incorporating insecticide into the fibre that survives repeated washing.",
    ),
    (
        "Ice pack conditioning indicator",
        "A label on an ice pack shows when it has warmed enough to avoid freezing vaccines.",
    ),
    (
        "Hemoglobin color scale printed on test card",
        "A printed card with calibrated red shades for estimating hemoglobin from a blood spot.",
    ),
    (
        "Foot-operated suction pump for airway clearance",
        "A pedal-operated pump provides suction for clearing a newborn's airway without electricity.",
    ),
]

PUBLICATIONS = [
    (
        "Field performance of passive vaccine carriers in hot climates",
        "We measured holdover times of eight passive carriers at 43 C ambient and found phase-change designs held 2 to 8 C for up to 110 hours.",
    ),
    (
        "Solar direct-drive refrigerators in rural health facilities: a review",
        "Solar direct-drive units removed the need for batteries and reduced cold-chain failures across 120 facilities.",
    ),
    (
        "Accuracy of a paper hemoglobin color scale versus laboratory reference",
        "The color scale was within 1 g/dL of the laboratory value in 78 percent of 600 antenatal samples.",
    ),
    (
        "Capillary versus venous hemoglobin with portable photometers",
        "Portable photometers using capillary blood showed small positive bias compared with venous samples.",
    ),
    (
        "Bubble CPAP outcomes in district hospitals",
        "Introducing bubble CPAP reduced mortality among newborns with respiratory distress in five district hospitals.",
    ),
    (
        "Oxygen blending without compressed air for neonatal care",
        "Venturi-based blending provided stable oxygen fractions between 30 and 60 percent from a single concentrator.",
    ),
    (
        "Humidification in neonatal non-invasive ventilation",
        "Inadequate humidification increased nasal injury; heated passover humidifiers performed best.",
    ),
    (
        "Consumer attitudes toward reusable lunch containers",
        "A survey of 2,000 households on reuse of plastic and steel lunch boxes.",
    ),
    (
        "Evaporative coolers for smallholder vegetable storage",
        "Clay-pot coolers extended tomato shelf life by six days in dry seasons.",
    ),
    (
        "Drone logistics for laboratory samples",
        "Drone flights cut sample transport time from four hours to thirty minutes in a mountainous district.",
    ),
]


def _write_db(path: Path) -> None:
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE patents (
            patent_id TEXT PRIMARY KEY, app_number TEXT, title TEXT, abstract TEXT,
            grant_date TEXT, keyword_group TEXT, raw_json TEXT, jurisdiction TEXT,
            lens_id TEXT, publication_number TEXT, expiry_confirmed BOOLEAN DEFAULT 0,
            source_type TEXT DEFAULT 'PATENT', superseded_by TEXT DEFAULT NULL);
        CREATE TABLE patent_full_text (
            patent_id TEXT PRIMARY KEY, title TEXT, abstract TEXT, claims_text TEXT,
            description_text TEXT, inventors TEXT, assignee TEXT, grant_date TEXT,
            filing_date TEXT, source TEXT, cached_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE publications (
            pub_id TEXT PRIMARY KEY, openalex_id TEXT, pmid TEXT, pmcid TEXT, title TEXT,
            abstract TEXT, authors TEXT, journal TEXT, year INTEGER, doi TEXT,
            publication_type TEXT, concepts TEXT, cited_by_count INTEGER DEFAULT 0,
            oa_url TEXT, full_text TEXT, full_text_source TEXT DEFAULT 'ABSTRACT',
            abstract_only INTEGER DEFAULT 1, keyword_group TEXT, max_need_score REAL,
            best_need_id TEXT, source TEXT DEFAULT 'openalex',
            fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, is_oa INTEGER DEFAULT 0,
            oa_status TEXT);
    """)
    for i, (title, abstract) in enumerate(PATENTS, start=1):
        pid = f"SYN{i:05d}"
        conn.execute(
            "INSERT INTO patents (patent_id, title, abstract, grant_date, jurisdiction, "
            "expiry_confirmed, raw_json) VALUES (?, ?, ?, ?, 'XX', 1, ?)",
            (pid, title, abstract, "1999-01-01", json.dumps({"synthetic": True})),
        )
    for i, (title, abstract) in enumerate(PUBLICATIONS, start=1):
        conn.execute(
            "INSERT INTO publications (pub_id, openalex_id, title, abstract, authors, "
            "journal, year, publication_type) VALUES (?, ?, ?, ?, ?, ?, ?, 'article')",
            (
                f"W9{i:08d}",
                f"W9{i:08d}",
                title,
                abstract,
                json.dumps(["Synthetic Author"]),
                "Synthetic Journal",
                2020,
            ),
        )
    conn.commit()
    conn.close()


def _write_index(
    model, texts: list[str], ids: list[str], index_path: Path, ids_path: Path
) -> None:
    import faiss

    emb = model.encode(texts, batch_size=16, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(index_path))
    ids_path.write_text(json.dumps(ids))


def main() -> None:
    from sentence_transformers import SentenceTransformer

    _write_db(Path(config.DB_PATH))
    Path(config.NEEDS_PATH).write_text(json.dumps(NEEDS, indent=2))
    model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
    _write_index(
        model,
        [f"{t} {a}" for t, a in PATENTS],
        [f"SYN{i:05d}" for i in range(1, len(PATENTS) + 1)],
        Path(config.FAISS_PATH),
        Path(config.IDS_PATH),
    )
    _write_index(
        model,
        [f"{t} {a}" for t, a in PUBLICATIONS],
        [f"W9{i:08d}" for i in range(1, len(PUBLICATIONS) + 1)],
        Path(config.PUBLICATIONS_FAISS_PATH),
        Path(config.PUBLICATIONS_IDS_PATH),
    )
    print(
        f"synthetic corpus: {len(NEEDS)} needs, {len(PATENTS)} patents, "
        f"{len(PUBLICATIONS)} publications -> {ROOT}"
    )


if __name__ == "__main__":
    main()
