"""Compares expert verdicts with the pipeline's verdicts on the same patent and need
pairs and reports Cohen's kappa, precision, recall and F1.

Give the expert validation_packet.json, which leaves out the pipeline's verdicts. The
first run writes an expert_verdicts.json template with one entry per pair (need_id,
patent_id, and expert_verdict set to STRONG_MATCH, PARTIAL_MATCH or NO_MATCH). Run it
again once the template is filled in. Results are printed and saved to
outputs/agreement_report.json.
"""

import json
import sys
from collections import Counter

import config

EXPERT_VERDICTS_PATH = config.OUTPUTS_DIR / "expert_verdicts.json"
AGREEMENT_REPORT_PATH = config.OUTPUTS_DIR / "agreement_report.json"

VERDICT_LABELS = ["STRONG_MATCH", "PARTIAL_MATCH", "NO_MATCH"]
# Collapse to binary for precision/recall: MATCH vs NO_MATCH
POSITIVE_VERDICTS = {"STRONG_MATCH", "PARTIAL_MATCH"}


def generate_expert_template() -> None:
    """
    Generate a blank expert_verdicts.json from validation_packet.json.
    Includes patent title and abstract to help the expert evaluate.
    """
    packet_path = config.VALIDATION_PACKET_PATH
    if not packet_path.exists():
        print(f"ERROR: {packet_path} not found. Run the pipeline first.")
        sys.exit(1)

    with open(packet_path) as f:
        packet = json.load(f)

    import sqlite3

    conn = sqlite3.connect(config.DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT patent_id, title, abstract FROM patents")
    patent_map = {
        r[0]: {"title": r[1], "abstract": (r[2] or "")[:300]} for r in cursor.fetchall()
    }
    conn.close()

    template = []
    for need_entry in packet:
        nid = need_entry["need_id"]
        for survivor in need_entry.get("survivors", []):
            pid = survivor["patent_id"]
            pinfo = patent_map.get(pid, {})
            template.append(
                {
                    "need_id": nid,
                    "need_title": need_entry.get("need_title", ""),
                    "patent_id": pid,
                    "patent_title": pinfo.get("title", ""),
                    "patent_abstract": pinfo.get("abstract", ""),
                    "expert_verdict": "",  # TO BE FILLED IN: STRONG_MATCH / PARTIAL_MATCH / NO_MATCH
                    "expert_notes": "",
                }
            )

    EXPERT_VERDICTS_PATH.write_text(json.dumps(template, indent=2))
    print(f"Expert verdict template written to {EXPERT_VERDICTS_PATH}")
    print(f"  {len(template)} patent-need pairs to review")
    print("\nInstructions:")
    print("  Fill in 'expert_verdict' for each entry:")
    print("    STRONG_MATCH  — patent clearly addresses the need")
    print("    PARTIAL_MATCH — patent partially relevant, gaps exist")
    print("    NO_MATCH      — patent is not relevant to the need")
    print("\nThen run: python compute_agreement.py --compute")


def compute_agreement() -> dict:
    """Compare expert verdicts against AI verdicts and compute agreement metrics."""
    if not EXPERT_VERDICTS_PATH.exists():
        print(f"ERROR: {EXPERT_VERDICTS_PATH} not found.")
        print("Run: python compute_agreement.py --template  to generate it first.")
        sys.exit(1)

    if not config.AI_VERDICTS_PATH.exists():
        print(f"ERROR: {config.AI_VERDICTS_PATH} not found. Run the pipeline first.")
        sys.exit(1)

    with open(EXPERT_VERDICTS_PATH) as f:
        expert_raw = json.load(f)

    with open(config.AI_VERDICTS_PATH) as f:
        ai_raw = json.load(f)

    # Index AI verdicts by (need_id, patent_id)
    ai_map = {
        (v["need_id"], v["patent_id"]): v.get("adjusted_verdict", "NO_MATCH")
        for v in ai_raw
    }

    pairs = []
    skipped = 0
    for entry in expert_raw:
        expert_v = (entry.get("expert_verdict") or "").strip().upper()
        if expert_v not in VERDICT_LABELS:
            skipped += 1
            continue
        nid = entry["need_id"]
        pid = entry["patent_id"]
        ai_v = ai_map.get((nid, pid), "NO_MATCH")
        pairs.append((expert_v, ai_v))

    if not pairs:
        print("No completed expert verdicts found. Fill in expert_verdicts.json first.")
        sys.exit(1)

    print(
        f"\nComputing agreement on {len(pairs)} pairs ({skipped} skipped — blank verdicts)"
    )

    expert_verdicts = [p[0] for p in pairs]
    ai_verdicts = [p[1] for p in pairs]

    confusion: dict[str, dict[str, int]] = {
        label: {ai_label: 0 for ai_label in VERDICT_LABELS} for label in VERDICT_LABELS
    }
    for ev, av in pairs:
        if ev in confusion and av in VERDICT_LABELS:
            confusion[ev][av] += 1

    # Cohen's kappa over the three verdict classes
    n = len(pairs)
    observed_agreement = sum(1 for ev, av in pairs if ev == av) / n
    # Expected agreement
    expert_counts = Counter(expert_verdicts)
    ai_counts = Counter(ai_verdicts)
    expected = sum(
        (expert_counts[label] / n) * (ai_counts[label] / n) for label in VERDICT_LABELS
    )
    kappa = (observed_agreement - expected) / (1 - expected) if expected < 1 else 1.0

    # precision, recall and F1 with strong and partial counted as a match
    tp = sum(
        1 for ev, av in pairs if ev in POSITIVE_VERDICTS and av in POSITIVE_VERDICTS
    )
    fp = sum(
        1 for ev, av in pairs if ev not in POSITIVE_VERDICTS and av in POSITIVE_VERDICTS
    )
    fn = sum(
        1 for ev, av in pairs if ev in POSITIVE_VERDICTS and av not in POSITIVE_VERDICTS
    )
    tn = sum(
        1
        for ev, av in pairs
        if ev not in POSITIVE_VERDICTS and av not in POSITIVE_VERDICTS
    )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / n

    report = {
        "n_pairs_evaluated": n,
        "n_skipped": skipped,
        "observed_agreement": round(observed_agreement, 4),
        "cohens_kappa": round(kappa, 4),
        "kappa_interpretation": _interpret_kappa(kappa),
        "binary_metrics": {
            "positive_class": "STRONG_MATCH or PARTIAL_MATCH",
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
        },
        "confusion_matrix": {
            "rows": "expert_verdict",
            "cols": "ai_verdict",
            "labels": VERDICT_LABELS,
            "matrix": confusion,
        },
        "per_label_counts": {
            "expert": dict(expert_counts),
            "ai": dict(ai_counts),
        },
    }

    AGREEMENT_REPORT_PATH.write_text(json.dumps(report, indent=2))

    print(f"\n{'=' * 55}")
    print("INTER-RATER AGREEMENT REPORT")
    print(f"{'=' * 55}")
    print(f"  Pairs evaluated    : {n}")
    print(f"  Observed agreement : {observed_agreement:.1%}")
    print(f"  Cohen's kappa      : {kappa:.3f} ({_interpret_kappa(kappa)})")
    print("\n  Binary (MATCH vs NO_MATCH):")
    print(f"    Precision  : {precision:.1%}")
    print(f"    Recall     : {recall:.1%}")
    print(f"    F1 score   : {f1:.1%}")
    print(f"    Accuracy   : {accuracy:.1%}")
    print("\n  Confusion matrix (rows=expert, cols=AI):")
    header = f"{'':18}" + "".join(f"{ai_label:>14}" for ai_label in VERDICT_LABELS)
    print(f"  {header}")
    for ev in VERDICT_LABELS:
        row = f"  {ev:<18}" + "".join(
            f"{confusion[ev][av]:>14}" for av in VERDICT_LABELS
        )
        print(row)
    print(f"\n  Full report: {AGREEMENT_REPORT_PATH}")
    print(f"{'=' * 55}\n")

    return report


def _interpret_kappa(k: float) -> str:
    if k < 0:
        return "poor (worse than chance)"
    if k < 0.20:
        return "slight"
    if k < 0.40:
        return "fair"
    if k < 0.60:
        return "moderate"
    if k < 0.80:
        return "substantial"
    return "almost perfect"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Inter-rater reliability for patent pipeline"
    )
    parser.add_argument(
        "--template",
        action="store_true",
        help="Generate blank expert_verdicts.json template",
    )
    parser.add_argument(
        "--compute",
        action="store_true",
        help="Compute agreement metrics from filled expert_verdicts.json",
    )
    args = parser.parse_args()

    if args.template:
        generate_expert_template()
    elif args.compute:
        compute_agreement()
    else:
        parser.print_help()
