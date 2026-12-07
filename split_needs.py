"""Splits compound needs into specific sub-needs and writes who_tpp_needs_expanded.json.

Sonnet classifies each need as atomic or splittable, and a second Sonnet call checks
each proposed split on its own. Sub-needs inherit the parent's requirements with checks
that none are lost, sub-needs that duplicate an existing need are dropped by embedding
similarity, and IDs are assigned last.

    python split_needs.py [--dry-run] [--need WHO-TPP-031]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import anthropic
import numpy as np
from sentence_transformers import SentenceTransformer


NEEDS_PATH = Path("who_tpp_needs.json")
OUTPUT_PATH = Path("who_tpp_needs_expanded.json")
LOG_PATH = Path("outputs/split_needs.log")
CHECKPOINT_PATH = Path("outputs/split_checkpoint.json")
MODEL = "claude-sonnet-4-6"
EMBED_MODEL = "all-mpnet-base-v2"

# Splitting eligibility
MIN_REQS_TO_SPLIT = 8  # parent must have at least this many requirements
MIN_REQS_PER_SUB = 5  # each sub-need must claim at least this many
MAX_SUBS_PER_NEED = 5  # cap on sub-needs per parent
MAX_ORPHAN_FRACTION = 0.25  # reject a split leaving over 25% of requirements unassigned

# Deduplication thresholds
SIM_REJECT_SAME_PARENT = 0.82  # sub-needs from same parent must differ below this
SIM_REJECT_CROSS_NEED = (
    0.88  # sub-need vs different existing need (hallucination signal)
)

API_KEY = os.environ.get("ANTHROPIC_API_KEY")


# Prompts

SPLIT_SYSTEM_TEMPLATE = """You are an expert in global health technology requirements.
Your task: analyse a WHO or FIND Target Product Profile (TPP) need and determine
whether it covers multiple INDEPENDENTLY PATENTABLE use cases.

A split is warranted when:
- The need describes products for different biological targets (e.g. P. falciparum vs P. vivax)
- The need describes products for different use settings that would require fundamentally
  different designs (e.g. community/field use vs centralised laboratory)
- The need describes products at different technology tiers (POC lateral flow vs
  laboratory PCR) where a patent could cover one tier but not the other

A split is NOT warranted when:
- Differences are only in performance threshold (minimum vs optimistic)
- The need describes sequential workflow steps of a single product
- The need is already specific to one pathogen and one use setting

Respond ONLY with valid JSON — no preamble, no markdown fences.

If atomic:
{{"atomic": true, "reason": "<one sentence>"}}

If splittable:
{{
  "atomic": false,
  "splits": [
    {{
      "subneed_title": "<concise title — must reflect requirements, not just paraphrase parent title>",
      "rationale": "<why a patent could address this sub-need but not the others>",
      "functional_req_indices": [0, 2, 4],
      "hard_constraint_indices": [0, 1, 2],
      "perf_req_indices": [1, 3]
    }}
  ]
}}

CRITICAL RULES:
- Every index you cite must exist in the provided requirement lists (0-based)
- Do not invent, paraphrase, or summarise requirements — cite indices only
- All hard constraint indices must appear in EVERY split (they are non-negotiable)
- Each split must have at least {min_per_sub} requirements total
- Maximum {max_subs} splits
"""

VALIDATE_SYSTEM = """You are a patent prior-art specialist reviewing a proposed
decomposition of a technology requirement document.

Your task: verify that the proposed sub-needs are GENUINELY DISTINCT — meaning a
patent could plausibly address one sub-need but not the others.

Criteria for ACCEPT:
- Each sub-need describes a different product design space
- A single patent would clearly fall into at most one sub-need
- Each sub-need has enough specificity to be searchable in patent databases

Criteria for REJECT:
- Sub-needs are just the same product described at different performance levels
- A single patent would almost certainly satisfy multiple sub-needs simultaneously
- Sub-need titles are just the parent title with a vague qualifier

Criteria for MERGE (propose combining two specific sub-needs):
- Two sub-needs are so similar that any patent matching one would also match the other

Respond ONLY with valid JSON — no markdown, no comments:
{{"verdict": "ACCEPT or REJECT or MERGE", "reason": "<one to two sentences>", "merge_pair": [i, j]}}
"""


def fmt_reqs(reqs: list[dict], label: str) -> str:
    lines = [f"  {label}:"]
    for i, r in enumerate(reqs):
        lines.append(
            f"    [{i}] {r.get('variable', '?')}: {r.get('minimum', '')[:120]}"
        )
    return "\n".join(lines)


def pool_text(need: dict, indices_f, indices_c, indices_p) -> str:
    """Concatenate selected requirement texts into a single string for embedding."""
    parts = []
    for i in indices_f:
        r = need["functional_requirements"][i]
        parts.append(f"{r.get('variable', '')} {r.get('minimum', '')}")
    for i in indices_c:
        r = need["hard_constraints"][i]
        parts.append(f"{r.get('variable', '')} {r.get('minimum', '')}")
    for i in indices_p:
        r = need["performance_requirements"][i]
        parts.append(f"{r.get('variable', '')} {r.get('minimum', '')}")
    return " ".join(parts)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def call_claude(client, system: str, user: str, label: str) -> str | None:
    for attempt in range(3):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=4096,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            if not resp.content:
                print(
                    f"  [{label}] empty response (stop_reason={resp.stop_reason}), retry {attempt + 1}"
                )
                time.sleep(4 * (attempt + 1))
                continue
            return resp.content[0].text.strip()
        except anthropic.APIError as e:
            print(f"  [{label}] API error attempt {attempt + 1}: {e}")
            if attempt < 2:
                time.sleep(4 * (attempt + 1))
    return None


def parse_json(raw: str, label: str) -> dict | None:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"  [{label}] JSON parse error: {e}")
        return None


# Step A: classify need as atomic or splittable


def step_a_classify(client, need: dict) -> dict | None:
    nid = need["need_id"]
    f_reqs = need.get("functional_requirements", [])
    c_reqs = need.get("hard_constraints", [])
    p_reqs = need.get("performance_requirements", [])
    total = len(f_reqs) + len(c_reqs) + len(p_reqs)

    # Guardrail: minimum requirements to be eligible
    if total < MIN_REQS_TO_SPLIT:
        return {
            "atomic": True,
            "reason": f"Only {total} requirements — too few to split (min {MIN_REQS_TO_SPLIT})",
        }

    user = f"""Need ID: {nid}
Title: {need.get("title", "")}
Description: {need.get("plain_description", "")[:300]}

Requirements:
{fmt_reqs(f_reqs, "functional_requirements")}
{fmt_reqs(c_reqs, "hard_constraints")}
{fmt_reqs(p_reqs, "performance_requirements")}

Determine if this need should be split into sub-needs."""

    system = SPLIT_SYSTEM_TEMPLATE.format(
        min_per_sub=MIN_REQS_PER_SUB, max_subs=MAX_SUBS_PER_NEED
    )
    raw = call_claude(client, system, user, f"stepA/{nid}")
    if raw is None:
        return None
    return parse_json(raw, f"stepA/{nid}")


# Step B: validate proposed split


def step_b_validate(client, need: dict, splits: list[dict]) -> dict | None:
    nid = need["need_id"]
    f_reqs = need.get("functional_requirements", [])
    p_reqs = need.get("performance_requirements", [])

    sub_descriptions = []
    for i, s in enumerate(splits):
        fi = s.get("functional_req_indices", [])
        pi = s.get("perf_req_indices", [])
        lines = [f"Sub-need {i}: {s['subneed_title']}"]
        lines.append(f"  Rationale: {s['rationale']}")
        for idx in fi:
            if idx < len(f_reqs):
                lines.append(
                    f"  F[{idx}] {f_reqs[idx].get('variable', '')}: {f_reqs[idx].get('minimum', '')[:100]}"
                )
        for idx in pi:
            if idx < len(p_reqs):
                lines.append(
                    f"  P[{idx}] {p_reqs[idx].get('variable', '')}: {p_reqs[idx].get('minimum', '')[:100]}"
                )
        sub_descriptions.append("\n".join(lines))

    user = f"""Parent need: {nid} — {need.get("title", "")}

Proposed sub-needs:
{chr(10).join(sub_descriptions)}

Are these genuinely distinct? Would a patent typically address only ONE of these sub-needs?"""

    raw = call_claude(client, VALIDATE_SYSTEM, user, f"stepB/{nid}")
    if raw is None:
        return None
    return parse_json(raw, f"stepB/{nid}")


# Step C: build sub-need entries with requirement inheritance


def step_c_build(
    need: dict, splits: list[dict], letter_offset: int = 0
) -> list[dict] | None:
    nid = need["need_id"]
    f_reqs = need.get("functional_requirements", [])
    c_reqs = need.get("hard_constraints", [])
    p_reqs = need.get("performance_requirements", [])
    all_indices = {
        "f": set(range(len(f_reqs))),
        "c": set(range(len(c_reqs))),
        "p": set(range(len(p_reqs))),
    }

    sub_entries = []
    assigned_f: set[int] = set()
    assigned_c: set[int] = set()
    assigned_p: set[int] = set()

    for i, s in enumerate(splits):
        letter = chr(ord("a") + i + letter_offset)
        sub_id = f"{nid}{letter}"

        fi = [idx for idx in s.get("functional_req_indices", []) if idx < len(f_reqs)]
        ci = list(
            range(len(c_reqs))
        )  # GUARDRAIL: ALL hard constraints always inherited
        pi = [idx for idx in s.get("perf_req_indices", []) if idx < len(p_reqs)]

        # Guardrail: enforce min requirements per sub-need
        total_sub = len(fi) + len(ci) + len(pi)
        if total_sub < MIN_REQS_PER_SUB:
            print(
                f"  [{sub_id}] REJECTED — only {total_sub} reqs (min {MIN_REQS_PER_SUB})"
            )
            return None

        assigned_f.update(fi)
        assigned_c.update(ci)
        assigned_p.update(pi)

        sub_entries.append(
            {
                "need_id": sub_id,
                "parent_need_id": nid,
                "is_subneed": True,
                "title": s["subneed_title"],
                "source": need.get("source", ""),
                "source_url": need.get("source_url"),
                "disease": need.get("disease"),
                "product_type": need.get("product_type"),
                "plain_description": s["subneed_title"],
                "intended_use": None,
                "target_population": need.get("target_population"),
                "use_setting": None,
                "functional_requirements": [f_reqs[j] for j in fi],
                "hard_constraints": c_reqs,  # all hard constraints
                "performance_requirements": [p_reqs[j] for j in pi],
                "has_sufficient_data": True,
                "source_passages": {
                    f_reqs[j]["variable"]: {
                        "minimum": f_reqs[j]["minimum"],
                        "optimistic": f_reqs[j]["optimistic"],
                    }
                    for j in fi
                    if f_reqs[j].get("variable")
                },
                "split_rationale": s.get("rationale", ""),
            }
        )

    # Guardrail: orphan detection, unassigned functional reqs
    unassigned_f = all_indices["f"] - assigned_f
    unassigned_p = all_indices["p"] - assigned_p
    orphan_count = len(unassigned_f) + len(unassigned_p)
    total_parent = len(f_reqs) + len(p_reqs)
    orphan_frac = orphan_count / total_parent if total_parent > 0 else 0

    if orphan_frac > MAX_ORPHAN_FRACTION:
        print(
            f"  [{nid}] REJECTED — {orphan_count}/{total_parent} requirements unassigned ({orphan_frac:.0%} > {MAX_ORPHAN_FRACTION:.0%})"
        )
        return None

    # Force-assign orphaned functional reqs to the most general sub-need (sub-need 0)
    if unassigned_f and sub_entries:
        extra = [f_reqs[j] for j in sorted(unassigned_f)]
        sub_entries[0]["functional_requirements"].extend(extra)
        print(
            f"  [{nid}] {len(unassigned_f)} orphaned functional reqs assigned to {sub_entries[0]['need_id']}"
        )

    if unassigned_p and sub_entries:
        extra = [p_reqs[j] for j in sorted(unassigned_p)]
        sub_entries[0]["performance_requirements"].extend(extra)

    return sub_entries


# Step D: cross-need deduplication


def step_d_deduplicate(
    sub_entries: list[dict],
    existing_needs: list[dict],
    embed_model: SentenceTransformer,
    proposed_subs_so_far: list[dict],
    parent_need_id: str = "",
) -> list[dict]:
    """Removes sub-needs that nearly duplicate an existing need or each other.

    Similarity uses only functional and performance requirements, because hard
    constraints are shared by every sub-need of a parent and would swamp the
    differences. A sub-need is not compared with its own parent, which it always
    resembles.
    """

    def diff_text(n: dict) -> str:
        """Text from only the differentiating requirements (no hard constraints)."""
        parts = [n.get("title", "")]
        for r in n.get("functional_requirements", []):
            parts.append(f"{r.get('variable', '')} {r.get('minimum', '')}")
        for r in n.get("performance_requirements", []):
            parts.append(f"{r.get('variable', '')} {r.get('minimum', '')}")
        return " ".join(parts)[:2000]

    if not sub_entries:
        return []

    sub_texts = [diff_text(s) for s in sub_entries]
    sub_embs = embed_model.encode(
        sub_texts, normalize_embeddings=True, batch_size=8, device="cpu"
    )

    # Sub-needs of one parent are not compared by embedding, since shared vocabulary makes them
    # always look similar; the Step B validator checks that they are distinct.
    kept = list(range(len(sub_entries)))

    # Check against existing needs (excluding own parent) and already-approved sub-needs
    # Exclude parent: a sub-need is always similar to its parent by construction
    compare_pool = [
        n for n in existing_needs if n.get("need_id") != parent_need_id
    ] + proposed_subs_so_far
    if compare_pool:
        cmp_texts = [diff_text(n) for n in compare_pool]
        cmp_embs = embed_model.encode(
            cmp_texts, normalize_embeddings=True, batch_size=8, device="cpu"
        )
        for i in kept[:]:
            for j, cmp_emb in enumerate(cmp_embs):
                sim = cosine(sub_embs[i], cmp_emb)
                if sim > SIM_REJECT_CROSS_NEED:
                    cmp_id = compare_pool[j].get("need_id", "?")
                    print(
                        f"  DUPLICATE: {sub_entries[i]['need_id']} ≈ {cmp_id} (sim={sim:.3f}) — skipped"
                    )
                    if i in kept:
                        kept.remove(i)
                    break

    return [sub_entries[i] for i in kept]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run", action="store_true", help="Skip API calls, print structure only"
    )
    parser.add_argument("--need", metavar="ID", help="Process only one need ID")
    parser.add_argument(
        "--no-embed-check",
        action="store_true",
        help="Skip embedding deduplication (faster)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip needs already recorded in checkpoint (excluding failures)",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="With --resume, also retry needs marked as failed",
    )
    args = parser.parse_args()

    if not API_KEY and not args.dry_run:
        print("ERROR: ANTHROPIC_API_KEY not set.")
        sys.exit(1)

    client = None if args.dry_run else anthropic.Anthropic(api_key=API_KEY)

    print("Loading needs...")
    with open(NEEDS_PATH) as f:
        needs: list[dict] = json.load(f)

    if args.need:
        target = [n for n in needs if n["need_id"] == args.need]
        if not target:
            print(f"Need {args.need} not found.")
            sys.exit(1)
        process_needs = target
    else:
        process_needs = needs

    embed_model = None
    if not args.no_embed_check and not args.dry_run:
        print(f"Loading embedding model {EMBED_MODEL}...")
        embed_model = SentenceTransformer(EMBED_MODEL, device="cpu")

    checkpoint: dict = {}
    if args.resume and CHECKPOINT_PATH.exists():
        checkpoint = json.loads(CHECKPOINT_PATH.read_text())
        print(f"Resuming: {len(checkpoint)} needs already processed")

    # Pre-load any sub-needs from a prior partial run
    all_sub_entries: list[dict] = []
    if args.resume and OUTPUT_PATH.exists():
        prior = json.loads(OUTPUT_PATH.read_text())
        all_sub_entries = [e for e in prior if e.get("is_subneed")]
        print(f"Loaded {len(all_sub_entries)} sub-entries from prior run")

    print(f"\nProcessing {len(process_needs)} needs\n{'=' * 60}")

    stats = {"atomic": 0, "split": 0, "rejected_b": 0, "rejected_c": 0, "rejected_d": 0}
    log_lines: list[str] = []

    for need in process_needs:
        nid = need["need_id"]
        f_count = len(need.get("functional_requirements", []))
        c_count = len(need.get("hard_constraints", []))
        p_count = len(need.get("performance_requirements", []))
        total = f_count + c_count + p_count
        print(
            f"\n[{nid}] {need.get('title', '')[:60]}  (F={f_count} C={c_count} P={p_count})"
        )

        if args.resume and nid in checkpoint:
            status = checkpoint[nid]
            if status == "failed" and args.retry_failed:
                print("  RETRY (was: failed)")
            else:
                print(f"  SKIP (checkpointed: {status})")
                stats[status] = stats.get(status, 0) + 1
                continue

        if args.dry_run:
            eligible = total >= MIN_REQS_TO_SPLIT
            print(
                f"  {'ELIGIBLE' if eligible else 'TOO FEW REQS'} (total={total}, min={MIN_REQS_TO_SPLIT})"
            )
            continue

        # Step A
        result_a = step_a_classify(client, need)
        if result_a is None:
            print("  Step A failed — skipping")
            checkpoint[nid] = "failed"
            CHECKPOINT_PATH.write_text(json.dumps(checkpoint))
            time.sleep(5)
            continue

        if result_a.get("atomic"):
            print(f"  ATOMIC: {result_a.get('reason', '')}")
            stats["atomic"] += 1
            log_lines.append(f"{nid}: atomic — {result_a.get('reason', '')}")
            checkpoint[nid] = "atomic"
            CHECKPOINT_PATH.write_text(json.dumps(checkpoint))
            continue

        splits = result_a.get("splits", [])
        if not splits or len(splits) < 2:
            print("  Step A: no valid splits proposed")
            stats["atomic"] += 1
            checkpoint[nid] = "atomic"
            CHECKPOINT_PATH.write_text(json.dumps(checkpoint))
            continue

        # Guardrail: cap splits
        splits = splits[:MAX_SUBS_PER_NEED]
        print(f"  Step A: {len(splits)} sub-needs proposed")

        # Validate index bounds
        f_len = len(need.get("functional_requirements", []))
        c_len = len(need.get("hard_constraints", []))
        p_len = len(need.get("performance_requirements", []))
        for s in splits:
            s["functional_req_indices"] = [
                i for i in s.get("functional_req_indices", []) if i < f_len
            ]
            s["hard_constraint_indices"] = [
                i for i in s.get("hard_constraint_indices", []) if i < c_len
            ]
            s["perf_req_indices"] = [
                i for i in s.get("perf_req_indices", []) if i < p_len
            ]

        # Step B: validate
        time.sleep(1)
        result_b = step_b_validate(client, need, splits)
        if result_b is None:
            print("  Step B failed — skipping")
            continue

        verdict = result_b.get("verdict", "REJECT")
        print(f"  Step B verdict: {verdict} — {result_b.get('reason', '')[:100]}")

        if verdict == "REJECT":
            stats["rejected_b"] += 1
            log_lines.append(f"{nid}: rejected(B) — {result_b.get('reason', '')}")
            checkpoint[nid] = "rejected_b"
            CHECKPOINT_PATH.write_text(json.dumps(checkpoint))
            continue

        if verdict == "MERGE":
            pair = result_b.get("merge_pair", [])
            if len(pair) == 2:
                i, j = pair[0], pair[1]
                if 0 <= i < len(splits) and 0 <= j < len(splits) and i != j:
                    # Merge: combine indices from j into i, remove j
                    splits[i]["functional_req_indices"] = sorted(
                        set(
                            splits[i].get("functional_req_indices", [])
                            + splits[j].get("functional_req_indices", [])
                        )
                    )
                    splits[i]["perf_req_indices"] = sorted(
                        set(
                            splits[i].get("perf_req_indices", [])
                            + splits[j].get("perf_req_indices", [])
                        )
                    )
                    splits.pop(j)
                    print(f"  Merged sub-needs {i}+{j} → {len(splits)} remain")
            if len(splits) < 2:
                print("  After merge: only 1 sub-need — treating as atomic")
                stats["atomic"] += 1
                checkpoint[nid] = "atomic"
                CHECKPOINT_PATH.write_text(json.dumps(checkpoint))
                continue

        # Step C: build entries
        time.sleep(0.5)
        sub_entries = step_c_build(need, splits)
        if sub_entries is None:
            stats["rejected_c"] += 1
            log_lines.append(f"{nid}: rejected(C) — orphan or size guardrail")
            checkpoint[nid] = "rejected_c"
            CHECKPOINT_PATH.write_text(json.dumps(checkpoint))
            continue

        # Step D: deduplication
        if embed_model is not None:
            sub_entries = step_d_deduplicate(
                sub_entries, needs, embed_model, all_sub_entries, parent_need_id=nid
            )
            removed = len(splits) - len(sub_entries)
            if removed:
                stats["rejected_d"] += removed
            if len(sub_entries) < 2:
                print("  After dedup: <2 sub-needs — treating as atomic")
                stats["atomic"] += 1
                checkpoint[nid] = "atomic"
                CHECKPOINT_PATH.write_text(json.dumps(checkpoint))
                continue

        stats["split"] += 1
        all_sub_entries.extend(sub_entries)
        ids = [s["need_id"] for s in sub_entries]
        reqs = [
            len(s["functional_requirements"])
            + len(s["hard_constraints"])
            + len(s["performance_requirements"])
            for s in sub_entries
        ]
        print(f"  SPLIT → {ids}  reqs={reqs}")
        log_lines.append(f"{nid}: split → {ids}")
        checkpoint[nid] = "split"
        CHECKPOINT_PATH.write_text(json.dumps(checkpoint))

        time.sleep(2)

    # Output summary
    print(f"\n{'=' * 60}")
    print("SPLIT SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Needs processed    : {len(process_needs)}")
    print(f"  Atomic (no split)  : {stats['atomic']}")
    print(f"  Successfully split : {stats['split']}")
    print(f"  Rejected (step B)  : {stats['rejected_b']}")
    print(f"  Rejected (step C)  : {stats['rejected_c']}")
    print(f"  Dedup removed      : {stats['rejected_d']}")
    print(f"  Sub-needs generated: {len(all_sub_entries)}")

    if args.dry_run or not all_sub_entries:
        print("\nDry-run or no sub-needs generated — not writing output.")
        return

    expanded = list(needs) + all_sub_entries
    tmp = OUTPUT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(expanded, indent=2))
    tmp.replace(OUTPUT_PATH)
    print(f"\n  Wrote {OUTPUT_PATH}:")
    print(
        f"    {len(needs)} original needs + {len(all_sub_entries)} sub-needs = {len(expanded)} total"
    )

    LOG_PATH.parent.mkdir(exist_ok=True)
    LOG_PATH.write_text("\n".join(log_lines))
    print(f"  Split log: {LOG_PATH}")

    print(
        "\nNext step: update config.py NEEDS_PATH to point to who_tpp_needs_expanded.json,"
    )
    print("then rebuild FAISS and run corpus expansion on sub-needs.")


if __name__ == "__main__":
    main()
