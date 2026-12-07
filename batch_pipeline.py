"""Runs the screening funnel through the Anthropic Message Batches API, which costs half
as much per token as live calls.

Retrieval and claim fetching run inline. Then come the Tier 1 screen (Haiku), the claims
analysis (Sonnet), the constraint check and synthesis (Haiku, in parallel), modification
pathways and the multi-source gate (Opus and Sonnet, in parallel), and last the multi-
source combinations (Opus) for needs that passed the gate.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import config
import llm_client
import patents_scraper
import step4_tier1_screen
import step5_claims_analysis
import step6_constraint_check
import step7_synthesis
import step8_modification
import step8_multi_source
import step8b_expert_review
import cost_tracker

if TYPE_CHECKING:
    from step10_runner import CacheManager


# JSON parsing helper (replicates llm_client logic without the call overhead)


def _parse_json_response(text: str) -> dict:
    """Strip markdown fences and parse JSON. Returns {} on failure."""
    import re

    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
    stripped = re.sub(r"\s*```$", "", stripped)
    stripped = stripped.strip()
    try:
        result = json.loads(stripped)
        if isinstance(result, dict):
            return result
        return {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group(0))
                if isinstance(result, dict):
                    return result
            except json.JSONDecodeError:
                pass
    return {}


# BatchPhaseManager


class BatchPhaseManager:
    def __init__(self, run_id: str, cache: "CacheManager", dry_run: bool = False):
        self.run_id = run_id
        self.cache = cache
        self.dry_run = dry_run
        self.checkpoint_dir = config.OUTPUTS_DIR / "batch_checkpoints" / run_id
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if not dry_run:
            import anthropic

            self.client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        else:
            self.client = None
        self._cost_entries: list[dict] = []

    def run_phase(
        self, phase_name: str, requests: list[dict], model: str = "default"
    ) -> dict[str, dict]:
        """
        Submit (or resume) one batch phase.
        Returns {custom_id: parsed_json_dict}.
        If dry_run: calls llm_client.call() sequentially and wraps as batch results.
        model: used for cost tracking only (does not change which model is called).
        """
        if not requests:
            print(f"  [{phase_name}] No requests — skipping")
            return {}

        results_path = self._results_path(phase_name)
        if results_path.exists():
            print(f"  [{phase_name}] Loading cached results from {results_path.name}")
            return self._load_results(results_path)

        if self.dry_run:
            return self._dry_run_phase(phase_name, requests)

        batch_id = self._load_batch_id(phase_name)
        if batch_id is None:
            batch_id = self._submit(phase_name, requests)

        self._wait_for_batch(batch_id, phase_name)
        return self._retrieve_results(phase_name, batch_id, model=model)

    def run_parallel_phases(
        self,
        phases: list[tuple[str, list[dict]]],
        models: dict[str, str] | None = None,
    ) -> dict[str, dict[str, dict]]:
        """
        Submit multiple phases simultaneously.
        phases: [(phase_name, requests), ...]
        models: {phase_name: model_string} for cost tracking (optional)
        Returns {phase_name: {custom_id: result_dict}}.
        """
        if models is None:
            models = {}
        if not phases:
            return {}

        active_phases = [(name, reqs) for name, reqs in phases if reqs]
        if not active_phases:
            return {name: {} for name, _ in phases}

        if self.dry_run:
            results = {}
            for name, reqs in active_phases:
                results[name] = self._dry_run_phase(name, reqs)
            return results

        batch_ids: dict[str, str] = {}
        for name, reqs in active_phases:
            results_path = self._results_path(name)
            if results_path.exists():
                print(f"  [{name}] Already retrieved — skipping submission")
                continue
            bid = self._load_batch_id(name)
            if bid is None:
                bid = self._submit(name, reqs)
            batch_ids[name] = bid

        pending = set(batch_ids.keys())
        all_results: dict[str, dict[str, dict]] = {}

        for name, _ in active_phases:
            results_path = self._results_path(name)
            if results_path.exists():
                all_results[name] = self._load_results(results_path)

        t0 = time.monotonic()
        while pending:
            if time.monotonic() - t0 > config.BATCH_MAX_WAIT:
                raise TimeoutError(
                    f"Batch phases {pending} exceeded BATCH_MAX_WAIT={config.BATCH_MAX_WAIT}s"
                )
            time.sleep(config.BATCH_POLL_INTERVAL)
            finished_this_round = set()
            for name in list(pending):
                bid = batch_ids[name]
                batch = self.client.beta.messages.batches.retrieve(bid)
                status = batch.processing_status
                print(f"  [{name}] batch {bid} status={status}")
                if status == "ended":
                    all_results[name] = self._retrieve_results(
                        name, bid, model=models.get(name, "default")
                    )
                    finished_this_round.add(name)
            pending -= finished_this_round

        # Fill in any empty phases
        for name, _ in phases:
            if name not in all_results:
                all_results[name] = {}

        return all_results

    def _submit(self, phase_name: str, requests: list[dict]) -> str:
        """Submit batch, save batch_id to checkpoint, return batch_id."""
        print(f"  [{phase_name}] Submitting {len(requests)} requests to Batch API...")
        api_requests = []
        for r in requests:
            api_requests.append(
                {
                    "custom_id": r["custom_id"],
                    "params": {
                        "model": r["model"],
                        "max_tokens": r["max_tokens"],
                        "temperature": r["temperature"],
                        "system": r["system_prompt"],
                        "messages": [{"role": "user", "content": r["user_prompt"]}],
                    },
                }
            )
        batch = self.client.beta.messages.batches.create(requests=api_requests)
        batch_id = batch.id
        self._save_batch_id(phase_name, batch_id)
        print(f"  [{phase_name}] Batch submitted: {batch_id}")
        return batch_id

    def _wait_for_batch(self, batch_id: str, phase_name: str) -> None:
        """Poll every BATCH_POLL_INTERVAL seconds until status == 'ended'."""
        t0 = time.monotonic()
        while True:
            if time.monotonic() - t0 > config.BATCH_MAX_WAIT:
                raise TimeoutError(
                    f"Batch {batch_id} ({phase_name}) exceeded BATCH_MAX_WAIT={config.BATCH_MAX_WAIT}s"
                )
            time.sleep(config.BATCH_POLL_INTERVAL)
            batch = self.client.beta.messages.batches.retrieve(batch_id)
            status = batch.processing_status
            counts = getattr(batch, "request_counts", None)
            print(
                f"  [{phase_name}] batch {batch_id} status={status}"
                + (f" counts={counts}" if counts else "")
            )
            if status == "ended":
                break

    # Phases whose responses are plain markdown (not JSON), store raw text
    _RAW_TEXT_PHASES = {"phase6c"}

    def _retrieve_results(
        self, phase_name: str, batch_id: str, model: str = "default"
    ) -> dict[str, dict]:
        """
        Stream results, parse JSON from each message content,
        save to phase_results.jsonl, return {custom_id: parsed_dict}.
        Accumulates token usage via CostAccumulator and flushes to phase_cost_log.
        Polls admin-key balance before/after streaming for exact per-phase cost.

        For phases in _RAW_TEXT_PHASES the response is plain text (e.g. markdown),
        so we store {"raw_response": text} instead of attempting JSON parsing.
        """
        print(f"  [{phase_name}] Retrieving results for batch {batch_id}...")
        results: dict[str, dict] = {}
        results_path = self._results_path(phase_name)
        acc = cost_tracker.CostAccumulator(self.run_id, model)
        raw_text_mode = phase_name in self._RAW_TEXT_PHASES

        with results_path.open("w") as fh:
            for result in self.client.beta.messages.batches.results(batch_id):
                cid = result.custom_id
                if result.result.type == "succeeded":
                    content = result.result.message.content
                    if not content:
                        print(
                            f"  [{phase_name}] Request {cid} returned empty content — skipping"
                        )
                        results[cid] = {}
                        fh.write(
                            json.dumps(
                                {
                                    "custom_id": cid,
                                    "result": {},
                                    "error": "empty_content",
                                }
                            )
                            + "\n"
                        )
                        acc.n_errors += 1
                        continue
                    text = content[0].text
                    if raw_text_mode:
                        parsed = {"raw_response": text}
                    else:
                        parsed = _parse_json_response(text)
                    results[cid] = parsed
                    fh.write(json.dumps({"custom_id": cid, "result": parsed}) + "\n")

                    # Capture exact token counts from batch response
                    usage = result.result.message.usage
                    self._cost_entries.append(
                        {
                            "custom_id": cid,
                            "input_tokens": usage.input_tokens,
                            "output_tokens": usage.output_tokens,
                            "batch_mode": True,
                        }
                    )
                    acc.add_usage_dict(usage.input_tokens, usage.output_tokens)
                else:
                    err_type = getattr(result.result, "type", "error")
                    print(f"  [{phase_name}] Request {cid} errored: {err_type}")
                    results[cid] = {}
                    fh.write(
                        json.dumps({"custom_id": cid, "result": {}, "error": err_type})
                        + "\n"
                    )
                    acc.n_errors += 1

        print(f"  [{phase_name}] {len(results)} results retrieved")
        summary = acc.flush(phase_name)
        print(
            f"  [{phase_name}] cost: ${summary['cost_usd']:.4f}  "
            f"({summary['input_tokens']:,} in / {summary['output_tokens']:,} out tokens)"
        )
        return results

    def _load_batch_id(self, phase_name: str) -> str | None:
        """Load saved batch_id from checkpoint file, or None."""
        path = self.checkpoint_dir / f"{phase_name}_batch_id.txt"
        if path.exists():
            bid = path.read_text().strip()
            if bid:
                print(f"  [{phase_name}] Resuming batch {bid}")
                return bid
        return None

    def _save_batch_id(self, phase_name: str, batch_id: str) -> None:
        path = self.checkpoint_dir / f"{phase_name}_batch_id.txt"
        path.write_text(batch_id)

    def _results_path(self, phase_name: str) -> Path:
        return self.checkpoint_dir / f"{phase_name}_results.jsonl"

    def _load_results(self, path: Path) -> dict[str, dict]:
        """Load already-retrieved results from jsonl file."""
        results: dict[str, dict] = {}
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                results[entry["custom_id"]] = entry.get("result", {})
            except (json.JSONDecodeError, KeyError):
                pass
        return results

    def _dry_run_phase(self, phase_name: str, requests: list[dict]) -> dict[str, dict]:
        """In dry_run, call llm_client.call() sequentially for each request."""
        results: dict[str, dict] = {}
        results_path = self._results_path(phase_name)
        print(
            f"  [{phase_name}] DRY_RUN: processing {len(requests)} requests sequentially"
        )
        with results_path.open("w") as fh:
            for r in requests:
                cid = r["custom_id"]
                try:
                    parsed = llm_client.call(
                        step=phase_name,
                        need_id=cid.split("__")[0],
                        patent_id=cid,
                        pipeline_tier="batch_dry_run",
                        model=r["model"],
                        system_prompt=r["system_prompt"],
                        user_prompt=r["user_prompt"],
                        max_tokens=r["max_tokens"],
                        temperature=r["temperature"],
                    )
                except Exception as exc:
                    print(f"    [{phase_name}] DRY_RUN request {cid} failed: {exc}")
                    parsed = {}
                results[cid] = parsed
                fh.write(json.dumps({"custom_id": cid, "result": parsed}) + "\n")
        return results

    def cost_summary(self) -> dict:
        """Return cost summary with 0.5x multiplier applied."""
        PRICING = {
            config.MODEL_TIER1: {"input": 0.80, "output": 4.00},
            config.MODEL_TIER2: {"input": 3.00, "output": 15.00},
            config.MODEL_MODIFICATION: {"input": 15.00, "output": 75.00},
        }
        total_in = total_out = total_cost = 0.0
        for entry in self._cost_entries:
            # Guess model from token counts for now (not tracked per-entry in batch mode)
            i_tok = entry["input_tokens"]
            o_tok = entry["output_tokens"]
            p = {"input": 3.00, "output": 15.00}  # default to Sonnet pricing
            cost = (i_tok * p["input"] + o_tok * p["output"]) / 1_000_000
            cost *= 0.5  # batch 50% discount
            total_in += i_tok
            total_out += o_tok
            total_cost += cost

        return {
            "total_calls": len(self._cost_entries),
            "total_input_tokens": int(total_in),
            "total_output_tokens": int(total_out),
            "total_cost_usd": round(total_cost, 4),
            "batch_discount_applied": True,
        }


# run_pipeline_batch


def run_pipeline_batch(
    needs: list[dict],
    ctx: dict,
    cache: "CacheManager",
    run_id: str,
    no_modifications: bool = False,
    no_opus: bool = False,
) -> list[dict]:
    """
    Run the full pipeline in batch mode.
    Returns list of NeedBundle dicts (same format as sequential mode).
    """
    from step3_hybrid import hybrid_search

    dry_run = config.DRY_RUN
    phase_mgr = BatchPhaseManager(run_id=run_id, cache=cache, dry_run=dry_run)
    _run_bal_before: Optional[float] = None  # set below if admin key is available
    _run_bal_after: Optional[float] = None

    print(f"\n{'=' * 60}")
    print(f"Batch Pipeline  (run_id={run_id}  dry_run={dry_run})")
    print(f"{'=' * 60}\n")

    # Token-based cost tracking (per-phase, via phase_cost_log table)
    _run_bal_before: Optional[float] = None
    _run_bal_after: Optional[float] = None

    # Phase 0, Retrieval for all needs (no LLM)
    print("Phase 0: Retrieval for all needs...")
    all_candidates: dict[str, list[dict]] = {}
    superseded_ids: set[str] = ctx.get("superseded_ids", set())

    _ret_source_mode = (
        "pubs_only"
        if ctx.get("no_patents")
        else "patents_only"
        if ctx.get("no_publications")
        else "all"
    )
    _adaptive_thresholds: dict[str, float] = ctx.get("adaptive_thresholds", {})

    for need in needs:
        nid = need["need_id"]
        # Use per-need adaptive threshold if available, else config default
        _ret_score_cutoff = _adaptive_thresholds.get(nid, config.RETRIEVAL_SCORE_CUTOFF)

        # Check retrieval cache before calling hybrid_search
        _cached_cands = cache.get_retrieval(nid, _ret_score_cutoff, _ret_source_mode)
        if _cached_cands is not None:
            all_candidates[nid] = _cached_cands
            print(f"  [{nid}] Retrieval cache hit: {len(_cached_cands)} candidates")
            continue

        try:
            candidates = hybrid_search(
                need,
                ctx["faiss_index"],
                ctx["faiss_ids"],
                ctx["bm25"],
                ctx["bm25_ids"],
                ctx["model"],
                ctx["patent_map"],
                pub_faiss_index=ctx.get("pub_faiss_index"),
                pub_faiss_ids=ctx.get("pub_faiss_ids"),
                pub_map=ctx.get("pub_map"),
                pub_max_candidates=ctx.get("pub_max_candidates"),
                score_threshold=_ret_score_cutoff,
            )
        except Exception as exc:
            print(f"  [{nid}] Retrieval FAILED: {exc}")
            all_candidates[nid] = []
            continue

        if ctx.get("no_patents"):
            candidates = [
                c for c in candidates if c.get("source_type") == "PUBLICATION"
            ]
        if ctx.get("no_publications"):
            candidates = [
                c for c in candidates if c.get("source_type") != "PUBLICATION"
            ]
        if superseded_ids:
            candidates = [c for c in candidates if c["patent_id"] not in superseded_ids]

        all_candidates[nid] = candidates
        cache.write_retrieval(nid, _ret_score_cutoff, _ret_source_mode, candidates)
        print(
            f"  [{nid}] {len(candidates)} candidates (threshold={_ret_score_cutoff:.2f})"
        )

    _total_candidates = sum(len(v) for v in all_candidates.values())
    print(
        f"\n→ Phase 0  [retrieval, no LLM]:  {_total_candidates} candidates across {len(needs)} needs\n"
    )

    # Phase 1, Tier 1 Screen
    print("\nPhase 1: Building Tier 1 requests...")
    phase1_requests: list[dict] = []
    # custom_id mapped to (need_id, score_map, source_map, batch_candidates)
    phase1_meta: dict[str, dict] = {}

    for need in needs:
        nid = need["need_id"]
        candidates = all_candidates.get(nid, [])
        if not candidates:
            continue

        score_map = {c["patent_id"]: c.get("combined_score", 0.0) for c in candidates}
        source_map = {
            c["patent_id"]: c.get("source_type", "PATENT") for c in candidates
        }

        # Separate cached from uncached
        pids = [c["patent_id"] for c in candidates]
        cached_verdicts = cache.get_tier1_batch(nid, pids)
        uncached = [c for c in candidates if cached_verdicts[c["patent_id"]] is None]

        if not uncached:
            print(f"  [{nid}] All {len(candidates)} candidates cached at Tier 1")
            continue

        reqs = step4_tier1_screen.build_batch_requests(need, uncached)
        for r in reqs:
            # Record which candidates belong to this batch request
            cid = r["custom_id"]
            phase1_meta[cid] = {
                "need_id": nid,
                "score_map": score_map,
                "source_map": source_map,
            }
        phase1_requests.extend(reqs)

    print(f"  {len(phase1_requests)} Tier 1 batch requests to submit")
    phase1_results = phase_mgr.run_phase(
        "phase1", phase1_requests, model=config.MODEL_TIER1
    )

    print("\nParsing Phase 1 results...")
    all_survivors: dict[str, list[dict]] = {}

    for need in needs:
        nid = need["need_id"]
        candidates = all_candidates.get(nid, [])
        score_map = {c["patent_id"]: c.get("combined_score", 0.0) for c in candidates}
        source_map = {
            c["patent_id"]: c.get("source_type", "PATENT") for c in candidates
        }

        pids = [c["patent_id"] for c in candidates]
        cached_verdicts = cache.get_tier1_batch(nid, pids)
        cached_yes = [
            c for c in candidates if cached_verdicts.get(c["patent_id"]) == "YES"
        ]

        new_survivors: list[dict] = []
        low_conf_all: list[dict] = []

        for cid, raw in phase1_results.items():
            meta = phase1_meta.get(cid)
            if meta is None or meta["need_id"] != nid:
                continue
            survivors_batch, low_conf = step4_tier1_screen.parse_tier1_batch_result(
                raw=raw,
                custom_id=cid,
                score_map=meta["score_map"],
                source_map=meta["source_map"],
                need_id=nid,
            )
            new_survivors.extend(survivors_batch)
            low_conf_all.extend(low_conf)

        new_survivor_ids = {s["patent_id"] for s in new_survivors}
        # Identify which uncached pids belong to this need's batches
        uncached_pids = {pid for pid in pids if cached_verdicts.get(pid) is None}
        # Only write cache entries for pids that were actually sent in a batch for this need
        sent_pids: set[str] = set()
        for cid, meta in phase1_meta.items():
            if meta["need_id"] == nid and cid in phase1_results:
                # All pids that appear in this batch's raw response
                raw = phase1_results[cid]
                for item in raw.get("verdicts", []):
                    pid = str(item.get("patent_id") or item.get("pub_id") or "")
                    if pid:
                        sent_pids.add(pid)

        for pid in sent_pids & uncached_pids:
            verdict = "YES" if pid in new_survivor_ids else "NO"
            surv = next((s for s in new_survivors if s["patent_id"] == pid), {})
            quotes = json.dumps(surv.get("supporting_quote") or "")
            conf = surv.get("confidence", "")
            cache.write_tier1(pid, nid, verdict, conf, quotes)

        if low_conf_all:
            step4_tier1_screen._append_low_confidence_log(low_conf_all)

        survivors = cached_yes + new_survivors
        survivors.sort(key=lambda x: x.get("combined_score", 0.0), reverse=True)

        # Publication cap
        pub_t1 = [s for s in survivors if s.get("source_type") == "PUBLICATION"]
        pat_t1 = [s for s in survivors if s.get("source_type") != "PUBLICATION"]
        max_pub_t2 = config.PUBLICATION_MAX_TIER2
        if len(pub_t1) > max_pub_t2:
            pub_t1 = sorted(
                pub_t1, key=lambda x: x.get("combined_score", 0), reverse=True
            )[:max_pub_t2]
            survivors = pat_t1 + pub_t1

        all_survivors[nid] = survivors
        print(
            f"  [{nid}] {len(survivors)} Tier 1 survivors "
            f"({len(cached_yes)} cached + {len(new_survivors)} new)"
        )

    _total_survivors = sum(len(v) for v in all_survivors.values())
    print(
        f"\n→ Phase 1  [Tier 1 screen, Haiku]:     {_total_candidates} in  →  {_total_survivors} out\n"
    )

    # Claims scraping (between Phase 1 and Phase 2), parallel
    print("\nPhase 0b: Scraping claims for patent survivors...")
    claims_cache: dict[str, list | None] = {}

    # Collect all unique non-publication patent IDs across all needs
    _all_pids: list[str] = []
    _seen_pids: set[str] = set()
    for need in needs:
        nid = need["need_id"]
        for s in all_survivors.get(nid, []):
            pid = s["patent_id"]
            if s.get("source_type") != "PUBLICATION" and pid not in _seen_pids:
                _all_pids.append(pid)
                _seen_pids.add(pid)

    print(f"  {len(_all_pids)} unique patents to fetch claims for")

    _SCRAPE_WORKERS = 8
    _completed = 0
    _progress_interval = max(1, len(_all_pids) // 20)  # print every ~5%

    def _fetch_one(pid: str) -> tuple[str, list | None]:
        try:
            return pid, patents_scraper.fetch_claims(pid)
        except Exception as exc:
            print(f"  [{pid}] Claims scrape failed: {exc}")
            return pid, None

    with ThreadPoolExecutor(max_workers=_SCRAPE_WORKERS) as executor:
        futures = {executor.submit(_fetch_one, pid): pid for pid in _all_pids}
        for fut in as_completed(futures):
            pid, result = fut.result()
            claims_cache[pid] = result
            _completed += 1
            if _completed % _progress_interval == 0 or _completed == len(_all_pids):
                _cached_count = sum(1 for v in claims_cache.values() if v is not None)
                print(
                    f"  Progress: {_completed}/{len(_all_pids)} done "
                    f"({_cached_count} with claims)"
                )

    print(
        f"  Phase 0b complete: {len(claims_cache)} patents, "
        f"{sum(1 for v in claims_cache.values() if v is not None)} with claims"
    )

    # Phase 2, Claims Analysis
    print("\nPhase 2: Building Claims Analysis requests...")
    phase2_requests: list[dict] = []
    # custom_id mapped to (need, tier1_result, claims_available)
    phase2_meta: dict[str, dict] = {}

    for need in needs:
        nid = need["need_id"]
        for tier1_result in all_survivors.get(nid, []):
            pid = tier1_result["patent_id"]

            cached_full = cache.get(pid, nid)
            if cached_full is not None and cached_full.get("tier2_verdict") is not None:
                continue  # already cached, skip

            req = step5_claims_analysis.build_batch_request(
                need=need,
                tier1_result=tier1_result,
                patent_map=ctx["patent_map"],
                claims_cache=claims_cache,
            )
            cid = req["custom_id"]
            claims = claims_cache.get(pid)
            claims_available = (
                claims is not None and len(claims) > 0
                if tier1_result.get("source_type") != "PUBLICATION"
                else False
            )
            phase2_meta[cid] = {
                "need": need,
                "tier1_result": tier1_result,
                "claims_available": claims_available,
            }
            phase2_requests.append(req)

    print(f"  {len(phase2_requests)} Claims Analysis requests to submit")
    phase2_results = phase_mgr.run_phase(
        "phase2", phase2_requests, model=config.MODEL_TIER2
    )

    print("\nParsing Phase 2 results...")
    all_s5: dict[str, dict[str, dict]] = {need["need_id"]: {} for need in needs}

    # First load from cache
    for need in needs:
        nid = need["need_id"]
        for tier1_result in all_survivors.get(nid, []):
            pid = tier1_result["patent_id"]
            cached_full = cache.get(pid, nid)
            if cached_full is not None and cached_full.get("tier2_verdict") is not None:
                s5 = {
                    "patent_id": pid,
                    "source_type": tier1_result.get("source_type", "PATENT"),
                    "verdict": cached_full["tier2_verdict"],
                    "requirement_coverage": json.loads(
                        cached_full.get("tier2_covered") or "[]"
                    ),
                    "uncovered_requirements": json.loads(
                        cached_full.get("tier2_uncovered") or "[]"
                    ),
                    "n_requirements": 0,
                    "n_covered": 0,
                    "modification_viability": (
                        cached_full.get("tier2_modification_viability")
                        or cached_full.get("sonnet_prescreen", "UNCERTAIN")
                    ),
                    "_from_cache": True,
                }
                all_s5[nid][pid] = s5

    # Then parse new results
    for cid, raw in phase2_results.items():
        meta = phase2_meta.get(cid)
        if meta is None:
            continue
        need = meta["need"]
        nid = need["need_id"]
        tier1_result = meta["tier1_result"]
        pid = tier1_result["patent_id"]
        claims_available = meta["claims_available"]

        s5 = step5_claims_analysis.parse_batch_result(
            raw=raw,
            tier1_result=tier1_result,
            need=need,
            claims_available=claims_available,
        )
        all_s5[nid][pid] = s5
        cache.write_tier2(pid, nid, s5)

    _s5_strong = sum(
        1
        for nid in all_s5
        for s in all_s5[nid].values()
        if s.get("verdict") == "STRONG"
    )
    _s5_partial = sum(
        1
        for nid in all_s5
        for s in all_s5[nid].values()
        if s.get("verdict") == "PARTIAL"
    )
    _s5_no = sum(
        1
        for nid in all_s5
        for s in all_s5[nid].values()
        if s.get("verdict") == "NO_MATCH"
    )
    _s5_advancing = _s5_strong + _s5_partial
    print(
        f"\n→ Phase 2  [claims analysis, Sonnet]:  {_total_survivors} in  →  {_s5_advancing} out"
        f"  ({_s5_strong} STRONG  {_s5_partial} PARTIAL  {_s5_no} NO_MATCH)\n"
    )

    # Build Phase 3+4 inputs, only PARTIAL/STRONG survivors
    print("\nPhase 3+4: Building Constraint Check and Synthesis requests...")
    phase3_requests: list[dict] = []
    phase4_requests: list[dict] = []
    phase3_meta: dict[str, dict] = {}
    phase4_meta: dict[str, dict] = {}

    for need in needs:
        nid = need["need_id"]
        for pid, s5 in all_s5.get(nid, {}).items():
            if s5.get("verdict") == "NO_MATCH":
                continue

            # Phase 3, Constraint Check
            constraints = need.get("hard_constraints") or []
            if constraints:
                cached_full = cache.get(pid, nid)
                if cached_full is None or cached_full.get("tier3_verdict") is None:
                    req = step6_constraint_check.build_batch_request(
                        need, s5, ctx["patent_map"]
                    )
                    cid = req["custom_id"]
                    phase3_meta[cid] = {"need": need, "s5": s5}
                    phase3_requests.append(req)

            # Phase 4, Synthesis
            cached_full = cache.get(pid, nid)
            if cached_full is None or cached_full.get("synthesis_verdict") is None:
                req = step7_synthesis.build_batch_request(need, s5, ctx["patent_map"])
                cid = req["custom_id"]
                phase4_meta[cid] = {"need": need, "s5": s5}
                phase4_requests.append(req)

    print(
        f"  {len(phase3_requests)} Constraint Check requests, "
        f"{len(phase4_requests)} Synthesis requests"
    )

    parallel_results = phase_mgr.run_parallel_phases(
        [("phase3", phase3_requests), ("phase4", phase4_requests)],
        models={"phase3": config.MODEL_TIER1, "phase4": config.MODEL_TIER1},
    )
    phase3_results = parallel_results.get("phase3", {})
    phase4_results = parallel_results.get("phase4", {})

    print("\nParsing Phase 3+4 results...")
    all_s6: dict[str, dict[str, dict]] = {need["need_id"]: {} for need in needs}
    all_s7: dict[str, dict[str, dict]] = {need["need_id"]: {} for need in needs}

    for need in needs:
        nid = need["need_id"]
        for pid, s5 in all_s5.get(nid, {}).items():
            if s5.get("verdict") == "NO_MATCH":
                continue
            constraints = need.get("hard_constraints") or []
            if not constraints:
                # no constraints means the default CLEAR result
                result = dict(step6_constraint_check._NO_CONSTRAINTS_RESULT)
                result["patent_id"] = pid
                all_s6[nid][pid] = result
                continue
            cached_full = cache.get(pid, nid)
            if cached_full is not None and cached_full.get("tier3_verdict") is not None:
                _cached_viols = json.loads(cached_full.get("tier3_violations") or "[]")
                all_s6[nid][pid] = {
                    "patent_id": pid,
                    "constraint_verdicts": {},
                    "violation_evidence": {},
                    "hard_violation_count": len(_cached_viols),
                    "violations": _cached_viols,
                    "overall": cached_full.get("tier3_verdict", "CLEAR"),
                    "unclear_constraints": [],
                    "_from_cache": True,
                }

    for cid, raw in phase3_results.items():
        meta = phase3_meta.get(cid)
        if meta is None:
            continue
        nid = meta["need"]["need_id"]
        s5 = meta["s5"]
        s6 = step6_constraint_check.parse_batch_result(s5, raw)
        all_s6[nid][s6["patent_id"]] = s6

    for need in needs:
        nid = need["need_id"]
        for pid, s5 in all_s5.get(nid, {}).items():
            if s5.get("verdict") == "NO_MATCH":
                continue
            cached_full = cache.get(pid, nid)
            if (
                cached_full is not None
                and cached_full.get("synthesis_verdict") is not None
            ):
                all_s7[nid][pid] = {
                    "patent_id": pid,
                    "technical_match": cached_full["synthesis_verdict"],
                    "evidence_quality": "PLAUSIBLE",
                    "confidence": cached_full.get("synthesis_confidence") or 0.5,
                    "justification": "",
                    "coverage_pct": 0,
                    "violation_count": 0,
                    "_from_cache": True,
                }

    for cid, raw in phase4_results.items():
        meta = phase4_meta.get(cid)
        if meta is None:
            continue
        nid = meta["need"]["need_id"]
        s5 = meta["s5"]
        s7 = step7_synthesis.parse_batch_result(s5, raw)
        all_s7[nid][s7["patent_id"]] = s7

    for need in needs:
        nid = need["need_id"]
        for pid, s7 in all_s7.get(nid, {}).items():
            if s7.get("_from_cache"):
                continue
            s6 = all_s6.get(nid, {}).get(pid, {})
            cache.write_tier3(pid, nid, s6, s7)

    for need in needs:
        nid = need["need_id"]
        for pid, s7 in all_s7.get(nid, {}).items():
            s6 = all_s6.get(nid, {}).get(pid, {})
            s7["violation_count"] = s6.get("hard_violation_count", 0)

    _s7_strong = sum(
        1
        for nid in all_s7
        for s in all_s7[nid].values()
        if s.get("technical_match") == "STRONG"
    )
    _s7_partial = sum(
        1
        for nid in all_s7
        for s in all_s7[nid].values()
        if s.get("technical_match") == "PARTIAL"
    )
    _s6_blocked = sum(
        1
        for nid in all_s6
        for s in all_s6[nid].values()
        if s.get("hard_violation_count", 0) > 0
    )
    # STRONG complete = no violations AND no uncovered requirements (no modification needed)
    _s7_strong_complete = sum(
        1
        for nid in all_s7
        for pid, s in all_s7[nid].items()
        if s.get("technical_match") == "STRONG"
        and all_s6.get(nid, {}).get(pid, {}).get("hard_violation_count", 0) == 0
        and not all_s5.get(nid, {}).get(pid, {}).get("uncovered_requirements")
    )
    _s7_strong_needs_mod = _s7_strong - _s7_strong_complete
    _entering_4b = _s7_partial + _s7_strong_needs_mod
    print(
        f"\n→ Phase 3  [constraint check, Haiku]: {_s5_advancing} in  →  {_s5_advancing - _s6_blocked} out"
        f"  ({_s6_blocked} hard-constraint violations)"
    )
    print(
        f"→ Phase 4  [synthesis, Haiku]:         {_s5_advancing} in  →  {_s7_strong + _s7_partial} out"
        f"  ({_s7_strong} STRONG  {_s7_partial} PARTIAL)"
    )
    print(
        f"   of STRONG: {_s7_strong_complete} complete (no gaps)  "
        f"{_s7_strong_needs_mod} need modification"
    )
    print(f"   → {_entering_4b} total entering Phase 4b prescreen\n")

    # Phase 4b, Pre-Opus Sonnet screen (always run, even with --no-opus)
    # Determines exact Opus inputs. Results gate Phase 5.
    print("\nPhase 4b: Building Pre-Opus prescreen requests...")
    phase4b_requests: list[dict] = []
    phase4b_meta: dict[str, dict] = {}  # custom_id mapped to {need, s5, s6, s7}
    all_prescreen: dict[str, dict[str, dict]] = {need["need_id"]: {} for need in needs}

    _4b_skipped_not_viable = 0
    _4b_skipped_pub = 0
    _4b_skipped_strong_complete = 0

    for need in needs:
        nid = need["need_id"]
        for pid, s7 in all_s7.get(nid, {}).items():
            s5 = all_s5.get(nid, {}).get(pid, {})
            s6 = all_s6.get(nid, {}).get(pid, {})

            # Skip if already eliminated by step5 viability check
            if s5.get("modification_viability") == "NOT_VIABLE":
                _4b_skipped_not_viable += 1
                continue

            # Publications never go to modification
            if s5.get("source_type") == "PUBLICATION":
                _4b_skipped_pub += 1
                continue

            # Complete matches still go through Phase 4b so the holistic screen reaches the
            # expert review; they skip the Phase 5 modifications.
            if (
                s7.get("technical_match") == "STRONG"
                and s6.get("hard_violation_count", 0) == 0
                and not s5.get("uncovered_requirements")
            ):
                _4b_skipped_strong_complete += 1
                # fall through to prescreen cache check / batch request below

            _cached_ps = cache.get_prescreen(pid, nid)
            if _cached_ps is not None:
                all_prescreen[nid][pid] = _cached_ps
                continue

            req = step8_modification.build_prescreen_batch_request(
                need, s5, s6, s7, ctx["patent_map"]
            )
            if req is not None:
                cid = req["custom_id"]
                phase4b_meta[cid] = {"need": need, "s5": s5, "s6": s6, "s7": s7}
                phase4b_requests.append(req)

    _4b_cached = sum(len(v) for v in all_prescreen.values())
    _4b_input = len(phase4b_requests) + _4b_cached
    print(
        f"  {_4b_input} to evaluate  ({_4b_cached} cached, {len(phase4b_requests)} new requests)"
        f"  |  skipped: {_4b_skipped_pub} publications  "
        f"{_4b_skipped_not_viable} not-viable  "
        f"({_4b_skipped_strong_complete} STRONG-complete included for holistic screen)"
    )
    phase4b_results = phase_mgr.run_phase(
        "phase4b", phase4b_requests, model=config.MODEL_TIER2
    )

    # Parse Phase 4b results and apply to all_s5
    for cid, raw in phase4b_results.items():
        meta = phase4b_meta.get(cid)
        if meta is None:
            continue
        nid = meta["need"]["need_id"]
        pid = meta["s5"]["patent_id"]
        ps = step8_modification.parse_prescreen_batch_result(pid, nid, raw)
        all_prescreen[nid][pid] = ps
        cache.write_prescreen(pid, nid, ps)
        # Propagate block into s5.modification_viability so Phase 5 gate sees it
        if not ps.get("proceed_to_step8", True):
            meta["s5"]["modification_viability"] = "NOT_VIABLE"

    # Also propagate cached prescreen blocks
    for nid, ps_map in all_prescreen.items():
        for pid, ps in ps_map.items():
            if not ps.get("proceed_to_step8", True):
                s5 = all_s5.get(nid, {}).get(pid, {})
                if s5:
                    s5["modification_viability"] = "NOT_VIABLE"

    _n_proceed = sum(
        1
        for nid, ps_map in all_prescreen.items()
        for ps in ps_map.values()
        if ps.get("proceed_to_step8", True)
    )
    _n_blocked = sum(
        1
        for nid, ps_map in all_prescreen.items()
        for ps in ps_map.values()
        if not ps.get("proceed_to_step8", True)
    )
    print(
        f"\n→ Phase 4b [prescreen, Sonnet]:        {_4b_input} in  →  {_n_proceed} out"
    )
    print(f"\n  {'=' * 50}")
    print("  PRE-OPUS SCREEN RESULTS")
    print(f"  {'=' * 50}")
    print(f"  Entered prescreen           : {_n_proceed + _n_blocked}")
    print(f"  Passed (→ Opus)             : {_n_proceed}")
    print(f"  Blocked (Tech/Holistic)     : {_n_blocked}")
    print(f"  Skipped — STRONG complete   : {_4b_skipped_strong_complete}")
    print(f"  Skipped — publications      : {_4b_skipped_pub}")
    print(f"  Skipped — not viable        : {_4b_skipped_not_viable}")
    print(f"  {'=' * 50}\n")

    if no_opus:
        print("  --no-opus: stopping before Phase 5 (Opus modifications)")
        print("  Write outputs and archive with prescreen-only results.\n")
        # Mark all eligible patents as AWAITING_INTEGRATION (prescreen passed) or blocked
        _bundles_early: list[dict] = []
        for need in needs:
            nid = need["need_id"]
            ps_map = all_prescreen.get(nid, {})
            s5_map = all_s5.get(nid, {})
            s6_map = all_s6.get(nid, {})
            s7_map = all_s7.get(nid, {})
            step8_statuses: dict[str, str] = {}
            near_misses: list[dict] = []
            for pid in s7_map:
                s5 = s5_map.get(pid, {})
                ps = ps_map.get(pid)
                if s5.get("source_type") == "PUBLICATION":
                    step8_statuses[pid] = "SKIPPED"
                    continue
                if s5.get("modification_viability") == "NOT_VIABLE" and ps is None:
                    # Blocked before prescreen by step5 viability
                    step8_statuses[pid] = "SKIPPED_NOT_VIABLE"
                    continue
                if ps is None:
                    # Not eligible (_should_run returned False)
                    step8_statuses[pid] = "NOT_ELIGIBLE"
                    continue
                if ps.get("proceed_to_step8", True):
                    step8_statuses[pid] = "AWAITING_INTEGRATION"
                else:
                    reason = ps.get("block_reason", "")
                    proceed_to_mods = ps.get("proceed_to_modifications", True)
                    status = (
                        "TECHNICAL_NO_PROCEED"
                        if not proceed_to_mods
                        else "HOLISTIC_BLOCKED"
                    )
                    step8_statuses[pid] = status
                    near_misses.append(
                        {
                            "patent_id": pid,
                            "need_id": nid,
                            "near_miss_type": status,
                            "elimination_source": "sonnet_prescreen",
                            "tier2_verdict": s5.get("verdict"),
                            "n_covered": s5.get("n_covered", 0),
                            "n_requirements": s5.get("n_requirements", 0),
                            "uncovered_requirements": s5.get(
                                "uncovered_requirements", []
                            ),
                            "block_reason": reason,
                            "proceed_reasoning": ps.get("proceed_reasoning"),
                            "holistic_blocking_confidence": ps.get(
                                "holistic_blocking_confidence"
                            ),
                            "synthesis_verdict": s7_map.get(pid, {}).get(
                                "technical_match"
                            ),
                        }
                    )

            _bundles_early.append(
                {
                    "need_id": nid,
                    "need_title": need.get("title", ""),
                    "candidates": [],
                    "tier1_survivors": all_survivors.get(nid, []),
                    "step5_results": s5_map,
                    "step6_results": s6_map,
                    "step7_results": s7_map,
                    "step8_results": {},
                    "step8b_results": {},
                    "step8_multi_source": None,
                    "step8_statuses": step8_statuses,
                    "step8_multi_source_status": "AWAITING_INTEGRATION",
                    "step8_prescreen": ps_map,
                    "near_misses": near_misses,
                    "errors": [],
                }
            )

        return _bundles_early

    # Phase 5+6a, modifications (Opus) and the multi-source gate (Sonnet) in parallel.
    # Declared here because cache hits are filled in while the requests are built.
    all_s8: dict[str, dict[str, dict | None]] = {need["need_id"]: {} for need in needs}
    all_ms: dict[str, dict | None] = {need["need_id"]: None for need in needs}

    if no_modifications:
        print("\nPhase 5+6a: Skipped (--no-modifications)")
        phase5_results: dict[str, dict] = {}
        phase6a_results: dict[str, dict] = {}
        phase5_meta: dict[str, dict] = {}
        phase6a_meta: dict[str, dict] = {}
        all_s8b: dict[str, dict[str, str | None]] = {
            need["need_id"]: {} for need in needs
        }
    else:
        print("\nPhase 5+6a: Building Modification and Multi-Source Gate requests...")
        phase5_requests: list[dict] = []
        phase5_meta = {}
        phase6a_requests: list[dict] = []
        phase6a_meta: dict[str, dict] = {}

        for need in needs:
            nid = need["need_id"]

            # Phase 5, Modifications
            for pid, s7 in all_s7.get(nid, {}).items():
                s5 = all_s5.get(nid, {}).get(pid, {})
                s6 = all_s6.get(nid, {}).get(pid, {})
                ps = all_prescreen.get(nid, {}).get(pid)

                # Helper: non-blocking holistic concern (significant but not blocking)
                def _has_nonblocking_concerns(_ps):
                    return (
                        _ps is not None
                        and not _ps.get("holistic_blocking")
                        and (
                            _ps.get("market_competition_blocking")
                            or _ps.get("policy_misalignment_blocking")
                        )
                    )

                # Sonnet prescreen gate
                mod_viability = s5.get("modification_viability", "UNCERTAIN")
                if mod_viability == "NOT_VIABLE":
                    continue

                # Determine if this is a complete match with non-blocking concerns that
                # must be force-routed through Opus modifications.
                _is_complete_match = (
                    s7.get("technical_match") == "STRONG"
                    and s6.get("hard_violation_count", 0) == 0
                    and not s5.get("uncovered_requirements")
                    and s5.get("source_type") != "PUBLICATION"
                )
                _force_run = _is_complete_match and _has_nonblocking_concerns(ps)

                # Check step8 cache before building a batch request
                _cached_s8 = cache.get_step8(pid, nid)
                if _cached_s8 is not None:
                    _s8_status = _cached_s8.get("step8_status", "")
                    if _s8_status in ("COMPLETED", "NOT_ELIGIBLE", "COMPLETE_MATCH"):
                        _s8_json = _cached_s8.get("step8_result_json")
                        all_s8.setdefault(nid, {})[pid] = (
                            json.loads(_s8_json) if _s8_json else None
                        )
                        continue  # skip batch request

                req = step8_modification.build_batch_request(
                    need,
                    s5,
                    s6,
                    s7,
                    ctx["patent_map"],
                    prescreen=ps,
                    force_run=_force_run,
                )
                if req is not None:
                    cid = req["custom_id"]
                    phase5_meta[cid] = {
                        "need": need,
                        "s5": s5,
                        "s6": s6,
                        "s7": s7,
                        "prescreen": ps,
                    }
                    phase5_requests.append(req)

            # Phase 6a, Multi-Source Gate
            # Build sources list for multi-source check
            sources_for_gate: list[dict] = []
            for pid, s7 in all_s7.get(nid, {}).items():
                if s7.get("technical_match") not in ("PARTIAL", "STRONG"):
                    continue
                s5 = all_s5.get(nid, {}).get(pid, {})
                s6 = all_s6.get(nid, {}).get(pid, {})
                info = ctx["patent_map"].get(pid, {})
                sources_for_gate.append(
                    {
                        "pid": pid,
                        "source_type": info.get("source_type", "PATENT"),
                        "s5": s5,
                        "s6": s6,
                        "s7": s7,
                        "patent_map_entry": info,
                    }
                )

            if len(sources_for_gate) >= 2:
                # Check multi-source cache before building gate request
                _cached_ms = cache.get_step8_multi(nid)
                if _cached_ms is not None and _cached_ms.get("status") == "COMPLETED":
                    _ms_json = _cached_ms.get("result_json")
                    all_ms[nid] = json.loads(_ms_json) if _ms_json else None
                    # No gate or combo request needed
                else:
                    req = step8_multi_source.build_gate_request(need, sources_for_gate)
                    if req is not None:
                        cid = req["custom_id"]
                        phase6a_meta[cid] = {"need": need, "sources": sources_for_gate}
                        phase6a_requests.append(req)

        print(
            f"  {len(phase5_requests)} Modification requests, "
            f"{len(phase6a_requests)} Multi-Source Gate requests"
        )

        parallel_56a = phase_mgr.run_parallel_phases(
            [("phase5", phase5_requests), ("phase6a", phase6a_requests)],
            models={"phase5": config.MODEL_MODIFICATION, "phase6a": config.MODEL_TIER2},
        )
        phase5_results = parallel_56a.get("phase5", {})
        phase6a_results = parallel_56a.get("phase6a", {})

    # Phase 6b, Multi-Source Combo (Opus)
    print("\nPhase 6b: Building Multi-Source Combo requests...")
    phase6b_requests: list[dict] = []
    phase6b_meta: dict[str, dict] = {}

    if not no_modifications:
        for cid6a, raw_gate in phase6a_results.items():
            meta = phase6a_meta.get(cid6a)
            if meta is None:
                continue
            gate = step8_multi_source.parse_gate_result(raw_gate)
            need = meta["need"]
            sources = meta["sources"]
            req = step8_multi_source.build_combo_request(need, gate, sources)
            if req is not None:
                cid = req["custom_id"]
                phase6b_meta[cid] = {"need": need, "gate": gate, "sources": sources}
                phase6b_requests.append(req)

    print(f"  {len(phase6b_requests)} Multi-Source Combo requests")
    phase6b_results = phase_mgr.run_phase(
        "phase6b", phase6b_requests, model=config.MODEL_MODIFICATION
    )

    print("\nAssembling NeedBundle dicts...")
    bundles: list[dict] = []

    # Parse phase5 results (all_s8 pre-declared above; cache hits already populated)
    if not no_modifications:
        for cid, raw in phase5_results.items():
            meta = phase5_meta.get(cid)
            if meta is None:
                continue
            nid = meta["need"]["need_id"]
            pid = meta["s5"]["patent_id"]
            s8 = step8_modification.parse_batch_result(pid, nid, raw)
            # Attach prescreen so Phase 6c expert review prompt sees holistic concerns
            if s8 is not None and meta.get("prescreen"):
                s8["_phase4b_screen"] = meta["prescreen"]
            all_s8[nid][pid] = s8
            # Write to step8 cache (step8b not run in batch mode, stored as None)
            _s8_status = "COMPLETED" if s8 is not None else "NOT_ELIGIBLE"
            cache.write_step8(pid, nid, s8, None, _s8_status)

    # Parse phase6a+6b results into multi-source results (all_ms pre-declared above)
    if not no_modifications:
        for cid6b, raw_combo in phase6b_results.items():
            meta = phase6b_meta.get(cid6b)
            if meta is None:
                continue
            nid = meta["need"]["need_id"]
            gate = meta["gate"]
            combo = step8_multi_source.parse_combo_result(raw_combo)
            combo["gate"] = gate
            combo["prescreen_skipped"] = False
            all_ms[nid] = combo
            cache.write_step8_multi(nid, combo, "COMPLETED")

        # Needs where gate ran but combo was skipped (SKIP recommendation)
        for cid6a, raw_gate in phase6a_results.items():
            meta = phase6a_meta.get(cid6a)
            if meta is None:
                continue
            nid = meta["need"]["need_id"]
            if all_ms.get(nid) is not None:
                continue  # already have combo result
            gate = step8_multi_source.parse_gate_result(raw_gate)
            rec = gate.get("step4", {}).get("recommendation", "SKIP")
            if rec == "SKIP":
                all_ms[nid] = {
                    "evaluation_mode": "MULTI_SOURCE",
                    "gate": gate,
                    "prescreen_skipped": True,
                    "sources_evaluated": gate.get("sources_evaluated", []),
                    "combination_analysis": None,
                    "combination_modification_pathway": None,
                    "unaddressed_gaps": [],
                    "recommended_approach": "",
                    "expert_review_evaluation": {
                        "warrants_expert_review": False,
                        "verdict": gate.get("step4", {}).get(
                            "skip_reason", "Gate returned SKIP."
                        ),
                        "blocking_reasons": [],
                        "confidence": gate.get("step4", {}).get("confidence", "HIGH"),
                        "recommendation": "",
                    },
                    "disclaimer": "Combination gate returned SKIP.",
                }

        _s8_with_pathway = sum(
            1 for nid in all_s8 for s8 in all_s8[nid].values() if s8 is not None
        )
        _s8_not_eligible = sum(
            1 for nid in all_s8 for s8 in all_s8[nid].values() if s8 is None
        )
        _ms_gate_in = len(phase6a_results)
        _ms_combo_in = len(phase6b_results)
        _ms_completed = sum(1 for v in all_ms.values() if v is not None)
        print(
            f"\n→ Phase 5  [modifications, Opus]:     {_n_proceed} in  →  {_s8_with_pathway} out"
            f"  ({_s8_not_eligible} not eligible)"
        )
        print(
            f"→ Phase 6a [multi-source gate, Sonnet]:{_ms_gate_in} needs in  →  {_ms_combo_in} needs out"
        )
        print(
            f"→ Phase 6b [multi-source combo, Opus]: {_ms_combo_in} needs in  →  {_ms_completed} results"
        )

        # Complete matches skipped Phases 4b and 5, so each gets a synthetic s8 for Phase 6c.
        def _has_nonblocking_concerns_cm(_ps):
            """True when prescreen has significant-but-not-blocking holistic concerns."""
            return (
                _ps is not None
                and not _ps.get("holistic_blocking")
                and (
                    _ps.get("market_competition_blocking")
                    or _ps.get("policy_misalignment_blocking")
                )
            )

        _n_complete_match_injected = 0
        for _cm_need in needs:
            _cm_nid = _cm_need["need_id"]
            for _cm_pid, _cm_s7 in all_s7.get(_cm_nid, {}).items():
                if _cm_s7.get("technical_match") != "STRONG":
                    continue
                if _cm_pid in all_s8.get(_cm_nid, {}):
                    continue  # already has a Phase 5 result
                _cm_s5 = all_s5.get(_cm_nid, {}).get(_cm_pid, {})
                _cm_s6 = all_s6.get(_cm_nid, {}).get(_cm_pid, {})
                if _cm_s5.get("source_type") == "PUBLICATION":
                    continue
                if _cm_s6.get("hard_violation_count", 0) > 0:
                    continue
                if _cm_s5.get("uncovered_requirements"):
                    continue
                _cm_prescreen = all_prescreen.get(_cm_nid, {}).get(_cm_pid)
                # non-blocking concerns were already sent through Phase 5 for Opus to address
                if _has_nonblocking_concerns_cm(_cm_prescreen):
                    print(
                        f"  [{_cm_nid}/{_cm_pid}] Complete match w/ non-blocking concerns "
                        f"— handled by Phase 5 Opus (not synthetic s8)"
                    )
                    continue
                # a clean complete match gets a synthetic s8 with the holistic screen
                _cm_s8 = step8b_expert_review.build_complete_match_s8(
                    _cm_need, _cm_s5, _cm_s6, _cm_s7, _cm_pid, _cm_prescreen
                )
                all_s8.setdefault(_cm_nid, {})[_cm_pid] = _cm_s8
                # Persist so future runs load from cache (status COMPLETE_MATCH)
                cache.write_step8(_cm_pid, _cm_nid, _cm_s8, None, "COMPLETE_MATCH")
                _n_complete_match_injected += 1
                print(
                    f"  [{_cm_nid}/{_cm_pid}] Complete match — injected synthetic s8 for expert review"
                )
        if _n_complete_match_injected:
            print(
                f"  {_n_complete_match_injected} complete match(es) queued for Phase 6c\n"
            )

        # Phase 6c, Expert Review (Opus): individual patents + multi-source
        print("\nPhase 6c: Building Expert Review requests...")
        phase6c_requests: list[dict] = []
        phase6c_meta: dict[str, dict] = {}
        # {nid: {pid: markdown}}  for individual; {nid: {"_multi": markdown}} for MS
        all_s8b: dict[str, dict[str, str | None]] = {
            need["need_id"]: {} for need in needs
        }

        for need in needs:
            nid = need["need_id"]

            for pid, s8 in all_s8.get(nid, {}).items():
                if s8 is None:
                    continue
                _cached_s8_row = cache.get_step8(pid, nid)
                if _cached_s8_row and _cached_s8_row.get("step8b_result_json"):
                    all_s8b[nid][pid] = _cached_s8_row["step8b_result_json"]
                    continue
                req = step8b_expert_review.build_expert_review_batch_request(
                    need, ctx["patent_map"], s8
                )
                if req is not None:
                    cid = req["custom_id"]
                    phase6c_meta[cid] = {
                        "need": need,
                        "pid": pid,
                        "source": "individual",
                    }
                    phase6c_requests.append(req)

            ms = all_ms.get(nid)
            if ms is not None:
                _cached_ms_doc = cache.get_step8b_multi(nid)
                if _cached_ms_doc:
                    all_s8b[nid]["_multi"] = _cached_ms_doc
                else:
                    req = step8b_expert_review.build_multi_source_expert_review_batch_request(
                        need, ctx["patent_map"], ms
                    )
                    if req is not None:
                        cid = req["custom_id"]
                        phase6c_meta[cid] = {
                            "need": need,
                            "pid": "_multi",
                            "source": "multi",
                        }
                        phase6c_requests.append(req)

        _6c_cached = sum(len(v) for v in all_s8b.values())
        print(
            f"  {len(phase6c_requests)} expert review requests  ({_6c_cached} cached)"
        )
        phase6c_results = phase_mgr.run_phase(
            "phase6c", phase6c_requests, model=config.MODEL_MODIFICATION
        )

        _6c_written = 0
        for cid, raw in phase6c_results.items():
            meta = phase6c_meta.get(cid)
            if meta is None:
                continue
            nid = meta["need"]["need_id"]
            pid = meta["pid"]
            src = meta["source"]
            markdown = step8b_expert_review.parse_expert_review_batch_result(raw)
            if markdown:
                all_s8b[nid][pid] = markdown
                if src == "individual":
                    s8 = all_s8.get(nid, {}).get(pid)
                    cache.write_step8(pid, nid, s8, markdown, "COMPLETED")
                    step8b_expert_review.save_expert_review(nid, pid, markdown)
                else:
                    cache.write_step8b_multi(nid, markdown)
                    step8b_expert_review.save_expert_review(
                        nid, "multi_source", markdown
                    )
                _6c_written += 1

        _6c_total = sum(1 for v in all_s8b.values() for d in v.values() if d)
        print(
            f"\n→ Phase 6c [expert review, Opus]:    "
            f"{len(phase6c_requests) + _6c_cached} in  →  {_6c_total} out"
            f"  ({_6c_written} new  {_6c_cached} cached)\n"
        )

    for need in needs:
        nid = need["need_id"]
        candidates = all_candidates.get(nid, [])
        survivors = all_survivors.get(nid, [])
        s5_map = all_s5.get(nid, {})
        s6_map = all_s6.get(nid, {})
        s7_map = all_s7.get(nid, {})
        s8_map = all_s8.get(nid, {})

        step8_statuses: dict[str, str] = {}
        for pid in s7_map:
            s5 = s5_map.get(pid, {})
            s7 = s7_map.get(pid, {})
            s6 = s6_map.get(pid, {})
            if no_modifications:
                step8_statuses[pid] = "SKIPPED"
            elif s5.get("modification_viability") == "NOT_VIABLE":
                step8_statuses[pid] = "SKIPPED_NOT_VIABLE"
            elif pid in s8_map:
                s8 = s8_map[pid]
                if s8 is not None and s8.get("_complete_match"):
                    step8_statuses[pid] = "COMPLETE_MATCH"
                elif s8 is not None:
                    step8_statuses[pid] = "COMPLETED"
                else:
                    step8_statuses[pid] = "NOT_ELIGIBLE"
            elif not step8_modification._should_run(s7, s6):
                step8_statuses[pid] = "NOT_ELIGIBLE"
            else:
                step8_statuses[pid] = "COMPLETED"

        ms_status = (
            "SKIPPED"
            if no_modifications
            else ("COMPLETED" if all_ms.get(nid) is not None else "SKIPPED")
        )

        near_misses: list[dict] = []
        for pid, s5 in s5_map.items():
            if s5.get("modification_viability") == "NOT_VIABLE":
                s7 = s7_map.get(pid, {})
                near_misses.append(
                    {
                        "patent_id": pid,
                        "need_id": nid,
                        "tier2_verdict": s5.get("verdict"),
                        "n_covered": s5.get("n_covered", 0),
                        "n_requirements": s5.get("n_requirements", 0),
                        "uncovered_requirements": s5.get("uncovered_requirements", []),
                        "modification_viability": "NOT_VIABLE",
                        "synthesis_verdict": s7.get("technical_match"),
                    }
                )

        bundle = {
            "need_id": nid,
            "need_title": need.get("title", ""),
            "candidates": candidates,
            "tier1_survivors": survivors,
            "step5_results": s5_map,
            "step6_results": s6_map,
            "step7_results": s7_map,
            "step8_results": s8_map,
            "step8b_results": {pid: all_s8b.get(nid, {}).get(pid) for pid in s8_map},
            "step8_multi_source": all_ms.get(nid),
            "step8_statuses": step8_statuses,
            "step8_multi_source_status": ms_status,
            "near_misses": near_misses,
            "errors": [],
        }
        bundles.append(bundle)

        n_strong = sum(
            1 for s7 in s7_map.values() if s7.get("technical_match") == "STRONG"
        )
        n_partial = sum(
            1 for s7 in s7_map.values() if s7.get("technical_match") == "PARTIAL"
        )
        print(
            f"  [{nid}] {len(survivors)} survivors | {n_strong} STRONG | {n_partial} PARTIAL"
        )

    cost = phase_mgr.cost_summary()
    print(
        f"\nBatch pipeline complete. Token-based batch cost: ${cost['total_cost_usd']:.4f} "
        f"(0.5x discount applied, {cost['total_calls']} results)"
    )

    cost_tracker.generate_cost_report(run_id)

    return bundles
