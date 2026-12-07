"""Sends every model call in the pipeline, with dry-run mocks, retries with backoff,
token counting and logging to step9_logger.

Step files import call() from here and never import anthropic directly.
"""

import json
import re
import time
from typing import Any

import config
import step9_logger

# Token tracking (module-level accumulator, reset per run)

_token_log: list[dict] = []


def reset_token_log() -> None:
    global _token_log
    _token_log = []


def get_token_log() -> list[dict]:
    return list(_token_log)


def compute_cost_summary() -> dict:
    """Return cost breakdown by step and model. Prices per million tokens."""
    # Live prices per million tokens. Opus was missing before 2026-07-28, so cost
    # reports for earlier Opus runs used Sonnet rates and understate the cost.
    PRICING = {
        "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
        "claude-haiku-4-5": {"input": 0.80, "output": 4.00},
        "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
        "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
        "claude-opus-4-6": {"input": 15.00, "output": 75.00},
        "claude-opus-4-5": {"input": 15.00, "output": 75.00},
    }
    by_step: dict[str, dict] = {}
    total_in = total_out = 0
    total_cost = 0.0

    for entry in _token_log:
        step = entry["step"]
        model = entry["model"]
        i_tok = entry["input_tokens"]
        o_tok = entry["output_tokens"]
        p = PRICING.get(model, {"input": 3.00, "output": 15.00})
        cost = (i_tok * p["input"] + o_tok * p["output"]) / 1_000_000

        if step not in by_step:
            by_step[step] = {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "model": model,
            }
        by_step[step]["calls"] += 1
        by_step[step]["input_tokens"] += i_tok
        by_step[step]["output_tokens"] += o_tok
        by_step[step]["cost_usd"] += cost
        total_in += i_tok
        total_out += o_tok
        total_cost += cost

    return {
        "by_step": {
            k: {**v, "cost_usd": round(v["cost_usd"], 4)} for k, v in by_step.items()
        },
        "total_calls": len(_token_log),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cost_usd": round(total_cost, 4),
    }


# Public API


def call(
    *,
    step: str,
    need_id: str,
    patent_id: str | None,
    pipeline_tier: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float = 0.1,
) -> dict[str, Any]:
    """
    Call Claude and return a parsed dict.

    In DRY_RUN mode: returns a realistic mock without hitting the API.
    Always logs to step9_logger regardless of mode.
    Raises RuntimeError after exhausting retries.
    """
    if config.DRY_RUN:
        return _dry_run_call(
            step=step,
            need_id=need_id,
            patent_id=patent_id,
            pipeline_tier=pipeline_tier,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

    return _live_call(
        step=step,
        need_id=need_id,
        patent_id=patent_id,
        pipeline_tier=pipeline_tier,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )


# Live call


def _live_call(
    *,
    step: str,
    need_id: str,
    patent_id: str | None,
    pipeline_tier: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    import anthropic

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    last_error = None
    for attempt in range(config.LLM_MAX_RETRIES):
        try:
            t0 = time.monotonic()
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            latency_ms = int((time.monotonic() - t0) * 1000)
            if not response.content:
                raise ValueError(
                    f"API returned empty content list "
                    f"(stop_reason={response.stop_reason!r}) "
                    f"for step={step} need={need_id} patent={patent_id}"
                )
            response_text = response.content[0].text
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens

            parsed = _parse_json_response(response_text)
            citations = _extract_citations(parsed)

            # Accumulate token usage for cost reporting
            _token_log.append(
                {
                    "step": step,
                    "need_id": need_id,
                    "patent_id": patent_id,
                    "model": model,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "latency_ms": latency_ms,
                }
            )

            try:
                step9_logger.get_logger().log_call(
                    step=step,
                    need_id=need_id,
                    patent_id=patent_id,
                    pipeline_tier=pipeline_tier,
                    model=model,
                    prompt=user_prompt,
                    response_text=response_text,
                    verdict=parsed.get("verdict"),
                    citations_used=citations,
                    flags=[],
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    dry_run=False,
                )
            except RuntimeError:
                pass  # Logger not initialised, standalone step test

            return parsed

        except anthropic.RateLimitError as e:
            # quota or rate limit hit; back off longer, then retry
            last_error = e
            wait = config.LLM_RETRY_BASE_SEC ** (attempt + 2)  # 8s, 32s, 128s
            print(
                f"  [llm_client] RateLimitError (attempt {attempt + 1}/{config.LLM_MAX_RETRIES}). "
                f"Waiting {wait:.0f}s before retry..."
            )
            time.sleep(wait)

        except anthropic.BadRequestError as e:
            # context window exceeded; retrying won't help, so fail now
            err_msg = str(e)
            if (
                "context" in err_msg.lower()
                or "too long" in err_msg.lower()
                or "maximum" in err_msg.lower()
            ):
                print(
                    f"  [llm_client] Context window exceeded for {step} need={need_id} patent={patent_id}. "
                    f"Failing without retry."
                )
                raise RuntimeError(
                    f"Context window exceeded. Step={step} need={need_id} patent={patent_id}. "
                    f"Error: {e}"
                ) from e
            # any other bad request is retried normally
            last_error = e
            if attempt < config.LLM_MAX_RETRIES - 1:
                sleep_sec = config.LLM_RETRY_BASE_SEC ** (attempt + 1)
                print(
                    f"  [llm_client] BadRequestError (attempt {attempt + 1}): {e}. Retrying in {sleep_sec:.0f}s..."
                )
                time.sleep(sleep_sec)

        except Exception as e:  # noqa: BLE001
            last_error = e
            if attempt < config.LLM_MAX_RETRIES - 1:
                sleep_sec = config.LLM_RETRY_BASE_SEC ** (attempt + 1)
                print(
                    f"  [llm_client] attempt {attempt + 1} failed: {e}. Retrying in {sleep_sec:.0f}s..."
                )
                time.sleep(sleep_sec)

    raise RuntimeError(
        f"LLM call failed after {config.LLM_MAX_RETRIES} attempts. "
        f"Step={step} need={need_id} patent={patent_id}. Last error: {last_error}"
    )


# DRY_RUN mock


def _dry_run_call(
    *,
    step: str,
    need_id: str,
    patent_id: str | None,
    pipeline_tier: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    mock = _make_mock_response(step=step, patent_id=patent_id, user_prompt=user_prompt)
    mock_text = json.dumps(mock)

    try:
        step9_logger.get_logger().log_call(
            step=step,
            need_id=need_id,
            patent_id=patent_id,
            pipeline_tier=pipeline_tier,
            model=model,
            prompt=user_prompt,
            response_text=mock_text,
            verdict=mock.get("verdict"),
            citations_used=mock.get("_mock_citations", []),
            flags=["dry_run"],
            latency_ms=0,
            input_tokens=0,
            output_tokens=0,
            dry_run=True,
        )
    except RuntimeError:
        pass

    # Remove internal mock metadata before returning
    mock.pop("_mock_citations", None)
    return mock


def _make_mock_response(
    *, step: str, patent_id: str | None, user_prompt: str
) -> dict[str, Any]:
    """Return a realistic step-appropriate mock dict."""

    if step == "step4_tier1_screen":
        # Extract patent IDs mentioned in the prompt and return YES for first 12
        import re as _re

        pids = _re.findall(r"\[(\w+)\]", user_prompt)
        pids = list(dict.fromkeys(pids))  # deduplicate, preserve order
        mock_verdicts = []
        for i, pid in enumerate(pids[:50]):
            # Return YES for roughly top 12, NO for the rest
            verdict = "YES" if i < 12 else "NO"
            mock_verdicts.append(
                {
                    "patent_id": pid,
                    "verdict": verdict,
                    "supporting_quote": (
                        f"MOCK: The invention provides a portable device for medical diagnostics in resource-limited settings. [patent {pid}]"
                        if verdict == "YES"
                        else None
                    ),
                    "confidence": "MEDIUM" if verdict == "YES" else "LOW",
                }
            )
        return {
            "verdicts": mock_verdicts,
            "_mock_citations": [
                f"The invention provides a portable device for medical diagnostics in resource-limited settings. [patent {p['patent_id']}]"
                for p in mock_verdicts
                if p["verdict"] == "YES"
            ],
        }

    if step == "step5_claims_analysis":
        pid_label = patent_id or "UNKNOWN"
        return {
            "verdict": "PARTIAL_MATCH",
            "requirement_coverage": [
                {
                    "requirement": "MOCK requirement text",
                    "covered": True,
                    "claim_reference": f"Claim 1 [{pid_label}]: The device comprises a sensor array configured to detect physiological parameters.",
                    "claim_number": 1,
                },
                {
                    "requirement": "MOCK second requirement",
                    "covered": False,
                    "claim_reference": None,
                    "claim_number": None,
                },
            ],
            "uncovered_requirements": ["MOCK second requirement"],
            "_mock_citations": [
                f"Claim 1 [{pid_label}]: The device comprises a sensor array configured to detect physiological parameters."
            ],
        }

    if step == "step6_credibility":
        return {
            "credibility_tier": "MEDIUM",
            "scores": {
                "claim_specificity": 3,
                "performance_specifications": 2,
                "experimental_validation": 2,
                "manufacturing_detail": 3,
            },
            "supporting_evidence": {
                "claim_specificity": "MOCK: Claim 1 recites specific dimensional tolerances for the sensor array.",
                "performance_specifications": "not found in text",
                "experimental_validation": "not found in text",
                "manufacturing_detail": "MOCK: The housing is formed from injection-molded polycarbonate.",
            },
            "_mock_citations": [
                "Claim 1 recites specific dimensional tolerances for the sensor array.",
                "The housing is formed from injection-molded polycarbonate.",
            ],
        }

    if step == "step7_constraint_filter":
        return {
            "constraint_verdicts": {
                "MOCK constraint: must not require refrigeration": "NO_VIOLATION",
            },
            "hard_violation_count": 0,
            "overall": "CLEAR",
            "_mock_citations": [],
        }

    if step == "step8_modification":
        return {
            "patent_id": patent_id or "UNKNOWN",
            "need_id": "MOCK_NEED",
            "overall_viability": "PARTIALLY_VIABLE",
            "viability_summary": (
                "MOCK: The patent technology can be adapted to address the core detection "
                "requirement through reagent stabilization and packaging modifications, "
                "but the operating-temperature constraint requires substantial reformulation "
                "that goes beyond the claims as written."
            ),
            "core_technology_modifications": [
                {
                    "barrier": "MOCK: Operating Conditions — field use 0-45 deg C without cold chain",
                    "modification_type": "reagent formulation, thermal management",
                    "modification_scope": "SUBSTANTIAL",
                    "scope_justification": (
                        "MOCK: Reformulating the growth medium for thermostability modifies "
                        "the claimed reagent composition but preserves the core chromogenic "
                        "detection mechanism."
                    ),
                    "starting_component": (
                        "MOCK Claim 1: 'a broth containing an ingredient that will encourage "
                        "growth and repair of injured coliforms, buffers to maintain a pH in "
                        "the range of 6.5-8'"
                    ),
                    "technical_description": (
                        "MOCK: Incorporate lyophilized (freeze-dried) forms of the chromogenic "
                        "substrates and selective agents described in Claim 1, packaged in "
                        "foil-sealed single-use sachets with desiccant. Reconstitution with "
                        "sample water eliminates cold-chain requirement for consumables."
                    ),
                    "analogous_technology": (
                        "MOCK: Lyophilized Colilert (IDEXX) and Compartment Bag Test reagents "
                        "demonstrate that chromogenic E. coli media can be stabilized for "
                        "ambient storage."
                    ),
                    "feasibility": "MEDIUM",
                    "feasibility_justification": (
                        "MOCK: Lyophilization of similar chromogenic media is established "
                        "practice (IDEXX Colilert-18, 2003). Requires validation that "
                        "this specific formulation retains activity after lyophilization."
                    ),
                    "feasibility_assumptions": (
                        "MOCK: Assumes chromogenic substrates and selective agents are "
                        "lyophilization-compatible; assumes reconstituted performance "
                        "equivalent to fresh preparation."
                    ),
                    "remaining_gaps": (
                        "MOCK: Incubation at elevated ambient temperatures (>37 deg C) "
                        "may accelerate competing flora growth; thermotolerant selectivity "
                        "not addressed by this modification alone."
                    ),
                }
            ],
            "adaptations": [
                {
                    "adaptation_type": "packaging and storage, labeling and instructions",
                    "description": (
                        "MOCK: Package reagents in foil-sealed, UV-protected sachets with "
                        "integrated color reference card for result interpretation. Include "
                        "pictogram-based instructions requiring no literacy."
                    ),
                    "addresses": "User Training — maximum half day, non-technical user",
                }
            ],
            "completeness_check": [
                {
                    "requirement": "Key Function",
                    "requirement_text": "MOCK: Detection of fecal contamination equivalent to E. coli",
                    "status": "MET",
                    "how_addressed": "MOCK: Core chromogenic detection mechanism directly addresses this.",
                },
                {
                    "requirement": "Operating Conditions",
                    "requirement_text": "MOCK: 0-45 deg C field use, no cold chain",
                    "status": "PARTIALLY_MET",
                    "how_addressed": (
                        "MOCK: Lyophilization addresses cold chain for consumables; "
                        "incubation temperature performance at >37 deg C not validated."
                    ),
                },
            ],
            "unaddressed_gaps": [],
            "expert_review_questions": [
                "MOCK: Can the chromogenic substrates in Claim 1 be lyophilized without loss of activity?",
                "MOCK: What is the specificity of the selective agents at incubation temperatures above 40 deg C?",
            ],
            "disclaimer": (
                "FOR EXPERT EVALUATION ONLY. NOT A VALIDATED IMPLEMENTATION PATHWAY. "
                "Generated by AI pipeline for ISEF scientific research purposes. "
                "This output has not been reviewed by domain experts, legal counsel, "
                "or regulatory specialists. All feasibility assessments are preliminary "
                "and speculative. Independent expert review is required before any "
                "implementation decisions."
            ),
            "expert_review_evaluation": {
                "warrants_expert_review": True,
                "verdict": "MOCK: Patent technology is adaptable with MEDIUM feasibility modifications.",
                "blocking_reasons": [],
                "confidence": "MEDIUM",
                "recommendation": "MOCK: Expert should evaluate lyophilization stability of the specific chromogenic substrates.",
            },
            "_mock_citations": [
                "MOCK Claim 1: a broth containing an ingredient that will encourage growth and repair of injured coliforms",
            ],
        }

    # Fallback for unknown steps
    return {"verdict": "MOCK", "step": step, "_mock_citations": []}


def _parse_json_response(text: str) -> dict[str, Any]:
    """Extract the first JSON object or array from LLM response text."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    match = re.search(r"\{[\s\S]+\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    # Return raw text in a wrapper so callers always get a dict
    return {"raw_response": text, "_parse_error": True}


def _extract_citations(parsed: dict[str, Any]) -> list[str]:
    """Pull all string values that look like patent-text citations from parsed output."""
    citations = []
    _walk(parsed, citations)
    return citations


def _walk(obj: Any, acc: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if (
                k
                in (
                    "supporting_quote",
                    "claim_reference",
                    "evidence_quote",
                    "supporting_evidence",
                    "precedent",
                )
                and isinstance(v, str)
                and v
            ):
                acc.append(v)
            else:
                _walk(v, acc)
    elif isinstance(obj, list):
        for item in obj:
            _walk(item, acc)
