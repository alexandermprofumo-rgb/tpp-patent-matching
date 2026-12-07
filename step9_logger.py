"""Logs every model call and failure to a JSONL file during the run and writes the final
pipeline_log.json at the end.

Any model statement without a patent-text citation is flagged as unsupported.
"""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PipelineLogger:
    """Thread-safe append-only logger. Writes JSONL during run, JSON on flush."""

    def __init__(self, jsonl_path: Path) -> None:
        self._path = jsonl_path
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Start fresh each pipeline run
        self._path.write_text("")

    # Public API

    def log_call(
        self,
        *,
        step: str,
        need_id: str,
        patent_id: str | None,
        pipeline_tier: str,
        model: str,
        prompt: str,
        response_text: str,
        verdict: str | None,
        citations_used: list[str],
        flags: list[str],
        latency_ms: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        dry_run: bool = False,
    ) -> None:
        # Flag any assertion that has no supporting citation from patent text
        all_flags = list(flags)
        if verdict and verdict not in ("DRY_RUN",) and not citations_used:
            all_flags.append("unsupported_assertion")

        entry = {
            "timestamp": _now(),
            "step": step,
            "need_id": need_id,
            "patent_id": patent_id,
            "pipeline_tier": pipeline_tier,
            "model": model,
            "prompt": prompt,
            "response": response_text,
            "verdict": verdict,
            "citations_used": citations_used,
            "flags": all_flags,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "dry_run": dry_run,
        }
        self._write(entry)

    def log_failure(
        self,
        *,
        step: str,
        need_id: str,
        patent_id: str | None,
        error_type: str,
        error_message: str,
        context: dict[str, Any] | None = None,
    ) -> None:
        entry = {
            "timestamp": _now(),
            "step": step,
            "need_id": need_id,
            "patent_id": patent_id,
            "pipeline_tier": "failure",
            "error_type": error_type,
            "error_message": error_message,
            "context": context or {},
        }
        self._write(entry)

    def flush_to_json(self, json_path: Path) -> None:
        """Convert accumulated JSONL to a pretty-printed JSON array."""
        entries = []
        with self._lock:
            raw = self._path.read_text()
        for line in raw.splitlines():
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        json_path.write_text(json.dumps(entries, indent=2))
        print(f"  Logger: flushed {len(entries)} entries → {json_path}")

    # Internal

    def _write(self, entry: dict) -> None:
        line = json.dumps(entry) + "\n"
        with self._lock:
            with self._path.open("a") as f:
                f.write(line)


# Module-level singleton, set by step10_runner.init_logger()
_logger: PipelineLogger | None = None


def init_logger(jsonl_path: Path) -> PipelineLogger:
    global _logger
    _logger = PipelineLogger(jsonl_path)
    return _logger


def get_logger() -> PipelineLogger:
    if _logger is None:
        raise RuntimeError(
            "Logger not initialised. Call step9_logger.init_logger() first."
        )
    return _logger


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
