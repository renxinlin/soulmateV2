"""Thread-safe runtime metrics."""

from __future__ import annotations

from threading import Lock
from typing import Any, Dict, Optional

REQUIRED_METRICS = (
    "chunks_processed",
    "audio_seconds",
    "utterances_finalized",
    "utterances_discarded",
    "overlap_utterances",
    "raw_routes",
    "tse_routes",
    "tse_errors",
    "bss_deferred_jobs",
    "bss_revisions_emitted",
    "bss_revisions_suppressed",
    "bss_dropped_jobs",
    "bss_failed_jobs",
    "barge_in_candidates",
    "echo_suppressed_frames",
    "voiceprint_evidences",
    "identities_resolved",
    "identities_unknown",
    "asr_errors",
    "llm_correction_requests",
    "llm_correction_changed",
    "llm_correction_errors",
    "llm_correction_seconds",
    "process_seconds",
    "max_chunk_seconds",
)

FLOAT_METRICS = {
    "audio_seconds",
    "process_seconds",
    "max_chunk_seconds",
    "llm_correction_seconds",
    "rtf",
}


class Metrics:
    def __init__(self, initial: Optional[Dict[str, Any]] = None) -> None:
        self._lock = Lock()
        self._values: Dict[str, Any] = {}
        for name in REQUIRED_METRICS:
            self._values[name] = 0.0 if name in FLOAT_METRICS else 0
        if initial:
            for name, value in initial.items():
                self._values[str(name)] = value

    def inc(self, name: str, delta: int = 1) -> None:
        with self._lock:
            self._values[name] = self._values.get(name, 0) + delta

    def add(self, name: str, value: float) -> None:
        with self._lock:
            self._values[name] = self._values.get(name, 0.0) + float(value)

    def set(self, name: str, value: Any) -> None:
        with self._lock:
            self._values[name] = value

    def get(self, name: str, default: Any = 0) -> Any:
        with self._lock:
            return self._values.get(name, default)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            out = dict(self._values)
        audio = float(out.get("audio_seconds", 0.0) or 0.0)
        process = float(out.get("process_seconds", 0.0) or 0.0)
        out["rtf"] = (process / audio) if audio > 0.0 else 0.0
        return out

    def reset(self) -> None:
        with self._lock:
            self._values = {
                name: (0.0 if name in FLOAT_METRICS else 0)
                for name in REQUIRED_METRICS
            }


__all__ = ["FLOAT_METRICS", "Metrics", "REQUIRED_METRICS"]
