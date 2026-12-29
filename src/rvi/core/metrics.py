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
    "bss_dropped_jobs",
    "bss_failed_jobs",
    "barge_in_candidates",
    "echo_suppressed_frames",
    "voiceprint_evidences",
    "voiceprint_errors",
    "diar_flush_errors",
    "aec_errors",
    "identities_resolved",
    "identities_unknown",
    "asr_errors",
    # Overlap / TSE
    "tse_targets_requested",
    "tse_targets_succeeded",
    "tse_target_failures",
    "tse_targets_skipped_no_cue",
    "tse_outputs_submitted_to_asr",
    "tse_residual_targets_subtracted",
    "tse_residual_cancel_skipped",
    "tse_quality_rejected",
    # Residual
    "residual_rms",
    "residual_energy_ratio",
    "residual_empty",
    # BSS
    "bss_jobs",
    "bss_input_is_residual",
    "bss_sources_returned",
    "bss_source_failures",
    "bss_skipped_residual_empty",
    "bss_duplicate_speakers",
    "bss_known_leakage",
    "bss_recovered_known",
    "bss_routes",
    # ASR
    "asr_requests",
    "asr_requests_tse",
    "asr_requests_bss",
    "asr_requests_raw",
    "asr_failures",
    "asr_empty_transcripts",
    "asr_timeouts",
    "asr_concurrency_blocked_ms",
    # Convergence / coverage
    "overlap_branch_timeouts",
    "late_branch_results_dropped",
    "overlap_segments_emitted",
    "raw_fallbacks",
    "overlap_speakers_detected",
    "overlap_speakers_known",
    "overlap_speakers_covered",
    "uncovered_speakers",
    "coverage_ratio",
    "branch_dropped_jobs",
    "source_gated",
    # LLM correction
    "llm_correction_requests",
    "llm_correction_changed",
    "llm_correction_errors",
    "llm_correction_seconds",
    # Timing
    "process_seconds",
    "max_chunk_seconds",
)

FLOAT_METRICS = {
    "audio_seconds",
    "process_seconds",
    "max_chunk_seconds",
    "llm_correction_seconds",
    "residual_rms",
    "residual_energy_ratio",
    "coverage_ratio",
    "asr_concurrency_blocked_ms",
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
