#!/usr/bin/env python3
"""End-to-end latency report across speaking scenarios on project-local models.

Each scenario runs in its own subprocess with offline flags and real local
weights on CPU.  It feeds a synthetic microphone stream into
``VoiceInputEngine`` in 20 ms chunks, records every emitted event together
with the chunk/audio timeline and wall-clock compute time, and derives:

* ``endpoint_audio_latency_ms``: true end of user speech -> the audio position
  where ``turn.final`` was emitted (includes VAD endpoint confirmation, queue
  drain, engine ``end_silence_ms`` and ``post_roll_ms``); for async overlap
  convergence it reflects the chunk/wait boundary where the single immutable
  ``turn.final`` (with authoritative ``segments``) arrived,
* ``finalize_call_ms``: compute/wait time of the call that produced
  ``turn.final`` (single-speaker ASR, or overlap convergence waiting for
  TSE -> residual BSS -> per-branch ASR; async overlap may converge during
  ``wait_async``/``close``),
* ``projected_e2e_ms``: endpoint audio latency + finalize compute (assuming a
  real-time feed without pipeline backlog; see ``main_rtf`` and chunk p95).

These measurements use real model weights on CPU.  They do NOT replace the
GPU / real-device release gates in docs/06 section 8.

Usage::

    python3 scripts/e2e_latency_report.py                 # all scenarios
    python3 scripts/e2e_latency_report.py --only single_short

Results are written to ``artifacts/e2e_latency_report.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ARTIFACTS = ROOT / "artifacts"
DEFAULT_OUTPUT = ARTIFACTS / "e2e_latency_report.json"
RESULT_PREFIX = "RVI_E2E_RESULT:"
ORDER = [
    "single_short",
    "multi_turn",
    "overlap_enrolled_tse",
    "overlap_unknown_bss_async",
    "tts_echo_barge_in",
    "silence_short_noise",
]
TIMEOUTS = {
    "single_short": 180,
    "multi_turn": 240,
    "overlap_enrolled_tse": 420,
    "overlap_unknown_bss_async": 420,
    "tts_echo_barge_in": 240,
    "silence_short_noise": 120,
}
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HUGGINGFACE_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
SAMPLE_RATE = 16000
PROCESS_BLOCK = 320  # 20 ms

LATENCY_DEFINITIONS = {
    "endpoint_audio_latency_ms": (
        "真实语音结束样本到 turn.final 发出所在 chunk 末尾的音频时间差；"
        "包含 FSMN-VAD 固定 800ms 结束确认、适配器一帧队列延迟、"
        "引擎 end_silence_ms=500 与 post_roll_ms=100"
    ),
    "finalize_call_ms": (
        "发出 turn.final 的那次处理/收尾调用耗时（单说话人为 ASR；重叠收敛为"
        "逐个 TSE、残差 BSS、分路 ASR 的等待与收敛；异步重叠可能在 wait_async/close 发出）"
    ),
    "projected_e2e_ms": (
        "endpoint_audio_latency_ms + finalize_call_ms；假设 20ms 块按实时节奏喂入"
        "且主链路无积压（主链路是否跟得上见 main_rtf 与 chunk p95/max）"
    ),
    "speech_started_audio_ms": "真实语音开始样本到 speech.started 发出所在 chunk 末尾的音频时间差",
    "barge_in_audio_ms": "真实近端说话开始样本到 barge_in.candidate 发出所在 chunk 末尾的音频时间差",
    "overlap_async_wait_s": (
        "流式音频喂完后 wait_async 与 close 阶段等待异步重叠分支（TSE→残差 BSS→分路 ASR）"
        "收敛的墙钟耗时；最终只输出一个不可变 turn.final，无 turn.revision"
    ),
    "main_rtf": "process_chunk 累计计算时间 / 音频时长；CPU 上 >1 表示处理速度慢于实时",
    "rtf_excluding_chunks_over_500ms": (
        "剔除 >500ms 的块（模型首次加载/终结计算尖峰）后的累计计算时间 / 音频时长，"
        "仅用于观察稳定段主链路负载"
    ),
}


def _load_sample(name: str) -> Any:
    import numpy as np
    import soundfile as sf  # type: ignore

    path = ROOT / "models" / "samples" / name
    audio, sample_rate = sf.read(str(path), dtype="float32")
    if sample_rate != SAMPLE_RATE:
        raise AssertionError(f"sample {name} has unexpected sample rate {sample_rate}")
    return np.asarray(audio, dtype=np.float32)


def _rms_mb() -> float:
    import psutil

    info = psutil.Process().memory_info()
    rss = getattr(info, "peak_wset", info.rss)
    return round(float(rss) / (1024.0 * 1024.0), 1)


def _align(audio: Any, block: int = PROCESS_BLOCK) -> Any:
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    pad = (-arr.size) % block
    if pad:
        arr = np.concatenate([arr, np.zeros(pad, dtype=np.float32)])
    return arr


def _pct(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def _engine_config():
    from rvi.config import EngineConfig

    # CPU smoke on 4 cores needs ~40-50 s for residual MossFormer2 BSS on a
    # 5-7 s utterance; keep the real pipeline convergence test correct under
    # CPU while reporting the override explicitly in engine_config.  These
    # are CPU verification timeouts, not calibrated GPU/real-device defaults.
    return EngineConfig(
        overlap_join_timeout_ms=180000,
        tse_target_timeout_ms=120000,
        asr_task_timeout_ms=60000,
    )


def _build_engine(enroll: bool = True):
    from rvi.local_runtime import (
        build_local_backends,
        build_local_engine,
        register_speaker_reference,
    )

    cfg = _engine_config()
    backends = build_local_backends(config=cfg)
    engine = build_local_engine(config=cfg, backends=backends)
    if enroll:
        s1 = _load_sample("speaker1_a_cn_16k.wav")
        profile = engine.enroll("spk1", s1)
        register_speaker_reference(backends, "spk1", s1, embedding=profile.embedding)
    return engine


def _event_entry(
    event: Any,
    *,
    phase: str,
    chunk_index: Optional[int],
    chunk_end_sample: int,
    call_ms: float,
    wall_ms: float,
) -> Dict[str, Any]:
    data = event.to_dict()
    return {
        "event": event,
        "type": data.get("type", type(event).__name__),
        "phase": phase,
        "chunk_index": chunk_index,
        "chunk_end_sample": int(chunk_end_sample),
        "call_ms": float(call_ms),
        "wall_ms": float(wall_ms),
        "data": data,
    }


def _stream_session(
    engine: Any,
    mic: Any,
    *,
    ref: Any = None,
    tts_active: Any = None,
    wait_timeout: float = 5.0,
) -> Dict[str, Any]:
    import numpy as np

    mic_arr = _align(mic)
    ref_arr = None
    if ref is not None:
        ref_arr = _align(ref)
        if ref_arr.size != mic_arr.size:
            raise ValueError(
                f"ref length {ref_arr.size} != mic length {mic_arr.size}"
            )
    block = engine.config.process_samples
    if mic_arr.size % block:
        raise ValueError("mic must be aligned to process block")

    session_t0 = time.perf_counter()
    stream_t0 = session_t0
    entries: List[Dict[str, Any]] = []
    chunk_ms: List[float] = []
    chunk_log: List[Dict[str, Any]] = []

    for start in range(0, int(mic_arr.size), block):
        chunk = mic_arr[start : start + block]
        ref_chunk = (
            ref_arr[start : start + block] if ref_arr is not None else None
        )
        if callable(tts_active):
            tts = tts_active(start, start + chunk.size)
        else:
            tts = tts_active
        t0 = time.perf_counter()
        events = engine.process_chunk(chunk, ref_chunk, tts)
        t1 = time.perf_counter()
        dt_ms = (t1 - t0) * 1000.0
        chunk_ms.append(dt_ms)
        index = len(chunk_log)
        chunk_log.append(
            {
                "index": index,
                "start_sample": int(start),
                "end_sample": int(start + chunk.size),
                "compute_ms": round(dt_ms, 2),
                "event_types": [
                    getattr(event, "type", type(event).__name__)
                    for event in events
                ],
            }
        )
        for event in events:
            entries.append(
                _event_entry(
                    event,
                    phase="stream",
                    chunk_index=index,
                    chunk_end_sample=int(start + chunk.size),
                    call_ms=dt_ms,
                    wall_ms=(t1 - session_t0) * 1000.0,
                )
            )
    stream_wall_s = time.perf_counter() - stream_t0

    wait_t0 = time.perf_counter()
    wait_events = engine.wait_async(timeout=wait_timeout)
    wait_t1 = time.perf_counter()
    wait_dt_ms = (wait_t1 - wait_t0) * 1000.0
    for event in wait_events:
        entries.append(
            _event_entry(
                event,
                phase="wait_async",
                chunk_index=None,
                chunk_end_sample=engine.next_sample,
                call_ms=wait_dt_ms,
                wall_ms=(wait_t1 - session_t0) * 1000.0,
            )
        )

    close_t0 = time.perf_counter()
    close_events = engine.close(wait_async=True)
    close_t1 = time.perf_counter()
    close_dt_ms = (close_t1 - close_t0) * 1000.0
    for event in close_events:
        entries.append(
            _event_entry(
                event,
                phase="close",
                chunk_index=None,
                chunk_end_sample=engine.next_sample,
                call_ms=close_dt_ms,
                wall_ms=(close_t1 - session_t0) * 1000.0,
            )
        )

    return {
        "audio_seconds": float(mic_arr.size) / SAMPLE_RATE,
        "chunk_ms": chunk_ms,
        "chunk_log": chunk_log,
        "entries": entries,
        "stream_wall_s": stream_wall_s,
        "wait_async_wall_s": time.perf_counter() - wait_t0,
        "close_wall_s": time.perf_counter() - close_t0,
        "session_total_wall_s": time.perf_counter() - session_t0,
        "metrics_snapshot": engine.metrics.snapshot(),
    }


def _entries_of(session: Dict[str, Any], type_name: str) -> List[Dict[str, Any]]:
    return [entry for entry in session["entries"] if entry["type"] == type_name]


def _event_list(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    result = []
    for entry in session["entries"]:
        data = dict(entry["data"])
        data["phase"] = entry["phase"]
        data["chunk_index"] = entry["chunk_index"]
        data["chunk_end_sample"] = entry["chunk_end_sample"]
        data["call_ms"] = round(entry["call_ms"], 2)
        data["wall_ms"] = round(entry["wall_ms"], 2)
        result.append(data)
    return result


def _base_metrics(session: Dict[str, Any]) -> Dict[str, Any]:
    chunk_ms = session["chunk_ms"]
    chunk_log = session["chunk_log"]
    audio_seconds = max(session["audio_seconds"], 1e-9)
    process_seconds = sum(chunk_ms) / 1000.0
    metrics_snapshot = session["metrics_snapshot"]
    metric_process = float(metrics_snapshot.get("process_seconds", process_seconds))
    non_load_ms = sum(dt for dt in chunk_ms if dt < 500.0)
    slowest = sorted(
        zip(chunk_log, chunk_ms), key=lambda pair: pair[1], reverse=True
    )[:5]
    return {
        "audio_seconds": round(audio_seconds, 3),
        "chunks": len(chunk_ms),
        "stream_wall_s": round(session["stream_wall_s"], 2),
        "wait_async_wall_s": round(session["wait_async_wall_s"], 2),
        "close_wall_s": round(session["close_wall_s"], 2),
        "session_total_wall_s": round(session["session_total_wall_s"], 2),
        "main_rtf": round(metric_process / audio_seconds, 4),
        "rtf_excluding_chunks_over_500ms": round(
            non_load_ms / 1000.0 / audio_seconds, 4
        ),
        "chunk_compute_ms": {
            "p50": round(_pct(chunk_ms, 0.50), 2),
            "p95": round(_pct(chunk_ms, 0.95), 2),
            "mean": round(process_seconds * 1000.0 / max(len(chunk_ms), 1), 2),
            "max": round(max(chunk_ms) if chunk_ms else 0.0, 2),
        },
        "slowest_chunks": [
            {
                "index": item["index"],
                "start_s": round(item["start_sample"] / SAMPLE_RATE, 3),
                "end_s": round(item["end_sample"] / SAMPLE_RATE, 3),
                "compute_ms": round(dt, 1),
                "event_types": item["event_types"],
            }
            for item, dt in slowest
        ],
        "events": _event_list(session),
        "pipeline_metrics": {
            key: metrics_snapshot.get(key)
            for key in (
                "chunks_processed",
                "utterances_finalized",
                "utterances_discarded",
                "voiceprint_evidences",
                "identities_resolved",
                "identities_unknown",
                "overlap_utterances",
                "raw_routes",
                "tse_routes",
                "tse_errors",
                "tse_targets_requested",
                "tse_targets_succeeded",
                "tse_target_failures",
                "tse_targets_skipped_no_cue",
                "tse_residual_targets_subtracted",
                "tse_residual_cancel_skipped",
                "tse_quality_rejected",
                "residual_rms",
                "residual_energy_ratio",
                "residual_empty",
                "bss_jobs",
                "bss_input_is_residual",
                "bss_sources_returned",
                "bss_source_failures",
                "bss_skipped_residual_empty",
                "bss_duplicate_speakers",
                "bss_known_leakage",
                "bss_recovered_known",
                "bss_routes",
                "bss_dropped_jobs",
                "bss_failed_jobs",
                "asr_requests",
                "asr_requests_tse",
                "asr_requests_bss",
                "asr_requests_raw",
                "asr_failures",
                "asr_empty_transcripts",
                "asr_timeouts",
                "overlap_branch_timeouts",
                "late_branch_results_dropped",
                "overlap_segments_emitted",
                "raw_fallbacks",
                "branch_dropped_jobs",
                "overlap_speakers_detected",
                "overlap_speakers_known",
                "overlap_speakers_covered",
                "uncovered_speakers",
                "coverage_ratio",
                "echo_suppressed_frames",
                "barge_in_candidates",
                "asr_errors",
                "aec_errors",
                "process_seconds",
                "max_chunk_seconds",
            )
            if key in metrics_snapshot
        },
    }


def _start_latency(entry: Dict[str, Any], true_start_sample: int) -> Dict[str, Any]:
    data = entry["data"]
    audio_ms = (entry["chunk_end_sample"] - true_start_sample) / 16.0
    return {
        "phase": entry["phase"],
        "emitted_during_stream": entry["phase"] == "stream",
        "utterance_id": data.get("utt_id"),
        "true_speech_start_s": round(true_start_sample / SAMPLE_RATE, 3),
        "emitted_chunk_end_s": round(entry["chunk_end_sample"] / SAMPLE_RATE, 3),
        "speech_started_audio_ms": round(audio_ms, 1),
        "chunk_call_ms": round(entry["call_ms"], 1),
        "projected_e2e_ms": round(audio_ms + entry["call_ms"], 1),
        "tts_active": data.get("tts_active"),
    }


def _barge_latency(entry: Dict[str, Any], true_start_sample: int) -> Dict[str, Any]:
    data = entry["data"]
    at_sample = int(data.get("at_sample", true_start_sample))
    audio_ms = (entry["chunk_end_sample"] - true_start_sample) / 16.0
    return {
        "phase": entry["phase"],
        "emitted_during_stream": entry["phase"] == "stream",
        "utterance_id": data.get("utt_id"),
        "true_speech_start_s": round(true_start_sample / SAMPLE_RATE, 3),
        "at_sample_s": round(at_sample / SAMPLE_RATE, 3),
        "detected_at_offset_ms": round((at_sample - true_start_sample) / 16.0, 1),
        "emitted_chunk_end_s": round(entry["chunk_end_sample"] / SAMPLE_RATE, 3),
        "barge_in_audio_ms": round(audio_ms, 1),
        "chunk_call_ms": round(entry["call_ms"], 1),
        "projected_e2e_ms": round(audio_ms + entry["call_ms"], 1),
        "tts_active": bool(data.get("tts_active", False)),
    }


def _turn_latency(
    entry: Dict[str, Any], true_start_sample: int, true_end_sample: int
) -> Dict[str, Any]:
    data = entry["data"]
    emitted_end = entry["chunk_end_sample"]
    vad_end = int(data.get("speech_end_sample", 0))
    endpoint_audio_ms = (emitted_end - true_end_sample) / 16.0
    compute_ms = float(entry["call_ms"])
    return {
        "utterance_id": data.get("utt_id"),
        "phase": entry["phase"],
        "emitted_during_stream": entry["phase"] == "stream",
        "true_speech_start_s": round(true_start_sample / SAMPLE_RATE, 3),
        "true_speech_end_s": round(true_end_sample / SAMPLE_RATE, 3),
        "vad_speech_start_s": round(
            int(data.get("speech_start_sample", 0)) / SAMPLE_RATE, 3
        ),
        "vad_speech_end_s": round(vad_end / SAMPLE_RATE, 3),
        "vad_end_error_ms": round((vad_end - true_end_sample) / 16.0, 1),
        "end_sample_s": round(int(data.get("end_sample", 0)) / SAMPLE_RATE, 3),
        "emitted_chunk_end_s": round(emitted_end / SAMPLE_RATE, 3),
        "endpoint_audio_latency_ms": round(endpoint_audio_ms, 1),
        "finalize_call_ms": round(compute_ms, 1),
        "projected_e2e_ms": round(endpoint_audio_ms + compute_ms, 1),
        "speaker_id": data.get("speaker_id"),
        "source": data.get("source"),
        "route_reason": data.get("route_reason"),
        "degraded": bool(data.get("degraded", False)),
        "overlap": bool(data.get("overlap", False)),
        "overlap_ratio": round(float(data.get("overlap_ratio", 0.0)), 4),
        "identity_confidence": round(float(data.get("identity_confidence", 0.0)), 4),
        "language": data.get("language"),
        "text": data.get("text"),
        "revision": data.get("revision"),
        "segments": [
            {
                "speaker_id": seg.get("speaker_id"),
                "text": seg.get("text"),
                "confidence": round(float(seg.get("confidence", 0.0)), 4),
                "source": seg.get("source"),
                "route_reason": seg.get("route_reason"),
                "fallback": bool(seg.get("fallback", False)),
            }
            for seg in (data.get("segments") or [])
        ],
        "missing_branches": list(data.get("missing_branches") or []),
        "uncovered_speakers": list(data.get("uncovered_speakers") or []),
    }


def _turn_payload(
    session: Dict[str, Any],
    segments: List[Tuple[int, int]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    finals = _entries_of(session, "turn.final")
    latencies: List[Dict[str, Any]] = []
    for entry, (start, end) in zip(finals, segments):
        latencies.append(_turn_latency(entry, start, end))
    return finals, latencies


def _speech_segments_payload(
    segments: List[Tuple[int, int]]
) -> List[Dict[str, float]]:
    return [
        {
            "start_s": round(start / SAMPLE_RATE, 3),
            "end_s": round(end / SAMPLE_RATE, 3),
        }
        for start, end in segments
    ]


# ---------------------------------------------------------------------------
# Scenario checks
# ---------------------------------------------------------------------------
def check_single_short() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    s1 = _load_sample("speaker1_a_cn_16k.wav")
    mic = _align(
        np.concatenate([s1, np.zeros(int(2.4 * SAMPLE_RATE), dtype=np.float32)])
    )
    engine = _build_engine()
    session = _stream_session(engine, mic)
    finals = _entries_of(session, "turn.final")
    starts = _entries_of(session, "speech.started")
    assert len(starts) == 1, f"expected 1 speech.started, got {len(starts)}"
    assert len(finals) == 1, f"expected 1 turn.final, got {len(finals)}"
    final = finals[0]
    assert final["phase"] == "stream", "turn.final did not arrive during streaming"
    assert final["data"].get("source") == "raw"
    assert final["data"].get("route_reason") == "single_speaker"
    assert final["data"].get("revision") == 1
    assert final["data"].get("speaker_id") == "spk1"
    assert (final["data"].get("text") or "").strip(), "empty ASR text"
    segments = final["data"].get("segments") or []
    assert len(segments) == 1 and segments[0].get("source") == "raw"
    assert segments[0].get("route_reason") == "single_speaker"

    _, turns = _turn_payload(session, [(0, int(s1.size))])
    metrics = _base_metrics(session)
    metrics.update(
        {
            "speech_segments": _speech_segments_payload([(0, int(s1.size))]),
            "speech_started": _start_latency(starts[0], 0),
            "turns": turns,
            "result": {
                "text": final["data"].get("text"),
                "speaker_id": final["data"].get("speaker_id"),
                "source": final["data"].get("source"),
                "route_reason": final["data"].get("route_reason"),
                "identity_confidence": round(
                    float(final["data"].get("identity_confidence", 0.0)), 4
                ),
                "overlap": bool(final["data"].get("overlap", False)),
                "degraded": bool(final["data"].get("degraded", False)),
            },
        }
    )
    turn = turns[0]
    summary = (
        f"单说话人短句：语音结束→turn.final 音频延迟 "
        f"{turn['endpoint_audio_latency_ms']:.0f}ms + 终结计算 "
        f"{turn['finalize_call_ms']:.0f}ms = 预计端到端 "
        f"{turn['projected_e2e_ms']:.0f}ms，speaker={turn['speaker_id']}，"
        f"main_rtf={metrics['main_rtf']:.3f}"
    )
    return metrics, summary


def check_multi_turn() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    s1a = _load_sample("speaker1_a_cn_16k.wav")
    s1b = _load_sample("speaker1_b_cn_16k.wav")
    gap = np.zeros(int(2.0 * SAMPLE_RATE), dtype=np.float32)
    tail = np.zeros(int(2.4 * SAMPLE_RATE), dtype=np.float32)
    mic = _align(np.concatenate([s1a, gap, s1b, tail]))
    seg2_start = int(s1a.size + gap.size)
    seg2_end = seg2_start + int(s1b.size)
    segments = [(0, int(s1a.size)), (seg2_start, seg2_end)]

    engine = _build_engine()
    session = _stream_session(engine, mic)
    finals, turns = _turn_payload(session, segments)
    assert len(finals) == 2, f"expected 2 turn.final, got {len(finals)}"
    for index, final in enumerate(finals):
        assert final["phase"] == "stream", (
            f"turn {index + 1} turn.final did not arrive during streaming"
        )
        data = final["data"]
        assert data.get("source") == "raw", f"unexpected source {data.get('source')}"
        assert data.get("route_reason") == "single_speaker", (
            f"unexpected route_reason {data.get('route_reason')!r}"
        )
        assert data.get("revision") == 1, "turn.final revision must be 1"
        assert len(data.get("segments") or []) == 1, (
            "single-speaker turn must carry one authoritative segment"
        )
        assert (data.get("text") or "").strip(), f"empty text for turn {index + 1}"
        assert not bool(data.get("overlap", False)), "unexpected overlap route"

    metrics = _base_metrics(session)
    metrics.update(
        {
            "speech_segments": _speech_segments_payload(segments),
            "turns": turns,
            "results": [
                {
                    "text": final["data"].get("text"),
                    "speaker_id": final["data"].get("speaker_id"),
                    "source": final["data"].get("source"),
                    "identity_confidence": round(
                        float(final["data"].get("identity_confidence", 0.0)), 4
                    ),
                }
                for final in finals
            ],
        }
    )
    second = turns[1]
    summary = (
        f"同一说话人两轮对话：共 {len(finals)} 个 turn.final；第二轮语音结束→"
        f"turn.final 音频延迟 {second['endpoint_audio_latency_ms']:.0f}ms + "
        f"终结计算 {second['finalize_call_ms']:.0f}ms = 预计端到端 "
        f"{second['projected_e2e_ms']:.0f}ms，main_rtf={metrics['main_rtf']:.3f}"
    )
    return metrics, summary


def check_overlap_enrolled_tse() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    s1a = _load_sample("speaker1_a_cn_16k.wav")
    s1b = _load_sample("speaker1_b_cn_16k.wav")
    s2a = _load_sample("speaker2_a_cn_16k.wav")
    overlap_len = min(int(2.5 * SAMPLE_RATE), s1b.size, s2a.size)
    overlap_mix = (s1b[:overlap_len] + s2a[:overlap_len]).astype(np.float32)
    gap = np.zeros(int(2.4 * SAMPLE_RATE), dtype=np.float32)
    block = np.concatenate([s1a, overlap_mix])
    mic = _align(np.concatenate([block, gap, block, gap]))
    block_len = int(block.size)
    gap_len = int(gap.size)
    segments = [
        (0, block_len),
        (block_len + gap_len, block_len + gap_len + block_len),
    ]

    engine = _build_engine()
    session = _stream_session(engine, mic, wait_timeout=240.0)
    finals = _entries_of(session, "turn.final")
    assert len(finals) == 2, f"expected 2 turn.final, got {len(finals)}"
    assert _entries_of(session, "turn.revision") == [], (
        "removed turn.revision must never be emitted"
    )
    for index, final in enumerate(finals):
        data = final["data"]
        assert bool(data.get("overlap", False)), (
            f"expected overlap=True on turn {index + 1}"
        )
        assert data.get("source") == "mixed", (
            f"expected mixed TSE+BSS route on turn {index + 1}, got {data.get('source')}"
        )
        assert data.get("route_reason") == "overlap_tse_residual_bss", (
            f"unexpected route_reason {data.get('route_reason')!r}"
        )
        assert data.get("degraded") is False, (
            f"expected full TSE+residual BSS coverage on turn {index + 1}"
        )
        assert data.get("revision") == 1, "turn.final revision must be 1"
        assert data.get("speaker_id") == "spk1", (
            f"expected spk1 cue on turn {index + 1}, got {data.get('speaker_id')!r}"
        )
        assert (data.get("text") or "").strip(), "empty TSE ASR text"
        final_segments = data.get("segments") or []
        assert any(
            seg.get("speaker_id") == "spk1" and seg.get("source") == "tse"
            for seg in final_segments
        ), f"missing TSE segment for spk1 on turn {index + 1}"
        assert any(seg.get("source") == "bss" for seg in final_segments), (
            f"missing residual BSS segment on turn {index + 1}"
        )
        assert not data.get("uncovered_speakers"), (
            f"unexpected uncovered speakers on turn {index + 1}"
        )
        assert not data.get("missing_branches"), (
            f"unexpected missing branches on turn {index + 1}"
        )

    _, turns = _turn_payload(session, segments)
    metrics = _base_metrics(session)
    metrics.update(
        {
            "speech_segments": _speech_segments_payload(segments),
            "overlap_audio_s": round(overlap_len / SAMPLE_RATE, 3),
            "turns": turns,
            "results": [
                {
                    "text": final["data"].get("text"),
                    "speaker_id": final["data"].get("speaker_id"),
                    "source": final["data"].get("source"),
                    "route_reason": final["data"].get("route_reason"),
                    "overlap_ratio": round(
                        float(final["data"].get("overlap_ratio", 0.0)), 4
                    ),
                    "identity_confidence": round(
                        float(final["data"].get("identity_confidence", 0.0)), 4
                    ),
                    "degraded": bool(final["data"].get("degraded", False)),
                    "phase": final["phase"],
                    "segments": [
                        {
                            "speaker_id": seg.get("speaker_id"),
                            "text": seg.get("text"),
                            "source": seg.get("source"),
                            "route_reason": seg.get("route_reason"),
                        }
                        for seg in (final["data"].get("segments") or [])
                    ],
                }
                for final in finals
            ],
        }
    )
    warm = turns[1]
    warm_final = finals[1]
    summary = (
        f"已注册目标重叠（TSE→残差 BSS）两轮：第二轮（热）结束→turn.final 音频延迟 "
        f"{warm['endpoint_audio_latency_ms']:.0f}ms + 收敛等待/计算"
        f"{warm['finalize_call_ms']:.0f}ms = 预计端到端 "
        f"{warm['projected_e2e_ms']:.0f}ms，route={warm['route_reason']}，"
        f"segments={len(warm_final['data'].get('segments') or [])}，"
        f"phase={warm_final['phase']}，overlap_ratio={warm['overlap_ratio']:.2f}"
    )
    return metrics, summary


def check_overlap_unknown_bss_async() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    s1 = _load_sample("speaker1_a_cn_16k.wav")
    s2 = _load_sample("speaker2_a_cn_16k.wav")
    length = min(int(3.2 * SAMPLE_RATE), s1.size, s2.size)
    mix = (s1[:length] + s2[:length]).astype(np.float32)
    tail = np.zeros(int(2.4 * SAMPLE_RATE), dtype=np.float32)
    mic = _align(np.concatenate([mix, tail]))

    engine = _build_engine(enroll=False)
    session = _stream_session(engine, mic, wait_timeout=180.0)
    finals = _entries_of(session, "turn.final")
    assert _entries_of(session, "turn.revision") == [], (
        "removed turn.revision must never be emitted"
    )
    assert len(finals) == 1, f"expected 1 turn.final, got {len(finals)}"
    final = finals[0]
    data = final["data"]
    assert bool(data.get("overlap", False)), "expected overlap=True"
    assert data.get("source") == "mixed", (
        f"expected mixed residual BSS route, got {data.get('source')}"
    )
    assert data.get("route_reason") == "overlap_residual_bss", (
        f"expected overlap_residual_bss, got {data.get('route_reason')!r}"
    )
    assert data.get("degraded") is False, (
        "residual BSS should cover both unknown speakers"
    )
    assert data.get("revision") == 1, "turn.final revision must be 1"
    assert (data.get("text") or "").strip(), "empty raw ASR text"
    segments = data.get("segments") or []
    assert len(segments) >= 2, (
        f"expected residual BSS segments for two speakers, got {len(segments)}"
    )
    assert all(seg.get("source") == "bss" for seg in segments), (
        "all unknown-overlap segments should come from residual BSS"
    )
    assert {seg.get("speaker_id") for seg in segments} >= {
        "unknown_bss_1",
        "unknown_bss_2",
    }, "expected stable unknown_bss_1/2 speaker ids"
    assert all((seg.get("text") or "").strip() for seg in segments), (
        "empty BSS segment ASR text"
    )

    _, turns = _turn_payload(session, [(0, length)])
    metrics = _base_metrics(session)
    overlap_wait_s = (
        float(session["wait_async_wall_s"]) + float(session["close_wall_s"])
    )
    metrics.update(
        {
            "speech_segments": _speech_segments_payload([(0, length)]),
            "turns": turns,
            "result": {
                "text": data.get("text"),
                "speaker_id": data.get("speaker_id"),
                "source": data.get("source"),
                "route_reason": data.get("route_reason"),
                "overlap_ratio": round(float(data.get("overlap_ratio", 0.0)), 4),
                "degraded": bool(data.get("degraded", False)),
                "phase": final["phase"],
            },
            "overlap_convergence": {
                "phase": final["phase"],
                "segments": [
                    {
                        "speaker_id": seg.get("speaker_id"),
                        "text": seg.get("text"),
                        "confidence": round(
                            float(seg.get("confidence", 0.0)), 4
                        ),
                        "source": seg.get("source"),
                        "route_reason": seg.get("route_reason"),
                    }
                    for seg in segments
                ],
                "overlap_async_wait_s": round(overlap_wait_s, 3),
            },
        }
    )
    turn = turns[0]
    summary = (
        f"未知说话人重叠（残差 BSS 异步收敛）：turn.final 于 {final['phase']} "
        f"阶段发出，音频延迟 {turn['endpoint_audio_latency_ms']:.0f}ms + "
        f"收敛等待/计算 {turn['finalize_call_ms']:.0f}ms；流式结束后异步等待 "
        f"{overlap_wait_s:.1f}s，route={data.get('route_reason')}，"
        f"最终单事件输出 {len(segments)} 段 segments"
    )
    return metrics, summary


def check_tts_echo_barge_in() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    s1 = _load_sample("speaker1_a_cn_16k.wav")
    s2 = _load_sample("speaker2_a_cn_16k.wav")
    near_start = int(2.5 * SAMPLE_RATE)
    tts_stop = int(3.1 * SAMPLE_RATE)  # host stops TTS ~0.6 s after barge-in
    speech_len = int(s1.size)
    near_end = near_start + speech_len
    tail = np.zeros(int(2.4 * SAMPLE_RATE), dtype=np.float32)
    total = near_end + int(tail.size)

    ref = np.zeros(total, dtype=np.float32)
    repeats = int(math.ceil(tts_stop / float(s2.size)))
    ref[:tts_stop] = np.tile(s2, repeats)[:tts_stop]
    mic = (0.5 * ref).astype(np.float32)
    mic[near_start:near_end] += 2.0 * s1
    tail_slice = slice(near_end, total)
    mic[tail_slice] = 0.0
    ref[tail_slice] = 0.0
    mic = _align(mic)
    ref = _align(ref)

    engine = _build_engine()
    session = _stream_session(
        engine,
        mic,
        ref=ref,
        tts_active=lambda start, end: start < tts_stop,
    )
    barge_entries = _entries_of(session, "barge_in.candidate")
    started = _entries_of(session, "speech.started")
    finals = _entries_of(session, "turn.final")
    assert barge_entries, "expected barge_in.candidate during TTS playback"
    assert len(finals) == 1, f"expected 1 turn.final, got {len(finals)}"
    final = finals[0]
    assert final["phase"] == "stream", "turn.final did not arrive during streaming"
    data = final["data"]
    assert data.get("source") == "raw", f"unexpected source {data.get('source')}"
    assert (data.get("text") or "").strip(), "empty ASR text after barge-in"
    assert not bool(data.get("overlap", False)), "unexpected overlap route"
    # Echo-only prefix must not open an utterance before the near-end talker.
    for entry in started + finals:
        assert entry["chunk_end_sample"] >= near_start, (
            "false trigger before near-end speech started"
        )
    for entry in barge_entries:
        assert int(entry["data"].get("at_sample", 0)) >= near_start, (
            "barge-in candidate precedes near-end speech"
        )
    barge = _barge_latency(barge_entries[0], near_start)

    _, turns = _turn_payload(session, [(near_start, near_end)])
    metrics = _base_metrics(session)
    metrics.update(
        {
            "speech_segments": _speech_segments_payload([(near_start, near_end)]),
            "tts_stop_s": round(tts_stop / SAMPLE_RATE, 3),
            "near_end_gain": 2.0,
            "echo_coupling_gain": 0.5,
            "barge_in": barge,
            "barge_in_count": len(barge_entries),
            "speech_started": (
                _start_latency(started[0], near_start) if started else None
            ),
            "turns": turns,
            "result": {
                "text": data.get("text"),
                "speaker_id": data.get("speaker_id"),
                "source": data.get("source"),
                "route_reason": data.get("route_reason"),
                "identity_confidence": round(
                    float(data.get("identity_confidence", 0.0)), 4
                ),
                "degraded": bool(data.get("degraded", False)),
            },
        }
    )
    turn = turns[0]
    summary = (
        f"TTS 回声下近端打断：barge_in.candidate 音频延迟 "
        f"{barge['barge_in_audio_ms']:.0f}ms（投影 "
        f"{barge['projected_e2e_ms']:.0f}ms）；turn.final 音频延迟 "
        f"{turn['endpoint_audio_latency_ms']:.0f}ms + 终结计算 "
        f"{turn['finalize_call_ms']:.0f}ms = 预计端到端 "
        f"{turn['projected_e2e_ms']:.0f}ms"
    )
    return metrics, summary


def check_silence_short_noise() -> Tuple[Dict[str, Any], str]:
    import numpy as np

    s1 = _load_sample("speaker1_a_cn_16k.wav")
    burst = s1[32000 : 32000 + int(0.15 * SAMPLE_RATE)]  # 150 ms speech burst
    mic = _align(
        np.concatenate(
            [
                np.zeros(int(2.0 * SAMPLE_RATE), dtype=np.float32),
                burst,
                np.zeros(int(2.4 * SAMPLE_RATE), dtype=np.float32),
            ]
        )
    )
    engine = _build_engine(enroll=False)
    session = _stream_session(engine, mic, wait_timeout=5.0)
    finals = _entries_of(session, "turn.final")
    discarded = _entries_of(session, "utterance.discarded")
    assert not finals, f"short burst triggered {len(finals)} turn.final"
    metrics = _base_metrics(session)
    metrics.update(
        {
            "speech_segments": [],
            "burst_len_ms": 150,
            "discarded": [
                {
                    "utterance_id": entry["data"].get("utt_id"),
                    "reason": entry["data"].get("reason"),
                }
                for entry in discarded
            ],
        }
    )
    summary = (
        f"2s 静音 + 150ms 短促语音 + 2.4s 静音：turn.final=0，"
        f"utterance.discarded={len(discarded)}，无 ASR/路由误触发，"
        f"main_rtf={metrics['main_rtf']:.3f}"
    )
    return metrics, summary


CHECKS: Dict[str, Callable[[], Tuple[Dict[str, Any], str]]] = {
    "single_short": check_single_short,
    "multi_turn": check_multi_turn,
    "overlap_enrolled_tse": check_overlap_enrolled_tse,
    "overlap_unknown_bss_async": check_overlap_unknown_bss_async,
    "tts_echo_barge_in": check_tts_echo_barge_in,
    "silence_short_noise": check_silence_short_noise,
}


# ---------------------------------------------------------------------------
# Worker / orchestrator
# ---------------------------------------------------------------------------
def _worker(name: str) -> int:
    for key, value in OFFLINE_ENV.items():
        os.environ[key] = value
    started = time.time()
    result: Dict[str, Any] = {"name": name}
    try:
        metrics, summary = CHECKS[name]()
        result.update(
            {
                "status": "passed",
                "elapsed_s": round(time.time() - started, 2),
                "peak_rss_mb": _rms_mb(),
                "metrics": metrics,
                "summary": summary,
            }
        )
        code = 0
    except Exception as exc:  # pragma: no cover - failure path
        traceback.print_exc()
        result.update(
            {
                "status": "failed",
                "elapsed_s": round(time.time() - started, 2),
                "peak_rss_mb": _rms_mb(),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        code = 1
    print(f"\n{RESULT_PREFIX}{json.dumps(result, ensure_ascii=False)}", flush=True)
    return code


def _environment_info() -> Dict[str, Any]:
    import importlib.metadata as metadata

    versions: Dict[str, Optional[str]] = {}
    for name in (
        "torch",
        "torchaudio",
        "transformers",
        "funasr",
        "modelscope",
        "onnxruntime",
        "kaldi-native-fbank",
        "numpy",
        "soundfile",
    ):
        try:
            versions[name] = metadata.version(name)
        except Exception:
            versions[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "versions": versions,
    }


def _engine_config_dict() -> Dict[str, Any]:
    cfg = dataclasses.asdict(_engine_config())
    return {key: (list(value) if isinstance(value, tuple) else value) for key, value in cfg.items()}


def _parse_worker(stdout: str) -> Optional[Dict[str, Any]]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            try:
                return json.loads(line[len(RESULT_PREFIX) :])
            except json.JSONDecodeError:
                return None
    return None


def run_scenarios(names: List[str]) -> Dict[str, Any]:
    env = os.environ.copy()
    env.update(OFFLINE_ENV)
    results: Dict[str, Any] = {}
    for name in names:
        print(f"[run] {name} ...", flush=True)
        started = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", name],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=TIMEOUTS.get(name, 180),
            )
            parsed = _parse_worker(proc.stdout)
            if parsed is None:
                parsed = {
                    "name": name,
                    "status": "failed",
                    "elapsed_s": round(time.time() - started, 2),
                    "error": (
                        f"worker exited {proc.returncode} without result; "
                        f"stderr tail: {proc.stderr[-800:]}"
                    ),
                }
            elif proc.returncode != 0 and parsed.get("status") == "passed":
                parsed["status"] = "failed"
                parsed["error"] = f"worker exited {proc.returncode}"
        except subprocess.TimeoutExpired:
            parsed = {
                "name": name,
                "status": "failed",
                "elapsed_s": round(time.time() - started, 2),
                "error": f"timeout after {TIMEOUTS.get(name, 180)}s",
            }
        results[name] = parsed
        status = parsed.get("status")
        elapsed = parsed.get("elapsed_s", 0)
        detail = parsed.get("summary") or parsed.get("error", "")
        print(f"[{status}] {name} ({elapsed}s) {detail}", flush=True)
    return results


def _aggregate(results: Dict[str, Any]) -> Dict[str, Any]:
    turns: List[Dict[str, Any]] = []
    barge: List[Dict[str, Any]] = []
    rtf: List[float] = []
    for result in results.values():
        if result.get("status") != "passed":
            continue
        metrics = result.get("metrics", {})
        turns.extend(metrics.get("turns", []))
        if metrics.get("barge_in"):
            barge.append(metrics["barge_in"])
        if isinstance(metrics.get("main_rtf"), (int, float)):
            rtf.append(float(metrics["main_rtf"]))
    return {
        "turn_count": len(turns),
        "turn_endpoint_audio_latency_ms": {
            "min": round(min((t["endpoint_audio_latency_ms"] for t in turns), default=0.0), 1),
            "max": round(max((t["endpoint_audio_latency_ms"] for t in turns), default=0.0), 1),
        },
        "turn_finalize_call_ms": {
            "min": round(min((t["finalize_call_ms"] for t in turns), default=0.0), 1),
            "max": round(max((t["finalize_call_ms"] for t in turns), default=0.0), 1),
        },
        "turn_projected_e2e_ms": {
            "min": round(min((t["projected_e2e_ms"] for t in turns), default=0.0), 1),
            "max": round(max((t["projected_e2e_ms"] for t in turns), default=0.0), 1),
        },
        "barge_in_audio_ms": (
            round(barge[0]["barge_in_audio_ms"], 1) if barge else None
        ),
        "barge_in_projected_ms": (
            round(barge[0]["projected_e2e_ms"], 1) if barge else None
        ),
        "main_rtf_max": round(max(rtf), 4) if rtf else None,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=ORDER, help=argparse.SUPPRESS)
    parser.add_argument(
        "--only",
        default="all",
        help="all, comma-separated scenarios, or one of: " + ", ".join(ORDER),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    if args.worker:
        return _worker(args.worker)

    if args.only == "all":
        names = list(ORDER)
    else:
        names = [item.strip() for item in args.only.split(",") if item.strip()]
        unknown = [name for name in names if name not in CHECKS]
        if unknown:
            parser.error(f"unknown scenario(s): {', '.join(unknown)}")
        names = [name for name in ORDER if name in names]

    output = args.output.expanduser().resolve()
    existing: Dict[str, Any] = {}
    if output.is_file():
        try:
            existing = json.loads(output.read_text()).get("results", {})
        except Exception:
            existing = {}
    results = dict(existing) if args.only != "all" else {}
    results.update(run_scenarios(names))

    passed = bool(results) and all(
        item.get("status") == "passed" for item in results.values()
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verification_scope": (
            "CPU 本地真实权重端到端说话场景实测（含冷启动、真实模型推理）；"
            "不代表 GPU/真机时延、准确率或发布门禁验收"
        ),
        "latency_definitions": LATENCY_DEFINITIONS,
        "environment": _environment_info(),
        "offline_env": OFFLINE_ENV,
        "engine_config": _engine_config_dict(),
        "scenarios_run": names,
        "aggregate": _aggregate(results),
        "results": results,
        "passed": passed,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    total = len(results)
    ok = sum(1 for item in results.values() if item.get("status") == "passed")
    print(
        f"\n[总结] {ok}/{total} 个场景通过；结果已写入 {output}",
        flush=True,
    )
    print(
        "[边界] 以上为 CPU 本地真实权重端到端场景实测；GPU/真机延时与发布门禁仍 pending。",
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
