#!/usr/bin/env python3
"""Streaming throughput benchmark on the GPU-less simulation backends.

Measures main-path processing time per case (all ``process_chunk`` calls) and
writes ``artifacts/benchmark.json``. Results describe ONLY the simulation
backends on the current CPU and must not be presented as real-model latency.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rvi import EngineConfig, VoiceInputEngine, VoiceprintRegistry  # noqa: E402
from rvi.backends.aec import LoopbackAec  # noqa: E402
from rvi.backends.sim import (  # noqa: E402
    ScriptedAsrBackend,
    ScriptedDiarizationBackend,
    SpectralBssBackend,
    SpectralTseBackend,
    SpectralVoiceprintBackend,
    place_voice,
    synth_voice,
)
from rvi.backends.vad import EnergyVadBackend  # noqa: E402

SR = 16000
ARTIFACTS = ROOT / "artifacts"
CHUNK_SAMPLES = 320  # 20 ms
REPEATS = 3


def ms(value: float) -> int:
    return int(round(value * SR / 1000.0))


class SlowBss:
    """Wrap a BSS backend with an artificial delay to mimic a slow model."""

    def __init__(self, inner, delay_seconds: float = 0.2) -> None:
        self.inner = inner
        self.delay_seconds = delay_seconds
        self.jobs = 0

    def separate(self, audio, sample_rate=SR, max_sources=2):
        self.jobs += 1
        time.sleep(self.delay_seconds)
        return self.inner.separate(audio, sample_rate=sample_rate, max_sources=max_sources)


def make_engine(
    *,
    diar_script: Sequence[Tuple[float, float, int]] = (),
    asr_script: Sequence[object] = (),
    enroll: Sequence[Tuple[str, str]] = (),
    tse=None,
    bss=None,
) -> Tuple[VoiceInputEngine, ScriptedAsrBackend]:
    cfg = EngineConfig()
    vp = SpectralVoiceprintBackend()
    registry = VoiceprintRegistry(
        backend=vp,
        sample_rate=cfg.sample_rate,
        min_enroll_ms=cfg.voiceprint_min_enroll_ms,
        min_rms=cfg.voiceprint_min_rms,
        min_score=cfg.identity_min_score,
        min_margin=cfg.identity_min_margin,
    )
    for speaker_id, voice in enroll:
        registry.enroll(speaker_id, synth_voice(voice, 2200, SR))
    asr = ScriptedAsrBackend(asr_script)
    engine = VoiceInputEngine(
        cfg,
        aec=LoopbackAec(),
        vad=EnergyVadBackend(),
        diarization=ScriptedDiarizationBackend(diar_script),
        asr=asr,
        voiceprint=vp,
        tse=tse,
        bss=bss,
        registry=registry,
    )
    return engine, asr


# ---------------------------------------------------------------------------
# Case builders: each returns a fresh engine + audio + expected event counts.
# ---------------------------------------------------------------------------
def build_single_speaker_10s():
    mic = np.zeros(ms(10000), dtype=np.float32)
    place_voice(mic, "alice", 500, 2000)
    place_voice(mic, "alice", 3500, 5000)
    place_voice(mic, "alice", 6500, 8500)
    engine, _ = make_engine(
        diar_script=[(500, 2100, 0), (3500, 5100, 0), (6500, 8600, 0)],
        asr_script=[
            ("alice", 0, 2500, "小伴，今天天气怎么样", "zh", "neutral", ()),
            ("alice", 3300, 5500, "那明天呢", "zh", "neutral", ()),
            ("alice", 6300, 9000, "嗯", "zh", "neutral", ()),
        ],
        enroll=[("alice", "alice")],
    )
    return engine, mic, None, None, {"speech.started": 3, "turn.final": 3}


def build_overlap_tse_5s():
    mic = np.zeros(ms(5000), dtype=np.float32)
    place_voice(mic, "alice", 200, 1800)
    place_voice(mic, "bob", 800, 1600)
    place_voice(mic, "alice", 2800, 4400)
    place_voice(mic, "bob", 3400, 4200)
    engine, _ = make_engine(
        diar_script=[
            (200, 800, 0),
            (800, 1600, 0),
            (800, 1600, 1),
            (1600, 1900, 0),
            (2800, 3400, 0),
            (3400, 4200, 0),
            (3400, 4200, 1),
            (4200, 4500, 0),
        ],
        asr_script=[
            ("alice", 0, 2500, "小伴，帮我查一下天气", "zh", "neutral", ()),
            ("bob", 700, 1700, "我也想知道", "zh", "neutral", ()),
            ("alice", 2500, 5000, "那明天呢", "zh", "neutral", ()),
            ("bob", 3300, 4300, "我也想知道", "zh", "neutral", ()),
        ],
        enroll=[("alice", "alice")],
        tse=SpectralTseBackend(),
        bss=SpectralBssBackend(),
    )
    return engine, mic, None, None, {"speech.started": 2, "turn.final": 2}


def build_unknown_overlap_bss_async():
    mic = np.zeros(ms(2500), dtype=np.float32)
    place_voice(mic, "carol", 200, 1800)
    place_voice(mic, "dave", 300, 1700)
    engine, _ = make_engine(
        diar_script=[(200, 1800, 0), (300, 1700, 1)],
        asr_script=[
            ("carol", 0, 2000, "我是卡罗尔", "zh", "neutral", ()),
            ("dave", 0, 2000, "我是戴夫", "zh", "neutral", ()),
        ],
        tse=SpectralTseBackend(),
        bss=SlowBss(SpectralBssBackend(), delay_seconds=0.2),
    )
    return (
        engine,
        mic,
        None,
        None,
        {
            "speech.started": 1,
            "turn.final": 1,
            "turn.revision": 1,
        },
    )


def build_tts_echo_only_10s():
    n = ms(10000)
    ref = np.zeros(n, dtype=np.float32)
    place_voice(ref, "robot", 0, 10000, amplitude=0.25)
    mic = (0.8 * ref).astype(np.float32)
    engine, _ = make_engine(
        diar_script=[(0, 10000, 0)],
        asr_script=[("alice", 0, 10000, "不该出现", "zh", "neutral", ())],
    )
    return engine, mic, ref, (lambda _pos: True), {}


def build_near_end_barge_in_3s():
    n = ms(3000)
    ref = np.zeros(n, dtype=np.float32)
    place_voice(ref, "robot", 0, 3000, amplitude=0.25)
    near = np.zeros(n, dtype=np.float32)
    place_voice(near, "alice", 800, 2400, amplitude=0.25)
    mic = (0.4 * ref + near).astype(np.float32)
    engine, _ = make_engine(
        diar_script=[(0, 3000, 0)],
        asr_script=[("alice", 0, 3000, "小伴你好", "zh", "happy", ())],
    )
    return (
        engine,
        mic,
        ref,
        (lambda _pos: True),
        {
            "speech.started": 1,
            "barge_in.candidate": 1,
            "turn.final": 1,
        },
    )


CASES: Dict[str, Callable[[], Tuple[VoiceInputEngine, np.ndarray, Optional[np.ndarray], Optional[Callable[[int], bool]], dict]]] = {
    "single_speaker_10s": build_single_speaker_10s,
    "overlap_tse_5s": build_overlap_tse_5s,
    "unknown_overlap_bss_async_2p5s": build_unknown_overlap_bss_async,
    "tts_echo_only_10s": build_tts_echo_only_10s,
    "near_end_barge_in_3s": build_near_end_barge_in_3s,
}


def run_once(build) -> dict:
    engine, mic, ref, tts_fn, expected = build()
    chunk_seconds: List[float] = []
    events: List[object] = []
    pos = 0
    while pos < mic.size:
        stop = min(pos + CHUNK_SAMPLES, mic.size)
        ref_chunk = None if ref is None else ref[pos:stop]
        tts_value = None if tts_fn is None else bool(tts_fn(pos))
        t0 = time.perf_counter()
        events.extend(engine.process_chunk(mic[pos:stop], ref_chunk, tts_value))
        chunk_seconds.append(time.perf_counter() - t0)
        pos = stop

    t_wait = time.perf_counter()
    events.extend(engine.wait_async(timeout=5.0))
    events.extend(engine.close())
    wait_seconds = time.perf_counter() - t_wait

    counts: Dict[str, int] = {}
    for event in events:
        etype = str(getattr(event, "type", "unknown"))
        counts[etype] = counts.get(etype, 0) + 1
    if counts != expected:
        raise AssertionError(f"unexpected events: got {counts}, expected {expected}")

    audio_seconds = mic.size / float(SR)
    main_seconds = float(sum(chunk_seconds))
    chunk_ms = np.asarray(chunk_seconds, dtype=np.float64) * 1000.0
    metrics = engine.metrics.snapshot()
    return {
        "audio_seconds": audio_seconds,
        "chunks": len(chunk_seconds),
        "main_seconds": main_seconds,
        "main_rtf": main_seconds / audio_seconds,
        "total_rtf": (main_seconds + wait_seconds) / audio_seconds,
        "wait_async_seconds": wait_seconds,
        "chunk_ms_p50": float(np.percentile(chunk_ms, 50)),
        "chunk_ms_p95": float(np.percentile(chunk_ms, 95)),
        "chunk_ms_max": float(chunk_ms.max()),
        "event_counts": counts,
        "metrics": {
            "utterances_finalized": int(metrics["utterances_finalized"]),
            "utterances_discarded": int(metrics["utterances_discarded"]),
            "overlap_utterances": int(metrics["overlap_utterances"]),
            "raw_routes": int(metrics["raw_routes"]),
            "tse_routes": int(metrics["tse_routes"]),
            "bss_deferred_jobs": int(metrics["bss_deferred_jobs"]),
            "bss_revisions_emitted": int(metrics["bss_revisions_emitted"]),
            "barge_in_candidates": int(metrics["barge_in_candidates"]),
            "echo_suppressed_frames": int(metrics["echo_suppressed_frames"]),
        },
    }


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "sample_rate": SR,
            "chunk_ms": CHUNK_SAMPLES * 1000 // SR,
            "repeats": REPEATS,
            "backends": "simulation (LoopbackAec, EnergyVad, ScriptedDiarization, SpectralVoiceprint/TSE/BSS, ScriptedAsr)",
            "disclaimer": "仿真后端在无 GPU 环境的编排吞吐测试，不代表真实模型推理时延/精度",
        },
        "cases": {},
    }
    results: Dict[str, dict] = {}
    for name, build in CASES.items():
        runs = [run_once(build) for _ in range(REPEATS)]
        main_rtfs = [r["main_rtf"] for r in runs]
        total_rtfs = [r["total_rtf"] for r in runs]
        last = runs[-1]
        case = {
            "audio_seconds": last["audio_seconds"],
            "chunks": last["chunks"],
            "main_seconds_mean": float(np.mean([r["main_seconds"] for r in runs])),
            "main_rtf_mean": float(np.mean(main_rtfs)),
            "main_rtf_min": float(np.min(main_rtfs)),
            "main_rtf_max": float(np.max(main_rtfs)),
            "total_rtf_mean": float(np.mean(total_rtfs)),
            "wait_async_seconds_mean": float(np.mean([r["wait_async_seconds"] for r in runs])),
            "chunk_ms_p50_mean": float(np.mean([r["chunk_ms_p50"] for r in runs])),
            "chunk_ms_p95_mean": float(np.mean([r["chunk_ms_p95"] for r in runs])),
            "chunk_ms_max": float(np.max([r["chunk_ms_max"] for r in runs])),
            "event_counts": last["event_counts"],
            "metrics": last["metrics"],
        }
        results[name] = case
        report["cases"][name] = case  # type: ignore[index]
        print(
            f"[OK] {name}: audio={case['audio_seconds']:.1f}s "
            f"main_rtf_mean={case['main_rtf_mean']:.4f} "
            f"total_rtf_mean={case['total_rtf_mean']:.4f} "
            f"p95_chunk_ms={case['chunk_ms_p95_mean']:.3f} "
            f"wait_async_mean={case['wait_async_seconds_mean']:.3f}s"
        )

    max_main_rtf = max(c["main_rtf_mean"] for c in results.values())
    max_total_rtf = max(c["total_rtf_mean"] for c in results.values())
    bss_case = results["unknown_overlap_bss_async_2p5s"]
    bss_nonblocking = bool(
        bss_case["main_rtf_mean"] < 0.1
        and bss_case["wait_async_seconds_mean"] >= 0.15
        and bss_case["main_rtf_mean"] < bss_case["total_rtf_mean"]
    )
    summary = {
        "max_main_rtf_mean": max_main_rtf,
        "max_total_rtf_mean": max_total_rtf,
        "target_rtf_lt_1": bool(max_main_rtf < 1.0),
        "target_rtf_preferred_lt_0_5": bool(max_main_rtf < 0.5),
        "bss_nonblocking_verified": bss_nonblocking,
        "all_event_contracts_passed": True,
    }
    report["summary"] = summary  # type: ignore[index]
    out_path = ARTIFACTS / "benchmark.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"基准结果已写入 {out_path}")
    print(
        f"汇总：max_main_rtf_mean={max_main_rtf:.4f}, "
        f"max_total_rtf_mean={max_total_rtf:.4f}, bss_nonblocking={bss_nonblocking}"
    )
    return 0 if (summary["target_rtf_lt_1"] and bss_nonblocking) else 1


if __name__ == "__main__":
    raise SystemExit(main())
