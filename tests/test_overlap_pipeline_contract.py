"""Deterministic contract tests for the docs/15 overlap pipeline."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import SR, make_engine, ms, of_type, process_audio
from rvi.audio import rms
from rvi.backends.sim import (
    ScriptedAsrBackend,
    SpectralBssBackend,
    SpectralTseBackend,
    synth_voice,
    place_voice,
)
from rvi.config import EngineConfig
from rvi.core.executors import (
    TIMEOUT,
    AsrExecutor,
    AsrTask,
    SeparationScheduler,
    call_with_timeout,
)
from rvi.core.metrics import Metrics
from rvi.core.overlap import (
    ActiveSpeakerSet,
    ResidualBuilder,
    SpeakerRef,
    audio_active_ms,
    audio_rms,
)
from rvi.types import AsrResult, BssCapability, BssSource, TseCapability, TseTargetResult

VOICES = ("alice", "bob", "carol", "dave", "robot")


def _wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


# ---------------------------------------------------------------------------
# Import isolation: voice input core must not depend on the optional TTS pkg
# ---------------------------------------------------------------------------
def test_core_and_local_runtime_do_not_import_tts_or_melo() -> None:
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "import rvi\n"
        "import rvi.core\n"
        "import rvi.config\n"
        "import rvi.local_runtime\n"
        "bad = [m for m in sys.modules if m == 'rvi.tts' or "
        "m.startswith('rvi.tts.') or m == 'melo' or m.startswith('melo.')]\n"
        "assert not bad, bad\n"
    )
    env = os.environ.copy()
    pythonpath = str(root / "src")
    if env.get("PYTHONPATH"):
        pythonpath += os.pathsep + env["PYTHONPATH"]
    env["PYTHONPATH"] = pythonpath
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# ResidualBuilder / overlap value objects
# ---------------------------------------------------------------------------
def test_residual_builder_skips_invalid_and_subtracts_valid_in_order() -> None:
    clean = (
        synth_voice("alice", 400, SR) + synth_voice("bob", 400, SR)
    ).astype(np.float32)
    target = synth_voice("alice", 400, SR)
    targets = [
        ("bad_type", object()),
        ("errored", TseTargetResult("errored", audio=target, error="failed")),
        ("low_score", TseTargetResult("low_score", audio=target, score=0.2)),
        ("bad_len", TseTargetResult("bad_len", audio=target[:-1], score=0.9)),
        ("ok", TseTargetResult("ok", audio=target, score=0.9)),
    ]
    builder = ResidualBuilder(
        min_score=0.5, min_rms=1e-3, min_ms=50, sample_rate=SR
    )
    result = builder.build(clean, targets)
    assert result.canceled_keys == ("ok",)
    assert result.skipped_keys == ("bad_type", "errored", "low_score", "bad_len")
    np.testing.assert_allclose(
        result.residual, clean - target, atol=1e-6, rtol=1e-6
    )
    assert result.valid is True
    assert result.reason == "ok"
    assert result.rms == pytest.approx(audio_rms(result.residual), rel=1e-6)


def test_residual_builder_gain_modes_and_clipping() -> None:
    audio = synth_voice("alice", 300, SR)
    clean = (audio * 0.8).astype(np.float32)
    clipped = ResidualBuilder(
        gain_mode="unit",
        gain_min=0.1,
        gain_max=0.4,
        min_rms=1e-4,
        min_ms=10,
        sample_rate=SR,
    ).build(
        clean,
        [("t", TseTargetResult("t", audio=audio, score=1.0, cancel_gain=2.0))],
    )
    assert clipped.canceled_keys == ("t",)
    assert clipped.valid is True
    np.testing.assert_allclose(
        clipped.residual, clean - 0.4 * audio, atol=1e-6, rtol=1e-6
    )

    # Least-squares gain: clean = 2.5 * audio -> gain clipped to 2.0.
    ls_audio = synth_voice("bob", 300, SR)
    ls_clean = (ls_audio * 2.5).astype(np.float32)
    ls_result = ResidualBuilder(
        gain_mode="ls",
        gain_min=0.0,
        gain_max=2.0,
        min_rms=0.0,
        min_ms=0,
        sample_rate=SR,
    ).build(
        ls_clean,
        [("ls", TseTargetResult("ls", audio=ls_audio, score=1.0))],
    )
    assert ls_result.canceled_keys == ("ls",)
    assert ls_result.valid is True
    assert ls_result.residual.size == ls_clean.size


def test_residual_builder_reason_empty_too_short_no_tse_and_invalid() -> None:
    builder = ResidualBuilder(min_rms=1e-3, min_ms=50, sample_rate=SR)
    empty = builder.build(np.zeros(1600, dtype=np.float32), [])
    assert empty.valid is False and empty.reason == "empty"

    burst = np.zeros(1600, dtype=np.float32)
    burst[:160] = 0.1
    too_short = builder.build(burst, [])
    assert too_short.valid is False and too_short.reason == "too_short"

    clean = synth_voice("alice", 200, SR)
    no_tse = builder.build(clean, [])
    assert no_tse.valid is True
    assert no_tse.reason == "no_tse"
    assert no_tse.canceled_keys == () and no_tse.skipped_keys == ()

    invalid = builder.build(
        np.ones((2, 4), dtype=np.float32),
        [("x", TseTargetResult("x"))],
    )
    assert invalid.valid is False
    assert invalid.reason == "invalid"
    assert invalid.skipped_keys == ("x",)
    assert invalid.residual.size == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gain_mode": "bad"},
        {"min_score": 1.5},
        {"gain_min": 0.8, "gain_max": 0.2},
        {"min_rms": -1.0},
        {"min_ms": -1},
        {"sample_rate": 0},
        {"frame_ms": 0},
    ],
)
def test_residual_builder_rejects_invalid_parameters(kwargs) -> None:
    with pytest.raises(ValueError):
        ResidualBuilder(**kwargs)


def test_audio_helpers_and_speaker_ref_ordering() -> None:
    silent = np.zeros(1600, dtype=np.float32)
    assert audio_active_ms(silent, min_rms=1e-3, sample_rate=SR) == 0
    assert audio_active_ms(silent, min_rms=1e-3, sample_rate=SR, frame_ms=10) == 0
    voice = synth_voice("alice", 100, SR)
    assert audio_active_ms(voice, min_rms=1e-4, sample_rate=SR) >= 90
    assert audio_rms(voice) == pytest.approx(rms(voice))

    r_unknown = SpeakerRef(
        key="slot:1", slot=1, label="unknown_2", is_dominant=True
    )
    r_known = SpeakerRef(
        key="alice",
        slot=0,
        speaker_id="alice",
        voiceprint_confirmed=True,
        identity_confidence=0.9,
        active_ms=600,
        prob_sum=1.0,
    )
    assert r_known.display_id == "alice"
    assert r_unknown.display_id == "unknown_2"
    assert r_unknown.sort_key < r_known.sort_key
    active = ActiveSpeakerSet(
        speakers=(r_unknown, r_known), detected=2, dominant_slot=1
    )
    assert active.known_count == 1
    assert active.by_slot(0) is r_known
    assert active.by_slot(1) is r_unknown
    assert active.by_slot(99) is None


# ---------------------------------------------------------------------------
# Executors
# ---------------------------------------------------------------------------
def test_call_with_timeout_value_error_and_late_once() -> None:
    assert call_with_timeout(lambda: 42, 1.0) == 42
    with pytest.raises(ValueError):
        call_with_timeout(lambda: (_ for _ in ()).throw(ValueError("x")), 1.0)

    called = []
    assert call_with_timeout(lambda: called.append(1), 0.0) is TIMEOUT
    assert called == []

    started = threading.Event()
    release = threading.Event()
    late: list = []

    def slow():
        started.set()
        release.wait(2.0)
        return "late"

    outcome = call_with_timeout(slow, 0.05, on_late=lambda: late.append(1))
    assert outcome is TIMEOUT
    assert started.wait(1.0)
    assert late == []
    release.set()
    assert _wait_for(lambda: len(late) == 1)
    time.sleep(0.03)
    assert late == [1]


def _audio(n: int = 160) -> np.ndarray:
    return synth_voice("alice", max(1, int(round(n * 1000 / SR))), SR)[:n]


class _ScriptedAsr:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls: list = []

    def transcribe(self, audio, start_sample, end_sample, sample_rate=SR):
        self.calls.append((start_sample, end_sample, sample_rate))
        item = self.outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def test_asr_executor_success_error_cancel_and_validation() -> None:
    backend = _ScriptedAsr([AsrResult("hello"), RuntimeError("boom")])
    metrics = Metrics()
    executor = AsrExecutor(backend, max_concurrency=1, metrics=metrics)
    try:
        t_ok = executor.submit(_audio(), 0, 160, kind="tse")
        out_ok = executor.wait(t_ok, 1.0)
        assert out_ok.status == "ok"
        assert out_ok.result is not None and out_ok.result.text == "hello"

        t_err = executor.submit(_audio(), 0, 160, kind="bss")
        out_err = executor.wait(t_err, 1.0)
        assert out_err.status == "error"
        assert "boom" in (out_err.error or "")
        snap = metrics.snapshot()
        assert snap["asr_requests"] == 2
        assert snap["asr_errors"] == 1

        with pytest.raises(ValueError):
            executor.submit(np.zeros(0, dtype=np.float32), 0, 1)
        with pytest.raises(ValueError):
            executor.submit(np.array([1.0, np.nan], dtype=np.float32), 0, 2)
    finally:
        executor.close()
    executor.close()  # idempotent
    with pytest.raises(RuntimeError):
        executor.submit(_audio(), 0, 160)

    with pytest.raises(ValueError):
        AsrExecutor(None)
    with pytest.raises(ValueError):
        AsrExecutor(backend, max_concurrency=0)


def test_asr_executor_timeout_counts_late_branch_drop() -> None:
    started = threading.Event()
    release = threading.Event()

    class BlockingAsr:
        def transcribe(self, audio, start_sample, end_sample, sample_rate=SR):
            started.set()
            release.wait(2.0)
            return AsrResult("late")

    metrics = Metrics()
    executor = AsrExecutor(BlockingAsr(), max_concurrency=1, metrics=metrics)
    try:
        task = executor.submit(_audio(), 0, 160, kind="tse")
        outcome = executor.wait(task, 0.05)
        assert outcome.status == "timeout"
        assert started.wait(1.0)
        release.set()
        assert task.done.wait(1.0)
        assert _wait_for(
            lambda: metrics.get("late_branch_results_dropped") == 1
        )
        assert metrics.get("asr_requests") == 1
    finally:
        executor.close()


def test_asr_executor_cancel_queued_task_selected_marks_cancelled() -> None:
    started = threading.Event()
    release = threading.Event()
    calls: list = []

    class FirstBlocks:
        def transcribe(self, audio, start_sample, end_sample, sample_rate=SR):
            calls.append((start_sample, end_sample))
            if len(calls) == 1:
                started.set()
                release.wait(2.0)
                return AsrResult("first")
            return AsrResult("second")

    executor = AsrExecutor(FirstBlocks(), max_concurrency=1)
    try:
        t1 = executor.submit(_audio(), 0, 160, kind="tse")
        assert started.wait(1.0)
        t2 = executor.submit(_audio(), 0, 160, kind="bss")
        executor.cancel(t2)
        release.set()
        out1 = executor.wait(t1, 1.0)
        out2 = executor.wait(t2, 1.0)
        assert out1.status == "ok"
        assert out1.result is not None and out1.result.text == "first"
        assert out2.status == "cancelled"
        assert calls == [(0, 160)]
    finally:
        executor.close()


def test_asr_task_complete_late_flag_is_single_shot() -> None:
    task = AsrTask(
        kind="tse",
        audio=_audio(),
        start_sample=0,
        end_sample=160,
        sample_rate=SR,
    )
    task.timed_out = True
    assert task.complete(AsrResult("x"), None) is True
    assert task.complete(AsrResult("y"), None) is False


def test_separation_scheduler_queue_drop_exception_isolation_and_close() -> None:
    processed: list = []
    dropped: list = []
    started = threading.Event()
    release = threading.Event()

    def worker(task) -> None:
        processed.append(task)
        if task == "block":
            started.set()
            release.wait(2.0)
        elif task == "boom":
            raise RuntimeError("worker failure")

    scheduler = SeparationScheduler(
        worker, max_queue_size=1, on_drop=dropped.append
    )
    assert scheduler.submit("block") is True
    assert started.wait(1.0)
    assert scheduler.submit("boom") is True
    assert scheduler.submit("drop") is False
    assert dropped == ["drop"]
    release.set()
    assert _wait_for(lambda: "boom" in processed)
    assert scheduler.submit("after") is True
    assert _wait_for(lambda: "after" in processed)
    scheduler.close(wait=True, timeout=2.0)
    assert scheduler.submit("closed") is False
    assert dropped[-1] == "closed"
    scheduler.close(wait=True, timeout=2.0)

    processed2: list = []
    dropped2: list = []
    started2 = threading.Event()
    release2 = threading.Event()

    def worker2(task) -> None:
        processed2.append(task)
        if task == "block":
            started2.set()
            release2.wait(2.0)

    scheduler2 = SeparationScheduler(
        worker2, max_queue_size=4, on_drop=dropped2.append
    )
    scheduler2.submit("block")
    assert started2.wait(1.0)
    scheduler2.submit("queued1")
    scheduler2.submit("queued2")
    scheduler2.close(wait=False)
    assert set(dropped2) == {"queued1", "queued2"}
    assert scheduler2.submit("post") is False
    release2.set()
    assert _wait_for(lambda: processed2 == ["block"])

    with pytest.raises(ValueError):
        SeparationScheduler(worker, max_queue_size=0)


# ---------------------------------------------------------------------------
# Engine overlap capability boundaries and convergence
# ---------------------------------------------------------------------------
def _five_unknown_overlap():
    mic = np.zeros(ms(2600), dtype=np.float32)
    for voice in VOICES:
        place_voice(mic, voice, 200, 1800)
    diar = [(200, 1800, slot) for slot in range(len(VOICES))]
    return mic, diar


class _FiveSourceBss:
    def __init__(self) -> None:
        self.calls = 0
        self.requested: list = []

    def capability(self) -> BssCapability:
        return BssCapability(max_sources=5)

    def separate(self, audio, sample_rate=16000, max_sources=2):
        self.calls += 1
        self.requested.append(max_sources)
        duration_ms = int(round(audio.size * 1000.0 / float(sample_rate)))
        return [
            BssSource(
                synth_voice(voice, duration_ms, sample_rate),
                confidence=1.0,
                source_id=f"src-{voice}",
            )
            for voice in VOICES[:max_sources]
        ]


def test_five_unknown_speakers_default_two_source_bss_is_explicitly_degraded() -> None:
    mic, diar = _five_unknown_overlap()
    engine, _, _ = make_engine(
        config=EngineConfig(),
        diar_script=diar,
        asr=ScriptedAsrBackend([], default_text="语音"),
        enroll=(),
        tse=None,
        bss=SpectralBssBackend(),
    )
    events = process_audio(engine, mic)
    events.extend(engine.wait_async(5.0))
    events.extend(engine.close())
    finals = of_type(events, "turn.final")
    assert len(finals) == 1
    final = finals[0]
    assert final.overlap is True
    assert final.source == "mixed"
    assert final.degraded is True
    assert final.route_reason == "overlap_residual_bss"
    assert final.missing_branches == ("bss",)
    assert len(final.segments) == 2
    assert [seg.speaker_id for seg in final.segments] == [
        "unknown_bss_1",
        "unknown_bss_2",
    ]
    assert all(seg.source == "bss" for seg in final.segments)
    assert final.uncovered_speakers == ("unknown_3", "unknown_4", "unknown_5")
    metrics = engine.metrics.snapshot()
    assert metrics["overlap_speakers_detected"] == 5
    assert metrics["overlap_speakers_covered"] == 2
    assert metrics["coverage_ratio"] == pytest.approx(0.4)
    assert metrics["bss_jobs"] == 1
    assert metrics["bss_input_is_residual"] == 1
    assert metrics["bss_sources_returned"] == 2
    assert metrics["bss_routes"] == 2
    assert metrics["asr_requests_bss"] == 2
    assert metrics["raw_fallbacks"] == 0


def test_five_unknown_speakers_five_source_fake_bss_covers_all() -> None:
    mic, diar = _five_unknown_overlap()
    fake_bss = _FiveSourceBss()
    engine, _, _ = make_engine(
        config=EngineConfig(bss_max_sources=5),
        diar_script=diar,
        asr=ScriptedAsrBackend([], default_text="语音"),
        enroll=(),
        tse=None,
        bss=fake_bss,
    )
    events = process_audio(engine, mic)
    events.extend(engine.wait_async(5.0))
    events.extend(engine.close())
    final = of_type(events, "turn.final")[0]
    assert fake_bss.calls == 1
    assert fake_bss.requested == [5]
    assert final.source == "mixed"
    assert final.route_reason == "overlap_residual_bss"
    assert final.degraded is False
    assert final.missing_branches == ()
    assert final.uncovered_speakers == ()
    assert len(final.segments) == 5
    assert {seg.speaker_id for seg in final.segments} == {
        f"unknown_bss_{i}" for i in range(1, 6)
    }
    assert all(seg.source == "bss" and seg.text == "语音" for seg in final.segments)
    metrics = engine.metrics.snapshot()
    assert metrics["coverage_ratio"] == pytest.approx(1.0)
    assert metrics["bss_sources_returned"] == 5
    assert metrics["bss_routes"] == 5
    assert metrics["asr_requests_bss"] == 5
    assert metrics["overlap_speakers_covered"] == 5


class _PerfectSplitTse:
    def __init__(self) -> None:
        self.calls = 0
        self.cues: list = []

    def capability(self) -> TseCapability:
        return TseCapability(max_targets=8)

    def extract(self, audio, target_cue, sample_rate=16000):
        self.calls += 1
        self.cues.append(np.asarray(target_cue, dtype=np.float32).copy())
        arr = np.asarray(audio, dtype=np.float32)
        return np.array(arr / float(len(VOICES)), dtype=np.float32)


class _BssMustNotRun:
    def __init__(self) -> None:
        self.calls = 0

    def capability(self) -> BssCapability:
        return BssCapability(max_sources=2)

    def separate(self, audio, sample_rate=16000, max_sources=2):
        self.calls += 1
        raise AssertionError("residual BSS must be skipped when residual is empty")


def test_five_known_tse_success_skips_bss_when_residual_empty() -> None:
    mic = np.zeros(ms(5600), dtype=np.float32)
    diar: list = []
    cursor = 200
    for slot, voice in enumerate(VOICES):
        place_voice(mic, voice, cursor, cursor + 650)
        diar.append((cursor, cursor + 650, slot))
        cursor += 650
    overlap_start = cursor
    overlap_end = overlap_start + 1000
    for slot, voice in enumerate(VOICES):
        place_voice(mic, voice, overlap_start, overlap_end)
        diar.append((overlap_start, overlap_end, slot))

    tse = _PerfectSplitTse()
    bss = _BssMustNotRun()
    engine, _, _ = make_engine(
        config=EngineConfig(),
        diar_script=diar,
        asr=ScriptedAsrBackend([], default_text="片段"),
        enroll=[(voice, voice) for voice in VOICES],
        tse=tse,
        bss=bss,
    )
    events = process_audio(engine, mic)
    events.extend(engine.wait_async(5.0))
    events.extend(engine.close())
    finals = of_type(events, "turn.final")
    assert len(finals) == 1
    final = finals[0]
    assert final.overlap is True
    assert final.source == "mixed"
    assert final.route_reason == "overlap_tse"
    assert final.degraded is False
    assert final.missing_branches == ()
    assert final.uncovered_speakers == ()
    assert final.revision == 1
    assert tse.calls == 5
    assert bss.calls == 0
    assert len(final.segments) == 5
    assert {seg.speaker_id for seg in final.segments} == set(VOICES)
    assert all(seg.source == "tse" and seg.text == "片段" for seg in final.segments)
    metrics = engine.metrics.snapshot()
    assert metrics["tse_targets_requested"] == 5
    assert metrics["tse_targets_succeeded"] == 5
    assert metrics["tse_residual_targets_subtracted"] == 5
    assert metrics["residual_empty"] == 1
    assert metrics["bss_skipped_residual_empty"] == 1
    assert metrics["bss_jobs"] == 0
    assert metrics["asr_requests_tse"] == 5
    assert metrics["asr_requests_bss"] == 0
    assert metrics["coverage_ratio"] == pytest.approx(1.0)


class _AliceAndBobBss:
    def __init__(self) -> None:
        self.calls = 0

    def separate(self, audio, sample_rate=16000, max_sources=2):
        self.calls += 1
        duration_ms = int(round(audio.size * 1000.0 / float(sample_rate)))
        return [
            BssSource(synth_voice("alice", duration_ms, sample_rate), confidence=0.95),
            BssSource(synth_voice("bob", duration_ms, sample_rate), confidence=0.8),
        ]


def test_bss_known_leakage_is_dropped_after_tse_but_still_asr_processed() -> None:
    mic = np.zeros(ms(3000), dtype=np.float32)
    place_voice(mic, "alice", 200, 1800)
    place_voice(mic, "bob", 800, 1600)
    diar = [
        (200, 800, 0),
        (800, 1600, 0),
        (800, 1600, 1),
        (1600, 1900, 0),
    ]
    asr_script = [
        ("alice", 0, 2400, "小伴，帮我查一下天气"),
        ("bob", 700, 1700, "我也想知道"),
    ]
    engine, asr, _ = make_engine(
        diar_script=diar,
        asr_script=asr_script,
        enroll=[("alice", "alice")],
        tse=SpectralTseBackend(),
        bss=_AliceAndBobBss(),
    )
    events = process_audio(engine, mic)
    events.extend(engine.wait_async(5.0))
    events.extend(engine.close())
    final = of_type(events, "turn.final")[0]
    assert final.source == "mixed"
    assert final.route_reason == "overlap_tse_residual_bss"
    assert final.degraded is False
    assert final.uncovered_speakers == ()
    assert final.missing_branches == ()
    assert [(seg.speaker_id, seg.source) for seg in final.segments] == [
        ("alice", "tse"),
        ("unknown_bss_2", "bss"),
    ]
    metrics = engine.metrics.snapshot()
    assert metrics["bss_known_leakage"] == 1
    assert metrics["bss_routes"] == 1
    assert metrics["tse_routes"] == 1
    assert metrics["asr_requests_tse"] == 1
    assert metrics["asr_requests_bss"] == 2
    assert metrics["asr_requests"] == 3
    assert len(asr.calls) == 3


class _TimeoutTse:
    def __init__(self) -> None:
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls = 0

    def extract(self, audio, target_cue, sample_rate=16000):
        self.calls += 1
        self.started.set()
        self.release.wait(2.0)
        return np.asarray(audio, dtype=np.float32) * 0.0 + 0.01

    def capability(self) -> TseCapability:
        return TseCapability(max_targets=8)


def test_tse_timeout_late_result_counts_late_drop_and_bss_fallback_runs() -> None:
    mic = np.zeros(ms(3000), dtype=np.float32)
    place_voice(mic, "alice", 200, 1800)
    place_voice(mic, "bob", 800, 1600)
    diar = [
        (200, 800, 0),
        (800, 1600, 0),
        (800, 1600, 1),
        (1600, 1900, 0),
    ]
    asr_script = [
        ("alice", 0, 2400, "小伴，帮我查一下天气"),
        ("bob", 700, 1700, "我也想知道"),
    ]
    slow_tse = _TimeoutTse()
    cfg = EngineConfig(
        tse_target_timeout_ms=50,
        overlap_join_timeout_ms=2000,
        asr_task_timeout_ms=1000,
    )
    engine, _, _ = make_engine(
        config=cfg,
        diar_script=diar,
        asr_script=asr_script,
        enroll=[("alice", "alice")],
        tse=slow_tse,
        bss=SpectralBssBackend(),
    )
    events = process_audio(engine, mic)
    events.extend(engine.wait_async(5.0))
    events.extend(engine.close())
    final = of_type(events, "turn.final")[0]
    assert slow_tse.calls == 1
    assert slow_tse.started.is_set()
    assert final.degraded is True
    assert final.missing_branches == ("tse",)
    assert final.source == "mixed"
    assert final.route_reason == "overlap_residual_bss"
    assert any(seg.speaker_id == "alice" and seg.source == "bss" for seg in final.segments)
    metrics = engine.metrics.snapshot()
    assert metrics["tse_target_failures"] == 1
    assert metrics["overlap_branch_timeouts"] >= 1
    slow_tse.release.set()
    assert _wait_for(
        lambda: engine.metrics.get("late_branch_results_dropped") >= 1
    )
    assert engine.metrics.get("late_branch_results_dropped") >= 1


class _ImmediateFailAsr:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, audio, start_sample, end_sample, sample_rate=16000):
        self.calls += 1
        raise RuntimeError("asr failed")


class _BlockingBss:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def capability(self) -> BssCapability:
        return BssCapability(max_sources=2)

    def separate(self, audio, sample_rate=16000, max_sources=2):
        self.calls += 1
        self.started.set()
        self.release.wait(2.0)
        return []


def test_overlap_join_timeout_discards_without_segments_and_drops_late_bss() -> None:
    mic = np.zeros(ms(2500), dtype=np.float32)
    place_voice(mic, "alice", 200, 1800)
    place_voice(mic, "bob", 300, 1700)
    diar = [(200, 1800, 0), (300, 1700, 1)]
    blocking = _BlockingBss()
    cfg = EngineConfig(
        overlap_join_timeout_ms=80,
        tse_target_timeout_ms=80,
        asr_task_timeout_ms=100,
    )
    engine, _, _ = make_engine(
        config=cfg,
        diar_script=diar,
        asr=_ImmediateFailAsr(),
        enroll=(),
        tse=None,
        bss=blocking,
    )
    events = process_audio(engine, mic)
    events.extend(engine.wait_async(5.0))
    events.extend(engine.close())
    assert blocking.calls == 1
    assert blocking.started.is_set()
    discarded = of_type(events, "utterance.discarded")
    assert len(discarded) == 1
    assert discarded[0].reason == "overlap_join_timeout"
    assert of_type(events, "turn.final") == []
    metrics = engine.metrics.snapshot()
    assert metrics["utterances_discarded"] == 1
    assert metrics["overlap_branch_timeouts"] >= 1
    blocking.release.set()
    assert _wait_for(
        lambda: engine.metrics.get("late_branch_results_dropped") >= 1
    )
    assert engine.metrics.get("late_branch_results_dropped") >= 1
