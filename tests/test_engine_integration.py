"""End-to-end integration tests using deterministic simulation backends."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from conftest import SR, finish, make_engine, ms, of_type, process_audio
from rvi import EngineConfig, VoiceInputEngine
from rvi.audio import rms
from rvi.backends.aec import LoopbackAec
from rvi.backends.sim import (
    ScriptedAsrBackend,
    ScriptedDiarizationBackend,
    SpectralBssBackend,
    SpectralTseBackend,
    SpectralVoiceprintBackend,
    place_voice,
    synth_voice,
)
from rvi.backends.vad import EnergyVadBackend
from rvi.types import BssSource, VadFrame


# ---------------------------------------------------------------------------
# Scenario helpers / stubs
# ---------------------------------------------------------------------------
class FailingTse:
    def __init__(self) -> None:
        self.calls = 0

    def extract(self, audio, cue, sample_rate=16000):
        self.calls += 1
        raise RuntimeError("tse failed")


class RecordingTse:
    def __init__(self, inner=None) -> None:
        self.inner = inner or SpectralTseBackend()
        self.cues = []
        self.calls = 0

    def extract(self, audio, cue, sample_rate=16000):
        self.calls += 1
        self.cues.append(np.asarray(cue, dtype=np.float32).copy())
        return self.inner.extract(audio, cue, sample_rate)


class FailingBss:
    def separate(self, audio, sample_rate=16000, max_sources=2):
        raise RuntimeError("bss failed")


class SlowBss:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.calls = 0

    def separate(self, audio, sample_rate=16000, max_sources=2):
        self.calls += 1
        self.started.set()
        if not self.release.wait(5.0):
            raise RuntimeError("slow bss timed out")
        self.finished.set()
        return []


class OnlyAliceBss:
    def __init__(self) -> None:
        self.calls = 0

    def separate(self, audio, sample_rate=16000, max_sources=2):
        self.calls += 1
        duration_ms = int(round(audio.size * 1000.0 / float(sample_rate)))
        return [
            BssSource(
                synth_voice("alice", duration_ms, sample_rate), confidence=1.0
            )
        ]


class FailingAsr:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, audio, start_sample, end_sample, sample_rate=16000):
        self.calls += 1
        raise RuntimeError("asr failed")


class QueuedVad:
    def __init__(self) -> None:
        self.frames = []
        self.flush_calls = 0

    def process_frame(self, frame, start_sample, end_sample, echo_risk):
        is_speech = rms(frame) >= 0.01
        self.frames.append(VadFrame(start_sample, end_sample, is_speech, 0.0))
        return None

    def flush(self):
        out = list(self.frames)
        self.frames.clear()
        self.flush_calls += 1
        return out

    def reset(self):
        self.frames.clear()


class FlushFailDiar:
    def __init__(self, inner) -> None:
        self.inner = inner
        self.flush_calls = 0

    def process_chunk(self, audio, start_sample, is_final=False):
        return self.inner.process_chunk(audio, start_sample, is_final=is_final)

    def flush(self):
        self.flush_calls += 1
        raise RuntimeError("diar flush failed")

    def reset(self):
        self.inner.reset()


# ---------------------------------------------------------------------------
# 1. Single speaker multi-turn flow
# ---------------------------------------------------------------------------
def test_single_speaker_multi_turn_with_unenrolled_speaker() -> None:
    mic = np.zeros(ms(8500), dtype=np.float32)
    place_voice(mic, "alice", 300, 1800)
    place_voice(mic, "alice", 3000, 4000)
    place_voice(mic, "bob", 5200, 6200)
    place_voice(mic, "alice", 7200, 7700)
    diar_script = [
        (300, 1900, 0),
        (3000, 4100, 0),
        (5200, 6300, 1),
        (7200, 7800, 0),
    ]
    asr_script = [
        ("alice", 0, 2500, "小伴，今天天气怎么样"),
        ("alice", 2900, 4600, "那明天呢"),
        ("bob", 5000, 6800, "我也想问"),
        ("alice", 7000, 8000, "嗯"),
    ]
    engine, asr, _ = make_engine(
        diar_script=diar_script,
        asr_script=asr_script,
        enroll=[("alice", "alice")],
    )
    events = process_audio(engine, mic)
    finish(engine, events)

    starts = of_type(events, "speech.started")
    finals = of_type(events, "turn.final")
    assert len(starts) == 4
    assert len(finals) == 4
    assert [f.utt_id for f in finals] == ["utt_0001", "utt_0002", "utt_0003", "utt_0004"]

    f1, f2, f3, f4 = finals
    assert f1.text == "小伴，今天天气怎么样"
    assert f1.speaker_id == "alice" and f1.source == "raw"
    assert f1.overlap is False and f1.degraded is False
    assert f1.route_reason == "single_speaker"
    assert f1.revision == 1
    assert f1.identity_confidence > 0.9
    assert f1.start_sample == 0
    assert f1.speech_start_sample == ms(300)
    assert f1.speech_end_sample == ms(1800)
    assert f1.end_sample == ms(1900)
    assert len(f1.segments) == 1
    assert f1.segments[0].speaker_id == "alice"
    assert f1.segments[0].source == "raw"
    assert f1.segments[0].route_reason == "single_speaker"
    assert f1.segments[0].segment_id == "utt_0001:alice:raw"
    assert not hasattr(f1, "trigger_dialogue")
    assert not hasattr(f1, "floor_reason")
    assert not hasattr(engine, "floor")
    assert not hasattr(engine, "arbiter")

    assert f2.text == "那明天呢" and f2.speaker_id == "alice"
    assert f2.route_reason == "single_speaker"
    assert f2.start_sample == ms(2700) and f2.end_sample == ms(4100)

    assert f3.text == "我也想问" and f3.speaker_id == "unknown_2"
    assert f3.identity_confidence == 0.0
    assert f3.route_reason == "single_speaker"
    assert f3.segments[0].speaker_id == "unknown_2"
    assert f3.segments[0].text == "我也想问"

    assert f4.text == "嗯" and f4.speaker_id == "alice"
    assert f4.route_reason == "single_speaker"

    metrics = engine.metrics.snapshot()
    assert metrics["utterances_finalized"] == 4
    assert metrics["raw_routes"] == 4
    assert metrics["identities_resolved"] == 3
    assert metrics["identities_unknown"] == 1
    assert metrics["voiceprint_evidences"] >= 1
    assert len(asr.calls) == 4
    assert len(engine.tracks) == 2


# ---------------------------------------------------------------------------
# 2. Overlap routing: TSE with enrolled registry cue / self track cue
# ---------------------------------------------------------------------------
def _overlap_with_lead_in_audio() -> np.ndarray:
    mic = np.zeros(ms(3000), dtype=np.float32)
    place_voice(mic, "alice", 200, 1800)
    place_voice(mic, "bob", 800, 1600)
    return mic


def _overlap_with_lead_in_scripts():
    diar = [
        (200, 800, 0),
        (800, 1600, 0),
        (800, 1600, 1),
        (1600, 1900, 0),
    ]
    asr = [
        ("alice", 0, 2400, "小伴，帮我查一下天气"),
        ("bob", 700, 1700, "我也想知道"),
    ]
    return diar, asr


def test_overlap_known_enrolled_speaker_uses_tse_then_residual_bss() -> None:
    mic = _overlap_with_lead_in_audio()
    diar, asr_script = _overlap_with_lead_in_scripts()
    engine, asr, _ = make_engine(
        diar_script=diar,
        asr_script=asr_script,
        enroll=[("alice", "alice")],
        tse=SpectralTseBackend(),
        bss=SpectralBssBackend(),
    )
    events = process_audio(engine, mic)
    finish(engine, events)
    finals = of_type(events, "turn.final")
    assert len(finals) == 1
    f = finals[0]
    assert f.text == "小伴，帮我查一下天气"
    assert f.speaker_id == "alice"
    assert f.source == "mixed"
    assert f.degraded is False
    assert f.overlap is True
    assert f.overlap_ratio == pytest.approx(0.5, abs=1e-6)
    assert f.route_reason == "overlap_tse_residual_bss"
    assert f.revision == 1
    assert f.missing_branches == ()
    assert f.uncovered_speakers == ()
    assert [(s.speaker_id, s.source, s.text) for s in f.segments] == [
        ("alice", "tse", "小伴，帮我查一下天气"),
        ("unknown_bss_1", "bss", "我也想知道"),
    ]
    assert f.segments[0].route_reason == "overlap_tse_registry"
    assert f.segments[0].segment_id == "utt_0001:alice:tse"
    assert f.segments[1].route_reason == "bss_residual_unknown"
    assert f.identity_confidence > 0.9
    metrics = engine.metrics.snapshot()
    assert metrics["tse_routes"] == 1
    assert metrics["bss_routes"] == 1
    assert metrics["raw_routes"] == 0
    assert metrics["overlap_utterances"] == 1
    assert metrics["tse_targets_requested"] == 1
    assert metrics["tse_targets_succeeded"] == 1
    assert metrics["bss_jobs"] == 1
    assert metrics["bss_input_is_residual"] == 1
    assert metrics["asr_requests_tse"] == 1
    assert metrics["asr_requests_bss"] == 1
    assert metrics["asr_requests"] == 2
    assert len(asr.calls) == 2
    assert of_type(events, "turn.revision") == []


def test_overlap_without_registry_uses_residual_bss_for_unknown_speakers() -> None:
    mic = _overlap_with_lead_in_audio()
    diar, asr_script = _overlap_with_lead_in_scripts()
    engine, asr, _ = make_engine(
        diar_script=diar,
        asr_script=asr_script,
        enroll=(),
        tse=SpectralTseBackend(),
        bss=SpectralBssBackend(),
    )
    events = process_audio(engine, mic)
    finish(engine, events)
    final = of_type(events, "turn.final")[0]
    assert final.source == "mixed"
    assert final.degraded is False
    assert final.route_reason == "overlap_residual_bss"
    assert final.speaker_id == "unknown_bss_1"
    assert final.identity_confidence == 0.0
    assert final.text == "小伴，帮我查一下天气"
    assert final.revision == 1
    assert [(s.speaker_id, s.source, s.text) for s in final.segments] == [
        ("unknown_bss_1", "bss", "小伴，帮我查一下天气"),
        ("unknown_bss_2", "bss", "我也想知道"),
    ]
    metrics = engine.metrics.snapshot()
    assert metrics["tse_targets_requested"] == 0
    assert metrics["tse_routes"] == 0
    assert metrics["bss_routes"] == 2
    assert metrics["bss_jobs"] == 1
    assert metrics["bss_input_is_residual"] == 1
    assert metrics["asr_requests_bss"] == 2
    assert metrics["voiceprint_evidences"] >= 1
    assert metrics["identities_unknown"] == 2


def test_overlap_multi_enrolled_speakers_selects_target_voiceprint() -> None:
    mic = np.zeros(ms(3000), dtype=np.float32)
    place_voice(mic, "bob", 200, 1800)
    place_voice(mic, "alice", 800, 1600)
    diar = [
        (200, 800, 0),
        (800, 1600, 0),
        (800, 1600, 1),
        (1600, 1900, 0),
    ]
    asr_script = [("bob", 0, 2400, "小伴，帮我查一下天气")]
    recording = RecordingTse()
    engine, asr, _ = make_engine(
        diar_script=diar,
        asr_script=asr_script,
        enroll=[("alice", "alice"), ("bob", "bob")],
        tse=recording,
        bss=SpectralBssBackend(),
    )
    events = process_audio(engine, mic)
    finish(engine, events)
    final = of_type(events, "turn.final")[0]
    assert final.speaker_id == "bob"
    assert final.source == "tse"
    assert final.route_reason == "overlap_tse_registry"
    assert final.text == "小伴，帮我查一下天气"
    assert recording.calls == 1
    wp = SpectralVoiceprintBackend()
    bob_vec = wp.extract(synth_voice("bob", 1000))
    alice_vec = wp.extract(synth_voice("alice", 1000))
    cue = recording.cues[0]
    assert float(np.dot(cue, bob_vec)) > 0.99
    assert float(np.dot(cue, alice_vec)) < 0.5
    assert engine.registry.speaker_ids() == ["alice", "bob"]


def test_tse_selects_best_template_from_multi_voiceprint_speaker() -> None:
    mic = np.zeros(ms(3000), dtype=np.float32)
    place_voice(mic, "bob", 200, 1800)
    place_voice(mic, "alice", 800, 1600)
    diar = [
        (200, 800, 0),
        (800, 1600, 0),
        (800, 1600, 1),
        (1600, 1900, 0),
    ]
    asr_script = [(None, 0, 2400, "小伴，帮我查一下天气")]
    recording = RecordingTse()
    engine, asr, _ = make_engine(
        diar_script=diar,
        asr_script=asr_script,
        enroll=[("alice", "alice")],
        tse=recording,
        bss=SpectralBssBackend(),
    )
    updated = engine.enroll("alice", synth_voice("bob", 2000, SR))
    assert updated.count == 2 and len(updated.embeddings) == 2
    events = process_audio(engine, mic)
    finish(engine, events)
    final = of_type(events, "turn.final")[0]
    assert final.speaker_id == "alice"
    assert final.source == "tse"
    assert final.route_reason == "overlap_tse_registry"
    assert final.identity_confidence > 0.9
    assert final.text == "小伴，帮我查一下天气"
    assert recording.calls == 1
    wp = SpectralVoiceprintBackend()
    bob_vec = wp.extract(synth_voice("bob", 1000))
    alice_vec = wp.extract(synth_voice("alice", 1000))
    cue = recording.cues[0]
    assert float(np.dot(cue, bob_vec)) > 0.99
    assert float(np.dot(cue, alice_vec)) < 0.5


def test_tse_disabled_unknown_overlap_uses_residual_bss() -> None:
    mic = np.zeros(ms(2500), dtype=np.float32)
    place_voice(mic, "alice", 200, 1800)
    place_voice(mic, "bob", 300, 1700)
    diar = [(200, 1800, 0), (300, 1700, 1)]
    asr_script = [("alice", 0, 2000, "你好"), ("bob", 0, 2000, "我也在")]
    cfg = EngineConfig(tse_enabled=False)
    engine, asr, _ = make_engine(
        config=cfg,
        diar_script=diar,
        asr_script=asr_script,
        tse=SpectralTseBackend(),
        bss=SpectralBssBackend(),
    )
    events = process_audio(engine, mic)
    finish(engine, events)
    final = of_type(events, "turn.final")[0]
    assert final.source == "mixed"
    assert final.degraded is False
    assert final.overlap is True
    assert final.route_reason == "overlap_residual_bss"
    assert final.text == "你好"
    assert final.revision == 1
    assert final.missing_branches == ()
    assert [(s.speaker_id, s.text, s.source) for s in final.segments] == [
        ("unknown_bss_1", "你好", "bss"),
        ("unknown_bss_2", "我也在", "bss"),
    ]
    metrics = engine.metrics.snapshot()
    assert metrics["raw_routes"] == 0
    assert metrics["raw_fallbacks"] == 0
    assert metrics["tse_routes"] == 0
    assert metrics["tse_targets_requested"] == 0
    assert metrics["bss_routes"] == 2
    assert metrics["bss_jobs"] == 1
    assert metrics["bss_input_is_residual"] == 1
    assert of_type(events, "turn.revision") == []


# ---------------------------------------------------------------------------
# 3. Unknown overlap without cue -> RAW_DEGRADED + async BSS revision
# ---------------------------------------------------------------------------
def _no_cue_overlap_audio() -> np.ndarray:
    mic = np.zeros(ms(2500), dtype=np.float32)
    place_voice(mic, "alice", 200, 1800)
    place_voice(mic, "bob", 300, 1700)
    return mic


def test_unknown_overlap_without_cue_async_bss_single_final() -> None:
    mic = _no_cue_overlap_audio()
    diar = [(200, 1800, 0), (300, 1700, 1)]
    asr_script = [("alice", 0, 2000, "你好"), ("bob", 0, 2000, "我也在")]
    engine, asr, _ = make_engine(
        diar_script=diar,
        asr_script=asr_script,
        enroll=(),
        tse=SpectralTseBackend(),
        bss=SpectralBssBackend(),
    )
    events = process_audio(engine, mic)
    assert engine.pending_bss_jobs >= 0
    events.extend(engine.wait_async(5.0))
    events.extend(engine.close())

    finals = of_type(events, "turn.final")
    revisions = of_type(events, "turn.revision")
    assert len(finals) == 1 and revisions == []
    final = finals[0]
    assert final.source == "mixed"
    assert final.degraded is False
    assert final.overlap is True
    assert final.route_reason == "overlap_residual_bss"
    assert final.text == "你好"
    assert final.speaker_id == "unknown_bss_1"
    assert final.overlap_ratio > 0.5
    assert final.revision == 1
    assert final.missing_branches == ()
    assert final.uncovered_speakers == ()
    assert [(s.speaker_id, s.text, s.source) for s in final.segments] == [
        ("unknown_bss_1", "你好", "bss"),
        ("unknown_bss_2", "我也在", "bss"),
    ]
    assert [s.fallback for s in final.segments] == [False, False]
    assert [s.route_reason for s in final.segments] == [
        "bss_residual_unknown",
        "bss_residual_unknown",
    ]

    metrics = engine.metrics.snapshot()
    assert metrics["utterances_finalized"] == 1
    assert metrics["overlap_utterances"] == 1
    assert metrics["raw_routes"] == 0
    assert metrics["raw_fallbacks"] == 0
    assert metrics["bss_routes"] == 2
    assert metrics["bss_jobs"] == 1
    assert metrics["bss_input_is_residual"] == 1
    assert metrics["bss_known_leakage"] == 0
    assert metrics["bss_duplicate_speakers"] == 0
    assert metrics["asr_requests_bss"] == 2
    assert len(asr.calls) == 2  # all separated sources go through ASR
    for call in asr.calls:
        assert call["start_sample"] == final.start_sample
        assert call["end_sample"] == final.end_sample


# ---------------------------------------------------------------------------
# 4. TSE failure falls back to BSS
# ---------------------------------------------------------------------------
def test_tse_failure_feeds_residual_bss_and_recovers_known_speaker() -> None:
    mic = np.zeros(ms(3200), dtype=np.float32)
    place_voice(mic, "alice", 200, 1900)
    place_voice(mic, "bob", 900, 1700)
    diar = [
        (200, 900, 0),
        (900, 1700, 0),
        (900, 1700, 1),
        (1700, 2000, 0),
    ]
    asr_script = [
        ("alice", 0, 2400, "小伴你好"),
        ("bob", 800, 1800, "我也在"),
    ]
    bad_tse = FailingTse()
    engine, asr, _ = make_engine(
        diar_script=diar,
        asr_script=asr_script,
        enroll=[("alice", "alice")],
        tse=bad_tse,
        bss=SpectralBssBackend(),
    )
    events = process_audio(engine, mic)
    finish(engine, events)
    final = of_type(events, "turn.final")[0]
    assert bad_tse.calls == 1
    assert final.source == "mixed"
    assert final.degraded is True
    assert final.route_reason == "overlap_residual_bss"
    assert final.overlap is True
    assert final.speaker_id == "alice"
    assert final.text == "小伴你好"
    assert final.revision == 1
    assert final.missing_branches == ("tse",)
    assert final.uncovered_speakers == ()
    assert [(s.speaker_id, s.source, s.text) for s in final.segments] == [
        ("alice", "bss", "小伴你好"),
        ("unknown_bss_2", "bss", "我也在"),
    ]
    assert final.segments[0].fallback is True
    assert final.segments[0].route_reason == "bss_residual_recovery"
    assert final.segments[1].fallback is False
    assert final.segments[1].route_reason == "bss_residual_unknown"
    assert of_type(events, "turn.revision") == []
    metrics = engine.metrics.snapshot()
    assert metrics["tse_target_failures"] == 1
    assert metrics["tse_errors"] == 1
    assert metrics["tse_routes"] == 0
    assert metrics["raw_routes"] == 0
    assert metrics["raw_fallbacks"] == 0
    assert metrics["bss_jobs"] == 1
    assert metrics["bss_input_is_residual"] == 1
    assert metrics["bss_recovered_known"] == 1
    assert metrics["bss_routes"] == 2
    assert metrics["asr_requests_bss"] == 2
    assert len(asr.calls) == 2


# ---------------------------------------------------------------------------
# 5. TTS echo handling and barge-in
# ---------------------------------------------------------------------------
def test_tts_echo_only_with_reference_produces_no_transcript() -> None:
    n = ms(3000)
    ref = np.zeros(n, dtype=np.float32)
    place_voice(ref, "robot", 0, 3000, amplitude=0.25)
    mic = (0.8 * ref).astype(np.float32)
    engine, asr, _ = make_engine(
        diar_script=[(0, 3000, 0)],
        asr_script=[("alice", 0, 3000, "不该出现")],
    )
    events = process_audio(engine, mic, ref=ref, tts=True)
    finish(engine, events)
    assert of_type(events, "speech.started") == []
    assert of_type(events, "turn.final") == []
    assert events == []
    assert asr.calls == []
    metrics = engine.metrics.snapshot()
    assert metrics["chunks_processed"] == 150
    assert metrics["utterances_finalized"] == 0
    assert metrics["utterances_discarded"] == 0
    assert metrics["echo_suppressed_frames"] == 0


def test_tts_echo_risk_suppresses_residual_speech_frames() -> None:
    n = ms(3000)
    ref = np.zeros(n, dtype=np.float32)
    place_voice(ref, "robot", 0, 3000, amplitude=0.25)
    weak = np.zeros(n, dtype=np.float32)
    place_voice(weak, "alice", 0, 3000, amplitude=0.05)
    mic = (ref + weak).astype(np.float32)
    engine, asr, _ = make_engine(
        diar_script=[(0, 3000, 0)],
        asr_script=[("alice", 0, 3000, "不该出现")],
    )
    events = process_audio(engine, mic, ref=ref, tts=True)
    finish(engine, events)
    assert events == []
    assert asr.calls == []
    metrics = engine.metrics.snapshot()
    assert metrics["echo_suppressed_frames"] >= 295
    assert metrics["utterances_finalized"] == 0


def test_tts_near_end_barge_in_with_reference() -> None:
    n = ms(3000)
    ref = np.zeros(n, dtype=np.float32)
    place_voice(ref, "robot", 0, 3000, amplitude=0.25)
    near = np.zeros(n, dtype=np.float32)
    place_voice(near, "alice", 800, 2400, amplitude=0.25)
    mic = (0.4 * ref + near).astype(np.float32)
    engine, asr, _ = make_engine(
        diar_script=[(0, 3000, 0)],
        asr_script=[("alice", 0, 3000, "小伴你好")],
    )
    events = process_audio(engine, mic, ref=ref, tts=True)
    finish(engine, events)

    started = of_type(events, "speech.started")
    candidates = of_type(events, "barge_in.candidate")
    finals = of_type(events, "turn.final")
    assert len(started) == 1 and started[0].tts_active is True
    assert len(candidates) == 1
    assert candidates[0].utt_id == started[0].utt_id
    assert candidates[0].at_sample == ms(800)
    assert candidates[0].tts_active is True
    assert len(finals) == 1
    f = finals[0]
    assert f.text == "小伴你好"
    assert f.source == "raw"
    assert f.route_reason == "single_speaker"
    assert f.revision == 1
    assert f.speech_start_sample == ms(800)
    assert f.start_sample == ms(500)
    assert f.segments[0].source == "raw"
    assert f.segments[0].route_reason == "single_speaker"
    metrics = engine.metrics.snapshot()
    assert metrics["barge_in_candidates"] == 1
    assert metrics["utterances_finalized"] == 1


def test_no_reference_half_duplex_and_echo_tail_gate() -> None:
    mic = np.zeros(ms(3600), dtype=np.float32)
    place_voice(mic, "alice", 500, 1500)
    place_voice(mic, "alice", 2100, 3000)
    engine, asr, _ = make_engine(
        diar_script=[(500, 1600, 0), (2100, 3100, 0)],
        asr_script=[
            ("alice", 0, 2000, "回声期"),
            ("alice", 2000, 3200, "小伴我在"),
        ],
    )
    stop_sample = ms(2000)
    events = process_audio(engine, mic, tts=lambda pos: pos < stop_sample)
    finish(engine, events)

    started = of_type(events, "speech.started")
    finals = of_type(events, "turn.final")
    assert len(started) == 1 and started[0].tts_active is False
    assert of_type(events, "barge_in.candidate") == []
    assert len(finals) == 1
    f = finals[0]
    assert f.text == "小伴我在"
    assert f.speech_start_sample == ms(2200)  # first 100ms inside 200ms echo tail gated
    assert f.start_sample == ms(1900)  # pre-roll includes the gated onset
    assert f.route_reason == "single_speaker"
    assert f.revision == 1
    assert f.segments[0].source == "raw"
    metrics = engine.metrics.snapshot()
    assert metrics["barge_in_candidates"] == 0
    assert metrics["echo_suppressed_frames"] == 110
    assert len(asr.calls) == 1
    assert asr.calls[0]["start_sample"] == ms(1900)
    assert asr.calls[0]["end_sample"] == ms(3100)


# ---------------------------------------------------------------------------
# 6. Max utterance split / close flush
# ---------------------------------------------------------------------------
def test_long_utterance_forced_split_no_pre_roll_duplication() -> None:
    cfg = EngineConfig(max_utterance_ms=1000)
    mic = np.zeros(ms(3200), dtype=np.float32)
    place_voice(mic, "alice", 100, 2500)
    asr_script = [
        ("alice", 0, 1100, "第一段"),
        ("alice", 1100, 2100, "第二段"),
        ("alice", 2100, 2800, "第三段"),
    ]
    engine, asr, _ = make_engine(
        config=cfg,
        diar_script=[(100, 2600, 0)],
        asr_script=asr_script,
    )
    events = process_audio(engine, mic)
    finish(engine, events)
    finals = of_type(events, "turn.final")
    assert [f.text for f in finals] == ["第一段", "第二段", "第三段"]
    assert [f.start_sample for f in finals] == [0, ms(1100), ms(2100)]
    assert [f.speech_start_sample for f in finals] == [ms(100), ms(1100), ms(2100)]
    assert [f.end_sample for f in finals] == [ms(1100), ms(2100), ms(2600)]
    assert finals[1].start_sample == finals[0].end_sample
    assert finals[2].start_sample == finals[1].end_sample
    assert [s.start_sample for s in of_type(events, "speech.started")] == [
        0,
        ms(1100),
        ms(2100),
    ]
    assert len(asr.calls) == 3
    metrics = engine.metrics.snapshot()
    assert metrics["utterances_finalized"] == 3
    assert metrics["raw_routes"] == 3


def test_close_flushes_partial_utterance_and_is_idempotent() -> None:
    mic = np.zeros(ms(1200), dtype=np.float32)
    place_voice(mic, "alice", 100, 1000)
    engine, asr, _ = make_engine(
        diar_script=[(100, 1000, 0)],
        asr_script=[("alice", 0, 1200, "小伴")],
    )
    events = process_audio(engine, mic)
    assert [e.type for e in events] == ["speech.started"]
    closed = engine.close()
    finals = of_type(closed, "turn.final")
    assert len(finals) == 1
    f = finals[0]
    assert f.text == "小伴"
    assert f.end_sample == ms(1100)  # speech_end 1000 + post-roll 100
    assert f.route_reason == "single_speaker"
    assert f.revision == 1
    assert f.segments[0].source == "raw"
    assert engine.close() == []
    with pytest.raises(RuntimeError):
        engine.process_chunk(np.zeros(320, dtype=np.float32))
    with pytest.raises(RuntimeError):
        engine.set_tts_active(True)
    assert len(asr.calls) == 1


def test_close_processes_vad_flush_frames() -> None:
    mic = np.zeros(ms(1500), dtype=np.float32)
    place_voice(mic, "alice", 100, 700)
    queued_vad = QueuedVad()
    diar = ScriptedDiarizationBackend([(100, 750, 0)])
    asr = ScriptedAsrBackend([("alice", 0, 1200, "小伴")])
    engine = VoiceInputEngine(
        EngineConfig(),
        aec=LoopbackAec(),
        vad=queued_vad,
        diarization=diar,
        asr=asr,
        voiceprint=SpectralVoiceprintBackend(),
    )
    events = process_audio(engine, mic)
    assert events == []  # queued VAD returns None until flush
    closed = engine.close()
    assert queued_vad.flush_calls == 1
    assert [e.type for e in closed] == ["speech.started", "turn.final"]
    final = of_type(closed, "turn.final")[0]
    assert final.text == "小伴"
    assert final.speech_start_sample == ms(100)
    assert final.speech_end_sample == ms(700)
    assert final.end_sample == ms(800)
    assert len(asr.calls) == 1
    assert engine.close() == []


def test_diarization_flush_error_is_counted_and_does_not_break_close() -> None:
    mic = np.zeros(ms(1200), dtype=np.float32)
    place_voice(mic, "alice", 100, 1000)
    diar = FlushFailDiar(ScriptedDiarizationBackend([(100, 1000, 0)]))
    asr = ScriptedAsrBackend([("alice", 0, 1200, "小伴")])
    engine = VoiceInputEngine(
        EngineConfig(),
        aec=LoopbackAec(),
        vad=EnergyVadBackend(),
        diarization=diar,
        asr=asr,
        voiceprint=SpectralVoiceprintBackend(),
    )
    events = process_audio(engine, mic)
    closed = engine.close()
    events.extend(closed)
    assert diar.flush_calls == 1
    assert engine.metrics.get("diar_flush_errors") == 1
    finals = of_type(events, "turn.final")
    assert len(finals) == 1 and finals[0].text == "小伴"


# ---------------------------------------------------------------------------
# 7. BSS edge cases: backpressure, failures, suppression, inline mode
# ---------------------------------------------------------------------------
def test_bss_queue_full_drops_without_blocking_main_path() -> None:
    cfg = EngineConfig(bss_queue_size=1, bss_async=True)
    slow = SlowBss()
    mic = np.zeros(ms(9000), dtype=np.float32)
    for start_ms, end_ms in ((200, 1200), (3000, 4000), (5800, 6800)):
        place_voice(mic, "alice", start_ms, end_ms)
        place_voice(mic, "bob", start_ms, end_ms)
    diar = [
        (200, 1300, 0),
        (200, 1300, 1),
        (3000, 4100, 0),
        (3000, 4100, 1),
        (5800, 6900, 0),
        (5800, 6900, 1),
    ]
    asr_script = [
        (None, 0, 1500, "一"),
        (None, 2900, 4200, "二"),
        (None, 5700, 7000, "三"),
    ]
    engine, asr, _ = make_engine(
        config=cfg,
        diar_script=diar,
        asr_script=asr_script,
        enroll=(),
        tse=None,
        bss=slow,
    )
    events = []
    events.extend(process_audio(engine, mic, end_sample=ms(2500)))
    assert slow.started.wait(2.0) is True
    assert slow.calls == 1
    assert engine.metrics.get("bss_jobs") == 1
    assert engine.metrics.get("bss_input_is_residual") == 1
    assert engine.pending_bss_jobs == 1

    events.extend(process_audio(engine, mic, start_sample=ms(2500), end_sample=ms(5300)))
    assert slow.calls == 1
    assert slow.finished.is_set() is False
    assert engine.metrics.get("bss_jobs") == 1
    assert engine.metrics.get("bss_dropped_jobs") == 0
    assert engine.pending_bss_jobs == 2

    started_clock = time.perf_counter()
    events.extend(process_audio(engine, mic, start_sample=ms(5300), end_sample=ms(8000)))
    elapsed = time.perf_counter() - started_clock
    assert elapsed < 2.0
    assert slow.calls == 1
    assert slow.finished.is_set() is False
    assert engine.metrics.get("bss_dropped_jobs") == 1
    assert engine.metrics.get("branch_dropped_jobs") == 1
    assert engine.metrics.get("raw_fallbacks") >= 1
    assert engine.pending_overlap_jobs >= 2

    events.extend(process_audio(engine, mic, start_sample=ms(8000), end_sample=ms(9000)))
    assert slow.finished.is_set() is False  # worker still blocked

    slow.release.set()
    finish(engine, events, timeout=5.0)
    assert slow.finished.is_set() is True
    assert slow.calls == 2  # third job was dropped before reaching the backend
    assert engine.pending_overlap_jobs == 0
    finals = of_type(events, "turn.final")
    assert len(finals) == 3
    assert {f.utt_id for f in finals} == {"utt_0001", "utt_0002", "utt_0003"}
    assert all(f.source == "raw" and f.degraded is True for f in finals)
    assert all(f.revision == 1 for f in finals)
    assert all(len(f.segments) == 1 for f in finals)
    assert all(f.segments[0].source == "raw" for f in finals)
    assert all(f.segments[0].fallback is True for f in finals)
    assert all(f.missing_branches == ("bss",) for f in finals)
    assert sorted(f.route_reason for f in finals) == [
        "overlap_branch_dropped",
        "raw_fallback",
        "raw_fallback",
    ]
    assert of_type(events, "turn.revision") == []
    metrics = engine.metrics.snapshot()
    assert metrics["overlap_utterances"] == 3
    assert metrics["utterances_finalized"] == 3
    assert metrics["bss_jobs"] == 2
    assert metrics["bss_input_is_residual"] == 2
    assert metrics["bss_dropped_jobs"] == 1
    assert metrics["branch_dropped_jobs"] == 1
    assert metrics["bss_failed_jobs"] == 0
    assert metrics["bss_routes"] == 0
    assert metrics["raw_fallbacks"] == 3
    assert metrics["raw_routes"] == 3
    assert metrics["asr_requests_raw"] == 3
    assert metrics["asr_requests"] == 3  # only the three RAW fallback ASR calls
    assert len(asr.calls) == 3


def test_bss_failure_is_counted_and_does_not_break_main_path() -> None:
    mic = _no_cue_overlap_audio()
    diar = [(200, 1800, 0), (300, 1700, 1)]
    asr_script = [("alice", 0, 2000, "你好"), ("bob", 0, 2000, "我也在")]
    engine, asr, _ = make_engine(
        diar_script=diar,
        asr_script=asr_script,
        enroll=(),
        tse=None,
        bss=FailingBss(),
    )
    events = process_audio(engine, mic)
    finish(engine, events)
    finals = of_type(events, "turn.final")
    assert len(finals) == 1
    final = finals[0]
    assert final.source == "raw"
    assert final.degraded is True
    assert final.route_reason == "raw_fallback"
    assert final.revision == 1
    assert final.missing_branches == ("bss",)
    assert final.uncovered_speakers == ("unknown_2",)
    assert [(s.speaker_id, s.source, s.fallback, s.route_reason) for s in final.segments] == [
        ("unknown_1", "raw", True, "raw_fallback")
    ]
    assert of_type(events, "turn.revision") == []
    metrics = engine.metrics.snapshot()
    assert metrics["bss_jobs"] == 1
    assert metrics["bss_input_is_residual"] == 1
    assert metrics["bss_failed_jobs"] == 1
    assert metrics["bss_routes"] == 0
    assert metrics["raw_fallbacks"] == 1
    assert metrics["raw_routes"] == 1
    assert metrics["asr_requests_raw"] == 1
    assert metrics["asr_requests"] == 1
    assert len(asr.calls) == 1


def test_bss_known_source_backfills_speaker_without_tse() -> None:
    mic = np.zeros(ms(2600), dtype=np.float32)
    place_voice(mic, "alice", 200, 1700)
    place_voice(mic, "bob", 800, 1500)
    diar = [
        (200, 800, 0),
        (800, 1500, 0),
        (800, 1500, 1),
        (1500, 1800, 0),
    ]
    asr_script = [("alice", 0, 2200, "小伴你好"), ("bob", 0, 2200, "我也在")]
    only_alice = OnlyAliceBss()
    engine, asr, _ = make_engine(
        diar_script=diar,
        asr_script=asr_script,
        enroll=[("alice", "alice")],
        tse=None,
        bss=only_alice,
    )
    events = process_audio(engine, mic)
    finish(engine, events)
    final = of_type(events, "turn.final")[0]
    assert final.source == "bss"
    assert final.degraded is True
    assert final.route_reason == "bss_residual_recovery"
    assert final.speaker_id == "alice"
    assert final.text == "小伴你好"
    assert final.identity_confidence > 0.9
    assert final.revision == 1
    assert final.missing_branches == ("tse", "bss")
    assert final.uncovered_speakers == ("unknown_2",)
    assert [(s.speaker_id, s.source, s.fallback, s.route_reason) for s in final.segments] == [
        ("alice", "bss", True, "bss_residual_recovery")
    ]
    assert only_alice.calls == 1
    assert of_type(events, "turn.revision") == []
    metrics = engine.metrics.snapshot()
    assert metrics["bss_jobs"] == 1
    assert metrics["bss_input_is_residual"] == 1
    assert metrics["bss_sources_returned"] == 1
    assert metrics["bss_recovered_known"] == 1
    assert metrics["bss_routes"] == 1
    assert metrics["bss_failed_jobs"] == 0
    assert metrics["bss_source_failures"] == 0
    assert metrics["tse_routes"] == 0
    assert metrics["raw_routes"] == 0
    assert metrics["raw_fallbacks"] == 0
    assert metrics["asr_requests_bss"] == 1
    assert metrics["asr_requests"] == 1


def test_bss_inline_mode_emits_single_final_without_wait() -> None:
    cfg = EngineConfig(bss_async=False)
    mic = _no_cue_overlap_audio()
    diar = [(200, 1800, 0), (300, 1700, 1)]
    asr_script = [("alice", 0, 2000, "你好"), ("bob", 0, 2000, "我也在")]
    engine, asr, _ = make_engine(
        config=cfg,
        diar_script=diar,
        asr_script=asr_script,
        enroll=(),
        tse=SpectralTseBackend(),
        bss=SpectralBssBackend(),
    )
    events = process_audio(engine, mic)
    finals = of_type(events, "turn.final")
    assert len(finals) == 1
    assert len(of_type(events, "turn.revision")) == 0
    final = finals[0]
    assert final.revision == 1
    assert final.source == "mixed"
    assert final.route_reason == "overlap_residual_bss"
    assert len(final.segments) == 2
    assert engine.pending_bss_jobs == 0
    closed = engine.close()
    assert of_type(closed, "turn.final") == []
    assert of_type(closed, "turn.revision") == []
    metrics = engine.metrics.snapshot()
    assert metrics["bss_jobs"] == 1
    assert metrics["bss_input_is_residual"] == 1
    assert metrics["bss_routes"] == 2
    assert metrics["asr_requests_bss"] == 2
    assert metrics["bss_failed_jobs"] == 0


# ---------------------------------------------------------------------------
# 8. Discards, ASR failures, input validation
# ---------------------------------------------------------------------------
def test_empty_transcript_discarded() -> None:
    mic = np.zeros(ms(1500), dtype=np.float32)
    place_voice(mic, "alice", 200, 900)
    engine, asr, _ = make_engine(diar_script=[(200, 900, 0)], asr_script=[])
    events = process_audio(engine, mic)
    finish(engine, events)
    discarded = of_type(events, "utterance.discarded")
    assert len(discarded) == 1
    assert discarded[0].reason == "empty_transcript"
    assert discarded[0].start_sample == 0
    assert discarded[0].end_sample == ms(1000)
    assert of_type(events, "turn.final") == []
    assert len(asr.calls) == 1
    metrics = engine.metrics.snapshot()
    assert metrics["raw_routes"] == 1
    assert metrics["utterances_discarded"] == 1
    assert metrics["utterances_finalized"] == 0


def test_asr_error_discarded_and_counted() -> None:
    mic = np.zeros(ms(1500), dtype=np.float32)
    place_voice(mic, "alice", 200, 900)
    failing = FailingAsr()
    engine, _, _ = make_engine(
        diar_script=[(200, 900, 0)],
        asr=failing,
    )
    events = process_audio(engine, mic)
    finish(engine, events)
    discarded = of_type(events, "utterance.discarded")
    assert len(discarded) == 1
    assert discarded[0].reason == "asr_error"
    assert of_type(events, "turn.final") == []
    assert failing.calls == 1
    metrics = engine.metrics.snapshot()
    assert metrics["asr_errors"] == 1
    assert metrics["utterances_discarded"] == 1
    assert metrics["utterances_finalized"] == 0


def test_short_utterance_discarded_too_short() -> None:
    mic = np.zeros(ms(1500), dtype=np.float32)
    place_voice(mic, "alice", 200, 300)
    engine, asr, _ = make_engine(diar_script=[(200, 400, 0)], asr_script=[])
    events = process_audio(engine, mic)
    finish(engine, events)
    assert len(of_type(events, "speech.started")) == 1
    discarded = of_type(events, "utterance.discarded")
    assert len(discarded) == 1
    assert discarded[0].reason == "too_short"
    assert asr.calls == []
    metrics = engine.metrics.snapshot()
    assert metrics["utterances_discarded"] == 1
    assert metrics["utterances_finalized"] == 0


def test_engine_input_validation_and_lifecycle() -> None:
    engine, _, _ = make_engine()
    with pytest.raises(ValueError):
        engine.process_chunk(np.zeros((2, 320), dtype=np.float32))
    with pytest.raises(ValueError):
        engine.process_chunk(np.zeros(0, dtype=np.float32))
    with pytest.raises(ValueError):
        engine.process_chunk(np.zeros(100, dtype=np.float32))
    with pytest.raises(ValueError):
        engine.process_chunk(np.full(320, np.nan, dtype=np.float32))
    with pytest.raises(ValueError):
        engine.process_chunk(np.zeros(320, dtype=np.float32), ref=np.zeros(160, dtype=np.float32))
    with pytest.raises(ValueError):
        engine.process_chunk(
            np.zeros(320, dtype=np.float32), ref=np.full(320, np.inf, dtype=np.float32)
        )
    assert engine.process_chunk(np.zeros(320, dtype=np.float32)) == []
    assert engine.next_sample == 320
    closed_events = engine.close()
    assert closed_events == []
    assert engine.close() == []
    with pytest.raises(RuntimeError):
        engine.process_chunk(np.zeros(320, dtype=np.float32))
    with pytest.raises(RuntimeError):
        engine.set_tts_active(True)

    no_registry_engine, _, _ = make_engine(voiceprint=False)
    with pytest.raises(RuntimeError):
        no_registry_engine.enroll("alice", synth_voice("alice", 2000))
    no_registry_engine.close()

    with pytest.raises(ValueError):
        VoiceInputEngine(
            EngineConfig(),
            aec=None,
            vad=EnergyVadBackend(),
            diarization=ScriptedDiarizationBackend([]),
            asr=ScriptedAsrBackend([]),
        )

    engine2, _, _ = make_engine()
    engine2.set_tts_active(True)
    assert engine2.process_chunk(np.zeros(320, dtype=np.float32)) == []
    engine2.set_tts_active(False)
    assert engine2.process_chunk(np.zeros(320, dtype=np.float32)) == []
    engine2.close()
