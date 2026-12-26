"""Unit tests for core components: metrics, registry, tracks, floor, arbiter."""

from __future__ import annotations

import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rvi import (
    EngineConfig,
    FloorManager,
    Metrics,
    SpeakerTrack,
    TrackManager,
    VoiceprintRegistry,
)
from rvi.backends.sim import SpectralVoiceprintBackend, synth_voice
from rvi.core.arbiter import ResultArbiter
from rvi.core.metrics import REQUIRED_METRICS
from rvi.core.registry import EnrollmentRejected
from rvi.core.floor import FloorManager as FloorManagerDirect
from rvi.types import (
    BargeInCandidateEvent,
    IdentificationResult,
    SpeakerSegment,
    SpeechStartedEvent,
    TurnFinalEvent,
    TurnRevisionEvent,
    UtteranceDiscardedEvent,
    VoiceProfile,
    event_to_dict,
)

SR = 16000


class FixedBackend:
    def __init__(self, vectors) -> None:
        self.vectors = [np.asarray(v, dtype=np.float32) for v in vectors]
        self.calls = []

    def extract(self, audio, sample_rate=16000):
        self.calls.append((np.array(audio, copy=True), sample_rate))
        if not self.vectors:
            raise AssertionError("no fixed vector left")
        return self.vectors.pop(0)


def _tone(seconds: float = 2.0) -> np.ndarray:
    return synth_voice("alice", int(seconds * 1000))


def _final_event(
    utt_id: str = "u1",
    speaker: str = "alice",
    text: str = "hello",
    segments=None,
    revision: int = 1,
    start: int = 0,
    end: int = 16000,
) -> TurnFinalEvent:
    if segments is None:
        segments = (SpeakerSegment(speaker, text, 0.9, "raw"),)
    return TurnFinalEvent(
        utt_id=utt_id,
        start_sample=start,
        end_sample=end,
        speech_start_sample=start + 160,
        speech_end_sample=end - 160,
        speaker_id=speaker,
        overlap=False,
        source="raw",
        text=text,
        revision=revision,
        segments=tuple(segments),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def test_metrics_required_fields_snapshot_and_reset() -> None:
    m = Metrics()
    snap = m.snapshot()
    for name in REQUIRED_METRICS:
        assert name in snap
    assert snap["rtf"] == 0.0
    assert isinstance(snap["audio_seconds"], float)
    assert isinstance(snap["chunks_processed"], int)

    m.inc("chunks_processed")
    m.inc("chunks_processed", 2)
    m.add("audio_seconds", 2.0)
    m.add("process_seconds", 0.5)
    m.set("custom", "v")
    assert m.get("chunks_processed") == 3
    assert m.get("missing", 7) == 7
    snap = m.snapshot()
    assert snap["rtf"] == pytest.approx(0.25)
    assert snap["custom"] == "v"
    m.reset()
    snap = m.snapshot()
    assert snap["chunks_processed"] == 0
    assert snap["audio_seconds"] == 0.0
    assert "custom" not in snap

    m2 = Metrics({"chunks_processed": 5})
    assert m2.get("chunks_processed") == 5


def test_metrics_thread_safety() -> None:
    m = Metrics()

    def work(_):
        for _ in range(250):
            m.inc("chunks_processed")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(work, range(8)))
    assert m.get("chunks_processed") == 2000


# ---------------------------------------------------------------------------
# Voiceprint registry
# ---------------------------------------------------------------------------
def test_registry_enroll_identify_and_profile_management() -> None:
    backend = FixedBackend([[1, 0, 0], [0, 1, 0]])
    reg = VoiceprintRegistry(backend=backend)
    audio = _tone()
    p1 = reg.enroll("alice", audio)
    p2 = reg.enroll("bob", audio)
    assert p1.speaker_id == "alice" and p1.count == 1
    assert len(p1.embeddings) == 1
    np.testing.assert_allclose(p1.embeddings[0], p1.embedding)
    assert p2.speaker_id == "bob" and p2.count == 1
    assert np.linalg.norm(p1.embedding) == pytest.approx(1.0)
    assert len(reg) == 2
    assert "alice" in reg and "bob" in reg and "carol" not in reg
    assert reg.speaker_ids() == ["alice", "bob"]
    assert [p.speaker_id for p in reg.list()] == ["alice", "bob"]
    got = reg.get("alice")
    assert got is not None and got.embedding.tolist() == [1.0, 0.0, 0.0]
    assert len(got.embeddings) == 1
    got.embedding[0] = 99.0
    got.embeddings[0][0] = 99.0
    assert reg.get("alice").embedding[0] == 1.0
    assert reg.get("alice").embeddings[0][0] == 1.0
    assert reg.get("nobody") is None

    res = reg.identify([1, 0, 0])
    assert res.matched is True and res.speaker_id == "alice"
    assert res.score == pytest.approx(1.0)
    assert res.second_score == pytest.approx(0.0)
    assert res.margin == pytest.approx(1.0)

    res_bob = reg.identify([0.6, 0.8, 0])
    assert res_bob.matched is True and res_bob.speaker_id == "bob"
    assert res_bob.score == pytest.approx(0.8)
    assert res_bob.second_score == pytest.approx(0.6)
    assert res_bob.margin == pytest.approx(0.2)

    res_tie = reg.identify([1, 1, 0])
    assert res_tie.matched is False and res_tie.speaker_id is None
    assert res_tie.score == pytest.approx(np.sqrt(0.5))
    assert res_tie.margin == pytest.approx(0.0)

    res_none = reg.identify([0, 0, 1])
    assert res_none.matched is False and res_none.speaker_id is None
    assert res_none.score == pytest.approx(0.0)
    assert reg.identify(np.zeros(3)).matched is False
    assert reg.identify([np.nan, 0.0, 1.0]).matched is False
    with pytest.raises(ValueError):
        reg.identify([1, 0, 0, 0])

    assert reg.remove("alice") is True
    assert reg.remove("alice") is False
    assert reg.speaker_ids() == ["bob"]

    reg.clear()
    assert len(reg) == 0
    empty_res = reg.identify([1, 0, 0])
    assert empty_res.matched is False and empty_res.score == 0.0
    assert empty_res.margin == 0.0

    single = VoiceprintRegistry(backend=FixedBackend([[0, 1, 0]]), min_score=0.5, min_margin=0.5)
    single.enroll("only", audio)
    r_only = single.identify([0, 1, 0])
    assert r_only.matched is True and r_only.second_score == 0.0 and r_only.margin == 1.0


def test_registry_weighted_merge_and_quality_gates() -> None:
    backend = FixedBackend([[1, 0], [0, 1], [1, 0]])
    reg = VoiceprintRegistry(backend=backend)
    audio = _tone(2.0)
    first = reg.enroll("alice", audio)
    assert first.count == 1 and len(first.embeddings) == 1
    second = reg.enroll("alice", audio)
    assert second.count == 2 and len(second.embeddings) == 2
    expected = np.array([1.0, 1.0]) / np.sqrt(2.0)
    np.testing.assert_allclose(second.embedding, expected, atol=1e-6)
    np.testing.assert_allclose(second.embeddings[0], [1.0, 0.0])
    np.testing.assert_allclose(second.embeddings[1], [0.0, 1.0])
    third = reg.enroll("alice", audio)
    assert third.count == 3 and len(third.embeddings) == 3
    merged = (expected * 2 + np.array([1.0, 0.0])) / 3.0
    merged = merged / np.linalg.norm(merged)
    np.testing.assert_allclose(third.embedding, merged, atol=1e-6)
    assert reg.get("alice").count == 3
    assert len(reg.get("alice").embeddings) == 3
    assert backend.calls[0][1] == 16000

    with pytest.raises(ValueError):
        reg.enroll("  ", audio)
    with pytest.raises(ValueError):
        reg.enroll("alice", np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(EnrollmentRejected) as exc:
        reg.enroll("x", audio, echo_active=True)
    assert exc.value.reason == "echo_active"
    with pytest.raises(EnrollmentRejected) as exc:
        reg.enroll("x", audio, overlap=True)
    assert exc.value.reason == "overlap"
    with pytest.raises(EnrollmentRejected) as exc:
        reg.enroll("x", synth_voice("alice", 1000))
    assert exc.value.reason == "too_short"
    with pytest.raises(EnrollmentRejected) as exc:
        reg.enroll("x", np.full(32000, np.nan, dtype=np.float32))
    assert exc.value.reason == "invalid_audio"
    with pytest.raises(EnrollmentRejected) as exc:
        reg.enroll("x", np.zeros(32000, dtype=np.float32))
    assert exc.value.reason == "low_rms"
    with pytest.raises(EnrollmentRejected) as exc:
        VoiceprintRegistry(backend=None).enroll("x", audio)
    assert exc.value.reason == "no_backend"
    with pytest.raises(EnrollmentRejected) as exc:
        VoiceprintRegistry(backend=FixedBackend([np.zeros(4)])).enroll("x", audio)
    assert exc.value.reason == "invalid_embedding"
    with pytest.raises(EnrollmentRejected) as exc:
        VoiceprintRegistry(backend=FixedBackend([np.array([np.nan, 1.0])])).enroll("x", audio)
    assert exc.value.reason == "invalid_embedding"

    mismatch = VoiceprintRegistry(backend=FixedBackend([[1, 0], [1, 0, 0]]))
    mismatch.enroll("alice", audio)
    with pytest.raises(ValueError):
        mismatch.enroll("alice", audio)

    with pytest.raises(ValueError):
        VoiceprintRegistry(min_enroll_ms=0)
    with pytest.raises(ValueError):
        VoiceprintRegistry(min_rms=-1)
    with pytest.raises(ValueError):
        VoiceprintRegistry(min_score=0)
    with pytest.raises(ValueError):
        VoiceprintRegistry(min_margin=1.0)


def test_registry_save_load_atomic_and_validation(tmp_path) -> None:
    backend = FixedBackend([[1, 0, 0], [0, 1, 0]])
    reg = VoiceprintRegistry(backend=backend)
    reg.enroll("alice", _tone())
    reg.enroll("bob", _tone())
    target = tmp_path / "nested" / "voiceprints.json"
    saved = reg.save(str(target))
    assert saved == str(target.resolve())
    assert target.exists()
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o600
    assert sorted(os.listdir(target.parent)) == ["voiceprints.json"]
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["version"] == 2
    assert payload["sample_rate"] == 16000
    assert [p["speaker_id"] for p in payload["profiles"]] == ["alice", "bob"]
    assert len(payload["profiles"][0]["embedding"]) == 3
    assert len(payload["profiles"][0]["embeddings"]) == 1

    loaded = VoiceprintRegistry()
    assert loaded.load(str(target)) is loaded
    assert loaded.speaker_ids() == ["alice", "bob"]
    np.testing.assert_allclose(loaded.get("alice").embedding, [1, 0, 0])
    np.testing.assert_allclose(loaded.get("alice").embeddings[0], [1, 0, 0])
    assert loaded.get("alice").count == 1

    # replace=False merges weighted by count and concatenates templates.
    loaded.load(str(target), replace=False)
    assert loaded.get("alice").count == 2
    assert len(loaded.get("alice").embeddings) == 2
    np.testing.assert_allclose(loaded.get("alice").embedding, [1, 0, 0])
    assert loaded.get("bob").count == 2

    from_file = VoiceprintRegistry.from_file(str(target))
    assert len(from_file) == 2 and from_file.get("bob") is not None

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"profiles": "oops"}), encoding="utf-8")
    with pytest.raises(ValueError):
        VoiceprintRegistry().load(str(bad))
    bad.write_text(json.dumps({"profiles": [{"speaker_id": "x", "embedding": [0, 0]}]}))
    with pytest.raises(ValueError):
        VoiceprintRegistry().load(str(bad))
    bad.write_text(json.dumps({"profiles": [{"speaker_id": "x", "embedding": [1, 0], "count": 0}]}))
    with pytest.raises(ValueError):
        VoiceprintRegistry().load(str(bad))
    bad.write_text(json.dumps({"profiles": ["nope"]}))
    with pytest.raises(ValueError):
        VoiceprintRegistry().load(str(bad))
    bad.write_text(json.dumps({"profiles": [{"speaker_id": "", "embedding": [1, 0]}]}))
    with pytest.raises(ValueError):
        VoiceprintRegistry().load(str(bad))
    bad.write_text(
        json.dumps(
            {"profiles": [{"speaker_id": "x", "embedding": [1, 0], "embeddings": []}]}
        )
    )
    with pytest.raises(ValueError):
        VoiceprintRegistry().load(str(bad))
    bad.write_text(
        json.dumps(
            {
                "profiles": [
                    {
                        "speaker_id": "x",
                        "embedding": [1, 0],
                        "embeddings": [[1, 0, 0]],
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError):
        VoiceprintRegistry().load(str(bad))
    bad.write_text(
        json.dumps(
            {
                "profiles": [
                    {
                        "speaker_id": "x",
                        "embedding": [1, 0],
                        "embeddings": [[0, 0]],
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError):
        VoiceprintRegistry().load(str(bad))
    with pytest.raises(FileNotFoundError):
        VoiceprintRegistry().load(str(tmp_path / "missing.json"))

    dimreg = VoiceprintRegistry(backend=FixedBackend([[1, 0, 0]]))
    dimreg.enroll("alice", _tone())
    bad.write_text(json.dumps({"profiles": [{"speaker_id": "alice", "embedding": [1, 0]}]}))
    with pytest.raises(ValueError):
        dimreg.load(str(bad), replace=False)


def test_registry_with_spectral_backend_roundtrip() -> None:
    vp = SpectralVoiceprintBackend()
    reg = VoiceprintRegistry(backend=vp)
    reg.enroll("alice", synth_voice("alice", 2000))
    res = reg.identify(vp.extract(synth_voice("alice", 1000)))
    assert res.matched is True and res.speaker_id == "alice"
    assert res.score > 0.99
    unknown = reg.identify(vp.extract(synth_voice("bob", 1000)))
    assert unknown.speaker_id != "alice"


def test_registry_multi_template_identify_cue_and_v1_compat(tmp_path) -> None:
    backend = FixedBackend([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    reg = VoiceprintRegistry(backend=backend)
    audio = _tone()
    reg.enroll("alice", audio)
    alice = reg.enroll("alice", audio)
    reg.enroll("bob", audio)
    assert alice.count == 2 and len(alice.embeddings) == 2
    np.testing.assert_allclose(alice.embeddings[0], [1, 0, 0])
    np.testing.assert_allclose(alice.embeddings[1], [0, 1, 0])

    # Identification uses the best template per speaker, then top-2 margin.
    hit = reg.identify([0, 1, 0])
    assert hit.matched is True and hit.speaker_id == "alice"
    assert hit.score == pytest.approx(1.0)
    assert hit.second_score == pytest.approx(0.0)
    hit2 = reg.identify([0.6, 0.8, 0])
    assert hit2.matched is True and hit2.speaker_id == "alice"
    assert hit2.score == pytest.approx(0.8)
    bob = reg.identify([0, 0, 1])
    assert bob.matched is True and bob.speaker_id == "bob"

    # TSE cue selection picks the template nearest the track embedding.
    np.testing.assert_allclose(reg.cue_for("alice", [0.1, 0.99, 0]), [0, 1, 0])
    np.testing.assert_allclose(reg.cue_for("alice", [0.99, 0.1, 0]), [1, 0, 0])
    np.testing.assert_allclose(reg.cue_for("alice"), [1, 0, 0])
    np.testing.assert_allclose(reg.cue_for("alice", [1, 0]), [1, 0, 0])
    assert reg.cue_for("nobody") is None

    target = tmp_path / "voiceprints.json"
    reg.save(str(target))
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["version"] == 2
    alice_payload = next(
        p for p in payload["profiles"] if p["speaker_id"] == "alice"
    )
    assert len(alice_payload["embeddings"]) == 2
    restored = VoiceprintRegistry.from_file(str(target))
    assert len(restored.get("alice").embeddings) == 2
    assert restored.identify([0, 1, 0]).speaker_id == "alice"

    # Version-1 registries without templates still load as one template.
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps(
            {
                "version": 1,
                "sample_rate": 16000,
                "profiles": [
                    {"speaker_id": "legacy", "embedding": [1, 0, 0], "count": 1}
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = VoiceprintRegistry()
    loaded.load(str(legacy))
    assert len(loaded.get("legacy").embeddings) == 1
    np.testing.assert_allclose(
        loaded.get("legacy").embeddings[0], [1, 0, 0]
    )
    assert loaded.identify([1, 0, 0]).speaker_id == "legacy"


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------
def test_speaker_track_and_manager() -> None:
    track = SpeakerTrack("track_1", 0, "unknown_1", first_seen_sample=10)
    assert track.label == "unknown_1" and track.resolved is False
    track.add_embedding(np.array([1.0, 0.0]))
    assert track.embedding_count == 1
    np.testing.assert_allclose(track.embedding, [1.0, 0.0])
    track.add_embedding(np.array([0.0, 1.0]))
    assert track.embedding_count == 2
    np.testing.assert_allclose(track.embedding, [np.sqrt(0.5), np.sqrt(0.5)], atol=1e-6)
    before = track.embedding.copy()
    track.add_embedding(np.zeros(2))
    track.add_embedding(np.array([1.0, 0.0]), weight=0)
    np.testing.assert_array_equal(track.embedding, before)
    assert track.embedding_count == 2
    with pytest.raises(ValueError):
        track.add_embedding(np.array([np.nan, 1.0]))
    with pytest.raises(ValueError):
        track.add_embedding(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        track.add_embedding(np.array([1.0, 0.0, 0.0]))
    track.add_embedding(np.array([10.0, 0.0]), weight=2)
    assert track.embedding_count == 4
    expected_final = np.array([np.sqrt(0.5), np.sqrt(0.5)]) * 2 + np.array([1.0, 0.0]) * 2
    expected_final = expected_final / np.linalg.norm(expected_final)
    np.testing.assert_allclose(track.embedding, expected_final, atol=1e-6)

    matched = IdentificationResult("alice", 0.95, 0.1, 0.85, True)
    tm = TrackManager(max_speakers=8)
    t0 = tm.get_or_create(0, at_sample=100)
    assert t0.track_id == "track_1" and t0.unknown_id == "unknown_1"
    assert tm.get_or_create(0) is t0
    t1 = tm.get_or_create(1, at_sample=200)
    assert t1.track_id == "track_2" and t1.unknown_id == "unknown_2"
    assert tm.get(5) is None
    assert tm.touch(5, 300) is None
    assert tm.touch(0, 300).last_seen_sample == 300
    assert tm.touch(0, 50).last_seen_sample == 300
    tm.add_clean_speech(0, 160)
    tm.add_clean_speech(0, -10)
    tm.add_clean_speech(9, 160)
    assert tm.get(0).clean_speech_samples == 160
    assert tm.get(1).clean_speech_samples == 0
    tm.add_evidence(0, [1.0, 0.0], matched)
    assert t0.speaker_id == "alice" and t0.label == "alice" and t0.resolved is True
    assert t0.identity_confidence == pytest.approx(0.95)
    assert t0.embedding_count == 1
    failed = IdentificationResult(None, 0.2, 0.1, 0.1, False)
    tm.add_evidence(0, [0.0, 1.0], failed)
    assert t0.speaker_id == "alice"
    assert t0.identity_confidence == pytest.approx(0.95)
    assert t0.embedding_count == 2
    tm.add_evidence(1, [0.0, 1.0], IdentificationResult("bob", 0.8, 0.1, 0.7, True))
    assert t1.speaker_id == "bob"
    assert [t.slot for t in tm.tracks()] == [0, 1]
    assert len(tm) == 2
    with pytest.raises(ValueError):
        tm.get_or_create(-1)
    with pytest.raises(ValueError):
        tm.get_or_create(8)
    with pytest.raises(ValueError):
        TrackManager(max_speakers=0)
    with pytest.raises(ValueError):
        TrackManager(max_speakers=9)
    tm.reset()
    assert len(tm) == 0
    assert tm.get_or_create(0).track_id == "track_1"


# ---------------------------------------------------------------------------
# Floor manager
# ---------------------------------------------------------------------------
def test_floor_policy_and_window() -> None:
    f = FloorManager(active_dialog_window_samples=1000)
    assert f.current_speaker is None and f.last_active_sample is None
    assert f.decide("", "alice", 0).reason == "empty"
    d = f.decide("你好", "alice", 0)
    assert d.trigger is False and d.reason == "no_wake_word"
    d = f.decide("小伴，在吗？", "alice", 10)
    assert d.trigger is True and d.reason == "wake_word"
    assert f.current_speaker == "alice" and f.last_active_sample == 10
    d = f.decide("今天天气不错", "alice", 100)
    assert d.trigger is True and d.reason == "active_dialog"
    assert f.last_active_sample == 100
    d = f.decide("我也想说", "bob", 200)
    assert d.trigger is False and d.reason == "other_speaker"
    d = f.decide("好的！", "bob", 300)
    assert d.trigger is False and d.reason == "backchannel"
    d = f.decide("嗯", "alice", 400)
    assert d.trigger is False and d.reason == "backchannel"
    f.refresh(500)
    assert f.last_active_sample == 500
    d = f.decide("继续", "alice", 1500)
    assert d.trigger is True and d.reason == "active_dialog"
    # Window is measured from the last active sample (1500); >1000 gap expires.
    d = f.decide("还在吗", "alice", 2601)
    assert d.trigger is False and d.reason == "no_wake_word"
    assert f.current_speaker is None
    # A wake word always claims the floor, even for a different speaker.
    f.decide("小伴", "alice", 3000)
    d = f.decide("小伴帮我", "bob", 3100)
    assert d.trigger is True and d.reason == "wake_word" and f.current_speaker == "bob"
    f.refresh(3500)
    assert f.last_active_sample == 3500

    f2 = FloorManager(require_wake_word_for_new_speaker=False, active_dialog_window_samples=100)
    d = f2.decide("hello", "x", 0)
    assert d.trigger is True and d.reason == "first_turn" and f2.current_speaker == "x"
    assert f2.decide("yo", "y", 50).reason == "other_speaker"
    assert f2.decide("yo", "y", 200).reason == "first_turn"
    f2.reset()
    assert f2.current_speaker is None

    cfg = EngineConfig(require_wake_word_for_new_speaker=False, active_dialog_window_ms=250)
    from_cfg = FloorManagerDirect.from_config(cfg)
    assert from_cfg.require_wake_word_for_new_speaker is False
    assert from_cfg.active_dialog_window_samples == 4000
    assert from_cfg.decide("hello", "x", 0).reason == "first_turn"
    with pytest.raises(ValueError):
        FloorManager(wake_words=())
    with pytest.raises(ValueError):
        FloorManager(active_dialog_window_samples=0)


# ---------------------------------------------------------------------------
# Result arbiter
# ---------------------------------------------------------------------------
def test_arbiter_register_and_revisions() -> None:
    arb = ResultArbiter()
    ev = _final_event("u1", "alice", "hello", start=100, end=5000)
    with pytest.raises(ValueError):
        arb.register_final(_final_event("", "alice", "x"))
    arb.register_final(ev)
    assert len(arb) == 1
    assert arb.canonical_of("u1") is ev
    assert arb.canonical_of("missing") is None
    copy = arb.canonical
    copy.clear()
    assert len(arb) == 1
    assert arb.all_canonical() == [ev]

    with pytest.raises(KeyError):
        arb.build_revision("missing", [SpeakerSegment("a", "x")])
    assert arb.build_revision("u1", []) is None
    assert arb.build_revision("u1", [SpeakerSegment("a", "  ", 0.9, "bss")]) is None
    # Equivalent to canonical -> suppressed.
    assert arb.build_revision("u1", [SpeakerSegment("alice", "hello", 0.1, "bss")]) is None

    segments = [
        SpeakerSegment("a", " hi ", 0.2, "bss"),
        SpeakerSegment("a", "hi", 0.9, "bss"),
        SpeakerSegment("b", "yo", 0.5, "bss"),
        SpeakerSegment("c", "", 0.9, "bss"),
    ]
    rev = arb.build_revision("u1", segments)
    assert isinstance(rev, TurnRevisionEvent)
    assert rev.utt_id == "u1" and rev.revision_of == "u1"
    assert rev.revision == 2
    assert rev.start_sample == 100 and rev.end_sample == 5000
    assert rev.source == "bss" and rev.overlap is True
    assert rev.trigger_dialogue is False and rev.floor_reason == "revision_only"
    assert rev.text == "hi yo"
    assert [(s.speaker_id, s.text, s.confidence) for s in rev.segments] == [
        ("a", "hi", 0.9),
        ("b", "yo", 0.5),
    ]
    canon = arb.canonical_of("u1")
    assert canon.revision == 2 and canon.text == "hi yo"
    assert canon.segments == rev.segments
    assert arb.build_revision("u1", [SpeakerSegment("a", "hi", 0.9), SpeakerSegment("b", "yo", 0.5)]) is None

    rev3 = arb.build_revision(
        "u1", [SpeakerSegment("b", "yo", 0.5), SpeakerSegment("c", "extra", 0.4)]
    )
    assert rev3.revision == 3 and rev3.text == "yo extra"
    assert arb.build_revision(
        "u1",
        [SpeakerSegment("b", "yo", 0.5, "other"), SpeakerSegment("c", "extra", 0.4, "other")],
    ) is None

    # Canonical without explicit segments falls back to (speaker_id, text).
    arb2 = ResultArbiter()
    ev2 = _final_event("u2", "alice", "hello", segments=())
    arb2.register_final(ev2)
    assert arb2.build_revision("u2", [SpeakerSegment("alice", "hello")]) is None
    r = arb2.build_revision("u2", [SpeakerSegment("bob", "hello")])
    assert r is not None and r.revision == 2

    arb.clear()
    assert len(arb) == 0 and arb.all_canonical() == []


# ---------------------------------------------------------------------------
# Event serialization
# ---------------------------------------------------------------------------
def test_event_dict_serialization() -> None:
    ev = _final_event(
        "u1",
        "alice",
        "你好",
        segments=(SpeakerSegment("alice", "你好", 0.9, "raw"),),
    )
    data = ev.to_dict()
    assert data["type"] == "turn.final"
    assert data["utt_id"] == "u1"
    assert data["segments"][0]["text"] == "你好"
    assert data["revision"] == 1
    json.dumps(data, ensure_ascii=False)

    rev = TurnRevisionEvent(
        utt_id="u1",
        revision=2,
        revision_of="u1",
        start_sample=0,
        end_sample=16000,
        text="你好 我也在",
        segments=(SpeakerSegment("alice", "你好"), SpeakerSegment("bob", "我也在")),
    )
    rdata = rev.to_dict()
    assert rdata["type"] == "turn.revision"
    assert rdata["source"] == "bss" and rdata["trigger_dialogue"] is False
    json.dumps(rdata, ensure_ascii=False)

    assert SpeechStartedEvent("u1", 0, True).to_dict()["type"] == "speech.started"
    assert BargeInCandidateEvent("u1", 160, True).to_dict()["type"] == "barge_in.candidate"
    assert UtteranceDiscardedEvent("u1", 0, 160, "too_short").to_dict()["reason"] == "too_short"
    assert event_to_dict(SpeakerSegment("a", "x"))["text"] == "x"
    assert event_to_dict(VoiceProfile("alice", np.array([1.0]), 1))["speaker_id"] == "alice"
