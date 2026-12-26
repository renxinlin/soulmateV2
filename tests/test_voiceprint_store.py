"""Tests for voiceprint reference storage and the multi-WAV enroll script."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf  # type: ignore

from rvi.backends.sim import synth_voice
from rvi.voiceprint_store import (
    legacy_reference_path,
    load_wav,
    reference_path,
    resolve_reference_paths,
    safe_speaker_name,
    speaker_reference_stem,
    write_reference_wav,
)

ROOT = Path(__file__).resolve().parents[1]
SR = 16000


def _load_enroll_module():
    spec = importlib.util.spec_from_file_location(
        "enroll_speaker_under_test", ROOT / "scripts" / "enroll_speaker.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _FixedVoiceprint:
    def __init__(self, vectors) -> None:
        self.vectors = [np.asarray(v, dtype=np.float32) for v in vectors]

    def extract(self, audio, sample_rate=16000):
        if not self.vectors:
            raise AssertionError("unexpected voiceprint extraction")
        return self.vectors.pop(0)


class _RecordingTse:
    def __init__(self) -> None:
        self.references = []

    def register_reference(self, audio, speaker_id=None, embedding=None):
        self.references.append(
            (
                str(speaker_id),
                np.asarray(audio, dtype=np.float32).copy(),
                np.asarray(embedding, dtype=np.float32).copy(),
            )
        )
        return np.asarray(embedding, dtype=np.float32)


def test_reference_paths_avoid_sanitized_name_collisions(tmp_path) -> None:
    assert safe_speaker_name("  alice / 1 ") == "alice___1"
    assert safe_speaker_name("...") == "..."
    assert safe_speaker_name("   ") == "speaker"
    assert speaker_reference_stem("alice/1") != speaker_reference_stem("alice_1")
    first = reference_path(tmp_path, "alice/1", 0)
    second = reference_path(tmp_path, "alice/1", 12)
    assert first.name.endswith("__000.wav")
    assert second.name.endswith("__012.wav")
    assert first != reference_path(tmp_path, "alice_1", 0)
    with pytest.raises(ValueError):
        reference_path(tmp_path, "alice", -1)


def test_resolve_reference_paths_supports_numbered_and_legacy(tmp_path) -> None:
    assert resolve_reference_paths(tmp_path, "alice", 0) == []
    assert resolve_reference_paths(tmp_path, "alice", 2) == [None, None]

    legacy = legacy_reference_path(tmp_path, "alice")
    legacy.write_bytes(b"legacy")
    assert resolve_reference_paths(tmp_path, "alice", 2) == [legacy, None]

    numbered = reference_path(tmp_path, "alice", 0)
    numbered.write_bytes(b"numbered")
    template_one = reference_path(tmp_path, "alice", 1)
    template_one.write_bytes(b"one")
    assert resolve_reference_paths(tmp_path, "alice", 3) == [
        numbered,
        template_one,
        None,
    ]


def test_write_and_load_reference_wav_permissions_and_resampling(tmp_path) -> None:
    audio = synth_voice("alice", 400, SR)
    target = tmp_path / "nested" / "ref.wav"
    written = write_reference_wav(target, audio, SR)
    assert written == target
    assert stat.S_IMODE(os.stat(tmp_path / "nested").st_mode) == 0o700
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o600
    loaded = load_wav(target, SR)
    np.testing.assert_allclose(loaded, audio, atol=1e-6)

    # Non-16k input is resampled; stereo is averaged to mono.
    low_rate = tmp_path / "stereo_8k.wav"
    stereo = np.stack([audio[::2], audio[::2]], axis=1)
    sf.write(str(low_rate), stereo, 8000, subtype="FLOAT")
    resampled = load_wav(low_rate, SR)
    assert resampled.ndim == 1
    assert resampled.dtype == np.float32
    assert resampled.size == pytest.approx(audio.size, abs=4)

    with pytest.raises(ValueError):
        write_reference_wav(tmp_path / "bad.wav", np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        write_reference_wav(
            tmp_path / "nan.wav", np.array([0.0, np.nan], dtype=np.float32)
        )


def test_enroll_cli_parses_repeated_wavs() -> None:
    module = _load_enroll_module()
    args = module._parse_args(
        ["alice", "--wav", "a.wav", "--wav", "b.wav", "--registry", "reg.json"]
    )
    assert args.speaker_id == "alice"
    assert args.wav == ["a.wav", "b.wav"]
    assert args.registry == "reg.json"
    with pytest.raises(SystemExit):
        module._parse_args(["alice"])


def test_enroll_script_multi_wav_persistence_and_failure_cleanup(
    tmp_path, monkeypatch, capsys
) -> None:
    module = _load_enroll_module()
    alice_a = tmp_path / "alice_a.wav"
    alice_b = tmp_path / "alice_b.wav"
    alice_short = tmp_path / "alice_short.wav"
    bob_a = tmp_path / "bob_a.wav"
    sf.write(str(alice_a), synth_voice("alice", 1600, SR), SR)
    sf.write(str(alice_b), synth_voice("alice", 1800, SR), SR)
    sf.write(str(alice_short), synth_voice("alice", 200, SR), SR)
    sf.write(str(bob_a), synth_voice("bob", 1600, SR), SR)

    registry_path = tmp_path / "voiceprints.json"
    ref_dir = tmp_path / "voiceprint_refs"
    voiceprint = _FixedVoiceprint(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    )
    tse = _RecordingTse()
    backends = SimpleNamespace(voiceprint=voiceprint, tse=tse)
    monkeypatch.setattr(module, "build_local_backends", lambda *a, **k: backends)

    def fake_build_engine(cfg, *, backends=None, registry=None, **kwargs):
        return SimpleNamespace(enroll=lambda sid, audio: registry.enroll(sid, audio))

    monkeypatch.setattr(module, "build_local_engine", fake_build_engine)

    code = module.main(
        [
            "alice",
            "--wav",
            str(alice_a),
            "--wav",
            str(alice_b),
            "--registry",
            str(registry_path),
            "--reference-dir",
            str(ref_dir),
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["speaker_id"] == "alice"
    assert out["profile_count"] == 2
    assert out["template_count"] == 2
    assert [t["template_index"] for t in out["templates"]] == [0, 1]
    assert len(tse.references) == 2
    np.testing.assert_allclose(tse.references[0][2], [1, 0, 0])
    np.testing.assert_allclose(tse.references[1][2], [0, 1, 0])

    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    assert payload["version"] == 2
    assert len(payload["profiles"]) == 1
    assert len(payload["profiles"][0]["embeddings"]) == 2
    ref0 = reference_path(ref_dir, "alice", 0)
    ref1 = reference_path(ref_dir, "alice", 1)
    assert ref0.is_file() and ref1.is_file()
    assert stat.S_IMODE(os.stat(ref0).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(registry_path).st_mode) == 0o600

    # A second speaker is appended to the same registry without touching alice.
    code = module.main(
        [
            "bob",
            "--wav",
            str(bob_a),
            "--registry",
            str(registry_path),
            "--reference-dir",
            str(ref_dir),
        ]
    )
    assert code == 0
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    assert [p["speaker_id"] for p in payload["profiles"]] == ["alice", "bob"]
    assert len(payload["profiles"][0]["embeddings"]) == 2
    assert len(payload["profiles"][1]["embeddings"]) == 1

    # Re-enrolling with one good and one rejected WAV rolls back the new
    # reference file and leaves the saved registry untouched.
    capsys.readouterr()
    before = registry_path.read_text(encoding="utf-8")
    code = module.main(
        [
            "alice",
            "--wav",
            str(alice_a),
            "--wav",
            str(alice_short),
            "--registry",
            str(registry_path),
            "--reference-dir",
            str(ref_dir),
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "too_short" in err
    assert registry_path.read_text(encoding="utf-8") == before
    assert not reference_path(ref_dir, "alice", 2).is_file()
    assert ref0.is_file() and ref1.is_file()
